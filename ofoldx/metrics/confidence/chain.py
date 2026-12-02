# OFoldX
# Copyright (C) 2026-Present  Valhalla Technology

# This file is part of OFoldX.

# OFoldX is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# any later version.

# OFoldX is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.

# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

# For additional terms and clarifications, please refer to our License FAQ at:
# <https://ofoldx.valtech.ai/about/license-faq/>.

r"""Confidence scores over individual chains and chain pairs."""

from __future__ import annotations

import torch
from torch import Tensor

from ...functions import pairwise_distance, weighted_mean
from .categorical import categorical_expectation, confidence_bin_centers
from .tm import mean_partner_tm_scores, predicted_tm_score, tm_bin_weights


def confidence_tm_scores(
    pae_probability: Tensor,
    *,
    token_has_frame: Tensor,
    token_chain: Tensor,
    atom_to_token: Tensor,
    atom_is_polymer: Tensor,
    backend: str = "auto",
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    r"""Compute global and per-chain pTM and interface confidence from PAE probabilities.

    Each pair of distinct chains is scored as a two-chain complex, recalibrating
    the TM length scale for its combined token count. The resulting symmetric
    matrix has zero diagonal. Chain axes follow sorted chain identifiers.
    """
    token_has_frame = token_has_frame.to(device=pae_probability.device, dtype=torch.bool)
    token_chain = token_chain.to(device=pae_probability.device, dtype=torch.long)

    def calculate(probability: Tensor, has_frame: Tensor, chain: Tensor) -> tuple[Tensor, Tensor]:
        num_tokens = has_frame.shape[0]
        centers = confidence_bin_centers(probability, 0.0, 32.0, probability.shape[-1])
        token_pair_tm = categorical_expectation(probability, tm_bin_weights(centers, num_tokens))
        ptm_score = predicted_tm_score(token_pair_tm, reference_weights=has_frame, backend=backend)
        different_chain = chain[None, :] != chain[:, None]
        # An explicit source frame retains its undefined mean without cross-chain targets.
        iptm_score = predicted_tm_score(
            token_pair_tm, pair_weights=different_chain, reference_weights=has_frame, backend=backend
        )
        return ptm_score, iptm_score

    ptm, iptm = calculate(pae_probability, token_has_frame, token_chain)
    chains, chain_inverse = torch.unique(token_chain, return_inverse=True)
    chain_masks = tuple(token_chain == chain for chain in chains)
    batch_shape = pae_probability.shape[:-3]
    chain_ptm = pae_probability.new_zeros(batch_shape + (len(chains),))
    chain_pair_complex_iptm = pae_probability.new_zeros(batch_shape + (len(chains), len(chains)))
    for first_index, first_mask in enumerate(chain_masks):
        first_probability = pae_probability[..., first_mask, :, :][..., :, first_mask, :]
        chain_ptm[..., first_index] = calculate(
            first_probability,
            token_has_frame[first_mask],
            token_chain[first_mask],
        )[0]
        for second_index in range(first_index + 1, len(chains)):
            pair_mask = first_mask | chain_masks[second_index]
            pair_probability = pae_probability[..., pair_mask, :, :][..., :, pair_mask, :]
            pair_iptm = calculate(
                pair_probability,
                token_has_frame[pair_mask],
                token_chain[pair_mask],
            )[1]
            chain_pair_complex_iptm[..., first_index, second_index] = pair_iptm
            chain_pair_complex_iptm[..., second_index, first_index] = pair_iptm

    atom_to_token = atom_to_token.to(device=pae_probability.device, dtype=torch.long)
    atom_is_polymer = atom_is_polymer.to(device=pae_probability.device, dtype=torch.bool)
    token_is_ligand = (
        torch.zeros_like(token_chain).scatter_add(
            0,
            atom_to_token,
            (~atom_is_polymer).long(),
        )
        > 0
    )
    chain_has_frame = torch.zeros_like(chains).scatter_add(0, chain_inverse, token_has_frame.long()) > 0
    chain_mean_partner_iptm = mean_partner_tm_scores(
        chain_pair_complex_iptm,
        pair_mask=chain_has_frame[:, None] | chain_has_frame[None, :],
        backend=backend,
    )

    # Retain the at-least-half criterion without rounding odd chain sizes down.
    chain_is_ligand = tuple(2 * token_is_ligand[mask].sum() >= mask.sum() for mask in chain_masks)
    chain_pair_mean_partner_iptm = torch.zeros_like(chain_pair_complex_iptm)
    for first_index in range(len(chains)):
        for second_index in range(len(chains)):
            if first_index == second_index:
                continue
            if chain_is_ligand[first_index]:
                value = chain_mean_partner_iptm[..., first_index]
            elif chain_is_ligand[second_index]:
                value = chain_mean_partner_iptm[..., second_index]
            else:
                value = 0.5 * (chain_mean_partner_iptm[..., first_index] + chain_mean_partner_iptm[..., second_index])
            chain_pair_mean_partner_iptm[..., first_index, second_index] = value
    return (
        ptm,
        iptm,
        chain_ptm,
        chain_mean_partner_iptm,
        chain_pair_complex_iptm,
        chain_pair_mean_partner_iptm,
    )


def confidence_chain_gpde(
    token_pair_pde: Tensor,
    *,
    contact_probability: Tensor,
    token_chain: Tensor,
    backend: str = "auto",
) -> tuple[Tensor, Tensor]:
    r"""Compute chain and chain-pair gPDE summaries."""
    token_chain = token_chain.to(device=token_pair_pde.device, dtype=torch.long)
    contact_probability = contact_probability.to(device=token_pair_pde.device)
    chains = torch.unique(token_chain)
    mean_dtype = torch.promote_types(token_pair_pde.dtype, contact_probability.dtype)
    chain_gpde = torch.zeros(token_pair_pde.shape[:-2] + (len(chains),), device=token_pair_pde.device, dtype=mean_dtype)
    chain_pair_gpde = torch.zeros(
        token_pair_pde.shape[:-2] + (len(chains), len(chains)), device=token_pair_pde.device, dtype=mean_dtype
    )

    def calculate(row_mask: Tensor, column_mask: Tensor) -> Tensor:
        contact = contact_probability[..., row_mask, :][..., column_mask]
        pde = token_pair_pde[..., row_mask, :][..., column_mask]
        return weighted_mean(pde.flatten(-2), contact.flatten(-2), backend=backend)

    chain_masks = tuple(token_chain == chain for chain in chains)
    for first_index, first_mask in enumerate(chain_masks):
        chain_gpde[..., first_index] = calculate(first_mask, first_mask)
        for second_index in range(first_index + 1, len(chains)):
            value = calculate(first_mask, chain_masks[second_index])
            chain_pair_gpde[..., first_index, second_index] = value
            chain_pair_gpde[..., second_index, first_index] = value
    return chain_gpde, chain_pair_gpde


def confidence_chain_plddt(
    atom_plddt: Tensor,
    *,
    token_chain: Tensor,
    atom_to_token: Tensor,
) -> tuple[Tensor, Tensor]:
    r"""Compute chain and chain-pair pLDDT summaries on the 0–100 scale."""
    token_chain = token_chain.to(device=atom_plddt.device, dtype=torch.long)
    atom_to_token = atom_to_token.to(device=atom_plddt.device, dtype=torch.long)
    chains = torch.unique(token_chain)
    atom_chain = token_chain[atom_to_token]
    chain_plddt = atom_plddt.new_zeros(atom_plddt.shape[:-1] + (len(chains),))
    chain_pair_plddt = atom_plddt.new_zeros(atom_plddt.shape[:-1] + (len(chains), len(chains)))
    for first_index, first_chain in enumerate(chains):
        first_mask = atom_chain == first_chain
        chain_plddt[..., first_index] = atom_plddt[..., first_mask].mean(dim=-1)
        for second_index, second_chain in enumerate(chains):
            if first_index == second_index:
                continue
            pair_mask = first_mask | (atom_chain == second_chain)
            chain_pair_plddt[..., first_index, second_index] = atom_plddt[..., pair_mask].mean(dim=-1)
    return chain_plddt, chain_pair_plddt


def confidence_has_clash(
    coordinates: Tensor,
    *,
    atom_to_token: Tensor,
    token_chain: Tensor,
    atom_is_polymer: Tensor,
) -> Tensor:
    r"""Apply the AF3-style inter-polymer-chain clash rule."""
    atom_to_token = atom_to_token.to(device=coordinates.device, dtype=torch.long)
    token_chain = token_chain.to(device=coordinates.device, dtype=torch.long)
    atom_chain = token_chain[atom_to_token]
    atom_is_polymer = atom_is_polymer.to(device=coordinates.device, dtype=torch.bool)
    polymer_chains = torch.unique(atom_chain[atom_is_polymer])
    has_clash = torch.zeros(coordinates.shape[0], dtype=torch.bool, device=coordinates.device)
    for first_index, first_chain in enumerate(polymer_chains):
        first_mask = atom_is_polymer & (atom_chain == first_chain)
        for second_chain in polymer_chains[first_index + 1 :]:
            second_mask = atom_is_polymer & (atom_chain == second_chain)
            distances = pairwise_distance(coordinates[:, first_mask], coordinates[:, second_mask])
            clashes = (distances < 1.1).sum(dim=(-1, -2))
            shorter_chain = min(int(first_mask.sum()), int(second_mask.sum()))
            has_clash |= (clashes > 100) | (clashes / shorter_chain > 0.5)
    return has_clash
