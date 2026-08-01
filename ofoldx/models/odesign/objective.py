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

r"""Training objectives for ODesign."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Literal

import torch
from torch import Tensor, nn

from ...data.molecular import MonomerType
from ...modules.atom.coordinates import gather_observed_coordinates
from ...modules.backend import cross_entropy
from ...modules.diffusion.edm import edm_loss_weight
from ...modules.diffusion.loss import bond_loss
from ...modules.diffusion.loss import smooth_lddt_loss as smooth_coordinate_lddt_loss
from ...modules.geometry import weighted_rigid_align
from ..processing import project_model_coordinates
from .model import (
    ODesignInput,
    ODesignLigandInput,
    ODesignOutput,
    ODesignStructureTarget,
)


class ODesignLoss(nn.Module):
    r"""
    The released weighted objective's total, discarding its five unreweighted terms.

    Args:
        sigma_data: Positive EDM data scale used by the producing model.
        num_distogram_bins: Number of representative-token distance bins.
        min_distogram_distance: Lower edge of the distogram distance grid, in angstroms.
        max_distogram_distance: Upper edge of the distogram distance grid, in angstroms.
        backend: Operator provider.
    """

    def __init__(
        self,
        *,
        sigma_data: float = 16.0,
        num_distogram_bins: int = 64,
        min_distogram_distance: float = 2.3125,
        max_distogram_distance: float = 21.6875,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = backend
        self.sigma_data = sigma_data
        self.num_distogram_bins = num_distogram_bins
        self.min_distogram_distance = min_distogram_distance
        self.max_distogram_distance = max_distogram_distance

    def forward(
        self,
        output: ODesignOutput,
        input: ODesignInput | ODesignLigandInput,
        target: ODesignStructureTarget,
    ) -> Tensor:
        total, _ = odesign_loss(
            output,
            input,
            target,
            sigma_data=self.sigma_data,
            num_distogram_bins=self.num_distogram_bins,
            min_distogram_distance=self.min_distogram_distance,
            max_distogram_distance=self.max_distogram_distance,
            backend=self.backend,
        )
        return total


def odesign_loss(
    output: ODesignOutput,
    input: ODesignInput | ODesignLigandInput,
    target: ODesignStructureTarget,
    *,
    sigma_data: float = 16.0,
    num_distogram_bins: int = 64,
    min_distogram_distance: float = 2.3125,
    max_distogram_distance: float = 21.6875,
    backend: str = "auto",
) -> tuple[Tensor, dict[str, Tensor]]:
    r"""
    Return the mean weighted structure loss and the five term diagnostics.

    Each structure contributes its applicable terms. Diagnostics average each
    term only over structures where it applies.
    """
    losses = {
        "weighted_denoising_loss": _scope_mean(
            weighted_denoising_loss(output, input, target, sigma_data=sigma_data, reduction="none"), dim=-1
        ),
        "covalent_bond_distance_loss": _scope_mean(
            covalent_bond_distance_loss(output, input, target, sigma_data=sigma_data, reduction="none"), dim=-1
        ),
        "smooth_lddt_loss": _scope_mean(
            smooth_lddt_loss(output, input, target, reduction="none", backend=backend), dim=-1
        ),
        "distogram_loss": distogram_loss(
            output,
            input,
            target,
            num_bins=num_distogram_bins,
            min_distance=min_distogram_distance,
            max_distance=max_distogram_distance,
            reduction="none",
            backend=backend,
        ),
        "token_bond_loss": token_bond_loss(output, input, target, reduction="none", backend=backend),
    }
    # Omit inapplicable terms from each structure's total before averaging the batch.
    total = (
        torch.stack(
            (
                4 * losses["weighted_denoising_loss"],
                4 * losses["covalent_bond_distance_loss"],
                4 * losses["smooth_lddt_loss"],
                0.03 * losses["distogram_loss"],
                losses["token_bond_loss"],
            )
        )
        .nansum(dim=0)
        .mean()
    )
    return total, {name: _scope_mean(value) for name, value in losses.items()}


def weighted_denoising_loss(
    output: ODesignOutput,
    input: ODesignInput | ODesignLigandInput,
    target: ODesignStructureTarget,
    *,
    sigma_data: float = 16.0,
    reduction: Literal["mean", "none"] = "mean",
) -> Tensor:
    r"""
    Compute the molecule-weighted, independently aligned EDM coordinate loss.

    Fixed atoms provide context but are not scored. Protein atoms have weight 1,
    nucleic-acid atoms weight 6, and ligand or provisional atoms weight 11.
    Return the mean over scored samples, or ``(B, S)`` with NaN for unscored
    samples when ``reduction="none"``.
    """
    resolved = target.coordinate_mask.bool() & input.atom_mask.bool()
    scored = resolved & ~input.fixed_coordinate_mask.bool()
    low_precision = output.coordinates.dtype in (torch.float16, torch.bfloat16)
    compute_dtype = torch.float32 if low_precision else output.coordinates.dtype
    target_coordinates = project_model_coordinates(
        target.coordinates, scored, dtype=compute_dtype, feature="ODesign loss truth"
    )
    predicted_coordinates = project_model_coordinates(
        output.coordinates,
        scored.unsqueeze(1).expand(output.coordinates.shape[:-1]),
        dtype=compute_dtype,
        feature="ODesign loss prediction",
    )
    monomer = input.atom_monomer
    atom_weight = torch.where(
        monomer == MonomerType.PROTEIN,
        1,
        torch.where(monomer == MonomerType.NONE, 11, 6),
    ).to(device=output.coordinates.device, dtype=compute_dtype)
    alignment_weight = (atom_weight * scored).unsqueeze(1).expand_as(output.coordinates[..., 0])
    context = (
        torch.autocast(device_type=output.coordinates.device.type, enabled=False) if low_precision else nullcontext()
    )
    with context:
        aligned_target = weighted_rigid_align(
            source=target_coordinates.unsqueeze(1).expand_as(output.coordinates),
            target=predicted_coordinates,
            weight=alignment_weight,
        ).detach()
    squared_error = (predicted_coordinates - aligned_target).square().sum(dim=-1)
    score_mask = scored.unsqueeze(1).expand_as(squared_error)
    # A structure whose atoms are all fixed has nothing to score, so its average is undefined and it
    # reports NaN. Dividing by a safe count and selecting the NaN afterwards keeps a 0/0 out of the
    # gradient, and weighting before the selection keeps the NaN off the EDM co-factor as well.
    scored_atoms = score_mask.sum(dim=-1)
    per_sample = (squared_error * atom_weight.unsqueeze(1) * score_mask).sum(dim=-1) / (3 * scored_atoms.clamp_min(1))
    noise_level = output.noise_level.float() if low_precision else output.noise_level
    weighted = per_sample * edm_loss_weight(noise_level, sigma_data)
    loss = torch.where(scored_atoms > 0, weighted, float("nan"))
    return loss if reduction == "none" else loss.nanmean()


def smooth_lddt_loss(
    output: ODesignOutput,
    input: ODesignInput | ODesignLigandInput,
    target: ODesignStructureTarget,
    *,
    reduction: Literal["mean", "none"] = "mean",
    backend: str = "auto",
) -> Tensor:
    r"""
    Compute the released smooth-lDDT coordinate objective.

    Return the mean over scored samples, or ``(B, S)`` with NaN for unscored
    samples when ``reduction="none"``.
    """
    resolved = target.coordinate_mask.bool() & input.atom_mask.bool()
    is_nucleotide = input.atom_monomer.eq(MonomerType.RNA) | input.atom_monomer.eq(MonomerType.DNA)
    loss = smooth_coordinate_lddt_loss(
        output.coordinates,
        project_model_coordinates(
            target.coordinates, resolved, dtype=output.coordinates.dtype, feature="ODesign lDDT truth"
        )[:, None],
        resolved,
        is_nucleotide,
        backend=backend,
    )
    return loss if reduction == "none" else loss.nanmean()


def distogram_loss(
    output: ODesignOutput,
    input: ODesignInput | ODesignLigandInput,
    target: ODesignStructureTarget,
    *,
    num_bins: int = 64,
    min_distance: float = 2.3125,
    max_distance: float = 21.6875,
    reduction: Literal["mean", "none"] = "mean",
    backend: str = "auto",
) -> Tensor:
    r"""
    Score representative-token distance bins.

    Return the mean over scored structures, or ``(B,)`` with NaN for unscored
    structures when ``reduction="none"``.
    """
    representative = input.token_representative_atom_index.long()
    coordinates, representative_mask = gather_observed_coordinates(
        target.coordinates,
        target.coordinate_mask.bool() & input.atom_mask.bool(),
        representative,
        input.token_mask.bool(),
    )
    representative_coordinates = project_model_coordinates(
        coordinates, representative_mask, dtype=output.distogram_logits.dtype, feature="ODesign distogram truth"
    )
    pair_mask = representative_mask.unsqueeze(-1) & representative_mask.unsqueeze(-2)
    distance = torch.cdist(representative_coordinates, representative_coordinates)
    boundaries = torch.linspace(
        min_distance,
        max_distance,
        num_bins - 1,
        dtype=distance.dtype,
        device=distance.device,
    )
    label = (distance.unsqueeze(-1) > boundaries).sum(dim=-1)
    error = cross_entropy(output.distogram_logits.masked_fill(~pair_mask.unsqueeze(-1), 0), label, backend=backend)
    # Reduced per structure like the other terms, so a structure without representative atoms reports
    # NaN for itself instead of being absorbed into its neighbours' denominator, and ``nanmean`` keeps
    # the term alive for the structures that did score.
    count = pair_mask.sum(dim=(-1, -2))
    per_item = (error * pair_mask).sum(dim=(-1, -2)) / count.clamp_min(1)
    per_item = torch.where(count > 0, per_item, per_item.new_full((), float("nan")))
    return per_item if reduction == "none" else per_item.nanmean()


def token_bond_loss(
    output: ODesignOutput,
    input: ODesignInput | ODesignLigandInput,
    target: ODesignStructureTarget,
    *,
    reduction: Literal["mean", "none"] = "mean",
    backend: str = "auto",
) -> Tensor:
    r"""
    Score binary covalent bonds on eligible pairs with an unknown endpoint.

    Return the mean over scored structures, or ``(B,)`` with NaN for unscored
    structures when ``reduction="none"``.
    """
    pair_reference = output.token_bond_logits[..., 0]
    num_tokens = torch.ones_like(input.token_mask, dtype=torch.int64).sum(dim=-1, keepdim=True)
    labels = torch.zeros_like(pair_reference, dtype=torch.int64).flatten(-2, -1)
    edge = target.covalent_bond_index.long()
    left_token = input.atom_to_token.gather(-1, edge[..., 0])
    right_token = input.atom_to_token.gather(-1, edge[..., 1])
    labels.scatter_(1, left_token * num_tokens + right_token, 1)
    labels.scatter_(1, right_token * num_tokens + left_token, 1)
    labels = labels.reshape_as(pair_reference)

    atom_token = input.atom_token_mask.bool()
    generated_count = torch.zeros_like(input.token_mask, dtype=torch.int64)
    generated_count.scatter_add_(1, input.atom_to_token.long(), input.generated_atom_mask.to(torch.int64))
    canonical_atom_token = atom_token & ~generated_count.bool()
    fixed_count = torch.zeros_like(input.token_mask, dtype=torch.int64)
    fixed_count.scatter_add_(
        1,
        input.atom_to_token.long(),
        input.fixed_coordinate_mask.to(torch.int64),
    )
    known_token = fixed_count.bool() | canonical_atom_token
    candidate = input.token_mask.bool() & atom_token
    pair_mask = (
        candidate.unsqueeze(-1) & candidate.unsqueeze(-2) & ~(known_token.unsqueeze(-1) & known_token.unsqueeze(-2))
    )
    token_pairs = input.atom_to_token.unsqueeze(-1) * num_tokens.unsqueeze(-1) + input.atom_to_token.unsqueeze(-2)
    atom_pairs = input.atom_mask.bool().unsqueeze(-1) & input.atom_mask.bool().unsqueeze(-2)
    unknown_count = torch.zeros_like(pair_reference, dtype=torch.int64).flatten(-2, -1)
    pair_count = torch.zeros_like(unknown_count)
    unknown_count.scatter_add_(
        1, token_pairs.flatten(1).long(), (atom_pairs & ~target.covalent_pair_mask.bool()).flatten(1).long()
    )
    pair_count.scatter_add_(1, token_pairs.flatten(1).long(), atom_pairs.flatten(1).long())
    known_pair = ((pair_count > 0) & (unknown_count == 0)).reshape_as(pair_reference) | labels.bool()
    pair_mask &= known_pair
    pair_mask = torch.triu(pair_mask, diagonal=1)
    error = cross_entropy(output.token_bond_logits.masked_fill(~pair_mask.unsqueeze(-1), 0), labels, backend=backend)
    count = pair_mask.sum(dim=(-1, -2))
    per_item = (error * pair_mask).sum(dim=(-1, -2)) / count.clamp_min(1)
    per_item = torch.where(count > 0, per_item, per_item.new_full((), float("nan")))
    return per_item if reduction == "none" else per_item.nanmean()


def covalent_bond_distance_loss(
    output: ODesignOutput,
    input: ODesignInput | ODesignLigandInput,
    target: ODesignStructureTarget,
    *,
    sigma_data: float = 16.0,
    reduction: Literal["mean", "none"] = "mean",
) -> Tensor:
    r"""
    Score resolved covalent distances whose endpoints are ligand or atom tokens.

    Return the mean over scored samples, or ``(B, S)`` with NaN for unscored
    samples when ``reduction="none"``.
    """
    edge = target.covalent_bond_index.long()
    left = edge[..., 0]
    right = edge[..., 1]
    resolved = target.coordinate_mask.bool() & input.atom_mask.bool()
    atom_token = input.atom_token_mask.bool().gather(1, input.atom_to_token.long())
    atomized_or_ligand = atom_token | input.atom_monomer.eq(MonomerType.NONE)
    valid = (
        resolved.gather(-1, left)
        & resolved.gather(-1, right)
        & atomized_or_ligand.gather(-1, left)
        & atomized_or_ligand.gather(-1, right)
    )
    # An absent bond mean remains NaN in the result. Exclude it before EDM weighting
    # so its cofactor has zero gradient; nanmean then retains the structures with bonds.
    has_bonds = valid.any(dim=-1, keepdim=True)
    truth = project_model_coordinates(
        target.coordinates, resolved, dtype=output.coordinates.dtype, feature="ODesign bond truth"
    )
    per_sample = bond_loss(output.coordinates, truth[:, None], edge, valid)
    per_sample = torch.where(has_bonds, per_sample, 0.0)
    weighted = per_sample * edm_loss_weight(output.noise_level, sigma_data)
    loss = torch.where(has_bonds, weighted, float("nan"))
    return loss if reduction == "none" else loss.nanmean()


def _scope_mean(loss: Tensor, dim: int | None = None) -> Tensor:
    r"""Average scored losses and return NaN when the reduction scope is empty."""
    count = (~loss.isnan()).sum(dim=dim)
    return (loss.nansum(dim=dim) / count.clamp_min(1)).masked_fill(count == 0, float("nan"))
