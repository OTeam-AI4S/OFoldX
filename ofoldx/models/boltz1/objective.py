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

r"""Training objectives for Boltz-1."""

from __future__ import annotations

import torch
from danling.tensors import NestedTensor
from torch import Tensor, nn

from ...functions.diffusion.loss import (
    bond_loss,
    distogram_loss,
    pae_confidence_loss,
    pde_confidence_loss,
    plddt_confidence_loss,
    resolved_atom_mask,
    resolved_confidence_loss,
    smooth_lddt_loss_with_counts,
    weighted_edm_mse_loss,
)
from .model import Boltz1Input, Boltz1Output, Boltz1StructureTarget


def _is_nested(value: object) -> bool:
    return isinstance(value, NestedTensor)


def _mean_finite(values: Tensor) -> Tensor:
    r"""Average finite elements; return a zero-grad zero when all scopes are empty."""
    finite = torch.isfinite(values)
    count = finite.sum()
    if count == 0:
        return values.new_zeros(()) * 0.0
    return values.masked_fill(~finite, 0.0).sum() / count


def _atom_molecule_type(input: Boltz1Input) -> Tensor:
    if _is_nested(input.molecule_type) or _is_nested(input.atom_to_token):
        items = [
            mol.gather(0, a2t.long())
            for mol, a2t in zip(input.molecule_type.unbind(0), input.atom_to_token.unbind(0), strict=True)
        ]
        return NestedTensor(items, ragged_dims=(0,), batch_first=True, padding_value=0.0, mask_value=False)
    return input.molecule_type.gather(1, input.atom_to_token.long())


def _gather_target_coordinates_dense(
    target_coords: Tensor,
    atom_index: Tensor,
    resolved: Tensor,
) -> Tensor:
    idx = atom_index.long()
    num_atoms = target_coords.shape[1]
    if num_atoms == 0:
        return target_coords.new_zeros((target_coords.shape[0], idx.shape[1], 3))
    safe_idx = idx.clamp(0, num_atoms - 1)
    gathered = target_coords.gather(1, safe_idx.unsqueeze(-1).expand(-1, -1, 3))
    return torch.where(resolved.unsqueeze(-1), gathered, torch.zeros_like(gathered))


def _gather_model_target_coordinates(
    target_coordinates: Tensor,
    atom_index: Tensor,
    resolved: Tensor,
) -> Tensor:
    if _is_nested(target_coordinates) or _is_nested(atom_index) or _is_nested(resolved):
        items = [
            _gather_target_coordinates_dense(tc.unsqueeze(0), ai.unsqueeze(0), rm.unsqueeze(0)).squeeze(0)
            for tc, ai, rm in zip(
                target_coordinates.unbind(0),
                atom_index.unbind(0),
                resolved.unbind(0),
                strict=True,
            )
        ]
        return NestedTensor(items, ragged_dims=(0,), batch_first=True, padding_value=0.0, mask_value=False)
    return _gather_target_coordinates_dense(target_coordinates, atom_index, resolved)


def _smooth_lddt_per_sample(
    pred: Tensor,
    target: Tensor,
    resolved: Tensor,
    atom_is_nucleotide: Tensor,
    *,
    backend: str,
) -> tuple[Tensor, Tensor]:
    if _is_nested(pred):
        losses: list[Tensor] = []
        counts: list[Tensor] = []
        for p_i, t_i, r_i, n_i in zip(
            pred.unbind(0),
            target.unbind(0),
            resolved.unbind(0),
            atom_is_nucleotide.unbind(0),
            strict=True,
        ):
            l_i, c_i = smooth_lddt_loss_with_counts(
                p_i.unsqueeze(0),
                t_i.unsqueeze(0),
                r_i.unsqueeze(0),
                n_i.unsqueeze(0),
                backend=backend,
            )
            losses.append(l_i.squeeze(0))
            counts.append(c_i.squeeze(0))
        return torch.stack(losses, dim=0), torch.stack(counts, dim=0)
    return smooth_lddt_loss_with_counts(pred, target, resolved, atom_is_nucleotide, backend=backend)


def _bond_loss_per_sample(
    pred: Tensor,
    target: Tensor,
    bond_pair_index: Tensor,
    bond_mask: Tensor,
    resolved: Tensor,
) -> tuple[Tensor, Tensor]:
    r"""Compute per-sample bond-length MSE and scored-bond indicator."""
    if _is_nested(pred) or _is_nested(bond_pair_index) or _is_nested(bond_mask):
        losses: list[Tensor] = []
        has_bonds: list[Tensor] = []
        for p_i, t_i, bp_i, bm_i, r_i in zip(
            pred.unbind(0),
            target.unbind(0),
            bond_pair_index.unbind(0),
            bond_mask.unbind(0),
            resolved.unbind(0),
            strict=True,
        ):
            edge_idx = bp_i.transpose(-1, -2).long()
            valid = (edge_idx >= 0).all(dim=-1)
            safe_idx = edge_idx.clamp_min(0)
            num_atoms = r_i.shape[0]
            if num_atoms == 0 or safe_idx.shape[0] == 0:
                losses.append(p_i.new_zeros((p_i.shape[0],)))
                has_bonds.append(torch.zeros((p_i.shape[0],), dtype=torch.bool, device=p_i.device))
                continue
            bm = bm_i.bool() & valid & r_i.gather(0, safe_idx[:, 0]) & r_i.gather(0, safe_idx[:, 1])
            l_i = bond_loss(p_i.unsqueeze(0), t_i.unsqueeze(0), safe_idx.unsqueeze(0), bm.unsqueeze(0)).squeeze(0)
            any_b = bm.any().expand_as(l_i)
            losses.append(torch.where(any_b, l_i, torch.zeros_like(l_i)))
            has_bonds.append(any_b)
        return torch.stack(losses, dim=0), torch.stack(has_bonds, dim=0)
    edge_idx = bond_pair_index.transpose(-1, -2).long()
    valid = (edge_idx >= 0).all(dim=-1)
    safe_idx = edge_idx.clamp_min(0)
    if resolved.shape[1] == 0 or safe_idx.shape[1] == 0:
        zeros = pred.new_zeros(pred.shape[:2])
        return zeros, torch.zeros_like(zeros, dtype=torch.bool)
    bm = bond_mask.bool() & valid & resolved.gather(1, safe_idx[..., 0]) & resolved.gather(1, safe_idx[..., 1])
    losses_t = bond_loss(pred, target, safe_idx, bm)
    any_b = bm.any(dim=-1, keepdim=True).expand_as(losses_t)
    return torch.where(any_b, losses_t, torch.zeros_like(losses_t)), any_b


def _token_resolved_mask(resolved: Tensor, rep_atom_index: Tensor, token_mask: Tensor) -> Tensor:
    if _is_nested(resolved) or _is_nested(rep_atom_index) or _is_nested(token_mask):
        items: list[Tensor] = []
        for r_i, rep_i, tok_i in zip(
            resolved.unbind(0),
            rep_atom_index.unbind(0),
            token_mask.unbind(0),
            strict=True,
        ):
            idx = rep_i.long()
            valid = (idx >= 0) & (idx < r_i.shape[0]) & tok_i.bool()
            if r_i.shape[0] == 0:
                items.append(torch.zeros_like(tok_i, dtype=torch.bool))
            else:
                items.append(r_i.bool().gather(0, idx.clamp(0, r_i.shape[0] - 1)) & valid)
        return NestedTensor(items, ragged_dims=(0,), batch_first=True, padding_value=0.0, mask_value=False)
    idx = rep_atom_index.long()
    num_atoms = resolved.shape[1]
    if num_atoms == 0:
        return torch.zeros_like(token_mask, dtype=torch.bool)
    valid = (idx >= 0) & (idx < num_atoms) & token_mask.bool()
    return resolved.bool().gather(1, idx.clamp(0, num_atoms - 1)) & valid


def _resolve_confidence_logits(
    output: Boltz1Output,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    return (
        getattr(output, "plddt_logits", None),
        getattr(output, "pde_logits", None),
        getattr(output, "resolved_logits", None),
        getattr(output, "pae_logits", None),
    )


def _boltz1_confidence_loss(
    output: Boltz1Output,
    input: Boltz1Input,
    model_target_coords: Tensor,
    resolved: Tensor,
    *,
    pae_weight: float,
    backend: str,
) -> Tensor | None:
    plddt_logits, pde_logits, resolved_logits, pae_logits = _resolve_confidence_logits(output)
    if plddt_logits is None and pde_logits is None and resolved_logits is None and pae_logits is None:
        return None
    sample_coords = getattr(output, "sample_coordinates", None)
    conf_coords = output.coordinates if sample_coords is None else sample_coords
    mol_type = input.molecule_type
    polymer_mask = mol_type != 3
    nucleotide_mask = (mol_type == 1) | (mol_type == 2)
    total = output.coordinates.new_zeros(())
    if plddt_logits is not None:
        plddt = plddt_confidence_loss(
            plddt_logits,
            conf_coords,
            model_target_coords,
            resolved,
            input.atom_mask,
            input.token_representative_atom_index,
            input.token_mask,
            polymer_token_mask=polymer_mask,
            nucleotide_token_mask=nucleotide_mask,
            token_level=True,
            backend=backend,
        )
        total = total + _mean_finite(plddt)
    if pde_logits is not None:
        pde = pde_confidence_loss(
            pde_logits,
            conf_coords,
            model_target_coords,
            resolved,
            input.atom_mask,
            input.token_representative_atom_index,
            input.token_mask,
            backend=backend,
        )
        total = total + _mean_finite(pde)
    if resolved_logits is not None:
        token_resolved = _token_resolved_mask(
            resolved,
            input.token_representative_atom_index,
            input.token_mask,
        )
        res_loss = resolved_confidence_loss(
            resolved_logits,
            token_resolved,
            input.token_mask,
            backend=backend,
        )
        total = total + _mean_finite(res_loss)
    if pae_logits is not None and pae_weight > 0.0:
        frame_atom_index = input.frame_atom_index
        frame_mask = (frame_atom_index >= 0).all(dim=-1) & input.token_mask.bool()
        pae = pae_confidence_loss(
            pae_logits,
            conf_coords,
            model_target_coords,
            resolved,
            input.atom_mask,
            frame_atom_index,
            frame_mask,
            input.token_mask,
            backend=backend,
        )
        total = total + pae_weight * _mean_finite(pae)
    return total


def boltz1_loss(
    output: Boltz1Output,
    input: Boltz1Input,
    target: Boltz1StructureTarget,
    *,
    resolved: Tensor | None = None,
    sigma_data: float = 16.0,
    diffusion_weight: float = 4.0,
    distogram_weight: float = 0.03,
    confidence_weight: float = 0.003,
    bond_weight: float = 0.0,
    pae_weight: float = 1.0,
    nucleotide_loss_weight: float = 5.0,
    ligand_loss_weight: float = 10.0,
    add_smooth_lddt_loss: bool = True,
    min_distance: float = 2.0,
    max_distance: float = 22.0,
    backend: str = "auto",
) -> Tensor:
    r"""
    Compute the upstream Boltz-1 training objective.

    Combines type-weighted, rigidly aligned EDM coordinate MSE (normalized by
    sum of weights), smooth atom lDDT, optional bond-length MSE, token-pair
    distogram cross-entropy, and optional confidence-head losses when present
    on ``output``.

    Default loss weights match upstream Boltz-1 training configs
    (``diffusion_loss_weight=4.0``, ``distogram_loss_weight=3e-2``,
    ``confidence_loss_weight=3e-3``, ``nucleotide_loss_weight=5.0``,
    ``ligand_loss_weight=10.0``, ``alpha_pae=1.0``).
    """
    if resolved is None:
        resolved = resolved_atom_mask(target.coordinate_mask, input.atom_mask, input.atom_index)
    atom_mol_type = _atom_molecule_type(input)
    atom_is_nucleotide = (atom_mol_type == 1) | (atom_mol_type == 2)
    atom_is_ligand = atom_mol_type == 3
    dtype = torch.promote_types(output.coordinates.dtype, output.augmented_target_coordinates.dtype)
    type_weight = (
        1.0 + nucleotide_loss_weight * atom_is_nucleotide.to(dtype) + ligand_loss_weight * atom_is_ligand.to(dtype)
    )
    mse = weighted_edm_mse_loss(
        output.coordinates,
        output.augmented_target_coordinates,
        output.noise_level,
        resolved,
        atom_weight=type_weight,
        alignment_weight=type_weight,
        sigma_data=sigma_data,
        rotational_alignment=True,
        normalize_by_weight=True,
        backend=backend,
    )
    diff_term = mse.masked_fill(~torch.isfinite(mse), 0.0)
    if add_smooth_lddt_loss:
        smooth_lddt, pair_counts = _smooth_lddt_per_sample(
            output.coordinates,
            output.augmented_target_coordinates,
            resolved,
            atom_is_nucleotide,
            backend=backend,
        )
        diff_term = diff_term + torch.where(pair_counts > 0, smooth_lddt, torch.zeros_like(smooth_lddt))
    if bond_weight != 0.0:
        b_loss, has_bonds = _bond_loss_per_sample(
            output.coordinates,
            output.augmented_target_coordinates,
            input.geometry_pair_index,
            input.geometry_bond_mask,
            resolved,
        )
        diff_term = diff_term + bond_weight * torch.where(has_bonds, b_loss, torch.zeros_like(b_loss))
    total = diffusion_weight * _mean_finite(diff_term)

    model_target_coords = _gather_model_target_coordinates(target.coordinates, input.atom_index, resolved)
    if distogram_weight != 0.0:
        disto = distogram_loss(
            output.distogram_logits,
            model_target_coords,
            resolved,
            input.token_representative_atom_index,
            input.token_mask,
            min_distance=min_distance,
            max_distance=max_distance,
            backend=backend,
        )
        total = total + distogram_weight * _mean_finite(disto)

    if confidence_weight != 0.0:
        conf_loss = _boltz1_confidence_loss(
            output,
            input,
            model_target_coords,
            resolved,
            pae_weight=pae_weight,
            backend=backend,
        )
        if conf_loss is not None:
            total = total + confidence_weight * conf_loss
    return total


class Boltz1Loss(nn.Module):
    r"""
    Boltz-1 composite training objective.

    Args:
        sigma_data: EDM data scale used by the denoiser.
        diffusion_weight: Multiplier on the coordinate diffusion loss.
        distogram_weight: Multiplier on the distogram cross-entropy loss.
        confidence_weight: Multiplier on the confidence-head loss when present.
        bond_weight: Optional multiplier on the bond-length MSE loss.
        pae_weight: Multiplier on the PAE term inside the confidence loss.
        nucleotide_loss_weight: Additive EDM weight for nucleotide atoms.
        ligand_loss_weight: Additive EDM weight for ligand atoms.
        add_smooth_lddt_loss: Whether to add smooth lDDT inside diffusion loss.
        min_distance: Lower distogram bin boundary in angstroms.
        max_distance: Upper distogram bin boundary in angstroms.
        backend: Operator provider forwarded to shared loss primitives.
    """

    def __init__(
        self,
        *,
        sigma_data: float = 16.0,
        diffusion_weight: float = 4.0,
        distogram_weight: float = 0.03,
        confidence_weight: float = 0.003,
        bond_weight: float = 0.0,
        pae_weight: float = 1.0,
        nucleotide_loss_weight: float = 5.0,
        ligand_loss_weight: float = 10.0,
        add_smooth_lddt_loss: bool = True,
        min_distance: float = 2.0,
        max_distance: float = 22.0,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.sigma_data = sigma_data
        self.diffusion_weight = diffusion_weight
        self.distogram_weight = distogram_weight
        self.confidence_weight = confidence_weight
        self.bond_weight = bond_weight
        self.pae_weight = pae_weight
        self.nucleotide_loss_weight = nucleotide_loss_weight
        self.ligand_loss_weight = ligand_loss_weight
        self.add_smooth_lddt_loss = add_smooth_lddt_loss
        self.min_distance = min_distance
        self.max_distance = max_distance
        self.backend = backend

    def forward(
        self,
        output: Boltz1Output,
        input: Boltz1Input,
        target: Boltz1StructureTarget,
        *,
        resolved: Tensor | None = None,
    ) -> Tensor:
        r"""Evaluate the Boltz-1 composite objective."""
        return boltz1_loss(
            output,
            input,
            target,
            resolved=resolved,
            sigma_data=self.sigma_data,
            diffusion_weight=self.diffusion_weight,
            distogram_weight=self.distogram_weight,
            confidence_weight=self.confidence_weight,
            bond_weight=self.bond_weight,
            pae_weight=self.pae_weight,
            nucleotide_loss_weight=self.nucleotide_loss_weight,
            ligand_loss_weight=self.ligand_loss_weight,
            add_smooth_lddt_loss=self.add_smooth_lddt_loss,
            min_distance=self.min_distance,
            max_distance=self.max_distance,
            backend=self.backend,
        )
