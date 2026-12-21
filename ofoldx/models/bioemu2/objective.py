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

r"""Training objectives for BioEmu2."""

from __future__ import annotations

import torch
from danling.tensors import NestedTensor
from torch import Tensor, nn

from ...functions.diffusion.loss import bond_loss as shared_bond_loss
from ...functions.diffusion.loss import distogram_loss as shared_distogram_loss
from ...functions.diffusion.loss import smooth_lddt_loss as shared_smooth_lddt_loss
from ...functions.diffusion.loss import weighted_edm_mse_loss
from ...functions.losses.smooth_lddt import oops_smooth_lddt_loss_with_counts
from ...functions.reduction import indexed_weighted_mean
from .model import BioEmu2Input, BioEmu2Output, BioEmu2StructureTarget


class BioEmu2Loss(nn.Module):
    r"""
    EDM coordinate-denoising objective for BioEmu2 training.

    Combines rigidly aligned weighted EDM MSE, smooth atom lDDT, covalent bond-length MSE,
    and representative-token distogram cross-entropy using the shared stateless primitives in
    ``ofoldx.functions.diffusion.loss``.

    Args:
        sigma_data: Positive EDM data scale in angstroms.
        edm_weight: Weight on the EDM coordinate MSE term.
        smooth_lddt_weight: Weight on the smooth atom lDDT term.
        bond_weight: Weight on the covalent bond-length MSE term.
        distogram_weight: Weight on the token-pair distogram cross-entropy term.
        min_distogram_distance: Lower edge of the distogram distance grid in angstroms.
        max_distogram_distance: Upper edge of the distogram distance grid in angstroms.
        backend: Operator provider forwarded to shared loss primitives.
    """

    def __init__(
        self,
        *,
        sigma_data: float = 16.0,
        edm_weight: float = 4.0,
        smooth_lddt_weight: float = 1.0,
        bond_weight: float = 4.0,
        distogram_weight: float = 0.03,
        min_distogram_distance: float = 2.3125,
        max_distogram_distance: float = 21.6875,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.sigma_data = float(sigma_data)
        self.edm_weight = float(edm_weight)
        self.smooth_lddt_weight = float(smooth_lddt_weight)
        self.bond_weight = float(bond_weight)
        self.distogram_weight = float(distogram_weight)
        self.min_distogram_distance = float(min_distogram_distance)
        self.max_distogram_distance = float(max_distogram_distance)
        self.backend = backend

    def forward(
        self,
        output: BioEmu2Output,
        input: BioEmu2Input,
        target: BioEmu2StructureTarget,
    ) -> Tensor:
        total, _ = bioemu2_loss(
            output,
            input,
            target,
            sigma_data=self.sigma_data,
            edm_weight=self.edm_weight,
            smooth_lddt_weight=self.smooth_lddt_weight,
            bond_weight=self.bond_weight,
            distogram_weight=self.distogram_weight,
            min_distogram_distance=self.min_distogram_distance,
            max_distogram_distance=self.max_distogram_distance,
            backend=self.backend,
        )
        return total


def bioemu2_loss(
    output: BioEmu2Output,
    input: BioEmu2Input,
    target: BioEmu2StructureTarget,
    *,
    sigma_data: float = 16.0,
    edm_weight: float = 4.0,
    smooth_lddt_weight: float = 1.0,
    bond_weight: float = 4.0,
    distogram_weight: float = 0.03,
    min_distogram_distance: float = 2.3125,
    max_distogram_distance: float = 21.6875,
    backend: str = "auto",
) -> tuple[Tensor, dict[str, Tensor]]:
    r"""
    Compute BioEmu2's weighted EDM structure loss and per-term diagnostics.

    Each structure contributes its applicable terms; empty scopes (for example, structures
    without resolved covalent bonds) are omitted via ``nansum`` before averaging over the batch.
    """
    device = output.coordinates.device
    dtype = output.coordinates.dtype

    atom_mask = input.atom_mask.to(device=device).bool()
    target_mask = target.coordinate_mask.to(device=device).bool()
    resolved = atom_mask & target_mask
    is_nuc = target.atom_is_nucleotide.to(device=device).bool()
    target_coords = target.coordinates.to(device=device, dtype=dtype)
    token_mask = input.token_mask.to(device=device).bool()
    rep_index = input.token_center_atom_index.to(device=device, dtype=torch.long)

    edm_per_sample = weighted_edm_mse_loss(
        output.coordinates,
        output.augmented_target_coordinates,
        output.noise_level,
        resolved,
        sigma_data=sigma_data,
        backend=backend,
    )
    lddt_per_sample = _eval_smooth_lddt_loss(
        output.coordinates,
        output.augmented_target_coordinates,
        resolved,
        is_nuc,
        backend=backend,
    )
    bond_per_sample = _eval_bond_loss(
        output.coordinates,
        output.augmented_target_coordinates,
        target.bond_atom_index,
        target.bond_mask,
    )
    disto_per_item = shared_distogram_loss(
        output.distogram_logits,
        target_coords,
        resolved,
        rep_index,
        token_mask,
        min_distance=min_distogram_distance,
        max_distance=max_distogram_distance,
        backend=backend,
    )

    edm_item = _scope_mean(edm_per_sample, dim=-1)
    lddt_item = _scope_mean(lddt_per_sample, dim=-1)
    bond_item = _scope_mean(bond_per_sample, dim=-1)
    losses = {
        "edm_mse_loss": edm_item,
        "smooth_lddt_loss": lddt_item,
        "bond_loss": bond_item,
        "distogram_loss": disto_per_item,
    }
    total = (
        torch.stack(
            (
                edm_weight * edm_item,
                smooth_lddt_weight * lddt_item,
                bond_weight * bond_item,
                distogram_weight * disto_per_item,
            )
        )
        .nansum(dim=0)
        .mean()
    )
    return total, {name: _scope_mean(value) for name, value in losses.items()}


def _eval_smooth_lddt_loss(
    predicted_coordinates: Tensor,
    target_coordinates: Tensor,
    resolved_mask: Tensor,
    atom_is_nucleotide: Tensor,
    *,
    backend: str,
) -> Tensor:
    r"""Evaluate ``smooth_lddt_loss`` on dense or ragged ``NestedTensor`` coordinates."""
    if isinstance(predicted_coordinates, NestedTensor):
        dtype = torch.promote_types(predicted_coordinates.dtype, target_coordinates.dtype)
        oops_result = oops_smooth_lddt_loss_with_counts(
            predicted_coordinates,
            target_coordinates,
            resolved_mask,
            atom_is_nucleotide,
            nucleic_acid_cutoff=30.0,
            other_cutoff=15.0,
            dtype=dtype,
            backend=backend,
        )
        if oops_result is not None:
            return oops_result[0]
        items = [
            shared_smooth_lddt_loss(
                p_i.unsqueeze(0),
                t_i.unsqueeze(0),
                r_i.unsqueeze(0),
                n_i.unsqueeze(0),
                backend=backend,
            ).squeeze(0)
            for p_i, t_i, r_i, n_i in zip(
                predicted_coordinates.unbind(0),
                target_coordinates.unbind(0),
                resolved_mask.unbind(0),
                atom_is_nucleotide.unbind(0),
                strict=True,
            )
        ]
        if not items:
            return predicted_coordinates.values().new_empty((0, predicted_coordinates.shape[1]), dtype=dtype)
        return torch.stack(items, dim=0)
    return shared_smooth_lddt_loss(
        predicted_coordinates,
        target_coordinates,
        resolved_mask,
        atom_is_nucleotide,
        backend=backend,
    )


def _packed_coord_values(coords: NestedTensor) -> Tensor:
    r"""Return packed ``(sum A_i, S, 3)`` values from a 4D ``(B, S, A_i, 3)`` ``NestedTensor``."""
    ragged_dim = coords.ragged_dims[0]
    target_order = (ragged_dim, *(axis for axis in range(coords.ndim - 1) if axis != ragged_dim))
    values = coords.values()
    if coords.packed_dim_order == target_order:
        return values
    perm = tuple(coords.packed_dim_order.index(axis) for axis in target_order)
    return values.permute(*perm)


def _eval_bond_loss(
    predicted_coordinates: Tensor,
    target_coordinates: Tensor,
    bond_atom_index: Tensor,
    bond_mask: Tensor,
) -> Tensor:
    r"""Evaluate ``bond_loss`` for dense or ragged ``NestedTensor`` coordinates and bond lists."""
    device = predicted_coordinates.device
    if (
        isinstance(predicted_coordinates, NestedTensor)
        or isinstance(target_coordinates, NestedTensor)
        or isinstance(bond_atom_index, NestedTensor)
        or isinstance(bond_mask, NestedTensor)
    ):
        dtype = torch.promote_types(predicted_coordinates.dtype, target_coordinates.dtype)
        batch_size = predicted_coordinates.shape[0]
        num_samples = predicted_coordinates.shape[1]
        target_samples = target_coordinates.shape[1]

        if isinstance(predicted_coordinates, NestedTensor):
            pred_values = _packed_coord_values(predicted_coordinates)
            atom_offsets = predicted_coordinates.packed_offsets(device=device, dtype=torch.long)[:-1]
            target_values = (
                _packed_coord_values(target_coordinates)
                if isinstance(target_coordinates, NestedTensor)
                else target_coordinates.transpose(1, 2).flatten(0, 1)
            )
        else:
            num_atoms = predicted_coordinates.shape[2]
            pred_values = predicted_coordinates.transpose(1, 2).reshape(batch_size * num_atoms, num_samples, 3)
            target_values = (
                _packed_coord_values(target_coordinates)
                if isinstance(target_coordinates, NestedTensor)
                else target_coordinates.transpose(1, 2).reshape(batch_size * num_atoms, target_samples, 3)
            )
            atom_offsets = torch.arange(batch_size, device=device, dtype=torch.long) * num_atoms

        if isinstance(bond_atom_index, NestedTensor):
            endpoints = bond_atom_index.values().to(device=device, dtype=torch.long)
            edge_batch = bond_atom_index.packed_batch_indices(device=device, dtype=torch.long)
            mask_values = (bond_mask.values() if isinstance(bond_mask, NestedTensor) else bond_mask.reshape(-1)).to(
                device=device, dtype=torch.bool
            )
        else:
            num_edges = bond_atom_index.shape[1]
            endpoints = bond_atom_index.to(device=device, dtype=torch.long).reshape(batch_size * num_edges, 2)
            mask_values = (bond_mask.values() if isinstance(bond_mask, NestedTensor) else bond_mask.reshape(-1)).to(
                device=device, dtype=torch.bool
            )
            edge_batch = (
                torch.arange(batch_size, device=device, dtype=torch.long)
                .unsqueeze(1)
                .expand(batch_size, num_edges)
                .reshape(-1)
            )

        if pred_values.shape[0] == 0:
            zero = pred_values[:0].sum(dim=(0, 2)).to(dtype) + target_values[:0].sum(dim=(0, 2)).to(dtype)
            return zero.unsqueeze(0).expand(batch_size, num_samples) + zero.new_full((), float("nan"))

        flat_endpoints = torch.where(
            mask_values.unsqueeze(-1),
            atom_offsets.index_select(0, edge_batch).unsqueeze(-1) + endpoints,
            0,
        )
        pred_bonds = (
            pred_values.index_select(0, flat_endpoints.reshape(-1))
            .reshape(-1, 2, num_samples, 3)
            .to(dtype)
            .masked_fill(~mask_values[:, None, None, None], 0)
        )
        target_bonds = (
            target_values.index_select(0, flat_endpoints.reshape(-1))
            .reshape(-1, 2, target_samples, 3)
            .to(dtype)
            .masked_fill(~mask_values[:, None, None, None], 0)
        )
        pred_length = torch.linalg.vector_norm(pred_bonds[:, 0] - pred_bonds[:, 1], dim=-1)
        target_length = torch.linalg.vector_norm(target_bonds[:, 0] - target_bonds[:, 1], dim=-1)
        errors = (pred_length - target_length).square().masked_fill(~mask_values.unsqueeze(-1), 0)
        weights = mask_values.unsqueeze(-1).expand(errors.shape[0], num_samples).to(errors)
        return indexed_weighted_mean(errors, weights, edge_batch, batch_size)

    return shared_bond_loss(
        predicted_coordinates,
        target_coordinates,
        bond_atom_index.to(device=device, dtype=torch.long),
        bond_mask.to(device=device, dtype=torch.bool),
    )


def _scope_mean(loss: Tensor, dim: int | None = None) -> Tensor:
    r"""Average non-NaN entries along ``dim`` and return NaN on empty scopes."""
    count = (~loss.isnan()).sum(dim=dim)
    return (loss.nansum(dim=dim) / count.clamp_min(1)).masked_fill(count == 0, float("nan"))
