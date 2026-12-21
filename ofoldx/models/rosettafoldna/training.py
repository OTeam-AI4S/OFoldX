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

r"""Training operations for RoseTTAFold2NA."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from torch import Tensor

from ...chemistry.payload import ChemistryProfile
from ...chemistry.profile import chemistry_row_ids, get_chem_data
from ...functions.chemistry import is_nucleic_token
from ...functions.kinematics.nucleic import pair_geometry, pair_geometry_bins
from ...functions.losses.structure import (
    allatom_lddt_loss,
    backbone_bond_geometry_loss,
    c6d_loss,
    general_fape_loss,
    get_t,
    hydrogen_bond_energy,
    lennard_jones_energy,
    structure_loss,
    torsion_angle_loss,
)
from ...functions.residue.nucleic import get_frames, rigid_from_3_points
from ..training import TrainingSpec, collate
from .model import (
    RosettaFoldNAInput,
    RosettaFoldNAModel,
    RosettaFoldNAOutput,
    RosettaFoldNAStructureTarget,
)

#: Upstream released training objective weights.
_LOSS_WEIGHTS = {
    "masked_token": 3.0,
    "c6d": 1.0,
    "structure": 10.0,
    "pair_error": 0.1,
    "torsion": 10.0,
    "lddt": 0.1,
    "lennard_jones": 0.02,
    "hydrogen_bond": 0.05,
    "bond_geometry": 0.1,
}


def collate_rosettafoldna(batch: list[Any]) -> dict[str, Any]:
    r"""Collate prepared RoseTTAFold2NA input/target pairs using shared field metadata."""
    features, target = collate(batch)
    pair = {"input": features, "target": target}
    return {"input": pair, "target": pair, "loss_normalizer": len(batch)}


@dataclass(frozen=True)
class _TokenLayout:
    r"""Packed token segmentation metadata."""

    batch: int
    lengths: Tensor
    offsets: Tensor
    batch_index: Tensor
    local: Tensor
    total: int

    @property
    def max_length(self) -> int:
        return int(self.lengths.max().item())

    def pair_layout(self) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, int]:
        r"""Return pair batch, offsets, local row/column, source token and destination token."""
        device = self.lengths.device
        pair_counts = self.lengths.square()
        total_pairs = int(pair_counts.sum().item())
        pair_batch = torch.repeat_interleave(
            torch.arange(self.batch, device=device),
            pair_counts,
            output_size=total_pairs,
        )
        pair_offsets = torch.cumsum(pair_counts, 0) - pair_counts
        local = torch.arange(total_pairs, device=device) - pair_offsets[pair_batch]
        lengths = self.lengths[pair_batch]
        local_i = local // lengths
        local_j = local % lengths
        source = self.offsets[:-1][pair_batch] + local_i
        destination = self.offsets[:-1][pair_batch] + local_j
        return pair_batch, pair_offsets, local_i, local_j, source, destination, total_pairs


def _token_layout(reference: Tensor) -> _TokenLayout:
    r"""Describe packed token segments for dense or nested token tensors."""
    if isinstance(reference, NestedTensor):
        device = reference.device
        offsets = reference.packed_offsets(device=device, dtype=torch.long)
        lengths = offsets.diff()
        batch = int(lengths.numel())
        total = int(offsets[-1].item())
        batch_index = reference.packed_batch_indices(device=device, dtype=torch.long)
    else:
        batch, length = int(reference.shape[0]), int(reference.shape[1])
        device = reference.device
        lengths = torch.full((batch,), length, device=device, dtype=torch.long)
        offsets = torch.arange(batch + 1, device=device, dtype=torch.long) * length
        total = batch * length
        batch_index = torch.arange(batch, device=device, dtype=torch.long).repeat_interleave(length)
    local = torch.arange(total, device=device) - offsets[:-1][batch_index]
    return _TokenLayout(batch, lengths, offsets, batch_index, local, total)


def _token_values(field: Tensor, layout: _TokenLayout, kind: str) -> Tensor:
    r"""Return receiver-major token values for dense or nested fields."""
    if isinstance(field, NestedTensor):
        values = field.values()
        if kind == "frame_updates":
            return values
        if kind == "torsion_updates":
            return values
        if kind == "lddt_logits":
            return values
        if kind in {"masked_token_logits"}:
            return values
        return values
    batch, length = layout.batch, int(layout.lengths[0].item())
    if kind == "coordinates":
        return field.reshape(layout.total, *field.shape[2:])
    if kind == "frame_updates":
        return field.permute(0, 2, 1, 3, 4).reshape(layout.total, *field.shape[1:2], *field.shape[3:])
    if kind == "torsion_updates":
        return field.permute(0, 2, 1, 3, 4).reshape(layout.total, *field.shape[1:2], *field.shape[3:])
    if kind == "lddt_logits":
        return field.permute(0, 2, 1).reshape(layout.total, field.shape[1])
    if kind == "masked_token_logits":
        depth = field.shape[-1] // length
        return (
            field.reshape(batch, field.shape[1], depth, length)[:, :, 0, :]
            .permute(0, 2, 1)
            .reshape(layout.total, field.shape[1])
        )
    return field.reshape(layout.total, *field.shape[2:])


def _query_logits(field: Tensor, layout: _TokenLayout) -> Tensor:
    r"""Select the query-row masked-token logits into packed token order."""
    if isinstance(field, NestedTensor):
        values = field.values()
        offsets = field.packed_offsets(device=field.device, dtype=torch.long)
        return values[offsets[:-1][layout.batch_index] + layout.local]
    length = int(layout.lengths[0].item())
    depth = field.shape[-1] // length
    return (
        field.reshape(layout.batch, field.shape[1], depth, length)[:, :, 0, :]
        .permute(0, 2, 1)
        .reshape(layout.total, field.shape[1])
    )


def _pair_values(field: Tensor, layout: _TokenLayout) -> Tensor:
    r"""Return packed pair values for dense or nested pair fields."""
    if isinstance(field, NestedTensor):
        return field.values()
    _pair_batch, _offsets, _local_i, _local_j, _src, _dst, total_pairs = layout.pair_layout()
    return field.permute(0, 2, 3, 1).reshape(total_pairs, field.shape[1])


def _pair_scalar(field: Tensor, layout: _TokenLayout) -> Tensor:
    r"""Return packed scalar pair values for dense or nested ``(B, L, L)`` fields."""
    if isinstance(field, NestedTensor):
        return field.values()
    return field.reshape(-1)


def _pad_tokens(layout: _TokenLayout, values: Tensor, pad_value: float | bool = 0) -> Tensor:
    r"""Place packed token values onto dense padded ``(B, max_L, ...)`` extents."""
    out = values.new_full((layout.batch, layout.max_length, *values.shape[1:]), pad_value)
    out[layout.batch_index, layout.local] = values
    return out


def _pad_pairs(layout: _TokenLayout, values: Tensor) -> Tensor:
    r"""Scatter packed pair values onto dense padded ``(B, max_L, max_L, ...)`` extents."""
    pair_batch, _offsets, local_i, local_j, _src, _dst, _total = layout.pair_layout()
    out = values.new_zeros((layout.batch, layout.max_length, layout.max_length, *values.shape[1:]))
    out[pair_batch, local_i, local_j] = values
    return out


def _target_mean(per_target: Tensor) -> Tensor:
    r"""Average per-target scalars across the batch."""
    return per_target.mean()


def _masked_token_loss(
    output: RosettaFoldNAOutput,
    layout: _TokenLayout,
) -> Tensor:
    logits = _query_logits(output.masked_token_logits, layout)
    mask = _token_values(output.masked_token_mask, layout, "mask").bool()
    targets = _token_values(output.masked_token_targets, layout, "targets").long()
    if not bool(mask.any()):
        return logits.sum() * 0.0
    ce = F.cross_entropy(logits[mask], targets[mask], reduction="none")
    batch_index = layout.batch_index[mask]
    sums = torch.zeros(layout.batch, device=ce.device, dtype=ce.dtype).index_add(0, batch_index, ce)
    counts = torch.zeros(layout.batch, device=ce.device, dtype=ce.dtype).index_add(0, batch_index, torch.ones_like(ce))
    return _target_mean(sums / (counts + 1e-8))


def _c6d_term(
    output: RosettaFoldNAOutput,
    layout: _TokenLayout,
    true_backbone_dense: Tensor,
    same_chain_dense: Tensor,
    pair_mask_dense: Tensor,
) -> Tensor:
    labels_dense = pair_geometry_bins(pair_geometry(true_backbone_dense))
    logits = (
        _pair_values(output.distogram_logits, layout),
        _pair_values(output.omega_logits, layout),
        _pair_values(output.theta_logits, layout),
        _pair_values(output.phi_logits, layout),
    )
    if layout.batch == 1:
        length = int(layout.lengths[0].item())
        dense_logits = [
            values.reshape(length, length, values.shape[-1]).permute(2, 0, 1).unsqueeze(0) for values in logits
        ]
        labels = labels_dense[:, :length, :length]
        mask = pair_mask_dense[:, :length, :length]
        return c6d_loss(dense_logits, labels, mask).sum()
    pair_batch, _offsets, local_i, local_j, _src, _dst, total_pairs = layout.pair_layout()
    labels = labels_dense[pair_batch, local_i, local_j]
    mask = pair_mask_dense[pair_batch, local_i, local_j].bool()
    score_dtype = logits[0].dtype
    counts = torch.zeros(layout.batch, device=labels.device, dtype=score_dtype).index_add(
        0, pair_batch, mask.to(score_dtype)
    )
    total = torch.zeros(layout.batch, device=labels.device, dtype=score_dtype)
    for channel in range(4):
        ce = F.cross_entropy(logits[channel], labels[..., channel], reduction="none")
        per = torch.zeros(layout.batch, device=ce.device, dtype=ce.dtype).index_add(
            0, pair_batch, ce * mask.to(ce.dtype)
        )
        total = total + per / (counts + 1e-5)
    return _target_mean(total)


def _structure_terms(
    sequence_dense: Tensor,
    pred_frames_dense: Tensor,
    true_backbone_dense: Tensor,
    pae_logits_dense: Tensor,
    pair_mask_dense: Tensor,
    same_chain_dense: Tensor,
) -> tuple[Tensor, Tensor]:
    pred_frames_dense = pred_frames_dense.contiguous()
    true_backbone_dense = true_backbone_dense.contiguous()
    if pred_frames_dense.shape[1] == 1:
        total, _layer_loss, pae_loss = structure_loss(
            sequence_dense,
            pred_frames_dense,
            true_backbone_dense,
            pae_logits_dense,
            pair_mask_dense,
            same_chain_dense,
        )
        return total, pae_loss
    num_predictions = pred_frames_dense.shape[0]
    true = true_backbone_dense.unsqueeze(0)
    t_true = get_t(
        true[:, :, :, 0].contiguous(),
        true[:, :, :, 1].contiguous(),
        true[:, :, :, 2].contiguous(),
    )
    t_pred = get_t(
        pred_frames_dense[:, :, :, 0].contiguous(),
        pred_frames_dense[:, :, :, 1].contiguous(),
        pred_frames_dense[:, :, :, 2].contiguous(),
    )
    eps = 1e-6
    difference = torch.sqrt(torch.square(t_true - t_pred).sum(dim=-1) + eps)
    eij_label = difference[-1].clone().detach()
    clamp = torch.zeros_like(difference)
    same = same_chain_dense
    clamp[:, same == 1] = 10.0
    clamp[:, same == 0] = 30.0
    is_na = is_nucleic_token(sequence_dense)
    is_na = is_na[:, :, None] * is_na[:, None, :]
    clamp[:, is_na] = 30.0
    difference = torch.clamp(difference, max=clamp)
    loss = difference / 10.0
    mask = pair_mask_dense.bool()
    denom = mask.flatten(1).sum(1).to(dtype=loss.dtype).clamp_min(eps)
    per_layer = (loss * mask[None]).sum(dim=(2, 3)) / denom[None, :]
    weights = torch.pow(
        torch.full((num_predictions,), 0.99, device=pred_frames_dense.device),
        torch.arange(num_predictions, device=pred_frames_dense.device),
    ).flip(0)
    weights = weights / weights.sum()
    total = (weights[:, None] * per_layer).sum(dim=0)
    nbin = pae_logits_dense.shape[1]
    pae_bins = torch.linspace(
        0.5, 0.5 * (nbin - 1), nbin - 1, dtype=pae_logits_dense.dtype, device=pae_logits_dense.device
    )
    true_pae_label = torch.bucketize(eij_label, pae_bins, right=True).long()
    pae_loss_tokens = F.cross_entropy(pae_logits_dense, true_pae_label, reduction="none")
    pae_per = (pae_loss_tokens * mask).sum(dim=(1, 2)) / denom
    return _target_mean(total), _target_mean(pae_per)


def _allatom_fape_term(
    sequence_packed: Tensor,
    layout: _TokenLayout,
    predicted_coordinates_packed: Tensor,
    target_coordinates_packed: Tensor,
    coordinate_mask_packed: Tensor,
) -> Tensor:
    chemistry = get_chem_data(ChemistryProfile.NUCLEIC_ACID)
    frame_indices = chemistry.frame_indices.to(device=sequence_packed.device)
    chemistry_rows_flat = chemistry_row_ids(sequence_packed, ChemistryProfile.NUCLEIC_ACID)
    if layout.batch == 1:
        max_length = layout.max_length
        sequence_dense = chemistry_rows_flat.reshape(1, max_length)
        pred_dense = predicted_coordinates_packed.reshape(1, max_length, 36, 3)
        target_dense = target_coordinates_packed.reshape(1, max_length, 36, 3)
        mask_dense = coordinate_mask_packed.reshape(1, max_length, 36).bool()
        frames, frame_mask = get_frames(pred_dense, mask_dense, sequence_dense, frame_indices)
        return general_fape_loss(pred_dense, target_dense, mask_dense, frames, frame_mask).mean()
    # Build padded frame and atom entries per target and apply generalized FAPE vectorized.
    frames_all = frame_indices[chemistry_rows_flat]
    gathered_mask = (
        coordinate_mask_packed.bool()
        .gather(1, frames_all.reshape(layout.total, -1))
        .reshape(layout.total, frames_all.shape[1], 3)
    )
    frame_mask = (frames_all[..., 0] != frames_all[..., 1]) & gathered_mask.all(dim=-1)
    token_indices = torch.arange(layout.total, device=sequence_packed.device)
    predicted_frame_coordinates = predicted_coordinates_packed[token_indices[:, None, None], frames_all]
    target_frame_coordinates = target_coordinates_packed[token_indices[:, None, None], frames_all]
    frame_token, _frame_index = frame_mask.nonzero(as_tuple=True)
    frame_batch = layout.batch_index[frame_token]
    frame_counts = torch.zeros(layout.batch, device=sequence_packed.device, dtype=torch.long).index_add(
        0, frame_batch, torch.ones_like(frame_batch)
    )
    frame_offsets = torch.cumsum(frame_counts, 0) - frame_counts
    frame_local = torch.arange(frame_token.numel(), device=sequence_packed.device) - frame_offsets[frame_batch]
    max_frames = int(frame_counts.max().item())
    pred_frames_pad = predicted_coordinates_packed.new_zeros((layout.batch, max_frames, 3, 3))
    target_frames_pad = predicted_coordinates_packed.new_zeros((layout.batch, max_frames, 3, 3))
    pred_frames_pad[frame_batch, frame_local] = predicted_frame_coordinates[frame_token, _frame_index]
    target_frames_pad[frame_batch, frame_local] = target_frame_coordinates[frame_token, _frame_index]
    atom_mask = coordinate_mask_packed.bool()
    atom_token, atom_index = atom_mask.nonzero(as_tuple=True)
    atom_batch = layout.batch_index[atom_token]
    atom_counts = torch.zeros(layout.batch, device=sequence_packed.device, dtype=torch.long).index_add(
        0, atom_batch, torch.ones_like(atom_batch)
    )
    atom_offsets = torch.cumsum(atom_counts, 0) - atom_counts
    atom_local = torch.arange(atom_token.numel(), device=sequence_packed.device) - atom_offsets[atom_batch]
    max_atoms = int(atom_counts.max().item())
    pred_atoms = predicted_coordinates_packed.new_zeros((layout.batch, max_atoms, 3))
    target_atoms = predicted_coordinates_packed.new_zeros((layout.batch, max_atoms, 3))
    pred_atoms[atom_batch, atom_local] = predicted_coordinates_packed[atom_token, atom_index]
    target_atoms[atom_batch, atom_local] = target_coordinates_packed[atom_token, atom_index]
    u_pred, t_pred = rigid_from_3_points(
        pred_frames_pad[..., 0, :], pred_frames_pad[..., 1, :], pred_frames_pad[..., 2, :]
    )
    u_true, t_true = rigid_from_3_points(
        target_frames_pad[..., 0, :], target_frames_pad[..., 1, :], target_frames_pad[..., 2, :]
    )
    local_pred = pred_atoms[:, None, :, :] - t_pred[:, :, None, :]
    local_true = target_atoms[:, None, :, :] - t_true[:, :, None, :]
    xij = torch.einsum("bfji,bfaj->bfai", u_pred, local_pred)
    xij_t = torch.einsum("bfji,bfaj->bfai", u_true, local_true)
    diff = torch.sqrt(torch.square(xij - xij_t).sum(dim=-1) + 1e-4)
    loss = (1.0 / 10.0) * torch.clamp(diff, max=10.0)
    frame_valid = torch.arange(max_frames, device=sequence_packed.device)[None, :] < frame_counts[:, None]
    atom_valid = torch.arange(max_atoms, device=sequence_packed.device)[None, :] < atom_counts[:, None]
    valid = frame_valid[:, :, None] & atom_valid[:, None, :]
    denom = (frame_counts.to(loss.dtype) * atom_counts.to(loss.dtype)).clamp_min(1e-4)
    per_target = (loss * valid).sum(dim=(1, 2)) / denom
    return _target_mean(per_target)


def _allatom_lddt_term(
    layout: _TokenLayout,
    predicted_coordinates_packed: Tensor,
    target_coordinates_packed: Tensor,
    lddt_logits_packed: Tensor,
    residue_index_packed: Tensor,
    coordinate_mask_packed: Tensor,
    pair_mask_dense: Tensor,
    same_chain_dense: Tensor,
) -> Tensor:
    if layout.batch == 1:
        length = layout.max_length
        pred = predicted_coordinates_packed.reshape(1, length, 36, 3)
        target = target_coordinates_packed.reshape(length, 36, 3)
        lddt_logits = lddt_logits_packed.transpose(0, 1).unsqueeze(0)
        index = residue_index_packed.reshape(1, length)
        atm_mask = coordinate_mask_packed.reshape(1, length, 36)
        loss, _metric = allatom_lddt_loss(
            pred,
            target,
            lddt_logits,
            index,
            atm_mask,
            same_chain=same_chain_dense,
        )
        return loss
    pair_batch, _offsets, local_i, local_j, source, destination, total_pairs = layout.pair_layout()
    device = predicted_coordinates_packed.device
    eps = 1e-6
    # Exclude identical residues and cross-target pairs; accumulate per source token atom.
    unique_index = residue_index_packed
    pair_same = unique_index[source] != unique_index[destination]
    atom_mask = coordinate_mask_packed.bool()
    hits = torch.zeros(4, layout.total, 36, device=device, dtype=predicted_coordinates_packed.dtype)
    denominators = torch.zeros(layout.total, 36, device=device, dtype=predicted_coordinates_packed.dtype)
    chunk_size = 2048
    for start in range(0, total_pairs, chunk_size):
        stop = min(start + chunk_size, total_pairs)
        src = source[start:stop]
        dst = destination[start:stop]
        same_pair = pair_same[start:stop]
        if not bool(same_pair.any()):
            continue
        delta_target = target_coordinates_packed[src][:, :, None, :] - target_coordinates_packed[dst][:, None, :, :]
        qij = torch.sqrt(torch.square(delta_target).sum(dim=-1) + eps)
        delta_pred = predicted_coordinates_packed[src][:, :, None, :] - predicted_coordinates_packed[dst][:, None, :, :]
        pij = torch.sqrt(torch.square(delta_pred).sum(dim=-1) + eps)
        pair_mask = (qij > 0) & (qij < 15.0)
        pair_mask = pair_mask & atom_mask[src][:, :, None] & atom_mask[dst][:, None, :]
        pair_mask = pair_mask & same_pair[:, None, None]
        delta_pq = torch.abs(pij - qij + eps)
        count = pair_mask.sum(dim=2)
        denominators = denominators.index_add(0, src, count.to(denominators.dtype))
        for bin_index, cutoff in enumerate((0.5, 1.0, 2.0, 4.0)):
            contribution = ((delta_pq <= cutoff) & pair_mask).sum(dim=2).to(hits.dtype)
            hits[bin_index] = hits[bin_index].index_add(0, src, contribution)
    lddt_atoms = torch.zeros(layout.total, 36, device=device, dtype=predicted_coordinates_packed.dtype)
    for bin_index in range(4):
        lddt_atoms = lddt_atoms + 0.25 * hits[bin_index] / (denominators + eps)
    final_lddt = torch.clamp(
        (lddt_atoms * atom_mask).sum(dim=-1) / (atom_mask.sum(dim=-1) + eps),
        min=0.0,
        max=1.0,
    )
    nbin = lddt_logits_packed.shape[1]
    bins = torch.linspace(1.0 / nbin, 1.0, nbin, dtype=lddt_logits_packed.dtype, device=device)
    labels = torch.bucketize(final_lddt, bins).long()
    ce = F.cross_entropy(lddt_logits_packed, labels, reduction="none")
    residue_mask = atom_mask.any(dim=-1)
    sums = torch.zeros(layout.batch, device=device, dtype=ce.dtype).index_add(
        0, layout.batch_index, ce * residue_mask.to(ce.dtype)
    )
    counts = torch.zeros(layout.batch, device=device, dtype=ce.dtype).index_add(
        0, layout.batch_index, residue_mask.to(ce.dtype)
    )
    return _target_mean(sums / (counts + eps))


def _torsion_term(
    model: RosettaFoldNAModel,
    output: RosettaFoldNAOutput,
    layout: _TokenLayout,
    sequence_packed: Tensor,
    target_coordinates_packed: Tensor,
    coordinate_mask_packed: Tensor,
) -> Tensor:
    converter = cast(Any, model.track.coordinate_converter)
    converter.to(device=output.coordinates.device)
    if layout.batch == 1:
        length = layout.max_length
        torsions = _token_values(output.torsion_updates, layout, "torsion_updates")
        pred = torsions.permute(1, 0, 2, 3).unsqueeze(1).reshape(torsions.shape[1], 1, length, 20, 2)
        native, alt, mask, planar = converter.get_torsions(
            target_coordinates_packed.reshape(1, length, 36, 3),
            sequence_packed.reshape(1, length),
            mask_in=coordinate_mask_packed.reshape(1, length, 36),
        )
        return torsion_angle_loss(pred, native, alt, mask, planar)
    max_length = layout.max_length
    last_tokens = layout.offsets[1:] - 1
    sequence_padded = sequence_packed[last_tokens].unsqueeze(1).expand(layout.batch, max_length).clone()
    sequence_padded[layout.batch_index, layout.local] = sequence_packed
    target_pad = target_coordinates_packed[last_tokens].unsqueeze(1).expand(layout.batch, max_length, 36, 3).clone()
    target_pad[layout.batch_index, layout.local] = target_coordinates_packed
    mask_pad = coordinate_mask_packed.bool()[last_tokens].unsqueeze(1).expand(layout.batch, max_length, 36).clone()
    mask_pad[layout.batch_index, layout.local] = coordinate_mask_packed.bool()
    native, alt, torsion_mask, planar = converter.get_torsions(target_pad, sequence_padded, mask_in=mask_pad)
    token_valid = torch.arange(max_length, device=sequence_packed.device)[None, :] < layout.lengths[:, None]
    torsion_mask = torsion_mask & token_valid[:, :, None]
    planar = planar & token_valid[:, :, None]
    pred_values = _token_values(output.torsion_updates, layout, "torsion_updates")
    pred_pad = pred_values.new_zeros((layout.batch, max_length, pred_values.shape[1], 20, 2))
    pred_pad[layout.batch_index, layout.local] = pred_values
    pred = pred_pad.permute(2, 0, 1, 3, 4)
    num_predictions = pred.shape[0]
    lnat = torch.sqrt(torch.square(pred).sum(dim=-1) + 1e-8)
    anorm = pred / lnat[..., None]
    loss_torsion_pair = torch.minimum(
        torch.square(anorm - native[None]).sum(dim=-1),
        torch.square(anorm - alt[None]).sum(dim=-1),
    )
    torsion_mask_float = torsion_mask[None].to(dtype=pred.dtype)
    planar_mask_float = planar[None].to(dtype=pred.dtype)
    mask_counts = torsion_mask.flatten(1).sum(1).to(pred.dtype)
    planar_counts = planar.flatten(1).sum(1).to(pred.dtype)
    eps = 1e-8
    loss_torsion = (loss_torsion_pair * torsion_mask_float).sum(dim=(0, 2, 3)) / (mask_counts * num_predictions + eps)
    l_norm = (torch.abs(lnat - 1.0) * torsion_mask_float).sum(dim=(0, 2, 3)) / (mask_counts * num_predictions + eps)
    l_planar = (torch.abs(pred[..., 0]) * planar_mask_float).sum(dim=(0, 2, 3)) / (
        planar_counts * num_predictions + eps
    )
    return _target_mean(loss_torsion + 0.02 * l_norm + 0.02 * l_planar)


def _apply_per_item(layout: _TokenLayout, fn: Any) -> Tensor:
    r"""Apply one shared per-item tensor operation over packed token offsets and average targets."""
    values = []
    for start, stop in zip(layout.offsets[:-1].tolist(), layout.offsets[1:].tolist(), strict=True):
        values.append(fn(start, stop))
    return torch.stack(values).mean()


def _lennard_jones_term(
    output: RosettaFoldNAOutput,
    layout: _TokenLayout,
    sequence_packed: Tensor,
    model: RosettaFoldNAModel,
) -> Tensor:
    coordinates = _token_values(output.coordinates, layout, "coordinates")
    track = model.track

    def energy(start: int, stop: int) -> Tensor:
        return lennard_jones_energy(
            sequence_packed[start:stop],
            coordinates[start:stop],
            track.all_atom_mask,
            track.lennard_jones_parameters,
            track.lennard_jones_correction_parameters,
            track.num_bonds,
            linear_fraction=model.config.lennard_jones_linear_fraction,
            training=True,
        )

    return _apply_per_item(layout, energy)


def _hydrogen_bond_term(
    output: RosettaFoldNAOutput,
    layout: _TokenLayout,
    sequence_packed: Tensor,
    model: RosettaFoldNAModel,
) -> Tensor:
    coordinates = _token_values(output.coordinates, layout, "coordinates")
    track = model.track

    def energy(start: int, stop: int) -> Tensor:
        return hydrogen_bond_energy(
            sequence_packed[start:stop],
            coordinates[start:stop],
            track.all_atom_mask,
            track.hbtypes,
            track.hbbaseatoms,
            track.hbpolys,
        )

    return _apply_per_item(layout, energy)


def _geometry_term(
    output: RosettaFoldNAOutput,
    layout: _TokenLayout,
    sequence_packed: Tensor,
    residue_index_packed: Tensor,
) -> Tensor:
    coordinates = _token_values(output.coordinates, layout, "coordinates")

    def energy(start: int, stop: int) -> Tensor:
        return backbone_bond_geometry_loss(
            sequence_packed[start:stop],
            residue_index_packed[start:stop].unsqueeze(0),
            coordinates[start:stop].unsqueeze(0),
        )

    return _apply_per_item(layout, energy)


def _rosettafoldna_loss(
    model: RosettaFoldNAModel,
    output: RosettaFoldNAOutput,
    input: RosettaFoldNAInput,
    target: RosettaFoldNAStructureTarget,
) -> Tensor:
    r"""Compute the released RoseTTAFold2NA multitask training objective."""
    device = output.coordinates.device
    dtype = output.coordinates.dtype
    layout = _token_layout(output.coordinates)
    target_layout = _token_layout(target.coordinates)
    target_coordinates = _token_values(target.coordinates, target_layout, "coordinates").to(device=device, dtype=dtype)
    coordinate_mask = _token_values(target.coordinate_mask, target_layout, "coordinate_mask").to(device=device).bool()
    token_mask = _token_values(target.token_mask, target_layout, "token_mask").to(device=device).bool()
    sequence_packed = _token_values(output.masked_token_targets, layout, "targets").to(device=device, dtype=torch.long)
    residue_index = _token_values(input.residue_index, layout, "residue_index").to(device=device, dtype=torch.long)
    same_chain_flat = _pair_scalar(input.same_chain_indicator, layout).to(device=device).bool()

    pair_batch, _pair_offsets, local_i, local_j, source, destination, total_pairs = layout.pair_layout()
    backbone_mask = coordinate_mask[:, :3].all(dim=-1) & token_mask
    pair_mask_flat = backbone_mask[source] & backbone_mask[destination]
    pair_mask_dense = _pad_pairs(layout, pair_mask_flat.to(dtype=dtype))
    same_chain_dense = _pad_pairs(layout, same_chain_flat.to(dtype=torch.long))
    true_backbone_dense = _pad_tokens(layout, target_coordinates[:, :3, :])

    masked_token = _masked_token_loss(output, layout)
    c6d = _c6d_term(output, layout, true_backbone_dense, same_chain_dense, pair_mask_dense)

    pred_frames = _token_values(output.frame_updates, layout, "frame_updates")
    pred_frames_pad = _pad_tokens(layout, pred_frames)  # (B, L, S, 3, 3)
    pred_frames_dense = pred_frames_pad.permute(2, 0, 1, 3, 4)
    pae_flat = _pair_values(output.pae_logits, layout).to(device=device, dtype=dtype)
    pae_dense = _pad_pairs(layout, pae_flat).permute(0, 3, 1, 2)
    sequence_dense = _pad_tokens(layout, sequence_packed)
    structure, pair_error = _structure_terms(
        sequence_dense,
        pred_frames_dense,
        true_backbone_dense,
        pae_dense,
        pair_mask_dense,
        same_chain_dense,
    )

    allatom_fape = _allatom_fape_term(
        sequence_packed,
        layout,
        predicted_coordinates := _token_values(output.coordinates, layout, "coordinates"),
        target_coordinates,
        coordinate_mask,
    )

    lddt_logits = _token_values(output.lddt_logits, layout, "lddt_logits").to(device=device, dtype=dtype)
    lddt = _allatom_lddt_term(
        layout,
        predicted_coordinates,
        target_coordinates,
        lddt_logits,
        residue_index,
        coordinate_mask,
        pair_mask_dense,
        same_chain_dense,
    )

    torsions = _torsion_term(model, output, layout, sequence_packed, target_coordinates, coordinate_mask)
    lennard_jones_energy = _lennard_jones_term(output, layout, sequence_packed, model)
    hydrogen_bond_energy = _hydrogen_bond_term(output, layout, sequence_packed, model)
    geometry_energy = _geometry_term(output, layout, sequence_packed, residue_index)

    weights = _LOSS_WEIGHTS
    return (
        weights["masked_token"] * masked_token
        + weights["c6d"] * c6d
        + weights["structure"] * (structure + allatom_fape)
        + weights["pair_error"] * pair_error
        + weights["torsion"] * torsions
        + weights["lddt"] * lddt
        + weights["lennard_jones"] * lennard_jones_energy
        + weights["hydrogen_bond"] * hydrogen_bond_energy
        + weights["bond_geometry"] * geometry_energy
    )


def rosettafoldna_criterion(model: Any, processor: Any) -> Callable[[Any, Any], Tensor]:
    r"""Build the RoseTTAFold2NA multitask training criterion."""
    del processor

    def criterion(output: RosettaFoldNAOutput, target: Any) -> Tensor:
        if isinstance(target, dict) and "input" in target and "target" in target:
            input = cast(RosettaFoldNAInput, target["input"])
            truth = cast(RosettaFoldNAStructureTarget, target["target"])
        else:
            raise ValueError("RoseTTAFold2NA training target must contain input and target structure")
        return _rosettafoldna_loss(model, output, input, truth)

    return criterion


TRAINING = TrainingSpec(collate_rosettafoldna, rosettafoldna_criterion, find_unused_parameters=True)
