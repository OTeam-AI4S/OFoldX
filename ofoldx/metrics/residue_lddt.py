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

r"""Residue-aware and symmetry-aware tensor lDDT."""

from __future__ import annotations

from contextlib import suppress
from math import prod
from typing import cast

import torch
from torch import Tensor

from .._oops import MissingOopsKernel, OOpsUnsupportedError, oops_kernel
from ..modules.functional import pairwise_distance
from ._coordinates import check_correspondence, compact_labels, prepare_coordinates

_LDDT_THRESHOLDS = (0.5, 1.0, 2.0, 4.0)
_oops_residue_lddt_counts = oops_kernel("residue_lddt_counts")


def _lddt_distances(source: Tensor, target: Tensor, cutoff: float) -> Tensor:
    band, shift = (500, 600) if source.dtype == torch.float64 else (60, 96)
    if not (cutoff < 2.0**-band or cutoff > 2.0**band):
        return pairwise_distance(source, target)

    # Match OOps's distance rounding while avoiding overflow or underflow in the squared norm.
    delta = source.unsqueeze(-2) - target.unsqueeze(-3)
    magnitude = delta.abs().amax(dim=-1)
    small = (magnitude > 0) & (magnitude < 2.0**-band)
    large = (magnitude > 2.0**band) & torch.isfinite(magnitude)
    up, down = (magnitude.new_tensor(2.0**exponent) for exponent in (shift, -shift))
    scale = torch.where(small, up, torch.where(large, down, 1.0))
    dx, dy, dz = (delta * scale.unsqueeze(-1)).unbind(dim=-1)
    distance = ((dx.square() + dz.square()) + dy.square()).sqrt()
    return distance * torch.where(small, down, torch.where(large, up, 1.0))


def _preserved(error: Tensor, contacts: Tensor) -> Tensor:
    count = error.new_zeros(error.shape[:-1], dtype=torch.int64)
    for tolerance in _LDDT_THRESHOLDS:
        count += ((error <= tolerance) & contacts).sum(dim=-1)
    return count


def _shared_observations(value: Tensor, observation_dims: int) -> Tensor | None:
    batch_dims = value.ndim - observation_dims
    if batch_dims < 0 or any(
        value.size(axis) == 0 or (value.size(axis) != 1 and value.stride(axis) != 0) for axis in range(batch_dims)
    ):
        return None
    return value[(0,) * batch_dims]


def _crop_scope(
    reference: Tensor, predicted: Tensor, residue_index: Tensor, scope: Tensor, pairs: Tensor | None
) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
    selected = scope.nonzero(as_tuple=True)[0]
    if pairs is not None:
        positions = torch.full((scope.numel(),), -1, dtype=torch.long, device=scope.device)
        positions[selected] = torch.arange(selected.numel(), device=scope.device)
        remapped = positions[pairs]
        pairs = remapped[(remapped >= 0).all(dim=-1)]
    return (
        reference.index_select(-2, selected),
        predicted.index_select(-2, selected),
        residue_index.index_select(0, selected),
        pairs,
    )


def _resolve_symmetry(
    reference: Tensor,
    predicted: Tensor,
    residue_index: Tensor,
    pairs: Tensor,
    cutoff: float,
    scope: Tensor | None,
) -> Tensor:
    n_atoms = reference.shape[-2]
    batch = torch.broadcast_shapes(reference.shape[:-2], predicted.shape[:-2])
    # Each residue's competing orientation is evaluated only against atoms that have fixed names.
    unordered = pairs.flatten()
    if scope is None:
        symmetric = torch.zeros(n_atoms, dtype=torch.bool, device=reference.device)
        symmetric[unordered] = True
        eligible = None
    else:
        # A symmetry pair crossing the selected scope is absent from a cropped
        # pocket. Its selected endpoint is instead an atom with a fixed name.
        eligible = scope[..., pairs].all(dim=-1).repeat_interleave(2, dim=-1)
        symmetric = torch.zeros_like(scope)
        symmetric[..., unordered] = eligible
    opposite = pairs.flip(-1).flatten()
    advantage = torch.zeros((*batch, n_atoms), dtype=torch.int64, device=reference.device)
    pairs_per_block = max(1, 1_000_000 // (2 * n_atoms * prod(batch)))
    for start in range(0, len(pairs), pairs_per_block):
        chunk = pairs[start : start + pairs_per_block]
        selected = chunk.flatten()
        target_distance = _lddt_distances(reference.index_select(-2, selected), reference, cutoff)
        contacts = (
            (target_distance < cutoff)
            & ~symmetric.unsqueeze(-2)
            & (residue_index[selected, None] != residue_index[None, :])
        )
        distance = _lddt_distances(predicted.index_select(-2, selected), predicted, cutoff)
        switched_distance = distance.unflatten(-2, (len(chunk), 2)).flip(-2).flatten(-3, -2)
        first = (distance - target_distance).abs()
        second = (switched_distance - target_distance).abs()
        change = _preserved(second, contacts) - _preserved(first, contacts)
        if eligible is not None:
            change = change.masked_fill(~eligible[..., 2 * start : 2 * start + len(selected)], 0)
        groups = residue_index[selected].expand_as(change)
        advantage.scatter_add_(-1, groups, change)
    # Missing model positions earn zero in either assignment, while their
    # observed partners can still determine which orientation is better.
    flip = advantage[..., residue_index[unordered]] > 0
    if eligible is not None:
        flip = flip & eligible
    result = predicted.expand(*batch, n_atoms, 3).clone()
    result[..., unordered, :] = torch.where(flip[..., None], predicted[..., opposite, :], predicted[..., unordered, :])
    return result


def _prepare_lddt_inputs(
    reference: Tensor,
    predicted: Tensor,
    residue_index: Tensor,
    *,
    atom_mask: Tensor | None,
    symmetry_pairs: Tensor | None,
    cutoff: float,
) -> tuple[Tensor, Tensor, Tensor, torch.Size]:
    # Keep the requested batch axes without materializing copies of a shared
    # reference during dtype conversion.
    reference_batch = reference.shape[:-2]
    shared_reference = _shared_observations(reference, 2)
    if shared_reference is not None:
        reference = shared_reference
    reference, predicted = prepare_coordinates(reference, predicted)
    check_correspondence(reference, predicted)
    n_atoms = reference.shape[-2]
    if residue_index.shape != (n_atoms,) or residue_index.is_floating_point() or residue_index.is_complex():
        raise ValueError("lDDT requires one integer residue index per atom")
    mask_shape = () if atom_mask is None else atom_mask.shape[:-1]
    batch = torch.broadcast_shapes(reference_batch, predicted.shape[:-2], mask_shape)
    if atom_mask is not None:
        atom_mask = atom_mask.expand(*mask_shape, n_atoms)
    if not n_atoms or not prod(batch):
        return reference, predicted, residue_index, batch

    residue_index = residue_index.to(device=reference.device)
    if symmetry_pairs is not None and symmetry_pairs.numel():
        paired_indices = symmetry_pairs.ndim == 2 and symmetry_pairs.shape[-1] == 2
        if not paired_indices or symmetry_pairs.dtype not in (torch.int32, torch.int64):
            raise ValueError("lDDT symmetry pairs must be integer indices with shape [S, 2]")
        symmetry_pairs = symmetry_pairs.to(device=reference.device, dtype=torch.long)
    else:
        symmetry_pairs = None
    if atom_mask is not None:
        shared_scope = _shared_observations(atom_mask, 1)
        atom_mask = (atom_mask if shared_scope is None else shared_scope).to(device=reference.device, dtype=torch.bool)
        if shared_scope is not None and not torch.compiler.is_compiling():
            reference, predicted, residue_index, symmetry_pairs = _crop_scope(
                reference, predicted, residue_index, atom_mask, symmetry_pairs
            )
            atom_mask = None
        else:
            # A mask can describe the same observations without changing shapes.
            reference = reference.masked_fill(~atom_mask.unsqueeze(-1), torch.nan)
    if symmetry_pairs is not None and symmetry_pairs.numel():
        residue_index = compact_labels(residue_index)
        predicted = _resolve_symmetry(reference, predicted, residue_index, symmetry_pairs, cutoff, atom_mask)
    return reference, predicted, residue_index, batch


def _count_lddt_contacts(
    reference: Tensor,
    predicted: Tensor,
    residue_index: Tensor,
    cutoff: float,
    batch: torch.Size,
) -> tuple[Tensor, Tensor]:
    n_atoms = reference.shape[-2]
    frames = prod(batch)
    if (
        reference.ndim == 2
        and reference.is_cuda
        and n_atoms >= 512
        and frames > 1
        and not isinstance(_oops_residue_lddt_counts, MissingOopsKernel)
    ):
        with suppress(OOpsUnsupportedError):
            return cast(
                tuple[Tensor, Tensor],
                _oops_residue_lddt_counts(
                    reference,
                    predicted.expand(*batch, n_atoms, 3),
                    residue_index.long(),
                    cutoff=float(cutoff),
                ),
            )

    count = torch.zeros(batch, device=predicted.device, dtype=torch.int64)
    denominator = torch.zeros(reference.shape[:-2], device=predicted.device, dtype=torch.int64)
    block = max(1, 1_000_000 // (n_atoms * frames))
    for start in range(0, n_atoms, block):
        end = start + block
        target_distance = _lddt_distances(reference[..., start:end, :], reference, cutoff)
        contacts = (target_distance < cutoff) & (residue_index[start:end, None] != residue_index[None, :])
        distance = _lddt_distances(predicted[..., start:end, :], predicted, cutoff)
        count += _preserved((distance - target_distance).abs(), contacts).sum(dim=-1)
        denominator += contacts.sum(dim=(-2, -1))
    return count, denominator


def residue_lddt_from_coordinates(
    reference: Tensor,
    predicted: Tensor,
    residue_index: Tensor,
    *,
    atom_mask: Tensor | None = None,
    symmetry_pairs: Tensor | None = None,
    cutoff: float = 15.0,
) -> Tensor:
    """Calculate batched reference-only lDDT across different residues on the inputs' device.

    Coordinates have matching atom axes [..., N, 3] with broadcastable leading
    dimensions. An optional atom mask broadcasts across the atom and batch axes;
    a pair of atoms enters the reference scope only when both are selected.
    Nonfinite reference atoms do not enter the denominator. Missing prediction
    atoms contribute no preserved contacts. Reference distances
    must be strictly below the cutoff. Distance errors at 0.5, 1, 2 and 4 Å
    are included at equality. The residue index is an integer label per atom.
    Optional disjoint pairs [S, 2] wholly within the selected scope can be
    swapped together within a residue by maximizing preserved contacts to
    atoms with fixed names, even when only one side of a pair is observed.
    OOps can accelerate large CUDA batches that share one reference.
    """
    reference, predicted, residue_index, batch = _prepare_lddt_inputs(
        reference, predicted, residue_index, atom_mask=atom_mask, symmetry_pairs=symmetry_pairs, cutoff=cutoff
    )
    if not reference.shape[-2] or not prod(batch):
        return reference.new_full(batch, float("nan"))
    count, denominator = _count_lddt_contacts(reference, predicted, residue_index, cutoff, batch)
    return count.to(reference.dtype) / (len(_LDDT_THRESHOLDS) * denominator)
