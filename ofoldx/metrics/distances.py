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

r"""Exact boundary-refined distance comparisons for strict lDDT thresholds."""

from __future__ import annotations

from fractions import Fraction

import torch
from torch import Tensor

LDDT_THRESHOLDS = (0.5, 1.0, 2.0, 4.0)


def strict_contacts(source: Tensor, target: Tensor, distances: Tensor, cutoff: float | Tensor) -> Tensor:
    r"""Classify finite reference pairs strictly within a scalar or broadcast cutoff."""
    if isinstance(cutoff, Tensor):
        radius = cutoff.to(device=distances.device)
    else:
        if not 0 < cutoff < float("inf"):
            return distances < cutoff
        radius = distances.new_tensor(cutoff, dtype=torch.float64)
    contacts = distances < radius
    near = radius.isfinite() & (radius > 0) & _near_contact_cutoff(distances, radius)
    _refine_strict_contacts(source, target, contacts, near, radius.expand_as(contacts))
    return contacts


def strict_distance_error_counts(
    predicted_source: Tensor,
    reference_source: Tensor,
    predicted_target: Tensor,
    reference_target: Tensor,
    predicted_distance: Tensor,
    reference_distance: Tensor,
    contacts: Tensor,
) -> Tensor:
    r"""Count preserved strict lDDT thresholds over the requested pairs."""
    error, contacts = torch.broadcast_tensors((predicted_distance - reference_distance).abs(), contacts)
    band = (8 * torch.finfo(error.dtype).eps) * (predicted_distance + reference_distance)
    eligible = contacts & torch.isfinite(error)
    counts = torch.zeros_like(eligible, dtype=torch.int8)
    near = torch.zeros_like(eligible)
    for threshold in LDDT_THRESHOLDS:
        counts += error < threshold
        near |= (error - threshold).abs() <= band
    _refine_distance_errors(
        predicted_source,
        reference_source,
        predicted_target,
        reference_target,
        counts,
        near & eligible,
    )
    return counts.masked_fill(~contacts, 0)


def move_vmap_batch(tensor: Tensor, axis: int | None, ndim: int) -> Tensor:
    r"""Put the mapped axis first and align the remaining broadcast dimensions."""
    value = tensor.unsqueeze(0) if axis is None else tensor.movedim(axis, 0)
    return value.reshape(value.shape[:1] + (1,) * (ndim - value.ndim) + value.shape[1:])


def _near_contact_cutoff(distances: Tensor, radius: Tensor) -> Tensor:
    r"""Identify rounded norms whose relation to the cutoff needs an exact comparison."""
    band = (8 * torch.finfo(distances.dtype).eps) * radius
    return (distances - radius).abs() <= band


def _exact_squared_distance(left: list[float], right: list[float]) -> Fraction:
    r"""Measure a squared distance using the exact values of the stored coordinates."""
    return sum(((Fraction(x) - Fraction(y)) ** 2 for x, y in zip(left, right, strict=True)), Fraction(0))


@torch.library.custom_op(
    "ofoldx::_refine_strict_contacts", mutates_args=("contacts",), tags=(torch.Tag.cudagraph_unsafe,)
)
def _refine_strict_contacts(source: Tensor, target: Tensor, contacts: Tensor, near: Tensor, radius: Tensor) -> None:
    r"""Reclassify the pairs near the cutoff using exact coordinate arithmetic."""
    indices = near.nonzero(as_tuple=True)
    if indices[0].numel():
        left = source.unsqueeze(-2).expand(*near.shape, 3)[indices]
        right = target.unsqueeze(-3).expand(*near.shape, 3)[indices]
        cutoffs = radius[indices].tolist()
        exact = [
            _exact_squared_distance(a, b) < Fraction(cutoff) ** 2
            for a, b, cutoff in zip(left.tolist(), right.tolist(), cutoffs, strict=True)
        ]
        contacts[indices] = torch.tensor(exact, dtype=torch.bool, device=contacts.device)


@torch.library.register_fake(_refine_strict_contacts)
def _fake_refine_strict_contacts(
    source: Tensor, target: Tensor, contacts: Tensor, near: Tensor, radius: Tensor
) -> None:
    return None


@_refine_strict_contacts.register_vmap
def _vmap_refine_strict_contacts(
    info: object,
    in_dims: tuple[int | None, ...],
    source: Tensor,
    target: Tensor,
    contacts: Tensor,
    near: Tensor,
    radius: Tensor,
) -> tuple[None, None]:
    contact_axis = in_dims[2]
    assert contact_axis is not None
    contacts = contacts.movedim(contact_axis, 0)
    _refine_strict_contacts(
        move_vmap_batch(source, in_dims[0], contacts.ndim),
        move_vmap_batch(target, in_dims[1], contacts.ndim),
        contacts,
        move_vmap_batch(near, in_dims[3], contacts.ndim),
        move_vmap_batch(radius, in_dims[4], contacts.ndim).expand_as(contacts),
    )
    return None, None


@torch.library.custom_op(
    "ofoldx::_refine_distance_errors", mutates_args=("counts",), tags=(torch.Tag.cudagraph_unsafe,)
)
def _refine_distance_errors(
    predicted_source: Tensor,
    reference_source: Tensor,
    predicted_target: Tensor,
    reference_target: Tensor,
    counts: Tensor,
    near: Tensor,
) -> None:
    r"""Resolve strict distance differences with exact squared-distance comparisons."""
    indices = near.nonzero(as_tuple=True)
    if indices[0].numel():
        coordinates = torch.broadcast_tensors(
            predicted_source.unsqueeze(-2),
            reference_source.unsqueeze(-2),
            predicted_target.unsqueeze(-3),
            reference_target.unsqueeze(-3),
        )
        rows = torch.stack([value.expand(*near.shape, 3)[indices] for value in coordinates], dim=1).tolist()
        squared_thresholds = tuple(Fraction(threshold) ** 2 for threshold in LDDT_THRESHOLDS)
        exact = []
        for pred_receptor, ref_receptor, pred_ligand, ref_ligand in rows:
            native = _exact_squared_distance(ref_receptor, ref_ligand)
            model = _exact_squared_distance(pred_receptor, pred_ligand)
            product = 4 * native * model
            # Compare A + B - t² to 2√(AB). Only square a nonnegative left side.
            gaps = (native + model - threshold for threshold in squared_thresholds)
            exact.append(sum(gap < 0 or gap * gap < product for gap in gaps))
        counts[indices] = torch.tensor(exact, dtype=counts.dtype, device=counts.device)


@torch.library.register_fake(_refine_distance_errors)
def _fake_refine_distance_errors(
    predicted_source: Tensor,
    reference_source: Tensor,
    predicted_target: Tensor,
    reference_target: Tensor,
    counts: Tensor,
    near: Tensor,
) -> None:
    return None


@_refine_distance_errors.register_vmap
def _vmap_refine_distance_errors(
    info: object,
    in_dims: tuple[int | None, ...],
    predicted_source: Tensor,
    reference_source: Tensor,
    predicted_target: Tensor,
    reference_target: Tensor,
    counts: Tensor,
    near: Tensor,
) -> tuple[None, None]:
    count_axis = in_dims[4]
    assert count_axis is not None
    counts = counts.movedim(count_axis, 0)
    _refine_distance_errors(
        move_vmap_batch(predicted_source, in_dims[0], counts.ndim),
        move_vmap_batch(reference_source, in_dims[1], counts.ndim),
        move_vmap_batch(predicted_target, in_dims[2], counts.ndim),
        move_vmap_batch(reference_target, in_dims[3], counts.ndim),
        counts,
        move_vmap_batch(near, in_dims[5], counts.ndim),
    )
    return None, None
