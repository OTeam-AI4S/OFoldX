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

r"""QS and nucleic contact terms for assigning equivalent polymer chains."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from math import isqrt, prod

import torch
from torch import Tensor

from ...modules.functional import pairwise_distance
from ..coordinates import coordinate_dtype
from ..distances import LDDT_THRESHOLDS

_DISTANCE_PAIRS = 1_000_000
_QS_CONTACT_CUTOFF = 12.0


@torch.inference_mode()
def build_chain_contact_scores(
    predicted: Sequence[Tensor], references: Sequence[Tensor], *, nucleic: bool
) -> Callable[[Tensor], Tensor]:
    r"""
    Precompute chain contact terms for a batch of equivalent-chain assignments.

    Each reference chain has shape ``[N, 3]``. The matching predicted tensor has
    shape ``[B, O, N, 3]``, with one option axis per chain. The returned scorer
    takes ``[B, K, C]`` local option indices and returns ``[B, K]`` complex scores.
    Protein QS terms include all inter-chain contacts and normalize after
    aggregation. Nucleic scores use 30 Å reference contacts between distinct
    anchor atoms, including contacts within chains.
    """
    coord_dtype = coordinate_dtype(*predicted, *references)
    acc_dtype = torch.promote_types(coord_dtype, torch.float32)
    predicted = tuple(model.to(coord_dtype) for model in predicted)
    references = tuple(reference.to(coord_dtype) for reference in references)
    factors = []
    reference_contacts = references[0].new_zeros((), dtype=torch.int64)
    for left, (left_predicted, left_reference) in enumerate(zip(predicted, references, strict=True)):
        for right in range(left if nucleic else left + 1, len(references)):
            numerator, denominator = pair_contact_terms(
                left_predicted,
                predicted[right],
                left_reference,
                references[right],
                within_chain=left == right,
                nucleic=nucleic,
            )
            if nucleic:
                reference_contacts += denominator
            factors.append((left, right, numerator, None if nucleic else denominator))

    device = references[0].device

    @torch.inference_mode()
    def score(assignments: Tensor) -> Tensor:
        batch = torch.arange(assignments.shape[0], device=device)[:, None]
        numerator = torch.zeros(assignments.shape[:2], dtype=torch.int64 if nucleic else acc_dtype, device=device)
        denominator = torch.zeros_like(numerator)
        for left, right, matched, total in factors:
            key: tuple[Tensor, ...] = (batch, assignments[..., left])
            if left != right:
                key += (assignments[..., right],)
            numerator += matched[key]
            if total is not None:
                denominator += total[key]
        if nucleic:
            return (numerator.to(acc_dtype) / reference_contacts.clamp_min(1).to(acc_dtype)).to(coord_dtype)
        return (numerator / denominator.clamp_min(torch.finfo(acc_dtype).tiny)).to(coord_dtype)

    return score


def qs_contact_weights(distances: Tensor) -> Tensor:
    r"""Weight each QS contact by its separation."""
    weight = (-2 * ((distances - 5).clamp_min(0) / 4.28).square()).exp()
    return weight.masked_fill(~(distances < _QS_CONTACT_CUTOFF), 0)


def qs_terms(predicted_distances: Tensor, reference_distances: Tensor) -> tuple[Tensor, Tensor]:
    r"""Accumulate QS contact agreement numerator and weight denominator over distance matrices."""
    acc_dtype = torch.promote_types(
        torch.promote_types(predicted_distances.dtype, reference_distances.dtype),
        torch.float32,
    )
    predicted_distances = predicted_distances.nan_to_num(nan=torch.inf, posinf=torch.inf)
    reference_distances = reference_distances.nan_to_num(nan=torch.inf, posinf=torch.inf)
    shared = (predicted_distances < _QS_CONTACT_CUTOFF) & (reference_distances < _QS_CONTACT_CUTOFF)
    minimum = torch.minimum(predicted_distances, reference_distances)
    weight = qs_contact_weights(minimum)
    difference = (predicted_distances - reference_distances).abs().masked_fill(~shared, 0)
    numerator = (
        (weight * (1 - difference / _QS_CONTACT_CUTOFF)).masked_fill(~shared, 0).sum(dim=(-2, -1), dtype=acc_dtype)
    )
    return numerator, weight.sum(dim=(-2, -1), dtype=acc_dtype)


def pair_contact_terms(
    left_predicted: Tensor,
    right_predicted: Tensor,
    left_reference: Tensor,
    right_reference: Tensor,
    *,
    within_chain: bool,
    nucleic: bool,
) -> tuple[Tensor, Tensor]:
    r"""Tile pairwise chain distances into QS or 30 Å nucleic lDDT numerator and denominator terms."""
    if not within_chain:
        left_predicted, right_predicted = left_predicted.unsqueeze(2), right_predicted.unsqueeze(1)
    shape = torch.broadcast_shapes(left_predicted.shape[:-2], right_predicted.shape[:-2])
    coord_dtype = torch.promote_types(
        torch.promote_types(left_predicted.dtype, right_predicted.dtype),
        torch.promote_types(left_reference.dtype, right_reference.dtype),
    )
    dtype = torch.int64 if nucleic else torch.promote_types(coord_dtype, torch.float32)
    numerator = left_reference.new_zeros(shape, dtype=dtype)
    denominator = left_reference.new_zeros(() if nucleic else shape, dtype=dtype)
    if not len(left_reference) or not len(right_reference):
        return numerator, denominator

    # Bound the number of atom-pair distances across model batches and options.
    tile = max(1, _DISTANCE_PAIRS // max(1, prod(shape)))
    right_block = min(len(right_reference), max(isqrt(tile), tile // len(left_reference)))
    left_block = max(1, tile // right_block)
    right_axis = torch.arange(len(right_reference), device=right_reference.device)
    left_axis = torch.arange(len(left_reference), device=left_reference.device)
    for start in range(0, len(left_reference), left_block):
        end = min(start + left_block, len(left_reference))
        for offset in range(0, len(right_reference), right_block):
            stop = min(offset + right_block, len(right_reference))
            if within_chain and stop <= start + 1:
                continue
            predicted_distances = pairwise_distance(
                left_predicted[..., start:end, :], right_predicted[..., offset:stop, :]
            )
            reference_distances = pairwise_distance(left_reference[start:end], right_reference[offset:stop])
            if nucleic:
                contacts = reference_distances < 30.0
                if within_chain:
                    contacts &= left_axis[start:end, None] < right_axis[None, offset:stop]
                difference = (predicted_distances - reference_distances).abs()
                for threshold in LDDT_THRESHOLDS:
                    numerator += ((difference < threshold) & contacts).sum(dim=(-2, -1))
                denominator += len(LDDT_THRESHOLDS) * contacts.sum()
            else:
                matched, total = qs_terms(predicted_distances, reference_distances)
                numerator += matched
                denominator += total
    return numerator, denominator
