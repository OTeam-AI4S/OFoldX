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

r"""Atom-level coordinate lDDT and precomputed distance-matrix lDDT."""

from __future__ import annotations

import torch
from torch import Tensor

from ...functions import pairwise_distance
from ..coordinates import check_correspondence, coordinate_dtype, prepare_coordinates
from ..distances import LDDT_THRESHOLDS, strict_contacts, strict_distance_error_counts

_INTEGER_DISTANCE_DTYPES = (
    torch.uint8,
    torch.uint16,
    torch.uint32,
    torch.uint64,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)


def lddt(
    predicted: Tensor,
    reference: Tensor,
    *,
    pair_mask: Tensor | None = None,
    cutoff: float | Tensor = 15.0,
) -> Tensor:
    r"""
    Return lDDT for batches of already corresponding Cartesian coordinates.

    Inputs have shape ``[..., N, 3]`` on the same device and broadcast over batch
    dimensions. The optional mask and cutoff broadcast over ``[..., N, N]`` and
    may be supplied on the CPU. The score includes pairs strictly below the
    reference cutoff in angstroms, with the diagonal removed. Callers supply the
    atom correspondence and any additional pair exclusions. Distance errors must
    be strictly below each threshold. Empty pair domains return ``NaN``.
    Floating-point inputs use the promoted coordinate dtype for pair distances
    and their differences. Scores use the promoted floating coordinate dtype
    (``float32`` for integer-only coordinates). Pair distances are dense, with quadratic memory in ``N``.

    Examples:
        >>> import torch
        >>> from ofoldx.metrics import lddt
        >>> coords = torch.tensor([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 4.0, 0.0]])
        >>> lddt(coords + 5.0, coords).item()
        1.0
    """
    dtype = coordinate_dtype(predicted, reference)
    predicted, reference = prepare_coordinates(predicted, reference)
    check_correspondence(predicted, reference)
    device = reference.device
    if pair_mask is not None:
        pair_mask = pair_mask.to(device=device, dtype=torch.bool)

    predicted_distance = pairwise_distance(predicted)
    reference_distance = pairwise_distance(reference)
    diagonal = torch.eye(reference.shape[-2], dtype=torch.bool, device=device)
    selected = strict_contacts(reference_distance, cutoff) & ~diagonal
    if pair_mask is not None:
        selected = selected & pair_mask
    counts = strict_distance_error_counts(predicted_distance, reference_distance, selected)
    accumulation_dtype = torch.promote_types(dtype, torch.float32)
    denominator = selected.sum(dim=(-2, -1)) * len(LDDT_THRESHOLDS)
    return (counts.sum(dim=(-2, -1)).to(accumulation_dtype) / denominator).to(dtype)


def distance_lddt(
    predicted_distance: Tensor,
    reference_distance: Tensor,
    pair_mask: Tensor,
    *,
    dim: int | tuple[int, ...] = (-2, -1),
) -> Tensor:
    r"""
    Return hard-threshold lDDT over a supplied pair distance observation domain.

    Distances and the boolean ``pair_mask`` broadcast, including rectangular query
    and reference axes. Callers construct neighborhoods and exclude self-pairs
    before this reduction. Each selected pair contributes the mean of strict
    0.5, 1, 2, and 4 Å distance-error comparisons. For floating-point inputs,
    the comparisons use the result of native tensor subtraction. Empty domains report ``NaN``.
    ``float16`` and ``bfloat16`` scores accumulate in ``float32`` and return in
    the promoted score dtype. Mixed integer and floating distances are compared in
    ``float64`` before the score is cast to the floating result dtype.

    Examples:
        >>> import torch
        >>> from ofoldx.metrics import distance_lddt
        >>> pred = torch.tensor([[0.0, 3.75], [3.75, 0.0]])
        >>> ref = torch.tensor([[0.0, 3.0], [3.0, 0.0]])
        >>> mask = torch.tensor([[False, True], [True, False]])
        >>> distance_lddt(pred, ref, mask).item()
        0.75
    """
    score_dtype = coordinate_dtype(predicted_distance, reference_distance)
    if predicted_distance.dtype in _INTEGER_DISTANCE_DTYPES and reference_distance.dtype in _INTEGER_DISTANCE_DTYPES:
        predicted_wide = predicted_distance.to(torch.int64)
        reference_wide = reference_distance.to(torch.int64)
        if torch.uint64 in (predicted_distance.dtype, reference_distance.dtype):
            # Map both nonnegative distances to the same signed ordering.
            sign_bit = -1 << 63
            predicted_wide = predicted_wide ^ sign_bit
            reference_wide = reference_wide ^ sign_bit
        smaller = torch.minimum(predicted_wide, reference_wide)
        larger = torch.maximum(predicted_wide, reference_wide)
        # Every difference of 4 Å or more has the same score. Limit the
        # subtraction's range so it remains exact even for int64 inputs.
        ceiling = smaller.clamp_max(torch.iinfo(torch.int64).max - 4) + 4
        distance_error = torch.minimum(larger, ceiling) - smaller
    else:
        if predicted_distance.is_floating_point() != reference_distance.is_floating_point():
            predicted_distance = predicted_distance.double()
            reference_distance = reference_distance.double()
        distance_error = (predicted_distance - reference_distance).abs()
    score = 0.25 * (
        (distance_error < 0.5).to(distance_error)
        + (distance_error < 1.0).to(distance_error)
        + (distance_error < 2.0).to(distance_error)
        + (distance_error < 4.0).to(distance_error)
    )
    score, selected = torch.broadcast_tensors(score, pair_mask.bool())
    accumulation_dtype = torch.promote_types(score_dtype, torch.float32)
    total = score.masked_fill(~selected, 0).sum(dim=dim, dtype=accumulation_dtype)
    return (total / selected.sum(dim=dim)).to(score_dtype)
