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

from ...modules.functional import pairwise_distance
from ..coordinates import check_correspondence, coordinate_dtype, prepare_coordinates
from ..distances import LDDT_THRESHOLDS, strict_contacts, strict_distance_error_counts

_INTEGER_DISTANCE_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)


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
    atom correspondence and any additional pair exclusions. Comparisons near a
    threshold are resolved from the coordinates. Empty pair domains return ``NaN``.
    Scores use ``float64`` if either input is ``float64``, and ``float32``
    otherwise. Pair distances are dense, with quadratic memory in ``N``.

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
    if isinstance(cutoff, Tensor):
        cutoff = cutoff.to(device=device)
    if pair_mask is not None:
        pair_mask = pair_mask.to(device=device, dtype=torch.bool)

    predicted_distance = pairwise_distance(predicted)
    reference_distance = pairwise_distance(reference)
    diagonal = torch.eye(reference.shape[-2], dtype=torch.bool, device=device)
    selected = strict_contacts(reference, reference, reference_distance, cutoff) & ~diagonal
    if pair_mask is not None:
        selected = selected & pair_mask
    counts = strict_distance_error_counts(
        predicted, reference, predicted, reference, predicted_distance, reference_distance, selected
    )
    denominator = selected.sum(dim=(-2, -1)) * len(LDDT_THRESHOLDS)
    value = counts.sum(dim=(-2, -1)).to(reference) / denominator.clamp_min(1)
    return value.masked_fill(denominator == 0, float("nan")).to(dtype)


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
    0.5, 1, 2, and 4 Å distance-error comparisons. Empty domains report ``NaN``.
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
    score_dtype = torch.result_type(predicted_distance, reference_distance)
    if predicted_distance.dtype in _INTEGER_DISTANCE_DTYPES and reference_distance.dtype in _INTEGER_DISTANCE_DTYPES:
        predicted_wide = predicted_distance.to(torch.int64)
        reference_wide = reference_distance.to(torch.int64)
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
        # For nonnegative distances, FastTwoSum gives the sign of the
        # subtraction residual. Round down before the strict comparisons
        # against the four exactly representable thresholds.
        rounded_up = torch.maximum(predicted_distance, reference_distance) - distance_error < torch.minimum(
            predicted_distance, reference_distance
        )
        distance_error = torch.nextafter(distance_error, torch.where(rounded_up, 0.0, distance_error))
    score = 0.25 * (
        (distance_error < 0.5).to(distance_error)
        + (distance_error < 1.0).to(distance_error)
        + (distance_error < 2.0).to(distance_error)
        + (distance_error < 4.0).to(distance_error)
    )
    if score_dtype.is_floating_point:
        score = score.to(score_dtype)
    score, selected = torch.broadcast_tensors(score, pair_mask.bool())
    count = selected.sum(dim=dim)
    accumulation_dtype = torch.float32 if score.dtype in (torch.float16, torch.bfloat16) else score.dtype
    value = score.masked_fill(~selected, 0).sum(dim=dim, dtype=accumulation_dtype) / count.clamp_min(1)
    value = value.to(score.dtype)
    return torch.where(count > 0, value, value.new_full((), float("nan")))
