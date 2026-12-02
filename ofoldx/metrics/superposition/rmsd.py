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

r"""Weighted Kabsch coordinate superposition and subset RMSD."""

from __future__ import annotations

import torch
from torch import Tensor

from ..coordinates import check_correspondence, coordinate_dtype, prepare_coordinates
from .rigid import fit_resolves_measurement, fitted_coordinates, measured_rmsd, paired_observations


@torch.no_grad()
def aligned_rmsd(
    predicted: Tensor,
    reference: Tensor,
    *,
    align_mask: Tensor | None = None,
    measure_mask: Tensor | None = None,
    weights: Tensor | None = None,
    measure_weights: Tensor | None = None,
) -> Tensor:
    r"""
    Return RMSD after fitting a proper rigid transform to corresponding coordinates.

    Coordinates have shape ``[..., N, 3]`` and masks broadcast over ``[..., N]``.
    The alignment mask defaults to all atoms, and the measurement mask defaults
    to the alignment mask. Nonnegative weights broadcast over the same axes.
    The alignment defaults to unit weights, and measurement weights default to
    the alignment weights before masking. Zero weight excludes a point. Empty
    selections and nonfinite selected coordinates return ``NaN``. A separate
    measurement is undefined if optimal fits disagree on its RMSD. Scores stay
    on the input device and use the promoted floating coordinate dtype
    (``float32`` for integer-only coordinates), even under autocast.

    Examples:
        >>> import torch
        >>> from ofoldx.metrics import aligned_rmsd
        >>> reference = torch.tensor([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
        >>> predicted = reference + torch.tensor([5.0, -3.0, 1.0])
        >>> round(abs(aligned_rmsd(predicted, reference).item()), 6)
        0.0
    """
    dtype = coordinate_dtype(predicted, reference)
    predicted, reference = prepare_coordinates(predicted, reference)
    check_correspondence(predicted, reference)
    if align_mask is not None:
        align_mask = align_mask.to(device=reference.device, dtype=torch.bool)
    if measure_mask is not None:
        measure_mask = measure_mask.to(device=reference.device, dtype=torch.bool)
    return aligned_rmsd_prepared(
        predicted,
        reference,
        align_mask=align_mask,
        measure_mask=measure_mask,
        weights=weights,
        measure_weights=measure_weights,
    ).to(dtype)


def aligned_rmsd_prepared(
    predicted: Tensor,
    reference: Tensor,
    *,
    align_mask: Tensor | None = None,
    measure_mask: Tensor | None = None,
    weights: Tensor | None = None,
    measure_weights: Tensor | None = None,
    paired: Tensor | None = None,
) -> Tensor:
    r"""Fit and measure the selected pairs in one centered frame."""
    out_dtype = torch.promote_types(predicted.dtype, reference.dtype)
    svd_dtype = torch.promote_types(out_dtype, torch.float32)
    predicted = predicted.to(svd_dtype)
    reference = reference.to(svd_dtype)
    finite = paired_observations(predicted, reference) if paired is None else paired
    align = torch.ones_like(finite) if align_mask is None else align_mask
    measure = align if measure_mask is None else measure_mask
    separate_measure = measure_mask is not None or measure_weights is not None
    if measure_weights is None:
        measure_weights = weights
    fit_weight = align if weights is None else torch.where(align, weights.to(reference), 0)
    measure_weight = measure if measure_weights is None else torch.where(measure, measure_weights.to(reference), 0)
    finite, fit_weight, measure_weight = torch.broadcast_tensors(finite, fit_weight, measure_weight)
    selected = fit_weight > 0
    # Give the SVD finite inputs even for invalid batch items, which are masked in the result.
    fit = fit_weight.masked_fill(~finite, 0)
    aligned, centered = fitted_coordinates(predicted, reference, fit)
    score = measured_rmsd(aligned, centered, measure_weight, finite)
    valid_fit = selected.any(dim=-1) & (finite | ~selected).all(dim=-1)
    if separate_measure:
        resolved = fit_resolves_measurement(
            predicted, reference, fit.to(reference), measure_weight.masked_fill(~finite, 0).to(reference)
        )
        valid_fit = valid_fit & resolved
    return score.masked_fill(~valid_fit, float("nan")).to(out_dtype)
