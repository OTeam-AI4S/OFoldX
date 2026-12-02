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

r"""Precision-safe rigid fitting, alignment moments, and observation domains."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import nullcontext
from typing import NamedTuple

import torch
from torch import Tensor

from ...modules.geometry import rigid_alignment_transform, rotate_vectors
from ..coordinates import check_correspondence, coordinate_dtype, prepare_coordinates

MAX_ALIGNMENT_FIT_POINTS = 262_144


class RigidFitMoments(NamedTuple):
    r"""Precomputed centered coordinates and pairwise products for fast fragment SVD fits."""

    predicted: Tensor
    reference: Tensor
    points: Tensor
    extent_squared: Tensor
    large_coordinates: Tensor

    @classmethod
    def from_coordinates(cls, predicted: Tensor, reference: Tensor, paired: Tensor) -> RigidFitMoments:
        r"""Prepare pairwise products once for these finite ``float64`` traces."""
        unpaired = ~paired.unsqueeze(-1)
        count = paired.sum(dim=-1, keepdim=True).clamp_min(1).unsqueeze(-1)
        predicted = predicted.masked_fill(unpaired, 0)
        reference = reference.masked_fill(unpaired, 0)
        large = torch.maximum(predicted.abs().amax(dim=(-2, -1)), reference.abs().amax(dim=(-2, -1))) > 100_000
        predicted = predicted.masked_fill(large[..., None, None], 0)
        reference = reference.masked_fill(large[..., None, None], 0)
        predicted = (predicted - predicted.sum(dim=-2, keepdim=True) / count).masked_fill(unpaired, 0)
        reference = (reference - reference.sum(dim=-2, keepdim=True) / count).masked_fill(unpaired, 0)
        extent = torch.maximum(predicted.abs().amax(dim=(-2, -1)), reference.abs().amax(dim=(-2, -1)))
        products = (reference.unsqueeze(-1) * predicted.unsqueeze(-2)).flatten(-2)
        return cls(predicted, reference, torch.cat((predicted, reference, products), dim=-1), extent.square(), large)

    def squared_distances(self, weights: Tensor) -> tuple[Tensor, Tensor]:
        r"""Fit broadcast fragment weights and flag numerically sensitive rotations."""
        count = weights.sum(dim=-1, keepdim=True).clamp_min(1)
        averages = (weights.to(self.points) @ self.points) / count
        predicted_center, reference_center, products = averages.split((3, 3, 9), dim=-1)
        covariance = products.unflatten(-1, (3, 3)) - reference_center.unsqueeze(-1) * predicted_center.unsqueeze(-2)
        left, singular, right = torch.linalg.svd(covariance)
        sign = _orientation(left) * _orientation(right)
        corrected = torch.cat((right[..., :2, :], right[..., 2:, :] * sign[..., None, None]), dim=-2)
        rotation = left @ corrected
        centered = self.predicted.unsqueeze(-3) - predicted_center.unsqueeze(-2)
        aligned = centered @ rotation.mT + reference_center.unsqueeze(-2)
        squared = (aligned - self.reference.unsqueeze(-3)).square().sum(dim=-1)

        # Moment subtraction is ill-conditioned when the fitted points have
        # little spread relative to the complete trace. The rotation is also
        # non-unique at a rank-one covariance or a tied reflection correction.
        tolerance = 1e-10 * self.extent_squared.unsqueeze(-1)
        uncertain = (singular[..., 1] <= tolerance) | ((sign < 0) & (singular[..., 1] - singular[..., 2] <= tolerance))
        return squared, uncertain


def paired_observations(predicted: Tensor, reference: Tensor) -> Tensor:
    r"""Select corresponding positions with finite coordinates on both sides."""
    return (torch.isfinite(predicted) & torch.isfinite(reference)).all(dim=-1)


def fit_is_resolved(predicted: Tensor, reference: Tensor, fit_mask: Tensor) -> Tensor:
    r"""Check whether the selected finite pairs determine a unique proper rotation."""
    with (
        torch.cuda.device(reference.device) if reference.is_cuda else nullcontext(),
        torch.autocast(reference.device.type, enabled=False),
    ):
        svd_dtype = torch.promote_types(torch.promote_types(predicted.dtype, reference.dtype), torch.float32)
        predicted = predicted.to(svd_dtype)
        reference = reference.to(svd_dtype)
        weights = fit_mask.to(reference)
        predicted = centered_coordinates(predicted, weights)
        reference = centered_coordinates(reference, weights)
        covariance = cross_covariance(predicted, reference, weights)
        largest, middle, smallest = torch.linalg.svdvals(covariance).unbind(dim=-1)
        tolerance = largest * (covariance.shape[-1] * torch.finfo(covariance.dtype).eps)
        orientation, _ = torch.linalg.slogdet(covariance)
        reflected = (smallest > tolerance) & (orientation < 0)
        # A reflected fit must reverse one singular direction.
        tied = middle - smallest <= tolerance
        return (middle > tolerance) & ~(reflected & tied)


def fit_resolves_measurement(
    predicted: Tensor, reference: Tensor, fit_weight: Tensor, measure_weight: Tensor, *, pointwise: bool = False
) -> Tensor:
    r"""Check squared-error invariance among optimal proper fits, per point if requested."""
    with (
        torch.cuda.device(reference.device) if reference.is_cuda else nullcontext(),
        torch.autocast(reference.device.type, enabled=False),
    ):
        svd_dtype = torch.promote_types(torch.promote_types(predicted.dtype, reference.dtype), torch.float32)
        predicted = predicted.to(svd_dtype)
        reference = reference.to(svd_dtype)
        fit_weight = fit_weight.to(svd_dtype)
        measure_weight = measure_weight.to(svd_dtype)
        predicted = centered_coordinates(predicted, fit_weight)
        reference = centered_coordinates(reference, fit_weight)
        fit = _quaternion_objective(cross_covariance(predicted, reference, fit_weight))
        measure = _quaternion_objective(cross_covariance(predicted, reference, measure_weight, pointwise=pointwise))
        eigenvalues, vectors = torch.linalg.eigh(fit)
        eps = 16 * torch.finfo(fit.dtype).eps
        # All unit quaternions in the largest eigenspace minimize the fit error.
        optimal = (eigenvalues[..., -1:] - eigenvalues) <= eps * eigenvalues.abs().amax(dim=-1, keepdim=True)
        if pointwise:
            optimal = optimal.unsqueeze(-2)
            vectors = vectors.unsqueeze(-3)
        measured = vectors.mT @ measure @ vectors
        diagonal = measured.diagonal(dim1=-2, dim2=-1)
        mean = diagonal.masked_fill(~optimal, 0).sum(dim=-1) / optimal.sum(dim=-1)
        restricted = measured - torch.diag_embed(mean.unsqueeze(-1).expand_as(diagonal))
        restricted = restricted.masked_fill(~(optimal.unsqueeze(-1) & optimal.unsqueeze(-2)), 0)
        # A symmetric quadratic form is constant on a unit sphere iff it is scalar there.
        resolved = restricted.abs().amax(dim=(-1, -2)) <= eps * measure.abs().amax(dim=(-1, -2))
        return resolved.all(dim=-1) if pointwise else resolved


def fitted_coordinates(
    predicted: Tensor,
    reference: Tensor,
    fit_weight: Tensor,
    *,
    predicted_points: Tensor | None = None,
    reference_points: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    r"""Return measured points in the common frame centered on the paired fit."""
    predicted_points = predicted if predicted_points is None else predicted_points
    reference_points = reference if reference_points is None else reference_points
    out_pred_dtype = predicted_points.dtype
    out_ref_dtype = reference_points.dtype
    with (
        torch.cuda.device(predicted.device) if predicted.is_cuda else nullcontext(),
        torch.autocast(predicted.device.type, enabled=False),
    ):
        svd_dtype = torch.promote_types(torch.promote_types(predicted.dtype, reference.dtype), torch.float32)
        svd_dtype = torch.promote_types(svd_dtype, torch.promote_types(out_pred_dtype, out_ref_dtype))
        predicted = predicted.to(svd_dtype)
        reference = reference.to(svd_dtype)
        predicted_points = predicted_points.to(svd_dtype)
        reference_points = reference_points.to(svd_dtype)
        fit = fit_weight > 0
        predicted_origin = _coordinate_origin(predicted, fit)
        reference_origin = _coordinate_origin(reference, fit)
        rotation, predicted_center, reference_center = rigid_alignment_transform(
            source=predicted - predicted_origin,
            target=reference - reference_origin,
            weight=fit_weight.to(dtype=svd_dtype),
            backend="eager",
        )
        return (
            rotate_vectors((predicted_points - predicted_origin) - predicted_center, rotation.mT).to(out_pred_dtype),
            ((reference_points - reference_origin) - reference_center).to(out_ref_dtype),
        )


def measured_rmsd(aligned: Tensor, reference: Tensor, weight: Tensor, paired: Tensor) -> Tensor:
    r"""Measure weighted RMSD, requiring finite coordinates at each positive weight."""
    out_dtype = torch.promote_types(aligned.dtype, reference.dtype)
    acc_dtype = torch.promote_types(out_dtype, torch.float32)
    selected = weight > 0
    weight_acc = weight.to(acc_dtype)
    total = weight_acc.sum(dim=-1)
    square_error = (aligned.to(acc_dtype) - reference.to(acc_dtype)).square().sum(dim=-1).masked_fill(~selected, 0)
    score = ((square_error * weight_acc).sum(dim=-1) / torch.where(total > 0, total, 1)).sqrt()
    valid = (total > 0) & (paired | ~selected).all(dim=-1)
    return score.masked_fill(~valid, float("nan")).to(out_dtype)


def coordinate_radius(coordinates: Tensor) -> Tensor:
    r"""Return the largest distance of a finite point from its frame's centroid."""
    dtype = coordinate_dtype(coordinates)
    (coordinates,) = prepare_coordinates(coordinates)
    if coordinates.shape[-2] == 0:
        return coordinates.new_full(coordinates.shape[:-2], float("nan"), dtype=dtype)
    acc_dtype = torch.promote_types(coordinates.dtype, torch.float32)
    work = coordinates.to(acc_dtype)
    finite = torch.isfinite(work).all(dim=-1)
    centered = centered_coordinates(work, finite.to(work)).masked_fill(~finite.unsqueeze(-1), 0)
    return torch.linalg.vector_norm(centered, dim=-1).amax(dim=-1).to(dtype)


def centered_coordinates(coordinates: Tensor, weights: Tensor) -> Tensor:
    r"""Center coordinates around the stable centroid of the selected finite pairs."""
    relative = coordinates - _coordinate_origin(coordinates, weights > 0)
    weights = weights.unsqueeze(-1)
    selected = relative.masked_fill(weights == 0, 0)
    count = weights.sum(dim=-2, keepdim=True)
    centroid = (selected * weights).sum(dim=-2, keepdim=True) / torch.where(count > 0, count, 1)
    return relative - centroid


def cross_covariance(predicted: Tensor, reference: Tensor, weights: Tensor, *, pointwise: bool = False) -> Tensor:
    r"""Compute the weighted cross-covariance of selected centered pairs."""
    weights = weights.unsqueeze(-1)
    predicted = predicted.masked_fill(weights == 0, 0)
    reference = reference.masked_fill(weights == 0, 0)
    terms = reference.unsqueeze(-1) * (predicted * weights).unsqueeze(-2)
    return terms if pointwise else terms.sum(dim=-3)


def prepare_alignment_inputs(
    predicted: Tensor, reference: Tensor, atom_mask: Tensor | None
) -> tuple[Tensor, Tensor, Tensor, Tensor, torch.dtype]:
    r"""Validate, broadcast, and mask coordinate inputs for superposition searches."""
    dtype = coordinate_dtype(predicted, reference)
    predicted, reference = prepare_coordinates(predicted, reference)
    check_correspondence(predicted, reference)
    predicted, reference = torch.broadcast_tensors(predicted, reference)
    observed = torch.isfinite(reference).all(dim=-1)
    if atom_mask is not None:
        observed = observed & atom_mask.to(device=reference.device, dtype=torch.bool)
    paired = observed & torch.isfinite(predicted).all(dim=-1)
    return (
        predicted.masked_fill(~paired.unsqueeze(-1), 0),
        reference.masked_fill(~paired.unsqueeze(-1), 0),
        paired,
        observed,
        dtype,
    )


def normalize_alignment_score(total: Tensor, reference_count: Tensor) -> Tensor:
    r"""Divide an alignment score sum by the observed reference count, yielding ``NaN`` at zero."""
    return torch.where(reference_count > 0, total / reference_count.clamp_min(1), float("nan"))


def relative_trace(coordinates: Tensor, observed: Tensor) -> Tensor:
    r"""Shift the trace to its first observed point before fitting."""
    if not coordinates.shape[-2]:
        return coordinates
    first = observed.to(torch.int64).argmax(dim=-1)[..., None, None]
    origin = coordinates.masked_fill(~observed.unsqueeze(-1), 0).take_along_dim(first, dim=-2)
    return coordinates - origin


def alignment_windows(
    paired: Tensor,
    width: Tensor | int,
    count: int,
    *,
    groups: int = 1,
    evenly_spaced: bool = False,
) -> Iterator[Tensor]:
    r"""Yield batches of contiguous windows over paired positions."""
    positions = paired.cumsum(dim=-1) - 1
    available = paired.sum(dim=-1, keepdim=True)
    last = (available - width).clamp_min(0)
    chunk = max(1, MAX_ALIGNMENT_FIT_POINTS // max(1, paired.numel() * groups))
    for begin in range(0, count, chunk):
        indices = torch.arange(begin, min(count, begin + chunk), device=paired.device)
        yield window_masks(paired, positions, last, indices, width, count, evenly_spaced=evenly_spaced)


def window_masks(
    paired: Tensor,
    positions: Tensor,
    last: Tensor,
    indices: Tensor,
    width: Tensor | int,
    count: int,
    *,
    evenly_spaced: bool,
) -> Tensor:
    r"""Select the paired positions of the indexed contiguous windows."""
    starts = indices.minimum(last)
    if evenly_spaced and count > 1:
        starts = torch.where(last >= count, indices * last // (count - 1), starts)
    ends = starts + width
    positions = positions.unsqueeze(-2)
    return (positions >= starts.unsqueeze(-1)) & (positions < ends.unsqueeze(-1)) & paired.unsqueeze(-2)


def _coordinate_origin(coordinates: Tensor, selected: Tensor) -> Tensor:
    r"""Choose a finite selected point as a local origin before summing coordinates."""
    if coordinates.shape[-2] == 0:
        return coordinates.sum(dim=-2, keepdim=True)
    first = selected.to(torch.int32).argmax(dim=-1)[..., None, None]
    return coordinates.masked_fill(~selected.unsqueeze(-1), 0).gather(-2, first.expand(*first.shape[:-1], 3))


def _quaternion_objective(covariance: Tensor) -> Tensor:
    r"""Represent the rotation-dependent Procrustes objective as a quaternion quadratic form."""
    trace = covariance.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    antisymmetric = covariance - covariance.mT
    skew = torch.stack((antisymmetric[..., 1, 2], antisymmetric[..., 2, 0], antisymmetric[..., 0, 1]), dim=-1)
    scalar = torch.cat((trace.unsqueeze(-1), skew), dim=-1).unsqueeze(-2)
    symmetric = covariance + covariance.mT - torch.diag_embed(trace.unsqueeze(-1).expand_as(skew))
    vector = torch.cat((skew.unsqueeze(-1), symmetric), dim=-1)
    return torch.cat((scalar, vector), dim=-2)


def _orientation(matrix: Tensor) -> Tensor:
    r"""Return the determinant sign of an orthogonal 3x3 matrix."""
    return (torch.linalg.cross(matrix[..., 0, :], matrix[..., 1, :]) * matrix[..., 2, :]).sum(dim=-1).sign()
