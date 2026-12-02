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

r"""Precision-safe rigid fitting and observation domains."""

from __future__ import annotations

from contextlib import nullcontext

import torch
from torch import Tensor

from ...functions.geometry import rigid_alignment_transform, rotate_vectors
from ..coordinates import check_correspondence, coordinate_dtype, prepare_coordinates


def paired_observations(predicted: Tensor, reference: Tensor) -> Tensor:
    r"""Select corresponding positions with finite coordinates on both sides."""
    return (torch.isfinite(predicted) & torch.isfinite(reference)).all(dim=-1)


def fit_is_resolved(predicted: Tensor, reference: Tensor, fit_mask: Tensor) -> Tensor:
    r"""Check whether the selected finite pairs determine a unique proper rotation."""
    with (
        torch.cuda.device(reference.device) if reference.is_cuda else nullcontext(),
        torch.autocast(reference.device.type, enabled=False),
    ):
        fit_dtype = torch.promote_types(torch.promote_types(predicted.dtype, reference.dtype), torch.float32)
        predicted = predicted.to(fit_dtype)
        reference = reference.to(fit_dtype)
        weights = fit_mask.to(reference)
        predicted = centered_coordinates(predicted, weights)
        reference = centered_coordinates(reference, weights)
        optimal, _ = _optimal_quaternions(cross_covariance(predicted, reference, weights))
        # A one-dimensional top eigenspace contains only q and -q on the unit sphere.
        return ~optimal[..., -2]


def fit_resolves_measurement(
    predicted: Tensor, reference: Tensor, fit_weight: Tensor, measure_weight: Tensor, *, pointwise: bool = False
) -> Tensor:
    r"""Check squared-error invariance among optimal proper fits, per point if requested."""
    with (
        torch.cuda.device(reference.device) if reference.is_cuda else nullcontext(),
        torch.autocast(reference.device.type, enabled=False),
    ):
        fit_dtype = torch.promote_types(torch.promote_types(predicted.dtype, reference.dtype), torch.float32)
        predicted = predicted.to(fit_dtype)
        reference = reference.to(fit_dtype)
        fit_weight = fit_weight.to(fit_dtype)
        measure_weight = measure_weight.to(fit_dtype)
        predicted = centered_coordinates(predicted, fit_weight)
        reference = centered_coordinates(reference, fit_weight)
        optimal, vectors = _optimal_quaternions(cross_covariance(predicted, reference, fit_weight))
        measure = _quaternion_objective(cross_covariance(predicted, reference, measure_weight, pointwise=pointwise))
        if pointwise:
            optimal = optimal.unsqueeze(-2)
            vectors = vectors.unsqueeze(-3)
        measured = vectors.mT @ measure @ vectors
        diagonal = measured.diagonal(dim1=-2, dim2=-1)
        mean = diagonal.masked_fill(~optimal, 0).sum(dim=-1) / optimal.sum(dim=-1)
        restricted = measured - torch.diag_embed(mean.unsqueeze(-1).expand_as(diagonal))
        restricted = restricted.masked_fill(~(optimal.unsqueeze(-1) & optimal.unsqueeze(-2)), 0)
        # A symmetric quadratic form is constant on a unit sphere iff it is scalar there.
        eps = 16 * torch.finfo(measure.dtype).eps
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
    r"""Broadcast coordinates and determine observation masks for superposition searches."""
    dtype = coordinate_dtype(predicted, reference)
    predicted, reference = prepare_coordinates(predicted, reference)
    check_correspondence(predicted, reference)
    predicted, reference = torch.broadcast_tensors(predicted, reference)
    observed = torch.isfinite(reference).all(dim=-1)
    if atom_mask is not None:
        observed = observed & atom_mask.to(device=reference.device, dtype=torch.bool)
    paired = observed & torch.isfinite(predicted).all(dim=-1)
    shape = (*paired.shape, 3)
    return predicted.expand(shape), reference.expand(shape), paired, observed, dtype


def normalize_alignment_score(total: Tensor, reference_count: Tensor) -> Tensor:
    r"""Divide an alignment score sum by the observed reference count, yielding ``NaN`` at zero."""
    return torch.where(reference_count > 0, total / reference_count.clamp_min(1), float("nan"))


def relative_trace(coordinates: Tensor, observed: Tensor, dtype: torch.dtype) -> Tensor:
    r"""Shift observed positions to the first observed point and zero missing positions."""
    if not coordinates.shape[-2]:
        return coordinates.to(dtype)
    first = observed.to(torch.int64).argmax(dim=-1)[..., None, None]
    # Promote just the origin so subtraction preserves integer offsets and never runs in half precision.
    origin = coordinates.take_along_dim(first, dim=-2).to(torch.promote_types(coordinates.dtype, dtype))
    return (coordinates - origin).masked_fill_(~observed[..., None], 0).to(dtype)


def _coordinate_origin(coordinates: Tensor, selected: Tensor) -> Tensor:
    r"""Choose a finite selected point as a local origin before summing coordinates."""
    if coordinates.shape[-2] == 0:
        return coordinates.sum(dim=-2, keepdim=True)
    first = selected.to(torch.int32).argmax(dim=-1)[..., None, None]
    return coordinates.masked_fill(~selected.unsqueeze(-1), 0).gather(-2, first.expand(*first.shape[:-1], 3))


def _optimal_quaternions(covariance: Tensor) -> tuple[Tensor, Tensor]:
    r"""Select the top eigenspace whose unit quaternions minimize the fit error."""
    eigenvalues, vectors = torch.linalg.eigh(_quaternion_objective(covariance))
    tolerance = 16 * torch.finfo(eigenvalues.dtype).eps * eigenvalues.abs().amax(dim=-1, keepdim=True)
    return eigenvalues[..., -1:] - eigenvalues <= tolerance, vectors


def _quaternion_objective(covariance: Tensor) -> Tensor:
    r"""Represent the rotation-dependent Procrustes objective as a quaternion quadratic form."""
    trace = covariance.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    antisymmetric = covariance - covariance.mT
    skew = torch.stack((antisymmetric[..., 1, 2], antisymmetric[..., 2, 0], antisymmetric[..., 0, 1]), dim=-1)
    scalar = torch.cat((trace.unsqueeze(-1), skew), dim=-1).unsqueeze(-2)
    symmetric = covariance + covariance.mT - torch.diag_embed(trace.unsqueeze(-1).expand_as(skew))
    vector = torch.cat((skew.unsqueeze(-1), symmetric), dim=-1)
    return torch.cat((scalar, vector), dim=-2)
