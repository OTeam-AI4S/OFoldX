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

r"""
Prepare numerical features shared by model families.

Functions project masked coordinates, categories, counts, and continuous features,
normalize log probabilities, and handle frames and reference augmentation.
Canonical target construction and atom correspondences are provided by
`ofoldx.models.preparation` and its related modules; these functions consume tensors.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import cast

import numpy as np
import torch
from danling.tensors import NestedTensor
from torch import Tensor

from ..errors import RequestRef, fail
from ..modules.atom.coordinates import gather_observed_coordinates, project_coordinates
from ..modules.batch import flatten_batch, unflatten_batch
from ..modules.functional import project_categories, project_counts, weighted_mean
from ..modules.geometry import quaternion_to_rotation, rotate_vectors


class _ModelValidationState(threading.local):
    def __init__(self) -> None:
        super().__init__()
        self.batch_depth = 0
        self.skip_depth = 0
        self.checks: list[tuple[Tensor, Callable[[], None]]] = []


_VALIDATION = _ModelValidationState()


def _verify_eager(valid: Tensor, on_error: Callable[[], None]) -> None:
    if _VALIDATION.skip_depth > 0:
        return
    if _VALIDATION.batch_depth > 0:
        _VALIDATION.checks.append((valid, on_error))
        return
    if not bool(valid):
        on_error()


@contextmanager
def batch_model_validation() -> Iterator[None]:
    r"""Coalesce eager device-side validation predicates into a single synchronization per device."""
    if torch.compiler.is_compiling() or _VALIDATION.skip_depth > 0:
        yield
        return
    _VALIDATION.batch_depth += 1
    failed = False
    try:
        yield
    except BaseException:
        failed = True
        raise
    finally:
        _VALIDATION.batch_depth -= 1
        if _VALIDATION.batch_depth == 0:
            checks = _VALIDATION.checks
            _VALIDATION.checks = []
            if not failed and checks:
                by_device: dict[torch.device, list[Tensor]] = {}
                for valid, _ in checks:
                    by_device.setdefault(valid.device, []).append(valid)
                all_valid = True
                for group in by_device.values():
                    combined = group[0] if len(group) == 1 else torch.stack(group).all()
                    if not bool(combined):
                        all_valid = False
                        break
                if not all_valid:
                    for valid, on_error in checks:
                        if not bool(valid):
                            on_error()


@contextmanager
def skip_model_validation() -> Iterator[None]:
    r"""Skip redundant value-domain checks inside pre-validated inner model execution."""
    _VALIDATION.skip_depth += 1
    try:
        yield
    finally:
        _VALIDATION.skip_depth -= 1


def _project_dense_coordinates(
    values: Tensor,
    observed: Tensor,
    *,
    dtype: torch.dtype | None,
    feature: str,
    validate: bool,
) -> Tensor:
    target_dtype = values.dtype if dtype is None else dtype
    converted = values if target_dtype == values.dtype else values.to(dtype=target_dtype)
    result = torch.where(observed.unsqueeze(-1), converted, 0)
    if not validate or _VALIDATION.skip_depth > 0:
        return result
    finite = torch.isfinite(result).all()

    def _raise_coordinate_error() -> None:
        if target_dtype != values.dtype and bool(torch.isfinite(torch.where(observed.unsqueeze(-1), values, 0)).all()):
            fail(
                "model_numeric",
                RequestRef(
                    feature,
                    "not representable in the requested dtype: observed coordinates exceed the requested dtype range",
                ),
            )
        fail("value_invalid", RequestRef(feature, "observed coordinates must be finite"))

    _verify_eager(finite, _raise_coordinate_error)
    return result


def project_model_coordinates(
    coordinates: Tensor,
    observed: Tensor,
    *,
    dtype: torch.dtype | None = None,
    feature: str = "coordinates",
    validate: bool = True,
) -> Tensor:
    r"""
    Project coordinates with contextual validation errors for a model feature.

    Args:
        coordinates: Floating-point XYZ tensor.
        observed: Boolean availability mask over its coordinate positions.
        dtype: Optional model dtype; None retains the input dtype.
        feature: Feature name included in validation errors.
        validate: Whether to validate finite observation values.

    Returns:
        Projected coordinates with the input's layout and optional requested dtype.
            Canonical observations and the supplied mask remain unchanged.

    Raises:
        InvalidRequestError: Available values are nonfinite or input types, axes,
            layouts, or devices are invalid.
        UnsupportedError: Finite available values cannot be represented in the model dtype.

    Notes:
        Unavailable payload and its derivatives are zeroed before arithmetic or
        conversion. See `ofoldx.modules.atom.coordinates.project_coordinates` for the
        tensor and compiled-execution behavior.
    """
    if torch.compiler.is_compiling():
        try:
            return project_coordinates(coordinates, observed, dtype=dtype)
        except OverflowError as error:
            fail("model_numeric", RequestRef(feature, f"not representable in the requested dtype: {error}"))
        except (TypeError, ValueError) as error:
            fail("value_invalid", RequestRef(feature, str(error)))

    if not coordinates.is_floating_point() or (dtype is not None and not dtype.is_floating_point):
        fail("value_invalid", RequestRef(feature, "coordinates and their requested dtype must be floating point"))
    if observed.dtype != torch.bool:
        fail("value_invalid", RequestRef(feature, "coordinate observation mask must be boolean"))
    if coordinates.dim() == 0 or coordinates.shape[-1] != 3:
        fail("value_invalid", RequestRef(feature, "coordinates must have a final XYZ axis"))
    if observed.shape != coordinates.shape[:-1] or observed.device != coordinates.device:
        fail("value_invalid", RequestRef(feature, "coordinate observation axes and device must match coordinates"))
    if not isinstance(coordinates, NestedTensor):
        if isinstance(observed, NestedTensor):
            fail("value_invalid", RequestRef(feature, "dense coordinates require a dense observation mask"))
        return _project_dense_coordinates(coordinates, observed, dtype=dtype, feature=feature, validate=validate)

    xyz = coordinates.dim() - 2
    if xyz in coordinates.ragged_dims:
        fail("value_invalid", RequestRef(feature, "the XYZ axis must be static in nested coordinates"))
    mask = (
        observed
        if isinstance(observed, NestedTensor)
        else cast(NestedTensor, coordinates[..., 0].nested_like(observed))
    )
    if mask.ragged_dims != coordinates.ragged_dims:
        fail("value_invalid", RequestRef(feature, "nested coordinate observation layouts must match"))
    if validate and _VALIDATION.skip_depth == 0:
        same_shapes = (mask.element_sizes() == coordinates.element_sizes()[:, :-1]).all()
        _verify_eager(
            same_shapes,
            lambda: fail("value_invalid", RequestRef(feature, "nested coordinate observation shapes must match")),
        )
    ragged_rank = len(coordinates.ragged_dims)
    static_order = coordinates.packed_dim_order[ragged_rank:]
    xyz_axis = 1 + static_order.index(xyz)
    point_order = tuple(dim for dim in static_order if dim != xyz)
    mask_order = mask.packed_dim_order[ragged_rank:]
    mask_values = mask.values().permute(0, *(1 + mask_order.index(dim) for dim in point_order))
    values = coordinates.values().movedim(xyz_axis, -1)
    projected = _project_dense_coordinates(
        values, mask_values, dtype=dtype, feature=feature, validate=validate
    ).movedim(-1, xyz_axis)
    return coordinates.packed_like(projected)


def gather_model_coordinates(
    coordinates: Tensor,
    coordinate_mask: Tensor,
    atom_index: Tensor,
    atom_mask: Tensor,
    *,
    feature: str = "coordinates",
) -> tuple[Tensor, Tensor]:
    r"""
    Gather model coordinates through a validated observation correspondence.

    Unmatched (-1) or unavailable atoms return zero and false availability.
    Caller map, axis and finite-value violations receive contextual request
    errors; unexpected implementation exceptions retain their identity.
    """
    try:
        return gather_observed_coordinates(coordinates, coordinate_mask, atom_index, atom_mask)
    except (TypeError, ValueError) as error:
        fail("value_invalid", RequestRef(feature, str(error)))


def project_model_features(
    values: Tensor,
    observed: Tensor,
    *,
    dtype: torch.dtype | None = None,
    feature: str = "features",
    validate: bool = True,
) -> Tensor:
    r"""
    Project an explicitly masked finite continuous model feature.

    The caller supplies a boolean mask broadcastable to the feature axes.
    Unavailable values have zero output and derivatives. This operation is for
    continuous features; categorical indices and logit exclusions have their
    own contracts. Canonical inputs and the supplied mask are not changed.

    Raises:
        InvalidRequestError: If active values are nonfinite or the mask, dtype
            or broadcast axes are invalid.
        UnsupportedError: If finite values overflow the model dtype.
    """
    if not values.is_floating_point() or (dtype is not None and not dtype.is_floating_point):
        fail("value_invalid", RequestRef(feature, "a floating-point dtype is required"))
    if observed.dtype != torch.bool or observed.device != values.device:
        fail("value_invalid", RequestRef(feature, "a boolean mask on the feature device is required"))
    try:
        shape = torch.broadcast_shapes(observed.shape, values.shape)
    except RuntimeError:
        fail("value_invalid", RequestRef(feature, "the mask does not match the feature axes"))
    if shape != values.shape:
        fail("value_invalid", RequestRef(feature, "the mask introduces feature axes"))
    if torch.compiler.is_compiling():
        result = torch.where(observed, values, 0)
        active = result.values() if isinstance(result, NestedTensor) else result
        torch._assert_async(torch.isfinite(active).all(), f"active {feature} must be finite")
        if dtype is None or dtype == active.dtype:
            return result
        result = result.to(dtype=dtype)
        lowered = result.values() if isinstance(result, NestedTensor) else result
        torch._assert_async(torch.isfinite(lowered).all(), f"{feature} exceed the requested dtype range")
        return result

    target_dtype = values.dtype if dtype is None else dtype
    converted = values if target_dtype == values.dtype else values.to(dtype=target_dtype)
    result = torch.where(observed, converted, 0)
    if not validate or _VALIDATION.skip_depth > 0:
        return result
    lowered = result.values() if isinstance(result, NestedTensor) else result
    finite = torch.isfinite(lowered).all()

    def _raise_feature_error() -> None:
        if target_dtype != values.dtype:
            raw_masked = torch.where(observed, values, 0)
            active = raw_masked.values() if isinstance(raw_masked, NestedTensor) else raw_masked
            if bool(torch.isfinite(active).all()):
                fail("model_numeric", RequestRef(feature, "not representable in the requested dtype"))
        fail("value_invalid", RequestRef(feature, "active values are not finite"))

    _verify_eager(finite, _raise_feature_error)
    return result


def project_model_categories(
    values: Tensor,
    available: Tensor,
    *,
    num_classes: int,
    feature: str = "categorical features",
    validate: bool = True,
) -> Tensor:
    r"""Validate one model's declared categorical domain before lookup."""
    if torch.compiler.is_compiling():
        try:
            return project_categories(values, available, num_classes=num_classes)
        except (TypeError, ValueError) as error:
            fail("value_invalid", RequestRef(feature, str(error)))
    if num_classes <= 0:
        fail("value_invalid", RequestRef(feature, "a categorical vocabulary must be nonempty"))
    if available.dtype != torch.bool or available.device != values.device:
        fail("value_invalid", RequestRef(feature, "categorical availability must be Boolean on the value device"))
    if values.is_complex():
        fail("value_invalid", RequestRef(feature, "categorical IDs must be real integers"))
    try:
        shape = torch.broadcast_shapes(values.shape, available.shape)
    except RuntimeError:
        fail("value_invalid", RequestRef(feature, "categorical availability must match the value axes"))
    if shape != values.shape:
        fail("value_invalid", RequestRef(feature, "categorical availability cannot introduce value axes"))
    selected = torch.where(available, values, 0)
    indices = selected if selected.dtype == torch.int64 else selected.long()
    if not validate or _VALIDATION.skip_depth > 0:
        return indices
    ids = indices.values() if isinstance(indices, NestedTensor) else indices
    valid = ((ids >= 0) & (ids < num_classes)).all()
    if selected.is_floating_point():
        raw = selected.values() if isinstance(selected, NestedTensor) else selected
        valid = valid & torch.isfinite(raw).all() & (raw == raw.trunc()).all()

    def _raise_category_error() -> None:
        fail("value_invalid", RequestRef(feature, "available categorical IDs must be exact vocabulary indices"))

    _verify_eager(valid, _raise_category_error)
    return indices


def project_model_counts(
    values: Tensor, available: Tensor, *, feature: str = "raw counts", validate: bool = True
) -> Tensor:
    r"""Select and validate raw count facts before any model feature transform."""
    if torch.compiler.is_compiling():
        try:
            return project_counts(values, available)
        except (TypeError, ValueError) as error:
            fail("value_invalid", RequestRef(feature, str(error)))
    if available.dtype != torch.bool or available.device != values.device:
        fail("value_invalid", RequestRef(feature, "count availability must be Boolean on the value device"))
    if values.is_complex():
        fail("value_invalid", RequestRef(feature, "counts must be real nonnegative integers"))
    try:
        shape = torch.broadcast_shapes(values.shape, available.shape)
    except RuntimeError:
        fail("value_invalid", RequestRef(feature, "count availability must match the value axes"))
    if shape != values.shape:
        fail("value_invalid", RequestRef(feature, "count availability cannot introduce value axes"))
    selected = torch.where(available, values, 0)
    if not validate or _VALIDATION.skip_depth > 0:
        return selected
    raw = selected.values() if isinstance(selected, NestedTensor) else selected
    valid = (raw >= 0).all()
    if raw.is_floating_point():
        valid = valid & torch.isfinite(raw).all() & (raw == raw.trunc()).all()

    def _raise_count_error() -> None:
        fail("value_invalid", RequestRef(feature, "available counts must be finite nonnegative integers"))

    _verify_eager(valid, _raise_count_error)
    return selected


def model_log_probabilities(logits: Tensor, available: Tensor, *, feature: str = "classification logits") -> Tensor:
    r"""
    Normalize available categorical rows, retaining explicit class exclusions.

    ``available`` is a boolean row mask broadcastable over the leading axes.
    Unavailable rows have uniform fill probabilities and zero logit derivatives;
    that fill asserts no categorical observation. Available rows may exclude
    classes with -Inf, but require one finite class and contain no NaN or +Inf.
    The consumer separately checks that its teacher or sampled class is admitted.
    """
    if not logits.is_floating_point() or logits.dim() == 0 or logits.shape[-1] == 0:
        fail("value_invalid", RequestRef(feature, "a nonempty floating-point vocabulary axis is required"))
    if available.dtype != torch.bool or available.device != logits.device:
        fail("value_invalid", RequestRef(feature, "a boolean row mask on the logit device is required"))
    try:
        shape = torch.broadcast_shapes(available.shape, logits.shape[:-1])
    except RuntimeError:
        fail("value_invalid", RequestRef(feature, "the availability does not match the row axes"))
    if shape != logits.shape[:-1]:
        fail("value_invalid", RequestRef(feature, "the availability introduces row axes"))
    selected = torch.where(available.unsqueeze(-1), logits, 0.0)
    values = selected.values() if isinstance(selected, NestedTensor) else selected
    finite = torch.isfinite(values)
    valid = ((finite | torch.isneginf(values)).all(dim=-1) & finite.any(dim=-1)).all()
    if torch.compiler.is_compiling():
        torch._assert_async(valid, f"available {feature} require one finite class and no NaN/+Inf")
    elif not bool(valid):
        fail("value_invalid", RequestRef(feature, "an available row needs one finite class and no NaN/+Inf"))
    result = selected.log_softmax(dim=-1)
    normalized = result.values() if isinstance(result, NestedTensor) else result
    represented = (torch.isfinite(normalized) | torch.isneginf(values)).all()
    if torch.compiler.is_compiling():
        torch._assert_async(represented, f"{feature} normalization exceeds the model dtype range")
    elif not bool(represented):
        fail("model_numeric", RequestRef(feature, "the normalisation exceeds the dtype range"))
    return result


def model_frame_rotation(
    x_vector: Tensor, xy_vector: Tensor, available: Tensor, *, feature: str = "physical frames"
) -> Tensor:
    r"""
    Construct available right-handed physical frames with exact normalization.

    The x-axis follows ``x_vector``; the xy-plane contains ``xy_vector``.
    Callers select unavailable point coordinates out before deriving these
    vectors. No regularization epsilon supplies a frame for degenerate geometry.
    Unavailable rows return identity fill with zero vector derivatives. The
    operation supports canonical leading ragged axes and static sample batches.
    """
    if x_vector.shape != xy_vector.shape or x_vector.dtype != xy_vector.dtype or x_vector.device != xy_vector.device:
        fail("value_invalid", RequestRef(feature, "the vectors differ in XYZ axes, dtype or device"))
    if isinstance(x_vector, NestedTensor) != isinstance(xy_vector, NestedTensor):
        fail("value_invalid", RequestRef(feature, "the vectors differ in dense or nested layout"))
    x = project_model_coordinates(x_vector, available, feature=f"{feature} x vectors")
    xy = project_model_coordinates(xy_vector, available, feature=f"{feature} xy vectors")
    if isinstance(x, NestedTensor):
        other = cast(NestedTensor, xy)
        if x.ragged_dims != other.ragged_dims or x.packed_dim_order != other.packed_dim_order:
            fail("value_invalid", RequestRef(feature, "the vectors differ in nested layout"))
        sizes_match = (x.element_sizes() == other.element_sizes()).all()
        if torch.compiler.is_compiling():
            torch._assert_async(sizes_match, f"{feature} vectors must have matching nested cardinality")
        else:
            _verify_eager(
                sizes_match,
                lambda: fail("value_invalid", RequestRef(feature, "the vectors differ in nested cardinality")),
            )
        if x.ragged_dims == (1,) and x.batch_first and x.dim() > 3:
            batch_size, num_samples = x.shape[:2]
            mask = available if isinstance(available, NestedTensor) else x[..., 0].nested_like(available)
            frames = model_frame_rotation(flatten_batch(x), flatten_batch(other), flatten_batch(mask), feature=feature)
            return unflatten_batch(frames, (batch_size, num_samples))
        rank = x.dim() - 1
        if x.ragged_dims != tuple(range(len(x.ragged_dims))) or x.packed_dim_order != tuple(range(rank)):
            fail("model_capacity", RequestRef(feature, "frame axes are not the leading ragged axes"))
        mask = available if isinstance(available, NestedTensor) else x[..., 0].nested_like(available)
        frames = model_frame_rotation(x.values(), other.values(), mask.values(), feature=feature)
        return x.packed_with_static_tail(frames)

    work_dtype = torch.promote_types(x_vector.dtype, torch.float32)
    work_x = x.to(work_dtype)
    work_xy = xy.to(work_dtype)
    axis_x = torch.tensor((1.0, 0.0, 0.0), dtype=work_x.dtype, device=work_x.device)
    axis_y = torch.tensor((0.0, 1.0, 0.0), dtype=work_x.dtype, device=work_x.device)
    work_x = torch.where(available.unsqueeze(-1), work_x, axis_x)
    work_xy = torch.where(available.unsqueeze(-1), work_xy, axis_y)
    norm_x = work_x.square().sum(dim=-1, keepdim=True).sqrt()
    norm_xy = work_xy.square().sum(dim=-1, keepdim=True).sqrt()
    x_axis = work_x / norm_x
    normal = torch.cross(work_x, work_xy, dim=-1)
    norm_z = normal.square().sum(dim=-1, keepdim=True).sqrt()
    z_axis = normal / norm_z
    y_axis = torch.cross(z_axis, x_axis, dim=-1)
    rotation = torch.stack((x_axis, y_axis, z_axis), dim=-1).to(x_vector.dtype)
    min_normal = 64 * torch.finfo(work_dtype).eps * norm_x * norm_xy
    valid = ((norm_x > 0) & (norm_xy > 0) & (norm_z > min_normal)).all() & torch.isfinite(rotation).all()
    if torch.compiler.is_compiling():
        torch._assert_async(valid, f"{feature} requires finite noncollinear nonzero defining vectors")
    else:
        _verify_eager(
            valid,
            lambda: fail("model_numeric", RequestRef(feature, "the defining vectors are degenerate or nonfinite")),
        )
    return rotation


def preparation_generator(
    generator: torch.Generator | np.random.Generator | None, *, seed_limit: int = 2**62
) -> torch.Generator | None:
    r"""Use the caller's PyTorch stream directly or seed a CPU stream from a NumPy generator."""
    if not isinstance(generator, np.random.Generator):
        return generator
    return torch.Generator().manual_seed(int(generator.integers(seed_limit)))


def augment_reference_positions(
    positions: Tensor,
    space_ids: Tensor,
    available: Tensor,
    *,
    generator: torch.Generator | None = None,
) -> None:
    r"""
    Randomly rotate and translate each space with available reference atoms.

    Active spaces move about the available-atom centroid. Unavailable rows are
    zero-filled and cannot influence available coordinates or their gradients.
    """
    positions.copy_(project_model_coordinates(positions, available, feature="reference positions"))
    if not len(space_ids):
        return
    active_space_ids = torch.unique(space_ids[available & (space_ids >= 0)], sorted=True)
    num_active_spaces = active_space_ids.numel()
    if not num_active_spaces:
        return

    random_device = positions.device if generator is None else generator.device
    random_values = torch.randn(
        num_active_spaces,
        7,
        dtype=positions.dtype,
        device=random_device,
        generator=generator,
    ).to(positions.device)
    rotations = quaternion_to_rotation(random_values[:, :4])
    translations = random_values[:, 4:]

    for space_id, rotation, translation in zip(active_space_ids, rotations, translations):
        included = space_ids == space_id
        mask = available[included]
        values = positions[included]
        center = weighted_mean(values.transpose(-1, -2), mask.unsqueeze(-2)).unsqueeze(-2)
        transformed = rotate_vectors(values - center, rotation) + translation
        positions[included] = transformed.masked_fill(~mask[:, None], 0)
