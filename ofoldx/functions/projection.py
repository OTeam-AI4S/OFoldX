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

r"""Project available continuous features, categorical IDs and counts."""

from __future__ import annotations

import torch
from danling.tensors import NestedTensor
from torch import Tensor


def project_categories(values: Tensor, available: Tensor, *, num_classes: int) -> Tensor:
    r"""
    Select available categorical IDs before validating or converting them.

    The Boolean mask broadcasts to the existing value axes. Excluded payload
    has safe ID zero; this fill asserts no observed class. Available IDs must
    be finite exact integers in ``[0, num_classes)``. The result is int64.
    """
    if num_classes <= 0:
        raise ValueError("a categorical vocabulary must be nonempty")
    if values.is_complex():
        raise TypeError("categorical IDs must be real integers")
    selected = _select_available(values, available)
    indices = selected.long()
    ids = indices.values() if isinstance(indices, NestedTensor) else indices
    valid = ((ids >= 0) & (ids < num_classes)).all()
    if selected.is_floating_point():
        raw = selected.values() if isinstance(selected, NestedTensor) else selected
        valid = valid & torch.isfinite(raw).all() & (raw == raw.trunc()).all()
    if _defer_validation(valid):
        torch._assert_async(valid, "available categorical IDs must be exact vocabulary indices")
    elif not bool(valid):
        raise ValueError("available categorical IDs must be exact vocabulary indices")
    return indices


def project_counts(values: Tensor, available: Tensor) -> Tensor:
    r"""
    Select raw nonnegative integer counts without narrowing their dtype.

    Float carriers must contain finite exact integers on available rows. This
    does not apply to transformed deletion features or continuous averages.
    """
    if values.is_complex():
        raise TypeError("counts must be real nonnegative integers")
    selected = _select_available(values, available)
    raw = selected.values() if isinstance(selected, NestedTensor) else selected
    valid = (raw >= 0).all()
    if raw.is_floating_point():
        valid = valid & torch.isfinite(raw).all() & (raw == raw.trunc()).all()
    if _defer_validation(valid):
        torch._assert_async(valid, "available counts must be finite nonnegative integers")
    elif not bool(valid):
        raise ValueError("available counts must be finite nonnegative integers")
    return selected


def project_features(values: Tensor, available: Tensor, *, dtype: torch.dtype | None = None) -> Tensor:
    r"""Select finite continuous features before converting to the requested dtype.

    The boolean mask broadcasts to the feature shape. Unavailable entries have zero value and
    zero derivative. The input dtype is preserved when ``dtype`` is omitted.

    Raises:
        TypeError: Values or the requested dtype are not floating point, or the mask is not boolean.
        ValueError: Availability disagrees with the value axes or device, or available values are nonfinite.
        OverflowError: Finite available values overflow the requested dtype.
    """
    if not values.is_floating_point() or (dtype is not None and not dtype.is_floating_point):
        raise TypeError("features and their requested dtype must be floating point")
    selected = _select_available(values, available)
    result = selected if dtype is None or dtype == selected.dtype else selected.to(dtype=dtype)
    active = result.values() if isinstance(result, NestedTensor) else result
    finite = torch.isfinite(active).all()
    if _defer_validation(finite):
        torch._assert_async(finite, "available features must be finite in the requested dtype")
    elif not bool(finite):
        if result.dtype != selected.dtype:
            source = selected.values() if isinstance(selected, NestedTensor) else selected
            if bool(torch.isfinite(source).all()):
                raise OverflowError("available features exceed the requested dtype range")
        raise ValueError("available features must be finite")
    return result


def _defer_validation(value: Tensor) -> bool:
    r"""Keep value checks on device while compiling or capturing a CUDA graph."""
    return torch.compiler.is_compiling() or (value.is_cuda and torch.cuda.is_current_stream_capturing())


def _select_available(values: Tensor, available: Tensor) -> Tensor:
    if available.dtype != torch.bool or available.device != values.device:
        raise TypeError("availability must be boolean on the value device")
    if available.ndim > values.ndim:
        raise ValueError("availability cannot introduce value axes")
    if isinstance(values, NestedTensor) and isinstance(available, NestedTensor):
        # Padded maxima alone cannot establish per-sample compatibility.
        try:
            available = available.expand_as(values)
        except RuntimeError as error:
            raise ValueError("availability must match the value axes") from error
    else:
        for axis in range(-available.ndim, 0):
            torch._check_value(
                (available.size(axis) == 1) | (available.size(axis) == values.size(axis)),
                lambda: "availability must match the value axes",
            )
    return torch.where(available, values, 0)
