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

r"""Input preparation for tensor and array coordinate metrics."""

from __future__ import annotations

from functools import reduce

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

_INTEGER_DTYPES = (
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint8,
    torch.uint16,
    torch.uint32,
    torch.uint64,
)


def coordinate_dtype(*coordinates: Tensor) -> torch.dtype:
    r"""Return the public floating-point score dtype for coordinate inputs."""
    floating = [value.dtype for value in coordinates if value.is_floating_point()]
    return reduce(torch.promote_types, floating) if floating else torch.float32


def prepare_coordinates(*coordinates: Tensor) -> tuple[Tensor, ...]:
    r"""Validate real coordinate tensors and cast them to one calculation dtype."""
    for value in coordinates:
        if value.ndim < 2 or value.shape[-1] != 3:
            raise ValueError("Coordinates must have shape [..., N, 3]")
        if not (value.is_floating_point() or value.dtype in _INTEGER_DTYPES):
            raise TypeError(f"Coordinates must have a real floating-point or integer dtype, got {value.dtype}")
        if value.device != coordinates[0].device:
            raise ValueError("Coordinates must be on the same device")
    # Widen integer positions before subtracting coordinates. Float32 would
    # discard small integer displacements at a distant origin.
    dtype = (
        torch.float64
        if any(value.dtype in _INTEGER_DTYPES for value in coordinates)
        else coordinate_dtype(*coordinates)
    )
    return tuple(value.to(dtype=dtype) for value in coordinates)


def check_correspondence(predicted: Tensor, reference: Tensor) -> None:
    r"""Require one predicted position for each reference position."""
    if predicted.shape[-2:] != reference.shape[-2:]:
        raise ValueError("Prediction and reference require matching atom axes")


def compact_labels(labels: Tensor) -> Tensor:
    r"""Assign equal atom labels the same dense index without changing the atom axis."""
    sorted_labels, order = labels.sort()
    starts = torch.cat((torch.ones_like(labels[:1], dtype=torch.bool), sorted_labels[1:] != sorted_labels[:-1]))
    return torch.empty_like(order).scatter_(0, order, starts.cumsum(0) - 1)


def numpy_coordinates(coordinates: NDArray) -> NDArray[np.float64]:
    r"""Validate a Cartesian coordinate matrix and widen it before subtraction."""
    coordinates = np.asarray(coordinates)
    if coordinates.ndim != 2 or coordinates.shape[-1] != 3:
        raise ValueError("Coordinates must have shape [N, 3]")
    if coordinates.dtype.kind not in "fiu":
        raise TypeError(f"Coordinates must have a real floating-point or integer dtype, got {coordinates.dtype}")
    return coordinates.astype(np.float64, copy=False)
