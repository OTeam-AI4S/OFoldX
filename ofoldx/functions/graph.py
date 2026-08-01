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

r"""Dense and nested tensor operations for graph neighbourhoods."""

from __future__ import annotations

import math
import operator
from numbers import Real
from typing import Any, cast

import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from torch import Tensor

from .backend.oops import OOpsUnsupportedError, oops_kernel
from .backend.resolve import resolve_tensor_backend
from .geometry import smoothed_vector_norm

_oops_masked_knn = cast(Any, oops_kernel("masked_knn"))
_KNN_QUERY_CHUNK = 256


def masked_knn(
    coordinates: Tensor | NestedTensor,
    mask: Tensor | NestedTensor,
    num_neighbors: int,
    eps: float = 1e-6,
    *,
    backend: str = "auto",
) -> tuple[Tensor | NestedTensor, Tensor | NestedTensor, Tensor | NestedTensor]:
    r"""
    Return fixed-width sample-local neighbours under a validity mask.

    Order valid points, including the query, by squared distance and then local index.
    Selected distances are ``sqrt(sum(delta**2) + eps)``, returned in the coordinate dtype.
    Eager computes distances and accumulates endpoint gradients in float32 for float16 and bfloat16 inputs.
    Missing slots have index zero, false validity and no gradient.
    """
    nested = isinstance(coordinates, NestedTensor)
    if nested != isinstance(mask, NestedTensor):
        raise TypeError("masked_knn coordinates and mask must both be dense or both be NestedTensor")
    if isinstance(num_neighbors, bool):
        raise TypeError("num_neighbors must be an integer")
    num_neighbors = operator.index(num_neighbors)
    if num_neighbors < 0:
        raise ValueError("num_neighbors must be non-negative")
    if isinstance(eps, bool) or not isinstance(eps, Real):
        raise TypeError("eps must be a real number")
    if not 0 <= eps <= torch.finfo(torch.float64).max:
        raise ValueError("eps must be finite and non-negative")
    if not nested and (coordinates.ndim < 2 or coordinates.shape[:-1] != mask.shape or coordinates.shape[-1] != 3):
        raise ValueError("coordinates and mask must have shapes (..., N, 3) and (..., N)")

    automatic = backend == "auto"
    resolved = resolve_tensor_backend(
        backend,
        tensors=(coordinates, mask),
        supported=("oops", "eager"),
        public_default="eager",
        oops=_oops_masked_knn,
    )
    if nested:
        reference = cast(NestedTensor, coordinates)
        nested_mask = cast(NestedTensor, mask)
        if resolved == "oops":
            try:
                return cast(
                    tuple[NestedTensor, NestedTensor, NestedTensor],
                    _oops_masked_knn(reference, nested_mask, num_neighbors, eps=eps),
                )
            except OOpsUnsupportedError:
                if not automatic:
                    raise
        return _nested_masked_knn(reference, nested_mask, num_neighbors, eps)

    dense_coords = cast(Tensor, coordinates)
    dense_mask = cast(Tensor, mask)
    if resolved == "oops":
        try:
            return _dense_oops_masked_knn(dense_coords, dense_mask, num_neighbors, eps)
        except OOpsUnsupportedError:
            if not automatic:
                raise
    return _masked_knn_eager(dense_coords, dense_mask, num_neighbors, eps)


def gather_nodes(
    nodes: Tensor | NestedTensor,
    neighbor_indices: Tensor | NestedTensor,
) -> Tensor | NestedTensor:
    r"""Gather sample-local node rows for a fixed-width neighbor list."""
    nested = isinstance(nodes, NestedTensor)
    if nested != isinstance(neighbor_indices, NestedTensor):
        raise TypeError("gather_nodes operands must both be dense or both be NestedTensor")
    point_axis = 0 if isinstance(nodes, NestedTensor) and not nodes.batch_first and nodes.ndim == 3 else -3
    feature_size = nodes.shape[-1]
    num_neighbors = neighbor_indices.shape[-1]
    return torch.gather(
        nodes.unsqueeze(-2).expand(*((-1,) * (nodes.dim() - 1)), num_neighbors, feature_size),
        point_axis,
        neighbor_indices.unsqueeze(-1).expand(*((-1,) * neighbor_indices.dim()), feature_size),
    )


def _dense_oops_masked_knn(
    coordinates: Tensor,
    mask: Tensor,
    num_neighbors: int,
    eps: float,
) -> tuple[Tensor, Tensor, Tensor]:
    prefix = coordinates.shape[:-2]
    num_points = coordinates.shape[-2]
    flat_batch = math.prod(prefix)
    output_shape = (*prefix, num_points, num_neighbors)
    coords_3d = coordinates.reshape(flat_batch, num_points, 3)
    mask_2d = mask.reshape(flat_batch, num_points)
    distances, indices, valid = _oops_masked_knn(coords_3d, mask_2d, num_neighbors, eps=eps)
    return (
        distances.reshape(output_shape),
        indices.reshape(output_shape),
        valid.reshape(output_shape),
    )


def _nested_masked_knn(
    coordinates: NestedTensor,
    mask: NestedTensor,
    num_neighbors: int,
    eps: float,
) -> tuple[NestedTensor, NestedTensor, NestedTensor]:
    r"""Rank sample-local candidates in fixed-size blocks of packed queries."""
    if coordinates.ndim < 3 or mask.ndim != coordinates.ndim - 1:
        raise ValueError("coordinates and mask must have shapes (..., N, 3) and (..., N)")
    sizes = coordinates.element_sizes()
    torch._check_value(sizes.shape[0] == mask.element_sizes().shape[0], lambda: "batch lengths must match")
    torch._assert_async((sizes[:, -1] == 3).all(), "coordinates must have three channels")
    torch._assert_async((sizes[:, :-1] == mask.element_sizes()).all(), "coordinates and mask must match")

    point_dim = coordinates.ndim - 3
    if coordinates.packed_dim_order[-1] != point_dim + 1 or len(coordinates.ragged_dims) == coordinates.ndim - 1:
        coordinates = torch.stack((coordinates[..., 0], coordinates[..., 1], coordinates[..., 2]), dim=-1)
    if mask.batch_first != coordinates.batch_first:
        mask = mask.transpose(0, 1)
    if mask.ragged_dims != coordinates.ragged_dims or mask.packed_dim_order != coordinates.packed_dim_order[:-1]:
        mask = mask.expand_as(coordinates[..., 0])

    values = coordinates.values()
    ragged = coordinates.ragged_dims
    position = next(i for i, dim in enumerate(coordinates.packed_dim_order) if dim == point_dim)
    segments = None
    if position < len(ragged):
        axis = 0
        device = values.device
        owners = coordinates.packed_batch_indices(device=device, dtype=torch.long)
        starts = coordinates.packed_offsets(device=device, dtype=torch.long)[owners]
        widths = sizes[:, point_dim].to(device)[owners]
        # A transposed prefix can put other packed axes after the point axis.
        suffix = ragged[position + 1 :]
        strides = sizes[:, list(suffix)].prod(1).to(device)[owners] if suffix else torch.ones_like(starts)
        if len(ragged) > 1:
            row = torch.arange(values.shape[0], device=device)
            starts = row - ((row - starts) // strides % widths) * strides
        capacity = coordinates.shape[0 if not coordinates.batch_first and coordinates.ndim == 3 else -2]
        segments = (capacity, starts[:, None], widths[:, None], strides[:, None])
    else:
        axis = 1 + position - len(ragged)

    distances, indices, valid = _masked_knn_eager(
        values.movedim(axis, -2), mask.values().movedim(axis, -1), num_neighbors, eps, segments
    )
    if ragged:
        wrap = coordinates.packed_with_static_tail
    else:
        wrap = coordinates[..., :1].expand(*((-1,) * (coordinates.ndim - 1)), num_neighbors).packed_like
    return wrap(distances.movedim(-2, axis)), wrap(indices.movedim(-2, axis)), wrap(valid.movedim(-2, axis))


def _masked_knn_eager(
    coordinates: Tensor,
    mask: Tensor,
    num_neighbors: int,
    eps: float,
    segments: tuple[int, Tensor, Tensor, Tensor] | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    r"""Rank by squared distance, then compute the differentiable norm on selected edges."""
    if coordinates.ndim < 2 or coordinates.ndim != mask.ndim + 1 or coordinates.shape[-1] != 3:
        raise ValueError("coordinates and mask must have shapes (..., N, 3) and (..., N)")
    for expected, actual in zip(coordinates.shape[:-1], mask.shape, strict=True):
        torch._check_value(expected == actual, lambda: "coordinates and mask must have matching point axes")
    num_points = coordinates.shape[-2]
    point_capacity = num_points if segments is None else segments[0]
    output_shape = (*mask.shape, num_neighbors)
    if num_neighbors == 0:
        return (
            coordinates[..., :1].expand(output_shape),
            torch.empty(output_shape, device=coordinates.device, dtype=torch.long),
            torch.empty(output_shape, device=coordinates.device, dtype=torch.bool),
        )

    truth = mask.bool()
    points = torch.where(truth.unsqueeze(-1), coordinates, 0.0)
    output_dtype = points.dtype
    # Cast before the query and target paths split so their gradients combine in float32.
    if output_dtype in (torch.float16, torch.bfloat16):
        points = points.float()
    x, y, z = points.detach().unbind(-1)
    num_selected_neighbors = torch.sym_min(point_capacity, num_neighbors)
    use_packed_topk = points.dtype == torch.float32 and point_capacity <= 0xFFFFFFFF
    local_indices = torch.arange(point_capacity, device=coordinates.device, dtype=torch.long)
    fp32_max = torch.finfo(torch.float32).max

    order_chunks: list[Tensor] = []
    valid_chunks: list[Tensor] = []
    for start in range(0, max(1, num_points), _KNN_QUERY_CHUNK):
        stop = start + _KNN_QUERY_CHUNK
        if segments is None:
            targets = truth.unsqueeze(-2)
            tx, ty, tz = x.unsqueeze(-2), y.unsqueeze(-2), z.unsqueeze(-2)
        else:
            _, starts, widths, strides = segments
            inside = local_indices < widths[start:stop]
            rows = starts[start:stop] + torch.where(inside, local_indices, 0) * strides[start:stop]
            targets = inside & truth[..., rows]
            tx, ty, tz = x[..., rows], y[..., rows], z[..., rows]
        chunk_valid = truth[..., start:stop].unsqueeze(-1) & targets
        dx = x[..., start:stop].unsqueeze(-1) - tx
        dy = y[..., start:stop].unsqueeze(-1) - ty
        dz = z[..., start:stop].unsqueeze(-1) - tz
        keys = dx.square().add_(dy.square()).add_(dz.square())
        if use_packed_topk:
            keys = (keys + 0.0).clamp(max=fp32_max).masked_fill(~chunk_valid, torch.inf)
            bits = (keys.view(torch.int32).to(torch.int64) & 0x7FFFFFFF) << 32
            packed = torch.topk(bits | local_indices, num_selected_neighbors, dim=-1, largest=False, sorted=True).values
            chunk_order = packed & 0xFFFFFFFF
        else:
            keys = keys.masked_fill(~chunk_valid, torch.inf)
            chunk_order = torch.argsort(keys, dim=-1, stable=True)[..., :num_selected_neighbors]
        order_chunks.append(chunk_order)
        valid_chunks.append(chunk_valid.gather(-1, chunk_order))

    order = order_chunks[0] if len(order_chunks) == 1 else torch.cat(order_chunks, dim=-2)
    valid = valid_chunks[0] if len(valid_chunks) == 1 else torch.cat(valid_chunks, dim=-2)
    indices = torch.where(valid, order, 0)
    if segments is not None:
        _, starts, _, strides = segments
        rows = starts + indices * strides
    else:
        rows = order
    selected_delta = points.unsqueeze(-2) - cast(Tensor, gather_nodes(points, rows))
    selected = smoothed_vector_norm(selected_delta, eps=eps, backend="eager")
    # Pad after computing distances. A missing neighbor must not read any
    # coordinates or contribute a gradient to the first point.
    padding = num_neighbors - num_selected_neighbors
    selected = F.pad(selected, (0, padding))
    indices = F.pad(indices, (0, padding))
    valid = F.pad(valid, (0, padding), value=False)
    filler = selected.detach().masked_fill(~valid, 0).amax(dim=-1, keepdim=True) + 1
    selected = torch.where(valid, selected, filler)

    return selected.to(output_dtype), indices, valid
