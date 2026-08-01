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

r"""Topology-dispatched masked k-nearest neighbours."""

from __future__ import annotations

import math
import operator
from numbers import Real
from typing import Any, cast

import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from torch import Tensor

from .geometry import smoothed_vector_norm
from .nested import nested_like
from .oops import OOpsUnsupportedError, oops_kernel
from .resolve import resolve_tensor_backend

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
    Selected distances are ``sqrt(sum(delta**2) + eps)`` in the coordinate dtype.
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
    supported: tuple[str, ...] = ("eager",) if automatic and coordinates.dtype == torch.float64 else ("oops", "eager")
    resolved = resolve_tensor_backend(
        backend,
        tensors=(coordinates, mask),
        supported=supported,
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
        batch_axis = 0 if reference.batch_first else 1
        samples = tuple(
            _masked_knn_eager(sample, sample_mask, num_neighbors, eps)
            for sample, sample_mask in zip(reference.unbind(batch_axis), nested_mask.unbind(batch_axis), strict=True)
        )
        ragged = (0,) if 0 in reference.ragged_dims else ()
        outputs = [
            nested_like(reference, [sample[axis] for sample in samples], ragged_dims=ragged) for axis in range(3)
        ]
        return outputs[0], outputs[1], outputs[2]

    dense_coords = cast(Tensor, coordinates)
    dense_mask = cast(Tensor, mask)
    if resolved == "oops":
        try:
            return _dense_oops_masked_knn(dense_coords, dense_mask, num_neighbors, eps)
        except OOpsUnsupportedError:
            if not automatic:
                raise
    return _masked_knn_eager(dense_coords, dense_mask, num_neighbors, eps)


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
    if flat_batch == 0 or num_points == 0 or num_neighbors == 0:
        if not coordinates.is_cuda or coordinates.dtype == torch.float64:
            raise OOpsUnsupportedError("masked_knn requires CUDA float16, bfloat16, or float32 coordinates")
        return (
            coordinates.sum(dim=-1, keepdim=True).expand(output_shape),
            torch.empty(output_shape, device=coordinates.device, dtype=torch.long),
            torch.empty(output_shape, device=coordinates.device, dtype=torch.bool),
        )
    coords_3d = coordinates.reshape(flat_batch, num_points, 3)
    mask_2d = mask.reshape(flat_batch, num_points)
    distances, indices, valid = _oops_masked_knn(coords_3d, mask_2d, num_neighbors, eps=eps)
    return (
        distances.reshape(output_shape),
        indices.reshape(output_shape),
        valid.reshape(output_shape),
    )


def gather_nodes(
    nodes: Tensor | NestedTensor,
    neighbor_indices: Tensor | NestedTensor,
) -> Tensor | NestedTensor:
    r"""Gather sample-local node rows for a fixed-width neighbor list."""
    nested = isinstance(nodes, NestedTensor)
    if nested != isinstance(neighbor_indices, NestedTensor):
        raise TypeError("gather_nodes operands must both be dense or both be NestedTensor")
    if nested and not cast(NestedTensor, nodes).batch_first:
        reference = cast(NestedTensor, nodes)
        nested_indices = cast(NestedTensor, neighbor_indices)
        return nested_like(
            reference,
            [
                cast(Tensor, gather_nodes(sample.unsqueeze(0), indices.unsqueeze(0)))[0]
                for sample, indices in zip(reference.unbind(1), nested_indices.unbind(1), strict=True)
            ],
        )
    feature_size = nodes.shape[-1]
    num_neighbors = neighbor_indices.shape[-1]
    return torch.gather(
        nodes.unsqueeze(-2).expand(*((-1,) * (nodes.dim() - 1)), num_neighbors, feature_size),
        -3,
        neighbor_indices.unsqueeze(-1).expand(*((-1,) * neighbor_indices.dim()), feature_size),
    )


def _masked_knn_eager(
    coordinates: Tensor,
    mask: Tensor,
    num_neighbors: int,
    eps: float,
) -> tuple[Tensor, Tensor, Tensor]:
    r"""Rank by squared distance, then compute the differentiable norm on selected edges."""
    if coordinates.ndim < 2 or coordinates.shape[:-1] != mask.shape or coordinates.shape[-1] != 3:
        raise ValueError("coordinates and mask must have shapes (..., N, 3) and (..., N)")
    num_points = coordinates.shape[-2]
    output_shape = (*mask.shape, num_neighbors)
    if num_points == 0 or num_neighbors == 0:
        return (
            coordinates.sum(dim=-1, keepdim=True).expand(output_shape),
            torch.empty(output_shape, device=coordinates.device, dtype=torch.long),
            torch.empty(output_shape, device=coordinates.device, dtype=torch.bool),
        )

    truth = mask.bool()
    points = torch.where(truth.unsqueeze(-1), coordinates, 0.0)
    work_dtype = torch.float64 if coordinates.dtype == torch.float64 else torch.float32
    selection = points.detach().to(dtype=work_dtype)
    x, y, z = selection.unbind(-1)
    num_selected_neighbors = min(num_points, num_neighbors)
    use_packed_topk = work_dtype == torch.float32 and num_points <= 0xFFFFFFFF
    local_indices = torch.arange(num_points, device=coordinates.device, dtype=torch.int64) if use_packed_topk else None
    fp32_max = torch.finfo(torch.float32).max

    order_chunks: list[Tensor] = []
    valid_chunks: list[Tensor] = []
    for start in range(0, num_points, _KNN_QUERY_CHUNK):
        stop = min(start + _KNN_QUERY_CHUNK, num_points)
        chunk_valid = truth[..., start:stop].unsqueeze(-1) & truth.unsqueeze(-2)
        dx = x[..., start:stop].unsqueeze(-1) - x.unsqueeze(-2)
        dy = y[..., start:stop].unsqueeze(-1) - y.unsqueeze(-2)
        dz = z[..., start:stop].unsqueeze(-1) - z.unsqueeze(-2)
        keys = dx.square().add_(dy.square()).add_(dz.square())
        if use_packed_topk:
            assert local_indices is not None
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
    selected_delta = points.unsqueeze(-2) - cast(Tensor, gather_nodes(points, order))
    selected = smoothed_vector_norm(selected_delta, eps=eps, backend="eager")
    indices = torch.where(valid, order, torch.zeros_like(order))
    filler = selected.detach().masked_fill(~valid, 0).amax(dim=-1, keepdim=True) + 1
    selected = torch.where(valid, selected, filler)

    if num_selected_neighbors < num_neighbors:
        padding = num_neighbors - num_selected_neighbors
        selected = torch.cat((selected, filler.expand(*filler.shape[:-1], padding)), dim=-1)
        indices = F.pad(indices, (0, padding), value=0)
        valid = F.pad(valid, (0, padding), value=False)
    return selected, indices, valid
