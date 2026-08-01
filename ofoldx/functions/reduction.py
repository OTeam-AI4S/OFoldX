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

r"""Backend-dispatched reduction operators."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import torch
from danling.tensors import NestedTensor
from torch import Tensor
from torch.autograd.function import once_differentiable

from .backend.oops import OOpsUnsupportedError, oops_kernel
from .backend.resolve import resolve_tensor_backend

_oops_weighted_mean = oops_kernel("weighted_mean")
_oops_indexed_sum = oops_kernel("indexed_sum")
_oops_segment_softmax_csr = oops_kernel("segment_softmax_csr")


def weighted_mean(values: Tensor, weights: Tensor, *, backend: str = "auto") -> Tensor:
    r"""Reduce the final observation axis with nonnegative broadcast coefficients."""
    resolved = resolve_tensor_backend(
        backend,
        tensors=(values, weights),
        supported=("oops", "eager"),
        public_default="eager",
        oops=_oops_weighted_mean,
    )
    orig_values, orig_weights = values, weights
    if isinstance(values, NestedTensor) and not isinstance(weights, NestedTensor):
        values, weights = _weighted_mean_mixed(values, weights, resolved)
    elif isinstance(weights, NestedTensor) and not isinstance(values, NestedTensor):
        weights, values = _weighted_mean_mixed(weights, values, resolved)
    if resolved == "oops":
        try:
            return cast(Tensor, _oops_weighted_mean(values, weights))
        except OOpsUnsupportedError:
            if backend != "auto":
                raise
            resolved = "eager"
            values, weights = orig_values, orig_weights
            if isinstance(values, NestedTensor) and not isinstance(weights, NestedTensor):
                values, weights = _weighted_mean_mixed(values, weights, resolved)
            elif isinstance(weights, NestedTensor) and not isinstance(values, NestedTensor):
                weights, values = _weighted_mean_mixed(weights, values, resolved)
    if isinstance(values, NestedTensor) and not isinstance(weights, NestedTensor) and weights.numel() == 1:
        weights = weights.reshape(())
    elif isinstance(values, NestedTensor) or isinstance(weights, NestedTensor):
        values, weights = torch.broadcast_tensors(values, weights)
    if isinstance(values, NestedTensor):
        layout = values
        if isinstance(weights, NestedTensor) and weights.packed_dim_order != layout.packed_dim_order:
            weights = weights.expand_as(layout)
        packed_weights = weights.values() if isinstance(weights, NestedTensor) else weights
        rank = layout.dim() - 1
        ragged = layout.ragged_dims
        order = layout.packed_dim_order
        if rank == 0:
            return cast(
                Tensor, _WeightedMean.apply(layout.values().unsqueeze(-1), packed_weights.unsqueeze(-1), None, 0)
            )
        if ragged and ragged == tuple(range(len(ragged))) and order == tuple(range(rank)) and rank - 1 not in ragged:
            result = _WeightedMean.apply(layout.values(), packed_weights, None, 0)
            return layout.packed_with_static_tail(result)
        if ragged == (rank - 1,) and order == (rank - 1, *range(rank - 1)):
            groups = layout.packed_batch_indices(device=layout.device)
            count = layout.packed_offsets().numel() - 1
            result = indexed_weighted_mean(layout.values(), packed_weights, groups, count)
            return result if layout.batch_first else result.movedim(0, min(1, result.dim() - 1))
        if (
            ragged == (rank - 2, rank - 1)
            and order == (*ragged, *range(rank - 2))
            and (layout.batch_first or rank == 2)
        ):
            offsets = layout.ragged_level_offsets(-1, device=layout.device, dtype=torch.long)
            count = offsets.numel() - 1
            groups = torch.repeat_interleave(
                torch.arange(count, device=layout.device),
                offsets[1:] - offsets[:-1],
                output_size=layout.values().shape[0],
            )
            result = indexed_weighted_mean(layout.values(), packed_weights, groups, count)
            output = layout.packed_with_lengths(result, layout.element_sizes()[:, ragged[0]])
            return output.movedim(1, ragged[0] + 1) if layout.batch_first and ragged[0] else output

        def mean_by_row(groups: Tensor, lengths: Tensor) -> Tensor:
            return indexed_weighted_mean(layout.values().flatten(), packed_weights.flatten(), groups, lengths.numel())

        axis = 0 if not layout.batch_first and rank == 1 else rank
        return packed_reduction(layout, (axis,), mean_by_row)
    return cast(Tensor, _WeightedMean.apply(values, weights, None, 0))


def packed_reduction(values: NestedTensor, dim: tuple[int, ...], reduce: Callable[[Tensor, Tensor], Tensor]) -> Tensor:
    r"""Reduce arbitrary packed axes using one group per retained coordinate, including empty groups."""
    normalized_dim = tuple(axis % values.ndim for axis in dim)
    layout = torch.ones_like(values, dtype=torch.long).sum(dim=dim, keepdim=True)
    lengths = layout.values() if isinstance(layout, NestedTensor) else layout
    labels = torch.arange(lengths.numel(), device=values.device).view_as(lengths)
    if isinstance(layout, NestedTensor):
        groups = layout.packed_like(labels).expand_as(values)
    else:
        groups = values.nested_like(labels.expand(values.shape), strict=False)
    result = reduce(groups.values().flatten(), lengths.flatten()).view_as(lengths)
    if isinstance(layout, NestedTensor):
        result = layout.packed_like(result)
    result = result.squeeze(dim)
    if not values.batch_first and 0 in normalized_dim and result.ndim > 1:
        return result.transpose(0, 1)
    return result


def indexed_weighted_mean(values: Tensor, weights: Tensor, index: Tensor, num_groups: int) -> Tensor:
    r"""Take a weighted mean of the leading-axis slices in each indexed group."""
    return cast(Tensor, _WeightedMean.apply(values, weights, index, num_groups))


def indexed_sum(
    values: Tensor,
    index: Tensor,
    num_groups: int,
    dim: int = 0,
    *,
    sorted_indices: bool = False,
    backend: str = "auto",
) -> Tensor:
    r"""
    Sum slices along ``dim`` into the groups identified by ``index``.

    Args:
        values: Values whose slices along ``dim`` are summed independently.
        index: One-dimensional group index for every slice along ``dim``.
        num_groups: Number of output groups, including empty groups.
        dim: Axis of the input slices and the output groups.
        sorted_indices: Whether ``index`` is guaranteed non-decreasing.
        backend: Operator provider.

    Returns:
        Sums in the input dtype and device, with ``num_groups`` entries along ``dim``.
    """
    leading = values.movedim(dim, 0)
    resolved = resolve_tensor_backend(
        backend,
        tensors=(leading, index),
        supported=("oops", "eager"),
        public_default="eager",
        oops=_oops_indexed_sum,
    )
    if resolved == "oops":
        try:
            output = cast(Tensor, _oops_indexed_sum(leading, index, num_groups, sorted_indices=sorted_indices))
            return output.movedim(0, dim)
        except OOpsUnsupportedError:
            if backend != "auto":
                raise
    output = values.new_zeros((num_groups, *leading.shape[1:]))
    output.index_add_(0, index, leading)
    return output.movedim(0, dim)


def grouped_softmax(
    values: Tensor,
    index: Tensor,
    num_groups: int,
    dim: int = 0,
    *,
    backend: str = "auto",
) -> Tensor:
    r"""
    Normalize slices along ``dim`` within their indexed groups.

    Args:
        values: Logits whose slices along ``dim`` are normalized independently.
        index: One-dimensional group index for every slice along ``dim``.
        num_groups: Number of groups, including empty groups.
        dim: Axis of the slices grouped by ``index``.
        backend: Operator provider.

    Returns:
        Probabilities with the input shape, dtype and device.
    """
    leading = values.movedim(dim, 0)
    resolved = resolve_tensor_backend(
        backend,
        tensors=(leading, index),
        supported=("oops", "eager"),
        public_default="eager",
        oops=_oops_segment_softmax_csr,
    )
    if resolved == "oops":
        try:
            num_edges = leading.shape[0]
            already_sorted = (
                not torch.compiler.is_compiling()
                and not (leading.is_cuda and torch.cuda.is_current_stream_capturing())
                and (num_edges <= 1 or bool((index[1:] >= index[:-1]).all()))
            )
            if already_sorted:
                sorted_index = index
                sorted_logits = leading
                order = None
            else:
                order = torch.argsort(index, stable=True)
                sorted_index = index.index_select(0, order)
                sorted_logits = leading.index_select(0, order)
            counts = index.new_zeros(num_groups, dtype=torch.int64)
            counts.scatter_add_(0, sorted_index.long(), torch.ones_like(sorted_index, dtype=torch.int64))
            row_offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
            sorted_probs = cast(
                Tensor,
                _oops_segment_softmax_csr(sorted_logits, row_offsets, segment_ids=sorted_index),
            )
            if order is not None:
                inverse = torch.empty_like(order)
                inverse.scatter_(0, order, torch.arange(num_edges, device=order.device, dtype=order.dtype))
                sorted_probs = sorted_probs.index_select(0, inverse)
            return sorted_probs.movedim(0, dim)
        except OOpsUnsupportedError:
            if backend != "auto":
                raise
    if leading.dtype in (torch.float16, torch.bfloat16):
        leading = leading.float()
    expanded = index.reshape(index.shape[0], *((1,) * (leading.ndim - 1))).expand_as(leading)
    maxima = leading.new_full((num_groups, *leading.shape[1:]), -torch.inf)
    maxima.scatter_reduce_(0, expanded, leading, reduce="amax", include_self=True)
    exponentials = (leading - maxima.index_select(0, index)).exp()
    denominators = indexed_sum(exponentials, index, num_groups, backend="eager")
    return (exponentials / denominators.index_select(0, index)).to(values.dtype).movedim(0, dim)


def _weighted_mean_mixed(layout: NestedTensor, dense: Tensor, backend: str) -> tuple[NestedTensor, Tensor]:
    r"""Align sample axes independently of the batch and discard dense padding."""
    batch = 0 if layout.batch_first else 1
    aligned = dense
    if dense.ndim < layout.ndim:
        aligned = dense.reshape((1,) * (layout.ndim - dense.ndim - 1) + dense.shape).unsqueeze(batch)
    extra = aligned.ndim - layout.ndim
    dense_shape = (aligned.shape[:batch] + aligned.shape[batch + 1 :])[extra:]
    nested_shape = layout.shape[:batch] + layout.shape[batch + 1 :]
    padded = any(dense_shape[axis] != 1 and dense_shape[axis] == nested_shape[axis] for axis in layout.ragged_dims)
    if backend == "oops" and not padded:
        return layout, dense
    if extra:
        layout = layout.transpose(0, batch)
        for _ in range(extra):
            layout = layout.unsqueeze(1)
        layout = layout.transpose(0, batch)
    if padded:
        shape = torch.broadcast_shapes(aligned.shape, layout.shape)
        template = layout if layout.shape == shape else cast(NestedTensor, layout.expand(shape))
        dense = template.nested_like(aligned.expand(shape), strict=False)
    return layout, dense


class _WeightedMean(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, values: Tensor, weights: Tensor, row_groups: Tensor | None, num_groups: int) -> Tensor:
        def reduce_sum(value: Tensor) -> Tensor:
            if row_groups is None:
                return value.sum(-1, keepdim=True)
            output = value.new_zeros((num_groups, *value.shape[1:]))
            return output.index_add(0, row_groups, value)

        work = torch.float64 if (values.dtype == torch.float64 or weights.dtype == torch.float64) else torch.float32
        x, w = torch.broadcast_tensors(values.to(work), weights.to(work))
        x = torch.where((w == 0) & ~torch.isfinite(x), 0.0, x)
        denominator = reduce_sum(w)
        present = denominator > 0
        mean = reduce_sum(x * w) / torch.where(present, denominator, 1.0)
        mean = torch.where(present, mean, 0.0)
        ctx.save_for_backward(values, weights, mean, denominator, row_groups)
        dtype = torch.promote_types(values.dtype, weights.dtype) if weights.is_floating_point() else values.dtype
        result = torch.where(present, mean, float("nan")).to(dtype)
        return result.squeeze(-1) if row_groups is None else result

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, gradient: Tensor) -> tuple[Tensor, Tensor | None, None, None]:
        values, weights, mean, denominator, row_groups = ctx.saved_tensors
        work = denominator.dtype
        x, w = torch.broadcast_tensors(values.to(work), weights.to(work))
        if row_groups is None:
            g = gradient.to(work).unsqueeze(-1)
        else:
            g = gradient.to(work).index_select(0, row_groups)
            mean = mean.index_select(0, row_groups)
            denominator = denominator.index_select(0, row_groups)
        x = torch.where((w == 0) & ~torch.isfinite(x), 0.0, x)
        present = denominator > 0
        safe_denominator = torch.where(present, denominator, 1.0)
        gx = g * (w / safe_denominator)
        gx = torch.where(present & (w != 0), gx, 0.0).sum_to_size(values.shape).to(values.dtype)
        weight_gradient = None
        if weights.is_floating_point():
            gw = g * ((x - mean) / safe_denominator)
            weight_gradient = torch.where(present, gw, 0.0).sum_to_size(weights.shape).to(weights.dtype)
        return gx, weight_gradient, None, None
