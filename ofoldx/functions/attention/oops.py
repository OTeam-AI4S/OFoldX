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

r"""OOps attention adapter."""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import cast

import torch
from danling.tensors import NestedTensor
from torch import Tensor

from ..backend.oops import oops_kernel
from .core import _align_nested_bias, _sum_biases

_oops_pair_bias_attention = oops_kernel("pair_bias_attention")
_oops_gated_pair_bias_attention = oops_kernel("gated_pair_bias_attention")
_oops_triangle_attention = oops_kernel("triangle_attention")


def _oops_attention(
    query_projection: Tensor,
    key_projection: Tensor,
    value_projection: Tensor,
    *,
    biases: Sequence[Tensor] | None,
    attention_mask: Tensor | None,
    scale: float | None = 1.0,
) -> Tensor:
    r"""Apply OOps pair-bias attention to head-major projections."""
    return cast(
        Tensor,
        _oops_pair_bias_attention(
            query_projection,
            key_projection,
            value_projection,
            mask=attention_mask,
            pair_bias=_oops_bias(biases, query_projection),
            scale=scale,
        ),
    )


def _oops_gated_attention(
    single: Tensor,
    query_projection: Tensor,
    key_projection: Tensor,
    value_projection: Tensor,
    *,
    biases: Sequence[Tensor] | None,
    attention_mask: Tensor | None,
    gate_weight: Tensor,
    output_weight: Tensor,
    gate_bias: Tensor | None,
    output_bias: Tensor | None,
) -> Tensor:
    r"""Apply OOps gated pair-bias attention to pre-scaled, head-major projections."""
    return cast(
        Tensor,
        _oops_gated_pair_bias_attention(
            single=single,
            query=query_projection,
            key=key_projection,
            value=value_projection,
            mask=attention_mask,
            pair_bias=_oops_bias(biases, query_projection),
            gate_weight=gate_weight,
            output_weight=output_weight,
            gate_bias=gate_bias,
            output_bias=output_bias,
            scale=1.0,
        ),
    )


def _oops_triangle_heads(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    triangle_bias: Tensor,
    attention_mask: Tensor | None,
) -> Tensor:
    r"""Apply OOps triangle attention to unscaled heads in ``(..., rows, columns, heads, head_size)`` order."""
    mask = attention_mask.bool() if attention_mask is not None else None
    # OOps accepts matching bias precision or FP32. Only widen mismatched low-precision biases.
    if triangle_bias.dtype != query.dtype and triangle_bias.dtype in (torch.float16, torch.bfloat16):
        triangle_bias = triangle_bias.float()
    if not isinstance(query, NestedTensor):
        columns, num_heads = query.shape[-3:-1]
        triangle_bias = triangle_bias.expand(*query.shape[:-4], triangle_bias.shape[-4], num_heads, columns, columns)
    return cast(Tensor, _oops_triangle_attention(query, key, value, mask=mask, triangle_bias=triangle_bias))


def _oops_bias(biases: Sequence[Tensor] | None, query: Tensor) -> Tensor | None:
    r"""Sum additive biases in promoted bias precision and align their dense prefix with Q/K."""
    if not biases:
        return None
    if len(biases) == 1:
        bias = biases[0]
    else:
        bias_dtype = functools.reduce(torch.promote_types, (value.dtype for value in biases))
        bias = _sum_biases([_align_nested_bias(query, value).to(dtype=bias_dtype) for value in biases])
    if isinstance(query, NestedTensor):
        if not isinstance(bias, NestedTensor):
            raise ValueError("nested OOps attention requires NestedTensor pair bias")
        return bias
    if isinstance(bias, NestedTensor):
        raise ValueError("dense OOps attention cannot use NestedTensor pair bias")
    if bias.ndim < query.ndim:
        bias = bias.reshape((1,) * (query.ndim - bias.ndim) + bias.shape)
    if query.ndim > 5:
        # OOps flattens these leading batch axes; the trailing group/head/Q/K axes may broadcast.
        bias = bias.expand(*query.shape[:-4], *bias.shape[-4:])
    return bias
