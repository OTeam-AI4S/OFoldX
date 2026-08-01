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

r"""Eager PyTorch attention implementation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, overload

import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from torch import Tensor

from .core import _align_nested_bias, _attention_dtype, _attention_mask_view


def _nested_product(equation: str, left: NestedTensor, right: NestedTensor) -> Tensor:
    r"""Right-align attention prefixes after the logical batch axis."""
    batch_first = left.batch_first
    if not batch_first:
        left = left.transpose(0, 1)
    if not right.batch_first:
        right = right.transpose(0, 1)
    for _ in range(right.ndim - left.ndim):
        left = left.unsqueeze(1)
    for _ in range(left.ndim - right.ndim):
        right = right.unsqueeze(1)
    result = torch.einsum(equation, left, right)
    return result if batch_first else result.transpose(0, 1)


@overload
def _eager_attention(
    query_projection: Tensor,
    key_projection: Tensor,
    value_projection: Tensor,
    *,
    biases: Sequence[Tensor] | None,
    attention_mask: Tensor | None,
    dropout_p: float = ...,
    scale: float | None = ...,
    return_weights: Literal[False] = ...,
) -> Tensor: ...


@overload
def _eager_attention(
    query_projection: Tensor,
    key_projection: Tensor,
    value_projection: Tensor,
    *,
    biases: Sequence[Tensor] | None,
    attention_mask: Tensor | None,
    dropout_p: float = ...,
    scale: float | None = ...,
    return_weights: Literal[True],
) -> tuple[Tensor, Tensor]: ...


def _eager_attention(
    query_projection: Tensor,
    key_projection: Tensor,
    value_projection: Tensor,
    *,
    biases: Sequence[Tensor] | None,
    attention_mask: Tensor | None,
    dropout_p: float = 0.0,
    scale: float | None = None,
    return_weights: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    r"""
    Pure PyTorch attention with math-backend accumulation precision.

    Half and bfloat16 inputs accumulate in float32. Float64 inputs or biases preserve float64.
    Masked keys are excluded after additive biases are applied. Nested matrix
    products declare the query and key ragged axes of their actual results;
    softmax and dropout operate on the resulting packed attention weights.
    """
    head_size = query_projection.shape[-1]
    scale = head_size**-0.5 if scale is None else scale
    dtype = _attention_dtype(query_projection, biases)
    if dtype in (torch.float16, torch.bfloat16):
        dtype = torch.float32
    with torch.autocast(device_type=query_projection.device.type, enabled=False):
        logits: Tensor
        if isinstance(query_projection, NestedTensor):
            if not isinstance(key_projection, NestedTensor) or not isinstance(value_projection, NestedTensor):
                raise ValueError("nested eager attention requires NestedTensor q/k/v")
            # Unlike matmul, einsum broadcasts a singleton contraction. Check
            # both contracted axes against the real per-sample dimensions.
            key_sizes = key_projection.element_sizes()
            torch._assert_async(
                (
                    (query_projection.element_sizes()[:, -1] == key_sizes[:, -1])
                    & (value_projection.element_sizes()[:, -2] == key_sizes[:, -2])
                ).all(),
                "attention requires matching query/key channels and key/value lengths",
            )
            logits = _nested_product("...qd,...kd->...qk", query_projection.to(dtype), key_projection.to(dtype))
        else:
            logits = query_projection.to(dtype) @ key_projection.to(dtype).transpose(-1, -2)
        logits = logits * scale
        has_bias = biases is not None and len(biases) > 0
        if biases is not None:
            for bias in biases:
                logits = logits + _align_nested_bias(query_projection, bias).to(dtype=dtype)
        fully_masked = None
        if attention_mask is not None:
            mask = _attention_mask_view(query_projection, attention_mask)
            logits = logits.masked_fill(~mask, -torch.inf)
            if not has_bias:
                fully_masked = ~mask.any(dim=-1, keepdim=True)
        if has_bias:
            # An additive bias can exclude the last key kept by the mask.
            fully_masked = (logits == -torch.inf).all(dim=-1, keepdim=True)
        if fully_masked is not None:
            # Keep the softmax backward finite even when every key is excluded.
            logits = logits.masked_fill(fully_masked, 0)
        attention = logits.softmax(dim=-1)
        if fully_masked is not None and (has_bias or return_weights):
            # The caller already zeros mask-only output rows when weights are not requested.
            attention = attention.masked_fill(fully_masked, 0)
        if dropout_p:
            attention = F.dropout(attention, p=dropout_p, training=True)
        output: Tensor
        if isinstance(attention, NestedTensor) and isinstance(value_projection, NestedTensor):
            output = _nested_product("...qk,...kd->...qd", attention, value_projection.to(dtype)).to(
                value_projection.dtype
            )
        else:
            output = (attention @ value_projection.to(dtype)).to(value_projection.dtype)
        if return_weights:
            return output, attention
        return output
