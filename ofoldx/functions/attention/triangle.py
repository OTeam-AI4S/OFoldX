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

r"""Triangle self-attention over projected pair heads."""

from __future__ import annotations

import math

from danling.tensors import NestedTensor
from torch import Tensor

from ..backend.cueq import cueq_triangle_attention
from ..backend.oops import OOpsUnsupportedError
from ..backend.resolve import resolve_tensor_backend
from .core import _align_attention_prefix, _attend, _prepare_attention_mask
from .oops import _oops_triangle_attention, _oops_triangle_heads


def triangle_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    triangle_bias: Tensor,
    attention_mask: Tensor | None = None,
    *,
    backend: str = "auto",
) -> Tensor:
    r"""
    Row-batched triangle self-attention over unscaled per-row attention heads.

    Args:
        query: Unscaled query heads ``(..., rows, cols, heads, head_size)``.
        key: Unscaled key heads ``(..., rows, cols, heads, head_size)``.
        value: Unscaled value heads ``(..., rows, cols, heads, head_size)``.
        triangle_bias: Per-head triangle bias ``(..., 1, heads, cols, cols)`` broadcast across rows.
        attention_mask: Optional boolean keep-mask ``(..., rows, cols)``; ``False`` keys are excluded.
        backend: Operator provider; see [ofoldx.functions.backend][].

    Returns:
        Unmerged attention heads ``(..., rows, cols, heads, head_size)``.
    """
    if not isinstance(query, NestedTensor):
        triangle_bias = _align_attention_prefix(triangle_bias, query.ndim, tail_dims=4)
        if attention_mask is not None:
            attention_mask = _align_attention_prefix(attention_mask, query.ndim - 2, tail_dims=2)
    automatic = backend == "auto"
    supported: tuple[str, ...]
    if isinstance(query, NestedTensor):
        # Triangle attention accepts ragged template groups with a nested bias.
        supported = ("oops", "sdpa", "eager")
        if automatic and not isinstance(triangle_bias, NestedTensor):
            supported = ("sdpa", "eager")
    else:
        supported = ("oops", "cueq", "apex", "deepspeed", "sdpa", "eager")
    resolved = resolve_tensor_backend(
        backend,
        tensors=(query, key, value, triangle_bias, attention_mask),
        supported=supported,
        public_default="sdpa",
        oops=_oops_triangle_attention,
    )
    if resolved == "oops":
        try:
            return _oops_triangle_heads(
                query,
                key,
                value,
                triangle_bias=triangle_bias,
                attention_mask=attention_mask,
            )
        except OOpsUnsupportedError:
            if not automatic:
                raise
            resolved = "sdpa"
    query_hm = query.transpose(-2, -3)
    key_hm = key.transpose(-2, -3)
    value_hm = value.transpose(-2, -3)
    if resolved == "cueq":
        if query_hm.is_cuda:
            return _cueq_triangle_heads(query_hm, key_hm, value_hm, triangle_bias, attention_mask)
        resolved = "sdpa"
    key_mask = None if attention_mask is None else attention_mask.unsqueeze(-2)
    normalized_mask = _prepare_attention_mask(query_hm, key_hm, value_hm, key_mask)
    if resolved in {"eager", "apex", "deepspeed"}:
        scale: float | None = None
    else:
        query_hm = query_hm / math.sqrt(query_hm.shape[-1])
        scale = 1.0
    output = _attend(
        query_hm,
        key_hm,
        value_hm,
        biases=(triangle_bias,),
        attention_mask=normalized_mask,
        dropout_p=0.0,
        scale=scale,
        backend=resolved,
        automatic=automatic,
    )
    return output.transpose(-2, -3)


def _cueq_triangle_heads(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    triangle_bias: Tensor,
    attention_mask: Tensor | None,
) -> Tensor:
    r"""Run cuEquivariance triangle attention on unscaled head-major tensors."""
    prefix_shape = query.shape[:-4]
    batch_size = math.prod(prefix_shape)
    num_rows, num_attention_heads, num_columns, head_size = query.shape[-4:]
    query = query.reshape(batch_size, num_rows, num_attention_heads, num_columns, head_size)
    key = key.reshape(batch_size, num_rows, num_attention_heads, num_columns, head_size)
    value = value.reshape(batch_size, num_rows, num_attention_heads, num_columns, head_size)
    target_bias_shape = (*prefix_shape, 1, num_attention_heads, num_columns, num_columns)
    bias = triangle_bias.expand(target_bias_shape)
    mask = None
    if attention_mask is not None:
        target_mask_shape = (*prefix_shape, num_rows, num_columns)
        mask = attention_mask.bool().expand(target_mask_shape)
        mask = mask.reshape(batch_size, num_rows, 1, 1, num_columns)
    output = cueq_triangle_attention(
        query,
        key,
        value,
        bias.reshape(batch_size, 1, num_attention_heads, num_columns, num_columns),
        mask,
        scale=head_size**-0.5,
    )
    if mask is not None:
        output = output.masked_fill(~mask.any(dim=-1, keepdim=True), 0)
    output = output.reshape(*prefix_shape, num_rows, num_attention_heads, num_columns, head_size)
    return output.transpose(-2, -3)
