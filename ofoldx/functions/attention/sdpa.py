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

r"""PyTorch scaled-dot-product attention implementation."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from torch import Tensor

from .core import _attention_dtype, _attention_mask_view, _sum_biases
from .eager import _eager_attention


def _sdpa_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    biases: Sequence[Tensor] | None,
    attention_mask: Tensor | None,
    dropout_p: float = 0.0,
    scale: float | None,
) -> Tensor:
    r"""Run PyTorch scaled-dot-product attention, retaining packed sequence boundaries."""
    if isinstance(query, NestedTensor):
        if not isinstance(key, NestedTensor) or not isinstance(value, NestedTensor):
            raise ValueError("nested SDPA attention requires NestedTensor q/k/v")
        native_packed = (
            query.is_cuda
            and query.dtype in {torch.float16, torch.bfloat16, torch.float32}
            and (biases is None or len(biases) == 0)
            and attention_mask is None
            and all(
                tensor.dim() == 4
                and tensor.batch_first
                and tensor.ragged_dims == (1,)
                and tensor.packed_dim_order == (1, 0, 2)
                for tensor in (query, key, value)
            )
            and query.shape[-3] == key.shape[-3] == value.shape[-3]
            and query.shape[-1] == key.shape[-1] == value.shape[-1]
            # Packed CUTLASS heads must start on 16-byte boundaries.
            and query.shape[-1] * query.element_size() % 16 == 0
        )
        if native_packed:
            # Flat kernels cannot express this per-sequence K/V invariant with
            # ordinary tensor shapes; retain the boundary correspondence explicitly.
            torch._assert_async(
                (key.packed_offsets() == value.packed_offsets()).all(),
                "packed attention requires matching key/value sequence boundaries",
            )
            query_offsets = query.packed_offsets(device=query.device, dtype=torch.int32)
            key_offsets = key.packed_offsets(device=key.device, dtype=torch.int32)
            with torch.autocast(device_type=query.device.type, enabled=False):
                output = torch.ops.aten._efficient_attention_forward(
                    query.values().unsqueeze(0),
                    key.values().unsqueeze(0),
                    value.values().unsqueeze(0),
                    None,
                    query_offsets,
                    key_offsets,
                    query.shape[-2],
                    key.shape[-2],
                    dropout_p,
                    0,
                    query.requires_grad or key.requires_grad or value.requires_grad,
                    scale=scale,
                )[0]
            return query.packed_like(output.squeeze(0))
        return _eager_attention(
            query,
            key,
            value,
            biases=biases,
            attention_mask=attention_mask,
            dropout_p=dropout_p,
            scale=scale,
        )

    mask = _attention_mask_view(query, attention_mask) if attention_mask is not None else None
    attention_bias: Tensor | None
    if biases:
        bias_dtype = _attention_dtype(query, biases)
        # SDPA expects matrix axes even for a bias shared by all queries.
        attention_bias = torch.atleast_2d(_sum_biases([bias.to(dtype=bias_dtype) for bias in biases]))
        if mask is not None:
            attention_bias = attention_bias.masked_fill(~mask, -torch.inf)
    else:
        attention_bias = mask
    if (
        attention_bias is not None
        and attention_bias.dtype != torch.bool
        and attention_bias.dtype != query.dtype
        and ((query.is_cuda and not torch.is_autocast_enabled("cuda")) or attention_bias.dtype == torch.float64)
    ):
        compute_dtype = attention_bias.dtype
        with torch.autocast(device_type=query.device.type, enabled=False):
            return F.scaled_dot_product_attention(
                query.to(dtype=compute_dtype),
                key.to(dtype=compute_dtype),
                value.to(dtype=compute_dtype),
                attn_mask=attention_bias.contiguous(),
                dropout_p=dropout_p,
                scale=scale,
            ).to(dtype=value.dtype)
    return F.scaled_dot_product_attention(query, key, value, attn_mask=attention_bias, dropout_p=dropout_p, scale=scale)
