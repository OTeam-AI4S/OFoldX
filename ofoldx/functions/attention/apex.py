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

r"""Apex Evoformer attention adapter."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

from ..backend.apex import apex_evoformer_attention, apex_evoformer_attention_supported


def _supports_evoformer_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    biases: Sequence[Tensor] | None,
    attention_mask: Tensor | None,
) -> bool:
    r"""Return whether q/k/v and mask have the shared Evoformer-kernel contract."""
    if query.dim() != 5 or not query.is_cuda or query.dtype not in {torch.float16, torch.bfloat16}:
        return False
    if query.shape != key.shape or key.shape != value.shape:
        return False
    # Pair biases broadcast from the right. Both [S,H,Q,K] and [B,S,H,Q,K]
    # vary by group when S > 1, while Evoformer kernels share a single bias.
    if any(bias.ndim >= 4 and bias.shape[-4] != 1 for bias in biases or ()):
        return False
    return attention_mask is None or (attention_mask.ndim == 4 and attention_mask.shape[-2] == 1)


def _evoformer_pair_bias(
    query: Tensor,
    key: Tensor,
    biases: Sequence[Tensor] | None,
) -> Tensor | None:
    r"""Broadcast pair biases to the layout shared by Apex and DeepSpeed."""
    if not biases:
        return None
    from .core import _sum_biases

    target_shape = (query.shape[0], 1, query.shape[-3], query.shape[-2], key.shape[-2])
    return _sum_biases(biases).expand(target_shape)


def _apex_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    biases: Sequence[Tensor] | None,
    attention_mask: Tensor | None,
) -> Tensor | None:
    r"""Run Apex OpenFold attention when its scheduler accepts the exact shape."""
    if not _supports_evoformer_attention(query, key, value, biases, attention_mask):
        return None
    if any(bias.dtype not in (query.dtype, torch.float32) for bias in biases or ()):
        return None
    training = torch.is_grad_enabled() and any(tensor.requires_grad for tensor in (query, key, value, *(biases or ())))
    if not apex_evoformer_attention_supported(query.shape, training=training):
        return None
    bias = _evoformer_pair_bias(query, key, biases)
    if bias is None:
        bias = query.new_zeros(query.shape[0], 1, query.shape[-3], query.shape[-2], key.shape[-2])
    mask = None
    if attention_mask is not None:
        mask = attention_mask.unsqueeze(-3).to(dtype=query.dtype)
    return apex_evoformer_attention(
        query,
        key,
        value,
        mask,
        bias,
        training=training,
    )
