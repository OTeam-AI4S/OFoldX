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

r"""DeepSpeed Evoformer attention adapter."""

from __future__ import annotations

from collections.abc import Sequence

from torch import Tensor

from ..backend.deepspeed import deepspeed_evoformer_attention
from .apex import _evoformer_pair_bias, _supports_evoformer_attention


def _deepspeed_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    biases: Sequence[Tensor] | None,
    attention_mask: Tensor | None,
) -> Tensor | None:
    r"""Run DS4Sci Evoformer attention when its tensor contract is satisfied."""
    if not _supports_evoformer_attention(query, key, value, biases, attention_mask):
        return None
    if query.shape[-2] <= 16 or query.shape[-1] > 64:
        return None
    if any(bias.dtype != query.dtype for bias in biases or ()):
        return None
    pair_bias = _evoformer_pair_bias(query, key, biases)
    mask_bias = None
    if attention_mask is not None:
        mask = attention_mask.unsqueeze(-3).to(dtype=query.dtype)
        mask_bias = (mask - 1) * 1e9
    deepspeed_biases: list[Tensor | None]
    if pair_bias is None:
        deepspeed_biases = [] if mask_bias is None else [mask_bias]
    else:
        deepspeed_biases = [mask_bias, pair_bias]
    output = deepspeed_evoformer_attention(
        query.transpose(-3, -2), key.transpose(-3, -2), value.transpose(-3, -2), deepspeed_biases
    )
    return output.transpose(-3, -2)
