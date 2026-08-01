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

r"""Axial MSA attention modules."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from torch import nn

from ....functions.backend import resolve_config_backend
from ...init import lecun_normal_
from ...normalization import LayerNorm
from ._chunks import _add_chunk, _apply_token_chunks
from .attention import SequenceWeight


def _msa_depth_divisor(msa: torch.Tensor) -> torch.Tensor:
    r"""Return per-item square-root MSA depth broadcastable over MSA rows, tokens, and heads."""
    return torch.ones_like(msa[:, :, :1, :1]).sum(dim=1, keepdim=True).clamp_min(1.0).sqrt()


class AxialMsaRowAttentionWithBias(nn.Module):
    r"""Row-wise MSA attention with pair representation bias and gating."""

    def __init__(
        self,
        msa_size: int = 256,
        pair_size: int = 128,
        num_attention_heads: int = 8,
        head_size: int = 32,
        normalize_by_msa_depth: bool = False,
        bias: bool = True,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.normalize_by_msa_depth = normalize_by_msa_depth
        self.msa_norm = LayerNorm(msa_size, bias=bias, backend=backend)
        self.pair_norm = LayerNorm(pair_size, bias=bias, backend=backend)
        self.sequence_weighting = SequenceWeight(msa_size, num_attention_heads, head_size, dropout=0.1)
        self.query_projection = nn.Linear(msa_size, num_attention_heads * head_size, bias=False)
        self.key_projection = nn.Linear(msa_size, num_attention_heads * head_size, bias=False)
        self.value_projection = nn.Linear(msa_size, num_attention_heads * head_size, bias=False)
        self.bias_projection = nn.Linear(pair_size, num_attention_heads, bias=False)
        self.gate_projection = nn.Linear(msa_size, num_attention_heads * head_size)
        self.output_projection = nn.Linear(num_attention_heads * head_size, msa_size)
        self.scaling = 1 / math.sqrt(head_size)
        self.num_attention_heads = num_attention_heads
        self.head_size = head_size
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.query_projection.weight)
        nn.init.xavier_uniform_(self.key_projection.weight)
        nn.init.xavier_uniform_(self.value_projection.weight)
        lecun_normal_(self.bias_projection.weight)
        nn.init.zeros_(self.gate_projection.weight)
        nn.init.ones_(self.gate_projection.bias)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def forward(
        self,
        msa: torch.Tensor,
        pair: torch.Tensor,
        msa_row_chunk_size: int = -1,
        token_chunk_size: int = -1,
    ) -> torch.Tensor:
        if isinstance(msa, NestedTensor) or isinstance(pair, NestedTensor):
            sequence_weights = self.sequence_weighting(msa, self.msa_norm, msa_row_chunk_size)
            return self._full(msa, pair, sequence_weights)
        batch_size, num_rows, num_tokens = msa.shape[:3]
        row_chunk_size = num_rows if self.training or msa_row_chunk_size <= 0 else msa_row_chunk_size
        column_chunk_size = num_tokens if self.training or token_chunk_size <= 0 else token_chunk_size
        sequence_weights = self.sequence_weighting(msa, self.msa_norm, msa_row_chunk_size)
        if not (0 < row_chunk_size < num_rows or 0 < column_chunk_size < num_tokens):
            return self._full(msa, pair, sequence_weights)

        for start in range(0, num_rows, row_chunk_size):
            rows = slice(start, start + row_chunk_size)
            msa_chunk = self.msa_norm(msa[:, rows])
            query_chunk = self.query_projection(msa_chunk).reshape(
                batch_size, -1, num_tokens, self.num_attention_heads, self.head_size
            )
            key_chunk = self._scaled_key(
                self.key_projection(msa_chunk).reshape(
                    batch_size, -1, num_tokens, self.num_attention_heads, self.head_size
                ),
                num_rows,
            )
            query_chunk = query_chunk * sequence_weights[:, rows].expand(-1, -1, -1, -1, self.head_size)
            logits = torch.einsum("bnihk,bnjhk->bijh", query_chunk, key_chunk)
            if start == 0:
                attention = logits
            else:
                attention = _add_chunk(attention, logits)
        attention = attention.to(logits.dtype)
        for start in range(0, num_tokens, column_chunk_size):
            query_rows = slice(start, start + column_chunk_size)
            bias_chunk = self.bias_projection(self.pair_norm(pair[:, query_rows]))
            attention[:, query_rows] = attention[:, query_rows] + bias_chunk
        attention = F.softmax(attention, dim=-2)

        for start in range(0, num_tokens, column_chunk_size):
            columns = slice(start, start + column_chunk_size)
            value_chunk = self.value_projection(self.msa_norm(msa[:, :, columns])).reshape(
                batch_size, num_rows, -1, self.num_attention_heads, self.head_size
            )
            values = torch.einsum("bijh,bnjhd->bnihd", attention[:, :, columns], value_chunk).reshape(
                batch_size, num_rows, num_tokens, -1
            )
            if start == 0:
                attended = values
            else:
                attended = _add_chunk(attended, values)
        attended = attended.to(values.dtype)
        for start in range(0, num_tokens, column_chunk_size):
            columns = slice(start, start + column_chunk_size)
            gate_chunk = torch.sigmoid(self.gate_projection(self.msa_norm(msa[:, :, columns])))
            chunk = self.output_projection(attended[:, :, columns] * gate_chunk)
            if start == 0:
                output = chunk.new_empty(msa.shape)
            output[:, :, columns] = chunk
        return output

    def _scaled_key(self, key: torch.Tensor, num_rows: int) -> torch.Tensor:
        if self.normalize_by_msa_depth:
            return key * self.scaling * (1.0 / math.sqrt(num_rows))
        return key * self.scaling

    def _full(self, msa: torch.Tensor, pair: torch.Tensor, sequence_weights: torch.Tensor) -> torch.Tensor:
        heads = (self.num_attention_heads, self.head_size)
        depth_scale = (1.0 / _msa_depth_divisor(msa)).unsqueeze(-1) if self.normalize_by_msa_depth else 1.0
        msa = self.msa_norm(msa)
        pair = self.pair_norm(pair)
        query = self.query_projection(msa).unflatten(-1, heads)
        key = self.key_projection(msa).unflatten(-1, heads) * (self.scaling * depth_scale)
        value = self.value_projection(msa).unflatten(-1, heads)
        bias = self.bias_projection(pair)
        gate = torch.sigmoid(self.gate_projection(msa))
        query = query * sequence_weights
        attention = torch.einsum("bsqhd,bskhd->bqkh", query, key) + bias
        attention = F.softmax(attention, dim=-2)
        attended = torch.einsum("bqkh,bskhd->bsqhd", attention, value).flatten(-2)
        return self.output_projection(gate * attended)


class AxialMsaColumnAttention(nn.Module):
    r"""Gated column-wise MSA attention over aligned sequences using scaled dot-product attention."""

    def __init__(
        self,
        msa_size: int = 256,
        num_attention_heads: int = 8,
        head_size: int = 32,
        bias: bool = True,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.msa_norm = LayerNorm(msa_size, bias=bias, backend=backend)
        self.query_projection = nn.Linear(msa_size, num_attention_heads * head_size, bias=False)
        self.key_projection = nn.Linear(msa_size, num_attention_heads * head_size, bias=False)
        self.value_projection = nn.Linear(msa_size, num_attention_heads * head_size, bias=False)
        self.gate_projection = nn.Linear(msa_size, num_attention_heads * head_size)
        self.output_projection = nn.Linear(num_attention_heads * head_size, msa_size)
        self.scaling = 1 / math.sqrt(head_size)
        self.num_attention_heads = num_attention_heads
        self.head_size = head_size
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.query_projection.weight)
        nn.init.xavier_uniform_(self.key_projection.weight)
        nn.init.xavier_uniform_(self.value_projection.weight)
        nn.init.zeros_(self.gate_projection.weight)
        nn.init.ones_(self.gate_projection.bias)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def forward(self, msa: torch.Tensor, chunk_size: int = -1) -> torch.Tensor:
        if not isinstance(msa, NestedTensor) and not self.training and 0 < chunk_size < msa.shape[-2]:
            return _apply_token_chunks(self._attend, msa, chunk_size)
        return self._attend(msa)

    def _attend(self, msa: torch.Tensor) -> torch.Tensor:
        heads = (self.num_attention_heads, self.head_size)
        msa = self.msa_norm(msa)
        query = self.query_projection(msa).unflatten(-1, heads) * self.scaling
        key = self.key_projection(msa).unflatten(-1, heads)
        value = self.value_projection(msa).unflatten(-1, heads)
        gate = torch.sigmoid(self.gate_projection(msa))
        attention = torch.einsum("bqihd,bkihd->bihqk", query, key)
        attention = F.softmax(attention, dim=-1)
        output = torch.einsum("bihqk,bkihd->bqihd", attention, value).flatten(-2)
        return self.output_projection(gate * output)


class AxialMsaColumnGlobalAttention(nn.Module):
    r"""Attend over every MSA row per token, optionally chunking tokens at evaluation."""

    def __init__(
        self,
        msa_size: int = 64,
        num_attention_heads: int = 8,
        head_size: int = 8,
        bias: bool = True,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.msa_norm = LayerNorm(msa_size, bias=bias, backend=backend)
        self.query_projection = nn.Linear(msa_size, num_attention_heads * head_size, bias=False)
        self.key_projection = nn.Linear(msa_size, head_size, bias=False)
        self.value_projection = nn.Linear(msa_size, head_size, bias=False)
        self.gate_projection = nn.Linear(msa_size, num_attention_heads * head_size)
        self.output_projection = nn.Linear(num_attention_heads * head_size, msa_size)
        self.scaling = 1 / math.sqrt(head_size)
        self.num_attention_heads = num_attention_heads
        self.head_size = head_size
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.query_projection.weight)
        nn.init.xavier_uniform_(self.key_projection.weight)
        nn.init.xavier_uniform_(self.value_projection.weight)
        nn.init.zeros_(self.gate_projection.weight)
        nn.init.ones_(self.gate_projection.bias)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def forward(self, msa: torch.Tensor, chunk_size: int = -1) -> torch.Tensor:
        if not isinstance(msa, NestedTensor) and not self.training and 0 < chunk_size < msa.shape[-2]:
            return _apply_token_chunks(self._attend, msa, chunk_size)
        return self._attend(msa)

    def _attend(self, msa: torch.Tensor) -> torch.Tensor:
        heads = (self.num_attention_heads, self.head_size)
        msa = self.msa_norm(msa)
        query = self.query_projection(msa).unflatten(-1, heads).mean(dim=1) * self.scaling
        key = self.key_projection(msa)
        value = self.value_projection(msa)
        gate = torch.sigmoid(self.gate_projection(msa))
        attention = torch.einsum("bihd,bkid->bihk", query, key)
        attention = F.softmax(attention, dim=-1)
        output = torch.einsum("bihk,bkid->bihd", attention, value).flatten(-2).unsqueeze(1)
        return self.output_projection(gate * output)
