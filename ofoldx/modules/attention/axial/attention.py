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

r"""Basic attention, sequence weighting, and chunking helpers."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from torch import nn


class Attention(nn.Module):
    r"""Standard multi-head dot-product attention."""

    def __init__(
        self,
        query_size: int,
        key_size: int,
        num_attention_heads: int,
        head_size: int,
        output_size: int,
    ) -> None:
        super().__init__()
        self.num_attention_heads = num_attention_heads
        self.head_size = head_size
        self.output_size = output_size
        self.query_projection = nn.Linear(query_size, num_attention_heads * head_size, bias=False)
        self.key_projection = nn.Linear(key_size, num_attention_heads * head_size, bias=False)
        self.value_projection = nn.Linear(key_size, num_attention_heads * head_size, bias=False)
        self.output_projection = nn.Linear(num_attention_heads * head_size, output_size)
        self.scaling = 1 / math.sqrt(head_size)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.query_projection.weight)
        nn.init.xavier_uniform_(self.key_projection.weight)
        nn.init.xavier_uniform_(self.value_projection.weight)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        chunk_size: int = -1,
    ) -> torch.Tensor:
        if (
            isinstance(query, NestedTensor)
            or any(isinstance(item, NestedTensor) for item in (key, value))
            or self.training
            or not 0 < chunk_size < query.shape[0]
        ):
            return self._attend(query, key, value)

        batch_size, num_queries = query.shape[:2]
        for start in range(0, batch_size, chunk_size):
            rows = slice(start, start + chunk_size)
            chunk = self._attend(query[rows], key[rows], value[rows])
            if start == 0:
                output = chunk.new_empty((batch_size, num_queries, self.output_size))
            output[rows] = chunk
        return output

    def _attend(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        heads = (self.num_attention_heads, self.head_size)
        q = self.query_projection(query).unflatten(-1, heads) * self.scaling
        k = self.key_projection(key).unflatten(-1, heads)
        v = self.value_projection(value).unflatten(-1, heads)
        attention = F.softmax(torch.einsum("...qhd,...khd->...hqk", q, k), dim=-1)
        output = torch.einsum("...hqk,...khd->...qhd", attention, v).flatten(-2)
        return self.output_projection(output)


class SequenceWeight(nn.Module):
    r"""Weight MSA rows against the query, normalizing over all rows even when chunked."""

    def __init__(self, msa_size: int, num_attention_heads: int, head_size: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.num_attention_heads = num_attention_heads
        self.head_size = head_size
        self.scaling = 1.0 / math.sqrt(self.head_size)
        self.query_projection = nn.Linear(msa_size, num_attention_heads * head_size)
        self.key_projection = nn.Linear(msa_size, num_attention_heads * head_size)
        self.dropout = nn.Dropout(dropout)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.query_projection.weight)
        nn.init.xavier_uniform_(self.key_projection.weight)

    def forward(self, msa: torch.Tensor, norm: nn.Module | None = None, chunk_size: int = 0) -> torch.Tensor:
        heads = (self.num_attention_heads, self.head_size)
        if isinstance(msa, NestedTensor):
            target = msa[:, 0]
            if norm is not None:
                target = norm(target)
            query = self.query_projection(target).unflatten(-1, heads).unsqueeze(1) * self.scaling
            key_input = norm(msa) if norm is not None else msa
            key = self.key_projection(key_input).unflatten(-1, heads)
            weights = torch.einsum("bqihd,bkihd->bkihq", query, key)
            return self.dropout(F.softmax(weights, dim=1))
        batch_size, num_rows, num_tokens = msa.shape[:3]
        query_msa = norm(msa[:, 0]) if norm is not None else msa[:, 0]
        query = (
            self.query_projection(query_msa).view(batch_size, 1, num_tokens, self.num_attention_heads, self.head_size)
            * self.scaling
        )
        if not self.training and 0 < chunk_size < num_rows:
            weights = query.new_empty((batch_size, num_rows, num_tokens, self.num_attention_heads, 1))
            for start in range(0, num_rows, chunk_size):
                rows = slice(start, start + chunk_size)
                key_input = norm(msa[:, rows]) if norm is not None else msa[:, rows]
                key = self.key_projection(key_input).view(
                    batch_size, -1, num_tokens, self.num_attention_heads, self.head_size
                )
                weights[:, rows] = torch.einsum("bqihd,bkihd->bkihq", query, key)
        else:
            key_input = norm(msa) if norm is not None else msa
            key = self.key_projection(key_input).view(
                batch_size, num_rows, num_tokens, self.num_attention_heads, self.head_size
            )
            weights = torch.einsum("bqihd,bkihd->bkihq", query, key)
        return self.dropout(F.softmax(weights, dim=1))
