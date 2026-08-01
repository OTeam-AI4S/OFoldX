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

r"""Tied and untied biased axial attention over pair representations."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from torch import nn

from ....functions.attention import projected_attention
from ....functions.backend import resolve_config_backend
from ...init import lecun_normal_
from ...normalization import LayerNorm
from ._chunks import _add_chunk


def _pair_row_divisor(pair: torch.Tensor) -> torch.Tensor:
    r"""Return per-item token count broadcastable over pair columns, heads, and template axes."""
    return torch.ones_like(pair[..., :1]).sum(dim=-2, keepdim=True)


class BiasedAxialAttention(nn.Module):
    r"""Tied axial attention with a bias derived from pair features.

    A positive ``chunk_size`` bounds token slices in evaluation. The unnormalized
    variant uses a different axis convention and defaults to four tokens per slice.
    """

    def __init__(
        self,
        pair_size: int,
        bias_size: int,
        num_attention_heads: int,
        head_size: int,
        *,
        is_row: bool = True,
        bias: bool = True,
        use_norm_bias: bool = True,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.is_row = is_row
        self.use_norm_bias = use_norm_bias
        self.backend = resolve_config_backend(backend)
        self.pair_norm = LayerNorm(pair_size, bias=bias, backend=backend)
        self.bias_norm: nn.Module = LayerNorm(bias_size, bias=bias, backend=backend) if use_norm_bias else nn.Identity()
        self.query_projection = nn.Linear(pair_size, num_attention_heads * head_size, bias=False)
        self.key_projection = nn.Linear(pair_size, num_attention_heads * head_size, bias=False)
        self.value_projection = nn.Linear(pair_size, num_attention_heads * head_size, bias=False)
        self.bias_projection = nn.Linear(bias_size, num_attention_heads, bias=False)
        self.gate_projection = nn.Linear(pair_size, num_attention_heads * head_size)
        self.output_projection = nn.Linear(num_attention_heads * head_size, pair_size)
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

    def forward(self, pair: torch.Tensor, bias: torch.Tensor, chunk_size: int = -1) -> torch.Tensor:
        if not self.use_norm_bias:
            return self._forward_na(pair, bias, chunk_size)
        if self.is_row:
            pair = pair.transpose(-3, -2)
            bias = bias.transpose(-3, -2)
        if (
            not isinstance(pair, NestedTensor)
            and not isinstance(bias, NestedTensor)
            and not self.training
            and 0 < chunk_size < pair.shape[1]
        ):
            batch_size, num_tokens = pair.shape[:2]
            for start in range(0, num_tokens, chunk_size):
                rows = slice(start, start + chunk_size)
                pair_chunk = self.pair_norm(pair[:, rows])
                query = (
                    self.query_projection(pair_chunk).reshape(
                        batch_size, -1, num_tokens, self.num_attention_heads, self.head_size
                    )
                    * self.scaling
                )
                key = self.key_projection(pair_chunk).reshape(
                    batch_size, -1, num_tokens, self.num_attention_heads, self.head_size
                ) / float(num_tokens)
                logits = torch.einsum("bnihk,bnjhk->bijh", query, key)
                if start == 0:
                    attention = logits
                else:
                    attention = _add_chunk(attention, logits)
            attention = attention.to(logits.dtype)
            for start in range(0, num_tokens, chunk_size):
                rows = slice(start, start + chunk_size)
                bias_chunk = self.bias_norm(bias[:, rows])
                attention[:, rows] = attention[:, rows] + self.bias_projection(bias_chunk)
            attention = F.softmax(attention, dim=-2)
            for row_start in range(0, num_tokens, chunk_size):
                rows = slice(row_start, row_start + chunk_size)
                pair_chunk = self.pair_norm(pair[:, rows])
                value_chunk = self.value_projection(pair_chunk).reshape(
                    batch_size, -1, num_tokens, self.num_attention_heads, self.head_size
                )
                for column_start in range(0, num_tokens, chunk_size):
                    columns = slice(column_start, column_start + chunk_size)
                    attended = torch.einsum("bijh,bnjhd->bnihd", attention[:, columns], value_chunk).flatten(-2)
                    gate = torch.sigmoid(self.gate_projection(pair_chunk[:, :, columns]))
                    chunk = self.output_projection(gate * attended)
                    if row_start == column_start == 0:
                        output = chunk.new_empty(pair.shape)
                    output[:, rows, columns] = chunk
        else:
            output = self._attend(pair, bias)
        if self.is_row:
            output = output.transpose(-3, -2)
        return output

    def _forward_na(self, pair: torch.Tensor, bias: torch.Tensor, chunk_size: int = -1) -> torch.Tensor:
        if isinstance(pair, NestedTensor) or isinstance(bias, NestedTensor):
            heads = (self.num_attention_heads, self.head_size)
            if self.is_row:
                pair = pair.transpose(-3, -2)
            pair = self.pair_norm(pair)
            divisor = _pair_row_divisor(pair).sqrt()
            query = self.query_projection(pair).unflatten(-1, heads) * self.scaling
            key = (self.key_projection(pair) / divisor).unflatten(-1, heads)
            value = self.value_projection(pair).unflatten(-1, heads)
            gate = torch.sigmoid(self.gate_projection(pair))
            attention = F.softmax(
                self.bias_projection(bias) + torch.einsum("...nihk,...njhk->...ijh", query, key),
                dim=-2,
            )
            output = torch.einsum("...ijh,...kjhd->...ikhd", attention, value).flatten(-2)
            output = self.output_projection(gate * output)
            return output.transpose(-3, -2) if self.is_row else output
        batch_size, num_tokens = pair.shape[:2]
        if self.is_row:
            pair = pair.permute(0, 2, 1, 3)
        pair = self.pair_norm(pair)
        chunk_size = num_tokens if self.training else (chunk_size if chunk_size > 0 else 4)
        attention = torch.zeros(
            (batch_size, num_tokens, num_tokens, self.num_attention_heads),
            device=pair.device,
            dtype=torch.promote_types(pair.dtype, torch.float32) if chunk_size < num_tokens else pair.dtype,
        )
        for start in range(0, num_tokens, chunk_size):
            rows = slice(start, start + chunk_size)
            query = (
                self.query_projection(pair[:, rows]).reshape(
                    batch_size, -1, num_tokens, self.num_attention_heads, self.head_size
                )
                * self.scaling
            )
            key = self.key_projection(pair[:, rows]).reshape(
                batch_size, -1, num_tokens, self.num_attention_heads, self.head_size
            )
            key = key / math.sqrt(num_tokens)
            attention[:, rows] += self.bias_projection(bias[:, rows])
            attention = attention + torch.einsum("bnihk,bnjhk->bijh", query, key)
        attention = F.softmax(attention.to(pair.dtype), dim=-2)
        for start in range(0, num_tokens, chunk_size):
            columns = slice(start, start + chunk_size)
            value = self.value_projection(pair[:, columns]).reshape(
                batch_size, -1, num_tokens, self.num_attention_heads, self.head_size
            )
            gate = torch.sigmoid(self.gate_projection(pair[:, :, columns]))
            output_chunk = torch.einsum("bijh,bkjhd->bikhd", attention, value).reshape(
                batch_size, num_tokens, -1, self.num_attention_heads * self.head_size
            )
            chunk = self.output_projection(gate * output_chunk)
            if start == 0:
                output = chunk.new_empty(pair.shape)
            output[:, :, columns] = chunk
        if self.is_row:
            output = output.permute(0, 2, 1, 3)
        return output

    def _attend(self, pair: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        heads = (self.num_attention_heads, self.head_size)
        if isinstance(pair, NestedTensor) or isinstance(bias, NestedTensor) or self.backend in ("auto", "eager"):
            divisor = _pair_row_divisor(pair)
            pair = self.pair_norm(pair)
            bias = self.bias_norm(bias)
            query = self.query_projection(pair).unflatten(-1, heads) * self.scaling
            key = (self.key_projection(pair) / divisor).unflatten(-1, heads)
            value = self.value_projection(pair).unflatten(-1, heads)
            gate = torch.sigmoid(self.gate_projection(pair))
            attention = torch.einsum("...nihk,...njhk->...ijh", query, key) + self.bias_projection(bias)
            attention = F.softmax(attention, dim=-2)
            output = torch.einsum("...ijh,...njhd->...nihd", attention, value).flatten(-2)
            return self.output_projection(gate * output)
        pair = self.pair_norm(pair)
        bias = self.bias_norm(bias)
        query = self.query_projection(pair).unflatten(-1, heads) * self.scaling
        key = self.key_projection(pair).unflatten(-1, heads)
        value = self.value_projection(pair).unflatten(-1, heads)
        gate = torch.sigmoid(self.gate_projection(pair))
        leading = pair.shape[:-3]
        lead_count = len(leading)
        n1, n2 = pair.shape[-3], pair.shape[-2]
        order = (*range(lead_count), -2, -3, -4, -1)
        query_flat = query.permute(*order).reshape(*leading, self.num_attention_heads, n2, n1 * self.head_size)
        key_flat = key.permute(*order).reshape(*leading, self.num_attention_heads, n2, n1 * self.head_size)
        value_flat = value.permute(*order).reshape(*leading, self.num_attention_heads, n2, n1 * self.head_size)
        attention_bias = self.bias_projection(bias).permute(*range(lead_count), -1, -3, -2)
        output = projected_attention(
            query_flat,
            key_flat,
            value_flat,
            biases=(attention_bias,),
            attention_mask=None,
            dropout_p=0.0,
            scale=1.0,
            backend=self.backend,
        )
        output = output.reshape(*leading, self.num_attention_heads, n2, n1, self.head_size)
        output = output.permute(*range(lead_count), -2, -3, -4, -1).flatten(-2)
        return self.output_projection(gate * output)


class LengthNormalizedBiasedAxialAttention(BiasedAxialAttention):
    r"""Tied axial attention with RFdiffusion checkpoint normalization and pair-axis gating layout.

    The released RFdiffusion/RFantibody checkpoints normalize tied-attention keys by the square root
    of the token count and gate the transposed pair-axis attention output. Shared
    ``BiasedAxialAttention`` uses inverse token-count normalization and aligned pair-axis gating,
    matching RF2/RoseTTAFold2 checkpoints.
    """

    def _attend(self, pair: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        heads = (self.num_attention_heads, self.head_size)
        divisor = _pair_row_divisor(pair).sqrt()
        pair = self.pair_norm(pair)
        bias = self.bias_norm(bias)
        query = self.query_projection(pair).unflatten(-1, heads) * self.scaling
        key = (self.key_projection(pair) / divisor).unflatten(-1, heads)
        value = self.value_projection(pair).unflatten(-1, heads)
        gate = torch.sigmoid(self.gate_projection(pair))
        attention = torch.einsum("...nihk,...njhk->...ijh", query, key) + self.bias_projection(bias)
        attention = F.softmax(attention, dim=-2)
        output = torch.einsum("...ijh,...njhd->...nihd", attention, value).flatten(-2)
        output = output.transpose(-3, -2)
        return self.output_projection(gate * output)

    def forward(self, pair: torch.Tensor, bias: torch.Tensor, chunk_size: int = -1) -> torch.Tensor:
        r"""Return gated tied axial attention; ``chunk_size`` is accepted for the base interface."""
        del chunk_size
        if self.is_row:
            pair = pair.transpose(-3, -2)
            bias = bias.transpose(-3, -2)
        output = self._attend(pair, bias)
        if self.is_row:
            output = output.transpose(-3, -2)
        return output


class BiasedUntiedAxialAttention(nn.Module):
    r"""Untied axial attention with an additive pair-feature bias."""

    def __init__(
        self,
        pair_size: int,
        bias_size: int,
        num_attention_heads: int,
        head_size: int,
        is_row: bool = True,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.is_row = is_row
        self.backend = resolve_config_backend(backend)
        self.pair_norm = LayerNorm(pair_size, backend=backend)
        self.bias_norm = LayerNorm(bias_size, backend=backend)
        self.query_projection = nn.Linear(pair_size, num_attention_heads * head_size, bias=False)
        self.key_projection = nn.Linear(pair_size, num_attention_heads * head_size, bias=False)
        self.value_projection = nn.Linear(pair_size, num_attention_heads * head_size, bias=False)
        self.bias_projection = nn.Linear(bias_size, num_attention_heads, bias=False)
        self.gate_projection = nn.Linear(pair_size, num_attention_heads * head_size)
        self.output_projection = nn.Linear(num_attention_heads * head_size, pair_size)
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

    def forward(self, pair: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        heads = (self.num_attention_heads, self.head_size)
        if self.is_row:
            pair = pair.transpose(-3, -2)
            bias = bias.transpose(-3, -2)
        divisor = _pair_row_divisor(pair) if isinstance(pair, NestedTensor) else float(pair.shape[-2])
        pair = self.pair_norm(pair)
        bias = self.bias_norm(bias)
        query = self.query_projection(pair).unflatten(-1, heads) * self.scaling
        key = (self.key_projection(pair) / divisor).unflatten(-1, heads)
        value = self.value_projection(pair).unflatten(-1, heads)
        bias = self.bias_projection(bias)
        gate = torch.sigmoid(self.gate_projection(pair))
        attention = torch.einsum("...nihk,...njhk->...nijh", query, key) + bias.unsqueeze(-4)
        attention = F.softmax(attention, dim=-2)
        output = torch.einsum("...nijh,...njhd->...nihd", attention, value).flatten(-2)
        output = self.output_projection(gate * output)
        if self.is_row:
            output = output.transpose(-3, -2)
        return output
