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

r"""Triangle self-attention over pair representations."""

from __future__ import annotations

import math
import operator

import torch
from torch import Tensor, nn

from ...functions.attention import triangle_attention as dispatch_triangle_attention
from ..normalization import LayerNorm
from .multihead import GatedMultiheadAttentionProjection, MultiheadAttention
from .pair_bias import project_pair_bias

_HUGE_INFERENCE_PAIR_CELLS = 4_194_304
_TARGET_INFERENCE_PAIR_CELLS = 1_048_576


class TriangleAttention(nn.Module):
    r"""
    Triangle self-attention over the pair representation with a pair-derived per-head bias.

    Layer-norms the pair representation, attends along the key axis with a per-head triangle bias
    that is shared across the starting-node (row) axis, and applies a gated update. This is the
    attention half of a Pairformer triangle block; the row/column direction is fixed by how the caller
    orients ``pair`` before the call.

    Args:
        pair_size: Width of the pair-representation channel (query/key/value and output width).
        head_size: Per-head width of the attention.
        num_attention_heads: Number of attention heads.
        output_bias: Whether the attention output projection carries a learnable bias.
        gate_bias: Whether the output-gate projection carries a learnable bias.
        gate_bias_init: Initial value for the gate bias when ``gate_bias`` is set.
        bias_pair_dims: Source pair axes mapped to the bias query/key axes,
            independently of the oriented query/key/value pair input.
        backend: Operator provider; see [ofoldx.functions.backend][]. The ``oops`` backend uses the
            dedicated OOps-owned ``triangle_attention`` implementation.
    """

    def __init__(
        self,
        pair_size: int = 128,
        head_size: int = 32,
        num_attention_heads: int = 4,
        *,
        output_bias: bool = False,
        gate_bias: bool = False,
        gate_bias_init: float = 0.0,
        bias_pair_dims: tuple[int, int] = (-3, -2),
        chunk_size: int | None = None,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        if chunk_size is not None:
            chunk_size = operator.index(chunk_size)
            if chunk_size <= 0:
                raise ValueError("chunk_size must be positive")
        self.bias_pair_dims = bias_pair_dims
        self.chunk_size = chunk_size
        self.inference_pair_cell_chunk_size: int | None = _HUGE_INFERENCE_PAIR_CELLS
        self.pair_norm = LayerNorm(pair_size, backend=backend)
        self.bias_projection = nn.Linear(pair_size, num_attention_heads, bias=False)
        self.attention = MultiheadAttention(
            GatedMultiheadAttentionProjection(
                pair_size,
                num_attention_heads=num_attention_heads,
                head_size=head_size,
                query_bias=False,
                output_bias=output_bias,
                gate_bias=gate_bias,
                gate_bias_init=gate_bias_init,
            ),
            backend=backend,
        )

    def forward(
        self,
        pair: Tensor,
        pair_mask: Tensor | None = None,
        *,
        chunk_size: int | None = None,
    ) -> Tensor:
        r"""
        Layer-norm the pair, attend along the key axis with a per-head triangle bias, and gate the update.

        The triangle bias is a per-head projection of the normalized pair under
        ``bias_pair_dims``, broadcast across the starting-node row axis. The
        default uses ``b_{jk} = Linear(norm(pair)_{jk})``. Masked keys get a
        ``-inf`` additive bias so they are excluded from the softmax.

        Args:
            pair: Pair representation `[..., N, N, pair_size]`.
            pair_mask: Optional boolean keep-mask `[..., N, N]`; ``False`` key positions are excluded.
            chunk_size: Optional row chunk size along axis ``-3``.

        Returns:
            Additive attention update `[..., N, N, pair_size]`; the caller owns the outer residual.
        """
        effective_chunk = self.chunk_size if chunk_size is None else chunk_size
        if effective_chunk is not None:
            effective_chunk = operator.index(effective_chunk)
            if effective_chunk <= 0:
                raise ValueError("chunk_size must be positive")
        elif (
            not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and type(pair) is Tensor
            and pair.ndim >= 3
            and self.inference_pair_cell_chunk_size is not None
        ):
            pair_cells = math.prod(pair.shape[:-1])
            if pair_cells >= self.inference_pair_cell_chunk_size and pair.shape[-3] > 1:
                non_row_cells = max(1, pair_cells // pair.shape[-3])
                effective_chunk = max(1, _TARGET_INFERENCE_PAIR_CELLS // non_row_cells)

        bias_source = pair if self.bias_pair_dims == (-3, -2) else pair.movedim(self.bias_pair_dims, (-3, -2))
        triangle_bias = project_pair_bias(
            bias_source,
            norm=self.pair_norm,
            projection=self.bias_projection,
            output_layout="head_major",
        ).unsqueeze(-4)

        if effective_chunk is not None and type(pair) is Tensor and pair.ndim >= 3 and effective_chunk < pair.shape[-3]:
            num_rows = pair.shape[-3]
            inference = not torch.is_grad_enabled()
            output: Tensor | None = None
            pieces: list[Tensor] = []
            for start in range(0, num_rows, effective_chunk):
                rows = slice(start, min(start + effective_chunk, num_rows))
                norm_chunk = self.pair_norm(pair[..., rows, :, :])
                mask_chunk = (
                    None
                    if pair_mask is None
                    else (pair_mask if pair_mask.ndim < 2 or pair_mask.shape[-2] == 1 else pair_mask[..., rows, :])
                )
                chunk_out = self._attend(norm_chunk, triangle_bias, mask_chunk)
                if inference:
                    if output is None:
                        output = chunk_out.new_empty(pair.shape)
                    output[..., rows, :, :] = chunk_out
                else:
                    pieces.append(chunk_out)
            if output is not None:
                return output
            return torch.cat(pieces, dim=-3)

        return self._attend(self.pair_norm(pair), triangle_bias, pair_mask)

    def _attend(self, pair: Tensor, triangle_bias: Tensor, pair_mask: Tensor | None) -> Tensor:
        projection = self.attention.projection
        heads = dispatch_triangle_attention(
            *projection.project_heads(pair, pair, pair),
            triangle_bias,
            pair_mask,
            backend=self.attention.backend,
        )
        return projection.merge(heads, pair)
