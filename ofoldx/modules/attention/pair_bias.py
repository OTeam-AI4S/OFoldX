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

r"""Pair-derived attention biases and self-attention."""

from __future__ import annotations

from typing import Protocol, cast

import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from torch import Tensor, nn
from torch.autograd.function import FunctionCtx

from ...functions.normalization import layer_norm
from ...functions.pair import PairProjectionLayout, pair_norm_projection
from ..normalization import LayerNorm
from .multihead import GatedMultiheadAttentionProjection, MultiheadAttention


def project_pair_bias(
    pair: Tensor,
    *,
    norm: LayerNorm,
    projection: nn.Linear,
    output_layout: PairProjectionLayout = "head_major",
) -> Tensor:
    r"""Normalize ``pair`` and project bias-free head logits via ``pair_norm_projection`` when dense."""
    if (
        type(pair) is Tensor
        and pair.ndim >= 3
        and norm.weight is not None
        and projection.bias is None
        and projection.out_features > 0
    ):
        return pair_norm_projection(
            pair,
            norm.weight,
            norm.bias,
            projection.weight,
            eps=norm.eps,
            output_layout=output_layout,
            backend=norm.backend,
        )
    projected = projection(norm(pair))
    return projected if output_layout == "head_last" else projected.movedim(-1, -3)


class PerBlockPairBiasProjection(nn.Module):
    r"""
    Project one pair representation to packed per-block attention-bias logits.

    Each block owns a layer normalization and a bias-free projection to its attention heads. The
    projected logits are concatenated over blocks, block-major on the last axis.

    Args:
        pair_size: Width of the pair representation.
        num_blocks: Number of attention blocks.
        num_attention_heads: Number of attention heads per block.
        bias: Whether every block's layer normalization has a learnable bias.
        backend: Operator provider; see [ofoldx.functions.backend][].

    Examples:
        >>> import torch
        >>> from ofoldx.modules.attention import PerBlockPairBiasProjection
        >>> projection = PerBlockPairBiasProjection(pair_size=4, num_blocks=3, num_attention_heads=2)
        >>> projection(torch.randn(1, 5, 5, 4)).shape
        torch.Size([1, 5, 5, 6])
    """

    def __init__(
        self,
        *,
        pair_size: int,
        num_blocks: int,
        num_attention_heads: int,
        bias: bool = True,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.pair_norms = nn.ModuleList(LayerNorm(pair_size, bias=bias, backend=backend) for _ in range(num_blocks))
        self.bias_projections = nn.ModuleList(
            nn.Linear(pair_size, num_attention_heads, bias=False) for _ in range(num_blocks)
        )

    def forward(self, pair: Tensor | NestedTensor) -> Tensor | NestedTensor:
        r"""
        Project ``pair`` to the attention-bias logits of every block.

        Args:
            pair: Pair representation ``[..., pair_size]``.

        Returns:
            Logits ``[..., num_blocks * num_attention_heads]``.
        """
        if not self.bias_projections:
            return pair[..., :0]
        norms = [cast(LayerNorm, norm) for norm in self.pair_norms]
        projections = [cast(nn.Linear, projection) for projection in self.bias_projections]
        first_norm = norms[0]
        if any(norm.eps != first_norm.eps or norm.weight is None for norm in norms):
            return torch.cat(
                [projection(norm(pair)) for norm, projection in zip(norms, projections, strict=True)], dim=-1
            )

        # Fold W * gamma and W @ beta so all blocks share one normalization.
        # Keep the small affine products in working precision, including under autocast.
        weights = []
        biases = []
        has_bias = any(norm.bias is not None for norm in norms)
        for norm, projection in zip(norms, projections, strict=True):
            weight = projection.weight
            dtype = torch.float64 if weight.dtype == torch.float64 else torch.float32
            scale = cast(Tensor, norm.weight).to(dtype)
            weights.append((weight * scale).to(weight.dtype))
            if norm.bias is not None:
                biases.append((weight * norm.bias.to(dtype)).sum(dim=-1))
            elif has_bias:
                biases.append(weight.new_zeros(projection.out_features, dtype=dtype))

        packed_weight = torch.cat(weights)
        packed_bias = torch.cat(biases) if biases else None
        unit_weight = packed_weight.new_ones(pair.shape[-1])
        if type(pair) is Tensor and pair.ndim >= 3 and packed_weight.shape[0] > 0:
            projected = pair_norm_projection(
                pair,
                unit_weight,
                None,
                packed_weight,
                eps=first_norm.eps,
                output_layout="head_last",
                backend=first_norm.backend,
            )
        else:
            normalized = layer_norm(
                pair, first_norm.normalized_shape, unit_weight, None, first_norm.eps, backend=first_norm.backend
            )
            projected = F.linear(normalized, packed_weight)
        if packed_bias is None:
            return projected
        if isinstance(projected, NestedTensor):
            return projected.packed_like(_AddPairBias.apply(projected.values(), packed_bias))
        return _AddPairBias.apply(projected, packed_bias)


class PairBiasedSelfAttention(nn.Module):
    r"""
    Self-attention over the single representation with the pair representation as per-head bias.

    Layer-norms the single and pair inputs, projects the normalized pair to a per-head additive
    attention bias, and runs gated self-attention. It returns an additive attention update; the
    caller block owns the outer residual.

    Args:
        hidden_size: Width of the single-representation token channel.
        pair_size: Width of the pair-representation channel used to derive the bias.
        num_attention_heads: Number of attention heads.
        backend: Operator provider; see [ofoldx.functions.backend][].
    """

    def __init__(
        self,
        hidden_size: int = 384,
        pair_size: int = 128,
        num_attention_heads: int = 16,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.hidden_norm = LayerNorm(hidden_size, backend=backend)
        self.pair_norm = LayerNorm(pair_size, bias=True, backend=backend)
        self.bias_projection = nn.Linear(pair_size, num_attention_heads, bias=False)
        self.attention = MultiheadAttention(
            GatedMultiheadAttentionProjection(hidden_size, num_attention_heads=num_attention_heads, query_bias=True),
            backend=backend,
        )

    def forward(
        self,
        hidden: Tensor,
        pair: Tensor,
        pair_mask: Tensor | None = None,
    ) -> Tensor:
        r"""
        Layer-norm the inputs, project the pair bias, and return an additive attention update.

        The normalized ``pair`` is linearly projected to ``num_attention_heads`` channels and moved to
        `[..., num_attention_heads, N, N]` as the additive per-head bias; ``hidden`` then attends over its ``N``
        tokens under that bias.

        Args:
            hidden: Single representation `[..., N, hidden_size]`.
            pair: Pair representation `[..., N, N, pair_size]` supplying the attention bias.
            pair_mask: Optional boolean keep-mask `[..., N, N]` or `[..., N]`; ``False`` key positions
                are excluded from the softmax.

        Returns:
            Additive attention update `[..., N, hidden_size]`; the caller owns the outer residual.
        """
        normalized = self.hidden_norm(hidden)
        bias = project_pair_bias(pair, norm=self.pair_norm, projection=self.bias_projection, output_layout="head_major")
        return self.attention(normalized, biases=(bias,), attention_mask=pair_mask)


class _AddPairBiasContext(Protocol):
    bias_dtype: torch.dtype


@torch.compiler.allow_in_graph
class _AddPairBias(torch.autograd.Function):
    r"""Sum position gradients in the folded bias dtype without upcasting the projection."""

    generate_vmap_rule = True

    @staticmethod
    def forward(projected: Tensor, bias: Tensor) -> Tensor:
        return projected + bias.to(projected.dtype)

    @staticmethod
    def setup_context(ctx: _AddPairBiasContext, inputs: tuple[Tensor, Tensor], output: Tensor) -> None:
        ctx.bias_dtype = inputs[1].dtype

    @staticmethod
    def backward(ctx: _AddPairBiasContext, grad: Tensor) -> tuple[Tensor, Tensor]:
        axes = tuple(range(grad.ndim - 1))
        return grad, grad.sum(axes, dtype=ctx.bias_dtype) if axes else grad

    @staticmethod
    def jvp(ctx: FunctionCtx, projected: Tensor, bias: Tensor) -> Tensor:
        return projected + bias.to(projected.dtype)
