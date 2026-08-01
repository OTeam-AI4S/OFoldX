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

r"""Pair-representation triangle updates and stacks."""

from __future__ import annotations

import operator
from collections.abc import Callable
from typing import Literal

import torch
from danling.tensors import NestedTensor
from torch import Tensor, is_grad_enabled, nn

from ..functions.backend import resolve_config_backend
from ..functions.pair import residual_add
from ..functions.pair import triangle_multiplication as dispatch_triangle_multiplication
from .attention import TriangleAttention
from .compilation import HomogeneousBlockRegions
from .dropout import StructuredDropout
from .init import lecun_normal_
from .normalization import LayerNorm
from .transition import Transition


def _pair_row_divisor(pair: Tensor) -> Tensor:
    r"""Return per-item token count broadcastable over pair columns and axes."""
    return torch.ones_like(pair[..., :1]).sum(dim=-2, keepdim=True)


class TriangleMultiplication(nn.Module):
    r"""
    Triangle multiplicative update for the pair representation.

    Forms gated left/right factors from the normalized pair, contracts them over a shared node to mix
    pairwise information along triangle edges, then norms, projects back, and gates by the input. It returns
    an additive triangle update; the caller block owns the outer residual. ``direction`` selects the edges
    the contraction runs over; both directions are the same operation on a different node index.

    Args:
        pair_size: Width of the input/output pair-representation channel.
        hidden_size: Width of the intermediate left/right factors.
        direction: ``"outgoing"`` contracts as ``ikh,jkh->ijh`` (edges leaving both nodes), ``"incoming"`` as
            ``kih,kjh->ijh`` (edges entering both nodes).
        projection_bias: Whether the value, gate, and output projections include biases.
        chunk_size: Optional row chunk size along axis ``-3``.
        backend: Operator provider; see [ofoldx.functions.backend][].
    """

    def __init__(
        self,
        pair_size: int = 128,
        hidden_size: int = 128,
        *,
        direction: Literal["incoming", "outgoing"],
        projection_bias: bool = False,
        chunk_size: int | None = None,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        if chunk_size is not None:
            chunk_size = operator.index(chunk_size)
            if chunk_size <= 0:
                raise ValueError("chunk_size must be positive")
        self.direction = direction
        self.chunk_size = chunk_size
        self.backend = resolve_config_backend(backend)
        self.input_norm = LayerNorm(pair_size, backend=backend)
        self.left_projection = nn.Linear(pair_size, hidden_size, bias=projection_bias)
        self.left_gate_projection = nn.Linear(pair_size, hidden_size, bias=projection_bias)
        self.right_projection = nn.Linear(pair_size, hidden_size, bias=projection_bias)
        self.right_gate_projection = nn.Linear(pair_size, hidden_size, bias=projection_bias)
        self.output_norm = LayerNorm(hidden_size, backend=backend)
        self.output_projection = nn.Linear(hidden_size, pair_size, bias=projection_bias)
        self.gate_projection = nn.Linear(pair_size, pair_size, bias=projection_bias)

    def _dispatch(
        self,
        pair: Tensor,
        pair_mask: Tensor | None,
        *,
        right_value_weight: Tensor,
        right_value_bias: Tensor | None,
        chunk_size: int | None,
    ) -> Tensor:
        return dispatch_triangle_multiplication(
            pair,
            pair_mask,
            direction=self.direction,
            input_norm_weight=self.input_norm.weight,
            input_norm_bias=self.input_norm.bias,
            left_value_weight=self.left_projection.weight,
            left_gate_weight=self.left_gate_projection.weight,
            right_value_weight=right_value_weight,
            right_gate_weight=self.right_gate_projection.weight,
            output_norm_weight=self.output_norm.weight,
            output_norm_bias=self.output_norm.bias,
            output_weight=self.output_projection.weight,
            output_gate_weight=self.gate_projection.weight,
            input_norm_eps=self.input_norm.eps,
            output_norm_eps=self.output_norm.eps,
            backend=self.backend,
            left_value_bias=self.left_projection.bias,
            left_gate_bias=self.left_gate_projection.bias,
            right_value_bias=right_value_bias,
            right_gate_bias=self.right_gate_projection.bias,
            output_bias=self.output_projection.bias,
            output_gate_bias=self.gate_projection.bias,
            chunk_size=chunk_size,
        )

    def forward(
        self,
        pair: Tensor,
        pair_mask: Tensor | None = None,
        *,
        chunk_size: int | None = None,
    ) -> Tensor:
        r"""
        Compute the gated additive triangle update for the pair representation.

        Layer-norms the input, forms gated left/right factors `[..., N, N, hidden_size]`, contracts them over
        the shared node (``ikh,jkh->ijh`` outgoing, ``kih,kjh->ijh`` incoming), then norms, projects back
        to ``pair_size`` and gates by the input.

        Args:
            pair: Pair representation `[..., N, N, pair_size]`.
            pair_mask: Optional pair mask `[..., N, N]`; masked factor entries are zeroed before the
                contraction.
            chunk_size: Optional row chunk size along axis ``-3``.

        Returns:
            Additive triangle update `[..., N, N, pair_size]`; the caller owns the outer residual.
        """
        effective_chunk = self.chunk_size if chunk_size is None else chunk_size
        return self._dispatch(
            pair,
            pair_mask,
            right_value_weight=self.right_projection.weight,
            right_value_bias=self.right_projection.bias,
            chunk_size=effective_chunk,
        )


class LengthNormalizedTriangleMultiplication(TriangleMultiplication):
    r"""
    Triangle multiplicative update with RFdiffusion right-factor length normalization.

    The right factor is divided by the token count before contraction, and projections use the
    checkpoint initialization contract of the released RFdiffusion-family models. When ``pair`` is a
    packed ``NestedTensor``, the divisor is applied per sample.
    """

    def __init__(
        self,
        pair_size: int = 128,
        hidden_size: int = 128,
        *,
        direction: Literal["incoming", "outgoing"],
        projection_bias: bool = True,
        chunk_size: int | None = None,
        backend: str = "auto",
    ) -> None:
        super().__init__(
            pair_size,
            hidden_size,
            direction=direction,
            projection_bias=projection_bias,
            chunk_size=chunk_size,
            backend=backend,
        )
        self._init_length_normalized_parameters()

    def _init_length_normalized_parameters(self) -> None:
        lecun_normal_(self.left_projection.weight)
        lecun_normal_(self.right_projection.weight)
        for projection in (self.left_projection, self.right_projection):
            if projection.bias is not None:
                nn.init.zeros_(projection.bias)
        for projection in (self.left_gate_projection, self.right_gate_projection):
            nn.init.zeros_(projection.weight)
            if projection.bias is not None:
                nn.init.ones_(projection.bias)
        nn.init.zeros_(self.gate_projection.weight)
        if self.gate_projection.bias is not None:
            nn.init.ones_(self.gate_projection.bias)
        nn.init.zeros_(self.output_projection.weight)
        if self.output_projection.bias is not None:
            nn.init.zeros_(self.output_projection.bias)

    def forward(
        self,
        pair: Tensor,
        pair_mask: Tensor | None = None,
        *,
        chunk_size: int | None = None,
    ) -> Tensor:
        effective_chunk = self.chunk_size if chunk_size is None else chunk_size
        if isinstance(pair, NestedTensor):
            return self._update_length_normalized_nested(pair, pair_mask)
        length = float(pair.shape[-2])
        right_weight = self.right_projection.weight / length
        right_bias = None if self.right_projection.bias is None else self.right_projection.bias / length
        return self._dispatch(
            pair,
            pair_mask,
            right_value_weight=right_weight,
            right_value_bias=right_bias,
            chunk_size=effective_chunk,
        )

    def _update_length_normalized_nested(self, pair: NestedTensor, pair_mask: Tensor | None) -> Tensor:
        r"""Apply the length-normalized update directly on packed NestedTensor pairs."""
        divisor = _pair_row_divisor(pair)
        normalized_pair = self.input_norm(pair)
        left = torch.sigmoid(self.left_gate_projection(normalized_pair)) * self.left_projection(normalized_pair)
        right = torch.sigmoid(self.right_gate_projection(normalized_pair)) * self.right_projection(normalized_pair)
        left = left * pair_mask[..., None].to(dtype=left.dtype) if pair_mask is not None else left
        right = right * pair_mask[..., None].to(dtype=right.dtype) if pair_mask is not None else right
        if self.direction == "outgoing":
            output = torch.einsum("...ikd,...jkd->...ijd", left, right / divisor)
        else:
            output = torch.einsum("...kid,...kjd->...ijd", left, right / divisor)
        output = self.output_projection(self.output_norm(output))
        return torch.sigmoid(self.gate_projection(normalized_pair)) * output


class TrianglePairUpdateBlock(nn.Module):
    r"""
    Pair-only triangle update block: triangle multiplication, triangle attention, then a transition.

    Runs outgoing then incoming triangle multiplication, starting- then ending-node triangle attention
    (rowwise dropout, columnwise on ending-node), and a transition, all as residual updates on the pair representation.

    Args:
        pair_size: Width of the pair representation.
        triangle_multiplication_hidden_size: Hidden width of each triangle-multiplication update.
        triangle_attention_head_size: Per-head width of each triangle-attention update.
        num_triangle_attention_heads: Number of heads in triangle attention.
        expansion: Expansion factor of the transition.
        dropout: Row-wise dropout probability applied to each residual.
        ending_bias_pair_dims: Source pair axes mapped to ending attention's bias query/key axes.
        backend: Backend selector forwarded to every submodule.
    """

    def __init__(
        self,
        pair_size: int = 128,
        triangle_multiplication_hidden_size: int = 128,
        triangle_attention_head_size: int = 32,
        num_triangle_attention_heads: int = 4,
        expansion: int = 4,
        dropout: float = 0.25,
        *,
        ending_bias_pair_dims: tuple[int, int] = (-3, -2),
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.triangle_multiplication_outgoing = TriangleMultiplication(
            pair_size=pair_size,
            hidden_size=triangle_multiplication_hidden_size,
            direction="outgoing",
            backend=backend,
        )
        self.rowwise_dropout: nn.Module = StructuredDropout(dropout, broadcast_dims=-3)
        self.triangle_multiplication_incoming = TriangleMultiplication(
            pair_size=pair_size,
            hidden_size=triangle_multiplication_hidden_size,
            direction="incoming",
            backend=backend,
        )
        self.triangle_attention_starting_node = TriangleAttention(
            pair_size=pair_size,
            head_size=triangle_attention_head_size,
            num_attention_heads=num_triangle_attention_heads,
            backend=backend,
        )
        self.triangle_attention_ending_node = TriangleAttention(
            pair_size=pair_size,
            head_size=triangle_attention_head_size,
            num_attention_heads=num_triangle_attention_heads,
            bias_pair_dims=ending_bias_pair_dims,
            backend=backend,
        )
        self.transition = Transition(pair_size, expansion=expansion, backend=backend)

    def forward(self, pair: Tensor, pair_mask: Tensor | None = None) -> Tensor:
        r"""
        Apply the configured triangle residual updates, then the final pair transition.

        [`triangle_update`][ofoldx.modules.pair.TrianglePairUpdateBlock.triangle_update]
        owns the exact triangle branch order, transpositions, and structured dropout.

        Args:
            pair: Pair representation `[B, N, N, pair_size]`.
            pair_mask: Optional pair validity mask `[B, N, N]`.

        Returns:
            The updated pair representation `[B, N, N, pair_size]`.
        """
        pair = self.triangle_update(pair, pair_mask=pair_mask)
        return residual_add(pair, self.transition(pair), inplace=True)

    def triangle_update(self, pair: Tensor, pair_mask: Tensor | None = None) -> Tensor:
        r"""
        Apply the four triangle residual branches before the final pair transition.

        Args:
            pair: Pair representation `[B, N, N, pair_size]`.
            pair_mask: Optional pair validity mask `[B, N, N]`.

        Returns:
            Pair representation after outgoing/incoming multiplication and starting/ending attention.
        """
        return self._triangle_update(pair, pair_mask=pair_mask)

    def _triangle_update(
        self,
        pair: Tensor,
        pair_mask: Tensor | None = None,
    ) -> Tensor:
        pair = residual_add(
            pair,
            self.rowwise_dropout(self.triangle_multiplication_outgoing(pair, pair_mask=pair_mask)),
            inplace=False,
        )
        pair = residual_add(
            pair,
            self.rowwise_dropout(self.triangle_multiplication_incoming(pair, pair_mask=pair_mask)),
            inplace=True,
        )
        pair = residual_add(
            pair,
            self.rowwise_dropout(self.triangle_attention_starting_node(pair, pair_mask=pair_mask)),
            inplace=True,
        )
        end_pair_mask = None if pair_mask is None else pair_mask.transpose(-1, -2)
        ending_update = self.triangle_attention_ending_node(
            pair.transpose(-3, -2),
            pair_mask=end_pair_mask,
        )
        return residual_add(pair, self._ending_dropout(ending_update), inplace=True)

    def _ending_dropout(self, update: Tensor) -> Tensor:
        return self.rowwise_dropout(update).transpose(-3, -2)


class TrianglePairUpdateStack(HomogeneousBlockRegions, nn.Module):
    r"""
    Apply a homogeneous sequence of pair-only triangle update blocks.

    Args:
        num_blocks: Number of triangle pair-update blocks.
        pair_size: Width of the pair representation.
        triangle_multiplication_hidden_size: Hidden width of each triangle-multiplication update.
        triangle_attention_head_size: Per-head width of each triangle-attention update.
        num_triangle_attention_heads: Number of heads in triangle attention.
        expansion: Expansion factor of the transition.
        dropout: Row-wise dropout probability applied to each residual.
        block: Pair-update block factory. Omitted uses ``TrianglePairUpdateBlock``.
        backend: Backend selector forwarded to every block.
    """

    def __init__(
        self,
        num_blocks: int,
        pair_size: int = 128,
        triangle_multiplication_hidden_size: int = 128,
        triangle_attention_head_size: int = 32,
        num_triangle_attention_heads: int = 4,
        expansion: int = 4,
        dropout: float = 0.25,
        *,
        block: Callable[..., TrianglePairUpdateBlock] = TrianglePairUpdateBlock,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.num_blocks = num_blocks
        self.gradient_checkpointing = False
        self.blocks = nn.ModuleList(
            block(
                pair_size=pair_size,
                triangle_multiplication_hidden_size=triangle_multiplication_hidden_size,
                triangle_attention_head_size=triangle_attention_head_size,
                num_triangle_attention_heads=num_triangle_attention_heads,
                expansion=expansion,
                dropout=dropout,
                backend=backend,
            )
            for _ in range(num_blocks)
        )

    _gradient_checkpointing_func: Callable[..., Tensor]

    def forward(self, pair: Tensor, pair_mask: Tensor | None = None) -> Tensor:
        r"""
        Move a pair representation through every homogeneous update block.

        Args:
            pair: Pair representation `[B, N, N, pair_size]`.
            pair_mask: Optional pair validity mask `[B, N, N]`.

        Returns:
            Updated pair representation `[B, N, N, pair_size]`.
        """
        for block in self.blocks:
            if self.gradient_checkpointing and self.training and is_grad_enabled():
                pair = self._gradient_checkpointing_func(
                    block.__call__,
                    pair,
                    pair_mask=pair_mask,
                )
            else:
                pair = block(pair, pair_mask=pair_mask)
        return pair


class LineDropoutTrianglePairUpdateBlock(TrianglePairUpdateBlock):
    r"""
    Triangle pair update whose dropout removes whole rows and columns of the pair representation.

    Each residual keeps or drops an entire line of the pair grid with one scalar draw: the two
    multiplicative updates and the starting-node attention drop whole rows, and the ending-node
    attention drops whole columns.
    [`TrianglePairUpdateBlock`][ofoldx.modules.pair.TrianglePairUpdateBlock] instead draws one
    value per column and channel and shares it across rows. The two granularities are different
    regularizers rather than two spellings of one, and this is the one the released Boltz Pairformer
    trains with. Evaluation is unaffected.

    Args:
        pair_size: Width of the pair representation.
        triangle_multiplication_hidden_size: Hidden width of each triangle-multiplication update.
        triangle_attention_head_size: Per-head width of each triangle-attention update.
        num_triangle_attention_heads: Number of heads in triangle attention.
        expansion: Expansion factor of the transition.
        dropout: Probability of dropping a whole row or column from each residual.
        ending_bias_pair_dims: Source pair axes mapped to ending attention's bias query/key axes.
        backend: Backend selector forwarded to every submodule.
    """

    def __init__(
        self,
        pair_size: int = 128,
        triangle_multiplication_hidden_size: int = 128,
        triangle_attention_head_size: int = 32,
        num_triangle_attention_heads: int = 4,
        expansion: int = 4,
        dropout: float = 0.25,
        *,
        ending_bias_pair_dims: tuple[int, int] = (-3, -2),
        backend: str = "auto",
    ) -> None:
        super().__init__(
            pair_size=pair_size,
            triangle_multiplication_hidden_size=triangle_multiplication_hidden_size,
            triangle_attention_head_size=triangle_attention_head_size,
            num_triangle_attention_heads=num_triangle_attention_heads,
            expansion=expansion,
            dropout=dropout,
            backend=backend,
            ending_bias_pair_dims=ending_bias_pair_dims,
        )
        self.rowwise_dropout = StructuredDropout(dropout, broadcast_dims=(-2, -1))
        self.columnwise_dropout = StructuredDropout(dropout, broadcast_dims=(-3, -1))

    def _ending_dropout(self, update: Tensor) -> Tensor:
        return self.columnwise_dropout(update.transpose(-3, -2))
