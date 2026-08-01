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

r"""MSA encoding, joint MSA/pair updates, and outer-product projections."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

import torch
from torch import Tensor, is_grad_enabled, nn

from ...functions import pair_mask_from_msa_mask, project_categories
from ...functions.backend import resolve_config_backend
from ...functions.msa import categorical_msa_projection as dispatch_categorical_msa_projection
from ...functions.msa import resolve_msa_row_chunk, token_valid_from_pair_mask, weighted_msa_mask
from ..compilation import HomogeneousBlockRegions
from ..dropout import StructuredDropout
from ..pair import LineDropoutTrianglePairUpdateBlock, TrianglePairUpdateBlock
from ..transition import Transition
from .update import (
    MsaPairWeightedAveraging,
    MsaRowGate,
    MsaUpdateBlock,
    OuterProductMean,
    PostProjectionOuterProductMean,
)


class MsaEncoder(HomogeneousBlockRegions, nn.Module):
    r"""
    MSA/pair encoder with homogeneous joint blocks and an optional final pair-only update.

    The encoder linearly projects the raw MSA features and an optional per-token embedding to width
    ``msa_size``. By default (``msa_update_first=False``), it runs ``num_stages - 1`` homogeneous
    outer-product-first joint blocks and finishes with a
    [`FinalMsaPairUpdate`][ofoldx.modules.msa.FinalMsaPairUpdate] (``num_stages=0`` skips both,
    while ``num_stages=1`` runs only the final pair update). When ``msa_update_first=True``, all
    ``num_stages`` stages run [`MsaFirstMsaPairBlock`][ofoldx.modules.msa.MsaFirstMsaPairBlock]
    without a separate final pair-only stage.

    Args:
        msa_size: Width of the projected MSA representation.
        pair_size: Width of the pair representation.
        msa_vocab_size: Number of categorical MSA tokens.
        token_feature_size: Width of the optional per-token embedding.
        num_stages: Total number of MSA/pair stages.
        outer_product_hidden_size: Hidden width of the outer-product mean.
        num_msa_attention_heads: Number of heads in the MSA pair-weighted averaging.
        msa_attention_head_size: Per-head value width in the MSA pair-weighted averaging. ``None`` derives it from
            ``msa_size`` and ``num_msa_attention_heads``.
        triangle_multiplication_hidden_size: Hidden width of each triangle-multiplication update.
        triangle_attention_head_size: Per-head width of each triangle-attention update.
        num_triangle_attention_heads: Number of heads in triangle attention.
        expansion: Expansion factor of every transition.
        msa_dropout: Row-wise dropout probability on the MSA residual.
        pair_dropout: Row-wise dropout probability on each pair residual.
        row_gate_hidden_size: Optional hidden width of the query-conditioned MSA row gate. ``None`` disables row
            gating.
        row_gate_uniform_floor: Minimum uniform weight floor mixed into normalized row-gate weights.
        row_gate_gap_token_id: Token index treated as a gap when computing row-gate alignment statistics.
        msa_update_first: Update the MSA before the outer-product mean in every stage, including the last.
            The default keeps the outer-product-first schedule and a pair-only final stage.
        backend: Backend selector forwarded to every submodule.
        ending_bias_pair_dims: Source pair axes mapped to ending attention's bias query/key axes.
    """

    def __init__(
        self,
        msa_size: int = 64,
        pair_size: int = 128,
        msa_vocab_size: int | None = None,
        token_feature_size: int | None = None,
        num_stages: int = 4,
        outer_product_hidden_size: int = 32,
        num_msa_attention_heads: int = 8,
        msa_attention_head_size: int | None = None,
        triangle_multiplication_hidden_size: int = 128,
        triangle_attention_head_size: int = 32,
        num_triangle_attention_heads: int = 4,
        expansion: int = 4,
        msa_dropout: float = 0.15,
        pair_dropout: float = 0.25,
        row_gate_hidden_size: int | None = None,
        row_gate_uniform_floor: float = 0.1,
        row_gate_gap_token_id: int | None = None,
        msa_update_first: bool = False,
        backend: str = "auto",
        ending_bias_pair_dims: tuple[int, int] = (-3, -2),
    ) -> None:
        super().__init__()
        if msa_vocab_size is None:
            raise ValueError("msa_vocab_size must be provided explicitly")
        if token_feature_size is None:
            raise ValueError("token_feature_size must be provided explicitly")
        if row_gate_hidden_size is not None and row_gate_gap_token_id is None:
            raise ValueError("row_gate_gap_token_id must be provided explicitly when row gating is enabled")
        self.msa_projection = nn.Linear(msa_vocab_size + 2, msa_size, bias=False)
        self.backend = resolve_config_backend(backend)
        self.token_projection = nn.Linear(token_feature_size, msa_size, bias=False)
        self.row_gate: MsaRowGate | None = (
            None
            if row_gate_hidden_size is None
            else MsaRowGate(
                msa_size=msa_size,
                query_size=msa_size,
                hidden_size=row_gate_hidden_size,
                uniform_floor=row_gate_uniform_floor,
                gap_token_id=row_gate_gap_token_id,
                backend=backend,
            )
        )
        self.num_stages = num_stages
        self.gradient_checkpointing = False
        block = MsaFirstMsaPairBlock if msa_update_first else OuterProductFirstMsaPairBlock
        self.blocks = nn.ModuleList(
            block(
                msa_size=msa_size,
                pair_size=pair_size,
                outer_product_hidden_size=outer_product_hidden_size,
                num_msa_attention_heads=num_msa_attention_heads,
                msa_attention_head_size=msa_attention_head_size,
                triangle_multiplication_hidden_size=triangle_multiplication_hidden_size,
                triangle_attention_head_size=triangle_attention_head_size,
                num_triangle_attention_heads=num_triangle_attention_heads,
                expansion=expansion,
                msa_dropout=msa_dropout,
                pair_dropout=pair_dropout,
                backend=backend,
                ending_bias_pair_dims=ending_bias_pair_dims,
            )
            for _ in range(num_stages if msa_update_first else num_stages - 1)
        )
        self.final_pair_update = (
            None
            if msa_update_first or not num_stages
            else FinalMsaPairUpdate(
                msa_size=msa_size,
                pair_size=pair_size,
                outer_product_hidden_size=outer_product_hidden_size,
                triangle_multiplication_hidden_size=triangle_multiplication_hidden_size,
                triangle_attention_head_size=triangle_attention_head_size,
                num_triangle_attention_heads=num_triangle_attention_heads,
                expansion=expansion,
                pair_dropout=pair_dropout,
                backend=backend,
                ending_bias_pair_dims=ending_bias_pair_dims,
            )
        )

    _gradient_checkpointing_func: Callable[..., Any]

    def forward(
        self,
        msa_tokens: Tensor,
        msa_continuous_features: Tensor,
        pair: Tensor,
        token_embedding: Tensor | None = None,
        *,
        msa_mask: Tensor | None = None,
        pair_mask: Tensor | None = None,
        msa_attention_mask: Tensor | None = None,
        msa_transition_mask: Tensor | None = None,
        scoring_token_mask: Tensor | None = None,
        query_tokens: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        r"""
        Project the MSA features and optional token embedding, then run the block stack.

        The MSA features are projected to width ``msa_size``; when ``token_embedding`` is given its
        projection is broadcast over the sequence axis and added. When ``pair_mask`` is omitted but
        ``msa_mask`` is present, the pair mask is derived from the MSA mask. When a row gate is
        configured, learned per-row quality weights modulate only the outer-product-mean MSA mask.

        Args:
            msa_tokens: Compact MSA token indices `[B, S, N]`.
            msa_continuous_features: Continuous MSA features `[B, S, N, 2]`.
            pair: Pair representation `[B, N, N, pair_size]`.
            token_embedding: Optional per-token embedding `[B, N, token_feature_size]`.
            msa_mask: Optional MSA validity mask `[B, S, N]`.
            pair_mask: Optional pair validity mask `[B, N, N]`; derived from ``msa_mask`` if omitted.
            msa_attention_mask: Optional pair-weighted averaging mask `[B, N, N]`. Defaults to ``pair_mask``.
            msa_transition_mask: Optional validity mask `[B, S, N]` for MSA transition updates.
            scoring_token_mask: Optional token mask `[B, N]` selecting columns scored by the row gate.
            query_tokens: Optional query token indices `[B, N]` used for sequence-identity statistics.

        Returns:
            msa: Projected-and-refined MSA `[B, S, N, msa_size]`. When a final pair-only
                stage is used, that final stage leaves the MSA untouched.
            pair: Refined pair `[B, N, N, pair_size]`.
        """
        available = torch.ones_like(msa_tokens, dtype=torch.bool) if msa_mask is None else msa_mask.bool()
        msa_tokens = project_categories(msa_tokens, available, num_classes=self.msa_projection.in_features - 2)
        msa_continuous_features = torch.where(available[..., None], msa_continuous_features, 0)
        msa = dispatch_categorical_msa_projection(
            msa_tokens,
            msa_continuous_features,
            self.msa_projection.weight,
            backend=self.backend,
        )
        query: Tensor | None = None
        if token_embedding is not None:
            query = self.token_projection(token_embedding)
            msa = msa + query.unsqueeze(-3)
        if pair_mask is None and msa_mask is not None:
            pair_mask = pair_mask_from_msa_mask(msa_mask, backend=self.backend)
        checkpoint = (
            self._gradient_checkpointing_func
            if self.gradient_checkpointing and self.training and is_grad_enabled()
            else None
        )
        opm_mask = msa_mask
        if self.row_gate is not None:
            if query is None:
                raise ValueError("Row-gated MsaEncoder requires token_embedding")
            token_mask = scoring_token_mask
            if pair_mask is not None:
                token_valid = token_valid_from_pair_mask(pair_mask)
                token_mask = token_valid if token_mask is None else (token_mask.bool() & token_valid)
            weights = self.row_gate(
                msa,
                query,
                msa_mask=msa_mask,
                token_mask=token_mask,
                msa_tokens=msa_tokens,
                query_tokens=query_tokens,
                deletion_value=msa_continuous_features[..., 1],
                checkpoint=checkpoint,
            )
            opm_mask = weighted_msa_mask(msa, weights, msa_mask)
        for block in self.blocks:
            msa, pair = block(
                msa,
                pair,
                msa_mask=opm_mask,
                pair_mask=pair_mask,
                msa_attention_mask=msa_attention_mask,
                msa_transition_mask=msa_transition_mask,
                checkpoint=checkpoint,
            )
        if self.final_pair_update is not None:
            pair = self.final_pair_update(msa, pair, msa_mask=opm_mask, pair_mask=pair_mask, checkpoint=checkpoint)
        return msa, pair


class MsaPairBlock(nn.Module):
    r"""
    Update the MSA, then refine its pair representation with line-wise dropout.

    Pair-weighted averaging and a transition update the MSA before its
    pre-projection-masked outer-product mean updates the pair. A line-dropout
    actual pair-update block then refines the pair. The MSA residual mask is shared over
    residue and feature axes within each MSA row. The mask mode selects replacement or addition of the pair-logit bias.

    ``pair_block`` receives ``pair_size``, ``expansion``, ``dropout`` and
    ``backend``; its other architectural arguments are bound by the owner.
    """

    def __init__(
        self,
        msa_size: int = 64,
        pair_size: int = 128,
        outer_product_hidden_size: int = 32,
        num_msa_attention_heads: int = 8,
        msa_attention_head_size: int = 32,
        expansion: int = 4,
        msa_dropout: float = 0.15,
        pair_dropout: float = 0.25,
        *,
        mask_mode: Literal["replace", "add"] = "replace",
        pair_block: Callable[..., nn.Module] = LineDropoutTrianglePairUpdateBlock,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.pair_weighted_averaging = MsaPairWeightedAveraging(
            msa_size=msa_size,
            pair_size=pair_size,
            num_attention_heads=num_msa_attention_heads,
            head_size=msa_attention_head_size,
            mask_mode=mask_mode,
            backend=backend,
        )
        self.msa_dropout = StructuredDropout(msa_dropout, broadcast_dims=(-2, -1))
        self.msa_transition = Transition(msa_size, expansion=expansion, backend=backend)
        self.outer_product_mean = OuterProductMean(
            msa_size=msa_size,
            hidden_size=outer_product_hidden_size,
            pair_size=pair_size,
            backend=backend,
        )
        self.triangle_pair_update = pair_block(
            pair_size=pair_size,
            expansion=expansion,
            dropout=pair_dropout,
            backend=backend,
        )
        self.inference_msa_cell_chunk_size: int | None = 1_048_576

    def forward(
        self,
        msa: Tensor,
        pair: Tensor,
        *,
        msa_mask: Tensor,
        pair_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        r"""Return updated ``(msa, pair)`` with the input axes preserved."""
        row_chunk = None if self.training else resolve_msa_row_chunk(msa, self.inference_msa_cell_chunk_size)
        if row_chunk is not None:
            updated_msa = torch.empty_like(msa)
            for start in range(0, msa.shape[-3], row_chunk):
                rows = slice(start, start + row_chunk)
                chunk = msa[..., rows, :, :]
                chunk = chunk + self.msa_dropout(self.pair_weighted_averaging(chunk, pair, pair_mask=pair_mask))
                updated_msa[..., rows, :, :] = chunk + self.msa_transition(chunk)
            msa = updated_msa
        else:
            msa = msa + self.msa_dropout(self.pair_weighted_averaging(msa, pair, pair_mask=pair_mask))
            msa = msa + self.msa_transition(msa)
        pair = pair + self.outer_product_mean(msa, msa_mask)
        pair = self.triangle_pair_update(pair, pair_mask=pair_mask)
        return msa, pair


class PostProjectionMsaPairBlock(nn.Module):
    r"""
    Shared MSA/pair block used by the post-projection trunks.

    Owns a [`PostProjectionOuterProductMean`][ofoldx.modules.msa.PostProjectionOuterProductMean],
    an [`MsaUpdateBlock`][ofoldx.modules.msa.MsaUpdateBlock], and a
    [`TrianglePairUpdateBlock`][ofoldx.modules.pair.TrianglePairUpdateBlock]. Subclasses keep
    this construction and only change the order of the three steps.
    [`MsaPairBlock`][ofoldx.modules.msa.MsaPairBlock] is a different module: it divides the
    outer product before the output projection and uses line-dropout triangle updates.

    Args:
        msa_size: Width of the MSA representation.
        pair_size: Width of the pair representation.
        outer_product_hidden_size: Hidden width of the outer-product mean.
        num_msa_attention_heads: Number of heads in the MSA pair-weighted averaging.
        msa_attention_head_size: Per-head value width in the MSA pair-weighted averaging. ``None`` derives it from
            ``msa_size`` and ``num_msa_attention_heads``.
        triangle_multiplication_hidden_size: Hidden width of each triangle-multiplication update.
        triangle_attention_head_size: Per-head width of each triangle-attention update.
        num_triangle_attention_heads: Number of heads in triangle attention.
        expansion: Feed-forward expansion factor of every transition.
        msa_dropout: Row-wise dropout probability on the MSA residual.
        pair_dropout: Row-wise dropout probability on each pair residual.
        backend: Backend selector forwarded to every submodule.
        ending_bias_pair_dims: Source pair axes mapped to ending attention's bias query/key axes.
    """

    def __init__(
        self,
        msa_size: int = 64,
        pair_size: int = 128,
        outer_product_hidden_size: int = 32,
        num_msa_attention_heads: int = 8,
        msa_attention_head_size: int | None = None,
        triangle_multiplication_hidden_size: int = 128,
        triangle_attention_head_size: int = 32,
        num_triangle_attention_heads: int = 4,
        expansion: int = 4,
        msa_dropout: float = 0.15,
        pair_dropout: float = 0.25,
        backend: str = "auto",
        ending_bias_pair_dims: tuple[int, int] = (-3, -2),
    ) -> None:
        super().__init__()
        self.outer_product_mean = PostProjectionOuterProductMean(
            msa_size=msa_size,
            hidden_size=outer_product_hidden_size,
            pair_size=pair_size,
            backend=backend,
        )
        self.msa_update = MsaUpdateBlock(
            msa_size=msa_size,
            pair_size=pair_size,
            num_attention_heads=num_msa_attention_heads,
            head_size=msa_attention_head_size,
            expansion=expansion,
            dropout=msa_dropout,
            backend=backend,
        )
        self.triangle_pair_update = TrianglePairUpdateBlock(
            pair_size=pair_size,
            triangle_multiplication_hidden_size=triangle_multiplication_hidden_size,
            triangle_attention_head_size=triangle_attention_head_size,
            num_triangle_attention_heads=num_triangle_attention_heads,
            expansion=expansion,
            dropout=pair_dropout,
            backend=backend,
            ending_bias_pair_dims=ending_bias_pair_dims,
        )


class OuterProductFirstMsaPairBlock(PostProjectionMsaPairBlock):
    r"""
    Joint MSA and pair update block: outer-product mean, MSA update, then triangle pair update.

    Adds the outer-product mean of the MSA to the pair representation, updates the MSA against the new
    pair via an [`MsaUpdateBlock`][ofoldx.modules.msa.MsaUpdateBlock], then refines the pair with
    a [`TrianglePairUpdateBlock`][ofoldx.modules.pair.TrianglePairUpdateBlock].

    Args:
        msa_size: Width of the MSA representation.
        pair_size: Width of the pair representation.
        outer_product_hidden_size: Hidden width of the outer-product mean.
        num_msa_attention_heads: Number of heads in the MSA pair-weighted averaging.
        msa_attention_head_size: Per-head value width in the MSA pair-weighted averaging. ``None`` derives it from
            ``msa_size`` and ``num_msa_attention_heads``.
        triangle_multiplication_hidden_size: Hidden width of each triangle-multiplication update.
        triangle_attention_head_size: Per-head width of each triangle-attention update.
        num_triangle_attention_heads: Number of heads in triangle attention.
        expansion: Feed-forward expansion factor of every transition.
        msa_dropout: Row-wise dropout probability on the MSA residual.
        pair_dropout: Row-wise dropout probability on each pair residual.
        backend: Backend selector forwarded to every submodule.
    """

    def forward(
        self,
        msa: Tensor,
        pair: Tensor,
        *,
        msa_mask: Tensor | None = None,
        pair_mask: Tensor | None = None,
        msa_attention_mask: Tensor | None = None,
        msa_transition_mask: Tensor | None = None,
        checkpoint: Callable[..., Any] | None = None,
    ) -> tuple[Tensor, Tensor]:
        r"""
        Add the outer-product mean of the MSA to the pair, update the MSA against the new pair, then run
        the triangle pair update.

        Args:
            msa: MSA representation `[B, S, N, msa_size]`.
            pair: Pair representation `[B, N, N, pair_size]`.
            msa_mask: Optional MSA validity mask `[B, S, N]`.
            pair_mask: Optional pair validity mask `[B, N, N]`.
            msa_attention_mask: Optional pair-weighted averaging mask `[B, N, N]`. Defaults to ``pair_mask``.
            msa_transition_mask: Optional validity mask `[B, S, N]` for MSA transition updates.
            checkpoint: Optional checkpoint callable supplied by the containing
                encoder. Each update branch owns its recomputation boundary.

        Returns:
            Updated ``(msa, pair)`` of shapes `[B, S, N, msa_size]` and `[B, N, N, pair_size]`.
        """
        if msa_attention_mask is None:
            msa_attention_mask = pair_mask
        if checkpoint is None:
            pair = pair + self.outer_product_mean(msa, msa_mask=msa_mask)
            msa = self.msa_update(msa, pair, pair_mask=msa_attention_mask, msa_transition_mask=msa_transition_mask)
            return msa, self.triangle_pair_update(pair, pair_mask=pair_mask)

        pair = pair + checkpoint(self.outer_product_mean, msa, msa_mask=msa_mask)
        msa = self.msa_update(
            msa, pair, pair_mask=msa_attention_mask, msa_transition_mask=msa_transition_mask, checkpoint=checkpoint
        )
        pair = checkpoint(self.triangle_pair_update, pair, pair_mask=pair_mask)
        return msa, pair


class MsaFirstMsaPairBlock(PostProjectionMsaPairBlock):
    r"""
    Joint MSA and pair update block: MSA update, outer-product mean, then triangle pair update.

    Updates the MSA against the current pair via an [`MsaUpdateBlock`][ofoldx.modules.msa.MsaUpdateBlock],
    adds the outer-product mean of the refreshed MSA to the pair representation, then refines the pair
    with a [`TrianglePairUpdateBlock`][ofoldx.modules.pair.TrianglePairUpdateBlock].

    Args:
        msa_size: Width of the MSA representation.
        pair_size: Width of the pair representation.
        outer_product_hidden_size: Hidden width of the outer-product mean.
        num_msa_attention_heads: Number of heads in the MSA pair-weighted averaging.
        msa_attention_head_size: Per-head value width in the MSA pair-weighted averaging. ``None`` derives it from
            ``msa_size`` and ``num_msa_attention_heads``.
        triangle_multiplication_hidden_size: Hidden width of each triangle-multiplication update.
        triangle_attention_head_size: Per-head width of each triangle-attention update.
        num_triangle_attention_heads: Number of heads in triangle attention.
        expansion: Feed-forward expansion factor of every transition.
        msa_dropout: Row-wise dropout probability on the MSA residual.
        pair_dropout: Row-wise dropout probability on each pair residual.
        backend: Backend selector forwarded to every submodule.
    """

    def forward(
        self,
        msa: Tensor,
        pair: Tensor,
        *,
        msa_mask: Tensor | None = None,
        pair_mask: Tensor | None = None,
        msa_attention_mask: Tensor | None = None,
        msa_transition_mask: Tensor | None = None,
        checkpoint: Callable[..., Any] | None = None,
    ) -> tuple[Tensor, Tensor]:
        r"""
        Update the MSA, add its outer-product mean to the pair, then run the triangle pair update.

        Args:
            msa: MSA representation `[B, S, N, msa_size]`.
            pair: Pair representation `[B, N, N, pair_size]`.
            msa_mask: Optional MSA validity mask `[B, S, N]`.
            pair_mask: Optional pair validity mask `[B, N, N]`.
            msa_attention_mask: Optional pair-weighted averaging mask `[B, N, N]`. Defaults to ``pair_mask``.
            msa_transition_mask: Optional validity mask `[B, S, N]` for MSA transition updates.
            checkpoint: Optional checkpoint callable supplied by the containing encoder.

        Returns:
            Updated ``(msa, pair)`` of shapes `[B, S, N, msa_size]` and `[B, N, N, pair_size]`.
        """
        if msa_attention_mask is None:
            msa_attention_mask = pair_mask
        if checkpoint is None:
            msa = self.msa_update(msa, pair, pair_mask=msa_attention_mask, msa_transition_mask=msa_transition_mask)
            pair = pair + self.outer_product_mean(msa, msa_mask=msa_mask)
            return msa, self.triangle_pair_update(pair, pair_mask=pair_mask)
        msa = self.msa_update(
            msa, pair, pair_mask=msa_attention_mask, msa_transition_mask=msa_transition_mask, checkpoint=checkpoint
        )
        pair = pair + checkpoint(self.outer_product_mean, msa, msa_mask=msa_mask)
        pair = checkpoint(self.triangle_pair_update, pair, pair_mask=pair_mask)
        return msa, pair


class FinalMsaPairUpdate(nn.Module):
    r"""
    Final MSA-stage update that refines only the pair representation.

    Adds the outer-product mean of the MSA to the pair representation and runs the triangle pair update.
    The MSA passes through untouched, since the encoder's final stage emits no MSA update.

    Args:
        msa_size: Width of the MSA representation.
        pair_size: Width of the pair representation.
        outer_product_hidden_size: Hidden width of the outer-product mean.
        triangle_multiplication_hidden_size: Hidden width of each triangle-multiplication update.
        triangle_attention_head_size: Per-head width of each triangle-attention update.
        num_triangle_attention_heads: Number of heads in triangle attention.
        expansion: Expansion factor of every transition.
        pair_dropout: Row-wise dropout probability on each pair residual.
        backend: Backend selector forwarded to every submodule.
        ending_bias_pair_dims: Source pair axes mapped to ending attention's bias query/key axes.
    """

    def __init__(
        self,
        msa_size: int = 64,
        pair_size: int = 128,
        outer_product_hidden_size: int = 32,
        triangle_multiplication_hidden_size: int = 128,
        triangle_attention_head_size: int = 32,
        num_triangle_attention_heads: int = 4,
        expansion: int = 4,
        pair_dropout: float = 0.25,
        backend: str = "auto",
        ending_bias_pair_dims: tuple[int, int] = (-3, -2),
    ) -> None:
        super().__init__()
        self.outer_product_mean = PostProjectionOuterProductMean(
            msa_size=msa_size,
            hidden_size=outer_product_hidden_size,
            pair_size=pair_size,
            backend=backend,
        )
        self.triangle_pair_update = TrianglePairUpdateBlock(
            pair_size=pair_size,
            triangle_multiplication_hidden_size=triangle_multiplication_hidden_size,
            triangle_attention_head_size=triangle_attention_head_size,
            num_triangle_attention_heads=num_triangle_attention_heads,
            expansion=expansion,
            dropout=pair_dropout,
            backend=backend,
            ending_bias_pair_dims=ending_bias_pair_dims,
        )

    def forward(
        self,
        msa: Tensor,
        pair: Tensor,
        *,
        msa_mask: Tensor | None = None,
        pair_mask: Tensor | None = None,
        checkpoint: Callable[..., Any] | None = None,
    ) -> Tensor:
        r"""
        Add the outer-product mean of the MSA to the pair and run the triangle pair update.

        The MSA passes through unchanged, since the encoder's final stage emits no MSA update.

        Args:
            msa: MSA representation `[B, S, N, msa_size]`.
            pair: Pair representation `[B, N, N, pair_size]`.
            msa_mask: Optional MSA validity mask `[B, S, N]`.
            pair_mask: Optional pair validity mask `[B, N, N]`.
            checkpoint: Optional checkpoint callable supplied by the containing
                encoder, applied separately to the outer-product and triangle updates.

        Returns:
            The refined pair representation `[B, N, N, pair_size]`.
        """
        if checkpoint is None:
            pair = pair + self.outer_product_mean(msa, msa_mask=msa_mask)
            return self.triangle_pair_update(pair, pair_mask=pair_mask)
        pair = pair + checkpoint(self.outer_product_mean, msa, msa_mask=msa_mask)
        return checkpoint(self.triangle_pair_update, pair, pair_mask=pair_mask)
