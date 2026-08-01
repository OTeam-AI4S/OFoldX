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

import math
import operator
from collections.abc import Callable
from typing import Any, Literal

import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from torch import Tensor, nn

from ...functions import pair_weighted_average as dispatch_pair_weighted_average
from ...functions.backend import resolve_config_backend
from ...functions.batch import nested_batch_dim, nested_like
from ...functions.msa import outer_product_mean as dispatch_outer_product_mean
from ...functions.msa import resolve_msa_row_chunk, unbind_nested_or_batch
from ..dropout import StructuredDropout
from ..normalization import LayerNorm
from ..transition import Transition


class MsaUpdateBlock(nn.Module):
    r"""
    MSA update block: pair-weighted averaging residual followed by a transition residual.

    Args:
        msa_size: Width of the MSA representation.
        pair_size: Width of the pair representation.
        num_attention_heads: Number of heads in the MSA pair-weighted averaging.
        head_size: Per-head value width. ``None`` derives it from ``msa_size`` and ``num_attention_heads``.
        expansion: Expansion factor of the transition.
        dropout: Row-wise dropout probability on the pair-weighted averaging residual.
        mask_mode: How to apply the bias to invalid pair logits, by replacement or addition.
        mask_value: Finite bias used for invalid pair logits.
        mask_in_projection_dtype: Apply the mask in the projection dtype when the bias is representable.
        backend: Backend selector forwarded to every submodule.
    """

    def __init__(
        self,
        msa_size: int = 64,
        pair_size: int = 128,
        num_attention_heads: int = 8,
        head_size: int | None = None,
        expansion: int = 4,
        dropout: float = 0.15,
        *,
        mask_mode: Literal["replace", "add"] = "replace",
        mask_value: float = -1e6,
        mask_in_projection_dtype: bool = False,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.msa_pair_weighted_averaging = MsaPairWeightedAveraging(
            msa_size=msa_size,
            pair_size=pair_size,
            num_attention_heads=num_attention_heads,
            head_size=head_size,
            mask_mode=mask_mode,
            mask_value=mask_value,
            mask_in_projection_dtype=mask_in_projection_dtype,
            backend=backend,
        )
        self.rowwise_dropout: nn.Module = StructuredDropout(dropout, broadcast_dims=-3)
        self.transition = Transition(msa_size, expansion=expansion, backend=backend)
        self.inference_msa_cell_chunk_size: int | None = 1_048_576

    def forward(
        self,
        msa: Tensor,
        pair: Tensor,
        *,
        pair_mask: Tensor | None = None,
        checkpoint: Callable[..., Any] | None = None,
    ) -> Tensor:
        r"""
        Update the MSA with a row-dropout pair-weighted averaging residual, then a transition residual.

        Args:
            msa: MSA representation `[B, S, N, msa_size]`.
            pair: Pair representation `[B, N, N, pair_size]`.
            pair_mask: Optional pair validity mask `[B, N, N]`.
            checkpoint: Optional checkpoint callable supplied by the containing
                encoder. Dropout is recomputed with the weighted-average branch.

        Returns:
            The updated MSA representation `[B, S, N, msa_size]`.
        """
        if checkpoint is None:
            row_chunk = None if self.training else resolve_msa_row_chunk(msa, self.inference_msa_cell_chunk_size)
            if row_chunk is not None:
                output = torch.empty_like(msa)
                for start in range(0, msa.shape[-3], row_chunk):
                    rows = slice(start, start + row_chunk)
                    chunk = msa[..., rows, :, :]
                    chunk = chunk + self._weighted_update(chunk, pair, pair_mask)
                    output[..., rows, :, :] = chunk + self.transition(chunk)
                return output
            msa = msa + self._weighted_update(msa, pair, pair_mask)
            return msa + self.transition(msa)
        msa = msa + checkpoint(self._weighted_update, msa, pair, pair_mask)
        return msa + checkpoint(self.transition, msa)

    def _weighted_update(self, msa: Tensor, pair: Tensor, pair_mask: Tensor | None) -> Tensor:
        return self.rowwise_dropout(self.msa_pair_weighted_averaging(msa, pair, pair_mask=pair_mask))


class MsaPairWeightedAveraging(nn.Module):
    r"""
    Pair-conditioned averaging for MSA representations.

    Averages MSA values along the query-residue axis with per-head weights softmaxed from the pair
    representation, then sigmoid-gates and projects back. The inner width is
    ``num_attention_heads * head_size``; ``head_size`` defaults to ``msa_size // num_attention_heads``, and a
    fixed larger ``head_size`` widens the value/gate/output projections.
    Softmax and sigmoid use FP32 for half and BF16 logits and preserve FP64.
    Probabilities and gated values return to the value dtype before the next projection or contraction.

    Args:
        msa_size: Width of the MSA representation.
        pair_size: Width of the pair representation used to compute the per-head weights.
        num_attention_heads: Number of averaging heads.
        head_size: Per-head width; defaults to ``msa_size // num_attention_heads`` when ``None``.
        mask_mode: How to apply the bias to invalid pair logits, by replacement or addition.
        mask_value: Finite bias used for invalid pair logits.
        mask_in_projection_dtype: Apply the mask in the projection dtype when the bias is representable.
        backend: Backend selector; resolves to ``"oops"`` or ``"eager"``.

    Raises:
        ValueError: If ``head_size`` is ``None`` and ``msa_size`` is not divisible by
            ``num_attention_heads``.
    """

    def __init__(
        self,
        msa_size: int = 64,
        pair_size: int = 128,
        num_attention_heads: int = 8,
        head_size: int | None = None,
        *,
        mask_mode: Literal["replace", "add"] = "replace",
        mask_value: float = -1e6,
        mask_in_projection_dtype: bool = False,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        if head_size is None:
            if msa_size % num_attention_heads != 0:
                raise ValueError(
                    f"msa_size ({msa_size}) must be divisible by num_attention_heads ({num_attention_heads})"
                )
            head_size = msa_size // num_attention_heads

        self.mask_mode = mask_mode
        self.mask_value = mask_value
        self.mask_in_projection_dtype = mask_in_projection_dtype
        inner_size = num_attention_heads * head_size
        self.msa_norm = LayerNorm(msa_size, backend=backend)
        self.value_projection = nn.Linear(msa_size, inner_size, bias=False)
        self.pair_norm = LayerNorm(pair_size, backend=backend)
        self.pair_projection = nn.Linear(pair_size, num_attention_heads, bias=False)
        self.gate_projection = nn.Linear(msa_size, inner_size, bias=False)
        self.output_projection = nn.Linear(inner_size, msa_size, bias=False)

    def forward(self, msa: Tensor, pair: Tensor, pair_mask: Tensor | None = None) -> Tensor:
        r"""
        Average MSA values along the query-residue axis with per-head weights softmaxed from the pair
        representation, then sigmoid-gate and project back.

        The ``oops`` backend delegates to the accelerated implementation. The ``eager`` and ``auto``
        backends also accept inputs without a leading batch axis.

        Args:
            msa: MSA representation `[B, S, N, msa_size]`.
            pair: Pair representation `[B, N, N, pair_size]`.
            pair_mask: Optional pair validity mask `[B, N, N]` masking invalid keys.

        Returns:
            The MSA update `[B, S, N, msa_size]`.
        """
        return dispatch_pair_weighted_average(
            msa,
            pair,
            pair_mask,
            msa_norm_weight=self.msa_norm.weight,
            msa_norm_bias=self.msa_norm.bias,
            pair_norm_weight=self.pair_norm.weight,
            pair_norm_bias=self.pair_norm.bias,
            value_weight=self.value_projection.weight,
            gate_weight=self.gate_projection.weight,
            pair_logits_weight=self.pair_projection.weight,
            output_weight=self.output_projection.weight,
            msa_norm_eps=self.msa_norm.eps,
            pair_norm_eps=self.pair_norm.eps,
            mask_mode=self.mask_mode,
            mask_value=self.mask_value,
            mask_in_projection_dtype=self.mask_in_projection_dtype,
            backend=self.backend,
        )


class OuterProductMeanBase(nn.Module):
    r"""
    Shared MSA-to-pair outer-product projection.

    Both equations own the same four modules (``msa_norm``, ``left_projection``, ``right_projection``,
    ``output_projection``) and call the same kernel. They differ by whether the valid-row count divides
    the outer product before the output projection, the denominator epsilon, whether that denominator is
    clamped, and whether the left and right projections have a bias.
    """

    def __init__(
        self,
        msa_size: int,
        hidden_size: int,
        pair_size: int,
        *,
        denominator_eps: float,
        divide_before_projection: bool,
        clamp_denominator: bool,
        projection_bias: bool,
        chunk_size: int | None = None,
        backend: str,
    ) -> None:
        super().__init__()
        if chunk_size is not None:
            chunk_size = operator.index(chunk_size)
            if chunk_size <= 0:
                raise ValueError("chunk_size must be positive")
        self.chunk_size = chunk_size
        self.backend = resolve_config_backend(backend)
        self.eps = denominator_eps
        self.divide_before_projection = divide_before_projection
        self.clamp_denominator = clamp_denominator
        self.msa_norm = LayerNorm(msa_size, backend=backend)
        self.left_projection = nn.Linear(msa_size, hidden_size, bias=projection_bias)
        self.right_projection = nn.Linear(msa_size, hidden_size, bias=projection_bias)
        self.output_projection = nn.Linear(hidden_size * hidden_size, pair_size)

    def forward(
        self,
        msa: Tensor,
        msa_mask: Tensor | None = None,
        *,
        chunk_size: int | None = None,
    ) -> Tensor:
        r"""
        Project the masked outer product of the left and right MSA projections into a pair update.

        Args:
            msa: MSA representation `[B, S, N, msa_size]`.
            msa_mask: Optional MSA validity mask `[B, S, N]` zeroing invalid rows and counting valid pairs.
            chunk_size: Optional token chunk size for eager outer-product evaluation.

        Returns:
            The pair contribution `[B, N, N, pair_size]`.
        """
        return dispatch_outer_product_mean(
            msa,
            msa_mask,
            msa_norm_weight=self.msa_norm.weight,
            msa_norm_bias=self.msa_norm.bias,
            left_weight=self.left_projection.weight,
            right_weight=self.right_projection.weight,
            left_bias=self.left_projection.bias,
            right_bias=self.right_projection.bias,
            output_weight=self.output_projection.weight,
            output_bias=self.output_projection.bias,
            msa_norm_eps=self.msa_norm.eps,
            denominator_eps=self.eps,
            divide_before_projection=self.divide_before_projection,
            clamp_denominator=self.clamp_denominator,
            chunk_size=self.chunk_size if chunk_size is None else chunk_size,
            backend=self.backend,
        )


class OuterProductMean(OuterProductMeanBase):
    r"""
    Outer-product mean projection from MSA representations to pair representations.

    Forms the mask-weighted mean over sequence rows of the outer product of the left/right MSA projections,
    then applies the affine output projection. The valid-row count is clamped to one before the projection,
    so the output bias is added once and is never divided by the count.

    Args:
        msa_size: Width of the MSA representation.
        hidden_size: Hidden width of each of the left/right MSA projections.
        pair_size: Width of the produced pair update.
        projection_bias: Whether the left and right MSA projections include biases.
        chunk_size: Number of pair rows per chunk, or ``None`` for automatic sizing.
        backend: Backend selector; resolves to ``"oops"`` or ``"eager"``.
    """

    def __init__(
        self,
        msa_size: int = 64,
        hidden_size: int = 32,
        pair_size: int = 128,
        *,
        projection_bias: bool = False,
        chunk_size: int | None = None,
        backend: str = "auto",
    ) -> None:
        super().__init__(
            msa_size,
            hidden_size,
            pair_size,
            denominator_eps=0.0,
            divide_before_projection=True,
            clamp_denominator=False,
            projection_bias=projection_bias,
            chunk_size=chunk_size,
            backend=backend,
        )


class PostProjectionOuterProductMean(OuterProductMeanBase):
    r"""
    Project an MSA outer-product sum, then normalize the projected pair update.

    The affine output projection is applied to the masked outer-product sum before division by
    ``count + eps``, optionally clamped to at least one. Consequently its output bias is also divided
    by the configured count denominator. This is the
    exact post-projection-normalization equation used by AlphaFold 3-derived MSA trunks and Evoformer.

    Args:
        msa_size: Width of the MSA representation.
        hidden_size: Hidden width of each of the left/right MSA projections.
        pair_size: Width of the produced pair update.
        eps: Epsilon added to the per-pair valid-row count after projection.
        projection_bias: Whether the left and right MSA projections include biases.
        clamp_denominator: Whether to clamp the count-plus-epsilon denominator to at least one.
        backend: Backend selector; resolves to ``"oops"`` or ``"eager"``.
    """

    def __init__(
        self,
        msa_size: int = 64,
        hidden_size: int = 32,
        pair_size: int = 128,
        eps: float = 1e-3,
        *,
        projection_bias: bool = False,
        clamp_denominator: bool = False,
        chunk_size: int | None = None,
        backend: str = "auto",
    ) -> None:
        super().__init__(
            msa_size,
            hidden_size,
            pair_size,
            denominator_eps=eps,
            divide_before_projection=False,
            clamp_denominator=clamp_denominator,
            projection_bias=projection_bias,
            chunk_size=chunk_size,
            backend=backend,
        )


class MsaRowGate(nn.Module):
    r"""
    Query-conditioned row weighting for masked outer-product mean.

    Produces positive, mean-one weights over structurally valid MSA rows by pooling
    query-conditioned row features together with four alignment summary statistics
    (sequence identity, coverage, gap fraction, and mean deletion value).

    Args:
        msa_size: Width of the projected MSA representation.
        query_size: Width of the query embedding. ``None`` uses ``msa_size``.
        hidden_size: Hidden width of the query-conditioned row scorer.
        uniform_floor: Minimum uniform weight floor mixed into normalized row weights.
        gap_token_id: Token index treated as a gap when computing alignment statistics.
        backend: Backend selector forwarded to the normalization layers.
    """

    def __init__(
        self,
        msa_size: int,
        query_size: int | None = None,
        hidden_size: int = 32,
        uniform_floor: float = 0.1,
        gap_token_id: int | None = None,
        *,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        if msa_size <= 0:
            raise ValueError(f"msa_size must be positive, got {msa_size}")
        query_size = msa_size if query_size is None else query_size
        if query_size <= 0:
            raise ValueError(f"query_size must be positive, got {query_size}")
        if hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive, got {hidden_size}")
        if not math.isfinite(uniform_floor) or not 0.0 <= uniform_floor <= 1.0:
            raise ValueError(f"uniform_floor must be in [0, 1], got {uniform_floor}")
        if gap_token_id is not None and gap_token_id < 0:
            raise ValueError(f"gap_token_id must be nonnegative, got {gap_token_id}")
        self.msa_size = msa_size
        self.query_size = query_size
        self.uniform_floor = float(uniform_floor)
        self.gap_token_id = gap_token_id
        self.msa_norm = LayerNorm(msa_size, backend=backend)
        self.query_norm = LayerNorm(query_size, backend=backend)
        self.msa_projection = nn.Linear(msa_size, hidden_size)
        self.query_projection = nn.Linear(query_size, hidden_size, bias=False)
        self.score_projection = nn.Linear(hidden_size + 4, 1)
        nn.init.zeros_(self.score_projection.weight)
        nn.init.zeros_(self.score_projection.bias)
        self.row_chunk_size = 128

    def forward(
        self,
        msa: Tensor,
        query_embedding: Tensor,
        *,
        msa_mask: Tensor | None = None,
        token_mask: Tensor | None = None,
        msa_tokens: Tensor | None = None,
        query_tokens: Tensor | None = None,
        deletion_value: Tensor | None = None,
        checkpoint: Callable[..., Any] | None = None,
    ) -> Tensor:
        r"""Compute per-row quality weights with shape ``[..., S]`` in the promoted input dtype."""
        if isinstance(msa, NestedTensor):
            batch_dim = nested_batch_dim(msa)
            msa_items = msa.unbind(batch_dim)
            count = len(msa_items)
            ragged = (0,) if 0 in msa.ragged_dims else ()
            return nested_like(
                msa,
                [
                    self.forward(
                        m,
                        q,
                        msa_mask=mm,
                        token_mask=tm,
                        msa_tokens=mt,
                        query_tokens=qt,
                        deletion_value=dv,
                        checkpoint=checkpoint,
                    )
                    for m, q, mm, tm, mt, qt, dv in zip(
                        msa_items,
                        unbind_nested_or_batch(query_embedding, batch_dim=batch_dim, count=count),
                        unbind_nested_or_batch(msa_mask, batch_dim=batch_dim, count=count),
                        unbind_nested_or_batch(token_mask, batch_dim=batch_dim, count=count),
                        unbind_nested_or_batch(msa_tokens, batch_dim=batch_dim, count=count),
                        unbind_nested_or_batch(query_tokens, batch_dim=batch_dim, count=count),
                        unbind_nested_or_batch(deletion_value, batch_dim=batch_dim, count=count),
                        strict=True,
                    )
                ],
                ragged_dims=ragged,
            )

        batch_shape = msa.shape[:-3]
        n_rows, n_tokens = msa.shape[-3:-1]
        structural = (
            torch.ones(msa.shape[:-1], device=msa.device, dtype=torch.bool) if msa_mask is None else msa_mask > 0
        )
        valid_rows = structural.any(-1)
        output_dtype = torch.promote_types(msa.dtype, query_embedding.dtype)
        dtype = torch.promote_types(output_dtype, torch.float32)
        if n_rows == 0:
            return msa.new_empty((*batch_shape, 0), dtype=output_dtype)
        columns = (
            torch.ones((*batch_shape, n_tokens), device=msa.device, dtype=torch.bool)
            if token_mask is None
            else token_mask > 0
        )
        scoring_mask = structural & columns.unsqueeze(-2)
        query_embedding = query_embedding.masked_fill(~scoring_mask.any(dim=-2).unsqueeze(-1), 0.0)
        query = self.query_projection(self.query_norm(query_embedding))
        chunks = []
        for start in range(0, n_rows, self.row_chunk_size):
            row_slice = slice(start, start + self.row_chunk_size)
            inputs = (msa[..., row_slice, :, :], query, scoring_mask[..., row_slice, :])
            pooled = self._pool_chunk(*inputs) if checkpoint is None else checkpoint(self._pool_chunk, *inputs)
            chunks.append(pooled)
        pooled = torch.cat(chunks, dim=-2)
        stats = self._statistics(msa, scoring_mask, columns, msa_tokens, query_tokens, deletion_value)
        score_input = torch.cat((pooled, stats), dim=-1)
        if not (
            score_input.dtype != torch.float64
            and self.score_projection.weight.dtype != torch.float64
            and torch.is_autocast_enabled(score_input.device.type)
        ):
            score_input = score_input.to(dtype=self.score_projection.weight.dtype)
        scores = self.score_projection(score_input).squeeze(-1).to(dtype=dtype)
        has_columns = scoring_mask.any(dim=(-1, -2), keepdim=False)
        scores = torch.where(has_columns.unsqueeze(-1), scores, torch.zeros_like(scores))
        scores = scores.masked_fill(~valid_rows, torch.finfo(dtype).min)
        probabilities = scores.softmax(-1)
        row_count = valid_rows.sum(-1, keepdim=True).to(dtype=dtype)
        weights = self.uniform_floor + (1.0 - self.uniform_floor) * row_count * probabilities
        return (weights * valid_rows.to(dtype=dtype)).to(dtype=output_dtype)

    def _pool_chunk(self, msa: Tensor, query: Tensor, score_mask: Tensor) -> Tensor:
        excluded = ~score_mask.unsqueeze(-1)
        msa = msa.masked_fill(excluded, 0.0)
        hidden = F.silu(self.msa_projection(self.msa_norm(msa)) + query.unsqueeze(-3))
        dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
        pooled = hidden.masked_fill(excluded, 0.0).sum(-2, dtype=dtype)
        return pooled / score_mask.sum(-1, keepdim=True).clamp_min(1)

    def _statistics(
        self,
        msa: Tensor,
        available: Tensor,
        columns: Tensor,
        msa_tokens: Tensor | None,
        query_tokens: Tensor | None,
        deletion_value: Tensor | None,
    ) -> Tensor:
        if msa_tokens is not None and self.gap_token_id is None:
            raise ValueError("gap_token_id must be provided explicitly when msa_tokens are given")
        dtype = torch.float64 if msa.dtype == torch.float64 else torch.float32
        valid_count = available.sum(-1).to(dtype=dtype)
        nongap = available if msa_tokens is None else available & (msa_tokens != self.gap_token_id)
        covered_count = nongap.sum(-1).to(dtype=dtype)
        column_count = columns.sum(-1, keepdim=True).to(dtype=dtype).clamp_min(1)
        coverage = covered_count / column_count
        gap_fraction = (valid_count - covered_count) / valid_count.clamp_min(1)
        identity = torch.zeros_like(coverage)
        if msa_tokens is not None and query_tokens is not None:
            comparable = nongap & (query_tokens.unsqueeze(-2) != self.gap_token_id)
            matches = comparable & (msa_tokens == query_tokens.unsqueeze(-2))
            identity = matches.sum(-1).to(dtype=dtype) / comparable.sum(-1).to(dtype=dtype).clamp_min(1)
        deletion = torch.zeros_like(coverage)
        if deletion_value is not None:
            deletion = deletion_value.masked_fill(~nongap, 0.0).sum(-1, dtype=dtype) / covered_count.clamp_min(1)
        return torch.stack((identity, coverage, gap_fraction, deletion), dim=-1)
