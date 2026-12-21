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

r"""PyTorch RhoFold+ model."""

from __future__ import annotations

import math
import operator
from collections import defaultdict
from dataclasses import field
from functools import partial
from typing import Any, Callable, Sequence, cast

import numpy as np
import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from tensordict import tensorclass
from torch import Tensor, nn

from ...chemistry.profile import get_rna_reference_chemistry
from ...data.tokenization import TOKEN_INDEX, TOKENS
from ...errors import RequestRef, fail
from ...functions import pair_mask_from_token_mask
from ...functions.attention import projected_attention
from ...functions.backend import resolve_config_backend
from ...functions.geometry import (
    apply_inverse_rigid_transform,
    apply_rigid_transform,
    rotate_vectors,
    rotation_from_two_vectors,
    unit_quaternion_to_rotation,
)
from ...metrics import categorical_mean
from ...modules.attention import GatedMultiheadAttentionProjection, MultiheadAttention, TriangleAttention
from ...modules.feedforward import FeedForward
from ...modules.msa import PostProjectionOuterProductMean
from ...modules.normalization import LayerNorm
from ...modules.pair import TriangleMultiplication
from ...modules.transition import FeedForwardTransition
from ..base import Model
from ..tensors import TensorCollection
from .config import RhoFoldConfig, RhoFoldRefinerConfig, RhoFoldRnaFmConfig


class RhoFoldModel(Model):
    r"""
    Predict single-RNA structures with RhoFold+.

    ``forward`` accepts [`RhoFoldInput`][] and returns [`RhoFoldOutput`][].
    ``sample`` returns [`RhoFoldOutput`][] in evaluation mode.
    [`RhoFoldPipeline`][ofoldx.models.rhofold.RhoFoldPipeline] prepares inputs and
    decodes predictions into public results.

    Args:
        config: Model architecture configuration.

    Notes:
        Preparation accepts one standard RNA chain (A, C, G, and U) per target. Non-polymer components
        other than water are excluded from the RNA token axis. Dense batches consume explicit
        ``token_mask`` and ``msa_mask`` fields and callers own padding and mask correctness. Ragged
        batches use batch-first ``NestedTensor`` fields with per-target ``(K_i, L_i)`` MSA and
        ``(L_i,)`` query axes and return batch-first nested prediction fields. The graph preserves
        the active floating dtype of its parameters and inputs; released-checkpoint parity is
        verified in float32. The model is deterministic after preparation.

    Examples:
        >>> import torch
        >>> from ofoldx.models.rhofold import RhoFoldConfig, RhoFoldModel
        >>> with torch.device("meta"):
        ...     model = RhoFoldModel(RhoFoldConfig())
        >>> model.training
        True
    """

    config_class = RhoFoldConfig
    config: RhoFoldConfig

    def __init__(self, config: RhoFoldConfig | None = None) -> None:
        config = self.config_class() if config is None else config
        config.validate()
        super().__init__(config)
        msa = config.msa_embedder
        recycling = config.recycling_embedder
        encoder = config.encoder
        structure = config.structure_module
        self.msa_embedder = RhoFoldMsaEmbedder(
            msa_size=config.msa_size,
            pair_size=config.pair_size,
            max_positions=msa.max_positions,
            pair_position_dropout=msa.pair_position_dropout,
            rna_fm=msa.rna_fm,
        )
        self.recycling_embedder = RhoFoldRecyclingEmbedder(
            msa_size=config.msa_size,
            pair_size=config.pair_size,
            min_bin=recycling.min_bin,
            max_bin=recycling.max_bin,
            num_distogram_bins=recycling.num_distogram_bins,
        )
        self.encoder = RhoFoldEncoder(
            msa_size=config.msa_size,
            pair_size=config.pair_size,
            single_size=config.single_size,
            msa_attention_head_size=encoder.msa_attention_head_size,
            outer_product_hidden_size=encoder.outer_product_hidden_size,
            outer_product_epsilon=encoder.outer_product_epsilon,
            outer_product_projection_bias=encoder.outer_product_projection_bias,
            triangle_multiplication_hidden_size=encoder.triangle_multiplication_hidden_size,
            triangle_attention_head_size=encoder.triangle_attention_head_size,
            triangle_projection_bias=encoder.triangle_projection_bias,
            num_msa_attention_heads=encoder.num_msa_attention_heads,
            num_triangle_attention_heads=encoder.num_triangle_attention_heads,
            num_blocks=encoder.num_blocks,
            expansion=encoder.expansion,
            checkpoint_group_size=encoder.checkpoint_group_size,
        )
        self.structure_module = RhoFoldStructureModule(
            single_size=config.single_size,
            pair_size=config.pair_size,
            head_size=structure.head_size,
            angle_resnet_hidden_size=structure.angle_resnet_hidden_size,
            num_attention_heads=structure.num_attention_heads,
            num_query_key_points=structure.num_query_key_points,
            num_value_points=structure.num_value_points,
            num_blocks=structure.num_blocks,
            num_transition_blocks=structure.num_transition_blocks,
            num_angle_resnet_blocks=structure.num_angle_resnet_blocks,
            num_angles=structure.num_angles,
            translation_scale=structure.translation_scale,
            epsilon=structure.epsilon,
            masking_value=structure.masking_value,
            coordinate_epsilon=structure.coordinate_epsilon,
            num_atom_slots=structure.num_atom_slots,
            refiner=structure.refiner,
        )
        self.plddt_head = RhoFoldPlddtHead(
            input_size=config.single_size,
            num_plddt_bins=config.heads.plddt.num_plddt_bins,
        )
        self.secondary_structure_head = RhoFoldSecondaryStructureHead(
            input_size=config.pair_size,
            num_classes=config.heads.secondary_structure.num_classes,
            expansion=config.heads.secondary_structure.expansion,
            dropout=config.heads.secondary_structure.dropout,
        )
        self.distance_head = RhoFoldDistanceHead(
            input_size=config.pair_size,
            num_distogram_bins=config.heads.distance.num_distogram_bins,
            expansion=config.heads.distance.expansion,
            dropout=config.heads.distance.dropout,
        )
        self.post_init()

    def initialize_parameters(self) -> None:
        r"""Apply zero-bias projection and RNA-FM attention initialization."""
        if any(parameter.is_meta for parameter in self.parameters()):
            return
        for module in (self.encoder, self.recycling_embedder):
            for child in module.modules():
                if isinstance(child, nn.Linear) and child.bias is not None:
                    nn.init.zeros_(child.bias)
        for raw_block in self.encoder.blocks:
            block = cast(RhoFoldEncoderBlock, raw_block)
            for holder in (
                cast(RhoFoldMsaRowAttention, block.msa_row_attention),
                cast(RhoFoldMsaColumnAttention, block.msa_column_attention),
            ):
                projection = cast(MultiheadAttention, holder.attention).projection
                for linear in (
                    cast(GatedMultiheadAttentionProjection, projection).output_projection,
                    cast(GatedMultiheadAttentionProjection, projection).gate_projection,
                ):
                    if linear.bias is not None:
                        nn.init.zeros_(linear.bias)
        for child in self.structure_module.block.modules():
            if isinstance(child, nn.Linear) and child.bias is not None:
                nn.init.zeros_(child.bias)
        if self.structure_module.single_projection.bias is not None:
            nn.init.zeros_(self.structure_module.single_projection.bias)
        if self.msa_embedder.rna_fm is not None:
            for raw_block in self.msa_embedder.rna_fm.blocks:
                rna_fm_block = cast(RhoFoldRnaFmBlock, raw_block)
                attention = cast(RhoFoldRnaFmAttention, rna_fm_block.self_attention)
                nn.init.xavier_uniform_(attention.key_projection.weight, gain=1 / math.sqrt(2))
                nn.init.xavier_uniform_(attention.value_projection.weight, gain=1 / math.sqrt(2))
                nn.init.xavier_uniform_(attention.query_projection.weight, gain=1 / math.sqrt(2))
                nn.init.xavier_uniform_(attention.output_projection.weight)
                if attention.output_projection.bias is not None:
                    nn.init.constant_(attention.output_projection.bias, 0.0)

    @property
    def coordinate_converter(self) -> RhoFoldRnaCoordinateConverter:
        r"""Return the deterministic all-atom coordinate converter owned by the structure module."""
        return self.structure_module.converter

    def forward(
        self,
        input: RhoFoldInput,
        *,
        num_recycles: int | None = None,
    ) -> RhoFoldOutput:
        r"""
        Predict structures for one target or a dense or ragged batch.

        Args:
            input: Prepared RhoFold+ input features with explicit token and MSA masks.
                Dense batches use tensor fields; ragged batches use ``NestedTensor`` fields.
            num_recycles: Number of recycling cycles. ``None`` uses the configured default.

        Returns:
            The final-cycle RhoFold+ prediction. Ragged nested inputs return all sequence-axis
            fields as ``NestedTensor`` values; ``mean_plddt`` remains dense ``(B,)``.

        Raises:
            InvalidRequestError: ``value_invalid`` if ``input`` is not a [`RhoFoldInput`][], if
                tensor fields or masks are malformed, or if ``num_recycles`` is not positive.
        """
        if not isinstance(input, RhoFoldInput):
            fail("value_invalid", RequestRef("input", type(input).__name__))
        num_recycles = self.config.num_recycles if num_recycles is None else operator.index(num_recycles)
        if num_recycles < 1:
            fail("value_invalid", RequestRef("num_recycles", str(num_recycles)))
        msa_tokens = input.msa_tokens[:, : self.config.msa_depth]
        msa_mask = input.msa_mask[:, : self.config.msa_depth]
        pair_mask = pair_mask_from_token_mask(input.token_mask, backend=self.backend)
        recycling_inputs: dict[str, Tensor] | None = None
        output, recycling_inputs = self._run_cycle(
            msa_tokens,
            input.rna_fm_tokens,
            msa_mask,
            input.token_mask,
            pair_mask,
            recycling_inputs,
        )
        for _ in range(1, num_recycles):
            output, recycling_inputs = self._run_cycle(
                msa_tokens,
                input.rna_fm_tokens,
                msa_mask,
                input.token_mask,
                pair_mask,
                recycling_inputs,
            )
        return output

    @torch.inference_mode()
    def sample(
        self,
        input: RhoFoldInput,
        *,
        num_recycles: int | None = None,
    ) -> RhoFoldOutput:
        r"""
        Predict a structure in inference mode.

        Args:
            input: Prepared RhoFold+ input features.
            num_recycles: Number of recycling cycles. ``None`` uses the configured default.

        Returns:
            The predicted RhoFold+ output.
        """
        was_training = self.training
        self.eval()
        try:
            return self.forward(input, num_recycles=num_recycles)
        finally:
            self.train(was_training)

    def _run_cycle(
        self,
        msa_tokens: Tensor,
        rna_fm_tokens: Tensor | None,
        msa_mask: Tensor,
        token_mask: Tensor,
        pair_mask: Tensor,
        recycling_inputs: dict[str, Tensor] | None,
    ) -> tuple[RhoFoldOutput, dict[str, Tensor]]:
        r"""Run one recycling cycle of the RhoFold+ network."""
        msa, pair = self.msa_embedder(
            msa_tokens,
            rna_fm_tokens,
            msa_mask=msa_mask,
            token_mask=token_mask,
            pair_mask=pair_mask,
        )
        if recycling_inputs is not None:
            msa_update, pair_update = self.recycling_embedder(
                recycling_inputs["single_representation"],
                recycling_inputs["pair"],
                recycling_inputs["c1_coordinates"],
            )
            query_update = msa_update.unsqueeze(1)
            msa = torch.cat(
                (msa[..., :1, :, :] + query_update, msa[..., 1:, :, :]),
                dim=-3,
            )
            pair = pair + pair_update
        msa, pair, single = self.encoder(msa, pair, msa_mask=msa_mask, pair_mask=pair_mask)
        structure = self.structure_module(msa_tokens, single, pair, mask=token_mask, pair_mask=pair_mask)
        last_single = structure.single_representation[:, -1]
        residue_plddt, mean_plddt = self.plddt_head(last_single, mask=token_mask)
        pair_scale = pair_mask.unsqueeze(-3).to(dtype=pair.dtype)
        secondary_structure_logits = self.secondary_structure_head(pair) * pair_scale
        phosphorus_logits, c4_logits, nitrogen_logits = self.distance_head(pair)
        phosphorus_logits = phosphorus_logits * pair_scale
        c4_logits = c4_logits * pair_scale
        nitrogen_logits = nitrogen_logits * pair_scale
        output = RhoFoldOutput(
            backbone_frames=structure.backbone_frames,
            unnormalized_torsion_angles=structure.unnormalized_torsion_angles,
            torsion_angles=structure.torsion_angles,
            single_representation=structure.single_representation,
            residue_plddt=residue_plddt,
            mean_plddt=mean_plddt,
            secondary_structure_logits=secondary_structure_logits,
            phosphorus_distance_logits=phosphorus_logits,
            c4_distance_logits=c4_logits,
            nitrogen_distance_logits=nitrogen_logits,
            coordinates=structure.coordinates,
            c1_coordinates=structure.c1_coordinates,
            batch_size=[len(msa_tokens)],
        )
        recycling_outputs = {
            "single_representation": msa[..., 0, :, :].detach(),
            "pair": pair.detach(),
            "c1_coordinates": structure.c1_coordinates.detach(),
        }
        return output, recycling_outputs


class RhoFoldMsaEmbedder(nn.Module):
    r"""
    Embed canonical token MSA and pair representations with an optional frozen RNA-FM encoder.

    Args:
        msa_size: Width of the MSA representation.
        pair_size: Width of the pair representation.
        max_positions: Maximum supported RNA length for learned MSA positions.
        pair_position_dropout: Dropout probability on pair positional encodings.
        rna_fm: RNA-FM encoder configuration.
    """

    def __init__(
        self,
        msa_size: int,
        pair_size: int,
        max_positions: int,
        pair_position_dropout: float,
        rna_fm: RhoFoldRnaFmConfig,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.msa_embedding = RhoFoldMsaEmbedding(msa_size, max_positions=max_positions)
        self.rna_fm: RhoFoldRnaFmEncoder | None = None
        self.rna_fm_projection: nn.Linear | None = None
        if rna_fm.enabled:
            self.rna_fm = RhoFoldRnaFmEncoder(
                hidden_size=rna_fm.hidden_size,
                num_blocks=rna_fm.num_blocks,
                num_attention_heads=rna_fm.num_attention_heads,
                intermediate_size=rna_fm.intermediate_size,
                max_positions=rna_fm.max_positions,
                backend=backend,
            )
            self.rna_fm.eval()
            for parameter in self.rna_fm.parameters():
                parameter.requires_grad_(False)
            self.rna_fm_projection = nn.Linear(rna_fm.hidden_size + msa_size, msa_size)
        self.pair_embedding = RhoFoldPairEmbedding(pair_size, dropout=pair_position_dropout, backend=backend)

    def forward(
        self,
        msa_tokens: Tensor,
        rna_fm_tokens: Tensor | None = None,
        *,
        msa_mask: Tensor | None = None,
        token_mask: Tensor | None = None,
        pair_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        r"""
        Embed token MSA rows and the query pair representation.

        Args:
            msa_tokens: Canonical token classes with shape ``(B, K, L)`` or ragged nested elements.
            rna_fm_tokens: Canonical query token classes with shape ``(B, L)`` or ragged nested
                elements.
            msa_mask: Explicit MSA validity mask matching ``msa_tokens``.
            token_mask: Explicit query-token validity mask matching ``rna_fm_tokens``.
            pair_mask: Optional query-pair validity mask; derived from ``token_mask`` when omitted.

        Returns:
            The MSA representation and pair representation in the input's dense or nested layout.
        """
        if msa_mask is not None:
            msa_mask = msa_mask.bool()
        if token_mask is not None:
            token_mask = token_mask.bool()
        msa = self.msa_embedding(msa_tokens, mask=msa_mask)
        if self.rna_fm is not None:
            if rna_fm_tokens is None:
                fail("value_invalid", RequestRef("rna_fm_tokens", "None"))
            projection = cast(nn.Linear, self.rna_fm_projection)
            token_representations = self.rna_fm(rna_fm_tokens, mask=token_mask)
            token_representations = _expand_token_to_msa(token_representations, msa_tokens)
            msa = projection(torch.cat([token_representations, msa], dim=-1))
        query_tokens = rna_fm_tokens if rna_fm_tokens is not None else msa_tokens[:, 0, :]
        pair = self.pair_embedding(query_tokens, mask=token_mask, pair_mask=pair_mask)
        return msa, pair


class RhoFoldMsaEmbedding(nn.Module):
    r"""Embed canonical MSA token classes and learned sequence positions."""

    def __init__(self, msa_size: int, max_positions: int) -> None:
        super().__init__()
        padding_idx = TOKEN_INDEX["<pad>"]
        self.token_embedding = nn.Embedding(len(TOKENS), msa_size, padding_idx=padding_idx)
        self.position_embedding = RhoFoldLearnedPositionalEmbedding(max_positions, msa_size, padding_idx)

    def forward(self, tokens: Tensor, *, mask: Tensor | None = None) -> Tensor:
        r"""
        Embed MSA token classes with learned per-row positions.

        Args:
            tokens: Token classes with shape ``(B, K, L)`` or ragged nested elements ``(K_i, L_i)``.
            mask: Optional explicit token validity mask matching ``tokens``.

        Returns:
            Embedded MSA features with shape ``(B, K, L, msa_size)`` or nested elements
            ``(K_i, L_i, msa_size)``.
        """
        features = self.token_embedding(tokens)
        positions = self.position_embedding(tokens, mask=mask)
        return features + positions


class RhoFoldPairEmbedding(nn.Module):
    r"""Embed the query sequence into a pair representation with 2D positional encoding."""

    def __init__(self, pair_size: int, *, dropout: float, backend: str = "auto") -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.token_embedding = nn.Embedding(len(TOKENS), pair_size // 2)
        self.projection = nn.Linear(pair_size, pair_size)
        self.position_embedding = RhoFoldPairPositionalEncoding(pair_size, dropout=dropout)

    def forward(
        self,
        query_tokens: Tensor,
        *,
        mask: Tensor | None = None,
        pair_mask: Tensor | None = None,
    ) -> Tensor:
        r"""
        Embed query token classes into a left/right pair representation.

        Args:
            query_tokens: Query token classes with shape ``(B, L)`` or ragged nested elements.
            mask: Optional query-token validity mask matching ``query_tokens``.
            pair_mask: Optional query-pair validity mask; derived from ``mask`` when omitted.

        Returns:
            Pair features with shape ``(B, L, L, pair_size)`` or nested elements
            ``(L_i, L_i, pair_size)``.
        """
        embeddings = self.token_embedding(query_tokens)
        left, right = torch.broadcast_tensors(embeddings.unsqueeze(2), embeddings.unsqueeze(1))
        pair = self.projection(torch.cat((left, right), dim=-1))
        pair = self.position_embedding(pair)
        if pair_mask is None and mask is not None:
            pair_mask = pair_mask_from_token_mask(mask, backend=self.backend)
        if pair_mask is not None:
            pair = pair * pair_mask.bool().unsqueeze(-1).to(dtype=pair.dtype)
        return pair


class RhoFoldPairPositionalEncoding(nn.Module):
    r"""Add sinusoidal row and column positional features to a pair representation."""

    div_term: Tensor

    def __init__(self, pair_size: int, *, dropout: float) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        half_width = pair_size // 2
        frequency = torch.exp(torch.arange(0.0, half_width, 2) * -(math.log(10000.0) / half_width))
        self.register_buffer("div_term", frequency, persistent=False)

    def forward(self, pair: Tensor) -> Tensor:
        r"""
        Add 2D positional encodings derived from token sequence positions.

        Args:
            pair: Pair features with shape ``(B, L, L, pair_size)``.

        Returns:
            Pair features with the same shape.
        """
        length = pair.shape[1]
        positions = torch.arange(length, device=self.div_term.device)
        angles = positions.unsqueeze(1) * self.div_term
        encoding = torch.cat((angles.sin(), angles.cos()), dim=-1)
        row_encoding = encoding.unsqueeze(1).expand(length, length, -1)
        column_encoding = encoding.unsqueeze(0).expand(length, length, -1)
        positional = torch.cat((row_encoding, column_encoding), dim=-1).to(device=pair.device, dtype=pair.dtype)
        if isinstance(pair, NestedTensor):
            positional = pair.nested_like(positional.unsqueeze(0).expand(pair.shape[0], length, length, -1))
        return self.dropout(pair + positional)


class RhoFoldLearnedPositionalEmbedding(nn.Embedding):
    r"""Learned positional embeddings indexed by the cumulative non-padding position count."""

    def __init__(self, num_embeddings: int, embedding_dim: int, padding_idx: int) -> None:
        num_embeddings_ = num_embeddings + padding_idx + 1 if padding_idx is not None else num_embeddings
        super().__init__(num_embeddings_, embedding_dim, padding_idx)
        self.max_positions = num_embeddings

    def forward(self, input: Tensor, *, mask: Tensor | None = None) -> Tensor:
        r"""
        Embed token positions with invalid positions excluded from the cumulative count.

        Args:
            input: Token indices with shape ``(..., L)`` or ragged nested token fields.
            mask: Optional explicit validity mask matching ``input``.

        Returns:
            Positional embeddings matching ``input`` with a trailing ``embedding_dim`` axis.
        """
        padding_idx = self.padding_idx if self.padding_idx is not None else 0
        valid = input.ne(padding_idx).int() if mask is None else mask.bool().int()
        positions = (torch.cumsum(valid, dim=-1).type_as(valid) * valid).long() + padding_idx
        return F.embedding(
            positions,
            self.weight,
            self.padding_idx,
            self.max_norm,
            self.norm_type,
            self.scale_grad_by_freq,
            self.sparse,
        )


class RhoFoldRnaFmEncoder(nn.Module):
    r"""RNA-FM encoder on the canonical 72-class token axis."""

    def __init__(
        self,
        hidden_size: int,
        num_blocks: int,
        num_attention_heads: int,
        intermediate_size: int,
        max_positions: int,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.hidden_size = hidden_size
        self.padding_idx = TOKEN_INDEX["<pad>"]
        self.token_embedding = nn.Embedding(len(TOKENS), hidden_size, padding_idx=self.padding_idx)
        self.position_embedding = RhoFoldLearnedPositionalEmbedding(max_positions, hidden_size, self.padding_idx)
        self.embed_norm_before = LayerNorm(hidden_size, backend=backend)
        self.blocks = nn.ModuleList(
            RhoFoldRnaFmBlock(
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                num_attention_heads=num_attention_heads,
                backend=backend,
            )
            for _ in range(num_blocks)
        )
        self.embed_norm_after = LayerNorm(hidden_size, backend=backend)

    def forward(self, tokens: Tensor, *, mask: Tensor | None = None) -> Tensor:
        r"""
        Encode canonical query token classes into residue representations.

        Args:
            tokens: Query token classes with shape ``(B, L)`` or ragged nested elements ``(L_i,)``.
            mask: Optional explicit token validity mask matching ``tokens``.

        Returns:
            Hidden representations after the final layer norm with shape ``(B, L, hidden_size)``
            or nested elements ``(L_i, hidden_size)``.
        """
        valid = tokens.ne(self.padding_idx) if mask is None else mask.bool()
        features = self.token_embedding(tokens) + self.position_embedding(tokens, mask=valid)
        features = self.embed_norm_before(features)
        features = features * valid.unsqueeze(-1).to(dtype=features.dtype)
        for block in self.blocks:
            features = block(features, key_padding_mask=valid)
        return self.embed_norm_after(features)


class RhoFoldRnaFmBlock(nn.Module):
    r"""One pre-norm transformer block of the RNA-FM encoder."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_attention_heads: int,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.attention_norm = LayerNorm(hidden_size, backend=backend)
        self.self_attention = RhoFoldRnaFmAttention(
            hidden_size,
            num_attention_heads=num_attention_heads,
            backend=backend,
        )
        self.output_norm = LayerNorm(hidden_size, backend=backend)
        self.intermediate_projection = nn.Linear(hidden_size, intermediate_size)
        self.output_projection = nn.Linear(intermediate_size, hidden_size)

    def forward(self, hidden: Tensor, *, key_padding_mask: Tensor | None = None) -> Tensor:
        r"""
        Apply pre-norm self-attention and feed-forward residual updates.

        Args:
            hidden: Hidden states with shape ``(B, L, hidden_size)`` or ragged nested elements.
            key_padding_mask: Optional validity mask matching the token axes; false entries are
                excluded as attention keys.

        Returns:
            Updated hidden states with the same shape as ``hidden``.
        """
        residual = hidden
        hidden = self.attention_norm(hidden)
        hidden = self.self_attention(hidden, key_padding_mask=key_padding_mask)
        hidden = residual + hidden
        residual = hidden
        hidden = self.output_norm(hidden)
        hidden = F.gelu(self.intermediate_projection(hidden))
        hidden = self.output_projection(hidden)
        return residual + hidden


class RhoFoldRnaFmAttention(nn.Module):
    r"""Multi-head self-attention for the RNA-FM encoder."""

    def __init__(self, hidden_size: int, num_attention_heads: int, backend: str = "auto") -> None:
        super().__init__()
        if hidden_size % num_attention_heads != 0:
            fail("value_invalid", RequestRef("num_attention_heads", str(num_attention_heads)))
        self.backend = resolve_config_backend(backend)
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.head_size = hidden_size // num_attention_heads
        self.scaling = self.head_size**-0.5
        self.query_projection = nn.Linear(hidden_size, hidden_size)
        self.key_projection = nn.Linear(hidden_size, hidden_size)
        self.value_projection = nn.Linear(hidden_size, hidden_size)
        self.output_projection = nn.Linear(hidden_size, hidden_size)

    def forward(self, query: Tensor, *, key_padding_mask: Tensor | None = None) -> Tensor:
        r"""
        Attend over sequence positions within each batch element.

        Args:
            query: Hidden states with shape ``(B, L, hidden_size)`` or ragged nested elements
                ``(L_i, hidden_size)``.
            key_padding_mask: Optional validity mask matching the token axes; false entries are
                excluded as attention keys.

        Returns:
            Attention output with the same shape as ``query``.
        """
        projected_query = (
            (self.query_projection(query) * self.scaling)
            .unflatten(-1, (self.num_attention_heads, self.head_size))
            .transpose(-2, -3)
        )
        key = self.key_projection(query).unflatten(-1, (self.num_attention_heads, self.head_size)).transpose(-2, -3)
        value = self.value_projection(query).unflatten(-1, (self.num_attention_heads, self.head_size)).transpose(-2, -3)
        output = cast(
            Tensor,
            projected_attention(
                projected_query,
                key,
                value,
                attention_mask=None if key_padding_mask is None else key_padding_mask.unsqueeze(-2),
                dropout_p=0.0,
                scale=1.0,
                backend=self.backend,
            ),
        )
        output = output.transpose(-2, -3).flatten(-2)
        return self.output_projection(output)


class RhoFoldRecyclingEmbedder(nn.Module):
    r"""
    Embed the previous cycle's single and pair states, plus C1' coordinates, for recycling.

    Args:
        msa_size: Width of the recycled query-row representation.
        pair_size: Width of the pair representation.
        min_bin: Smallest squared-distance bin edge in angstroms.
        max_bin: Largest squared-distance bin edge in angstroms.
        num_distogram_bins: Number of squared-distance bins.
    """

    def __init__(
        self,
        msa_size: int,
        pair_size: int,
        min_bin: float,
        max_bin: float,
        num_distogram_bins: int,
    ) -> None:
        super().__init__()
        self.msa_size = msa_size
        self.pair_size = pair_size
        self.min_bin = min_bin
        self.max_bin = max_bin
        self.num_distogram_bins = num_distogram_bins
        self.inf = 1e8
        self.msa_norm = LayerNorm(msa_size)
        self.pair_norm = LayerNorm(pair_size)
        self.distogram_projection = nn.Linear(num_distogram_bins, pair_size)

    def forward(self, msa: Tensor, pair: Tensor, coordinates: Tensor) -> tuple[Tensor, Tensor]:
        r"""
        Compute recycling updates for the query MSA row and pair representation.

        Args:
            msa: First row of the MSA representation with shape ``(B, L, msa_size)``.
            pair: Pair representation with shape ``(B, L, L, pair_size)``.
            coordinates: Predicted C1' coordinates with shape ``(B, L, 3)``.

        Returns:
            The query-row update ``(B, L, msa_size)`` and pair update ``(B, L, L, pair_size)``.
        """
        msa_update = self.msa_norm(msa)
        pair_update = self.pair_norm(pair)
        bins = torch.linspace(
            self.min_bin,
            self.max_bin,
            self.num_distogram_bins,
            dtype=coordinates.dtype,
            device=coordinates.device,
            requires_grad=False,
        )
        squared_bins = bins**2
        upper = torch.cat([squared_bins[1:], squared_bins.new_tensor([self.inf])], dim=-1)
        distances = torch.sum((coordinates[..., None, :] - coordinates[..., None, :, :]) ** 2, dim=-1, keepdim=True)
        distogram = ((distances > squared_bins) * (distances < upper)).type(coordinates.dtype)
        pair_update = pair_update + self.distogram_projection(distogram)
        return msa_update, pair_update


class RhoFoldEncoder(nn.Module):
    r"""
    Refine MSA and pair representations through the recycled Evoformer-style encoder.

    Args:
        msa_size: Width of the MSA representation.
        pair_size: Width of the pair representation.
        single_size: Width of the projected single representation.
        msa_attention_head_size: Per-head MSA attention width.
        outer_product_hidden_size: Hidden width of the MSA outer-product mean.
        outer_product_epsilon: Normalization epsilon of the outer-product mean.
        outer_product_projection_bias: Whether left and right outer-product projections carry biases.
        triangle_multiplication_hidden_size: Hidden width of triangle multiplication.
        triangle_attention_head_size: Per-head triangle-attention width.
        triangle_projection_bias: Whether triangle multiplication and attention projections carry biases.
        num_msa_attention_heads: Number of MSA attention heads.
        num_triangle_attention_heads: Number of triangle-attention heads.
        num_blocks: Number of encoder blocks.
        expansion: Feed-forward expansion factor.
        checkpoint_group_size: Number of blocks per activation-checkpoint group.
    """

    def __init__(
        self,
        msa_size: int,
        pair_size: int,
        single_size: int,
        msa_attention_head_size: int,
        outer_product_hidden_size: int,
        outer_product_epsilon: float,
        outer_product_projection_bias: bool,
        triangle_multiplication_hidden_size: int,
        triangle_attention_head_size: int,
        triangle_projection_bias: bool,
        num_msa_attention_heads: int,
        num_triangle_attention_heads: int,
        num_blocks: int,
        expansion: int,
        checkpoint_group_size: int,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.checkpoint_group_size = checkpoint_group_size
        self.gradient_checkpointing = False
        self.blocks = nn.ModuleList(
            RhoFoldEncoderBlock(
                msa_size=msa_size,
                pair_size=pair_size,
                msa_attention_head_size=msa_attention_head_size,
                outer_product_hidden_size=outer_product_hidden_size,
                outer_product_epsilon=outer_product_epsilon,
                outer_product_projection_bias=outer_product_projection_bias,
                triangle_multiplication_hidden_size=triangle_multiplication_hidden_size,
                triangle_attention_head_size=triangle_attention_head_size,
                triangle_projection_bias=triangle_projection_bias,
                num_msa_attention_heads=num_msa_attention_heads,
                num_triangle_attention_heads=num_triangle_attention_heads,
                expansion=expansion,
                backend=backend,
            )
            for _ in range(num_blocks)
        )
        self.single_projection = nn.Linear(msa_size, single_size)

    _gradient_checkpointing_func: Callable[..., tuple[Tensor, Tensor]]

    def _forward_blocks(
        self,
        blocks: Sequence[nn.Module],
        msa: Tensor,
        pair: Tensor,
        *,
        msa_mask: Tensor,
        pair_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        for block in blocks:
            msa, pair = block(msa, pair, msa_mask=msa_mask, pair_mask=pair_mask)
        return msa, pair

    def forward(
        self,
        msa: Tensor,
        pair: Tensor,
        *,
        msa_mask: Tensor | None = None,
        pair_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        r"""
        Run every encoder block and project the query MSA row to a single representation.

        Args:
            msa: MSA representation with shape ``(B, K, L, msa_size)`` or ragged nested elements
                ``(K_i, L_i, msa_size)``.
            pair: Pair representation with shape ``(B, L, L, pair_size)`` or ragged nested elements
                ``(L_i, L_i, pair_size)``.
            msa_mask: Explicit MSA validity mask matching the MSA token axes.
            pair_mask: Explicit pair validity mask matching the pair token axes.

        Returns:
            Updated MSA representation, updated pair representation, and single representation in
            the input's dense or nested layout.
        """
        if msa_mask is None:
            msa_mask = torch.ones_like(msa[..., 0], dtype=torch.bool)
        if pair_mask is None:
            pair_mask = torch.ones_like(pair[..., 0], dtype=torch.bool)
        msa_mask = msa_mask.bool()
        pair_mask = pair_mask.bool()
        checkpoint = (
            self._gradient_checkpointing_func
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled()
            else None
        )
        if checkpoint is None:
            msa, pair = self._forward_blocks(
                cast(Sequence[nn.Module], self.blocks), msa, pair, msa_mask=msa_mask, pair_mask=pair_mask
            )
        else:
            blocks = list(self.blocks)
            for start in range(0, len(blocks), self.checkpoint_group_size):
                group = blocks[start : start + self.checkpoint_group_size]
                msa, pair = checkpoint(
                    partial(self._forward_blocks, group),
                    msa,
                    pair,
                    msa_mask=msa_mask,
                    pair_mask=pair_mask,
                )
        single = self.single_projection(msa[..., 0, :, :])
        return msa, pair, single


class RhoFoldEncoderBlock(nn.Module):
    r"""
    One encoder block updating the MSA and pair representations.

    Args:
        msa_size: Width of the MSA representation.
        pair_size: Width of the pair representation.
        msa_attention_head_size: Per-head MSA attention width.
        outer_product_hidden_size: Hidden width of the outer-product mean.
        outer_product_epsilon: Normalization epsilon of the outer-product mean.
        outer_product_projection_bias: Whether left and right outer-product projections carry biases.
        triangle_multiplication_hidden_size: Hidden width of triangle multiplication.
        triangle_attention_head_size: Per-head triangle-attention width.
        triangle_projection_bias: Whether triangle multiplication and attention projections carry biases.
        num_msa_attention_heads: Number of MSA attention heads.
        num_triangle_attention_heads: Number of triangle-attention heads.
        expansion: Feed-forward expansion factor.
    """

    def __init__(
        self,
        msa_size: int,
        pair_size: int,
        msa_attention_head_size: int,
        outer_product_hidden_size: int,
        outer_product_epsilon: float,
        outer_product_projection_bias: bool,
        triangle_multiplication_hidden_size: int,
        triangle_attention_head_size: int,
        triangle_projection_bias: bool,
        num_msa_attention_heads: int,
        num_triangle_attention_heads: int,
        expansion: int,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.msa_row_attention = RhoFoldMsaRowAttention(
            msa_size=msa_size,
            pair_size=pair_size,
            head_size=msa_attention_head_size,
            num_attention_heads=num_msa_attention_heads,
            backend=backend,
        )
        self.msa_column_attention = RhoFoldMsaColumnAttention(
            msa_size=msa_size,
            head_size=msa_attention_head_size,
            num_attention_heads=num_msa_attention_heads,
            backend=backend,
        )
        self.msa_transition = FeedForwardTransition(msa_size, expansion=expansion, backend=backend)
        self.outer_product_mean = PostProjectionOuterProductMean(
            msa_size=msa_size,
            hidden_size=outer_product_hidden_size,
            pair_size=pair_size,
            eps=outer_product_epsilon,
            projection_bias=outer_product_projection_bias,
            backend=backend,
        )
        self.triangle_multiplication_outgoing = TriangleMultiplication(
            pair_size=pair_size,
            hidden_size=triangle_multiplication_hidden_size,
            direction="outgoing",
            projection_bias=triangle_projection_bias,
            backend=backend,
        )
        self.triangle_multiplication_incoming = TriangleMultiplication(
            pair_size=pair_size,
            hidden_size=triangle_multiplication_hidden_size,
            direction="incoming",
            projection_bias=triangle_projection_bias,
            backend=backend,
        )
        self.triangle_attention_starting_node = TriangleAttention(
            pair_size=pair_size,
            head_size=triangle_attention_head_size,
            num_attention_heads=num_triangle_attention_heads,
            output_bias=triangle_projection_bias,
            gate_bias=triangle_projection_bias,
            backend=backend,
        )
        self.triangle_attention_ending_node = TriangleAttention(
            pair_size=pair_size,
            head_size=triangle_attention_head_size,
            num_attention_heads=num_triangle_attention_heads,
            output_bias=triangle_projection_bias,
            gate_bias=triangle_projection_bias,
            backend=backend,
        )
        self.pair_transition = FeedForwardTransition(pair_size, expansion=expansion, backend=backend)

    def forward(
        self,
        msa: Tensor,
        pair: Tensor,
        *,
        msa_mask: Tensor,
        pair_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        r"""
        Apply row and column MSA attention, outer-product mean, and triangle pair updates.

        Args:
            msa: MSA representation with shape ``(B, K, L, msa_size)``.
            pair: Pair representation with shape ``(B, L, L, pair_size)``.
            msa_mask: MSA validity mask with shape ``(B, K, L)``.
            pair_mask: Pair validity mask with shape ``(B, L, L)``.

        Returns:
            Updated MSA and pair representations.
        """
        msa = msa + self.msa_row_attention(msa, pair, msa_mask=msa_mask)
        msa = msa + self.msa_column_attention(msa, msa_mask=msa_mask)
        msa = msa + self.msa_transition(msa, msa_mask)
        pair = pair + self.outer_product_mean(msa, msa_mask)
        pair = pair + self.triangle_multiplication_outgoing(pair, pair_mask)
        pair = pair + self.triangle_multiplication_incoming(pair, pair_mask)
        pair = pair + self.triangle_attention_starting_node(pair, pair_mask)
        ending_update = self.triangle_attention_ending_node(
            pair.transpose(-3, -2),
            pair_mask.transpose(-2, -1),
        )
        pair = pair + ending_update.transpose(-3, -2)
        pair = pair + self.pair_transition(pair, pair_mask)
        return msa, pair


class RhoFoldMsaRowAttention(nn.Module):
    r"""
    Attend over residues within each MSA row with pair-derived head biases and output gating.

    Notes:
        This local wrapper is intentional. The released RhoFold+ checkpoint stores
        query-normalization parameters as ``msa_norm``, but its trained attention graph
        does not apply that normalization. The shared
        [`MsaRowAttentionWithPairBias`][ofoldx.modules.attention.MsaRowAttentionWithPairBias]
        always applies ``query_norm``, so using it here would change the numeric graph and
        state-dict tree. This class reuses the shared attention projection and core while
        preserving the RhoFold+ pair-bias layout, masks, and unused normalization weights.

    Args:
        msa_size: Width of the MSA representation.
        pair_size: Width of the pair representation.
        head_size: Per-head attention width.
        num_attention_heads: Number of attention heads.
    """

    def __init__(
        self,
        msa_size: int,
        pair_size: int,
        head_size: int,
        num_attention_heads: int,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.msa_norm = LayerNorm(msa_size, backend=backend)
        self.pair_norm = LayerNorm(pair_size, backend=backend)
        self.pair_bias_projection = nn.Linear(pair_size, num_attention_heads, bias=False)
        self.attention = MultiheadAttention(
            GatedMultiheadAttentionProjection(
                msa_size,
                num_attention_heads=num_attention_heads,
                head_size=head_size,
                query_bias=False,
                output_bias=True,
                gate_bias=True,
            ),
            backend=backend,
        )

    def forward(self, msa: Tensor, pair: Tensor, *, msa_mask: Tensor) -> Tensor:
        r"""
        Return an additive MSA row-attention update.

        Args:
            msa: MSA representation with shape ``(B, K, L, msa_size)``.
            pair: Pair representation with shape ``(B, L, L, pair_size)``.
            msa_mask: MSA validity mask with shape ``(B, K, L)``.

        Returns:
            Row-attention update with the same shape as ``msa``.
        """
        pair_bias = self.pair_bias_projection(self.pair_norm(pair)).movedim(-1, -3).unsqueeze(1)
        return self.attention(
            msa,
            biases=(pair_bias,),
            attention_mask=msa_mask.unsqueeze(-2).bool(),
        )


class RhoFoldMsaColumnAttention(nn.Module):
    r"""
    Attend over MSA rows independently at each residue position with output gating.

    Notes:
        This local wrapper is intentional. The released RhoFold+ checkpoint stores
        query-normalization parameters as ``msa_norm``, but its trained attention graph
        does not apply that normalization. The shared
        [`MsaColumnAttention`][ofoldx.modules.attention.MsaColumnAttention] always applies
        ``query_norm``, so using it here would change the numeric graph and state-dict
        tree. This class reuses the shared attention projection and core while preserving
        the RhoFold+ transposition layout, masks, and unused normalization weights.

    Args:
        msa_size: Width of the MSA representation.
        head_size: Per-head attention width.
        num_attention_heads: Number of attention heads.
    """

    def __init__(
        self,
        msa_size: int,
        head_size: int,
        num_attention_heads: int,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.msa_norm = LayerNorm(msa_size, backend=backend)
        self.attention = MultiheadAttention(
            GatedMultiheadAttentionProjection(
                msa_size,
                num_attention_heads=num_attention_heads,
                head_size=head_size,
                query_bias=False,
                output_bias=True,
                gate_bias=True,
            ),
            backend=backend,
        )

    def forward(self, msa: Tensor, *, msa_mask: Tensor) -> Tensor:
        r"""
        Return an additive MSA column-attention update.

        Args:
            msa: MSA representation with shape ``(B, K, L, msa_size)``.
            msa_mask: MSA validity mask with shape ``(B, K, L)``.

        Returns:
            Column-attention update with the same shape as ``msa``.
        """
        transposed = msa.transpose(-3, -2)
        attention_mask = msa_mask.transpose(-2, -1).unsqueeze(-2).bool()
        return self.attention(transposed, attention_mask=attention_mask).transpose(-3, -2)


class RhoFoldStructureModule(nn.Module):
    r"""
    Predict backbone frames, torsion angles, and all-atom coordinates from trunk features.

    Args:
        single_size: Width of the single representation.
        pair_size: Width of the pair representation.
        head_size: Per-head invariant-point-attention width.
        angle_resnet_hidden_size: Width of the torsion-angle ResNet.
        num_attention_heads: Number of invariant-point-attention heads.
        num_query_key_points: Number of query/key points per attention head.
        num_value_points: Number of value points per attention head.
        num_blocks: Number of recurrent structure-module blocks.
        num_transition_blocks: Number of transition layers per block.
        num_angle_resnet_blocks: Number of torsion-angle ResNet blocks.
        num_angles: Number of torsion sine/cosine pairs predicted per residue.
        translation_scale: Translation scaling factor applied to output frames.
        epsilon: Small numerical constant used for point normalization.
        masking_value: Large negative attention bias used for masked residue pairs.
        coordinate_epsilon: Axis-normalization epsilon of the RNA coordinate converter.
        num_atom_slots: Number of per-residue all-atom coordinate slots.
        refiner: Post-structure refinement network configuration.
    """

    def __init__(
        self,
        single_size: int,
        pair_size: int,
        head_size: int,
        angle_resnet_hidden_size: int,
        num_attention_heads: int,
        num_query_key_points: int,
        num_value_points: int,
        num_blocks: int,
        num_transition_blocks: int,
        num_angle_resnet_blocks: int,
        num_angles: int,
        translation_scale: float,
        epsilon: float,
        masking_value: float,
        coordinate_epsilon: float,
        num_atom_slots: int,
        refiner: RhoFoldRefinerConfig,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.num_blocks = num_blocks
        self.translation_scale = translation_scale
        self.gradient_checkpointing = False
        self.single_norm = LayerNorm(single_size, backend=backend)
        self.pair_norm = LayerNorm(pair_size, backend=backend)
        self.single_projection = nn.Linear(single_size, single_size)
        self.block = RhoFoldStructureBlock(
            single_size=single_size,
            pair_size=pair_size,
            head_size=head_size,
            angle_resnet_hidden_size=angle_resnet_hidden_size,
            num_attention_heads=num_attention_heads,
            num_query_key_points=num_query_key_points,
            num_value_points=num_value_points,
            num_transition_blocks=num_transition_blocks,
            num_angle_resnet_blocks=num_angle_resnet_blocks,
            num_angles=num_angles,
            epsilon=epsilon,
            masking_value=masking_value,
            backend=backend,
        )
        self.converter = RhoFoldRnaCoordinateConverter(
            num_atom_slots=num_atom_slots,
            epsilon=coordinate_epsilon,
        )
        self.refiner = (
            RhoFoldRefiner(
                hidden_size=refiner.hidden_size,
                use_position_embeddings=refiner.use_position_embeddings,
                num_blocks=refiner.num_blocks,
                num_stages=refiner.num_stages,
                max_positions=refiner.max_positions,
                num_atom_slots=num_atom_slots,
                message_size=refiner.message_size,
                coordinate_norm_epsilon=refiner.coordinate_norm_epsilon,
            )
            if refiner.enabled
            else None
        )

    _gradient_checkpointing_func: Callable[..., tuple[Tensor, Tensor, Tensor, Tensor, Tensor]]

    def forward(
        self,
        msa_tokens: Tensor,
        single: Tensor,
        pair: Tensor,
        *,
        mask: Tensor | None = None,
        rigids: RhoFoldRigidTransform | None = None,
        pair_mask: Tensor | None = None,
    ) -> RhoFoldStructureOutput:
        r"""
        Predict frames, angles, all-atom coordinates, and per-block single features.

        Args:
            msa_tokens: Canonical MSA tokens with shape ``(B, K, L)`` or ragged nested elements
                ``(K_i, L_i)``.
            single: Single representation with shape ``(B, L, single_size)`` or ragged nested
                elements ``(L_i, single_size)``.
            pair: Pair representation with shape ``(B, L, L, pair_size)`` or ragged nested
                elements ``(L_i, L_i, pair_size)``.
            mask: Optional residue validity mask with shape ``(B, L)`` or nested elements
                ``(L_i,)``.
            rigids: Optional initial rigid frames.
            pair_mask: Optional residue pair validity mask; derived from ``mask`` when omitted.

        Returns:
            A typed structure output with batched per-block predictions and final coordinates.
            Ragged inputs return batch-first nested outputs with per-target elements.
        """
        if mask is None:
            mask = torch.ones_like(single[..., 0], dtype=torch.bool)
        mask = mask.bool()
        if pair_mask is None:
            pair_mask = pair_mask_from_token_mask(mask, backend=self.backend)
        else:
            pair_mask = pair_mask.bool()
        nested = isinstance(single, NestedTensor)
        if nested and rigids is not None:
            fail("value_invalid", RequestRef("rigids", "nested"), reason="initial rigids require dense structure input")
        single_mask = mask.unsqueeze(-1).to(dtype=single.dtype)
        pair_mask_f = pair_mask.unsqueeze(-1).to(dtype=pair.dtype)
        single = self.single_norm(single) * single_mask
        pair = self.pair_norm(pair) * pair_mask_f
        single_initial = single
        single = self.single_projection(single) * single_mask
        if rigids is None:
            rigids = RhoFoldRigidTransform.identity_like(
                single,
                dtype=single.dtype,
                device=single.device,
                requires_grad=self.training,
            )
        checkpoint = (
            self._gradient_checkpointing_func
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled()
            else None
        )
        frames: list[Tensor] = []
        unnormalized_angles: list[Tensor] = []
        torsion_angles: list[Tensor] = []
        singles: list[Tensor] = []
        last_frame: Tensor | None = None
        last_angles: Tensor | None = None
        for block_index in range(self.num_blocks):
            if checkpoint is None:
                (
                    single,
                    quaternions,
                    translations,
                    unnormalized,
                    angles,
                ) = self.block(
                    single,
                    pair,
                    rigids.quaternions,
                    rigids.translations,
                    mask,
                    single_initial,
                    pair_mask=pair_mask,
                )
            else:
                (
                    single,
                    quaternions,
                    translations,
                    unnormalized,
                    angles,
                ) = checkpoint(
                    self.block.__call__,
                    single,
                    pair,
                    rigids.quaternions,
                    rigids.translations,
                    mask,
                    single_initial,
                    pair_mask=pair_mask,
                )
            rigids = RhoFoldRigidTransform(quaternions, translations, normalize_quats=False)
            scaled = rigids.scale_translation(self.translation_scale)
            last_frame = scaled.to_tensor_7()
            frames.append(last_frame)
            unnormalized_angles.append(unnormalized)
            torsion_angles.append(angles)
            singles.append(single)
            last_angles = angles
            if block_index != self.num_blocks - 1:
                rigids = rigids.stop_rotation_gradient()
        token_axis_scale = mask.unsqueeze(1).unsqueeze(-1).to(dtype=single.dtype)
        angle_scale = mask.unsqueeze(1).unsqueeze(-1).unsqueeze(-1).to(dtype=single.dtype)
        stacked_frames = torch.stack(frames, dim=1) * token_axis_scale
        stacked_unnormalized = torch.stack(unnormalized_angles, dim=1) * angle_scale
        stacked_angles = torch.stack(torsion_angles, dim=1) * angle_scale
        stacked_single = torch.stack(singles, dim=1) * token_axis_scale
        batch_size = len(single)
        sequence_tokens = msa_tokens[:, 0, :]
        assert last_frame is not None and last_angles is not None
        coordinates = self.converter.build_coordinates(
            sequence_tokens,
            last_frame,
            last_angles,
            mask=mask,
        )
        if nested:
            flattened = coordinates.flatten(1, 2)
        else:
            flattened = coordinates.reshape(batch_size, -1, 3)
        if self.refiner is not None:
            flattened = self.refiner(msa_tokens, flattened, mask=mask)
        c1_coordinates = coordinates[:, :, 1, :]
        return RhoFoldStructureOutput(
            backbone_frames=stacked_frames,
            unnormalized_torsion_angles=stacked_unnormalized,
            torsion_angles=stacked_angles,
            single_representation=stacked_single,
            coordinates=flattened,
            c1_coordinates=c1_coordinates,
            batch_size=[batch_size],
        )


class RhoFoldStructureBlock(nn.Module):
    r"""
    Recurrent structure-module block shared across every prediction iteration.

    Args:
        single_size: Width of the single representation.
        pair_size: Width of the pair representation.
        head_size: Per-head invariant-point-attention width.
        angle_resnet_hidden_size: Width of the torsion-angle ResNet.
        num_attention_heads: Number of invariant-point-attention heads.
        num_query_key_points: Number of query/key points per attention head.
        num_value_points: Number of value points per attention head.
        num_transition_blocks: Number of transition layers.
        num_angle_resnet_blocks: Number of torsion-angle ResNet blocks.
        num_angles: Number of torsion sine/cosine pairs predicted per residue.
        epsilon: Small numerical constant used for point normalization.
        masking_value: Large negative attention bias used for masked residue pairs.
    """

    def __init__(
        self,
        single_size: int,
        pair_size: int,
        head_size: int,
        angle_resnet_hidden_size: int,
        num_attention_heads: int,
        num_query_key_points: int,
        num_value_points: int,
        num_transition_blocks: int,
        num_angle_resnet_blocks: int,
        num_angles: int,
        epsilon: float,
        masking_value: float,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.invariant_point_attention = RhoFoldInvariantPointAttention(
            single_size=single_size,
            pair_size=pair_size,
            head_size=head_size,
            num_attention_heads=num_attention_heads,
            num_query_key_points=num_query_key_points,
            num_value_points=num_value_points,
            masking_value=masking_value,
            epsilon=epsilon,
            backend=backend,
        )
        self.ipa_norm = LayerNorm(single_size, backend=backend)
        self.transition = RhoFoldStructureTransition(single_size, num_transition_blocks)
        self.backbone_update = RhoFoldBackboneUpdate(single_size)
        self.torsion_angle_resnet = RhoFoldTorsionAngleHead(
            single_size,
            angle_resnet_hidden_size,
            num_angle_resnet_blocks,
            num_angles,
            epsilon,
        )

    def forward(
        self,
        single: Tensor,
        pair: Tensor,
        quaternions: Tensor,
        translations: Tensor,
        mask: Tensor,
        single_initial: Tensor,
        *,
        pair_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        r"""
        Apply attention, transition, frame update, and torsion prediction as tensor only outputs.

        Args:
            single: Single representation with shape ``(B, L, single_size)``.
            pair: Pair representation with shape ``(B, L, L, pair_size)``.
            quaternions: Current frame quaternions with shape ``(B, L, 4)``.
            translations: Current frame translations with shape ``(B, L, 3)``.
            mask: Residue validity mask with shape ``(B, L)``.
            single_initial: Single representation at the start of the structure module.
            pair_mask: Optional residue pair validity mask; derived from ``mask`` when omitted.

        Returns:
            Updated single representation, frame quaternions and translations, unnormalized
            torsion angles, and normalized torsion angles.
        """
        if pair_mask is None:
            pair_mask = pair_mask_from_token_mask(mask, backend=self.backend)
        rigids = RhoFoldRigidTransform(quaternions, translations, normalize_quats=False)
        single = single + self.invariant_point_attention(single, pair, rigids, mask, pair_mask=pair_mask)
        single = self.ipa_norm(single)
        single = self.transition(single)
        rigids = rigids.compose_update(self.backbone_update(single))
        unnormalized_angles, torsion_angles = self.torsion_angle_resnet(single, single_initial)
        return (
            single,
            rigids.quaternions,
            rigids.translations,
            unnormalized_angles,
            torsion_angles,
        )


class RhoFoldInvariantPointAttention(nn.Module):
    r"""
    Invariant point attention over scalar, pair, and rigid-frame point features.

    Args:
        single_size: Single representation width.
        pair_size: Pair representation width.
        head_size: Per-head scalar attention width.
        num_attention_heads: Number of attention heads.
        num_query_key_points: Number of query/key points per head.
        num_value_points: Number of value points per head.
        masking_value: Large negative bias for masked positions.
        epsilon: Small constant used for point norms.
    """

    def __init__(
        self,
        single_size: int,
        pair_size: int,
        head_size: int,
        num_attention_heads: int,
        num_query_key_points: int,
        num_value_points: int,
        masking_value: float,
        epsilon: float,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.single_size = single_size
        self.pair_size = pair_size
        self.head_size = head_size
        self.num_attention_heads = num_attention_heads
        self.num_query_key_points = num_query_key_points
        self.num_value_points = num_value_points
        self.masking_value = masking_value
        self.epsilon = epsilon
        self.query_projection = nn.Linear(single_size, head_size * num_attention_heads)
        self.key_value_projection = nn.Linear(single_size, 2 * head_size * num_attention_heads)
        self.query_point_projection = nn.Linear(
            single_size,
            num_attention_heads * num_query_key_points * 3,
        )
        self.key_value_point_projection = nn.Linear(
            single_size,
            num_attention_heads * (num_query_key_points + num_value_points) * 3,
        )
        self.pair_bias_projection = nn.Linear(pair_size, num_attention_heads)
        self.head_weights = nn.Parameter(torch.zeros(num_attention_heads))
        concat_out_dim = num_attention_heads * (pair_size + head_size + num_value_points * 4)
        self.output_projection = nn.Linear(concat_out_dim, single_size)
        self.softmax = nn.Softmax(dim=-1)
        self.softplus = nn.Softplus()

    def forward(
        self,
        single: Tensor,
        pair: Tensor,
        rigids: RhoFoldRigidTransform,
        mask: Tensor,
        *,
        pair_mask: Tensor | None = None,
    ) -> Tensor:
        r"""
        Compute an invariant point attention update.

        Args:
            single: Single representation with shape ``(B, L, single_size)`` or ragged nested
                elements ``(L_i, single_size)``.
            pair: Pair representation with shape ``(B, L, L, pair_size)`` or ragged nested
                elements ``(L_i, L_i, pair_size)``.
            rigids: Rigid transforms matching the residue axis.
            mask: Residue validity mask matching the residue axis.
            pair_mask: Optional residue pair validity mask; derived from ``mask`` when omitted.

        Returns:
            Attention update in the same dense or nested layout as ``single``.
        """
        if pair_mask is None:
            pair_mask = pair_mask_from_token_mask(mask, backend=self.backend)
        mask_dtype = single.dtype
        query = self.query_projection(single).unflatten(-1, (self.num_attention_heads, -1))
        key_value = self.key_value_projection(single).unflatten(-1, (self.num_attention_heads, -1))
        key, value = torch.split(key_value, self.head_size, dim=-1)
        query_points = self.query_point_projection(single)
        query_points = torch.stack(torch.split(query_points, query_points.shape[-1] // 3, dim=-1), dim=-1)
        query_points = rigids[..., None].apply(query_points)
        query_points = query_points.unflatten(-2, (self.num_attention_heads, self.num_query_key_points))
        key_value_points = self.key_value_point_projection(single)
        key_value_points = torch.stack(
            torch.split(key_value_points, key_value_points.shape[-1] // 3, dim=-1),
            dim=-1,
        )
        key_value_points = rigids[..., None].apply(key_value_points)
        key_value_points = key_value_points.unflatten(-2, (self.num_attention_heads, -1))
        key_points, value_points = torch.split(
            key_value_points,
            [self.num_query_key_points, self.num_value_points],
            dim=-2,
        )
        pair_bias = self.pair_bias_projection(pair)
        attention = torch.matmul(query.movedim(-2, -3), key.movedim(-3, -1))
        attention = attention * math.sqrt(1.0 / (3 * self.head_size))
        attention = attention + math.sqrt(1.0 / 3) * pair_bias.movedim(-1, -3)
        point_attention = query_points.unsqueeze(-4) - key_points.unsqueeze(-5)
        point_attention = point_attention**2
        point_attention = point_attention.sum(dim=-1)
        head_weights = self.softplus(self.head_weights).view(*((1,) * len(point_attention.shape[:-2]) + (-1, 1)))
        head_weights = head_weights * math.sqrt(1.0 / (3 * (self.num_query_key_points * 9.0 / 2)))
        point_attention = point_attention * head_weights
        point_attention = torch.sum(point_attention, dim=-1) * (-0.5)
        square_mask = pair_mask.to(dtype=mask_dtype)
        square_mask = self.masking_value * (square_mask - 1)
        point_attention = point_attention.movedim(-1, -3)
        attention = attention + point_attention
        attention = attention + square_mask.unsqueeze(-3)
        attention = self.softmax(attention)
        output = torch.matmul(attention, value.transpose(-2, -3).to(dtype=attention.dtype)).transpose(-2, -3)
        output = output.flatten(-2)
        value_points_expanded = value_points.permute(
            *range(value_points.ndim - 4),
            value_points.ndim - 3,
            value_points.ndim - 1,
            value_points.ndim - 4,
            value_points.ndim - 2,
        )
        output_points = torch.sum(
            (attention[..., None, :, :, None] * value_points_expanded[..., None, :, :]),
            dim=-2,
        )
        output_points = output_points.permute(
            *range(output_points.ndim - 4),
            output_points.ndim - 2,
            output_points.ndim - 4,
            output_points.ndim - 1,
            output_points.ndim - 3,
        )
        output_points = rigids[..., None, None].invert_apply(output_points)
        output_points_norm = torch.sqrt(torch.sum(output_points**2, dim=-1) + self.epsilon).flatten(-2)
        output_points = output_points.flatten(-3, -2)
        output_pair = torch.matmul(attention.transpose(-2, -3), pair.to(dtype=attention.dtype))
        output_pair = output_pair.flatten(-2)
        concatenated = torch.cat(
            (output, *torch.unbind(output_points, dim=-1), output_points_norm, output_pair),
            dim=-1,
        ).to(dtype=pair.dtype)
        return self.output_projection(concatenated)


class RhoFoldStructureTransition(nn.Module):
    r"""Residual single-representation transition used inside each structure-module block."""

    def __init__(self, hidden_size: int, num_blocks: int) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(RhoFoldStructureTransitionBlock(hidden_size) for _ in range(num_blocks))
        self.layer_norm = LayerNorm(hidden_size)

    def forward(self, single: Tensor) -> Tensor:
        r"""Apply transition blocks followed by layer normalization."""
        for block in self.blocks:
            single = block(single)
        return self.layer_norm(single)


class RhoFoldStructureTransitionBlock(nn.Module):
    r"""One three-projection residual transition block."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.input_projection = nn.Linear(hidden_size, hidden_size)
        self.hidden_projection = nn.Linear(hidden_size, hidden_size)
        self.output_projection = nn.Linear(hidden_size, hidden_size)

    def forward(self, single: Tensor) -> Tensor:
        initial = single
        single = F.relu(self.input_projection(single))
        single = F.relu(self.hidden_projection(single))
        single = self.output_projection(single)
        return single + initial


class RhoFoldBackboneUpdate(nn.Module):
    r"""Predict a six-component rigid-frame update from the single representation."""

    def __init__(self, single_size: int) -> None:
        super().__init__()
        self.projection = nn.Linear(single_size, 6)

    def forward(self, single: Tensor) -> Tensor:
        r"""Return quaternion and translation updates with final width six."""
        return self.projection(single)


class RhoFoldTorsionAngleHead(nn.Module):
    r"""Predict normalized and unnormalized torsion-angle unit vectors."""

    def __init__(self, input_size: int, hidden_size: int, num_blocks: int, num_angles: int, epsilon: float) -> None:
        super().__init__()
        self.epsilon = epsilon
        self.num_angles = num_angles
        self.initial_projection = nn.Linear(input_size, hidden_size)
        self.input_projection = nn.Linear(input_size, hidden_size)
        self.blocks = nn.ModuleList(RhoFoldTorsionAngleBlock(hidden_size) for _ in range(num_blocks))
        self.output_projection = nn.Linear(hidden_size, num_angles * 2)

    def forward(self, single: Tensor, single_initial: Tensor) -> tuple[Tensor, Tensor]:
        r"""
        Predict per-residue torsion angles as sine/cosine pairs.

        Args:
            single: Current single representation with shape ``(B, L, input_size)``.
            single_initial: Single representation at the start of the structure module.

        Returns:
            Unnormalized angle vectors and unit-normalized angle vectors with shape
            ``(B, L, num_angles, 2)``.
        """
        single_initial = self.initial_projection(F.relu(single_initial))
        single = self.input_projection(F.relu(single)) + single_initial
        for block in self.blocks:
            single = block(single)
        single = self.output_projection(F.relu(single)).unflatten(-1, (self.num_angles, 2))
        unnormalized = single
        norm = torch.sqrt(torch.clamp(torch.sum(single**2, dim=-1, keepdim=True), min=self.epsilon))
        return unnormalized, single / norm


class RhoFoldTorsionAngleBlock(nn.Module):
    r"""One residual block of the torsion-angle prediction head."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.input_projection = nn.Linear(hidden_size, hidden_size)
        self.output_projection = nn.Linear(hidden_size, hidden_size)

    def forward(self, angles: Tensor) -> Tensor:
        initial = angles
        angles = self.output_projection(F.relu(self.input_projection(F.relu(angles))))
        return angles + initial


class RhoFoldCoordinateNorm(nn.Module):
    r"""Rescale coordinate vectors by a learned magnitude phase."""

    def __init__(self, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.layer_norm = LayerNorm(1)

    def forward(self, coordinates: Tensor) -> Tensor:
        r"""Normalize coordinate vectors and rescale by a learned per-vector norm phase."""
        norm = coordinates.norm(dim=-1, keepdim=True)
        normalized = coordinates / norm.clamp(min=self.eps)
        return self.layer_norm(norm) * normalized


class RhoFoldEquivariantGraphBlock(nn.Module):
    r"""One E(3)-equivariant graph update over residue or atom axes."""

    def __init__(self, hidden_size: int, message_size: int, coordinate_norm_epsilon: float) -> None:
        super().__init__()
        edge_input_size = hidden_size * 2 + 1
        self.edge_input_projection = nn.Linear(edge_input_size, edge_input_size * 2)
        self.edge_output_projection = nn.Linear(edge_input_size * 2, message_size)
        self.coordinate_input_projection = nn.Linear(message_size, message_size * 4)
        self.coordinate_output_projection = nn.Linear(message_size * 4, 1)
        self.coordinate_norm = RhoFoldCoordinateNorm(eps=coordinate_norm_epsilon)
        self.node_input_projection = nn.Linear(hidden_size + message_size, hidden_size * 2)
        self.node_output_projection = nn.Linear(hidden_size * 2, hidden_size)

    def forward(
        self,
        features: Tensor,
        coordinates: Tensor,
        mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        r"""
        Update node features and coordinates from relative distances and messages.

        Args:
            features: Node features with shape ``(..., N, hidden_size)`` or ragged nested elements.
            coordinates: Node coordinates with shape ``(..., N, 3)`` or ragged nested elements.
            mask: Optional boolean node-validity mask with shape ``(..., N)``.

        Returns:
            Updated node features and coordinates with the same shapes.
        """
        pair_mask: Tensor | None = None
        if mask is not None:
            mask = mask.bool()
            mask_float = mask.to(dtype=features.dtype).unsqueeze(-1)
            features = features * mask_float
            coordinates = coordinates * mask_float
            pair_mask = mask.unsqueeze(-1) & mask.unsqueeze(-2)
        relative_coordinates = coordinates[..., :, None, :] - coordinates[..., None, :, :]
        relative_distances = (relative_coordinates**2).sum(dim=-1, keepdim=True)
        features_i = features.unsqueeze(-2)
        features_j = features.unsqueeze(-3)
        features_i, features_j = torch.broadcast_tensors(features_i, features_j)
        edge_input = torch.cat((features_i, features_j, relative_distances), dim=-1)
        messages = F.silu(self.edge_output_projection(F.silu(self.edge_input_projection(edge_input))))
        coordinate_weights = self.coordinate_output_projection(
            F.silu(self.coordinate_input_projection(messages))
        ).squeeze(-1)
        if pair_mask is not None:
            messages = messages * pair_mask.unsqueeze(-1).to(dtype=messages.dtype)
            coordinate_weights = coordinate_weights * pair_mask.to(dtype=coordinate_weights.dtype)
        relative_coordinates = self.coordinate_norm(relative_coordinates)
        scale_factor = 1 / 50.0
        coordinate_update = ((coordinate_weights * scale_factor).unsqueeze(-1) * relative_coordinates).sum(
            dim=-2
        ) + coordinates
        node_messages = messages.sum(dim=-2)
        node_output = (
            self.node_output_projection(
                F.silu(self.node_input_projection(torch.cat((features, node_messages), dim=-1)))
            )
            + features
        )
        if mask is not None:
            node_mask_float = mask.to(dtype=node_output.dtype).unsqueeze(-1)
            node_output = node_output * node_mask_float
            coordinate_update = coordinate_update * node_mask_float
        return node_output, coordinate_update


class RhoFoldEquivariantGraphStack(nn.Module):
    r"""Stack of E(3)-equivariant graph blocks applied along one residue or atom axis."""

    def __init__(self, num_blocks: int, hidden_size: int, message_size: int, coordinate_norm_epsilon: float) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            RhoFoldEquivariantGraphBlock(
                hidden_size=hidden_size,
                message_size=message_size,
                coordinate_norm_epsilon=coordinate_norm_epsilon,
            )
            for _ in range(num_blocks)
        )

    def forward(
        self,
        features: Tensor,
        coordinates: Tensor,
        mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        r"""Apply every E(3)-equivariant block sequentially."""
        for block in self.blocks:
            features, coordinates = block(features, coordinates, mask)
        return features, coordinates


class RhoFoldRnaCoordinateConverter(nn.Module):
    r"""
    Convert backbone frames and torsion angles into residue-indexed all-atom RNA coordinates.

    Deterministic reference geometry is registered as non-persistent buffers so it follows the
    module device and dtype without entering converted state dictionaries.

    Args:
        num_atom_slots: Number of per-residue coordinate slots; at least the 23 reference atoms.
        epsilon: Axis-normalization epsilon used when constructing reference torsion frames and
            normalizing torsion angle vectors.
    """

    residue_token_lookup: Tensor
    reference_coordinates: Tensor
    reference_rotations: Tensor
    reference_translations: Tensor

    def __init__(self, num_atom_slots: int, epsilon: float) -> None:
        super().__init__()
        self.num_atom_slots = num_atom_slots
        self.eps = epsilon
        reference = get_rna_reference_chemistry()
        self.residue_names = reference.residue_names
        self.atom_names = {residue: reference.residue(residue).atom_names for residue in self.residue_names}
        self.atom_groups = {residue: reference.residue(residue).atom_groups for residue in self.residue_names}
        self.torsion_atoms = {residue: reference.residue(residue).torsion_atoms for residue in self.residue_names}
        token_lookup = torch.full((len(TOKENS),), -1, dtype=torch.long)
        for residue_index, residue in enumerate(self.residue_names):
            token_lookup[TOKEN_INDEX[f"RNA_{residue}"]] = residue_index
        self.register_buffer("residue_token_lookup", token_lookup, persistent=False)
        max_atoms = max(len(names) for names in self.atom_names.values())
        if num_atom_slots < max_atoms:
            fail(
                "value_invalid",
                RequestRef("num_atom_slots", str(num_atom_slots)),
                minimum=max_atoms,
            )
        self.transform_keys = ("omega-main", "phi-main", "angl_0-main", "angl_1-main", "angl_2-angl_1", "angl_3-angl_2")
        self.transform_indices = {key: index for index, key in enumerate(self.transform_keys)}
        dtype = torch.get_default_dtype()
        reference_coordinates = torch.zeros((len(self.residue_names), max_atoms, 3), dtype=dtype)
        for residue_index, residue in enumerate(self.residue_names):
            coordinates = reference.residue(residue).reference_coordinates.to(dtype=dtype)
            reference_coordinates[residue_index, : len(coordinates)] = coordinates
        self.register_buffer("reference_coordinates", reference_coordinates, persistent=False)
        rotations, translations = self._build_reference_transforms(reference_coordinates)
        self.register_buffer("reference_rotations", rotations, persistent=False)
        self.register_buffer("reference_translations", translations, persistent=False)

    def _build_reference_transforms(
        self,
        reference_coordinates: Tensor,
    ) -> tuple[Tensor, Tensor]:
        r"""Build deterministic base-frame rotations and translations from reference coordinates."""
        dtype = reference_coordinates.dtype
        device = reference_coordinates.device
        rotations = torch.zeros(
            (len(self.residue_names), len(self.transform_keys), 3, 3),
            dtype=dtype,
            device=device,
        )
        translations = torch.zeros(
            (len(self.residue_names), len(self.transform_keys), 3),
            dtype=dtype,
            device=device,
        )
        for residue_index, residue in enumerate(self.residue_names):
            residue_coords = {
                atom_name: reference_coordinates[residue_index, atom_index]
                for atom_index, atom_name in enumerate(self.atom_names[residue])
            }
            transforms: dict[str, tuple[Tensor, Tensor]] = {
                "omega-main": (
                    torch.eye(3, dtype=dtype, device=device),
                    torch.zeros(3, dtype=dtype, device=device),
                ),
                "phi-main": (
                    torch.eye(3, dtype=dtype, device=device),
                    torch.zeros(3, dtype=dtype, device=device),
                ),
            }
            torsion_atoms = self.torsion_atoms[residue]
            for angle_index, selected_atoms in enumerate(torsion_atoms):
                x1 = residue_coords[selected_atoms[0]]
                x2 = residue_coords[selected_atoms[1]]
                x3 = residue_coords[selected_atoms[2]]
                rotation = self._reference_rotation(x3 - x2, x1 - x3)
                transforms[f"angl_{angle_index}-main"] = (rotation, x3)
                for atom_index, atom_name in enumerate(self.atom_names[residue]):
                    if self.atom_groups[residue][atom_index] == angle_index + 3:
                        residue_coords[atom_name] = x3 + torch.sum(
                            rotation * reference_coordinates[residue_index, atom_index].view(1, 3),
                            dim=1,
                        )
            for source_index in range(1, len(torsion_atoms) - 1):
                destination_index = source_index + 1
                source_name = f"angl_{source_index}"
                destination_name = f"angl_{destination_index}"
                source_rotation, source_translation = transforms[f"{source_name}-main"]
                destination_rotation, destination_translation = transforms[f"{destination_name}-main"]
                rotation = torch.matmul(source_rotation.transpose(1, 0), destination_rotation)
                translation = torch.matmul(
                    source_rotation.transpose(1, 0),
                    destination_translation - source_translation,
                )
                transforms[f"{destination_name}-{source_name}"] = (rotation, translation)
            for key, index in self.transform_indices.items():
                rotation, translation = transforms[key]
                rotations[residue_index, index] = rotation
                translations[residue_index, index] = translation
        return rotations, translations

    def _reference_rotation(self, first_axis: Tensor, second_axis: Tensor) -> Tensor:
        r"""Build a reference torsion frame with norm-plus-epsilon axis normalization."""
        basis = rotation_from_two_vectors(first_axis, second_axis, eps=0.0)
        first_unit, second_unit, _ = basis.unbind(dim=-1)
        first_norm = torch.linalg.norm(first_axis)
        scale = first_norm / (first_norm + self.eps)
        along_first = torch.dot(second_axis, first_unit)
        orthogonal = torch.linalg.norm(second_axis - along_first * first_unit)
        second_unnormalized = orthogonal * second_unit + (1 - scale * scale) * along_first * first_unit
        first_vector = scale * first_unit
        second_vector = second_unnormalized / (torch.linalg.norm(second_unnormalized) + self.eps)
        third_vector = torch.linalg.cross(first_vector, second_vector, dim=-1)
        return torch.stack((first_vector, second_vector, third_vector), dim=-1)

    def atom_names_for(self, residue: str) -> tuple[str, ...]:
        r"""Return the per-residue all-atom coordinate names in slot order."""
        return self.atom_names[residue]

    def _sequence_tensor(self, sequence: str | Sequence[str] | Tensor, frame: Tensor) -> Tensor:
        r"""Convert sequence letters or token tensor into the frame's dense or nested layout."""
        if isinstance(sequence, Tensor):
            return sequence
        if isinstance(sequence, str):
            if isinstance(frame, NestedTensor):
                nested_frame = cast(Any, frame)
                if len(frame) != 1 or nested_frame.element_sizes()[0, 0].item() != len(sequence):
                    fail("value_invalid", RequestRef("sequence", f"length {len(sequence)}"))
                tokens = self._string_tokens(sequence)
                return cast(
                    Tensor,
                    nested_frame.packed_with_lengths(tokens, torch.tensor([len(sequence)], dtype=torch.long)),
                )
            if frame.shape[0] != 1 or frame.shape[1] != len(sequence):
                fail("value_invalid", RequestRef("sequence", f"length {len(sequence)}"))
            return self._string_tokens(sequence).unsqueeze(0)
        if isinstance(sequence, Sequence):
            items = list(sequence)
            nested = isinstance(frame, NestedTensor)
            if nested:
                nested_frame = cast(Any, frame)
                if len(items) != len(frame):
                    fail("value_invalid", RequestRef("sequence", str(len(items))), expected=len(frame))
                expected_lengths = nested_frame.element_sizes()[:, 0].tolist()
            else:
                if len(items) != frame.shape[0]:
                    fail("value_invalid", RequestRef("sequence", str(len(items))), expected=frame.shape[0])
                expected_lengths = [int(frame.shape[1])] * len(items)
            for text, expected in zip(items, expected_lengths, strict=True):
                if not isinstance(text, str):
                    fail("value_invalid", RequestRef("sequence", type(text).__name__), expected="str")
                if len(text) != int(expected):
                    fail("value_invalid", RequestRef("sequence", f"length {len(text)}"), expected=int(expected))
            flat_tokens = self._string_tokens("".join(items))
            if nested:
                lengths = torch.tensor([len(text) for text in items], dtype=torch.long)
                return cast(Tensor, cast(Any, frame).packed_with_lengths(flat_tokens, lengths))
            return flat_tokens.reshape(len(items), frame.shape[1])
        fail("value_invalid", RequestRef("sequence", type(sequence).__name__))

    @staticmethod
    def _string_tokens(text: str) -> Tensor:
        r"""Map an RNA base string to canonical token ids without per-position validation."""
        table = np.full(256, -1, dtype=np.int64)
        for base in "AGUC":
            table[ord(base)] = TOKEN_INDEX[f"RNA_{base}"]
        raw = np.frombuffer(text.encode("ascii"), dtype=np.uint8)
        return torch.from_numpy(table[raw].copy())

    def build_coordinates(
        self,
        sequence: str | Sequence[str] | Tensor,
        frame: Tensor,
        angles: Tensor,
        *,
        mask: Tensor | None = None,
    ) -> Tensor:
        r"""
        Build all-atom residue coordinates from rigid frames and torsion angles.

        Args:
            sequence: RNA sequence in base letters as one string for a batch of one, a sequence
                of strings of length ``B``, or canonical ``RNA_*`` token ids matching the input
                layout. Nested frames accept nested token fields with elements ``(L_i,)``.
            frame: Quaternion-translation frames with shape ``(B, L, 7)`` or ragged nested elements
                ``(L_i, 7)``.
            angles: Torsion sine/cosine pairs with shape ``(B, L, 6, 2)`` or ragged nested
                elements ``(L_i, 6, 2)``.
            mask: Optional explicit residue validity mask matching the frame layout; false
                positions keep zero coordinates.

        Returns:
            Coordinates with shape ``(B, L, num_atom_slots, 3)`` in angstroms or ragged nested
            elements ``(L_i, num_atom_slots, 3)``.
        """
        nested = isinstance(frame, NestedTensor)
        if nested:
            nested_frame = cast(Any, frame)
            if not isinstance(angles, NestedTensor):
                fail("value_invalid", RequestRef("angles", type(angles).__name__), expected="NestedTensor")
            nested_angles = cast(Any, angles)
            if not nested_frame.batch_first or not nested_angles.batch_first:
                fail("value_invalid", RequestRef("frame", "batch_first=False"), expected="batch_first=True")
            if len(angles) != len(frame):
                fail("value_invalid", RequestRef("angles", str(len(angles))), expected=len(frame))
            if tuple(nested_angles.ragged_dims) != (0,) or tuple(nested_frame.ragged_dims) != (0,):
                fail("value_invalid", RequestRef("frame", str(tuple(nested_frame.ragged_dims))))
            if not torch.equal(nested_angles.element_sizes()[:, 0], nested_frame.element_sizes()[:, 0]):
                fail("value_invalid", RequestRef("angles", "element shapes differ from frame"))
            tokens = self._sequence_tensor(sequence, frame)
            if not isinstance(tokens, NestedTensor):
                fail("value_invalid", RequestRef("sequence", "nested layout expected"))
            nested_tokens = cast(Any, tokens)
            if not nested_tokens.batch_first or tuple(nested_tokens.ragged_dims) != (0,):
                fail("value_invalid", RequestRef("sequence", str(tuple(nested_tokens.ragged_dims))))
            if len(tokens) != len(frame) or not torch.equal(
                nested_tokens.element_sizes()[:, 0], nested_frame.element_sizes()[:, 0]
            ):
                fail("value_invalid", RequestRef("sequence", "element lengths differ from frame"))
            if mask is None:
                flat_mask = torch.ones(frame.values().shape[0], dtype=torch.bool, device=frame.device)
            else:
                if not isinstance(mask, NestedTensor) or not cast(Any, mask).batch_first:
                    fail("value_invalid", RequestRef("mask", type(mask).__name__), expected="nested mask")
                nested_mask = cast(Any, mask)
                if len(mask) != len(frame) or not torch.equal(
                    nested_mask.element_sizes()[:, 0], nested_frame.element_sizes()[:, 0]
                ):
                    fail("value_invalid", RequestRef("mask", "element lengths differ from frame"))
                flat_mask = mask.bool().values()
            flat_frames = frame.values()
            flat_angles = angles.values()
            flat_tokens = tokens.values()
            total_tokens = flat_frames.shape[0]
            if flat_frames.shape[-1] != 7 or flat_angles.shape[-2:] != (len(self.transform_keys), 2):
                fail("value_invalid", RequestRef("frame", str(tuple(frame.shape))))
            if flat_angles.shape[0] != total_tokens:
                fail("value_invalid", RequestRef("angles", str(tuple(angles.shape))))
            dtype = torch.promote_types(frame.dtype, angles.dtype)
            device = frame.device
            output_reference = frame
            batch_size = 0
            sequence_length = 0
        else:
            if not isinstance(frame, Tensor) or not isinstance(angles, Tensor):
                fail("value_invalid", RequestRef("frame", type(frame).__name__))
            if frame.ndim != 3 or frame.shape[-1] != 7:
                fail("value_invalid", RequestRef("frame", str(tuple(frame.shape))), expected="(B, L, 7)")
            if angles.ndim != 4 or angles.shape[-2:] != (len(self.transform_keys), 2):
                fail(
                    "value_invalid",
                    RequestRef("angles", str(tuple(angles.shape))),
                    expected="(B, L, 6, 2)",
                )
            if frame.shape[:2] != angles.shape[:2]:
                fail(
                    "value_invalid",
                    RequestRef("angles", str(tuple(angles.shape))),
                    expected=tuple(frame.shape[:2]),
                )
            batch_size, sequence_length = frame.shape[:2]
            tokens = self._sequence_tensor(sequence, frame)
            if isinstance(tokens, NestedTensor):
                fail("value_invalid", RequestRef("sequence", "nested"), expected="dense token ids")
            tokens = tokens.long()
            if tokens.ndim == 1 and batch_size == 1 and tokens.numel() == sequence_length:
                tokens = tokens.unsqueeze(0)
            if tokens.ndim != 2 or tuple(tokens.shape) != (batch_size, sequence_length):
                fail(
                    "value_invalid",
                    RequestRef("sequence", str(tuple(tokens.shape))),
                    expected=(batch_size, sequence_length),
                )
            if mask is not None:
                if isinstance(mask, NestedTensor) or tuple(mask.shape) != (batch_size, sequence_length):
                    fail(
                        "value_invalid",
                        RequestRef("mask", str(tuple(mask.shape))),
                        expected=(batch_size, sequence_length),
                    )
                flat_mask = mask.bool().reshape(batch_size * sequence_length)
            else:
                flat_mask = torch.ones(batch_size * sequence_length, dtype=torch.bool, device=frame.device)
            flat_frames = frame.reshape(batch_size * sequence_length, 7)
            flat_angles = angles.reshape(batch_size * sequence_length, len(self.transform_keys), 2)
            flat_tokens = tokens.reshape(batch_size * sequence_length)
            total_tokens = batch_size * sequence_length
            dtype = torch.promote_types(frame.dtype, angles.dtype)
            device = frame.device
            output_reference = frame
        token_ids = flat_tokens.long()
        in_range = (token_ids >= 0) & (token_ids < self.residue_token_lookup.numel())
        safe_ids = torch.where(in_range, token_ids, torch.zeros_like(token_ids))
        lookup = self.residue_token_lookup.to(device=token_ids.device)
        residue_ids = lookup.index_select(0, safe_ids)
        active = flat_mask.to(device=token_ids.device).bool()
        invalid = active & (~in_range | (residue_ids < 0))
        if bool(invalid.any()):
            fail("value_invalid", RequestRef("sequence", "unsupported RNA token"))
        coordinates = torch.zeros((total_tokens, self.num_atom_slots, 3), dtype=dtype, device=device)
        active_indices = torch.nonzero(active, as_tuple=False).squeeze(-1)
        if active_indices.numel():
            active_frames = flat_frames.to(dtype=dtype).index_select(0, active_indices)
            active_angles = flat_angles.to(dtype=dtype).index_select(0, active_indices)
            active_angles = active_angles / (torch.norm(active_angles, dim=2, keepdim=True) + self.eps)
            rigid = RhoFoldRigidTransform.from_tensor_7(active_frames, normalize_quats=True)
            frame_matrix = rigid.to_tensor_4x4()
            rotation = frame_matrix[:, :3, :3]
            translation = frame_matrix[:, :3, 3].unsqueeze(1)
            residue_frames = torch.cat([rotation, translation], dim=1)
            active_residues = residue_ids.index_select(0, active_indices)
            for residue_index, residue in enumerate(self.residue_names):
                local_mask = active_residues == residue_index
                if not bool(local_mask.any()):
                    continue
                local = torch.nonzero(local_mask, as_tuple=False).squeeze(-1)
                residue_coordinates = self._build_residue_coordinates(
                    residue,
                    residue_frames.index_select(0, local),
                    active_angles.index_select(0, local),
                )
                target_indices = active_indices.index_select(0, local)
                coordinates[target_indices, : len(self.atom_names[residue])] = residue_coordinates
        if nested:
            return cast(Tensor, cast(Any, output_reference).packed_with_static_tail(coordinates))
        return coordinates.reshape(batch_size, sequence_length, self.num_atom_slots, 3)

    def _build_residue_coordinates(
        self,
        residue: str,
        frames: Tensor,
        angles: Tensor,
    ) -> Tensor:
        device = frames.device
        dtype = frames.dtype
        num_residues = frames.shape[0]
        reference = self.reference_coordinates.to(device=device, dtype=dtype)
        rotations = self.reference_rotations.to(device=device, dtype=dtype)
        translations = self.reference_translations.to(device=device, dtype=dtype)
        residue_index = self.residue_names.index(residue)
        atom_names = self.atom_names[residue]
        atom_groups = self.atom_groups[residue]
        coords: dict[str, Tensor] = defaultdict(lambda: torch.zeros((num_residues, 3), dtype=dtype, device=device))
        transforms: dict[str, tuple[Tensor, Tensor]] = {
            "main": (frames[:, :3], frames[:, 3]),
        }
        rotation, translation = transforms["main"]
        for atom_index, (atom_name, group) in enumerate(zip(atom_names, atom_groups, strict=True)):
            if group != 0:
                continue
            atom_coord = reference[residue_index, atom_index]
            coords[atom_name] = translation + torch.sum(rotation * atom_coord.view(1, 1, 3), dim=2)
        groups = ["omega", "phi"] + [f"angl_{index}" for index in range(len(self.torsion_atoms[residue]))]
        for group_index, group_name in enumerate(groups):
            if group_name in ("omega", "phi", "angl_0", "angl_1"):
                previous_name = "main"
            else:
                previous_name = f"angl_{int(group_name[-1]) - 1}"
            previous_rotation, previous_translation = transforms[previous_name]
            transform_index = self.transform_indices[f"{group_name}-{previous_name}"]
            base_rotation = rotations[residue_index, transform_index].unsqueeze(dim=0)
            base_translation = translations[residue_index, transform_index].unsqueeze(dim=0)
            angle_rotation, angle_translation = self._rotation_translation_from_angle(angles[:, group_index])
            rotation, translation = self._compose_rotation_translation(
                previous_rotation,
                previous_translation,
                base_rotation,
                base_translation,
                angle_rotation,
                angle_translation,
            )
            transforms[group_name] = (rotation, translation)
            for atom_index, (atom_name, group) in enumerate(zip(atom_names, atom_groups, strict=True)):
                if group != group_index + 1:
                    continue
                atom_coord = reference[residue_index, atom_index]
                coords[atom_name] = translation + torch.sum(rotation * atom_coord.view(1, 1, 3), dim=2)
        return torch.stack([coords[atom_name] for atom_name in atom_names], dim=1)

    def _compose_rotation_translation(
        self,
        rotation_1: Tensor,
        translation_1: Tensor,
        rotation_2: Tensor,
        translation_2: Tensor,
        rotation_3: Tensor,
        translation_3: Tensor,
    ) -> tuple[Tensor, Tensor]:
        rotation, translation = self._compose_pair(
            rotation_1,
            translation_1,
            rotation_2,
            translation_2,
        )
        return self._compose_pair(rotation, translation, rotation_3, translation_3)

    @staticmethod
    def _compose_pair(
        rotation_1: Tensor,
        translation_1: Tensor,
        rotation_2: Tensor,
        translation_2: Tensor,
    ) -> tuple[Tensor, Tensor]:
        rotation_1, rotation_2 = torch.broadcast_tensors(rotation_1, rotation_2)
        translation_1, translation_2 = torch.broadcast_tensors(translation_1, translation_2)
        rotation = torch.matmul(rotation_1, rotation_2)
        translation = translation_1 + rotate_vectors(
            translation_2.unsqueeze(-2),
            rotation_1.transpose(-1, -2),
        ).squeeze(-2)
        return rotation, translation

    @staticmethod
    def _rotation_translation_from_angle(angles: Tensor) -> tuple[Tensor, Tensor]:
        device = angles.device
        dtype = angles.dtype
        num_residues = angles.shape[0]
        ones = torch.ones((num_residues,), dtype=dtype, device=device)
        zeros = torch.zeros((num_residues,), dtype=dtype, device=device)
        cosine = angles[:, 0]
        sine = angles[:, 1]
        rotation = torch.stack(
            [
                torch.stack([ones, zeros, zeros], dim=1),
                torch.stack([zeros, cosine, -sine], dim=1),
                torch.stack([zeros, sine, cosine], dim=1),
            ],
            dim=1,
        )
        translation = torch.zeros((num_residues, 3), dtype=dtype, device=device)
        return rotation, translation


class RhoFoldRefiner(nn.Module):
    r"""
    Post-structure E(3)-equivariant refinement network over alternating atom and residue axes.

    Args:
        hidden_size: Hidden feature width.
        use_position_embeddings: Whether learned nucleotide position embeddings are added.
        num_blocks: Number of E(3)-equivariant blocks per refinement stage.
        num_stages: Number of alternating refinement stages.
        max_positions: Maximum supported RNA length for learned position embeddings.
        num_atom_slots: Number of per-residue all-atom coordinate slots.
        message_size: Hidden width of equivariant edge messages.
        coordinate_norm_epsilon: Stabilization epsilon of coordinate normalization.
    """

    def __init__(
        self,
        hidden_size: int,
        use_position_embeddings: bool,
        num_blocks: int,
        num_stages: int,
        max_positions: int,
        num_atom_slots: int,
        message_size: int,
        coordinate_norm_epsilon: float,
    ) -> None:
        super().__init__()
        self.use_position_embeddings = use_position_embeddings
        self.num_stages = num_stages
        self.num_atom_slots = num_atom_slots
        self.gradient_checkpointing = False
        self.token_embedding = nn.Embedding(len(TOKENS), hidden_size)
        self.position_embedding = (
            RhoFoldLearnedPositionalEmbedding(max_positions, hidden_size, TOKEN_INDEX["<pad>"])
            if use_position_embeddings
            else None
        )
        self.stages = nn.ModuleList(
            RhoFoldEquivariantGraphStack(
                num_blocks=num_blocks,
                hidden_size=hidden_size,
                message_size=message_size,
                coordinate_norm_epsilon=coordinate_norm_epsilon,
            )
            for _ in range(num_stages)
        )

    _gradient_checkpointing_func: Callable[..., tuple[Tensor, Tensor]]

    def forward(self, tokens: Tensor, coordinates: Tensor, *, mask: Tensor | None = None) -> Tensor:
        r"""
        Refine residue and atom coordinates alternately.

        Args:
            tokens: Canonical MSA tokens with shape ``(B, K, L)`` or ragged nested elements
                ``(K_i, L_i)``.
            coordinates: Flattened residue-atom coordinates with shape
                ``(B, L * num_atom_slots, 3)`` or ragged nested elements
                ``(L_i * num_atom_slots, 3)``.
            mask: Optional residue validity mask matching the token sequence axis.

        Returns:
            Refined flattened coordinates in the input's dense or nested layout.
        """
        num_atoms = self.num_atom_slots
        nested = isinstance(tokens, NestedTensor)
        if nested:
            nested_tokens = cast(Any, tokens)
            if not isinstance(coordinates, NestedTensor):
                fail("value_invalid", RequestRef("coordinates", type(coordinates).__name__), expected="NestedTensor")
            nested_coordinates = cast(Any, coordinates)
            token_row = nested_tokens[:, 0, :]
            token_mask = torch.ones_like(token_row, dtype=torch.bool) if mask is None else mask.bool()
            token_ids = cast(
                Tensor,
                cast(Any, token_row).packed_with_static_tail(
                    cast(Any, token_row).values().unsqueeze(-1).expand(-1, num_atoms)
                ),
            )
            token_count = cast(Any, token_row).values().shape[0]
            coordinate_values = nested_coordinates.values().reshape(token_count, num_atoms, 3)
            coordinates = cast(Tensor, cast(Any, token_row).packed_with_static_tail(coordinate_values))
            batch_size = len(tokens)
            length = 0
        else:
            if isinstance(coordinates, NestedTensor):
                fail("value_invalid", RequestRef("coordinates", type(coordinates).__name__), expected="dense Tensor")
            token_row = tokens[:, 0, :]
            token_mask = torch.ones_like(token_row, dtype=torch.bool) if mask is None else mask.bool()
            token_ids = token_row.unsqueeze(-1).expand(-1, -1, num_atoms)
            batch_size, length = token_ids.shape[:2]
            coordinates = coordinates.reshape(batch_size, length, num_atoms, 3)
        token_mask_f = token_mask.unsqueeze(-1).unsqueeze(-1).to(dtype=coordinates.dtype)
        coordinates = coordinates * token_mask_f
        if self.position_embedding is not None:
            token_ids = torch.where(token_mask.unsqueeze(-1), token_ids, torch.zeros_like(token_ids))
        features = self.token_embedding(token_ids)
        if self.position_embedding is not None:
            features = features + self.position_embedding(token_ids)
        features = features * token_mask.unsqueeze(-1).unsqueeze(-1).to(dtype=features.dtype)
        checkpoint = (
            self._gradient_checkpointing_func
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled()
            else None
        )
        for stage_index, stage in enumerate(self.stages):
            if stage_index % 2 == 0:
                if nested:
                    nested_mask_tensor = cast(Any, token_mask)
                    atom_mask = cast(
                        Tensor,
                        nested_mask_tensor.packed_with_static_tail(
                            nested_mask_tensor.values().unsqueeze(-1).expand(-1, num_atoms)
                        ),
                    )
                else:
                    atom_mask = token_mask.unsqueeze(-1).expand(-1, -1, num_atoms)
                if checkpoint is None:
                    features, coordinates = stage(features, coordinates, atom_mask)
                else:
                    features, coordinates = checkpoint(stage.__call__, features, coordinates, atom_mask)
            else:
                stage_features = features.transpose(-3, -2)
                stage_coordinates = coordinates.transpose(-3, -2)
                if nested:
                    atom_values = token_mask.values().unsqueeze(-1).expand(-1, num_atoms)
                    stage_mask = stage_features[..., 0].packed_like(atom_values)
                else:
                    stage_mask = token_mask.unsqueeze(1).expand(-1, num_atoms, -1)
                if checkpoint is None:
                    stage_features, stage_coordinates = stage(stage_features, stage_coordinates, stage_mask)
                else:
                    stage_features, stage_coordinates = checkpoint(
                        stage.__call__, stage_features, stage_coordinates, stage_mask
                    )
                features = stage_features.transpose(-3, -2)
                coordinates = stage_coordinates.transpose(-3, -2)
        if nested:
            return coordinates.flatten(1, 2)
        return coordinates.reshape(batch_size, length * num_atoms, 3)


class RhoFoldRigidTransform:
    r"""
    Rigid frames stored as quaternions and translations.

    Frame tensors preserve their active floating dtype and broadcast over trailing point axes.
    """

    _quaternions: Tensor
    _translations: Tensor

    def __init__(
        self,
        quaternions: Tensor | None,
        translations: Tensor | None,
        *,
        normalize_quats: bool = True,
    ) -> None:
        if quaternions is None and translations is None:
            fail("value_invalid", RequestRef("quaternions", "None"))
        if quaternions is not None and quaternions.shape[-1] != 4:
            fail("value_invalid", RequestRef("quaternions", str(tuple(quaternions.shape))))
        if translations is not None and translations.shape[-1] != 3:
            fail("value_invalid", RequestRef("translations", str(tuple(translations.shape))))
        if quaternions is None:
            assert translations is not None
            quaternions = torch.zeros(
                (*translations.shape[:-1], 4),
                dtype=translations.dtype,
                device=translations.device,
                requires_grad=translations.requires_grad,
            )
            with torch.no_grad():
                quaternions[..., 0] = 1
            normalize_quats = False
        if translations is None:
            translations = torch.zeros(
                (*quaternions.shape[:-1], 3),
                dtype=quaternions.dtype,
                device=quaternions.device,
                requires_grad=quaternions.requires_grad,
            )
        if quaternions.dtype != translations.dtype:
            dtype = torch.promote_types(quaternions.dtype, translations.dtype)
            quaternions = quaternions.to(dtype=dtype)
            translations = translations.to(dtype=dtype)
        if normalize_quats:
            quaternions = quaternions / torch.linalg.norm(quaternions, dim=-1, keepdim=True)
        if quaternions.shape[:-1] != translations.shape[:-1] or quaternions.device != translations.device:
            fail("value_invalid", RequestRef("translations", str(tuple(translations.shape))))
        self._quaternions = quaternions
        self._translations = translations

    @staticmethod
    def identity(
        shape: Sequence[int],
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        requires_grad: bool = True,
    ) -> RhoFoldRigidTransform:
        r"""Construct identity rigid frames with the given batch shape."""
        quaternions = torch.zeros((*shape, 4), dtype=dtype, device=device, requires_grad=requires_grad)
        with torch.no_grad():
            quaternions[..., 0] = 1
        translations = torch.zeros((*shape, 3), dtype=dtype, device=device, requires_grad=requires_grad)
        return RhoFoldRigidTransform(quaternions, translations, normalize_quats=False)

    @staticmethod
    def identity_like(
        reference: Tensor,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        requires_grad: bool = True,
    ) -> RhoFoldRigidTransform:
        r"""Construct identity rigid frames matching a dense or ragged residue layout."""
        frame_dtype = reference.dtype if dtype is None else dtype
        frame_device = reference.device if device is None else device
        if isinstance(reference, NestedTensor):
            values = reference.values()
            leading = values.shape[:-1]
            quaternion_values = torch.zeros(
                (*leading, 4), dtype=frame_dtype, device=frame_device, requires_grad=requires_grad
            )
            with torch.no_grad():
                quaternion_values[..., 0] = 1
            translation_values = torch.zeros(
                (*leading, 3), dtype=frame_dtype, device=frame_device, requires_grad=requires_grad
            )
            quaternions = reference.packed_with_static_tail(quaternion_values)
            translations = reference.packed_with_static_tail(translation_values)
            return RhoFoldRigidTransform(quaternions, translations, normalize_quats=False)
        shape = reference.shape[:-1]
        return RhoFoldRigidTransform.identity(
            shape, dtype=frame_dtype, device=frame_device, requires_grad=requires_grad
        )

    @staticmethod
    def from_tensor_7(tensor: Tensor, normalize_quats: bool = False) -> RhoFoldRigidTransform:
        r"""Construct rigid frames from quaternion-translation rows with final width seven."""
        if tensor.shape[-1] != 7:
            fail("value_invalid", RequestRef("tensor", str(tuple(tensor.shape))))
        return RhoFoldRigidTransform(tensor[..., :4], tensor[..., 4:], normalize_quats=normalize_quats)

    @property
    def shape(self) -> torch.Size:
        r"""Shared batch shape of the rotations and translations."""
        return self._translations.shape[:-1]

    @property
    def quaternions(self) -> Tensor:
        r"""Stored scalar-first rotation quaternions."""
        return self._quaternions

    @property
    def translations(self) -> Tensor:
        r"""Stored frame translations."""
        return self._translations

    def __getitem__(self, index: Any) -> RhoFoldRigidTransform:
        if type(index) is not tuple:
            index = (index,)
        return RhoFoldRigidTransform(
            self._quaternions[index + (slice(None),)],
            self._translations[index + (slice(None),)],
            normalize_quats=False,
        )

    def _expand_for_points(
        self,
        points: Tensor,
        *,
        inverse: bool,
    ) -> Tensor:
        if isinstance(points, NestedTensor):
            if not isinstance(self._quaternions, NestedTensor) or not isinstance(self._translations, NestedTensor):
                fail("value_invalid", RequestRef("points", "nested"), reason="nested points require nested frames")
            leading = points[..., 0].unsqueeze(-1)
            quaternions, _ = torch.broadcast_tensors(self._quaternions, leading)
            translations, _ = torch.broadcast_tensors(self._translations, leading)
            rotations = unit_quaternion_to_rotation(quaternions)
            nested_points_expanded = cast(Any, points).unsqueeze(-2)
            if inverse:
                output = apply_inverse_rigid_transform(nested_points_expanded, rotations, translations)
            else:
                output = apply_rigid_transform(nested_points_expanded, rotations, translations)
            return cast(Tensor, output).squeeze(-2)
        rotations = unit_quaternion_to_rotation(self._quaternions)
        prefix = torch.broadcast_shapes(
            points.shape[:-1],
            rotations.shape[:-2],
            self._translations.shape[:-1],
        )
        points_expanded = points.expand(*prefix, 3).unsqueeze(-2)
        rotations_expanded = rotations.expand(*prefix, 3, 3)
        translations_expanded = self._translations.expand(*prefix, 3)
        if inverse:
            output = apply_inverse_rigid_transform(points_expanded, rotations_expanded, translations_expanded)
        else:
            output = apply_rigid_transform(points_expanded, rotations_expanded, translations_expanded)
        return output.squeeze(-2)

    def apply(self, points: Tensor) -> Tensor:
        r"""Apply the rigid transform to points broadcast over leading feature axes."""
        return self._expand_for_points(points, inverse=False)

    def invert_apply(self, points: Tensor) -> Tensor:
        r"""Apply the inverse rigid transform to points broadcast over leading feature axes."""
        return self._expand_for_points(points, inverse=True)

    def compose_update(self, update: Tensor) -> RhoFoldRigidTransform:
        r"""Compose a quaternion update vector and translation update into new frames."""
        quaternion_update, translation_update = update[..., :3], update[..., 3:]
        w, x, y, z = self._quaternions.unbind(-1)
        vx, vy, vz = quaternion_update.unbind(-1)
        quaternion_delta = torch.stack(
            [
                -(x * vx + y * vy + z * vz),
                w * vx + y * vz - z * vy,
                w * vy - x * vz + z * vx,
                w * vz + x * vy - y * vx,
            ],
            dim=-1,
        )
        quaternions = self._quaternions + quaternion_delta
        rotations = unit_quaternion_to_rotation(self._quaternions)
        if isinstance(quaternions, NestedTensor):
            rotated_update = rotate_vectors(
                translation_update.unsqueeze(-2),
                rotations.transpose(-1, -2),
            ).squeeze(-2)
        else:
            prefix = torch.broadcast_shapes(rotations.shape[:-2], translation_update.shape[:-1])
            rotated_update = rotate_vectors(
                translation_update.expand(*prefix, 3).unsqueeze(-2),
                rotations.expand(*prefix, 3, 3).transpose(-1, -2),
            ).squeeze(-2)
        translations = self._translations + rotated_update
        return RhoFoldRigidTransform(quaternions, translations, normalize_quats=True)

    def scale_translation(self, scale: float) -> RhoFoldRigidTransform:
        r"""Return new frames with translations multiplied by ``scale``."""
        return RhoFoldRigidTransform(self._quaternions, self._translations * scale, normalize_quats=False)

    def stop_rotation_gradient(self) -> RhoFoldRigidTransform:
        r"""Detach rotation gradients while preserving translation gradients."""
        return RhoFoldRigidTransform(self._quaternions.detach(), self._translations, normalize_quats=False)

    def to_tensor_4x4(self) -> Tensor:
        r"""Convert frames to homogeneous 4x4 transformation tensors."""
        if isinstance(self._quaternions, NestedTensor):
            rotations = unit_quaternion_to_rotation(self._quaternions).values()
            translations = self._translations.values()
            values = rotations.new_zeros((*rotations.shape[:-2], 4, 4))
            values[..., :3, :3] = rotations
            values[..., :3, 3] = translations
            values[..., 3, 3] = 1
            return self._quaternions.packed_with_static_tail(values)
        tensor = self._translations.new_zeros((*self.shape, 4, 4))
        tensor[..., :3, :3] = unit_quaternion_to_rotation(self._quaternions)
        tensor[..., :3, 3] = self._translations
        tensor[..., 3, 3] = 1
        return tensor

    def to_tensor_7(self) -> Tensor:
        r"""Convert frames to quaternion-translation rows with final width seven."""
        return torch.cat((self._quaternions, self._translations), dim=-1)


class RhoFoldFeedForwardHead(FeedForward):
    r"""Two-projection ReLU feed-forward prediction head backed by the shared module."""

    def __init__(self, input_size: int, hidden_size: int, output_size: int, dropout: float) -> None:
        super().__init__(input_size, hidden_size, output_size, dropout=dropout, activation="relu")


class RhoFoldPlddtHead(nn.Module):
    r"""Predict per-residue pLDDT as the expectation over binned probabilities."""

    def __init__(self, input_size: int, num_plddt_bins: int) -> None:
        super().__init__()
        self.norm = LayerNorm(input_size)
        self.input_projection = nn.Linear(input_size, input_size)
        self.hidden_projection = nn.Linear(input_size, input_size)
        self.output_projection = nn.Linear(input_size, num_plddt_bins)

    def forward(self, single: Tensor, *, mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        r"""
        Predict local and global pLDDT expectations.

        Args:
            single: Single representation with shape ``(B, L, input_size)`` or ragged nested
                elements ``(L_i, input_size)``.
            mask: Optional residue validity mask matching the residue axis.

        Returns:
            Per-residue pLDDT in the input's dense or nested layout and mean pLDDT with dense
            shape ``(B,)`` on the ``0--1`` scale.
        """
        hidden = F.relu(self.input_projection(self.norm(single)))
        hidden = F.relu(self.hidden_projection(hidden))
        logits = self.output_projection(hidden)
        if isinstance(logits, NestedTensor):
            local = cast(
                Tensor,
                cast(Any, logits).packed_with_static_tail(categorical_mean(logits.values(), start=0.0, end=1.0)),
            )
        else:
            local = categorical_mean(logits, start=0.0, end=1.0)
        if mask is None:
            if isinstance(local, NestedTensor):
                lengths = local.element_sizes()[:, 0].to(device=local.device, dtype=local.dtype).clamp(min=1)
                return local, local.sum(dim=-1) / lengths
            return local, torch.mean(local, dim=-1)
        mask = mask.bool()
        local = torch.where(mask, local, torch.zeros_like(local))
        count = mask.sum(dim=-1).clamp(min=1).to(dtype=local.dtype)
        return local, local.sum(dim=-1) / count


class RhoFoldSecondaryStructureHead(nn.Module):
    r"""Predict a symmetric secondary-structure probability map."""

    def __init__(self, input_size: int, num_classes: int, expansion: int, dropout: float) -> None:
        super().__init__()
        self.norm = LayerNorm(input_size)
        self.projection = nn.Linear(input_size, input_size)
        self.prediction = RhoFoldFeedForwardHead(
            input_size=input_size,
            hidden_size=input_size * expansion,
            output_size=num_classes,
            dropout=dropout,
        )

    def forward(self, pair: Tensor) -> Tensor:
        r"""
        Predict a symmetrized secondary-structure logit map.

        Args:
            pair: Pair representation with shape ``(B, L, L, input_size)`` or ragged nested
                elements ``(L_i, L_i, input_size)``.

        Returns:
            Logits with shape ``(B, num_classes, L, L)`` or nested elements
            ``(num_classes, L_i, L_i)``.
        """
        hidden = self.projection(self.norm(pair))
        hidden = 0.5 * (hidden + hidden.transpose(-3, -2))
        return self.prediction(hidden).permute(0, 3, 1, 2)


class RhoFoldDistanceHead(nn.Module):
    r"""Predict three pairwise distance-map logits over phosphorus, C4, and nitrogen channels."""

    def __init__(self, input_size: int, num_distogram_bins: int, expansion: int, dropout: float) -> None:
        super().__init__()
        self.norm = LayerNorm(input_size)
        self.projection = nn.Linear(input_size, input_size)
        self.branches = nn.ModuleList(
            RhoFoldFeedForwardHead(
                input_size=input_size,
                hidden_size=input_size * expansion,
                output_size=num_distogram_bins,
                dropout=dropout,
            )
            for _ in range(3)
        )

    def forward(self, pair: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        r"""
        Predict distance logits for the phosphorus, C4, and nitrogen channels.

        Args:
            pair: Pair representation with shape ``(B, L, L, input_size)`` or ragged nested
                elements ``(L_i, L_i, input_size)``.

        Returns:
            Three logit tensors with shape ``(B, num_distogram_bins, L, L)`` or nested elements
            ``(num_distogram_bins, L_i, L_i)``.
        """
        hidden = self.projection(self.norm(pair))
        phosphorus = self.branches[0](hidden).permute(0, 3, 1, 2)
        c4 = self.branches[1](hidden).permute(0, 3, 1, 2)
        nitrogen = self.branches[2](hidden).permute(0, 3, 1, 2)
        return phosphorus, c4, nitrogen


def _expand_token_to_msa(values: Tensor, reference: Tensor) -> Tensor:
    r"""Broadcast query-token values across every MSA row of a dense or ragged reference."""
    if not isinstance(reference, NestedTensor):
        if isinstance(values, NestedTensor):
            fail("value_invalid", RequestRef("reference", "dense"))
        return values.unsqueeze(1).expand(-1, reference.shape[1], *([-1] * (values.dim() - 1)))
    if not isinstance(values, NestedTensor):
        fail("value_invalid", RequestRef("values", type(values).__name__), expected="NestedTensor")
    sizes = reference.element_sizes()
    if sizes.shape[1] < 2 or values.element_sizes().shape[1] < 1:
        fail("value_invalid", RequestRef("reference", "ragged dimensions"))
    lengths = sizes[:, 1]
    device = reference.device
    reference_offsets = reference.packed_offsets(device=device, dtype=torch.long)
    value_offsets = values.packed_offsets(device=device, dtype=torch.long)
    total = reference.values().shape[0]
    batch_indices = reference.packed_batch_indices(device=device, dtype=torch.long)
    local = torch.arange(total, device=device, dtype=torch.long) - reference_offsets[batch_indices]
    local_tokens = local % lengths.to(device=device, dtype=torch.long)[batch_indices]
    indices = value_offsets[batch_indices] + local_tokens
    expanded = values.values().index_select(0, indices)
    return reference.packed_with_static_tail(expanded)


@tensorclass
class RhoFoldInput:
    r"""
    Typed tensor input for [`RhoFoldModel`][ofoldx.models.rhofold.RhoFoldModel].

    Dense batches use tensor fields with leading batch axes and explicit validity masks; callers
    own padding and mask correctness. Ragged batches use batch-first ``NestedTensor`` fields with
    matching explicit masks. All fields must share one device; mask tensors are normalized to
    boolean truthiness (nonzero entries valid).

    Attributes:
        msa_tokens: Canonical token classes of ``ofoldx.data.tokenization.TOKENS`` for the query and
            MSA rows, with shape ``(B, K, L)`` or nested elements ``(K_i, L_i)``.
        rna_fm_tokens: Optional canonical query token classes matching ``msa_tokens[:, 0, :]``,
            with shape ``(B, L)`` or nested elements ``(L_i,)``. Normalization derives this field
            from the MSA query row when omitted and rejects a mismatch when supplied.
        msa_mask: Boolean MSA validity mask with shape ``(B, K, L)`` or nested elements
            ``(K_i, L_i)``.
        token_mask: Boolean query-token validity mask with shape ``(B, L)`` or nested elements
            ``(L_i,)``.
    """

    msa_tokens: Tensor = field(metadata={"ragged_dims": (0, 1)})
    msa_mask: Tensor = field(metadata={"ragged_dims": (0, 1)})
    token_mask: Tensor = field(metadata={"ragged_dims": (0,)})
    rna_fm_tokens: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})


class RhoFoldStructureOutput(TensorCollection):
    r"""
    Predictions from one structure-module pass.

    Attributes:
        backbone_frames: Per-block backbone frames as quaternion-translation rows with shape
            ``(B, num_blocks, L, 7)``; nested inputs return batch-first per-target
            ``(num_blocks, L_i, 7)`` elements.
        unnormalized_torsion_angles: Unnormalized torsion sine/cosine vectors with shape
            ``(B, num_blocks, L, num_angles, 2)``; nested inputs return batch-first per-target
            ``(num_blocks, L_i, num_angles, 2)`` elements.
        torsion_angles: Unit-normalized torsion sine/cosine vectors with shape
            ``(B, num_blocks, L, num_angles, 2)``.
        single_representation: Per-block single representations with shape
            ``(B, num_blocks, L, single_size)``.
        coordinates: All-atom residue coordinates with shape
            ``(B, L * num_atom_slots, 3)`` in angstroms; nested inputs return batch-first
            per-target ``(L_i * num_atom_slots, 3)`` elements.
        c1_coordinates: Per-residue C1' coordinates with shape ``(B, L, 3)`` in angstroms.
    """

    backbone_frames: Tensor
    unnormalized_torsion_angles: Tensor
    torsion_angles: Tensor
    single_representation: Tensor
    coordinates: Tensor
    c1_coordinates: Tensor


class RhoFoldOutput(TensorCollection):
    r"""
    Predictions from one RhoFold+ forward pass.

    Attributes:
        backbone_frames: Per-block backbone frames as quaternion-translation rows with shape
            ``(B, num_blocks, L, 7)``; nested inputs return batch-first per-target
            ``(num_blocks, L_i, 7)`` elements.
        unnormalized_torsion_angles: Unnormalized torsion sine/cosine vectors with shape
            ``(B, num_blocks, L, num_angles, 2)``.
        torsion_angles: Unit-normalized torsion sine/cosine vectors with shape
            ``(B, num_blocks, L, num_angles, 2)``.
        single_representation: Per-block single representations with shape
            ``(B, num_blocks, L, single_size)``.
        residue_plddt: Per-residue pLDDT with shape ``(B, L)`` on the ``0--1`` scale.
        mean_plddt: Mean residue pLDDT with shape ``(B,)`` on the ``0--1`` scale.
        secondary_structure_logits: Secondary-structure logits with shape ``(B, num_classes, L, L)``.
        phosphorus_distance_logits: Phosphorus pairwise distance logits with shape
            ``(B, num_distogram_bins, L, L)``.
        c4_distance_logits: C4 pairwise distance logits with shape ``(B, num_distogram_bins, L, L)``.
        nitrogen_distance_logits: Base-nitrogen pairwise distance logits with shape
            ``(B, num_distogram_bins, L, L)``.
        coordinates: All-atom residue coordinates with shape
            ``(B, L * num_atom_slots, 3)`` in angstroms.
        c1_coordinates: Per-residue C1' coordinates with shape ``(B, L, 3)`` in angstroms.

    Notes:
        For ragged ``NestedTensor`` inputs, all sequence-axis fields return batch-first
        ``NestedTensor`` values with per-target elements; ``mean_plddt`` remains a dense ``(B,)``
        tensor.
    """

    backbone_frames: Tensor
    unnormalized_torsion_angles: Tensor
    torsion_angles: Tensor
    single_representation: Tensor
    residue_plddt: Tensor
    mean_plddt: Tensor
    secondary_structure_logits: Tensor
    phosphorus_distance_logits: Tensor
    c4_distance_logits: Tensor
    nitrogen_distance_logits: Tensor
    coordinates: Tensor
    c1_coordinates: Tensor
