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

r"""PyTorch OInvFold model."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import field
from typing import NamedTuple, cast

import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from tensordict import tensorclass
from torch import Tensor, nn

from ...data.structure import Structure
from ...data.tokenization import STANDARD_AMINO_ACID_TOKEN_IDS, TOKEN_INDEX, TOKENS
from ...errors import RequestRef, fail
from ...functions import grouped_softmax, indexed_sum
from ...functions.geometry import apply_rigid_transform, rotate_vectors
from ...modules.feedforward import FeedForward
from ...modules.normalization import LayerNorm
from ..base import Model
from ..tensors import TensorCollection
from .config import OInvFoldLigandConfig, OInvFoldPolymerConfig

#: Fixed number of learned global nodes appended to each OInvFold graph.
NUM_OINVFOLD_GLOBAL_NODES = 3


class OInvFoldPolymerModel(Model):
    r"""
    Predict polymer identities from structure graphs with OInvFold.

    ``forward`` accepts [`OInvFoldPolymerInput`][] and returns [`OInvFoldOutput`][].
    [`OInvFoldPolymerPipeline`][ofoldx.models.oinvfold.OInvFoldPolymerPipeline] prepares inputs and
    decodes predictions into public results.

    Args:
        config: Model architecture and inference configuration.

    Examples:
        >>> import torch
        >>> from ofoldx.models.oinvfold import OInvFoldPolymerConfig, OInvFoldPolymerModel
        >>> with torch.device("meta"):
        ...     model = OInvFoldPolymerModel(OInvFoldPolymerConfig())
        >>> model.training
        True
    """

    config_class = OInvFoldPolymerConfig
    config: OInvFoldPolymerConfig
    trained_classes: Tensor

    def __init__(self, config: OInvFoldPolymerConfig | None = None) -> None:
        config = self.config_class() if config is None else config
        super().__init__(config)
        self.node_embedding = FeedForward(
            config.node_feature_size,
            config.hidden_size,
            config.hidden_size,
            num_hidden_layers=1,
            norm=nn.BatchNorm1d,
            activation="relu",
        )
        self.edge_embedding = FeedForward(
            config.edge_feature_size,
            config.hidden_size,
            config.hidden_size,
            num_hidden_layers=1,
            norm=nn.BatchNorm1d,
            activation="relu",
        )
        self.virtual_embedding = nn.Embedding(
            config.num_virtual_embeddings,
            config.hidden_size,
        )
        self.encoder = OInvFoldEncoder(
            config.hidden_size,
            config.num_encoder_blocks,
            config.num_virtual_atoms,
            config.num_attention_heads,
            config.num_geometric_layers,
            config.num_edge_layers,
            config.dropout,
        )
        self.decoder = OInvFoldPolymerDecoder(
            config.hidden_size,
            config.decoder_hidden_size,
            len(TOKENS),
            dropout=config.decoder_dropout,
        )
        self.autoregressive_decoder = OInvFoldAutoregressiveDecoder(
            config.hidden_size,
            len(TOKENS),
            num_blocks=config.num_decoder_blocks,
            num_attention_heads=config.num_decoder_attention_heads,
            dropout=config.dropout,
            max_positions=config.max_positions,
        )
        trained = torch.zeros(len(TOKENS), dtype=torch.bool)
        trained[list(_trained_classes(config.modality))] = True
        self.register_buffer("trained_classes", trained, persistent=False)
        self.post_init()

    def initialize_parameters(self) -> None:
        r"""Apply Xavier-uniform initialization to matrix parameters."""
        for parameter in self.parameters():
            if parameter.ndim > 1:
                nn.init.xavier_uniform_(parameter)

    def forward(
        self,
        input: OInvFoldPolymerInput,
        *,
        mask_probability: float = 0.1,
        generator: torch.Generator | None = None,
    ) -> OInvFoldOutput:
        r"""
        Predict per-residue token logits from a prepared graph.

        Args:
            input: Prepared polymer graph and residue correspondence.
            mask_probability: Fraction of node and edge rows replaced in each encoder block while training.
            generator: Random generator used for graph corruption.

        Returns:
            Per-residue logits in canonical token order.
        """
        node_states = self.encode(
            input,
            mask_probability=mask_probability,
            generator=generator,
        )
        logits = self._mask_logits(self.decoder(node_states).logits)
        return OInvFoldOutput(logits=logits, batch_size=[logits.shape[0]] if isinstance(logits, NestedTensor) else [])

    def encode(
        self,
        input: OInvFoldPolymerInput,
        *,
        mask_probability: float = 0.1,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        r"""
        Encode the polymer graph.

        Args:
            input: Prepared polymer graph.
            mask_probability: Fraction of node and edge rows replaced in each encoder block while training.
            generator: Random generator used for graph corruption.

        Returns:
            Encoded real-node states with shape ``(num_residues, hidden_size)``.
        """
        return _encode_graph(
            input.graph,
            self.node_embedding,
            self.edge_embedding,
            self.virtual_embedding,
            self.encoder,
            mask_probability=mask_probability,
            generator=generator,
        )

    def autoregressive_probabilities(
        self,
        input: OInvFoldPolymerInput,
        *,
        mask_probability: float = 0.1,
        generator: torch.Generator | None = None,
    ) -> OInvFoldOutput:
        r"""
        Predict per-residue token logits with teacher forcing.

        Args:
            input: Processed polymer graph with canonical sequence tokens (teacher classes).
            mask_probability: Fraction of node and edge rows replaced in each encoder block while training.
            generator: Random generator used for graph corruption.

        Returns:
            Per-residue logits in canonical token order.
        """
        sequence_tokens = input.sequence_tokens
        node_states = self.encode(
            input,
            mask_probability=mask_probability,
            generator=generator,
        )
        if isinstance(node_states, NestedTensor):
            node_ref: NestedTensor | None = node_states
            flat_states = node_states.values()
            flat_tokens = sequence_tokens.values() if isinstance(sequence_tokens, NestedTensor) else sequence_tokens
            flat_chain = (
                input.chain_index.values() if isinstance(input.chain_index, NestedTensor) else input.chain_index
            )
            flat_batch = node_states.packed_batch_indices(device=flat_states.device, dtype=torch.long)
        else:
            node_ref = None
            flat_states = node_states
            flat_tokens = sequence_tokens
            flat_chain = input.chain_index
            flat_batch = input.graph.batch_index
        segment_start = torch.ones_like(flat_chain, dtype=torch.bool)
        if flat_chain.numel() > 1:
            segment_start[1:] = (flat_batch[1:] != flat_batch[:-1]) | (flat_chain[1:] != flat_chain[:-1])
        flat_logits = self.autoregressive_decoder(flat_states, flat_tokens, segment_start=segment_start)
        if node_ref is not None:
            logits = self._mask_logits(node_ref.packed_with_static_tail(flat_logits))
            return OInvFoldOutput(logits=logits, batch_size=[node_ref.shape[0]])
        return OInvFoldOutput(logits=self._mask_logits(flat_logits), batch_size=[])

    def _mask_logits(self, logits: Tensor) -> Tensor:
        r"""Mask logits for untrained token classes to ``-inf``."""
        return logits.masked_fill(~self.trained_classes, -torch.inf)


class OInvFoldLigandModel(Model):
    r"""
    Predict ligand atom identities from structure graphs with OInvFold.

    ``forward`` accepts [`OInvFoldLigandInput`][] and returns [`OInvFoldOutput`][].
    [`OInvFoldLigandPipeline`][ofoldx.models.oinvfold.OInvFoldLigandPipeline] prepares inputs and
    decodes predictions into public results.

    Args:
        config: Model architecture and inference configuration.

    Examples:
        >>> import torch
        >>> from ofoldx.models.oinvfold import OInvFoldLigandConfig, OInvFoldLigandModel
        >>> with torch.device("meta"):
        ...     model = OInvFoldLigandModel(OInvFoldLigandConfig())
        >>> model.training
        True
    """

    config_class = OInvFoldLigandConfig
    config: OInvFoldLigandConfig

    def __init__(self, config: OInvFoldLigandConfig | None = None) -> None:
        config = self.config_class() if config is None else config
        super().__init__(config)
        self.node_embedding = FeedForward(
            config.node_feature_size,
            config.hidden_size,
            config.hidden_size,
            num_hidden_layers=1,
            norm=nn.BatchNorm1d,
            activation="relu",
        )
        self.edge_embedding = FeedForward(
            config.edge_feature_size,
            config.hidden_size,
            config.hidden_size,
            num_hidden_layers=1,
            norm=nn.BatchNorm1d,
            activation="relu",
        )
        self.virtual_embedding = nn.Embedding(
            config.num_virtual_embeddings,
            config.hidden_size,
        )
        self.encoder = OInvFoldEncoder(
            config.hidden_size,
            config.num_encoder_blocks,
            config.num_virtual_atoms,
            config.num_attention_heads,
            config.num_geometric_layers,
            config.num_edge_layers,
            config.dropout,
        )
        self.decoder = OInvFoldLigandDecoder(
            config.hidden_size,
            len(config.element_labels),
        )
        self.post_init()

    def initialize_parameters(self) -> None:
        r"""Apply Xavier-uniform initialization to matrix parameters."""
        for parameter in self.parameters():
            if parameter.ndim > 1:
                nn.init.xavier_uniform_(parameter)

    def forward(
        self,
        input: OInvFoldLigandInput,
        *,
        mask_probability: float = 0.1,
        generator: torch.Generator | None = None,
    ) -> OInvFoldOutput:
        r"""
        Predict per-atom element logits from a prepared graph.

        Args:
            input: Prepared ligand graph and atom-slot correspondence.
            mask_probability: Fraction of node and edge rows replaced in each encoder block while training.
            generator: Random generator used for graph corruption.

        Returns:
            Per-atom logits in the configured element-label order.
        """
        node_states = self.encode(
            input,
            mask_probability=mask_probability,
            generator=generator,
        )
        output = self.decoder(node_states)
        if input.slot_logit_bias is None:
            return output
        logits = output.logits + input.slot_logit_bias
        return OInvFoldOutput(logits=logits, batch_size=[logits.shape[0]] if isinstance(logits, NestedTensor) else [])

    def encode(
        self,
        input: OInvFoldLigandInput,
        *,
        mask_probability: float = 0.1,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        r"""
        Encode the ligand graph.

        Args:
            input: Prepared ligand graph.
            mask_probability: Fraction of node and edge rows replaced in each encoder block while training.
            generator: Random generator used for graph corruption.

        Returns:
            Encoded real-node states with shape ``(num_atoms, hidden_size)``.
        """
        return _encode_graph(
            input.graph,
            self.node_embedding,
            self.edge_embedding,
            self.virtual_embedding,
            self.encoder,
            mask_probability=mask_probability,
            generator=generator,
        )


class OInvFoldEncoder(nn.Module):
    r"""Homogeneous graph-block stack with released learned layer aggregation."""

    _gradient_checkpointing_func: Callable[..., tuple[Tensor, Tensor]]

    def __init__(
        self,
        hidden_size: int,
        num_blocks: int,
        num_virtual_atoms: int,
        num_attention_heads: int,
        num_geometric_layers: int,
        num_edge_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                OInvFoldEncoderBlock(
                    hidden_size,
                    num_virtual_atoms,
                    num_attention_heads,
                    num_geometric_layers,
                    num_edge_layers,
                    dropout,
                )
                for _ in range(num_blocks)
            ]
        )
        self.block_gate = nn.Linear(hidden_size, 1)
        self.gradient_checkpointing = False

    def forward(
        self,
        node_states: Tensor,
        edge_states: Tensor,
        edge_rotations: Tensor,
        edge_translations: Tensor,
        edge_rbf: Tensor,
        edge_index: Tensor,
        batch_index: Tensor,
        num_real_nodes: int,
        num_graphs: int,
        mask_probability: float,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        r"""Encode graph nodes by aggregating the block outputs."""
        if not 0.0 <= mask_probability <= 1.0:
            fail("value_invalid", RequestRef("mask_probability", str(mask_probability)))
        outputs = []
        for module in self.blocks:
            block = cast(OInvFoldEncoderBlock, module)
            node_states, edge_states = block.corrupt(node_states, edge_states, mask_probability, generator)
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                node_states, edge_states = self._gradient_checkpointing_func(
                    block.__call__,
                    node_states,
                    edge_states,
                    edge_rotations,
                    edge_translations,
                    edge_rbf,
                    edge_index,
                    batch_index,
                    num_graphs,
                )
            else:
                node_states, edge_states = block(
                    node_states,
                    edge_states,
                    edge_rotations,
                    edge_translations,
                    edge_rbf,
                    edge_index,
                    batch_index,
                    num_graphs,
                )
            outputs.append(node_states[:num_real_nodes])
        stacked = torch.stack(outputs, dim=1)
        weights = torch.sigmoid(self.block_gate(stacked))
        return (stacked * weights).sum(dim=1)


class OInvFoldPolymerDecoder(nn.Module):
    r"""Released residual transition decoder for the unified polymer vocabulary."""

    def __init__(
        self,
        hidden_size: int,
        decoder_hidden_size: int,
        vocab_size: int,
        *,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.transition_norm = LayerNorm(hidden_size)
        self.transition_input_projection = nn.Linear(
            hidden_size,
            decoder_hidden_size,
        )
        self.transition_hidden_dropout = nn.Dropout(dropout)
        self.transition_output_projection = nn.Linear(
            decoder_hidden_size,
            hidden_size,
        )
        self.transition_output_dropout = nn.Dropout(dropout)
        self.output_projection = nn.Linear(hidden_size, vocab_size)

    def forward(self, node_states: Tensor) -> OInvFoldOutput:
        r"""Predict per-residue token logits from node states."""
        update = self.transition_norm(node_states)
        update = F.gelu(self.transition_input_projection(update))
        update = self.transition_hidden_dropout(update)
        update = self.transition_output_projection(update)
        update = self.transition_output_dropout(update)
        logits = self.output_projection(node_states + update)
        return OInvFoldOutput(logits=logits, batch_size=[logits.shape[0]] if isinstance(logits, NestedTensor) else [])


class OInvFoldAutoregressiveDecoder(nn.Module):
    r"""Teacher-forced causal decoder conditioned on OInvFold polymer states."""

    _gradient_checkpointing_func: Callable[..., Tensor]

    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
        *,
        num_blocks: int,
        num_attention_heads: int,
        dropout: float,
        max_positions: int,
    ) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, hidden_size)
        self.bos_embedding = nn.Parameter(torch.randn(hidden_size))
        self.position_embedding = nn.Embedding(max_positions, hidden_size)
        self.structure_projection = nn.Linear(hidden_size, hidden_size)
        self.blocks = nn.ModuleList(
            OInvFoldAutoregressiveDecoderBlock(
                hidden_size,
                num_attention_heads,
                dropout,
            )
            for _ in range(num_blocks)
        )
        self.output_bias = nn.Parameter(torch.empty(vocab_size))
        self.gradient_checkpointing = False
        nn.init.uniform_(
            self.output_bias,
            -1 / math.sqrt(hidden_size),
            1 / math.sqrt(hidden_size),
        )

    def forward(
        self,
        structure: Tensor,
        target_tokens: Tensor,
        valid_mask: Tensor | None = None,
        *,
        segment_start: Tensor | None = None,
    ) -> Tensor:
        r"""Predict per-residue token logits with teacher forcing."""
        if not isinstance(structure, NestedTensor) and structure.ndim == 3:
            batch_size, num_residues, _ = structure.shape
            if valid_mask is None:
                valid_mask = torch.ones((batch_size, num_residues), dtype=torch.bool, device=structure.device)
            previous_tokens = torch.roll(target_tokens, shifts=1, dims=1)
            token = self.token_embedding(previous_tokens)
            token = torch.cat(
                (
                    self.bos_embedding.view(1, 1, -1).expand(batch_size, 1, -1),
                    token[:, 1:],
                ),
                dim=1,
            )
            positions = torch.arange(num_residues, device=structure.device)
            states = token + self.position_embedding(positions) + self.structure_projection(structure)
            attention_mask = torch.triu(
                torch.ones(
                    (num_residues, num_residues),
                    dtype=torch.bool,
                    device=structure.device,
                ),
                diagonal=1,
            )
            for block in self.blocks:
                if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                    states = self._gradient_checkpointing_func(
                        block.__call__,
                        states,
                        attention_mask,
                        ~valid_mask,
                    )
                else:
                    states = block(states, attention_mask, ~valid_mask)
            return F.linear(
                states,
                self.token_embedding.weight,
                self.output_bias,
            )

        if isinstance(structure, NestedTensor):
            node_ref: NestedTensor | None = structure
            flat_structure = structure.values()
            flat_tokens = target_tokens.values() if isinstance(target_tokens, NestedTensor) else target_tokens
            if segment_start is not None:
                seg_start = segment_start.values() if isinstance(segment_start, NestedTensor) else segment_start
            else:
                seg_start = structure.packed_local_indices(device=flat_structure.device, dtype=torch.long) == 0
        else:
            node_ref = None
            flat_structure = structure
            flat_tokens = target_tokens
            resolved_start = segment_start if segment_start is not None else valid_mask
            if resolved_start is None:
                seg_start = torch.arange(flat_structure.shape[0], device=flat_structure.device, dtype=torch.long) == 0
            else:
                seg_start = resolved_start

        num_nodes = flat_structure.shape[0]
        if num_nodes == 0:
            empty_logits = flat_structure.new_zeros((0, self.output_bias.shape[0]))
            return node_ref.packed_with_static_tail(empty_logits) if node_ref is not None else empty_logits

        device = flat_structure.device
        node_indices = torch.arange(num_nodes, device=device, dtype=torch.long)
        seg_start_mask = seg_start.bool() | (node_indices == 0)
        seg_start_per_node = torch.where(seg_start_mask, node_indices, -1).cummax(dim=0).values
        local_pos = node_indices - seg_start_per_node

        previous_tokens = torch.roll(flat_tokens, shifts=1, dims=0)
        token = self.token_embedding(previous_tokens)
        token = torch.where((local_pos == 0).unsqueeze(-1), self.bos_embedding.unsqueeze(0), token)
        states = token + self.position_embedding(local_pos) + self.structure_projection(flat_structure)

        counts = local_pos + 1
        q_idx = torch.repeat_interleave(node_indices, counts)
        pair_offsets = counts.cumsum(dim=0) - counts
        k_idx = seg_start_per_node[q_idx] + (
            torch.arange(q_idx.shape[0], device=device, dtype=torch.long) - pair_offsets[q_idx]
        )

        for block in self.blocks:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                states = self._gradient_checkpointing_func(
                    block.__call__,
                    states,
                    q_idx,
                    k_idx,
                )
            else:
                states = block(states, q_idx, k_idx)

        flat_logits = F.linear(
            states,
            self.token_embedding.weight,
            self.output_bias,
        )
        return node_ref.packed_with_static_tail(flat_logits) if node_ref is not None else flat_logits


class OInvFoldLigandDecoder(nn.Module):
    r"""Released linear element-category readout."""

    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
    ) -> None:
        super().__init__()
        self.output_projection = nn.Linear(hidden_size, vocab_size)

    def forward(self, node_states: Tensor) -> OInvFoldOutput:
        r"""Predict per-atom element logits from node states."""
        logits = self.output_projection(node_states)
        return OInvFoldOutput(logits=logits, batch_size=[logits.shape[0]] if isinstance(logits, NestedTensor) else [])


class OInvFoldEncoderBlock(nn.Module):
    r"""One homogeneous OInvFold graph-encoder block."""

    def __init__(
        self,
        hidden_size: int,
        num_virtual_atoms: int,
        num_attention_heads: int,
        num_geometric_layers: int,
        num_edge_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.mask_token = nn.Embedding(2, hidden_size)
        self.geometric_edge_update = OInvFoldGeometricEdgeUpdate(
            hidden_size,
            num_virtual_atoms,
            num_geometric_layers,
            dropout,
        )
        self.attention = OInvFoldGraphAttention(hidden_size, num_attention_heads)
        self.node_update = OInvFoldNodeUpdate(hidden_size)
        self.edge_update = OInvFoldEdgeUpdate(
            hidden_size,
            num_edge_layers,
            dropout,
        )

    def corrupt(
        self,
        node_states: Tensor,
        edge_states: Tensor,
        mask_probability: float,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        r"""Apply this block's training-time node and edge corruption."""
        if not self.training:
            return node_states, edge_states
        node_states = node_states.clone()
        edge_states = edge_states.clone()
        node_indices = torch.randperm(
            node_states.shape[0],
            device=node_states.device,
            generator=generator,
        )[: int(node_states.shape[0] * mask_probability)]
        edge_indices = torch.randperm(
            edge_states.shape[0],
            device=edge_states.device,
            generator=generator,
        )[: int(edge_states.shape[0] * mask_probability)]
        node_states[node_indices] = self.mask_token.weight[0].to(node_states.dtype)
        edge_states[edge_indices] = self.mask_token.weight[1].to(edge_states.dtype)
        return node_states, edge_states

    def forward(
        self,
        node_states: Tensor,
        edge_states: Tensor,
        edge_rotations: Tensor,
        edge_translations: Tensor,
        edge_rbf: Tensor,
        edge_index: Tensor,
        batch_index: Tensor,
        num_graphs: int,
    ) -> tuple[Tensor, Tensor]:
        r"""Update node and edge states."""
        edge_states = self.geometric_edge_update(
            node_states,
            edge_states,
            edge_rotations,
            edge_translations,
            edge_rbf,
            edge_index,
        )
        node_states = self.attention(node_states, edge_states, edge_index)
        node_states = self.node_update(node_states, batch_index, num_graphs)
        edge_states = self.edge_update(node_states, edge_states, edge_index)
        return node_states, edge_states


class OInvFoldAutoregressiveDecoderBlock(nn.Module):
    r"""One pre-normalized causal self-attention and feed-forward decoder block."""

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.attention_norm = LayerNorm(hidden_size)
        self.attention = nn.MultiheadAttention(
            hidden_size,
            num_attention_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.transition_norm = LayerNorm(hidden_size)
        self.transition_input_projection = nn.Linear(
            hidden_size,
            4 * hidden_size,
        )
        self.transition_hidden_dropout = nn.Dropout(dropout)
        self.transition_output_projection = nn.Linear(
            4 * hidden_size,
            hidden_size,
        )
        self.transition_output_dropout = nn.Dropout(dropout)

    def forward(
        self,
        states: Tensor,
        attention_mask: Tensor,
        padding_mask: Tensor,
    ) -> Tensor:
        r"""Update decoder states with masked self-attention and a transition."""
        normalized = self.attention_norm(states)
        if states.ndim == 2:
            q_idx, k_idx = attention_mask, padding_mask
            num_nodes = normalized.shape[0]
            num_heads = self.attention.num_heads
            head_dim = self.attention.head_dim
            q, k, v = F.linear(
                normalized,
                cast(Tensor, self.attention.in_proj_weight),
                self.attention.in_proj_bias,
            ).chunk(3, dim=-1)
            q = q.view(num_nodes, num_heads, head_dim)
            k = k.view(num_nodes, num_heads, head_dim)
            v = v.view(num_nodes, num_heads, head_dim)
            scores = (q[q_idx] * k[k_idx]).sum(dim=-1) / math.sqrt(head_dim)
            weights = grouped_softmax(scores, q_idx, num_nodes)
            if self.training and self.attention.dropout > 0.0:
                weights = F.dropout(weights, p=self.attention.dropout, training=True)
            attended = indexed_sum(
                weights.unsqueeze(-1) * v[k_idx],
                q_idx,
                num_nodes,
                sorted_indices=True,
            ).reshape(num_nodes, self.attention.embed_dim)
            update = F.linear(
                attended,
                self.attention.out_proj.weight,
                self.attention.out_proj.bias,
            )
        else:
            update, _ = self.attention(
                normalized,
                normalized,
                normalized,
                attn_mask=attention_mask,
                key_padding_mask=padding_mask,
                need_weights=False,
            )
        states = states + update
        update = self.transition_norm(states)
        update = F.gelu(self.transition_input_projection(update))
        update = self.transition_hidden_dropout(update)
        update = self.transition_output_projection(update)
        update = self.transition_output_dropout(update)
        return states + update


class OInvFoldGeometricEdgeUpdate(nn.Module):
    r"""Update edge states from learned virtual geometry."""

    def __init__(
        self,
        hidden_size: int,
        num_virtual_atoms: int,
        num_geometric_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.num_virtual_atoms = num_virtual_atoms
        self.node_vector_projection = nn.Linear(
            hidden_size,
            num_virtual_atoms * 3,
        )
        self.edge_vector_projection = nn.Linear(
            hidden_size,
            num_virtual_atoms * 3,
        )
        self.geometry_feed_forward = FeedForward(
            4 * num_virtual_atoms * 3 + 9 + 16 + num_virtual_atoms,
            hidden_size,
            hidden_size,
            dropout=dropout,
            num_hidden_layers=max(num_geometric_layers - 1, 1),
            norm=nn.BatchNorm1d,
            activation="relu",
        )
        self.output_projection = nn.Linear(2 * hidden_size, hidden_size)

    def forward(
        self,
        node_states: Tensor,
        edge_states: Tensor,
        edge_rotations: Tensor,
        edge_translations: Tensor,
        edge_rbf: Tensor,
        edge_index: Tensor,
    ) -> Tensor:
        r"""Update edge states with virtual atom geometry."""
        source, destination = edge_index
        num_edges = source.shape[0]
        virtual_node = self.node_vector_projection(node_states).view(
            node_states.shape[0],
            self.num_virtual_atoms,
            3,
        )
        virtual_edge = self.edge_vector_projection(edge_states).view(
            num_edges,
            self.num_virtual_atoms,
            3,
        )

        source_vectors = torch.cat((virtual_edge, virtual_node[source]), dim=1)
        transformed_vectors = apply_rigid_transform(source_vectors, edge_rotations, edge_translations)
        rotated_source = rotate_vectors(virtual_node[source], edge_rotations.mT)
        directional_correlation = torch.einsum(
            "enj,enj->en",
            virtual_node[destination],
            rotated_source,
        )
        geometric = torch.cat(
            (
                source_vectors.reshape(num_edges, -1),
                transformed_vectors.reshape(num_edges, -1),
                edge_rotations.reshape(num_edges, 9),
                edge_rbf,
                directional_correlation,
            ),
            dim=-1,
        )
        update = self.geometry_feed_forward(geometric)
        return self.output_projection(torch.cat((edge_states, update), dim=-1))


class OInvFoldGraphAttention(nn.Module):
    r"""Source-grouped multi-head edge attention."""

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.logit_feed_forward = FeedForward(
            3 * hidden_size,
            hidden_size,
            num_attention_heads,
            num_hidden_layers=2,
            activation="relu",
        )
        self.value_projection = nn.Linear(hidden_size, hidden_size)
        self.output_projection = nn.Linear(hidden_size, hidden_size, bias=False)
        self.output_gate = nn.Linear(hidden_size, hidden_size)

    def forward(
        self,
        node_states: Tensor,
        edge_states: Tensor,
        edge_index: Tensor,
    ) -> Tensor:
        r"""Aggregate edge values by source node."""
        source, destination = edge_index
        head_size = self.hidden_size // self.num_attention_heads
        attention_logits = self.logit_feed_forward(
            torch.cat((node_states[source], edge_states, node_states[destination]), dim=-1)
        ).view(
            edge_states.shape[0],
            self.num_attention_heads,
            1,
        )
        attention = grouped_softmax(
            attention_logits / math.sqrt(head_size),
            source,
            node_states.shape[0],
        )
        values = F.gelu(self.value_projection(edge_states)).view(
            edge_states.shape[0],
            self.num_attention_heads,
            head_size,
        )
        aggregate = indexed_sum(attention * values, source, node_states.shape[0]).reshape(
            node_states.shape[0],
            self.hidden_size,
        )
        update = self.output_projection(aggregate) * torch.sigmoid(self.output_gate(aggregate))
        return node_states + update


class OInvFoldNodeUpdate(nn.Module):
    r"""Residual node transition followed by graph-level gating."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.transition_input_norm = nn.BatchNorm1d(hidden_size)
        self.feed_forward = FeedForward(hidden_size, 4 * hidden_size, activation="relu")
        self.transition_output_norm = nn.BatchNorm1d(hidden_size)
        self.graph_gate_feed_forward = FeedForward(hidden_size, hidden_size, num_hidden_layers=2, activation="relu")

    def forward(self, node_states: Tensor, batch_index: Tensor, num_graphs: int) -> Tensor:
        r"""Update node states and apply graph-level gating."""
        update = self.transition_input_norm(node_states)
        update = self.feed_forward(update)
        node_states = node_states + self.transition_output_norm(update)
        graph_sum = indexed_sum(node_states, batch_index, num_graphs)
        graph_count = indexed_sum(
            node_states.new_ones((node_states.shape[0], 1)),
            batch_index,
            num_graphs,
        )
        graph_mean = graph_sum / graph_count
        graph_gate = self.graph_gate_feed_forward(graph_mean)
        return node_states * torch.sigmoid(graph_gate)[batch_index]


class OInvFoldEdgeUpdate(nn.Module):
    r"""Residual edge transition conditioned on both endpoint nodes."""

    def __init__(
        self,
        hidden_size: int,
        num_edge_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.feed_forward = FeedForward(
            3 * hidden_size,
            hidden_size,
            hidden_size,
            num_hidden_layers=max(num_edge_layers - 1, 1),
            dropout=dropout,
            activation="gelu",
        )
        self.output_norm = nn.BatchNorm1d(hidden_size)

    def forward(
        self,
        node_states: Tensor,
        edge_states: Tensor,
        edge_index: Tensor,
    ) -> Tensor:
        r"""Update edge states from their endpoint states."""
        source, destination = edge_index
        update = self.feed_forward(torch.cat((node_states[source], edge_states, node_states[destination]), dim=-1))
        return self.output_norm(edge_states + update)


class _UnpackedOInvFoldGraph(NamedTuple):
    node_features: Tensor
    edge_features: Tensor
    edge_rotations: Tensor
    edge_translations: Tensor
    edge_rbf: Tensor
    global_edge_rotations: Tensor
    global_edge_translations: Tensor
    global_edge_rbf: Tensor
    virtual_indices: Tensor
    edge_index: Tensor
    global_edge_index: Tensor
    batch_index: Tensor
    global_batch_index: Tensor
    num_real_nodes: int
    num_graphs: int
    node_ref: NestedTensor | None


def _unpack_oinvfold_graph(graph: OInvFoldGraph) -> _UnpackedOInvFoldGraph:
    r"""Zero-copy unpack a flat or NestedTensor OInvFold graph into packed tensors."""
    if not isinstance(graph.node_features, NestedTensor):
        return _UnpackedOInvFoldGraph(
            node_features=graph.node_features,
            edge_features=graph.edge_features,
            edge_rotations=graph.edge_rotations,
            edge_translations=graph.edge_translations,
            edge_rbf=graph.edge_rbf,
            global_edge_rotations=graph.global_edge_rotations,
            global_edge_translations=graph.global_edge_translations,
            global_edge_rbf=graph.global_edge_rbf,
            virtual_indices=graph.virtual_indices,
            edge_index=graph.edge_index,
            global_edge_index=graph.global_edge_index,
            batch_index=graph.batch_index,
            global_batch_index=graph.global_batch_index,
            num_real_nodes=graph.node_features.shape[0],
            num_graphs=graph.virtual_indices.numel() // NUM_OINVFOLD_GLOBAL_NODES,
            node_ref=None,
        )
    node_ref = graph.node_features
    node_features = node_ref.values()
    device = node_features.device
    num_real_nodes = node_features.shape[0]
    node_offsets = node_ref.packed_offsets(device=device, dtype=torch.long)
    node_starts = node_offsets[:-1]
    node_counts = node_offsets[1:] - node_offsets[:-1]
    num_graphs = node_ref.shape[0]
    batch_index = node_ref.packed_batch_indices(device=device, dtype=torch.long)

    if isinstance(graph.virtual_indices, NestedTensor):
        virtual_indices = graph.virtual_indices.values()
        virt_offsets = graph.virtual_indices.packed_offsets(device=device, dtype=torch.long)
        virt_starts = virt_offsets[:-1]
        global_batch_index = graph.virtual_indices.packed_batch_indices(device=device, dtype=torch.long)
    elif graph.virtual_indices.ndim == 2:
        virt_per_graph = graph.virtual_indices.shape[1]
        virtual_indices = graph.virtual_indices.reshape(-1)
        virt_starts = torch.arange(num_graphs, device=device, dtype=torch.long) * virt_per_graph
        global_batch_index = torch.arange(num_graphs, device=device, dtype=torch.long).repeat_interleave(virt_per_graph)
    else:
        virtual_indices = graph.virtual_indices
        virt_starts = torch.arange(num_graphs, device=device, dtype=torch.long) * NUM_OINVFOLD_GLOBAL_NODES
        global_batch_index = torch.arange(num_graphs, device=device, dtype=torch.long).repeat_interleave(
            NUM_OINVFOLD_GLOBAL_NODES
        )

    if isinstance(graph.edge_index, NestedTensor):
        edge_batch = graph.edge_index.packed_batch_indices(device=device, dtype=torch.long)
        edge_index = graph.edge_index.values().transpose(0, 1).to(dtype=torch.long) + node_starts[edge_batch].unsqueeze(
            0
        )
    else:
        edge_index = graph.edge_index

    if isinstance(graph.global_edge_index, NestedTensor):
        g_batch = graph.global_edge_index.packed_batch_indices(device=device, dtype=torch.long)
        g_raw = graph.global_edge_index.values().transpose(0, 1).to(dtype=torch.long)
        g_node_count = node_counts[g_batch].unsqueeze(0)
        g_node_start = node_starts[g_batch].unsqueeze(0)
        g_virt_start = virt_starts[g_batch].unsqueeze(0)
        global_edge_index = torch.where(
            g_raw < g_node_count,
            g_raw + g_node_start,
            g_raw - g_node_count + num_real_nodes + g_virt_start,
        )
    else:
        global_edge_index = graph.global_edge_index

    return _UnpackedOInvFoldGraph(
        node_features=node_features,
        edge_features=(
            graph.edge_features.values() if isinstance(graph.edge_features, NestedTensor) else graph.edge_features
        ),
        edge_rotations=(
            graph.edge_rotations.values() if isinstance(graph.edge_rotations, NestedTensor) else graph.edge_rotations
        ),
        edge_translations=(
            graph.edge_translations.values()
            if isinstance(graph.edge_translations, NestedTensor)
            else graph.edge_translations
        ),
        edge_rbf=graph.edge_rbf.values() if isinstance(graph.edge_rbf, NestedTensor) else graph.edge_rbf,
        global_edge_rotations=(
            graph.global_edge_rotations.values()
            if isinstance(graph.global_edge_rotations, NestedTensor)
            else graph.global_edge_rotations
        ),
        global_edge_translations=(
            graph.global_edge_translations.values()
            if isinstance(graph.global_edge_translations, NestedTensor)
            else graph.global_edge_translations
        ),
        global_edge_rbf=(
            graph.global_edge_rbf.values() if isinstance(graph.global_edge_rbf, NestedTensor) else graph.global_edge_rbf
        ),
        virtual_indices=virtual_indices,
        edge_index=edge_index,
        global_edge_index=global_edge_index,
        batch_index=batch_index,
        global_batch_index=global_batch_index,
        num_real_nodes=num_real_nodes,
        num_graphs=num_graphs,
        node_ref=node_ref,
    )


def _encode_graph(
    graph: OInvFoldGraph,
    node_embedding: nn.Module,
    edge_embedding: nn.Module,
    virtual_embedding: nn.Embedding,
    encoder: OInvFoldEncoder,
    *,
    mask_probability: float,
    generator: torch.Generator | None,
) -> Tensor:
    r"""Encode the ordered real/global axes of one OInvFold graph."""
    unpacked = _unpack_oinvfold_graph(graph)
    node_states = node_embedding(unpacked.node_features)
    edge_states = edge_embedding(unpacked.edge_features)
    global_node_states = virtual_embedding(unpacked.virtual_indices)
    global_edge_states = edge_states.new_zeros((unpacked.global_edge_index.shape[1], edge_states.shape[-1]))
    encoded = encoder(
        torch.cat((node_states, global_node_states), dim=0),
        torch.cat((edge_states, global_edge_states), dim=0),
        torch.cat((unpacked.edge_rotations, unpacked.global_edge_rotations), dim=0),
        torch.cat((unpacked.edge_translations, unpacked.global_edge_translations), dim=0),
        torch.cat((unpacked.edge_rbf, unpacked.global_edge_rbf), dim=0),
        torch.cat((unpacked.edge_index, unpacked.global_edge_index), dim=1),
        torch.cat((unpacked.batch_index, unpacked.global_batch_index), dim=0),
        unpacked.num_real_nodes,
        unpacked.num_graphs,
        mask_probability,
        generator,
    )
    if unpacked.node_ref is not None:
        return unpacked.node_ref.packed_with_static_tail(encoded)
    return encoded


def _trained_classes(modality: str) -> tuple[int, ...]:
    r"""Return the canonical token IDs corresponding to the released 25 output columns."""
    # Both nucleic types share the A, C, and G output columns; protein reads them as RNA.
    shared = "DNA" if modality == "dna" else "RNA"
    return (
        STANDARD_AMINO_ACID_TOKEN_IDS
        + tuple(TOKEN_INDEX[f"{shared}_{letter}"] for letter in "ACG")
        + (TOKEN_INDEX["DNA_T"], TOKEN_INDEX["RNA_U"])
    )


@tensorclass
class OInvFoldGraph:
    r"""
    One lowered OInvFold graph.

    Tensor rows follow the exact real-node, local-edge, global-node, and
    global-edge orders supplied by the Processor.
    """

    node_features: Tensor = field(metadata={"ragged_dims": (0,), "batched": False})
    edge_features: Tensor = field(metadata={"ragged_dims": (0,), "batched": False})
    edge_rotations: Tensor = field(metadata={"ragged_dims": (0,), "batched": False})
    edge_translations: Tensor = field(metadata={"ragged_dims": (0,), "batched": False})
    edge_rbf: Tensor = field(metadata={"ragged_dims": (0,), "batched": False})
    global_edge_rotations: Tensor = field(metadata={"ragged_dims": (0,), "batched": False})
    global_edge_translations: Tensor = field(metadata={"ragged_dims": (0,), "batched": False})
    global_edge_rbf: Tensor = field(metadata={"ragged_dims": (0,), "batched": False})
    virtual_indices: Tensor = field(metadata={"ragged_dims": (0,), "batched": False})
    edge_index: Tensor = field(metadata={"packed_index": "node_features", "ragged_dims": (1,), "batched": False})
    global_edge_index: Tensor = field(
        metadata={
            "packed_index": "node_features",
            "packed_virtual": "virtual_indices",
            "ragged_dims": (1,),
            "batched": False,
        }
    )
    batch_index: Tensor = field(metadata={"packed_batch": True, "ragged_dims": (0,), "batched": False})
    global_batch_index: Tensor = field(metadata={"packed_batch": True, "ragged_dims": (0,), "batched": False})


@tensorclass
class OInvFoldPolymerInput:
    r"""
    Input tensors for OInvFold polymer prediction.

    Attributes:
        graph: Prepared polymer graph.
        component_index: Canonical component indices with shape ``(num_residues,)``.
        design_mask: Selected-residue mask with shape ``(num_residues,)``.
        chain_index: Chain indices with shape ``(num_residues,)``.
        sequence_tokens: Canonical sequence token IDs with shape ``(num_residues,)``.
    """

    graph: OInvFoldGraph
    component_index: Tensor = field(metadata={"ragged_dims": (0,), "batched": False})
    design_mask: Tensor = field(metadata={"ragged_dims": (0,), "batched": False})
    chain_index: Tensor = field(metadata={"ragged_dims": (0,), "batched": False})
    sequence_tokens: Tensor = field(metadata={"ragged_dims": (0,), "batched": False})


@tensorclass
class OInvFoldLigandInput:
    r"""
    Input tensors for OInvFold ligand prediction.

    Attributes:
        graph: Prepared ligand graph.
        context: Optional structure retained with decoded predictions.
        slot_ids: Atom-slot identifiers in coordinate row order.
        coordinates: Atom coordinates with shape ``(num_atoms, 3)`` in angstroms.
        slot_logit_bias: Optional additive bias over the atom-slot and element-label axes.
    """

    graph: OInvFoldGraph
    context: Structure | None
    slot_ids: tuple[str, ...]
    coordinates: Tensor = field(metadata={"ragged_dims": (0,), "batched": False})
    slot_logit_bias: Tensor | None = field(default=None, metadata={"ragged_dims": (0,), "batched": False})


class OInvFoldOutput(TensorCollection):
    r"""
    Predictions from one OInvFold forward pass.

    Attributes:
        logits: Per-residue logits with shape ``(num_residues, len(TOKENS))`` in canonical token order for polymer
            prediction. For ligand prediction, per-atom logits have shape ``(num_atoms, len(config.element_labels))``
            in the configured element-label order.
    """

    logits: Tensor

    @property
    def log_probabilities(self) -> Tensor:
        r"""Log-softmax values aligned with ``logits``."""
        return F.log_softmax(self.logits, dim=-1)
