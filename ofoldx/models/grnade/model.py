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

r"""PyTorch gRNAde model."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import field
from typing import NamedTuple, cast

import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from tensordict import tensorclass
from torch import Tensor, nn

from ...data.tokenization import STANDARD_RNA_TOKEN_IDS, TOKENS
from ...errors import RequestRef, fail
from ...functions import indexed_sum
from ...modules.gvp import Gvp, GvpDropout, GvpLayerNorm, GvpValue
from ..base import Model
from ..processing import project_model_features
from ..tensors import TensorCollection
from .config import GrnadeConfig


class GrnadeModel(Model):
    r"""
    Predict RNA sequences from one or more backbone conformations with gRNAde.

    ``forward`` accepts [`GrnadeInput`][] and returns [`GrnadeOutput`][].
    ``sample`` returns [`GrnadeSamplingOutput`][].
    [`GrnadePipeline`][ofoldx.models.grnade.GrnadePipeline] prepares inputs and
    decodes sampling tensors into public results.

    Args:
        config: Model architecture and inference configuration.

    Notes:
        Outputs use the 72 canonical classes. Logits outside the four standard RNA nucleotides are ``-inf``.

    Examples:
        >>> import torch
        >>> from ofoldx.models.grnade import GrnadeConfig, GrnadeModel
        >>> with torch.device("meta"):
        ...     model = GrnadeModel(GrnadeConfig())
        >>> model.training
        True
    """

    config_class = GrnadeConfig
    config: GrnadeConfig
    _gradient_checkpointing_func: Callable[..., object]
    trained_classes: Tensor

    def __init__(self, config: GrnadeConfig | None = None) -> None:
        config = self.config_class() if config is None else config
        super().__init__(config)
        self.gradient_checkpointing = False
        node_input_size = (config.node_scalar_size, config.node_vector_size)
        node_hidden_size = (config.node_hidden_scalar_size, config.node_hidden_vector_size)
        edge_input_size = (config.edge_scalar_size, config.edge_vector_size)
        edge_hidden_size = (config.edge_hidden_scalar_size, config.edge_hidden_vector_size)

        self.node_embedding = nn.Sequential(
            GvpLayerNorm(node_input_size),
            Gvp(
                node_input_size,
                node_hidden_size,
                scalar_activation=None,
                vector_activation=None,
            ),
        )
        self.edge_embedding = nn.Sequential(
            GvpLayerNorm(edge_input_size),
            Gvp(
                edge_input_size,
                edge_hidden_size,
                scalar_activation=None,
                vector_activation=None,
            ),
        )
        self.encoder_blocks = nn.ModuleList(
            GrnadeEncoderBlock(
                node_hidden_size,
                edge_hidden_size,
                dropout=config.dropout,
            )
            for _ in range(config.num_blocks)
        )
        self.token_embedding = nn.Embedding(len(TOKENS), config.token_embedding_size)
        decoder_edge_hidden_size = (edge_hidden_size[0] + config.token_embedding_size, edge_hidden_size[1])
        self.decoder_blocks = nn.ModuleList(
            GrnadeDecoderBlock(
                node_hidden_size,
                decoder_edge_hidden_size,
                dropout=config.dropout,
            )
            for _ in range(config.num_blocks)
        )
        self.output_projection = Gvp(
            node_hidden_size,
            (len(TOKENS), 0),
            scalar_activation=None,
            vector_activation=None,
        )
        trained = torch.zeros(len(TOKENS), dtype=torch.bool)
        trained[list(STANDARD_RNA_TOKEN_IDS)] = True
        self.register_buffer("trained_classes", trained, persistent=False)
        self.post_init()

    def forward(self, input: GrnadeInput) -> GrnadeOutput:
        r"""
        Predict per-residue identity logits from a prepared input.

        Args:
            input: Prepared backbone features and native sequence tokens for teacher forcing.

        Returns:
            Per-residue logits in canonical token order.
        """
        unpacked = _unpack_grnade_input(input)
        node, edge = self._encode_unpacked(unpacked)
        encoder_node = node
        source, destination = unpacked.edge_index
        source_token_embedding = self.token_embedding(unpacked.sequence_tokens)[source]
        source_token_embedding = source_token_embedding * (source < destination).unsqueeze(-1)
        edge = (torch.cat((edge[0], source_token_embedding), dim=-1), edge[1])
        checkpointing = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        for block in self.decoder_blocks:
            if checkpointing:
                node = cast(
                    GvpValue,
                    self._gradient_checkpointing_func(
                        block.__call__,
                        node,
                        unpacked.edge_index,
                        edge,
                        encoder_node,
                    ),
                )
            else:
                node = block(
                    node,
                    unpacked.edge_index,
                    edge,
                    encoder_node=encoder_node,
                )
        logits = self._logits(node)
        if unpacked.node_ref is not None:
            return GrnadeOutput(
                logits=unpacked.node_ref.packed_with_static_tail(logits),
                batch_size=[unpacked.node_ref.shape[0]],
            )
        return GrnadeOutput(logits=logits, batch_size=[])

    @torch.no_grad()
    def sample(
        self,
        input: GrnadeInput,
        *,
        num_samples: int = 1,
        temperature: float = 0.1,
        residue_logit_bias: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> GrnadeSamplingOutput:
        r"""
        Sample complete RNA sequences from 5' to 3'.

        Args:
            input: Prepared backbone features and sequence tokens.
            num_samples: Number of complete sequences to sample.
            temperature: Positive autoregressive sampling temperature.
            residue_logit_bias: Optional additive logit bias with shape ``(num_residues, len(TOKENS))``
                in canonical token order.
            generator: Optional random generator used for sampling.

        Returns:
            Sampled token IDs and their autoregressive logits in canonical token order.

        Notes:
            Fixed residues of a predicted class retain their native identity. The emitted logits keep the released
            ``+100`` native-identity bias. Only ``design_mask`` rows are realized by the decoding Pipeline.
        """
        if num_samples <= 0:
            fail("value_invalid", RequestRef("num_samples", str(num_samples)))
        if temperature <= 0:
            fail("value_invalid", RequestRef("temperature", str(temperature)))

        unpacked = _unpack_grnade_input(input)
        node, edge = self._encode_unpacked(unpacked)
        total_nodes = node[0].shape[0]
        device = node[0].device
        node = (
            node[0].repeat(num_samples, 1),
            node[1].repeat(num_samples, 1, 1),
        )
        edge = (
            edge[0].repeat(num_samples, 1),
            edge[1].repeat(num_samples, 1, 1),
        )

        edge_index = unpacked.edge_index.unsqueeze(0).expand(num_samples, -1, -1)
        offsets = total_nodes * torch.arange(num_samples, device=device).view(-1, 1, 1)
        edge_index = (edge_index + offsets).permute(1, 0, 2).reshape(2, -1)

        sequence_tokens = torch.zeros(num_samples * total_nodes, device=device, dtype=torch.long)
        token_features = torch.zeros(
            num_samples * total_nodes,
            self.token_embedding.embedding_dim,
            device=device,
            dtype=node[0].dtype,
        )
        logits = torch.zeros(num_samples * total_nodes, len(TOKENS), device=device, dtype=node[0].dtype)
        block_states = [(node[0].clone(), node[1].clone()) for _ in self.decoder_blocks]

        fixed_known = (~unpacked.design_mask) & self.trained_classes[unpacked.sequence_tokens]
        fixed_bias = F.one_hot(unpacked.sequence_tokens, num_classes=len(TOKENS)).to(dtype=node[0].dtype)
        fixed_bias = fixed_bias * fixed_known.unsqueeze(-1) * 100.0

        if unpacked.node_ref is not None:
            node_ref = unpacked.node_ref
            local_pos = node_ref.packed_local_indices(device=device, dtype=torch.long)
            max_residues = int(local_pos.max().item()) + 1 if total_nodes else 0
            rep_local_pos = local_pos.repeat(num_samples)
            rep_fixed_known = fixed_known.repeat(num_samples)
            rep_fixed_bias = fixed_bias.repeat(num_samples, 1)
            rep_sequence_tokens = unpacked.sequence_tokens.repeat(num_samples)
            if residue_logit_bias is not None:
                flat_bias = (
                    residue_logit_bias.values() if isinstance(residue_logit_bias, NestedTensor) else residue_logit_bias
                )
                rep_residue_logit_bias: Tensor | None = flat_bias.repeat(num_samples, 1)
            else:
                rep_residue_logit_bias = None

            for residue_index in range(max_residues):
                edge_mask = rep_local_pos[edge_index[1]] == residue_index
                incoming_edge_index = edge_index[:, edge_mask]
                in_source, in_destination = incoming_edge_index
                source_token_embedding = token_features[in_source] * (in_source < in_destination).unsqueeze(-1)
                incoming_edge = (
                    torch.cat((edge[0][edge_mask], source_token_embedding), dim=-1),
                    edge[1][edge_mask],
                )
                node_mask = rep_local_pos == residue_index

                output = _tuple_index(node, node_mask)
                for block_index, block in enumerate(self.decoder_blocks):
                    output = block(
                        block_states[block_index],
                        incoming_edge_index,
                        incoming_edge,
                        encoder_node=block_states[0],
                        node_mask=node_mask,
                    )
                    output = _tuple_index(output, node_mask)
                    if block_index + 1 < len(self.decoder_blocks):
                        next_scalar, next_vector = block_states[block_index + 1]
                        next_scalar[node_mask] = output[0].to(next_scalar.dtype)
                        next_vector[node_mask] = output[1].to(next_vector.dtype)

                residue_logits = self._logits(output) + rep_fixed_bias[node_mask]
                if rep_residue_logit_bias is not None:
                    residue_logits = residue_logits + rep_residue_logit_bias[node_mask]
                probabilities = torch.softmax(residue_logits / temperature, dim=-1)
                draw_device = device if generator is None else generator.device
                sampled = (
                    torch.multinomial(
                        probabilities.to(device=draw_device),
                        1,
                        generator=generator,
                    )
                    .squeeze(-1)
                    .to(device=device)
                )
                sampled = torch.where(rep_fixed_known[node_mask], rep_sequence_tokens[node_mask], sampled)
                sequence_tokens[node_mask] = sampled
                token_features[node_mask] = self.token_embedding(sampled).to(token_features.dtype)
                logits[node_mask] = residue_logits.to(logits.dtype)

            nested_tokens = node_ref.packed_with_static_tail(
                sequence_tokens.view(num_samples, total_nodes).transpose(0, 1).contiguous()
            ).transpose(1, 2)
            nested_logits = node_ref.packed_with_static_tail(
                logits.view(num_samples, total_nodes, len(TOKENS)).transpose(0, 1).contiguous()
            ).transpose(1, 2)
            return GrnadeSamplingOutput(
                sequence_tokens=nested_tokens,
                logits=nested_logits,
                batch_size=[node_ref.shape[0]],
            )

        num_residues = total_nodes
        for residue_index in range(num_residues):
            source, destination = edge_index
            source_token_embedding = token_features[source]
            source_token_embedding = source_token_embedding * (source < destination).unsqueeze(-1)
            decoder_edge = (torch.cat((edge[0], source_token_embedding), dim=-1), edge[1])
            edge_mask = destination.remainder(num_residues) == residue_index
            incoming_edge_index = edge_index[:, edge_mask]
            incoming_edge = _tuple_index(decoder_edge, edge_mask)
            node_mask = torch.zeros(num_samples * num_residues, device=device, dtype=torch.bool)
            node_mask[residue_index::num_residues] = True

            output = _tuple_index(node, node_mask)
            for block_index, block in enumerate(self.decoder_blocks):
                output = block(
                    block_states[block_index],
                    incoming_edge_index,
                    incoming_edge,
                    encoder_node=block_states[0],
                    node_mask=node_mask,
                )
                output = _tuple_index(output, node_mask)
                if block_index + 1 < len(self.decoder_blocks):
                    next_scalar, next_vector = block_states[block_index + 1]
                    next_scalar[residue_index::num_residues] = output[0].to(next_scalar.dtype)
                    next_vector[residue_index::num_residues] = output[1].to(next_vector.dtype)

            residue_logits = self._logits(output) + fixed_bias[residue_index]
            if residue_logit_bias is not None:
                residue_logits = residue_logits + residue_logit_bias[residue_index]
            probabilities = torch.softmax(residue_logits / temperature, dim=-1)
            draw_device = device if generator is None else generator.device
            sampled = (
                torch.multinomial(
                    probabilities.to(device=draw_device),
                    1,
                    generator=generator,
                )
                .squeeze(-1)
                .to(device=device)
            )
            sampled = torch.where(fixed_known[residue_index], unpacked.sequence_tokens[residue_index], sampled)
            sequence_tokens[residue_index::num_residues] = sampled
            token_features[residue_index::num_residues] = self.token_embedding(sampled).to(token_features.dtype)
            logits[residue_index::num_residues] = residue_logits.to(logits.dtype)

        sequence_tokens = sequence_tokens.view(num_samples, num_residues)
        logits = logits.view(num_samples, num_residues, len(TOKENS))
        return GrnadeSamplingOutput(
            sequence_tokens=sequence_tokens,
            logits=logits,
            batch_size=[num_samples],
        )

    def _encode(self, input: GrnadeInput) -> tuple[GvpValue, GvpValue]:
        r"""Encode multi-conformation RNA backbone features and pool across conformations."""
        return self._encode_unpacked(_unpack_grnade_input(input))

    def _encode_unpacked(self, input: _UnpackedGrnadeInput) -> tuple[GvpValue, GvpValue]:
        r"""Encode unpacked multi-conformation RNA backbone features and pool across conformations."""
        dtype = next(self.node_embedding.parameters()).dtype
        observed = input.conformation_mask | ~input.conformation_mask.any(dim=1, keepdim=True)
        source, destination = input.edge_index
        edge_observed = observed[source] & observed[destination]
        node_scalar = project_model_features(
            input.node_scalar_features, observed[..., None], dtype=dtype, feature="RNA node scalar features"
        )
        node_vector = project_model_features(
            input.node_vector_features, observed[..., None, None], dtype=dtype, feature="RNA node vector features"
        )
        edge_scalar = project_model_features(
            input.edge_scalar_features, edge_observed[..., None], dtype=dtype, feature="RNA edge scalar features"
        )
        edge_vector = project_model_features(
            input.edge_vector_features, edge_observed[..., None, None], dtype=dtype, feature="RNA edge vector features"
        )
        node = cast(GvpValue, self.node_embedding((node_scalar, node_vector)))
        edge = cast(GvpValue, self.edge_embedding((edge_scalar, edge_vector)))
        checkpointing = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        for block in self.encoder_blocks:
            if checkpointing:
                node = cast(
                    GvpValue,
                    self._gradient_checkpointing_func(
                        block.__call__,
                        node,
                        input.edge_index,
                        edge,
                    ),
                )
            else:
                node = block(node, input.edge_index, edge)
        return _pool_conformations(
            node,
            edge,
            observed,
            input.edge_index,
        )

    def _logits(self, node: GvpValue) -> Tensor:
        r"""Project node states to canonical vocabulary logits, masking untrained classes to ``-inf``."""
        return cast(Tensor, self.output_projection(node)).masked_fill(~self.trained_classes, -torch.inf)


class GrnadeEncoderBlock(nn.Module):
    r"""One multi-conformation gRNAde encoder block."""

    def __init__(
        self,
        node_size: tuple[int, int],
        edge_size: tuple[int, int],
        *,
        dropout: float,
    ) -> None:
        super().__init__()
        self.message_norm = GvpLayerNorm(node_size)
        self.message_passing = GrnadeGvpMessagePassing(
            node_size,
            edge_size,
            aggregation="mean",
        )
        self.message_dropout = GvpDropout(dropout)
        self.transition = GrnadeTransition(node_size)
        self.transition_dropout = GvpDropout(dropout)

    def forward(
        self,
        node: GvpValue,
        edge_index: Tensor,
        edge: GvpValue,
    ) -> GvpValue:
        normalized = cast(GvpValue, self.message_norm(node))
        message = self.message_passing(normalized, edge_index, edge)
        node = _tuple_sum(node, cast(GvpValue, self.message_dropout(message)))
        transition = self.transition(node)
        return _tuple_sum(node, cast(GvpValue, self.transition_dropout(transition)))


class GrnadeDecoderBlock(nn.Module):
    r"""One masked-autoregressive gRNAde decoder block."""

    def __init__(
        self,
        node_size: tuple[int, int],
        edge_size: tuple[int, int],
        *,
        dropout: float,
    ) -> None:
        super().__init__()
        self.message_passing = GrnadeGvpMessagePassing(
            node_size,
            edge_size,
            aggregation="add",
        )
        self.message_dropout = GvpDropout(dropout)
        self.transition = GrnadeTransition(node_size)
        self.transition_dropout = GvpDropout(dropout)

    def forward(
        self,
        node: GvpValue,
        edge_index: Tensor,
        edge: GvpValue,
        encoder_node: GvpValue,
        node_mask: Tensor | None = None,
    ) -> GvpValue:
        source, destination = edge_index
        forward = source < destination
        message = _tuple_sum(
            self.message_passing(
                node,
                edge_index[:, forward],
                _tuple_index(edge, forward),
            ),
            self.message_passing(
                encoder_node,
                edge_index[:, ~forward],
                _tuple_index(edge, ~forward),
            ),
        )
        counts = indexed_sum(
            torch.ones_like(destination, dtype=node[0].dtype),
            destination,
            node[0].shape[0],
        )
        counts = counts.clamp_min(1).unsqueeze(-1)
        message = (message[0] / counts, message[1] / counts.unsqueeze(-1))

        if node_mask is None:
            selected_node = node
            selected_message = message
        else:
            selected_node = _tuple_index(node, node_mask)
            selected_message = _tuple_index(message, node_mask)

        selected_node = _tuple_sum(
            selected_node,
            cast(GvpValue, self.message_dropout(selected_message)),
        )
        transition = self.transition(selected_node)
        selected_node = _tuple_sum(
            selected_node,
            cast(GvpValue, self.transition_dropout(transition)),
        )
        if node_mask is None:
            return selected_node
        node[0][node_mask] = selected_node[0].to(node[0].dtype)
        node[1][node_mask] = selected_node[1].to(node[1].dtype)
        return node


class GrnadeTransition(nn.Module):
    r"""Normalize scalar/vector node features, then compute the two-GVP feed-forward update."""

    def __init__(self, node_size: tuple[int, int]) -> None:
        super().__init__()
        self.input_norm = GvpLayerNorm(node_size)
        hidden_size = (4 * node_size[0], 2 * node_size[1])
        self.feed_forward = nn.Sequential(
            Gvp(node_size, hidden_size, vector_activation=None),
            Gvp(hidden_size, node_size, scalar_activation=None, vector_activation=None),
        )

    def forward(self, node: GvpValue) -> GvpValue:
        return cast(GvpValue, self.feed_forward(self.input_norm(node)))


class GrnadeGvpMessagePassing(nn.Module):
    r"""GVP message function followed by destination aggregation."""

    def __init__(
        self,
        node_size: tuple[int, int],
        edge_size: tuple[int, int],
        *,
        aggregation: str,
    ) -> None:
        super().__init__()
        scalar_size, vector_size = node_size
        input_size = (
            2 * scalar_size + edge_size[0],
            2 * vector_size + edge_size[1],
        )
        self.message = nn.Sequential(
            Gvp(input_size, node_size, vector_activation=None),
            Gvp(node_size, node_size, vector_activation=None),
            Gvp(
                node_size,
                node_size,
                scalar_activation=None,
                vector_activation=None,
            ),
        )
        self.aggregation = aggregation

    def forward(
        self,
        node: GvpValue,
        edge_index: Tensor,
        edge: GvpValue,
    ) -> GvpValue:
        source, destination = edge_index
        message = cast(
            GvpValue,
            self.message(
                _tuple_cat(
                    _tuple_index(node, source),
                    edge,
                    _tuple_index(node, destination),
                )
            ),
        )
        scalar = _aggregate(message[0], destination, node[0].shape[0], self.aggregation)
        vector = _aggregate(message[1], destination, node[0].shape[0], self.aggregation)
        return scalar, vector


def _pool_conformations(
    node: GvpValue,
    edge: GvpValue,
    conformation_mask: Tensor,
    edge_index: Tensor,
) -> tuple[GvpValue, GvpValue]:
    r"""Average scalar and vector node and edge states over observed conformations."""
    node_mask = conformation_mask[..., None]
    edge_mask = (conformation_mask[edge_index[0]] & conformation_mask[edge_index[1]])[..., None]
    node_count = node_mask.sum(dim=1).clamp_min(1)
    edge_count = edge_mask.sum(dim=1).clamp_min(1)
    return (
        (
            torch.where(node_mask, node[0], 0).sum(dim=1) / node_count,
            torch.where(node_mask[..., None], node[1], 0).sum(dim=1) / node_count[..., None],
        ),
        (
            torch.where(edge_mask, edge[0], 0).sum(dim=1) / edge_count,
            torch.where(edge_mask[..., None], edge[1], 0).sum(dim=1) / edge_count[..., None],
        ),
    )


def _aggregate(
    values: Tensor,
    destination: Tensor,
    num_nodes: int,
    aggregation: str,
) -> Tensor:
    r"""Aggregate edge messages at destination nodes by sum or mean."""
    output = indexed_sum(values, destination, num_nodes)
    if aggregation == "add":
        return output
    counts = indexed_sum(torch.ones_like(destination, dtype=values.dtype), destination, num_nodes)
    return output / counts.clamp_min(1).view(num_nodes, *((1,) * (values.ndim - 1)))


def _tuple_sum(first: GvpValue, second: GvpValue) -> GvpValue:
    r"""Sum two scalar-vector GVP value pairs elementwise."""
    return first[0] + second[0], first[1] + second[1]


def _tuple_cat(*values: GvpValue) -> GvpValue:
    r"""Concatenate scalar-vector GVP value pairs along their channel axes."""
    return (
        torch.cat(tuple(value[0] for value in values), dim=-1),
        torch.cat(tuple(value[1] for value in values), dim=-2),
    )


def _tuple_index(value: GvpValue, index: Tensor) -> GvpValue:
    r"""Index both scalar and vector components of a GVP value pair."""
    return value[0][index], value[1][index]


class _UnpackedGrnadeInput(NamedTuple):
    node_scalar_features: Tensor
    node_vector_features: Tensor
    edge_scalar_features: Tensor
    edge_vector_features: Tensor
    sequence_tokens: Tensor
    conformation_mask: Tensor
    design_mask: Tensor
    edge_index: Tensor
    node_ref: NestedTensor | None


def _unpack_grnade_input(input: GrnadeInput) -> _UnpackedGrnadeInput:
    r"""Zero-copy unpack a flat or NestedTensor gRNAde input into packed graph tensors."""
    if not isinstance(input.node_scalar_features, NestedTensor):
        return _UnpackedGrnadeInput(
            node_scalar_features=input.node_scalar_features,
            node_vector_features=input.node_vector_features,
            edge_scalar_features=input.edge_scalar_features,
            edge_vector_features=input.edge_vector_features,
            sequence_tokens=input.sequence_tokens,
            conformation_mask=input.conformation_mask,
            design_mask=input.design_mask,
            edge_index=input.edge_index,
            node_ref=None,
        )
    node_ref = input.sequence_tokens if isinstance(input.sequence_tokens, NestedTensor) else input.node_scalar_features
    node_scalar_features = input.node_scalar_features.values()
    node_vector_features = (
        input.node_vector_features.values()
        if isinstance(input.node_vector_features, NestedTensor)
        else input.node_vector_features
    )
    edge_scalar_features = (
        input.edge_scalar_features.values()
        if isinstance(input.edge_scalar_features, NestedTensor)
        else input.edge_scalar_features
    )
    edge_vector_features = (
        input.edge_vector_features.values()
        if isinstance(input.edge_vector_features, NestedTensor)
        else input.edge_vector_features
    )
    sequence_tokens = (
        input.sequence_tokens.values() if isinstance(input.sequence_tokens, NestedTensor) else input.sequence_tokens
    )
    conformation_mask = (
        input.conformation_mask.values()
        if isinstance(input.conformation_mask, NestedTensor)
        else input.conformation_mask
    )
    design_mask = input.design_mask.values() if isinstance(input.design_mask, NestedTensor) else input.design_mask
    if isinstance(input.edge_index, NestedTensor):
        device = node_scalar_features.device
        node_offsets = node_ref.packed_offsets(device=device, dtype=torch.long)[:-1]
        edge_batch = input.edge_index.packed_batch_indices(device=device, dtype=torch.long)
        edge_index = input.edge_index.values().transpose(0, 1).to(dtype=torch.long) + node_offsets[
            edge_batch
        ].unsqueeze(0)
    else:
        edge_index = input.edge_index
    return _UnpackedGrnadeInput(
        node_scalar_features=node_scalar_features,
        node_vector_features=node_vector_features,
        edge_scalar_features=edge_scalar_features,
        edge_vector_features=edge_vector_features,
        sequence_tokens=sequence_tokens,
        conformation_mask=conformation_mask,
        design_mask=design_mask,
        edge_index=edge_index,
        node_ref=node_ref,
    )


@tensorclass
class GrnadeInput:
    r"""
    Input tensors for gRNAde.

    Attributes:
        node_scalar_features: Scalar node features with shape
            ``(num_residues, num_conformations, node_scalar_size)``.
        node_vector_features: Vector node features with shape
            ``(num_residues, num_conformations, node_vector_size, 3)``.
        edge_scalar_features: Scalar edge features with shape
            ``(num_edges, num_conformations, edge_scalar_size)``. The default
            edge feature size is 132 for v1 and 131 for v0.3.2.
        edge_vector_features: Vector edge features with shape
            ``(num_edges, num_conformations, edge_vector_size, 3)``.
        sequence_tokens: Native canonical classes with shape ``(num_residues,)``.
        conformation_mask: Valid-conformation mask with shape
            ``(num_residues, num_conformations)``. Unavailable features are ignored before embedding.
        design_mask: Residues whose identities may be replaced.
        component_index: Canonical component indices aligned with all node tensors.
        edge_index: Directed source and destination indices with shape ``(2, num_edges)``.
    """

    node_scalar_features: Tensor = field(metadata={"ragged_dims": (0,), "batched": False})
    node_vector_features: Tensor = field(metadata={"ragged_dims": (0,), "batched": False})
    edge_scalar_features: Tensor = field(metadata={"ragged_dims": (0,), "batched": False})
    edge_vector_features: Tensor = field(metadata={"ragged_dims": (0,), "batched": False})
    sequence_tokens: Tensor = field(metadata={"ragged_dims": (0,), "batched": False})
    conformation_mask: Tensor = field(metadata={"ragged_dims": (0,), "batched": False})
    design_mask: Tensor = field(metadata={"ragged_dims": (0,), "batched": False})
    component_index: Tensor = field(metadata={"ragged_dims": (0,), "batched": False})
    edge_index: Tensor = field(metadata={"packed_index": "node_scalar_features", "ragged_dims": (1,), "batched": False})


class GrnadeOutput(TensorCollection):
    r"""
    Predictions from one gRNAde forward pass.

    Attributes:
        logits: Teacher-forced residue logits with shape ``(num_residues, len(TOKENS))`` in canonical token order.
            Classes outside the four standard RNA bases have logit ``-inf``.
    """

    logits: Tensor

    @property
    def log_probabilities(self) -> Tensor:
        r"""Log-softmax values aligned with ``logits``."""
        return self.logits.log_softmax(dim=-1)


class GrnadeSamplingOutput(TensorCollection):
    r"""
    Predictions from one gRNAde sampling call.

    Attributes:
        sequence_tokens: Sampled canonical token IDs with shape ``(num_samples, num_residues)``.
        logits: Autoregressive residue logits with shape ``(num_samples, num_residues, len(TOKENS))`` in canonical
            token order.
    """

    sequence_tokens: Tensor
    logits: Tensor

    @property
    def log_probabilities(self) -> Tensor:
        r"""Log-softmax values aligned with ``logits``."""
        return self.logits.log_softmax(dim=-1)
