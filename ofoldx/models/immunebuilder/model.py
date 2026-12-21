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

r"""PyTorch ImmuneBuilder model."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import field
from typing import Any, cast

import torch
from danling.tensors import NestedTensor
from tensordict import tensorclass
from torch import Tensor, nn

from ...data import residue_constants
from ...functions.attention import projected_attention
from ...functions.backend import resolve_config_backend
from ...functions.geometry import (
    apply_inverse_rigid_transform,
    apply_rigid_transform,
    frames_to_atom14_positions,
    rotation_from_two_vectors,
    smoothed_vector_norm,
    torsion_angles_to_frames,
    unit_quaternion_to_rotation,
)
from ...modules.feedforward import FeedForward
from ...modules.normalization import LayerNorm
from ..base import Model
from ..tensors import TensorCollection
from .config import (
    ABodyBuilder2Config,
    ImmuneBuilderConfig,
    NanoBodyBuilder2Config,
    TCRBuilder2Config,
    TCRBuilder2PlusConfig,
)


class ImmuneBuilderModel(Model):
    r"""
    Predict immune-receptor all-atom structures with ImmuneBuilder.

    ``forward`` accepts [`ImmuneBuilderInput`][] and returns [`ImmuneBuilderOutput`][].
    ``sample`` returns [`ImmuneBuilderOutput`][] in evaluation mode.
    [`ImmuneBuilderPipeline`][ofoldx.models.immunebuilder.ImmuneBuilderPipeline] prepares inputs and
    decodes ensemble predictions into public results.

    Args:
        config: Model architecture and inference configuration.

    Notes:
        Dense inputs have shapes ``(B, N, 74)`` and ``(B, N)`` and return ensemble coordinates with shape
        ``(B, M, N, 14, 3)``, where ``M`` is the number of ensemble members, ``B`` is the batch size, and ``N`` is
        the number of residues. Nested batches carry ``danling.tensors.NestedTensor`` fields with
        ``ragged_dims=(0,)`` and ``batch_first=True``.

        Nested predictions return batch-leading ensemble coordinates with per-target elements
        ``(M, N_i, 14, 3)`` and ``ragged_dims=(1,)``. Missing atom slots are NaN in the coordinate
        tensor and are excluded during coordinate decoding.

    Examples:
        >>> import torch
        >>> from ofoldx.models.immunebuilder import ImmuneBuilderConfig, ImmuneBuilderModel
        >>> with torch.device("meta"):
        ...     model = ImmuneBuilderModel(ImmuneBuilderConfig())
        >>> model.training
        True
    """

    config_class = ImmuneBuilderConfig
    config: ImmuneBuilderConfig

    def __init__(self, config: ImmuneBuilderConfig | None = None) -> None:
        config = self.config_class() if config is None else config
        config.validate()
        super().__init__(config)
        structure = config.structure_module
        assert config.embedding_sizes is not None
        self.members = nn.ModuleList(
            [
                ImmuneBuilderModule(
                    input_size=structure.input_size,
                    hidden_size=hidden_size,
                    num_blocks=structure.num_blocks,
                    relative_position_size=structure.relative_position_size,
                    num_attention_heads=structure.num_attention_heads,
                    head_size=structure.head_size,
                    num_query_points=structure.num_query_points,
                    num_value_points=structure.num_value_points,
                    dropout=structure.dropout,
                    backend=self.backend,
                )
                for hidden_size in config.embedding_sizes
            ]
        )
        self.post_init()

    def initialize_parameters(self) -> None:
        r"""Apply zero-initialization to output projections."""
        if any(parameter.is_meta for parameter in self.parameters()):
            return
        with torch.no_grad():
            for member in self.members:
                assert isinstance(member, ImmuneBuilderModule)
                for block in member.blocks:
                    assert isinstance(block, ImmuneBuilderBlock)
                    for projection in (
                        block.attention.output_projection,
                        block.transition.output_projection,
                        block.torsion_head.first_residual.output_projection,
                        block.torsion_head.second_residual.output_projection,
                    ):
                        projection.weight.zero_()
                        if projection.bias is not None:
                            projection.bias.zero_()

    def forward(
        self,
        input: ImmuneBuilderInput | Mapping[str, Any],
    ) -> ImmuneBuilderOutput:
        r"""
        Predict atom14 coordinates for every ensemble member.

        Args:
            input: ``ImmuneBuilderInput`` or a mapping with ``node_features`` and ``residue_types``.
                Both fields must be dense tensors or both must be ``NestedTensor`` fields with matching residue
                lengths.

        Returns:
            Batch-leading ensemble coordinates with shape ``(B, M, N, 14, 3)`` dense or nested with per-target
            elements ``(M, N_i, 14, 3)``.
        """
        if isinstance(input, Mapping):
            normalized = ImmuneBuilderInput(  # type: ignore[call-arg]
                node_features=input["node_features"],
                residue_types=input["residue_types"],
            )
        else:
            normalized = input
        member_coordinates: list[Tensor] = []
        for member in self.members:
            atoms, _ = member(normalized.node_features, normalized.residue_types)
            member_coordinates.append(atoms)
        coordinates = torch.stack(member_coordinates, dim=1)
        batch_size = int(coordinates.shape[0])
        return ImmuneBuilderOutput(coordinates=coordinates, batch_size=[batch_size])

    @torch.no_grad()
    def sample(
        self,
        input: ImmuneBuilderInput | Mapping[str, Any],
    ) -> ImmuneBuilderOutput:
        r"""
        Predict structures in evaluation mode.

        Args:
            input: ``ImmuneBuilderInput`` or a mapping with ``node_features`` and ``residue_types``.

        Returns:
            Batch-leading ensemble coordinates in the same dense or nested layout as ``forward``.
        """
        was_training = self.training
        self.eval()
        try:
            return self.forward(input)
        finally:
            self.train(was_training)


class ABodyBuilder2Model(ImmuneBuilderModel):
    r"""ABodyBuilder2 antibody ensemble model."""

    config_class = ABodyBuilder2Config


class NanoBodyBuilder2Model(ImmuneBuilderModel):
    r"""NanoBodyBuilder2 nanobody ensemble model."""

    config_class = NanoBodyBuilder2Config


class TCRBuilder2Model(ImmuneBuilderModel):
    r"""TCRBuilder2 ensemble model with original weights."""

    config_class = TCRBuilder2Config


class TCRBuilder2PlusModel(ImmuneBuilderModel):
    r"""TCRBuilder2+ ensemble model."""

    config_class = TCRBuilder2PlusConfig


class ImmuneBuilderModule(nn.Module):
    r"""One ImmuneBuilder ensemble member."""

    default_frames: Tensor
    atom14_positions: Tensor
    atom14_mask: Tensor
    atom14_to_rigid_group: Tensor
    _gradient_checkpointing_func: Callable[..., tuple[Tensor, Tensor, Tensor]]

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_blocks: int,
        relative_position_size: int,
        num_attention_heads: int,
        head_size: int,
        num_query_points: int,
        num_value_points: int,
        dropout: float,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_blocks = num_blocks
        self.relative_position_size = relative_position_size
        self.node_projection = nn.Linear(input_size, hidden_size)
        self.edge_projection = nn.Linear(2 * relative_position_size + 1, hidden_size - 1)
        self.blocks = nn.ModuleList(
            [
                ImmuneBuilderBlock(
                    hidden_size=hidden_size,
                    num_attention_heads=num_attention_heads,
                    head_size=head_size,
                    num_query_points=num_query_points,
                    num_value_points=num_value_points,
                    dropout=dropout,
                    backend=backend,
                )
                for _ in range(num_blocks)
            ]
        )
        self.gradient_checkpointing = False
        geometry_tables = _build_geometry_tables()
        with torch.device("cpu"):
            self.register_buffer("default_frames", geometry_tables["default_frames"].clone(), persistent=False)
            self.register_buffer("atom14_positions", geometry_tables["atom14_positions"].clone(), persistent=False)
            self.register_buffer("atom14_mask", geometry_tables["atom14_mask"].clone(), persistent=False)
            self.register_buffer(
                "atom14_to_rigid_group", geometry_tables["atom14_to_rigid_group"].clone(), persistent=False
            )

    def forward(self, node_features: Tensor, residue_types: Tensor) -> tuple[Tensor, Tensor]:
        r"""
        Predict 14-slot all-atom coordinates and updated node representations for a dense or nested batch.

        Args:
            node_features: Precomputed node features with shape ``(B, N, input_size)`` dense or as a
                ``NestedTensor`` with per-target elements ``(N_i, input_size)``.
            residue_types: Canonical token IDs with shape ``(B, N)`` dense or as a ``NestedTensor`` with per-target
                elements ``(N_i,)``.

        Returns:
            All-atom coordinates with shape ``(B, N, 14, 3)`` dense or nested per-target ``(N_i, 14, 3)`` elements,
            and updated node features with shape ``(B, N, hidden_size)`` dense or nested per-target
            ``(N_i, hidden_size)`` elements.
        """
        device = node_features.device
        dtype = node_features.dtype
        rotation: Tensor
        translation: Tensor
        residue_index: Tensor
        if isinstance(node_features, NestedTensor):
            token_count = node_features.values().shape[0]
            rotation = cast(
                Tensor,
                node_features.packed_with_static_tail(
                    torch.eye(3, dtype=node_features.dtype, device=device).expand(token_count, 3, 3).clone()
                ),
            )
            translation = cast(
                Tensor,
                node_features.packed_with_static_tail(
                    torch.zeros((token_count, 3), dtype=node_features.dtype, device=device)
                ),
            )
        else:
            rotation = (
                torch.eye(3, dtype=node_features.dtype, device=device).expand(*node_features.shape[:2], 3, 3).clone()
            )
            translation = torch.zeros((*node_features.shape[:2], 3), dtype=node_features.dtype, device=device)
        if isinstance(residue_types, NestedTensor):
            total = residue_types.values().shape[0]
            offsets = residue_types.ragged_level_offsets(0).to(device=residue_types.device)
            lengths = offsets[1:] - offsets[:-1]
            index = torch.arange(total, device=residue_types.device) - torch.repeat_interleave(offsets[:-1], lengths)
            residue_index = cast(Tensor, residue_types.packed_with_static_tail(index))
        else:
            residue_index = torch.arange(residue_types.shape[1], device=residue_types.device).expand(
                residue_types.shape[0], -1
            )
        relative_positions = (residue_index.unsqueeze(-2) - residue_index.unsqueeze(-1)).clamp(
            min=-self.relative_position_size, max=self.relative_position_size
        )
        relative_positions = relative_positions + self.relative_position_size
        relative_position_embeddings = (
            relative_positions.unsqueeze(-1) == torch.arange(2 * self.relative_position_size + 1, device=device)
        ).to(dtype=dtype)
        relative_position_embeddings = self.edge_projection(relative_position_embeddings)
        node_states = self.node_projection(node_features)
        checkpoint_blocks = self.training and torch.is_grad_enabled() and self.gradient_checkpointing
        for block in self.blocks:
            edge_distance = smoothed_vector_norm(
                translation.unsqueeze(-2) - translation.unsqueeze(-3),
                eps=1e-8,
                keepdim=True,
                backend=self.backend,
            )
            edge_features = torch.cat([edge_distance, relative_position_embeddings], dim=-1)
            if checkpoint_blocks:
                node_states, rotation, translation = self._gradient_checkpointing_func(
                    block.__call__, node_states, edge_features, rotation, translation
                )
            else:
                node_states, rotation, translation = block(node_states, edge_features, rotation, translation)
        final_block = cast(ImmuneBuilderBlock, self.blocks[-1])
        torsions, _ = final_block.torsion_head(self.node_projection(node_features), node_states)
        ones = torch.ones_like(torsions[..., :1, 0])
        zeros = torch.zeros_like(ones)
        default_angle = torch.stack((zeros, ones), dim=-1)
        chi_angles = torch.stack((-torsions[..., 1], torsions[..., 0]), dim=-1)
        torsion_angles = torch.cat((default_angle, default_angle, chi_angles), dim=-2)
        default_frames = _index_token_table(self.default_frames, residue_types, dtype=dtype)
        atom_positions = _index_token_table(self.atom14_positions, residue_types, dtype=dtype)
        atom_mask = _index_token_table(self.atom14_mask, residue_types)
        atom_to_group = _index_token_table(self.atom14_to_rigid_group, residue_types)
        frame_rotations, frame_translations = torsion_angles_to_frames(
            rotation,
            translation,
            torsion_angles,
            default_frames=default_frames,
        )
        all_atoms = frames_to_atom14_positions(
            frame_rotations,
            frame_translations,
            atom14_to_rigid_group=atom_to_group,
            atom14_rigid_group_positions=atom_positions,
            atom14_mask=atom_mask,
        )
        all_atoms = torch.where(atom_mask.unsqueeze(-1), all_atoms, torch.full_like(all_atoms, float("nan")))
        difference = all_atoms.unsqueeze(2).unsqueeze(4) - all_atoms.unsqueeze(1).unsqueeze(3)
        atom_distances = torch.linalg.vector_norm(difference, dim=-1)
        atom_distances = torch.where(
            torch.isnan(atom_distances) | (atom_distances == 0.0), torch.full_like(atom_distances, 10.0), atom_distances
        )
        nearest_atom_distance = atom_distances.min(dim=-1).values.min(dim=-1).values.min(dim=-1).values
        slots = torch.arange(14, device=device) >= 5
        clash_mask = (nearest_atom_distance.unsqueeze(-1) < 0.2) & slots
        all_atoms = torch.where(clash_mask.unsqueeze(-1), torch.full_like(all_atoms, float("nan")), all_atoms)
        return all_atoms, node_states


class ImmuneBuilderBlock(nn.Module):
    r"""One invariant-point-attention structure update block."""

    def __init__(
        self,
        *,
        hidden_size: int,
        num_attention_heads: int,
        head_size: int,
        num_query_points: int,
        num_value_points: int,
        dropout: float,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.attention = ImmuneBuilderInvariantPointAttention(
            hidden_size=hidden_size,
            edge_size=hidden_size,
            num_attention_heads=num_attention_heads,
            head_size=head_size,
            num_query_points=num_query_points,
            num_value_points=num_value_points,
            backend=backend,
        )
        self.attention_dropout = nn.Dropout(dropout)
        self.attention_norm = LayerNorm(hidden_size, backend=backend)
        self.transition = FeedForward(
            hidden_size,
            2 * hidden_size,
            hidden_size,
            num_hidden_layers=2,
            dropout=0.0,
            activation="relu",
            norm=nn.Identity,
        )
        self.transition_dropout = nn.Dropout(dropout)
        self.transition_norm = LayerNorm(hidden_size, backend=backend)
        self.torsion_head = ImmuneBuilderTorsionHead(hidden_size)
        self.backbone_update = ImmuneBuilderBackboneUpdate(hidden_size)

    def forward(
        self,
        node_features: Tensor,
        edge_features: Tensor,
        rotation: Tensor,
        translation: Tensor,
        update_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        attended = self.attention(node_features, edge_features, rotation, translation)
        node_features = self.attention_norm(self.attention_dropout(attended))
        node_features = node_features + self.transition(node_features)
        node_features = self.transition_norm(self.transition_dropout(node_features))
        update_rotation, update_translation = self.backbone_update(node_features, update_mask)
        new_rotation = torch.matmul(rotation, update_rotation)
        new_translation = apply_rigid_transform(update_translation.unsqueeze(-2), rotation, translation).squeeze(-2)
        return node_features, new_rotation, new_translation


class ImmuneBuilderInvariantPointAttention(nn.Module):
    r"""Invariant point attention over node, edge, and rigid-frame vector features."""

    def __init__(
        self,
        *,
        hidden_size: int,
        edge_size: int,
        num_attention_heads: int,
        head_size: int,
        num_query_points: int,
        num_value_points: int,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.num_attention_heads = num_attention_heads
        self.head_size = head_size
        self.num_query_points = num_query_points
        self.num_value_points = num_value_points
        scalar_inner_size = num_attention_heads * head_size
        point_query_key_size = 3 * num_query_points * num_attention_heads
        point_value_size = 3 * num_value_points * num_attention_heads
        output_input_size = (
            num_attention_heads * edge_size
            + num_attention_heads * head_size
            + num_attention_heads * num_value_points * 4
        )
        point_weight_init = torch.log(torch.exp(torch.full((num_attention_heads,), 1.0)) - 1.0)
        self.trainable_point_weights = nn.Parameter(point_weight_init)
        self.scalar_qkv_projection = nn.Linear(hidden_size, 3 * scalar_inner_size, bias=False)
        self.point_qk_projection = nn.Linear(hidden_size, 2 * point_query_key_size, bias=False)
        self.point_value_projection = nn.Linear(hidden_size, point_value_size, bias=False)
        self.edge_bias_projection = nn.Linear(edge_size, num_attention_heads, bias=False)
        self.output_projection = nn.Linear(output_input_size, hidden_size)

    def forward(
        self,
        node_features: Tensor,
        edge_features: Tensor,
        rotation: Tensor,
        translation: Tensor,
    ) -> Tensor:
        heads = self.num_attention_heads
        head_size = self.head_size
        scalar_qkv = self.scalar_qkv_projection(node_features).chunk(3, dim=-1)
        query_scalar, key_scalar, value_scalar = (
            chunk.reshape(*chunk.shape[:-1], heads, head_size).transpose(-3, -2) for chunk in scalar_qkv
        )
        edge_bias = self.edge_bias_projection(edge_features).permute(0, 3, 1, 2)
        point_scale = (2 / self.num_query_points) ** (1 / 2) / 6
        query_key_points = self.point_qk_projection(node_features).chunk(2, dim=-1)
        query_points, key_points = (
            value.reshape(*value.shape[:-1], heads, self.num_query_points, 3).transpose(-4, -3)
            for value in query_key_points
        )
        rotation_heads = rotation.unsqueeze(1)
        translation_heads = translation.unsqueeze(1)
        global_key_points = apply_rigid_transform(key_points, rotation_heads, translation_heads)
        global_query_points = apply_rigid_transform(query_points, rotation_heads, translation_heads)
        point_distance_bias = (
            point_scale
            * smoothed_vector_norm(
                global_query_points.unsqueeze(3) - global_key_points.unsqueeze(2),
                eps=1e-8,
                backend=self.backend,
            ).sum(-1)
            * self.trainable_point_weights.view(1, heads, 1, 1)
        )
        bias_scale = 3.0 ** (-0.5)
        bias = (edge_bias - point_distance_bias) * bias_scale
        scale = bias_scale * head_size ** (-0.5)
        value_points = (
            self.point_value_projection(node_features)
            .reshape(*node_features.shape[:-1], heads, self.num_value_points, 3)
            .transpose(-4, -3)
        )
        global_value_points = apply_rigid_transform(value_points, rotation_heads, translation_heads)
        attended, attention = projected_attention(
            query_scalar,
            key_scalar,
            torch.cat((value_scalar, global_value_points.flatten(-2)), dim=-1),
            biases=(bias,),
            attention_mask=None,
            dropout_p=0.0,
            scale=scale,
            backend=self.backend,
            return_weights=True,
        )
        scalar_node_output = attended[..., :head_size].transpose(-3, -2)
        attended_global_points = attended[..., head_size:].reshape(*attended.shape[:-1], self.num_value_points, 3)
        output_points = apply_inverse_rigid_transform(attended_global_points, rotation_heads, translation_heads)
        point_output = torch.stack(
            [
                smoothed_vector_norm(output_points, eps=1e-8, backend=self.backend),
                output_points[..., 0],
                output_points[..., 1],
                output_points[..., 2],
            ],
            dim=-1,
        )
        edge_output = torch.einsum(
            "bhij,bijd->bihd",
            attention.to(dtype=edge_features.dtype),
            edge_features,
        )
        combined = torch.cat(
            [
                edge_output.flatten(-2),
                scalar_node_output.flatten(-2),
                point_output.permute(0, 2, 1, 3, 4).flatten(-3),
            ],
            dim=-1,
        )
        return node_features + self.output_projection(combined)


class ImmuneBuilderBackboneUpdate(nn.Module):
    r"""Predict a rigid update from each residue representation."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.update_projection = nn.Linear(hidden_size, 6)

    def forward(self, node_features: Tensor, update_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        rotation, translation = self.update_projection(node_features).chunk(2, dim=-1)
        if update_mask is not None:
            mask = update_mask.unsqueeze(-1)
            rotation = mask * rotation
            translation = mask * translation
        norm = (1 + rotation.pow(2).sum(-1, keepdim=True)).pow(1 / 2)
        b, c, d = (rotation / norm).chunk(3, dim=-1)
        a = 1 / norm
        quaternion = torch.cat((a, b, c, d), dim=-1)
        return unit_quaternion_to_rotation(quaternion), translation


class ImmuneBuilderTorsionHead(nn.Module):
    r"""Predict normalized torsion vectors for the psi and four side-chain torsion frames."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.first_residual = FeedForward(
            2 * hidden_size,
            2 * hidden_size,
            2 * hidden_size,
            num_hidden_layers=2,
            dropout=0.0,
            activation="relu",
            norm=nn.Identity,
        )
        self.second_residual = FeedForward(
            2 * hidden_size,
            2 * hidden_size,
            2 * hidden_size,
            num_hidden_layers=2,
            dropout=0.0,
            activation="relu",
            norm=nn.Identity,
        )
        self.activation = nn.ReLU()
        self.output_projection = nn.Linear(2 * hidden_size, 10)

    def forward(self, node_initial: Tensor, node: Tensor) -> tuple[Tensor, Tensor]:
        r"""Predict torsion vectors from initial and updated node representations."""
        full_features = torch.cat([node_initial, node], dim=-1)
        full_features = full_features + self.first_residual(full_features)
        full_features = full_features + self.second_residual(full_features)
        torsions = self.output_projection(self.activation(full_features))
        torsions = torsions.reshape(*full_features.shape[:-1], 5, 2)
        norm = torch.norm(torsions, dim=-1, keepdim=True)
        return torsions / norm, norm


def _index_token_table(table: Tensor, residue_types: Tensor, *, dtype: torch.dtype | None = None) -> Tensor:
    r"""Gather a canonical token-indexed geometry table for dense or nested residue types."""
    if dtype is None:
        table = table.to(device=residue_types.device)
    else:
        table = table.to(device=residue_types.device, dtype=dtype)
    if isinstance(residue_types, NestedTensor):
        return residue_types.packed_with_static_tail(table[residue_types.values()])
    return table[residue_types]


def _build_geometry_tables() -> dict[str, Tensor]:
    r"""
    Build the non-persistent lookup tensors used by atom reconstruction from shared residue constants.

    Tables are indexed by canonical token ID and exposed in the shared atom14 slot order. Two documented
    ImmuneBuilder conventions preserve the original side-chain placement: torsion groups use the x/z-reflected
    local basis, and tryptophan/tyrosine local coordinates use the z-reflected original table layout.
    """
    with torch.device("cpu"):
        shared_frames = torch.tensor(residue_constants.AMINO_ACID_RIGID_GROUP_DEFAULT_FRAME)
        shared_positions = torch.tensor(residue_constants.AMINO_ACID_ATOM14_RIGID_GROUP_POSITIONS)
        shared_groups = torch.tensor(residue_constants.AMINO_ACID_ATOM14_TO_RIGID_GROUP, dtype=torch.long)
        shared_mask = torch.tensor(residue_constants.AMINO_ACID_ATOM14_MASK, dtype=torch.bool)
        token_rows = torch.tensor(residue_constants.AMINO_ACID_TYPE_BY_TOKEN, dtype=torch.long)
        basis = torch.diag(torch.tensor((-1.0, 1.0, -1.0)))
        reflected = torch.diag(torch.tensor((-1.0, 1.0, 1.0)))
        local_positions = torch.zeros_like(shared_positions)
        for row, letter in enumerate(residue_constants.AMINO_ACID_ONE_LETTER_CODES):
            transform = reflected if letter in {"W", "Y"} else basis
            for slot in range(shared_positions.shape[1]):
                if not bool(shared_mask[row, slot]):
                    continue
                group = int(shared_groups[row, slot])
                position = shared_positions[row, slot]
                local_positions[row, slot] = transform @ position if group >= 3 else position
        local_frames = shared_frames.clone()
        for row in range(len(residue_constants.AMINO_ACID_ONE_LETTER_CODES)):
            frame = shared_frames[row]
            local_frames[row, 3, :3, :3] = basis
            local_frames[row, 3, :3, 3] = frame[3, :3, 3]
            for group in range(4, shared_frames.shape[1]):
                if not bool(torch.any(frame[group, :3, :3])):
                    continue
                center = frame[group, :3, 3] if group == 4 else basis @ frame[group, :3, 3]
                vector = center.unsqueeze(0)
                x, y, z = vector.unbind(dim=-1)
                norm = (x * x + y * y + z * z + 1e-16).sqrt()
                a, b, c = z / norm, y / norm, -x / norm
                k = (1 - c) / (a * a + b * b + 1e-8)
                xy_axis = torch.stack((b, 1 - k * b * b, -k * a * b), dim=-1)
                local_frames[row, group, :3, :3] = rotation_from_two_vectors(vector, xy_axis, eps=1e-16)[0] @ basis
                local_frames[row, group, :3, 3] = center
                local_frames[row, group, 3, :] = torch.tensor((0.0, 0.0, 0.0, 1.0))
        return {
            "default_frames": local_frames[token_rows],
            "atom14_positions": local_positions[token_rows],
            "atom14_mask": shared_mask[token_rows],
            "atom14_to_rigid_group": shared_groups[token_rows],
        }


@tensorclass
class ImmuneBuilderInput:
    r"""
    Input tensors for the ImmuneBuilder ensemble.

    Attributes:
        node_features: Canonical residue features with shape ``(B, N, 74)``: the 72 canonical ``TOKENS``
            one-hot classes and two chain-region one-hot classes. Nested batches use ``ragged_dims=(0,)`` with
            per-target elements ``(N_i, 74)``.
        residue_types: Canonical token IDs from ``TOKENS`` / ``TOKEN_INDEX`` with shape ``(B, N)``. Nested
            batches use ``ragged_dims=(0,)`` with per-target elements ``(N_i,)``.
    """

    node_features: Tensor = field(metadata={"ragged_dims": (0,)})
    residue_types: Tensor = field(metadata={"ragged_dims": (0,)})


class ImmuneBuilderOutput(TensorCollection):
    r"""
    Predictions from one ImmuneBuilder forward pass.

    Attributes:
        coordinates: Batch-leading per-member 14-slot atom coordinates with shape ``(B, M, N, 14, 3)`` for dense
            inputs, or a batch-leading ``NestedTensor`` with per-target elements ``(M, N_i, 14, 3)`` and
            ``ragged_dims=(1,)`` for nested inputs. Slots follow the shared OFoldX atom14 order ``N, CA, C, O, CB,
            ...`` from ``residue_constants``; missing atoms are NaN.
    """

    coordinates: Tensor


@tensorclass
class ImmuneBuilderStructureTarget:
    r"""
    Ground-truth atom14 supervision aligned to an ImmuneBuilder residue axis.

    Attributes:
        atom14_positions: Target atom14 coordinates with shape ``(B, N, 14, 3)`` in angstroms.
        atom14_mask: Observed target atom14 mask with shape ``(B, N, 14)``.
        residue_type_ids: Geometry-table residue indices (0..20) with shape ``(B, N)``.
        residue_mask: Valid-residue mask with shape ``(B, N)``.
        chain_index: Zero-based chain index per residue with shape ``(B, N)``.
    """

    atom14_positions: Tensor = field(metadata={"ragged_dims": (0,)})
    atom14_mask: Tensor = field(metadata={"ragged_dims": (0,)})
    residue_type_ids: Tensor = field(metadata={"ragged_dims": (0,)})
    residue_mask: Tensor = field(metadata={"ragged_dims": (0,)})
    chain_index: Tensor = field(metadata={"ragged_dims": (0,)})
