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

r"""PyTorch RoseTTAFold2 model."""

from __future__ import annotations

import math
import operator
from collections.abc import Callable
from dataclasses import field
from functools import cache, partial
from inspect import get_annotations
from typing import Any, NamedTuple, cast

import numpy as np
import torch
import torch.nn as nn
from danling.tensors import NestedTensor
from tensordict import tensorclass
from torch import Tensor, einsum
from torch.nn import functional as F

from ...chemistry.profile import aa2long, aa2longalt, aa2num, canonical_protein_chemistry_rows, ideal_coords, torsions
from ...data.tokenization import TOKENS
from ...errors import RequestRef, fail
from ...functions.attention import projected_attention
from ...functions.backend import resolve_config_backend
from ...functions.batch import flatten_batch, unflatten_batch
from ...functions.chemistry import angle_features, dihedral_features, make_frame
from ...functions.geometry import pairwise_distance
from ...functions.kinematics.protein import normalize_quaternions, quaternions_to_rotations
from ...functions.neighbors import make_topk_graph
from ...functions.radial import gaussian_radial_basis, uniform_radial_basis
from ...functions.residue.protein import build_all_atom, get_cb, resolve_source_sequence, rigid_from_3_points
from ...functions.symmetry import point_group_rotations, update_symmetric_rotations, update_symmetry_subunits
from ...metrics import plddt_from_logits
from ...modules.attention.axial import Attention as SharedAttention
from ...modules.attention.axial import AxialMsaColumnAttention as SharedMsaColumnAttention
from ...modules.attention.axial import AxialMsaColumnGlobalAttention as SharedMsaColumnGlobalAttention
from ...modules.attention.axial import AxialMsaRowAttentionWithBias as SharedMsaRowAttentionWithBias
from ...modules.attention.axial import AxialTransition, BiasedAxialAttention
from ...modules.attention.axial import SequenceWeight as SharedSequenceWeight
from ...modules.dropout import AxialDropout
from ...modules.feedforward import FeedForward
from ...modules.init import lecun_normal_
from ...modules.normalization import LayerNorm
from ...modules.pair import LengthNormalizedTriangleMultiplication
from ...modules.se3 import Se3Transformer
from ..base import Model
from ..tensors import TensorCollection
from .config import (
    RosettaFold2Config,
    RosettaFold2Se3Config,
    clustered_msa_feature_size,
    extra_msa_feature_size,
)


class RosettaFold2Model(Model):
    r"""
    Predict protein structures with RoseTTAFold2.

    Training ``forward`` accepts [`RosettaFold2Input`][] and [`RosettaFold2StructureTarget`][].
    It returns [`RosettaFold2Output`][].
    Sampling returns predictions from one or more recycling passes.
    [`RosettaFold2Pipeline`][ofoldx.models.rosettafold2.RosettaFold2Pipeline] prepares inputs and
    decodes predictions into public results.

    Args:
        config: Model architecture and inference configuration.

    Notes:
        The model runs a single native dense or ragged forward path. Ragged batches use
        ``NestedTensor`` fields over the batch axis; dense batches are evaluated on the
        caller-supplied tensor shapes. Nested inputs return nested token- and pair-indexed
        predictions while ``binder_probability`` remains dense ``(B, 1)``.
        Initial coordinates come from observed target atoms or shared reference conformers;
        after each recycle all-atom coordinates are rebuilt from the predicted backbone and
        torsion predictions before the next pass.

    Examples:
        >>> import torch
        >>> from ofoldx.models.rosettafold2 import RosettaFold2Config, RosettaFold2Model
        >>> with torch.device("meta"):
        ...     model = RosettaFold2Model(RosettaFold2Config())
        >>> model.training
        True
    """

    config_class = RosettaFold2Config
    config: RosettaFold2Config

    def __init__(self, config: RosettaFold2Config | None = None) -> None:
        config = self.config_class() if config is None else config
        config.validate()
        super().__init__(config)
        state_size = config.state_size
        self.radial_size = config.radial_size
        self.input_embeddings = RosettaFold2InputEmbeddings(
            msa_size=config.msa_size,
            extra_msa_size=config.extra_msa_size,
            pair_size=config.pair_size,
            state_size=state_size,
            vocab_size=len(TOKENS),
            clustered_feature_size=clustered_msa_feature_size(),
            extra_feature_size=extra_msa_feature_size(),
            relative_position_range=config.relative_position_range,
        )
        self.recycling = RosettaFold2Recycling(
            msa_size=config.msa_size,
            pair_size=config.pair_size,
            state_size=state_size,
            radial_size=config.radial_size,
        )
        self.template_embedding = RosettaFold2TemplateEmbedding(
            template_single_size=config.template_1d_channels,
            template_pair_size=config.template_2d_channels,
            template_torsion_size=config.template_torsion_channels,
            pair_size=config.pair_size,
            state_size=state_size,
            num_blocks=config.template_num_blocks,
            template_size=config.template_size,
            template_state_size=config.template_state_size,
            num_attention_heads=config.num_template_attention_heads,
            head_size=config.template_hidden_size,
            radial_size=config.radial_size,
            pair_gate_hidden_size=config.pair_gate_hidden_size,
            dropout=config.template_dropout,
            backend=self.backend,
        )
        self.trunk = RosettaFold2Trunk(
            num_extra_blocks=config.num_extra_blocks,
            num_main_blocks=config.num_main_blocks,
            num_refinement_blocks=config.num_refinement_blocks,
            msa_size=config.msa_size,
            extra_msa_size=config.extra_msa_size,
            pair_size=config.pair_size,
            head_size=config.hidden_size,
            extra_msa_attention_head_size=config.extra_msa_attention_head_size,
            num_msa_attention_heads=config.num_msa_attention_heads,
            num_pair_attention_heads=config.num_pair_attention_heads,
            radial_size=config.radial_size,
            pair_gate_hidden_size=config.pair_gate_hidden_size,
            torsion_hidden_size=config.torsion_hidden_size,
            num_torsions=config.num_torsions,
            relative_position_range=config.relative_position_range,
            block_neighbors=config.loader.block_neighbors,
            refiner_graph_neighbors=config.refinement_top_k,
            trunk_se3=config.se3,
            refiner_se3=config.refiner_se3,
            dropout=config.dropout,
            backend=self.backend,
        )
        self.coordinate_converter = RosettaFold2CoordinateConverter()
        self.masked_token_head = RosettaFold2MaskedTokenHead(config.msa_size)
        self.distogram_head = RosettaFold2DistogramHead(
            config.pair_size,
            num_distance_bins=config.num_distance_bins,
            num_omega_bins=config.num_omega_bins,
            num_theta_bins=config.num_theta_bins,
            num_phi_bins=config.num_phi_bins,
        )
        self.lddt_head = RosettaFold2LddtHead(state_size, config.lddt_hidden_size, config.num_plddt_bins)
        self.pae_head = RosettaFold2PaeHead(config.pair_size, num_pae_bins=config.num_pae_bins)
        self.binder_head = RosettaFold2PaeBinderHead(num_pae_bins=config.num_pae_bins)
        self.resolved_head = RosettaFold2ResolvedHead(config.msa_size, state_size)
        self.post_init()

    def initialize_parameters(self) -> None:
        r"""Initialize embeddings, recycling, template, trunk, and output-head parameters."""
        if any(parameter.is_meta for parameter in self.parameters()):
            return
        _initialize_parameters(self.input_embeddings)
        _initialize_parameters(self.recycling)
        _initialize_parameters(self.template_embedding)
        _initialize_parameters(self.trunk)
        _initialize_parameters(self.masked_token_head)
        _initialize_parameters(self.distogram_head)
        _initialize_parameters(self.lddt_head)
        _initialize_parameters(self.pae_head)
        _initialize_parameters(self.binder_head)
        _initialize_parameters(self.resolved_head)

    def forward(
        self,
        input: RosettaFold2Input,
        target: RosettaFold2StructureTarget | None = None,
        *,
        num_recycles: int | None = None,
        use_checkpoint: bool | None = None,
        return_raw: bool = False,
        generator: torch.Generator | None = None,
    ) -> RosettaFold2Output | tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        r"""
        Predict coordinates, frame updates, torsion predictions, and auxiliary logits.

        Args:
            input: Prepared RoseTTAFold2 input features. Ragged batches use ``NestedTensor``
                fields over the batch axis.
            target: Optional coordinate truth accepted for the OFoldX training interface.
            num_recycles: Number of recycle passes, including the final pass.
                ``None`` uses the configured default (four passes: initial plus three
                recycles).
            use_checkpoint: Whether to enable activation checkpointing inside repeated
                blocks. ``None`` selects the current training mode.
            return_raw: Return the raw recycled tensors
                ``(msa, pair, state, coordinates, torsion_predictions)`` of the last cycle
                instead of decoded outputs.

        Returns:
            Predicted output tensor collection, or the raw tuple when ``return_raw`` is true.

        Raises:
            InvalidRequestError: If ``num_recycles`` is not positive or input fields violate
                their declared domains.
        """
        del target, generator
        if not isinstance(input, RosettaFold2Input):
            fail("value_invalid", RequestRef("input", type(input).__name__), expected="RosettaFold2Input")
        num_recycles = self.config.num_recycles if num_recycles is None else operator.index(num_recycles)
        if num_recycles < 1:
            fail("value_invalid", RequestRef("num_recycles", str(num_recycles)))
        if use_checkpoint is None:
            use_checkpoint = self.training
        if not isinstance(input.clustered_msa_features, Tensor):
            fail("value_invalid", RequestRef("clustered_msa_features", type(input.clustered_msa_features).__name__))
        normalized = input
        previous_checkpointing = [
            getattr(module, "gradient_checkpointing", False)
            for module in self.modules()
            if hasattr(module, "gradient_checkpointing")
        ]
        if use_checkpoint:
            self.gradient_checkpointing_enable()
        elif any(previous_checkpointing):
            self.gradient_checkpointing_disable()
        try:
            initial_coordinates = normalized.initial_coordinates
            previous_msa_features = normalized.previous_msa_features
            previous_pair_features = normalized.previous_pair_features
            previous_state_features = normalized.previous_state_features
            recycle_coordinate_mask = normalized.recycle_coordinate_mask
            symmetry_subunit_map = normalized.symmetry_subunit_map
            best_output: RosettaFold2Output | None = None
            best_score: Tensor | None = None
            raw: tuple[Tensor, Tensor, Tensor, Tensor, Tensor] | None = None
            for cycle in range(num_recycles):
                result = self._run_cycle(
                    clustered_msa_features=self._feature_cycle(normalized.clustered_msa_features, cycle),
                    extra_msa_features=self._feature_cycle(normalized.extra_msa_features, cycle),
                    token_index=self._token_cycle(normalized.token_index, cycle),
                    unmasked_token_index=self._token_cycle(normalized.unmasked_token_index, cycle),
                    initial_coordinates=initial_coordinates,
                    residue_index=normalized.residue_index,
                    same_chain_indicator=normalized.same_chain_indicator,
                    template_1d_features=self._template_cycle(normalized.template_1d_features, cycle, 4),
                    template_2d_features=self._template_cycle(normalized.template_2d_features, cycle, 5),
                    template_torsion_features=self._template_cycle(normalized.template_torsion_features, cycle, 4),
                    template_coordinates=self._template_cycle(normalized.template_coordinates, cycle, 4),
                    template_pair_mask=self._template_cycle(normalized.template_pair_mask, cycle, 4),
                    previous_msa_features=previous_msa_features,
                    previous_pair_features=previous_pair_features,
                    previous_state_features=previous_state_features,
                    recycle_coordinate_mask=recycle_coordinate_mask,
                    symmetry_ids=normalized.symmetry_ids,
                    symmetry_subunit_map=symmetry_subunit_map,
                    symmetry_rotations=normalized.symmetry_rotations,
                    symmetry_metadata=normalized.symmetry_metadata,
                    return_raw=return_raw,
                )
                if return_raw:
                    raw = result  # type: ignore[assignment]
                    assert raw is not None
                    (
                        previous_msa_features,
                        previous_pair_features,
                        previous_state_features,
                        initial_coordinates,
                        _,
                    ) = raw
                    recycle_coordinate_mask = None
                    continue
                output, recycled = result  # type: ignore[misc]
                score = _target_scores(output.plddt)
                if best_output is None or best_score is None:
                    best_output = output
                    best_score = score
                else:
                    better = score >= best_score
                    if bool(better.any()):
                        best_output = _select_output(best_output, output, better)
                        best_score = torch.where(better, score, best_score)
                if cycle < num_recycles - 1:
                    previous_msa_features = recycled.msa_features
                    previous_pair_features = recycled.pair_features
                    previous_state_features = recycled.state_features
                    initial_coordinates = recycled.coordinates
                    if recycled.symmetry_subunit_map is not None:
                        symmetry_subunit_map = recycled.symmetry_subunit_map
                    recycle_coordinate_mask = None
            if return_raw:
                assert raw is not None
                return raw
            assert best_output is not None
            return best_output
        finally:
            modules = [module for module in self.modules() if hasattr(module, "gradient_checkpointing")]
            if len(modules) == len(previous_checkpointing):
                for module, flag in zip(modules, previous_checkpointing, strict=True):
                    setattr(module, "gradient_checkpointing", flag)  # noqa: B010

    @torch.inference_mode()
    def sample(
        self,
        input: RosettaFold2Input,
        *,
        num_recycles: int | None = None,
    ) -> RosettaFold2Output:
        r"""
        Predict a structure in evaluation mode.

        Args:
            input: Prepared input features.
            num_recycles: Number of recycle passes. ``None`` uses the configured default.

        Returns:
            Predicted output tensor collection.
        """
        was_training = self.training
        self.eval()
        try:
            output = self.forward(input, num_recycles=num_recycles)
            assert isinstance(output, RosettaFold2Output)
            return output
        finally:
            self.train(was_training)

    def _feature_cycle(self, value: Tensor, cycle: int) -> Tensor:
        r"""Select one cycling slice when a cycle axis is present; error if out of range."""
        if value.ndim == 5:
            if cycle >= value.shape[1]:
                fail("value_invalid", RequestRef("num_recycles", str(cycle + 1)), maximum=int(value.shape[1]))
            return value[:, cycle]
        return value

    def _token_cycle(self, value: Tensor, cycle: int) -> Tensor:
        r"""Select one query-sequence cycle slice when a cycle axis is present."""
        if value.ndim == 3:
            if cycle >= value.shape[1]:
                fail("value_invalid", RequestRef("num_recycles", str(cycle + 1)), maximum=int(value.shape[1]))
            return value[:, cycle]
        return value

    def _template_cycle(self, value: Tensor, cycle: int, base_ndim: int) -> Tensor:
        r"""Select one template cycle slice when a template cycle axis is present."""
        if value.ndim == base_ndim + 1:
            if cycle >= value.shape[1]:
                fail("value_invalid", RequestRef("num_recycles", str(cycle + 1)), maximum=int(value.shape[1]))
            return value[:, cycle]
        return value

    def _all_atom_coordinates(self, token_index: Tensor, coordinate_values: Tensor, torsion_angles: Tensor) -> Tensor:
        r"""Reconstruct all-atom coordinates for dense or packed ragged tokens."""
        if isinstance(token_index, NestedTensor):
            sequence = token_index.values().long()
            raw_coordinates = coordinate_values.values()
            alpha_values = torsion_angles.values()
            _, coordinates = self.coordinate_converter.compute_all_atom(
                sequence.unsqueeze(0),
                raw_coordinates.unsqueeze(0),
                alpha_values.unsqueeze(0),
                non_ideal=True,
                include_hydrogens=True,
            )
            return _restore_tokens(token_index, coordinates[0], 27, 3)
        _, coordinates = self.coordinate_converter.compute_all_atom(
            token_index,
            coordinate_values,
            torsion_angles,
            non_ideal=True,
            include_hydrogens=True,
        )
        return coordinates

    def _run_cycle(
        self,
        *,
        clustered_msa_features: Tensor,
        extra_msa_features: Tensor,
        token_index: Tensor,
        unmasked_token_index: Tensor,
        initial_coordinates: Tensor,
        residue_index: Tensor,
        same_chain_indicator: Tensor,
        template_1d_features: Tensor,
        template_2d_features: Tensor,
        template_torsion_features: Tensor,
        template_coordinates: Tensor,
        template_pair_mask: Tensor,
        previous_msa_features: Tensor | None,
        previous_pair_features: Tensor | None,
        previous_state_features: Tensor | None,
        recycle_coordinate_mask: Tensor | None,
        symmetry_ids: Tensor | None,
        symmetry_subunit_map: Tensor | None,
        symmetry_rotations: Tensor | None,
        symmetry_metadata: Any,
        return_raw: bool,
    ) -> RosettaFold2Output | tuple[Tensor, Tensor, Tensor, Tensor, Tensor] | tuple[RosettaFold2Output, _RecycleState]:
        r"""Run one complete recycling pass on dense or ragged batched tensors."""
        batch = _batch_size(clustered_msa_features)
        dtype = clustered_msa_features.dtype
        device = clustered_msa_features.device
        token_index = token_index.to(device=device, dtype=torch.long)
        unmasked_token_index = unmasked_token_index.to(device=device, dtype=torch.long)
        residue_index = residue_index.to(device=device, dtype=torch.long)
        same_chain_indicator = same_chain_indicator.to(device=device).bool()
        atom_coordinates = initial_coordinates.to(device=device, dtype=dtype)
        if symmetry_ids is not None:
            symmetry_ids = symmetry_ids.to(device=device, dtype=torch.long)
        if symmetry_subunit_map is not None:
            symmetry_subunit_map = symmetry_subunit_map.to(device=device, dtype=torch.long)
        if symmetry_rotations is not None:
            symmetry_rotations = symmetry_rotations.to(device=device, dtype=dtype)

        template_1d_features = template_1d_features.to(device=device, dtype=dtype)
        template_2d_features = template_2d_features.to(device=device, dtype=dtype)
        template_torsion_features = template_torsion_features.to(device=device, dtype=dtype)
        template_coordinates = template_coordinates.to(device=device, dtype=dtype)
        template_pair_mask = template_pair_mask.to(device=device, dtype=dtype)
        if recycle_coordinate_mask is not None:
            recycle_coordinate_mask = recycle_coordinate_mask.to(device=device, dtype=dtype)

        clustered_msa_features, extra_msa_features, pair, state = self.input_embeddings(
            clustered_msa_features,
            extra_msa_features,
            token_index,
            residue_index,
            cyclic=self.config.loader.cyclize,
        )
        clustered_msa_features = clustered_msa_features.to(dtype)
        extra_msa_features = extra_msa_features.to(dtype)
        pair = pair.to(dtype)
        state = state.to(dtype)

        if previous_msa_features is None:
            previous_msa_features = torch.zeros_like(clustered_msa_features[:, 0])
        if previous_pair_features is None:
            previous_pair_features = torch.zeros_like(pair)
        if previous_state_features is None:
            previous_state_features = torch.zeros_like(state)
        previous_msa_features = previous_msa_features.to(device=device, dtype=dtype)
        previous_pair_features = previous_pair_features.to(device=device, dtype=dtype)
        previous_state_features = previous_state_features.to(device=device, dtype=dtype)

        msa_recycle, pair_recycle, state_recycle = self.recycling(
            previous_msa_features,
            previous_pair_features,
            previous_state_features,
            atom_coordinates,
            recycle_coordinate_mask,
        )
        clustered_msa_features = clustered_msa_features.clone()
        clustered_msa_features[:, 0] = clustered_msa_features[:, 0] + msa_recycle.to(dtype)
        pair = pair + pair_recycle.to(dtype)
        state = state + state_recycle.to(dtype)

        if template_1d_features.shape[1] > 0:
            pair, state = self.template_embedding(
                template_1d_features,
                template_2d_features,
                template_torsion_features,
                template_coordinates,
                template_pair_mask,
                pair,
                state,
                template_pair_crop=self.config.loader.template_pair_subcrop,
            )

        msa, pair, rotations, translations, torsion_predictions, state, final_symmetry_subunit_map = self.trunk(
            unmasked_token_index,
            clustered_msa_features,
            extra_msa_features,
            pair,
            atom_coordinates[:, :, :3],
            state,
            residue_index,
            template_pair_crop=self.config.loader.template_pair_subcrop,
            low_vram=self.config.loader.low_vram,
            cyclic=self.config.loader.cyclize,
            symmetry_ids=symmetry_ids,
            symmetry_subunit_map=symmetry_subunit_map,
            symmetry_rotations=symmetry_rotations,
            symmetry_metadata=symmetry_metadata,
        )

        coordinates_relative = atom_coordinates - atom_coordinates[:, :, 1].unsqueeze(-2)
        final_coordinates = torch.einsum("blij,blaj->blai", rotations[:, -1], coordinates_relative) + translations[
            :, -1
        ].unsqueeze(-2)
        frame_updates = torch.einsum("bslij,blaj->bslai", rotations, coordinates_relative) + translations.unsqueeze(-2)
        final_backbone = final_coordinates[:, :, :3]
        all_atom_coordinates = self._all_atom_coordinates(
            unmasked_token_index,
            final_backbone,
            torsion_predictions[:, -1],
        )
        if return_raw:
            return msa[:, 0], pair, state, all_atom_coordinates, torsion_predictions[:, -1]

        masked_token_logits = self.masked_token_head(msa)
        distogram_logits, omega_logits, theta_logits, phi_logits = self.distogram_head(pair)
        plddt_logits = self.lddt_head(state)
        pae_logits = self.pae_head(pair)
        binder_probability = self.binder_head(pae_logits, same_chain_indicator)
        binder_probability = binder_probability.to(dtype=dtype)
        resolved_logits = self.resolved_head(msa[:, 0], state)
        output = RosettaFold2Output(
            coordinates=all_atom_coordinates,
            frame_updates=frame_updates,
            torsion_updates=torsion_predictions,
            masked_token_logits=masked_token_logits,
            distogram_logits=distogram_logits,
            omega_logits=omega_logits,
            theta_logits=theta_logits,
            phi_logits=phi_logits,
            pae_logits=pae_logits,
            binder_probability=binder_probability,
            plddt_logits=plddt_logits,
            resolved_logits=resolved_logits,
            msa=msa[:, 0],
            pair=pair,
            state=state,
            symmetry_subunit_map=(
                None
                if final_symmetry_subunit_map is None
                else final_symmetry_subunit_map.reshape(1, -1).expand(int(batch), -1).clone()
            ),
            batch_size=[int(batch)],
        )
        return output, _RecycleState(
            msa_features=msa[:, 0],
            pair_features=pair,
            state_features=state,
            coordinates=all_atom_coordinates,
            symmetry_subunit_map=final_symmetry_subunit_map,
        )


class RosettaFold2Trunk(nn.Module):
    r"""Run extra-MSA, seed-MSA, and structure-refinement stacks."""

    _gradient_checkpointing_func: Callable[..., Any]

    def __init__(
        self,
        *,
        num_extra_blocks: int,
        num_main_blocks: int,
        num_refinement_blocks: int,
        msa_size: int,
        extra_msa_size: int,
        pair_size: int,
        head_size: int,
        extra_msa_attention_head_size: int,
        num_msa_attention_heads: int,
        num_pair_attention_heads: int,
        radial_size: int,
        pair_gate_hidden_size: int,
        torsion_hidden_size: int,
        num_torsions: int,
        relative_position_range: int,
        block_neighbors: int,
        refiner_graph_neighbors: int,
        trunk_se3: RosettaFold2Se3Config,
        refiner_se3: RosettaFold2Se3Config,
        dropout: float,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.num_extra_blocks = num_extra_blocks
        self.num_main_blocks = num_main_blocks
        self.num_refinement_blocks = num_refinement_blocks
        self.block_neighbors = block_neighbors
        self.refiner_graph_neighbors = refiner_graph_neighbors
        self.backend = resolve_config_backend(backend)
        self.state_projection = nn.Linear(
            refiner_se3.output_scalar_size,
            trunk_se3.output_scalar_size,
        )
        self.extra_blocks = nn.ModuleList(
            RosettaFold2Block(
                msa_size=extra_msa_size,
                pair_size=pair_size,
                radial_size=radial_size,
                num_msa_attention_heads=num_msa_attention_heads,
                num_pair_attention_heads=num_pair_attention_heads,
                use_global_attention=True,
                head_size=head_size,
                msa_hidden_size=extra_msa_attention_head_size,
                pair_gate_hidden_size=pair_gate_hidden_size,
                relative_position_range=relative_position_range,
                torsion_hidden_size=torsion_hidden_size,
                num_torsions=num_torsions,
                dropout=dropout,
                se3_config=trunk_se3,
                backend=backend,
            )
            for _ in range(num_extra_blocks)
        )
        self.main_blocks = nn.ModuleList(
            RosettaFold2Block(
                msa_size=msa_size,
                pair_size=pair_size,
                radial_size=radial_size,
                num_msa_attention_heads=num_msa_attention_heads,
                num_pair_attention_heads=num_pair_attention_heads,
                use_global_attention=False,
                head_size=head_size,
                msa_hidden_size=head_size,
                pair_gate_hidden_size=pair_gate_hidden_size,
                relative_position_range=relative_position_range,
                torsion_hidden_size=torsion_hidden_size,
                num_torsions=num_torsions,
                dropout=dropout,
                se3_config=trunk_se3,
                backend=backend,
            )
            for _ in range(num_main_blocks)
        )
        self.refiner_state_projection = nn.Linear(
            trunk_se3.output_scalar_size,
            refiner_se3.output_scalar_size,
        )
        if num_refinement_blocks > 0:
            self.refiner = RosettaFold2StructureUpdate(
                msa_size=msa_size,
                pair_size=pair_size,
                state_size=refiner_se3.output_scalar_size,
                radial_size=radial_size,
                torsion_hidden_size=torsion_hidden_size,
                num_torsions=num_torsions,
                se3_config=refiner_se3,
                dropout=dropout,
                backend=backend,
            )
        self.gradient_checkpointing = False

    def forward(
        self,
        unmasked_token_index: Tensor,
        msa: Tensor,
        extra_msa_features: Tensor,
        pair: Tensor,
        atom_coordinates: Tensor,
        state: Tensor,
        residue_index: Tensor,
        *,
        template_pair_crop: int = -1,
        low_vram: bool = False,
        cyclic: bool = False,
        symmetry_ids: Tensor | None = None,
        symmetry_subunit_map: Tensor | None = None,
        symmetry_rotations: Tensor | None = None,
        symmetry_metadata: Any = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor | None]:
        r"""Run iterative track updates and refine rigid frames."""
        if isinstance(atom_coordinates, NestedTensor):
            token_count = atom_coordinates.values().shape[0]
            eye = torch.eye(3, device=atom_coordinates.device, dtype=atom_coordinates.dtype).expand(token_count, 3, 3)
            input_rotations = _restore_tokens(atom_coordinates, eye, 3, 3)
            total_length = (
                int(_token_lengths(atom_coordinates)[0].item()) if len(_token_lengths(atom_coordinates)) else 0
            )
        else:
            batch, length = atom_coordinates.shape[:2]
            total_length = length
            input_rotations = (
                torch.eye(3, device=atom_coordinates.device, dtype=atom_coordinates.dtype)
                .reshape(1, 1, 3, 3)
                .expand(batch, length, -1, -1)
            )
        initial_symmetry_subunit_map = None
        asymmetric_unit_length = total_length
        if symmetry_subunit_map is not None:
            asymmetric_unit_length = total_length // int(symmetry_subunit_map.shape[0])
            initial_symmetry_subunit_map = symmetry_subunit_map.clone()
        input_translations = atom_coordinates[:, :, 1].clone()
        coordinates_in = atom_coordinates - input_translations.unsqueeze(-2)
        state = self.state_projection(state)
        rotation_steps: list[Tensor] = []
        translation_steps: list[Tensor] = []
        torsion_steps: list[Tensor] = []
        checkpointed = self.gradient_checkpointing and self.training and torch.is_grad_enabled()

        for block in self.extra_blocks:
            input_rotations = input_rotations.detach()
            input_translations = input_translations.detach()
            coordinates = einsum("bnij,bnaj->bnai", input_rotations, coordinates_in) + input_translations.unsqueeze(-2)
            args = (
                extra_msa_features,
                pair,
                input_rotations,
                input_translations,
                coordinates,
                state,
                residue_index,
            )
            kwargs = {
                "top_k": self.block_neighbors,
                "crop": template_pair_crop,
                "low_vram": low_vram,
                "cyclic": cyclic,
                "symmetry_ids": symmetry_ids,
                "initial_symmetry_subunit_map": initial_symmetry_subunit_map,
                "symmetry_subunit_map": symmetry_subunit_map,
                "symmetry_rotations": symmetry_rotations,
                "symmetry_metadata": symmetry_metadata,
            }
            if checkpointed:
                extra_msa_features, pair, input_rotations, input_translations, state, torsion, symmetry_subunit_map = (
                    self._gradient_checkpointing_func(
                        partial(block.__call__, **kwargs),
                        *args,
                    )
                )
            else:
                extra_msa_features, pair, input_rotations, input_translations, state, torsion, symmetry_subunit_map = (
                    block(*args, **kwargs)
                )
            rotation_steps.append(input_rotations)
            translation_steps.append(input_translations)
            torsion_steps.append(torsion)

        for block in self.main_blocks:
            input_rotations = input_rotations.detach()
            input_translations = input_translations.detach()
            coordinates = einsum("bnij,bnaj->bnai", input_rotations, coordinates_in) + input_translations.unsqueeze(-2)
            args = (
                msa,
                pair,
                input_rotations,
                input_translations,
                coordinates,
                state,
                residue_index,
            )
            kwargs = {
                "top_k": self.block_neighbors,
                "crop": template_pair_crop,
                "low_vram": low_vram,
                "cyclic": cyclic,
                "symmetry_ids": symmetry_ids,
                "initial_symmetry_subunit_map": initial_symmetry_subunit_map,
                "symmetry_subunit_map": symmetry_subunit_map,
                "symmetry_rotations": symmetry_rotations,
                "symmetry_metadata": symmetry_metadata,
            }
            if checkpointed:
                msa, pair, input_rotations, input_translations, state, torsion, symmetry_subunit_map = (
                    self._gradient_checkpointing_func(
                        partial(block.__call__, **kwargs),
                        *args,
                    )
                )
            else:
                msa, pair, input_rotations, input_translations, state, torsion, symmetry_subunit_map = block(
                    *args, **kwargs
                )
            rotation_steps.append(input_rotations)
            translation_steps.append(input_translations)
            torsion_steps.append(torsion)

        state = self.refiner_state_projection(state)
        for _ in range(self.num_refinement_blocks):
            input_rotations = input_rotations.detach()
            input_translations = input_translations.detach()
            coordinates = einsum("bnij,bnaj->bnai", input_rotations, coordinates_in) + input_translations.unsqueeze(-2)
            refiner = self.refiner
            args = (msa, pair, input_rotations, input_translations, coordinates, state, residue_index)
            if checkpointed:
                input_rotations, input_translations, state, torsion = self._gradient_checkpointing_func(
                    partial(
                        refiner.__call__,
                        top_k=self.refiner_graph_neighbors,
                        cyclic=cyclic,
                    ),
                    *args,
                )
            else:
                input_rotations, input_translations, state, torsion = refiner(
                    *args,
                    top_k=self.refiner_graph_neighbors,
                    cyclic=cyclic,
                )
            if (
                initial_symmetry_subunit_map is not None
                and initial_symmetry_subunit_map.shape[0] > 1
                and symmetry_subunit_map is not None
                and symmetry_rotations is not None
            ):
                input_rotations, input_translations = update_symmetric_rotations(
                    input_rotations,
                    input_translations,
                    asymmetric_unit_length,
                    initial_symmetry_subunit_map,
                    symmetry_subunit_map,
                    symmetry_rotations,
                )
            rotation_steps.append(input_rotations)
            translation_steps.append(input_translations)
            torsion_steps.append(torsion)

        return (
            msa,
            pair,
            torch.stack(rotation_steps, dim=1),
            torch.stack(translation_steps, dim=1),
            torch.stack(torsion_steps, dim=1),
            state,
            symmetry_subunit_map,
        )


class RosettaFold2InputEmbeddings(nn.Module):
    r"""Embed the clustered MSA, extra MSA, query sequence, pair, and state tracks."""

    def __init__(
        self,
        *,
        msa_size: int,
        extra_msa_size: int,
        pair_size: int,
        state_size: int,
        vocab_size: int,
        clustered_feature_size: int,
        extra_feature_size: int,
        relative_position_range: int,
    ) -> None:
        super().__init__()
        self.latent_msa_projection = nn.Linear(clustered_feature_size, msa_size)
        self.latent_msa_query_embedding = nn.Embedding(vocab_size, msa_size)
        self.pair_left_embedding = nn.Embedding(vocab_size, pair_size)
        self.pair_right_embedding = nn.Embedding(vocab_size, pair_size)
        self.relative_position_embedding = RosettaFold2RelativePositionEmbedding(pair_size, relative_position_range)
        self.state_embedding = nn.Embedding(vocab_size, state_size)
        self.extra_msa_projection = nn.Linear(extra_feature_size, extra_msa_size)
        self.extra_msa_query_embedding = nn.Embedding(vocab_size, extra_msa_size)

    def forward(
        self,
        clustered_msa_features: Tensor,
        extra_msa_features: Tensor,
        token_index: Tensor,
        residue_index: Tensor,
        cyclic: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        r"""Return initial clustered MSA, extra MSA, pair, and state embeddings."""
        msa = self.latent_msa_projection(clustered_msa_features)
        msa = msa + self.latent_msa_query_embedding(token_index).unsqueeze(1)
        left = self.pair_left_embedding(token_index)[:, None]
        right = self.pair_right_embedding(token_index)[:, :, None]
        pair = left + right
        pair = pair + self.relative_position_embedding(residue_index, cyclic=cyclic)
        state = self.state_embedding(token_index)
        extra_msa = self.extra_msa_projection(extra_msa_features)
        extra_msa = extra_msa + self.extra_msa_query_embedding(token_index).unsqueeze(1)
        return msa, extra_msa, pair, state


class RosettaFold2RelativePositionEmbedding(nn.Module):
    r"""Learned relative residue-position embedding for the pair track."""

    def __init__(self, size: int, position_range: int) -> None:
        super().__init__()
        self.min_position = -position_range
        self.max_position = position_range
        self.num_position_bins = abs(self.min_position) + self.max_position + 1
        self.residue_embedding = nn.Embedding(self.num_position_bins, size)
        self.output_size = size

    def forward(self, residue_index: Tensor, *, cyclic: bool = False) -> Tensor:
        r"""Embed signed residue offsets for each batch element."""
        bins = torch.arange(self.min_position, self.max_position, device=residue_index.device)
        sequence_separation = residue_index[:, None, :] - residue_index[:, :, None]
        if cyclic:
            sequence_separation = _cyclic_pair_offsets(sequence_separation, residue_index)
        buckets = torch.bucketize(sequence_separation, bins).long()
        return self.residue_embedding(buckets)


class RosettaFold2SequenceSeparationEmbedding(nn.Module):
    r"""Learned sequence-separation embedding for the structure edge track."""

    def __init__(self, size: int, position_range: int) -> None:
        super().__init__()
        self.min_position = -position_range
        self.max_position = position_range
        self.num_position_bins = abs(self.min_position) + self.max_position + 1
        self.embedding = nn.Embedding(self.num_position_bins, size)

    def forward(
        self,
        residue_index: Tensor,
        other_residue_index: Tensor | None = None,
        *,
        sequence_length: int = 0,
        cyclic: bool = False,
    ) -> Tensor:
        r"""Embed pairwise residue offsets between two index sets."""
        if other_residue_index is None:
            other_residue_index = residue_index
        bins = torch.arange(self.min_position, self.max_position, device=residue_index.device)
        sequence_separation = other_residue_index[:, None, :] - residue_index[:, :, None]
        if cyclic:
            sequence_separation = _cyclic_pair_offsets(sequence_separation, residue_index)
        buckets = torch.bucketize(sequence_separation, bins).long()
        return self.embedding(buckets)


class RosettaFold2Recycling(nn.Module):
    r"""Embed previous MSA, pair, state, and C-beta distance features for recycling."""

    def __init__(self, *, msa_size: int, pair_size: int, state_size: int, radial_size: int) -> None:
        super().__init__()
        self.state_norm = LayerNorm(state_size)
        self.msa_norm = LayerNorm(msa_size)
        self.pair_norm = LayerNorm(pair_size)
        self.distance_projection = nn.Linear(radial_size + state_size * 2, pair_size)
        self.radial_size = radial_size

    def forward(
        self,
        msa: Tensor,
        pair: Tensor,
        state: Tensor,
        atom_coordinates: Tensor,
        recycle_coordinate_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        r"""Return normalized recycled MSA, pair, and state tensors."""
        dtype = msa.dtype
        state = self.state_norm(state)
        msa = self.msa_norm(msa).to(dtype)
        pair = self.pair_norm(pair).to(dtype)

        cb = get_cb(atom_coordinates[:, :, :3])
        cb_distances = _uniform_radial_basis(pairwise_distance(cb), num_basis=self.radial_size).to(dtype)
        if recycle_coordinate_mask is not None:
            cb_distances = recycle_coordinate_mask[..., None].to(dtype) * cb_distances
        left = _expand_to_reference(state.to(dtype).unsqueeze(2), cb_distances)
        right = _expand_to_reference(state.to(dtype).unsqueeze(1), cb_distances)
        distance_features = torch.cat((cb_distances, left, right), dim=-1)
        pair = pair + self.distance_projection(distance_features).to(pair.dtype)
        return msa, pair, state


class RosettaFold2TemplateEmbedding(nn.Module):
    r"""Embed template single/pair features and mix them into query pair and state tracks."""

    _gradient_checkpointing_func: Callable[..., Any]

    def __init__(
        self,
        *,
        template_single_size: int,
        template_pair_size: int,
        template_torsion_size: int,
        pair_size: int,
        state_size: int,
        num_blocks: int,
        template_size: int,
        template_state_size: int,
        num_attention_heads: int,
        head_size: int,
        radial_size: int,
        pair_gate_hidden_size: int,
        dropout: float,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.gradient_checkpointing = False
        self.template_pair_projection = nn.Linear(template_single_size * 2 + template_pair_size, template_size)
        self.template_pair_stack = RosettaFold2TemplatePairStack(
            num_blocks=num_blocks,
            template_size=template_size,
            template_state_size=template_state_size,
            num_attention_heads=num_attention_heads,
            head_size=head_size,
            radial_size=radial_size,
            pair_gate_hidden_size=pair_gate_hidden_size,
            template_single_size=template_single_size,
            dropout=dropout,
            backend=backend,
        )
        self.template_1d_projection = nn.Linear(template_single_size + template_torsion_size, template_size)
        self.state_attention = RosettaFold2Attention(
            state_size,
            template_size,
            num_attention_heads,
            head_size,
            state_size,
        )
        self.pair_attention = RosettaFold2Attention(
            pair_size,
            template_size,
            num_attention_heads,
            head_size,
            pair_size,
        )
        self.radial_size = radial_size
        self.template_size = template_size

    def _template_pair_features(self, template_1d_features: Tensor, template_2d_features: Tensor) -> Tensor:
        left = _expand_to_reference(template_1d_features.unsqueeze(3), template_2d_features)
        right = _expand_to_reference(template_1d_features.unsqueeze(2), template_2d_features)
        templates = torch.cat((template_2d_features.to(template_1d_features.device), left, right), dim=-1)
        return self.template_pair_projection(templates)

    def _template_radial_basis(self, template_coordinates: Tensor, template_pair_mask: Tensor) -> Tensor:
        nested = isinstance(template_coordinates, NestedTensor)
        batch, templates = template_coordinates.shape[:2]
        coordinates = flatten_batch(template_coordinates)
        mask = flatten_batch(template_pair_mask)
        distances = _uniform_radial_basis(
            pairwise_distance(coordinates),
            num_basis=self.radial_size,
        )
        result = (distances * mask.unsqueeze(-1)).to(coordinates.dtype)
        if nested:
            return result.unflatten(0, (batch, templates))
        return unflatten_batch(result, (batch, templates))

    def forward(
        self,
        template_1d_features: Tensor,
        template_2d_features: Tensor,
        template_torsion_features: Tensor,
        template_coordinates: Tensor,
        template_pair_mask: Tensor,
        pair: Tensor,
        state: Tensor,
        *,
        template_pair_crop: int = -1,
    ) -> tuple[Tensor, Tensor]:
        r"""Return query pair and state features updated with template evidence."""
        if template_1d_features.shape[1] == 0:
            return pair, state
        template_pair = self._template_pair_features(template_1d_features, template_2d_features)
        radial_features = self._template_radial_basis(template_coordinates, template_pair_mask)
        template_pair = self.template_pair_stack(
            template_pair,
            radial_features,
            template_1d_features,
            template_pair_crop=template_pair_crop,
        ).to(pair.dtype)

        sequence_1d = self.template_1d_projection(torch.cat((template_1d_features, template_torsion_features), dim=-1))
        state_query = state.unsqueeze(-2)
        template_keys = sequence_1d.permute(0, 2, 1, 3)
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            state_out = self._gradient_checkpointing_func(
                self.state_attention.__call__,
                state_query,
                template_keys,
                template_keys,
            ).squeeze(-2)
        else:
            state_out = self.state_attention(state_query, template_keys, template_keys).squeeze(-2)
        state = state + state_out

        pair_query = pair.unsqueeze(-2)
        template_values = template_pair.permute(0, 2, 3, 1, 4)
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            pair_out = self._gradient_checkpointing_func(
                self.pair_attention.__call__,
                pair_query,
                template_values,
                template_values,
            ).squeeze(-2)
        else:
            pair_out = self.pair_attention(pair_query, template_values, template_values).squeeze(-2)
        pair = pair + pair_out
        return pair, state


class RosettaFold2TemplatePairStack(nn.Module):
    r"""Process template pair features with structure-biased pair-update blocks."""

    _gradient_checkpointing_func: Callable[..., Any]

    def __init__(
        self,
        *,
        num_blocks: int,
        template_size: int,
        template_state_size: int,
        num_attention_heads: int,
        head_size: int,
        radial_size: int,
        pair_gate_hidden_size: int,
        template_single_size: int,
        dropout: float,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.gradient_checkpointing = False
        self.num_blocks = num_blocks
        self.single_projection = nn.Linear(template_single_size, template_state_size)
        self.blocks = nn.ModuleList(
            RosettaFold2PairUpdate(
                pair_size=template_size,
                num_attention_heads=num_attention_heads,
                head_size=head_size,
                gate_hidden_size=pair_gate_hidden_size,
                radial_size=radial_size,
                state_size=template_state_size,
                dropout=dropout,
                backend=backend,
            )
            for _ in range(num_blocks)
        )
        self.output_norm = LayerNorm(template_size, backend=backend)
        self.output_size = template_size

    def forward(
        self,
        templates: Tensor,
        radial_features: Tensor,
        template_1d_features: Tensor,
        *,
        template_pair_crop: int = -1,
    ) -> Tensor:
        r"""Refine template pair representations."""
        nested = isinstance(templates, NestedTensor)
        batch, templates_count = templates.shape[:2]
        flat_templates = flatten_batch(templates)
        flat_radial_basis = flatten_batch(radial_features)
        flat_single = flatten_batch(template_1d_features)
        state = self.single_projection(flat_single)
        for block in self.blocks:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                flat_templates = self._gradient_checkpointing_func(
                    block.__call__,
                    flat_templates,
                    flat_radial_basis,
                    state,
                    template_pair_crop,
                )
            else:
                flat_templates = block(flat_templates, flat_radial_basis, state, template_pair_crop)
        out = self.output_norm(flat_templates)
        if nested:
            return out.unflatten(0, (batch, templates_count))
        return unflatten_batch(out, (batch, templates_count))


class RosettaFold2Block(nn.Module):
    r"""One joint MSA, pair, and structure update block."""

    def __init__(
        self,
        *,
        msa_size: int,
        pair_size: int,
        radial_size: int,
        num_msa_attention_heads: int,
        num_pair_attention_heads: int,
        use_global_attention: bool,
        head_size: int,
        msa_hidden_size: int,
        pair_gate_hidden_size: int,
        relative_position_range: int,
        torsion_hidden_size: int,
        num_torsions: int,
        dropout: float,
        se3_config: RosettaFold2Se3Config,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.radial_size = radial_size
        self.position_bias = RosettaFold2SequenceSeparationEmbedding(radial_size, relative_position_range)
        self.msa_update = RosettaFold2MsaUpdate(
            msa_size=msa_size,
            pair_size=pair_size,
            num_attention_heads=num_msa_attention_heads,
            state_size=se3_config.output_scalar_size,
            radial_size=radial_size,
            head_size=msa_hidden_size,
            dropout=dropout,
            use_global_attention=use_global_attention,
        )
        self.msa_to_pair = RosettaFold2MsaToPair(
            msa_size=msa_size,
            pair_size=pair_size,
            hidden_size=head_size // 2,
            dropout=dropout,
        )
        self.pair_update = RosettaFold2PairUpdate(
            pair_size=pair_size,
            num_attention_heads=num_pair_attention_heads,
            head_size=head_size,
            gate_hidden_size=pair_gate_hidden_size,
            radial_size=radial_size,
            state_size=se3_config.output_scalar_size,
            dropout=dropout,
            backend=backend,
        )
        self.structure_update = RosettaFold2StructureUpdate(
            msa_size=msa_size,
            pair_size=pair_size,
            state_size=se3_config.output_scalar_size,
            radial_size=radial_size,
            torsion_hidden_size=torsion_hidden_size,
            num_torsions=num_torsions,
            se3_config=se3_config,
            dropout=dropout,
            backend=backend,
        )

    def forward(
        self,
        msa: Tensor,
        pair: Tensor,
        input_rotations: Tensor,
        input_translations: Tensor,
        atom_coordinates: Tensor,
        state: Tensor,
        residue_index: Tensor,
        *,
        top_k: int,
        crop: int = -1,
        low_vram: bool = False,
        cyclic: bool = False,
        symmetry_ids: Tensor | None = None,
        initial_symmetry_subunit_map: Tensor | None = None,
        symmetry_subunit_map: Tensor | None = None,
        symmetry_rotations: Tensor | None = None,
        symmetry_metadata: Any = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor | None]:
        r"""Run one three-track update."""
        radial_features = (
            _uniform_radial_basis(
                pairwise_distance(atom_coordinates[:, :, 1]),
                num_basis=self.radial_size,
            )
            + self.position_bias(
                residue_index,
                residue_index,
                cyclic=cyclic,
            )
        ).to(msa.dtype)

        msa = self.msa_update(msa, pair, radial_features, state)
        pair = self.msa_to_pair(msa, pair)
        if low_vram and not self.training:
            msa = msa.cpu()
        pair = self.pair_update(pair, radial_features, state, crop)
        if low_vram and not self.training:
            msa = msa.to(pair.device)
        output_rotations, output_translations, state, torsion = self.structure_update(
            msa,
            pair,
            input_rotations,
            input_translations,
            atom_coordinates,
            state,
            residue_index,
            top_k=top_k,
            cyclic=cyclic,
        )
        if (
            symmetry_subunit_map is not None
            and symmetry_subunit_map.shape[0] > 1
            and symmetry_ids is not None
            and symmetry_rotations is not None
        ):
            if isinstance(pair, NestedTensor):
                fail(
                    "value_invalid",
                    RequestRef("symmetry_subunit_map", "nested input"),
                    expected="dense batch for non-C1 symmetry",
                )
            output_rotations, output_translations, pair, symmetry_subunit_map = update_symmetry_subunits(
                output_rotations,
                output_translations,
                pair,
                symmetry_ids,
                initial_symmetry_subunit_map,
                symmetry_subunit_map,
                symmetry_rotations,
                symmetry_metadata,
            )
        return msa, pair, output_rotations, output_translations, state, torsion, symmetry_subunit_map


class RosettaFold2MsaUpdate(nn.Module):
    r"""Update MSA rows using pair-coordinate bias and SE(3) state feedback."""

    def __init__(
        self,
        *,
        msa_size: int,
        pair_size: int,
        num_attention_heads: int,
        state_size: int,
        radial_size: int,
        head_size: int,
        dropout: float,
        use_global_attention: bool,
    ) -> None:
        super().__init__()
        self.pair_norm = LayerNorm(pair_size)
        self.pair_bias_projection = nn.Linear(radial_size, pair_size)
        self.state_norm = LayerNorm(state_size)
        self.state_projection = nn.Linear(state_size, msa_size)
        self.row_dropout = AxialDropout(1, dropout)
        self.row_attention = RosettaFold2MsaRowAttentionWithBias(
            msa_size,
            pair_size,
            num_attention_heads,
            head_size,
        )
        self.column_attention: nn.Module
        if use_global_attention:
            self.column_attention = RosettaFold2GlobalColumnAttention(msa_size, num_attention_heads, head_size)
        else:
            self.column_attention = RosettaFold2MsaColumnAttention(msa_size, num_attention_heads, head_size)
        self.transition = AxialTransition(msa_size, 4, dropout)

    def forward(self, msa: Tensor, pair: Tensor, radial_features: Tensor, state: Tensor) -> Tensor:
        r"""Return updated MSA representations."""
        pair = self.pair_norm(pair) + self.pair_bias_projection(radial_features)
        state_feature = self.state_projection(self.state_norm(state)).unsqueeze(1)
        msa = msa.index_add(
            1,
            torch.zeros(1, dtype=torch.long, device=state_feature.device),
            state_feature.to(dtype=msa.dtype),
        )
        msa = msa + self.row_dropout(self.row_attention(msa, pair))
        msa = msa + self.column_attention(msa)
        msa = msa + self.transition(msa)
        return msa


class RosettaFold2MsaToPair(nn.Module):
    r"""Extract an outer-product coevolution signal from the MSA into the pair track."""

    def __init__(self, *, msa_size: int, pair_size: int, hidden_size: int, dropout: float) -> None:
        super().__init__()
        self.msa_norm = LayerNorm(msa_size)
        self.left_projection = nn.Linear(msa_size, hidden_size)
        self.right_projection = nn.Linear(msa_size, hidden_size)
        self.output_projection = nn.Linear(hidden_size * hidden_size, pair_size)
        self.hidden_size = hidden_size

    def forward(self, msa: Tensor, pair: Tensor) -> Tensor:
        msa = self.msa_norm(msa)
        left = self.left_projection(msa)
        right = self.right_projection(msa)
        if isinstance(msa, NestedTensor):
            depths = msa.element_sizes(device=msa.device, dtype=right.dtype)[:, 0].clamp_min(1.0)
            batch_index = msa.packed_batch_indices(device=msa.device)
            scaled = right.values() / depths[batch_index].reshape((-1,) + (1,) * (right.values().ndim - 1))
            right = right.packed_with_static_tail(scaled)
        else:
            right = right / float(msa.shape[1])
        out = torch.einsum("bsli,bsmj->blmij", left, right).flatten(-2)
        return pair + self.output_projection(out)


class RosettaFold2PairUpdate(nn.Module):
    r"""Update pair representations with state-gated coordinate features."""

    def __init__(
        self,
        *,
        pair_size: int,
        num_attention_heads: int,
        head_size: int,
        gate_hidden_size: int,
        radial_size: int,
        state_size: int,
        dropout: float,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.state_norm = LayerNorm(state_size, backend=backend)
        self.left_projection = nn.Linear(state_size, gate_hidden_size)
        self.right_projection = nn.Linear(state_size, gate_hidden_size)
        self.gate_projection = nn.Linear(gate_hidden_size * gate_hidden_size, pair_size)
        self.radial_projection = nn.Linear(radial_size, pair_size)
        self.triangle_multiplication_outgoing = LengthNormalizedTriangleMultiplication(
            pair_size, head_size, direction="outgoing", backend=backend
        )
        self.triangle_multiplication_incoming = LengthNormalizedTriangleMultiplication(
            pair_size, head_size, direction="incoming", backend=backend
        )
        self.row_dropout = AxialDropout(1, dropout)
        self.column_dropout = AxialDropout(2, dropout)
        self.row_attention = BiasedAxialAttention(
            pair_size,
            pair_size,
            num_attention_heads,
            head_size,
            is_row=True,
            backend=backend,
        )
        self.column_attention = BiasedAxialAttention(
            pair_size,
            pair_size,
            num_attention_heads,
            head_size,
            is_row=False,
            backend=backend,
        )
        self.transition = AxialTransition(pair_size, 2)

    def _gated_radial_basis(self, pair: Tensor, radial_features: Tensor, left: Tensor, right: Tensor) -> Tensor:
        gate = einsum("bli,bmj->blmij", left, right).flatten(-2)
        return torch.sigmoid(self.gate_projection(gate)) * self.radial_projection(radial_features)

    def _subblock(
        self, operation: Callable[[Tensor, Tensor], Tensor], pair: Tensor, radial_features: Tensor, crop: int
    ) -> Tensor:
        batch, length = pair.shape[:2]
        num_boxes = (length - 1) // (crop // 2) + 1
        box_indices = torch.triu_indices(num_boxes, num_boxes, 1, device=pair.device)
        ncrops = box_indices.shape[1]
        pair_new = torch.zeros((batch, length * length, pair.shape[-1]), device=pair.device, dtype=pair.dtype)
        counts = torch.zeros((batch, length * length), device=pair.device, dtype=torch.int32)
        for index in range(ncrops):
            offset_c = torch.clamp((1 + box_indices[1, index : index + 1]) * (crop // 2) - length, min=0)
            offset_n = torch.zeros_like(offset_c)
            mask = (offset_c > 0) * ((box_indices[0, index] + 1) == box_indices[1, index])
            offset_n[mask] = offset_c[mask]
            pair_index = torch.zeros((1, crop), dtype=torch.long, device=pair.device)
            pair_index[:, : crop // 2] = (
                torch.arange(crop // 2, dtype=torch.long, device=pair.device)
                + box_indices[0, index : index + 1, None] * (crop // 2)
                - offset_n[:, None]
            )
            pair_index[:, crop // 2 :] = (
                torch.arange(crop // 2, dtype=torch.long, device=pair.device)
                + box_indices[1, index : index + 1, None] * (crop // 2)
                - offset_c[:, None]
            )
            pair_crop = pair[:, pair_index[:, :, None], pair_index[:, None, :], :].reshape(
                -1, crop, crop, pair.shape[-1]
            )
            radial_basis_crop = radial_features[:, pair_index[:, :, None], pair_index[:, None, :], :].reshape(
                -1, crop, crop, radial_features.shape[-1]
            )
            flat_index = (pair_index[:, :, None] * length + pair_index[:, None, :]).flatten()
            pair_crop = operation(pair_crop, radial_basis_crop).reshape(batch, flat_index.shape[0], pair.shape[-1])
            pair_new.index_add_(1, flat_index, pair_crop)
            counts.index_add_(
                1,
                flat_index,
                torch.ones((batch, flat_index.shape[0]), device=counts.device, dtype=torch.int32),
            )
        pair_new = pair_new.reshape(batch, length, length, -1)
        counts = counts.reshape(batch, length, length, 1)
        pair_new = torch.where(
            counts > 0, pair_new / counts.clamp_min(1).to(pair_new.dtype), torch.zeros_like(pair_new)
        )
        return pair + pair_new

    def _subblock_nested(
        self,
        operation: Callable[[Tensor, Tensor], Tensor],
        pair: NestedTensor,
        radial_features: NestedTensor,
        crop: int,
    ) -> NestedTensor:
        r"""Apply the crop-tiled update per ragged batch item without padding."""
        lengths = _pair_lengths(pair)
        pair_values = pair.values()
        radial_basis_values = radial_features.values()
        batch = int(lengths.shape[0])
        if batch == 0:
            return pair
        if not bool((lengths >= crop).any()):
            return cast(NestedTensor, pair + operation(pair, radial_features))
        all_long = bool((lengths >= crop).all())
        half = crop // 2
        num_boxes = (lengths - 1) // half + 1
        max_boxes = int(num_boxes.max().item())
        box_indices = torch.triu_indices(max_boxes, max_boxes, 1, device=pair.device)
        max_ncrops = box_indices.shape[1]
        box_a = box_indices[0].unsqueeze(0).expand(batch, -1)
        box_b = box_indices[1].unsqueeze(0).expand(batch, -1)
        valid = (lengths >= crop)[:, None] & (box_b < num_boxes[:, None]) & (box_a < num_boxes[:, None])
        offset_c = torch.clamp((1 + box_b) * half - lengths[:, None], min=0)
        offset_n = torch.where((offset_c > 0) & ((box_a + 1) == box_b), offset_c, torch.zeros_like(offset_c))
        arange_half = torch.arange(half, device=pair.device, dtype=torch.long)
        first = arange_half[None, None, :] + box_a[:, :, None] * half - offset_n[:, :, None]
        second = arange_half[None, None, :] + box_b[:, :, None] * half - offset_c[:, :, None]
        pair_index = torch.cat((first, second), dim=-1)
        pair_lengths_sq = lengths * lengths
        pair_offsets = torch.cumsum(pair_lengths_sq, dim=0) - pair_lengths_sq
        flat = (
            pair_offsets[:, None, None, None]
            + pair_index[:, :, :, None] * lengths[:, None, None, None]
            + pair_index[:, :, None, :]
        )
        safe_flat = torch.where(valid[:, :, None, None], flat, torch.zeros_like(flat))
        pair_crop = pair_values[safe_flat.reshape(-1)].reshape(batch * max_ncrops, crop, crop, pair_values.shape[-1])
        radial_basis_crop = radial_basis_values[safe_flat.reshape(-1)].reshape(
            batch * max_ncrops, crop, crop, radial_basis_values.shape[-1]
        )
        update = operation(pair_crop, radial_basis_crop).reshape(batch, max_ncrops, crop, crop, pair_values.shape[-1])
        valid_entries = valid[:, :, None, None].expand(batch, max_ncrops, crop, crop).reshape(-1)
        src = flat.reshape(-1)[valid_entries]
        values = update.reshape(-1, pair_values.shape[-1])[valid_entries]
        accumulated = torch.zeros_like(pair_values).index_add(0, src, values)
        counts = torch.zeros((pair_values.shape[0],), device=pair.device, dtype=pair_values.dtype)
        counts = counts.index_add(0, src, torch.ones_like(src, dtype=pair_values.dtype))
        averaged = accumulated / counts.clamp_min(1)[:, None]
        if all_long:
            return cast(NestedTensor, pair.packed_like(pair_values + averaged))
        short_mask = lengths < crop
        short_indices = torch.nonzero(short_mask, as_tuple=False).flatten()
        short_pair = pair[short_mask]
        short_radial_basis = radial_features[short_mask]
        short_update = operation(short_pair, short_radial_basis)
        short_values = short_update.values()
        short_lengths = lengths[short_mask]
        short_square = short_lengths * short_lengths
        short_offsets = torch.cumsum(short_square, dim=0) - short_square
        result_values = pair_values + averaged
        for short_index, batch_index in enumerate(short_indices.tolist()):
            start = int(pair_offsets[batch_index].item())
            count = int(pair_lengths_sq[batch_index].item())
            short_start = int(short_offsets[short_index].item())
            result_values[start : start + count] = (
                pair_values[start : start + count] + short_values[short_start : short_start + count]
            )
        return cast(NestedTensor, pair.packed_like(result_values))

    def forward(self, pair: Tensor, radial_features: Tensor, state: Tensor, crop: int = -1) -> Tensor:
        r"""Return updated pair representations."""
        state = self.state_norm(state)
        left = self.left_projection(state)
        right = self.right_projection(state)
        radial_features = self._gated_radial_basis(pair, radial_features, left, right)
        crop = 2 * (crop // 2)
        if 0 < crop and isinstance(pair, NestedTensor):
            nested_pair = cast(NestedTensor, pair)
            nested_radial_basis = cast(NestedTensor, radial_features)
            nested_pair = self._subblock_nested(
                lambda x, y: self.row_dropout(self.triangle_multiplication_outgoing(x)),
                nested_pair,
                nested_radial_basis,
                crop,
            )
            nested_pair = self._subblock_nested(
                lambda x, y: self.row_dropout(self.triangle_multiplication_incoming(x)),
                nested_pair,
                nested_radial_basis,
                crop,
            )
            nested_pair = self._subblock_nested(
                lambda x, y: self.row_dropout(self.row_attention(x, y)),
                nested_pair,
                nested_radial_basis,
                crop,
            )
            nested_pair = self._subblock_nested(
                lambda x, y: self.row_dropout(self.column_attention(x, y)),
                nested_pair,
                nested_radial_basis,
                crop,
            )
            pair = nested_pair
        elif 0 < crop <= pair.shape[1]:
            pair = self._subblock(
                lambda x, y: self.row_dropout(self.triangle_multiplication_outgoing(x)),
                pair,
                radial_features,
                crop,
            )
            pair = self._subblock(
                lambda x, y: self.row_dropout(self.triangle_multiplication_incoming(x)),
                pair,
                radial_features,
                crop,
            )
            pair = self._subblock(
                lambda x, y: self.row_dropout(self.row_attention(x, y)),
                pair,
                radial_features,
                crop,
            )
            pair = self._subblock(
                lambda x, y: self.column_dropout(self.column_attention(x, y)),
                pair,
                radial_features,
                crop,
            )
        else:
            pair = pair + self.row_dropout(self.triangle_multiplication_outgoing(pair))
            pair = pair + self.row_dropout(self.triangle_multiplication_incoming(pair))
            pair = pair + self.row_dropout(self.row_attention(pair, radial_features))
            pair = pair + self.column_dropout(self.column_attention(pair, radial_features))
        pair = pair + self.transition(pair)
        return pair


class RosettaFold2StructureUpdate(nn.Module):
    r"""Update backbone rigid frames through an SE(3) graph transformer."""

    def __init__(
        self,
        *,
        msa_size: int,
        pair_size: int,
        state_size: int,
        radial_size: int,
        torsion_hidden_size: int,
        num_torsions: int,
        se3_config: RosettaFold2Se3Config,
        dropout: float,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.radial_size = radial_size
        self.msa_norm = LayerNorm(msa_size, backend=backend)
        self.state_norm = LayerNorm(state_size, backend=backend)
        self.node_projection = nn.Linear(msa_size + state_size, se3_config.input_scalar_size)
        self.node_transition = AxialTransition(se3_config.input_scalar_size, 2, dropout)
        self.node_norm = LayerNorm(se3_config.input_scalar_size, backend=backend)
        self.pair_norm = LayerNorm(pair_size, backend=backend)
        self.edge_projection = nn.Linear(pair_size + radial_size + 1, se3_config.edge_size)
        self.edge_transition = AxialTransition(se3_config.edge_size, 2, dropout)
        self.edge_norm = LayerNorm(se3_config.edge_size, backend=backend)
        self.se3_transformer = Se3Transformer(
            **cast(dict[str, Any], se3_config.to_kwargs()),
            normalize_before_scale=True,
            disable_autocast=True,
            backend=backend,
        )
        self.torsion_head = RosettaFold2SidechainHead(
            msa_size=msa_size,
            state_size=se3_config.output_scalar_size,
            hidden_size=torsion_hidden_size,
            num_torsions=num_torsions,
            dropout=dropout,
        )

    def forward(
        self,
        msa: Tensor,
        pair: Tensor,
        input_rotations: Tensor,
        input_translations: Tensor,
        atom_coordinates: Tensor,
        state: Tensor,
        residue_index: Tensor,
        *,
        top_k: int,
        cyclic: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        r"""Return updated rotations, translations, state features, and torsion predictions."""
        token_features = self.msa_norm(msa[:, 0])
        state_norm = self.state_norm(state)
        node = self.node_projection(torch.cat((token_features, state_norm), dim=-1))
        node = node + self.node_transition(node)
        node = self.node_norm(node)
        state = state_norm

        sequence_separation = _sequence_separation(residue_index, cyclic)
        pair = self.pair_norm(pair)
        radial_features = _uniform_radial_basis(
            pairwise_distance(atom_coordinates[:, :, 1]),
            num_basis=self.radial_size,
        )
        radial_features = torch.cat((radial_features, sequence_separation), dim=-1)
        edge = self.edge_projection(torch.cat((pair, radial_features), dim=-1))
        edge = edge + self.edge_transition(edge)
        edge = self.edge_norm(edge)

        atom_values = _flatten_tokens(atom_coordinates)
        ca_values = atom_values[:, 1, :]
        token_count = int(ca_values.shape[0])
        graph, edge_feats = _make_topk_graph(atom_coordinates[:, :, 1, :], edge, residue_index, top_k=top_k)
        node_values = _flatten_tokens(node).unsqueeze(-1)
        l1_features = torch.stack((atom_values[:, 0, :], atom_values[:, 2, :]), dim=1) - ca_values.unsqueeze(1)
        shift = self.se3_transformer(graph, node_values, l1_features, edge_feats)
        if isinstance(state, NestedTensor):
            state_shift = _restore_tokens(state, shift["0"].reshape(token_count, -1), -1)
            offset = _restore_tokens(state, shift["1"].reshape(token_count, 2, 3), 2, 3)
        else:
            batch, length = state.shape[:2]
            state_shift = shift["0"].reshape(batch, length, -1)
            offset = shift["1"].reshape(batch, length, 2, 3)
        state = state + state_shift
        translations = offset[:, :, 0, :] * 10.0
        quaternions = offset[:, :, 1, :]
        quaternions = torch.cat((torch.ones_like(quaternions[..., :1]), quaternions), dim=-1)
        quaternions = normalize_quaternions(quaternions)
        if isinstance(quaternions, NestedTensor):
            rotations = _restore_tokens(quaternions, quaternions_to_rotations(quaternions.values()), 3, 3)
        else:
            rotations = quaternions_to_rotations(quaternions)
        torsion_prediction = self.torsion_head(msa[:, 0], state)
        rotations = einsum("bnij,bnjk->bnik", rotations, input_rotations)
        translations = translations + input_translations
        return rotations, translations, state, torsion_prediction


class RosettaFold2MsaRowAttentionWithBias(SharedMsaRowAttentionWithBias):
    r"""Row-wise MSA attention with pair bias, depth-shared attention, and gating."""

    def __init__(
        self,
        msa_size: int = 256,
        pair_size: int = 128,
        num_attention_heads: int = 8,
        head_size: int = 32,
        normalize_by_msa_depth: bool = False,
        bias: bool = True,
        *,
        backend: str = "auto",
    ) -> None:
        super().__init__(
            msa_size,
            pair_size,
            num_attention_heads,
            head_size,
            normalize_by_msa_depth,
            bias,
        )
        self.sequence_weighting = SharedSequenceWeight(msa_size, num_attention_heads, head_size, dropout=0.1)
        self.backend = resolve_config_backend(backend)

    def _dense_forward(self, msa: Tensor, pair: Tensor) -> Tensor:
        batch, depth, length = msa.shape[:3]
        normalized = self.msa_norm(msa)
        sequence_weight = self.sequence_weighting(normalized)
        query = (
            self.query_projection(normalized).reshape(batch, depth, length, self.num_attention_heads, self.head_size)
            * sequence_weight
        )
        key = self.key_projection(normalized).reshape(batch, depth, length, self.num_attention_heads, self.head_size)
        key = key * self.scaling
        if self.normalize_by_msa_depth:
            key = key / math.sqrt(depth)
        value = self.value_projection(normalized).reshape(
            batch, depth, length, self.num_attention_heads, self.head_size
        )
        query = query.permute(0, 3, 2, 1, 4).reshape(batch, self.num_attention_heads, length, depth * self.head_size)
        key = key.permute(0, 3, 2, 1, 4).reshape(batch, self.num_attention_heads, length, depth * self.head_size)
        value = value.permute(0, 3, 2, 1, 4).reshape(batch, self.num_attention_heads, length, depth * self.head_size)
        bias = self.bias_projection(self.pair_norm(pair)).permute(0, 3, 1, 2)
        output = projected_attention(
            query,
            key,
            value,
            biases=(bias,),
            attention_mask=None,
            dropout_p=0.0,
            scale=1.0,
            backend=self.backend,
        )
        output = cast(Tensor, output)
        output = output.reshape(batch, self.num_attention_heads, length, depth, self.head_size).permute(0, 3, 2, 1, 4)
        output = output.reshape(batch, depth, length, self.num_attention_heads * self.head_size)
        gate = torch.sigmoid(self.gate_projection(normalized))
        return self.output_projection(gate * output)

    def forward(
        self,
        msa: Tensor,
        pair: Tensor,
        msa_row_chunk_size: int = -1,
        token_chunk_size: int = -1,
    ) -> Tensor:
        r"""Return the row-attention MSA update."""
        if isinstance(msa, NestedTensor):
            return super().forward(msa, pair, msa_row_chunk_size, token_chunk_size)
        return self._dense_forward(msa, pair)


class RosettaFold2MsaColumnAttention(SharedMsaColumnAttention):
    r"""Gated column-wise MSA attention over aligned sequences."""

    def __init__(
        self, msa_size: int = 256, num_attention_heads: int = 8, head_size: int = 32, bias: bool = True
    ) -> None:
        super().__init__(msa_size, num_attention_heads, head_size, bias)
        self.backend = resolve_config_backend("auto")

    def _dense_forward(self, msa: Tensor) -> Tensor:
        normalized = self.msa_norm(msa)
        query = (
            self.query_projection(normalized).unflatten(-1, (self.num_attention_heads, self.head_size)) * self.scaling
        )
        key = self.key_projection(normalized).unflatten(-1, (self.num_attention_heads, self.head_size))
        value = self.value_projection(normalized).unflatten(-1, (self.num_attention_heads, self.head_size))
        query = query.permute(0, 2, 3, 1, 4)
        key = key.permute(0, 2, 3, 1, 4)
        value = value.permute(0, 2, 3, 1, 4)
        output = projected_attention(
            query,
            key,
            value,
            biases=None,
            attention_mask=None,
            dropout_p=0.0,
            scale=1.0,
            backend=self.backend,
        )
        output = cast(Tensor, output)
        output = output.permute(0, 3, 1, 2, 4).flatten(-2)
        gate = torch.sigmoid(self.gate_projection(normalized))
        return self.output_projection(gate * output)

    def forward(self, msa: Tensor, chunk_size: int = -1) -> Tensor:
        r"""Return the column-attention MSA update."""
        del chunk_size
        return self._dense_forward(msa)


class RosettaFold2GlobalColumnAttention(SharedMsaColumnGlobalAttention):
    r"""Global column attention where query states attend over all MSA rows."""

    def __init__(self, msa_size: int = 64, num_attention_heads: int = 8, head_size: int = 8, bias: bool = True) -> None:
        super().__init__(msa_size, num_attention_heads, head_size, bias)
        self.backend = resolve_config_backend("auto")

    def _dense_forward(self, msa: Tensor) -> Tensor:
        batch, depth, length = msa.shape[:3]
        normalized = self.msa_norm(msa)
        query = (
            self.query_projection(normalized)
            .reshape(batch, depth, length, self.num_attention_heads, self.head_size)
            .mean(dim=1)
            * self.scaling
        )
        query = query.unsqueeze(-2)
        key = self.key_projection(normalized).reshape(batch, depth, length, 1, self.head_size).squeeze(3)
        value = self.value_projection(normalized).reshape(batch, depth, length, 1, self.head_size).squeeze(3)
        key = key.permute(0, 2, 1, 3).unsqueeze(2).expand(-1, -1, self.num_attention_heads, -1, -1)
        value = value.permute(0, 2, 1, 3).unsqueeze(2).expand(-1, -1, self.num_attention_heads, -1, -1)
        output = projected_attention(
            query,
            key,
            value,
            biases=None,
            attention_mask=None,
            dropout_p=0.0,
            scale=1.0,
            backend=self.backend,
        )
        output = cast(Tensor, output)
        output = output.squeeze(-2).reshape(batch, 1, length, -1)
        gate = torch.sigmoid(self.gate_projection(normalized))
        return self.output_projection(gate * output)

    def forward(self, msa: Tensor, chunk_size: int = -1) -> Tensor:
        r"""Return the global column-attention MSA update."""
        del chunk_size
        return self._dense_forward(msa)


class RosettaFold2Attention(SharedAttention):
    r"""Standard multi-head dot-product attention with backend dispatch."""

    def __init__(
        self,
        query_size: int,
        key_size: int,
        num_attention_heads: int,
        head_size: int,
        output_size: int,
        *,
        backend: str = "auto",
    ) -> None:
        super().__init__(query_size, key_size, num_attention_heads, head_size, output_size)
        self.backend = resolve_config_backend(backend)

    def _dense_forward(self, query: Tensor, key: Tensor, value: Tensor) -> Tensor:
        query_proj = (
            self.query_projection(query).unflatten(-1, (self.num_attention_heads, self.head_size)) * self.scaling
        )
        key_proj = self.key_projection(key).unflatten(-1, (self.num_attention_heads, self.head_size))
        value_proj = self.value_projection(value).unflatten(-1, (self.num_attention_heads, self.head_size))
        query_proj = query_proj.movedim(-2, -3)
        key_proj = key_proj.movedim(-2, -3)
        value_proj = value_proj.movedim(-2, -3)
        output = projected_attention(
            query_proj,
            key_proj,
            value_proj,
            biases=None,
            attention_mask=None,
            dropout_p=0.0,
            scale=1.0,
            backend=self.backend,
        )
        output = cast(Tensor, output)
        output = output.movedim(-3, -2).flatten(-2)
        return self.output_projection(output)

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        chunk_size: int = -1,
    ) -> Tensor:
        r"""Return the attention update."""
        del chunk_size
        return self._dense_forward(query, key, value)


class RosettaFold2CoordinateConverter(nn.Module):
    r"""Convert between backbone coordinates and torsion representations."""

    torsion_indices: Tensor
    torsion_can_flip: Tensor
    ref_angles: Tensor
    base_indices: Tensor
    RTs_in_base_frame: Tensor
    xyzs_in_base_frame: Tensor
    canonical_to_source: Tensor

    def __init__(self, canonical_to_source: Tensor | list[int] | tuple[int, ...] | None = None) -> None:
        super().__init__()
        geometry = _protein_geometry()
        source = canonical_protein_chemistry_rows() if canonical_to_source is None else canonical_to_source
        self.register_buffer("torsion_indices", geometry.torsion_indices.clone(), persistent=False)
        self.register_buffer("torsion_can_flip", geometry.torsion_can_flip.clone(), persistent=False)
        self.register_buffer("ref_angles", geometry.reference_angles.clone(), persistent=False)
        self.register_buffer("base_indices", geometry.base_indices.clone(), persistent=False)
        self.register_buffer("RTs_in_base_frame", geometry.base_transforms.clone(), persistent=False)
        self.register_buffer("xyzs_in_base_frame", geometry.base_coordinates.clone(), persistent=False)
        self.register_buffer(
            "canonical_to_source",
            torch.as_tensor(source, dtype=torch.long, device="cpu"),
            persistent=False,
        )

    def compute_all_atom(
        self,
        sequence_tokens: Tensor,
        backbone_coordinates: Tensor,
        torsions: Tensor,
        non_ideal: bool = True,
        include_hydrogens: bool = True,
        *,
        source_ids: bool = False,
    ) -> tuple[Tensor, Tensor]:
        r"""Compute all-atom coordinates from backbone frames and torsion angles."""
        chemistry_rows = resolve_source_sequence(sequence_tokens, self.canonical_to_source, source_ids=source_ids)
        return build_all_atom(
            chemistry_rows,
            backbone_coordinates,
            torsions,
            base_indices=self.base_indices,
            base_transforms=self.RTs_in_base_frame,
            base_coordinates=self.xyzs_in_base_frame,
            non_ideal=non_ideal,
            include_hydrogens=include_hydrogens,
        )

    def get_tor_mask(
        self, sequence_tokens: Tensor, mask_in: Tensor | None = None, *, source_ids: bool = False
    ) -> Tensor:
        r"""Return validity mask for the ten predicted torsion pairs."""
        chemistry_rows = resolve_source_sequence(sequence_tokens, self.canonical_to_source, source_ids=source_ids)
        return self._tor_mask_source(chemistry_rows, self.torsion_indices[chemistry_rows], mask_in)

    def get_torsions(
        self,
        coordinates: Tensor,
        sequence_tokens: Tensor,
        mask_in: Tensor | None = None,
        *,
        source_ids: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        r"""Compute torsion angles, alternate torsion angles, masks, and planar flags."""
        batch_size, num_tokens = coordinates.shape[:2]
        chemistry_rows = resolve_source_sequence(sequence_tokens, self.canonical_to_source, source_ids=source_ids)
        torsion_indices = self.torsion_indices[chemistry_rows]
        torsion_mask = self._tor_mask_source(chemistry_rows, torsion_indices, mask_in)
        planar_mask = torch.zeros((batch_size, num_tokens, 10), dtype=torch.bool, device=coordinates.device)
        planar_mask[:, :, 5] = chemistry_rows == aa2num["TYR"]
        idealized = coordinates.clone()
        rotations, translations = rigid_from_3_points(idealized[..., 0, :], idealized[..., 1, :], idealized[..., 2, :])
        ideal_nitrogen = torch.tensor([-0.5272, 1.3593, 0.000], device=coordinates.device, dtype=idealized.dtype)
        ideal_carbon = torch.tensor([1.5233, 0.000, 0.000], device=coordinates.device, dtype=idealized.dtype)
        idealized[..., 0, :] = torch.einsum("brij,j->bri", rotations, ideal_nitrogen) + translations
        idealized[..., 2, :] = torch.einsum("brij,j->bri", rotations, ideal_carbon) + translations
        torsions = torch.zeros((batch_size, num_tokens, 10, 2), device=idealized.device, dtype=idealized.dtype)
        torsions[:, 0, 1, 0] = 1.0
        torsions[:, -1, 0, 0] = 1.0
        nitrogen, alpha_carbon, carbon, oxygen = idealized[:, :, :4].unbind(2)
        torsions[:, :-1, 0] = dihedral_features(
            alpha_carbon[:, :-1], carbon[:, :-1], nitrogen[:, 1:], alpha_carbon[:, 1:]
        )
        torsions[:, 1:, 1] = dihedral_features(carbon[:, :-1], nitrogen[:, 1:], alpha_carbon[:, 1:], carbon[:, 1:])
        torsions[:, :, 2] = -dihedral_features(nitrogen, alpha_carbon, carbon, oxygen)
        indices = torsion_indices.flatten(-2)
        torsion_atoms = idealized.gather(2, indices[..., None].expand(-1, -1, -1, 3)).unflatten(2, (4, 4))
        torsions[:, :, 3:7, :] = dihedral_features(*torsion_atoms.unbind(3))
        midpoint = 0.5 * (nitrogen + carbon)
        beta_carbon = idealized[:, :, 4, :3]
        midpoint_offset = midpoint - alpha_carbon
        direction = carbon - nitrogen
        projection = torch.sum(direction * midpoint_offset, dim=-1, keepdim=True) / torch.sum(
            midpoint_offset * midpoint_offset, dim=-1, keepdim=True
        )
        perpendicular = direction - projection * midpoint_offset
        gamma_carbon = idealized[:, :, 5, :3]
        angles = torch.stack(
            (
                angle_features(beta_carbon - alpha_carbon, midpoint_offset),
                angle_features(beta_carbon - alpha_carbon, perpendicular),
                angle_features(gamma_carbon - beta_carbon, alpha_carbon - beta_carbon),
            ),
            dim=-2,
        )
        reference = self.ref_angles.to(device=chemistry_rows.device)[chemistry_rows]
        torsions[..., 7:10, 0] = torch.sum(angles * reference, dim=-1)
        torsions[..., 7:10, 1] = angles[..., 0] * reference[..., 1] - angles[..., 1] * reference[..., 0]
        torsion_mask = torsion_mask & (~torch.isnan(torsions[..., 0])) & (~torch.isnan(torsions[..., 1]))
        torsions = torch.nan_to_num(torsions)
        alternate_torsions = torsions.clone()
        alternate_torsions[self.torsion_can_flip[chemistry_rows, :]] *= -1
        return torsions, alternate_torsions, torsion_mask, planar_mask

    @staticmethod
    def _tor_mask_source(chemistry_rows: Tensor, torsion_indices: Tensor, mask_in: Tensor | None) -> Tensor:
        batch_size, num_tokens = chemistry_rows.shape[:2]
        torsion_mask = torch.ones((batch_size, num_tokens, 10), dtype=torch.bool, device=chemistry_rows.device)
        torsion_mask[..., 3:7] = torsion_indices[..., -1] > 0
        torsion_mask[:, 0, 1] = False
        torsion_mask[:, -1, 0] = False
        has_beta_carbon = chemistry_rows != aa2num["GLY"]
        torsion_mask[..., 7:9] = has_beta_carbon[..., None]
        torsion_mask[..., 9] = has_beta_carbon & (chemistry_rows != aa2num["ALA"])
        torsion_mask[:, :, 9] &= (chemistry_rows != aa2num["UNK"]) & (chemistry_rows != aa2num["MAS"])
        if mask_in is not None:
            indices = torsion_indices.flatten(-2)
            torsion_mask[..., 3:7] &= mask_in.gather(2, indices).unflatten(2, (4, 4)).all(dim=-1)
            if mask_in.shape[-1] > 4:
                torsion_mask[..., 7:9] &= mask_in[..., 4:5]
            if mask_in.shape[-1] > 5:
                torsion_mask[:, :, 9] &= mask_in[:, :, 5]
        return torsion_mask


class RosettaFold2DistogramHead(nn.Module):
    r"""Predict distogram, omega, theta, and phi logits from pair features."""

    def __init__(
        self,
        pair_size: int,
        *,
        num_distance_bins: int = 37,
        num_omega_bins: int = 37,
        num_theta_bins: int = 37,
        num_phi_bins: int = 19,
    ) -> None:
        if (num_distance_bins, num_omega_bins, num_theta_bins, num_phi_bins) != (37, 37, 37, 19):
            fail(
                "value_invalid",
                RequestRef("distogram_bins", str((num_distance_bins, num_omega_bins, num_theta_bins, num_phi_bins))),
                expected=(37, 37, 37, 19),
            )
        super().__init__()
        self.num_distance_bins = num_distance_bins
        self.num_omega_bins = num_omega_bins
        self.num_theta_bins = num_theta_bins
        self.num_phi_bins = num_phi_bins
        self.symmetric_projection = nn.Linear(pair_size, self.num_distance_bins + self.num_omega_bins)
        self.asymmetric_projection = nn.Linear(pair_size, self.num_theta_bins + self.num_phi_bins)
        _initialize_parameters(self)

    def forward(self, pair: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        asymmetric_logits = self.asymmetric_projection(pair)
        theta_logits = asymmetric_logits[..., : self.num_theta_bins].permute(0, 3, 1, 2)
        phi_logits = asymmetric_logits[..., self.num_theta_bins :].permute(0, 3, 1, 2)
        symmetric_logits = self.symmetric_projection(pair)
        symmetric_logits = symmetric_logits + symmetric_logits.permute(0, 2, 1, 3)
        distogram_logits = symmetric_logits[..., : self.num_distance_bins].permute(0, 3, 1, 2)
        omega_logits = symmetric_logits[..., self.num_distance_bins :].permute(0, 3, 1, 2)
        return distogram_logits, omega_logits, theta_logits, phi_logits


class RosettaFold2MaskedTokenHead(nn.Module):
    r"""Predict masked residue-token classes from MSA features."""

    def __init__(self, msa_size: int, num_classes: int = len(TOKENS)) -> None:
        super().__init__()
        self.projection = nn.Linear(msa_size, num_classes)
        _initialize_parameters(self)

    def forward(self, msa: Tensor) -> Tensor:
        r"""Return masked-token logits in canonical token order."""
        if isinstance(msa, NestedTensor):
            return self.projection(msa).permute(0, 3, 1, 2).flatten(-2)
        batch_size, num_rows, num_tokens = msa.shape[:3]
        return self.projection(msa).permute(0, 3, 1, 2).reshape(batch_size, -1, num_rows * num_tokens)


class RosettaFold2LddtHead(nn.Module):
    r"""Predict per-token pLDDT bin logits from the single state."""

    def __init__(self, state_size: int, hidden_size: int | None = None, num_plddt_bins: int = 50) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        if hidden_size is None:
            self.projection = nn.Linear(state_size, num_plddt_bins)
        else:
            self.input_norm = LayerNorm(state_size)
            self.input_projection = nn.Linear(state_size, hidden_size)
            self.hidden_projection = nn.Linear(hidden_size, hidden_size)
            self.projection = nn.Linear(hidden_size, num_plddt_bins)
        _initialize_parameters(self)

    def forward(self, state: Tensor) -> Tensor:
        r"""Return pLDDT bin logits with shape ``(B, num_plddt_bins, L)``."""
        if self.hidden_size is not None:
            state = F.relu(self.hidden_projection(F.relu(self.input_projection(self.input_norm(state)))))
        return self.projection(state).permute(0, 2, 1)


class RosettaFold2PaeHead(nn.Module):
    r"""Predict token-pair aligned-error bins from pair features."""

    def __init__(self, pair_size: int, *, num_pae_bins: int = 64) -> None:
        super().__init__()
        self.projection = nn.Linear(pair_size, num_pae_bins)
        _initialize_parameters(self)

    def forward(self, pair: Tensor, state: Tensor | None = None) -> Tensor:
        r"""Return aligned-error bin logits with shape ``(B, num_pae_bins, L, L)``."""
        if state is not None and isinstance(pair, NestedTensor):
            zero = torch.zeros_like(pair[..., :1])
            pair = torch.cat((pair, state.unsqueeze(2) + zero, state.unsqueeze(1) + zero), dim=-1)
        elif state is not None:
            num_tokens = pair.shape[1]
            left = state.unsqueeze(2).expand(-1, -1, num_tokens, -1)
            right = state.unsqueeze(1).expand(-1, num_tokens, -1, -1)
            pair = torch.cat((pair, left, right), dim=-1)
        return self.projection(pair).permute(0, 3, 1, 2)


class RosettaFold2PaeBinderHead(nn.Module):
    r"""Predict binder probability from inter-chain aligned-error logits."""

    def __init__(self, *, num_pae_bins: int = 64) -> None:
        super().__init__()
        self.output_projection = nn.Linear(num_pae_bins, 1)
        _initialize_parameters(self)

    def forward(self, pae_logits: Tensor, same_chain_indicator: Tensor) -> Tensor:
        if isinstance(pae_logits, NestedTensor):
            batch = len(pae_logits)
            logits = pae_logits.permute(0, 2, 3, 1).values()
            mask = (
                same_chain_indicator.values()
                if isinstance(same_chain_indicator, NestedTensor)
                else same_chain_indicator
            )
            mask_bool = ~mask.bool()
            pair_batch = (
                same_chain_indicator.packed_batch_indices(device=logits.device)
                if isinstance(same_chain_indicator, NestedTensor)
                else torch.arange(mask.shape[0], device=logits.device)
            )
            mask_values = mask_bool.reshape(-1).to(device=logits.device)
            if pair_batch.numel() != mask_values.numel():
                pair_batch = pae_logits.packed_batch_indices(device=logits.device)
            counts = torch.zeros((batch,), device=logits.device, dtype=logits.dtype).index_add_(
                0, pair_batch, mask_values.to(dtype=logits.dtype)
            )
            sums = torch.zeros((batch, logits.shape[-1]), device=logits.device, dtype=logits.dtype).index_add_(
                0, pair_batch, logits * mask_values[:, None]
            )
            pooled = torch.where(counts[:, None] > 0, sums / counts.clamp_min(1)[:, None], torch.zeros_like(sums))
            return torch.sigmoid(self.output_projection(pooled))
        batch_size = pae_logits.shape[0]
        logits = pae_logits.permute(0, 2, 3, 1)
        mask = torch.as_tensor(same_chain_indicator, device=pae_logits.device)
        if mask.ndim == 2:
            mask = mask.unsqueeze(0).expand(batch_size, -1, -1)
        mask = (~mask.bool())[..., None] & torch.ones_like(logits, dtype=torch.bool)
        counts = mask.any(dim=-1).sum(dim=(1, 2))
        sums = (logits * mask).sum(dim=(1, 2))
        pooled = torch.where(counts[:, None] > 0, sums / counts.clamp_min(1)[:, None], torch.zeros_like(sums))
        return torch.sigmoid(self.output_projection(pooled))


class RosettaFold2ResolvedHead(nn.Module):
    r"""Predict whether each residue is experimentally resolved."""

    def __init__(self, msa_size: int, state_size: int) -> None:
        super().__init__()
        self.msa_norm = LayerNorm(msa_size)
        self.state_norm = LayerNorm(state_size)
        self.projection = nn.Linear(msa_size + state_size, 1)
        _initialize_parameters(self)

    def forward(self, msa: Tensor, state: Tensor) -> Tensor:
        r"""Return per-token resolved logits with shape ``(B, L)``."""
        if isinstance(msa, NestedTensor):
            logits = self.projection(torch.cat((self.msa_norm(msa), self.state_norm(state)), dim=-1))
            return logits.squeeze(-1)
        logits = self.projection(torch.cat((self.msa_norm(msa), self.state_norm(state)), dim=-1))
        return logits.reshape(msa.shape[0], msa.shape[1])


class RosettaFold2SidechainBlock(nn.Module):
    r"""One residual ReLU feed-forward unit in the torsion predictor."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.feed_forward = FeedForward(hidden_size, hidden_size, activation="relu")

    def forward(self, hidden: Tensor) -> Tensor:
        return hidden + self.feed_forward(F.relu(hidden))


class RosettaFold2SidechainHead(nn.Module):
    r"""Predict backbone and side-chain torsion cosine/sine pairs per residue."""

    def __init__(
        self,
        *,
        msa_size: int,
        state_size: int,
        hidden_size: int,
        num_torsions: int,
        dropout: float,
    ) -> None:
        del dropout
        super().__init__()
        self.num_torsions = num_torsions
        self.msa_norm = LayerNorm(msa_size)
        self.msa_projection = nn.Linear(msa_size, hidden_size)
        self.state_norm = LayerNorm(state_size)
        self.state_projection = nn.Linear(state_size, hidden_size)
        self.blocks = nn.ModuleList(RosettaFold2SidechainBlock(hidden_size) for _ in range(2))
        self.output_projection = nn.Linear(hidden_size, 2 * num_torsions)

    def forward(self, msa: Tensor, state: Tensor) -> Tensor:
        r"""Return torsion cosine/sine pairs per residue from the query MSA row and state."""
        hidden = self.msa_projection(self.msa_norm(msa)) + self.state_projection(self.state_norm(state))
        for block in self.blocks:
            hidden = cast(RosettaFold2SidechainBlock, block)(hidden)
        return self.output_projection(F.relu(hidden)).unflatten(-1, (self.num_torsions, 2))


def _make_topk_graph(
    coordinates: Tensor,
    pair: Tensor,
    residue_index: Tensor,
    **kwargs: Any,
) -> tuple[Any, Tensor]:
    r"""Build a dense or packed top-k graph with low-precision distance kernels promoted only at the call."""
    if isinstance(coordinates, NestedTensor) or coordinates.dtype not in (torch.float16, torch.bfloat16):
        return make_topk_graph(coordinates, pair, residue_index, **kwargs)
    promoted = coordinates.to(dtype=torch.promote_types(coordinates.dtype, torch.float32))
    graph, edge_features = make_topk_graph(promoted, pair, residue_index, **kwargs)
    flat = coordinates.detach().reshape(-1, coordinates.shape[-1])
    relative = flat[graph.dst] - flat[graph.src]
    return graph._replace(rel_pos=relative), edge_features


def _uniform_radial_basis(
    distances: Tensor,
    min_distance: float = 0.0,
    num_basis: int = 64,
    width: float = 0.5,
) -> Tensor:
    r"""Expand distances on dense or ragged layouts with shared radial-basis math."""
    if isinstance(distances, NestedTensor):
        max_distance = min_distance + (num_basis - 1) * width
        centers = torch.linspace(
            min_distance,
            max_distance,
            num_basis,
            device=distances.device,
            dtype=distances.dtype,
        )
        return gaussian_radial_basis(distances, centers, width)
    return uniform_radial_basis(distances, min_distance, num_basis, width)


def _batch_size(value: Tensor) -> int:
    r"""Return the logical leading batch size of a dense or nested tensor."""
    return len(value) if isinstance(value, NestedTensor) else int(value.shape[0])


def _token_lengths(reference: Tensor) -> Tensor:
    r"""Return per-item token-axis lengths for a token- or pair-shaped tensor."""
    if isinstance(reference, NestedTensor):
        axis = reference.ragged_dims[0] if reference.ragged_dims else 0
        offsets = reference.ragged_level_offsets(axis, device=reference.device, dtype=torch.long)
        return offsets.diff()
    return torch.full(
        (reference.shape[0],),
        int(reference.shape[1]),
        device=reference.device,
        dtype=torch.long,
    )


def _nested_batch_first(value: Tensor) -> int:
    r"""Return the batch axis of a dense or nested tensor."""
    if isinstance(value, NestedTensor):
        return 0 if value.batch_first else min(1, value.ndim - 1)
    return 0


def _pair_lengths(reference: Tensor) -> Tensor:
    r"""Return per-item pair-axis lengths for a pair-shaped tensor."""
    if isinstance(reference, NestedTensor):
        lengths = reference.element_sizes(device=reference.device)
        if lengths.ndim == 2 and lengths.shape[1] >= 2:
            return lengths[:, 0].to(dtype=torch.long)
    return _token_lengths(reference)


def _msa_depths(msa: Tensor) -> Tensor:
    r"""Return per-item MSA depths for an MSA-shaped tensor."""
    if isinstance(msa, NestedTensor):
        offsets = msa.ragged_level_offsets(0, device=msa.device, dtype=torch.long)
        return offsets.diff()
    return torch.full(
        (msa.shape[0],),
        int(msa.shape[1]),
        device=msa.device,
        dtype=torch.long,
    )


def _flatten_tokens(value: Tensor) -> Tensor:
    r"""Return dense packed token values with the token axis leading."""
    if isinstance(value, NestedTensor):
        return value.values()
    return value.reshape(-1, *value.shape[2:])


def _restore_tokens(reference: Tensor, values: Tensor, *tail_shape: int) -> Tensor:
    r"""Restore a packed token output to the dense or nested layout of ``reference``."""
    if isinstance(reference, NestedTensor):
        return reference.packed_with_static_tail(values.reshape(values.shape[0], *tail_shape))
    batch, length = reference.shape[:2]
    return values.reshape(batch, length, *tail_shape)


def _expand_to_reference(value: Tensor, reference: Tensor) -> Tensor:
    r"""Broadcast a tensor over missing pair axes without padding ragged layouts."""
    if isinstance(reference, NestedTensor):
        return value * torch.ones_like(reference[..., :1])
    return value.expand(*reference.shape[:-1], value.shape[-1])


def _cyclic_pair_offsets(sequence_separation: Tensor, residue_index: Tensor) -> Tensor:
    r"""Apply per-item cyclic relative-position wrapping to a pair offset matrix."""
    lengths = _token_lengths(residue_index).to(device=sequence_separation.device, dtype=sequence_separation.dtype)
    view = lengths.reshape((-1, 1, 1))
    return (sequence_separation + view // 2) % view - view // 2


def _sequence_separation(residue_index: Tensor, cyclic: bool = False) -> Tensor:
    r"""Return the signed one-residue sequence-separation pair feature."""
    sequence_separation = residue_index[:, None, :] - residue_index[:, :, None]
    if cyclic:
        sequence_separation = _cyclic_pair_offsets(sequence_separation, residue_index)
    sign = torch.sign(sequence_separation)
    neighbour = torch.abs(sequence_separation)
    neighbour = torch.where(neighbour > 1, torch.zeros_like(neighbour), neighbour)
    return (sign * neighbour).unsqueeze(-1)


def _target_scores(plddt: Tensor) -> Tensor:
    r"""Return per-target mean pLDDT scores for dense or nested batches."""
    if isinstance(plddt, NestedTensor):
        values = plddt.values()
        offsets = plddt.packed_offsets(device=plddt.device)
        lengths = offsets.diff().to(dtype=torch.long, device=plddt.device)
        sums = torch.segment_reduce(values, "sum", lengths=lengths, unsafe=True)
        return sums / lengths.to(dtype=values.dtype).clamp_min(1)
    return plddt.mean(dim=-1)


def _select_output(
    previous: RosettaFold2Output,
    current: RosettaFold2Output,
    choose: Tensor,
) -> RosettaFold2Output:
    r"""Select per-target fields from ``current`` where ``choose`` is true, else ``previous``."""
    fields: dict[str, Tensor] = {}
    for name in get_annotations(RosettaFold2Output):
        old = getattr(previous, name)
        new = getattr(current, name)
        if new is None or old is None:
            fields[name] = new if new is not None else old
            continue
        if isinstance(new, NestedTensor):
            batch_index = new.packed_batch_indices(device=new.device)
            mask = choose[batch_index]
            mask = mask.reshape((batch_index.numel(),) + (1,) * (new.values().ndim - 1))
            fields[name] = new.packed_like(torch.where(mask, new.values(), old.values()))
        else:
            mask = choose.reshape((choose.numel(),) + (1,) * (new.ndim - 1))
            fields[name] = torch.where(mask, new, old)
    return RosettaFold2Output(**fields, batch_size=list(current.batch_size))  # type: ignore[call-arg, arg-type]


def _decode_pae_logits(logits: Tensor) -> Tensor:
    r"""Decode PAE logits with upstream ``linspace(0.5, 31.5, nbin)`` bin centers."""
    bins = torch.linspace(
        0.5,
        31.5,
        int(logits.shape[1]),
        dtype=logits.dtype,
        device=logits.device,
    )
    if isinstance(logits, NestedTensor):
        moved = logits.movedim(1, -1)
        values = moved.values().softmax(dim=-1)
        decoded = (values * bins).sum(dim=-1)
        return moved.packed_with_static_tail(decoded)
    probabilities = logits.movedim(1, -1).softmax(dim=-1)
    return (probabilities * bins).sum(dim=-1)


def _generate_c_symmetry(angs, eps=1e-6):
    L = angs.shape[0]
    rotations = torch.eye(3, device=angs.device).repeat(L, 1, 1)
    rotations[:, 1, 1] = torch.cos(angs)
    rotations[:, 1, 2] = -torch.sin(angs)
    rotations[:, 2, 1] = torch.sin(angs)
    rotations[:, 2, 2] = torch.cos(angs)
    return rotations


def _generate_d_symmetry(angs, eps=1e-6):
    L = angs.shape[0]
    rotations = torch.eye(3, device=angs.device).repeat(2 * L, 1, 1)
    rotations[:L, 1, 1] = torch.cos(angs)
    rotations[:L, 1, 2] = -torch.sin(angs)
    rotations[:L, 2, 1] = torch.sin(angs)
    rotations[:L, 2, 2] = torch.cos(angs)
    Rx = torch.tensor([[-1.0, 0, 0], [0, -1, 0], [0, 0, 1]], device=angs.device)
    rotations[L:] = torch.einsum("ij,bjk->bik", Rx, rotations[:L])
    return rotations


def _find_symmetry_subunits(coordinate_values, rotations, metasymm):
    center_of_mass = coordinate_values[:, :, 1].sum(dim=-2)
    rotated_centers = torch.einsum("sij,bj->si", rotations, center_of_mass)

    subgroup_sets, neighbor_counts = metasymm

    subunit_groups = []
    for i in range(len(subgroup_sets)):
        center_distances = torch.linalg.norm(rotated_centers[0, :] - rotated_centers[subgroup_sets[i], :], dim=-1)
        _, selected_subunits = torch.topk(center_distances, neighbor_counts[i], largest=False)
        selected_subunits, _ = torch.sort(subgroup_sets[i][selected_subunits])
        subunit_groups.append(selected_subunits)

    subunit_groups = torch.cat(subunit_groups)
    new_coordinates = torch.einsum("sij,braj->bsrai", rotations[subunit_groups], coordinate_values).reshape(
        coordinate_values.shape[0], -1, coordinate_values.shape[2], 3
    )
    return new_coordinates, subunit_groups


def _symmetry_group_table(rotations: Tensor) -> Tensor:
    r"""Return the group multiplication table indexing ``rotations_j.T @ rotations_i``."""
    products = torch.einsum("jba,ibl->ijal", rotations, rotations)
    distance = (products[:, :, None] - rotations[None, None]).abs().amax(dim=(-2, -1))
    return distance.argmin(dim=-1)


def _symmetry_subunit_matrix(symmetry_id, *, radius: float):
    order: tuple[int, ...]
    if symmetry_id[0] == "C":
        num_subunits = int(symmetry_id[1:])
        symmetry_matrix = (torch.arange(num_subunits)[:, None] - torch.arange(num_subunits)[None, :]) % num_subunits
        angles = torch.linspace(0, 2 * np.pi, num_subunits + 1)[:num_subunits]
        rotations = _generate_c_symmetry(angles)

        metasymm = ([torch.arange(num_subunits)], [min(3, num_subunits)])

        if num_subunits == 1:
            D = 0.0
        else:
            estimate_radius = 2.0 * radius
            theta = 2.0 * np.pi / num_subunits
            D = estimate_radius / np.sin(theta / 2)

        offset = torch.tensor([0.0, 0.0, float(D)])
    elif symmetry_id[0] == "D":
        num_subunits = int(symmetry_id[1:])
        cyclic_block = (torch.arange(num_subunits)[:, None] - torch.arange(num_subunits)[None, :]) % num_subunits
        symmetry_matrix = torch.zeros((2 * num_subunits, 2 * num_subunits), dtype=torch.long)
        symmetry_matrix[:num_subunits, :num_subunits] = cyclic_block
        symmetry_matrix[:num_subunits, num_subunits:] = cyclic_block + num_subunits
        symmetry_matrix[num_subunits:, :num_subunits] = cyclic_block + num_subunits
        symmetry_matrix[num_subunits:, num_subunits:] = cyclic_block
        angles = torch.linspace(0, 2 * np.pi, num_subunits + 1)[:num_subunits]
        rotations = _generate_d_symmetry(angles)

        metasymm = ([torch.arange(num_subunits), num_subunits + torch.arange(num_subunits)], [min(3, num_subunits), 2])
        estimate_radius = 2.0 * radius
        theta1 = 2.0 * np.pi / num_subunits
        theta2 = np.pi
        offset_one = estimate_radius / np.sin(theta1 / 2)
        offset_two = estimate_radius / np.sin(theta2 / 2)
        offset = torch.tensor([float(offset_two), 0.0, float(offset_one)])
    elif symmetry_id == "T":
        order = (0, 11, 10, 1, 2, 3, 6, 4, 5, 8, 7, 9)
        rotations = torch.stack(point_group_rotations("tetrahedral"))[torch.tensor(order)]
        symmetry_matrix = _symmetry_group_table(rotations)

        estimate_radius = 4.0 * radius
        offset = torch.tensor([1.0, 0.0, 0.0])
        offset = estimate_radius * offset / torch.linalg.norm(offset)
        metasymm = ([torch.arange(12)], [6])

    elif symmetry_id == "O":
        order = (0, 22, 12, 10, 5, 18, 17, 6, 2, 19, 11, 16, 1, 23, 8, 15, 9, 13, 21, 3, 4, 14, 7, 20)
        rotations = torch.stack(point_group_rotations("octahedral"))[torch.tensor(order)]
        symmetry_matrix = _symmetry_group_table(rotations)

        estimate_radius = 6.0 * radius
        offset = torch.tensor([1.0, 0.0, 0.0])
        offset = estimate_radius * offset / torch.linalg.norm(offset)
        metasymm = ([torch.arange(24)], [6])
    elif symmetry_id == "I":
        order = (
            0,
            11,
            53,
            56,
            14,
            36,
            28,
            2,
            13,
            47,
            49,
            42,
            32,
            8,
            15,
            20,
            25,
            51,
            35,
            46,
            45,
            34,
            48,
            22,
            19,
            30,
            57,
            37,
            38,
            58,
            6,
            9,
            21,
            26,
            18,
            54,
            12,
            1,
            17,
            59,
            50,
            16,
            7,
            29,
            41,
            3,
            23,
            31,
            24,
            4,
            52,
            27,
            55,
            43,
            40,
            33,
            39,
            44,
            10,
            5,
        )
        rotations = torch.stack(point_group_rotations("icosahedral"))[torch.tensor(order)]
        symmetry_matrix = _symmetry_group_table(rotations)

        estimate_radius = 10.0 * radius
        offset = torch.tensor([1.0, 0.0, 0.0])
        offset = estimate_radius * offset / torch.linalg.norm(offset)
        metasymm = ([torch.arange(60)], [6])
    else:
        fail(
            "value_invalid",
            RequestRef("symmetry", repr(symmetry_id)),
            expected="T, O, I, C<n>, or D<n>",
        )

    return symmetry_matrix, rotations, metasymm, offset


class _ProteinGeometry(NamedTuple):
    r"""Reference data indexed by compact protein chemistry row."""

    base_indices: Tensor
    base_transforms: Tensor
    base_coordinates: Tensor
    torsion_indices: Tensor
    torsion_can_flip: Tensor
    reference_angles: Tensor


@cache
def _protein_geometry() -> _ProteinGeometry:
    r"""Build the shared CPU reference tensors once, independently of the model's device."""
    num_rows = len(aa2long)
    num_atoms = len(aa2long[0])
    base_indices = torch.zeros((num_rows, num_atoms), dtype=torch.long, device="cpu")
    torsion_indices = torch.zeros((num_rows, 4, 4), dtype=torch.long, device="cpu")
    torsion_can_flip = torch.zeros((num_rows, 10), dtype=torch.bool, device="cpu")
    default_dtype = torch.get_default_dtype()
    base_coordinates = torch.ones((num_rows, num_atoms, 4), dtype=default_dtype, device="cpu")
    base_transforms = torch.eye(4, dtype=default_dtype, device="cpu").repeat(num_rows, 7, 1, 1)
    reference_angles = torch.ones((num_rows, 3, 2), dtype=default_dtype, device="cpu")
    x_axis = base_coordinates.new_tensor([1.0, 0.0, 0.0])
    for row, atom_names in enumerate(aa2long):
        positions = base_coordinates[row, :, :3]
        for name, base, coordinates in ideal_coords[row]:
            index = atom_names.index(name)
            base_indices[row, index] = cast(int, base)
            positions[index] = positions.new_tensor(coordinates)

        transforms = base_transforms[row]
        transforms[1, :3, :3] = make_frame(positions[0] - positions[1], x_axis)
        transforms[1, :3, 3] = positions[0]
        transforms[2, :3, :3] = make_frame(positions[2] - positions[1], positions[1] - positions[0])
        transforms[2, :3, 3] = positions[2]
        for index, names in enumerate(torsions[row]):
            if names is None:
                continue
            indices = [atom_names.index(name) for name in names]
            torsion_indices[row, index] = torsion_indices.new_tensor(indices)
            torsion_can_flip[row, index + 3] = any(
                position != aa2longalt[row].index(name) for position, name in zip(indices, names, strict=True)
            )
            first, second, third, _ = indices
            if index == 0 or (index == 2 and row in (aa2num["TYR"], aa2num["HIS"])):
                frame = make_frame(positions[third] - positions[second], positions[first] - positions[second])
            else:
                frame = make_frame(positions[third], -x_axis)
            transforms[index + 3, :3, :3] = frame
            transforms[index + 3, :3, 3] = positions[third]

        midpoint = 0.5 * (positions[0] + positions[2])
        direction = positions[2] - positions[0]
        perpendicular = direction - torch.dot(direction, midpoint) / torch.dot(midpoint, midpoint) * midpoint
        reference_angles[row, 0] = angle_features(positions[4] - positions[1], midpoint - positions[1])
        reference_angles[row, 1] = angle_features(positions[4] - positions[1], perpendicular)
        reference_angles[row, 2] = angle_features(positions[5], -x_axis)
    torsion_can_flip[aa2num["HIS"], 4] = False
    return _ProteinGeometry(
        base_indices, base_transforms, base_coordinates, torsion_indices, torsion_can_flip, reference_angles
    )


class _RecycleState(NamedTuple):
    r"""Internal recycling representation carried between folding cycles."""

    msa_features: Tensor
    pair_features: Tensor
    state_features: Tensor
    coordinates: Tensor
    symmetry_subunit_map: Tensor | None = None


def _init_RosettaFold2Trunk(module: RosettaFold2Trunk) -> None:
    lecun_normal_(module.state_projection.weight)
    nn.init.zeros_(module.state_projection.bias)
    for block in (*module.extra_blocks, *module.main_blocks):
        _initialize_parameters(block)
    lecun_normal_(module.refiner_state_projection.weight)
    nn.init.zeros_(module.refiner_state_projection.bias)
    if module.num_refinement_blocks > 0:
        _initialize_parameters(module.refiner)


def _init_RosettaFold2InputEmbeddings(module: RosettaFold2InputEmbeddings) -> None:
    lecun_normal_(module.latent_msa_projection.weight)
    lecun_normal_(module.latent_msa_query_embedding.weight)
    lecun_normal_(module.pair_left_embedding.weight)
    lecun_normal_(module.pair_right_embedding.weight)
    lecun_normal_(module.state_embedding.weight)
    lecun_normal_(module.extra_msa_projection.weight)
    lecun_normal_(module.extra_msa_query_embedding.weight)
    nn.init.zeros_(module.latent_msa_projection.bias)
    nn.init.zeros_(module.extra_msa_projection.bias)


def _init_RosettaFold2Recycling(module: RosettaFold2Recycling) -> None:
    lecun_normal_(module.distance_projection.weight)
    nn.init.zeros_(module.distance_projection.bias)


def _init_RosettaFold2TemplateEmbedding(module: RosettaFold2TemplateEmbedding) -> None:
    lecun_normal_(module.template_pair_projection.weight)
    nn.init.zeros_(module.template_pair_projection.bias)
    _initialize_parameters(module.template_pair_stack)
    nn.init.kaiming_normal_(module.template_1d_projection.weight, nonlinearity="relu")
    nn.init.zeros_(module.template_1d_projection.bias)


def _init_RosettaFold2TemplatePairStack(module: RosettaFold2TemplatePairStack) -> None:
    lecun_normal_(module.single_projection.weight)
    nn.init.zeros_(module.single_projection.bias)
    for block in module.blocks:
        _initialize_parameters(cast(RosettaFold2PairUpdate, block))


def _init_RosettaFold2Block(module: RosettaFold2Block) -> None:
    _initialize_parameters(module.msa_update)
    _initialize_parameters(module.msa_to_pair)
    _initialize_parameters(module.pair_update)
    _initialize_parameters(module.structure_update)


def _init_RosettaFold2MsaUpdate(module: RosettaFold2MsaUpdate) -> None:
    lecun_normal_(module.pair_bias_projection.weight)
    lecun_normal_(module.state_projection.weight)
    nn.init.zeros_(module.pair_bias_projection.bias)
    nn.init.zeros_(module.state_projection.bias)


def _init_RosettaFold2MsaToPair(module: RosettaFold2MsaToPair) -> None:
    lecun_normal_(module.left_projection.weight)
    lecun_normal_(module.right_projection.weight)
    nn.init.zeros_(module.left_projection.bias)
    nn.init.zeros_(module.right_projection.bias)
    nn.init.zeros_(module.output_projection.weight)
    nn.init.zeros_(module.output_projection.bias)


def _init_RosettaFold2PairUpdate(module: RosettaFold2PairUpdate) -> None:
    lecun_normal_(module.left_projection.weight)
    nn.init.zeros_(module.left_projection.bias)
    lecun_normal_(module.right_projection.weight)
    nn.init.zeros_(module.right_projection.bias)
    nn.init.zeros_(module.gate_projection.weight)
    nn.init.ones_(module.gate_projection.bias)
    lecun_normal_(module.radial_projection.weight)
    nn.init.zeros_(module.radial_projection.bias)


def _init_RosettaFold2StructureUpdate(module: RosettaFold2StructureUpdate) -> None:
    lecun_normal_(module.node_projection.weight)
    lecun_normal_(module.edge_projection.weight)
    nn.init.zeros_(module.node_projection.bias)
    nn.init.zeros_(module.edge_projection.bias)
    _initialize_parameters(module.torsion_head)


def _init_RosettaFold2DistogramHead(module: RosettaFold2DistogramHead) -> None:
    nn.init.zeros_(module.symmetric_projection.weight)
    nn.init.zeros_(module.asymmetric_projection.weight)
    nn.init.zeros_(module.symmetric_projection.bias)
    nn.init.zeros_(module.asymmetric_projection.bias)


def _init_RosettaFold2MaskedTokenHead(module: RosettaFold2MaskedTokenHead) -> None:
    nn.init.zeros_(module.projection.weight)
    nn.init.zeros_(module.projection.bias)


def _init_RosettaFold2LddtHead(module: RosettaFold2LddtHead) -> None:
    nn.init.zeros_(module.projection.weight)
    nn.init.zeros_(module.projection.bias)
    if module.hidden_size is not None:
        nn.init.kaiming_normal_(module.input_projection.weight, nonlinearity="relu")
        nn.init.zeros_(module.input_projection.bias)
        nn.init.kaiming_normal_(module.hidden_projection.weight, nonlinearity="relu")
        nn.init.zeros_(module.hidden_projection.bias)


def _init_RosettaFold2PaeHead(module: RosettaFold2PaeHead) -> None:
    nn.init.zeros_(module.projection.weight)
    nn.init.zeros_(module.projection.bias)


def _init_RosettaFold2PaeBinderHead(module: RosettaFold2PaeBinderHead) -> None:
    nn.init.zeros_(module.output_projection.weight)
    nn.init.zeros_(module.output_projection.bias)


def _init_RosettaFold2ResolvedHead(module: RosettaFold2ResolvedHead) -> None:
    nn.init.zeros_(module.projection.weight)
    nn.init.zeros_(module.projection.bias)


def _init_RosettaFold2SidechainBlock(module: RosettaFold2SidechainBlock) -> None:
    nn.init.kaiming_normal_(module.feed_forward.input_projection.weight, nonlinearity="relu")
    nn.init.zeros_(module.feed_forward.input_projection.bias)
    nn.init.zeros_(module.feed_forward.output_projection.weight)
    nn.init.zeros_(module.feed_forward.output_projection.bias)


def _init_RosettaFold2SidechainHead(module: RosettaFold2SidechainHead) -> None:
    lecun_normal_(module.msa_projection.weight)
    nn.init.zeros_(module.msa_projection.bias)
    lecun_normal_(module.state_projection.weight)
    nn.init.zeros_(module.state_projection.bias)
    for block in module.blocks:
        _initialize_parameters(cast(RosettaFold2SidechainBlock, block))
    lecun_normal_(module.output_projection.weight)
    nn.init.zeros_(module.output_projection.bias)


_PARAMETER_INITIALIZERS: dict[type[nn.Module], Callable[[Any], None]] = {
    RosettaFold2Trunk: _init_RosettaFold2Trunk,
    RosettaFold2InputEmbeddings: _init_RosettaFold2InputEmbeddings,
    RosettaFold2Recycling: _init_RosettaFold2Recycling,
    RosettaFold2TemplateEmbedding: _init_RosettaFold2TemplateEmbedding,
    RosettaFold2TemplatePairStack: _init_RosettaFold2TemplatePairStack,
    RosettaFold2Block: _init_RosettaFold2Block,
    RosettaFold2MsaUpdate: _init_RosettaFold2MsaUpdate,
    RosettaFold2MsaToPair: _init_RosettaFold2MsaToPair,
    RosettaFold2PairUpdate: _init_RosettaFold2PairUpdate,
    RosettaFold2StructureUpdate: _init_RosettaFold2StructureUpdate,
    RosettaFold2DistogramHead: _init_RosettaFold2DistogramHead,
    RosettaFold2MaskedTokenHead: _init_RosettaFold2MaskedTokenHead,
    RosettaFold2LddtHead: _init_RosettaFold2LddtHead,
    RosettaFold2PaeHead: _init_RosettaFold2PaeHead,
    RosettaFold2PaeBinderHead: _init_RosettaFold2PaeBinderHead,
    RosettaFold2ResolvedHead: _init_RosettaFold2ResolvedHead,
    RosettaFold2SidechainBlock: _init_RosettaFold2SidechainBlock,
    RosettaFold2SidechainHead: _init_RosettaFold2SidechainHead,
}


def _initialize_parameters(module: nn.Module) -> None:
    r"""Apply one module's custom parameter initialization through its class initializer."""
    for cls in type(module).__mro__:
        initializer = _PARAMETER_INITIALIZERS.get(cls)
        if initializer is not None:
            initializer(module)
            return
    reset = getattr(module, "reset_parameters", None)
    if callable(reset):
        reset()


@tensorclass
class RosettaFold2StructureTarget:
    r"""
    Canonical all-atom coordinate truth for RoseTTAFold2.

    Attributes:
        coordinates: Target atom-slot coordinates with shape ``(B, L, 27, 3)``.
        coordinate_mask: Resolved coordinate mask with shape ``(B, L, 27)``.
        token_mask: Token validity mask with shape ``(B, L)``.
    """

    coordinates: Tensor = field(metadata={"ragged_dims": (0,)})
    coordinate_mask: Tensor = field(metadata={"ragged_dims": (0,)})
    token_mask: Tensor = field(metadata={"ragged_dims": (0,)})


@tensorclass
class RosettaFold2Input:
    r"""
    Numerical input features for RoseTTAFold2.

    The leading axis is the batch axis. Processor-prepared clustered and extra MSA
    features and masked/unmasked query token indices carry the configured cycle axis
    ``(B, C, ...)``. A single dense batch tensor (already batched on its leading axis
    and not passed through ``collate``) may omit the cycle axis to reuse one tensor
    for every recycle; batched dense or ragged samples passed through shared
    ``collate`` must include the cycle axis because the declared ragged metadata is
    cycle-aware. Template tensors do not carry a cycle axis. All tensors in one input
    share the same device. Required fields use one consistent dense or ``NestedTensor``
    layout; ragged batches store optional recycled fields with the same layout.

    Attributes:
        clustered_msa_features: Clustered MSA features with shape
            ``(B[, C], N, L, 2 * len(TOKENS) + 4)``.
        extra_msa_features: Extra MSA features with shape
            ``(B[, C], N_extra, L, len(TOKENS) + 3)``.
        token_index: Masked query canonical token indices with shape ``(B[, C], L)`` used
            for MSA embedding.
        unmasked_token_index: Unmasked query canonical token indices with shape
            ``(B[, C], L)`` used for trunk and all-atom chemistry reconstruction.
        initial_coordinates: Initial all-atom coordinates with shape ``(B, L, 27, 3)``. Observed
            target atoms are used where available, shared reference conformers fill missing
            heavy atoms, and unavailable slots are zero; the first three slots are N, CA, and C.
        residue_index: Per-token chain residue indices with shape ``(B, L)``.
        same_chain_indicator: Same-chain pair indicator with shape ``(B, L, L)``.
        template_1d_features: Template single features with shape
            ``(B, T, L, len(TOKENS) + 1)`` (73 channels: canonical token classes plus
            confidence).
        template_2d_features: Template pair features with shape
            ``(B, T, L, L, 44)`` from ``xyz_to_t2d`` (37 distance bins, 6 orientation
            channels, 1 pair mask).
        template_coordinates: Template C-alpha coordinates with shape ``(B, T, L, 3)``.
        template_torsion_features: Template torsion features with shape
            ``(B, T, L, 3 * num_torsions)``.
        template_pair_mask: Template pair mask with shape ``(B, T, L, L)``.
        previous_msa_features: Optional recycled MSA features with shape ``(B, L, msa_size)``.
        previous_pair_features: Optional recycled pair features with shape
            ``(B, L, L, pair_size)``.
        previous_state_features: Optional recycled state features with shape
            ``(B, L, state_size)``.
        recycle_coordinate_mask: Optional coordinate-pair recycle mask with shape ``(B, L, L)``.
        symmetry_ids: Optional symmetry operation category matrix with shape ``(O, O)``.
        symmetry_subunit_map: Optional symmetry subunit selection with shape ``(num_subunits,)``.
        symmetry_rotations: Optional symmetry rotation matrices with shape ``(O, 3, 3)``.
        symmetry_metadata: Optional symmetry metadata tuple of subgroup tensors and neighbor counts.
    """

    clustered_msa_features: Tensor = field(metadata={"ragged_dims": (1, 2)})
    extra_msa_features: Tensor = field(metadata={"ragged_dims": (1, 2)})
    token_index: Tensor = field(metadata={"ragged_dims": (1,)})
    unmasked_token_index: Tensor = field(metadata={"ragged_dims": (1,)})
    initial_coordinates: Tensor = field(metadata={"ragged_dims": (0,)})
    residue_index: Tensor = field(metadata={"ragged_dims": (0,)})
    same_chain_indicator: Tensor = field(metadata={"ragged_dims": (0, 1)})
    template_1d_features: Tensor = field(metadata={"ragged_dims": (1,)})
    template_2d_features: Tensor = field(metadata={"ragged_dims": (1, 2)})
    template_coordinates: Tensor = field(metadata={"ragged_dims": (1,)})
    template_torsion_features: Tensor = field(metadata={"ragged_dims": (1,)})
    template_pair_mask: Tensor = field(metadata={"ragged_dims": (1, 2)})
    previous_msa_features: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})
    previous_pair_features: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    previous_state_features: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})
    recycle_coordinate_mask: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    symmetry_ids: Tensor | None = field(default=None, metadata={"ragged_dims": ()})
    symmetry_subunit_map: Tensor | None = field(default=None, metadata={"ragged_dims": ()})
    symmetry_rotations: Tensor | None = field(default=None, metadata={"ragged_dims": ()})
    symmetry_metadata: Any = field(default=None, metadata={"ragged_dims": ()})


class RosettaFold2Output(TensorCollection):
    r"""
    Predictions and confidence logits from one RoseTTAFold2 pass.

    Attributes:
        coordinates: Final all-atom coordinates with shape ``(B, L, 27, 3)`` in
            angstroms.
        frame_updates: Stacked coordinates transformed by each update frame
            with shape ``(B, S, L, 27, 3)``.
        torsion_updates: Stacked torsion cosine/sine pairs with shape
            ``(B, S, L, 10, 2)``.
        distogram_logits: Token-pair distance logits with shape
            ``(B, num_distance_bins, L, L)``.
        omega_logits: Planar-orientation logits with shape
            ``(B, num_omega_bins, L, L)``.
        theta_logits: Dihedral-orientation logits with shape
            ``(B, num_theta_bins, L, L)``.
        phi_logits: Dihedral-orientation logits with shape
            ``(B, num_phi_bins, L, L)``.
        masked_token_logits: Masked-token logits with shape
            ``(B, len(TOKENS), N * L)`` in canonical token order.
        pae_logits: Predicted aligned error logits with shape
            ``(B, num_pae_bins, L, L)``.
        binder_probability: Binder probability with shape ``(B, 1)``.
        plddt_logits: Per-token pLDDT-bin logits with shape ``(B, num_plddt_bins, L)``.
        resolved_logits: Per-token experimentally-resolved logits with shape ``(B, L)``.
        msa: Final query MSA representation with shape ``(B, L, msa_size)``.
        pair: Final pair representation with shape ``(B, L, L, pair_size)``.
        state: Final single-state representation with shape ``(B, L, state_size)``.
        symmetry_subunit_map: Final symmetry subunit selection returned by the trunk.

    Notes:
        Ragged inputs return ``NestedTensor`` values carrying their natural ragged token
        and pair axes with the leading batch axis preserved; ``binder_probability``
        remains dense ``(B, 1)``. For a ragged token output, indexing item ``b`` yields
        the target's actual element shape, omitting the leading batch axis: coordinates
        ``(L_b, 27, 3)``, frame updates ``(S, L_b, 27, 3)``, torsion updates
        ``(S, L_b, 10, 2)``, and pairwise logits ``(num_distogram_bins, L_b, L_b)``. Unavailable
        initial/template slot coordinates are projected to zero; confidence logits and
        decoded confidence values remain finite.
    """

    coordinates: Tensor
    frame_updates: Tensor
    torsion_updates: Tensor
    distogram_logits: Tensor
    omega_logits: Tensor
    theta_logits: Tensor
    phi_logits: Tensor
    masked_token_logits: Tensor
    pae_logits: Tensor
    binder_probability: Tensor
    plddt_logits: Tensor
    resolved_logits: Tensor
    msa: Tensor
    pair: Tensor
    state: Tensor
    symmetry_subunit_map: Tensor | None = None

    @property
    def logits(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        r"""Return distance and orientation logits in distogram, omega, theta, phi order."""
        return self.distogram_logits, self.omega_logits, self.theta_logits, self.phi_logits

    @property
    def plddt(self) -> Tensor:
        r"""Decode expected per-token pLDDT on the ``0--100`` scale."""
        return plddt_from_logits(self.plddt_logits.movedim(1, -1))

    @property
    def pae(self) -> Tensor:
        r"""Decode expected aligned error in angstroms using upstream bin centers."""
        return _decode_pae_logits(self.pae_logits)

    @property
    def distogram_probabilities(self) -> Tensor:
        r"""Return distance-bin probabilities with shape ``(B, K, L, L)`` for ``K`` configured bins."""
        return self.distogram_logits.softmax(dim=1)
