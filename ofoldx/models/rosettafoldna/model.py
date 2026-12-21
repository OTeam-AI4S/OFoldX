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

r"""PyTorch RoseTTAFold2NA model."""

from __future__ import annotations

import operator
from collections.abc import Callable
from dataclasses import field
from inspect import get_annotations
from typing import Any, cast

import torch
import torch.nn as nn
from danling.tensors import NestedTensor
from tensordict import tensorclass
from torch import Tensor
from torch.nn import functional as F

from ...chemistry.payload import ChemistryProfile
from ...chemistry.profile import (
    NTOTALDOFS,
    canonical_chemistry_rows,
    get_chem_data,
    lennard_jones_correction_parameters,
    lennard_jones_parameters,
)
from ...data.tokenization import TOKEN_INDEX, TOKENS
from ...errors import RequestRef, fail
from ...functions.atom.coordinates import torsion_mask
from ...functions.chemistry import angle_features, dihedral_features, is_nucleic_token
from ...functions.embedding.position import sequence_separation
from ...functions.geometry import (
    make_axis_rotation,
    make_rotation_x,
    make_rotation_z,
    pairwise_distance,
    unit_quaternion_to_rotation,
)
from ...functions.losses.structure import backbone_bond_geometry_gradient, lennard_jones_gradient
from ...functions.neighbors import make_full_graph, make_topk_graph
from ...functions.radial import gaussian_radial_basis, uniform_radial_basis
from ...functions.residue.nucleic import idealize_reference_frame, rigid_from_3_points
from ...metrics import categorical_mean
from ...modules.attention.axial import (
    Attention,
    AxialMsaColumnAttention,
    AxialMsaColumnGlobalAttention,
    AxialMsaRowAttentionWithBias,
    AxialTransition,
    BiasedAxialAttention,
    SequenceWeight,
)
from ...modules.dropout import AxialDropout
from ...modules.feedforward import FeedForward
from ...modules.init import lecun_normal_
from ...modules.normalization import LayerNorm
from ...modules.se3 import Se3Transformer
from ..base import Model
from ..tensors import TensorCollection
from .config import (
    TEMPLATE_TORSION_CHANNELS,
    RosettaFoldNAConfig,
    RosettaFoldNASe3Config,
    template_1d_feature_size,
    template_2d_feature_size,
)


class RosettaFoldNAModel(Model):
    r"""
    Predict protein-nucleic acid complex structures with RoseTTAFold2NA.

    Training ``forward`` accepts [`RosettaFoldNAInput`][] and [`RosettaFoldNAStructureTarget`][].
    It returns [`RosettaFoldNAOutput`][].
    Sampling returns [`RosettaFoldNAOutput`][].
    [`RosettaFoldNAPipeline`][ofoldx.models.rosettafoldna.RosettaFoldNAPipeline] prepares inputs and
    decodes predictions into public results.

    Args:
        config: Model architecture and inference configuration.

    Notes:
        Inputs use the 72 canonical token classes of ``ofoldx.data.tokenization.TOKENS`` for
        protein, RNA, and DNA polymer residues; non-polymer and non-standard per-atom components
        are excluded from the model token axis by the paired processor. Inference is
        deterministic. Training uses the registered canonical training contract with all-atom
        coordinate truth, upstream masked-token masks, and the released multitask objective.

        Initial coordinates follow template slot zero (one canonical blank slot when no
        template evidence is supplied) and initial torsions are zero; template torsions are
        carried in the template feature fields.
        Dense tensors use their supplied batch and feature extents; batched dense inputs
        collated through shared ``collate`` require the cycle axis. Ragged batches use
        ``danling.tensors.NestedTensor`` fields for variable token, MSA, template, and pair
        extents; nested inputs preserve nested prediction fields on those axes while
        per-target scalar fields stay dense ``(B, ...)``. Per-target best-cycle selection is
        applied across recycling passes.

    Examples:
        >>> import torch
        >>> from ofoldx.models.rosettafoldna import RosettaFoldNAConfig, RosettaFoldNAModel
        >>> with torch.device("meta"):
        ...     model = RosettaFoldNAModel(RosettaFoldNAConfig())
        >>> model.training
        True
    """

    config_class = RosettaFoldNAConfig
    config: RosettaFoldNAConfig

    def __init__(self, config: RosettaFoldNAConfig | None = None) -> None:
        config = self.config_class() if config is None else config
        config.validate()
        super().__init__(config)
        state_size = config.state_size
        self.input_embeddings = RosettaFoldNAInputEmbeddings(
            msa_size=config.msa_size,
            extra_msa_size=config.extra_msa_size,
            pair_size=config.pair_size,
            state_size=state_size,
            vocab_size=len(TOKENS),
            min_position=config.relative_position_min,
            max_position=config.relative_position_max,
        )
        self.recycling = RosettaFoldNARecycling(
            msa_size=config.msa_size,
            pair_size=config.pair_size,
            input_state_size=state_size,
            output_state_size=state_size,
        )
        self.template_embedder = RosettaFoldNATemplateEmbedding(
            template_1d_channels=config.template_1d_channels,
            template_2d_channels=config.template_2d_channels,
            template_torsion_channels=config.template_torsion_channels,
            pair_size=config.pair_size,
            state_size=state_size,
            num_blocks=config.num_template_blocks,
            template_size=config.template_size,
            num_attention_heads=config.num_template_attention_heads,
            head_size=config.template_hidden_size,
            dropout=config.template_dropout,
        )
        self.track = RosettaFoldNATrunk(
            num_extra_blocks=config.num_extra_blocks,
            num_main_blocks=config.num_main_blocks,
            num_refinement_blocks=config.num_refinement_blocks,
            msa_size=config.msa_size,
            extra_msa_size=config.extra_msa_size,
            pair_size=config.pair_size,
            hidden_size=config.hidden_size,
            extra_msa_hidden_size=config.extra_msa_hidden_size,
            num_msa_attention_heads=config.num_msa_attention_heads,
            num_pair_attention_heads=config.num_pair_attention_heads,
            track_se3=config.track_se3,
            refiner_se3=config.refiner_se3,
            refiner_top_k=config.refiner_top_k,
            dropout=config.dropout,
            lennard_jones_linear_fraction=config.lennard_jones_linear_fraction,
            backend=self.backend,
        )
        self.token_head = RosettaFoldNAMaskedTokenHead(config.msa_size)
        self.distance_head = RosettaFoldNADistogramHead(
            config.pair_size,
            num_distance_bins=config.num_distogram_bins,
        )
        self.lddt_head = RosettaFoldNALddtHead(state_size, num_plddt_bins=config.num_plddt_bins)
        self.pae_head = RosettaFoldNAPaeHead(config.pair_size + 2 * state_size, num_pae_bins=config.num_pae_bins)
        self.binder_head = RosettaFoldNAPaeBinderHead(num_pae_bins=config.num_pae_bins)
        self.post_init()

    def initialize_parameters(self) -> None:
        r"""Initialize embeddings, recycling, template, trunk, and output-head parameters."""
        if any(parameter.is_meta for parameter in self.parameters()):
            return
        _initialize_parameters(self.input_embeddings)
        _initialize_parameters(self.recycling)
        _initialize_parameters(self.template_embedder)
        _initialize_parameters(self.track)
        _initialize_parameters(self.token_head)
        _initialize_parameters(self.distance_head)
        _initialize_parameters(self.lddt_head)
        _initialize_parameters(self.pae_head)
        _initialize_parameters(self.binder_head)

    def forward(
        self,
        input: RosettaFoldNAInput,
        target: RosettaFoldNAStructureTarget | None = None,
        *,
        num_recycles: int | None = None,
        use_checkpoint: bool | None = None,
        return_raw: bool = False,
        generator: torch.Generator | None = None,
    ) -> RosettaFoldNAOutput | tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        r"""
        Predict coordinates, representations, and auxiliary logits.

        Args:
            input: Prepared RoseTTAFold2NA input features. Required fields may be dense
                tensors with a shared batch axis or ``NestedTensor`` fields with ragged
                token, MSA, template, and pair axes. Optional recycled fields may be
                ``None`` or use the same dense or nested layout.
            target: Optional slot-layout coordinate truth accepted by the training
                contract; prediction outputs are unchanged by its presence.
            num_recycles: Number of recycle passes, including the final pass. ``None`` uses the
                configured default.
            use_checkpoint: Whether to enable activation checkpointing inside repeated
                blocks. ``None`` selects the current training mode.
            return_raw: Return the raw recycled tensors
                ``(msa, pair, frame_coordinates, state, torsion_angles)``
                of the last cycle instead of decoded outputs.
            generator: Unused deterministic generator argument retained for the shared
                pipeline interface.

        Returns:
            Predicted output tensor collection, or the raw tuple when ``return_raw`` is true.
                Nested inputs return nested ragged fields and dense per-target scalar fields.
        """
        del target, generator
        if not isinstance(input, RosettaFoldNAInput):
            fail("value_invalid", RequestRef("input", type(input).__name__), expected="RosettaFoldNAInput")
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
            initial_torsions = normalized.initial_torsions
            previous_msa_features = normalized.previous_msa_features
            previous_pair_features = normalized.previous_pair_features
            previous_state_features = normalized.previous_state_features
            raw_output: tuple[Tensor, Tensor, Tensor, Tensor, Tensor] | None = None
            best: RosettaFoldNAOutput | None = None
            best_score: Tensor | None = None
            for cycle in range(num_recycles):
                result = self._run_cycle(
                    clustered_msa_features=self._feature_cycle(normalized.clustered_msa_features, cycle),
                    extra_msa_features=self._feature_cycle(normalized.extra_msa_features, cycle),
                    token_index=self._token_cycle(normalized.token_index, cycle),
                    unmasked_token_index=self._token_cycle(normalized.unmasked_token_index, cycle),
                    masked_token_mask=(
                        self._token_cycle(normalized.masked_token_mask, cycle)
                        if normalized.masked_token_mask is not None
                        else None
                    ),
                    initial_coordinates=initial_coordinates,
                    initial_torsions=initial_torsions,
                    residue_index=normalized.residue_index,
                    same_chain_indicator=normalized.same_chain_indicator,
                    template_1d_features=normalized.template_1d_features,
                    template_2d_features=normalized.template_2d_features,
                    template_torsion_features=normalized.template_torsion_features,
                    template_coordinates=normalized.template_coordinates,
                    template_pair_mask=normalized.template_pair_mask,
                    previous_msa_features=previous_msa_features,
                    previous_pair_features=previous_pair_features,
                    previous_state_features=previous_state_features,
                    return_raw=return_raw,
                )
                if return_raw:
                    raw = cast(tuple[Tensor, Tensor, Tensor, Tensor, Tensor], result)
                    raw_output = raw
                    (
                        previous_msa_features,
                        previous_pair_features,
                        initial_coordinates,
                        previous_state_features,
                        initial_torsions,
                    ) = raw
                    continue
                output = cast(RosettaFoldNAOutput, result)
                scores = _target_scores(output.plddt)
                if best is None:
                    best = output
                    best_score = scores
                else:
                    assert best_score is not None
                    choose = scores >= best_score
                    best = _select_output(best, output, choose)
                    best_score = torch.where(choose, scores, best_score)
                if cycle < num_recycles - 1:
                    previous_msa_features = output.msa
                    previous_pair_features = output.pair
                    previous_state_features = output.state
                    initial_coordinates = output.frame_updates[:, -1]
                    initial_torsions = output.torsion_updates[:, -1]
            if return_raw:
                assert raw_output is not None
                return raw_output
            assert best is not None
            return best
        finally:
            modules = [module for module in self.modules() if hasattr(module, "gradient_checkpointing")]
            if len(modules) == len(previous_checkpointing):
                for module, flag in zip(modules, previous_checkpointing, strict=True):
                    setattr(module, "gradient_checkpointing", flag)  # noqa: B010

    @torch.inference_mode()
    def sample(
        self,
        input: RosettaFoldNAInput,
        *,
        num_recycles: int | None = None,
    ) -> RosettaFoldNAOutput:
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
            assert isinstance(output, RosettaFoldNAOutput)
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

    def _run_cycle(
        self,
        *,
        clustered_msa_features: Tensor,
        extra_msa_features: Tensor,
        token_index: Tensor,
        unmasked_token_index: Tensor,
        masked_token_mask: Tensor | None,
        initial_coordinates: Tensor,
        initial_torsions: Tensor,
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
        return_raw: bool,
    ) -> RosettaFoldNAOutput | tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        r"""Run one forward pass over the recycled representations."""
        batch = _batch_size(clustered_msa_features)
        clustered_msa_features, extra_msa_features, pair, state = self.input_embeddings(
            clustered_msa_features,
            extra_msa_features,
            token_index,
            residue_index,
            same_chain_indicator,
        )

        if previous_msa_features is None:
            previous_msa_features = torch.zeros_like(clustered_msa_features[:, 0])
        if previous_pair_features is None:
            previous_pair_features = torch.zeros_like(pair)
        if previous_state_features is None:
            previous_state_features = torch.zeros_like(state)

        msa_recycle, pair_recycle, state_recycle = self.recycling(
            previous_msa_features,
            previous_pair_features,
            initial_coordinates,
            previous_state_features,
            initial_torsions,
        )
        clustered_msa_features = torch.cat(
            (clustered_msa_features[:, :1] + msa_recycle.unsqueeze(1), clustered_msa_features[:, 1:]),
            dim=1,
        )
        pair = pair + pair_recycle
        state = state + state_recycle

        pair, state = self.template_embedder(
            template_1d_features,
            template_2d_features,
            template_torsion_features,
            template_coordinates,
            template_pair_mask,
            pair,
            state,
        )

        msa, pair, frame_updates, torsion_updates, all_atom_coordinates, state = self.track(
            unmasked_token_index,
            clustered_msa_features,
            extra_msa_features,
            pair,
            initial_coordinates[:, :, :3],
            state,
            residue_index,
            same_chain_indicator,
        )

        if return_raw:
            return (
                msa[:, 0],
                pair,
                frame_updates.permute(1, 0, 2, 3, 4)[:, -1],
                state,
                torsion_updates.permute(1, 0, 2, 3, 4)[:, -1],
            )

        masked_token_logits = self.token_head(msa)
        selected_mask = (
            masked_token_mask if masked_token_mask is not None else torch.zeros_like(token_index, dtype=torch.bool)
        )
        distogram_logits, omega_logits, theta_logits, phi_logits = self.distance_head(pair)
        lddt_logits = self.lddt_head(state)
        pae_logits = self.pae_head(pair, state)
        binder_probability = self.binder_head(pae_logits, same_chain_indicator)
        return RosettaFoldNAOutput(
            coordinates=all_atom_coordinates,
            frame_updates=frame_updates.permute(1, 0, 2, 3, 4),
            torsion_updates=torsion_updates.permute(1, 0, 2, 3, 4),
            distogram_logits=distogram_logits,
            omega_logits=omega_logits,
            theta_logits=theta_logits,
            phi_logits=phi_logits,
            masked_token_logits=masked_token_logits,
            masked_token_mask=selected_mask,
            masked_token_targets=unmasked_token_index,
            pae_logits=pae_logits,
            binder_probability=binder_probability,
            lddt_logits=lddt_logits,
            msa=msa[:, 0],
            pair=pair,
            state=state,
            batch_size=[int(batch)],
        )


class RosettaFoldNATrunk(nn.Module):
    r"""Iterative MSA/pair/structure track followed by all-atom SE(3) refinement."""

    _gradient_checkpointing_func: Callable[..., Any]
    all_atom_mask: Tensor
    lennard_jones_parameters: Tensor
    lennard_jones_correction_parameters: Tensor
    num_bonds: Tensor
    hbtypes: Tensor
    hbbaseatoms: Tensor
    hbpolys: Tensor

    def __init__(
        self,
        *,
        num_extra_blocks: int = 4,
        num_main_blocks: int = 32,
        num_refinement_blocks: int = 4,
        msa_size: int = 256,
        extra_msa_size: int = 64,
        pair_size: int = 128,
        hidden_size: int = 32,
        extra_msa_hidden_size: int = 8,
        num_msa_attention_heads: int = 8,
        num_pair_attention_heads: int = 4,
        track_se3: RosettaFoldNASe3Config | None = None,
        refiner_se3: RosettaFoldNASe3Config | None = None,
        refiner_top_k: int = 128,
        dropout: float = 0.0,
        lennard_jones_linear_fraction: float = 0.75,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        track_se3 = RosettaFoldNASe3Config() if track_se3 is None else track_se3
        refiner_se3 = RosettaFoldNASe3Config(num_blocks=2) if refiner_se3 is None else refiner_se3
        self.num_extra_blocks = num_extra_blocks
        self.num_main_blocks = num_main_blocks
        self.num_refinement_blocks = num_refinement_blocks
        self.refiner_top_k = refiner_top_k
        self.lennard_jones_linear_fraction = lennard_jones_linear_fraction
        self.backend = backend
        chemistry = cast(Any, get_chem_data(ChemistryProfile.NUCLEIC_ACID))
        self.register_buffer("all_atom_mask", chemistry.allatom_mask.clone(), persistent=False)
        self.register_buffer(
            "lennard_jones_parameters",
            lennard_jones_parameters(ChemistryProfile.NUCLEIC_ACID).clone(),
            persistent=False,
        )
        self.register_buffer(
            "lennard_jones_correction_parameters",
            lennard_jones_correction_parameters(ChemistryProfile.NUCLEIC_ACID).clone(),
            persistent=False,
        )
        self.register_buffer("num_bonds", chemistry.num_bonds.clone(), persistent=False)
        self.register_buffer("hbtypes", chemistry.hbtypes.clone(), persistent=False)
        self.register_buffer("hbbaseatoms", chemistry.hbbaseatoms.clone(), persistent=False)
        self.register_buffer("hbpolys", chemistry.hbpolys.clone(), persistent=False)
        self.extra_blocks = nn.ModuleList(
            [
                RosettaFoldNABlock(
                    msa_size=extra_msa_size,
                    pair_size=pair_size,
                    num_msa_attention_heads=num_msa_attention_heads,
                    num_pair_attention_heads=num_pair_attention_heads,
                    msa_hidden_size=extra_msa_hidden_size,
                    hidden_size=hidden_size,
                    dropout=dropout,
                    use_global_attention=True,
                    se3_config=track_se3,
                    backend=backend,
                )
                for _ in range(num_extra_blocks)
            ]
        )
        self.main_blocks = nn.ModuleList(
            [
                RosettaFoldNABlock(
                    msa_size=msa_size,
                    pair_size=pair_size,
                    num_msa_attention_heads=num_msa_attention_heads,
                    num_pair_attention_heads=num_pair_attention_heads,
                    hidden_size=hidden_size,
                    dropout=dropout,
                    use_global_attention=False,
                    se3_config=track_se3,
                    backend=backend,
                )
                for _ in range(num_main_blocks)
            ]
        )
        self.refiner: RosettaFoldNAStructureUpdate | None = None
        if num_refinement_blocks > 0:
            self.refiner = RosettaFoldNAStructureUpdate(
                msa_size=msa_size,
                pair_size=pair_size,
                state_size=refiner_se3.output_scalar_size,
                se3_config=refiner_se3,
                extra_invariant_channels=4 * NTOTALDOFS,
                extra_vector_channels=6,
                top_k=refiner_top_k,
                dropout=dropout,
            )
        self.coordinate_converter = RosettaFoldNACoordinateConverter()
        self.gradient_checkpointing = False

    def forward(
        self,
        token_index: Tensor,
        clustered_msa_features: Tensor,
        extra_msa_features: Tensor,
        pair: Tensor,
        initial_coordinates: Tensor,
        state: Tensor,
        residue_index: Tensor,
        same_chain_indicator: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        del same_chain_indicator
        frame_updates: list[Tensor] = []
        torsion_updates: list[Tensor] = []
        for block in self.extra_blocks:
            extra_msa_features, pair, initial_coordinates, state, torsions = block(
                extra_msa_features,
                pair,
                initial_coordinates,
                state,
                residue_index,
            )
            frame_updates.append(initial_coordinates)
            torsion_updates.append(torsions)
        for block in self.main_blocks:
            clustered_msa_features, pair, initial_coordinates, state, torsions = block(
                clustered_msa_features,
                pair,
                initial_coordinates,
                state,
                residue_index,
            )
            frame_updates.append(initial_coordinates)
            torsion_updates.append(torsions)
        if self.refiner is not None:
            checkpointed = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
            for _ in range(self.num_refinement_blocks):
                extra_invariant, extra_vector = self._geometry_gradients(
                    token_index,
                    residue_index,
                    initial_coordinates.detach(),
                    torsions.detach(),
                )
                refiner_inputs = (
                    clustered_msa_features,
                    pair,
                    initial_coordinates.detach(),
                    state,
                    residue_index,
                    extra_invariant,
                    extra_vector,
                )
                if checkpointed:
                    initial_coordinates, state, torsions = self._gradient_checkpointing_func(
                        self.refiner.__call__,
                        *refiner_inputs,
                    )
                else:
                    initial_coordinates, state, torsions = self.refiner(*refiner_inputs)
                frame_updates.append(initial_coordinates)
                torsion_updates.append(torsions)
        all_atom_coordinates = self._all_atom_coordinates(token_index, initial_coordinates, torsions)
        return (
            clustered_msa_features,
            pair,
            torch.stack(frame_updates, dim=0),
            torch.stack(torsion_updates, dim=0),
            all_atom_coordinates,
            state,
        )

    def _geometry_gradients(
        self,
        token_index: Tensor,
        residue_index: Tensor,
        coordinates: Tensor,
        torsions: Tensor,
    ) -> tuple[Tensor, Tensor]:
        r"""Differentiate shared backbone bond and Lennard-Jones restraints per packed item."""
        inference = torch.is_inference_mode_enabled()
        with torch.inference_mode(False):
            token_reference = token_index
            if isinstance(token_index, NestedTensor):
                seq = token_index.values()
                residue_values = residue_index.values()
                raw_coordinates = coordinates.values()
                alpha_values = torsions.values()
                offsets = token_index.packed_offsets(device=raw_coordinates.device, dtype=torch.long)
            else:
                batch, length = token_index.shape[:2]
                seq = token_index.reshape(-1)
                residue_values = residue_index.reshape(-1)
                raw_coordinates = coordinates.reshape(-1, coordinates.shape[-2], coordinates.shape[-1])
                alpha_values = torsions.reshape(-1, torsions.shape[-2], torsions.shape[-1])
                offsets = torch.arange(batch + 1, device=raw_coordinates.device, dtype=torch.long) * length
            if inference:
                seq = seq.clone()
                residue_values = residue_values.clone()
                raw_coordinates = raw_coordinates.detach().clone()
                alpha_values = alpha_values.detach().clone()
            else:
                raw_coordinates = raw_coordinates.detach()
                alpha_values = alpha_values.detach()
            dbonddxyz_parts: list[Tensor] = []
            dbonddalpha_parts: list[Tensor] = []
            dljdxyz_parts: list[Tensor] = []
            dljdalpha_parts: list[Tensor] = []
            for start, stop in zip(offsets[:-1].tolist(), offsets[1:].tolist(), strict=True):
                sequence_i = seq[start:stop]
                index_i = residue_values[start:stop]
                coordinate_values_i = raw_coordinates[start:stop].detach().clone()
                alpha_i = alpha_values[start:stop].detach().clone()
                if coordinate_values_i.numel() == 0:
                    empty_coordinates = coordinate_values_i.new_zeros((0, 3, 3))
                    empty_alpha = alpha_i.new_zeros((0, alpha_i.shape[-2], alpha_i.shape[-1]))
                    dbonddxyz_parts.append(empty_coordinates)
                    dbonddalpha_parts.append(empty_alpha)
                    dljdxyz_parts.append(empty_coordinates)
                    dljdalpha_parts.append(empty_alpha)
                    continue
                dbonddxyz, dbonddalpha = backbone_bond_geometry_gradient(
                    sequence_i.unsqueeze(0),
                    index_i.unsqueeze(0),
                    coordinate_values_i.unsqueeze(0),
                    alpha_i.unsqueeze(0),
                    self.coordinate_converter.compute_all_atom,
                )
                dljdxyz, dljdalpha = lennard_jones_gradient(
                    sequence_i.unsqueeze(0),
                    coordinate_values_i.unsqueeze(0),
                    alpha_i.unsqueeze(0),
                    self.coordinate_converter.compute_all_atom,
                    self.all_atom_mask,
                    self.lennard_jones_parameters,
                    self.lennard_jones_correction_parameters,
                    self.num_bonds,
                    linear_fraction=self.lennard_jones_linear_fraction,
                    training=self.training,
                )
                dbonddxyz_parts.append(dbonddxyz[0])
                dbonddalpha_parts.append(dbonddalpha[0])
                dljdxyz_parts.append(dljdxyz[0])
                dljdalpha_parts.append(dljdalpha[0])
            dbonddxyz = torch.cat(dbonddxyz_parts, dim=0)
            dbonddalpha = torch.cat(dbonddalpha_parts, dim=0)
            dljdxyz = torch.cat(dljdxyz_parts, dim=0)
            dljdalpha = torch.cat(dljdalpha_parts, dim=0)
            total = raw_coordinates.shape[0]
            extra_vector = torch.cat(
                (
                    dbonddxyz.reshape(total, 3, 3),
                    dljdxyz.reshape(total, 3, 3),
                ),
                dim=1,
            )
            extra_invariant = torch.cat(
                (
                    dbonddalpha.reshape(total, 2 * NTOTALDOFS),
                    dljdalpha.reshape(total, 2 * NTOTALDOFS),
                ),
                dim=1,
            )
            extra_invariant = _restore_tokens(token_reference, extra_invariant, -1)
            extra_vector = _restore_tokens(token_reference, extra_vector, 6, 3)
        return extra_invariant, extra_vector

    def _all_atom_coordinates(self, token_index: Tensor, coordinates: Tensor, torsions: Tensor) -> Tensor:
        r"""Compute all-atom coordinates for dense or nested backbone frames."""
        if isinstance(coordinates, NestedTensor):
            tokens = token_index.values().unsqueeze(0)
            frames = coordinates.values().unsqueeze(0)
            angles = torsions.values().unsqueeze(0)
            _, atoms = self.coordinate_converter.compute_all_atom(tokens, frames, angles)
            return coordinates.packed_with_static_tail(atoms[0])
        _, atoms = self.coordinate_converter.compute_all_atom(token_index, coordinates, torsions)
        return atoms


class RosettaFoldNAInputEmbeddings(nn.Module):
    r"""Embed the clustered and extra MSA tracks, query sequence, pair positions, and state."""

    def __init__(
        self,
        *,
        msa_size: int = 256,
        extra_msa_size: int = 64,
        pair_size: int = 128,
        state_size: int = 64,
        vocab_size: int = len(TOKENS),
        min_position: int = -32,
        max_position: int = 32,
    ) -> None:
        super().__init__()
        self.clustered_msa_embedding = RosettaFoldNAClusteredMsaEmbedding(
            msa_size=msa_size,
            pair_size=pair_size,
            state_size=state_size,
            vocab_size=vocab_size,
            min_position=min_position,
            max_position=max_position,
        )
        self.extra_msa_embedding = RosettaFoldNAExtraMsaEmbedding(
            msa_size=extra_msa_size,
            vocab_size=vocab_size,
        )

    def forward(
        self,
        clustered_msa_features: Tensor,
        extra_msa_features: Tensor,
        token_index: Tensor,
        residue_index: Tensor,
        same_chain_indicator: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        msa, pair, state = self.clustered_msa_embedding(
            clustered_msa_features,
            token_index,
            residue_index,
            same_chain_indicator,
        )
        extra_msa_features = self.extra_msa_embedding(extra_msa_features, token_index)
        return msa, extra_msa_features, pair, state


class RosettaFoldNAClusteredMsaEmbedding(nn.Module):
    r"""Embed the clustered MSA, query sequence, pair position, and state track."""

    def __init__(
        self,
        msa_size: int = 256,
        pair_size: int = 128,
        state_size: int = 64,
        vocab_size: int = len(TOKENS),
        min_position: int = -32,
        max_position: int = 32,
    ) -> None:
        super().__init__()
        self.msa_projection = nn.Linear(2 * vocab_size + 4, msa_size)
        self.query_embedding = nn.Embedding(vocab_size, msa_size)
        self.pair_left_embedding = nn.Embedding(vocab_size, pair_size)
        self.pair_right_embedding = nn.Embedding(vocab_size, pair_size)
        self.relative_position_embedding = RosettaFoldNARelativePositionEmbedding(
            pair_size,
            min_position=min_position,
            max_position=max_position,
        )
        self.state_embedding = nn.Embedding(vocab_size, state_size)

    def forward(
        self,
        msa: Tensor,
        token_index: Tensor,
        residue_index: Tensor,
        same_chain_indicator: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        msa = self.msa_projection(msa)
        query = self.query_embedding(token_index).unsqueeze(1)
        msa = msa + query
        left = self.pair_left_embedding(token_index)[:, None]
        right = self.pair_right_embedding(token_index)[:, :, None]
        pair = left + right
        pair = pair + self.relative_position_embedding(residue_index, same_chain_indicator)
        state = self.state_embedding(token_index)
        return msa, pair, state


class RosettaFoldNAExtraMsaEmbedding(nn.Module):
    r"""Embed extra MSA rows with a shared query-sequence embedding."""

    def __init__(self, msa_size: int = 64, vocab_size: int = len(TOKENS)) -> None:
        super().__init__()
        self.msa_projection = nn.Linear(vocab_size + 3, msa_size)
        self.query_embedding = nn.Embedding(vocab_size, msa_size)

    def forward(self, msa: Tensor, token_index: Tensor) -> Tensor:
        msa = self.msa_projection(msa)
        query = self.query_embedding(token_index).unsqueeze(1)
        return msa + query


class RosettaFoldNARelativePositionEmbedding(nn.Module):
    r"""Add relative sequence separation and same-chain embeddings to pair features."""

    def __init__(self, hidden_size: int, min_position: int = -32, max_position: int = 32) -> None:
        super().__init__()
        self.min_position = min_position
        self.max_position = max_position
        self.num_position_bins = abs(min_position) + max_position + 1
        self.position_embedding = nn.Embedding(self.num_position_bins, hidden_size)
        self.same_chain_embedding = nn.Embedding(2, hidden_size)

    def forward(self, residue_index: Tensor, same_chain_indicator: Tensor) -> Tensor:
        bins = torch.arange(self.min_position, self.max_position, device=residue_index.device)
        sequence_separation = residue_index[:, None, :] - residue_index[:, :, None]
        bucket = torch.bucketize(sequence_separation, bins).long()
        return self.position_embedding(bucket) + self.same_chain_embedding(same_chain_indicator.long())


class RosettaFoldNARecycling(nn.Module):
    r"""Recycle MSA, pair, state, and predicted torsion features between cycles."""

    def __init__(
        self,
        *,
        msa_size: int = 256,
        pair_size: int = 128,
        input_state_size: int = 64,
        output_state_size: int = 64,
        rbf_sigma: float = 1.0,
    ) -> None:
        super().__init__()
        self.state_norm = LayerNorm(input_state_size)
        self.msa_norm = LayerNorm(msa_size)
        self.pair_norm = LayerNorm(pair_size)
        self.distance_projection = nn.Linear(64 + input_state_size * 2, pair_size)
        self.torsion_projection = nn.Linear(2 * NTOTALDOFS, msa_size)
        self.rbf_sigma = rbf_sigma
        self.state_projection: nn.Linear | None = None
        if input_state_size != output_state_size:
            self.state_projection = nn.Linear(input_state_size, output_state_size)

    def forward(
        self,
        msa: Tensor,
        pair: Tensor,
        coordinates: Tensor,
        state: Tensor,
        torsions: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        state = self.state_norm(state)
        msa = self.msa_norm(msa)
        pair = self.pair_norm(pair)
        pair_state_zero = torch.zeros_like(pair[..., :1])
        left = state.unsqueeze(2) + pair_state_zero
        right = state.unsqueeze(1) + pair_state_zero
        ca = coordinates[:, :, 1].contiguous()
        distances = _uniform_radial_basis(pairwise_distance(ca), self.rbf_sigma)
        distances = torch.cat((distances, left, right), dim=-1)
        distances = self.distance_projection(distances)
        pair = pair + distances
        torsions = self.torsion_projection(torsions.flatten(-2))
        msa = torsions + msa
        if self.state_projection is not None:
            state = self.state_projection(state)
        return msa, pair, state


class RosettaFoldNATemplateEmbedding(nn.Module):
    r"""Embed and mix template 1D/2D/torsion features into query pair and state."""

    _gradient_checkpointing_func: Callable[..., Any]

    def __init__(
        self,
        *,
        template_1d_channels: int | None = None,
        template_2d_channels: int | None = None,
        template_torsion_channels: int | None = None,
        pair_size: int = 128,
        state_size: int = 64,
        num_blocks: int = 2,
        template_size: int = 64,
        num_attention_heads: int = 4,
        head_size: int = 64,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.gradient_checkpointing = False
        template_1d_channels = template_1d_feature_size() if template_1d_channels is None else template_1d_channels
        template_2d_channels = template_2d_feature_size() if template_2d_channels is None else template_2d_channels
        template_torsion_channels = (
            TEMPLATE_TORSION_CHANNELS if template_torsion_channels is None else template_torsion_channels
        )
        self.template_pair_projection = nn.Linear(
            template_1d_channels * 2 + template_2d_channels,
            template_size,
        )
        self.pair_blocks = nn.ModuleList(
            [
                RosettaFoldNAPairUpdate(
                    pair_size=template_size,
                    num_attention_heads=num_attention_heads,
                    head_size=head_size,
                    dropout=dropout,
                )
                for _ in range(num_blocks)
            ]
        )
        self.pair_norm = LayerNorm(template_size)
        self.torsion_projection = nn.Linear(template_1d_channels + template_torsion_channels, template_size)
        self.torsion_attention = Attention(
            state_size,
            template_size,
            num_attention_heads,
            head_size,
            state_size,
        )
        self.pair_attention = Attention(
            pair_size,
            template_size,
            num_attention_heads,
            head_size,
            pair_size,
        )

    def _template_pair_features(self, template_1d_features: Tensor, template_2d_features: Tensor) -> Tensor:
        pair_zero = torch.zeros_like(template_2d_features[..., :1])
        left = template_1d_features.unsqueeze(3) + pair_zero
        right = template_1d_features.unsqueeze(2) + pair_zero
        template = torch.cat((template_2d_features, left, right), dim=-1)
        return self.template_pair_projection(template)

    def _template_radial_basis(self, template_coordinates: Tensor, template_pair_mask: Tensor) -> Tensor:
        return _uniform_radial_basis(pairwise_distance(template_coordinates)) * template_pair_mask[..., None]

    def _update_template_pairs(
        self,
        template_pair_features: Tensor,
        template_radial_basis_features: Tensor,
        *,
        checkpointed: bool,
    ) -> Tensor:
        batch, templates = template_pair_features.shape[:2]
        if isinstance(template_pair_features, NestedTensor):
            template_pair_features = template_pair_features.flatten(0, 1)
            template_radial_basis_features = template_radial_basis_features.flatten(0, 1)
            for block in self.pair_blocks:
                if checkpointed:
                    template_pair_features = self._gradient_checkpointing_func(
                        block.__call__,
                        template_pair_features,
                        template_radial_basis_features,
                    )
                else:
                    template_pair_features = block(template_pair_features, template_radial_basis_features)
            return self.pair_norm(template_pair_features)
        template_pair_features = template_pair_features.flatten(0, 1)
        template_radial_basis_features = template_radial_basis_features.flatten(0, 1)
        for block in self.pair_blocks:
            if checkpointed:
                template_pair_features = self._gradient_checkpointing_func(
                    block.__call__,
                    template_pair_features,
                    template_radial_basis_features,
                )
            else:
                template_pair_features = block(template_pair_features, template_radial_basis_features)
        return self.pair_norm(template_pair_features).unflatten(0, (batch, templates))

    @staticmethod
    def _packed_attention(
        attention: Attention,
        query: Tensor,
        key: Tensor,
        mask: Tensor,
    ) -> Tensor:
        r"""Apply shared attention parameters to packed variable-template queries."""
        count, width = query.shape[:2] if query.ndim == 3 else (query.shape[0], 1)
        if query.ndim == 2:
            query = query.unsqueeze(1)
        heads = attention.num_attention_heads
        dim = attention.head_size
        q = attention.query_projection(query).reshape(count, 1, heads, dim) * attention.scaling
        k = attention.key_projection(key).reshape(count, key.shape[1], heads, dim)
        value = attention.value_projection(key).reshape(count, key.shape[1], heads, dim)
        scores = torch.einsum("bqhd,bkhd->bhqk", q, k)
        scores = scores.masked_fill(~mask[:, None, None, :], float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        out = torch.einsum("bhqk,bkhd->bqhd", weights, value).reshape(count, 1, heads * dim)
        return attention.output_projection(out).squeeze(1)

    def _forward_nested(
        self,
        template_1d_features: NestedTensor,
        template_2d_features: NestedTensor,
        template_torsion_features: NestedTensor,
        template_coordinates: NestedTensor,
        template_pair_mask: NestedTensor,
        pair: NestedTensor,
        state: NestedTensor,
        *,
        checkpointed: bool,
    ) -> tuple[Tensor, Tensor]:
        r"""Template mixing for packed batches with per-target variable template counts."""
        device = template_1d_features.device
        sizes = template_1d_features.element_sizes(device=device, dtype=torch.long)
        templates_per_sample = sizes[:, 0]
        lengths = sizes[:, 1]
        sample_count = templates_per_sample.numel()
        token_counts = templates_per_sample * lengths
        token_offsets = torch.cumsum(token_counts, 0) - token_counts
        pair_counts = templates_per_sample * lengths.square()
        pair_offsets = torch.cumsum(pair_counts, 0) - pair_counts
        width = int(templates_per_sample.max().item())

        total_pairs_templates = template_2d_features.values().shape[0]
        sample = torch.repeat_interleave(
            torch.arange(sample_count, device=device),
            pair_counts,
            output_size=total_pairs_templates,
        )
        local = torch.arange(total_pairs_templates, device=device) - pair_offsets[sample]
        sample_lengths = lengths[sample]
        square = sample_lengths.square()
        template_index = local // square
        remainder = local % square
        left_index = token_offsets[sample] + template_index * sample_lengths + remainder // sample_lengths
        right_index = token_offsets[sample] + template_index * sample_lengths + remainder % sample_lengths
        template_1d_values = template_1d_features.values()
        left = template_1d_values[left_index]
        right = template_1d_values[right_index]
        projected_values = self.template_pair_projection(
            torch.cat((template_2d_features.values(), left, right), dim=-1)
        )
        pair_layout = template_2d_features.packed_with_static_tail(projected_values)
        coordinates = template_coordinates.values()
        distances = torch.linalg.vector_norm(coordinates[left_index] - coordinates[right_index], dim=-1)
        mask_values = template_pair_mask.values().unsqueeze(-1)
        radial_basis_values = _uniform_radial_basis(distances) * mask_values
        radial_basis_layout = template_2d_features.packed_with_static_tail(radial_basis_values)
        pair_layout = cast(
            NestedTensor,
            self._update_template_pairs(
                pair_layout,
                radial_basis_layout,
                checkpointed=checkpointed,
            ),
        )
        pair_template_values = pair_layout.values()

        torsion_values = self.torsion_projection(
            torch.cat((template_1d_values, template_torsion_features.values()), dim=-1)
        )
        state_values = state.values()
        state_counts = state.element_sizes(device=device, dtype=torch.long)[:, 0]
        state_offsets = torch.cumsum(state_counts, 0) - state_counts
        total_tokens = int(state_counts.sum().item())
        token_sample = torch.repeat_interleave(
            torch.arange(sample_count, device=device),
            state_counts,
            output_size=total_tokens,
        )
        token_position = torch.arange(total_tokens, device=device) - state_offsets[token_sample]
        token_templates = templates_per_sample[token_sample]
        token_lengths = lengths[token_sample]
        template_range = torch.arange(width, device=device).unsqueeze(0)
        token_mask = template_range < token_templates.unsqueeze(1)
        token_keys_index = (
            token_offsets[token_sample].unsqueeze(1)
            + template_range * token_lengths.unsqueeze(1)
            + token_position.unsqueeze(1)
        ).clamp_max(torsion_values.shape[0] - 1)
        torsion_keys = torsion_values[token_keys_index]
        torsion_out = self._packed_attention(self.torsion_attention, state_values, torsion_keys, token_mask)
        state = state.packed_with_static_tail(state_values + torsion_out)

        pair_values = pair.values()
        pair_lengths = pair.element_sizes(device=device, dtype=torch.long)[:, 0]
        query_pair_counts = pair_lengths.square()
        query_pair_offsets = torch.cumsum(query_pair_counts, 0) - query_pair_counts
        total_query_pairs = int(query_pair_counts.sum().item())
        pair_sample = torch.repeat_interleave(
            torch.arange(sample_count, device=device),
            query_pair_counts,
            output_size=total_query_pairs,
        )
        pair_local = torch.arange(total_query_pairs, device=device) - query_pair_offsets[pair_sample]
        pair_templates = templates_per_sample[pair_sample]
        pair_length = pair_lengths[pair_sample]
        pair_template_mask = template_range < pair_templates.unsqueeze(1)
        pair_keys_index = (
            pair_offsets[pair_sample].unsqueeze(1)
            + template_range * pair_length.square().unsqueeze(1)
            + pair_local.unsqueeze(1)
        ).clamp_max(pair_template_values.shape[0] - 1)
        pair_keys = pair_template_values[pair_keys_index]
        pair_out = self._packed_attention(self.pair_attention, pair_values, pair_keys, pair_template_mask)
        pair = pair.packed_with_static_tail(pair_values + pair_out)
        return pair, state

    def forward(
        self,
        template_1d_features: Tensor,
        template_2d_features: Tensor,
        template_torsion_features: Tensor,
        template_coordinates: Tensor,
        template_pair_mask: Tensor,
        pair: Tensor,
        state: Tensor,
    ) -> tuple[Tensor, Tensor]:
        checkpointed = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        if isinstance(template_1d_features, NestedTensor):
            return self._forward_nested(
                template_1d_features,
                cast(NestedTensor, template_2d_features),
                cast(NestedTensor, template_torsion_features),
                cast(NestedTensor, template_coordinates),
                cast(NestedTensor, template_pair_mask),
                cast(NestedTensor, pair),
                cast(NestedTensor, state),
                checkpointed=checkpointed,
            )
        template_pair_features = self._template_pair_features(template_1d_features, template_2d_features)
        template_radial_basis_features = self._template_radial_basis(template_coordinates, template_pair_mask)
        template_pair_features = self._update_template_pairs(
            template_pair_features,
            template_radial_basis_features,
            checkpointed=checkpointed,
        )

        template_1d_features = torch.cat((template_1d_features, template_torsion_features), dim=-1)
        template_1d_features = self.torsion_projection(template_1d_features)
        torsion_query = state.flatten(0, 1).unsqueeze(1)
        torsion_keys = template_1d_features.permute(0, 2, 1, 3).flatten(0, 1)
        if checkpointed:
            out = self._gradient_checkpointing_func(
                self.torsion_attention.__call__,
                torsion_query,
                torsion_keys,
                torsion_keys,
            )
        else:
            out = self.torsion_attention(torsion_query, torsion_keys, torsion_keys)
        out = out.squeeze(1)
        if isinstance(state, NestedTensor):
            state = state + state.packed_with_static_tail(out)
        else:
            state = state + out.reshape(*state.shape[:2], -1)

        pair_query = pair.flatten(0, 2).unsqueeze(1)
        pair_keys = template_pair_features.permute(0, 2, 3, 1, 4).flatten(0, 2)
        if checkpointed:
            out = self._gradient_checkpointing_func(
                self.pair_attention.__call__,
                pair_query,
                pair_keys,
                pair_keys,
            )
        else:
            out = self.pair_attention(pair_query, pair_keys, pair_keys)
        out = out.squeeze(1)
        if isinstance(pair, NestedTensor):
            pair = pair + pair.packed_with_static_tail(out)
        else:
            pair = pair + out.reshape(*pair.shape[:3], -1)
        return pair, state


class RosettaFoldNABlock(nn.Module):
    r"""One combined MSA, pair, and structure update block."""

    _gradient_checkpointing_func: Callable[..., Any]

    def __init__(
        self,
        *,
        msa_size: int = 256,
        pair_size: int = 128,
        num_msa_attention_heads: int = 8,
        num_pair_attention_heads: int = 4,
        use_global_attention: bool = False,
        hidden_size: int = 32,
        msa_hidden_size: int | None = None,
        dropout: float = 0.0,
        se3_config: RosettaFoldNASe3Config | None = None,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        if msa_hidden_size is None:
            msa_hidden_size = hidden_size
        if se3_config is None:
            se3_config = RosettaFoldNASe3Config()
        state_size = se3_config.output_scalar_size
        self.msa_update = RosettaFoldNAMsaUpdate(
            msa_size=msa_size,
            pair_size=pair_size,
            num_attention_heads=num_msa_attention_heads,
            state_size=state_size,
            use_global_attention=use_global_attention,
            head_size=msa_hidden_size,
            dropout=dropout,
        )
        self.msa_to_pair = RosettaFoldNAMsaToPair(
            msa_size=msa_size,
            pair_size=pair_size,
            hidden_size=hidden_size // 2,
        )
        self.pair_update = RosettaFoldNAPairUpdate(
            pair_size=pair_size,
            num_attention_heads=num_pair_attention_heads,
            head_size=hidden_size,
            dropout=dropout,
            backend=backend,
        )
        self.structure_update = RosettaFoldNAStructureUpdate(
            msa_size=msa_size,
            pair_size=pair_size,
            state_size=state_size,
            se3_config=se3_config,
            top_k=0,
            dropout=dropout,
            backend=backend,
        )
        self.gradient_checkpointing = False

    def forward(
        self,
        msa: Tensor,
        pair: Tensor,
        coordinates: Tensor,
        state: Tensor,
        residue_index: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        ca = coordinates[:, :, 1, :].contiguous()
        radial_features = _uniform_radial_basis(pairwise_distance(ca))
        active = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        if active:
            msa = self._gradient_checkpointing_func(self.msa_update.__call__, msa, pair, radial_features, state)
            pair = self._gradient_checkpointing_func(self.msa_to_pair.__call__, msa, pair)
            pair = self._gradient_checkpointing_func(self.pair_update.__call__, pair, radial_features)
            coordinates, state, torsions = self._gradient_checkpointing_func(
                self.structure_update.__call__,
                msa,
                pair,
                coordinates.detach(),
                state,
                residue_index,
            )
        else:
            msa = self.msa_update(msa, pair, radial_features, state)
            pair = self.msa_to_pair(msa, pair)
            pair = self.pair_update(pair, radial_features)
            coordinates, state, torsions = self.structure_update(
                msa,
                pair,
                coordinates.detach(),
                state,
                residue_index,
            )
        return msa, pair, coordinates, state, torsions


class RosettaFoldNAMsaUpdate(nn.Module):
    r"""Update the MSA track with row/column attention biased by pair and state features."""

    def __init__(
        self,
        *,
        msa_size: int = 256,
        pair_size: int = 128,
        num_attention_heads: int = 8,
        state_size: int = 64,
        radial_size: int = 64,
        head_size: int = 32,
        dropout: float = 0.0,
        use_global_attention: bool = False,
    ) -> None:
        super().__init__()
        self.pair_norm = LayerNorm(pair_size)
        self.rbf_projection = nn.Linear(radial_size, pair_size)
        self.state_norm = LayerNorm(state_size)
        self.state_projection = nn.Linear(state_size, msa_size)
        self.row_dropout = AxialDropout(broadcast_dim=1, probability=dropout)
        self.row_attention = RosettaFoldNAMsaRowAttentionWithBias(
            msa_size=msa_size,
            pair_size=pair_size,
            num_attention_heads=num_attention_heads,
            head_size=head_size,
        )
        self.column_attention: nn.Module
        if use_global_attention:
            self.column_attention = AxialMsaColumnGlobalAttention(
                msa_size=msa_size,
                num_attention_heads=num_attention_heads,
                head_size=head_size,
            )
        else:
            self.column_attention = AxialMsaColumnAttention(
                msa_size=msa_size,
                num_attention_heads=num_attention_heads,
                head_size=head_size,
            )
        self.transition = AxialTransition(msa_size, 4, dropout=dropout)

    def forward(self, msa: Tensor, pair: Tensor, radial_features: Tensor, state: Tensor) -> Tensor:
        pair = self.pair_norm(pair)
        pair = pair + self.rbf_projection(radial_features)
        state = self.state_norm(state)
        state = self.state_projection(state).unsqueeze(1)
        msa = msa.to(dtype=state.dtype)
        msa = msa.index_add(1, torch.tensor([0], device=state.device), state)
        msa = msa + self.row_dropout(self.row_attention(msa, pair))
        msa = msa + self.column_attention(msa)
        msa = msa + self.transition(msa)
        return msa


class RosettaFoldNAMsaToPair(nn.Module):
    r"""Update pair features from outer products of MSA representations."""

    def __init__(
        self,
        *,
        msa_size: int = 256,
        pair_size: int = 128,
        hidden_size: int = 32,
    ) -> None:
        super().__init__()
        self.msa_norm = LayerNorm(msa_size)
        self.left_projection = nn.Linear(msa_size, hidden_size)
        self.right_projection = nn.Linear(msa_size, hidden_size)
        self.output_projection = nn.Linear(hidden_size * hidden_size, pair_size)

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


class RosettaFoldNAPairUpdate(nn.Module):
    r"""Update pair features with radial-biased axial row and column attention."""

    def __init__(
        self,
        *,
        pair_size: int = 128,
        num_attention_heads: int = 4,
        head_size: int = 32,
        radial_size: int = 64,
        dropout: float = 0.0,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.row_dropout = AxialDropout(broadcast_dim=1, probability=dropout)
        self.column_dropout = AxialDropout(broadcast_dim=2, probability=dropout)
        self.row_attention = BiasedAxialAttention(
            pair_size,
            radial_size,
            num_attention_heads,
            head_size,
            is_row=True,
            use_norm_bias=False,
            backend=backend,
        )
        self.column_attention = BiasedAxialAttention(
            pair_size,
            radial_size,
            num_attention_heads,
            head_size,
            is_row=False,
            use_norm_bias=False,
            backend=backend,
        )
        self.transition = AxialTransition(pair_size, 2)

    def forward(self, pair: Tensor, radial_features: Tensor) -> Tensor:
        pair = pair + self.row_dropout(self.row_attention(pair, radial_features))
        pair = pair + self.column_dropout(self.column_attention(pair, radial_features))
        pair = pair + self.transition(pair)
        return pair


class RosettaFoldNAStructureUpdate(nn.Module):
    r"""Update backbone frames and torsions with an SE(3)-equivariant transformer."""

    def __init__(
        self,
        *,
        msa_size: int = 256,
        pair_size: int = 128,
        state_size: int = 64,
        se3_config: RosettaFoldNASe3Config | None = None,
        extra_invariant_channels: int = 0,
        extra_vector_channels: int = 0,
        top_k: int = 0,
        dropout: float = 0.0,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        if se3_config is None:
            se3_config = RosettaFoldNASe3Config()
        self.msa_norm = LayerNorm(msa_size, backend=backend)
        self.pair_norm = LayerNorm(pair_size, backend=backend)
        self.state_norm = LayerNorm(state_size, backend=backend)
        self.node_projection = nn.Linear(msa_size + state_size, se3_config.input_scalar_size)
        self.node_norm = LayerNorm(se3_config.input_scalar_size, backend=backend)
        self.pair_projection = nn.Linear(pair_size, se3_config.edge_size)
        self.pair_edge_norm = LayerNorm(se3_config.edge_size, backend=backend)
        self.edge_projection = nn.Linear(
            se3_config.edge_size + 64 + 1,
            se3_config.edge_size,
        )
        self.edge_norm = LayerNorm(se3_config.edge_size, backend=backend)
        self.se3_transformer = Se3Transformer(
            **cast(
                dict[str, Any],
                se3_config.to_kwargs(
                    extra_invariant_channels=extra_invariant_channels,
                    extra_vector_channels=extra_vector_channels,
                ),
            ),
            output_projection_type="convolution",
            radial_feature="distance",
            backend=backend,
        )
        self.torsion_head = RosettaFoldNASidechainHead(
            msa_size=msa_size,
            state_size=se3_config.output_scalar_size,
            profile=ChemistryProfile.ALL_ATOM_CIF_TRP,
        )
        self.top_k = top_k

    def forward(
        self,
        msa: Tensor,
        pair: Tensor,
        coordinates: Tensor,
        state: Tensor,
        residue_index: Tensor,
        extra_invariant_features: Tensor | None = None,
        extra_vector_features: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        r"""Update backbone frames and torsions with autocast disabled for rigid-frame math."""
        with torch.autocast(device_type=msa.device.type, enabled=False):
            return self._forward_impl(
                msa,
                pair,
                coordinates,
                state,
                residue_index,
                extra_invariant_features,
                extra_vector_features,
            )

    def _forward_impl(
        self,
        msa: Tensor,
        pair: Tensor,
        coordinates: Tensor,
        state: Tensor,
        residue_index: Tensor,
        extra_invariant_features: Tensor | None = None,
        extra_vector_features: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        node = self.msa_norm(msa[:, 0])
        pair = self.pair_norm(pair)
        state = self.state_norm(state)
        node = torch.cat((node, state), dim=-1)
        node = self.node_norm(self.node_projection(node))
        pair = self.pair_edge_norm(self.pair_projection(pair))
        neighbor = sequence_separation(residue_index)
        center = coordinates[:, :, 1]
        radial_features = _uniform_radial_basis(pairwise_distance(center))
        pair = torch.cat((pair, radial_features, neighbor), dim=-1)
        pair = self.edge_norm(self.edge_projection(pair))
        graph, edge_features = (
            _make_topk_graph(center, pair, residue_index, top_k=self.top_k)
            if self.top_k > 0
            else make_full_graph(center, pair, residue_index)
        )
        if extra_invariant_features is not None:
            node = torch.cat((node, extra_invariant_features), dim=-1)
        vectors = _flatten_tokens(coordinates - coordinates[:, :, 1:2, :])
        if extra_vector_features is not None:
            vectors = torch.cat((vectors, _flatten_tokens(extra_vector_features)), dim=-2)
        shift = self.se3_transformer(
            graph,
            _flatten_tokens(node).unsqueeze(-1),
            vectors,
            edge_features,
        )
        state = _restore_tokens(node, shift["0"], -1)
        offset = _restore_tokens(coordinates, shift["1"], 2, 3)
        translation = offset[:, :, 0, :] / 10.0
        rotation = offset[:, :, 1, :] / 100.0
        qnorm = torch.sqrt(1 + torch.sum(rotation * rotation, dim=-1, keepdim=True))
        quaternion = torch.cat((torch.ones_like(qnorm), rotation), dim=-1) / qnorm
        rotation_matrix = unit_quaternion_to_rotation(quaternion)
        vectors = coordinates - coordinates[:, :, 1:2, :]
        coordinates = (
            torch.einsum("blij,blaj->blai", rotation_matrix, vectors)
            + coordinates[:, :, 1:2, :]
            + translation[:, :, None, :]
        )
        torsions = self.torsion_head(msa[:, 0], state)
        return coordinates, state, torsions


class _NestedSequenceWeight(SequenceWeight):
    r"""Sequence-weight attention with native dense and nested layout support."""

    def forward(self, msa: Tensor, norm: nn.Module | None = None, chunk_size: int = 0) -> Tensor:
        del chunk_size
        normed = norm(msa) if norm is not None else msa
        target = normed[:, 0]
        query = (
            self.query_projection(target).unflatten(-1, (self.num_attention_heads, self.head_size)).unsqueeze(1)
            * self.scaling
        )
        key = self.key_projection(normed).unflatten(-1, (self.num_attention_heads, self.head_size))
        weights = torch.einsum("bqihd,bkihd->bkihq", query, key)
        return self.dropout(torch.softmax(weights, dim=1))


class RosettaFoldNAMsaRowAttentionWithBias(AxialMsaRowAttentionWithBias):
    r"""Shared MSA row attention using a nested-compatible sequence-weight adapter."""

    def __init__(
        self,
        msa_size: int = 256,
        pair_size: int = 128,
        num_attention_heads: int = 8,
        head_size: int = 32,
    ) -> None:
        super().__init__(
            msa_size=msa_size,
            pair_size=pair_size,
            num_attention_heads=num_attention_heads,
            head_size=head_size,
        )
        self.sequence_weighting = _NestedSequenceWeight(msa_size, num_attention_heads, head_size)


class RosettaFoldNAGlobalColumnAttention(AxialMsaColumnGlobalAttention):
    r"""Shared global MSA column attention with a native nested forward fallback."""

    def forward(self, msa: Tensor, chunk_size: int = -1) -> Tensor:
        if not isinstance(msa, NestedTensor):
            return super().forward(msa, chunk_size)
        msa = self.msa_norm(msa)
        query = (
            self.query_projection(msa).unflatten(-1, (self.num_attention_heads, self.head_size)).mean(dim=1)
            * self.scaling
        )
        key = self.key_projection(msa)
        value = self.value_projection(msa)
        gate = torch.sigmoid(self.gate_projection(msa))
        attn = torch.einsum("bihd,bkid->bihk", query, key)
        attn = torch.softmax(attn, dim=-1)
        out = torch.einsum("bihk,bkid->bihd", attn, value).flatten(-2).unsqueeze(1)
        return self.output_projection(gate * (out + torch.zeros_like(gate)))


class RosettaFoldNACoordinateConverter(nn.Module):
    r"""Convert backbone frames and torsion angles into all-atom coordinate frames."""

    torsion_indices: Tensor
    torsion_can_flip: Tensor
    ref_angles: Tensor
    base_indices: Tensor
    RTs_in_base_frame: Tensor
    xyzs_in_base_frame: Tensor

    def __init__(self) -> None:
        super().__init__()
        profile = ChemistryProfile.NUCLEIC_ACID
        chemistry = get_chem_data(profile)
        rows = torch.tensor(canonical_chemistry_rows(profile), dtype=torch.long, device="cpu")
        self._profile = profile
        self.register_buffer("torsion_indices", chemistry.torsion_indices[rows].clone(), persistent=False)
        self.register_buffer("torsion_can_flip", chemistry.torsion_can_flip[rows].clone(), persistent=False)
        self.register_buffer("ref_angles", chemistry.reference_angles[rows].clone(), persistent=False)
        self.register_buffer("base_indices", chemistry.base_indices[rows].clone(), persistent=False)
        self.register_buffer("RTs_in_base_frame", chemistry.RTs_by_torsion[rows].clone(), persistent=False)
        self.register_buffer("xyzs_in_base_frame", chemistry.xyzs_in_base_frame[rows].clone(), persistent=False)

    def compute_all_atom(self, seq: Tensor, xyz: Tensor, alphas: Tensor) -> tuple[Tensor, Tensor]:
        r"""Compute torsional frames and all-atom coordinates for each residue/token."""
        batch_size, num_tokens = xyz.shape[:2]
        is_nucleic = is_nucleic_token(seq)
        rotations, translations = rigid_from_3_points(xyz[..., 0, :], xyz[..., 1, :], xyz[..., 2, :], is_nucleic)
        frame_0 = torch.eye(4, device=rotations.device, dtype=rotations.dtype).repeat(batch_size, num_tokens, 1, 1)
        frame_0[:, :, :3, :3] = rotations
        frame_0[:, :, :3, 3] = translations

        def rt(prefix: Tensor, index: int) -> Tensor:
            alpha = index + 3 if index >= 9 else index
            return torch.einsum(
                "brij,brjk,brkl->bril",
                prefix,
                self.RTs_in_base_frame[seq, index, :],
                make_rotation_x(alphas[:, :, alpha, :]),
            )

        frame_1 = rt(frame_0, 0)
        frame_2 = rt(frame_0, 1)
        frame_3 = rt(frame_0, 2)

        basexyzs = self.xyzs_in_base_frame[seq]
        backbone_nc_midpoint = 0.5 * (basexyzs[:, :, 2, :3] + basexyzs[:, :, 0, :3])
        ca_position = basexyzs[:, :, 1, :3]
        cb_position = basexyzs[:, :, 4, :3]
        cb_rotation_axis_1 = torch.cross(cb_position - ca_position, backbone_nc_midpoint - ca_position, dim=-1)
        cb_rotation_axis_1 = cb_rotation_axis_1 / (torch.linalg.norm(cb_rotation_axis_1, dim=-1, keepdim=True) + 1e-8)
        nc_vector = basexyzs[:, :, 2, :3] - basexyzs[:, :, 0, :3]
        nc_perp_vector = nc_vector - (
            torch.sum(nc_vector * backbone_nc_midpoint, dim=-1, keepdim=True)
            / torch.sum(backbone_nc_midpoint * backbone_nc_midpoint, dim=-1, keepdim=True)
            * backbone_nc_midpoint
        )
        cb_rotation_axis_2 = torch.cross(cb_position - ca_position, nc_perp_vector, dim=-1)
        cb_rotation_axis_2 = cb_rotation_axis_2 / (torch.linalg.norm(cb_rotation_axis_2, dim=-1, keepdim=True) + 1e-8)
        cb_rotation_1 = make_axis_rotation(alphas[:, :, 7, :], cb_rotation_axis_1)
        cb_rotation_2 = make_axis_rotation(alphas[:, :, 8, :], cb_rotation_axis_2)
        frame_8 = torch.einsum("brij,brjk,brkl->bril", frame_0, cb_rotation_1, cb_rotation_2)

        frame_4 = torch.einsum(
            "brij,brjk,brkl,brlm->brim",
            frame_8,
            self.RTs_in_base_frame[seq, 3, :],
            make_rotation_x(alphas[:, :, 3, :]),
            make_rotation_z(alphas[:, :, 9, :]),
        )
        frame_5 = rt(frame_4, 4)
        frame_6 = rt(frame_5, 5)
        frame_7 = rt(frame_6, 6)

        if not get_chem_data(self._profile).params.use_phospate_frames_for_NA:
            frame_14 = rt(frame_0, 14)
            frame_15 = rt(frame_0, 15)
            frame_16 = rt(frame_0, 16)
            frame_13 = rt(frame_14, 13)
            frame_12 = rt(frame_13, 12)
            frame_11 = rt(frame_12, 11)
            frame_10 = rt(frame_11, 10)
            frame_9 = rt(frame_10, 9)
        else:
            frame_9 = rt(frame_0, 9)
            frame_10 = rt(frame_9, 10)
            frame_11 = rt(frame_10, 11)
            frame_12 = rt(frame_11, 12)
            frame_13 = rt(frame_11, 13)
            frame_14 = rt(frame_13, 14)
            frame_15 = rt(frame_14, 15)
            frame_16 = rt(frame_14, 16)

        frames = torch.stack(
            (
                frame_0,
                frame_1,
                frame_2,
                frame_3,
                frame_4,
                frame_5,
                frame_6,
                frame_7,
                frame_8,
                frame_9,
                frame_10,
                frame_11,
                frame_12,
                frame_13,
                frame_14,
                frame_15,
                frame_16,
            ),
            dim=2,
        )
        indices = self.base_indices[seq][..., None, None].repeat(1, 1, 1, 4, 4)
        xyzs = torch.einsum("brtij,brtj->brti", frames.gather(2, indices), basexyzs)
        return frames, xyzs[..., :3]

    def get_tor_mask(self, seq: Tensor, mask_in: Tensor | None = None) -> Tensor:
        return torsion_mask(self.torsion_indices[seq], mask_in)

    def get_torsions(
        self, xyz_in: Tensor, seq: Tensor, mask_in: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        batch_size, num_tokens = xyz_in.shape[:2]
        torsion_mask = self.get_tor_mask(seq, mask_in)
        coordinate_values = idealize_reference_frame(seq, xyz_in)
        ts = self.torsion_indices[seq]
        batch_indices = torch.arange(batch_size, device=xyz_in.device)[:, None, None, None]
        xs = torch.arange(num_tokens, device=xyz_in.device)[None, :, None, None] - (ts < 0) * 1
        ys = torch.abs(ts)
        xyzs_bytor = coordinate_values[batch_indices, xs, ys, :]
        torsions = torch.zeros(
            (batch_size, num_tokens, get_chem_data(self._profile).NTOTALDOFS, 2),
            device=xyz_in.device,
            dtype=xyz_in.dtype,
        )
        torsions[..., :7, :] = dihedral_features(
            xyzs_bytor[..., :7, 0, :],
            xyzs_bytor[..., :7, 1, :],
            xyzs_bytor[..., :7, 2, :],
            xyzs_bytor[..., :7, 3, :],
        )
        torsions[:, :, 2, :] = -1 * torsions[:, :, 2, :]
        torsions[..., 10:, :] = dihedral_features(
            xyzs_bytor[..., 10:, 0, :],
            xyzs_bytor[..., 10:, 1, :],
            xyzs_bytor[..., 10:, 2, :],
            xyzs_bytor[..., 10:, 3, :],
        )
        NC = 0.5 * (coordinate_values[:, :, 0, :3] + coordinate_values[:, :, 2, :3])
        CA = coordinate_values[:, :, 1, :3]
        CB = coordinate_values[:, :, 4, :3]
        t = angle_features(CB - CA, NC - CA)
        t0 = self.ref_angles[seq][..., 0, :]
        torsions[:, :, 7, :] = torch.stack(
            (torch.sum(t * t0, dim=-1), t[..., 0] * t0[..., 1] - t[..., 1] * t0[..., 0]), dim=-1
        )
        NCCA = NC - CA
        nc_vector = coordinate_values[:, :, 2, :3] - coordinate_values[:, :, 0, :3]
        nc_perp_vector = nc_vector - (
            torch.sum(nc_vector * NCCA, dim=-1, keepdim=True) / torch.sum(NCCA * NCCA, dim=-1, keepdim=True) * NCCA
        )
        t = angle_features(CB - CA, nc_perp_vector)
        t0 = self.ref_angles[seq][..., 1, :]
        torsions[:, :, 8, :] = torch.stack(
            (torch.sum(t * t0, dim=-1), t[..., 0] * t0[..., 1] - t[..., 1] * t0[..., 0]), dim=-1
        )
        CG = coordinate_values[:, :, 5, :3]
        t = angle_features(CG - CB, CA - CB)
        t0 = self.ref_angles[seq][..., 2, :]
        torsions[:, :, 9, :] = torch.stack(
            (torch.sum(t * t0, dim=-1), t[..., 0] * t0[..., 1] - t[..., 1] * t0[..., 0]), dim=-1
        )
        mask0 = torch.isnan(torsions[..., 0]).nonzero()
        mask1 = torch.isnan(torsions[..., 1]).nonzero()
        torsions[mask0[:, 0], mask0[:, 1], mask0[:, 2], 0] = 1.0
        torsions[mask1[:, 0], mask1[:, 1], mask1[:, 2], 1] = 0.0
        torsions_alt = torsions.clone()
        torsions_alt[self.torsion_can_flip[seq, :].to(torch.bool)] *= -1
        torsion_planar = torch.zeros(
            (batch_size, num_tokens, get_chem_data(self._profile).NTOTALDOFS),
            dtype=torch.bool,
            device=xyz_in.device,
        )
        torsion_planar[:, :, 5] = seq == TOKEN_INDEX["Y"]
        return torsions, torsions_alt, torsion_mask, torsion_planar


class RosettaFoldNADistogramHead(nn.Module):
    r"""Predict distogram, omega, theta, and phi logits from pair features."""

    def __init__(
        self,
        pair_size: int,
        *,
        num_distance_bins: int = 61,
        num_omega_bins: int = 37,
        num_theta_bins: int = 37,
        num_phi_bins: int = 19,
    ) -> None:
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


class RosettaFoldNAMaskedTokenHead(nn.Module):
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


class RosettaFoldNALddtHead(nn.Module):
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


class RosettaFoldNAPaeHead(nn.Module):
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


class RosettaFoldNAPaeBinderHead(nn.Module):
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


class RosettaFoldNASidechainBlock(nn.Module):
    r"""One residual ReLU feed-forward unit in the side-chain torsion head."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.feed_forward = FeedForward(hidden_size, hidden_size, activation="relu")

    def forward(self, hidden: Tensor) -> Tensor:
        hidden = F.relu(hidden)
        return hidden + self.feed_forward(hidden)


class RosettaFoldNASidechainHead(nn.Module):
    r"""Shared side-chain torsion predictor with a native nested layout fallback."""

    def __init__(
        self,
        msa_size: int = 256,
        state_size: int = 32,
        hidden_size: int = 128,
        dropout: float = 0.15,
        *,
        profile: ChemistryProfile = ChemistryProfile.ALL_ATOM_CIF_TRP,
    ) -> None:
        del dropout
        super().__init__()
        self._profile = profile
        self.msa_norm = LayerNorm(msa_size)
        self.msa_projection = nn.Linear(msa_size, hidden_size)
        self.state_norm = LayerNorm(state_size)
        self.state_projection = nn.Linear(state_size, hidden_size)
        self.blocks = nn.ModuleList(RosettaFoldNASidechainBlock(hidden_size) for _ in range(2))
        self.output_projection = nn.Linear(hidden_size, 2 * get_chem_data(profile).NTOTALDOFS)
        _initialize_parameters(self)

    def forward(self, seq: Tensor, state: Tensor) -> Tensor:
        hidden = self.msa_projection(self.msa_norm(seq)) + self.state_projection(self.state_norm(state))
        for block in self.blocks:
            hidden = cast(RosettaFoldNASidechainBlock, block)(hidden)
        output = self.output_projection(F.relu(hidden))
        return output.unflatten(-1, (get_chem_data(self._profile).NTOTALDOFS, 2))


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


def _flatten_tokens(values: Tensor) -> Tensor:
    r"""Flatten the batch and token axes to packed storage for graph or geometry operations."""
    if isinstance(values, NestedTensor):
        return values.values()
    return values.flatten(0, 1)


def _restore_tokens(reference: Tensor, values: Tensor, *tail_shape: int) -> Tensor:
    r"""Restore a packed token output to the dense or nested layout of ``reference``."""
    if isinstance(reference, NestedTensor):
        return reference.packed_with_static_tail(values.reshape(values.shape[0], *tail_shape))
    batch, length = reference.shape[:2]
    return values.reshape(batch, length, *tail_shape)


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
    previous: RosettaFoldNAOutput,
    current: RosettaFoldNAOutput,
    choose: Tensor,
) -> RosettaFoldNAOutput:
    r"""Select per-target fields from ``current`` where ``choose`` is true, else ``previous``."""
    fields: dict[str, Tensor] = {}
    for name in get_annotations(RosettaFoldNAOutput):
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
    return RosettaFoldNAOutput(**fields, batch_size=list(current.batch_size))  # type: ignore[call-arg, arg-type]


def _init_RosettaFoldNATrunk(module: RosettaFoldNATrunk) -> None:
    r"""Initialize every extra, main, and refinement block."""
    for block in (*module.extra_blocks, *module.main_blocks):
        _initialize_parameters(block)
    if module.refiner is not None:
        _initialize_parameters(module.refiner)


def _init_RosettaFoldNAInputEmbeddings(module: RosettaFoldNAInputEmbeddings) -> None:
    r"""Initialize the clustered and extra MSA embedding weights."""
    _initialize_parameters(module.clustered_msa_embedding)
    _initialize_parameters(module.extra_msa_embedding)


def _init_RosettaFoldNAClusteredMsaEmbedding(module: RosettaFoldNAClusteredMsaEmbedding) -> None:
    lecun_normal_(module.msa_projection.weight)
    lecun_normal_(module.query_embedding.weight)
    lecun_normal_(module.pair_left_embedding.weight)
    lecun_normal_(module.pair_right_embedding.weight)
    lecun_normal_(module.state_embedding.weight)
    nn.init.zeros_(module.msa_projection.bias)


def _init_RosettaFoldNAExtraMsaEmbedding(module: RosettaFoldNAExtraMsaEmbedding) -> None:
    lecun_normal_(module.msa_projection.weight)
    nn.init.zeros_(module.msa_projection.bias)


def _init_RosettaFoldNARecycling(module: RosettaFoldNARecycling) -> None:
    lecun_normal_(module.distance_projection.weight)
    nn.init.zeros_(module.distance_projection.bias)
    lecun_normal_(module.torsion_projection.weight)
    nn.init.zeros_(module.torsion_projection.bias)
    if module.state_projection is not None:
        lecun_normal_(module.state_projection.weight)
        nn.init.zeros_(module.state_projection.bias)


def _init_RosettaFoldNATemplateEmbedding(module: RosettaFoldNATemplateEmbedding) -> None:
    lecun_normal_(module.template_pair_projection.weight)
    nn.init.zeros_(module.template_pair_projection.bias)
    nn.init.kaiming_normal_(module.torsion_projection.weight, nonlinearity="relu")
    nn.init.zeros_(module.torsion_projection.bias)


def _init_RosettaFoldNABlock(module: RosettaFoldNABlock) -> None:
    r"""Initialize the MSA, pair, and structure sub-blocks."""
    _initialize_parameters(module.msa_update)
    _initialize_parameters(module.msa_to_pair)
    _initialize_parameters(module.pair_update)
    _initialize_parameters(module.structure_update)


def _init_RosettaFoldNAMsaUpdate(module: RosettaFoldNAMsaUpdate) -> None:
    lecun_normal_(module.rbf_projection.weight)
    lecun_normal_(module.state_projection.weight)
    nn.init.zeros_(module.rbf_projection.bias)
    nn.init.zeros_(module.state_projection.bias)


def _init_RosettaFoldNAMsaToPair(module: RosettaFoldNAMsaToPair) -> None:
    lecun_normal_(module.left_projection.weight)
    lecun_normal_(module.right_projection.weight)
    nn.init.zeros_(module.left_projection.bias)
    nn.init.zeros_(module.right_projection.bias)
    nn.init.zeros_(module.output_projection.weight)
    nn.init.zeros_(module.output_projection.bias)


def _init_RosettaFoldNAPairUpdate(module: RosettaFoldNAPairUpdate) -> None:
    r"""Initialize the row/column attention and pair transition weights."""
    _initialize_parameters(module.row_attention)
    _initialize_parameters(module.column_attention)
    _initialize_parameters(module.transition)


def _init_RosettaFoldNAStructureUpdate(module: RosettaFoldNAStructureUpdate) -> None:
    lecun_normal_(module.node_projection.weight)
    lecun_normal_(module.pair_projection.weight)
    lecun_normal_(module.edge_projection.weight)
    nn.init.zeros_(module.node_projection.bias)
    nn.init.zeros_(module.pair_projection.bias)
    nn.init.zeros_(module.edge_projection.bias)


def _init_RosettaFoldNADistogramHead(module: RosettaFoldNADistogramHead) -> None:
    nn.init.zeros_(module.symmetric_projection.weight)
    nn.init.zeros_(module.asymmetric_projection.weight)
    nn.init.zeros_(module.symmetric_projection.bias)
    nn.init.zeros_(module.asymmetric_projection.bias)


def _init_RosettaFoldNAMaskedTokenHead(module: RosettaFoldNAMaskedTokenHead) -> None:
    nn.init.zeros_(module.projection.weight)
    nn.init.zeros_(module.projection.bias)


def _init_RosettaFoldNALddtHead(module: RosettaFoldNALddtHead) -> None:
    nn.init.zeros_(module.projection.weight)
    nn.init.zeros_(module.projection.bias)
    if module.hidden_size is not None:
        nn.init.kaiming_normal_(module.input_projection.weight, nonlinearity="relu")
        nn.init.zeros_(module.input_projection.bias)
        nn.init.kaiming_normal_(module.hidden_projection.weight, nonlinearity="relu")
        nn.init.zeros_(module.hidden_projection.bias)


def _init_RosettaFoldNAPaeHead(module: RosettaFoldNAPaeHead) -> None:
    nn.init.zeros_(module.projection.weight)
    nn.init.zeros_(module.projection.bias)


def _init_RosettaFoldNAPaeBinderHead(module: RosettaFoldNAPaeBinderHead) -> None:
    nn.init.zeros_(module.output_projection.weight)
    nn.init.zeros_(module.output_projection.bias)


def _init_RosettaFoldNASidechainBlock(module: RosettaFoldNASidechainBlock) -> None:
    nn.init.kaiming_normal_(module.feed_forward.input_projection.weight, nonlinearity="relu")
    nn.init.zeros_(module.feed_forward.input_projection.bias)
    nn.init.zeros_(module.feed_forward.output_projection.weight)
    nn.init.zeros_(module.feed_forward.output_projection.bias)


def _init_RosettaFoldNASidechainHead(module: RosettaFoldNASidechainHead) -> None:
    lecun_normal_(module.msa_projection.weight)
    lecun_normal_(module.state_projection.weight)
    lecun_normal_(module.output_projection.weight)
    nn.init.zeros_(module.msa_projection.bias)
    nn.init.zeros_(module.state_projection.bias)
    nn.init.zeros_(module.output_projection.bias)
    for block in module.blocks:
        _initialize_parameters(cast(RosettaFoldNASidechainBlock, block))


_PARAMETER_INITIALIZERS: dict[type[nn.Module], Callable[[Any], None]] = {
    RosettaFoldNATrunk: _init_RosettaFoldNATrunk,
    RosettaFoldNAInputEmbeddings: _init_RosettaFoldNAInputEmbeddings,
    RosettaFoldNAClusteredMsaEmbedding: _init_RosettaFoldNAClusteredMsaEmbedding,
    RosettaFoldNAExtraMsaEmbedding: _init_RosettaFoldNAExtraMsaEmbedding,
    RosettaFoldNARecycling: _init_RosettaFoldNARecycling,
    RosettaFoldNATemplateEmbedding: _init_RosettaFoldNATemplateEmbedding,
    RosettaFoldNABlock: _init_RosettaFoldNABlock,
    RosettaFoldNAMsaUpdate: _init_RosettaFoldNAMsaUpdate,
    RosettaFoldNAMsaToPair: _init_RosettaFoldNAMsaToPair,
    RosettaFoldNAPairUpdate: _init_RosettaFoldNAPairUpdate,
    RosettaFoldNAStructureUpdate: _init_RosettaFoldNAStructureUpdate,
    RosettaFoldNADistogramHead: _init_RosettaFoldNADistogramHead,
    RosettaFoldNAMaskedTokenHead: _init_RosettaFoldNAMaskedTokenHead,
    RosettaFoldNALddtHead: _init_RosettaFoldNALddtHead,
    RosettaFoldNAPaeHead: _init_RosettaFoldNAPaeHead,
    RosettaFoldNAPaeBinderHead: _init_RosettaFoldNAPaeBinderHead,
    RosettaFoldNASidechainBlock: _init_RosettaFoldNASidechainBlock,
    RosettaFoldNASidechainHead: _init_RosettaFoldNASidechainHead,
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
class RosettaFoldNAStructureTarget:
    r"""
    Canonical slot-layout all-atom coordinate truth for RoseTTAFold2NA training.

    Attributes:
        coordinates: Target slot coordinates with shape ``(B, L, 36, 3)`` in angstroms.
        coordinate_mask: Resolved slot-atom mask with shape ``(B, L, 36)``.
        token_mask: Valid residue-token mask with shape ``(B, L)``.
        resolution: Experimental resolution in angstroms with shape ``(B,)``.
        resolution_mask: Whether each resolution is stated with shape ``(B,)``.
    """

    coordinates: Tensor = field(metadata={"ragged_dims": (0,)})
    coordinate_mask: Tensor = field(metadata={"ragged_dims": (0,)})
    token_mask: Tensor = field(metadata={"ragged_dims": (0,)})
    resolution: Tensor = field(metadata={"ragged_dims": ()})
    resolution_mask: Tensor = field(metadata={"ragged_dims": ()})


@tensorclass
class RosettaFoldNAInput:
    r"""
    Numerical input features for RoseTTAFold2NA.

    The leading axis is the batch axis. Processor-prepared clustered MSA, extra MSA,
    and query token tensors carry the upstream ten-cycle axis ``(B, C, ...)``. A single
    dense batch tensor (already batched on its leading axis and not passed through
    ``collate``) may omit the cycle axis to reuse one tensor for every recycle; batched
    dense or ragged samples passed through shared ``collate`` must include the cycle
    axis because the declared ragged metadata is cycle-aware. All tensors in one input
    share the same device. Ragged batches store every required field as a
    ``NestedTensor`` over the batch with cycle-aware element ragged axes recorded in
    field metadata; optional recycled fields are either all ``None`` or share the
    input layout.

    Attributes:
        clustered_msa_features: Clustered MSA features with shape ``(B[, C], N, L, 2 * len(TOKENS) + 4)``;
            prepared cycle-stacked features carry ``C=10``.
        extra_msa_features: Extra MSA features with shape ``(B[, C], N_extra, L, len(TOKENS) + 3)``.
        token_index: Masked query canonical token indices with shape ``(B[, C], L)``.
        unmasked_token_index: Query canonical token indices with shape ``(B[, C], L)``.
        masked_token_mask: Optional boolean sampled masked-token mask with shape
            ``(B[, C], L)``; processor preparation stores the upstream ``MSAFeaturize``
            sampled mask positions here for masked-token supervision. Dense callers may
            omit it to use an all-false mask.
        initial_coordinates: Initial all-atom coordinates with shape ``(B, L, 36, 3)``; missing atom
            positions may be nonfinite and are projected to zero under observation semantics.
        initial_torsions: Zero initial recycled torsion features with shape
            ``(B, L, 20, 2)``; template torsions are supplied separately in
            ``template_torsion_features``.
        residue_index: Per-token chain sequence indices with shape ``(B, L)``.
        template_1d_features: Template one-dimensional features with shape
            ``(B, T, L, template_1d_channels)`` (default width 73: 72 token classes plus
            the canonical residue-backbone availability confidence channel).
        template_2d_features: Template pair features with shape
            ``(B, T, L, L, template_2d_channels)`` (default width 44).
        template_coordinates: Template center-atom coordinates with shape ``(B, T, L, 3)``
            (C-alpha for protein and phosphorus for nucleic acid).
        template_torsion_features: Template torsion features with shape
            ``(B, T, L, template_torsion_channels)`` (default width 60).
        template_pair_mask: Template pair mask with shape ``(B, T, L, L)``.
        same_chain_indicator: Same-chain pair indicator with shape ``(B, L, L)``.
        previous_msa_features: Optional recycled MSA features with shape
            ``(B, L, msa_size)``.
        previous_pair_features: Optional recycled pair features with shape
            ``(B, L, L, pair_size)``.
        previous_state_features: Optional recycled state features with shape
            ``(B, L, state_size)``.
    """

    clustered_msa_features: Tensor = field(metadata={"ragged_dims": (1, 2)})
    extra_msa_features: Tensor = field(metadata={"ragged_dims": (1, 2)})
    token_index: Tensor = field(metadata={"ragged_dims": (1,)})
    unmasked_token_index: Tensor = field(metadata={"ragged_dims": (1,)})
    initial_coordinates: Tensor = field(metadata={"ragged_dims": (0,)})
    initial_torsions: Tensor = field(metadata={"ragged_dims": (0,)})
    residue_index: Tensor = field(metadata={"ragged_dims": (0,)})
    template_1d_features: Tensor = field(metadata={"ragged_dims": (0, 1)})
    template_2d_features: Tensor = field(metadata={"ragged_dims": (0, 1, 2)})
    template_coordinates: Tensor = field(metadata={"ragged_dims": (0, 1)})
    template_torsion_features: Tensor = field(metadata={"ragged_dims": (0, 1)})
    template_pair_mask: Tensor = field(metadata={"ragged_dims": (0, 1, 2)})
    same_chain_indicator: Tensor = field(metadata={"ragged_dims": (0, 1)})
    masked_token_mask: Tensor | None = field(default=None, metadata={"ragged_dims": (1,)})
    previous_msa_features: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})
    previous_pair_features: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    previous_state_features: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})


class RosettaFoldNAOutput(TensorCollection):
    r"""
    Predictions and confidence logits from one RoseTTAFold2NA pass.

    Dense outputs carry the leading batch axis and static ``L`` extent. For a ragged
    ``NestedTensor`` input batch, token, atom, MSA, and pair fields remain nested with
    their natural ragged axes and ``binder_probability`` stays dense ``(B, 1)``.

    Attributes:
        coordinates: Final all-atom coordinates with shape ``(B, L, 36, 3)`` in angstroms.
        frame_updates: Stacked backbone-frame update trajectory with shape ``(B, S, L, 3, 3)``.
        torsion_updates: Stacked torsion-angle update trajectory with shape ``(B, S, L, 20, 2)``.
        distogram_logits: Token-pair distance logits with shape ``(B, num_distogram_bins, L, L)``
            (default 37 bins).
        omega_logits: Planar-orientation logits with shape ``(B, 37, L, L)``.
        theta_logits: Dihedral-orientation logits with shape ``(B, 37, L, L)``.
        phi_logits: Dihedral-orientation logits with shape ``(B, 19, L, L)``.
        masked_token_logits: Masked token logits with shape ``(B, len(TOKENS), N * L)`` in canonical token order.
        masked_token_mask: Sampled masked-token mask for the selected recycling cycle with shape ``(B, L)``
            (or the packed token layout for nested inputs).
        masked_token_targets: Unmasked query canonical token targets for the selected recycling cycle with
            shape ``(B, L)`` (or the packed token layout for nested inputs).
        pae_logits: Predicted aligned error logits with shape ``(B, num_pae_bins, L, L)``
            (default 64 bins).
        binder_probability: Binder probability with shape ``(B, 1)``; each target pools its
            inter-chain PAE pairs, matching upstream for batch size one and extending per target.
        lddt_logits: Per-token lDDT-bin logits with shape ``(B, num_plddt_bins, L)``
            (default 50 bins).
        msa: Final clustered MSA representation with shape ``(B, L, msa_size)``.
        pair: Final pair representation with shape ``(B, L, L, pair_size)``.
        state: Final single-state representation with shape ``(B, L, state_size)``.
    """

    coordinates: Tensor
    frame_updates: Tensor
    torsion_updates: Tensor
    distogram_logits: Tensor
    omega_logits: Tensor
    theta_logits: Tensor
    phi_logits: Tensor
    masked_token_logits: Tensor
    masked_token_mask: Tensor
    masked_token_targets: Tensor
    pae_logits: Tensor
    binder_probability: Tensor
    lddt_logits: Tensor
    msa: Tensor
    pair: Tensor
    state: Tensor

    @property
    def logits(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        r"""Return distance and orientation logits in distogram, omega, theta, phi order."""
        return self.distogram_logits, self.omega_logits, self.theta_logits, self.phi_logits

    @property
    def plddt(self) -> Tensor:
        r"""Decode expected per-token lDDT in ``[0, 1]`` using upstream linear bins."""
        bins = self.lddt_logits.shape[1]
        step = 1.0 / bins
        return categorical_mean(
            self.lddt_logits.movedim(1, -1),
            start=0.5 * step,
            end=1.0 + 0.5 * step,
        )

    @property
    def pae(self) -> Tensor:
        r"""Decode expected aligned error in angstroms using upstream bin centers."""
        bins = self.pae_logits.shape[1]
        step = 31.0 / (bins - 1)
        return categorical_mean(
            self.pae_logits.movedim(1, -1),
            start=0.5 - 0.5 * step,
            end=0.5 + (bins - 0.5) * step,
        )

    @property
    def distogram_probabilities(self) -> Tensor:
        r"""Return distance-bin probabilities on shape ``(B, num_distogram_bins, L, L)``."""
        return self.distogram_logits.softmax(dim=1)
