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

r"""PyTorch AlphaFold 2 model."""

from __future__ import annotations

import math
import operator
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import KW_ONLY, dataclass, field
from functools import partial
from inspect import signature
from typing import Any, NamedTuple, Protocol, TypeVar, cast

import numpy as np
import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from tensordict import TensorClass, tensorclass
from torch import Tensor, nn

from ...data import residue_constants
from ...data.tokenization import STANDARD_AMINO_ACID_TOKENS, TOKEN_INDEX, TOKENS
from ...errors import RequestRef, fail
from ...functions import coordinate_distogram
from ...functions.geometry import (
    apply_inverse_rigid_transform,
    apply_rigid_transform,
    dihedral_angle,
    frames_to_atom14_positions,
    normalize_vectors,
    quaternion_to_rotation,
    rotate_vectors,
    rotation_from_two_vectors,
    smoothed_vector_norm,
    torsion_angles_to_frames,
    unit_quaternion_to_rotation,
)
from ...functions.msa import msa_permutation
from ...metrics import predicted_tm_score, tm_weight_from_pae
from ...modules.attention import (
    MultiheadAttention,
    MultiheadAttentionProjection,
    TriangleAttention,
)
from ...modules.dropout import StructuredDropout
from ...modules.evoformer import (
    EvoformerBlock,
    EvoformerPairBlock,
    EvoformerStack,
    ExtraMsaTrackBlock,
    OuterProductFirstEvoformerBlock,
)
from ...modules.feedforward import FeedForward
from ...modules.head import DistogramHead
from ...modules.normalization import LayerNorm
from ...modules.pair import TriangleMultiplication
from ...modules.transition import FeedForwardTransition
from ..base import Model
from ..processing import (
    project_model_categories,
    project_model_coordinates,
    project_model_features,
)
from ..tensors import OptionalTensor, TensorCollection
from .config import (
    AlphaFold2Config,
    AlphaFold2EvoformerConfig,
    AlphaFold2InitialGuessConfig,
    AlphaFold2MsaConfig,
    AlphaFold2MultimerConfig,
    AlphaFold2MultimerMsaConfig,
)

_AMINO_ACID_INDICES = torch.from_numpy(residue_constants.AMINO_ACID_TOKEN_IDS)


_MSA_CLASS_MASK = torch.tensor(
    [token in (*STANDARD_AMINO_ACID_TOKENS, "X", "-", "<mask>") for token in TOKENS], device="cpu"
)


_MsaRealization = tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]


_RESIDUE_TYPE_RIGID_GROUP_DEFAULT_FRAME = torch.from_numpy(residue_constants.AMINO_ACID_RIGID_GROUP_DEFAULT_FRAME)


_RESIDUE_TYPE_ATOM14_TO_RIGID_GROUP = torch.from_numpy(residue_constants.AMINO_ACID_ATOM14_TO_RIGID_GROUP)


_RESIDUE_TYPE_ATOM14_RIGID_GROUP_POSITIONS = torch.from_numpy(residue_constants.AMINO_ACID_ATOM14_RIGID_GROUP_POSITIONS)


_RESIDUE_TYPE_ATOM14_MASK = torch.from_numpy(residue_constants.AMINO_ACID_ATOM14_MASK)


_GLY_INDEX = residue_constants.AMINO_ACID_ONE_LETTER_CODES.index("G")


class _AlphaFold2TrunkModel(Model, ABC):
    r"""Share MSA realization and recycling across AlphaFold 2 variants."""

    input_embeddings: AlphaFold2InputEmbeddings | AlphaFold2MultimerInputEmbeddings
    recycling_embeddings: AlphaFold2RecyclingEmbeddings
    extra_msa_projection: nn.Linear
    extra_msa_stack: EvoformerStack
    template_msa_embedder: AlphaFold2TemplateMsaEmbedder | AlphaFold2MultimerTemplateMsaEmbedder | None
    evoformer_stack: EvoformerStack
    single_projection: nn.Linear
    template_embedder: AlphaFold2TemplateEmbedder | AlphaFold2MultimerTemplateEmbedder | None
    masked_msa_head: nn.Linear
    masked_msa_trained_classes: Tensor

    @abstractmethod
    def forward(
        self,
        input: Any,
        *,
        num_recycles: int | None = None,
        generator: torch.Generator | None = None,
    ) -> AlphaFold2Output:
        r"""Run one AlphaFold 2 structure-prediction pass."""
        ...

    def _init_masked_msa_head(self, msa_size: int, *, include_mask: bool) -> None:
        r"""Create the masked-MSA projection and register its supported token mask."""
        self.masked_msa_head = nn.Linear(msa_size, len(TOKENS))
        trained = _MSA_CLASS_MASK.clone()
        trained[TOKEN_INDEX["<mask>"]] = include_mask
        self.register_buffer("masked_msa_trained_classes", trained, persistent=False)

    def _masked_msa_logits(self, msa: Tensor) -> Tensor:
        r"""Project MSA activations to canonical token logits and mask unsupported classes."""
        return self.masked_msa_head(msa).masked_fill(~self.masked_msa_trained_classes.to(msa.device), -torch.inf)

    def _realize_msa(self, input: _AlphaFold2InputT, *, generator: torch.Generator | None) -> _AlphaFold2InputT:
        r"""Realize one MSA-feature ensemble for the entire batch."""
        msa_features, msa_mask, extra_msa_features, extra_msa_mask, bert_mask, true_msa = _realize_msa_features(
            input, self.config.msa, generator
        )
        realized = cast(_AlphaFold2InputT, cast(TensorClass, input).clone(recurse=False))
        realized.msa_features = msa_features
        realized.msa_mask = msa_mask
        realized.extra_msa_features = extra_msa_features
        realized.extra_msa_mask = extra_msa_mask
        realized.bert_mask = bert_mask
        realized.true_msa = true_msa
        return realized

    def _embed_and_refine(
        self,
        input: AlphaFold2RecyclingInput,
        *,
        previous_positions: Tensor,
        previous_msa_first_row: Tensor,
        previous_pair: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        r"""Embed recycled inputs and run the extra-MSA and main Evoformer stacks."""
        msa, pair, msa_mask, pair_mask = self.input_embeddings(input)
        original_msa_mask = msa_mask
        msa, pair = self.recycling_embeddings(
            msa,
            pair,
            input=input,
            previous_positions=previous_positions,
            previous_msa_first_row=previous_msa_first_row,
            previous_pair=previous_pair,
        )
        pair = pair * pair_mask.unsqueeze(-1).to(dtype=pair.dtype)
        pair = self._add_template_embedding(pair, input, pair_mask)
        extra_msa = self.extra_msa_projection(input.extra_msa_features)
        extra_msa_mask = input.extra_msa_mask
        extra_msa, pair = self.extra_msa_stack(
            extra_msa,
            pair,
            msa_mask=extra_msa_mask,
            pair_mask=pair_mask,
        )
        if self.template_msa_embedder is not None:
            template_activations, template_mask = self.template_msa_embedder(input)
            msa = torch.cat([msa, template_activations], dim=-3)
            msa_mask = torch.cat([msa_mask, template_mask], dim=-2)
        msa, pair = self.evoformer_stack(
            msa,
            pair,
            msa_mask=msa_mask,
            pair_mask=pair_mask,
        )
        msa_first_row = msa.select(dim=-3, index=0)
        single = self.single_projection(msa_first_row)
        if self.template_msa_embedder is not None:
            if isinstance(original_msa_mask, NestedTensor):
                # Keep one local index per original row, shared by all residues and channels.
                rows = original_msa_mask.select(-1, 0)
                index = torch.ones_like(rows, dtype=torch.long).cumsum(-1) - 1
                msa = torch.index_select(msa, -3, index)
            else:
                msa = msa.narrow(-3, 0, original_msa_mask.shape[-2])
        return msa, single, pair, msa_first_row

    def _initial_recycling(self, input: AlphaFold2RecyclingInput) -> tuple[Tensor, Tensor, Tensor]:
        r"""Create zero-initialized previous positions, MSA first row, and pair state."""
        token_shape = input.residue_mask.shape
        num_tokens = token_shape[-1]
        dtype = input.token_features.dtype
        device = input.token_features.device
        if isinstance(input.residue_mask, NestedTensor):
            zeros = torch.zeros_like(input.residue_mask, dtype=dtype)
            pair_zeros = zeros.unsqueeze(-1) + zeros.unsqueeze(-2)
            return (
                torch.zeros_like(zeros[..., None, None].expand(-1, -1, residue_constants.NUM_ATOM_TYPES, 3)),
                torch.zeros_like(zeros[..., None].expand(-1, -1, self.input_embeddings.msa_projection.out_features)),
                torch.zeros_like(
                    pair_zeros.unsqueeze(-1).expand(-1, -1, -1, self.input_embeddings.pair_left_projection.out_features)
                ),
            )
        return (
            torch.zeros(*token_shape, residue_constants.NUM_ATOM_TYPES, 3, device=device, dtype=dtype),
            torch.zeros(
                *token_shape,
                self.input_embeddings.msa_projection.out_features,
                device=device,
                dtype=dtype,
            ),
            torch.zeros(
                *token_shape[:-1],
                num_tokens,
                num_tokens,
                self.input_embeddings.pair_left_projection.out_features,
                device=device,
                dtype=dtype,
            ),
        )

    def _add_template_embedding(self, pair: Tensor, input: AlphaFold2RecyclingInput, pair_mask: Tensor) -> Tensor:
        r"""Add template pair embeddings when the template track is enabled."""
        if self.template_embedder is None:
            return pair
        return pair + self.template_embedder(pair, input, pair_mask=pair_mask)


class AlphaFold2Model(_AlphaFold2TrunkModel):
    r"""
    Predict monomeric protein structures with AlphaFold 2.

    Accepts [`AlphaFold2Input`][ofoldx.models.alphafold2.model.AlphaFold2Input] and returns
    [`AlphaFold2Output`][ofoldx.models.alphafold2.model.AlphaFold2Output].

    Args:
        config: Model architecture and inference configuration.

    Examples:
        >>> import torch
        >>> from ofoldx.models.alphafold2 import AlphaFold2Config, AlphaFold2Model
        >>> with torch.device("meta"):
        ...     model = AlphaFold2Model(AlphaFold2Config())
        >>> model.training
        True
    """

    config_class = AlphaFold2Config
    config: AlphaFold2Config

    def __init__(self, config: AlphaFold2Config | None = None) -> None:
        config = self.config_class() if config is None else config
        config.validate()
        super().__init__(config)
        input_config = config.input_embeddings
        recycling_config = config.recycling
        template_config = config.template
        evoformer_config = config.evoformer
        block_config = evoformer_config.block
        structure_module_config = config.structure_module
        heads = config.heads

        num_recycles = operator.index(config.num_recycles)
        if num_recycles < 1:
            fail("value_invalid", RequestRef("num_recycles", str(num_recycles)))
        num_ensembles = operator.index(config.num_ensembles)
        if num_ensembles < 1:
            fail("value_invalid", RequestRef("num_ensembles", str(num_ensembles)))
        self.input_embeddings = AlphaFold2InputEmbeddings(
            token_feature_size=input_config.token_feature_size,
            msa_size=evoformer_config.msa_size,
            pair_size=evoformer_config.pair_size,
            max_relative_residue=input_config.max_relative_residue,
        )
        self.recycling_embeddings = AlphaFold2RecyclingEmbeddings(
            msa_size=evoformer_config.msa_size,
            pair_size=evoformer_config.pair_size,
            recycle_positions=recycling_config.recycle_positions,
            recycle_features=recycling_config.recycle_features,
            previous_positions_min_distance=recycling_config.previous_positions.min_distance,
            previous_positions_max_distance=recycling_config.previous_positions.max_distance,
            num_previous_position_distogram_bins=recycling_config.previous_positions.num_distogram_bins,
        )
        self.template_embedder: AlphaFold2TemplateEmbedder | None = None
        if template_config is not None:
            self.template_embedder = AlphaFold2TemplateEmbedder(
                query_size=evoformer_config.pair_size,
                template_size=template_config.template_pair_stack.pair_size,
                num_blocks=template_config.template_pair_stack.num_blocks,
                num_distogram_bins=template_config.num_distogram_bins,
                min_distance=template_config.min_distance,
                max_distance=template_config.max_distance,
                vocab_size=len(TOKENS),
                use_template_unit_vector=template_config.use_template_unit_vector,
                triangle_multiplication_hidden_size=(
                    template_config.template_pair_stack.triangle_multiplication_outgoing.hidden_size
                ),
                triangle_attention_head_size=(
                    template_config.template_pair_stack.triangle_attention_starting_node.head_size
                ),
                num_triangle_attention_heads=(
                    template_config.template_pair_stack.triangle_attention_starting_node.num_attention_heads
                ),
                expansion=template_config.template_pair_stack.transition.expansion,
                dropout=template_config.template_pair_stack.triangle_attention_starting_node.dropout,
                num_attention_heads=template_config.attention.num_attention_heads,
                backend="auto",
            )
        self.extra_msa_projection = nn.Linear(
            len(TOKENS) + 2,
            evoformer_config.extra_msa_size,
        )
        evoformer_block_type = (
            OuterProductFirstEvoformerBlock if block_config.outer_product_mean.first else EvoformerBlock
        )
        self.extra_msa_stack = EvoformerStack(
            block=evoformer_block_type,
            msa_block=ExtraMsaTrackBlock,
            num_blocks=evoformer_config.num_extra_msa_blocks,
            msa_size=evoformer_config.extra_msa_size,
            pair_size=evoformer_config.pair_size,
            outer_product_hidden_size=block_config.outer_product_mean.hidden_size,
            num_msa_row_attention_heads=block_config.msa_row_attention_with_pair_bias.num_attention_heads,
            num_msa_column_attention_heads=block_config.msa_row_attention_with_pair_bias.num_attention_heads,
            triangle_multiplication_outgoing_hidden_size=(block_config.triangle_multiplication_outgoing.hidden_size),
            triangle_multiplication_incoming_hidden_size=(block_config.triangle_multiplication_outgoing.hidden_size),
            triangle_attention_head_size=block_config.triangle_attention_starting_node.head_size,
            num_triangle_attention_starting_node_heads=(
                block_config.triangle_attention_starting_node.num_attention_heads
            ),
            num_triangle_attention_ending_node_heads=(
                block_config.triangle_attention_starting_node.num_attention_heads
            ),
            msa_transition_expansion=block_config.msa_transition.expansion,
            pair_transition_expansion=block_config.pair_transition.expansion,
            msa_dropout=block_config.msa_row_attention_with_pair_bias.dropout,
            pair_dropout=block_config.triangle_attention_starting_node.dropout,
            backend="auto",
        )
        self.template_msa_embedder: AlphaFold2TemplateMsaEmbedder | None = None
        if template_config is not None and template_config.embed_torsion_angles:
            self.template_msa_embedder = AlphaFold2TemplateMsaEmbedder(
                vocab_size=len(TOKENS),
                msa_size=evoformer_config.msa_size,
            )
        self.evoformer_stack = EvoformerStack(
            block=evoformer_block_type,
            num_blocks=evoformer_config.num_blocks,
            msa_size=evoformer_config.msa_size,
            pair_size=evoformer_config.pair_size,
            outer_product_hidden_size=block_config.outer_product_mean.hidden_size,
            num_msa_row_attention_heads=block_config.msa_row_attention_with_pair_bias.num_attention_heads,
            num_msa_column_attention_heads=block_config.msa_row_attention_with_pair_bias.num_attention_heads,
            triangle_multiplication_outgoing_hidden_size=(block_config.triangle_multiplication_outgoing.hidden_size),
            triangle_multiplication_incoming_hidden_size=(block_config.triangle_multiplication_outgoing.hidden_size),
            triangle_attention_head_size=block_config.triangle_attention_starting_node.head_size,
            num_triangle_attention_starting_node_heads=(
                block_config.triangle_attention_starting_node.num_attention_heads
            ),
            num_triangle_attention_ending_node_heads=(
                block_config.triangle_attention_starting_node.num_attention_heads
            ),
            msa_transition_expansion=block_config.msa_transition.expansion,
            pair_transition_expansion=block_config.pair_transition.expansion,
            msa_dropout=block_config.msa_row_attention_with_pair_bias.dropout,
            pair_dropout=block_config.triangle_attention_starting_node.dropout,
            backend="auto",
        )
        self.single_projection = nn.Linear(evoformer_config.msa_size, evoformer_config.single_size)
        self.structure_module = AlphaFold2StructureModule(
            single_size=evoformer_config.single_size,
            pair_size=evoformer_config.pair_size,
            num_blocks=structure_module_config.num_blocks,
            num_transition_projections=structure_module_config.num_transition_projections,
            hidden_size=structure_module_config.hidden_size,
            num_attention_heads=structure_module_config.num_attention_heads,
            scalar_query_key_size=structure_module_config.scalar_query_key_size,
            scalar_value_size=structure_module_config.scalar_value_size,
            num_query_key_points=structure_module_config.num_query_key_points,
            num_value_points=structure_module_config.num_value_points,
            dropout=structure_module_config.dropout,
            position_scale=structure_module_config.position_scale,
            sidechain_hidden_size=structure_module_config.sidechain.hidden_size,
            num_sidechain_blocks=structure_module_config.sidechain.num_blocks,
        )
        self.distogram_head = DistogramHead(
            pair_size=evoformer_config.pair_size,
            num_bins=heads.distogram.num_distogram_bins,
        )
        self.predicted_lddt_head = AlphaFold2PredictedLddtHead(
            input_size=structure_module_config.hidden_size,
            hidden_size=heads.predicted_lddt.hidden_size,
            num_plddt_bins=heads.predicted_lddt.num_plddt_bins,
        )
        self.predicted_aligned_error_head: nn.Linear | None = None
        if heads.predicted_aligned_error.enabled:
            self.predicted_aligned_error_head = nn.Linear(
                evoformer_config.pair_size,
                heads.predicted_aligned_error.num_pae_bins,
            )
        self.experimentally_resolved_head = nn.Linear(
            evoformer_config.single_size,
            heads.experimentally_resolved.num_atom_types,
        )
        self._init_masked_msa_head(evoformer_config.msa_size, include_mask=True)
        self.post_init()

    def initialize_parameters(self) -> None:
        r"""Initialize output-head and component weights and biases."""
        if any(parameter.is_meta for parameter in self.parameters()):
            return
        with torch.no_grad():
            _initialize_alphafold2_components(self)
        nn.init.zeros_(self.distogram_head.projection.weight)
        nn.init.zeros_(self.distogram_head.projection.bias)
        if self.predicted_aligned_error_head is not None:
            nn.init.zeros_(self.predicted_aligned_error_head.weight)
            nn.init.zeros_(self.predicted_aligned_error_head.bias)
        nn.init.zeros_(self.experimentally_resolved_head.weight)
        nn.init.zeros_(self.experimentally_resolved_head.bias)
        nn.init.zeros_(self.masked_msa_head.weight)
        nn.init.zeros_(self.masked_msa_head.bias)

    def forward(
        self,
        input: AlphaFold2Input,
        *,
        num_recycles: int | None = None,
        generator: torch.Generator | None = None,
    ) -> AlphaFold2Output:
        r"""
        Run one AlphaFold 2 structure-prediction pass.

        The input tensors use batch and residue axes ``(B, N)``. When
        ``input.msa_features`` is absent, ``generator`` controls MSA row sampling,
        masking, clustering, and extra-MSA cropping. Precomputed MSA features do
        not consume this generator. Dropout follows the module's training mode and
        uses PyTorch's ambient random state.

        Args:
            input: Monomer features aligned to ``B`` systems and ``N``
                residues.
            num_recycles: Number of trunk passes, including the initial pass.
                ``None`` uses the configured value.
            generator: Optional generator for stochastic MSA feature construction.

        Returns:
            Predictions with atom37 coordinates in angstroms and tensor axes
                described by [`AlphaFold2Output`][].

        Raises:
            InvalidRequestError: If the number of recycling passes or input ensembles is not positive.
        """

        num_recycles = operator.index(self.config.num_recycles if num_recycles is None else num_recycles)
        if num_recycles < 1:
            fail("value_invalid", RequestRef("num_recycles", str(num_recycles)))

        msa, single, pair, structure, realized = self._run_cycles(input, num_recycles=num_recycles, generator=generator)
        assert realized.msa_features is not None
        distogram_logits = self.distogram_head(pair)
        plddt_logits = self.predicted_lddt_head(structure.structure_module)
        pae_logits = None if self.predicted_aligned_error_head is None else self.predicted_aligned_error_head(pair)
        resolved_logits = self.experimentally_resolved_head(single)
        masked_msa_logits = self._masked_msa_logits(msa)
        optional_output = {
            name: value
            for name, value in (
                ("true_msa", realized.true_msa),
                ("bert_mask", realized.bert_mask),
                ("pae_logits", pae_logits),
            )
            if value is not None
        }
        return AlphaFold2Output(
            single=single,
            pair=pair,
            frames=structure.trajectory.movedim(0, 1),
            atom14_positions=structure.atom14_positions.movedim(0, 1),
            sidechain_frames=structure.sidechain_frames.movedim(0, 1),
            final_atom_positions=structure.final_atom_positions,
            final_atom_mask=structure.final_atom_mask,
            final_atom14_positions=structure.final_atom14_positions,
            final_atom14_mask=structure.final_atom14_mask,
            sidechain_angles=structure.sidechain_angles.movedim(0, 1),
            sidechain_unnormalized_angles=structure.sidechain_unnormalized_angles.movedim(0, 1),
            distogram_logits=distogram_logits,
            masked_msa_logits=masked_msa_logits,
            plddt_logits=plddt_logits,
            resolved_logits=resolved_logits,
            num_recycles=torch.full((single.shape[0],), num_recycles, dtype=torch.int64, device=single.device),
            batch_size=[single.shape[0]],
            **cast(Any, optional_output),
        )

    def _run_cycles(
        self,
        input: _AlphaFold2InputT,
        *,
        num_recycles: int,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, AlphaFold2StructureModuleOutput, _AlphaFold2InputT]:
        r"""Run recycling with gradients on the final pass."""
        num_ensembles = operator.index(self.config.num_ensembles)
        if num_ensembles < 1:
            fail("value_invalid", RequestRef("num_ensembles", str(num_ensembles)))
        needs_realize = input.msa_features is None
        resample = needs_realize and self.config.msa.resample_msa_in_recycling
        fixed_ensemble: tuple[_AlphaFold2InputT, ...] | None = None
        if needs_realize and not resample:
            fixed_ensemble = tuple(self._realize_msa(input, generator=generator) for _ in range(num_ensembles))
        previous_positions, previous_msa_first_row, previous_pair = self._initial_recycling(input)
        for cycle in range(num_recycles):
            if needs_realize:
                if resample:
                    cycle_inputs = tuple(self._realize_msa(input, generator=generator) for _ in range(num_ensembles))
                else:
                    assert fixed_ensemble is not None
                    cycle_inputs = fixed_ensemble
            else:
                cycle_inputs = (input,) * num_ensembles
            final_cycle = cycle == num_recycles - 1
            grad_enabled = torch.is_grad_enabled() and final_cycle
            with torch.set_grad_enabled(grad_enabled):
                msa, single, pair, msa_first_row, cycle_input = self._run_ensemble(
                    cycle_inputs,
                    previous_positions=previous_positions,
                    previous_msa_first_row=previous_msa_first_row,
                    previous_pair=previous_pair,
                )
                structure = self.structure_module(single, pair, cycle_input)
            if final_cycle:
                break
            previous_positions = structure.final_atom_positions.detach()
            previous_msa_first_row = msa_first_row.detach()
            previous_pair = pair.detach()
        return msa, single, pair, structure, cycle_input

    def _run_ensemble(
        self,
        inputs: tuple[_AlphaFold2InputT, ...],
        *,
        previous_positions: Tensor,
        previous_msa_first_row: Tensor,
        previous_pair: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, _AlphaFold2InputT]:
        r"""Average single, pair, and first-row MSA activations across input ensembles."""
        selected_msa = None
        selected_input = inputs[0]
        single_sum = None
        pair_sum = None
        msa_first_row_sum = None
        for index, ensemble_input in enumerate(inputs):
            msa, single, pair, msa_first_row = self._embed_and_refine(
                ensemble_input,
                previous_positions=previous_positions,
                previous_msa_first_row=previous_msa_first_row,
                previous_pair=previous_pair,
            )
            if index == 0:
                selected_msa = msa
                selected_input = ensemble_input
            single_sum = single if single_sum is None else single_sum + single
            pair_sum = pair if pair_sum is None else pair_sum + pair
            msa_first_row_sum = msa_first_row if msa_first_row_sum is None else msa_first_row_sum + msa_first_row

        assert selected_msa is not None
        assert single_sum is not None
        assert pair_sum is not None
        assert msa_first_row_sum is not None
        if len(inputs) == 1:
            return selected_msa, single_sum, pair_sum, msa_first_row_sum, selected_input
        scale = 1.0 / len(inputs)
        return (
            selected_msa,
            single_sum * scale,
            pair_sum * scale,
            msa_first_row_sum * scale,
            selected_input,
        )


class AlphaFold2InitialGuessModel(AlphaFold2Model):
    r"""
    Evaluate a target--binder complex with the AF2 monomer/pTM initial-guess equation.

    The parameter graph is identical to [`AlphaFold2Model`][]. The first pass
    recycles the input atom37 coordinates instead of zeros. This is ColabDesign's
    ``use_initial_guess`` path; it does not initialize Structure Module frames
    (the distinct ``use_initial_atom_pos`` path is disabled by PXDesign). The
    all-GAP template retains backbone/CB geometry and masks pair features
    between the target and binder asymmetric units.

    Args:
        config: Initial-guess model architecture and inference configuration.
    """

    config_class = AlphaFold2InitialGuessConfig
    config: AlphaFold2InitialGuessConfig

    def __init__(self, config: AlphaFold2InitialGuessConfig | None = None) -> None:
        super().__init__(config)

    def _initial_recycling(
        self,
        input: AlphaFold2RecyclingInput,
    ) -> tuple[Tensor, Tensor, Tensor]:
        r"""Seed the first recycling pass with the initial-guess atom37 coordinates."""
        _, previous_msa_first_row, previous_pair = super()._initial_recycling(input)
        initial_guess_input = cast(AlphaFold2InitialGuessInput, input)
        return initial_guess_input.initial_recycling_positions, previous_msa_first_row, previous_pair

    def _add_template_embedding(
        self,
        pair: Tensor,
        input: AlphaFold2RecyclingInput,
        pair_mask: Tensor,
    ) -> Tensor:
        r"""Add intra-unit template pair embeddings while masking target-binder pairs."""
        if self.template_embedder is None:
            return pair
        initial_guess_input = cast(AlphaFold2InitialGuessInput, input)
        template_pair_mask = initial_guess_input.chain_index.unsqueeze(-1) == initial_guess_input.chain_index.unsqueeze(
            -2
        )
        return pair + self.template_embedder(
            pair,
            initial_guess_input,
            pair_mask=pair_mask,
            template_pair_mask=template_pair_mask,
        )


class AlphaFold2MultimerModel(_AlphaFold2TrunkModel):
    r"""
    Predict multimeric protein structures with AlphaFold-Multimer.

    Accepts [`AlphaFold2MultimerInput`][ofoldx.models.alphafold2.model.AlphaFold2MultimerInput] and returns
    [`AlphaFold2Output`][ofoldx.models.alphafold2.model.AlphaFold2Output].

    Args:
        config: Model architecture and inference configuration.
    """

    config_class = AlphaFold2MultimerConfig
    config: AlphaFold2MultimerConfig

    def __init__(self, config: AlphaFold2MultimerConfig | None = None) -> None:
        config = self.config_class() if config is None else config
        config.validate()
        super().__init__(config)
        input_config = config.input_embeddings
        recycling_config = config.recycling
        template_config = config.template
        evoformer_config: AlphaFold2EvoformerConfig = config.evoformer
        block_config = evoformer_config.block
        structure_module_config = config.structure_module
        heads = config.heads

        num_recycles = operator.index(config.num_recycles)
        if num_recycles < 1:
            fail("value_invalid", RequestRef("num_recycles", str(num_recycles)))
        num_ensembles = operator.index(config.num_ensembles)
        if num_ensembles < 1:
            fail("value_invalid", RequestRef("num_ensembles", str(num_ensembles)))
        self.input_embeddings = AlphaFold2MultimerInputEmbeddings(
            token_feature_size=input_config.token_feature_size,
            msa_size=evoformer_config.msa_size,
            pair_size=evoformer_config.pair_size,
            max_relative_residue=input_config.max_relative_residue,
            max_relative_chain=input_config.max_relative_chain,
            use_chain_relative=input_config.use_chain_relative,
        )
        self.recycling_embeddings = AlphaFold2RecyclingEmbeddings(
            msa_size=evoformer_config.msa_size,
            pair_size=evoformer_config.pair_size,
            recycle_positions=recycling_config.recycle_positions,
            recycle_features=recycling_config.recycle_features,
            previous_positions_min_distance=recycling_config.previous_positions.min_distance,
            previous_positions_max_distance=recycling_config.previous_positions.max_distance,
            num_previous_position_distogram_bins=recycling_config.previous_positions.num_distogram_bins,
        )
        self.template_embedder: AlphaFold2MultimerTemplateEmbedder | None = None
        if template_config is not None:
            self.template_embedder = AlphaFold2MultimerTemplateEmbedder(
                query_size=evoformer_config.pair_size,
                template_size=template_config.template_pair_stack.pair_size,
                num_blocks=template_config.template_pair_stack.num_blocks,
                num_distogram_bins=template_config.num_distogram_bins,
                min_distance=template_config.min_distance,
                max_distance=template_config.max_distance,
                vocab_size=len(TOKENS),
                triangle_multiplication_hidden_size=(
                    template_config.template_pair_stack.triangle_multiplication_outgoing.hidden_size
                ),
                triangle_attention_head_size=(
                    template_config.template_pair_stack.triangle_attention_starting_node.head_size
                ),
                num_triangle_attention_heads=(
                    template_config.template_pair_stack.triangle_attention_starting_node.num_attention_heads
                ),
                expansion=template_config.template_pair_stack.transition.expansion,
                dropout=template_config.template_pair_stack.triangle_attention_starting_node.dropout,
                backend="auto",
            )
        self.extra_msa_projection = nn.Linear(
            len(TOKENS) + 2,
            evoformer_config.extra_msa_size,
        )
        evoformer_block_type = (
            OuterProductFirstEvoformerBlock if block_config.outer_product_mean.first else EvoformerBlock
        )
        self.extra_msa_stack = EvoformerStack(
            block=evoformer_block_type,
            msa_block=ExtraMsaTrackBlock,
            num_blocks=evoformer_config.num_extra_msa_blocks,
            msa_size=evoformer_config.extra_msa_size,
            pair_size=evoformer_config.pair_size,
            outer_product_hidden_size=block_config.outer_product_mean.hidden_size,
            num_msa_row_attention_heads=block_config.msa_row_attention_with_pair_bias.num_attention_heads,
            num_msa_column_attention_heads=block_config.msa_row_attention_with_pair_bias.num_attention_heads,
            triangle_multiplication_outgoing_hidden_size=(block_config.triangle_multiplication_outgoing.hidden_size),
            triangle_multiplication_incoming_hidden_size=(block_config.triangle_multiplication_outgoing.hidden_size),
            triangle_attention_head_size=block_config.triangle_attention_starting_node.head_size,
            num_triangle_attention_starting_node_heads=(
                block_config.triangle_attention_starting_node.num_attention_heads
            ),
            num_triangle_attention_ending_node_heads=(
                block_config.triangle_attention_starting_node.num_attention_heads
            ),
            msa_transition_expansion=block_config.msa_transition.expansion,
            pair_transition_expansion=block_config.pair_transition.expansion,
            msa_dropout=block_config.msa_row_attention_with_pair_bias.dropout,
            pair_dropout=block_config.triangle_attention_starting_node.dropout,
            backend="auto",
        )
        self.template_msa_embedder: AlphaFold2MultimerTemplateMsaEmbedder | None = None
        if template_config is not None:
            self.template_msa_embedder = AlphaFold2MultimerTemplateMsaEmbedder(
                vocab_size=len(TOKENS),
                msa_size=evoformer_config.msa_size,
            )
        self.evoformer_stack = EvoformerStack(
            block=evoformer_block_type,
            num_blocks=evoformer_config.num_blocks,
            msa_size=evoformer_config.msa_size,
            pair_size=evoformer_config.pair_size,
            outer_product_hidden_size=block_config.outer_product_mean.hidden_size,
            num_msa_row_attention_heads=block_config.msa_row_attention_with_pair_bias.num_attention_heads,
            num_msa_column_attention_heads=block_config.msa_row_attention_with_pair_bias.num_attention_heads,
            triangle_multiplication_outgoing_hidden_size=(block_config.triangle_multiplication_outgoing.hidden_size),
            triangle_multiplication_incoming_hidden_size=(block_config.triangle_multiplication_outgoing.hidden_size),
            triangle_attention_head_size=block_config.triangle_attention_starting_node.head_size,
            num_triangle_attention_starting_node_heads=(
                block_config.triangle_attention_starting_node.num_attention_heads
            ),
            num_triangle_attention_ending_node_heads=(
                block_config.triangle_attention_starting_node.num_attention_heads
            ),
            msa_transition_expansion=block_config.msa_transition.expansion,
            pair_transition_expansion=block_config.pair_transition.expansion,
            msa_dropout=block_config.msa_row_attention_with_pair_bias.dropout,
            pair_dropout=block_config.triangle_attention_starting_node.dropout,
            backend="auto",
        )
        self.single_projection = nn.Linear(evoformer_config.msa_size, evoformer_config.single_size)
        self.structure_module = AlphaFold2MultimerStructureModule(
            single_size=evoformer_config.single_size,
            pair_size=evoformer_config.pair_size,
            num_blocks=structure_module_config.num_blocks,
            num_transition_projections=structure_module_config.num_transition_projections,
            hidden_size=structure_module_config.hidden_size,
            num_attention_heads=structure_module_config.num_attention_heads,
            scalar_query_key_size=structure_module_config.scalar_query_key_size,
            scalar_value_size=structure_module_config.scalar_value_size,
            num_query_key_points=structure_module_config.num_query_key_points,
            num_value_points=structure_module_config.num_value_points,
            dropout=structure_module_config.dropout,
            position_scale=structure_module_config.position_scale,
            sidechain_hidden_size=structure_module_config.sidechain.hidden_size,
            num_sidechain_blocks=structure_module_config.sidechain.num_blocks,
        )
        self.distogram_head = DistogramHead(
            pair_size=evoformer_config.pair_size,
            num_bins=heads.distogram.num_distogram_bins,
        )
        self.predicted_lddt_head = AlphaFold2PredictedLddtHead(
            input_size=structure_module_config.hidden_size,
            hidden_size=heads.predicted_lddt.hidden_size,
            num_plddt_bins=heads.predicted_lddt.num_plddt_bins,
        )
        # The multimer TM head is always present.
        self.predicted_aligned_error_head = nn.Linear(
            evoformer_config.pair_size,
            heads.predicted_aligned_error.num_pae_bins,
        )
        self.experimentally_resolved_head = nn.Linear(
            evoformer_config.single_size,
            heads.experimentally_resolved.num_atom_types,
        )
        self._init_masked_msa_head(evoformer_config.msa_size, include_mask=False)
        self.post_init()

    def initialize_parameters(self) -> None:
        r"""Initialize output-head and component weights and biases."""
        if any(parameter.is_meta for parameter in self.parameters()):
            return
        with torch.no_grad():
            _initialize_alphafold2_components(self)
        nn.init.zeros_(self.distogram_head.projection.weight)
        nn.init.zeros_(self.distogram_head.projection.bias)
        nn.init.zeros_(self.predicted_aligned_error_head.weight)
        nn.init.zeros_(self.predicted_aligned_error_head.bias)
        nn.init.zeros_(self.experimentally_resolved_head.weight)
        nn.init.zeros_(self.experimentally_resolved_head.bias)
        nn.init.zeros_(self.masked_msa_head.weight)
        nn.init.zeros_(self.masked_msa_head.bias)

    def forward(
        self,
        input: AlphaFold2MultimerInput,
        *,
        num_recycles: int | None = None,
        generator: torch.Generator | None = None,
    ) -> AlphaFold2Output:
        r"""
        Run one AlphaFold 2 structure-prediction pass.

        The input tensors use batch and residue axes ``(B, N)``. When
        ``input.msa_features`` is absent, ``generator`` controls MSA row sampling,
        masking, clustering, and extra-MSA cropping. Precomputed MSA features do
        not consume this generator. Dropout follows the module's training mode and
        uses PyTorch's ambient random state.

        Args:
            input: Multimer features aligned to ``B`` systems and ``N``
                residues.
            num_recycles: Maximum number of trunk passes, including the initial pass.
                Early stopping may execute fewer. ``None`` uses the configured value.
            generator: Optional generator for stochastic MSA feature construction.

        Returns:
            Predictions with atom37 coordinates in angstroms and tensor axes
                described by [`AlphaFold2Output`][].

        Raises:
            InvalidRequestError: If the number of recycling passes or input ensembles is not positive.
        """

        num_recycles = operator.index(self.config.num_recycles if num_recycles is None else num_recycles)
        if num_recycles < 1:
            fail("value_invalid", RequestRef("num_recycles", str(num_recycles)))

        msa, single, pair, structure, realized, executed_recycles = self._run_cycles(
            input, num_recycles=num_recycles, generator=generator
        )
        assert realized.msa_features is not None
        distogram_logits = self.distogram_head(pair)
        plddt_logits = self.predicted_lddt_head(structure.structure_module)
        pae_logits = None if self.predicted_aligned_error_head is None else self.predicted_aligned_error_head(pair)
        resolved_logits = self.experimentally_resolved_head(single)
        masked_msa_logits = self._masked_msa_logits(msa)
        optional_output = {
            name: value
            for name, value in (
                ("true_msa", realized.true_msa),
                ("bert_mask", realized.bert_mask),
                ("pae_logits", pae_logits),
            )
            if value is not None
        }
        return AlphaFold2Output(
            single=single,
            pair=pair,
            frames=structure.trajectory.movedim(0, 1),
            atom14_positions=structure.atom14_positions.movedim(0, 1),
            sidechain_frames=structure.sidechain_frames.movedim(0, 1),
            final_atom_positions=structure.final_atom_positions,
            final_atom_mask=structure.final_atom_mask,
            final_atom14_positions=structure.final_atom14_positions,
            final_atom14_mask=structure.final_atom14_mask,
            sidechain_angles=structure.sidechain_angles.movedim(0, 1),
            sidechain_unnormalized_angles=structure.sidechain_unnormalized_angles.movedim(0, 1),
            distogram_logits=distogram_logits,
            masked_msa_logits=masked_msa_logits,
            plddt_logits=plddt_logits,
            resolved_logits=resolved_logits,
            num_recycles=torch.full((single.shape[0],), executed_recycles, dtype=torch.int64, device=single.device),
            batch_size=[single.shape[0]],
            **cast(Any, optional_output),
        )

    def _run_cycles(
        self,
        input: _AlphaFold2InputT,
        *,
        num_recycles: int,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, AlphaFold2StructureModuleOutput, _AlphaFold2InputT, int]:
        r"""Run recycling with gradients on the final pass."""
        num_ensembles = operator.index(self.config.num_ensembles)
        if num_ensembles < 1:
            fail("value_invalid", RequestRef("num_ensembles", str(num_ensembles)))
        needs_realize = input.msa_features is None
        resample = needs_realize and self.config.msa.resample_msa_in_recycling
        fixed_ensemble: tuple[_AlphaFold2InputT, ...] | None = None
        if needs_realize and not resample:
            fixed_ensemble = tuple(self._realize_msa(input, generator=generator) for _ in range(num_ensembles))
        previous_positions, previous_msa_first_row, previous_pair = self._initial_recycling(input)
        early_stop_tolerance = self.config.recycle_early_stop_tolerance
        stop_after_cycle = False
        for cycle in range(num_recycles):
            if needs_realize:
                if resample:
                    cycle_inputs = tuple(self._realize_msa(input, generator=generator) for _ in range(num_ensembles))
                else:
                    assert fixed_ensemble is not None
                    cycle_inputs = fixed_ensemble
            else:
                cycle_inputs = (input,) * num_ensembles
            final_cycle = stop_after_cycle or cycle == num_recycles - 1
            grad_enabled = torch.is_grad_enabled() and final_cycle
            with torch.set_grad_enabled(grad_enabled):
                msa, single, pair, msa_first_row, cycle_input = self._run_ensemble(
                    cycle_inputs,
                    previous_positions=previous_positions,
                    previous_msa_first_row=previous_msa_first_row,
                    previous_pair=previous_pair,
                )
                structure = self.structure_module(single, pair, cycle_input)
            if final_cycle:
                break
            next_positions = structure.final_atom_positions.detach()
            if early_stop_tolerance is not None:
                ca_index = residue_constants.atom_order["CA"]
                previous_ca = previous_positions[..., ca_index, :]
                next_ca = next_positions[..., ca_index, :]
                previous_distances = torch.sqrt(
                    torch.square(previous_ca.unsqueeze(-2) - previous_ca.unsqueeze(-3)).sum(dim=-1)
                )
                next_distances = torch.sqrt(torch.square(next_ca.unsqueeze(-2) - next_ca.unsqueeze(-3)).sum(dim=-1))
                squared_difference = torch.square(previous_distances - next_distances)
                pair_mask = input.residue_mask.unsqueeze(-1) * input.residue_mask.unsqueeze(-2)
                # The recycle early-stop is control flow, not a reported metric: clamp so the decision
                # stays well defined. A NaN difference would compare False and silently disable the
                # early stop, burning every remaining cycle.
                mean_squared_difference = (squared_difference * pair_mask).sum(dim=(-2, -1)) / (
                    pair_mask.sum(dim=(-2, -1)).clamp_min(1)
                )
                difference = torch.sqrt(mean_squared_difference + 1e-8)
                stop_after_cycle = bool((difference <= early_stop_tolerance).all())
            previous_positions = next_positions
            previous_msa_first_row = msa_first_row.detach()
            previous_pair = pair.detach()
        return msa, single, pair, structure, cycle_input, cycle + 1

    def _run_ensemble(
        self,
        inputs: tuple[_AlphaFold2InputT, ...],
        *,
        previous_positions: Tensor,
        previous_msa_first_row: Tensor,
        previous_pair: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, _AlphaFold2InputT]:
        r"""Average single, pair, and first-row MSA activations across input ensembles."""
        selected_msa = None
        selected_input = inputs[0]
        single_sum = None
        pair_sum = None
        msa_first_row_sum = None
        for ensemble_input in inputs:
            msa, single, pair, msa_first_row = self._embed_and_refine(
                ensemble_input,
                previous_positions=previous_positions,
                previous_msa_first_row=previous_msa_first_row,
                previous_pair=previous_pair,
            )
            selected_msa = msa
            selected_input = ensemble_input
            single_sum = single if single_sum is None else single_sum + single
            pair_sum = pair if pair_sum is None else pair_sum + pair
            msa_first_row_sum = msa_first_row if msa_first_row_sum is None else msa_first_row_sum + msa_first_row

        assert selected_msa is not None
        assert single_sum is not None
        assert pair_sum is not None
        assert msa_first_row_sum is not None
        if len(inputs) == 1:
            return selected_msa, single_sum, pair_sum, msa_first_row_sum, selected_input
        scale = 1.0 / len(inputs)
        return (
            selected_msa,
            single_sum * scale,
            pair_sum * scale,
            msa_first_row_sum * scale,
            selected_input,
        )


class AlphaFold2InputEmbeddings(nn.Module):
    r"""Build initial token/MSA/pair activations before recycling or Evoformer blocks."""

    def __init__(
        self,
        *,
        token_feature_size: int,
        msa_size: int,
        pair_size: int,
        max_relative_residue: int,
    ) -> None:
        super().__init__()
        self.max_relative_residue = max_relative_residue
        self.token_projection = nn.Linear(token_feature_size, msa_size)
        self.msa_projection = nn.Linear(2 * len(TOKENS) + 3, msa_size)
        self.pair_left_projection = nn.Linear(token_feature_size, pair_size)
        self.pair_right_projection = nn.Linear(token_feature_size, pair_size)
        self.relative_position_projection = nn.Linear(2 * max_relative_residue + 1, pair_size)

    def forward(self, input: AlphaFold2Input) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        assert input.msa_features is not None
        assert input.msa_mask is not None
        token_embedding = self.token_projection(input.token_features)
        msa = token_embedding.unsqueeze(-3) + self.msa_projection(input.msa_features)
        pair = self._build_pair_activations(input)
        residue_mask = input.residue_mask.to(torch.bool).expand_as(input.msa_mask.select(-2, 0))
        pair_mask = residue_mask.unsqueeze(-1) & residue_mask.unsqueeze(-2)
        return msa, pair, input.msa_mask, pair_mask

    def _build_pair_activations(self, input: AlphaFold2Input) -> Tensor:
        r"""Project left/right token features and add clipped relative-position encodings."""
        pair_left = self.pair_left_projection(input.token_features)
        pair_right = self.pair_right_projection(input.token_features)
        pair = pair_left.unsqueeze(-2) + pair_right.unsqueeze(-3)
        relative_position = _clipped_relative_position(input.residue_index, self.max_relative_residue).to(
            device=pair.device,
            dtype=pair.dtype,
        )
        return pair + self.relative_position_projection(relative_position)


class AlphaFold2MultimerInputEmbeddings(nn.Module):
    r"""Build initial token/MSA/pair activations with chain-relative position encodings."""

    def __init__(
        self,
        *,
        token_feature_size: int,
        msa_size: int,
        pair_size: int,
        max_relative_residue: int,
        max_relative_chain: int,
        use_chain_relative: bool,
    ) -> None:
        super().__init__()
        self.max_relative_residue = max_relative_residue
        self.max_relative_chain = max_relative_chain
        self.use_chain_relative = use_chain_relative
        self.token_projection = nn.Linear(token_feature_size, msa_size)
        self.msa_projection = nn.Linear(2 * len(TOKENS) + 3, msa_size)
        self.pair_left_projection = nn.Linear(token_feature_size, pair_size)
        self.pair_right_projection = nn.Linear(token_feature_size, pair_size)
        self.relative_position_projection = nn.Linear(self.relative_feature_size, pair_size)

    @property
    def relative_feature_size(self) -> int:
        r"""Return the number of relative-position input features."""
        if self.use_chain_relative:
            return (2 * self.max_relative_residue + 2) + 1 + (2 * self.max_relative_chain + 2)
        return 2 * self.max_relative_residue + 1

    def forward(self, input: AlphaFold2MultimerInput) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        assert input.msa_features is not None
        assert input.msa_mask is not None
        token_embedding = self.token_projection(input.token_features)
        msa = token_embedding.unsqueeze(-3) + self.msa_projection(input.msa_features)
        pair = self._build_pair_activations(input)
        residue_mask = input.residue_mask.to(torch.bool).expand_as(input.msa_mask.select(-2, 0))
        pair_mask = (residue_mask.unsqueeze(-1) & residue_mask.unsqueeze(-2)).to(dtype=pair.dtype)
        return msa, pair, input.msa_mask, pair_mask

    def _build_pair_activations(self, input: AlphaFold2MultimerInput) -> Tensor:
        r"""Project left/right token features and add multimer relative-position encodings."""
        pair_left = self.pair_left_projection(input.token_features)
        pair_right = self.pair_right_projection(input.token_features)
        pair = pair_left.unsqueeze(-2) + pair_right.unsqueeze(-3)
        relative_position = self._relative_encoding(input, dtype=pair.dtype).to(device=pair.device)
        return pair + self.relative_position_projection(relative_position)

    def _relative_encoding(self, input: AlphaFold2MultimerInput, *, dtype: torch.dtype | None = None) -> Tensor:
        r"""Encode residue, entity, and chain-copy relative offsets as one-hot pair features."""
        target_dtype = self.relative_position_projection.weight.dtype if dtype is None else dtype
        max_relative_residue = self.max_relative_residue
        residue_index = input.residue_index
        chain_index = input.chain_index
        offset = residue_index.unsqueeze(-1) - residue_index.unsqueeze(-2)
        same_chain = chain_index.unsqueeze(-1) == chain_index.unsqueeze(-2)
        if not self.use_chain_relative:
            clipped = torch.clamp(offset + max_relative_residue, min=0, max=2 * max_relative_residue)
            return F.one_hot(clipped.long(), num_classes=2 * max_relative_residue + 1).to(target_dtype)
        clipped = torch.clamp(offset + max_relative_residue, min=0, max=2 * max_relative_residue)
        final_offset = torch.where(
            same_chain,
            clipped,
            torch.full_like(clipped, 2 * max_relative_residue + 1),
        )
        relative_position = F.one_hot(final_offset.long(), num_classes=2 * max_relative_residue + 2).to(target_dtype)

        same_entity_mask = input.entity_index.unsqueeze(-1) == input.entity_index.unsqueeze(-2)
        same_entity = same_entity_mask.to(target_dtype)

        # The relative-chain feature uses the per-entity copy index, not the global
        # chain index. These coincide only when same-entity copies are contiguously
        # ordered; for an A-B-A assembly they diverge.
        symmetry_index = input.symmetry_index
        max_relative_chain = self.max_relative_chain
        symmetry_offset = symmetry_index.unsqueeze(-1) - symmetry_index.unsqueeze(-2)
        clipped_chain = torch.clamp(symmetry_offset + max_relative_chain, min=0, max=2 * max_relative_chain)
        final_chain = torch.where(
            same_entity_mask,
            clipped_chain,
            torch.full_like(clipped_chain, 2 * max_relative_chain + 1),
        )
        relative_chain = F.one_hot(final_chain.long(), num_classes=2 * max_relative_chain + 2).to(target_dtype)
        return torch.cat([relative_position, same_entity.unsqueeze(-1), relative_chain], dim=-1)


class AlphaFold2RecyclingEmbeddings(nn.Module):
    r"""Add previous-cycle features to MSA and pair activations."""

    def __init__(
        self,
        *,
        msa_size: int,
        pair_size: int,
        recycle_positions: bool,
        recycle_features: bool,
        previous_positions_min_distance: float,
        previous_positions_max_distance: float,
        num_previous_position_distogram_bins: int,
    ) -> None:
        super().__init__()
        self.recycle_positions = recycle_positions
        self.recycle_features = recycle_features
        self.previous_positions_min_distance = previous_positions_min_distance
        self.previous_positions_max_distance = previous_positions_max_distance
        self.num_previous_position_distogram_bins = num_previous_position_distogram_bins
        self.previous_msa_first_row_norm = LayerNorm(msa_size)
        self.previous_pair_norm = LayerNorm(pair_size)
        self.previous_positions_projection = nn.Linear(num_previous_position_distogram_bins, pair_size)

    def forward(
        self,
        msa: Tensor,
        pair: Tensor,
        *,
        input: AlphaFold2RecyclingInput,
        previous_positions: Tensor,
        previous_msa_first_row: Tensor,
        previous_pair: Tensor,
    ) -> tuple[Tensor, Tensor]:
        if self.recycle_features:
            msa = self._add_previous_msa_first_row(msa, previous_msa_first_row)
            pair = pair + self.previous_pair_norm(previous_pair)
        if self.recycle_positions:
            model_slots = _gather_residue_type(_RESIDUE_TYPE_ATOM37_MASK, input.residue_type_ids, dtype=torch.bool)
            previous_positions = project_model_coordinates(
                previous_positions,
                (model_slots & input.residue_mask.to(torch.bool)[..., None]).expand_as(previous_positions[..., 0]),
                dtype=pair.dtype,
                feature="AlphaFold2 recycled coordinates",
            )
            pair = pair + self.previous_positions_projection(
                self._previous_positions_distogram(input, previous_positions, pair.dtype)
            )
        return msa, pair

    def _add_previous_msa_first_row(self, msa: Tensor, previous_msa_first_row: Tensor) -> Tensor:
        r"""Add layer-normalized previous first-row features to the query MSA row."""
        first_row = msa[..., :1, :, :] + self.previous_msa_first_row_norm(previous_msa_first_row).unsqueeze(-3)
        return torch.cat([first_row, msa[..., 1:, :, :]], dim=-3)

    def _previous_positions_distogram(
        self,
        input: AlphaFold2RecyclingInput,
        previous_positions: Tensor,
        dtype: torch.dtype,
    ) -> Tensor:
        r"""Bin previous pseudo-beta distances into recycling distogram features."""
        representative_positions = _pseudo_beta(input.residue_type_ids, previous_positions).to(dtype=dtype)
        return coordinate_distogram(
            representative_positions,
            min_distance=self.previous_positions_min_distance,
            max_distance=self.previous_positions_max_distance,
            num_bins=self.num_previous_position_distogram_bins,
        )


class AlphaFold2TemplateEmbedder(nn.Module):
    r"""Embed monomer templates into the pair representation."""

    def __init__(
        self,
        *,
        query_size: int,
        template_size: int,
        num_blocks: int,
        num_distogram_bins: int,
        min_distance: float,
        max_distance: float,
        vocab_size: int,
        use_template_unit_vector: bool,
        triangle_multiplication_hidden_size: int,
        triangle_attention_head_size: int,
        num_triangle_attention_heads: int,
        expansion: int,
        dropout: float,
        num_attention_heads: int,
        backend: str,
    ) -> None:
        super().__init__()
        self.single_template_embedder = AlphaFold2SingleTemplateEmbedder(
            template_size=template_size,
            num_blocks=num_blocks,
            num_distogram_bins=num_distogram_bins,
            min_distance=min_distance,
            max_distance=max_distance,
            vocab_size=vocab_size,
            use_template_unit_vector=use_template_unit_vector,
            triangle_multiplication_hidden_size=triangle_multiplication_hidden_size,
            triangle_attention_head_size=triangle_attention_head_size,
            num_triangle_attention_heads=num_triangle_attention_heads,
            expansion=expansion,
            dropout=dropout,
            backend=backend,
        )
        self.attention = MultiheadAttention(
            MultiheadAttentionProjection(
                hidden_size=query_size,
                query_size=query_size,
                key_size=template_size,
                value_size=template_size,
                num_attention_heads=num_attention_heads,
                head_size=template_size // num_attention_heads,
                query_bias=False,
                output_bias=True,
            ),
            backend=backend,
        )

    def forward(
        self,
        query_embedding: Tensor,
        input: AlphaFold2Input,
        *,
        pair_mask: Tensor,
        template_pair_mask: Tensor | None = None,
    ) -> Tensor:
        template_batch = _template_batch(input)
        template_pair = self.single_template_embedder(
            template_batch,
            pair_mask=pair_mask,
            template_pair_mask=template_pair_mask,
        )
        template_mask = template_batch.template_mask.to(dtype=query_embedding.dtype)
        has_template = template_mask.sum(dim=-1) > 0
        safe_template_mask = torch.where(
            has_template.unsqueeze(-1),
            template_mask.to(torch.bool),
            torch.ones_like(template_mask, dtype=torch.bool),
        )

        template_keys = template_pair.movedim(1, -2)
        attention_mask, _ = torch.broadcast_tensors(safe_template_mask[:, None, None, :], pair_mask.unsqueeze(-1))
        update = self.attention(
            query_embedding.unsqueeze(-2),
            template_keys,
            template_keys,
            attention_mask=attention_mask.unsqueeze(-2),
        ).squeeze(-2)
        return update * has_template[:, None, None, None].to(dtype=update.dtype)


class AlphaFold2MultimerTemplateEmbedder(nn.Module):
    r"""Embed multimer templates into the pair representation."""

    def __init__(
        self,
        *,
        query_size: int,
        template_size: int,
        num_blocks: int,
        num_distogram_bins: int,
        min_distance: float,
        max_distance: float,
        vocab_size: int,
        triangle_multiplication_hidden_size: int,
        triangle_attention_head_size: int,
        num_triangle_attention_heads: int,
        expansion: int,
        dropout: float,
        backend: str,
    ) -> None:
        super().__init__()
        self.backend = backend
        self.single_template_embedder = AlphaFold2MultimerSingleTemplateEmbedder(
            query_size=query_size,
            template_size=template_size,
            num_blocks=num_blocks,
            num_distogram_bins=num_distogram_bins,
            min_distance=min_distance,
            max_distance=max_distance,
            vocab_size=vocab_size,
            triangle_multiplication_hidden_size=triangle_multiplication_hidden_size,
            triangle_attention_head_size=triangle_attention_head_size,
            num_triangle_attention_heads=num_triangle_attention_heads,
            expansion=expansion,
            dropout=dropout,
            backend=backend,
        )
        self.output_projection = nn.Linear(template_size, query_size)

    def forward(self, query_embedding: Tensor, input: AlphaFold2MultimerInput, *, pair_mask: Tensor) -> Tensor:
        chain_index = input.chain_index
        same_chain_mask = (chain_index.unsqueeze(-1) == chain_index.unsqueeze(-2)).to(dtype=query_embedding.dtype)
        residue_type_ids = _multimer_template_classes(input)
        positions = input.template_all_atom_positions
        atom_mask = input.template_all_atom_mask
        pseudo_beta = _pseudo_beta(residue_type_ids, positions, glycine_index=TOKEN_INDEX["G"])
        pseudo_beta_mask = _pseudo_beta(
            residue_type_ids, atom_mask.unsqueeze(-1), glycine_index=TOKEN_INDEX["G"]
        ).squeeze(-1)
        unit_vectors, backbone_masks = _backbone_unit_vectors(positions, atom_mask, backend=self.backend)

        if isinstance(residue_type_ids, NestedTensor):
            # Reduce each sample's own template axis, including the no-template placeholder.
            templates = self.single_template_embedder(
                query_embedding.unsqueeze(1),
                residue_type_ids=residue_type_ids,
                pseudo_beta=pseudo_beta,
                pseudo_beta_mask=pseudo_beta_mask,
                unit_vector=unit_vectors,
                backbone_mask=backbone_masks,
                same_chain_mask=same_chain_mask.unsqueeze(1),
                pair_mask=pair_mask.unsqueeze(1),
            )
            return self.output_projection(F.relu(templates.mean(dim=1)))

        num_templates = residue_type_ids.shape[1]
        accumulated = query_embedding.new_zeros(*query_embedding.shape[:-1], self.output_projection.in_features)
        for index in range(num_templates):
            template_pair = self.single_template_embedder(
                query_embedding,
                residue_type_ids=residue_type_ids[:, index],
                pseudo_beta=pseudo_beta[:, index],
                pseudo_beta_mask=pseudo_beta_mask[:, index],
                unit_vector=unit_vectors[:, index],
                backbone_mask=backbone_masks[:, index],
                same_chain_mask=same_chain_mask,
                pair_mask=pair_mask,
            )
            accumulated = accumulated + template_pair
        accumulated = accumulated / max(num_templates, 1)
        return self.output_projection(F.relu(accumulated))


class AlphaFold2SingleTemplateEmbedder(nn.Module):
    r"""Embed and refine monomer template pair features."""

    def __init__(
        self,
        *,
        template_size: int,
        num_blocks: int,
        num_distogram_bins: int,
        min_distance: float,
        max_distance: float,
        vocab_size: int,
        use_template_unit_vector: bool,
        triangle_multiplication_hidden_size: int,
        triangle_attention_head_size: int,
        num_triangle_attention_heads: int,
        expansion: int,
        dropout: float,
        backend: str,
    ) -> None:
        super().__init__()
        self.backend = backend
        self.num_distogram_bins = num_distogram_bins
        self.min_distance = min_distance
        self.max_distance = max_distance
        self.vocab_size = vocab_size
        self.use_template_unit_vector = use_template_unit_vector
        template_feature_size = num_distogram_bins + 1 + 2 * vocab_size + 3 + 1
        self.template_pair_projection = nn.Linear(template_feature_size, template_size)
        self.template_pair_stack = AlphaFold2TemplatePairStack(
            num_blocks=num_blocks,
            pair_size=template_size,
            triangle_multiplication_hidden_size=triangle_multiplication_hidden_size,
            triangle_attention_head_size=triangle_attention_head_size,
            num_triangle_attention_heads=num_triangle_attention_heads,
            expansion=expansion,
            dropout=dropout,
            backend=backend,
        )
        self.output_norm = LayerNorm(template_size, backend=backend)

    def forward(
        self,
        template_batch: AlphaFold2TemplateBatch,
        *,
        pair_mask: Tensor,
        template_pair_mask: Tensor | None = None,
    ) -> Tensor:
        features, feature_pair_mask = self._features(template_batch)
        pair_mask = pair_mask[:, None].expand_as(feature_pair_mask)
        if template_pair_mask is not None:
            template_pair_mask = template_pair_mask[:, None].expand_as(feature_pair_mask)
            features = features * template_pair_mask.unsqueeze(-1)
        pair_mask = pair_mask * feature_pair_mask

        template_pair, _ = torch.broadcast_tensors(self.template_pair_projection(features), pair_mask.unsqueeze(-1))
        return self.output_norm(self.template_pair_stack(template_pair, pair_mask=pair_mask))

    def _features(self, template_batch: AlphaFold2TemplateBatch) -> tuple[Tensor, Tensor]:
        r"""Assemble per-template distogram, residue-pair, and unit-vector pair features."""
        residue_type_ids = _project_template_classes(
            template_batch.template_residue_type_ids,
            template_batch.template_mask.bool()[..., None],
        )
        residue_type_one_hot = F.one_hot(residue_type_ids, num_classes=self.vocab_size).to(dtype=template_batch.dtype)
        positions = template_batch.template_all_atom_positions
        atom_mask = template_batch.template_all_atom_mask.to(dtype=template_batch.dtype)
        pseudo_beta = _pseudo_beta(template_batch.template_residue_type_ids, positions, glycine_index=TOKEN_INDEX["G"])
        pseudo_beta_mask = _pseudo_beta(
            template_batch.template_residue_type_ids, atom_mask.unsqueeze(-1), glycine_index=TOKEN_INDEX["G"]
        ).squeeze(-1)
        template_pair_mask = pseudo_beta_mask.unsqueeze(-1) * pseudo_beta_mask.unsqueeze(-2)
        distogram = coordinate_distogram(
            pseudo_beta,
            min_distance=self.min_distance,
            max_distance=self.max_distance,
            num_bins=self.num_distogram_bins,
        ).to(dtype=template_batch.dtype)
        distogram = distogram * template_pair_mask.unsqueeze(-1)

        residue_j, _ = torch.broadcast_tensors(residue_type_one_hot.unsqueeze(-3), template_pair_mask.unsqueeze(-1))
        residue_i, _ = torch.broadcast_tensors(residue_type_one_hot.unsqueeze(-2), template_pair_mask.unsqueeze(-1))
        unit_vector, backbone_mask = _backbone_unit_vectors(positions, atom_mask, backend=self.backend)
        backbone_pair_mask = backbone_mask.unsqueeze(-1) * backbone_mask.unsqueeze(-2)
        if not self.use_template_unit_vector:
            unit_vector = torch.zeros_like(unit_vector)
        features = torch.cat(
            [
                distogram,
                template_pair_mask.unsqueeze(-1),
                residue_j,
                residue_i,
                unit_vector,
                backbone_pair_mask.unsqueeze(-1),
            ],
            dim=-1,
        )
        features = features * backbone_pair_mask.unsqueeze(-1)
        return features, backbone_pair_mask


class AlphaFold2MultimerSingleTemplateEmbedder(nn.Module):
    r"""Embed and refine multimer template pair features."""

    def __init__(
        self,
        *,
        query_size: int,
        template_size: int,
        num_blocks: int,
        num_distogram_bins: int,
        min_distance: float,
        max_distance: float,
        vocab_size: int,
        triangle_multiplication_hidden_size: int,
        triangle_attention_head_size: int,
        num_triangle_attention_heads: int,
        expansion: int,
        dropout: float,
        backend: str,
    ) -> None:
        super().__init__()
        self.num_distogram_bins = num_distogram_bins
        self.min_distance = min_distance
        self.max_distance = max_distance
        self.vocab_size = vocab_size
        self.distogram_projection = nn.Linear(num_distogram_bins, template_size)
        self.pseudo_beta_mask_projection = nn.Linear(1, template_size)
        self.column_residue_type_projection = nn.Linear(vocab_size, template_size)
        self.row_residue_type_projection = nn.Linear(vocab_size, template_size)
        self.unit_vector_x_projection = nn.Linear(1, template_size)
        self.unit_vector_y_projection = nn.Linear(1, template_size)
        self.unit_vector_z_projection = nn.Linear(1, template_size)
        self.backbone_pair_mask_projection = nn.Linear(1, template_size)
        self.query_embedding_norm = LayerNorm(query_size, backend=backend)
        self.query_pair_projection = nn.Linear(query_size, template_size)
        self.template_pair_stack = AlphaFold2TemplatePairStack(
            block=_multimer_template_pair_block,
            num_blocks=num_blocks,
            pair_size=template_size,
            triangle_multiplication_hidden_size=triangle_multiplication_hidden_size,
            triangle_attention_head_size=triangle_attention_head_size,
            num_triangle_attention_heads=num_triangle_attention_heads,
            expansion=expansion,
            dropout=dropout,
            backend=backend,
        )
        self.output_norm = LayerNorm(template_size, backend=backend)

    def forward(
        self,
        query_embedding: Tensor,
        *,
        residue_type_ids: Tensor,
        pseudo_beta: Tensor,
        pseudo_beta_mask: Tensor,
        unit_vector: Tensor,
        backbone_mask: Tensor,
        same_chain_mask: Tensor,
        pair_mask: Tensor,
    ) -> Tensor:
        dtype = query_embedding.dtype
        pseudo_beta = project_model_coordinates(
            pseudo_beta, pseudo_beta_mask.to(torch.bool), dtype=dtype, feature="AlphaFold2 multimer pseudo-beta"
        )
        vector_mask = backbone_mask.to(torch.bool).unsqueeze(-1) & backbone_mask.to(torch.bool).unsqueeze(-2)
        vector_mask = vector_mask & same_chain_mask.to(torch.bool)
        unit_vector = project_model_features(
            unit_vector, vector_mask[..., None], dtype=dtype, feature="AlphaFold2 multimer frame vectors"
        )
        pseudo_beta_pair_mask = pseudo_beta_mask.unsqueeze(-1) * pseudo_beta_mask.unsqueeze(-2)
        pseudo_beta_pair_mask = pseudo_beta_pair_mask * same_chain_mask
        distogram = coordinate_distogram(
            pseudo_beta,
            min_distance=self.min_distance,
            max_distance=self.max_distance,
            num_bins=self.num_distogram_bins,
        ).to(dtype=dtype)
        distogram = distogram * pseudo_beta_pair_mask.unsqueeze(-1)
        template_pair = self.distogram_projection(distogram)
        template_pair = template_pair + self.pseudo_beta_mask_projection(pseudo_beta_pair_mask.unsqueeze(-1).to(dtype))

        residue_type_one_hot = F.one_hot(
            residue_type_ids.long().clamp(min=0, max=self.vocab_size - 1), self.vocab_size
        ).to(dtype)
        template_pair = template_pair + self.column_residue_type_projection(residue_type_one_hot[..., None, :, :])
        template_pair = template_pair + self.row_residue_type_projection(residue_type_one_hot[..., None, :])

        backbone_pair_mask = backbone_mask.unsqueeze(-1) * backbone_mask.unsqueeze(-2)
        backbone_pair_mask = backbone_pair_mask * same_chain_mask
        x, y, z = (unit_vector * backbone_pair_mask.unsqueeze(-1)).to(dtype).unbind(dim=-1)
        template_pair = template_pair + self.unit_vector_x_projection(x.unsqueeze(-1))
        template_pair = template_pair + self.unit_vector_y_projection(y.unsqueeze(-1))
        template_pair = template_pair + self.unit_vector_z_projection(z.unsqueeze(-1))
        template_pair = template_pair + self.backbone_pair_mask_projection(backbone_pair_mask.unsqueeze(-1).to(dtype))

        query = self.query_embedding_norm(query_embedding)
        template_pair = template_pair + self.query_pair_projection(query)

        template_pair = self.template_pair_stack(template_pair, pair_mask=pair_mask)
        return self.output_norm(template_pair)


class AlphaFold2TemplatePairBlock(nn.Module):
    r"""
    Update a template pair representation with triangle operations.

    AlphaFold 2 monomer applies triangle attention before triangle multiplication.
    """

    def __init__(
        self,
        *,
        pair_size: int,
        triangle_multiplication_hidden_size: int,
        triangle_attention_head_size: int,
        num_triangle_attention_heads: int,
        expansion: int,
        dropout: float,
        backend: str,
    ) -> None:
        super().__init__()
        self.triangle_attention_starting_node = TriangleAttention(
            pair_size=pair_size,
            head_size=triangle_attention_head_size,
            num_attention_heads=num_triangle_attention_heads,
            output_bias=True,
            gate_bias=True,
            gate_bias_init=1.0,
            backend=backend,
        )
        self.rowwise_dropout = StructuredDropout(dropout, broadcast_dims=-3)
        self.triangle_attention_ending_node = TriangleAttention(
            pair_size=pair_size,
            head_size=triangle_attention_head_size,
            num_attention_heads=num_triangle_attention_heads,
            output_bias=True,
            gate_bias=True,
            gate_bias_init=1.0,
            backend=backend,
        )
        self.triangle_multiplication_outgoing = TriangleMultiplication(
            pair_size=pair_size,
            hidden_size=triangle_multiplication_hidden_size,
            direction="outgoing",
            projection_bias=True,
            backend=backend,
        )
        self.triangle_multiplication_incoming = TriangleMultiplication(
            pair_size=pair_size,
            hidden_size=triangle_multiplication_hidden_size,
            direction="incoming",
            projection_bias=True,
            backend=backend,
        )
        self.transition = FeedForwardTransition(pair_size, expansion=expansion, backend=backend)

    def forward(self, pair: Tensor, *, pair_mask: Tensor) -> Tensor:
        pair = pair + self.rowwise_dropout(self.triangle_attention_starting_node(pair, pair_mask))
        pair = pair + self._ending_node(pair, pair_mask)
        pair = pair + self.rowwise_dropout(self.triangle_multiplication_outgoing(pair, pair_mask))
        pair = pair + self.rowwise_dropout(self.triangle_multiplication_incoming(pair, pair_mask))
        return pair + self.transition(pair, pair_mask)

    def _ending_node(self, pair: Tensor, pair_mask: Tensor) -> Tensor:
        r"""Run ending-node triangle attention on transposed residue pair axes."""
        # TriangleAttention preserves the input residue-axis orientation. Ending-node attention
        # therefore transposes the pair and mask residue axes around the call, then restores them.
        end_pair_mask = pair_mask.transpose(-2, -1)
        ending_update = self.triangle_attention_ending_node(pair.transpose(-3, -2), end_pair_mask)
        return self.rowwise_dropout(ending_update).transpose(-3, -2)


class AlphaFold2TemplatePairStack(nn.Module):
    r"""Refine template pair representations with a stack of template pair blocks."""

    _gradient_checkpointing_func: Callable[..., object]

    def __init__(
        self,
        *,
        num_blocks: int,
        pair_size: int,
        triangle_multiplication_hidden_size: int,
        triangle_attention_head_size: int,
        num_triangle_attention_heads: int,
        expansion: int,
        dropout: float,
        block: Callable[..., nn.Module] = AlphaFold2TemplatePairBlock,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.num_blocks = num_blocks
        self.gradient_checkpointing = False
        self.blocks = nn.ModuleList(
            [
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
            ]
        )

    def forward(self, pair: Tensor, *, pair_mask: Tensor) -> Tensor:
        for block in self.blocks:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                block_call = partial(block.__call__, pair_mask=pair_mask)
                pair = cast(Tensor, self._gradient_checkpointing_func(block_call, pair))
            else:
                pair = block(pair, pair_mask=pair_mask)
        return pair


class AlphaFold2TemplateMsaEmbedder(nn.Module):
    r"""Embed monomer template torsion features as MSA rows."""

    def __init__(self, *, vocab_size: int, msa_size: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        template_feature_size = vocab_size + 14 + 14 + 7
        self.feed_forward = FeedForward(template_feature_size, msa_size, msa_size, activation="relu")

    def forward(self, input: AlphaFold2Input) -> tuple[Tensor, Tensor]:
        template_batch = _template_batch(input)
        features, torsion_mask = self._features(template_batch)
        activations = self.feed_forward(features)
        msa_mask = torsion_mask[..., 2] * template_batch.template_mask.unsqueeze(-1).to(dtype=torsion_mask.dtype)
        return activations, msa_mask

    def _features(self, template_batch: AlphaFold2TemplateBatch) -> tuple[Tensor, Tensor]:
        r"""Assemble per-template residue one-hot and torsion-angle MSA features."""
        residue_type_ids = _project_template_classes(
            template_batch.template_residue_type_ids,
            template_batch.template_mask.bool()[..., None],
        )
        residue_type_one_hot = F.one_hot(residue_type_ids, num_classes=self.vocab_size).to(dtype=template_batch.dtype)
        torsion_mask = template_batch.template_torsion_angles_mask
        # Missing atoms can give origin-dependent angles even in a row with valid psi.
        observed = torsion_mask.bool().unsqueeze(-1)
        torsion = torch.where(observed, template_batch.template_torsion_angles_sin_cos, 0.0)
        alternative_torsion = torch.where(observed, template_batch.template_alternative_torsion_angles_sin_cos, 0.0)
        features = torch.cat(
            [
                residue_type_one_hot,
                torsion.flatten(-2).to(dtype=residue_type_one_hot.dtype),
                alternative_torsion.flatten(-2).to(dtype=residue_type_one_hot.dtype),
                torsion_mask.to(dtype=residue_type_one_hot.dtype),
            ],
            dim=-1,
        )
        return features, torsion_mask.to(dtype=residue_type_one_hot.dtype)


class AlphaFold2MultimerTemplateMsaEmbedder(nn.Module):
    r"""Embed multimer template chi features as MSA rows."""

    def __init__(self, *, vocab_size: int = len(TOKENS), msa_size: int) -> None:
        super().__init__()
        self.backend = "auto"
        self.vocab_size = vocab_size
        template_feature_size = vocab_size + 4 + 4 + 4
        self.feed_forward = FeedForward(template_feature_size, msa_size, msa_size, activation="relu")

    def forward(self, input: AlphaFold2MultimerInput) -> tuple[Tensor, Tensor]:
        residue_type_ids = _multimer_template_classes(input)
        residue_type_one_hot = F.one_hot(residue_type_ids, self.vocab_size).to(
            dtype=input.template_all_atom_positions.dtype
        )
        chi, chi_mask = _template_chi_angles(
            input.template_all_atom_positions, input.template_all_atom_mask, residue_type_ids, backend=self.backend
        )
        features = torch.cat(
            [residue_type_one_hot, torch.sin(chi) * chi_mask, torch.cos(chi) * chi_mask, chi_mask],
            dim=-1,
        ).to(dtype=self.feed_forward.input_projection.weight.dtype)
        activations = self.feed_forward(features)
        msa_mask = chi_mask[..., 0] * input.template_mask.unsqueeze(-1).to(dtype=chi_mask.dtype)
        return activations, msa_mask


class AlphaFold2StructureModule(nn.Module):
    r"""Refine monomer residue representations and predict all-atom coordinates."""

    def __init__(
        self,
        *,
        single_size: int,
        pair_size: int,
        num_blocks: int,
        num_transition_projections: int,
        hidden_size: int,
        num_attention_heads: int,
        scalar_query_key_size: int,
        scalar_value_size: int,
        num_query_key_points: int,
        num_value_points: int,
        sidechain_hidden_size: int,
        num_sidechain_blocks: int,
        position_scale: float,
        dropout: float,
    ) -> None:
        super().__init__()
        self.num_blocks = num_blocks
        self.position_scale = position_scale
        self.single_norm = LayerNorm(single_size)
        self.input_projection = nn.Linear(single_size, hidden_size)
        self.pair_norm = LayerNorm(pair_size)
        self.block = AlphaFold2StructureModuleBlock(
            hidden_size=hidden_size,
            pair_size=pair_size,
            num_transition_projections=num_transition_projections,
            num_attention_heads=num_attention_heads,
            scalar_query_key_size=scalar_query_key_size,
            scalar_value_size=scalar_value_size,
            num_query_key_points=num_query_key_points,
            num_value_points=num_value_points,
            sidechain_hidden_size=sidechain_hidden_size,
            num_sidechain_blocks=num_sidechain_blocks,
            position_scale=position_scale,
            dropout=dropout,
        )

    def forward(self, single: Tensor, pair: Tensor, input: AlphaFold2Input) -> AlphaFold2StructureModuleOutput:
        residue_mask = input.residue_mask.to(dtype=single.dtype).expand_as(single[..., 0])
        residue_type_ids = input.residue_type_ids.clamp(min=0, max=20).expand_as(residue_mask)
        initial_single = self.single_norm(single)
        structure_single = self.input_projection(initial_single)
        pair = self.pair_norm(pair)
        affine = AlphaFold2QuatAffine.identity_like(residue_mask)

        affines = []
        atom14_trajectory = []
        sidechain_frame_trajectory = []
        sidechain_angle_trajectory = []
        sidechain_unnormalized_angle_trajectory = []
        for _ in range(self.num_blocks):
            structure_single, affine, angles, unnormalized_angles, sidechain_frames, atom14_positions, raw_affine = (
                self.block(
                    single=structure_single,
                    pair=pair,
                    residue_mask=residue_mask,
                    affine=affine,
                    initial_single=initial_single,
                    residue_type_ids=residue_type_ids,
                )
            )
            affines.append(raw_affine.to_tensor())
            atom14_trajectory.append(atom14_positions)
            sidechain_frame_trajectory.append(sidechain_frames.to_tensor4x4())
            sidechain_angle_trajectory.append(angles)
            sidechain_unnormalized_angle_trajectory.append(unnormalized_angles)

        trajectory = torch.stack(affines, dim=0)
        atom14_trajectory_tensor = torch.stack(atom14_trajectory, dim=0)
        sidechain_frame_trajectory_tensor = torch.stack(sidechain_frame_trajectory, dim=0)
        sidechain_angle_trajectory_tensor = torch.stack(sidechain_angle_trajectory, dim=0)
        sidechain_unnormalized_angle_trajectory_tensor = torch.stack(
            sidechain_unnormalized_angle_trajectory,
            dim=0,
        )
        trajectory_scale = trajectory.new_tensor(
            [1.0, 1.0, 1.0, 1.0, self.position_scale, self.position_scale, self.position_scale],
        )
        trajectory = trajectory * trajectory_scale
        atom14_mask = _residue_type_atom14_mask(residue_type_ids, dtype=single.dtype) * residue_mask.unsqueeze(-1)
        atom37_positions, atom37_mask = _atom14_to_atom37(atom14_positions, residue_type_ids, residue_mask)
        return AlphaFold2StructureModuleOutput(
            final_atom_positions=atom37_positions,
            final_atom_mask=atom37_mask,
            structure_module=structure_single,
            final_atom14_positions=atom14_positions,
            final_atom14_mask=atom14_mask,
            final_affines=trajectory[-1],
            trajectory=trajectory,
            atom14_positions=atom14_trajectory_tensor,
            sidechain_frames=sidechain_frame_trajectory_tensor,
            sidechain_angles=sidechain_angle_trajectory_tensor,
            sidechain_unnormalized_angles=sidechain_unnormalized_angle_trajectory_tensor,
        )


class AlphaFold2MultimerStructureModule(nn.Module):
    r"""Refine multimer residue representations and predict all-atom coordinates."""

    def __init__(
        self,
        *,
        single_size: int,
        pair_size: int,
        num_blocks: int,
        num_transition_projections: int,
        hidden_size: int,
        num_attention_heads: int,
        scalar_query_key_size: int,
        scalar_value_size: int,
        num_query_key_points: int,
        num_value_points: int,
        sidechain_hidden_size: int,
        num_sidechain_blocks: int,
        position_scale: float,
        dropout: float,
    ) -> None:
        super().__init__()
        self.num_blocks = num_blocks
        self.position_scale = position_scale
        self.single_norm = LayerNorm(single_size)
        self.input_projection = nn.Linear(single_size, hidden_size)
        self.pair_norm = LayerNorm(pair_size)
        self.block = AlphaFold2MultimerStructureModuleBlock(
            hidden_size=hidden_size,
            pair_size=pair_size,
            num_transition_projections=num_transition_projections,
            num_attention_heads=num_attention_heads,
            scalar_query_key_size=scalar_query_key_size,
            scalar_value_size=scalar_value_size,
            num_query_key_points=num_query_key_points,
            num_value_points=num_value_points,
            sidechain_hidden_size=sidechain_hidden_size,
            num_sidechain_blocks=num_sidechain_blocks,
            position_scale=position_scale,
            dropout=dropout,
        )

    def forward(self, single: Tensor, pair: Tensor, input: AlphaFold2MultimerInput) -> AlphaFold2StructureModuleOutput:
        residue_mask = input.residue_mask.to(dtype=single.dtype).expand_as(single[..., 0])
        residue_type_ids = input.residue_type_ids.clamp(min=0, max=20).expand_as(residue_mask)
        initial_single = self.single_norm(single)
        structure_single = self.input_projection(initial_single)
        pair = self.pair_norm(pair)
        rigid = AlphaFold2Rigid.identity_like(residue_mask)

        frames = []
        atom14_trajectory = []
        sidechain_frame_trajectory = []
        sidechain_angle_trajectory = []
        sidechain_unnormalized_angle_trajectory = []
        for _ in range(self.num_blocks):
            structure_single, rigid, angles, unnormalized_angles, sidechain_frames, atom14_positions = self.block(
                single=structure_single,
                pair=pair,
                residue_mask=residue_mask,
                rigid=rigid,
                initial_single=initial_single,
                residue_type_ids=residue_type_ids,
            )
            scaled = rigid.scale_translation(self.position_scale)
            frames.append(torch.cat([scaled.rotation.flatten(-2), scaled.translation], dim=-1))
            atom14_trajectory.append(atom14_positions)
            sidechain_frame_trajectory.append(sidechain_frames.to_tensor4x4())
            sidechain_angle_trajectory.append(angles)
            sidechain_unnormalized_angle_trajectory.append(unnormalized_angles)
            rigid = rigid.detach_rotation()

        trajectory = torch.stack(frames, dim=0)
        atom14_trajectory_tensor = torch.stack(atom14_trajectory, dim=0)
        sidechain_frame_trajectory_tensor = torch.stack(sidechain_frame_trajectory, dim=0)
        sidechain_angle_trajectory_tensor = torch.stack(sidechain_angle_trajectory, dim=0)
        sidechain_unnormalized_angle_trajectory_tensor = torch.stack(
            sidechain_unnormalized_angle_trajectory,
            dim=0,
        )
        atom14_mask = _residue_type_atom14_mask(residue_type_ids, dtype=single.dtype) * residue_mask.unsqueeze(-1)
        atom37_positions, atom37_mask = _atom14_to_atom37(atom14_positions, residue_type_ids, residue_mask)
        return AlphaFold2StructureModuleOutput(
            final_atom_positions=atom37_positions,
            final_atom_mask=atom37_mask,
            structure_module=structure_single,
            final_atom14_positions=atom14_positions,
            final_atom14_mask=atom14_mask,
            final_affines=trajectory[-1],
            trajectory=trajectory,
            atom14_positions=atom14_trajectory_tensor,
            sidechain_frames=sidechain_frame_trajectory_tensor,
            sidechain_angles=sidechain_angle_trajectory_tensor,
            sidechain_unnormalized_angles=sidechain_unnormalized_angle_trajectory_tensor,
        )


class AlphaFold2StructureModuleBlock(nn.Module):
    r"""Update monomer single representations, backbone frames, and side chains."""

    def __init__(
        self,
        *,
        hidden_size: int,
        pair_size: int,
        num_transition_projections: int,
        num_attention_heads: int,
        scalar_query_key_size: int,
        scalar_value_size: int,
        num_query_key_points: int,
        num_value_points: int,
        sidechain_hidden_size: int,
        num_sidechain_blocks: int,
        position_scale: float,
        dropout: float,
    ) -> None:
        super().__init__()
        self.position_scale = position_scale
        self.invariant_point_attention = AlphaFold2InvariantPointAttention(
            hidden_size=hidden_size,
            pair_size=pair_size,
            num_attention_heads=num_attention_heads,
            scalar_query_key_size=scalar_query_key_size,
            scalar_value_size=scalar_value_size,
            num_query_key_points=num_query_key_points,
            num_value_points=num_value_points,
        )
        self.dropout = nn.Dropout(dropout)
        self.attention_norm = LayerNorm(hidden_size)
        if num_transition_projections <= 0:
            self.transition: nn.Module = nn.Identity()
        elif num_transition_projections == 1:
            self.transition = nn.Linear(hidden_size, hidden_size)
        else:
            self.transition = FeedForward(
                hidden_size,
                hidden_size,
                num_hidden_layers=num_transition_projections - 1,
                activation="relu",
            )
        self.transition_norm = LayerNorm(hidden_size)
        self.backbone_update = nn.Linear(hidden_size, 6)
        self.sidechain = AlphaFold2Sidechain(
            hidden_size=hidden_size,
            sidechain_hidden_size=sidechain_hidden_size,
            num_blocks=num_sidechain_blocks,
        )

    def forward(
        self,
        *,
        single: Tensor,
        pair: Tensor,
        residue_mask: Tensor,
        affine: AlphaFold2QuatAffine,
        initial_single: Tensor,
        residue_type_ids: Tensor,
    ) -> tuple[Tensor, AlphaFold2QuatAffine, Tensor, Tensor, AlphaFold2Rigid, Tensor, AlphaFold2QuatAffine]:
        attention_update = self.invariant_point_attention(
            single=single, pair=pair, residue_mask=residue_mask, affine=affine
        )
        single = self.attention_norm(single + self.dropout(attention_update))
        single = self.transition_norm(single + self.dropout(self.transition(single)))
        affine = affine.precompose(self.backbone_update(single))
        angles, unnormalized_angles, sidechain_frames, atom14_positions = self.sidechain(
            affine.scale_translation(self.position_scale),
            (single, initial_single),
            residue_type_ids,
        )
        return (
            single,
            affine.detach_rotation(),
            angles,
            unnormalized_angles,
            sidechain_frames,
            atom14_positions,
            affine,
        )


class AlphaFold2MultimerStructureModuleBlock(nn.Module):
    r"""Update multimer single representations, backbone frames, and side chains."""

    def __init__(
        self,
        *,
        hidden_size: int,
        pair_size: int,
        num_transition_projections: int,
        num_attention_heads: int,
        scalar_query_key_size: int,
        scalar_value_size: int,
        num_query_key_points: int,
        num_value_points: int,
        sidechain_hidden_size: int,
        num_sidechain_blocks: int,
        position_scale: float,
        dropout: float,
    ) -> None:
        super().__init__()
        self.position_scale = position_scale
        self.invariant_point_attention = AlphaFold2MultimerInvariantPointAttention(
            hidden_size=hidden_size,
            pair_size=pair_size,
            num_attention_heads=num_attention_heads,
            scalar_query_key_size=scalar_query_key_size,
            scalar_value_size=scalar_value_size,
            num_query_key_points=num_query_key_points,
            num_value_points=num_value_points,
        )
        self.dropout = nn.Dropout(dropout)
        self.attention_norm = LayerNorm(hidden_size)
        if num_transition_projections <= 0:
            self.transition: nn.Module = nn.Identity()
        elif num_transition_projections == 1:
            self.transition = nn.Linear(hidden_size, hidden_size)
        else:
            self.transition = FeedForward(
                hidden_size,
                hidden_size,
                num_hidden_layers=num_transition_projections - 1,
                activation="relu",
            )
        self.transition_norm = LayerNorm(hidden_size)
        self.backbone_update = AlphaFold2MultimerBackboneUpdate(hidden_size)
        self.sidechain = AlphaFold2Sidechain(
            hidden_size=hidden_size,
            sidechain_hidden_size=sidechain_hidden_size,
            num_blocks=num_sidechain_blocks,
        )

    def forward(
        self,
        *,
        single: Tensor,
        pair: Tensor,
        residue_mask: Tensor,
        rigid: AlphaFold2Rigid,
        initial_single: Tensor,
        residue_type_ids: Tensor,
    ) -> tuple[Tensor, AlphaFold2Rigid, Tensor, Tensor, AlphaFold2Rigid, Tensor]:
        attention_update = self.invariant_point_attention(
            single=single, pair=pair, residue_mask=residue_mask, rigid=rigid
        )
        single = self.attention_norm(single + self.dropout(attention_update))
        single = self.transition_norm(single + self.dropout(self.transition(single)))
        rigid = rigid.compose(self.backbone_update(single))
        angles, unnormalized_angles, sidechain_frames, atom14_positions = self.sidechain(
            rigid.scale_translation(self.position_scale),
            (single, initial_single),
            residue_type_ids,
        )
        return single, rigid, angles, unnormalized_angles, sidechain_frames, atom14_positions


class AlphaFold2InvariantPointAttention(nn.Module):
    r"""Apply invariant point attention to monomer residue representations."""

    def __init__(
        self,
        *,
        hidden_size: int,
        pair_size: int,
        num_attention_heads: int,
        scalar_query_key_size: int,
        scalar_value_size: int,
        num_query_key_points: int,
        num_value_points: int,
        distance_epsilon: float = 1e-8,
    ) -> None:
        super().__init__()
        self.backend = "auto"
        self.num_attention_heads = num_attention_heads
        self.scalar_query_key_size = scalar_query_key_size
        self.scalar_value_size = scalar_value_size
        self.num_query_key_points = num_query_key_points
        self.num_value_points = num_value_points
        self.distance_epsilon = distance_epsilon
        self.query_scalar_projection = nn.Linear(hidden_size, num_attention_heads * scalar_query_key_size)
        self.key_value_scalar_projection = nn.Linear(
            hidden_size, num_attention_heads * (scalar_value_size + scalar_query_key_size)
        )
        self.query_point_projection = nn.Linear(hidden_size, num_attention_heads * 3 * num_query_key_points)
        self.key_value_point_projection = nn.Linear(
            hidden_size, num_attention_heads * 3 * (num_query_key_points + num_value_points)
        )
        self.trainable_point_weights = nn.Parameter(torch.empty(num_attention_heads))
        self.pair_bias_projection = nn.Linear(pair_size, num_attention_heads)
        output_size = (
            num_attention_heads * scalar_value_size
            + 4 * num_attention_heads * num_value_points
            + num_attention_heads * pair_size
        )
        self.output_projection = nn.Linear(output_size, hidden_size)

    def forward(self, *, single: Tensor, pair: Tensor, residue_mask: Tensor, affine: AlphaFold2QuatAffine) -> Tensor:
        num_attention_heads = self.num_attention_heads
        query_scalar = self.query_scalar_projection(single).unflatten(
            -1, (num_attention_heads, self.scalar_query_key_size)
        )
        key_value_scalar = self.key_value_scalar_projection(single).unflatten(
            -1,
            (num_attention_heads, self.scalar_value_size + self.scalar_query_key_size),
        )
        key_scalar, value_scalar = key_value_scalar.split((self.scalar_query_key_size, self.scalar_value_size), dim=-1)

        local_query_points = (
            self.query_point_projection(single)
            .unflatten(-1, (3, num_attention_heads, self.num_query_key_points))
            .movedim(-3, -1)
        )
        query_points = affine.apply_to_point(local_query_points, extra_dims=2)
        local_key_value_points = (
            self.key_value_point_projection(single)
            .unflatten(-1, (3, num_attention_heads, self.num_query_key_points + self.num_value_points))
            .movedim(-3, -1)
        )
        key_value_points = affine.apply_to_point(local_key_value_points, extra_dims=2)
        key_points, value_points = key_value_points.split((self.num_query_key_points, self.num_value_points), dim=-2)

        scalar_weights = math.sqrt(1.0 / (3.0 * max(self.scalar_query_key_size, 1)))
        query_scalar = scalar_weights * query_scalar
        scalar_attention = torch.einsum("...qhd,...khd->...hqk", query_scalar, key_scalar)

        point_weight_scale = math.sqrt(1.0 / (3.0 * max(self.num_query_key_points, 1) * 9.0 / 2.0))
        point_weights = point_weight_scale * F.softplus(self.trainable_point_weights)
        query_points = query_points.transpose(-4, -3)
        key_points = key_points.transpose(-4, -3)
        squared_point_distances = (query_points.unsqueeze(-3) - key_points.unsqueeze(-4)).square().sum(dim=-1)
        point_attention = -0.5 * (
            squared_point_distances * _expand_head_weights(point_weights, squared_point_distances)
        ).sum(dim=-1)

        pair_bias_scale = math.sqrt(1.0 / 3.0)
        pair_bias = pair_bias_scale * self.pair_bias_projection(pair).movedim(-1, -3)
        attention_logits = scalar_attention + point_attention + pair_bias
        pair_mask = residue_mask.to(dtype=torch.bool).unsqueeze(-1) & residue_mask.to(dtype=torch.bool).unsqueeze(-2)
        attention_logits = attention_logits.masked_fill(
            ~pair_mask.unsqueeze(-3), torch.finfo(attention_logits.dtype).min
        )
        attention = torch.softmax(attention_logits, dim=-1)

        values = value_scalar.transpose(-3, -2)
        scalar_output = torch.einsum("...hqk,...hkd->...hqd", attention, values).transpose(-3, -2).flatten(-2)
        value_points = value_points.transpose(-4, -3)
        point_output = torch.einsum("...hqk,...hkpc->...hqpc", attention, value_points).transpose(-4, -3)
        point_output = affine.invert_point(point_output, extra_dims=2)
        point_norm = smoothed_vector_norm(point_output, eps=self.distance_epsilon, backend=self.backend)
        pair_output = torch.einsum("...hqk,...qkc->...qhc", attention, pair).flatten(-2)
        output_features = torch.cat(
            [
                scalar_output,
                point_output[..., 0].flatten(-2),
                point_output[..., 1].flatten(-2),
                point_output[..., 2].flatten(-2),
                point_norm.flatten(-2),
                pair_output,
            ],
            dim=-1,
        )
        return self.output_projection(output_features)


class AlphaFold2MultimerInvariantPointAttention(nn.Module):
    r"""Apply invariant point attention to multimer residue representations."""

    def __init__(
        self,
        *,
        hidden_size: int,
        pair_size: int,
        num_attention_heads: int,
        scalar_query_key_size: int,
        scalar_value_size: int,
        num_query_key_points: int,
        num_value_points: int,
        inf: float = 1e5,
    ) -> None:
        super().__init__()
        self.backend = "auto"
        self.num_attention_heads = num_attention_heads
        self.scalar_query_key_size = scalar_query_key_size
        self.scalar_value_size = scalar_value_size
        self.num_query_key_points = num_query_key_points
        self.num_value_points = num_value_points
        self.inf = inf
        self.trainable_point_weights = nn.Parameter(torch.zeros(num_attention_heads))
        self.query_point_projection = AlphaFold2MultimerPointProjection(
            hidden_size, num_query_key_points, num_attention_heads
        )
        self.key_point_projection = AlphaFold2MultimerPointProjection(
            hidden_size, num_query_key_points, num_attention_heads
        )
        self.query_scalar_projection = nn.Linear(hidden_size, num_attention_heads * scalar_query_key_size, bias=False)
        self.key_scalar_projection = nn.Linear(hidden_size, num_attention_heads * scalar_query_key_size, bias=False)
        self.pair_bias_projection = nn.Linear(pair_size, num_attention_heads)
        self.value_scalar_projection = nn.Linear(hidden_size, num_attention_heads * scalar_value_size, bias=False)
        self.value_point_projection = AlphaFold2MultimerPointProjection(
            hidden_size, num_value_points, num_attention_heads
        )
        output_size = num_attention_heads * (pair_size + scalar_value_size + num_value_points * 4)
        self.output_projection = nn.Linear(output_size, hidden_size)

    def forward(self, *, single: Tensor, pair: Tensor, residue_mask: Tensor, rigid: AlphaFold2Rigid) -> Tensor:
        num_attention_heads = self.num_attention_heads

        point_variance = max(self.num_query_key_points, 1) * 9.0 / 2.0
        point_weight_scale = math.sqrt(1.0 / point_variance)
        head_weights = F.softplus(self.trainable_point_weights)
        point_weights = point_weight_scale * head_weights

        query_points = self.query_point_projection(single, rigid)
        key_points = self.key_point_projection(single, rigid)
        # [*, Ni, Nj, H, P]
        squared_point_distances = (query_points.unsqueeze(-4) - key_points.unsqueeze(-5)).square().sum(dim=-1)
        point_attention = -0.5 * (squared_point_distances * point_weights[..., None, :, None]).sum(dim=-1)

        scalar_weights = math.sqrt(1.0 / max(self.scalar_query_key_size, 1))
        query_scalar = self.query_scalar_projection(single).unflatten(
            -1, (num_attention_heads, self.scalar_query_key_size)
        )
        key_scalar = self.key_scalar_projection(single).unflatten(-1, (num_attention_heads, self.scalar_query_key_size))
        query_scalar = query_scalar * scalar_weights
        scalar_attention = torch.einsum("...qhc,...khc->...qkh", query_scalar, key_scalar)

        attention_logits = scalar_attention + point_attention + self.pair_bias_projection(pair)

        square_mask = residue_mask.unsqueeze(-1) * residue_mask.unsqueeze(-2)
        square_mask = self.inf * (square_mask - 1.0)
        attention_logits = attention_logits + square_mask.unsqueeze(-1)
        attention_logits = attention_logits * math.sqrt(1.0 / 3.0)
        # softmax over the key axis (Nj), which is dim -2 in the [*, Ni, Nj, H] layout.
        attention = torch.softmax(attention_logits, dim=-2)

        value_scalar = self.value_scalar_projection(single).unflatten(-1, (num_attention_heads, self.scalar_value_size))
        scalar_output = torch.einsum("...qkh,...khc->...qhc", attention, value_scalar)
        scalar_output = scalar_output.flatten(-2)

        value_points = self.value_point_projection(single, rigid)
        # [*, Ni, H, P_v, 3]
        point_output = (attention[..., None, None] * value_points.unsqueeze(-5)).sum(dim=-4)
        point_output = point_output.flatten(-3, -2)
        point_output = apply_inverse_rigid_transform(
            point_output,
            rigid.rotation,
            rigid.translation,
        )
        point_norm = torch.linalg.vector_norm(point_output, dim=-1).clamp_min(1e-8)

        pair_output = torch.einsum("...qkh,...qkc->...qhc", attention, pair)
        pair_output = pair_output.flatten(-2)

        output_features = torch.cat(
            [
                scalar_output,
                point_output[..., 0],
                point_output[..., 1],
                point_output[..., 2],
                point_norm,
                pair_output,
            ],
            dim=-1,
        )
        return self.output_projection(output_features)


class AlphaFold2MultimerPointProjection(nn.Module):
    r"""Project AF-Multimer per-head points into global backbone frames."""

    def __init__(self, hidden_size: int, num_points: int, num_attention_heads: int) -> None:
        super().__init__()
        self.num_attention_heads = num_attention_heads
        self.num_points = num_points
        self.point_projection = nn.Linear(hidden_size, num_attention_heads * 3 * num_points)

    def forward(self, single: Tensor, rigid: AlphaFold2Rigid) -> Tensor:
        points_local = self.point_projection(single)
        points_local = points_local.unflatten(-1, (self.num_attention_heads, 3, self.num_points))
        points_local = points_local.movedim(-2, -1)
        return apply_rigid_transform(
            points_local,
            rigid.rotation[..., :, None, :, :],
            rigid.translation[..., :, None, :],
        )


class AlphaFold2MultimerBackboneUpdate(nn.Module):
    r"""Predict one AF-Multimer backbone rigid update."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.projection = nn.Linear(hidden_size, 6)

    def forward(self, single: Tensor) -> AlphaFold2Rigid:
        rigid_flat = self.projection(single)
        qx, qy, qz, tx, ty, tz = rigid_flat.unbind(dim=-1)
        quaternion = torch.stack([torch.ones_like(qx), qx, qy, qz], dim=-1)
        rotation = quaternion_to_rotation(quaternion)
        translation = torch.stack([tx, ty, tz], dim=-1)
        return AlphaFold2Rigid(rotation=rotation, translation=translation)


class AlphaFold2Sidechain(nn.Module):
    r"""Predict side-chain torsion angles and atom14 coordinates."""

    def __init__(
        self,
        *,
        hidden_size: int,
        sidechain_hidden_size: int,
        num_blocks: int,
    ) -> None:
        super().__init__()
        self.input_projections = nn.ModuleList(nn.Linear(hidden_size, sidechain_hidden_size) for _ in range(2))
        self.num_blocks = num_blocks
        self.blocks = nn.ModuleList(AlphaFold2SidechainBlock(sidechain_hidden_size) for _ in range(num_blocks))
        self.angle_projection = nn.Linear(sidechain_hidden_size, 14)

    def forward(
        self,
        backbone: AlphaFold2QuatAffine | AlphaFold2Rigid,
        representations: tuple[Tensor, Tensor],
        residue_type_ids: Tensor,
    ) -> tuple[Tensor, Tensor, AlphaFold2Rigid, Tensor]:
        hidden = sum(
            projection(F.relu(representation))
            for projection, representation in zip(self.input_projections, representations, strict=True)
        )
        for block in self.blocks:
            hidden = block(hidden)
        unnormalized_angles = self.angle_projection(F.relu(hidden)).unflatten(-1, (7, 2))
        angles = normalize_vectors(
            torch.where(
                unnormalized_angles.ne(0).any(dim=-1, keepdim=True),
                unnormalized_angles,
                unnormalized_angles.new_tensor((0, 1)),
            )
        )
        rigid = backbone.to_rigid()
        rotation, translation = torsion_angles_to_frames(
            rigid.rotation,
            rigid.translation,
            angles,
            default_frames=_gather_residue_type(
                _RESIDUE_TYPE_RIGID_GROUP_DEFAULT_FRAME, residue_type_ids, dtype=angles.dtype
            ),
        )
        atom14_positions = frames_to_atom14_positions(
            rotation,
            translation,
            atom14_to_rigid_group=_gather_residue_type(
                _RESIDUE_TYPE_ATOM14_TO_RIGID_GROUP, residue_type_ids, dtype=torch.long
            ),
            atom14_rigid_group_positions=_gather_residue_type(
                _RESIDUE_TYPE_ATOM14_RIGID_GROUP_POSITIONS, residue_type_ids, dtype=angles.dtype
            ),
            atom14_mask=_residue_type_atom14_mask(residue_type_ids, dtype=torch.bool),
        )
        return (
            angles,
            unnormalized_angles,
            AlphaFold2Rigid(rotation=rotation, translation=translation),
            atom14_positions,
        )


class AlphaFold2SidechainBlock(nn.Module):
    r"""
    Refine side-chain activations with a two-layer residual block.

    The block uses ReLU pre-activations and a zero-initialized final projection.
    """

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.feed_forward = FeedForward(hidden_size, hidden_size, activation="relu")

    def forward(self, hidden: Tensor) -> Tensor:
        return hidden + self.feed_forward(F.relu(hidden))


class AlphaFold2PredictedLddtHead(nn.Module):
    r"""Predict per-residue pLDDT confidence-bin logits."""

    def __init__(self, *, input_size: int, hidden_size: int, num_plddt_bins: int) -> None:
        super().__init__()
        self.input_norm = LayerNorm(input_size)
        self.feed_forward = FeedForward(input_size, hidden_size, num_plddt_bins, num_hidden_layers=2, activation="relu")

    def forward(self, single: Tensor) -> Tensor:
        return self.feed_forward(self.input_norm(single))


def alphafold2_predicted_tm_score(
    logits: Tensor,
    residue_mask: Tensor,
    config: AlphaFold2Config | AlphaFold2MultimerConfig,
    *,
    backend: str = "auto",
) -> float:
    r"""
    Compute monomer pTM confidence from predicted-aligned-error logits.

    Args:
        logits: PAE logits for one protein with shape ``(N, N, D)``.
        residue_mask: Valid-residue mask or fractional confidence weights with shape ``(N,)``.
        config: AlphaFold 2 configuration defining the PAE bins.
        backend: Operator provider.

    Returns:
        The scalar predicted TM score in ``[0, 1]``.
    """
    breaks = torch.linspace(
        0.0,
        config.heads.predicted_aligned_error.max_error_bin,
        logits.shape[-1] - 1,
        device=logits.device,
        dtype=logits.dtype,
    )
    step = breaks[1] - breaks[0]
    centers = torch.cat([breaks + step / 2, breaks[-1:] + 3 * step / 2])
    num_residues = max(int(residue_mask.sum().item()), 19)
    predicted = tm_weight_from_pae(logits, num_residues, bin_centers=centers)
    weights = residue_mask.to(device=predicted.device, dtype=predicted.dtype)
    pair_weights = weights.unsqueeze(-2)
    return float(
        predicted_tm_score(predicted, pair_weights=pair_weights, reference_weights=weights, backend=backend).item()
    )


def alphafold2_predicted_interface_tm_score(
    logits: Tensor,
    chain_index: Tensor,
    residue_mask: Tensor,
    config: AlphaFold2Config | AlphaFold2MultimerConfig,
    *,
    backend: str = "auto",
) -> float:
    r"""
    Compute interface pTM (ipTM) from PAE logits over cross-chain pairs.

    Args:
        logits: PAE logits for one assembly with shape ``(N, N, D)``.
        chain_index: Chain index for each residue with shape ``(N,)``.
        residue_mask: Valid-residue mask or fractional confidence weights with shape ``(N,)``.
        config: AlphaFold 2 configuration defining the PAE bins.
        backend: Operator provider.

    Returns:
        The scalar interface predicted TM score in ``[0, 1]``. Returns ``0`` when
            no valid cross-chain residue pair exists.
    """
    breaks = torch.linspace(
        0.0,
        config.heads.predicted_aligned_error.max_error_bin,
        logits.shape[-1] - 1,
        device=logits.device,
        dtype=logits.dtype,
    )
    step = breaks[1] - breaks[0]
    centers = torch.cat([breaks + step / 2, breaks[-1:] + 3 * step / 2])
    num_residues = max(int(residue_mask.sum().item()), 19)
    predicted = tm_weight_from_pae(logits, num_residues, bin_centers=centers)

    weights = residue_mask.to(device=predicted.device, dtype=predicted.dtype)
    chain_index = chain_index.to(device=predicted.device)
    cross_chain = (chain_index.unsqueeze(-1) != chain_index.unsqueeze(-2)).to(dtype=predicted.dtype)
    pair_weights = weights.unsqueeze(-2) * cross_chain
    # Only residues that participate in at least one cross-chain pair are eligible.
    eligible = (pair_weights.sum(dim=-1) > 0).to(dtype=predicted.dtype) * weights
    return float(
        predicted_tm_score(predicted, pair_weights=pair_weights, reference_weights=eligible, backend=backend).item()
    )


def _initialize_alphafold2_components(root: nn.Module) -> None:
    r"""Apply zero and constant initialization to AF2 structure-module and head blocks."""
    for module in root.modules():
        if isinstance(module, (AlphaFold2StructureModuleBlock, AlphaFold2MultimerStructureModuleBlock)):
            final_projection = (
                module.transition.output_projection if isinstance(module.transition, FeedForward) else module.transition
            )
            if isinstance(final_projection, nn.Linear):
                nn.init.zeros_(final_projection.weight)
                nn.init.zeros_(final_projection.bias)
            if isinstance(module.backbone_update, nn.Linear):
                nn.init.zeros_(module.backbone_update.weight)
                nn.init.zeros_(module.backbone_update.bias)
        elif isinstance(module, AlphaFold2MultimerBackboneUpdate):
            nn.init.zeros_(module.projection.weight)
            nn.init.zeros_(module.projection.bias)
        elif isinstance(module, AlphaFold2InvariantPointAttention):
            nn.init.constant_(module.trainable_point_weights, math.log(math.exp(1.0) - 1.0))
            nn.init.zeros_(module.output_projection.weight)
            if module.output_projection.bias is not None:
                nn.init.zeros_(module.output_projection.bias)
        elif isinstance(module, (AlphaFold2SidechainBlock, AlphaFold2PredictedLddtHead)):
            nn.init.zeros_(module.feed_forward.output_projection.weight)
            if module.feed_forward.output_projection.bias is not None:
                nn.init.zeros_(module.feed_forward.output_projection.bias)


def _multimer_template_pair_block(
    *,
    pair_size: int,
    triangle_multiplication_hidden_size: int,
    triangle_attention_head_size: int,
    num_triangle_attention_heads: int,
    expansion: int,
    dropout: float,
    backend: str,
) -> EvoformerPairBlock:
    r"""Construct one AF-Multimer template pair block."""
    return EvoformerPairBlock(
        pair_size=pair_size,
        triangle_multiplication_outgoing_hidden_size=triangle_multiplication_hidden_size,
        triangle_multiplication_incoming_hidden_size=triangle_multiplication_hidden_size,
        triangle_attention_head_size=triangle_attention_head_size,
        num_triangle_attention_starting_node_heads=num_triangle_attention_heads,
        num_triangle_attention_ending_node_heads=num_triangle_attention_heads,
        transition_expansion=expansion,
        dropout=dropout,
        backend=backend,
    )


def _msa_row_order(depths: Tensor, capacity: int, generator: torch.Generator | None) -> Tensor:
    r"""Shuffle rows independently, keeping any unused slots at the end.

    Restricting a uniform permutation to disjoint sets gives independent
    permutations of those sets. Only row indices need a common capacity.
    """
    batch = depths.shape[0]
    order = msa_permutation(batch * capacity, depths.device, generator)
    width = torch.sym_max(1, capacity)
    owner = torch.div(order, width, rounding_mode="floor")
    local = order.remainder(width)
    groups = 2 * owner + (local >= depths[owner]).long()
    return local[torch.argsort(groups, stable=True)].view(batch, capacity)


def _msa_coordinates(counts: Tensor, device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
    r"""Expand segment sizes to packed owner indices, local coordinates and starts."""
    total = int(counts.sum())
    torch._check(total >= 0)
    lengths = counts.to(device=device, dtype=torch.long)
    starts = lengths.cumsum(0) - lengths
    owner = torch.repeat_interleave(lengths, output_size=total)
    return owner, torch.arange(total, device=device) - starts[owner], starts


class _MsaRows(NamedTuple):
    tokens: Tensor
    deletions: Tensor
    mask: Tensor
    lengths: Tensor
    owners: Tensor
    starts: Tensor
    row: Tensor
    position: Tensor
    slot: Tensor


def _gather_msa_rows(
    tokens: Tensor,
    deletions: Tensor,
    residue_mask: Tensor,
    widths: Tensor,
    depths: Tensor,
    indices: Tensor,
    lengths: Tensor,
    *,
    multimer: bool,
) -> _MsaRows:
    r"""Read selected cells in batch, row, residue order, including masked empty-pool sentinels."""
    device = tokens.device
    owners, slots, _ = _msa_coordinates(lengths, widths.device)
    row, column, starts = _msa_coordinates(widths[owners], device)
    owners, slots = owners.to(device), slots.to(device)
    widths_device = widths.to(device)
    depths_device = depths.to(device)
    sample = owners[row]
    position = (widths_device.cumsum(0) - widths_device)[sample] + column
    selected = indices[owners, slots][row]
    observed = selected < depths_device[sample]
    source_row = torch.where(observed, selected, 0)
    cells = widths_device * depths_device
    base = (cells.cumsum(0) - cells)[sample]

    def read(source: Tensor) -> Tensor:
        if isinstance(source, NestedTensor) and source.packed_dim_order[0] == 1:
            address = base + column * depths_device[sample] + source_row
        else:
            address = base + source_row * widths_device[sample] + column
        values = source.values() if isinstance(source, NestedTensor) else source
        return values.reshape(-1).index_select(0, address)

    sampled = read(tokens)
    if multimer:
        sampled = torch.where(observed, sampled, 0)
    deletion = torch.where(observed, read(deletions), 0)
    mask = torch.where(observed, residue_mask.index_select(0, position), 0)
    return _MsaRows(sampled, deletion, mask, lengths, owners, starts, row, position, slots[row])


def _draw_msa_rows(
    tokens: Tensor,
    deletions: Tensor,
    residue_mask: Tensor,
    widths: Tensor,
    depths: Tensor,
    config: AlphaFold2MsaConfig | AlphaFold2MultimerMsaConfig,
    generator: torch.Generator | None,
) -> tuple[_MsaRows, _MsaRows, int]:
    device = tokens.device
    batch, capacity, _ = tokens.shape
    multimer = isinstance(config, AlphaFold2MultimerMsaConfig)
    pool = depths.clamp_min(512) if multimer else depths
    depth = pool.to(device=device)
    if multimer:
        capacity = torch.sym_max(512, capacity)
        # A multimer always has at least 512 candidate slots, including
        # zero-masked padding. Padded candidates remain eligible after real rows.
        positions = torch.repeat_interleave(widths.to(device), output_size=residue_mask.numel())
        valid = residue_mask.new_zeros(batch).index_add_(0, positions, residue_mask).clamp(0, 1)
        rows = torch.arange(capacity, device=device)
        valid = valid[:, None] * (rows < depths.to(device)[:, None])
        logits = (valid - 1.0) * 1e6
        logits[:, 0] += 1e6
        noise = _gumbel_noise(logits.shape, device, dtype=logits.dtype, generator=generator)
        order = torch.argsort((logits + noise).masked_fill(rows >= depth[:, None], -torch.inf), descending=True)
    else:
        shuffled = _msa_row_order(depth - 1, capacity - 1, generator)
        order = F.pad(shuffled + 1, (1, 0))

    limit = config.max_msa_clusters
    center_counts = pool.clamp_max(limit)
    extra_counts = (pool - limit).clamp_min(0)
    extra = order[:, limit:]
    if multimer:
        extra_counts = extra_counts.clamp_max(config.max_extra_msa)
        extra = extra[:, : config.max_extra_msa]
    # The extra stack needs one masked row for a sample with no remaining rows.
    extra = F.pad(extra, (0, 1), value=capacity)
    extra[:, 0] = torch.where(extra_counts.to(device) == 0, capacity, extra[:, 0])
    selected = _gather_msa_rows(
        tokens, deletions, residue_mask, widths, depths, order[:, :limit], center_counts, multimer=multimer
    )
    remainder = _gather_msa_rows(
        tokens, deletions, residue_mask, widths, depths, extra, extra_counts.clamp_min(1), multimer=multimer
    )
    return selected, remainder, order[:, :limit].shape[1]


def _mask_msa_rows(
    rows: _MsaRows,
    profile: Tensor,
    config: AlphaFold2MsaConfig | AlphaFold2MultimerMsaConfig,
    generator: torch.Generator | None,
) -> tuple[Tensor, Tensor]:
    r"""Draw masked-MSA categories for real packed cells."""
    tokens = rows.tokens
    if not config.masked_msa_enabled:
        return tokens, torch.zeros_like(rows.mask)
    uniform = config.masked_msa_uniform_probability
    background = config.masked_msa_profile_probability
    same = config.masked_msa_same_probability
    random_aa = profile.new_zeros(len(TOKENS))
    random_aa[_AMINO_ACID_INDICES.to(profile.device)] = 0.05
    probabilities = (
        uniform * random_aa
        + background * profile.index_select(0, rows.position)
        + same * F.one_hot(tokens, len(TOKENS)).to(profile.dtype)
    )
    probabilities[:, TOKEN_INDEX["<mask>"]] = 1.0 - background - same - uniform
    replace = torch.empty(tokens.shape, device=tokens.device).uniform_(generator=generator)
    mask = replace < config.masked_msa_replace_fraction
    multimer = isinstance(config, AlphaFold2MultimerMsaConfig)
    probabilities = probabilities + (1e-6 if multimer else 1e-10) * _MSA_CLASS_MASK.to(probabilities)
    if multimer:
        mask = mask & (rows.mask > 0)
        noise = _gumbel_noise(probabilities.shape, tokens.device, dtype=profile.dtype, generator=generator)
        sampled = torch.argmax(torch.log(probabilities) + noise, dim=-1)
    else:
        sampled = torch.multinomial(probabilities, 1, replacement=True, generator=generator).squeeze(-1)
    result = torch.where(mask, sampled, tokens)
    if multimer:
        return result * rows.mask.long(), mask.to(rows.mask.dtype)
    return result, mask.to(rows.mask.dtype) * rows.mask


def _msa_cluster_features(
    tokens: Tensor,
    selected: _MsaRows,
    extra: _MsaRows,
    positions: int,
    capacity: int,
    config: AlphaFold2MsaConfig | AlphaFold2MultimerMsaConfig,
) -> tuple[Tensor | None, Tensor | None]:
    r"""Score extra rows only against centers belonging to their own residue positions."""
    dtype = selected.mask.dtype
    multimer = isinstance(config, AlphaFold2MultimerMsaConfig)
    if not config.msa_cluster_features:
        if multimer:
            return F.one_hot(tokens, len(TOKENS)).to(dtype), selected.deletions
        return None, None

    work = torch.promote_types(dtype, torch.float32)
    score_dtype = work if multimer else dtype
    vocab = len(TOKENS)
    weights = torch.ones(vocab, device=tokens.device, dtype=score_dtype)
    weights[TOKEN_INDEX["-"]] = config.gap_agreement_weight
    weights[TOKEN_INDEX["<mask>"]] = 0.0
    torch._assert_async(((extra.tokens >= 0) & (extra.tokens < vocab)).all(), "invalid extra MSA token")
    rows = selected.position * vocab + tokens
    bins = extra.position * vocab + extra.tokens
    centers = weights.new_zeros((positions * vocab, capacity))
    centers[rows, selected.slot] = weights[tokens] * selected.mask.to(score_dtype)
    scores = F.embedding_bag(bins, centers, extra.starts, mode="sum", per_sample_weights=extra.mask.to(score_dtype))
    del centers
    center = F.one_hot(tokens, vocab).to(work) * selected.mask.to(work)[:, None]
    mask = extra.mask.to(work)

    if not multimer:
        # Only samples that filled every center have real extra rows.
        assignment = scores.argmax(dim=-1)
        destinations = selected.position.new_zeros((positions, capacity))
        destinations[selected.position, selected.slot] = torch.arange(tokens.numel(), device=tokens.device)
        target = destinations[extra.position, assignment[extra.row]]
        counts = mask.new_zeros(tokens.shape).index_add_(0, target, mask)
        deletions = torch.zeros_like(counts).index_add_(0, target, mask * extra.deletions)
        profile = torch.zeros_like(center)
        profile.flatten().index_add_(0, target * vocab + extra.tokens, mask)
        denominator = 1e-6 + selected.mask + counts
        mean = (deletions + selected.mask * selected.deletions) / denominator
        return ((profile + center) / denominator[:, None]).to(dtype), mean.to(dtype)

    valid = selected.mask.new_zeros((positions, capacity), dtype=work)
    valid[selected.position, selected.slot] = selected.mask.to(work)
    overlap = F.embedding_bag(extra.position, valid, extra.starts, mode="sum", per_sample_weights=mask)
    lengths = selected.lengths.to(tokens.device)[extra.owners]
    scores = scores.masked_fill(torch.arange(capacity, device=tokens.device) >= lengths[:, None], -torch.inf)
    assignment = torch.softmax(1e3 * (scores - scores.amax(dim=1, keepdim=True)), dim=1) * overlap
    counts = assignment.new_zeros((selected.lengths.numel(), capacity)).index_add_(0, extra.owners, assignment)
    denominator = 1.0 + counts[selected.owners[selected.row], selected.slot]

    def weighted_sum(group: Tensor, size: int, values: Tensor) -> Tensor:
        # Group the packed cells by their destination instead of expanding
        # every extra cell to all centers and all token classes.
        order = torch.argsort(group, stable=True)
        lengths = group.new_zeros(size).scatter_add_(0, group, torch.ones_like(group))
        starts = lengths.cumsum(0) - lengths
        return F.embedding_bag(extra.row[order], assignment, starts, mode="sum", per_sample_weights=values[order])

    histogram = weighted_sum(bins, positions * vocab, mask).view(positions, vocab, capacity)
    profile = histogram.transpose(1, 2)[selected.position, selected.slot] + center
    totals = weighted_sum(extra.position, positions, mask * extra.deletions)
    mean = totals[selected.position, selected.slot] + selected.deletions
    return (profile / denominator[:, None]).to(dtype), (mean / denominator).to(dtype)


def _realize_msa_features(
    input: AlphaFold2RecyclingInput,
    config: AlphaFold2MsaConfig | AlphaFold2MultimerMsaConfig,
    generator: torch.Generator | None,
) -> _MsaRealization:
    r"""Sample, corrupt and cluster a complete batch of packed MSA rows."""
    device = input.token_features.device
    dtype = input.token_features.dtype
    tokens = input.msa_tokens.to(device=device)
    deletions = input.msa_deletion_counts.to(device=device)
    if deletions.dtype == torch.float64 and dtype != torch.float64:
        deletions = deletions.clamp_max(1e7)
    deletions = deletions.to(dtype)
    mask = input.residue_mask.to(device=device, dtype=dtype)
    profile = input.msa_profile.to(device=device, dtype=dtype)
    if isinstance(tokens, NestedTensor):
        sizes = tokens.element_sizes()
        depths, widths = sizes.unbind(1)
        # A flat address is sample-local only when all fields share the same
        # boundaries. Equal totals do not imply equal partitions.
        deletion_sizes = (
            deletions.element_sizes() if isinstance(deletions, NestedTensor) else sizes.new_tensor(deletions.shape[1:])
        )
        torch._assert_async((deletion_sizes == sizes).all(), "MSA tokens and deletion counts must align")
        for feature in (mask, profile):
            lengths = feature.element_sizes()[:, 0] if isinstance(feature, NestedTensor) else feature.shape[1]
            torch._assert_async((widths == lengths).all(), "MSA residue fields must have matching lengths")
    else:
        depths = torch.full((tokens.shape[0],), tokens.shape[1], dtype=torch.long, device="cpu")
        widths = torch.full_like(depths, tokens.shape[2])
    torch._assert_async((depths > 0).all(), "an MSA must contain a query row")
    residue_mask = (mask.values() if isinstance(mask, NestedTensor) else mask).reshape(-1)
    profile = (profile.values() if isinstance(profile, NestedTensor) else profile).reshape(-1, len(TOKENS))

    selected, extra, capacity = _draw_msa_rows(tokens, deletions, residue_mask, widths, depths, config, generator)
    masked, bert_mask = _mask_msa_rows(selected, profile, config, generator)
    with torch.autocast(device_type=device.type, enabled=False):
        cluster_profile, deletion_mean = _msa_cluster_features(
            masked, selected, extra, residue_mask.numel(), capacity, config
        )
    msa_features = _make_msa_features(masked, selected.deletions, cluster_profile, deletion_mean, dtype)

    multimer = isinstance(config, AlphaFold2MultimerMsaConfig)
    pool_depth = torch.sym_max(512, tokens.shape[1]) if multimer else tokens.shape[1]
    remaining = torch.sym_max(0, pool_depth - config.max_msa_clusters)
    limit = config.max_extra_msa
    extra_capacity = torch.sym_max(1, torch.sym_min(limit, remaining) if multimer or limit else remaining)
    if not multimer and limit:
        extra_lengths = (depths - config.max_msa_clusters).clamp_min(0)
        order = _msa_row_order(extra_lengths.to(device), remaining, generator)
        order = F.pad(order, (0, 1))
        order[:, 0] = torch.where(extra_lengths.to(device) > 0, order[:, 0], 0)
        owners = extra.owners[extra.row]
        row = extra.row - extra.slot + order[owners, extra.slot]
        cell = extra.starts[row] + torch.arange(extra.tokens.numel(), device=device) - extra.starts[extra.row]
        indices = cell[extra.slot < limit]
        extra_tokens, extra_deletions, extra_mask = extra.tokens[indices], extra.deletions[indices], extra.mask[indices]
        extra_counts = extra.lengths.clamp_max(limit)
    else:
        extra_tokens, extra_deletions, extra_mask = extra.tokens, extra.deletions, extra.mask
        extra_counts = extra.lengths
    extra_features = _make_extra_msa_features(extra_tokens, extra_deletions, dtype)

    if isinstance(tokens, NestedTensor):
        msa = tokens.packed_with_rectangular_lengths(msa_features, selected.lengths, widths)
        extra_msa = tokens.packed_with_rectangular_lengths(extra_features, extra_counts, widths)
        return (
            msa,
            msa.packed_with_static_tail(selected.mask),
            extra_msa,
            extra_msa.packed_with_static_tail(extra_mask),
            msa.packed_with_static_tail(bert_mask),
            msa.packed_with_static_tail(selected.tokens),
        )

    main = (tokens.shape[0], capacity, tokens.shape[2])
    tail = (tokens.shape[0], extra_capacity, tokens.shape[2])
    return (
        msa_features.view(*main, msa_features.shape[-1]),
        selected.mask.view(main),
        extra_features.view(*tail, extra_features.shape[-1]),
        extra_mask.view(tail),
        bert_mask.view(main),
        selected.tokens.view(main),
    )


def _make_msa_features(
    msa_tokens: Tensor,
    msa_deletion_counts: Tensor,
    cluster_profile: Tensor | None,
    cluster_deletion_mean: Tensor | None,
    dtype: torch.dtype,
) -> Tensor:
    r"""Concatenate the 147-channel clustered MSA feature."""
    msa_one_hot = F.one_hot(msa_tokens, num_classes=len(TOKENS)).to(dtype)
    has_deletion = msa_deletion_counts.clamp(0.0, 1.0).to(dtype).unsqueeze(-1)
    deletion_value = (torch.atan(msa_deletion_counts / 3.0) * (2.0 / math.pi)).to(dtype).unsqueeze(-1)
    parts = [msa_one_hot, has_deletion, deletion_value]
    if cluster_profile is not None and cluster_deletion_mean is not None:
        deletion_mean_value = (torch.atan(cluster_deletion_mean / 3.0) * (2.0 / math.pi)).to(dtype).unsqueeze(-1)
        parts.extend([cluster_profile.to(dtype), deletion_mean_value])
    return torch.cat(parts, dim=-1)


def _make_extra_msa_features(extra_tokens: Tensor, extra_deletions: Tensor, dtype: torch.dtype) -> Tensor:
    r"""Concatenate the 74-channel extra-MSA feature."""
    extra_one_hot = F.one_hot(extra_tokens, num_classes=len(TOKENS)).to(dtype)
    has_deletion = extra_deletions.clamp(0.0, 1.0).to(dtype).unsqueeze(-1)
    deletion_value = (torch.atan(extra_deletions / 3.0) * (2.0 / math.pi)).to(dtype).unsqueeze(-1)
    return torch.cat([extra_one_hot, has_deletion, deletion_value], dim=-1)


def _gumbel_noise(
    shape: tuple[int, ...],
    device: torch.device,
    eps: float = 1e-6,
    *,
    dtype: torch.dtype | None = None,
    generator: torch.Generator | None,
) -> Tensor:
    r"""Draw Gumbel(0, 1) noise from ``generator``."""
    sample_dtype = torch.get_default_dtype() if dtype is None else dtype
    uniform = torch.empty(shape, dtype=sample_dtype, device=device).uniform_(generator=generator)
    return -torch.log(-torch.log(uniform + eps) + eps)


def _residue_type_atom37_to_atom14_tables() -> tuple[Tensor, Tensor]:
    r"""Build residue-type lookup tables mapping ``atom37`` slots to ``atom14`` indices and masks."""
    atom37_to_atom14 = np.zeros((21, residue_constants.NUM_ATOM_TYPES), dtype=np.int64)
    atom37_exists = np.zeros((21, residue_constants.NUM_ATOM_TYPES), dtype=np.float32)
    for residue_type_index in range(21):
        component_id = "UNK"
        if residue_type_index < residue_constants.NUM_AMINO_ACID_TYPES:
            one_letter_code = residue_constants.AMINO_ACID_ONE_LETTER_CODES[residue_type_index]
            component_id = residue_constants.AMINO_ACID_ONE_TO_THREE[one_letter_code]
        atom14_names = residue_constants.AMINO_ACID_ATOM14_NAMES[component_id]
        for atom37_index, atom_name in enumerate(residue_constants.atom_types):
            if atom_name in atom14_names:
                atom14_index = atom14_names.index(atom_name)
                if atom14_names[atom14_index]:
                    atom37_to_atom14[residue_type_index, atom37_index] = atom14_index
                    atom37_exists[residue_type_index, atom37_index] = 1.0
    return torch.from_numpy(atom37_to_atom14), torch.from_numpy(atom37_exists)


_RESIDUE_TYPE_ATOM37_TO_ATOM14, _RESIDUE_TYPE_ATOM37_MASK = _residue_type_atom37_to_atom14_tables()


def _quat_multiply_by_vec(quat: Tensor, vec: Tensor) -> Tensor:
    r"""Hamilton-multiply a quaternion by the pure quaternion ``(0, vec)``, returning the 4-vector product."""
    r, i, j, k = quat.unbind(dim=-1)
    x, y, z = vec.unbind(dim=-1)
    return torch.stack(
        [
            -i * x - j * y - k * z,
            r * x + j * z - k * y,
            r * y + k * x - i * z,
            r * z + i * y - j * x,
        ],
        dim=-1,
    )


def _atom14_to_atom37(
    atom14_positions: Tensor, residue_type_ids: Tensor, residue_mask: Tensor
) -> tuple[Tensor, Tensor]:
    r"""Scatter dense ``atom14`` coordinates and masks into the ``atom37`` layout."""
    atom37_to_atom14 = _gather_residue_type(_RESIDUE_TYPE_ATOM37_TO_ATOM14, residue_type_ids, dtype=torch.long)
    atom37_positions = torch.take_along_dim(atom14_positions, atom37_to_atom14.unsqueeze(-1), dim=-2)
    atom37_mask = _gather_residue_type(_RESIDUE_TYPE_ATOM37_MASK, residue_type_ids, dtype=atom14_positions.dtype)
    atom37_mask = atom37_mask * residue_mask.unsqueeze(-1).to(dtype=atom37_mask.dtype)
    return atom37_positions * atom37_mask.unsqueeze(-1), atom37_mask


def _residue_type_atom14_mask(residue_type_ids: Tensor, *, dtype: torch.dtype) -> Tensor:
    r"""Gather the per-residue ``atom14`` existence mask for each residue type."""
    return _gather_residue_type(_RESIDUE_TYPE_ATOM14_MASK, residue_type_ids, dtype=dtype)


def _gather_residue_type(table: Tensor, residue_type_ids: Tensor, *, dtype: torch.dtype) -> Tensor:
    r"""Gather per-residue entries from a 21-row residue-type lookup table."""
    source = table.to(device=residue_type_ids.device, dtype=dtype)
    index = residue_type_ids.clamp(min=0, max=20).long()
    gathered = F.embedding(index, source.flatten(1))
    return gathered.unflatten(-1, source.shape[1:])


def _expand_head_weights(weights: Tensor, target: Tensor) -> Tensor:
    r"""Reshape per-head weights to broadcast across query, key, and point axes."""
    view_shape = [1] * target.ndim
    view_shape[-4] = weights.shape[0]
    return weights.view(*view_shape)


def _template_batch(input: AlphaFold2Input) -> AlphaFold2TemplateBatch:
    r"""Extract shared template tensors from a monomer input container."""
    return AlphaFold2TemplateBatch(
        template_residue_type_ids=input.template_residue_type_ids,
        template_mask=input.template_mask,
        template_all_atom_positions=input.template_all_atom_positions,
        template_all_atom_mask=input.template_all_atom_mask,
        template_torsion_angles_sin_cos=input.template_torsion_angles_sin_cos,
        template_alternative_torsion_angles_sin_cos=input.template_alternative_torsion_angles_sin_cos,
        template_torsion_angles_mask=input.template_torsion_angles_mask,
    )


def _clipped_relative_position(residue_index: Tensor, max_relative_residue: int) -> Tensor:
    r"""One-hot encode pairwise sequence separations clipped to ``+/- max_relative_residue``."""
    offset = residue_index.unsqueeze(-1) - residue_index.unsqueeze(-2)
    clipped = torch.clamp(offset + max_relative_residue, min=0, max=2 * max_relative_residue)
    return F.one_hot(clipped.long(), num_classes=2 * max_relative_residue + 1)


def _pseudo_beta(residue_type_ids: Tensor, atom37_values: Tensor, *, glycine_index: int = _GLY_INDEX) -> Tensor:
    r"""Select each residue's pseudo-beta row, CA for glycine and CB otherwise, from ``[..., 37, C]`` values."""
    alpha_carbon = torch.select(atom37_values, -2, residue_constants.atom_order["CA"])
    beta_carbon = torch.select(atom37_values, -2, residue_constants.atom_order["CB"])
    return torch.where((residue_type_ids == glycine_index).unsqueeze(-1), alpha_carbon, beta_carbon)


def _backbone_unit_vectors(
    atom37_positions: Tensor, atom37_mask: Tensor, *, backend: str = "auto"
) -> tuple[Tensor, Tensor]:
    r"""Compute pairwise CA unit vectors in each residue's local backbone frame and its mask."""
    nitrogen, alpha_carbon, carbon = (residue_constants.atom_order[name] for name in ("N", "CA", "C"))
    origin = atom37_positions[..., alpha_carbon, :]
    first = atom37_positions[..., carbon, :] - origin
    second = atom37_positions[..., nitrogen, :] - origin
    rotation = rotation_from_two_vectors(first, second, backend=backend)
    local = torch.einsum("...icm,...ijc->...ijm", rotation, origin.unsqueeze(-3) - origin.unsqueeze(-2))
    backbone_mask = atom37_mask[..., nitrogen] * atom37_mask[..., alpha_carbon] * atom37_mask[..., carbon]
    length_product = torch.linalg.vector_norm(first, dim=-1) * torch.linalg.vector_norm(second, dim=-1)
    nondegenerate = (length_product > 1e-16) & (
        torch.linalg.vector_norm(torch.linalg.cross(first, second), dim=-1) > 1e-8 * length_product
    )
    backbone_mask = backbone_mask * nondegenerate.to(backbone_mask.dtype)
    return F.normalize(local, dim=-1), backbone_mask


def _build_chi_atom37_tables() -> tuple[Tensor, Tensor]:
    r"""Return chi atom indices and validity masks indexed by canonical token ID."""
    indices = np.zeros((21, 4, 4), dtype=np.int64)
    mask = np.zeros((21, 4), dtype=np.float32)
    for residue_type_index in range(residue_constants.NUM_AMINO_ACID_TYPES):
        one_letter_code = residue_constants.AMINO_ACID_ONE_LETTER_CODES[residue_type_index]
        component_id = residue_constants.AMINO_ACID_ONE_TO_THREE[one_letter_code]
        atoms_for_chi = residue_constants.chi_angles_atoms[component_id]
        for chi_index, atom_names in enumerate(atoms_for_chi):
            for position, atom_name in enumerate(atom_names):
                indices[residue_type_index, chi_index, position] = residue_constants.atom_order[atom_name]
            mask[residue_type_index, chi_index] = 1.0
    types = residue_constants.AMINO_ACID_TYPE_BY_TOKEN
    return torch.from_numpy(indices[types]), torch.from_numpy(mask[types])


_CHI_ATOM37_INDICES, _CHI_ANGLE_MASK = _build_chi_atom37_tables()


def _template_chi_angles(
    positions: Tensor, atom_mask: Tensor, residue_type_ids: Tensor, *, backend: str = "auto"
) -> tuple[Tensor, Tensor]:
    r"""Compute the four backbone-independent side-chain chi angles and masks from ``atom37`` coordinates."""
    indices = _CHI_ATOM37_INDICES.to(device=positions.device)
    angle_valid = _CHI_ANGLE_MASK.to(device=positions.device, dtype=positions.dtype)
    per_res_indices = F.embedding(residue_type_ids, indices.flatten(1)).unflatten(-1, indices.shape[1:])
    per_res_valid = F.embedding(residue_type_ids, angle_valid)

    # Each chi angle selects four atoms, retaining every residue and coordinate.
    atoms = torch.take_along_dim(positions.unsqueeze(-3), per_res_indices.unsqueeze(-1), dim=-2)
    present = torch.take_along_dim(atom_mask.unsqueeze(-2), per_res_indices, dim=-1)
    atoms_present = present.prod(dim=-1)  # [..., N, 4]
    chi_mask = per_res_valid * atoms_present
    # Unavailable torsions do not evaluate their coordinate payload. A fixed
    # nondegenerate quadruplet keeps the excluded branch finite in backward.
    observed = chi_mask > 0
    canonical = atoms.new_tensor([[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 1.0]])
    atoms = torch.where(observed[..., None, None].expand_as(atoms), atoms, canonical)
    a0, a1, a2, a3 = atoms.unbind(dim=-2)
    chi = dihedral_angle(a0, a1, a2, a3, backend=backend)  # [..., N, 4]
    chi = torch.where(observed.expand_as(chi), chi, 0.0)
    return chi, chi_mask


def _multimer_template_classes(input: AlphaFold2MultimerInput) -> Tensor:
    r"""Project each template on its own residue layout."""
    values = input.template_residue_type_ids
    templates = input.template_mask.bool().unsqueeze(-1).expand_as(values)
    residues = input.residue_mask.bool().unsqueeze(-2).expand_as(values)
    return _project_template_classes(values, templates & residues)


def _project_template_classes(values: Tensor, available: Tensor) -> Tensor:
    r"""Project template residue classes onto canonical tokens, defaulting masked slots to alanine."""
    classes = project_model_categories(
        values, available, num_classes=len(TOKENS), feature="AlphaFold2 template classes"
    )
    # Masked rows used the first released category (alanine).
    return torch.where(available, classes, TOKEN_INDEX["A"])


@dataclass(eq=False)
class AlphaFold2Rigid:
    r"""Batched rigid transform represented by rotation matrices and translations."""

    rotation: Tensor
    translation: Tensor

    @classmethod
    def from_tensor4x4(cls, tensor: Tensor) -> AlphaFold2Rigid:
        return cls(rotation=tensor[..., :3, :3], translation=tensor[..., :3, 3])

    def apply(self, points: Tensor) -> Tensor:
        return apply_rigid_transform(points.unsqueeze(-2), self.rotation, self.translation).squeeze(-2)

    def to_tensor4x4(self) -> Tensor:
        top = torch.cat([self.rotation, self.translation.unsqueeze(-1)], dim=-1)
        bottom = torch.cat((torch.zeros_like(self.translation), torch.ones_like(self.translation[..., :1])), dim=-1)
        return torch.cat([top, bottom.unsqueeze(-2)], dim=-2)

    def compose(self, other: AlphaFold2Rigid) -> AlphaFold2Rigid:
        rotation = self.rotation @ other.rotation
        translation = self.apply(other.translation)
        return AlphaFold2Rigid(rotation=rotation, translation=translation)

    def compose_rotation(self, rotation: Tensor) -> AlphaFold2Rigid:
        return AlphaFold2Rigid(rotation=self.rotation @ rotation, translation=self.translation)

    def with_group_axis(self) -> AlphaFold2Rigid:
        return AlphaFold2Rigid(rotation=self.rotation.unsqueeze(-3), translation=self.translation.unsqueeze(-2))

    @classmethod
    def identity_like(cls, reference: Tensor) -> AlphaFold2Rigid:
        zero = torch.zeros_like(reference)
        rotation = zero[..., None, None] + torch.eye(3, device=zero.device, dtype=zero.dtype)
        translation = torch.stack((zero, zero, zero), dim=-1)
        return cls(rotation=rotation, translation=translation)

    def to_rigid(self) -> AlphaFold2Rigid:
        # Adapter so [`AlphaFold2Sidechain`][] (which calls ``affine.to_rigid()``) can
        # consume a bare rotation-matrix rigid from the multimer structure module.
        return self

    def scale_translation(self, position_scale: float) -> AlphaFold2Rigid:
        return AlphaFold2Rigid(rotation=self.rotation, translation=self.translation * position_scale)

    def detach_rotation(self) -> AlphaFold2Rigid:
        return AlphaFold2Rigid(rotation=self.rotation.detach(), translation=self.translation)


@dataclass(eq=False)
class AlphaFold2QuatAffine:
    r"""AF2 backbone affine represented by a quaternion, rotation, and translation."""

    quaternion: Tensor
    rotation: Tensor
    translation: Tensor

    @classmethod
    def identity_like(cls, reference: Tensor) -> AlphaFold2QuatAffine:
        r"""Initialize one identity frame for each residue in the reference layout."""
        rigid = AlphaFold2Rigid.identity_like(reference)
        quaternion = torch.cat((torch.ones_like(reference).unsqueeze(-1), rigid.translation), dim=-1)
        return cls(quaternion=quaternion, rotation=rigid.rotation, translation=rigid.translation)

    @classmethod
    def from_tensor(cls, tensor: Tensor, *, normalize: bool = False) -> AlphaFold2QuatAffine:
        r"""
        Read scalar-first quaternion and translation coefficients from ``(..., 7)``.

        ``normalize=False`` requires a unit quaternion. ``normalize=True``
        normalizes a nonzero quaternion before storing it and deriving rotation.
        """
        quaternion = tensor[..., :4]
        if normalize:
            quaternion = normalize_vectors(quaternion)
        return cls(
            quaternion=quaternion, rotation=unit_quaternion_to_rotation(quaternion), translation=tensor[..., 4:7]
        )

    def to_tensor(self) -> Tensor:
        return torch.cat([self.quaternion, self.translation], dim=-1)

    def to_rigid(self) -> AlphaFold2Rigid:
        return AlphaFold2Rigid(rotation=self.rotation, translation=self.translation)

    def scale_translation(self, position_scale: float) -> AlphaFold2QuatAffine:
        return AlphaFold2QuatAffine(
            quaternion=self.quaternion,
            rotation=self.rotation,
            translation=self.translation * position_scale,
        )

    def detach_rotation(self) -> AlphaFold2QuatAffine:
        return AlphaFold2QuatAffine(
            quaternion=self.quaternion.detach(),
            rotation=self.rotation.detach(),
            translation=self.translation,
        )

    def precompose(self, update: Tensor) -> AlphaFold2QuatAffine:
        vector_quaternion_update = update[..., :3]
        translation_update = update[..., 3:6]
        quaternion = self.quaternion + _quat_multiply_by_vec(self.quaternion, vector_quaternion_update)
        translation = self.translation + rotate_vectors(translation_update.unsqueeze(-2), self.rotation.mT).squeeze(-2)
        quaternion = normalize_vectors(quaternion)
        return AlphaFold2QuatAffine(
            quaternion=quaternion, rotation=unit_quaternion_to_rotation(quaternion), translation=translation
        )

    def apply_to_point(self, point: Tensor, *, extra_dims: int = 0) -> Tensor:
        rotation = self.rotation
        translation = self.translation
        for _ in range(extra_dims):
            rotation = rotation.unsqueeze(-3)
            translation = translation.unsqueeze(-2)
        return apply_rigid_transform(point.unsqueeze(-2), rotation, translation).squeeze(-2)

    def invert_point(self, transformed_point: Tensor, *, extra_dims: int = 0) -> Tensor:
        rotation = self.rotation
        translation = self.translation
        for _ in range(extra_dims):
            rotation = rotation.unsqueeze(-3)
            translation = translation.unsqueeze(-2)
        return apply_inverse_rigid_transform(transformed_point.unsqueeze(-2), rotation, translation).squeeze(-2)


class AlphaFold2RecyclingInput(Protocol):
    r"""Tensor fields shared by monomer and multimer recycling."""

    residue_type_ids: Tensor
    token_features: Tensor
    residue_mask: Tensor
    msa_tokens: Tensor
    msa_deletion_counts: Tensor
    msa_profile: Tensor
    msa_features: Tensor | None
    msa_mask: Tensor | None
    extra_msa_features: Tensor | None
    extra_msa_mask: Tensor | None
    bert_mask: Tensor | None
    true_msa: Tensor | None


_AlphaFold2InputT = TypeVar("_AlphaFold2InputT", bound=AlphaFold2RecyclingInput)


@tensorclass
class AlphaFold2Input:
    r"""
    Input tensors for AlphaFold 2.

    The residue axis follows the prepared slot map.

    ``B`` is batch size, ``N`` residue count, ``M`` MSA depth, and ``T`` template
    count. Row zero of the MSA tensors is the query sequence.

    Attributes:
        residue_type_ids: Atom14 and atom37 geometry table indices with shape ``(B, N)``. Use
            ``residue_constants.AMINO_ACID_TYPE_BY_TOKEN`` to obtain them from canonical token IDs.
        token_features: Target features with shape ``(B, N, 73)``: a chain-break column and the canonical class one-hot.
        residue_index: Chain-local residue indices with shape ``(B, N)``.
        residue_mask: Valid-residue mask with shape ``(B, N)``.
        msa_tokens: Unclustered canonical MSA token IDs with shape ``(B, M, N)``.
        msa_deletion_counts: MSA deletion counts with shape ``(B, M, N)``.
        msa_profile: Full-MSA residue frequencies with shape ``(B, N, 72)``.
        template_mask: Template validity mask with shape ``(B, T)``.
        template_residue_type_ids: Canonical template residue IDs with shape ``(B, T, N)``.
        template_all_atom_positions: Template atom37 coordinates with shape
            ``(B, T, N, 37, 3)`` in angstroms.
        template_all_atom_mask: Template atom37 validity mask with shape
            ``(B, T, N, 37)``.
        template_torsion_angles_sin_cos: Template torsion angles with shape
            ``(B, T, N, 7, 2)``.
        template_alternative_torsion_angles_sin_cos: Alternative template torsion
            angles with shape ``(B, T, N, 7, 2)``.
        template_torsion_angles_mask: Template torsion validity mask with shape
            ``(B, T, N, 7)``.
        msa_features: Optional realized clustered-MSA features with shape
            ``(B, M_clustered, N, 147)``.
        msa_mask: Optional clustered-MSA validity mask with shape
            ``(B, M_clustered, N)``.
        extra_msa_features: Optional extra-MSA features with shape
            ``(B, M_extra, N, 74)``.
        extra_msa_mask: Optional extra-MSA validity mask with shape
            ``(B, M_extra, N)``.
        bert_mask: Optional masked-MSA objective mask with shape
            ``(B, M_clustered, N)``.
        true_msa: Optional uncorrupted clustered-MSA token IDs with shape
            ``(B, M_clustered, N)``.
    """

    residue_type_ids: Tensor
    token_features: Tensor
    residue_index: Tensor
    residue_mask: Tensor
    msa_tokens: Tensor = field(metadata={"ragged_dims": (0, 1)})
    msa_deletion_counts: Tensor = field(metadata={"ragged_dims": (0, 1)})
    msa_profile: Tensor = field()
    template_mask: Tensor = field()
    template_residue_type_ids: Tensor = field(metadata={"ragged_dims": (0, 1)})
    template_all_atom_positions: Tensor = field(metadata={"ragged_dims": (0, 1)})
    template_all_atom_mask: Tensor = field(metadata={"ragged_dims": (0, 1)})
    template_torsion_angles_sin_cos: Tensor = field(metadata={"ragged_dims": (0, 1)})
    template_alternative_torsion_angles_sin_cos: Tensor = field(metadata={"ragged_dims": (0, 1)})
    template_torsion_angles_mask: Tensor = field(metadata={"ragged_dims": (0, 1)})
    msa_features: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    msa_mask: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    extra_msa_features: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    extra_msa_mask: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    bert_mask: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    true_msa: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})


# Older TensorDict versions use the dataclass marker to declare required fields after inherited defaults.
@tensorclass(**cast(Any, {"kw_only": True} if "kw_only" in signature(tensorclass).parameters else {}))
class AlphaFold2InitialGuessInput(AlphaFold2Input):  # type: ignore[misc]
    r"""
    Monomer/pTM features with an explicit first recycling coordinate state.

    Attributes:
        initial_recycling_positions: Generated complex atom37 coordinates used
            only as the first recycled ``prev_pos`` state, with shape
            ``(B, N, 37, 3)``.
        chain_index: ColabDesign target/binder asymmetric-unit index with shape
            ``(B, N)``. All target chains are zero and the binder is one.
        binder_mask: Binder-residue mask with shape ``(B, N)``.
    """

    _: KW_ONLY
    initial_recycling_positions: Tensor
    chain_index: Tensor
    binder_mask: Tensor


@tensorclass
class AlphaFold2MultimerInput:
    r"""
    Input tensors for AlphaFold-Multimer.

    The residue axis follows the prepared slot map.

    ``B`` is batch size, ``N`` is the concatenated residue count, ``M`` is MSA
    depth, and ``T`` is template count. Residue indices restart at each chain.

    Attributes:
        residue_type_ids: Atom14 and atom37 geometry table indices with shape ``(B, N)``. Use
            ``residue_constants.AMINO_ACID_TYPE_BY_TOKEN`` to obtain them from canonical token IDs.
        token_features: Target features with shape ``(B, N, 72)``: the canonical class one-hot.
        residue_index: Chain-local residue indices with shape ``(B, N)``.
        residue_mask: Valid-residue mask with shape ``(B, N)``.
        chain_index: Molecular-instance indices with shape ``(B, N)``.
        entity_index: Shared-sequence entity indices with shape ``(B, N)``.
        symmetry_index: Copy indices within each entity with shape ``(B, N)``.
        msa_tokens: Unclustered canonical paired-MSA token IDs with shape ``(B, M, N)``.
        msa_deletion_counts: MSA deletion counts with shape ``(B, M, N)``.
        msa_profile: Full-MSA residue frequencies with shape ``(B, N, 72)``.
        template_mask: Template validity mask with shape ``(B, T)``.
        template_residue_type_ids: Canonical template residue IDs with shape ``(B, T, N)``.
        template_all_atom_positions: Template atom37 coordinates with shape
            ``(B, T, N, 37, 3)`` in angstroms.
        template_all_atom_mask: Template atom37 validity mask with shape
            ``(B, T, N, 37)``.
        msa_features: Optional realized clustered-MSA features with shape
            ``(B, M_clustered, N, 147)``.
        msa_mask: Optional clustered-MSA validity mask with shape
            ``(B, M_clustered, N)``.
        extra_msa_features: Optional extra-MSA features with shape
            ``(B, M_extra, N, 74)``.
        extra_msa_mask: Optional extra-MSA validity mask with shape
            ``(B, M_extra, N)``.
        bert_mask: Optional masked-MSA objective mask with shape
            ``(B, M_clustered, N)``.
        true_msa: Optional uncorrupted clustered-MSA token IDs with shape
            ``(B, M_clustered, N)``.
    """

    residue_type_ids: Tensor
    token_features: Tensor
    residue_index: Tensor
    residue_mask: Tensor
    chain_index: Tensor
    entity_index: Tensor
    symmetry_index: Tensor
    msa_tokens: Tensor = field(metadata={"ragged_dims": (0, 1)})
    msa_deletion_counts: Tensor = field(metadata={"ragged_dims": (0, 1)})
    msa_profile: Tensor = field()
    template_mask: Tensor = field()
    template_residue_type_ids: Tensor = field(metadata={"ragged_dims": (0, 1)})
    template_all_atom_positions: Tensor = field(metadata={"ragged_dims": (0, 1)})
    template_all_atom_mask: Tensor = field(metadata={"ragged_dims": (0, 1)})
    msa_features: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    msa_mask: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    extra_msa_features: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    extra_msa_mask: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    bert_mask: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    true_msa: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})


class AlphaFold2TemplateBatch(NamedTuple):
    r"""Template tensors shared by the pair and torsion embedding modules."""

    template_residue_type_ids: Tensor
    template_mask: Tensor
    template_all_atom_positions: Tensor
    template_all_atom_mask: Tensor
    template_torsion_angles_sin_cos: Tensor
    template_alternative_torsion_angles_sin_cos: Tensor
    template_torsion_angles_mask: Tensor

    @property
    def dtype(self) -> torch.dtype:
        return self.template_all_atom_positions.dtype


class AlphaFold2StructureModuleOutput(NamedTuple):
    r"""
    Output tensors from the AlphaFold 2 structure module.

    Attributes:
        final_atom_positions: Atom37 coordinates with shape ``(B, N, 37, 3)`` in
            angstroms.
        final_atom_mask: Atom37 validity mask with shape ``(B, N, 37)``.
        structure_module: Final single representation with shape ``(B, N, C)``.
        final_atom14_positions: Atom14 coordinates with shape ``(B, N, 14, 3)`` in
            angstroms.
        final_atom14_mask: Atom14 validity mask with shape ``(B, N, 14)``.
        final_affines: Final backbone frames with shape ``(B, N, 7)`` for
            monomer models or ``(B, N, 12)`` for multimer models.
        trajectory: Backbone-frame trajectory with shape ``(K, B, N, 7)`` for
            monomer models or ``(K, B, N, 12)`` for multimer models.
        atom14_positions: Atom14 coordinate trajectory with shape
            ``(K, B, N, 14, 3)``.
        sidechain_frames: Rigid-group frame trajectory with shape
            ``(K, B, N, 8, 4, 4)``.
        sidechain_angles: Normalized torsion angles with shape
            ``(K, B, N, 7, 2)``.
        sidechain_unnormalized_angles: Unnormalized torsion vectors with shape
            ``(K, B, N, 7, 2)``.
    """

    final_atom_positions: Tensor
    final_atom_mask: Tensor
    structure_module: Tensor
    final_atom14_positions: Tensor
    final_atom14_mask: Tensor
    final_affines: Tensor
    trajectory: Tensor
    atom14_positions: Tensor
    sidechain_frames: Tensor
    sidechain_angles: Tensor
    sidechain_unnormalized_angles: Tensor


_AlphaFold2FeatureInputT = TypeVar("_AlphaFold2FeatureInputT", bound=AlphaFold2Input | AlphaFold2MultimerInput)


class AlphaFold2Output(TensorCollection):
    r"""
    Differentiable predictions from one AlphaFold 2 forward pass.

    Attributes:
        single: Per-residue representation with shape ``(B, N, C_single)``.
        pair: Pair representation with shape ``(B, N, N, C_pair)``.
        frames: Backbone-frame trajectory with shape ``(B, K, N, 7)`` for
            monomer models or ``(B, K, N, 12)`` for multimer models.
        atom14_positions: Atom14 coordinate trajectory with shape
            ``(B, K, N, 14, 3)``.
        sidechain_frames: Rigid-group frame trajectory with shape
            ``(B, K, N, 8, 4, 4)``.
        final_atom_positions: Predicted atom37 coordinates with shape
            ``(B, N, 37, 3)`` in angstroms.
        final_atom_mask: Predicted atom37 validity mask with shape ``(B, N, 37)``.
        final_atom14_positions: Final atom14 coordinates with shape
            ``(B, N, 14, 3)`` in angstroms.
        final_atom14_mask: Final atom14 existence mask with shape
            ``(B, N, 14)``.
        sidechain_angles: Normalized torsion trajectory with shape
            ``(B, K, N, 7, 2)``.
        sidechain_unnormalized_angles: Unnormalized torsion vectors with shape
            ``(B, K, N, 7, 2)``.
        true_msa: Realized uncorrupted clustered-MSA tokens with shape
            ``(B, M, N)``, or ``None`` for precomputed MSA features.
        bert_mask: Realized masked-MSA objective mask with shape ``(B, M, N)``,
            or ``None`` for precomputed MSA features.
        distogram_logits: Distance-bin logits with shape ``(B, N, N, D)``.
        masked_msa_logits: Reconstruction logits with shape ``(B, M, N, len(TOKENS))`` in canonical token order.
            Unsupported classes have logits of ``-inf``. Multimer also excludes the mask class.
        plddt_logits: Per-residue pLDDT logits with shape ``(B, N, D_plddt)``.
        pae_logits: Optional predicted-aligned-error logits with shape
            ``(B, N, N, D_pae)``.
        resolved_logits: Atom37 resolved-state logits with shape ``(B, N, 37)``.
        num_recycles: Total number of recycling passes executed, including the
            unconditional final pass, with shape ``(B,)``.
    """

    single: Tensor
    pair: Tensor
    frames: Tensor
    atom14_positions: Tensor
    sidechain_frames: Tensor
    final_atom_positions: Tensor
    final_atom_mask: Tensor
    final_atom14_positions: Tensor
    final_atom14_mask: Tensor
    sidechain_angles: Tensor
    sidechain_unnormalized_angles: Tensor
    true_msa: OptionalTensor
    bert_mask: OptionalTensor
    distogram_logits: Tensor
    masked_msa_logits: Tensor
    plddt_logits: Tensor
    pae_logits: OptionalTensor
    resolved_logits: Tensor
    num_recycles: Tensor


@tensorclass
class AlphaFold2StructureTarget:
    r"""
    Ground-truth structural supervision aligned to an AlphaFold 2 residue axis.

    Attributes:
        atom14_positions: Target atom14 coordinates with shape ``(B, N, 14, 3)`` in angstroms.
        atom14_mask: Observed target atom14 mask with shape ``(B, N, 14)``.
        atom37_positions: Target atom37 coordinates with shape ``(B, N, 37, 3)`` in angstroms.
        atom37_mask: Observed target atom37 mask with shape ``(B, N, 37)``.
        residue_type_ids: Atom14/atom37 geometry table indices with shape ``(B, N)``.
        residue_mask: Valid-residue mask with shape ``(B, N)``.
        chain_index: Zero-based chain index per residue with shape ``(B, N)``.
        resolution: Optional crystallographic resolution in angstroms with shape ``(B,)``.
    """

    atom14_positions: Tensor = field(metadata={"ragged_dims": (0,)})
    atom14_mask: Tensor = field(metadata={"ragged_dims": (0,)})
    atom37_positions: Tensor = field(metadata={"ragged_dims": (0,)})
    atom37_mask: Tensor = field(metadata={"ragged_dims": (0,)})
    residue_type_ids: Tensor = field(metadata={"ragged_dims": (0,)})
    residue_mask: Tensor = field(metadata={"ragged_dims": (0,)})
    chain_index: Tensor = field(metadata={"ragged_dims": (0,)})
    resolution: Tensor | None = field(default=None, metadata={"ragged_dims": ()})
