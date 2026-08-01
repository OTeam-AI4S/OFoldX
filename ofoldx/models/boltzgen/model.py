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

r"""PyTorch BoltzGen model."""

from __future__ import annotations

import math
import operator
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from functools import partial
from typing import Literal, NamedTuple, TypeVar, cast

import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from tensordict import TensorClass, tensorclass
from torch import Tensor, nn

from ...data.atom import LocalAtomWindowInfo
from ...data.molecular import ComponentRef
from ...data.tokenization import STANDARD_AMINO_ACID_TOKENS, TOKEN_INDEX, TOKENS
from ...errors import RequestRef, fail
from ...functions import (
    grouped_softmax,
    indexed_sum,
    masked_knn,
    pair_mask_from_token_mask,
    pairwise_distance,
    weighted_mean,
)
from ...functions.atom.coordinates import gather_atoms_by_index, gather_observed_coordinates
from ...functions.backend import resolve_config_backend
from ...functions.batch import flatten_batch, repeat_batch
from ...functions.diffusion.edm import edm_loss_weight, lognormal_training_noise
from ...functions.diffusion.sampling import draw_normal, draw_normal_like
from ...functions.diffusion.schedule import beta_scale_schedule, karras_noise_schedule
from ...functions.embedding.position import generate_relative_position_features
from ...functions.geometry import (
    rotate_vectors,
    uniform_random_rotation,
    weighted_rigid_align,
)
from ...functions.msa import categorical_msa_projection
from ...metrics import (
    categorical_expectation,
    categorical_mean,
    chain_pair_ipsae,
    chain_pair_tm_scores,
    directional_ipsae,
    interface_confidence_weights,
    minimum_confidence_error,
    plddt_from_logits,
    predicted_tm_score,
    tm_bin_weights,
)
from ...modules.atom.encoders import (
    AtomPairEncoder,
    AtomToTokenEncoder,
    CoordinateAtomToTokenEncoder,
    TokenToAtomDecoder,
    TrunkToAtomConditioning,
)
from ...modules.atom.window import LocalAtomWindowing
from ...modules.attention import MultiheadAttention, PairBiasedSelfAttention, PerBlockPairBiasProjection
from ...modules.compilation import HomogeneousBlockRegions
from ...modules.diffusion.conditioning import PairwiseConditioning, SingleConditioning
from ...modules.diffusion.edm import EdmPreconditioner
from ...modules.dropout import StructuredDropout
from ...modules.embedding.contact import ContactConditioning
from ...modules.embedding.factorized import FactorizedPairLinear
from ...modules.embedding.position import RelativePositionEmbedder
from ...modules.embedding.radial import GaussianRadialBasis
from ...modules.feedforward import FeedForward, SwiGluFeedForward
from ...modules.head.confidence import token_confidence_logits
from ...modules.head.distogram import DistogramHead
from ...modules.msa import MsaPairBlock
from ...modules.normalization import LayerNorm
from ...modules.pair import LineDropoutTrianglePairUpdateBlock
from ...modules.pairformer import (
    FullPrecisionSinglePairformerBlock,
    PairformerStack,
    PostNormLineDropoutPairformerBlock,
)
from ...modules.transformer import (
    ConditionedTransformerEncoder,
    ConditionedTransformerEncoderBlock,
    PostNormConditionedTransformerEncoderBlock,
    PostNormQueryKeyNormConditionedTransformerEncoderBlock,
    QueryKeyNormConditionedTransformerEncoderBlock,
)
from ...modules.transition import ConditionedTransition, Transition, TripleProductConditionedTransition
from ..base import Model
from ..conditions import Endpoint, Hotspot, SymbolicBond
from ..processing import (
    project_model_categories,
    project_model_coordinates,
    project_model_features,
)
from ..tensors import OptionalTensor, TensorCollection
from .config import (
    BoltzGenConfidenceConfig,
    BoltzGenConfig,
    BoltzGenDenoiserConfig,
    BoltzGenInputEmbeddingsConfig,
    BoltzGenInverseFoldingConfig,
    BoltzGenMiniformerConfig,
    BoltzGenMiniformerResidueTypeConfig,
    BoltzGenResidueTypeConfig,
)

#: The 20 residues BoltzGen designs are the canonical protein classes ``A``--``Y``, in one contiguous block.
_CANONICALS_OFFSET = TOKEN_INDEX["A"]


NUM_CANONICAL_TOKENS = len(STANDARD_AMINO_ACID_TOKENS)


class _BoltzGenStructureModel(Model, ABC):
    r"""
    Own the common BoltzGen structure trunk, denoiser, sampler, and heads.

    Args:
        config: Model architecture and inference configuration.
    """

    config: BoltzGenConfig
    _miniformer = False
    _predict_residue_type = False

    def __init__(
        self,
        config: BoltzGenConfig | None = None,
    ) -> None:
        config = cast(BoltzGenConfig, self.config_class()) if config is None else config
        if type(config) is not self.config_class:
            fail("value_invalid", RequestRef("config", type(config).__name__), expected=self.config_class.__name__)
        super().__init__(config)
        single_size, pair_size = config.single_size, config.pair_size
        input_embeddings_config, trunk, denoiser_config = (
            config.input_embeddings,
            config.trunk,
            config.denoiser,
        )
        design = config.design

        self.input_embeddings = BoltzGenInputEmbeddings(
            single_size=single_size,
            atom_hidden_size=config.atom_hidden_size,
            atom_pair_hidden_size=config.atom_pair_hidden_size,
            atom_feature_size=config.atom_feature_size,
            num_query_atoms=denoiser_config.num_query_atoms,
            num_key_atoms=denoiser_config.num_key_atoms,
            num_atom_encoder_blocks=input_embeddings_config.num_atom_encoder_blocks,
            num_atom_encoder_attention_heads=input_embeddings_config.num_atom_encoder_attention_heads,
            num_method_types=input_embeddings_config.num_method_types,
            num_molecule_types=input_embeddings_config.num_molecule_types,
            num_binding_types=input_embeddings_config.num_binding_types,
            num_secondary_structure_types=input_embeddings_config.num_secondary_structure_types,
            add_method_conditioning=input_embeddings_config.add_method_conditioning,
            add_modified_flag=input_embeddings_config.add_modified_flag,
            add_cyclic_flag=input_embeddings_config.add_cyclic_flag,
            add_molecule_type_feature=input_embeddings_config.add_molecule_type_feature,
            add_binding_specification=input_embeddings_config.add_binding_specification,
            add_design_mask=input_embeddings_config.add_design_mask,
            add_secondary_structure_specification=input_embeddings_config.add_secondary_structure_specification,
            backend="auto",
        )

        self.single_init_projection = nn.Linear(single_size, single_size, bias=False)
        self.pair_left_projection = nn.Linear(single_size, pair_size, bias=False)
        self.pair_right_projection = nn.Linear(single_size, pair_size, bias=False)
        self.relative_position_embedder = RelativePositionEmbedder(config.relative_position_size, pair_size)
        self.token_bond_projection = nn.Linear(1, pair_size, bias=False)
        self.token_bond_type_embedding = nn.Embedding(config.num_bond_types, pair_size)
        self.contact_conditioning = ContactConditioning(
            pair_size,
            min_cutoff=config.min_conditioning_cutoff,
            max_cutoff=config.max_conditioning_cutoff,
            num_classes=config.num_contact_classes,
        )
        self.single_recycle_norm = LayerNorm(single_size)
        self.single_recycle_projection = nn.Linear(single_size, single_size, bias=False)
        self.pair_recycle_norm = LayerNorm(pair_size)
        self.pair_recycle_projection = nn.Linear(pair_size, pair_size, bias=False)

        # Token-distance conditioning precedes template conditioning in the released constructor.
        self.token_distance_embedder: BoltzGenTokenDistanceEmbedder | None = None
        if design.use_token_distance:
            if self._miniformer:
                self.token_distance_embedder = BoltzGenTokenDistanceEmbedder(
                    pair_size=pair_size,
                    token_distance_size=design.token_distance_size,
                    num_blocks=design.num_token_distance_blocks,
                    num_distogram_bins=config.template.num_distogram_bins,
                    min_distance=config.template.min_distance,
                    max_distance=config.template.max_distance,
                    num_distance_gaussians=design.num_distance_gaussians,
                    dropout=design.token_distance_dropout,
                    use_token_distance_features=design.use_token_distance_features,
                    pair_update_stack=partial(_mini_pair_stack, post_layer_norm=design.token_distance_post_layer_norm),
                    backend="auto",
                )
            else:
                self.token_distance_embedder = BoltzGenTokenDistanceEmbedder(
                    pair_size=pair_size,
                    token_distance_size=design.token_distance_size,
                    num_blocks=design.num_token_distance_blocks,
                    num_distogram_bins=config.template.num_distogram_bins,
                    min_distance=config.template.min_distance,
                    max_distance=config.template.max_distance,
                    num_distance_gaussians=design.num_distance_gaussians,
                    dropout=design.token_distance_dropout,
                    use_token_distance_features=design.use_token_distance_features,
                    pair_update_stack=partial(
                        _triangle_pair_stack,
                        triangle_attention_head_size=config.template.triangle_attention_head_size,
                        num_triangle_attention_heads=config.template.num_triangle_attention_heads,
                    ),
                    backend="auto",
                )

        self.template_embedder: BoltzGenTemplateEmbedder
        if self._miniformer:
            self.template_embedder = BoltzGenTemplateEmbedder(
                pair_size=pair_size,
                template_size=design.template_size,
                num_blocks=design.num_template_blocks,
                num_distogram_bins=config.template.num_distogram_bins,
                min_distance=config.template.min_distance,
                max_distance=config.template.max_distance,
                dropout=design.template_dropout,
                pair_update_stack=partial(_mini_pair_stack, post_layer_norm=design.template_post_layer_norm),
                backend="auto",
            )
        else:
            self.template_embedder = BoltzGenTemplateEmbedder(
                pair_size=pair_size,
                template_size=design.template_size,
                num_blocks=design.num_template_blocks,
                num_distogram_bins=config.template.num_distogram_bins,
                min_distance=config.template.min_distance,
                max_distance=config.template.max_distance,
                dropout=design.template_dropout,
                pair_update_stack=partial(
                    _triangle_pair_stack,
                    triangle_attention_head_size=config.template.triangle_attention_head_size,
                    num_triangle_attention_heads=config.template.num_triangle_attention_heads,
                ),
                backend="auto",
            )

        self.msa_trunk = (
            BoltzGenMsaTrunk(
                single_size=single_size,
                pair_size=pair_size,
                msa_size=trunk.msa_size,
                num_blocks=trunk.num_msa_blocks,
                use_paired_feature=trunk.use_paired_feature,
                outer_product_hidden_size=trunk.msa_outer_product_hidden_size,
                msa_dropout=trunk.msa_dropout,
                pair_dropout=trunk.msa_pair_dropout,
                num_msa_attention_heads=trunk.num_msa_attention_heads,
                msa_attention_head_size=trunk.msa_attention_head_size,
                triangle_attention_head_size=trunk.msa_triangle_attention_head_size,
                num_triangle_attention_heads=trunk.num_msa_triangle_attention_heads,
                backend="auto",
            )
            if not self._miniformer
            else BoltzGenMiniformerMsaTrunk(
                single_size=single_size,
                pair_size=pair_size,
                msa_size=trunk.msa_size,
                num_blocks=trunk.num_msa_blocks,
                use_paired_feature=trunk.use_paired_feature,
                outer_product_hidden_size=trunk.msa_outer_product_hidden_size,
                msa_dropout=trunk.msa_dropout,
                pair_dropout=trunk.msa_pair_dropout,
                num_msa_attention_heads=trunk.num_msa_attention_heads,
                msa_attention_head_size=trunk.msa_attention_head_size,
                backend="auto",
            )
        )
        self.trunk_stack = (
            BoltzGenMiniformerStack(
                num_blocks=trunk.num_pairformer_blocks,
                single_size=single_size,
                pair_size=pair_size,
                num_pair_attention_heads=trunk.num_pair_attention_heads,
                dropout=trunk.trunk_pair_dropout,
                post_layer_norm=trunk.post_layer_norm,
                use_single_to_pair=trunk.use_single_to_pair,
                backend="auto",
            )
            if self._miniformer
            else PairformerStack(
                num_blocks=trunk.num_pairformer_blocks,
                single_size=single_size,
                pair_size=pair_size,
                triangle_attention_head_size=trunk.trunk_triangle_attention_head_size,
                num_triangle_attention_heads=trunk.num_trunk_triangle_attention_heads,
                num_pair_attention_heads=trunk.num_pair_attention_heads,
                dropout=trunk.trunk_pair_dropout,
                checkpoint_group_size=trunk.checkpoint_group_size,
                block=(
                    PostNormLineDropoutPairformerBlock if trunk.post_layer_norm else FullPrecisionSinglePairformerBlock
                ),
                backend="auto",
            )
        )
        self.distogram_head = DistogramHead(pair_size=pair_size, num_bins=config.num_distogram_bins)

        self.denoiser_conditioning = AtomDenoiserConditioning(
            single_size=single_size,
            pair_size=pair_size,
            atom_hidden_size=denoiser_config.atom_hidden_size,
            atom_pair_hidden_size=denoiser_config.atom_pair_hidden_size,
            atom_feature_size=config.atom_feature_size,
            num_query_atoms=denoiser_config.num_query_atoms,
            num_key_atoms=denoiser_config.num_key_atoms,
            num_atom_encoder_blocks=denoiser_config.num_atom_encoder_blocks,
            num_atom_encoder_attention_heads=denoiser_config.num_atom_attention_heads,
            num_atom_decoder_blocks=denoiser_config.num_atom_decoder_blocks,
            num_atom_decoder_attention_heads=denoiser_config.num_atom_attention_heads,
            num_token_encoder_blocks=denoiser_config.num_token_encoder_blocks,
            num_token_encoder_attention_heads=denoiser_config.num_token_encoder_attention_heads,
            num_conditioning_transitions=denoiser_config.num_conditioning_transitions,
            atom_feature_bias=True,
            backend="auto",
        )
        denoiser_type = (
            BoltzGenResidueTypeCoordinateDenoiser if self._predict_residue_type else BoltzGenCoordinateDenoiser
        )
        denoiser = denoiser_type(
            single_size=single_size,
            atom_hidden_size=denoiser_config.atom_hidden_size,
            token_hidden_size=denoiser_config.token_hidden_size,
            fourier_embedding_size=config.fourier_embedding_size,
            num_atom_encoder_blocks=denoiser_config.num_atom_encoder_blocks,
            num_atom_encoder_attention_heads=denoiser_config.num_atom_attention_heads,
            num_token_encoder_blocks=denoiser_config.num_token_encoder_blocks,
            num_token_encoder_attention_heads=denoiser_config.num_token_encoder_attention_heads,
            num_atom_decoder_blocks=denoiser_config.num_atom_decoder_blocks,
            num_atom_decoder_attention_heads=denoiser_config.num_atom_attention_heads,
            num_conditioning_transitions=denoiser_config.num_conditioning_transitions,
            post_layer_norm=denoiser_config.post_layer_norm,
            use_qk_norm=denoiser_config.use_qk_norm,
            num_coordinate_gaussians=denoiser_config.num_coordinate_gaussians,
            backend="auto",
        )
        self.coordinate_diffusion = BoltzGenCoordinateDiffusion(
            denoiser,
            config,
            sigma_data=denoiser_config.sigma_data,
            align_reverse_diffusion=denoiser_config.align_reverse_diffusion,
        )
        self.b_factor_head = nn.Linear(single_size, config.num_distogram_bins)
        self.post_init()

    def initialize_parameters(self) -> None:
        r"""Apply the BoltzGen residual-update initialization."""
        nn.init.zeros_(self.single_recycle_projection.weight)
        nn.init.zeros_(self.pair_recycle_projection.weight)
        _zero_initialize_boltzgen_updates(self)

    @abstractmethod
    def forward(
        self,
        input: BoltzGenInput,
        target: BoltzGenStructureTarget,
        *,
        num_samples: int = 1,
        sample_chunk_size: int | None = None,
        synchronize_noise_levels: bool = False,
        coordinate_augmentation: bool = True,
        augmentation_translation_scale: float = 1.0,
        noise_log_mean: float = -1.2,
        noise_log_std: float = 1.5,
        num_recycles: int | None = None,
        generator: torch.Generator | None = None,
    ) -> BoltzGenOutput:
        r"""Denoise a canonical structure target and predict token-pair distances."""
        ...

    def _run_trunk(
        self,
        input: BoltzGenInput,
        *,
        num_recycles: int | None = None,
    ) -> BoltzGenTrunkOutput:
        r"""Embed the inputs and run the recycling trunk."""
        num_recycles = operator.index(self.config.num_recycles if num_recycles is None else num_recycles)
        if num_recycles < 1:
            fail("value_invalid", RequestRef("num_recycles", str(num_recycles)))
        single_inputs, single_init, pair_init, relative_position_encoding = self._initial_representations(input)
        token_mask = input.token_mask
        pair_mask = pair_mask_from_token_mask(token_mask, backend=self.backend)

        single = torch.zeros_like(single_init)
        pair = torch.zeros_like(pair_init)
        for cycle in range(num_recycles):
            grad_enabled = torch.is_grad_enabled() and cycle == num_recycles - 1
            with torch.set_grad_enabled(grad_enabled):
                single = single_init + self.single_recycle_projection(self.single_recycle_norm(single))
                pair = pair_init + self.pair_recycle_projection(self.pair_recycle_norm(pair))
                if self.token_distance_embedder is not None:
                    pair = pair + self.token_distance_embedder(
                        pair,
                        input,
                        relative_position_encoding,
                        pair_mask=pair_mask,
                    )
                if input.template_residue_type_features is not None:
                    pair = pair + self.template_embedder(pair, input, pair_mask=pair_mask)
                if input.msa_tokens is not None:
                    pair = pair + self.msa_trunk(
                        pair,
                        single_inputs,
                        msa_tokens=input.msa_tokens,
                        has_deletion=input.has_deletion,
                        deletion_value=input.deletion_value,
                        is_paired=input.msa_paired,
                        msa_mask=input.msa_mask,
                        token_mask=token_mask,
                        pair_mask=pair_mask,
                    )
                single, pair = self.trunk_stack(single, pair, pair_mask=pair_mask)
        return BoltzGenTrunkOutput(
            single_inputs=single_inputs,
            single=single,
            pair=pair,
            distogram_logits=self.distogram_head(pair),
            relative_position_encoding=relative_position_encoding,
        )

    def _initial_representations(self, input: BoltzGenInput) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        r"""Build the initial token and pair representations."""
        single_inputs = self.input_embeddings(
            atom_features=input.atom_features,
            reference_positions=input.reference_positions,
            atom_mask=input.atom_mask,
            reference_space_id=input.reference_space_id,
            atom_to_token=input.atom_to_token,
            residue_type_features=input.residue_type_features,
            msa_profile=input.msa_profile,
            deletion_mean=input.deletion_mean,
            method_feature=input.method_feature,
            modified=input.modified,
            cyclic_period=input.cyclic_period,
            molecule_type=input.molecule_type,
            binding_type=input.binding_type,
            design_mask=input.design_mask,
            secondary_structure_type=input.secondary_structure_type,
        )

        single_init = self.single_init_projection(single_inputs)
        pair_init = self.pair_left_projection(single_inputs).unsqueeze(-2)
        pair_init = pair_init + self.pair_right_projection(single_inputs).unsqueeze(-3)

        relative_features = generate_relative_position_features(
            residue_index=input.residue_index,
            chain_index=input.chain_index,
            entity_index=input.entity_index,
            symmetry_index=input.symmetry_index,
            token_index=input.token_index,
            cyclic_period=input.cyclic_period,
            max_relative_residue=self.config.max_relative_residue,
            max_relative_chain=self.config.max_relative_chain,
            dtype=single_init.dtype,
        )
        relative_position_encoding = self.relative_position_embedder(relative_features)
        pair_init = pair_init + relative_position_encoding
        pair_init = pair_init + self.token_bond_projection(input.token_bonds.to(pair_init.dtype))
        pair_init = pair_init + self.token_bond_type_embedding(input.type_bonds.long())
        pair_init = pair_init + self.contact_conditioning(
            input.contact_conditioning.to(pair_init.dtype), input.contact_threshold.to(pair_init.dtype)
        )
        return single_inputs, single_init, pair_init, relative_position_encoding

    def _sample_coordinates(
        self,
        input: BoltzGenInput,
        *,
        num_samples: int = 1,
        num_recycles: int | None = None,
        num_sampling_steps: int | None = None,
        sample_chunk_size: int | None = None,
        step_scale: float | Tensor | None = None,
        noise_scale: float | Tensor | None = None,
        step_scale_schedule: Tensor | None = None,
        noise_scale_schedule: Tensor | None = None,
        return_trajectory: bool = False,
        generator: torch.Generator | None = None,
    ) -> BoltzGenSamplingOutput | BoltzGenResidueTypeSamplingOutput:
        r"""Sample atom coordinates with the reverse-diffusion sampler."""
        input = project_boltzgen_input(input, dtype=self.single_init_projection.weight.dtype)
        representations = self._run_trunk(input, num_recycles=num_recycles)
        with torch.autocast(device_type=input.reference_positions.device.type, enabled=False):
            denoiser_representations, conditioning = self._prepare_denoiser_inputs(representations, input)
            coordinates, residue_type_logits, coordinate_trajectory, denoised_coordinate_trajectory = (
                self.coordinate_diffusion._sample(
                    input.atom_mask,
                    reference_positions=input.reference_positions,
                    num_samples=num_samples,
                    num_sampling_steps=num_sampling_steps,
                    sample_chunk_size=sample_chunk_size,
                    step_scale=step_scale,
                    noise_scale=noise_scale,
                    step_scale_schedule=step_scale_schedule,
                    noise_scale_schedule=noise_scale_schedule,
                    return_trajectory=return_trajectory,
                    generator=generator,
                    single_inputs=denoiser_representations.single_inputs,
                    single_trunk=denoiser_representations.single,
                    conditioning=conditioning,
                    atom_to_token=input.atom_to_token,
                    token_mask=input.token_mask,
                )
            )
        batch_size = representations.single.shape[0]
        values = {
            "single": representations.single,
            "pair": representations.pair,
            "coordinates": coordinates,
            "distogram_logits": representations.distogram_logits,
            "b_factor_logits": self.b_factor_head(representations.single),
            **({"coordinate_trajectory": coordinate_trajectory} if coordinate_trajectory is not None else {}),
            **(
                {"denoised_coordinate_trajectory": denoised_coordinate_trajectory}
                if denoised_coordinate_trajectory is not None
                else {}
            ),  # type: ignore[arg-type]
            "batch_size": [batch_size],
        }
        if residue_type_logits is not None:
            return BoltzGenResidueTypeSamplingOutput(
                **values,
                residue_type_logits=residue_type_logits,
            )
        return BoltzGenSamplingOutput(
            **values,
        )

    def _prepare_denoiser_inputs(
        self,
        representations: BoltzGenTrunkOutput,
        input: BoltzGenInput,
    ) -> tuple[BoltzGenTrunkOutput, AtomDenoiserContext]:
        r"""Align trunk representations to the denoiser parameter dtype and precompute conditioning."""
        denoiser_dtype = self.denoiser_conditioning.atom_feature_projection.weight.dtype
        denoiser_representations = BoltzGenTrunkOutput(
            single_inputs=representations.single_inputs.to(dtype=denoiser_dtype),
            single=representations.single.to(dtype=denoiser_dtype),
            pair=representations.pair.to(dtype=denoiser_dtype),
            distogram_logits=representations.distogram_logits,
            relative_position_encoding=representations.relative_position_encoding.to(dtype=denoiser_dtype),
        )
        return denoiser_representations, self._build_denoiser_conditioning(denoiser_representations, input)

    def _build_denoiser_conditioning(
        self,
        representations: BoltzGenTrunkOutput,
        input: BoltzGenInput,
    ) -> AtomDenoiserContext:
        r"""Precompute trunk-conditioned features for the coordinate denoiser."""
        return self.denoiser_conditioning(
            representations.single,
            representations.pair,
            representations.relative_position_encoding,
            atom_features=input.atom_features,
            reference_positions=input.reference_positions,
            atom_mask=input.atom_mask,
            reference_space_id=input.reference_space_id,
            atom_to_token=input.atom_to_token,
        )


class _BoltzGenDenoisingModel(_BoltzGenStructureModel):
    r"""
    Generate conditioned biomolecular structures with BoltzGen.

    Accepts [`BoltzGenInput`][ofoldx.models.boltzgen.model.BoltzGenInput] and returns
    [`BoltzGenOutput`][ofoldx.models.boltzgen.model.BoltzGenOutput].
    """

    def _denoise_training(
        self,
        input: BoltzGenInput,
        target: BoltzGenStructureTarget,
        *,
        num_samples: int = 1,
        sample_chunk_size: int | None = None,
        synchronize_noise_levels: bool = False,
        coordinate_augmentation: bool = True,
        augmentation_translation_scale: float = 1.0,
        noise_log_mean: float = -1.2,
        noise_log_std: float = 1.5,
        num_recycles: int | None = None,
        generator: torch.Generator | None = None,
    ) -> BoltzGenTrainingOutput:
        r"""Run stochastic denoising samples for structure training."""
        num_samples = operator.index(num_samples)
        if num_samples < 1:
            fail("value_invalid", RequestRef("num_samples", str(num_samples)))
        if sample_chunk_size is None:
            sample_chunk_size = num_samples
        else:
            sample_chunk_size = operator.index(sample_chunk_size)
            if sample_chunk_size < 1:
                fail("value_invalid", RequestRef("sample_chunk_size", str(sample_chunk_size)))
            sample_chunk_size = min(sample_chunk_size, num_samples)
        input = project_boltzgen_input(input, dtype=self.single_init_projection.weight.dtype)
        representations = self._run_trunk(input, num_recycles=num_recycles)
        conditioning = self._build_denoiser_conditioning(representations, input)
        conformers = target.coordinates.shape[1]
        model_index = target.coordinate_atom_index[:, None, :].expand(-1, conformers, -1)
        model_mask = input.atom_mask.bool()[:, None, :].expand_as(model_index)
        target_coordinates, target_atom_mask = gather_observed_coordinates(
            target.coordinates,
            target.coordinate_mask[:, None, :].expand_as(target.coordinates[..., 0]),
            model_index,
            model_mask,
        )
        target_coordinates = project_model_coordinates(
            target_coordinates,
            target_atom_mask,
            dtype=self.coordinate_diffusion.denoiser.single_to_token_projection.weight.dtype,
            feature="BoltzGen training coordinates",
        )
        (
            denoised_coordinates,
            augmented_target_coordinates,
            noise_level,
            residue_type_logits,
        ) = self.coordinate_diffusion.denoise_training(
            target_coordinates,
            input.atom_mask,
            num_samples=num_samples,
            sample_chunk_size=sample_chunk_size,
            synchronize_noise_levels=synchronize_noise_levels,
            coordinate_augmentation=coordinate_augmentation,
            augmentation_translation_scale=augmentation_translation_scale,
            noise_log_mean=noise_log_mean,
            noise_log_std=noise_log_std,
            single_inputs=representations.single_inputs,
            single_trunk=representations.single,
            conditioning=conditioning,
            atom_to_token=input.atom_to_token,
            token_mask=input.token_mask,
            generator=generator,
        )
        return BoltzGenTrainingOutput(
            single=representations.single,
            pair=representations.pair,
            coordinates=denoised_coordinates,
            distogram_logits=representations.distogram_logits,
            b_factor_logits=self.b_factor_head(representations.single),
            augmented_target_coordinates=augmented_target_coordinates,
            noise_level=noise_level,
            residue_type_logits=residue_type_logits,
        )


class BoltzGenModel(_BoltzGenDenoisingModel):
    r"""
    Generate conditioned structures with the full Pairformer BoltzGen architecture.

    Args:
        config: Model architecture and inference configuration.

    Examples:
        >>> import torch
        >>> from ofoldx.models.boltzgen import BoltzGenConfig, BoltzGenModel
        >>> with torch.device("meta"):
        ...     model = BoltzGenModel(BoltzGenConfig())
        >>> model.training
        True
    """

    config_class = BoltzGenConfig
    config: BoltzGenConfig

    def forward(
        self,
        input: BoltzGenInput,
        target: BoltzGenStructureTarget,
        *,
        num_samples: int = 1,
        sample_chunk_size: int | None = None,
        synchronize_noise_levels: bool = False,
        coordinate_augmentation: bool = True,
        augmentation_translation_scale: float = 1.0,
        noise_log_mean: float = -1.2,
        noise_log_std: float = 1.5,
        num_recycles: int | None = None,
        generator: torch.Generator | None = None,
    ) -> BoltzGenOutput:
        r"""
        Denoise a canonical structure target and predict token-pair distances.

        Args:
            input: Model-visible structure and evidence features.
            target: Complete pre-crop structure truth.
            num_samples: Number ``S`` of independently corrupted copies per input.
            sample_chunk_size: Maximum samples per input evaluated by one
                denoiser call. ``None`` evaluates all samples together.
            synchronize_noise_levels: Whether samples from one example share sigma.
            coordinate_augmentation: Whether to apply random rigid augmentation.
            augmentation_translation_scale: Standard deviation of augmentation translations in angstroms.
            noise_log_mean: Mean of the log-normal noise distribution.
            noise_log_std: Standard deviation of the log-normal noise distribution.
            num_recycles: Number of trunk passes, including the initial pass. ``None`` uses the configured value.
            generator: Optional generator for log-normal noise levels, rigid augmentation, and Gaussian
                coordinate noise.

        Returns:
            Trunk single and pair representations, denoised and augmented target coordinates, noise levels,
                distogram logits, and B-factor logits.
        """
        output = self._denoise_training(
            input,
            target,
            num_samples=num_samples,
            sample_chunk_size=sample_chunk_size,
            synchronize_noise_levels=synchronize_noise_levels,
            coordinate_augmentation=coordinate_augmentation,
            augmentation_translation_scale=augmentation_translation_scale,
            noise_log_mean=noise_log_mean,
            noise_log_std=noise_log_std,
            num_recycles=num_recycles,
            generator=generator,
        )
        return BoltzGenOutput(
            single=output.single,
            pair=output.pair,
            coordinates=output.coordinates,
            distogram_logits=output.distogram_logits,
            b_factor_logits=output.b_factor_logits,
            augmented_target_coordinates=output.augmented_target_coordinates,
            noise_level=output.noise_level,
            batch_size=[output.coordinates.shape[0]],
        )

    @torch.no_grad()
    def sample(
        self,
        input: BoltzGenInput,
        *,
        num_samples: int = 1,
        num_recycles: int | None = None,
        num_sampling_steps: int | None = None,
        sample_chunk_size: int | None = None,
        step_scale: float | Tensor | None = None,
        noise_scale: float | Tensor | None = None,
        step_scale_schedule: Tensor | None = None,
        noise_scale_schedule: Tensor | None = None,
        return_trajectory: bool = False,
        generator: torch.Generator | None = None,
    ) -> BoltzGenSamplingOutput:
        r"""
        Sample atom coordinates with explicit sample axes.

        Args:
            input: Model-visible structure and evidence features.
            num_samples: Number of coordinate samples. Defaults to one.
            num_recycles: Number of trunk passes, including the initial pass. ``None`` uses the configured value.
            num_sampling_steps: Number of diffusion transitions. ``None`` uses the configured value.
            sample_chunk_size: Maximum samples per input evaluated by one denoiser call.
            step_scale: Optional scalar or per-sample scale on each reverse-diffusion Euler update.
            noise_scale: Optional scalar or per-sample scale of injected noise.
            step_scale_schedule: Per-transition step scales. Overrides ``step_scale``.
            noise_scale_schedule: Per-transition noise scales. Overrides ``noise_scale``.
            return_trajectory: Whether to retain the current and denoised coordinate trajectories.
            generator: Optional generator for coordinate sampling.

        Returns:
            Trunk single and pair representations, sampled atom coordinates, distogram logits, B-factor logits,
                and optional coordinate trajectories.
        """
        return cast(
            BoltzGenSamplingOutput,
            self._sample_coordinates(
                input,
                num_samples=num_samples,
                num_recycles=num_recycles,
                num_sampling_steps=num_sampling_steps,
                sample_chunk_size=sample_chunk_size,
                step_scale=step_scale,
                noise_scale=noise_scale,
                step_scale_schedule=step_scale_schedule,
                noise_scale_schedule=noise_scale_schedule,
                return_trajectory=return_trajectory,
                generator=generator,
            ),
        )


class BoltzGenResidueTypeModel(_BoltzGenDenoisingModel):
    r"""Generate structures and residue-type logits with the full Pairformer architecture."""

    config_class = BoltzGenResidueTypeConfig
    config: BoltzGenResidueTypeConfig
    _predict_residue_type = True

    def forward(
        self,
        input: BoltzGenInput,
        target: BoltzGenStructureTarget,
        *,
        num_samples: int = 1,
        sample_chunk_size: int | None = None,
        synchronize_noise_levels: bool = False,
        coordinate_augmentation: bool = True,
        augmentation_translation_scale: float = 1.0,
        noise_log_mean: float = -1.2,
        noise_log_std: float = 1.5,
        num_recycles: int | None = None,
        generator: torch.Generator | None = None,
    ) -> BoltzGenResidueTypeOutput:
        r"""
        Denoise a canonical structure target and predict token-pair distances.

        Args:
            input: Model-visible structure and evidence features.
            target: Complete pre-crop structure truth.
            num_samples: Number ``S`` of independently corrupted copies per input.
            sample_chunk_size: Maximum samples per input evaluated by one
                denoiser call. ``None`` evaluates all samples together.
            synchronize_noise_levels: Whether samples from one example share sigma.
            coordinate_augmentation: Whether to apply random rigid augmentation.
            augmentation_translation_scale: Standard deviation of augmentation translations in angstroms.
            noise_log_mean: Mean of the log-normal noise distribution.
            noise_log_std: Standard deviation of the log-normal noise distribution.
            num_recycles: Number of trunk passes, including the initial pass. ``None`` uses the configured value.
            generator: Optional generator for log-normal noise levels, rigid augmentation, and Gaussian
                coordinate noise.

        Returns:
            Trunk single and pair representations, denoised and augmented target coordinates, noise levels,
                distogram logits, B-factor logits, and residue-type logits.
        """
        output = self._denoise_training(
            input,
            target,
            num_samples=num_samples,
            sample_chunk_size=sample_chunk_size,
            synchronize_noise_levels=synchronize_noise_levels,
            coordinate_augmentation=coordinate_augmentation,
            augmentation_translation_scale=augmentation_translation_scale,
            noise_log_mean=noise_log_mean,
            noise_log_std=noise_log_std,
            num_recycles=num_recycles,
            generator=generator,
        )
        return BoltzGenResidueTypeOutput(
            single=output.single,
            pair=output.pair,
            coordinates=output.coordinates,
            distogram_logits=output.distogram_logits,
            b_factor_logits=output.b_factor_logits,
            augmented_target_coordinates=output.augmented_target_coordinates,
            noise_level=output.noise_level,
            residue_type_logits=cast(Tensor, output.residue_type_logits),
            batch_size=[output.coordinates.shape[0]],
        )

    @torch.no_grad()
    def sample(
        self,
        input: BoltzGenInput,
        *,
        num_samples: int = 1,
        num_recycles: int | None = None,
        num_sampling_steps: int | None = None,
        sample_chunk_size: int | None = None,
        step_scale: float | Tensor | None = None,
        noise_scale: float | Tensor | None = None,
        step_scale_schedule: Tensor | None = None,
        noise_scale_schedule: Tensor | None = None,
        return_trajectory: bool = False,
        generator: torch.Generator | None = None,
    ) -> BoltzGenResidueTypeSamplingOutput:
        r"""
        Sample atom coordinates with explicit sample axes.

        Args:
            input: Model-visible structure and evidence features.
            num_samples: Number of coordinate samples. Defaults to one.
            num_recycles: Number of trunk passes, including the initial pass. ``None`` uses the configured value.
            num_sampling_steps: Number of diffusion transitions. ``None`` uses the configured value.
            sample_chunk_size: Maximum samples per input evaluated by one denoiser call.
            step_scale: Optional scalar or per-sample scale on each reverse-diffusion Euler update.
            noise_scale: Optional scalar or per-sample scale of injected noise.
            step_scale_schedule: Per-transition step scales. Overrides ``step_scale``.
            noise_scale_schedule: Per-transition noise scales. Overrides ``noise_scale``.
            return_trajectory: Whether to retain the current and denoised coordinate trajectories.
            generator: Optional generator for coordinate sampling.

        Returns:
            Trunk single and pair representations, sampled atom coordinates, distogram logits, B-factor logits,
                optional coordinate trajectories, and residue-type logits.
        """
        return cast(
            BoltzGenResidueTypeSamplingOutput,
            self._sample_coordinates(
                input,
                num_samples=num_samples,
                num_recycles=num_recycles,
                num_sampling_steps=num_sampling_steps,
                sample_chunk_size=sample_chunk_size,
                step_scale=step_scale,
                noise_scale=noise_scale,
                step_scale_schedule=step_scale_schedule,
                noise_scale_schedule=noise_scale_schedule,
                return_trajectory=return_trajectory,
                generator=generator,
            ),
        )


class BoltzGenMiniformerModel(BoltzGenModel):
    r"""Generate conditioned structures with the reduced Miniformer architecture."""

    config_class = BoltzGenMiniformerConfig
    config: BoltzGenMiniformerConfig
    _miniformer = True


class BoltzGenMiniformerResidueTypeModel(BoltzGenResidueTypeModel):
    r"""Generate structures and residue-type logits with the reduced Miniformer architecture."""

    config_class = BoltzGenMiniformerResidueTypeConfig
    config: BoltzGenMiniformerResidueTypeConfig
    _miniformer = True
    _predict_residue_type = True


class BoltzGenConfidenceModel(BoltzGenModel):
    r"""
    Score explicit or newly sampled structures with the BoltzGen confidence equation.

    The model owns the ordinary BoltzGen structure trunk and sampler plus the
    independently parameterized confidence head. Training ``forward`` follows the
    standard structure-denoising contract; ``confidence`` consumes explicit
    ``(B, S, A, 3)`` coordinates; and ``sample`` samples and optionally scores
    from one shared trunk execution.
    """

    config_class = BoltzGenConfidenceConfig
    config: BoltzGenConfidenceConfig

    def __init__(self, config: BoltzGenConfidenceConfig | None = None) -> None:
        config = self.config_class() if config is None else config
        super().__init__(config)
        confidence = config.confidence
        self.confidence_head = BoltzGenConfidenceHead(
            single_size=config.single_size,
            pair_size=config.pair_size,
            num_blocks=confidence.num_pairformer_blocks,
            num_pair_attention_heads=confidence.num_pair_attention_heads,
            triangle_attention_head_size=confidence.triangle_attention_head_size,
            num_triangle_attention_heads=confidence.num_triangle_attention_heads,
            pair_dropout=confidence.pair_dropout,
            post_layer_norm=confidence.post_layer_norm,
            num_distogram_bins=confidence.num_distogram_bins,
            max_distance=confidence.max_distance,
            token_level_confidence=confidence.token_level_confidence,
            add_single_input=confidence.add_single_input,
            add_single_to_pair_product=confidence.add_single_to_pair_product,
            use_separate_heads=confidence.use_separate_heads,
            num_plddt_bins=confidence.num_plddt_bins,
            num_pae_bins=confidence.num_pae_bins,
            num_pde_bins=confidence.num_pde_bins,
            return_latent_features=confidence.return_latent_features,
            checkpoint_group_size=confidence.checkpoint_group_size,
            backend="auto",
        )
        self.post_init()

    def initialize_parameters(self) -> None:
        r"""Apply the BoltzGen residual-update initialization."""
        super().initialize_parameters()
        if hasattr(self, "confidence_head"):
            _zero_initialize_boltzgen_updates(self.confidence_head)

    @torch.no_grad()
    def sample(
        self,
        input: BoltzGenInput,
        *,
        num_samples: int = 1,
        num_recycles: int | None = None,
        num_sampling_steps: int | None = None,
        sample_chunk_size: int | None = None,
        step_scale: float | Tensor | None = None,
        noise_scale: float | Tensor | None = None,
        step_scale_schedule: Tensor | None = None,
        noise_scale_schedule: Tensor | None = None,
        compute_confidence: bool = True,
        return_trajectory: bool = False,
        generator: torch.Generator | None = None,
    ) -> BoltzGenSamplingOutput:
        r"""
        Sample atom coordinates and optionally evaluate confidence from the same trunk pass.

        Args:
            input: Model-visible structure and evidence features.
            num_samples: Number of coordinate samples. Defaults to one.
            num_recycles: Number of trunk passes, including the initial pass. ``None`` uses the configured value.
            num_sampling_steps: Number of diffusion transitions. ``None`` uses the configured value.
            sample_chunk_size: Maximum samples per input evaluated by one denoiser call.
            step_scale: Optional scalar or per-sample scale on each reverse-diffusion Euler update.
            noise_scale: Optional scalar or per-sample scale of injected noise.
            step_scale_schedule: Per-transition step scales. Overrides ``step_scale``.
            noise_scale_schedule: Per-transition noise scales. Overrides ``noise_scale``.
            compute_confidence: Whether to run the confidence head on the sampled coordinates.
            return_trajectory: Whether to retain the current and denoised coordinate trajectories.
            generator: Optional generator for coordinate sampling.

        Returns:
            Trunk single and pair representations, sampled atom coordinates, distogram logits, B-factor logits,
                optional confidence predictions, and optional coordinate trajectories.
        """
        input = project_boltzgen_input(input, dtype=self.single_init_projection.weight.dtype)
        representations = self._run_trunk(input, num_recycles=num_recycles)
        with torch.autocast(device_type=input.reference_positions.device.type, enabled=False):
            denoiser_representations, conditioning = self._prepare_denoiser_inputs(representations, input)
            coordinates, _, coordinate_trajectory, denoised_coordinate_trajectory = self.coordinate_diffusion._sample(
                input.atom_mask,
                reference_positions=input.reference_positions,
                num_samples=num_samples,
                num_sampling_steps=num_sampling_steps,
                sample_chunk_size=sample_chunk_size,
                step_scale=step_scale,
                noise_scale=noise_scale,
                step_scale_schedule=step_scale_schedule,
                noise_scale_schedule=noise_scale_schedule,
                return_trajectory=return_trajectory,
                generator=generator,
                single_inputs=denoiser_representations.single_inputs,
                single_trunk=denoiser_representations.single,
                conditioning=conditioning,
                atom_to_token=input.atom_to_token,
                token_mask=input.token_mask,
            )
        batch_size = representations.single.shape[0]
        b_factor_logits = self.b_factor_head(representations.single)
        confidence_fields: dict[str, Tensor] = {}
        if compute_confidence:
            scored = self._confidence_from_representations(representations, input, coordinates)
            confidence_fields = {name: value for name in scored.keys() if (value := getattr(scored, name)) is not None}
        coordinate_fields = (
            {"coordinate_trajectory": coordinate_trajectory} if coordinate_trajectory is not None else {}
        )
        denoised_coordinate_fields = (
            {"denoised_coordinate_trajectory": denoised_coordinate_trajectory}
            if denoised_coordinate_trajectory is not None
            else {}
        )
        return BoltzGenSamplingOutput(
            single=representations.single,
            pair=representations.pair,
            coordinates=coordinates,
            distogram_logits=representations.distogram_logits,
            b_factor_logits=b_factor_logits,
            **confidence_fields,  # type: ignore[arg-type]
            **coordinate_fields,  # type: ignore[arg-type]
            **denoised_coordinate_fields,  # type: ignore[arg-type]
            batch_size=[batch_size],
        )

    def confidence(
        self,
        input: BoltzGenInput,
        coordinates: Tensor,
        *,
        num_recycles: int | None = None,
    ) -> BoltzGenConfidenceOutput:
        r"""
        Return raw confidence predictions with explicit sample axes.

        Args:
            input: Model-visible structure and evidence features.
            coordinates: Atom coordinates with shape ``(B, S, A, 3)``.
            num_recycles: Number of trunk passes, including the initial pass. ``None`` uses the configured value.

        Returns:
            [`BoltzGenConfidenceOutput`][] with confidence logits and derived confidence values.
        """
        input = project_boltzgen_input(input, dtype=self.single_init_projection.weight.dtype)
        representations = self._run_trunk(input, num_recycles=num_recycles)
        return self._confidence_from_representations(representations, input, coordinates)

    def _confidence_from_representations(
        self,
        representations: BoltzGenTrunkOutput,
        input: BoltzGenInput,
        coordinates: Tensor,
    ) -> BoltzGenConfidenceOutput:
        r"""Evaluate the confidence head from precomputed trunk representations."""
        return self.confidence_head(
            representations.single_inputs.detach(),
            representations.single.detach(),
            representations.pair.detach(),
            coordinates.detach(),
            input=input,
            predicted_distogram_logits=representations.distogram_logits.detach(),
        )


class BoltzGenInverseFoldingModel(Model):
    r"""
    Design sequences for fixed biomolecular structures with BoltzGen.

    ``forward`` accepts [`BoltzGenInverseFoldingInput`][] and returns [`BoltzGenInverseFoldingOutput`][].
    [`BoltzGenInverseFoldingPipeline`][ofoldx.models.boltzgen.BoltzGenInverseFoldingPipeline] prepares inputs and
    decodes predictions into public results.

    Args:
        config: Model architecture and inference configuration.
    """

    config_class = BoltzGenInverseFoldingConfig
    config: BoltzGenInverseFoldingConfig

    def __init__(self, config: BoltzGenInverseFoldingConfig | None = None) -> None:
        config = self.config_class() if config is None else config
        super().__init__(config)
        inverse_folding = config.inverse_folding
        self.input_embeddings = BoltzGenInputEmbeddings(
            single_size=config.single_size,
            atom_hidden_size=config.atom_hidden_size,
            atom_pair_hidden_size=config.atom_pair_hidden_size,
            atom_feature_size=config.atom_feature_size,
            num_query_atoms=inverse_folding.num_query_atoms,
            num_key_atoms=inverse_folding.num_key_atoms,
            num_atom_encoder_blocks=inverse_folding.num_atom_encoder_blocks,
            num_atom_encoder_attention_heads=inverse_folding.num_atom_encoder_attention_heads,
            num_method_types=config.input_embeddings.num_method_types,
            num_molecule_types=config.input_embeddings.num_molecule_types,
            add_method_conditioning=config.input_embeddings.add_method_conditioning,
            add_modified_flag=config.input_embeddings.add_modified_flag,
            add_cyclic_flag=config.input_embeddings.add_cyclic_flag,
            add_molecule_type_feature=config.input_embeddings.add_molecule_type_feature,
            add_binding_specification=config.input_embeddings.add_binding_specification,
            add_design_mask=config.input_embeddings.add_design_mask,
            add_secondary_structure_specification=config.input_embeddings.add_secondary_structure_specification,
            backend="auto",
        )
        self.inverse_folding_encoder = BoltzGenInverseFoldingEncoder(
            single_size=config.single_size,
            node_size=inverse_folding.node_size,
            edge_size=inverse_folding.edge_size,
            hidden_size=inverse_folding.hidden_size,
            num_blocks=inverse_folding.num_encoder_blocks,
            num_attention_heads=inverse_folding.num_attention_heads,
            num_neighbors=inverse_folding.num_neighbors,
            max_relative_position=inverse_folding.max_relative_position,
            num_bond_types=inverse_folding.num_bond_types,
            dropout=inverse_folding.dropout,
            softmax_dropout=inverse_folding.softmax_dropout,
            coordinate_noise=inverse_folding.coordinate_noise,
            backend="auto",
        )
        self.inverse_folding_decoder = BoltzGenInverseFoldingDecoder(
            node_size=inverse_folding.node_size,
            edge_size=inverse_folding.edge_size,
            hidden_size=inverse_folding.hidden_size,
            num_blocks=inverse_folding.num_decoder_blocks,
            num_attention_heads=inverse_folding.num_attention_heads,
            dropout=inverse_folding.dropout,
            softmax_dropout=inverse_folding.softmax_dropout,
        )
        self.post_init()

    def initialize_parameters(self) -> None:
        r"""Apply the BoltzGen residual-update initialization."""
        _zero_initialize_boltzgen_updates(self)

    def forward(
        self,
        input: BoltzGenInverseFoldingInput,
        target_residue_type: Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> BoltzGenInverseFoldingOutput:
        r"""
        Predict residue-type logits from a fixed structure.

        Args:
            input: Processed inverse-folding input with ``B`` batch items and ``N``
                tokens.
            target_residue_type: Unmasked residue distributions with shape
                ``(B, N, V)`` used only for stochastic teacher forcing.
            generator: Random generator used for training-time coordinate noise
                and teacher-forcing visibility.

        Returns:
            A [`BoltzGenInverseFoldingOutput`][] whose ``logits`` have shape
                ``(B, N, V)``, where ``V`` is the residue vocabulary size.
        """
        input = project_boltzgen_input(input, dtype=self.input_embeddings.atom_feature_projection.weight.dtype)
        single_inputs = self.input_embeddings(
            atom_features=input.atom_features,
            reference_positions=input.reference_positions,
            atom_mask=input.atom_mask,
            reference_space_id=input.reference_space_id,
            atom_to_token=input.atom_to_token,
            residue_type_features=input.residue_type_features,
            msa_profile=input.msa_profile,
            deletion_mean=input.deletion_mean,
            method_feature=input.method_feature,
            modified=input.modified,
            cyclic_period=input.cyclic_period,
            molecule_type=input.molecule_type,
        )
        edge_index, valid_mask, node, edge = self.inverse_folding_encoder(
            input,
            single_inputs=single_inputs,
            generator=generator,
        )
        logits = self.inverse_folding_decoder(
            node,
            edge,
            edge_index,
            valid_mask,
            target_residue_type,
            generator=generator,
        )
        return BoltzGenInverseFoldingOutput(logits=logits, batch_size=[logits.shape[0]])

    @torch.no_grad()
    def design(
        self,
        input: BoltzGenInverseFoldingInput,
        *,
        temperature: float | None = 0.1,
        tie_symmetric_sequences: bool = True,
        generator: torch.Generator | None = None,
    ) -> BoltzGenInverseFoldingDesignOutput:
        r"""
        Sample residue identities for a fixed structure.

        Args:
            input: Processed inverse-folding input with ``B`` batch items and ``N``
                tokens.
            temperature: Categorical sampling temperature. ``None`` selects the
                highest-logit residue at each decoded position.
            tie_symmetric_sequences: Whether symmetric copies share one sample.
            generator: Random generator used for training-time coordinate noise,
                decode order, and categorical sampling.

        Returns:
            A [`BoltzGenInverseFoldingDesignOutput`][] with ``logits`` of shape
                ``(B, N, V)`` and sampled ``sequence_tokens`` of shape ``(B, N)``.
        """
        input = project_boltzgen_input(input, dtype=self.input_embeddings.atom_feature_projection.weight.dtype)
        single_inputs = self.input_embeddings(
            atom_features=input.atom_features,
            reference_positions=input.reference_positions,
            atom_mask=input.atom_mask,
            reference_space_id=input.reference_space_id,
            atom_to_token=input.atom_to_token,
            residue_type_features=input.residue_type_features,
            msa_profile=input.msa_profile,
            deletion_mean=input.deletion_mean,
            method_feature=input.method_feature,
            modified=input.modified,
            cyclic_period=input.cyclic_period,
            molecule_type=input.molecule_type,
        )
        edge_index, valid_mask, node, edge = self.inverse_folding_encoder(
            input,
            single_inputs=single_inputs,
            generator=generator,
        )
        logits, residue_type = self.inverse_folding_decoder.sample(
            node,
            edge,
            edge_index,
            valid_mask,
            input,
            temperature=temperature,
            tie_symmetric_sequences=tie_symmetric_sequences,
            generator=generator,
        )
        return BoltzGenInverseFoldingDesignOutput(
            logits=logits,
            sequence_tokens=residue_type.argmax(dim=-1),
            batch_size=[logits.shape[0]],
        )


class BoltzGenInputEmbeddings(nn.Module):
    r"""Build token input embeddings."""

    def __init__(
        self,
        single_size: int = 384,
        atom_hidden_size: int = 128,
        atom_pair_hidden_size: int = 16,
        atom_feature_size: int = BoltzGenConfig.atom_features.size,
        num_query_atoms: int = 32,
        num_key_atoms: int = 128,
        num_atom_encoder_blocks: int = 3,
        num_atom_encoder_attention_heads: int = 4,
        vocab_size: int = len(TOKENS),
        num_method_types: int = 12,
        num_molecule_types: int = 4,
        add_method_conditioning: bool = True,
        add_modified_flag: bool = True,
        add_cyclic_flag: bool = True,
        add_molecule_type_feature: bool = True,
        add_binding_specification: bool = False,
        add_design_mask: bool = False,
        add_secondary_structure_specification: bool = False,
        num_binding_types: int = BoltzGenInputEmbeddingsConfig.num_binding_types,
        num_secondary_structure_types: int = BoltzGenInputEmbeddingsConfig.num_secondary_structure_types,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.windowing = LocalAtomWindowing(num_query_atoms, num_key_atoms)
        self.atom_pair_encoder = AtomPairEncoder(atom_hidden_size, atom_pair_hidden_size)
        self.atom_feature_projection = nn.Linear(atom_feature_size, atom_hidden_size)
        self.atom_pair_bias_projection = PerBlockPairBiasProjection(
            pair_size=atom_pair_hidden_size,
            num_blocks=num_atom_encoder_blocks,
            num_attention_heads=num_atom_encoder_attention_heads,
            backend=backend,
        )
        self.atom_encoder = AtomToTokenEncoder(
            atom_hidden_size,
            single_size,
            num_atom_encoder_blocks,
            num_atom_encoder_attention_heads,
            block=ConditionedTransformerEncoderBlock,
            backend=backend,
        )

        self.residue_type_projection = nn.Linear(vocab_size, single_size, bias=False)
        self.msa_profile_projection = nn.Linear(len(TOKENS) + 1, single_size, bias=False)
        self.method_embedding: nn.Embedding | None = None
        self.modified_embedding: nn.Embedding | None = None
        self.cyclic_projection: nn.Linear | None = None
        self.molecule_type_embedding: nn.Embedding | None = None
        self.binding_specification_embedding: nn.Embedding | None = None
        self.design_mask_embedding: nn.Embedding | None = None
        self.secondary_structure_specification_embedding: nn.Embedding | None = None
        if add_method_conditioning:
            self.method_embedding = nn.Embedding(num_method_types, single_size)
        if add_modified_flag:
            self.modified_embedding = nn.Embedding(2, single_size)
        if add_cyclic_flag:
            self.cyclic_projection = nn.Linear(1, single_size, bias=False)
        if add_molecule_type_feature:
            self.molecule_type_embedding = nn.Embedding(num_molecule_types, single_size)
        if add_binding_specification:
            self.binding_specification_embedding = nn.Embedding(num_binding_types, single_size)
        if add_design_mask:
            self.design_mask_embedding = nn.Embedding(2, single_size)
        if add_secondary_structure_specification:
            self.secondary_structure_specification_embedding = nn.Embedding(num_secondary_structure_types, single_size)
        for module in (
            self.method_embedding,
            self.modified_embedding,
            self.molecule_type_embedding,
            self.binding_specification_embedding,
            self.design_mask_embedding,
            self.secondary_structure_specification_embedding,
        ):
            if module is not None:
                nn.init.zeros_(module.weight)
        if self.cyclic_projection is not None:
            nn.init.zeros_(self.cyclic_projection.weight)

    def forward(
        self,
        *,
        atom_features: Tensor,
        reference_positions: Tensor,
        atom_mask: Tensor,
        reference_space_id: Tensor,
        atom_to_token: Tensor,
        residue_type_features: Tensor,
        msa_profile: Tensor,
        deletion_mean: Tensor,
        method_feature: Tensor | None = None,
        modified: Tensor | None = None,
        cyclic_period: Tensor | None = None,
        molecule_type: Tensor | None = None,
        binding_type: Tensor | None = None,
        design_mask: Tensor | None = None,
        secondary_structure_type: Tensor | None = None,
    ) -> Tensor:
        r"""Embed atom and token input features."""
        atom_available = atom_mask.bool()
        reference_positions = project_model_coordinates(
            reference_positions,
            atom_available,
            dtype=self.atom_feature_projection.weight.dtype,
            feature="BoltzGen reference positions",
        )
        atom_features = project_model_features(
            atom_features,
            atom_available[..., None],
            dtype=self.atom_feature_projection.weight.dtype,
            feature="BoltzGen atom features",
        )
        token_rows = torch.ones_like(deletion_mean, dtype=torch.bool)
        residue_type_features = project_model_features(
            residue_type_features,
            token_rows[..., None],
            dtype=self.residue_type_projection.weight.dtype,
            feature="BoltzGen token classes",
        )
        msa_profile = project_model_features(
            msa_profile,
            token_rows[..., None],
            dtype=self.msa_profile_projection.weight.dtype,
            feature="BoltzGen MSA profile",
        )
        deletion_mean = project_model_features(
            deletion_mean, token_rows, dtype=self.msa_profile_projection.weight.dtype, feature="BoltzGen deletion mean"
        )
        if cyclic_period is not None:
            cyclic_period = project_model_features(cyclic_period, token_rows, feature="BoltzGen cyclic period")
        with torch.autocast(device_type=atom_features.device.type, enabled=False):
            geometry = self.windowing(reference_positions, reference_space_id, atom_mask)
            atom_single = self.atom_feature_projection(atom_features)
            atom_pair = self.atom_pair_encoder(atom_single, geometry)
        token_from_atom = self.atom_encoder(
            atom_single,
            self.atom_pair_bias_projection(atom_pair),
            atom_mask,
            atom_to_token,
            residue_type_features,
            geometry.window_info,
        )

        single = token_from_atom
        single = single + self.residue_type_projection(residue_type_features.to(single.dtype))
        msa_features = torch.cat([msa_profile, deletion_mean.unsqueeze(-1)], dim=-1)
        single = single + self.msa_profile_projection(msa_features.to(single.dtype))

        if self.method_embedding is not None:
            single = single + self.method_embedding(cast(Tensor, method_feature))
        if self.modified_embedding is not None:
            single = single + self.modified_embedding(cast(Tensor, modified))
        if self.cyclic_projection is not None:
            single = single + self.cyclic_projection(
                cast(Tensor, cyclic_period).clamp(max=1.0).unsqueeze(-1).to(single.dtype)
            )
        if self.molecule_type_embedding is not None:
            single = single + self.molecule_type_embedding(cast(Tensor, molecule_type))
        if self.binding_specification_embedding is not None:
            single = single + self.binding_specification_embedding(cast(Tensor, binding_type))
        if self.design_mask_embedding is not None:
            single = single + self.design_mask_embedding(cast(Tensor, design_mask).int())
        if self.secondary_structure_specification_embedding is not None:
            single = single + self.secondary_structure_specification_embedding(cast(Tensor, secondary_structure_type))
        return single


class BoltzGenTemplateEmbedder(nn.Module):
    r"""
    Embed template geometry as an additive pair update.

    Each Cartesian component of the frame-local CA vector is replaced by its
    sign. That is what ``TemplateModule`` emits: it takes ``torch.norm`` over
    the matmul's trailing length-1 axis, which is the absolute value of each
    component. A zero component stays zero.
    """

    def __init__(
        self,
        pair_size: int = 128,
        template_size: int = 64,
        num_blocks: int = 2,
        vocab_size: int = len(TOKENS),
        num_distogram_bins: int = 38,
        min_distance: float = 3.25,
        max_distance: float = 50.75,
        dropout: float = 0.25,
        *,
        pair_update_stack: Callable[..., nn.Module] | None = None,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        pair_update_stack = _triangle_pair_stack if pair_update_stack is None else pair_update_stack
        self.num_blocks = num_blocks
        self.min_distance = min_distance
        self.max_distance = max_distance
        self.num_distogram_bins = num_distogram_bins
        self.template_feature_projection = FactorizedPairLinear(
            pair_size=num_distogram_bins + 5,
            token_size=vocab_size,
            output_size=template_size,
            bias=False,
            backend=backend,
        )
        self.pair_norm = LayerNorm(pair_size, backend=backend)
        self.pair_projection = nn.Linear(pair_size, template_size, bias=False)
        self.pair_update_stack = pair_update_stack(
            pair_size=template_size,
            num_blocks=num_blocks,
            dropout=dropout,
            backend=backend,
        )
        self.hidden_norm = LayerNorm(template_size, backend=backend)
        self.activation = nn.ReLU()
        self.output_projection = nn.Linear(template_size, pair_size, bias=False)

    def forward(self, pair: Tensor, input: BoltzGenInput, pair_mask: Tensor | None = None) -> Tensor:
        if input.reference_positions.dtype != pair.dtype:
            # Template geometry runs in the live pair dtype under autocast.
            projected = cast(BoltzGenInput, cast(TensorClass, input).clone(recurse=False))
            _project_boltzgen_templates(input, projected, dtype=pair.dtype)
            input = projected
        residue_type_features = cast(Tensor, input.template_residue_type_features)
        frame_mask = cast(Tensor, input.template_frame_mask)
        frame_rotations = cast(Tensor, input.template_frame_rotations)
        frame_translations = cast(Tensor, input.template_frame_translations)
        pseudo_beta_positions = cast(Tensor, input.template_pseudo_beta_positions)
        alpha_carbon_positions = cast(Tensor, input.template_alpha_carbon_positions)
        pseudo_beta_mask = cast(Tensor, input.template_pseudo_beta_mask)
        template_mask = cast(Tensor, input.template_mask)
        visibility_index = cast(Tensor, input.template_visibility_index)
        present = template_mask.any(dim=-1)
        template_count = present.sum(dim=1).clamp(min=1)

        pair_pseudo_beta_mask = (pseudo_beta_mask[..., :, None] * pseudo_beta_mask[..., None, :]).unsqueeze(-1)
        pair_frame_mask = (frame_mask[..., :, None] * frame_mask[..., None, :]).unsqueeze(-1)
        same_visibility = (visibility_index[..., :, None] == visibility_index[..., None, :]) & (
            visibility_index[..., :, None] >= 0
        )

        beta_pairs = same_visibility & pseudo_beta_mask.bool()[..., :, None] & pseudo_beta_mask.bool()[..., None, :]
        pseudo_beta_displacement = pseudo_beta_positions[..., :, None, :] - pseudo_beta_positions[..., None, :, :]
        pseudo_beta_displacement = pseudo_beta_displacement.masked_fill(~beta_pairs[..., None], 0)
        pseudo_beta_distances = torch.linalg.vector_norm(pseudo_beta_displacement, dim=-1)
        boundaries = torch.linspace(
            self.min_distance,
            self.max_distance,
            self.num_distogram_bins - 1,
            device=pseudo_beta_distances.device,
            dtype=pseudo_beta_distances.dtype,
        )
        distogram = F.one_hot(
            (pseudo_beta_distances[..., None] > boundaries).sum(dim=-1).long(),
            num_classes=self.num_distogram_bins,
        )

        rotation = frame_rotations.unsqueeze(2).transpose(-1, -2)
        translation = frame_translations.unsqueeze(2).unsqueeze(-1)
        targets = alpha_carbon_positions.unsqueeze(3).unsqueeze(-1)
        frame_pairs = (
            same_visibility
            & frame_mask.bool()[..., None, :]
            & cast(Tensor, input.template_center_mask).bool()[..., :, None]
        )
        displacement = (targets - translation).masked_fill(~frame_pairs[..., None, None], 0)
        vector = (rotation * displacement.transpose(-1, -2)).sum(dim=-1)
        vector = vector.masked_fill(~frame_pairs[..., None], 0)
        unit_vector = torch.sign(vector)

        geometry = torch.cat(
            [
                distogram.masked_fill(~beta_pairs[..., None], 0).to(pair.dtype),
                pair_pseudo_beta_mask.masked_fill(~same_visibility[..., None], 0),
                unit_vector,
                pair_frame_mask.masked_fill(~same_visibility[..., None], 0),
            ],
            dim=-1,
        )
        geometry = geometry * same_visibility.unsqueeze(-1)
        template_residue_features = residue_type_features.to(pair.dtype)
        projected_geometry = self.template_feature_projection(geometry.to(pair.dtype), template_residue_features)
        template_pair = self.pair_projection(self.pair_norm(pair)).unsqueeze(-4) + projected_geometry
        template_pair_mask = None if pair_mask is None else pair_mask.unsqueeze(-3)
        stacked = self.pair_update_stack(template_pair, pair_mask=template_pair_mask)
        template_pair = self.hidden_norm(template_pair + stacked)

        update = (template_pair * present[..., None, None, None]).sum(dim=-4)
        update = update / template_count[..., None, None, None].to(update.dtype)
        return self.output_projection(self.activation(update))


class BoltzGenPairUpdateStack(nn.Module):
    r"""
    Apply a homogeneous sequence of BoltzGen pair-update blocks.

    Template and token-distance embedders differ in feature construction, but
    both repeat the same pair-update equation. The stack owns that repetition
    and its gradient-checkpointing policy.
    """

    _gradient_checkpointing_func: Callable[..., Tensor]

    def __init__(self, blocks: Iterable[nn.Module]) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(blocks)
        self.num_blocks = len(self.blocks)
        self.gradient_checkpointing = False

    def forward(self, pair: Tensor, pair_mask: Tensor | None = None) -> Tensor:
        for block in self.blocks:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                pair = self._gradient_checkpointing_func(
                    block.__call__,
                    pair,
                    pair_mask=pair_mask,
                )
            else:
                pair = block(pair, pair_mask=pair_mask)
        return pair


class BoltzGenTokenDistanceEmbedder(nn.Module):
    r"""Encode inter-token backbone geometry into an additive pair update."""

    def __init__(
        self,
        pair_size: int = 128,
        token_distance_size: int = 64,
        num_blocks: int = 2,
        num_distogram_bins: int = 38,
        min_distance: float = 3.25,
        max_distance: float = 50.75,
        num_distance_gaussians: int = 32,
        dropout: float = 0.25,
        use_token_distance_features: bool = True,
        *,
        pair_update_stack: Callable[..., nn.Module] | None = None,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        pair_update_stack = _triangle_pair_stack if pair_update_stack is None else pair_update_stack
        self.num_blocks = num_blocks
        self.min_distance = min_distance
        self.max_distance = max_distance
        self.num_distogram_bins = num_distogram_bins
        self.use_token_distance_features = use_token_distance_features
        self.distance_encoder = (
            BoltzGenDistanceTokenEncoder(
                num_distance_gaussians=num_distance_gaussians,
                pair_size=pair_size,
                output_size=pair_size,
                backend=backend,
            )
            if use_token_distance_features
            else None
        )
        self.pair_norm = LayerNorm(pair_size, backend=backend)
        self.pair_projection = nn.Linear(pair_size, token_distance_size, bias=False)
        self.distance_feature_projection = nn.Linear(
            num_distogram_bins + (4 * pair_size if use_token_distance_features else 0),
            token_distance_size,
            bias=False,
        )
        self.pair_update_stack = pair_update_stack(
            pair_size=token_distance_size,
            num_blocks=num_blocks,
            dropout=dropout,
            backend=backend,
        )
        self.hidden_norm = LayerNorm(token_distance_size, backend=backend)
        self.relu = nn.ReLU()
        self.output_projection = nn.Linear(token_distance_size, pair_size, bias=False)

    def forward(
        self,
        pair: Tensor,
        input: BoltzGenInput,
        relative_position_encoding: Tensor,
        pair_mask: Tensor | None = None,
    ) -> Tensor:
        atom_coordinate_mask = input.atom_coordinate_mask.bool() & input.atom_mask.bool()
        center_mask = atom_coordinate_mask.gather(1, input.token_center_atom_index.long()) & input.token_mask.bool()
        center_pair_mask = center_mask.unsqueeze(-1) & center_mask.unsqueeze(-2) & input.token_distance_mask.bool()
        coordinates = input.center_coordinates.masked_fill(~center_mask.unsqueeze(-1), 0)
        distances = pairwise_distance(coordinates)
        boundaries = torch.linspace(
            self.min_distance,
            self.max_distance,
            self.num_distogram_bins - 1,
            device=distances.device,
            dtype=distances.dtype,
        )
        distogram = F.one_hot(
            (distances[..., None] > boundaries).sum(dim=-1).long(), num_classes=self.num_distogram_bins
        )
        distogram = distogram.to(dtype=pair.dtype).masked_fill(~center_pair_mask.unsqueeze(-1), 0)

        distance_features = (
            torch.cat(
                [
                    distogram,
                    cast(BoltzGenDistanceTokenEncoder, self.distance_encoder)(
                        relative_position_encoding,
                        input,
                    ),
                ],
                dim=-1,
            )
            if self.use_token_distance_features
            else distogram
        )
        value = self.pair_projection(self.pair_norm(pair)) + self.distance_feature_projection(
            distance_features.to(pair.dtype)
        )
        refined = self.pair_update_stack(value, pair_mask=pair_mask)
        value = self.hidden_norm(value + refined)  # one outer residual around the (internally-residual) stack
        return self.output_projection(self.relu(value))


class BoltzGenDistanceTokenEncoder(nn.Module):
    r"""Per-backbone-atom pairwise distance features conditioned on the relative-position encoding."""

    def __init__(
        self, num_distance_gaussians: int = 32, pair_size: int = 128, output_size: int = 128, backend: str = "auto"
    ) -> None:
        super().__init__()
        self.distance_smearing = GaussianRadialBasis(
            num_bins=num_distance_gaussians,
            lower_bound=0.0,
            upper_bound=2.0,
            width=math.sqrt(2) * 2.0 / (num_distance_gaussians - 1),
        )
        input_size = num_distance_gaussians + 1 + pair_size
        self.distance_norm = LayerNorm(input_size, backend=backend)
        self.distance_feed_forward = SwiGluFeedForward(
            input_size,
            pair_size,
            output_size,
        )

    def forward(self, relative_position_encoding: Tensor, input: BoltzGenInput) -> Tensor:
        if isinstance(relative_position_encoding, NestedTensor):
            return self._forward_nested(relative_position_encoding, input)
        batch_size, num_tokens = relative_position_encoding.shape[:2]
        backbone, backbone_mask = _gather_backbone4(
            input.token_to_bb4_atoms,
            input.atom_coordinates,
            input.atom_coordinate_mask.bool() & input.atom_mask.bool(),
            batch_size,
            num_tokens,
        )
        backbone = backbone.permute(0, 2, 1, 3)
        backbone_mask = (backbone_mask & input.token_mask.unsqueeze(-1).bool()).permute(0, 2, 1)
        distance_mask = (
            backbone_mask.unsqueeze(-1) & backbone_mask.unsqueeze(-2) & input.token_distance_mask[:, None].bool()
        )
        displacement = backbone.unsqueeze(-2) - backbone.unsqueeze(-3)
        displacement = displacement.masked_fill(~distance_mask.unsqueeze(-1), 0)
        distance = displacement.norm(dim=-1).unsqueeze(-1)  # (B, 4, N, N, 1)
        gaussian = self.distance_smearing(distance.squeeze(-1))  # (B, 4, N, N, gaussians)
        relative = relative_position_encoding.view(batch_size, 1, num_tokens, num_tokens, -1).expand(-1, 4, -1, -1, -1)
        bias_input = torch.cat([gaussian, distance, relative], dim=-1)
        bias_input = bias_input.masked_fill(~distance_mask.unsqueeze(-1), 0)
        bias = self.distance_feed_forward(self.distance_norm(bias_input))
        bias = bias.masked_fill(~distance_mask.unsqueeze(-1), 0)
        bias = bias.permute(0, 2, 3, 4, 1).reshape(batch_size, num_tokens, num_tokens, -1)
        return bias

    def _forward_nested(
        self,
        relative_position_encoding: NestedTensor,
        input: BoltzGenInput,
    ) -> NestedTensor:
        r"""Packed token-pair backbone-distance bias preserving ragged token axes."""
        pair_device = relative_position_encoding.device
        pair_values = relative_position_encoding.values()
        relative_values = pair_values
        token_mask = cast(NestedTensor, input.token_mask)
        token_values = token_mask.values().bool()
        token_batch = token_mask.packed_batch_indices(device=pair_device, dtype=torch.long)
        token_offsets = token_mask.packed_offsets(device=pair_device, dtype=torch.long)
        token_lengths = token_offsets.diff()

        atom_mask_values = cast(NestedTensor, input.atom_mask).values().bool()
        atom_coordinate_mask = cast(NestedTensor, input.atom_coordinate_mask).values().bool() & atom_mask_values
        atom_coordinates = cast(NestedTensor, input.atom_coordinates)
        coordinate_values = atom_coordinates.values()
        atom_offsets = atom_coordinates.packed_offsets(device=pair_device, dtype=torch.long)
        bb4_local = cast(NestedTensor, input.token_to_bb4_atoms).values().long()
        backbone, backbone_mask = _packed_backbone4(
            coordinate_values, atom_coordinate_mask, bb4_local, token_batch, atom_offsets
        )
        backbone_mask = backbone_mask & token_values.unsqueeze(-1)

        pair_batch = relative_position_encoding.packed_batch_indices(device=pair_device, dtype=torch.long)
        pair_offsets = relative_position_encoding.packed_offsets(device=pair_device, dtype=torch.long)
        pair_lengths = pair_offsets.diff()
        local_pair = torch.arange(
            pair_values.shape[0], device=pair_device, dtype=torch.long
        ) - pair_offsets.index_select(0, pair_batch)
        sample_token_lengths = token_lengths.index_select(0, pair_batch).clamp_min(1)
        row_tokens = token_offsets.index_select(0, pair_batch) + torch.div(
            local_pair, sample_token_lengths, rounding_mode="floor"
        )
        col_tokens = token_offsets.index_select(0, pair_batch) + torch.remainder(local_pair, sample_token_lengths)
        pair_mask = (
            cast(NestedTensor, input.token_distance_mask).values().bool()
            & (pair_lengths.index_select(0, pair_batch) > 0)
            & token_values[row_tokens]
            & token_values[col_tokens]
        )
        displacement = backbone[row_tokens] - backbone[col_tokens]
        distance_mask = backbone_mask[row_tokens] & backbone_mask[col_tokens] & pair_mask.unsqueeze(-1)
        displacement = displacement.masked_fill(~distance_mask.unsqueeze(-1), 0)
        distance = displacement.norm(dim=-1)
        gaussian = self.distance_smearing(distance)
        relative = relative_values.unsqueeze(1).expand(-1, 4, -1)
        bias_input = torch.cat([gaussian, distance.unsqueeze(-1), relative], dim=-1)
        bias_input = bias_input.masked_fill(~distance_mask.unsqueeze(-1), 0)
        bias = self.distance_feed_forward(self.distance_norm(bias_input))
        bias = bias.masked_fill(~distance_mask.unsqueeze(-1), 0)
        bias = bias.transpose(-1, -2).reshape(pair_values.shape[0], -1)
        return relative_position_encoding.packed_with_static_tail(bias)


class _BoltzGenMsaTrunk(HomogeneousBlockRegions, nn.Module):
    r"""Common feature construction and block loop for BoltzGen MSA trunks."""

    def __init__(
        self,
        *,
        single_size: int,
        msa_size: int,
        use_paired_feature: bool,
        blocks: Iterable[nn.Module],
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = backend
        self.use_paired_feature = use_paired_feature
        self.msa_projection = nn.Linear(
            len(TOKENS) + 2 + int(use_paired_feature),
            msa_size,
            bias=False,
        )
        self.token_projection = nn.Linear(single_size, msa_size, bias=False)
        self.blocks = nn.ModuleList(blocks)
        self.num_blocks = len(self.blocks)
        self.gradient_checkpointing = False

    _gradient_checkpointing_func: Callable[..., tuple[Tensor, Tensor]]

    def forward(
        self,
        pair: Tensor,
        single_inputs: Tensor,
        *,
        msa_tokens: Tensor,
        has_deletion: Tensor,
        deletion_value: Tensor,
        is_paired: Tensor,
        msa_mask: Tensor,
        token_mask: Tensor,
        pair_mask: Tensor,
    ) -> Tensor:
        msa_mask = msa_mask.bool() & token_mask.bool().unsqueeze(-2)
        msa_tokens = project_model_categories(
            msa_tokens, msa_mask, num_classes=len(TOKENS), feature="BoltzGen MSA tokens"
        )
        has_deletion = project_model_features(
            _lower_feature_carrier(has_deletion, msa_mask, dtype=pair.dtype),
            msa_mask,
            dtype=pair.dtype,
            feature="BoltzGen deletion presence",
        )
        deletion_value = project_model_features(
            deletion_value, msa_mask, dtype=pair.dtype, feature="BoltzGen deletion feature"
        )
        if self.use_paired_feature:
            is_paired = project_model_features(
                _lower_feature_carrier(is_paired, msa_mask, dtype=pair.dtype),
                msa_mask,
                dtype=pair.dtype,
                feature="BoltzGen MSA pairing",
            )
        continuous_features = torch.stack((has_deletion.to(pair.dtype), deletion_value.to(pair.dtype)), dim=-1)
        weight = self.msa_projection.weight
        if self.use_paired_feature:
            msa = categorical_msa_projection(
                msa_tokens, continuous_features, weight[:, :-1], backend=self.backend
            ) + F.linear(is_paired.unsqueeze(-1).to(pair.dtype), weight[:, -1:])
        else:
            msa = categorical_msa_projection(msa_tokens, continuous_features, weight, backend=self.backend)
        msa = msa + self.token_projection(single_inputs).unsqueeze(-3)
        for block in self.blocks:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                msa, pair = self._gradient_checkpointing_func(
                    block.__call__,
                    msa,
                    pair,
                    msa_mask=msa_mask,
                    pair_mask=pair_mask,
                )
            else:
                msa, pair = block(msa, pair, msa_mask=msa_mask, pair_mask=pair_mask)
        return pair


class BoltzGenMsaTrunk(HomogeneousBlockRegions, nn.Module):
    r"""Build MSA features and refine the pair representation."""

    def __init__(
        self,
        single_size: int = 384,
        pair_size: int = 128,
        msa_size: int = 64,
        num_blocks: int = 4,
        use_paired_feature: bool = True,
        outer_product_hidden_size: int = 32,
        msa_dropout: float = 0.15,
        pair_dropout: float = 0.25,
        num_msa_attention_heads: int = 8,
        msa_attention_head_size: int = 32,
        triangle_attention_head_size: int = 32,
        num_triangle_attention_heads: int = 4,
        expansion: int = 4,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = backend
        self.use_paired_feature = use_paired_feature
        self.msa_projection = nn.Linear(
            len(TOKENS) + 2 + int(use_paired_feature),
            msa_size,
            bias=False,
        )
        self.token_projection = nn.Linear(single_size, msa_size, bias=False)
        self.num_blocks = num_blocks
        self.gradient_checkpointing = False
        self.blocks = nn.ModuleList(
            MsaPairBlock(
                msa_size=msa_size,
                pair_size=pair_size,
                outer_product_hidden_size=outer_product_hidden_size,
                num_msa_attention_heads=num_msa_attention_heads,
                msa_attention_head_size=msa_attention_head_size,
                expansion=expansion,
                msa_dropout=msa_dropout,
                pair_dropout=pair_dropout,
                pair_block=partial(
                    LineDropoutTrianglePairUpdateBlock,
                    triangle_attention_head_size=triangle_attention_head_size,
                    num_triangle_attention_heads=num_triangle_attention_heads,
                ),
                backend=backend,
            )
            for _ in range(num_blocks)
        )

    _gradient_checkpointing_func: Callable[..., tuple[Tensor, Tensor]]

    def forward(
        self,
        pair: Tensor,
        single_inputs: Tensor,
        *,
        msa_tokens: Tensor,
        has_deletion: Tensor,
        deletion_value: Tensor,
        is_paired: Tensor,
        msa_mask: Tensor,
        token_mask: Tensor,
        pair_mask: Tensor,
        msa_max_depth: int | None = None,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        r"""Refine the pair representation from MSA features."""
        msa_mask = msa_mask.bool() & token_mask.bool().unsqueeze(-2)
        msa_tokens = project_model_categories(
            msa_tokens, msa_mask, num_classes=len(TOKENS), feature="BoltzGen MSA tokens"
        )
        has_deletion = project_model_features(
            _lower_feature_carrier(has_deletion, msa_mask, dtype=pair.dtype),
            msa_mask,
            dtype=pair.dtype,
            feature="BoltzGen deletion presence",
        )
        deletion_value = project_model_features(
            deletion_value, msa_mask, dtype=pair.dtype, feature="BoltzGen deletion feature"
        )
        if self.use_paired_feature:
            is_paired = project_model_features(
                _lower_feature_carrier(is_paired, msa_mask, dtype=pair.dtype),
                msa_mask,
                dtype=pair.dtype,
                feature="BoltzGen MSA pairing",
            )
        if msa_max_depth is not None:
            msa_max_depth = operator.index(msa_max_depth)
            if msa_max_depth < 1:
                fail("value_invalid", RequestRef("msa_max_depth", str(msa_max_depth)))
            random_device = msa_tokens.device if generator is None else generator.device
            indices = torch.randperm(
                msa_tokens.shape[-2],
                device=random_device,
                generator=generator,
            )[
                :msa_max_depth
            ].to(msa_tokens.device)
            msa_tokens = msa_tokens[..., indices, :]
            has_deletion = has_deletion[..., indices, :]
            deletion_value = deletion_value[..., indices, :]
            is_paired = is_paired[..., indices, :]
            msa_mask = msa_mask[..., indices, :]
        continuous_features = torch.stack((has_deletion.to(pair.dtype), deletion_value.to(pair.dtype)), dim=-1)
        weight = self.msa_projection.weight
        if self.use_paired_feature:
            msa = categorical_msa_projection(
                msa_tokens, continuous_features, weight[:, :-1], backend=self.backend
            ) + F.linear(is_paired.unsqueeze(-1).to(pair.dtype), weight[:, -1:])
        else:
            msa = categorical_msa_projection(msa_tokens, continuous_features, weight, backend=self.backend)
        msa = msa + self.token_projection(single_inputs).unsqueeze(-3)
        for block in self.blocks:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                msa, pair = self._gradient_checkpointing_func(
                    block.__call__,
                    msa,
                    pair,
                    msa_mask=msa_mask,
                    pair_mask=pair_mask,
                )
            else:
                msa, pair = block(msa, pair, msa_mask=msa_mask, pair_mask=pair_mask)
        return pair


class BoltzGenMiniformerMsaTrunk(_BoltzGenMsaTrunk):
    r"""
    MSA-module variant whose pair track uses compact pair-only Miniformer blocks.

    Uses the common BoltzGen MSA feature construction with Miniformer blocks.
    """

    def __init__(
        self,
        single_size: int = 384,
        pair_size: int = 128,
        msa_size: int = 64,
        num_blocks: int = 3,
        use_paired_feature: bool = True,
        outer_product_hidden_size: int = 32,
        msa_dropout: float = 0.15,
        pair_dropout: float = 0.25,
        num_msa_attention_heads: int = 8,
        msa_attention_head_size: int = 32,
        expansion: int = 4,
        backend: str = "auto",
    ) -> None:
        super().__init__(
            single_size=single_size,
            msa_size=msa_size,
            use_paired_feature=use_paired_feature,
            blocks=(
                MsaPairBlock(
                    msa_size=msa_size,
                    pair_size=pair_size,
                    outer_product_hidden_size=outer_product_hidden_size,
                    num_msa_attention_heads=num_msa_attention_heads,
                    msa_attention_head_size=msa_attention_head_size,
                    expansion=expansion,
                    msa_dropout=msa_dropout,
                    pair_dropout=pair_dropout,
                    pair_block=BoltzGenMiniTrianglePairUpdateBlock,
                    backend=backend,
                )
                for _ in range(num_blocks)
            ),
            backend=backend,
        )


class BoltzGenMiniformerStack(nn.Module):
    r"""Stack of blocks in the concrete reduced BoltzGen Miniformer architecture."""

    def __init__(
        self,
        num_blocks: int = 12,
        single_size: int = 384,
        pair_size: int = 128,
        num_pair_attention_heads: int = 16,
        dropout: float = 0.25,
        post_layer_norm: bool = False,
        use_single_to_pair: bool = False,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.num_blocks = num_blocks
        self.gradient_checkpointing = False
        self.blocks = nn.ModuleList(
            [
                BoltzGenMiniformerBlock(
                    single_size=single_size,
                    pair_size=pair_size,
                    num_pair_attention_heads=num_pair_attention_heads,
                    dropout=dropout,
                    post_layer_norm=post_layer_norm,
                    use_single_to_pair=use_single_to_pair,
                    backend=backend,
                )
                for _ in range(num_blocks)
            ]
        )

    _gradient_checkpointing_func: Callable[..., tuple[Tensor, Tensor]]

    def forward(self, single: Tensor, pair: Tensor, pair_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        for block in self.blocks:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                single, pair = self._gradient_checkpointing_func(
                    block.__call__,
                    single,
                    pair,
                    pair_mask=pair_mask,
                )
            else:
                single, pair = block(single, pair, pair_mask=pair_mask)
        return single, pair


class BoltzGenMiniformerBlock(nn.Module):
    r"""BoltzGen Miniformer block: compact pair update plus pair-biased single attention."""

    def __init__(
        self,
        single_size: int = 384,
        pair_size: int = 128,
        num_pair_attention_heads: int = 16,
        expansion: int = 4,
        dropout: float = 0.25,
        post_layer_norm: bool = False,
        use_single_to_pair: bool = False,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.pair_left_projection = nn.Linear(single_size, pair_size, bias=False) if use_single_to_pair else None
        self.pair_right_projection = nn.Linear(single_size, pair_size, bias=False) if use_single_to_pair else None
        self.triangle_multiplication = BoltzGenBidirectionalTriangleMultiplication(pair_size, backend=backend)
        self.rowwise_dropout = StructuredDropout(dropout, broadcast_dims=(-2, -1))
        self.pair_transition = Transition(pair_size, expansion=expansion, backend=backend)
        self.attention = PairBiasedSelfAttention(
            hidden_size=single_size,
            pair_size=pair_size,
            num_attention_heads=num_pair_attention_heads,
            backend=backend,
        )
        self.single_transition = Transition(single_size, expansion=expansion, backend=backend)
        self.single_post_norm = LayerNorm(single_size, backend=backend) if post_layer_norm else nn.Identity()

    def forward(self, single: Tensor, pair: Tensor, pair_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        if pair_mask is None:
            pair_mask = torch.ones_like(pair[..., 0], dtype=torch.bool)
        left_projection = self.pair_left_projection
        right_projection = self.pair_right_projection
        if left_projection is not None and right_projection is not None:
            pair = pair + left_projection(single).unsqueeze(-2) + right_projection(single).unsqueeze(-3)
        pair = pair + self.rowwise_dropout(self.triangle_multiplication(pair, pair_mask=pair_mask))
        pair = pair + self.pair_transition(pair)
        single = single + self.attention(single, pair, pair_mask=pair_mask)
        single = single + self.single_transition(single)
        return self.single_post_norm(single), pair


class BoltzGenMiniTrianglePairUpdateBlock(nn.Module):
    r"""Pair-only Miniformer block used in structure-trained-small MSA / template stacks."""

    def __init__(
        self,
        pair_size: int = 128,
        expansion: int = 4,
        dropout: float = 0.25,
        post_layer_norm: bool = False,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.triangle_multiplication = BoltzGenBidirectionalTriangleMultiplication(pair_size, backend=backend)
        self.rowwise_dropout = StructuredDropout(dropout, broadcast_dims=(-2, -1))
        self.pair_transition = Transition(pair_size, expansion=expansion, backend=backend)
        self.pair_post_norm = LayerNorm(pair_size, backend=backend) if post_layer_norm else nn.Identity()

    def forward(self, pair: Tensor, pair_mask: Tensor | None = None) -> Tensor:
        if pair_mask is None:
            pair_mask = torch.ones_like(pair[..., 0], dtype=torch.bool)
        pair = pair + self.rowwise_dropout(self.triangle_multiplication(pair, pair_mask=pair_mask))
        pair = pair + self.pair_transition(pair)
        return self.pair_post_norm(pair)


class BoltzGenBidirectionalTriangleMultiplication(nn.Module):
    r"""Compact bidirectional triangular update used by BoltzGen Miniformer artifacts."""

    def __init__(self, pair_size: int = 128, backend: str = "auto") -> None:
        super().__init__()
        self.input_norm = LayerNorm(pair_size, eps=1e-5, backend=backend)
        self.input_projection = nn.Linear(pair_size, pair_size, bias=False)
        self.input_gate_projection = nn.Linear(pair_size, pair_size, bias=False)
        self.output_norm = LayerNorm(pair_size // 2, backend=backend)
        self.output_projection = nn.Linear(pair_size // 2, pair_size, bias=False)
        self.output_gate_projection = nn.Linear(pair_size // 2, pair_size, bias=False)

    def forward(self, pair: Tensor, pair_mask: Tensor | None = None) -> Tensor:
        normalized = self.input_norm(pair)
        update = self.input_projection(normalized) * torch.sigmoid(self.input_gate_projection(normalized))
        if pair_mask is not None:
            update = update * pair_mask.unsqueeze(-1).to(dtype=update.dtype, device=update.device)
        left_out, right_out, left_in, right_in = torch.chunk(update, 4, dim=-1)
        outgoing = torch.einsum("...ikd,...jkd->...ijd", left_out, right_out)
        incoming = torch.einsum("...kid,...kjd->...ijd", left_in, right_in)
        update = torch.cat((outgoing, incoming), dim=-1)
        update = self.output_norm(update)
        return self.output_projection(update) * torch.sigmoid(self.output_gate_projection(update))


class BoltzGenGaussianRandom3DEncoding(nn.Module):
    r"""Frozen Gaussian features around randomly initialized three-dimensional centers."""

    center: Tensor
    variance: Tensor

    def __init__(self, num_coordinate_gaussians: int) -> None:
        super().__init__()
        self.num_coordinate_gaussians = num_coordinate_gaussians
        self.register_buffer("center", torch.randn(num_coordinate_gaussians, 3))
        variance = torch.rand(num_coordinate_gaussians)
        self.register_buffer("variance", variance.clamp_min(torch.finfo(variance.dtype).tiny))

    def forward(self, coordinates: Tensor) -> Tensor:
        squared_distance = (
            (
                coordinates.unsqueeze(-2)
                - self.center.view(*(1,) * (coordinates.dim() - 1), self.num_coordinate_gaussians, 3)
            )
            .square()
            .sum(dim=-1)
        )
        return torch.exp(
            -squared_distance / (2 * self.variance.view(*(1,) * (coordinates.dim() - 1), self.num_coordinate_gaussians))
        )


class BoltzGenGaussianCoordinateAtomToTokenEncoder(CoordinateAtomToTokenEncoder):
    r"""
    Coordinate atom encoder whose noisy positions also enter through frozen random Gaussian features.

    Args:
        num_coordinate_gaussians: Number of frozen random Gaussian coordinate features.
        atom_hidden_size: Width of the atom query and conditioning states.
        token_hidden_size: Width of the produced token representation.
        num_blocks: Number of conditioned Transformer-encoder blocks.
        num_attention_heads: Number of attention heads per block.
        block: Conditioned Transformer-encoder block class of every block.
        backend: Backend selector forwarded to the transformer and the pooling.
    """

    def __init__(
        self,
        num_coordinate_gaussians: int,
        atom_hidden_size: int = 128,
        token_hidden_size: int = 768,
        num_blocks: int = 3,
        num_attention_heads: int = 4,
        *,
        block: type[ConditionedTransformerEncoderBlock],
        backend: str = "auto",
    ) -> None:
        super().__init__(
            atom_hidden_size,
            token_hidden_size,
            num_blocks,
            num_attention_heads,
            block=block,
            backend=backend,
        )
        self.position_encoding = BoltzGenGaussianRandom3DEncoding(num_coordinate_gaussians)
        self.noisy_position_projection = nn.Linear(3 + num_coordinate_gaussians, atom_hidden_size, bias=False)

    def embed_noisy_positions(self, noisy_positions: Tensor) -> Tensor:
        r"""Embed noisy atom coordinates together with their frozen Gaussian features."""
        position_features = torch.cat((noisy_positions, self.position_encoding(noisy_positions)), dim=-1)
        return self.noisy_position_projection(position_features)


class BoltzGenResidueTypeTokenToAtomDecoder(TokenToAtomDecoder):
    r"""
    Decode atom coordinate updates and summed per-token residue-type logits.

    Args:
        num_residue_types: Number of residue types scored per token.
        token_hidden_size: Width of the refined token representation.
        atom_hidden_size: Width of the atom query and conditioning states.
        num_blocks: Number of conditioned Transformer-encoder blocks.
        num_attention_heads: Number of attention heads per block.
        block: Conditioned Transformer-encoder block class of every block.
        backend: Backend selector forwarded to the transformer, the broadcast, and the normalization.
    """

    def __init__(
        self,
        num_residue_types: int,
        token_hidden_size: int = 768,
        atom_hidden_size: int = 128,
        num_blocks: int = 3,
        num_attention_heads: int = 4,
        *,
        block: type[ConditionedTransformerEncoderBlock],
        backend: str = "auto",
    ) -> None:
        super().__init__(
            token_hidden_size,
            atom_hidden_size,
            num_blocks,
            num_attention_heads,
            block=block,
            backend=backend,
        )
        self.residue_type_projection = nn.Linear(atom_hidden_size, num_residue_types)

    def forward_with_residue_types(
        self,
        token: Tensor,
        atom_query: Tensor,
        atom_conditioning: Tensor,
        atom_pair_bias: Tensor,
        atom_mask: Tensor,
        atom_to_token: Tensor,
        window_info: LocalAtomWindowInfo,
    ) -> tuple[Tensor, Tensor]:
        atom_query = self.decode_atoms(
            token,
            atom_query,
            atom_conditioning,
            atom_pair_bias,
            atom_mask,
            atom_to_token,
            window_info,
        )
        token_sum = (
            torch.zeros_like(token[..., :1], dtype=atom_query.dtype)
            .expand(*([-1] * (token.dim() - 1)), atom_query.shape[-1])
            .clone()
        )
        token_sum.scatter_add_(
            -2,
            atom_to_token.unsqueeze(-2).unsqueeze(-1).expand_as(atom_query),
            atom_query * atom_mask.unsqueeze(-2).unsqueeze(-1).to(atom_query.dtype),
        )
        return (
            self.position_update_projection(self.position_norm(atom_query)),
            self.residue_type_projection(token_sum),
        )


class BoltzGenCoordinateDenoiser(nn.Module):
    r"""Predict coordinate updates with the EDM score network."""

    def __init__(
        self,
        single_size: int = 384,
        atom_hidden_size: int = 128,
        token_hidden_size: int | None = None,
        fourier_embedding_size: int = 256,
        num_atom_encoder_blocks: int = 3,
        num_atom_encoder_attention_heads: int = 4,
        num_token_encoder_blocks: int = 24,
        num_token_encoder_attention_heads: int = 16,
        num_atom_decoder_blocks: int = 3,
        num_atom_decoder_attention_heads: int = 4,
        num_conditioning_transitions: int = 2,
        post_layer_norm: bool = False,
        use_qk_norm: bool = False,
        num_coordinate_gaussians: int = 0,
        num_residue_types: int = len(TOKENS),
        backend: str = "auto",
    ) -> None:
        super().__init__()
        token_hidden_size = 2 * single_size if token_hidden_size is None else token_hidden_size
        # Query/key normalization reaches every denoiser Transformer; post-normalization only the atom encoder's.
        block: type[ConditionedTransformerEncoderBlock] = (
            QueryKeyNormConditionedTransformerEncoderBlock if use_qk_norm else ConditionedTransformerEncoderBlock
        )
        atom_encoder_block = block
        if post_layer_norm:
            atom_encoder_block = (
                PostNormQueryKeyNormConditionedTransformerEncoderBlock
                if use_qk_norm
                else PostNormConditionedTransformerEncoderBlock
            )
        self.single_conditioner = SingleConditioning(
            2 * single_size,
            token_hidden_size,
            fourier_embedding_size=fourier_embedding_size,
            num_transitions=num_conditioning_transitions,
            backend=backend,
        )
        self.atom_encoder = (
            BoltzGenGaussianCoordinateAtomToTokenEncoder(
                num_coordinate_gaussians,
                atom_hidden_size,
                token_hidden_size,
                num_atom_encoder_blocks,
                num_atom_encoder_attention_heads,
                block=atom_encoder_block,
                backend=backend,
            )
            if num_coordinate_gaussians > 0
            else CoordinateAtomToTokenEncoder(
                atom_hidden_size,
                token_hidden_size,
                num_atom_encoder_blocks,
                num_atom_encoder_attention_heads,
                block=atom_encoder_block,
                backend=backend,
            )
        )
        self.single_to_token_norm = LayerNorm(token_hidden_size, backend=backend)
        self.single_to_token_projection = nn.Linear(token_hidden_size, token_hidden_size, bias=False)
        self.token_encoder = ConditionedTransformerEncoder(
            num_blocks=num_token_encoder_blocks,
            num_attention_heads=num_token_encoder_attention_heads,
            hidden_size=token_hidden_size,
            conditioning_size=token_hidden_size,
            block=block,
            backend=backend,
        )
        self.token_norm = LayerNorm(token_hidden_size, backend=backend)
        self.atom_decoder = self._build_decoder(
            num_residue_types=num_residue_types,
            token_hidden_size=token_hidden_size,
            atom_hidden_size=atom_hidden_size,
            num_blocks=num_atom_decoder_blocks,
            num_attention_heads=num_atom_decoder_attention_heads,
            block=block,
            backend=backend,
        )

    def forward(
        self,
        single_inputs: Tensor,
        single_trunk: Tensor,
        noisy_positions: Tensor,
        noise_level: Tensor,
        conditioning: AtomDenoiserContext,
        *,
        atom_mask: Tensor,
        atom_to_token: Tensor,
        token_mask: Tensor,
    ) -> tuple[Tensor, Tensor | None]:
        r"""Predict coordinate updates from noisy positions and trunk features."""
        token_representations, atom_query = self._encode(
            single_inputs,
            single_trunk,
            noisy_positions,
            noise_level,
            conditioning,
            atom_mask=atom_mask,
            atom_to_token=atom_to_token,
            token_mask=token_mask,
        )
        return (
            self.atom_decoder(
                token_representations,
                atom_query,
                conditioning.atom_conditioning,
                conditioning.atom_decoder_bias,
                atom_mask,
                atom_to_token,
                conditioning.window_info,
            ),
            None,
        )

    def _encode(
        self,
        single_inputs: Tensor,
        single_trunk: Tensor,
        noisy_positions: Tensor,
        noise_level: Tensor,
        conditioning: AtomDenoiserContext,
        *,
        atom_mask: Tensor,
        atom_to_token: Tensor,
        token_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        r"""Encode noisy positions and trunk features into token and atom representations."""
        noisy_positions = project_model_coordinates(
            noisy_positions,
            atom_mask.to(torch.bool).unsqueeze(-2) & torch.ones_like(noisy_positions[..., 0], dtype=torch.bool),
            dtype=self.atom_encoder.noisy_position_projection.weight.dtype,
            feature="BoltzGen noisy positions",
        )
        single = self.single_conditioner(noise_level, single_trunk, single_inputs)
        token_representations, atom_query = self.atom_encoder(
            noisy_positions,
            conditioning.atom_query,
            conditioning.atom_conditioning,
            conditioning.atom_encoder_bias,
            atom_mask,
            atom_to_token,
            single_trunk,
            conditioning.window_info,
        )
        token_representations = token_representations + self.single_to_token_projection(
            self.single_to_token_norm(single)
        )
        token_representations = self.token_encoder(
            token_representations,
            single,
            conditioning.token_encoder_bias,
            token_mask,
        )
        return self.token_norm(token_representations), atom_query

    def _build_decoder(
        self,
        *,
        num_residue_types: int,
        token_hidden_size: int,
        atom_hidden_size: int,
        num_blocks: int,
        num_attention_heads: int,
        block: type[ConditionedTransformerEncoderBlock],
        backend: str = "auto",
    ) -> TokenToAtomDecoder:
        del num_residue_types
        return TokenToAtomDecoder(
            token_hidden_size,
            atom_hidden_size,
            num_blocks,
            num_attention_heads,
            block=block,
            backend=backend,
        )


class BoltzGenResidueTypeCoordinateDenoiser(BoltzGenCoordinateDenoiser):
    r"""Predict per-atom position updates and per-token residue identities."""

    def forward(
        self,
        single_inputs: Tensor,
        single_trunk: Tensor,
        noisy_positions: Tensor,
        noise_level: Tensor,
        conditioning: AtomDenoiserContext,
        *,
        atom_mask: Tensor,
        atom_to_token: Tensor,
        token_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        token_representations, atom_query = self._encode(
            single_inputs,
            single_trunk,
            noisy_positions,
            noise_level,
            conditioning,
            atom_mask=atom_mask,
            atom_to_token=atom_to_token,
            token_mask=token_mask,
        )
        decoder = cast(BoltzGenResidueTypeTokenToAtomDecoder, self.atom_decoder)
        return decoder.forward_with_residue_types(
            token_representations,
            atom_query,
            conditioning.atom_conditioning,
            conditioning.atom_decoder_bias,
            atom_mask,
            atom_to_token,
            conditioning.window_info,
        )

    def _build_decoder(
        self,
        *,
        num_residue_types: int,
        token_hidden_size: int,
        atom_hidden_size: int,
        num_blocks: int,
        num_attention_heads: int,
        block: type[ConditionedTransformerEncoderBlock],
        backend: str = "auto",
    ) -> BoltzGenResidueTypeTokenToAtomDecoder:
        return BoltzGenResidueTypeTokenToAtomDecoder(
            num_residue_types,
            token_hidden_size,
            atom_hidden_size,
            num_blocks,
            num_attention_heads,
            block=block,
            backend=backend,
        )


class BoltzGenCoordinateDiffusion(nn.Module):
    r"""Sample coordinates with the EDM denoiser."""

    def __init__(
        self,
        denoiser: BoltzGenCoordinateDenoiser,
        config: BoltzGenConfig,
        sigma_data: float = BoltzGenDenoiserConfig.sigma_data,
        align_reverse_diffusion: bool = BoltzGenDenoiserConfig.align_reverse_diffusion,
        noise_log_mean: float = -1.2,
        noise_log_std: float = 1.5,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.config = config
        self.backend = resolve_config_backend(backend)
        self.sigma_data = sigma_data
        self.preconditioner = EdmPreconditioner(sigma_data=sigma_data)
        self.denoiser = denoiser
        self.align_reverse_diffusion = align_reverse_diffusion
        self.noise_log_mean = noise_log_mean
        self.noise_log_std = noise_log_std

    def noise_distribution(
        self,
        batch_size: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
        log_mean: float | None = None,
        log_std: float | None = None,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        r"""Draw noise levels from the log-normal training distribution."""
        log_mean = self.noise_log_mean if log_mean is None else log_mean
        log_std = self.noise_log_std if log_std is None else log_std
        return lognormal_training_noise(
            batch_size,
            sigma_data=self.sigma_data,
            log_mean=log_mean,
            log_std=log_std,
            device=device,
            dtype=dtype,
            generator=generator,
        )

    def loss_weight(self, sigma: Tensor) -> Tensor:
        r"""Compute the EDM loss weight for each noise level."""
        return edm_loss_weight(sigma, self.sigma_data)

    def sample_schedule(
        self,
        num_sampling_steps: int | None = None,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        r"""Return the reverse-diffusion noise schedule."""
        sampler = self.config.sampler
        if sampler.sampling_schedule == "dilated":
            return self.sample_schedule_dilated(num_sampling_steps, device=device, dtype=dtype)
        if sampler.sampling_schedule != "karras":
            fail("value_invalid", RequestRef("sampling_schedule", str(sampler.sampling_schedule)))
        return karras_noise_schedule(
            operator.index(sampler.num_sampling_steps if num_sampling_steps is None else num_sampling_steps),
            max_noise_level=sampler.max_noise_level,
            min_noise_level=sampler.min_noise_level,
            rho=sampler.rho,
            sigma_data=self.sigma_data,
            device=device,
            dtype=dtype,
        )

    def sample_schedule_dilated(
        self,
        num_sampling_steps: int | None = None,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        r"""Return the dilated reverse-diffusion noise schedule."""
        sampler = self.config.sampler
        num_sampling_steps = operator.index(
            sampler.num_sampling_steps if num_sampling_steps is None else num_sampling_steps
        )
        if num_sampling_steps < 1:
            fail("value_invalid", RequestRef("num_sampling_steps", str(num_sampling_steps)))
        inv_rho = 1 / sampler.rho
        ramp = torch.arange(num_sampling_steps, device=device, dtype=dtype) / max(num_sampling_steps - 1, 1)
        dilated = _dilate_time(
            ramp,
            start=sampler.time_dilation_start,
            end=sampler.time_dilation_end,
            dilation=sampler.time_dilation,
        )
        sigmas = (
            sampler.max_noise_level**inv_rho
            + dilated * (sampler.min_noise_level**inv_rho - sampler.max_noise_level**inv_rho)
        ) ** sampler.rho
        sigmas = sigmas * self.sigma_data
        return torch.nn.functional.pad(sigmas, (0, 1), value=0.0)

    def beta_step_scale_schedule(
        self, num_sampling_steps: int | None = None, *, device: torch.device, dtype: torch.dtype
    ) -> Tensor:
        r"""Return the configured beta-CDF step scales, one per transition."""
        sampler = self.config.sampler
        return beta_scale_schedule(
            operator.index(sampler.num_sampling_steps if num_sampling_steps is None else num_sampling_steps),
            min_scale=sampler.min_step_scale,
            max_scale=sampler.max_step_scale,
            alpha=sampler.step_scale_alpha,
            beta=sampler.step_scale_beta,
            device=device,
            dtype=dtype,
        )

    def beta_noise_scale_schedule(
        self, num_sampling_steps: int | None = None, *, device: torch.device, dtype: torch.dtype
    ) -> Tensor:
        r"""Return the configured reverse-time beta-CDF noise scales."""
        sampler = self.config.sampler
        return beta_scale_schedule(
            operator.index(sampler.num_sampling_steps if num_sampling_steps is None else num_sampling_steps),
            min_scale=sampler.min_noise_scale,
            max_scale=sampler.max_noise_scale,
            alpha=sampler.noise_scale_beta,
            beta=sampler.noise_scale_alpha,
            device=device,
            dtype=dtype,
        )

    def preconditioned_network_forward(
        self,
        noisy_coordinates: Tensor,
        sigma: Tensor | float,
        **conditioning: object,
    ) -> tuple[Tensor, Tensor | None]:
        r"""Apply EDM preconditioning around the coordinate denoiser."""
        atom_mask = cast(Tensor, conditioning["atom_mask"]).to(torch.bool)
        while atom_mask.ndim < noisy_coordinates.ndim - 1:
            atom_mask = atom_mask.unsqueeze(-2)
        noisy_coordinates = project_model_coordinates(
            noisy_coordinates,
            atom_mask.expand_as(noisy_coordinates[..., 0]),
            feature="BoltzGen noisy coordinates",
        )
        sigma = torch.as_tensor(sigma, device=noisy_coordinates.device)
        if sigma.ndim == 0:
            sigma = sigma.expand(noisy_coordinates.shape[:-2])
        update, residue_type_logits = self.denoiser(
            noisy_positions=self.preconditioner.scale_noisy_coordinates(noisy_coordinates, sigma),
            noise_level=self.preconditioner.c_noise(sigma),
            **conditioning,
        )
        denoised = self.preconditioner.combine_update(noisy_coordinates, sigma, update)
        return denoised, residue_type_logits

    def denoise_training(
        self,
        target_coordinates: Tensor,
        atom_mask: Tensor,
        *,
        coordinate_mask: Tensor | None = None,
        num_samples: int = 1,
        sample_chunk_size: int | None = None,
        synchronize_noise_levels: bool = False,
        coordinate_augmentation: bool = True,
        augmentation_translation_scale: float = 1.0,
        noise_log_mean: float = -1.2,
        noise_log_std: float = 1.5,
        generator: torch.Generator | None = None,
        **conditioning: object,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
        r"""
        Corrupt target conformers and run one preconditioned denoising step.

        A singleton conformer is repeated for every sample; otherwise the
        conformer count must equal ``num_samples``. Returned coordinate tensors
        and noise levels retain the explicit sample axis.
        """
        del coordinate_mask
        sample_chunk_size = num_samples if sample_chunk_size is None else min(sample_chunk_size, num_samples)
        single_trunk = cast(Tensor, conditioning["single_trunk"])
        device = single_trunk.device
        target_coordinates = target_coordinates.to(device=device)
        target_coordinates = project_model_coordinates(
            target_coordinates,
            atom_mask.bool()[:, None, :].expand_as(target_coordinates[..., 0]),
            feature="BoltzGen corruption coordinates",
        )
        batch_size = target_coordinates.shape[0]
        conformers = target_coordinates.shape[-3]
        if conformers == 1:
            target_coordinates = target_coordinates.expand(
                -1,
                num_samples,
                -1,
                -1,
            )
        elif conformers != num_samples:
            fail("value_invalid", RequestRef("target.coordinates", str(conformers)), num_samples=num_samples)
        # Centre and rigid-augment over every model atom (upstream ``atom_pad_mask``), matching upstream
        # ``center_random_augmentation``. The resolved-atom mask is a loss/alignment concern applied by the
        # criterion, not part of the corruption equation.
        augmentation_mask = atom_mask.to(device=device, dtype=torch.bool)
        augmented_target_coordinates = self._augment_target(
            target_coordinates,
            augmentation_mask,
            coordinate_augmentation=coordinate_augmentation,
            translation_scale=augmentation_translation_scale,
            generator=generator,
        )
        noise_level = self.noise_distribution(
            batch_size if synchronize_noise_levels else batch_size * num_samples,
            device=augmented_target_coordinates.device,
            dtype=augmented_target_coordinates.dtype,
            log_mean=noise_log_mean,
            log_std=noise_log_std,
            generator=generator,
        )
        if synchronize_noise_levels:
            noise_level = noise_level.unsqueeze(-1).expand(-1, num_samples)
        else:
            noise_level = noise_level.reshape(batch_size, num_samples)
        noise = draw_normal_like(augmented_target_coordinates, generator)
        noisy_coordinates = augmented_target_coordinates + noise_level[..., None, None] * noise
        denoised_chunks: list[Tensor] = []
        residue_type_chunks: list[Tensor] = []
        for sample_start in range(0, num_samples, sample_chunk_size):
            sample_end = min(sample_start + sample_chunk_size, num_samples)
            num_chunk_samples = sample_end - sample_start
            denoised_chunk, residue_type_chunk = self.preconditioned_network_forward(
                torch.narrow(noisy_coordinates, -3, sample_start, num_chunk_samples),
                torch.narrow(noise_level, -1, sample_start, num_chunk_samples),
                atom_mask=atom_mask,
                **conditioning,
            )
            denoised_chunks.append(denoised_chunk)
            if residue_type_chunk is not None:
                residue_type_chunks.append(residue_type_chunk)
        denoised = denoised_chunks[0] if len(denoised_chunks) == 1 else torch.cat(denoised_chunks, dim=-3)
        residue_type_logits = None
        if residue_type_chunks:
            residue_type_logits = (
                residue_type_chunks[0] if len(residue_type_chunks) == 1 else torch.cat(residue_type_chunks, dim=-3)
            )
        return denoised, augmented_target_coordinates, noise_level, residue_type_logits

    def _augment_target(
        self,
        coordinates: Tensor,
        mask: Tensor,
        *,
        coordinate_augmentation: bool,
        translation_scale: float,
        generator: torch.Generator | None,
    ) -> Tensor:
        r"""Center and optionally apply a random rigid transform to the target coordinates."""
        observed = mask.bool()
        while observed.dim() < coordinates.dim() - 1:
            observed = observed.unsqueeze(-2)
        coordinates = project_model_coordinates(
            coordinates,
            observed.expand_as(coordinates[..., 0]),
            feature="BoltzGen augmentation coordinates",
        )
        centroid = weighted_mean(coordinates.transpose(-1, -2), observed.unsqueeze(-2)).unsqueeze(-2)
        centroid = torch.where(observed.any(-1, keepdim=True).unsqueeze(-1), centroid, 0)
        coordinates = coordinates - centroid
        if not coordinate_augmentation:
            return coordinates
        random_device = coordinates.device if generator is None else generator.device
        sample_shape = tuple(coordinates.shape[:-2])
        num_augmentations = math.prod(sample_shape)
        rotation = (
            uniform_random_rotation(
                num_augmentations,
                device=random_device,
                dtype=coordinates.dtype,
                generator=generator,
            )
            .to(coordinates.device)
            .reshape(*sample_shape, 3, 3)
        )
        translation = draw_normal(
            (num_augmentations, 1, 3),
            device=coordinates.device,
            dtype=coordinates.dtype,
            generator=generator,
        ).reshape(*sample_shape, 1, 3)
        return rotate_vectors(coordinates, rotation) + translation_scale * translation

    @torch.no_grad()
    def _sample(
        self,
        atom_mask: Tensor,
        *,
        reference_positions: Tensor,
        num_sampling_steps: int | None = None,
        step_scale: float | Tensor | None = None,
        num_samples: int = 1,
        sample_chunk_size: int | None = None,
        noise_scale: float | Tensor | None = None,
        step_scale_schedule: Tensor | None = None,
        noise_scale_schedule: Tensor | None = None,
        return_trajectory: bool = False,
        generator: torch.Generator | None = None,
        **conditioning: object,
    ) -> tuple[Tensor, Tensor | None, Tensor | None, Tensor | None]:
        r"""Sample atom coordinates with the reverse-diffusion sampler."""
        num_samples = operator.index(num_samples)
        if num_samples < 1:
            fail("value_invalid", RequestRef("num_samples", str(num_samples)))
        if sample_chunk_size is None:
            sample_chunk_size = num_samples
        else:
            sample_chunk_size = operator.index(sample_chunk_size)
            if sample_chunk_size < 1:
                fail("value_invalid", RequestRef("sample_chunk_size", str(sample_chunk_size)))
            sample_chunk_size = min(sample_chunk_size, num_samples)
        single_trunk = cast(Tensor, conditioning["single_trunk"])
        device, dtype = single_trunk.device, single_trunk.dtype
        coordinate_template = (
            reference_positions.unsqueeze(-3)
            .expand(
                *reference_positions.shape[:-2],
                num_samples,
                *reference_positions.shape[-2:],
            )
            .to(device=device, dtype=dtype)
        )
        sampler = self.config.sampler
        num_sampling_steps = operator.index(
            sampler.num_sampling_steps if num_sampling_steps is None else num_sampling_steps
        )
        sigmas = self.sample_schedule(num_sampling_steps, device=device, dtype=dtype)
        gammas = torch.where(
            sigmas > sampler.min_churn_noise_level,
            sigmas.new_tensor(sampler.churn_rate),
            torch.zeros_like(sigmas),
        )
        if step_scale_schedule is not None:
            step_scales = step_scale_schedule.to(device=device)
        elif step_scale is None and self.training and sampler.step_scale_random is not None:
            random_device = device if generator is None else generator.device
            choices = torch.tensor(sampler.step_scale_random, device=random_device, dtype=dtype)
            selected = torch.randint(len(sampler.step_scale_random), (), device=random_device, generator=generator)
            step_scales = choices[selected].to(device=device).expand(num_sampling_steps)
        elif step_scale is None and sampler.step_scale_function == "beta":
            step_scales = self.beta_step_scale_schedule(num_sampling_steps, device=device, dtype=dtype)
        else:
            value = sampler.step_scale if step_scale is None else step_scale
            step_scale_value = torch.as_tensor(value, device=device, dtype=None if isinstance(value, Tensor) else dtype)
            if step_scale_value.ndim:
                step_scale_value = step_scale_value.reshape(*coordinate_template.shape[:-2])
            step_scales = step_scale_value.unsqueeze(0).expand(num_sampling_steps, *step_scale_value.shape)
        if noise_scale_schedule is not None:
            noise_scales = noise_scale_schedule.to(device=device)
        elif noise_scale is None and sampler.noise_scale_function == "beta":
            noise_scales = self.beta_noise_scale_schedule(num_sampling_steps, device=device, dtype=dtype)
        else:
            value = sampler.noise_scale if noise_scale is None else noise_scale
            noise_scale_value = torch.as_tensor(
                value, device=device, dtype=None if isinstance(value, Tensor) else dtype
            )
            if noise_scale_value.ndim:
                noise_scale_value = noise_scale_value.reshape(*coordinate_template.shape[:-2])
            noise_scales = noise_scale_value.unsqueeze(0).expand(num_sampling_steps, *noise_scale_value.shape)
        step_scales = step_scales[..., None, None]
        noise_scales = noise_scales[..., None, None]

        coordinates = sigmas[0] * draw_normal_like(coordinate_template, generator)
        residue_type_logits = None
        if return_trajectory:
            coordinate_steps: list[Tensor] = [coordinates]
            denoised_steps: list[Tensor] = []
        # The loop owns the squared-noise-scale churn factor, optional mid-step alignment, dilated Karras schedule,
        # rigid augmentation, and random draws as one sampling algorithm.
        # The fixed Python loop controls denoiser invocation; schedule values stay as tensors so sampling does not
        # synchronize them to the host on every step.
        for sigma_current, sigma_next, gamma, step_scale_value, noise_scale_value in zip(
            sigmas[:-1], sigmas[1:], gammas[1:], step_scales, noise_scales, strict=True
        ):
            batch_shape = coordinates.shape[:-2]
            num_augmentations = math.prod(batch_shape)
            random_device = device if generator is None else generator.device
            rotation = (
                uniform_random_rotation(
                    num_augmentations,
                    device=random_device,
                    dtype=coordinates.dtype,
                    generator=generator,
                )
                .to(device)
                .reshape(*batch_shape, 3, 3)
            )
            translation = draw_normal(
                (num_augmentations, 1, 3),
                device=device,
                dtype=dtype,
                generator=generator,
            ).reshape(*batch_shape, 1, 3)
            observed = atom_mask.bool().unsqueeze(-2)
            coordinates_center = weighted_mean(coordinates.transpose(-1, -2), observed.unsqueeze(-2)).unsqueeze(-2)
            coordinates_center = torch.where(observed.any(-1, keepdim=True).unsqueeze(-1), coordinates_center, 0)
            coordinates = rotate_vectors(coordinates - coordinates_center, rotation) + translation
            sigma_hat = sigma_current * (1 + gamma)
            noise_var = noise_scale_value**2 * (sigma_hat**2 - sigma_current**2)
            noisy = coordinates + noise_scale_value * torch.sqrt(torch.clamp(noise_var, min=0.0)) * draw_normal_like(
                coordinate_template, generator
            )
            step_sigma = (
                torch.ones(coordinates.shape[:-2], device=coordinates.device, dtype=coordinates.dtype) * sigma_hat
            )
            denoised_chunks: list[Tensor] = []
            residue_type_chunks: list[Tensor] = []
            for sample_start in range(0, num_samples, sample_chunk_size):
                num_chunk_samples = min(sample_chunk_size, num_samples - sample_start)
                denoised_chunk, residue_type_chunk = self.preconditioned_network_forward(
                    torch.narrow(noisy, -3, sample_start, num_chunk_samples),
                    torch.narrow(step_sigma, -1, sample_start, num_chunk_samples),
                    atom_mask=atom_mask,
                    **conditioning,
                )
                denoised_chunks.append(denoised_chunk)
                if residue_type_chunk is not None:
                    residue_type_chunks.append(residue_type_chunk)
            denoised = denoised_chunks[0] if len(denoised_chunks) == 1 else torch.cat(denoised_chunks, dim=-3)
            residue_type_logits = None
            if residue_type_chunks:
                residue_type_logits = (
                    residue_type_chunks[0] if len(residue_type_chunks) == 1 else torch.cat(residue_type_chunks, dim=-3)
                )
            if self.align_reverse_diffusion:
                noisy = _weighted_rigid_align(
                    source=noisy, target=denoised, weight=atom_mask.unsqueeze(-2), backend=self.backend
                )
            update_weight = step_scale_value * (sigma_hat - sigma_next) / sigma_hat
            coordinates = torch.lerp(noisy, denoised, update_weight)
            if return_trajectory:
                coordinate_steps.append(coordinates)
                denoised_steps.append(denoised)
        if not return_trajectory:
            return coordinates, residue_type_logits, None, None
        return (
            coordinates,
            residue_type_logits,
            torch.stack(coordinate_steps, dim=-3),
            torch.stack(denoised_steps, dim=-3),
        )


class AtomDenoiserConditioning(nn.Module):
    r"""
    Prepare reference-atom and trunk conditioning for coordinate denoising.

    Refines trunk pairs with relative-position features, builds local reference
    geometry, conditions reference atom states with trunk single/pair features,
    and projects attention biases for each atom/token encoder and atom decoder
    block. Noise levels and sample axes belong to the downstream denoiser.
    """

    def __init__(
        self,
        single_size: int = 384,
        pair_size: int = 128,
        atom_hidden_size: int = 128,
        atom_pair_hidden_size: int = 16,
        atom_feature_size: int = 128,
        num_query_atoms: int = 32,
        num_key_atoms: int = 128,
        num_atom_encoder_blocks: int = 3,
        num_atom_encoder_attention_heads: int = 4,
        num_atom_decoder_blocks: int = 3,
        num_atom_decoder_attention_heads: int = 4,
        num_token_encoder_blocks: int = 24,
        num_token_encoder_attention_heads: int = 16,
        num_conditioning_transitions: int = 2,
        *,
        atom_feature_bias: bool = True,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.pairwise_conditioner = PairwiseConditioning(
            pair_size=pair_size,
            relative_position_size=pair_size,
            num_transitions=num_conditioning_transitions,
            backend=backend,
        )
        self.windowing = LocalAtomWindowing(num_query_atoms, num_key_atoms)
        self.atom_pair_encoder = AtomPairEncoder(atom_hidden_size, atom_pair_hidden_size)
        self.atom_feature_projection = nn.Linear(atom_feature_size, atom_hidden_size, bias=atom_feature_bias)
        self.trunk_conditioning = TrunkToAtomConditioning(
            single_size,
            pair_size,
            atom_hidden_size,
            atom_pair_hidden_size,
            backend=backend,
        )
        self.atom_encoder_pair_bias_projection = PerBlockPairBiasProjection(
            pair_size=atom_pair_hidden_size,
            num_blocks=num_atom_encoder_blocks,
            num_attention_heads=num_atom_encoder_attention_heads,
            backend=backend,
        )
        self.atom_decoder_pair_bias_projection = PerBlockPairBiasProjection(
            pair_size=atom_pair_hidden_size,
            num_blocks=num_atom_decoder_blocks,
            num_attention_heads=num_atom_decoder_attention_heads,
            backend=backend,
        )
        self.token_encoder_pair_bias_projection = PerBlockPairBiasProjection(
            pair_size=pair_size,
            num_blocks=num_token_encoder_blocks,
            num_attention_heads=num_token_encoder_attention_heads,
            backend=backend,
        )

    def forward(
        self,
        single_trunk: Tensor,
        pair_trunk: Tensor,
        relative_position_encoding: Tensor,
        *,
        atom_features: Tensor,
        reference_positions: Tensor,
        atom_mask: Tensor,
        reference_space_id: Tensor,
        atom_to_token: Tensor,
    ) -> AtomDenoiserContext:
        r"""Return reference atom states, per-block biases, and their local layout."""
        pair = self.pairwise_conditioner(pair_trunk, relative_position_encoding)
        geometry = self.windowing(reference_positions, reference_space_id, atom_mask)
        atom_query = self.atom_feature_projection(atom_features)
        atom_conditioning, local_pair = self.trunk_conditioning(
            atom_query,
            single_trunk,
            pair,
            atom_to_token,
            geometry.window_info,
        )
        atom_pair = self.atom_pair_encoder(atom_conditioning, geometry, local_pair)
        return AtomDenoiserContext(
            atom_query=atom_query,
            atom_conditioning=atom_conditioning,
            atom_encoder_bias=self.atom_encoder_pair_bias_projection(atom_pair),
            atom_decoder_bias=self.atom_decoder_pair_bias_projection(atom_pair),
            token_encoder_bias=self.token_encoder_pair_bias_projection(pair),
            window_info=geometry.window_info,
        )


class BoltzGenConfidenceHead(nn.Module):
    r"""Predict confidence metrics for structures."""

    boundaries: Tensor

    def __init__(
        self,
        single_size: int = 384,
        pair_size: int = 128,
        num_blocks: int = 8,
        num_pair_attention_heads: int = 16,
        triangle_attention_head_size: int = 32,
        num_triangle_attention_heads: int = 4,
        pair_dropout: float = 0.25,
        post_layer_norm: bool = False,
        num_distogram_bins: int = 64,
        max_distance: float = 22.0,
        token_level_confidence: bool = True,
        add_single_input: bool = False,
        add_single_to_pair_product: bool = False,
        use_separate_heads: bool = False,
        num_plddt_bins: int = 50,
        num_pae_bins: int = 64,
        num_pde_bins: int = 64,
        return_latent_features: bool = False,
        checkpoint_group_size: int = 1,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.token_level_confidence = token_level_confidence
        self.backend = resolve_config_backend(backend)
        self.add_single_input = add_single_input
        self.add_single_to_pair_product = add_single_to_pair_product
        self.return_latent_features = return_latent_features

        self.input_single_norm = LayerNorm(single_size, backend=backend)
        self.single_norm = LayerNorm(single_size, backend=backend)
        if add_single_input:
            self.input_single_projection = nn.Linear(single_size, single_size, bias=False)
        self.pair_norm = LayerNorm(pair_size, backend=backend)
        self.pair_left_projection = nn.Linear(single_size, pair_size, bias=False)
        self.pair_right_projection = nn.Linear(single_size, pair_size, bias=False)
        if add_single_to_pair_product:
            self.single_to_pair_product_left = nn.Linear(single_size, pair_size, bias=False)
            self.single_to_pair_product_right = nn.Linear(single_size, pair_size, bias=False)
            self.single_to_pair_product_out = nn.Linear(pair_size, pair_size, bias=False)
        self.distance_embedding = nn.Embedding(num_distogram_bins, pair_size)
        # The boundaries follow from the configuration, so they are computed rather than stored.
        # A model built on the meta device still needs real boundaries, since loading never fills them.
        buffer_device = self.distance_embedding.weight.device
        if buffer_device.type == "meta":
            buffer_device = torch.device("cpu")
        self.register_buffer(
            "boundaries",
            torch.linspace(2.0, max_distance, num_distogram_bins - 1, device=buffer_device),
            persistent=False,
        )
        self.pairformer_stack = PairformerStack(
            num_blocks=num_blocks,
            single_size=single_size,
            pair_size=pair_size,
            triangle_attention_head_size=triangle_attention_head_size,
            num_triangle_attention_heads=num_triangle_attention_heads,
            num_pair_attention_heads=num_pair_attention_heads,
            dropout=pair_dropout,
            checkpoint_group_size=checkpoint_group_size,
            block=PostNormLineDropoutPairformerBlock if post_layer_norm else FullPrecisionSinglePairformerBlock,
            backend=backend,
        )
        self.output_head = BoltzGenConfidenceOutputHead(
            single_size=single_size,
            pair_size=pair_size,
            token_level_confidence=token_level_confidence,
            use_separate_heads=use_separate_heads,
            num_plddt_bins=num_plddt_bins,
            num_pae_bins=num_pae_bins,
            num_pde_bins=num_pde_bins,
        )

        nn.init.zeros_(self.distance_embedding.weight)
        nn.init.zeros_(self.pair_left_projection.weight)
        nn.init.zeros_(self.pair_right_projection.weight)
        if add_single_to_pair_product:
            nn.init.zeros_(self.single_to_pair_product_out.weight)
        if add_single_input:
            nn.init.zeros_(self.input_single_projection.weight)

    def forward(
        self,
        single_inputs: Tensor,
        single: Tensor,
        pair: Tensor,
        coordinates: Tensor,
        *,
        input: BoltzGenInput,
        predicted_distogram_logits: Tensor,
    ) -> BoltzGenConfidenceOutput:
        r"""Predict confidence from trunk representations and coordinates."""
        num_samples = coordinates.shape[1]
        coordinates = project_model_coordinates(
            coordinates,
            input.atom_mask.bool()[:, None, :].expand_as(coordinates[..., 0]),
            feature="BoltzGen confidence coordinates",
        )
        flat_coordinates = flatten_batch(coordinates)

        single_inputs = self.input_single_norm(single_inputs)
        single = self.single_norm(single)
        if self.add_single_input:
            single = single + self.input_single_projection(single_inputs)
        pair = (
            self.pair_norm(pair)
            + self.pair_left_projection(single_inputs).unsqueeze(-2)
            + self.pair_right_projection(single_inputs).unsqueeze(-3)
        )
        if self.add_single_to_pair_product:
            pair = pair + self.single_to_pair_product_out(
                self.single_to_pair_product_left(single_inputs).unsqueeze(-2)
                * self.single_to_pair_product_right(single_inputs).unsqueeze(-3)
            )

        single = repeat_batch(single, num_samples)
        pair = repeat_batch(pair, num_samples)
        representative_atom_index = repeat_batch(input.token_center_atom_index, num_samples).long()
        representative_coordinates = gather_atoms_by_index(flat_coordinates, representative_atom_index)
        representative_distances = pairwise_distance(representative_coordinates)
        distance_bins = (representative_distances.unsqueeze(-1) > self.boundaries).sum(dim=-1)
        pair = pair + self.distance_embedding(distance_bins)

        token_mask = repeat_batch(input.token_mask, num_samples)
        pair_mask = pair_mask_from_token_mask(token_mask, backend=self.backend)
        single, pair = self.pairformer_stack(single, pair, pair_mask=pair_mask)
        pae_logits, pde_logits, plddt_logits, resolved_logits = self.output_head(
            single,
            pair,
            input=input,
            num_samples=num_samples,
        )
        return _boltzgen_confidence_output(
            pae_logits=pae_logits,
            pde_logits=pde_logits,
            plddt_logits=plddt_logits,
            resolved_logits=resolved_logits,
            confidence_single=single if self.return_latent_features else None,
            confidence_pair=pair if self.return_latent_features else None,
            coordinates=flat_coordinates,
            representative_distances=representative_distances,
            predicted_distogram_logits=predicted_distogram_logits,
            input=input,
            num_samples=num_samples,
            token_level_confidence=self.token_level_confidence,
            backend=self.backend,
        )


class BoltzGenConfidenceOutputHead(nn.Module):
    r"""Project the confidence single/pair representations to pLDDT / resolved / PAE / PDE logits."""

    def __init__(
        self,
        single_size: int = 384,
        pair_size: int = 128,
        token_level_confidence: bool = True,
        use_separate_heads: bool = False,
        num_plddt_bins: int = 50,
        num_pae_bins: int = 64,
        num_pde_bins: int = 64,
    ) -> None:
        super().__init__()
        self.token_level_confidence = token_level_confidence
        self.use_separate_heads = use_separate_heads
        if use_separate_heads:
            self.pae_intra_projection = nn.Linear(pair_size, num_pae_bins, bias=False)
            self.pae_inter_projection = nn.Linear(pair_size, num_pae_bins, bias=False)
            self.pde_intra_projection = nn.Linear(pair_size, num_pde_bins, bias=False)
            self.pde_inter_projection = nn.Linear(pair_size, num_pde_bins, bias=False)
        else:
            self.pae_projection = nn.Linear(pair_size, num_pae_bins, bias=False)
            self.pde_projection = nn.Linear(pair_size, num_pde_bins, bias=False)
        plddt_size = num_plddt_bins if token_level_confidence else 23 * num_plddt_bins
        resolved_size = 2 if token_level_confidence else 23 * 2
        self.plddt_projection = nn.Linear(single_size, plddt_size, bias=False)
        self.resolved_projection = nn.Linear(single_size, resolved_size, bias=False)

    def forward(
        self,
        single: Tensor,
        pair: Tensor,
        *,
        input: BoltzGenInput,
        num_samples: int,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        r"""Project confidence representations to prediction logits."""
        chain_index = input.chain_index.repeat_interleave(num_samples, dim=0)
        if self.use_separate_heads:
            same_chain = (chain_index.unsqueeze(-1) == chain_index.unsqueeze(-2)).unsqueeze(-1)
            pae_logits = torch.where(same_chain, self.pae_intra_projection(pair), self.pae_inter_projection(pair))
            symmetric_pair = pair + pair.transpose(-3, -2)
            pde_logits = torch.where(
                same_chain, self.pde_intra_projection(symmetric_pair), self.pde_inter_projection(symmetric_pair)
            )
            plddt_logits = self.plddt_projection(single)
            resolved_logits = self.resolved_projection(single)
        else:
            logits = token_confidence_logits(
                single,
                pair,
                pae_projection=self.pae_projection,
                pde_projection=self.pde_projection,
                plddt_projection=self.plddt_projection,
                resolved_projection=self.resolved_projection,
            )
            pae_logits, pde_logits, plddt_logits, resolved_logits = (
                logits[key] for key in ("pae_logits", "pde_logits", "plddt_logits", "resolved_logits")
            )
        if self.token_level_confidence:
            return pae_logits, pde_logits, plddt_logits, resolved_logits

        num_plddt_bins = plddt_logits.shape[-1] // 23
        plddt_slots = plddt_logits.unflatten(-1, (23, num_plddt_bins))
        resolved_slots = resolved_logits.unflatten(-1, (23, 2))
        atom_to_token = input.atom_to_token.repeat_interleave(num_samples, dim=0).long()
        atom_token_index = input.atom_token_index.repeat_interleave(num_samples, dim=0).long()
        if isinstance(plddt_slots, NestedTensor):
            assert isinstance(resolved_slots, NestedTensor)
            assert isinstance(atom_to_token, NestedTensor)
            assert isinstance(atom_token_index, NestedTensor)
            token_offsets = plddt_slots.packed_offsets(device=single.device, dtype=torch.long)
            atom_batch = atom_to_token.packed_batch_indices(device=single.device, dtype=torch.long)
            packed_token = token_offsets.index_select(0, atom_batch) + atom_to_token.values()
            slot_index = atom_token_index.values()
            plddt_logits = atom_to_token.packed_with_static_tail(plddt_slots.values()[packed_token, slot_index])
            resolved_logits = atom_to_token.packed_with_static_tail(resolved_slots.values()[packed_token, slot_index])
        else:
            batch_index = torch.arange(single.shape[0], device=single.device).unsqueeze(-1)
            plddt_logits = plddt_slots[batch_index, atom_to_token, atom_token_index]
            resolved_logits = resolved_slots[batch_index, atom_to_token, atom_token_index]
        atom_mask = input.atom_mask.repeat_interleave(num_samples, dim=0).to(plddt_logits)
        plddt_logits = plddt_logits * atom_mask.unsqueeze(-1)
        resolved_logits = resolved_logits * atom_mask.unsqueeze(-1)
        return pae_logits, pde_logits, plddt_logits, resolved_logits


def _valid_token_rows(values: Tensor, mask: Tensor) -> Tensor:
    r"""Gather features in the compact node order used by the graph."""
    if isinstance(values, NestedTensor) and isinstance(mask, NestedTensor):
        return values.values()[mask.values()]
    return values[mask]


class BoltzGenInverseFoldingEncoder(nn.Module):
    r"""kNN-graph encoder over tokens (BoltzGen inverse folding)."""

    _gradient_checkpointing_func: Callable[..., tuple[Tensor, Tensor]]

    def __init__(
        self,
        single_size: int = 384,
        node_size: int = 128,
        edge_size: int = 128,
        hidden_size: int = 128,
        num_blocks: int = 3,
        num_attention_heads: int = 4,
        num_neighbors: int = 30,
        max_relative_position: int = 32,
        num_bond_types: int = 7,
        dropout: float = 0.1,
        softmax_dropout: float = 0.2,
        coordinate_noise: float = 0.2,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.num_blocks = num_blocks
        self.gradient_checkpointing = False
        self.num_neighbors = num_neighbors
        self.max_relative_position = max_relative_position
        self.num_bond_types = num_bond_types
        self.coordinate_noise = coordinate_noise
        # geo (4x4 backbone-atom distances x 16 RBF = 256)
        # + edge attrs (2*max_relative_position+2 + same_chain + same_residue)
        # + bond (token_bonds + one-hot bond type).
        self.edge_input_size = 256 + (2 * max_relative_position + 2) + 2 + 1 + num_bond_types

        self.distance_smearing = GaussianRadialBasis(
            num_bins=16, lower_bound=0.0, upper_bound=20.0, width=math.sqrt(2) * 20.0 / 15
        )
        self.node_input_projection = nn.Linear(single_size, node_size)
        self.edge_input_projection = nn.Linear(self.edge_input_size, edge_size)
        self.blocks = nn.ModuleList(
            BoltzGenInverseFoldingGraphEncoderBlock(
                node_size=node_size,
                edge_size=edge_size,
                hidden_size=hidden_size,
                num_attention_heads=num_attention_heads,
                dropout=dropout,
                softmax_dropout=softmax_dropout,
            )
            for _ in range(num_blocks)
        )

    def forward(
        self,
        input: BoltzGenInverseFoldingInput,
        *,
        single_inputs: Tensor,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        edge_index, valid_mask, bond = self.build_knn_graph(input)
        geometry = self.edge_geometry(
            input,
            edge_index,
            valid_mask,
            generator=generator,
        )
        edge_attr = self.edge_attributes(input, edge_index, valid_mask)

        selected = _valid_token_rows(single_inputs, valid_mask)
        node = self.node_input_projection(selected)
        edge = self.edge_input_projection(torch.cat([geometry, edge_attr.to(geometry), bond.to(geometry)], dim=-1))
        for block in self.blocks:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                node, edge = self._gradient_checkpointing_func(
                    block.__call__,
                    node,
                    edge,
                    edge_index,
                )
            else:
                node, edge = block(node, edge, edge_index)
        return edge_index, valid_mask, node, edge

    @torch.no_grad()
    def build_knn_graph(self, input: BoltzGenInverseFoldingInput) -> tuple[Tensor, Tensor, Tensor]:
        r"""
        The decoder's neighbour graph over the valid tokens, packed across the batch.

        Each valid token keeps up to ``num_neighbors`` valid tokens of its own sample, itself included.
        ``edge_index`` is ``(source, destination)`` in packed token
        indices; the edge features are the token's bond indicator and its one-hot bond type.
        """
        valid_mask = input.token_mask.bool() & input.token_resolved_mask.bool()
        centers = input.center_coordinates.masked_fill(~valid_mask.unsqueeze(-1), 0)
        if centers.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            raise TypeError("pos must use a supported floating-point dtype")
        # Graph indices use the full distance range independently of model precision.
        # Keep the existing headroom for subtraction and squared distances.
        points = centers.values() if isinstance(centers, NestedTensor) else centers
        torch._check_value(torch.isfinite(points).all().item(), lambda: "pos must contain finite coordinates")
        if centers.dtype == torch.float64:
            limit = math.sqrt(torch.finfo(torch.float64).max) / (8 * math.sqrt(3))
            torch._check_value(
                (points.abs() <= limit).all().item(),
                lambda: "pos coordinates exceed the supported float64 distance range",
            )
        _, neighbors, occupied = masked_knn(
            centers.double(), valid_mask, min(self.num_neighbors, valid_mask.shape[-1]), backend="eager"
        )
        if isinstance(valid_mask, NestedTensor):
            query, slot = occupied.values().nonzero(as_tuple=True)
            source = neighbors.values()[query, slot]
            edge_sample = valid_mask.packed_batch_indices(device=centers.device, dtype=torch.long)[query]
            token_offsets = valid_mask.packed_offsets(device=centers.device, dtype=torch.long)
            starts = token_offsets[edge_sample]
            destination = query - starts
            compact = valid_mask.values().cumsum(0) - 1
            edge_index = torch.stack((compact[starts + source], compact[query]))
            lengths = token_offsets.diff()
            pair_offsets = cast(NestedTensor, input.token_bonds).packed_offsets(device=centers.device, dtype=torch.long)
            flat_pair_index = pair_offsets[edge_sample] + destination * lengths[edge_sample] + source
            token_bonds = input.token_bonds.values().index_select(0, flat_pair_index)[:, 0]
            type_bonds = input.type_bonds.values().index_select(0, flat_pair_index)
        else:
            batch, destination, slot = occupied.nonzero(as_tuple=True)
            source = neighbors[batch, destination, slot]
            compact = valid_mask.flatten().cumsum(0).view_as(valid_mask) - 1
            edge_index = torch.stack((compact[batch, source], compact[batch, destination]))
            token_bonds = input.token_bonds[batch, destination, source, 0]
            type_bonds = input.type_bonds[batch, destination, source]
        bond = torch.cat([token_bonds[..., None], F.one_hot(type_bonds, num_classes=self.num_bond_types)], dim=-1)
        return edge_index, valid_mask, bond

    @torch.no_grad()
    def edge_geometry(
        self,
        input: BoltzGenInverseFoldingInput,
        edge_index: Tensor,
        valid_mask: Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        src, dst = edge_index[0], edge_index[1]
        batch_size, num_tokens = valid_mask.shape
        atom_coordinate_mask = input.atom_coordinate_mask.bool() & input.atom_mask.bool()
        coordinates = input.atom_coordinates.masked_fill(~atom_coordinate_mask.unsqueeze(-1), 0)
        if isinstance(valid_mask, NestedTensor):
            assert isinstance(coordinates, NestedTensor)
            coord_values = coordinates.values()
            if self.training and self.coordinate_noise > 0:
                coord_values = (
                    coord_values
                    + torch.randn(
                        coord_values.shape,
                        device=coord_values.device,
                        dtype=coord_values.dtype,
                        generator=generator,
                    )
                    * self.coordinate_noise
                )
            flat_valid = valid_mask.values().bool()
            token_batch = valid_mask.packed_batch_indices(device=coord_values.device, dtype=torch.long)[flat_valid]
            atom_offsets = coordinates.packed_offsets(device=coord_values.device, dtype=torch.long)
            bb4_local = input.token_to_bb4_atoms.values().long()[flat_valid]
            backbone, backbone_mask = _packed_backbone4(
                coord_values, atom_coordinate_mask.values().bool(), bb4_local, token_batch, atom_offsets
            )
        else:
            if self.training and self.coordinate_noise > 0:
                coordinates = (
                    coordinates
                    + torch.randn(
                        coordinates.shape, device=coordinates.device, dtype=coordinates.dtype, generator=generator
                    )
                    * self.coordinate_noise
                )
            backbone, backbone_mask = _gather_backbone4(
                input.token_to_bb4_atoms, coordinates, atom_coordinate_mask, batch_size, num_tokens
            )
            backbone, backbone_mask = backbone[valid_mask], backbone_mask[valid_mask]
        distance_mask = backbone_mask[src, None] & backbone_mask[dst, :, None]
        displacement = backbone[src, None] - backbone[dst, :, None]
        displacement = displacement.masked_fill(~distance_mask.unsqueeze(-1), 0)
        distance = torch.norm(displacement, dim=-1).flatten(start_dim=1)
        geometry = self.distance_smearing(distance)
        geometry = geometry.masked_fill(~distance_mask.flatten(start_dim=1).unsqueeze(-1), 0)
        return geometry.flatten(start_dim=1)

    @torch.no_grad()
    def edge_attributes(self, input: BoltzGenInverseFoldingInput, edge_index: Tensor, valid_mask: Tensor) -> Tensor:
        src, dst = edge_index[0], edge_index[1]
        chain_index = _valid_token_rows(input.chain_index, valid_mask)
        same_chain = chain_index[src] == chain_index[dst]
        residue = _valid_token_rows(input.residue_index, valid_mask)
        same_residue = residue[src] == residue[dst]
        delta = torch.clip(residue[dst] - residue[src] + self.max_relative_position, 0, 2 * self.max_relative_position)
        delta = torch.where(same_chain, delta, torch.zeros_like(delta) + 2 * self.max_relative_position + 1)
        relative = F.one_hot(delta, 2 * self.max_relative_position + 2)
        return torch.cat([relative, same_chain[..., None], same_residue[..., None]], dim=-1).to(
            input.atom_coordinates.dtype
        )


class BoltzGenInverseFoldingDecoder(nn.Module):
    r"""Graph decoder predicting residue-type logits (BoltzGen inverse folding)."""

    def __init__(
        self,
        node_size: int = 128,
        edge_size: int = 128,
        hidden_size: int = 128,
        num_blocks: int = 3,
        num_attention_heads: int = 4,
        vocab_size: int = len(TOKENS),
        dropout: float = 0.1,
        softmax_dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.num_blocks = num_blocks
        self.gradient_checkpointing = False
        self.vocab_size = vocab_size
        # Each block's edge state is cat[encoder_edge, neighbour_node + residue_rep] = edge_size + node_size.
        decoder_edge_size = edge_size + node_size
        self.residue_type_projection = nn.Linear(vocab_size, node_size)
        self.blocks = nn.ModuleList(
            BoltzGenInverseFoldingGraphDecoderBlock(
                node_size=node_size,
                edge_size=decoder_edge_size,
                hidden_size=hidden_size,
                num_attention_heads=num_attention_heads,
                dropout=dropout,
                softmax_dropout=softmax_dropout,
            )
            for _ in range(num_blocks)
        )
        self.residue_type_head = nn.Linear(node_size, vocab_size, bias=False)

    _gradient_checkpointing_func: Callable[..., Tensor]

    def forward(
        self,
        node: Tensor,
        edge: Tensor,
        edge_index: Tensor,
        valid_mask: Tensor,
        target_residue_type: Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        src, dst = edge_index[0], edge_index[1]
        with torch.no_grad():
            # Teacher forcing with random per-edge visibility: an edge reveals its source residue type only when
            # rand[src] < rand[dst], so each node sees a random subset of neighbor identities.
            rand = torch.empty(node.shape[0], device=node.device).uniform_(generator=generator)
            visibility = rand[src] < rand[dst]
            known = _valid_token_rows(target_residue_type.bool(), valid_mask)
            known = known[src] * visibility[:, None]
            known = known.to(edge.dtype)
        residue_rep = self.residue_type_projection(known)
        neighbors = torch.cat([edge, node[src] + residue_rep], dim=-1)

        for block in self.blocks:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                node = self._gradient_checkpointing_func(
                    block.__call__,
                    node,
                    neighbors,
                    edge_index,
                )
            else:
                node = block(node, neighbors, edge_index)

        logits = self.residue_type_head(node)
        if isinstance(valid_mask, NestedTensor):
            flat_mask = valid_mask.values().bool()
            values = logits.new_zeros(flat_mask.shape[0], self.vocab_size)
            values[flat_mask] = logits
            return valid_mask.packed_with_static_tail(values)
        batch_size, num_tokens = valid_mask.shape
        dense = logits.new_zeros(batch_size, num_tokens, self.vocab_size)
        dense[valid_mask] = logits
        return dense

    @torch.no_grad()
    def sample(
        self,
        node: Tensor,
        edge: Tensor,
        edge_index: Tensor,
        valid_mask: Tensor,
        input: BoltzGenInverseFoldingInput,
        *,
        temperature: float | None = 0.1,
        tie_symmetric_sequences: bool = True,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        src, dst = edge_index[0], edge_index[1]
        num_nodes = node.shape[0]
        nested_valid = isinstance(valid_mask, NestedTensor)
        flat_valid = valid_mask.values().bool() if nested_valid else valid_mask
        design_mask = (
            input.design_mask.values().bool()[flat_valid] if nested_valid else input.design_mask.bool()[valid_mask]
        )
        decoded = node.new_zeros(num_nodes, self.vocab_size)
        logits = node.new_zeros(num_nodes, self.vocab_size)

        # the identity support is stated over the canonical classes; sampling runs in the trained contiguous block
        support = (
            input.allowed_token_mask.values()[flat_valid] if nested_valid else input.allowed_token_mask[valid_mask]
        ).to(device=node.device)
        blocked = ~support[..., _CANONICALS_OFFSET : _CANONICALS_OFFSET + NUM_CANONICAL_TOKENS]
        all_blocked = blocked[design_mask].all(dim=-1)
        if all_blocked.any():
            design_positions = torch.where(design_mask)[0]
            fail(
                "value_invalid",
                RequestRef("conditions", "a designed position with no allowed identity"),
                positions=design_positions[all_blocked].tolist(),
            )

        order = torch.randperm(num_nodes, device=node.device, generator=generator).tolist()
        if (~design_mask).any():
            known = (
                input.residue_type_features.values()[flat_valid]
                if nested_valid
                else input.residue_type_features[valid_mask]
            )[~design_mask].to(decoded.dtype)
            decoded[~design_mask] = known
            logits[~design_mask] = known
            fixed = set(torch.where(~design_mask)[0].tolist())
            order = [position for position in order if position not in fixed]

        symmetry_groups, position_to_group = (
            self._build_symmetric_groups(input, valid_mask) if tie_symmetric_sequences else ({}, {})
        )
        group_anchors: dict[int, int] = {}
        for anchor_group_id, group_positions in symmetry_groups.items():
            fixed_positions = [position for position in group_positions if not bool(design_mask[position])]
            if not fixed_positions:
                continue
            identities = decoded[fixed_positions].argmax(dim=-1).unique()
            if identities.numel() != 1:
                fail(
                    "value_invalid",
                    RequestRef("conditions", "a tied group with conflicting fixed identities"),
                    positions=fixed_positions,
                )
            identity = int(identities.item())
            canonical_identity = identity - _CANONICALS_OFFSET
            if not 0 <= canonical_identity < NUM_CANONICAL_TOKENS:
                fail(
                    "value_invalid",
                    RequestRef("conditions", "a tied group with a noncanonical fixed identity"),
                    positions=fixed_positions,
                )
            group_anchors[anchor_group_id] = canonical_identity

        sampled: set[int] = set()

        for position in order:
            if position in sampled:
                continue
            group_id = position_to_group.get(position)
            positions = (
                [member for member in symmetry_groups[group_id] if bool(design_mask[member])]
                if group_id is not None
                else [position]
            )

            aggregated_logits: Tensor | None = None
            for pos in positions:
                incoming = dst == pos
                neighbors = torch.cat(
                    [edge[incoming], node[src[incoming]] + self.residue_type_projection(decoded[src[incoming]])],
                    dim=-1,
                )
                state = node[pos : pos + 1]
                for block in self.blocks:
                    state = cast(BoltzGenInverseFoldingGraphDecoderBlock, block).sample(state, neighbors)
                position_logits = self.residue_type_head(state)
                aggregated_logits = (
                    position_logits if aggregated_logits is None else aggregated_logits + position_logits
                )
            aggregated_logits = cast(Tensor, aggregated_logits) / len(positions)

            shared_blocked = blocked[positions].any(dim=0, keepdim=True)
            if bool(shared_blocked.all()):
                fail(
                    "value_invalid",
                    RequestRef("conditions", "a tied group with no shared identity"),
                    positions=positions,
                )
            canonical = aggregated_logits[
                :, _CANONICALS_OFFSET : _CANONICALS_OFFSET + NUM_CANONICAL_TOKENS
            ].masked_fill(shared_blocked, -torch.inf)
            anchor = group_anchors.get(group_id) if group_id is not None else None
            if anchor is not None:
                if bool(shared_blocked[0, anchor]):
                    fail(
                        "value_invalid",
                        RequestRef("conditions", "a tied group excluding its fixed identity"),
                        positions=positions,
                    )
                chosen = canonical.new_tensor([anchor], dtype=torch.long)
            elif temperature is None:
                chosen = canonical.argmax(dim=-1)
            else:
                chosen = torch.multinomial(
                    torch.softmax(canonical / temperature, dim=-1),
                    num_samples=1,
                    generator=generator,
                ).squeeze(-1)
            one_hot = torch.nn.functional.one_hot(chosen + _CANONICALS_OFFSET, self.vocab_size).to(decoded.dtype)
            for pos in positions:
                decoded[pos] = one_hot
                logits[pos] = aggregated_logits.to(logits.dtype)
                sampled.add(pos)

        if isinstance(valid_mask, NestedTensor):
            flat_valid = valid_mask.values().bool()
            packed_logits = logits.new_zeros(flat_valid.shape[0], self.vocab_size)
            packed_logits[flat_valid] = logits
            packed_residue_type = decoded.new_zeros(flat_valid.shape[0], self.vocab_size)
            packed_residue_type[flat_valid] = decoded
            return (
                valid_mask.packed_with_static_tail(packed_logits),
                valid_mask.packed_with_static_tail(packed_residue_type),
            )
        batch_size, num_tokens = valid_mask.shape
        dense_logits = logits.new_zeros(batch_size, num_tokens, self.vocab_size)
        dense_logits[valid_mask] = logits
        dense_residue_type = decoded.new_zeros(batch_size, num_tokens, self.vocab_size)
        dense_residue_type[valid_mask] = decoded
        return dense_logits, dense_residue_type

    def _build_symmetric_groups(
        self,
        input: BoltzGenInverseFoldingInput,
        valid_mask: Tensor,
    ) -> tuple[dict[int, list[int]], dict[int, int]]:
        if isinstance(valid_mask, NestedTensor):
            flat_valid = valid_mask.values().bool()
            batch_indices = valid_mask.packed_batch_indices(device=flat_valid.device, dtype=torch.long)[
                flat_valid
            ].tolist()
            group_indices = input.symmetric_group.values()[flat_valid].tolist()
        else:
            batch_indices = valid_mask.nonzero(as_tuple=False)[:, 0].tolist()
            group_indices = input.symmetric_group[valid_mask].tolist()
        key_to_positions: dict[tuple[int, int], list[int]] = {}
        for position, (batch_index, group) in enumerate(zip(batch_indices, group_indices, strict=True)):
            if group <= 0:  # 0 = no symmetry group.
                continue
            key_to_positions.setdefault((batch_index, group), []).append(position)

        groups: dict[int, list[int]] = {}
        position_to_group: dict[int, int] = {}
        group_id = 0
        for positions in key_to_positions.values():
            if len(positions) > 1:
                groups[group_id] = positions
                for position in positions:
                    position_to_group[position] = group_id
                group_id += 1
        return groups, position_to_group


class _GraphBatchNorm(nn.BatchNorm1d):
    r"""Normalize compact node and edge tables, including tables with no rows."""

    def forward(self, input: Tensor) -> Tensor:
        if self.training or self.running_mean is None or self.running_var is None or input.ndim != 2:
            return super().forward(input)
        # Fixed statistics define the same affine map for any number of rows.
        # Compute its coefficients before rounding the normalized features.
        dtype = torch.promote_types(input.dtype, torch.float32)
        scale = torch.rsqrt(self.running_var.to(dtype) + self.eps)
        if self.weight is not None:
            scale = scale * self.weight
        output = (input.to(dtype) - self.running_mean) * scale
        if self.bias is not None:
            output = output + self.bias
        return output.to(input.dtype)


class BoltzGenInverseFoldingGraphEncoderBlock(nn.Module):
    r"""One MLP-attention GNN block with node and edge updates."""

    def __init__(
        self,
        node_size: int = 128,
        edge_size: int = 128,
        hidden_size: int = 128,
        num_attention_heads: int = 4,
        dropout: float = 0.1,
        softmax_dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.edge_feed_forward = FeedForward(
            node_size * 2 + edge_size,
            hidden_size,
            edge_size,
            activation="gelu",
        )
        self.edge_dropout = nn.Dropout(dropout)
        self.edge_norm = _GraphBatchNorm(edge_size)
        self.attention = BoltzGenInverseFoldingGraphAttention(
            node_size,
            node_size + edge_size,
            hidden_size,
            num_attention_heads,
            softmax_dropout,
        )
        self.attention_dropout = nn.Dropout(dropout)
        self.attention_norm = _GraphBatchNorm(node_size)
        self.node_feed_forward = FeedForward(
            node_size,
            hidden_size,
            node_size,
            activation="gelu",
        )
        self.node_dropout = nn.Dropout(dropout)
        self.node_norm = _GraphBatchNorm(node_size)

    def forward(self, node: Tensor, edge: Tensor, edge_index: Tensor) -> tuple[Tensor, Tensor]:
        src, dst = edge_index[0], edge_index[1]
        edge_update = self.edge_feed_forward(torch.cat([node[src], node[dst], edge], dim=1))
        edge = edge + self.edge_norm(self.edge_dropout(edge_update))
        attention_update = self.attention(node, torch.cat([node[src], edge], dim=1), dst)
        node = node + self.attention_norm(self.attention_dropout(attention_update))
        feed_forward_update = self.node_feed_forward(node)
        return node + self.node_norm(self.node_dropout(feed_forward_update)), edge


class BoltzGenInverseFoldingGraphDecoderBlock(nn.Module):
    r"""One MLP-attention GNN decoder block updating nodes only."""

    def __init__(
        self,
        node_size: int = 128,
        edge_size: int = 256,
        hidden_size: int = 128,
        num_attention_heads: int = 4,
        dropout: float = 0.1,
        softmax_dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.attention = BoltzGenInverseFoldingGraphAttention(
            node_size,
            edge_size,
            hidden_size,
            num_attention_heads,
            softmax_dropout,
        )
        self.attention_dropout = nn.Dropout(dropout)
        self.attention_norm = _GraphBatchNorm(node_size)
        self.node_feed_forward = FeedForward(
            node_size,
            hidden_size,
            node_size,
            activation="gelu",
        )
        self.node_dropout = nn.Dropout(dropout)
        self.node_norm = _GraphBatchNorm(node_size)

    def forward(self, node: Tensor, edge: Tensor, edge_index: Tensor) -> Tensor:
        return self._update(node, edge, edge_index[1])

    def sample(self, node: Tensor, edge: Tensor) -> Tensor:
        destination_index = torch.zeros(edge.shape[0], dtype=torch.long, device=edge.device)
        return self._update(node, edge, destination_index)

    def _update(self, node: Tensor, context: Tensor, destination_index: Tensor) -> Tensor:
        attention_update = self.attention(node, context, destination_index)
        node = node + self.attention_norm(self.attention_dropout(attention_update))
        feed_forward_update = self.node_feed_forward(node)
        return node + self.node_norm(self.node_dropout(feed_forward_update))


class BoltzGenInverseFoldingGraphAttention(nn.Module):
    r"""Aggregate packed edge context with destination-grouped attention."""

    def __init__(
        self,
        node_size: int,
        context_size: int,
        hidden_size: int,
        num_attention_heads: int,
        softmax_dropout: float,
    ) -> None:
        super().__init__()
        self.softmax_dropout = softmax_dropout
        self.weight_feed_forward = FeedForward(
            node_size + context_size,
            hidden_size,
            num_attention_heads,
            num_hidden_layers=2,
            activation="gelu",
        )
        self.value_feed_forward = FeedForward(
            context_size,
            hidden_size,
            node_size,
            num_hidden_layers=2,
            activation="gelu",
        )
        self.output_projection = nn.Linear(node_size * num_attention_heads, node_size)

    def forward(self, node: Tensor, context: Tensor, destination_index: Tensor) -> Tensor:
        weight = self.weight_feed_forward(torch.cat([node[destination_index], context], dim=1))
        value = self.value_feed_forward(context)
        if self.training and self.softmax_dropout > 0:
            weight = _softmax_dropout(weight, destination_index, node.shape[0], self.softmax_dropout)
        weight = grouped_softmax(weight, destination_index, dim=0, num_groups=node.shape[0])
        message = indexed_sum(
            weight.unsqueeze(-1) * value.unsqueeze(1),
            destination_index,
            dim=0,
            num_groups=node.shape[0],
        ).flatten(start_dim=1)
        return self.output_projection(message)


def boltzgen_coordinate_frames(
    coordinates: Tensor,
    *,
    input: BoltzGenInput,
    num_samples: int,
    atom_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    r"""
    Construct coordinate-dependent token frames and their geometry mask.

    Polymer frame indices come from the Processor. Non-polymer atom-token
    frames use the two nearest eligible atoms around each center atom, matching
    the confidence metric and PAE-target equations.
    """
    structural = input.atom_mask.bool().repeat_interleave(num_samples, dim=0)
    active = structural if atom_mask is None else structural & atom_mask.bool()
    coordinates = project_model_coordinates(coordinates, active, feature="BoltzGen frame coordinates")
    if input.frame_atom_index is None:
        fail("value_invalid", RequestRef("frame_atom_index", "None"))
    token_mask = input.token_mask.repeat_interleave(num_samples, 0).bool()
    chain_index = input.chain_index.repeat_interleave(num_samples, 0)
    frame_index = _nearest_atom_frames(
        coordinates,
        input.frame_atom_index.repeat_interleave(num_samples, 0).long(),
        token_mask=token_mask & (input.molecule_type.repeat_interleave(num_samples, 0) == 3),
        center_index=input.token_center_atom_index.repeat_interleave(num_samples, 0).long(),
        token_group=chain_index,
        atom_group=chain_index.gather(1, input.atom_to_token.repeat_interleave(num_samples, 0).long()),
        atom_mask=structural,
        resolved=active,
    )

    # Gather three independent frame points without merging their fixed
    # axis into the variable number of tokens.
    slots = frame_index.transpose(-2, -1)
    points, point_mask = gather_observed_coordinates(
        coordinates.unsqueeze(-3).expand(-1, 3, -1, -1),
        active.unsqueeze(-2).expand(-1, 3, -1),
        slots,
        torch.ones_like(slots, dtype=torch.bool),
    )
    frames = points.transpose(-3, -2)
    frame_resolved = point_mask.all(dim=-2)
    first = frames[..., 1, :] - frames[..., 0, :]
    second = frames[..., 1, :] - frames[..., 2, :]
    first_norm = torch.linalg.norm(first, dim=-1)
    second_norm = torch.linalg.norm(second, dim=-1)
    first_direction = first / (first_norm.unsqueeze(-1) + 1e-6)
    second_direction = second / (second_norm.unsqueeze(-1) + 1e-6)
    cosine = (first_direction * second_direction).sum(dim=-1)
    valid_geometry = (cosine.abs() < 0.9063) & (first_norm > 1e-2) & (second_norm > 1e-2)
    valid_geometry = valid_geometry & frame_resolved & token_mask
    return frame_index.clamp_min(0), valid_geometry


def project_boltzgen_input(
    input: _BoltzGenInputT,
    *,
    dtype: torch.dtype,
) -> _BoltzGenInputT:
    r"""
    Project available values to the dtype used by the processor or model.

    A valid reference row has a complete declared model conformer. Source
    coordinate availability is independent; synthetic atom14 rows remain valid
    model rows while their canonical atom indices are -1.
    """
    return _project_boltzgen_input_impl(input, dtype=dtype)


def _boltzgen_confidence_output(
    *,
    pae_logits: Tensor,
    pde_logits: Tensor,
    plddt_logits: Tensor,
    resolved_logits: Tensor,
    confidence_single: Tensor | None,
    confidence_pair: Tensor | None,
    coordinates: Tensor,
    representative_distances: Tensor,
    predicted_distogram_logits: Tensor,
    input: BoltzGenInput,
    num_samples: int,
    token_level_confidence: bool,
    backend: str = "auto",
) -> BoltzGenConfidenceOutput:
    r"""Derive the complete released BoltzGen confidence tensor set."""
    batch_size = input.token_mask.shape[0]
    token_mask = input.token_mask.repeat_interleave(num_samples, dim=0).to(pae_logits)
    chain_index = input.chain_index.repeat_interleave(num_samples, dim=0)
    molecule_type = input.molecule_type.repeat_interleave(num_samples, dim=0)
    is_ligand_token = (molecule_type == 3).to(pae_logits)
    is_protein_token = (molecule_type == 0).to(pae_logits)

    plddt = plddt_from_logits(plddt_logits)
    if token_level_confidence:
        confidence_mask = token_mask
        mean_plddt = weighted_mean(plddt, confidence_mask, backend=backend)
        iplddt_weight = interface_confidence_weights(
            representative_distances,
            chain_index,
            is_ligand_token,
            confidence_mask,
            ligand_weight=20.0,
            interface_weight=10.0,
            background_weight=1.0,
        )
    else:
        atom_mask = input.atom_mask.repeat_interleave(num_samples, dim=0).to(plddt)
        confidence_mask = atom_mask
        mean_plddt = weighted_mean(plddt, confidence_mask, backend=backend)
        atom_to_token = input.atom_to_token.repeat_interleave(num_samples, dim=0).long()
        atom_molecule_type = molecule_type.gather(1, atom_to_token)
        atom_chain_index = chain_index.gather(1, atom_to_token)
        is_ligand_atom = atom_molecule_type == 3
        iplddt_weight = interface_confidence_weights(
            pairwise_distance(coordinates),
            atom_chain_index,
            is_ligand_atom,
            confidence_mask,
            ligand_weight=20.0,
            interface_weight=10.0,
            background_weight=1.0,
        )
    complex_iplddt = weighted_mean(plddt, iplddt_weight, backend=backend)

    pde = categorical_mean(pde_logits, end=32.0)
    pae = categorical_mean(pae_logits, end=32.0)
    contact_probability = predicted_distogram_logits.softmax(dim=-1)[..., :20].sum(dim=-1)
    contact_probability = contact_probability.repeat_interleave(num_samples, dim=0)
    position = torch.ones_like(token_mask, dtype=torch.long).cumsum(-1)
    token_pair_mask = (
        token_mask.bool().unsqueeze(-1)
        & token_mask.bool().unsqueeze(-2)
        & (position.unsqueeze(-1) != position.unsqueeze(-2))
    )

    selected_ligand_mask = is_ligand_token.bool() & (chain_index == 1) & token_mask.bool()
    protein_pair_mask = token_pair_mask & is_protein_token.bool().unsqueeze(-1) & is_protein_token.bool().unsqueeze(-2)
    ligand_pair_mask = token_pair_mask & selected_ligand_mask.unsqueeze(-1) & selected_ligand_mask.unsqueeze(-2)
    interface_protein_mask = (
        (representative_distances < 8)
        & (is_protein_token.bool() & token_mask.bool()).unsqueeze(-1)
        & selected_ligand_mask.unsqueeze(-2)
    ).any(dim=-1)
    protein_ligand_interface_pair_mask = (
        token_pair_mask
        & interface_protein_mask.unsqueeze(-1)
        & selected_ligand_mask.unsqueeze(-2)
        & (representative_distances < 8)
    )

    def pae_average(mask: Tensor, *, contact_weighted: bool) -> Tensor:
        weight = contact_probability.masked_fill(~mask, 0.0) if contact_weighted else mask
        return weighted_mean(pae.flatten(-2), weight.flatten(-2), backend=backend)

    protein_pae_value_weighted = pae_average(protein_pair_mask, contact_weighted=True)
    protein_pae_value_unweighted = pae_average(protein_pair_mask, contact_weighted=False)
    ligand_pae_value_weighted = pae_average(ligand_pair_mask, contact_weighted=True)
    ligand_pae_value_unweighted = pae_average(ligand_pair_mask, contact_weighted=False)
    interface_pae_value_weighted = pae_average(protein_ligand_interface_pair_mask, contact_weighted=True)
    interface_pae_value_unweighted = pae_average(protein_ligand_interface_pair_mask, contact_weighted=False)

    contact_pair_weight = contact_probability.masked_fill(~token_pair_mask, 0.0)
    complex_pde = weighted_mean(pde.flatten(-2), contact_pair_weight.flatten(-2), backend=backend)
    interface_pair_weight = contact_pair_weight.masked_fill(chain_index.unsqueeze(-1) == chain_index.unsqueeze(-2), 0.0)
    complex_ipde = weighted_mean(pde.flatten(-2), interface_pair_weight.flatten(-2), backend=backend)

    design_mask = cast(Tensor, input.design_mask).bool()
    chain_design_mask = cast(Tensor, input.chain_design_mask).bool()
    has_design = design_mask.any(dim=-1, keepdim=True)
    pae_chain_design_mask = torch.where(has_design, chain_design_mask, design_mask)
    pae_target_mask = torch.where(has_design, ~chain_design_mask, design_mask)
    pae_chain_design_mask = pae_chain_design_mask.repeat_interleave(num_samples, dim=0)
    pae_target_mask = pae_target_mask.repeat_interleave(num_samples, dim=0)
    design_mask_repeated = design_mask.repeat_interleave(num_samples, dim=0)
    has_design_repeated = has_design.repeat_interleave(num_samples, dim=0).squeeze(-1)

    chain_design_target_mask = token_pair_mask & (
        (pae_chain_design_mask.unsqueeze(-1) & pae_target_mask.unsqueeze(-2))
        | (pae_target_mask.unsqueeze(-1) & pae_chain_design_mask.unsqueeze(-2))
    )
    design_target_mask = token_pair_mask & (
        (design_mask_repeated.unsqueeze(-1) & pae_target_mask.unsqueeze(-2))
        | (pae_target_mask.unsqueeze(-1) & design_mask_repeated.unsqueeze(-2))
    )
    interaction_pae = weighted_mean(pae.flatten(-2), design_target_mask.flatten(-2), backend=backend)
    min_interaction_pae = minimum_confidence_error(pae, chain_design_target_mask)
    min_design_to_target_pae = minimum_confidence_error(pae, design_target_mask)
    min_design_to_target_pae = torch.where(
        has_design_repeated,
        min_design_to_target_pae,
        min_design_to_target_pae.new_full(min_design_to_target_pae.shape, torch.nan),
    )

    tm_scores = _boltzgen_confidence_scope_scores(
        pae_logits,
        coordinates=coordinates,
        input=input,
        num_samples=num_samples,
        chain_design_mask=chain_design_mask,
        backend=backend,
    )
    ranking_tm = torch.where(
        torch.isclose(tm_scores["iptm"], torch.zeros_like(tm_scores["iptm"])),
        tm_scores["ptm"],
        tm_scores["iptm"],
    )
    confidence_score = (4 * (mean_plddt / 100.0) + ranking_tm) / 5

    def unflatten(value: Tensor) -> Tensor:
        return value.unflatten(0, (batch_size, num_samples))

    confidence_single_fields = (
        {"confidence_single": unflatten(confidence_single)} if confidence_single is not None else {}
    )
    confidence_pair_fields = {"confidence_pair": unflatten(confidence_pair)} if confidence_pair is not None else {}
    return BoltzGenConfidenceOutput(
        pae_logits=unflatten(pae_logits),
        pde_logits=unflatten(pde_logits),
        plddt_logits=unflatten(plddt_logits),
        resolved_logits=unflatten(resolved_logits),
        pae=unflatten(pae),
        pde=unflatten(pde),
        plddt=unflatten(plddt),
        mean_plddt=unflatten(mean_plddt),
        complex_iplddt=unflatten(complex_iplddt),
        confidence_score=unflatten(confidence_score),
        complex_pde=unflatten(complex_pde),
        complex_ipde=unflatten(complex_ipde),
        interaction_pae=unflatten(interaction_pae),
        min_design_to_target_pae=unflatten(min_design_to_target_pae),
        min_interaction_pae=unflatten(min_interaction_pae),
        protein_pae_value_weighted=unflatten(protein_pae_value_weighted),
        ligand_pae_value_weighted=unflatten(ligand_pae_value_weighted),
        interface_pae_value_weighted=unflatten(interface_pae_value_weighted),
        protein_pae_value_unweighted=unflatten(protein_pae_value_unweighted),
        ligand_pae_value_unweighted=unflatten(ligand_pae_value_unweighted),
        interface_pae_value_unweighted=unflatten(interface_pae_value_unweighted),
        ptm=unflatten(tm_scores["ptm"]),
        iptm=unflatten(tm_scores["iptm"]),
        ligand_iptm=unflatten(tm_scores["ligand_iptm"]),
        protein_iptm=unflatten(tm_scores["protein_iptm"]),
        chain_pair_iptm=unflatten(tm_scores["chain_pair_iptm"]),
        design_to_target_iptm=unflatten(tm_scores["design_to_target_iptm"]),
        design_residue_iptm=unflatten(tm_scores["design_residue_iptm"]),
        design_iptm=unflatten(tm_scores["design_iptm"]),
        design_iiptm=unflatten(tm_scores["design_iiptm"]),
        target_ptm=unflatten(tm_scores["target_ptm"]),
        design_ptm=unflatten(tm_scores["design_ptm"]),
        design_ipsae_min=unflatten(tm_scores["design_ipsae_min"]),
        design_to_target_ipsae=unflatten(tm_scores["design_to_target_ipsae"]),
        target_to_design_ipsae=unflatten(tm_scores["target_to_design_ipsae"]),
        chain_pair_ipsae=unflatten(tm_scores["chain_pair_ipsae"]),
        **confidence_single_fields,  # type: ignore[arg-type]
        **confidence_pair_fields,  # type: ignore[arg-type]
        batch_size=[batch_size],
    )


def _boltzgen_confidence_scope_scores(
    pae_logits: Tensor,
    *,
    coordinates: Tensor,
    input: BoltzGenInput,
    num_samples: int,
    chain_design_mask: Tensor,
    backend: str = "auto",
) -> dict[str, Tensor]:
    r"""Prepare frame and design scopes and assemble their shared TM/iPSAE scores."""
    token_mask = input.token_mask.repeat_interleave(num_samples, dim=0).to(pae_logits)
    frame_mask = _boltzgen_predicted_frame_mask(
        coordinates,
        input=input,
        num_samples=num_samples,
    ).to(pae_logits)
    chain_index = input.chain_index.repeat_interleave(num_samples, dim=0)
    pair_mask_ptm = frame_mask.unsqueeze(-1) * token_mask.unsqueeze(-2) * token_mask.unsqueeze(-1)
    different_chain = chain_index.unsqueeze(-1) != chain_index.unsqueeze(-2)
    pair_mask_iptm = pair_mask_ptm * different_chain.to(pae_logits)

    num_pae_bins = pae_logits.shape[-1]
    bin_width = 32.0 / num_pae_bins
    pae_centers = torch.arange(
        start=0.5 * bin_width,
        end=32.0,
        step=bin_width,
        device=pae_logits.device,
        dtype=pae_logits.dtype,
    )
    num_tokens = token_mask.sum(dim=-1, keepdim=True)
    pae_probability = pae_logits.softmax(dim=-1)
    tm_expected = categorical_expectation(pae_probability, tm_bin_weights(pae_centers, num_tokens.unsqueeze(-1)))
    expected_pae = categorical_expectation(pae_probability, pae_centers)
    del pae_probability

    molecule_type = input.molecule_type.repeat_interleave(num_samples, dim=0)
    is_ligand = (molecule_type == 3).to(pae_logits)
    is_protein = (molecule_type == 0).to(pae_logits)
    ligand_iptm_mask = pair_mask_iptm * (
        is_ligand.unsqueeze(-1) * is_protein.unsqueeze(-2) + is_protein.unsqueeze(-1) * is_ligand.unsqueeze(-2)
    )
    protein_iptm_mask = pair_mask_iptm * is_protein.unsqueeze(-1) * is_protein.unsqueeze(-2)

    design_mask = cast(Tensor, input.design_mask).bool()
    has_design = design_mask.any(dim=-1, keepdim=True)
    chain_design_mask = torch.where(has_design, chain_design_mask, design_mask)
    target_mask = ~chain_design_mask
    chain_design_mask = chain_design_mask.repeat_interleave(num_samples, dim=0)
    target_mask = target_mask.repeat_interleave(num_samples, dim=0)
    design_mask = design_mask.repeat_interleave(num_samples, dim=0)

    design_iptm_mask = pair_mask_ptm * (
        (chain_design_mask.unsqueeze(-1) & target_mask.unsqueeze(-2))
        | (target_mask.unsqueeze(-1) & chain_design_mask.unsqueeze(-2))
    ).to(pae_logits)
    design_to_target_iptm_mask = pair_mask_ptm * (
        (design_mask.unsqueeze(-1) & target_mask.unsqueeze(-2))
        | (target_mask.unsqueeze(-1) & design_mask.unsqueeze(-2))
    ).to(pae_logits)
    design_residue_iptm_mask = (
        pair_mask_ptm
        * different_chain.to(pae_logits)
        * (design_mask.unsqueeze(-1).to(pae_logits) + design_mask.unsqueeze(-2).to(pae_logits)).clamp(max=1)
    )
    design_ptm_mask = pair_mask_ptm * (chain_design_mask.unsqueeze(-1) & chain_design_mask.unsqueeze(-2)).to(pae_logits)
    target_ptm_mask = pair_mask_ptm * (target_mask.unsqueeze(-1) & target_mask.unsqueeze(-2)).to(pae_logits)

    chain_values = input.chain_index.values() if isinstance(input.chain_index, NestedTensor) else input.chain_index
    num_chains = chain_values.max().item() + 1
    torch._check(num_chains >= 0)
    chain_ids = torch.arange(num_chains, device=chain_values.device)
    chain_pair_iptm = chain_pair_tm_scores(
        tm_expected, chain_index, chain_ids, pair_weights=pair_mask_ptm, backend=backend
    )

    interaction_mask = _selected_token_contacts(
        coordinates,
        chain_design_mask,
        input.atom_to_token.repeat_interleave(num_samples, 0).long(),
        input.atom_mask.repeat_interleave(num_samples, 0).bool(),
        cutoff=8.0,
    )
    design_iiptm_mask = pair_mask_ptm * (
        (interaction_mask.unsqueeze(-1) & target_mask.unsqueeze(-2))
        | (target_mask.unsqueeze(-1) & interaction_mask.unsqueeze(-2))
    ).to(pae_logits)

    design_to_target_ipsae = directional_ipsae(
        expected_pae,
        source_mask=chain_design_mask,
        target_mask=target_mask,
        frame_mask=frame_mask,
        token_mask=token_mask,
        backend=backend,
    )
    target_to_design_ipsae = directional_ipsae(
        expected_pae,
        source_mask=target_mask,
        target_mask=chain_design_mask,
        frame_mask=frame_mask,
        token_mask=token_mask,
        backend=backend,
    )
    chain_ipsae = chain_pair_ipsae(
        expected_pae,
        chain_index,
        chain_ids,
        frame_mask=frame_mask.bool(),
        token_mask=token_mask.bool() if input.token_mask.dtype == torch.bool else token_mask,
        backend=backend,
    ).to(tm_expected)
    return {
        "ptm": predicted_tm_score(tm_expected, pair_weights=pair_mask_ptm, backend=backend),
        "iptm": predicted_tm_score(tm_expected, pair_weights=pair_mask_iptm, backend=backend),
        "ligand_iptm": predicted_tm_score(tm_expected, pair_weights=ligand_iptm_mask, backend=backend),
        "protein_iptm": predicted_tm_score(tm_expected, pair_weights=protein_iptm_mask, backend=backend),
        "chain_pair_iptm": chain_pair_iptm,
        "design_to_target_iptm": predicted_tm_score(
            tm_expected, pair_weights=design_to_target_iptm_mask, backend=backend
        ),
        "design_residue_iptm": predicted_tm_score(tm_expected, pair_weights=design_residue_iptm_mask, backend=backend),
        "design_iptm": predicted_tm_score(tm_expected, pair_weights=design_iptm_mask, backend=backend),
        "design_iiptm": predicted_tm_score(tm_expected, pair_weights=design_iiptm_mask, backend=backend),
        "target_ptm": predicted_tm_score(tm_expected, pair_weights=target_ptm_mask, backend=backend),
        "design_ptm": predicted_tm_score(tm_expected, pair_weights=design_ptm_mask, backend=backend),
        "design_ipsae_min": torch.minimum(design_to_target_ipsae, target_to_design_ipsae),
        "design_to_target_ipsae": design_to_target_ipsae,
        "target_to_design_ipsae": target_to_design_ipsae,
        "chain_pair_ipsae": chain_ipsae,
    }


def _boltzgen_predicted_frame_mask(
    coordinates: Tensor,
    *,
    input: BoltzGenInput,
    num_samples: int,
) -> Tensor:
    return boltzgen_coordinate_frames(
        coordinates,
        input=input,
        num_samples=num_samples,
    )[1]


def _project_boltzgen_input_impl(
    input: _BoltzGenInputT,
    *,
    dtype: torch.dtype,
) -> _BoltzGenInputT:
    result = cast(_BoltzGenInputT, cast(TensorClass, input).clone(recurse=False))
    atoms, tokens = input.atom_mask.bool(), input.token_mask.bool()
    observed = input.atom_coordinate_mask.bool() & atoms
    result.reference_positions = project_model_coordinates(
        input.reference_positions, atoms, dtype=dtype, feature="BoltzGen reference positions"
    )
    result.atom_coordinates = project_model_coordinates(
        input.atom_coordinates, observed, dtype=dtype, feature="BoltzGen observed coordinates"
    )
    result.atom_features = project_model_features(
        input.atom_features, atoms[..., None], dtype=dtype, feature="BoltzGen atom features"
    )
    center_index = (
        input.token_center_atom_index if isinstance(input, BoltzGenInput) else input.token_to_bb4_atoms[..., 1]
    )
    _, centers = gather_observed_coordinates(input.atom_coordinates, observed, center_index, tokens)
    result.center_coordinates = project_model_coordinates(
        input.center_coordinates, centers, dtype=dtype, feature="BoltzGen center coordinates"
    )
    for name in ("residue_type_features", "msa_profile", "deletion_mean", "cyclic_period"):
        value = getattr(input, name)
        if value is not None:
            mask = tokens if value.ndim == tokens.ndim else tokens[..., None]
            setattr(result, name, project_model_features(value, mask, dtype=dtype, feature=f"BoltzGen {name}"))
    pairs = tokens[..., :, None] & tokens[..., None, :]
    result.token_bonds = project_model_features(
        input.token_bonds, pairs[..., None], dtype=dtype, feature="BoltzGen token relations"
    )
    if isinstance(input, BoltzGenInverseFoldingInput):
        cast(BoltzGenInverseFoldingInput, result).token_resolved_mask = input.token_resolved_mask.bool() & centers
    if isinstance(input, BoltzGenInput):
        for name in ("contact_conditioning", "contact_threshold"):
            value = getattr(input, name)
            mask = pairs if value.ndim == pairs.ndim else pairs[..., None]
            setattr(result, name, project_model_features(value, mask, dtype=dtype, feature=f"BoltzGen {name}"))
        if input.msa_tokens is not None:
            msa_available = tokens.unsqueeze(-2) & torch.ones_like(input.msa_tokens, dtype=torch.bool)
            if input.msa_mask is not None:
                msa_available = msa_available & input.msa_mask.bool()
            regular = cast(BoltzGenInput, result)
            regular.msa_mask = msa_available
            regular.msa_tokens = project_model_categories(
                input.msa_tokens, msa_available, num_classes=len(TOKENS), feature="BoltzGen MSA tokens"
            )
            for name in ("has_deletion", "deletion_value", "msa_paired"):
                value = getattr(input, name)
                if value is not None:
                    value = _lower_feature_carrier(value, msa_available, dtype=dtype)
                    setattr(
                        result,
                        name,
                        project_model_features(value, msa_available, dtype=dtype, feature=f"BoltzGen {name}"),
                    )
        if input.template_residue_type_features is not None:
            _project_boltzgen_templates(input, cast(BoltzGenInput, result), dtype=dtype)
    return result


def _project_boltzgen_templates(input: BoltzGenInput, result: BoltzGenInput, *, dtype: torch.dtype) -> None:
    r"""Project template coordinates, frames, and residue features at available positions."""
    present = cast(Tensor, input.template_mask).bool() & input.token_mask[:, None, :].bool()
    frames = cast(Tensor, input.template_frame_mask).bool() & present
    if input.template_center_mask is None:
        fail("value_invalid", RequestRef("template_center_mask", "None"))
    centers = input.template_center_mask.bool() & present
    beta = cast(Tensor, input.template_pseudo_beta_mask).bool() & present
    for name, mask in (
        ("template_frame_translations", frames),
        ("template_alpha_carbon_positions", centers),
        ("template_pseudo_beta_positions", beta),
    ):
        setattr(
            result,
            name,
            project_model_coordinates(
                cast(Tensor, getattr(input, name)), mask, dtype=dtype, feature=f"BoltzGen {name}"
            ),
        )
    result.template_frame_rotations = project_model_features(
        cast(Tensor, input.template_frame_rotations),
        frames[..., None, None],
        dtype=dtype,
        feature="BoltzGen template frames",
    )
    classes = _lower_feature_carrier(
        cast(Tensor, input.template_residue_type_features), present[..., None], dtype=dtype
    )
    result.template_residue_type_features = project_model_features(
        classes, present[..., None], dtype=dtype, feature="BoltzGen template classes"
    )


def _triangle_pair_stack(
    *,
    pair_size: int,
    num_blocks: int,
    dropout: float,
    triangle_attention_head_size: int = 32,
    num_triangle_attention_heads: int = 4,
    backend: str = "auto",
) -> BoltzGenPairUpdateStack:
    return BoltzGenPairUpdateStack(
        LineDropoutTrianglePairUpdateBlock(
            pair_size=pair_size,
            triangle_multiplication_hidden_size=pair_size,
            triangle_attention_head_size=triangle_attention_head_size,
            num_triangle_attention_heads=num_triangle_attention_heads,
            dropout=dropout,
            backend=backend,
        )
        for _ in range(num_blocks)
    )


def _mini_pair_stack(
    *,
    pair_size: int,
    num_blocks: int,
    dropout: float,
    post_layer_norm: bool = False,
    backend: str = "auto",
) -> BoltzGenPairUpdateStack:
    return BoltzGenPairUpdateStack(
        BoltzGenMiniTrianglePairUpdateBlock(
            pair_size=pair_size,
            dropout=dropout,
            post_layer_norm=post_layer_norm,
            backend=backend,
        )
        for _ in range(num_blocks)
    )


def _dilate_time(ts: Tensor, *, start: float, end: float, dilation: float) -> Tensor:
    r"""Piecewise remapping used by BoltzGen's dilated design-inference noise schedule."""
    x = end - start
    lower = start
    upper = 1 - end
    if (dilation - 1) * x > lower + upper:
        fail("value_invalid", RequestRef("time_dilation", str(dilation)), interval=(start, end))

    if dilation == 1:
        return ts

    inv_dilation = 1 / dilation
    ratio = (lower + upper + (1 - dilation) * x) / (lower + upper)
    if ratio == 0:
        middle = ts * inv_dilation + lower
        return torch.where(ts == 0, 0.0, torch.where(ts == 1, 1.0, middle))

    inv_ratio = 1 / ratio
    lower_prime = lower * ratio
    x_prime = x * dilation

    lower_third = ts * inv_ratio
    middle_third = (ts - lower_prime) * inv_dilation + lower
    upper_third = 1 + (ts - 1) * inv_ratio
    return torch.where(
        ts < lower_prime,
        lower_third,
        torch.where(ts < lower_prime + x_prime, middle_third, upper_third),
    )


def _packed_backbone4(
    coordinates: Tensor, atom_mask: Tensor, indices: Tensor, token_batch: Tensor, atom_offsets: Tensor
) -> tuple[Tensor, Tensor]:
    r"""Validate local indices before mapping each token to the packed atom axis."""
    lengths = atom_offsets.diff().index_select(0, token_batch).unsqueeze(-1)
    torch._check_value(
        ((indices >= -1) & (indices < lengths)).all().item(),
        lambda: "atom correspondence indices must be -1 or valid source rows",
    )
    # A missing entry, including one in an empty sample, always reads an unobserved zero.
    starts = atom_offsets.index_select(0, token_batch).unsqueeze(-1)
    packed = torch.where(indices >= 0, starts + indices, coordinates.shape[0])
    observed = F.pad(atom_mask, (0, 1))[packed]
    points = F.pad(coordinates, (0, 0, 0, 1))[packed]
    return points.masked_fill(~observed.unsqueeze(-1), 0), observed


def _gather_backbone4(
    token_to_bb4_atoms: Tensor,
    coordinates: Tensor,
    atom_coordinate_mask: Tensor,
    batch_size: int,
    num_tokens: int,
) -> tuple[Tensor, Tensor]:
    r"""
    Gather BB4 coordinates ``(B, N_token, 4, 3)`` and availability ``(B, N_token, 4)``.

    Unavailable coordinate payloads are zeroed before geometric arithmetic.
    """
    bb4_index = token_to_bb4_atoms.reshape(batch_size, num_tokens * 4)
    coordinates = coordinates.reshape(batch_size, -1, 3)
    backbone, backbone_mask = gather_observed_coordinates(
        coordinates, atom_coordinate_mask.bool(), bb4_index, torch.ones_like(bb4_index, dtype=torch.bool)
    )
    return backbone.reshape(batch_size, num_tokens, 4, 3), backbone_mask.reshape(batch_size, num_tokens, 4)


def _zero_initialize_boltzgen_updates(module: nn.Module) -> None:
    r"""
    Apply the BoltzGen zero-init scheme to every final-layer / gating / conditioning weight under ``module``.

    Zeroing each residual branch's final projection (and biasing gate projections negative) starts every
    block as a near-identity.

    Args:
        module: Root module to walk; every matching child is zero-initialized in place.
    """
    for child in module.modules():
        if isinstance(child, TrunkToAtomConditioning):
            nn.init.zeros_(child.single_projection.weight)
            nn.init.zeros_(child.pair_projection.weight)
        elif isinstance(child, AtomPairEncoder):
            nn.init.zeros_(child.left_atom_projection.weight)
            nn.init.zeros_(child.right_atom_projection.weight)
            nn.init.zeros_(child.feed_forward.output_projection.weight)
        elif isinstance(child, CoordinateAtomToTokenEncoder):
            nn.init.zeros_(child.noisy_position_projection.weight)
        elif isinstance(child, TokenToAtomDecoder):
            nn.init.zeros_(child.token_projection.weight)
            nn.init.zeros_(child.position_update_projection.weight)
        elif isinstance(child, BoltzGenCoordinateDenoiser):
            nn.init.zeros_(child.single_to_token_projection.weight)
        elif isinstance(child, BoltzGenBidirectionalTriangleMultiplication):
            nn.init.zeros_(child.input_gate_projection.weight)
            nn.init.zeros_(child.output_projection.weight)
            nn.init.zeros_(child.output_gate_projection.weight)
        elif isinstance(child, Transition):
            nn.init.zeros_(child.feed_forward.output_projection.weight)
        elif isinstance(child, MultiheadAttention):
            nn.init.zeros_(child.projection.output_projection.weight)
        elif isinstance(child, ConditionedTransformerEncoderBlock):
            nn.init.zeros_(child.output_gate_projection.weight)
            if child.output_gate_projection.bias is not None:
                nn.init.constant_(child.output_gate_projection.bias, -2.0)
        elif isinstance(child, (ConditionedTransition, TripleProductConditionedTransition)):
            nn.init.zeros_(child.conditioning_gate_projection.weight)
            if child.conditioning_gate_projection.bias is not None:
                nn.init.constant_(child.conditioning_gate_projection.bias, -2.0)


def _softmax_dropout(logits: Tensor, index: Tensor, num_groups: int, probability: float) -> Tensor:
    r"""Apply the rejection-sampled attention-logit dropout."""
    originally_nonempty = indexed_sum(torch.ones_like(logits, dtype=torch.int64), index, num_groups=num_groups).gt(0)
    for _ in range(10):
        dropped = torch.rand_like(logits) < probability
        kept = indexed_sum((~dropped).to(torch.int64), index, num_groups=num_groups)
        if (kept.gt(0) | ~originally_nonempty).all():
            return logits.masked_fill(dropped, -torch.inf)
    raise RuntimeError("attention dropout failed to keep an incoming edge for every destination and head")


def _lower_feature_carrier(values: Tensor, available: Tensor | None, *, dtype: torch.dtype) -> Tensor:
    r"""Mask unavailable entries and lower integer or Boolean feature carriers without float64 promotion."""
    if values.is_complex():
        return values
    masked = values if available is None else torch.where(available, values, 0)
    if masked.is_floating_point():
        return masked
    return masked.to(dtype=dtype)


def _weighted_rigid_align(
    *,
    source: Tensor,
    target: Tensor,
    weight: Tensor,
    backend: str,
) -> Tensor:
    r"""Align coordinates, promoting only the SVD-backed alignment to a supported linalg dtype."""
    work_dtype = torch.promote_types(source.dtype, torch.float32)
    if work_dtype != source.dtype or work_dtype != target.dtype:
        aligned = weighted_rigid_align(
            source=source.to(dtype=work_dtype),
            target=target.to(dtype=work_dtype),
            weight=weight,
            backend=backend,
        )
        return aligned.to(dtype=source.dtype)
    return weighted_rigid_align(source=source, target=target, weight=weight, backend=backend)


@dataclass(frozen=True)
class BoltzGenDesignMask:
    r"""
    Select existing residue positions for redesign.

    Attributes:
        positions: Residue occurrences whose identities may change.
    """

    positions: tuple[ComponentRef, ...]


@dataclass(frozen=True)
class BoltzGenBinding:
    r"""
    Positive and negative residue-level binding conditions.

    Attributes:
        binding: Residues encouraged to participate in binding.
        not_binding: Residues discouraged from participating in binding.
    """

    binding: Hotspot = Hotspot(())
    not_binding: tuple[ComponentRef, ...] = ()


@dataclass(frozen=True)
class BoltzGenSecondaryStructure:
    r"""
    Assign secondary-structure conditions to residue positions.

    Attributes:
        assignments: ``(residue, label)`` pairs, where the label is ``"H"``
            (helix), ``"E"`` (strand), or ``"L"`` (loop).
    """

    assignments: tuple[tuple[ComponentRef, Literal["H", "E", "L"]], ...]


@dataclass(frozen=True)
class BoltzGenStructureGroup:
    r"""
    Residues whose relative geometry remains visible during design.

    Distinct nonzero groups move independently; group zero denotes unconstrained residues.

    Attributes:
        members: Residues belonging to the group.
        group_id: Nonnegative group identifier.
    """

    members: tuple[ComponentRef, ...]
    group_id: int

    def __post_init__(self) -> None:
        if self.group_id < 0:
            fail("value_invalid", RequestRef("BoltzGenStructureGroup", str(self.group_id)))


@dataclass(frozen=True)
class BoltzGenContact:
    r"""
    A BoltzGen pairwise proximity condition between two endpoint sets.

    Attributes:
        side_a: Endpoints on one side of the requested contact.
        side_b: Endpoints on the other side of the requested contact.
        cutoff_angstrom: Maximum contact distance in angstroms.
        kind: Directional pocket/binder meaning across the declared sides, or
            ``"contact"`` for symmetric proximity.
    """

    side_a: tuple[Endpoint, ...]
    side_b: tuple[Endpoint, ...]
    cutoff_angstrom: float
    kind: Literal["contact", "pocket>binder", "binder>pocket"] = "contact"


@dataclass(frozen=True)
class BoltzGenSymmetry:
    r"""
    Tie corresponding positions across equal-length symmetry units.

    Attributes:
        units: Residue groups representing symmetric copies. Corresponding offsets
            are tied.
    """

    units: tuple[tuple[ComponentRef, ...], ...]


#: Condition record accepted by BoltzGen structure-design processors and pipelines.
BoltzGenSchema = (
    BoltzGenDesignMask
    | BoltzGenBinding
    | BoltzGenSecondaryStructure
    | BoltzGenStructureGroup
    | BoltzGenContact
    | SymbolicBond
    | BoltzGenSymmetry
)


def _point_rows(tensor: Tensor, axis: int = -1) -> Tensor:
    r"""Put the point axis first and retain any independent sample axes."""
    if isinstance(tensor, NestedTensor):
        return tensor.values() if tensor.ragged_dims else tensor.values().movedim(axis, 1).flatten(0, 1)
    return tensor.movedim(axis, 1).flatten(0, 1)


def _point_offsets(mask: Tensor) -> Tensor:
    if isinstance(mask, NestedTensor) and mask.ragged_dims:
        return mask.packed_offsets(device=mask.device, dtype=torch.long)
    shape = mask.values().shape if isinstance(mask, NestedTensor) else mask.shape
    return torch.arange(shape[0] + 1, device=mask.device, dtype=torch.long) * shape[1]


def _point_batches(mask: Tensor) -> Tensor:
    if isinstance(mask, NestedTensor) and mask.ragged_dims:
        return mask.packed_batch_indices(device=mask.device, dtype=torch.long)
    raw = mask.values() if isinstance(mask, NestedTensor) else mask
    return torch.arange(raw.shape[0], device=mask.device, dtype=torch.long)[:, None].expand_as(raw).flatten()


def _point_indices(local: Tensor, owners: Tensor, offsets: Tensor) -> Tensor:
    valid = ((local >= 0) & (local < offsets.diff()[owners])).all()
    if torch.compiler.is_compiling():
        torch._assert_async(valid, "point index outside its sample")
    elif not (local.is_cuda and torch.cuda.is_current_stream_capturing()) and not bool(valid):
        raise IndexError("point index outside its sample")
    return offsets[owners] + local


def _distance_blocks(
    coordinates: Tensor, query: Tensor, owners: Tensor, offsets: Tensor, capacity: int
) -> Iterator[tuple[Tensor, Tensor, Tensor, Tensor]]:
    r"""Tile the input atom capacity and restrict each query to its own sample's actual span."""
    positions = _point_rows(coordinates, -2)
    sources = positions.index_select(0, query)
    starts = offsets.index_select(0, owners)[:, None]
    lengths = offsets.diff().index_select(0, owners)[:, None]
    block_size = 128
    for start in range(0, capacity, block_size):
        local = torch.arange(start, min(start + block_size, capacity), device=positions.device)
        present = local < lengths
        index = starts + torch.where(present, local, 0)
        distances = torch.linalg.vector_norm(sources[:, None] - positions[index], dim=-1)
        yield local, index, present, distances.movedim(1, -1)


def _selected_token_contacts(
    coordinates: Tensor, token_selection: Tensor, atom_to_token: Tensor, atom_mask: Tensor, *, cutoff: float
) -> Tensor:
    r"""Flag selected tokens with any atom closer than the cutoff to an unselected atom in the same sample."""
    atoms = _point_rows(atom_mask)
    batch = _point_batches(atom_mask)
    tokens = _point_indices(_point_rows(atom_to_token), batch, _point_offsets(token_selection))
    selection = _point_rows(token_selection)
    active = selection[tokens] & atoms
    target = atoms & ~active
    query = active.nonzero().flatten()
    nearest = torch.full((query.shape[0], 1), torch.inf, device=coordinates.device, dtype=coordinates.dtype)
    offsets = _point_offsets(atom_mask)
    for _, index, present, distance in _distance_blocks(coordinates, query, batch[query], offsets, atom_mask.shape[-1]):
        if distance.ndim > 2:
            distance = distance.amin(dim=tuple(range(1, distance.ndim - 1)))
        distance = distance.masked_fill(~(present & target[index]), torch.inf)
        nearest = torch.cat((nearest, distance), dim=-1).amin(dim=-1, keepdim=True)
    hits = tokens[query][nearest[:, 0] < cutoff]
    contacts = torch.zeros_like(selection).index_fill_(0, hits, True)
    if isinstance(token_selection, NestedTensor):
        return token_selection.packed_like(contacts.reshape_as(token_selection.values()))
    return contacts.view_as(token_selection)


def _nearest_atom_frames(
    coordinates: Tensor,
    frame_index: Tensor,
    *,
    token_mask: Tensor,
    center_index: Tensor,
    token_group: Tensor,
    atom_group: Tensor,
    atom_mask: Tensor,
    resolved: Tensor,
) -> Tensor:
    r"""Replace selected frames by the two nearest neighbors of each center in its own group."""
    offsets = _point_offsets(atom_mask)
    batch = _point_batches(token_mask)
    selected = (_point_rows(token_mask) & (offsets.diff()[batch] >= 3)).nonzero().flatten()
    owners = batch[selected]
    centers = _point_rows(center_index)[selected]
    query = _point_indices(centers, owners, offsets)
    groups = _point_rows(token_group)[selected, None]
    atoms = _point_rows(atom_mask)
    labels = _point_rows(atom_group)
    available = _point_rows(resolved)
    frames = _point_rows(frame_index, -2)
    original = frames.index_select(0, selected)
    neighbors = original[..., :2]
    best = torch.full(neighbors.shape, torch.inf, device=coordinates.device, dtype=coordinates.dtype)
    counts = torch.zeros_like(centers)
    sample_axes = (1,) * (frames.ndim - 2)
    for local, index, present, distance in _distance_blocks(coordinates, query, owners, offsets, atom_mask.shape[-1]):
        members = present & atoms[index] & (labels[index] == groups)
        counts = counts + members.sum(-1)
        valid = available[index].movedim(1, -1) & available[query].unsqueeze(-1)
        valid = valid & (local != centers[:, None]).view(centers.shape[0], *sample_axes, local.shape[0])
        members = members.view(centers.shape[0], *sample_axes, local.shape[0])
        distance = distance.masked_fill(~valid, torch.finfo(distance.dtype).max).masked_fill(~members, torch.inf)
        scores = torch.cat((best, distance), -1)
        order = scores.argsort(dim=-1, stable=True)[..., :2]
        best = scores.gather(-1, order)
        neighbors = torch.cat((neighbors, local.expand_as(distance)), -1).gather(-1, order)
    left, right = neighbors.unbind(-1)
    center = centers.view(centers.shape[0], *sample_axes).expand_as(left)
    proposed = torch.stack((left, center, right), dim=-1)
    enough = (counts >= 3).view(centers.shape[0], *sample_axes, 1)
    result = frames.index_copy(0, selected, torch.where(enough, proposed, original))
    if isinstance(frame_index, NestedTensor):
        if frame_index.ragged_dims:
            return frame_index.packed_like(result)
        shape = frame_index.values().shape
        restored = result.unflatten(0, (shape[0], shape[-2])).movedim(1, -2)
        return frame_index.packed_like(restored)
    return result.unflatten(0, token_mask.shape).movedim(1, -2)


class AtomDenoiserContext(NamedTuple):
    r"""Sample-independent atom states, attention biases, and local atom layout."""

    atom_query: Tensor
    atom_conditioning: Tensor
    atom_encoder_bias: Tensor
    atom_decoder_bias: Tensor
    token_encoder_bias: Tensor
    window_info: LocalAtomWindowInfo


class BoltzGenTrunkOutput(NamedTuple):
    r"""Named representations returned by the recycling trunk."""

    single_inputs: Tensor
    single: Tensor
    pair: Tensor
    distogram_logits: Tensor
    relative_position_encoding: Tensor


@tensorclass
class BoltzGenStructureTarget:
    r"""
    Structure-training labels aligned to one [`BoltzGenInput`][].

    Attributes:
        coordinates: Complete-assembly target coordinates with shape
            ``(B, R, A_system, 3)``.
        coordinate_mask: Resolved complete-assembly mask with shape
            ``(B, A_system)``.
        coordinate_atom_index: Model-row to coordinate-source mapping with shape
            ``(B, M)`` and ``-1`` padding.
        chain_span: Half-open canonical-atom chain spans with shape ``(B, C, 2)``.
        chain_equivalence_index: Entity-and-layout equivalence ids with shape
            ``(B, C)``.
        symmetry_atom_index: Current-axis atoms in each local symmetry group
            with shape ``(B, G, W)`` and ``-1`` padding.
        symmetry_permutation: Complete carried permutations with shape
            ``(B, G, P, W)`` and ``-1`` padding.
        residue_type: Unmasked target residue distributions with shape
            ``(B, N, V)``.
        b_factor: B factor of each token's representative atom with shape ``(B, N)``,
            matching the token axis the B-factor head reads.
        b_factor_mask: Deposited-B-factor mask with shape ``(B, N)``.
    """

    coordinates: Tensor = field(metadata={"ragged_dims": (1,)})
    coordinate_mask: Tensor = field()
    coordinate_atom_index: Tensor = field()
    chain_span: Tensor = field()
    chain_equivalence_index: Tensor = field()
    symmetry_atom_index: Tensor = field(metadata={"ragged_dims": (0, 1)})
    symmetry_permutation: Tensor = field(metadata={"ragged_dims": (0, 1, 2)})
    residue_type: Tensor = field()
    b_factor: Tensor = field()
    b_factor_mask: Tensor = field()


@tensorclass
class BoltzGenInput:
    r"""
    Input tensors for BoltzGen.

    Attributes:
        atom_index: Model-row to canonical-atom identity mapping. Synthetic
            side-chain rows contain ``-1``.
        bond_atom_index: Inter-component model-row bond endpoints.
        bond_mask: Valid inter-component bond mask.
        token_mask: Boolean token validity mask with shape ``(B, N_token)``.
        residue_index: Chain-local residue index used by relative-position features.
        chain_index: Chain ids mapped to contiguous integer indices.
        entity_index: Entity ids shared by chains with the same sequence.
        symmetry_index: Symmetry-copy ids for relative-position features.
        token_index: Token ids in structure order.
        atom_features: Per-atom reference features.
        atom_to_token: Token index for each atom.
        atom_mask: Boolean model-row existence mask, independent of coordinate availability.
        reference_positions: Centered reference-conformer atom coordinates.
        reference_space_id: Reference-conformer group id for each atom.
        atom_token_index: Per-token atom offset for each atom.
        token_center_atom_index: Center atom index for each token.
        residue_type_features: Query residue type one-hot features.
        msa_profile: Single-sequence MSA profile features.
        deletion_mean: Per-token deletion mean features.
        token_bonds: Token-level covalent adjacency ``(B, N, N, 1)`` (trailing singleton per the featurizer).
        type_bonds: Token-level bond type ids.
        contact_conditioning: Pairwise contact-conditioning class one-hot features.
        contact_threshold: Pairwise contact threshold values.
        molecule_type: Molecular category IDs with shape ``(B, N)``.
        center_coordinates: Per-token representative atom coordinates.
        token_to_bb4_atoms: Per-token ``(N, CA, C, O)`` atom indices.
        atom_coordinates: Atom coordinates used by geometric conditioning features; never a training-label fallback.
        atom_coordinate_mask: Required boolean coordinate-availability mask with shape ``(B, A)``;
            false rows carry no geometric evidence, even when the atom exists.
        token_distance_mask: Pairwise token-distance conditioning visibility, independent of coordinate availability.
        frame_atom_index: Optional frame atom indices for frame-aligned losses.
        method_feature: Optional experimental-method ids.
        modified: Optional modified-residue flags.
        cyclic_period: Optional cyclic-position periods.
        msa_tokens: Optional integer MSA token ids.
        has_deletion: Optional MSA deletion flags.
        deletion_value: Optional MSA deletion values.
        msa_paired: Optional paired-MSA flags.
        msa_mask: Optional MSA validity mask.
        template_residue_type_features: Optional template residue-type features.
        template_frame_rotations: Optional template frame rotations.
        template_frame_translations: Optional template frame translations.
        template_frame_mask: Optional template frame validity mask.
        template_pseudo_beta_positions: Optional template pseudo-beta positions.
        template_alpha_carbon_positions: Optional template alpha-carbon positions.
        template_pseudo_beta_mask: Optional template pseudo-beta validity mask.
        template_mask: Optional template validity mask.
        template_center_mask: Validity mask for ``template_alpha_carbon_positions``. Required with template features.
        template_visibility_index: Optional int64 physical placement-frame IDs; -1 is unavailable.
        binding_type: Optional binding conditioning ids.
        design_mask: Optional token mask selecting designable positions.
        chain_design_mask: Optional token mask selecting the complete covalently
            connected design component. Confidence inputs must provide it.
        secondary_structure_type: Optional secondary-structure conditioning ids.
    """

    atom_index: Tensor = field()
    bond_atom_index: Tensor = field()
    bond_mask: Tensor = field()
    token_mask: Tensor = field()
    residue_index: Tensor = field()
    chain_index: Tensor = field()
    entity_index: Tensor = field()
    symmetry_index: Tensor = field()
    token_index: Tensor = field()
    atom_features: Tensor = field()
    atom_to_token: Tensor = field()
    atom_mask: Tensor = field()
    reference_positions: Tensor = field()
    reference_space_id: Tensor = field()
    atom_token_index: Tensor = field()
    token_center_atom_index: Tensor = field()
    residue_type_features: Tensor = field()
    msa_profile: Tensor = field()
    deletion_mean: Tensor = field()
    token_bonds: Tensor = field(metadata={"ragged_dims": (0, 1)})
    type_bonds: Tensor = field(metadata={"ragged_dims": (0, 1)})
    contact_conditioning: Tensor = field(metadata={"ragged_dims": (0, 1)})
    contact_threshold: Tensor = field(metadata={"ragged_dims": (0, 1)})
    molecule_type: Tensor = field()
    center_coordinates: Tensor = field()
    token_to_bb4_atoms: Tensor = field()
    atom_coordinates: Tensor = field()
    atom_coordinate_mask: Tensor = field()
    token_distance_mask: Tensor = field(metadata={"ragged_dims": (0, 1)})
    frame_atom_index: Tensor | None = None
    method_feature: Tensor | None = None
    modified: Tensor | None = None
    cyclic_period: Tensor | None = None
    msa_tokens: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    has_deletion: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    deletion_value: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    msa_paired: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    msa_mask: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    template_residue_type_features: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    template_frame_rotations: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    template_frame_translations: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    template_frame_mask: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    template_pseudo_beta_positions: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    template_alpha_carbon_positions: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    template_pseudo_beta_mask: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    template_mask: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    template_center_mask: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    template_visibility_index: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    binding_type: Tensor | None = None
    design_mask: Tensor | None = None
    chain_design_mask: Tensor | None = None
    secondary_structure_type: Tensor | None = None


@tensorclass
class BoltzGenInverseFoldingInput:
    r"""
    Tensor and canonical-graph input for BoltzGen inverse folding.

    ``B`` is batch size, ``N`` token count, and ``A`` atom count.

    Attributes:
        atom_index: Model-row to canonical-atom identity mapping.
        native_token_index: Prepared unmasked native class with shape ``(B, N)``.
            Sampling that same class requests retention of the actual source graph.
        token_mask: Valid-token mask with shape ``(B, N)``.
        residue_index: Chain-local residue indices with shape ``(B, N)``.
        chain_index: Molecular-instance indices with shape ``(B, N)``.
        atom_features: Reference atom features with shape ``(B, A, C_atom)``.
        atom_to_token: Token index for each atom with shape ``(B, A)``.
        atom_mask: Boolean model-row existence mask with shape ``(B, A)``,
            independent of coordinate availability.
        reference_positions: Reference conformer coordinates with shape
            ``(B, A, 3)`` in angstroms.
        reference_space_id: Reference conformer group IDs with shape ``(B, A)``.
        residue_type_features: Residue-type features with shape ``(B, N, C_residue)``.
        msa_profile: Per-token MSA profile with shape ``(B, N, C_msa)``.
        deletion_mean: Per-token mean deletion values with shape ``(B, N)``.
        token_bonds: Token-level bond adjacency with shape ``(B, N, N, 1)``.
        type_bonds: Token-pair bond type IDs with shape ``(B, N, N)``.
        molecule_type: Molecular category IDs with shape ``(B, N)``.
        center_coordinates: Representative token coordinates with shape ``(B, N, 3)``.
        token_to_bb4_atoms: Backbone atom indices with shape ``(B, N, 4)``.
        atom_coordinates: Atom coordinates with shape ``(B, A, 3)`` in angstroms.
        atom_coordinate_mask: Required boolean coordinate-availability mask with shape ``(B, A)``;
            false rows carry no geometric evidence, even when the atom exists.
        token_resolved_mask: Mask selecting tokens whose representative atom is
            resolved in the fixed structure.
        design_mask: Mask selecting positions to redesign.
        allowed_token_mask: Allowed canonical-class mask with shape ``(B, N, V)``.
        symmetric_group: Sequence-symmetry group IDs with shape ``(B, N)``;
            zero means untied.
        method_feature: Optional experimental-method features.
        modified: Optional modified-residue flags.
        cyclic_period: Optional cyclic-position periods.
    """

    atom_index: Tensor = field()
    native_token_index: Tensor = field()
    token_mask: Tensor = field()
    residue_index: Tensor = field()
    chain_index: Tensor = field()
    atom_features: Tensor = field()
    atom_to_token: Tensor = field()
    atom_mask: Tensor = field()
    reference_positions: Tensor = field()
    reference_space_id: Tensor = field()
    residue_type_features: Tensor = field()
    msa_profile: Tensor = field()
    deletion_mean: Tensor = field()
    token_bonds: Tensor = field(metadata={"ragged_dims": (0, 1)})
    type_bonds: Tensor = field(metadata={"ragged_dims": (0, 1)})
    molecule_type: Tensor = field()
    center_coordinates: Tensor = field()
    token_to_bb4_atoms: Tensor = field()
    atom_coordinates: Tensor = field()
    atom_coordinate_mask: Tensor = field()
    token_resolved_mask: Tensor = field()
    design_mask: Tensor = field()
    allowed_token_mask: Tensor = field()
    symmetric_group: Tensor = field()
    method_feature: Tensor | None = None
    modified: Tensor | None = None
    cyclic_period: Tensor | None = None


_BoltzGenInputT = TypeVar("_BoltzGenInputT", BoltzGenInput, BoltzGenInverseFoldingInput)


class BoltzGenConfidenceOutput(TensorCollection):
    r"""
    Raw BoltzGen confidence predictions and derived values.

    ``Q`` is the token count for token-level confidence and the realized atom count for atom-level confidence.
    The two axes of chain-pair tensors use dense zero-based input chain indices.

    Attributes:
        pae_logits: Token-pair aligned-error logits with shape ``(B, S, N, N, D_pae)``.
        pde_logits: Token-pair distance-error logits with shape ``(B, S, N, N, D_pde)``.
        plddt_logits: Confidence logits with shape ``(B, S, Q, D_plddt)``.
        resolved_logits: Logits in ``[unresolved, resolved]`` order with shape ``(B, S, Q, 2)``.
        pae: Expected PAE in angstroms with shape ``(B, S, N, N)``.
        pde: Expected PDE in angstroms with shape ``(B, S, N, N)``.
        plddt: Expected pLDDT values on the ``0--100`` scale with shape ``(B, S, Q)``.
        mean_plddt: Mean complex pLDDT with shape ``(B, S)``.
        complex_iplddt: Interface-weighted pLDDT with shape ``(B, S)``.
        confidence_score: Ranking confidence with shape ``(B, S)``.
        complex_pde: Distogram-contact-weighted PDE with shape ``(B, S)``.
        complex_ipde: Interface distogram-contact-weighted PDE with shape ``(B, S)``.
        interaction_pae: Mean expected PAE between exact designed components and target, with shape ``(B, S)``.
        min_design_to_target_pae: Minimum expected PAE between exact designed components and target, with shape
            ``(B, S)``.
        min_interaction_pae: Minimum expected PAE between the covalently propagated design component and target,
            with shape ``(B, S)``.
        protein_pae_value_weighted: Contact-weighted mean protein PAE with shape ``(B, S)``.
        ligand_pae_value_weighted: Contact-weighted mean ligand PAE with shape ``(B, S)``.
        interface_pae_value_weighted: Contact-weighted mean protein-ligand interface PAE with shape ``(B, S)``.
        protein_pae_value_unweighted: Mean protein PAE with shape ``(B, S)``.
        ligand_pae_value_unweighted: Mean ligand PAE with shape ``(B, S)``.
        interface_pae_value_unweighted: Mean protein-ligand interface PAE with shape ``(B, S)``.
        ptm: Predicted TM score with shape ``(B, S)``.
        iptm: Interface predicted TM score with shape ``(B, S)``.
        ligand_iptm: Protein-ligand predicted TM score with shape ``(B, S)``.
        protein_iptm: Protein-protein predicted TM score with shape ``(B, S)``.
        chain_pair_iptm: Directed chain-pair predicted TM scores with shape ``(B, S, C, C)``.
        design_to_target_iptm: Exact designed-component to target predicted TM score with shape ``(B, S)``.
        design_residue_iptm: Predicted TM score between exact designed residues and tokens in other chains, with shape
            ``(B, S)``.
        design_iptm: Predicted TM score between the covalently propagated design component and target, with shape
            ``(B, S)``.
        design_iiptm: Predicted TM score between target and the spatially interacting part of the design component,
            with shape ``(B, S)``.
        target_ptm: Target-only predicted TM score with shape ``(B, S)``.
        design_ptm: Design-component-only predicted TM score with shape ``(B, S)``.
        design_ipsae_min: Minimum of the two directional design/target iPSAE scores with shape ``(B, S)``.
        design_to_target_ipsae: Design-to-target iPSAE with shape ``(B, S)``.
        target_to_design_ipsae: Target-to-design iPSAE with shape ``(B, S)``.
        chain_pair_ipsae: Directed chain-pair iPSAE scores with shape ``(B, S, C, C)``.
        confidence_single: Optional confidence single representation with shape ``(B, S, N, C_single)``.
        confidence_pair: Optional confidence pair representation with shape ``(B, S, N, N, C_pair)``.
    """

    pae_logits: Tensor
    pde_logits: Tensor
    plddt_logits: Tensor
    resolved_logits: Tensor
    pae: Tensor
    pde: Tensor
    plddt: Tensor
    mean_plddt: Tensor
    complex_iplddt: Tensor
    confidence_score: Tensor
    complex_pde: Tensor
    complex_ipde: Tensor
    interaction_pae: Tensor
    min_design_to_target_pae: Tensor
    min_interaction_pae: Tensor
    protein_pae_value_weighted: Tensor
    ligand_pae_value_weighted: Tensor
    interface_pae_value_weighted: Tensor
    protein_pae_value_unweighted: Tensor
    ligand_pae_value_unweighted: Tensor
    interface_pae_value_unweighted: Tensor
    ptm: Tensor
    iptm: Tensor
    ligand_iptm: Tensor
    protein_iptm: Tensor
    chain_pair_iptm: Tensor
    design_to_target_iptm: Tensor
    design_residue_iptm: Tensor
    design_iptm: Tensor
    design_iiptm: Tensor
    target_ptm: Tensor
    design_ptm: Tensor
    design_ipsae_min: Tensor
    design_to_target_ipsae: Tensor
    target_to_design_ipsae: Tensor
    chain_pair_ipsae: Tensor
    confidence_single: OptionalTensor
    confidence_pair: OptionalTensor


class BoltzGenSamplingOutput(TensorCollection):
    r"""
    Predictions from one BoltzGen reverse-diffusion sampling call.

    Attributes:
        single: Trunk single representation with shape ``(B, N, single_size)``.
        pair: Trunk pair representation with shape ``(B, N, N, pair_size)``.
        coordinates: Sampled atom coordinates with shape ``(B, S, A, 3)`` in
            angstroms.
        distogram_logits: Token-pair distance logits with shape ``(B, N, N, D)``.
        b_factor_logits: Per-token B-factor logits with shape ``(B, N, D_b_factor)``.
        coordinate_trajectory: Initial/current coordinate states with shape
            ``(B, S, K + 1, A, 3)``, when requested.
        denoised_coordinate_trajectory: Per-step denoised ``x0`` predictions
            with shape ``(B, S, K, A, 3)``, when requested.
        pae_logits: Optional predicted-aligned-error logits when evaluated with a confidence head.
        pde_logits: Optional predicted-distance-error logits when evaluated with a confidence head.
        plddt_logits: Optional pLDDT logits when evaluated with a confidence head.
        resolved_logits: Optional resolved-state logits when evaluated with a confidence head.
        pae: Optional expected aligned error when evaluated with a confidence head.
        pde: Optional expected distance error when evaluated with a confidence head.
        plddt: Optional pLDDT scores when evaluated with a confidence head.
        mean_plddt: Optional mean pLDDT when evaluated with a confidence head.
        complex_iplddt: Optional interface-weighted pLDDT when evaluated with a confidence head.
        confidence_score: Optional composite confidence score when evaluated with a confidence head.
        complex_pde: Optional mean PDE when evaluated with a confidence head.
        complex_ipde: Optional interface-weighted PDE when evaluated with a confidence head.
        interaction_pae: Optional mean cross-chain PAE when evaluated with a confidence head.
        min_design_to_target_pae: Optional minimum design-to-target PAE when evaluated with a confidence head.
        min_interaction_pae: Optional minimum cross-chain PAE when evaluated with a confidence head.
        protein_pae_value_weighted: Optional contact-weighted protein PAE when evaluated with a confidence head.
        ligand_pae_value_weighted: Optional contact-weighted ligand PAE when evaluated with a confidence head.
        interface_pae_value_weighted: Optional contact-weighted interface PAE when evaluated with a confidence head.
        protein_pae_value_unweighted: Optional mean protein PAE when evaluated with a confidence head.
        ligand_pae_value_unweighted: Optional mean ligand PAE when evaluated with a confidence head.
        interface_pae_value_unweighted: Optional mean interface PAE when evaluated with a confidence head.
        ptm: Optional predicted TM score when evaluated with a confidence head.
        iptm: Optional interface predicted TM score when evaluated with a confidence head.
        ligand_iptm: Optional protein-ligand predicted TM score when evaluated with a confidence head.
        protein_iptm: Optional protein-protein predicted TM score when evaluated with a confidence head.
        chain_pair_iptm: Optional chain-pair predicted TM scores when evaluated with a confidence head.
        design_to_target_iptm: Optional design-to-target iPTM when evaluated with a confidence head.
        design_residue_iptm: Optional design-residue iPTM when evaluated with a confidence head.
        design_iptm: Optional design-component iPTM when evaluated with a confidence head.
        design_iiptm: Optional interacting-design iPTM when evaluated with a confidence head.
        target_ptm: Optional target-only pTM when evaluated with a confidence head.
        design_ptm: Optional design-only pTM when evaluated with a confidence head.
        design_ipsae_min: Optional minimum directional design/target iPSAE when evaluated with a confidence head.
        design_to_target_ipsae: Optional design-to-target iPSAE when evaluated with a confidence head.
        target_to_design_ipsae: Optional target-to-design iPSAE when evaluated with a confidence head.
        chain_pair_ipsae: Optional chain-pair iPSAE scores when evaluated with a confidence head.
        confidence_single: Optional confidence single representation when retained.
        confidence_pair: Optional confidence pair representation when retained.
    """

    single: Tensor
    pair: Tensor
    coordinates: Tensor
    distogram_logits: Tensor
    b_factor_logits: Tensor
    coordinate_trajectory: OptionalTensor
    denoised_coordinate_trajectory: OptionalTensor
    pae_logits: OptionalTensor
    pde_logits: OptionalTensor
    plddt_logits: OptionalTensor
    resolved_logits: OptionalTensor
    pae: OptionalTensor
    pde: OptionalTensor
    plddt: OptionalTensor
    mean_plddt: OptionalTensor
    complex_iplddt: OptionalTensor
    confidence_score: OptionalTensor
    complex_pde: OptionalTensor
    complex_ipde: OptionalTensor
    interaction_pae: OptionalTensor
    min_design_to_target_pae: OptionalTensor
    min_interaction_pae: OptionalTensor
    protein_pae_value_weighted: OptionalTensor
    ligand_pae_value_weighted: OptionalTensor
    interface_pae_value_weighted: OptionalTensor
    protein_pae_value_unweighted: OptionalTensor
    ligand_pae_value_unweighted: OptionalTensor
    interface_pae_value_unweighted: OptionalTensor
    ptm: OptionalTensor
    iptm: OptionalTensor
    ligand_iptm: OptionalTensor
    protein_iptm: OptionalTensor
    chain_pair_iptm: OptionalTensor
    design_to_target_iptm: OptionalTensor
    design_residue_iptm: OptionalTensor
    design_iptm: OptionalTensor
    design_iiptm: OptionalTensor
    target_ptm: OptionalTensor
    design_ptm: OptionalTensor
    design_ipsae_min: OptionalTensor
    design_to_target_ipsae: OptionalTensor
    target_to_design_ipsae: OptionalTensor
    chain_pair_ipsae: OptionalTensor
    confidence_single: OptionalTensor
    confidence_pair: OptionalTensor


class BoltzGenResidueTypeSamplingOutput(BoltzGenSamplingOutput):
    r"""
    BoltzGen sampling predictions with required residue-type logits.

    Attributes:
        residue_type_logits: Residue-type logits with shape ``(B, S, N, V)``.
    """

    residue_type_logits: Tensor


class BoltzGenOutput(TensorCollection):
    r"""
    Predictions from one BoltzGen training denoising pass.

    Attributes:
        single: Trunk single representation with shape ``(B, N, single_size)``.
        pair: Trunk pair representation with shape ``(B, N, N, pair_size)``.
        coordinates: Denoised atom coordinates with shape ``(B, S, A, 3)`` in
            angstroms.
        distogram_logits: Token-pair distance logits with shape ``(B, N, N, D)``.
        b_factor_logits: Per-token B-factor logits with shape ``(B, N, D_b_factor)``.
        augmented_target_coordinates: Training targets after rigid augmentation,
            with shape ``(B, S, A, 3)`` in angstroms.
        noise_level: Training noise standard deviations with shape ``(B, S)`` in angstroms.
    """

    single: Tensor
    pair: Tensor
    coordinates: Tensor
    distogram_logits: Tensor
    b_factor_logits: Tensor
    augmented_target_coordinates: Tensor
    noise_level: Tensor


class BoltzGenResidueTypeOutput(BoltzGenOutput):
    r"""
    BoltzGen training predictions with required residue-type logits.

    Attributes:
        residue_type_logits: Residue-type logits with shape ``(B, S, N, V)``.
    """

    residue_type_logits: Tensor


class BoltzGenInverseFoldingOutput(TensorCollection):
    r"""
    Logit predictions from one BoltzGen inverse-folding forward pass.

    Attributes:
        logits: Per-token amino-acid logits with shape ``(B, N, V)``.
    """

    logits: Tensor


class BoltzGenInverseFoldingDesignOutput(TensorCollection):
    r"""
    Predictions from one BoltzGen inverse-folding design pass.

    Attributes:
        logits: Per-token amino-acid logits with shape ``(B, N, V)``.
        sequence_tokens: Sampled amino-acid token IDs with shape ``(B, N)``.
    """

    logits: Tensor
    sequence_tokens: Tensor


class BoltzGenTrainingOutput(NamedTuple):
    r"""Tensor outputs of one stochastic BoltzGen training denoising pass."""

    single: Tensor
    pair: Tensor
    coordinates: Tensor
    distogram_logits: Tensor
    b_factor_logits: Tensor
    augmented_target_coordinates: Tensor
    noise_level: Tensor
    residue_type_logits: Tensor | None
