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

r"""PyTorch Boltz model."""

from __future__ import annotations

import math
import operator
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from enum import IntEnum
from functools import partial
from typing import NamedTuple, cast

import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from tensordict import tensorclass
from torch import Tensor, nn

from ...data.atom import LocalAtomWindowInfo
from ...data.molecular import ComponentRef
from ...data.tokenization import TOKENS
from ...errors import RequestRef, fail
from ...functions import pair_mask_from_token_mask, pairwise_distance, weighted_mean
from ...functions.atom.coordinates import gather_atoms_by_index
from ...functions.batch import insert_sample_axis
from ...functions.diffusion.edm import edm_loss_weight, lognormal_training_noise
from ...functions.diffusion.sampling import draw_normal, draw_normal_like
from ...functions.diffusion.schedule import karras_noise_schedule
from ...functions.embedding.position import generate_relative_position_features
from ...functions.geometry import rotate_vectors, uniform_random_rotation, weighted_rigid_align
from ...functions.msa import categorical_msa_projection
from ...metrics import (
    categorical_mean,
    chain_pair_tm_scores,
    interface_confidence_weights,
    plddt_from_logits,
    predicted_tm_score,
    tm_weight_from_pae,
)
from ...modules.atom.encoders import (
    AtomPairEncoder,
    AtomToTokenEncoder,
    CoordinateAtomToTokenEncoder,
    TokenToAtomDecoder,
    TrunkToAtomConditioning,
)
from ...modules.atom.window import LocalAtomWindowing
from ...modules.attention import PerBlockPairBiasProjection
from ...modules.diffusion.conditioning import PairwiseConditioning, SingleConditioning
from ...modules.diffusion.edm import EdmPreconditioner
from ...modules.embedding.fourier import FrozenFourierEmbedding
from ...modules.embedding.normalized import NormalizedFeatureProjection
from ...modules.embedding.position import RelativePositionEmbedder
from ...modules.guidance import steering_features
from ...modules.head.confidence import TokenConfidenceOutputHead
from ...modules.head.distogram import DistogramHead
from ...modules.msa import MsaPairBlock
from ...modules.normalization import LayerNorm
from ...modules.pair import LineDropoutTrianglePairUpdateBlock, TrianglePairUpdateStack
from ...modules.pairformer import LineDropoutPairformerBlock, PairformerStack
from ...modules.potential import (
    ParameterSchedule,
    Potential,
    PotentialLowering,
    ResolvedPotential,
    physical_guidance_potentials,
)
from ...modules.transformer import (
    ConditionedTransformerEncoder,
    ConditionedTransformerEncoderBlock,
)
from ...modules.transition import TripleProductConditionedTransition
from ..base import Model
from ..processing import (
    gather_model_coordinates,
    project_model_categories,
    project_model_coordinates,
    project_model_features,
)
from ..tensors import OptionalTensor, TensorCollection
from .config import Boltz1Config, Boltz1DenoiserConfig


class Boltz1Model(Model):
    r"""
    Predict biomolecular complex structures with Boltz.

    Training ``forward`` accepts [`Boltz1Input`][] and [`Boltz1StructureTarget`][].
    It returns [`Boltz1Output`][].
    Sampling returns [`Boltz1SamplingOutput`][].
    [`Boltz1Pipeline`][ofoldx.models.boltz1.Boltz1Pipeline] prepares inputs and
    decodes sampling tensors into public results.

    Args:
        config: Model architecture and inference configuration.

    Examples:
        >>> import torch
        >>> from ofoldx.models.boltz1 import Boltz1Config, Boltz1Model
        >>> with torch.device("meta"):
        ...     model = Boltz1Model(Boltz1Config())
        >>> model.training
        True
    """

    config_class = Boltz1Config
    config: Boltz1Config

    def __init__(self, config: Boltz1Config | None = None) -> None:
        config = self.config_class() if config is None else config
        super().__init__(config)
        single_size, pair_size = config.single_size, config.pair_size
        input_embeddings_config = config.input_embeddings
        input_size = single_size + 2 * len(TOKENS) + 1 + len(Boltz1PocketClass)
        trunk = config.trunk

        self.input_embeddings = Boltz1InputEmbeddings(
            single_size=single_size,
            atom_hidden_size=config.atom_hidden_size,
            atom_pair_hidden_size=config.atom_pair_hidden_size,
            atom_feature_size=config.atom_feature_size,
            num_query_atoms=config.denoiser.num_query_atoms,
            num_key_atoms=config.denoiser.num_key_atoms,
            num_atom_encoder_blocks=input_embeddings_config.num_atom_encoder_blocks,
            num_atom_encoder_attention_heads=input_embeddings_config.num_atom_encoder_attention_heads,
            use_atom_encoder=input_embeddings_config.use_atom_encoder,
            backend="auto",
        )

        self.single_init_projection = nn.Linear(input_size, single_size, bias=False)
        self.pair_left_projection = nn.Linear(input_size, pair_size, bias=False)
        self.pair_right_projection = nn.Linear(input_size, pair_size, bias=False)
        self.relative_position_embedder = RelativePositionEmbedder(config.relative_position_size, pair_size)
        self.token_bond_projection = nn.Linear(1, pair_size, bias=False)

        self.single_recycle_norm = LayerNorm(single_size)
        self.single_recycle_projection = nn.Linear(single_size, single_size, bias=False)
        self.pair_recycle_norm = LayerNorm(pair_size)
        self.pair_recycle_projection = nn.Linear(pair_size, pair_size, bias=False)

        self.msa_trunk: Boltz1MsaTrunk | None = None
        if config.use_msa:
            self.msa_trunk = Boltz1MsaTrunk(
                single_size=input_size,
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
        self.pairformer_stack: PairformerStack | None = None
        self.pair_update_stack: TrianglePairUpdateStack | None = None
        if trunk.update_single:
            self.pairformer_stack = PairformerStack(
                num_blocks=trunk.num_pairformer_blocks,
                single_size=single_size,
                pair_size=pair_size,
                triangle_attention_head_size=trunk.trunk_triangle_attention_head_size,
                num_triangle_attention_heads=trunk.num_trunk_triangle_attention_heads,
                num_pair_attention_heads=trunk.num_pair_attention_heads,
                dropout=trunk.trunk_pair_dropout,
                checkpoint_group_size=trunk.checkpoint_group_size,
                block=LineDropoutPairformerBlock,
                backend="auto",
            )
        else:
            self.pair_update_stack = TrianglePairUpdateStack(
                num_blocks=trunk.num_pairformer_blocks,
                pair_size=pair_size,
                triangle_attention_head_size=trunk.trunk_triangle_attention_head_size,
                num_triangle_attention_heads=trunk.num_trunk_triangle_attention_heads,
                dropout=trunk.trunk_pair_dropout,
                block=LineDropoutTrianglePairUpdateBlock,
                backend="auto",
            )
        self.distogram_head = DistogramHead(
            pair_size=pair_size,
            num_bins=config.num_distogram_bins,
        )

        denoiser_config = config.denoiser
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
            atom_feature_bias=False,
            backend="auto",
        )
        denoiser = Boltz1CoordinateDenoiser(
            input_size=input_size,
            single_size=single_size,
            atom_hidden_size=denoiser_config.atom_hidden_size,
            fourier_embedding_size=config.fourier_embedding_size,
            num_atom_encoder_blocks=denoiser_config.num_atom_encoder_blocks,
            num_atom_encoder_attention_heads=denoiser_config.num_atom_attention_heads,
            num_token_encoder_blocks=denoiser_config.num_token_encoder_blocks,
            num_token_encoder_attention_heads=denoiser_config.num_token_encoder_attention_heads,
            num_atom_decoder_blocks=denoiser_config.num_atom_decoder_blocks,
            num_atom_decoder_attention_heads=denoiser_config.num_atom_attention_heads,
            num_conditioning_transitions=denoiser_config.num_conditioning_transitions,
            backend="auto",
        )
        self.coordinate_diffusion = Boltz1CoordinateDiffusion(
            denoiser,
            config,
            element_slice=config.atom_features.element_slice,
            sigma_data=denoiser_config.sigma_data,
            align_reverse_diffusion=denoiser_config.align_reverse_diffusion,
            accumulate_token_representations=config.confidence.enabled and config.confidence.use_single_diffusion,
            token_size=single_size,
            fourier_embedding_size=config.fourier_embedding_size,
        )

        confidence = config.confidence
        self.confidence_head: Boltz1TrunkImitationConfidenceHead | Boltz1TrunkReuseConfidenceHead | None = None
        if confidence.enabled:
            if confidence.imitate_trunk:
                self.confidence_head = Boltz1TrunkImitationConfidenceHead(
                    input_size=input_size,
                    single_size=single_size,
                    pair_size=pair_size,
                    atom_hidden_size=config.atom_hidden_size,
                    atom_pair_hidden_size=config.atom_pair_hidden_size,
                    atom_feature_size=config.atom_feature_size,
                    num_query_atoms=denoiser_config.num_query_atoms,
                    num_key_atoms=denoiser_config.num_key_atoms,
                    num_atom_encoder_blocks=input_embeddings_config.num_atom_encoder_blocks,
                    num_atom_encoder_attention_heads=input_embeddings_config.num_atom_encoder_attention_heads,
                    num_blocks=trunk.num_pairformer_blocks,
                    num_pair_attention_heads=trunk.num_pair_attention_heads,
                    num_distogram_bins=confidence.num_distogram_bins,
                    max_distance=confidence.max_distance,
                    num_plddt_bins=confidence.num_plddt_bins,
                    num_pae_bins=confidence.num_pae_bins,
                    num_pde_bins=confidence.num_pde_bins,
                    compute_pae=confidence.compute_pae,
                    add_single_to_pair_product=confidence.add_single_to_pair_product,
                    use_single_diffusion=confidence.use_single_diffusion,
                    ranking_plddt_weight=confidence.ranking_plddt_weight,
                    ranking_ptm_weight=confidence.ranking_ptm_weight,
                    use_atom_encoder=input_embeddings_config.use_atom_encoder,
                    use_msa=config.use_msa,
                    msa_size=trunk.msa_size,
                    use_paired_feature=trunk.use_paired_feature,
                    num_msa_blocks=trunk.num_msa_blocks,
                    outer_product_hidden_size=trunk.msa_outer_product_hidden_size,
                    msa_dropout=trunk.msa_dropout,
                    msa_pair_dropout=trunk.msa_pair_dropout,
                    pair_dropout=trunk.trunk_pair_dropout,
                    update_single=trunk.update_single,
                    num_msa_attention_heads=trunk.num_msa_attention_heads,
                    msa_attention_head_size=trunk.msa_attention_head_size,
                    msa_triangle_attention_head_size=trunk.msa_triangle_attention_head_size,
                    num_msa_triangle_attention_heads=trunk.num_msa_triangle_attention_heads,
                    triangle_attention_head_size=trunk.trunk_triangle_attention_head_size,
                    num_triangle_attention_heads=trunk.num_trunk_triangle_attention_heads,
                    max_relative_residue=config.max_relative_residue,
                    max_relative_chain=config.max_relative_chain,
                    checkpoint_group_size=trunk.checkpoint_group_size,
                    backend="auto",
                )
            else:
                self.confidence_head = Boltz1TrunkReuseConfidenceHead(
                    input_size=input_size,
                    single_size=single_size,
                    pair_size=pair_size,
                    num_blocks=confidence.num_pairformer_blocks,
                    num_pair_attention_heads=confidence.num_pair_attention_heads,
                    triangle_attention_head_size=confidence.triangle_attention_head_size,
                    num_triangle_attention_heads=confidence.num_triangle_attention_heads,
                    num_distogram_bins=confidence.num_distogram_bins,
                    max_distance=confidence.max_distance,
                    num_plddt_bins=confidence.num_plddt_bins,
                    num_pae_bins=confidence.num_pae_bins,
                    num_pde_bins=confidence.num_pde_bins,
                    compute_pae=confidence.compute_pae,
                    add_single_to_pair_product=confidence.add_single_to_pair_product,
                    add_single_input_to_single=confidence.add_single_input_to_single,
                    add_pair_input_to_pair=confidence.add_pair_input_to_pair,
                    use_single_diffusion=confidence.use_single_diffusion,
                    ranking_plddt_weight=confidence.ranking_plddt_weight,
                    ranking_ptm_weight=confidence.ranking_ptm_weight,
                    pair_dropout=confidence.pair_dropout,
                    update_single=confidence.update_single,
                    max_relative_residue=config.max_relative_residue,
                    max_relative_chain=config.max_relative_chain,
                    checkpoint_group_size=confidence.checkpoint_group_size,
                    backend="auto",
                )
        self.post_init()

    def initialize_parameters(self) -> None:
        r"""Zero-initialize recycling projections."""
        nn.init.zeros_(self.single_recycle_projection.weight)
        nn.init.zeros_(self.pair_recycle_projection.weight)

    def forward(
        self,
        input: Boltz1Input,
        target: Boltz1StructureTarget,
        *,
        num_samples: int = 1,
        sample_chunk_size: int | None = None,
        synchronize_noise_levels: bool = True,
        coordinate_augmentation: bool = True,
        augmentation_translation_scale: float = 1.0,
        noise_log_mean: float = -1.2,
        noise_log_std: float = 1.5,
        num_recycles: int | None = None,
        msa_max_depth: int | None = None,
        compute_confidence: bool = False,
        num_sampling_steps: int | None = None,
        generator: torch.Generator | None = None,
    ) -> Boltz1Output:
        r"""
        Denoise randomly corrupted target coordinates for diffusion training.

        Args:
            input: Model-visible structure and evidence features.
            target: Canonical target structure before cropping.
            num_samples: Number ``S`` of independently corrupted copies per input.
            sample_chunk_size: Maximum samples per input evaluated by one
                denoiser call. ``None`` evaluates all samples together.
            synchronize_noise_levels: Whether samples from one example share sigma.
            coordinate_augmentation: Whether to apply random rigid augmentation.
            augmentation_translation_scale: Standard deviation of augmentation
                translations in angstroms.
            noise_log_mean: Mean of the log-normal noise distribution.
            noise_log_std: Standard deviation of the log-normal noise distribution.
            num_recycles: Number of trunk passes, including the initial pass. ``None`` uses the configured value.
            msa_max_depth: Optional MSA rows sampled independently for every
                MSA-module invocation. ``None`` retains every processed row.
            compute_confidence: Whether to evaluate the confidence head on detached
                trunk representations and coordinates.
            num_sampling_steps: Sampling transitions used when ``compute_confidence``
                is enabled and the confidence head requires diffusion token features.
            generator: Optional generator for MSA row sampling, rigid augmentation, log-normal noise levels,
                and Gaussian coordinate noise.

        Returns:
            Trunk single and pair representations, denoised and augmented target coordinates with shape
                ``(B, S, A, 3)``, noise levels with shape ``(B, S)`` in angstroms, and distogram logits with shape
                ``(B, N, N, D)``. Includes optional confidence logits when ``compute_confidence`` is enabled.
        """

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
        representations = self._run_trunk(
            input,
            num_recycles=num_recycles,
            msa_max_depth=msa_max_depth,
            generator=generator,
        )
        conditioning = self._build_denoiser_conditioning(representations, input)
        target_coordinates, target_mask = _gather_boltz1_structure_target(
            target,
            input,
        )
        denoised_coordinates, augmented_target_coordinates, noise_level = self.coordinate_diffusion.denoise_training(
            target_coordinates,
            input.atom_mask,
            coordinate_mask=target_mask,
            num_samples=num_samples,
            sample_chunk_size=sample_chunk_size,
            synchronize_noise_levels=synchronize_noise_levels,
            coordinate_augmentation=coordinate_augmentation,
            augmentation_translation_scale=augmentation_translation_scale,
            noise_log_mean=noise_log_mean,
            noise_log_std=noise_log_std,
            generator=generator,
            single_inputs=representations.single_inputs,
            single_trunk=representations.single,
            conditioning=conditioning,
            atom_to_token=input.atom_to_token,
            token_mask=input.token_mask,
        )
        confidence_fields: dict[str, Tensor] = {}
        if compute_confidence and self.confidence_head is not None:
            diffusion_token_representations: Tensor | None = None
            if self.config.confidence.use_single_diffusion:
                with torch.no_grad():
                    confidence_coordinates, diffusion_token_representations = self._sample_coordinates(
                        representations,
                        input,
                        num_sampling_steps=num_sampling_steps,
                        step_scale=None,
                        num_samples=num_samples,
                        sample_chunk_size=sample_chunk_size,
                        return_token_representations=True,
                        generator=generator,
                    )
                confidence_coordinates = confidence_coordinates.detach()
                confidence_fields["sample_coordinates"] = confidence_coordinates
                if diffusion_token_representations is not None:
                    diffusion_token_representations = diffusion_token_representations.detach()
            else:
                confidence_coordinates = denoised_coordinates.detach()
            detached_representations = Boltz1TrunkOutput(
                single_inputs=representations.single_inputs.detach(),
                single=representations.single.detach(),
                pair=representations.pair.detach(),
                distogram_logits=representations.distogram_logits.detach(),
                relative_position_encoding=representations.relative_position_encoding.detach(),
            )
            confidence = self._confidence_from_representations(
                detached_representations,
                input,
                confidence_coordinates,
                single_diffusion=diffusion_token_representations,
                msa_max_depth=msa_max_depth,
                generator=generator,
            )
            for name in ("plddt_logits", "pde_logits", "resolved_logits", "pae_logits"):
                value = getattr(confidence, name, None)
                if value is not None:
                    confidence_fields[name] = value
        batch_size = representations.single.shape[0]
        return Boltz1Output(
            single=representations.single,
            pair=representations.pair,
            coordinates=denoised_coordinates,
            distogram_logits=representations.distogram_logits,
            augmented_target_coordinates=augmented_target_coordinates,
            noise_level=noise_level,
            **confidence_fields,  # type: ignore[arg-type]
            batch_size=[batch_size],
        )

    @torch.no_grad()
    def sample(
        self,
        input: Boltz1Input,
        *,
        num_samples: int = 1,
        num_recycles: int | None = None,
        num_sampling_steps: int | None = None,
        sample_chunk_size: int | None = None,
        msa_max_depth: int | None = None,
        step_scale: float | None = None,
        compute_confidence: bool = True,
        use_potentials: bool = False,
        feynman_kac: bool = False,
        physical_guidance: bool = False,
        num_particles: int = 3,
        feynman_kac_lambda: float = 4.0,
        feynman_kac_resampling_interval: int = 3,
        num_guidance_steps: int = 20,
        generator: torch.Generator | None = None,
    ) -> Boltz1SamplingOutput:
        r"""
        Run the trunk, coordinate sampler, and optional confidence head.

        Args:
            input: Model-visible structure and evidence features.
            num_samples: Number of coordinate samples. Defaults to one.
            num_recycles: Number of trunk passes, including the initial pass. ``None`` uses the configured value.
            num_sampling_steps: Number of diffusion transitions. ``None`` uses the configured value.
            sample_chunk_size: Maximum samples per input evaluated by one denoiser call.
            msa_max_depth: Optional MSA rows sampled independently for every
                MSA-module invocation. ``None`` retains every processed row.
            step_scale: Optional scale on each reverse-diffusion Euler update.
            compute_confidence: Whether to run the confidence head on the sampled coordinates.
            use_potentials: Enable the released Feynman--Kac and
                physical-guidance preset.
            feynman_kac: Whether to use particle resampling.
            physical_guidance: Whether to apply physical-potential gradients.
            num_particles: Number of particles per requested sample under
                Feynman--Kac steering.
            feynman_kac_lambda: Energy-log-weight scale used for particle
                resampling.
            feynman_kac_resampling_interval: Reverse-diffusion step interval
                between particle resampling operations.
            num_guidance_steps: Gradient updates applied at each guided
                reverse-diffusion step.
            generator: Optional generator for MSA row sampling, initial
                coordinates, churn noise, rigid augmentations, and
                potential-guided resampling.

        Returns:
            Trunk single and pair representations, sampled atom coordinates with shape ``(B, S, A, 3)``,
                distogram logits, and optional confidence predictions.

        Raises:
            InvalidRequestError: ``value_invalid`` if ``num_samples`` is not positive.
        """

        num_samples = operator.index(num_samples)
        if num_samples < 1:
            fail("value_invalid", RequestRef("num_samples", str(num_samples)))
        if sample_chunk_size is not None:
            sample_chunk_size = operator.index(sample_chunk_size)
            if sample_chunk_size < 1:
                fail("value_invalid", RequestRef("sample_chunk_size", str(sample_chunk_size)))
        representations = self._run_trunk(
            input,
            num_recycles=num_recycles,
            msa_max_depth=msa_max_depth,
            generator=generator,
        )
        confidence_head = self.confidence_head if compute_confidence else None
        coordinates, diffusion_token_representations = self._sample_coordinates(
            representations,
            input,
            num_sampling_steps=num_sampling_steps,
            step_scale=step_scale,
            num_samples=num_samples,
            sample_chunk_size=sample_chunk_size,
            return_token_representations=confidence_head is not None and self.config.confidence.use_single_diffusion,
            feynman_kac=feynman_kac or use_potentials,
            physical_guidance=physical_guidance or use_potentials,
            num_particles=num_particles,
            feynman_kac_lambda=feynman_kac_lambda,
            feynman_kac_resampling_interval=feynman_kac_resampling_interval,
            num_guidance_steps=num_guidance_steps,
            generator=generator,
        )
        if confidence_head is None:
            return Boltz1SamplingOutput(  # type: ignore[call-arg]
                single=representations.single,
                pair=representations.pair,
                coordinates=coordinates,
                distogram_logits=representations.distogram_logits,
                batch_size=[coordinates.shape[0]],
            )
        confidence = self._confidence_from_representations(
            representations,
            input,
            coordinates,
            single_diffusion=diffusion_token_representations,
            msa_max_depth=msa_max_depth,
            generator=generator,
        )
        return Boltz1SamplingOutput(
            **{name: value for name in confidence.keys() if (value := getattr(confidence, name)) is not None},
            batch_size=[coordinates.shape[0]],
        )

    def confidence(
        self,
        input: Boltz1Input,
        *,
        num_samples: int = 1,
        num_recycles: int | None = None,
        num_sampling_steps: int | None = None,
        sample_chunk_size: int | None = None,
        msa_max_depth: int | None = None,
        step_scale: float | None = None,
        generator: torch.Generator | None = None,
    ) -> Boltz1ConfidenceOutput:
        r"""
        Return raw confidence predictions with explicit sample axes.

        Args:
            input: Model-visible structure and evidence features.
            num_samples: Number of coordinate samples. Defaults to one.
            num_recycles: Number of trunk passes, including the initial pass. ``None`` uses the configured value.
            num_sampling_steps: Number of diffusion transitions. ``None`` uses the configured value.
            sample_chunk_size: Maximum samples per input evaluated by one denoiser call.
            msa_max_depth: Optional MSA rows sampled independently for every
                MSA-module invocation. ``None`` retains every processed row.
            step_scale: Optional scale on each reverse-diffusion Euler update.
            generator: Optional generator for MSA row sampling and coordinate sampling.

        Returns:
            [`Boltz1ConfidenceOutput`][] with trunk representations, coordinates, confidence logits,
                and derived confidence values.

        Raises:
            AttributeError: If the model has no confidence head.
            InvalidRequestError: ``value_invalid`` if ``num_samples`` is not positive.

        Notes:
            Trunk and coordinate-sampling tensors are detached; gradients are retained through the confidence head
            when autograd is enabled.
        """
        if self.confidence_head is None:
            raise AttributeError("this Boltz1Model has no confidence head")

        num_samples = operator.index(num_samples)
        if num_samples < 1:
            fail("value_invalid", RequestRef("num_samples", str(num_samples)))
        if sample_chunk_size is not None:
            sample_chunk_size = operator.index(sample_chunk_size)
            if sample_chunk_size < 1:
                fail("value_invalid", RequestRef("sample_chunk_size", str(sample_chunk_size)))
        with torch.no_grad():
            representations = self._run_trunk(
                input,
                num_recycles=num_recycles,
                msa_max_depth=msa_max_depth,
                generator=generator,
            )
            coordinates, diffusion_token_representations = self._sample_coordinates(
                representations,
                input,
                num_sampling_steps=num_sampling_steps,
                step_scale=step_scale,
                num_samples=num_samples,
                sample_chunk_size=sample_chunk_size,
                return_token_representations=self.config.confidence.use_single_diffusion,
                generator=generator,
            )
        return self._confidence_from_representations(
            representations,
            input,
            coordinates,
            single_diffusion=diffusion_token_representations,
            msa_max_depth=msa_max_depth,
            generator=generator,
        )

    def representations(
        self,
        input: Boltz1Input,
        *,
        num_recycles: int | None = None,
        msa_max_depth: int | None = None,
        generator: torch.Generator | None = None,
    ) -> Boltz1Representations:
        r"""
        Return the final single and pair trunk representations.

        Args:
            input: Model features with token axis length ``N``.
            num_recycles: Number of trunk passes, including the initial pass. ``None`` uses the configured value.
            msa_max_depth: Optional MSA rows sampled independently for every
                MSA-module invocation. ``None`` retains every processed row.
            generator: Optional generator advanced by MSA row sampling.

        Returns:
            Single representations with shape ``(B, N, C_single)`` and pair
                representations with shape ``(B, N, N, C_pair)``. Gradients are
                retained when autograd is enabled.
        """

        representations = self._run_trunk(
            input,
            num_recycles=num_recycles,
            msa_max_depth=msa_max_depth,
            generator=generator,
        )
        return Boltz1Representations(
            single=representations.single,
            pair=representations.pair,
            batch_size=[representations.single.shape[0]],
        )

    def _confidence_from_representations(
        self,
        representations: Boltz1TrunkOutput,
        input: Boltz1Input,
        coordinates: Tensor,
        *,
        single_diffusion: Tensor | None = None,
        msa_max_depth: int | None = None,
        generator: torch.Generator | None = None,
    ) -> Boltz1ConfidenceOutput:
        r"""Evaluate the confidence head from precomputed trunk representations."""
        batch_size = coordinates.shape[0]
        single_inputs = representations.single_inputs
        single = representations.single
        pair = representations.pair
        distogram_logits = representations.distogram_logits
        confidence_head = cast(Boltz1ConfidenceHead, self.confidence_head)
        confidence_logits, distances = confidence_head(
            single_inputs,
            single,
            pair,
            coordinates,
            input=input,
            single_diffusion=single_diffusion,
            msa_max_depth=msa_max_depth,
            generator=generator,
        )
        values = dict(confidence_logits)
        values.update(
            _boltz1_confidence_scores(
                confidence_logits,
                distances=distances,
                input=input,
                distogram_logits=distogram_logits,
                coordinates=coordinates,
                ranking_plddt_weight=confidence_head.ranking_plddt_weight,
                ranking_ptm_weight=confidence_head.ranking_ptm_weight,
                backend=self.backend,
            )
        )
        return Boltz1ConfidenceOutput(
            single=single,
            pair=pair,
            coordinates=coordinates,
            distogram_logits=distogram_logits,
            **values,  # type: ignore[arg-type]
            batch_size=[batch_size],
        )

    def _run_trunk(
        self,
        input: Boltz1Input,
        *,
        num_recycles: int | None = None,
        msa_max_depth: int | None = None,
        generator: torch.Generator | None = None,
    ) -> Boltz1TrunkOutput:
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
                if self.msa_trunk is not None and input.msa_tokens is not None:
                    pair = pair + self.msa_trunk(
                        pair,
                        single_inputs,
                        msa_tokens=input.msa_tokens,
                        has_deletion=cast(Tensor, input.has_deletion),
                        deletion_value=cast(Tensor, input.deletion_value),
                        is_paired=cast(Tensor, input.msa_paired),
                        msa_mask=cast(Tensor, input.msa_mask),
                        token_mask=token_mask,
                        pair_mask=pair_mask,
                        msa_max_depth=msa_max_depth,
                        generator=generator,
                    )
                if self.pairformer_stack is not None:
                    single, pair = self.pairformer_stack(single, pair, pair_mask=pair_mask)
                else:
                    pair = cast(TrianglePairUpdateStack, self.pair_update_stack)(
                        pair,
                        pair_mask=pair_mask,
                    )
        return Boltz1TrunkOutput(
            single_inputs=single_inputs,
            single=single,
            pair=pair,
            distogram_logits=self.distogram_head(pair),
            relative_position_encoding=relative_position_encoding,
        )

    def _initial_representations(self, input: Boltz1Input) -> tuple[Tensor, Tensor, Tensor, Tensor]:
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
            pocket_feature=input.pocket_feature,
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
            chain_gate="not_same_chain",
            dtype=single_init.dtype,
        )
        relative_position_encoding = self.relative_position_embedder(relative_features)
        pair_init = pair_init + relative_position_encoding
        pair_init = pair_init + self.token_bond_projection(input.token_bonds.unsqueeze(-1).to(pair_init.dtype))
        return single_inputs, single_init, pair_init, relative_position_encoding

    def _sample_coordinates(
        self,
        representations: Boltz1TrunkOutput,
        input: Boltz1Input,
        *,
        num_sampling_steps: int | None,
        step_scale: float | None,
        num_samples: int,
        sample_chunk_size: int | None = None,
        return_token_representations: bool = False,
        feynman_kac: bool = False,
        physical_guidance: bool = False,
        num_particles: int = 3,
        feynman_kac_lambda: float = 4.0,
        feynman_kac_resampling_interval: int = 3,
        num_guidance_steps: int = 20,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        r"""Sample atom coordinates with the reverse-diffusion sampler."""
        with torch.autocast(device_type=input.reference_positions.device.type, enabled=False):
            conditioning = self._build_denoiser_conditioning(representations, input)
            sample = self.coordinate_diffusion._sample(
                input.atom_mask,
                num_sampling_steps=num_sampling_steps,
                step_scale=step_scale,
                num_samples=num_samples,
                sample_chunk_size=sample_chunk_size,
                return_token_representations=return_token_representations,
                feynman_kac=feynman_kac,
                physical_guidance=physical_guidance,
                num_particles=num_particles,
                feynman_kac_lambda=feynman_kac_lambda,
                feynman_kac_resampling_interval=feynman_kac_resampling_interval,
                num_guidance_steps=num_guidance_steps,
                generator=generator,
                input=input,
                single_inputs=representations.single_inputs,
                single_trunk=representations.single,
                conditioning=conditioning,
                atom_to_token=input.atom_to_token,
                token_mask=input.token_mask,
            )
        if return_token_representations:
            return cast(tuple[Tensor, Tensor], sample)
        return cast(Tensor, sample), None

    def _build_denoiser_conditioning(
        self,
        representations: Boltz1TrunkOutput,
        input: Boltz1Input,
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


class Boltz1InputEmbeddings(nn.Module):
    r"""Build token input embeddings."""

    def __init__(
        self,
        single_size: int = 384,
        atom_hidden_size: int = 128,
        atom_pair_hidden_size: int = 16,
        atom_feature_size: int = Boltz1Config.atom_features.size,
        num_query_atoms: int = 32,
        num_key_atoms: int = 128,
        num_atom_encoder_blocks: int = 3,
        num_atom_encoder_attention_heads: int = 4,
        use_atom_encoder: bool = True,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.single_size = single_size
        self.windowing: LocalAtomWindowing | None = (
            LocalAtomWindowing(num_query_atoms, num_key_atoms) if use_atom_encoder else None
        )
        self.atom_pair_encoder: AtomPairEncoder | None = (
            AtomPairEncoder(atom_hidden_size, atom_pair_hidden_size) if use_atom_encoder else None
        )
        self.atom_feature_projection: nn.Linear | None = (
            nn.Linear(atom_feature_size, atom_hidden_size, bias=False) if use_atom_encoder else None
        )
        self.atom_pair_bias_projection: PerBlockPairBiasProjection | None = (
            PerBlockPairBiasProjection(
                pair_size=atom_pair_hidden_size,
                num_blocks=num_atom_encoder_blocks,
                num_attention_heads=num_atom_encoder_attention_heads,
                backend=backend,
            )
            if use_atom_encoder
            else None
        )
        self.atom_encoder: AtomToTokenEncoder | None = (
            AtomToTokenEncoder(
                atom_hidden_size,
                single_size,
                num_atom_encoder_blocks,
                num_atom_encoder_attention_heads,
                block=ConditionedTransformerEncoderBlock,
                backend=backend,
            )
            if use_atom_encoder
            else None
        )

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
        pocket_feature: Tensor | None = None,
    ) -> Tensor:
        r"""Embed atom and token input features."""
        feature_dtype = None if self.atom_feature_projection is None else self.atom_feature_projection.weight.dtype
        atom_available = atom_mask.bool()
        reference_positions = project_model_coordinates(
            reference_positions,
            atom_available,
            dtype=feature_dtype,
            feature="Boltz1 embedding references",
        )
        atom_features = project_model_features(
            atom_features,
            atom_available[..., None],
            dtype=feature_dtype,
            feature="Boltz1 embedding atom features",
        )
        residue_type_features = project_model_features(
            residue_type_features,
            torch.ones_like(residue_type_features, dtype=torch.bool),
            dtype=feature_dtype,
            feature="Boltz1 complete embedding residue features",
        )
        msa_profile = project_model_features(
            msa_profile,
            torch.ones_like(msa_profile, dtype=torch.bool),
            dtype=feature_dtype,
            feature="Boltz1 complete embedding MSA profile",
        )
        deletion_mean = project_model_features(
            deletion_mean,
            torch.ones_like(deletion_mean, dtype=torch.bool),
            dtype=feature_dtype,
            feature="Boltz1 complete embedding deletion features",
        )
        if pocket_feature is not None:
            pocket_feature = project_model_features(
                pocket_feature,
                torch.ones_like(pocket_feature, dtype=torch.bool),
                dtype=feature_dtype,
                feature="Boltz1 complete embedding pocket features",
            )
        atom_encoder = self.atom_encoder
        if atom_encoder is None:
            token_from_atom = torch.zeros_like(residue_type_features[..., :1]).expand(
                *([-1] * (residue_type_features.dim() - 1)),
                self.single_size,
            )
        else:
            geometry = cast(LocalAtomWindowing, self.windowing)(reference_positions, reference_space_id, atom_mask)
            atom_single = cast(nn.Linear, self.atom_feature_projection)(atom_features)
            atom_pair = cast(AtomPairEncoder, self.atom_pair_encoder)(atom_single, geometry)
            token_from_atom = atom_encoder(
                atom_single,
                cast(PerBlockPairBiasProjection, self.atom_pair_bias_projection)(atom_pair),
                atom_mask,
                atom_to_token,
                residue_type_features,
                geometry.window_info,
            )
        if pocket_feature is None:
            pocket_reference = residue_type_features[..., :1]
            # UNSPECIFIED occupies the first column.
            pocket_feature = torch.cat(
                (
                    torch.ones_like(pocket_reference),
                    torch.zeros_like(pocket_reference).expand(
                        *([-1] * (pocket_reference.dim() - 1)),
                        len(Boltz1PocketClass) - 1,
                    ),
                ),
                dim=-1,
            )
        single = torch.cat(
            [
                token_from_atom,
                residue_type_features.to(token_from_atom.dtype),
                msa_profile.to(token_from_atom.dtype),
                deletion_mean.unsqueeze(-1).to(token_from_atom.dtype),
                pocket_feature.to(token_from_atom.dtype),
            ],
            dim=-1,
        )
        return single


class Boltz1MsaTrunk(nn.Module):
    r"""Build MSA features and refine the pair representation."""

    def __init__(
        self,
        single_size: int = 384,
        pair_size: int = 128,
        msa_size: int = 64,
        num_blocks: int = 4,
        use_paired_feature: bool = False,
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
                mask_mode="add",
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
            msa_tokens, msa_mask, num_classes=len(TOKENS), feature="Boltz1 MSA tokens"
        )
        has_deletion = project_model_features(
            _lower_feature_carrier(has_deletion, msa_mask, dtype=pair.dtype),
            msa_mask,
            dtype=pair.dtype,
            feature="Boltz1 deletion presence",
        )
        deletion_value = project_model_features(
            deletion_value, msa_mask, dtype=pair.dtype, feature="Boltz1 deletion feature"
        )
        if self.use_paired_feature:
            is_paired = project_model_features(
                _lower_feature_carrier(is_paired, msa_mask, dtype=pair.dtype),
                msa_mask,
                dtype=pair.dtype,
                feature="Boltz1 MSA pairing",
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


class Boltz1CoordinateDenoiser(nn.Module):
    r"""Predict coordinate updates with the EDM score network."""

    def __init__(
        self,
        input_size: int,
        single_size: int = 384,
        atom_hidden_size: int = 128,
        fourier_embedding_size: int = 256,
        num_atom_encoder_blocks: int = 3,
        num_atom_encoder_attention_heads: int = 4,
        num_token_encoder_blocks: int = 24,
        num_token_encoder_attention_heads: int = 8,
        num_atom_decoder_blocks: int = 3,
        num_atom_decoder_attention_heads: int = 4,
        num_conditioning_transitions: int = 2,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        token_hidden_size = 2 * single_size
        self.single_conditioner = SingleConditioning(
            single_size + input_size,
            token_hidden_size,
            fourier_embedding_size=fourier_embedding_size,
            num_transitions=num_conditioning_transitions,
            normalized_feature_size=input_size - single_size,
            backend=backend,
        )
        self.atom_encoder = CoordinateAtomToTokenEncoder(
            atom_hidden_size,
            token_hidden_size,
            num_atom_encoder_blocks,
            num_atom_encoder_attention_heads,
            block=ConditionedTransformerEncoderBlock,
            backend=backend,
        )
        self.single_to_token_norm = LayerNorm(token_hidden_size, backend=backend)
        self.single_to_token_projection = nn.Linear(token_hidden_size, token_hidden_size, bias=False)
        self.token_encoder = ConditionedTransformerEncoder(
            num_blocks=num_token_encoder_blocks,
            num_attention_heads=num_token_encoder_attention_heads,
            hidden_size=token_hidden_size,
            conditioning_size=token_hidden_size,
            block=ConditionedTransformerEncoderBlock,
            backend=backend,
        )
        self.token_norm = LayerNorm(token_hidden_size, backend=backend)
        self.atom_decoder = TokenToAtomDecoder(
            token_hidden_size,
            atom_hidden_size,
            num_atom_decoder_blocks,
            num_atom_decoder_attention_heads,
            block=ConditionedTransformerEncoderBlock,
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
        return_token_representations: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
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
        coordinate_update = self.atom_decoder(
            token_representations,
            atom_query,
            conditioning.atom_conditioning,
            conditioning.atom_decoder_bias,
            atom_mask,
            atom_to_token,
            conditioning.window_info,
        )
        if return_token_representations:
            return coordinate_update, token_representations
        return coordinate_update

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
            feature="Boltz1 noisy positions",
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


class Boltz1CoordinateDiffusion(nn.Module):
    r"""Sample coordinates with the EDM denoiser."""

    def __init__(
        self,
        denoiser: Boltz1CoordinateDenoiser,
        config: Boltz1Config,
        sigma_data: float = Boltz1DenoiserConfig.sigma_data,
        align_reverse_diffusion: bool = Boltz1DenoiserConfig.align_reverse_diffusion,
        noise_log_mean: float = -1.2,
        noise_log_std: float = 1.5,
        *,
        element_slice: slice = Boltz1Config.atom_features.element_slice,
        accumulate_token_representations: bool = False,
        token_size: int = 384,
        fourier_embedding_size: int = 256,
    ) -> None:
        super().__init__()
        self.config = config
        self.backend = "auto"
        self.sigma_data = sigma_data
        self.preconditioner = EdmPreconditioner(sigma_data=sigma_data)
        self.denoiser = denoiser
        self.element_slice = element_slice
        self.align_reverse_diffusion = align_reverse_diffusion
        self.noise_log_mean = noise_log_mean
        self.noise_log_std = noise_log_std
        self.output_token_feature_update: Boltz1OutputTokenFeatureUpdate | None = None
        if accumulate_token_representations:
            self.output_token_feature_update = Boltz1OutputTokenFeatureUpdate(
                token_size=token_size, fourier_embedding_size=fourier_embedding_size
            )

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
        return karras_noise_schedule(
            operator.index(sampler.num_sampling_steps if num_sampling_steps is None else num_sampling_steps),
            max_noise_level=sampler.max_noise_level,
            min_noise_level=sampler.min_noise_level,
            rho=sampler.rho,
            sigma_data=self.sigma_data,
            device=device,
            dtype=dtype,
        )

    def preconditioned_network_forward(
        self,
        noisy_coordinates: Tensor,
        sigma: Tensor | float,
        **conditioning: object,
    ) -> Tensor | tuple[Tensor, Tensor]:
        r"""Apply EDM preconditioning around the coordinate denoiser."""
        return_token_representations = bool(conditioning.pop("return_token_representations", False))
        atom_mask = cast(Tensor, conditioning["atom_mask"]).to(torch.bool)
        noisy_coordinates = project_model_coordinates(
            noisy_coordinates,
            atom_mask.unsqueeze(-2) & torch.ones_like(noisy_coordinates[..., 0], dtype=torch.bool),
            dtype=self.denoiser.atom_encoder.noisy_position_projection.weight.dtype,
            feature="Boltz1 noisy coordinates",
        )
        sample_shape = tuple(noisy_coordinates.shape[:-2])
        sigma = torch.as_tensor(sigma, device=noisy_coordinates.device).expand(*sample_shape)
        update = self.denoiser(
            noisy_positions=self.preconditioner.scale_noisy_coordinates(noisy_coordinates, sigma),
            noise_level=self.preconditioner.c_noise(sigma),
            return_token_representations=return_token_representations,
            **conditioning,
        )
        if return_token_representations:
            update, token_representations = cast(tuple[Tensor, Tensor], update)
        denoised = self.preconditioner.combine_update(noisy_coordinates, sigma, update)
        if return_token_representations:
            return denoised, token_representations
        return denoised

    def denoise_training(
        self,
        target_coordinates: Tensor,
        atom_mask: Tensor,
        *,
        coordinate_mask: Tensor | None = None,
        num_samples: int = 1,
        sample_chunk_size: int | None = None,
        synchronize_noise_levels: bool = True,
        coordinate_augmentation: bool = True,
        augmentation_translation_scale: float = 1.0,
        noise_log_mean: float = -1.2,
        noise_log_std: float = 1.5,
        generator: torch.Generator | None = None,
        **conditioning: object,
    ) -> tuple[Tensor, Tensor, Tensor]:
        r"""Corrupt target conformers and run one preconditioned denoising step."""
        sample_chunk_size = num_samples if sample_chunk_size is None else min(sample_chunk_size, num_samples)
        single_trunk = cast(Tensor, conditioning["single_trunk"])
        device = single_trunk.device
        dtype = self.denoiser.atom_encoder.noisy_position_projection.weight.dtype
        batch_size = atom_mask.shape[0]
        observed = (
            atom_mask.to(torch.bool)
            if coordinate_mask is None
            else coordinate_mask.to(torch.bool) & atom_mask.to(torch.bool)
        )
        target = (
            project_model_coordinates(target_coordinates, observed, dtype=dtype, feature="Boltz1 training target")
            .to(device=device)
            .unsqueeze(-3)
        )
        target = target.expand(
            *target.shape[:-3],
            num_samples,
            *target.shape[-2:],
        )
        # Only observed target points define the target's centroid and placement.
        # Missing truth remains distinct from valid model slots to be predicted.
        augmentation_mask = observed.to(device=device)
        noise_batch_size = batch_size if synchronize_noise_levels else batch_size * num_samples
        noise_level = self.noise_distribution(
            noise_batch_size,
            device=device,
            dtype=dtype,
            log_mean=noise_log_mean,
            log_std=noise_log_std,
            generator=generator,
        )
        if synchronize_noise_levels:
            noise_level = noise_level.unsqueeze(-1).expand(-1, num_samples)
        else:
            noise_level = noise_level.reshape(batch_size, num_samples)
        augmented_target_coordinates = self._augment_target(
            target,
            augmentation_mask,
            coordinate_augmentation=coordinate_augmentation,
            translation_scale=augmentation_translation_scale,
            generator=generator,
        )
        noise = draw_normal_like(augmented_target_coordinates, generator)
        noisy_coordinates = augmented_target_coordinates + noise_level[..., None, None] * noise
        denoised_chunks: list[Tensor] = []
        for sample_start in range(0, num_samples, sample_chunk_size):
            sample_end = min(sample_start + sample_chunk_size, num_samples)
            num_chunk_samples = sample_end - sample_start
            denoised_chunks.append(
                cast(
                    Tensor,
                    self.preconditioned_network_forward(
                        torch.narrow(noisy_coordinates, -3, sample_start, num_chunk_samples),
                        torch.narrow(noise_level, -1, sample_start, num_chunk_samples),
                        atom_mask=atom_mask,
                        **conditioning,
                    ),
                )
            )
        denoised = denoised_chunks[0] if len(denoised_chunks) == 1 else torch.cat(denoised_chunks, dim=-3)
        return denoised, augmented_target_coordinates, noise_level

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
        observed = mask.to(torch.bool).unsqueeze(-2) & torch.ones_like(coordinates[..., 0], dtype=torch.bool)
        coordinates = project_model_coordinates(coordinates, observed, feature="Boltz1 augmentation target")
        centroid = weighted_mean(coordinates.transpose(-1, -2), observed.unsqueeze(-2)).unsqueeze(-2)
        centroid = torch.where(observed.any(-1, keepdim=True).unsqueeze(-1), centroid, 0)
        coordinates = project_model_coordinates(coordinates - centroid, observed, feature="Boltz1 centered target")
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
        return project_model_coordinates(
            rotate_vectors(coordinates, rotation) + translation_scale * translation,
            observed,
            feature="Boltz1 augmented target",
        )

    def _sample(
        self,
        atom_mask: Tensor,
        *,
        num_sampling_steps: int | None = None,
        step_scale: float | None = None,
        num_samples: int = 1,
        sample_chunk_size: int | None = None,
        return_token_representations: bool = False,
        feynman_kac: bool = False,
        physical_guidance: bool = False,
        num_particles: int = 3,
        feynman_kac_lambda: float = 4.0,
        feynman_kac_resampling_interval: int = 3,
        num_guidance_steps: int = 20,
        generator: torch.Generator | None = None,
        **conditioning: object,
    ) -> Tensor | tuple[Tensor, Tensor]:
        r"""Sample atom coordinates with the reverse-diffusion sampler."""
        guidance_active = physical_guidance and num_guidance_steps > 0
        if not (feynman_kac or guidance_active):
            conditioning.pop("input", None)
            conditioning.pop("features", None)
            return self._sample_ordinary(
                atom_mask,
                num_sampling_steps=num_sampling_steps,
                step_scale=step_scale,
                num_samples=num_samples,
                sample_chunk_size=sample_chunk_size,
                return_token_representations=return_token_representations,
                generator=generator,
                **conditioning,
            )
        if isinstance(atom_mask, NestedTensor):
            fail("model_capacity", RequestRef("atom_mask", "packed sampling with potentials"))
        sample = self._sample_with_potentials(
            atom_mask,
            num_sampling_steps=num_sampling_steps,
            step_scale=step_scale,
            num_samples=num_samples,
            sample_chunk_size=sample_chunk_size,
            return_token_representations=return_token_representations,
            feynman_kac=feynman_kac,
            physical_guidance=physical_guidance,
            num_particles=num_particles,
            feynman_kac_lambda=feynman_kac_lambda,
            feynman_kac_resampling_interval=feynman_kac_resampling_interval,
            num_guidance_steps=num_guidance_steps,
            generator=generator,
            **conditioning,
        )
        if not return_token_representations:
            coordinates = cast(Tensor, sample)
            return coordinates.reshape(atom_mask.shape[0], num_samples, *coordinates.shape[1:])
        coordinates, token_representations = cast(tuple[Tensor, Tensor], sample)
        return (
            coordinates.reshape(atom_mask.shape[0], num_samples, *coordinates.shape[1:]),
            token_representations.reshape(atom_mask.shape[0], num_samples, *token_representations.shape[1:]),
        )

    def _sample_ordinary(
        self,
        atom_mask: Tensor,
        *,
        num_sampling_steps: int | None,
        step_scale: float | None,
        num_samples: int,
        sample_chunk_size: int | None = None,
        return_token_representations: bool = False,
        generator: torch.Generator | None = None,
        **conditioning: object,
    ) -> Tensor | tuple[Tensor, Tensor]:
        r"""Run ordinary reverse diffusion with an explicit sample axis."""
        num_samples = operator.index(num_samples)
        if num_samples < 1:
            fail("value_invalid", RequestRef("num_samples", str(num_samples)))
        if sample_chunk_size is None:
            effective_chunk_size = num_samples
        else:
            sample_chunk_size = operator.index(sample_chunk_size)
            if sample_chunk_size < 1:
                fail("value_invalid", RequestRef("sample_chunk_size", str(sample_chunk_size)))
            effective_chunk_size = min(num_samples, sample_chunk_size)
        sample_chunk_size = effective_chunk_size

        single_trunk = cast(Tensor, conditioning["single_trunk"])
        device, dtype = single_trunk.device, single_trunk.dtype
        sampler = self.config.sampler
        step_scale = sampler.step_scale if step_scale is None else step_scale
        sigmas = self.sample_schedule(num_sampling_steps, device=device, dtype=dtype)
        gammas = torch.where(
            sigmas > sampler.min_churn_noise_level,
            sigmas.new_tensor(sampler.churn_rate),
            torch.zeros_like(sigmas),
        )
        sigma_hats = sigmas[:-1] * (1 + gammas[1:])
        noise_variances = sampler.noise_scale**2 * (sigma_hats**2 - sigmas[:-1] ** 2)

        coordinate_template = insert_sample_axis(atom_mask.to(dtype).unsqueeze(-1), num_samples, dim=-3)
        coordinate_template = coordinate_template.expand(*([-1] * (coordinate_template.dim() - 1)), 3)
        coordinates = sigmas[0] * draw_normal_like(coordinate_template, generator)
        sample_atom_mask = insert_sample_axis(atom_mask, num_samples, dim=-2)
        token_representations = None
        token_a = None
        for index in range(len(sigmas) - 1):
            sample_shape = tuple(coordinates.shape[:-2])
            num_augmentations = math.prod(sample_shape)
            random_device = device if generator is None else generator.device
            rotation = (
                uniform_random_rotation(
                    num_augmentations,
                    device=random_device,
                    dtype=coordinates.dtype,
                    generator=generator,
                )
                .to(device)
                .reshape(*sample_shape, 3, 3)
            )
            translation = draw_normal(
                (num_augmentations, 1, 3),
                device=device,
                dtype=dtype,
                generator=generator,
            ).reshape(*sample_shape, 1, 3)
            coordinates = _center_sample_coordinates(coordinates, sample_atom_mask)
            coordinates = rotate_vectors(coordinates, rotation) + translation

            sigma_hat = sigma_hats[index]
            noise_var = noise_variances[index]
            noisy = coordinates + torch.sqrt(torch.clamp(noise_var, min=0.0)) * draw_normal_like(
                coordinate_template, generator
            )
            noise_level = (
                torch.ones(
                    (coordinates.shape[0], num_samples),
                    device=device,
                    dtype=dtype,
                )
                * sigma_hat
            )
            denoised_chunks: list[Tensor] = []
            token_chunks: list[Tensor] = []
            for sample_start in range(0, num_samples, sample_chunk_size):
                num_chunk_samples = min(sample_chunk_size, num_samples - sample_start)
                chunk_out = self.preconditioned_network_forward(
                    torch.narrow(noisy, -3, sample_start, num_chunk_samples),
                    torch.narrow(noise_level, -1, sample_start, num_chunk_samples),
                    atom_mask=atom_mask,
                    return_token_representations=return_token_representations,
                    **conditioning,
                )
                if return_token_representations:
                    denoised_chunk, token_chunk = cast(tuple[Tensor, Tensor], chunk_out)
                    denoised_chunks.append(denoised_chunk)
                    token_chunks.append(token_chunk)
                else:
                    denoised_chunks.append(cast(Tensor, chunk_out))
            denoised = denoised_chunks[0] if len(denoised_chunks) == 1 else torch.cat(denoised_chunks, dim=-3)
            if return_token_representations:
                token_a = (token_chunks[0] if len(token_chunks) == 1 else torch.cat(token_chunks, dim=-3)).detach()
                output_token_feature_update = self.output_token_feature_update
                if output_token_feature_update is not None:
                    if token_representations is None:
                        token_representations = torch.zeros_like(token_a)
                    sample_sigma = sigma_hat.expand(token_a.shape[0], token_a.shape[-3]).to(
                        device=token_a.device,
                    )
                    token_representations = output_token_feature_update(
                        noise_level=self.preconditioner.c_noise(sample_sigma),
                        accumulated=token_representations,
                        next_representation=token_a,
                    )
                else:
                    token_representations = token_a
            if self.align_reverse_diffusion:
                noisy = _weighted_rigid_align(
                    source=noisy, target=denoised, weight=sample_atom_mask.to(noisy), backend=self.backend
                )
            derivative = (noisy - denoised) / sigma_hat
            coordinates = noisy + step_scale * (sigmas[index + 1] - sigma_hat) * derivative
        return (coordinates, cast(Tensor, token_representations)) if return_token_representations else coordinates

    def _sample_with_potentials(
        self,
        atom_mask: Tensor,
        *,
        num_sampling_steps: int | None = None,
        step_scale: float | None = None,
        num_samples: int = 1,
        sample_chunk_size: int | None = None,
        return_token_representations: bool = False,
        feynman_kac: bool = False,
        physical_guidance: bool = False,
        num_particles: int = 3,
        feynman_kac_lambda: float = 4.0,
        feynman_kac_resampling_interval: int = 3,
        num_guidance_steps: int = 20,
        generator: torch.Generator | None = None,
        **conditioning: object,
    ) -> Tensor | tuple[Tensor, Tensor]:
        r"""Run reverse diffusion with potential guidance."""
        single_trunk = cast(Tensor, conditioning["single_trunk"])
        device, dtype = single_trunk.device, single_trunk.dtype
        input = cast(Boltz1Input, conditioning.pop("input"))
        sampler = self.config.sampler
        step_scale = sampler.step_scale if step_scale is None else step_scale
        guidance_active = physical_guidance and num_guidance_steps > 0
        batch_size = atom_mask.shape[0]
        num_samples = operator.index(num_samples)
        if sample_chunk_size is not None:
            sample_chunk_size = operator.index(sample_chunk_size)
            if sample_chunk_size < 1:
                fail("value_invalid", RequestRef("sample_chunk_size", str(sample_chunk_size)))
        num_requested_samples = num_samples
        if feynman_kac:
            num_particles = operator.index(num_particles)
            if num_particles < 1:
                fail("value_invalid", RequestRef("num_particles", str(num_particles)))
            feynman_kac_resampling_interval = operator.index(feynman_kac_resampling_interval)
            if feynman_kac_resampling_interval < 1:
                fail(
                    "value_invalid", RequestRef("feynman_kac_resampling_interval", str(feynman_kac_resampling_interval))
                )
        num_effective_samples = num_samples * num_particles if feynman_kac else num_samples
        if physical_guidance:
            num_guidance_steps = operator.index(num_guidance_steps)
            if num_guidance_steps < 0:
                fail("value_invalid", RequestRef("num_guidance_steps", str(num_guidance_steps)))
        base_atom_mask = atom_mask
        expanded_atom_mask = atom_mask.repeat_interleave(num_effective_samples, 0)
        shape = (*expanded_atom_mask.shape, 3)
        sigmas = self.sample_schedule(num_sampling_steps, device=device, dtype=dtype)
        gammas = torch.where(
            sigmas > sampler.min_churn_noise_level,
            sigmas.new_tensor(sampler.churn_rate),
            torch.zeros_like(sigmas),
        )
        sigma_hats = sigmas[:-1] * (1 + gammas[1:])
        noise_variances = sampler.noise_scale**2 * (sigma_hats**2 - sigmas[:-1] ** 2)
        noise_active = tuple((noise_variances > 0).tolist()) if feynman_kac else ()

        coordinates = sigmas[0] * draw_normal(shape, device=device, dtype=dtype, generator=generator)
        if feynman_kac:
            energy_trajectory = torch.empty(
                batch_size * num_effective_samples,
                0,
                device=device,
                dtype=dtype,
            )
            resample_weights = torch.ones(
                batch_size * num_requested_samples,
                num_particles,
                device=device,
                dtype=dtype,
            )
        else:
            energy_trajectory = torch.empty(0, 0, device=device, dtype=dtype)
            resample_weights = torch.empty(0, 0, device=device, dtype=dtype)
        physical_active = feynman_kac or guidance_active
        physical_potentials = (
            physical_guidance_potentials(
                physical_guidance, backend=self.backend, coordinate_feature="Boltz1 model-state coordinates"
            )
            if physical_active
            else ()
        )
        potential_features = (
            steering_features(input, atom_features=input.atom_features, element_slice=self.element_slice)
            if physical_active
            else None
        )
        potential_inputs: list[
            tuple[Potential, tuple[PotentialLowering, ...], tuple[ResolvedPotential, ...] | None]
        ] = []
        potential_schedule: list[tuple[dict[str, float | int], ...]] = []
        steering_slices = tuple(
            slice(batch_index * num_effective_samples, (batch_index + 1) * num_effective_samples)
            for batch_index in range(batch_size)
        )
        if physical_active:
            assert potential_features is not None
            for potential in physical_potentials:
                lowerings = tuple(potential.lower(potential_features, batch_index) for batch_index in range(batch_size))
                scientific_parameters_are_scheduled = any(
                    isinstance(value, ParameterSchedule)
                    for name, value in potential.parameters.items()
                    if name not in {"guidance_interval", "guidance_weight", "resampling_weight"}
                )
                resolved = None
                if not scientific_parameters_are_scheduled:
                    parameters = potential.compute_parameters(1.0)
                    resolved = tuple(
                        potential.cast_arguments(
                            potential.resolve_parameters(lowering, parameters, dtype=dtype),
                            device=device,
                            dtype=dtype,
                        )
                        for lowering in lowerings
                    )
                potential_inputs.append((potential, lowerings, resolved))
            for step in range(len(sigmas) - 1):
                steering_t = 1.0 - (step / max(len(sigmas) - 1, 1))
                potential_schedule.append(
                    tuple(potential.compute_parameters(steering_t) for potential in physical_potentials)
                )
        guidance_active = physical_guidance and num_guidance_steps > 0
        scaled_guidance_update = torch.zeros(shape, device=device, dtype=dtype) if guidance_active else None
        denoised = None
        token_representations = None
        token_a = None
        # Potential guidance interleaves particle resampling, coordinate updates,
        # and token-feature accumulation with the reverse-diffusion steps.
        # Keep the schedule scalars as tensors. The Python loop fixes the number of denoising calls, while the
        # per-step tensor math remains free of host synchronizations on the ordinary (unsteered) sampling path.
        for index in range(len(sigmas) - 1):
            sigma_next = sigmas[index + 1]
            random_device = device if generator is None else generator.device
            rotation = uniform_random_rotation(
                expanded_atom_mask.shape[0],
                device=random_device,
                dtype=coordinates.dtype,
                generator=generator,
            ).to(device)
            translation = draw_normal(
                (expanded_atom_mask.shape[0], 1, 3),
                device=device,
                dtype=dtype,
                generator=generator,
            )
            coordinates = _center_sample_coordinates(coordinates, expanded_atom_mask)
            coordinates = torch.einsum("bmd,bds->bms", coordinates, rotation) + translation
            if denoised is not None:
                denoised = _center_sample_coordinates(denoised, expanded_atom_mask)
                denoised = torch.einsum("bmd,bds->bms", denoised, rotation) + translation
            if scaled_guidance_update is not None:
                scaled_guidance_update = torch.einsum("bmd,bds->bms", scaled_guidance_update, rotation)

            sigma_hat = sigma_hats[index]
            noise_var = noise_variances[index]
            epsilon = torch.sqrt(torch.clamp(noise_var, min=0.0)) * draw_normal(
                shape, device=device, dtype=dtype, generator=generator
            )
            noisy = coordinates + epsilon
            noisy_by_sample = noisy.reshape(
                batch_size,
                num_effective_samples,
                *noisy.shape[1:],
            )
            chunk_size = (
                num_effective_samples
                if sample_chunk_size is None
                else min(num_effective_samples, operator.index(sample_chunk_size))
            )
            denoised_chunks: list[Tensor] = []
            token_chunks: list[Tensor] = []
            for sample_start in range(0, num_effective_samples, chunk_size):
                num_chunk_samples = min(chunk_size, num_effective_samples - sample_start)
                chunk_out = self.preconditioned_network_forward(
                    torch.narrow(noisy_by_sample, -3, sample_start, num_chunk_samples),
                    sigma_hat,
                    atom_mask=base_atom_mask,
                    return_token_representations=return_token_representations,
                    **conditioning,
                )
                if return_token_representations:
                    denoised_chunk, token_chunk = cast(tuple[Tensor, Tensor], chunk_out)
                    denoised_chunks.append(denoised_chunk)
                    token_chunks.append(token_chunk)
                else:
                    denoised_chunks.append(cast(Tensor, chunk_out))
            denoised_by_sample = denoised_chunks[0] if len(denoised_chunks) == 1 else torch.cat(denoised_chunks, dim=-3)
            denoised = denoised_by_sample.flatten(0, 1)
            if return_token_representations:
                token_a_explicit = token_chunks[0] if len(token_chunks) == 1 else torch.cat(token_chunks, dim=-3)
                token_a = token_a_explicit.flatten(0, 1).detach()

            should_resample = feynman_kac and (
                (index % feynman_kac_resampling_interval == 0 and noise_active[index]) or index == len(sigmas) - 2
            )
            if should_resample:
                energy = torch.zeros(
                    denoised.shape[0],
                    device=device,
                    dtype=denoised.dtype,
                )
                if potential_inputs:
                    for (potential, lowerings, static_arguments), parameters in zip(
                        potential_inputs, potential_schedule[index], strict=True
                    ):
                        resampling_weight = float(parameters["resampling_weight"])
                        if resampling_weight <= 0:
                            continue
                        arguments = static_arguments
                        if arguments is None:
                            arguments = tuple(
                                potential.cast_arguments(
                                    potential.resolve_parameters(lowering, parameters, dtype=dtype),
                                    device=device,
                                    dtype=dtype,
                                )
                                for lowering in lowerings
                            )
                        for row_arguments, row_slice in zip(arguments, steering_slices, strict=True):
                            energy[row_slice] = energy[row_slice] + resampling_weight * potential.evaluate(
                                denoised[row_slice], row_arguments
                            )
                energy_trajectory = torch.cat(
                    (energy_trajectory, energy.unsqueeze(1)),
                    dim=1,
                )
                log_g = (
                    -energy if energy_trajectory.shape[1] == 1 else energy_trajectory[:, -2] - energy_trajectory[:, -1]
                )
                if scaled_guidance_update is not None and noise_active[index]:
                    likelihood_difference = (
                        (noisy - coordinates) ** 2 - (noisy - coordinates + scaled_guidance_update) ** 2
                    ).sum(dim=(-1, -2)) / (2 * noise_var)
                else:
                    likelihood_difference = torch.zeros_like(energy)
                resample_weights = torch.softmax(
                    (likelihood_difference + feynman_kac_lambda * log_g).reshape(-1, num_particles),
                    dim=1,
                )

            if guidance_active and index < len(sigmas) - 2:
                guidance_update = torch.zeros_like(denoised)
                guidance_potentials: list[tuple[Potential, tuple[ResolvedPotential, ...], float, int]] = []
                if potential_inputs:
                    for (potential, lowerings, static_arguments), parameters in zip(
                        potential_inputs, potential_schedule[index], strict=True
                    ):
                        guidance_weight = float(parameters["guidance_weight"])
                        if guidance_weight <= 0:
                            continue
                        interval = max(int(parameters["guidance_interval"]), 1)
                        arguments = static_arguments
                        if arguments is None:
                            arguments = tuple(
                                potential.cast_arguments(
                                    potential.resolve_parameters(lowering, parameters, dtype=dtype),
                                    device=device,
                                    dtype=dtype,
                                )
                                for lowering in lowerings
                            )
                        guidance_potentials.append((potential, arguments, guidance_weight, interval))
                for guidance_step in range(num_guidance_steps):
                    energy_gradient = torch.zeros_like(denoised)
                    guided_coordinates = denoised + guidance_update
                    for potential, arguments, guidance_weight, interval in guidance_potentials:
                        if guidance_step % interval == 0:
                            for row_arguments, row_slice in zip(arguments, steering_slices, strict=True):
                                energy_gradient[row_slice] = energy_gradient[
                                    row_slice
                                ] + guidance_weight * potential.evaluate_gradient(
                                    guided_coordinates[row_slice], row_arguments
                                )
                    guidance_update = guidance_update - energy_gradient
                denoised = denoised + guidance_update
                scaled_guidance_update = -guidance_update * step_scale * (sigma_next - sigma_hat) / sigma_hat

            if should_resample:
                sample_count = num_particles if index < len(sigmas) - 2 else 1
                offsets = num_particles * torch.arange(
                    resample_weights.shape[0],
                    device=device,
                ).unsqueeze(-1)
                random_device = resample_weights.device if generator is None else generator.device
                resample_index = (
                    torch.multinomial(
                        resample_weights.to(random_device),
                        sample_count,
                        replacement=True,
                        generator=generator,
                    ).to(device)
                    + offsets
                ).flatten()
                coordinates = coordinates[resample_index]
                noisy = noisy[resample_index]
                expanded_atom_mask = expanded_atom_mask[resample_index]
                denoised = denoised[resample_index]
                energy_trajectory = energy_trajectory[resample_index]
                if scaled_guidance_update is not None:
                    scaled_guidance_update = scaled_guidance_update[resample_index]
                if token_representations is not None:
                    token_representations = token_representations[resample_index]
                if token_a is not None:
                    token_a = token_a[resample_index]
                if index == len(sigmas) - 2:
                    num_effective_samples = num_requested_samples
            if return_token_representations:
                output_token_feature_update = self.output_token_feature_update
                if output_token_feature_update is not None:
                    if token_representations is None:
                        token_representations = torch.zeros_like(cast(Tensor, token_a))
                    token_a = cast(Tensor, token_a)
                    sigma = sigma_hat.expand(token_a.shape[0]).to(device=token_a.device)
                    token_representations = output_token_feature_update(
                        noise_level=self.preconditioner.c_noise(sigma),
                        accumulated=token_representations,
                        next_representation=token_a,
                    )
                elif token_a is not None:
                    token_representations = token_a
            if self.align_reverse_diffusion:
                noisy = _weighted_rigid_align(
                    source=noisy, target=denoised, weight=expanded_atom_mask, backend=self.backend
                )
            derivative = (noisy - denoised) / sigma_hat
            coordinates = noisy + step_scale * (sigma_next - sigma_hat) * derivative
        if not return_token_representations:
            return coordinates
        token_representations = cast(Tensor, token_representations)
        return coordinates, token_representations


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


class Boltz1ConfidenceHead(nn.Module, ABC):
    r"""Predict confidence metrics for structures."""

    conditioning: Boltz1ConfidenceConditioning
    output_head: TokenConfidenceOutputHead
    ranking_plddt_weight: float
    ranking_ptm_weight: float

    def forward(
        self,
        single_inputs: Tensor,
        single: Tensor,
        pair: Tensor,
        coordinates: Tensor,
        *,
        input: Boltz1Input,
        single_diffusion: Tensor | None = None,
        msa_max_depth: int | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[dict[str, Tensor], Tensor]:
        r"""Predict confidence from trunk representations and coordinates."""
        coordinates = _boltz1_coordinates(coordinates)
        single_inputs, single, pair = self._prepare_representations(
            single_inputs,
            single,
            pair,
            input=input,
        )
        single_inputs, single, pair, distances, pair_mask = self.conditioning(
            single_inputs,
            single,
            pair,
            coordinates,
            token_representative_atom_index=input.token_representative_atom_index,
            token_mask=input.token_mask,
            single_diffusion=single_diffusion,
        )
        single, pair = self._refine_representations(
            single,
            pair,
            single_inputs=single_inputs,
            input=input,
            pair_mask=pair_mask,
            msa_max_depth=msa_max_depth,
            generator=generator,
        )
        return self.output_head(single, pair), distances

    @abstractmethod
    def _prepare_representations(
        self,
        single_inputs: Tensor,
        single: Tensor,
        pair: Tensor,
        *,
        input: Boltz1Input,
    ) -> tuple[Tensor, Tensor, Tensor]: ...

    @abstractmethod
    def _refine_representations(
        self,
        single: Tensor,
        pair: Tensor,
        *,
        single_inputs: Tensor,
        input: Boltz1Input,
        pair_mask: Tensor,
        msa_max_depth: int | None,
        generator: torch.Generator | None,
    ) -> tuple[Tensor, Tensor]: ...


class Boltz1OutputTokenFeatureUpdate(nn.Module):
    r"""Accumulate the diffusion-token representation across reverse-diffusion steps for confidence conditioning."""

    def __init__(self, *, token_size: int = 384, fourier_embedding_size: int = 256) -> None:
        super().__init__()
        hidden = 2 * token_size
        self.next_norm = LayerNorm(hidden)
        self.noise_embedding = FrozenFourierEmbedding(fourier_embedding_size)
        self.noise_norm = LayerNorm(fourier_embedding_size)
        self.transition = TripleProductConditionedTransition(hidden, hidden + fourier_embedding_size)

    def forward(self, *, noise_level: Tensor, accumulated: Tensor, next_representation: Tensor) -> Tensor:
        next_representation = self.next_norm(next_representation)
        fourier = self.noise_norm(self.noise_embedding(noise_level))
        fourier = next_representation[..., :1] * 0 + fourier.unsqueeze(-2)
        conditioning = torch.cat([accumulated, fourier], dim=-1)
        return accumulated + self.transition(next_representation, conditioning)


class Boltz1ConfidenceConditioning(nn.Module):
    r"""Condition confidence single and pair representations on sampled coordinates."""

    diffusion_single_norm: nn.Module | None
    diffusion_single_projection: nn.Linear | None
    pair_left_projection: nn.Linear | None
    pair_right_projection: nn.Linear | None
    single_to_pair_product_left: nn.Linear | None
    single_to_pair_product_right: nn.Linear | None
    single_to_pair_product_out: nn.Linear | None
    boundaries: Tensor
    distance_embedding: nn.Embedding

    def __init__(
        self,
        *,
        input_size: int,
        single_size: int,
        pair_size: int,
        num_distogram_bins: int,
        max_distance: float,
        add_single_to_pair_product: bool,
        use_single_diffusion: bool,
        normalize_inputs: bool = False,
        add_single_input_to_single: bool = False,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = backend
        if use_single_diffusion:
            self.diffusion_single_norm = LayerNorm(2 * single_size, backend=backend)
            self.diffusion_single_projection = nn.Linear(2 * single_size, single_size, bias=False)
        else:
            self.diffusion_single_norm = None
            self.diffusion_single_projection = None

        self.pair_size = pair_size
        self.product_size = 2 * pair_size if add_single_to_pair_product else 0
        self.single_input_size = single_size if add_single_input_to_single else 0
        self.pair_left_projection = None
        self.pair_right_projection = None
        self.single_to_pair_product_left = None
        self.single_to_pair_product_right = None
        self.input_projection: NormalizedFeatureProjection | None = None
        if normalize_inputs:
            self.input_projection = NormalizedFeatureProjection(
                input_size,
                2 * pair_size + self.product_size + self.single_input_size,
                feature_size=input_size - single_size,
            )
        else:
            self.pair_left_projection = nn.Linear(input_size, pair_size, bias=False)
            self.pair_right_projection = nn.Linear(input_size, pair_size, bias=False)
        if add_single_to_pair_product and not normalize_inputs:
            self.single_to_pair_product_left = nn.Linear(input_size, pair_size, bias=False)
            self.single_to_pair_product_right = nn.Linear(input_size, pair_size, bias=False)
        self.single_to_pair_product_out = (
            nn.Linear(pair_size, pair_size, bias=False) if add_single_to_pair_product else None
        )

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

    def forward(
        self,
        single_inputs: Tensor,
        single: Tensor,
        pair: Tensor,
        coordinates: Tensor,
        *,
        token_representative_atom_index: Tensor,
        token_mask: Tensor,
        single_diffusion: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        coordinates = _boltz1_coordinates(coordinates)
        num_samples = coordinates.shape[-3]
        pair_left, pair_right, product, single_input = self._project_inputs(single_inputs)
        single = insert_sample_axis(single, num_samples, dim=-3)
        if single_input is not None:
            single = single + single_input.unsqueeze(-3)
        if self.diffusion_single_projection is not None and self.diffusion_single_norm is not None:
            single = single + self.diffusion_single_projection(
                self.diffusion_single_norm(cast(Tensor, single_diffusion))
            )

        pair = insert_sample_axis(pair, num_samples, dim=-4)
        pair = pair + pair_left[..., None, :, None, :]
        pair = pair + pair_right[..., None, None, :, :]
        if product is not None and self.single_to_pair_product_out is not None:
            product_left, product_right = product
            pair_product = self.single_to_pair_product_out(product_left.unsqueeze(-2) * product_right.unsqueeze(-3))
            pair = pair + pair_product.unsqueeze(-4)

        representative = gather_atoms_by_index(
            coordinates,
            insert_sample_axis(token_representative_atom_index, num_samples, dim=-2),
        )
        distances = pairwise_distance(representative)
        distogram = (distances.unsqueeze(-1) > self.boundaries).sum(dim=-1).long()
        pair = pair + self.distance_embedding(distogram)

        pair_mask = insert_sample_axis(pair_mask_from_token_mask(token_mask, backend=self.backend), num_samples, dim=-3)
        single_inputs = insert_sample_axis(single_inputs, num_samples, dim=-3)
        return single_inputs, single, pair, distances, pair_mask

    def _project_inputs(
        self, single_inputs: Tensor
    ) -> tuple[Tensor, Tensor, tuple[Tensor, Tensor] | None, Tensor | None]:
        if self.input_projection is not None:
            left, right, product, single = self.input_projection(single_inputs).split(
                (self.pair_size, self.pair_size, self.product_size, self.single_input_size), dim=-1
            )
            product_pair = (
                (product[..., : self.pair_size], product[..., self.pair_size :]) if self.product_size else None
            )
            return left, right, product_pair, single if self.single_input_size else None

        product_pair = None
        if self.single_to_pair_product_left is not None and self.single_to_pair_product_right is not None:
            product_pair = self.single_to_pair_product_left(single_inputs), self.single_to_pair_product_right(
                single_inputs
            )
        return (
            cast(nn.Linear, self.pair_left_projection)(single_inputs),
            cast(nn.Linear, self.pair_right_projection)(single_inputs),
            product_pair,
            None,
        )


class Boltz1TrunkImitationConfidenceHead(Boltz1ConfidenceHead):
    r"""Rebuild and refine a confidence-specific copy of the Boltz-1 trunk representations."""

    def __init__(
        self,
        input_size: int,
        single_size: int = 384,
        pair_size: int = 128,
        atom_hidden_size: int = 128,
        atom_pair_hidden_size: int = 16,
        atom_feature_size: int = Boltz1Config.atom_features.size,
        num_query_atoms: int = 32,
        num_key_atoms: int = 128,
        num_atom_encoder_blocks: int = 3,
        num_atom_encoder_attention_heads: int = 4,
        num_blocks: int = 48,
        num_pair_attention_heads: int = 16,
        num_distogram_bins: int = 64,
        max_distance: float = 22.0,
        num_plddt_bins: int = 50,
        num_pae_bins: int = 64,
        num_pde_bins: int = 64,
        compute_pae: bool = True,
        add_single_to_pair_product: bool = True,
        use_single_diffusion: bool = True,
        ranking_plddt_weight: float = 4.0,
        ranking_ptm_weight: float = 1.0,
        use_atom_encoder: bool = True,
        use_msa: bool = True,
        msa_size: int = 64,
        use_paired_feature: bool = False,
        num_msa_blocks: int = 4,
        outer_product_hidden_size: int = 32,
        msa_dropout: float = 0.15,
        msa_pair_dropout: float = 0.25,
        pair_dropout: float = 0.25,
        update_single: bool = True,
        num_msa_attention_heads: int = 8,
        msa_attention_head_size: int = 32,
        msa_triangle_attention_head_size: int = 32,
        num_msa_triangle_attention_heads: int = 4,
        triangle_attention_head_size: int = 32,
        num_triangle_attention_heads: int = 4,
        max_relative_residue: int = Boltz1Config.max_relative_residue,
        max_relative_chain: int = Boltz1Config.max_relative_chain,
        checkpoint_group_size: int = 1,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.ranking_plddt_weight = ranking_plddt_weight
        self.ranking_ptm_weight = ranking_ptm_weight
        self.max_relative_residue = max_relative_residue
        self.max_relative_chain = max_relative_chain
        self.input_embeddings = Boltz1InputEmbeddings(
            single_size=single_size,
            atom_hidden_size=atom_hidden_size,
            atom_pair_hidden_size=atom_pair_hidden_size,
            atom_feature_size=atom_feature_size,
            num_query_atoms=num_query_atoms,
            num_key_atoms=num_key_atoms,
            num_atom_encoder_blocks=num_atom_encoder_blocks,
            num_atom_encoder_attention_heads=num_atom_encoder_attention_heads,
            use_atom_encoder=use_atom_encoder,
            backend=backend,
        )
        self.single_init_projection = nn.Linear(input_size, single_size, bias=False)
        self.pair_left_projection = nn.Linear(input_size, pair_size, bias=False)
        self.pair_right_projection = nn.Linear(input_size, pair_size, bias=False)
        self.relative_position_embedder = RelativePositionEmbedder(
            4 * max_relative_residue + 2 * max_relative_chain + 7, pair_size
        )
        self.token_bond_projection = nn.Linear(1, pair_size, bias=False)
        self.single_recycle_norm = LayerNorm(single_size, backend=backend)
        self.single_recycle_projection = nn.Linear(single_size, single_size, bias=False)
        self.pair_recycle_norm = LayerNorm(pair_size, backend=backend)
        self.pair_recycle_projection = nn.Linear(pair_size, pair_size, bias=False)
        nn.init.zeros_(self.single_recycle_projection.weight)
        nn.init.zeros_(self.pair_recycle_projection.weight)

        self.conditioning = Boltz1ConfidenceConditioning(
            input_size=input_size,
            single_size=single_size,
            pair_size=pair_size,
            num_distogram_bins=num_distogram_bins,
            max_distance=max_distance,
            add_single_to_pair_product=add_single_to_pair_product,
            use_single_diffusion=use_single_diffusion,
            backend=backend,
        )

        self.msa_trunk: Boltz1MsaTrunk | None = None
        if use_msa:
            self.msa_trunk = Boltz1MsaTrunk(
                single_size=input_size,
                pair_size=pair_size,
                msa_size=msa_size,
                num_blocks=num_msa_blocks,
                use_paired_feature=use_paired_feature,
                outer_product_hidden_size=outer_product_hidden_size,
                msa_dropout=msa_dropout,
                pair_dropout=msa_pair_dropout,
                num_msa_attention_heads=num_msa_attention_heads,
                msa_attention_head_size=msa_attention_head_size,
                triangle_attention_head_size=msa_triangle_attention_head_size,
                num_triangle_attention_heads=num_msa_triangle_attention_heads,
                backend=backend,
            )
        self.pairformer_stack: PairformerStack | None = None
        self.pair_update_stack: TrianglePairUpdateStack | None = None
        if update_single:
            self.pairformer_stack = PairformerStack(
                num_blocks=num_blocks,
                single_size=single_size,
                pair_size=pair_size,
                triangle_attention_head_size=triangle_attention_head_size,
                num_triangle_attention_heads=num_triangle_attention_heads,
                num_pair_attention_heads=num_pair_attention_heads,
                dropout=pair_dropout,
                checkpoint_group_size=checkpoint_group_size,
                block=LineDropoutPairformerBlock,
                backend=backend,
            )
        else:
            self.pair_update_stack = TrianglePairUpdateStack(
                num_blocks=num_blocks,
                pair_size=pair_size,
                triangle_attention_head_size=triangle_attention_head_size,
                num_triangle_attention_heads=num_triangle_attention_heads,
                dropout=pair_dropout,
                block=LineDropoutTrianglePairUpdateBlock,
                backend=backend,
            )
        self.final_single_norm = LayerNorm(single_size, backend=backend)
        self.final_pair_norm = LayerNorm(pair_size, backend=backend)
        self.output_head = TokenConfidenceOutputHead(
            single_size=single_size,
            pair_size=pair_size,
            num_plddt_bins=num_plddt_bins,
            num_pae_bins=num_pae_bins if compute_pae else None,
            num_pde_bins=num_pde_bins,
        )

    def _prepare_representations(
        self,
        single_inputs: Tensor,
        single: Tensor,
        pair: Tensor,
        *,
        input: Boltz1Input,
    ) -> tuple[Tensor, Tensor, Tensor]:
        single_inputs = self.input_embeddings(
            atom_features=input.atom_features,
            reference_positions=input.reference_positions,
            atom_mask=input.atom_mask,
            reference_space_id=input.reference_space_id,
            atom_to_token=input.atom_to_token,
            residue_type_features=input.residue_type_features,
            msa_profile=input.msa_profile,
            deletion_mean=input.deletion_mean,
            pocket_feature=input.pocket_feature,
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
            max_relative_residue=self.max_relative_residue,
            max_relative_chain=self.max_relative_chain,
            chain_gate="not_same_chain",
            dtype=single.dtype,
        )
        pair_init = pair_init + self.relative_position_embedder(relative_features)
        pair_init = pair_init + self.token_bond_projection(input.token_bonds.unsqueeze(-1).to(pair_init.dtype))
        single = single_init + self.single_recycle_projection(self.single_recycle_norm(single))
        pair = pair_init + self.pair_recycle_projection(self.pair_recycle_norm(pair))
        return single_inputs, single, pair

    def _refine_representations(
        self,
        single: Tensor,
        pair: Tensor,
        *,
        single_inputs: Tensor,
        input: Boltz1Input,
        pair_mask: Tensor,
        msa_max_depth: int | None,
        generator: torch.Generator | None,
    ) -> tuple[Tensor, Tensor]:
        if self.msa_trunk is not None and input.msa_tokens is not None:
            num_samples = single.shape[-3]
            pair = pair + cast(Boltz1MsaTrunk, self.msa_trunk)(
                pair,
                single_inputs,
                msa_tokens=insert_sample_axis(input.msa_tokens, num_samples, dim=-3),
                has_deletion=insert_sample_axis(cast(Tensor, input.has_deletion), num_samples, dim=-3),
                deletion_value=insert_sample_axis(cast(Tensor, input.deletion_value), num_samples, dim=-3),
                is_paired=insert_sample_axis(cast(Tensor, input.msa_paired), num_samples, dim=-3),
                msa_mask=insert_sample_axis(cast(Tensor, input.msa_mask), num_samples, dim=-3),
                token_mask=insert_sample_axis(input.token_mask, num_samples, dim=-2),
                pair_mask=pair_mask,
                msa_max_depth=msa_max_depth,
                generator=generator,
            )
        if self.pairformer_stack is not None:
            single, pair = self.pairformer_stack(single, pair, pair_mask=pair_mask)
        else:
            pair = cast(TrianglePairUpdateStack, self.pair_update_stack)(
                pair,
                pair_mask=pair_mask,
            )
        return self.final_single_norm(single), self.final_pair_norm(pair)


class Boltz1TrunkReuseConfidenceHead(Boltz1ConfidenceHead):
    r"""Normalize and refine the trunk representations supplied by the Boltz-1 model."""

    def __init__(
        self,
        input_size: int,
        single_size: int = 384,
        pair_size: int = 128,
        num_blocks: int = 48,
        num_pair_attention_heads: int = 16,
        triangle_attention_head_size: int = 32,
        num_triangle_attention_heads: int = 4,
        num_distogram_bins: int = 64,
        max_distance: float = 22.0,
        num_plddt_bins: int = 50,
        num_pae_bins: int = 64,
        num_pde_bins: int = 64,
        compute_pae: bool = True,
        add_single_to_pair_product: bool = True,
        add_single_input_to_single: bool = True,
        add_pair_input_to_pair: bool = True,
        use_single_diffusion: bool = True,
        ranking_plddt_weight: float = 4.0,
        ranking_ptm_weight: float = 1.0,
        pair_dropout: float = 0.25,
        update_single: bool = True,
        max_relative_residue: int = Boltz1Config.max_relative_residue,
        max_relative_chain: int = Boltz1Config.max_relative_chain,
        checkpoint_group_size: int = 1,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.ranking_plddt_weight = ranking_plddt_weight
        self.ranking_ptm_weight = ranking_ptm_weight
        self.max_relative_residue = max_relative_residue
        self.max_relative_chain = max_relative_chain
        self.single_norm: LayerNorm | None = None
        if update_single:
            self.single_norm = LayerNorm(single_size, backend=backend)
        self.pair_norm = LayerNorm(pair_size, backend=backend)
        self.relative_position_embedder: RelativePositionEmbedder | None = None
        self.token_bond_projection: nn.Linear | None = None
        if add_pair_input_to_pair:
            self.relative_position_embedder = RelativePositionEmbedder(
                4 * max_relative_residue + 2 * max_relative_chain + 7, pair_size
            )
            self.token_bond_projection = nn.Linear(1, pair_size, bias=False)

        self.conditioning = Boltz1ConfidenceConditioning(
            input_size=input_size,
            single_size=single_size,
            pair_size=pair_size,
            num_distogram_bins=num_distogram_bins,
            max_distance=max_distance,
            add_single_to_pair_product=add_single_to_pair_product,
            use_single_diffusion=use_single_diffusion,
            normalize_inputs=True,
            add_single_input_to_single=add_single_input_to_single,
            backend=backend,
        )

        self.pairformer_stack: PairformerStack | None = None
        self.pair_update_stack: TrianglePairUpdateStack | None = None
        if update_single:
            self.pairformer_stack = PairformerStack(
                num_blocks=num_blocks,
                single_size=single_size,
                pair_size=pair_size,
                triangle_attention_head_size=triangle_attention_head_size,
                num_triangle_attention_heads=num_triangle_attention_heads,
                num_pair_attention_heads=num_pair_attention_heads,
                dropout=pair_dropout,
                checkpoint_group_size=checkpoint_group_size,
                block=LineDropoutPairformerBlock,
                backend=backend,
            )
        else:
            self.pair_update_stack = TrianglePairUpdateStack(
                num_blocks=num_blocks,
                pair_size=pair_size,
                triangle_attention_head_size=triangle_attention_head_size,
                num_triangle_attention_heads=num_triangle_attention_heads,
                dropout=pair_dropout,
                block=LineDropoutTrianglePairUpdateBlock,
                backend=backend,
            )
        self.output_head = TokenConfidenceOutputHead(
            single_size=single_size,
            pair_size=pair_size,
            num_plddt_bins=num_plddt_bins,
            num_pae_bins=num_pae_bins if compute_pae else None,
            num_pde_bins=num_pde_bins,
        )

    def _prepare_representations(
        self,
        single_inputs: Tensor,
        single: Tensor,
        pair: Tensor,
        *,
        input: Boltz1Input,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if self.single_norm is not None:
            single = self.single_norm(single)
        pair = self.pair_norm(pair)
        if self.relative_position_embedder is not None and self.token_bond_projection is not None:
            relative_features = generate_relative_position_features(
                residue_index=input.residue_index,
                chain_index=input.chain_index,
                entity_index=input.entity_index,
                symmetry_index=input.symmetry_index,
                token_index=input.token_index,
                cyclic_period=input.cyclic_period,
                max_relative_residue=self.max_relative_residue,
                max_relative_chain=self.max_relative_chain,
                chain_gate="not_same_chain",
                dtype=pair.dtype,
            )
            pair = pair + self.relative_position_embedder(relative_features)
            pair = pair + self.token_bond_projection(input.token_bonds.unsqueeze(-1).to(pair.dtype))
        return single_inputs, single, pair

    def _refine_representations(
        self,
        single: Tensor,
        pair: Tensor,
        *,
        single_inputs: Tensor,
        input: Boltz1Input,
        pair_mask: Tensor,
        msa_max_depth: int | None,
        generator: torch.Generator | None,
    ) -> tuple[Tensor, Tensor]:
        if self.pairformer_stack is not None:
            return self.pairformer_stack(single, pair, pair_mask=pair_mask)
        pair = cast(TrianglePairUpdateStack, self.pair_update_stack)(
            pair,
            pair_mask=pair_mask,
        )
        return single, pair


def _boltz1_confidence_scores(
    logits: dict[str, Tensor],
    *,
    distances: Tensor,
    input: Boltz1Input,
    distogram_logits: Tensor,
    coordinates: Tensor,
    ranking_plddt_weight: float,
    ranking_ptm_weight: float,
    backend: str = "auto",
) -> dict[str, Tensor]:
    r"""Derive confidence scores and ranking metrics from confidence logits."""
    plddt = plddt_from_logits(logits["plddt_logits"])
    num_samples = coordinates.shape[-3]
    token_mask = insert_sample_axis(input.token_mask, num_samples, dim=-2).to(plddt)

    molecule_type = _molecule_type_for_confidence(input, num_samples, plddt.device)
    is_ligand = (molecule_type == 3).to(plddt)
    chain_index = insert_sample_axis(input.chain_index, num_samples, dim=-2)
    different_chain = (chain_index.unsqueeze(-1) != chain_index.unsqueeze(-2)).to(plddt)
    interface_weight = interface_confidence_weights(
        distances,
        chain_index,
        is_ligand,
        token_mask,
        ligand_weight=2.0,
        interface_weight=1.0,
        background_weight=0.0,
    )
    # A single-chain, ligand-free complex has an identically zero weight, so this is NaN by design: a monomer
    # has no interface and the interface pLDDT is undefined rather than zero.
    mean_plddt = weighted_mean(plddt, token_mask, backend=backend)
    complex_iplddt = weighted_mean(plddt, interface_weight, backend=backend)

    pde = categorical_mean(logits["pde_logits"], end=32.0)
    distogram_probability = distogram_logits.softmax(dim=-1)
    contact_bin_count = min(20, distogram_probability.shape[-1])
    predicted_contact = distogram_probability[..., :contact_bin_count].sum(dim=-1)[:, None]
    token_index = insert_sample_axis(input.token_index, num_samples, dim=-2)
    same_token = (chain_index.unsqueeze(-1) == chain_index.unsqueeze(-2)) & (
        token_index.unsqueeze(-1) == token_index.unsqueeze(-2)
    )
    valid_pair = token_mask.bool().unsqueeze(-1) & token_mask.bool().unsqueeze(-2) & ~same_token
    contact_pair_weight = predicted_contact.masked_fill(~valid_pair, 0.0)
    complex_pde = weighted_mean(pde.flatten(-2), contact_pair_weight.flatten(-2), backend=backend)
    interface_pair_weight = contact_pair_weight.masked_fill(~different_chain.bool(), 0.0)
    complex_ipde = weighted_mean(pde.flatten(-2), interface_pair_weight.flatten(-2), backend=backend)

    scores = {
        "plddt": plddt,
        "pde": pde,
        "mean_plddt": mean_plddt,
        "complex_iplddt": complex_iplddt,
        "complex_pde": complex_pde,
        "complex_ipde": complex_ipde,
    }
    pae_logits = logits.get("pae_logits")
    if pae_logits is not None:
        pae = categorical_mean(pae_logits, end=32.0)
        frame_mask = _boltz1_coordinate_frames(coordinates, input=input)[1].to(pae_logits)
        pair_mask = frame_mask.unsqueeze(-1) * token_mask.unsqueeze(-2) * token_mask.unsqueeze(-1)
        interface_mask = pair_mask * different_chain.to(pae_logits)
        num_pae_bins = pae_logits.shape[-1]
        bin_centers = (torch.arange(num_pae_bins, device=pae_logits.device, dtype=pae_logits.dtype) + 0.5) * (
            32.0 / num_pae_bins
        )
        num_residues = token_mask.sum(dim=-1, keepdim=True)
        tm_expected = tm_weight_from_pae(pae_logits, num_residues.unsqueeze(-1), bin_centers=bin_centers)
        is_ligand = (molecule_type == 3).to(pae_logits)
        is_protein = (molecule_type == 0).to(pae_logits)
        ligand_mask = interface_mask * (
            is_ligand.unsqueeze(-1) * is_protein.unsqueeze(-2) + is_protein.unsqueeze(-1) * is_ligand.unsqueeze(-2)
        )
        protein_mask = interface_mask * is_protein.unsqueeze(-1) * is_protein.unsqueeze(-2)
        chain_values = input.chain_index.values() if isinstance(input.chain_index, NestedTensor) else input.chain_index
        chain_indices = torch.unique(chain_values)
        chain_pair_iptm = chain_pair_tm_scores(
            tm_expected, chain_index, chain_indices, pair_weights=pair_mask, backend=backend
        )
        ptm_scores = {
            "ptm": predicted_tm_score(tm_expected, pair_weights=pair_mask, backend=backend),
            "iptm": predicted_tm_score(tm_expected, pair_weights=interface_mask, backend=backend),
            "ligand_iptm": predicted_tm_score(tm_expected, pair_weights=ligand_mask, backend=backend),
            "protein_iptm": predicted_tm_score(tm_expected, pair_weights=protein_mask, backend=backend),
            "chain_pair_iptm": chain_pair_iptm,
        }
        scores["pae"] = pae
        scores.update(ptm_scores)
        ptm_for_ranking = torch.where(
            torch.isclose(ptm_scores["iptm"], torch.zeros_like(ptm_scores["iptm"])),
            ptm_scores["ptm"],
            ptm_scores["iptm"],
        )
        scores["confidence_score"] = (
            ranking_plddt_weight * (mean_plddt / 100.0) + ranking_ptm_weight * ptm_for_ranking
        ) / (ranking_plddt_weight + ranking_ptm_weight)
    else:
        scores["confidence_score"] = mean_plddt / 100.0
    return scores


def _boltz1_coordinate_frames(
    coordinates: Tensor,
    *,
    input: Boltz1Input,
    atom_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    r"""Evaluate predicted coordinate frame geometry."""
    num_samples = coordinates.shape[-3]
    frame_index = insert_sample_axis(input.frame_atom_index, num_samples, dim=-3).to(
        device=coordinates.device, dtype=torch.long
    )
    chain_index = input.chain_index
    molecule_type = input.molecule_type
    atom_to_token = input.atom_to_token.long()
    atom_chain_index = torch.gather(chain_index, dim=-1, index=atom_to_token)
    structural_atom_mask = input.atom_mask.bool()
    if atom_mask is None:
        atom_mask = insert_sample_axis(structural_atom_mask, num_samples, dim=-2)
    else:
        atom_mask = atom_mask.to(device=coordinates.device, dtype=torch.bool)

    ligand = input.token_mask.bool() & (molecule_type == 3)
    centers = input.token_center_atom_index.to(device=coordinates.device, dtype=torch.long)
    frame_index = _nearest_atom_frames(
        coordinates,
        frame_index,
        token_mask=ligand,
        center_index=centers,
        token_group=chain_index,
        atom_group=atom_chain_index,
        atom_mask=structural_atom_mask,
        resolved=atom_mask,
    )

    frames = torch.take_along_dim(coordinates.unsqueeze(-2), frame_index.unsqueeze(-1), dim=-3)
    frame_resolved = torch.take_along_dim(atom_mask.unsqueeze(-1), frame_index, dim=-2).all(dim=-1)
    center_index = insert_sample_axis(centers, num_samples, dim=-2)
    center_resolved = torch.gather(atom_mask, dim=-1, index=center_index)
    first = frames[..., 1, :] - frames[..., 0, :]
    second = frames[..., 1, :] - frames[..., 2, :]
    first_norm = torch.linalg.norm(first, dim=-1)
    second_norm = torch.linalg.norm(second, dim=-1)
    first_direction = first / (first_norm.unsqueeze(-1) + 1e-6)
    second_direction = second / (second_norm.unsqueeze(-1) + 1e-6)
    cosine = (first_direction * second_direction).sum(dim=-1)
    valid_geometry = (
        (cosine.abs() < 0.9063)
        & (first_norm > 1e-2)
        & (second_norm > 1e-2)
        & frame_resolved
        & center_resolved
        & insert_sample_axis(input.token_mask, num_samples, dim=-2).to(
            device=coordinates.device,
            dtype=torch.bool,
        )
    )
    return frame_index, valid_geometry


def _molecule_type_for_confidence(input: Boltz1Input, num_samples: int, device: torch.device) -> Tensor:
    r"""Add the confidence sample axis to per-token molecule types."""
    return insert_sample_axis(input.molecule_type, num_samples, dim=-2).to(device=device, dtype=torch.long)


def _gather_boltz1_structure_target(
    target: Boltz1StructureTarget,
    input: Boltz1Input,
) -> tuple[Tensor, Tensor]:
    r"""Gather canonical truth onto the model atom axis."""
    return gather_model_coordinates(
        target.coordinates, target.coordinate_mask, input.atom_index, input.atom_mask.to(torch.bool)
    )


def _lower_feature_carrier(values: Tensor, available: Tensor | None, *, dtype: torch.dtype) -> Tensor:
    r"""Mask unavailable entries and lower integer or Boolean feature carriers without float64 promotion."""
    if values.is_complex():
        return values
    masked = values if available is None else torch.where(available, values, 0)
    if masked.is_floating_point():
        return masked
    return masked.to(dtype=dtype)


def _boltz1_coordinates(coordinates: Tensor, *, dtype: torch.dtype | None = None) -> Tensor:
    r"""Project a complete model-state coordinate field at a public boundary."""
    if coordinates.dim() == 0 or coordinates.shape[-1] != 3:
        fail("value_invalid", RequestRef("coordinates", str(tuple(coordinates.shape))))
    return project_model_coordinates(
        coordinates,
        torch.ones_like(coordinates[..., 0], dtype=torch.bool),
        dtype=dtype,
        feature="Boltz1 model-state coordinates",
    )


def _center_sample_coordinates(coordinates: Tensor, atom_mask: Tensor) -> Tensor:
    r"""Center each sample on its valid atoms before rigid augmentation."""
    valid = atom_mask.bool().unsqueeze(-1)
    total = coordinates.masked_fill(~valid, 0).sum(-2, keepdim=True)
    centroid = total / valid.sum(-2, keepdim=True).clamp_min(1)
    return coordinates - centroid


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
class Boltz1Pocket:
    r"""
    Define pocket conditioning.

    The encoding admits a single binder chain and an explicitly declared
    contact-residue list; the 6 A cutoff is the training-time contact definition and
    is not recomputed at fold time. Training-only sampling controls are not
    representable.

    Attributes:
        binder: The ``instance_id`` of the single binder chain.
        pocket: `ComponentRef` values naming the pocket contact residues.
    """

    binder: str
    pocket: tuple[ComponentRef, ...] = ()


class Boltz1PocketClass(IntEnum):
    r"""Columns of the Boltz-1 pocket one-hot features."""

    UNSPECIFIED = 0
    UNSELECTED = 1
    POCKET = 2
    BINDER = 3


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


class Boltz1TrunkOutput(NamedTuple):
    r"""Named representations returned by the recycling trunk."""

    single_inputs: Tensor
    single: Tensor
    pair: Tensor
    distogram_logits: Tensor
    relative_position_encoding: Tensor


@tensorclass
class Boltz1StructureTarget:
    r"""
    Canonical structure truth for training.

    ``B`` is batch size and ``A_system`` is the number of canonical system atoms.

    Local symmetry groups refer to the model atom axis.

    Attributes:
        coordinates: Canonical atom coordinates with shape ``(B, A_system, 3)`` in angstroms.
        coordinate_mask: Resolved-coordinate mask with shape ``(B, A_system)``.
        chain_span: Half-open canonical chain spans with shape ``(B, C, 2)``.
        chain_equivalence_index: Actual physical-evidence equivalence ids with
            shape ``(B, C)``.
        symmetry_atom_index: Current-axis atoms in each local symmetry
            group with shape ``(B, G, W)`` and ``-1`` padding.
        symmetry_permutation: Complete local permutations with shape
            ``(B, G, P, W)`` and ``-1`` padding.
    """

    coordinates: Tensor
    coordinate_mask: Tensor
    chain_span: Tensor
    chain_equivalence_index: Tensor
    symmetry_atom_index: Tensor = field(metadata={"ragged_dims": (0, 1)})
    symmetry_permutation: Tensor = field(metadata={"ragged_dims": (0, 1, 2)})


@tensorclass
class Boltz1Input:
    r"""
    Input tensors.

    The atom axis follows the prepared slot map. Prepared inputs use an empty tensorclass batch size.

    ``B`` is batch size, ``N`` token count, ``A`` atom count, and ``M`` MSA depth.

    Attributes:
        token_mask: Valid-token mask with shape ``(B, N)``.
        residue_index: Chain-local residue indices with shape ``(B, N)``.
        chain_index: Molecular-instance indices with shape ``(B, N)``.
        entity_index: Molecular-entity indices with shape ``(B, N)``.
        symmetry_index: Copy indices within each entity with shape ``(B, N)``.
        token_index: Token indices in the prepared layout with shape ``(B, N)``.
        atom_features: Reference atom features with shape ``(B, A, C_atom)``.
        atom_to_token: Token index for each atom with shape ``(B, A)``.
        atom_mask: Valid-atom mask with shape ``(B, A)``.
        reference_positions: Reference conformer coordinates with shape ``(B, A, 3)`` in angstroms.
        reference_space_id: Reference conformer group IDs with shape ``(B, A)``.
        atom_token_index: Atom indices within each token with shape ``(B, A)``.
        token_center_atom_index: Center atom index for each token with shape ``(B, N)``.
        token_representative_atom_index: Representative atom index for each token with shape ``(B, N)``.
        residue_type_features: Residue one-hot features with shape ``(B, N, len(TOKENS))``.
        msa_profile: Canonical MSA profile with shape ``(B, N, len(TOKENS))``.
        deletion_mean: Mean MSA deletion value for each token with shape ``(B, N)``.
        token_bonds: Token-level bond adjacency with shape ``(B, N, N)``.
        molecule_type: Molecular category IDs with shape ``(B, N)``.
        geometry_pair_index: Atom-pair indices for molecular distance bounds with shape ``(B, 2, P)``.
        geometry_bond_mask: Mask of directly bonded geometry pairs with shape ``(B, P)``.
        geometry_angle_mask: Mask of two-bond angle endpoint pairs with shape ``(B, P)``.
        geometry_upper_bounds: Upper distance bounds with shape ``(B, P)`` in angstroms.
        geometry_lower_bounds: Lower distance bounds with shape ``(B, P)`` in angstroms.
        chiral_atom_index: Chiral-center improper-dihedral atom indices with shape ``(B, 4, C)``.
        chiral_atom_positive: Positive-dihedral flag for each chiral-center constraint with shape ``(B, C)``.
        stereobond_index: Stereo-bond dihedral atom indices with shape ``(B, 4, S)``.
        stereobond_trans: Trans flag for each declared control-atom tuple with shape ``(B, S)``.
        planar_bond_index: Planar double-bond atom indices with shape ``(B, 6, D)``.
        connected_chain_index: Covalently joined chain pairs with shape ``(B, 2, K)``.
        connected_atom_index: Covalently joined atom pairs with shape ``(B, 2, K)``.
        symmetric_chain_index: Same-entity chain-copy pairs with shape ``(B, 2, Q)``.
        frame_atom_index: Reference-frame atom indices with shape ``(B, N, 3)``.
        atom_index: Canonical atom index for each model atom with shape ``(B, A)`` and ``-1`` padding.
        cyclic_period: Optional cyclic periods for relative positions with shape ``(B, N)``.
        msa_tokens: Optional canonical MSA classes with shape ``(B, M, N)``.
        has_deletion: Optional MSA deletion-presence flags with shape ``(B, M, N)``.
        deletion_value: Optional MSA deletion values with shape ``(B, M, N)``.
        msa_paired: Optional MSA pairing flags with shape ``(B, M, N)``.
        msa_mask: Optional MSA validity mask with shape ``(B, M, N)``.
        pocket_feature: Optional one-hot pocket features with shape ``(B, N, 4)``. The classes are
            ``UNSPECIFIED``, ``UNSELECTED``, ``POCKET``, and ``BINDER``. ``None`` uses ``UNSPECIFIED`` for all tokens.
    """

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
    token_representative_atom_index: Tensor = field()
    residue_type_features: Tensor = field()
    msa_profile: Tensor = field()
    deletion_mean: Tensor = field()
    token_bonds: Tensor = field(metadata={"ragged_dims": (0, 1)})
    molecule_type: Tensor = field()
    geometry_pair_index: Tensor = field(metadata={"ragged_dims": (1,)})
    geometry_bond_mask: Tensor = field()
    geometry_angle_mask: Tensor = field()
    geometry_upper_bounds: Tensor = field()
    geometry_lower_bounds: Tensor = field()
    chiral_atom_index: Tensor = field(metadata={"ragged_dims": (1,)})
    chiral_atom_positive: Tensor = field()
    stereobond_index: Tensor = field(metadata={"ragged_dims": (1,)})
    stereobond_trans: Tensor = field()
    planar_bond_index: Tensor = field(metadata={"ragged_dims": (1,)})
    connected_chain_index: Tensor = field(metadata={"ragged_dims": (1,)})
    connected_atom_index: Tensor = field(metadata={"ragged_dims": (1,)})
    symmetric_chain_index: Tensor = field(metadata={"ragged_dims": (1,)})
    frame_atom_index: Tensor = field()
    atom_index: Tensor = field()
    cyclic_period: Tensor | None = None
    msa_tokens: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    has_deletion: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    deletion_value: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    msa_paired: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    msa_mask: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    pocket_feature: Tensor | None = None


class Boltz1Representations(TensorCollection):
    r"""
    Raw trunk representations surfaced by ``Boltz1Model.representations``.

    Attributes:
        single: Trunk single representation with shape ``(B, N, C_single)``.
        pair: Trunk pair representation with shape ``(B, N, N, C_pair)``.
    """

    single: Tensor
    pair: Tensor


class Boltz1ConfidenceOutput(TensorCollection):
    r"""
    Raw confidence predictions and derived values.

    Attributes:
        single: Trunk single representation with shape ``(B, N, single_size)``.
        pair: Trunk pair representation with shape ``(B, N, N, pair_size)``.
        coordinates: Sampled atom coordinates with shape ``(B, S, A, 3)`` in angstroms.
        distogram_logits: Detached token-pair distance logits with shape ``(B, N, N, D)``.
        plddt_logits: Per-token confidence logits with shape ``(B, S, N, D_plddt)``.
        pde_logits: Token-pair distance-error logits with shape ``(B, S, N, N, D_pde)``.
        resolved_logits: Per-token logits in ``[unresolved, resolved]`` order
            with shape ``(B, S, N, 2)``.
        plddt: Expected pLDDT values on the ``0--100`` scale with shape ``(B, S, N)``.
        pde: Expected PDE in angstroms with shape ``(B, S, N, N)``.
        mean_plddt: Mean complex pLDDT with shape ``(B, S)``.
        complex_iplddt: Interface-weighted pLDDT with shape ``(B, S)``.
        complex_pde: Distogram-contact-weighted PDE with shape ``(B, S)``.
        complex_ipde: Interface distogram-contact-weighted PDE with shape
            ``(B, S)``.
        confidence_score: Ranking confidence with shape ``(B, S)``.
        pae_logits: Optional token-pair aligned-error logits with shape ``(B, S, N, N, D_pae)``.
        pae: Optional expected PAE in angstroms with shape ``(B, S, N, N)``.
        ptm: Optional predicted TM score with shape ``(B, S)``.
        iptm: Optional interface predicted TM score with shape ``(B, S)``.
        ligand_iptm: Optional protein-ligand predicted TM score with shape
            ``(B, S)``.
        protein_iptm: Optional protein-protein predicted TM score with shape
            ``(B, S)``.
        chain_pair_iptm: Optional ordered chain-pair predicted TM scores with
            shape ``(B, S, C, C)`` in sorted unique modeled canonical chain-ID order.
    """

    single: Tensor
    pair: Tensor
    coordinates: Tensor
    distogram_logits: Tensor
    plddt_logits: Tensor
    pde_logits: Tensor
    resolved_logits: Tensor
    plddt: Tensor
    pde: Tensor
    mean_plddt: Tensor
    complex_iplddt: Tensor
    complex_pde: Tensor
    complex_ipde: Tensor
    confidence_score: Tensor
    pae_logits: OptionalTensor
    pae: OptionalTensor
    ptm: OptionalTensor
    iptm: OptionalTensor
    ligand_iptm: OptionalTensor
    protein_iptm: OptionalTensor
    chain_pair_iptm: OptionalTensor


class Boltz1SamplingOutput(TensorCollection):
    r"""
    Predictions from one reverse-diffusion sampling call.

    Attributes:
        single: Trunk single representation with shape ``(B, N, single_size)``.
        pair: Trunk pair representation with shape ``(B, N, N, pair_size)``.
        coordinates: Sampled atom coordinates with shape ``(B, S, A, 3)`` in
            angstroms.
        distogram_logits: Detached token-pair distance logits with shape ``(B, N, N, D)``.
        plddt_logits: Optional per-token confidence logits with shape ``(B, S, N, D_plddt)``.
        pde_logits: Optional token-pair distance-error logits with shape ``(B, S, N, N, D_pde)``.
        resolved_logits: Optional per-token logits in ``[unresolved, resolved]`` order
            with shape ``(B, S, N, 2)``.
        plddt: Optional expected pLDDT values on the ``0--100`` scale with shape ``(B, S, N)``.
        pde: Optional expected PDE in angstroms with shape ``(B, S, N, N)``.
        mean_plddt: Optional mean complex pLDDT with shape ``(B, S)``.
        complex_iplddt: Optional interface-weighted pLDDT with shape ``(B, S)``.
        complex_pde: Optional distogram-contact-weighted PDE with shape ``(B, S)``.
        complex_ipde: Optional interface distogram-contact-weighted PDE with shape
            ``(B, S)``.
        confidence_score: Optional ranking confidence with shape ``(B, S)``.
        pae_logits: Optional token-pair aligned-error logits with shape ``(B, S, N, N, D_pae)``.
        pae: Optional expected PAE in angstroms with shape ``(B, S, N, N)``.
        ptm: Optional predicted TM score with shape ``(B, S)``.
        iptm: Optional interface predicted TM score with shape ``(B, S)``.
        ligand_iptm: Optional protein-ligand predicted TM score with shape
            ``(B, S)``.
        protein_iptm: Optional protein-protein predicted TM score with shape
            ``(B, S)``.
        chain_pair_iptm: Optional ordered chain-pair predicted TM scores with
            shape ``(B, S, C, C)`` in sorted unique modeled canonical chain-ID order.
    """

    single: Tensor
    pair: Tensor
    coordinates: Tensor
    distogram_logits: Tensor
    plddt_logits: OptionalTensor
    pde_logits: OptionalTensor
    resolved_logits: OptionalTensor
    plddt: OptionalTensor
    pde: OptionalTensor
    mean_plddt: OptionalTensor
    complex_iplddt: OptionalTensor
    complex_pde: OptionalTensor
    complex_ipde: OptionalTensor
    confidence_score: OptionalTensor
    pae_logits: OptionalTensor
    pae: OptionalTensor
    ptm: OptionalTensor
    iptm: OptionalTensor
    ligand_iptm: OptionalTensor
    protein_iptm: OptionalTensor
    chain_pair_iptm: OptionalTensor


class Boltz1Output(TensorCollection):
    r"""
    Predictions from one training denoising pass.

    Attributes:
        single: Trunk single representation with shape ``(B, N, single_size)``.
        pair: Trunk pair representation with shape ``(B, N, N, pair_size)``.
        coordinates: Denoised atom coordinates with shape ``(B, S, A, 3)`` in
            angstroms.
        distogram_logits: Token-pair distance logits with shape ``(B, N, N, D)``.
        augmented_target_coordinates: Training targets after rigid augmentation,
            with shape ``(B, S, A, 3)`` in angstroms.
        noise_level: Training noise standard deviations with shape ``(B, S)`` in
            angstroms.
        sample_coordinates: Optional detached sampled coordinates scored by the
            confidence head when ``compute_confidence`` is enabled with
            diffusion token features.
        plddt_logits: Optional per-token confidence logits with shape ``(B, S, N, D_plddt)``.
        pde_logits: Optional token-pair distance-error logits with shape ``(B, S, N, N, D_pde)``.
        resolved_logits: Optional per-token logits in ``[unresolved, resolved]`` order
            with shape ``(B, S, N, 2)``.
        pae_logits: Optional token-pair aligned-error logits with shape ``(B, S, N, N, D_pae)``.
    """

    single: Tensor
    pair: Tensor
    coordinates: Tensor
    distogram_logits: Tensor
    augmented_target_coordinates: Tensor
    noise_level: Tensor
    sample_coordinates: OptionalTensor
    plddt_logits: OptionalTensor
    pde_logits: OptionalTensor
    resolved_logits: OptionalTensor
    pae_logits: OptionalTensor
