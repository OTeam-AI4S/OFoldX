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
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import partial
from typing import NamedTuple, cast

import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from tensordict import tensorclass
from torch import Tensor, nn

from ...data.atom import LocalAtomWindowInfo
from ...data.guidance import ContactGuidanceContext
from ...data.molecular import AtomSite, ComponentRef
from ...data.tokenization import TOKENS
from ...errors import RequestRef, StructureRef, fail
from ...functions import pair_mask_from_token_mask, pairwise_distance, weighted_mean
from ...functions.atom.coordinates import gather_atoms_by_index
from ...functions.batch import flatten_batch, insert_sample_axis
from ...functions.diffusion.edm import edm_loss_weight, lognormal_training_noise
from ...functions.diffusion.sampling import draw_normal, draw_normal_like
from ...functions.diffusion.schedule import karras_noise_schedule
from ...functions.embedding.position import generate_relative_position_features
from ...functions.geometry import (
    rotate_vectors,
    uniform_random_rotation,
    weighted_rigid_align,
)
from ...functions.guidance import (
    contact_guidance_energy,
    contact_guidance_gradient,
    template_guidance_energy,
    template_guidance_gradient,
)
from ...functions.msa import categorical_msa_projection
from ...metrics import (
    categorical_expectation,
    categorical_mean,
    chain_pair_tm_scores,
    directional_ipsae,
    interface_confidence_weights,
    minimum_confidence_error,
    plddt_from_logits,
    predicted_tm_score,
    resolved_probability_from_logits,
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
from ...modules.attention import PerBlockPairBiasProjection
from ...modules.diffusion.conditioning import PairwiseConditioning, SingleConditioning
from ...modules.diffusion.edm import EdmPreconditioner
from ...modules.embedding.contact import ContactConditioning
from ...modules.embedding.factorized import FactorizedPairLinear
from ...modules.embedding.position import RelativePositionEmbedder
from ...modules.feedforward import FeedForward
from ...modules.guidance import steering_features
from ...modules.head.distogram import DistogramHead
from ...modules.msa import MsaPairBlock
from ...modules.normalization import LayerNorm
from ...modules.pair import LineDropoutTrianglePairUpdateBlock, TrianglePairUpdateStack
from ...modules.pairformer import (
    FullPrecisionSinglePairformerBlock,
    PairformerStack,
    PostNormLineDropoutPairformerBlock,
)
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
    PostNormConditionedTransformerEncoderBlock,
)
from ...templates import Template
from ..base import Model
from ..processing import (
    gather_model_coordinates,
    project_model_categories,
    project_model_coordinates,
    project_model_features,
)
from ..tensors import OptionalTensor, TensorCollection
from .config import (
    Boltz2AffinityConfig,
    Boltz2AffinityHeadConfig,
    Boltz2Config,
    Boltz2DenoiserConfig,
)


class Boltz2Model(Model):
    r"""
    Predict biomolecular complex structures with Boltz.

    Training ``forward`` accepts [`Boltz2Input`][] and [`Boltz2StructureTarget`][].
    It returns [`Boltz2Output`][].
    Sampling returns [`Boltz2SamplingOutput`][].
    [`Boltz2Pipeline`][ofoldx.models.boltz2.Boltz2Pipeline] prepares inputs and
    decodes sampling tensors into public results.

    Args:
        config: Model architecture and inference configuration.

    Examples:
        >>> import torch
        >>> from ofoldx.models.boltz2 import Boltz2Config, Boltz2Model
        >>> with torch.device("meta"):
        ...     model = Boltz2Model(Boltz2Config())
        >>> model.training
        True
    """

    config_class = Boltz2Config
    config: Boltz2Config

    def __init__(self, config: Boltz2Config | None = None) -> None:
        config = self.config_class() if config is None else config
        super().__init__(config)
        single_size, pair_size = config.single_size, config.pair_size
        input_embeddings_config = config.input_embeddings
        trunk = config.trunk

        self.input_embeddings = Boltz2InputEmbeddings(
            single_size=single_size,
            atom_hidden_size=config.atom_hidden_size,
            atom_pair_hidden_size=config.atom_pair_hidden_size,
            atom_feature_size=config.atom_feature_size,
            num_query_atoms=config.denoiser.num_query_atoms,
            num_key_atoms=config.denoiser.num_key_atoms,
            num_atom_encoder_blocks=input_embeddings_config.num_atom_encoder_blocks,
            num_atom_encoder_attention_heads=input_embeddings_config.num_atom_encoder_attention_heads,
            num_method_types=input_embeddings_config.num_method_types,
            num_molecule_types=input_embeddings_config.num_molecule_types,
            add_method_conditioning=input_embeddings_config.add_method_conditioning,
            add_modified_flag=input_embeddings_config.add_modified_flag,
            add_cyclic_flag=input_embeddings_config.add_cyclic_flag,
            add_molecule_type_feature=input_embeddings_config.add_molecule_type_feature,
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

        self.template_embedder: Boltz2TemplateEmbedder | None = None
        template = config.template
        if template is not None:
            self.template_embedder = Boltz2TemplateEmbedder(
                pair_size=pair_size,
                hidden_size=template.hidden_size,
                num_blocks=template.num_blocks,
                num_distogram_bins=template.num_distogram_bins,
                min_distance=template.min_distance,
                max_distance=template.max_distance,
                expansion=template.expansion,
                triangle_attention_head_size=template.triangle_attention_head_size,
                num_triangle_attention_heads=template.num_triangle_attention_heads,
                dropout=template.dropout,
                backend="auto",
            )
        self.msa_trunk = Boltz2MsaTrunk(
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
        self.pairformer_stack = PairformerStack(
            num_blocks=trunk.num_pairformer_blocks,
            single_size=single_size,
            pair_size=pair_size,
            triangle_attention_head_size=trunk.trunk_triangle_attention_head_size,
            num_triangle_attention_heads=trunk.num_trunk_triangle_attention_heads,
            num_pair_attention_heads=trunk.num_pair_attention_heads,
            dropout=trunk.trunk_pair_dropout,
            checkpoint_group_size=trunk.checkpoint_group_size,
            block=PostNormLineDropoutPairformerBlock if trunk.post_layer_norm else FullPrecisionSinglePairformerBlock,
            backend="auto",
        )
        self.distogram_head = DistogramHead(pair_size=pair_size, num_bins=config.num_distogram_bins)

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
            atom_feature_bias=True,
            backend="auto",
        )
        denoiser = Boltz2CoordinateDenoiser(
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
            post_layer_norm=denoiser_config.post_layer_norm,
            backend="auto",
        )
        self.coordinate_diffusion = Boltz2CoordinateDiffusion(
            denoiser,
            config,
            element_slice=config.atom_features.element_slice,
            sigma_data=denoiser_config.sigma_data,
            align_reverse_diffusion=denoiser_config.align_reverse_diffusion,
        )

        confidence = config.confidence
        self.confidence_head = Boltz2ConfidenceHead(
            single_size=single_size,
            pair_size=pair_size,
            num_blocks=confidence.num_pairformer_blocks,
            num_pair_attention_heads=confidence.num_pair_attention_heads,
            triangle_attention_head_size=confidence.triangle_attention_head_size,
            num_triangle_attention_heads=confidence.num_triangle_attention_heads,
            num_distogram_bins=confidence.num_distogram_bins,
            max_distance=confidence.max_distance,
            max_relative_residue=config.max_relative_residue,
            max_relative_chain=config.max_relative_chain,
            num_bond_types=config.num_bond_types,
            num_contact_classes=config.num_contact_classes,
            min_conditioning_cutoff=config.min_conditioning_cutoff,
            max_conditioning_cutoff=config.max_conditioning_cutoff,
            num_plddt_bins=confidence.num_plddt_bins,
            num_pae_bins=confidence.num_pae_bins,
            num_pde_bins=confidence.num_pde_bins,
            pair_dropout=confidence.pair_dropout,
            post_layer_norm=confidence.post_layer_norm,
            normalize_single_input=confidence.normalize_single_input,
            checkpoint_group_size=confidence.checkpoint_group_size,
            backend="auto",
        )
        self.b_factor_head: nn.Linear | None = None
        if config.predict_b_factor:
            self.b_factor_head = nn.Linear(single_size, config.num_distogram_bins)
        self.post_init()

    def initialize_parameters(self) -> None:
        r"""Zero-initialize recycling projections."""
        nn.init.zeros_(self.single_recycle_projection.weight)
        nn.init.zeros_(self.pair_recycle_projection.weight)

    def forward(
        self,
        input: Boltz2Input,
        target: Boltz2StructureTarget,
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
        generator: torch.Generator | None = None,
    ) -> Boltz2Output:
        r"""
        Denoise randomly corrupted target coordinates for diffusion training.

        Args:
            input: Model-visible structure and evidence features.
            target: Canonical target structure before cropping. Its conformer axis must have length one
                or ``num_samples``.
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
                trunk representations and denoised coordinates.
            generator: Optional generator for MSA row sampling, rigid augmentation, log-normal noise levels,
                and Gaussian coordinate noise.

        Returns:
            Trunk single and pair representations, denoised and augmented target coordinates with shape
                ``(B, S, A, 3)``, noise levels with shape ``(B, S)`` in angstroms, and distogram logits with shape
                ``(B, N, N, D)``. Includes per-token B-factor logits when the B-factor head is enabled and
                optional confidence logits when ``compute_confidence`` is enabled.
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
        target_coordinates, target_mask = _gather_boltz2_structure_target(
            target,
            input,
            num_samples=num_samples,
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
        batch_size = representations.single.shape[0]
        b_factor_logits = self.b_factor_head(representations.single) if self.b_factor_head is not None else None
        confidence_fields: dict[str, Tensor] = {}
        if compute_confidence:
            detached_representations = Boltz2TrunkOutput(
                single_inputs=representations.single_inputs.detach(),
                single=representations.single.detach(),
                pair=representations.pair.detach(),
                distogram_logits=representations.distogram_logits.detach(),
                relative_position_encoding=representations.relative_position_encoding.detach(),
            )
            confidence = self._confidence_from_representations(
                detached_representations,
                input,
                denoised_coordinates.detach(),
            )
            for name in ("plddt_logits", "pde_logits", "resolved_logits", "pae_logits"):
                value = getattr(confidence, name, None)
                if value is not None:
                    confidence_fields[name] = value
        return Boltz2Output(
            single=representations.single,
            pair=representations.pair,
            coordinates=denoised_coordinates,
            distogram_logits=representations.distogram_logits,
            augmented_target_coordinates=augmented_target_coordinates,
            noise_level=noise_level,
            **({"b_factor_logits": b_factor_logits} if b_factor_logits is not None else {}),
            **confidence_fields,  # type: ignore[arg-type]
            batch_size=[batch_size],
        )

    @torch.no_grad()
    def sample(
        self,
        input: Boltz2Input,
        *,
        num_samples: int = 1,
        num_recycles: int | None = None,
        num_sampling_steps: int | None = None,
        sample_chunk_size: int | None = None,
        msa_max_depth: int | None = None,
        step_scale: float | None = None,
        max_parallel_samples: int | None = None,
        compute_confidence: bool = True,
        use_potentials: bool = False,
        feynman_kac: bool = False,
        physical_guidance: bool = False,
        contact_guidance: bool = True,
        num_particles: int = 3,
        feynman_kac_lambda: float = 4.0,
        feynman_kac_resampling_interval: int = 3,
        num_guidance_steps: int = 20,
        generator: torch.Generator | None = None,
    ) -> Boltz2SamplingOutput:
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
            max_parallel_samples: Maximum batch-by-sample candidates evaluated by one denoiser call.
            compute_confidence: Whether to run the confidence head on the sampled coordinates.
            use_potentials: Enable the released Feynman--Kac and
                physical-guidance preset.
            feynman_kac: Whether to use particle resampling.
            physical_guidance: Whether to apply physical-potential gradients.
            contact_guidance: Whether to apply contact guidance.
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
        coordinates = self._sample_coordinates(
            representations,
            input,
            num_sampling_steps=num_sampling_steps,
            step_scale=step_scale,
            num_samples=num_samples,
            sample_chunk_size=sample_chunk_size,
            max_parallel_samples=max_parallel_samples,
            feynman_kac=feynman_kac or use_potentials,
            physical_guidance=physical_guidance or use_potentials,
            contact_guidance=contact_guidance,
            num_particles=num_particles,
            feynman_kac_lambda=feynman_kac_lambda,
            feynman_kac_resampling_interval=feynman_kac_resampling_interval,
            num_guidance_steps=num_guidance_steps,
            generator=generator,
        )
        if not compute_confidence:
            b_factor_logits = self.b_factor_head(representations.single) if self.b_factor_head is not None else None
            return Boltz2SamplingOutput(
                single=representations.single,
                pair=representations.pair,
                coordinates=coordinates,
                distogram_logits=representations.distogram_logits,
                **({"b_factor_logits": b_factor_logits} if b_factor_logits is not None else {}),
                batch_size=[coordinates.shape[0]],
            )
        confidence = self._confidence_from_representations(
            representations,
            input,
            coordinates,
        )
        return Boltz2SamplingOutput(
            **{name: value for name in confidence.keys() if (value := getattr(confidence, name)) is not None},
            batch_size=[coordinates.shape[0]],
        )

    def confidence(
        self,
        input: Boltz2Input,
        coordinates: Tensor,
        *,
        num_recycles: int | None = None,
        msa_max_depth: int | None = None,
        generator: torch.Generator | None = None,
    ) -> Boltz2ConfidenceOutput:
        r"""
        Return raw confidence predictions with explicit sample axes.

        Args:
            input: Model-visible structure and evidence features.
            coordinates: Atom coordinates with shape ``(B, S, A, 3)``.
            num_recycles: Number of trunk passes, including the initial pass. ``None`` uses the configured value.
            msa_max_depth: Optional MSA rows sampled independently for every
                MSA-module invocation. ``None`` retains every processed row.
            generator: Optional generator for MSA row sampling.

        Returns:
            [`Boltz2ConfidenceOutput`][] with trunk representations, coordinates, confidence logits,
                and derived confidence values.

        Notes:
            Gradients are retained when autograd is enabled.
        """
        coordinates = project_model_coordinates(
            coordinates,
            input.atom_mask.to(torch.bool).unsqueeze(-2) & torch.ones_like(coordinates[..., 0], dtype=torch.bool),
            dtype=self.single_init_projection.weight.dtype,
            feature="Boltz2 candidate coordinates",
        )

        representations = self._run_trunk(
            input,
            num_recycles=num_recycles,
            msa_max_depth=msa_max_depth,
            generator=generator,
        )
        return self._confidence_from_representations(
            representations,
            input,
            coordinates,
        )

    def representations(
        self,
        input: Boltz2Input,
        *,
        num_recycles: int | None = None,
        msa_max_depth: int | None = None,
        generator: torch.Generator | None = None,
    ) -> Boltz2Representations:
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
        return Boltz2Representations(
            single=representations.single,
            pair=representations.pair,
            batch_size=[representations.single.shape[0]],
        )

    def _confidence_from_representations(
        self,
        representations: Boltz2TrunkOutput,
        input: Boltz2Input,
        coordinates: Tensor,
    ) -> Boltz2ConfidenceOutput:
        r"""Evaluate the confidence head from precomputed trunk representations."""
        batch_size = coordinates.shape[0]
        single_inputs = representations.single_inputs
        single = representations.single
        pair = representations.pair
        distogram_logits = representations.distogram_logits
        confidence = self.confidence_head(
            single_inputs,
            single,
            pair,
            coordinates,
            residue_index=input.residue_index,
            chain_index=input.chain_index,
            entity_index=input.entity_index,
            symmetry_index=input.symmetry_index,
            token_index=input.token_index,
            token_bonds=input.token_bonds,
            type_bonds=input.type_bonds,
            contact_conditioning=input.contact_conditioning,
            contact_threshold=input.contact_threshold,
            token_representative_atom_index=input.token_representative_atom_index,
            token_mask=input.token_mask,
            cyclic_period=input.cyclic_period,
        )
        plddt_logits = confidence["plddt_logits"]
        pae_logits = confidence["pae_logits"]
        pde_logits = confidence["pde_logits"]
        resolved_logits = confidence["resolved_logits"]
        values = {
            "plddt_logits": plddt_logits,
            "pae_logits": pae_logits,
            "pde_logits": pde_logits,
            "resolved_logits": resolved_logits,
        }
        values.update(
            _boltz2_confidence_scores(
                plddt_logits=plddt_logits,
                pae_logits=pae_logits,
                pde_logits=pde_logits,
                resolved_logits=resolved_logits,
                coordinates=coordinates,
                distogram_logits=distogram_logits,
                input=input,
                ranking_plddt_weight=self.config.confidence.ranking_plddt_weight,
                ranking_ptm_weight=self.config.confidence.ranking_ptm_weight,
                backend=self.backend,
            )
        )
        b_factor_logits = self.b_factor_head(single) if self.b_factor_head is not None else None
        return Boltz2ConfidenceOutput(
            single=single,
            pair=pair,
            coordinates=coordinates,
            distogram_logits=distogram_logits,
            **({"b_factor_logits": b_factor_logits} if b_factor_logits is not None else {}),
            **values,  # type: ignore[arg-type]
            batch_size=[batch_size],
        )

    def _run_trunk(
        self,
        input: Boltz2Input,
        *,
        num_recycles: int | None = None,
        msa_max_depth: int | None = None,
        generator: torch.Generator | None = None,
    ) -> Boltz2TrunkOutput:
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
                if input.template_residue_type_features is not None:
                    if self.template_embedder is None:
                        fail(
                            "value_invalid",
                            RequestRef("templates", "provided"),
                            invariant="template_embedder_configured",
                        )
                    pair = pair + self.template_embedder(
                        pair,
                        residue_type_features=input.template_residue_type_features,
                        frame_rotations=cast(Tensor, input.template_frame_rotations),
                        frame_translations=cast(Tensor, input.template_frame_translations),
                        frame_mask=cast(Tensor, input.template_frame_mask),
                        pseudo_beta_positions=cast(
                            Tensor,
                            input.template_pseudo_beta_positions,
                        ),
                        alpha_carbon_positions=cast(
                            Tensor,
                            input.template_alpha_carbon_positions,
                        ),
                        pseudo_beta_mask=cast(Tensor, input.template_pseudo_beta_mask),
                        visibility_index=cast(Tensor, input.template_visibility_index),
                        template_mask=cast(Tensor, input.template_mask),
                        pair_mask=pair_mask,
                    )
                if self.msa_trunk is not None and input.msa_tokens is not None:
                    # Boltz adds the MSA module's (input-inclusive) refined pair as a residual.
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
                single, pair = self.pairformer_stack(single, pair, pair_mask=pair_mask)
        return Boltz2TrunkOutput(
            single_inputs=single_inputs,
            single=single,
            pair=pair,
            distogram_logits=self.distogram_head(pair),
            relative_position_encoding=relative_position_encoding,
        )

    def _initial_representations(self, input: Boltz2Input) -> tuple[Tensor, Tensor, Tensor, Tensor]:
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
        pair_init = pair_init + self.token_bond_projection(input.token_bonds.unsqueeze(-1).to(pair_init.dtype))
        pair_init = pair_init + self.token_bond_type_embedding(input.type_bonds.long())
        pair_init = pair_init + self.contact_conditioning(
            input.contact_conditioning.to(pair_init.dtype), input.contact_threshold.to(pair_init.dtype)
        )
        return single_inputs, single_init, pair_init, relative_position_encoding

    def _sample_coordinates(
        self,
        representations: Boltz2TrunkOutput,
        input: Boltz2Input,
        *,
        num_sampling_steps: int | None,
        step_scale: float | None,
        num_samples: int,
        sample_chunk_size: int | None = None,
        max_parallel_samples: int | None = None,
        feynman_kac: bool = False,
        physical_guidance: bool = False,
        contact_guidance: bool = True,
        num_particles: int = 3,
        feynman_kac_lambda: float = 4.0,
        feynman_kac_resampling_interval: int = 3,
        num_guidance_steps: int = 20,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        r"""Sample atom coordinates with the reverse-diffusion sampler."""
        with torch.autocast(device_type=input.reference_positions.device.type, enabled=False):
            conditioning = self._build_denoiser_conditioning(representations, input)
            return self.coordinate_diffusion._sample(
                input.atom_mask,
                num_sampling_steps=num_sampling_steps,
                step_scale=step_scale,
                num_samples=num_samples,
                sample_chunk_size=sample_chunk_size,
                max_parallel_samples=max_parallel_samples,
                feynman_kac=feynman_kac,
                physical_guidance=physical_guidance,
                contact_guidance=contact_guidance,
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

    def _build_denoiser_conditioning(
        self,
        representations: Boltz2TrunkOutput,
        input: Boltz2Input,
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


class Boltz2AffinityModel(Boltz2Model):
    r"""
    Predict protein-ligand binding affinity with Boltz-2.

    Args:
        config: Model architecture and inference configuration.
    """

    config_class = Boltz2AffinityConfig
    config: Boltz2AffinityConfig

    def __init__(self, config: Boltz2AffinityConfig | None = None) -> None:
        config = self.config_class() if config is None else config
        super().__init__(config)
        self.affinity_heads = nn.ModuleList(self._build_affinity_head(head) for head in config.affinity_heads)
        self.post_init()

    def affinity(
        self,
        input: Boltz2Input,
        coordinates: Tensor,
        *,
        num_recycles: int | None = None,
        msa_max_depth: int | None = None,
        molecular_weight_correction: bool = False,
        generator: torch.Generator | None = None,
    ) -> Boltz2AffinityOutput:
        r"""
        Return raw differentiable affinity predictions for coordinate samples.

        Args:
            input: Affinity Processor output.
            coordinates: Candidate coordinates with shape ``(B, S, A, 3)``.
            num_recycles: Number of affinity trunk passes, including the initial pass. ``None`` uses the configured
                value.
            msa_max_depth: Optional MSA rows retained per MSA-module invocation.
            molecular_weight_correction: Whether to calibrate the ensemble value.
            generator: Optional generator for MSA row sampling.

        Returns:
            [`Boltz2AffinityOutput`][] with ensemble and per-head affinity predictions.
        """
        coordinates = project_model_coordinates(
            coordinates,
            input.atom_mask.to(torch.bool).unsqueeze(-2) & torch.ones_like(coordinates[..., 0], dtype=torch.bool),
            dtype=self.single_init_projection.weight.dtype,
            feature="Boltz2 candidate coordinates",
        )

        representations = self._run_trunk(
            input,
            num_recycles=num_recycles,
            msa_max_depth=msa_max_depth,
            generator=generator,
        )
        values = self._score_affinity(
            representations,
            input,
            coordinates,
            molecular_weight_correction=molecular_weight_correction,
        )
        return _affinity_output(values)

    @torch.no_grad()
    def score(
        self,
        input: Boltz2Input,
        *,
        num_samples: int = 5,
        num_recycles: int | None = None,
        num_sampling_steps: int | None = None,
        sample_chunk_size: int | None = None,
        msa_max_depth: int | None = None,
        step_scale: float | None = None,
        molecular_weight_correction: bool = False,
        generator: torch.Generator | None = None,
    ) -> Boltz2AffinityScoreOutput:
        r"""
        Score protein-ligand affinity for one prepared complex.

        Candidate structures are sampled and ranked by iPTM before the affinity
        heads score the highest-ranked sample.

        Args:
            input: Affinity Processor output for one complex and one selected
                ligand, with batch size ``B = 1``.
            num_samples: Number of candidate coordinate samples.
            num_recycles: Number of affinity trunk passes, including the initial pass. ``None`` uses the configured
                value.
            num_sampling_steps: Number of diffusion transitions. ``None`` uses the
                configured value.
            sample_chunk_size: Maximum samples per input evaluated by one denoiser call.
            msa_max_depth: Optional MSA rows sampled independently for every
                MSA-module invocation. ``None`` retains every processed row.
            step_scale: Optional scale on each reverse-diffusion Euler update.
            molecular_weight_correction: Whether to apply molecular-weight
                calibration to the ensemble affinity value.
            generator: Optional generator for MSA row sampling and coordinate
                diffusion.

        Returns:
            Raw structure-confidence samples, selected sample index, and affinity
                tensors. Pipeline decoding assigns public units and symbolic scope.

        Raises:
            InvalidRequestError: ``value_invalid`` if a count is not positive, the input is a batch, or no affinity
                ligand is identified.
        """

        num_samples = operator.index(num_samples)
        if num_samples <= 0:
            fail("value_invalid", RequestRef("num_samples", str(num_samples)))
        if num_recycles is not None:
            num_recycles = operator.index(num_recycles)
            if num_recycles < 1:
                fail("value_invalid", RequestRef("num_recycles", str(num_recycles)))
        if num_sampling_steps is not None:
            num_sampling_steps = operator.index(num_sampling_steps)
            if num_sampling_steps < 2:
                fail("value_invalid", RequestRef("num_sampling_steps", str(num_sampling_steps)))
        if sample_chunk_size is not None:
            sample_chunk_size = operator.index(sample_chunk_size)
            if sample_chunk_size < 1:
                fail("value_invalid", RequestRef("sample_chunk_size", str(sample_chunk_size)))
        if input.token_mask.shape[0] != 1:
            fail("value_invalid", RequestRef("input", f"batch of {input.token_mask.shape[0]}"))
        if input.affinity_token_mask is None:
            fail("value_invalid", RequestRef("affinity_token_mask", "None"))
        return self._score(
            input,
            num_recycles=num_recycles,
            msa_max_depth=msa_max_depth,
            num_samples=num_samples,
            num_sampling_steps=num_sampling_steps,
            sample_chunk_size=sample_chunk_size,
            step_scale=step_scale,
            molecular_weight_correction=molecular_weight_correction,
            generator=generator,
        )

    def _build_affinity_head(self, affinity: Boltz2AffinityHeadConfig) -> Boltz2AffinityHead:
        r"""Instantiate one affinity head from its configuration."""
        return Boltz2AffinityHead(
            single_size=self.config.single_size,
            pair_size=self.config.pair_size,
            num_blocks=affinity.num_pair_update_blocks,
            num_distogram_bins=affinity.num_distogram_bins,
            max_distance=affinity.max_distance,
            num_conditioning_transitions=affinity.num_conditioning_transitions,
            expansion=affinity.expansion,
            triangle_attention_head_size=affinity.triangle_attention_head_size,
            num_triangle_attention_heads=affinity.num_triangle_attention_heads,
            dropout=affinity.dropout,
            backend="auto",
        )

    def _score(
        self,
        input: Boltz2Input,
        *,
        coordinates: Tensor | None = None,
        num_recycles: int | None = None,
        msa_max_depth: int | None = None,
        num_samples: int = 1,
        num_sampling_steps: int | None = None,
        sample_chunk_size: int | None = None,
        step_scale: float | None = None,
        molecular_weight_correction: bool = False,
        generator: torch.Generator | None = None,
    ) -> Boltz2AffinityScoreOutput:
        r"""Sample or score candidate coordinates and evaluate the top-iPTM sample."""
        representations = self._run_trunk(
            input,
            num_recycles=num_recycles,
            msa_max_depth=msa_max_depth,
            generator=generator,
        )
        batch_size = representations.single.shape[0]
        if coordinates is None:
            coordinates = self._sample_coordinates(
                representations,
                input,
                num_sampling_steps=num_sampling_steps,
                step_scale=step_scale,
                num_samples=num_samples,
                sample_chunk_size=sample_chunk_size,
                max_parallel_samples=1 if sample_chunk_size is None else sample_chunk_size,
                feynman_kac=False,
                physical_guidance=False,
                contact_guidance=False,
                num_particles=3,
                feynman_kac_lambda=4.0,
                feynman_kac_resampling_interval=3,
                num_guidance_steps=20,
                generator=generator,
            )
        structure_prediction = self._confidence_from_representations(
            representations,
            input,
            coordinates,
        )
        iptm = structure_prediction.iptm
        selected_sample_index = iptm.argmax(dim=1)
        selected_coordinates = coordinates[torch.arange(batch_size, device=coordinates.device), selected_sample_index]
        affinity = _affinity_output(
            self._score_affinity(
                representations,
                input,
                selected_coordinates.unsqueeze(1),
                molecular_weight_correction=molecular_weight_correction,
            )
        )
        return Boltz2AffinityScoreOutput(
            structure=structure_prediction,
            affinity=affinity,
            selected_sample_index=selected_sample_index,
            batch_size=[batch_size],
        )

    def _score_affinity(
        self,
        representations: Boltz2TrunkOutput,
        input: Boltz2Input,
        coordinates: Tensor,
        *,
        affinity_token_mask: Tensor | None = None,
        affinity_mw: Tensor | None = None,
        molecular_weight_correction: bool = False,
    ) -> dict[str, Tensor]:
        r"""Evaluate the affinity heads from precomputed trunk representations."""
        batch_size, num_samples = coordinates.shape[:2]
        flat_coordinates = flatten_batch(coordinates)
        if affinity_token_mask is None:
            affinity_token_mask = input.affinity_token_mask
        if affinity_token_mask is None:
            fail("value_invalid", RequestRef("affinity_token_mask", "None"))
        if input.affinity_msa_profile is None or input.affinity_deletion_mean is None:
            fail("value_invalid", RequestRef("affinity_msa_profile", "None"))
        ligand_mask = affinity_token_mask.bool() & input.token_mask.bool()
        receptor_mask = input.molecule_type == 0
        receptor_mask = receptor_mask & input.token_mask.bool()
        affinity_pair_mask = (
            ligand_mask.unsqueeze(-1) & receptor_mask.unsqueeze(-2)
            | receptor_mask.unsqueeze(-1) & ligand_mask.unsqueeze(-2)
            | ligand_mask.unsqueeze(-1) & ligand_mask.unsqueeze(-2)
        )
        pair = representations.pair * affinity_pair_mask.unsqueeze(-1).to(representations.pair)
        affinity_single_inputs = self.input_embeddings(
            atom_features=input.atom_features,
            reference_positions=input.reference_positions,
            atom_mask=input.atom_mask,
            reference_space_id=input.reference_space_id,
            atom_to_token=input.atom_to_token,
            residue_type_features=input.residue_type_features,
            msa_profile=input.affinity_msa_profile,
            deletion_mean=input.affinity_deletion_mean,
            method_feature=input.method_feature,
            modified=input.modified,
            cyclic_period=input.cyclic_period,
            molecule_type=input.molecule_type,
        )
        head_kwargs = {
            "single_inputs": affinity_single_inputs,
            "pair": pair,
            "coordinates": flat_coordinates,
            "token_representative_atom_index": input.token_representative_atom_index,
            "token_mask": input.token_mask,
            "ligand_mask": ligand_mask,
            "receptor_mask": receptor_mask,
            "num_samples": num_samples,
        }
        flat_scores1, flat_scores2 = (head(**head_kwargs) for head in self.affinity_heads)
        scores1 = {
            name: _unflatten_sample_axis(tensor, batch_size, num_samples) for name, tensor in flat_scores1.items()
        }
        scores2 = {
            name: _unflatten_sample_axis(tensor, batch_size, num_samples) for name, tensor in flat_scores2.items()
        }
        probability1 = torch.sigmoid(scores1["affinity_logits_binary"])
        probability2 = torch.sigmoid(scores2["affinity_logits_binary"])
        scores = {
            "affinity_value": (scores1["affinity_value"] + scores2["affinity_value"]) / 2,
            "affinity_probability_binary": (probability1 + probability2) / 2,
            "affinity_value1": scores1["affinity_value"],
            "affinity_logits_binary1": scores1["affinity_logits_binary"],
            "affinity_probability_binary1": probability1,
            "affinity_value2": scores2["affinity_value"],
            "affinity_logits_binary2": scores2["affinity_logits_binary"],
            "affinity_probability_binary2": probability2,
        }
        if molecular_weight_correction:
            affinity_mw = input.affinity_mw if affinity_mw is None else affinity_mw
            if affinity_mw is None:  # the ligand's graph is undetermined, so its weight is not a fact
                fail("rdkit_incomplete", StructureRef(item="affinity ligand molecular weight"))
            affinity_value = scores["affinity_value"]
            mw = affinity_mw.reshape(-1)
            scores["affinity_value"] = (
                1.03525938 * affinity_value - 0.59992683 * mw.pow(0.3)[:, None, None] + 2.83288489
            )
        return scores


class Boltz2InputEmbeddings(nn.Module):
    r"""Build token input embeddings."""

    def __init__(
        self,
        single_size: int = 384,
        atom_hidden_size: int = 128,
        atom_pair_hidden_size: int = 16,
        atom_feature_size: int = Boltz2Config.atom_features.size,
        num_query_atoms: int = 32,
        num_key_atoms: int = 128,
        num_atom_encoder_blocks: int = 3,
        num_atom_encoder_attention_heads: int = 4,
        num_method_types: int = 12,
        num_molecule_types: int = 4,
        add_method_conditioning: bool = True,
        add_modified_flag: bool = True,
        add_cyclic_flag: bool = True,
        add_molecule_type_feature: bool = True,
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

        self.residue_type_projection = nn.Linear(len(TOKENS), single_size, bias=False)
        self.msa_profile_projection = nn.Linear(len(TOKENS) + 1, single_size, bias=False)
        self.method_embedding: nn.Embedding | None = None
        self.modified_embedding: nn.Embedding | None = None
        self.cyclic_projection: nn.Linear | None = None
        self.molecule_type_embedding: nn.Embedding | None = None
        if add_method_conditioning:
            self.method_embedding = nn.Embedding(num_method_types, single_size)
        if add_modified_flag:
            self.modified_embedding = nn.Embedding(2, single_size)
        if add_cyclic_flag:
            self.cyclic_projection = nn.Linear(1, single_size, bias=False)
        if add_molecule_type_feature:
            self.molecule_type_embedding = nn.Embedding(num_molecule_types, single_size)
        for module in (self.method_embedding, self.modified_embedding, self.molecule_type_embedding):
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
    ) -> Tensor:
        r"""Embed atom and token input features."""
        feature_dtype = self.atom_feature_projection.weight.dtype
        atom_available = atom_mask.bool()
        reference_positions = project_model_coordinates(
            reference_positions,
            atom_available,
            dtype=feature_dtype,
            feature="Boltz2 embedding references",
        )
        atom_features = project_model_features(
            atom_features,
            atom_available[..., None],
            dtype=feature_dtype,
            feature="Boltz2 embedding atom features",
        )
        residue_type_features = project_model_features(
            residue_type_features,
            torch.ones_like(residue_type_features, dtype=torch.bool),
            dtype=feature_dtype,
            feature="Boltz2 complete embedding residue features",
        )
        msa_profile = project_model_features(
            msa_profile,
            torch.ones_like(msa_profile, dtype=torch.bool),
            dtype=feature_dtype,
            feature="Boltz2 complete embedding MSA profile",
        )
        deletion_mean = project_model_features(
            deletion_mean,
            torch.ones_like(deletion_mean, dtype=torch.bool),
            dtype=feature_dtype,
            feature="Boltz2 complete embedding deletion features",
        )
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
        return single


class Boltz2TemplateEmbedder(nn.Module):
    r"""
    Embed template geometry as an additive pair update.

    Each Cartesian component of the frame-local CA vector is replaced by its
    sign. That is what ``TemplateV2Module`` emits: it takes ``torch.norm`` over
    the matmul's trailing length-1 axis, which is the absolute value of each
    component. A zero component stays zero.
    """

    def __init__(
        self,
        pair_size: int = 128,
        hidden_size: int = 64,
        num_blocks: int = 2,
        num_distogram_bins: int = 38,
        min_distance: float = 3.25,
        max_distance: float = 50.75,
        expansion: int = 4,
        triangle_attention_head_size: int = 32,
        num_triangle_attention_heads: int = 4,
        dropout: float = 0.25,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.num_distogram_bins = num_distogram_bins
        self.min_distance = min_distance
        self.max_distance = max_distance
        self.template_projection = FactorizedPairLinear(
            pair_size=num_distogram_bins + 5,
            token_size=len(TOKENS),
            output_size=hidden_size,
            bias=False,
            backend=backend,
        )
        self.pair_norm = LayerNorm(pair_size, backend=backend)
        self.pair_projection = nn.Linear(pair_size, hidden_size, bias=False)
        self.pair_update_stack = TrianglePairUpdateStack(
            num_blocks=num_blocks,
            pair_size=hidden_size,
            triangle_multiplication_hidden_size=hidden_size,
            triangle_attention_head_size=triangle_attention_head_size,
            num_triangle_attention_heads=num_triangle_attention_heads,
            expansion=expansion,
            dropout=dropout,
            block=LineDropoutTrianglePairUpdateBlock,
            backend=backend,
        )
        self.hidden_norm = LayerNorm(hidden_size, backend=backend)
        self.activation = nn.ReLU()
        self.output_projection = nn.Linear(hidden_size, pair_size, bias=False)

    def forward(
        self,
        pair: Tensor,
        *,
        residue_type_features: Tensor,
        frame_rotations: Tensor,
        frame_translations: Tensor,
        frame_mask: Tensor,
        pseudo_beta_positions: Tensor,
        alpha_carbon_positions: Tensor,
        pseudo_beta_mask: Tensor,
        visibility_index: Tensor,
        template_mask: Tensor,
        pair_mask: Tensor | None = None,
    ) -> Tensor:
        present = template_mask.any(dim=-1).to(pair.dtype)
        # as upstream, every templated token keeps its rotation (identity without a frame), origin and CA
        templated = template_mask.to(torch.bool)
        pseudo_valid = pseudo_beta_mask.to(torch.bool) & templated
        frame_rotations = project_model_features(
            frame_rotations, templated[..., None, None], dtype=pair.dtype, feature="Boltz2 template rotations"
        )
        frame_translations = project_model_coordinates(
            frame_translations, templated, dtype=pair.dtype, feature="Boltz2 template frame origins"
        )
        alpha_carbon_positions = project_model_coordinates(
            alpha_carbon_positions, templated, dtype=pair.dtype, feature="Boltz2 template alpha carbons"
        )
        pseudo_beta_positions = project_model_coordinates(
            pseudo_beta_positions, pseudo_valid, dtype=pair.dtype, feature="Boltz2 template pseudo-beta positions"
        )
        template_count = present.sum(dim=-1).clamp(min=1)

        geometry = self._featurize(
            residue_type_features,
            frame_rotations,
            frame_translations,
            frame_mask,
            pseudo_beta_positions,
            alpha_carbon_positions,
            pseudo_beta_mask,
            visibility_index,
        )
        projected = self.template_projection(geometry, residue_type_features.to(pair.dtype))
        template_pair = self.pair_projection(self.pair_norm(pair)).unsqueeze(-4) + projected
        template_pair_mask = None if pair_mask is None else pair_mask.unsqueeze(-3)
        stacked = self.pair_update_stack(template_pair, pair_mask=template_pair_mask)
        template_pair = self.hidden_norm(template_pair + stacked)

        weight = present[..., None, None, None]
        update = (template_pair * weight).sum(dim=1) / template_count[:, None, None, None].to(pair.dtype)
        return self.output_projection(self.activation(update))

    def _featurize(
        self,
        residue_type_features: Tensor,
        frame_rotations: Tensor,
        frame_translations: Tensor,
        frame_mask: Tensor,
        pseudo_beta_positions: Tensor,
        alpha_carbon_positions: Tensor,
        pseudo_beta_mask: Tensor,
        visibility_index: Tensor,
    ) -> Tensor:
        pair_pseudo_beta_mask = (pseudo_beta_mask[..., :, None] * pseudo_beta_mask[..., None, :]).unsqueeze(-1)
        pair_frame_mask = (frame_mask[..., :, None] * frame_mask[..., None, :]).unsqueeze(-1)
        same_visibility = (visibility_index[..., :, None] == visibility_index[..., None, :]).to(
            residue_type_features.dtype
        )

        pseudo_beta_distances = pairwise_distance(pseudo_beta_positions)
        boundaries = torch.linspace(
            self.min_distance,
            self.max_distance,
            self.num_distogram_bins - 1,
            device=pseudo_beta_distances.device,
            dtype=pseudo_beta_distances.dtype,
        )
        distogram = (pseudo_beta_distances[..., None] > boundaries).sum(dim=-1).long()
        distogram = F.one_hot(distogram, num_classes=self.num_distogram_bins).to(residue_type_features.dtype)

        translation = frame_translations.unsqueeze(-2)
        targets = alpha_carbon_positions.unsqueeze(-3)
        vector = rotate_vectors(targets - translation, frame_rotations).transpose(-3, -2)
        unit_vector = torch.sign(vector)

        geometry = torch.cat(
            [distogram, pair_pseudo_beta_mask, unit_vector, pair_frame_mask],
            dim=-1,
        )
        geometry = geometry * same_visibility.unsqueeze(-1)
        return geometry


class Boltz2MsaTrunk(nn.Module):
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
            msa_tokens, msa_mask, num_classes=len(TOKENS), feature="Boltz2 MSA tokens"
        )
        has_deletion = project_model_features(
            _lower_feature_carrier(has_deletion, msa_mask, dtype=pair.dtype),
            msa_mask,
            dtype=pair.dtype,
            feature="Boltz2 deletion presence",
        )
        deletion_value = project_model_features(
            deletion_value, msa_mask, dtype=pair.dtype, feature="Boltz2 deletion feature"
        )
        if self.use_paired_feature:
            is_paired = project_model_features(
                _lower_feature_carrier(is_paired, msa_mask, dtype=pair.dtype),
                msa_mask,
                dtype=pair.dtype,
                feature="Boltz2 MSA pairing",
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


class Boltz2CoordinateDenoiser(nn.Module):
    r"""Predict coordinate updates with the EDM score network."""

    def __init__(
        self,
        single_size: int = 384,
        atom_hidden_size: int = 128,
        fourier_embedding_size: int = 256,
        num_atom_encoder_blocks: int = 3,
        num_atom_encoder_attention_heads: int = 4,
        num_token_encoder_blocks: int = 24,
        num_token_encoder_attention_heads: int = 16,
        num_atom_decoder_blocks: int = 3,
        num_atom_decoder_attention_heads: int = 4,
        num_conditioning_transitions: int = 2,
        post_layer_norm: bool = False,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        token_hidden_size = 2 * single_size
        self.single_conditioner = SingleConditioning(
            token_hidden_size,
            token_hidden_size,
            fourier_embedding_size=fourier_embedding_size,
            num_transitions=num_conditioning_transitions,
            backend=backend,
        )
        self.atom_encoder = CoordinateAtomToTokenEncoder(
            atom_hidden_size,
            token_hidden_size,
            num_atom_encoder_blocks,
            num_atom_encoder_attention_heads,
            block=(
                PostNormConditionedTransformerEncoderBlock if post_layer_norm else ConditionedTransformerEncoderBlock
            ),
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
    ) -> Tensor:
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
            feature="Boltz2 noisy positions",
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


class Boltz2CoordinateDiffusion(nn.Module):
    r"""Sample coordinates with the EDM denoiser."""

    def __init__(
        self,
        denoiser: Boltz2CoordinateDenoiser,
        config: Boltz2Config,
        sigma_data: float = Boltz2DenoiserConfig.sigma_data,
        align_reverse_diffusion: bool = Boltz2DenoiserConfig.align_reverse_diffusion,
        noise_log_mean: float = -1.2,
        noise_log_std: float = 1.5,
        *,
        element_slice: slice = Boltz2Config.atom_features.element_slice,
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
    ) -> Tensor:
        r"""Apply EDM preconditioning around the coordinate denoiser."""
        atom_mask = cast(Tensor, conditioning["atom_mask"]).to(torch.bool)
        noisy_coordinates = project_model_coordinates(
            noisy_coordinates,
            atom_mask.unsqueeze(-2) & torch.ones_like(noisy_coordinates[..., 0], dtype=torch.bool),
            dtype=self.denoiser.atom_encoder.noisy_position_projection.weight.dtype,
            feature="Boltz2 noisy coordinates",
        )
        sample_shape = tuple(noisy_coordinates.shape[:-2])
        sigma = torch.as_tensor(sigma, device=noisy_coordinates.device).expand(*sample_shape)
        update = self.denoiser(
            noisy_positions=self.preconditioner.scale_noisy_coordinates(noisy_coordinates, sigma),
            noise_level=self.preconditioner.c_noise(sigma),
            **conditioning,
        )
        denoised = self.preconditioner.combine_update(noisy_coordinates, sigma, update)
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
        target = project_model_coordinates(
            target_coordinates,
            insert_sample_axis(observed, num_samples, dim=-2),
            dtype=dtype,
            feature="Boltz2 training target",
        ).to(device=device)
        if target.shape[-3] != num_samples:
            fail("value_invalid", RequestRef("target", str(tuple(target.shape))))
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
        coordinates = project_model_coordinates(coordinates, observed, feature="Boltz2 augmentation target")
        centroid = weighted_mean(coordinates.transpose(-1, -2), observed.unsqueeze(-2)).unsqueeze(-2)
        centroid = torch.where(observed.any(-1, keepdim=True).unsqueeze(-1), centroid, 0)
        coordinates = project_model_coordinates(coordinates - centroid, observed, feature="Boltz2 centered target")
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
            feature="Boltz2 augmented target",
        )

    def _sample(
        self,
        atom_mask: Tensor,
        *,
        num_sampling_steps: int | None = None,
        step_scale: float | None = None,
        num_samples: int = 1,
        sample_chunk_size: int | None = None,
        max_parallel_samples: int | None = None,
        feynman_kac: bool = False,
        physical_guidance: bool = False,
        contact_guidance: bool = True,
        num_particles: int = 3,
        feynman_kac_lambda: float = 4.0,
        feynman_kac_resampling_interval: int = 3,
        num_guidance_steps: int = 20,
        generator: torch.Generator | None = None,
        **conditioning: object,
    ) -> Tensor:
        r"""Sample atom coordinates with the reverse-diffusion sampler."""
        input = cast(Boltz2Input, conditioning["input"])
        contact_guidance = contact_guidance and (
            input.contact_thresholds.numel() > 0
            or (input.template_force_index is not None and input.template_force_index.numel() > 0)
        )
        if not (feynman_kac or physical_guidance or contact_guidance):
            conditioning.pop("input")
            return self._sample_ordinary(
                atom_mask,
                num_sampling_steps=num_sampling_steps,
                step_scale=step_scale,
                num_samples=num_samples,
                sample_chunk_size=sample_chunk_size,
                max_parallel_samples=max_parallel_samples,
                generator=generator,
                **conditioning,
            )
        if isinstance(atom_mask, NestedTensor):
            fail("model_capacity", RequestRef("atom_mask", "packed sampling with potentials"))
        coordinates = self._sample_with_potentials(
            atom_mask,
            num_sampling_steps=num_sampling_steps,
            step_scale=step_scale,
            num_samples=num_samples,
            sample_chunk_size=sample_chunk_size,
            max_parallel_samples=max_parallel_samples,
            feynman_kac=feynman_kac,
            physical_guidance=physical_guidance,
            contact_guidance=contact_guidance,
            num_particles=num_particles,
            feynman_kac_lambda=feynman_kac_lambda,
            feynman_kac_resampling_interval=feynman_kac_resampling_interval,
            num_guidance_steps=num_guidance_steps,
            generator=generator,
            **conditioning,
        )
        return coordinates.reshape(atom_mask.shape[0], num_samples, *coordinates.shape[1:])

    def _sample_ordinary(
        self,
        atom_mask: Tensor,
        *,
        num_sampling_steps: int | None,
        step_scale: float | None,
        num_samples: int,
        sample_chunk_size: int | None = None,
        max_parallel_samples: int | None = None,
        generator: torch.Generator | None = None,
        **conditioning: object,
    ) -> Tensor:
        r"""Run ordinary reverse diffusion with an explicit sample axis."""
        num_samples = operator.index(num_samples)
        if num_samples < 1:
            fail("value_invalid", RequestRef("num_samples", str(num_samples)))
        batch_size = atom_mask.shape[0]
        if sample_chunk_size is None:
            effective_chunk_size = num_samples
        else:
            sample_chunk_size = operator.index(sample_chunk_size)
            if sample_chunk_size < 1:
                fail("value_invalid", RequestRef("sample_chunk_size", str(sample_chunk_size)))
            effective_chunk_size = min(num_samples, sample_chunk_size)
        if max_parallel_samples is not None:
            max_parallel_samples = operator.index(max_parallel_samples)
            if max_parallel_samples < batch_size:
                fail("value_invalid", RequestRef("max_parallel_samples", str(max_parallel_samples)))
            effective_chunk_size = min(effective_chunk_size, max_parallel_samples // batch_size)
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
            for sample_start in range(0, num_samples, sample_chunk_size):
                num_chunk_samples = min(sample_chunk_size, num_samples - sample_start)
                chunk_out = self.preconditioned_network_forward(
                    torch.narrow(noisy, -3, sample_start, num_chunk_samples),
                    torch.narrow(noise_level, -1, sample_start, num_chunk_samples),
                    atom_mask=atom_mask,
                    **conditioning,
                )
                denoised_chunks.append(cast(Tensor, chunk_out))
            denoised = denoised_chunks[0] if len(denoised_chunks) == 1 else torch.cat(denoised_chunks, dim=-3)

            if self.align_reverse_diffusion:
                noisy = _weighted_rigid_align(
                    source=noisy, target=denoised, weight=sample_atom_mask.to(noisy), backend=self.backend
                )
            derivative = (noisy - denoised) / sigma_hat
            coordinates = noisy + step_scale * (sigmas[index + 1] - sigma_hat) * derivative
        return coordinates

    def _sample_with_potentials(
        self,
        atom_mask: Tensor,
        *,
        num_sampling_steps: int | None = None,
        step_scale: float | None = None,
        num_samples: int = 1,
        sample_chunk_size: int | None = None,
        max_parallel_samples: int | None = None,
        feynman_kac: bool = False,
        physical_guidance: bool = False,
        contact_guidance: bool = True,
        num_particles: int = 3,
        feynman_kac_lambda: float = 4.0,
        feynman_kac_resampling_interval: int = 3,
        num_guidance_steps: int = 20,
        generator: torch.Generator | None = None,
        **conditioning: object,
    ) -> Tensor:
        r"""Run reverse diffusion with potential guidance."""
        single_trunk = cast(Tensor, conditioning["single_trunk"])
        device, dtype = single_trunk.device, single_trunk.dtype
        input = cast(Boltz2Input, conditioning.pop("input"))
        sampler = self.config.sampler
        step_scale = sampler.step_scale if step_scale is None else step_scale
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
        if max_parallel_samples is None:
            max_parallel_samples = num_effective_samples
        else:
            max_parallel_samples = operator.index(max_parallel_samples)
            if max_parallel_samples < 1:
                fail("value_invalid", RequestRef("max_parallel_samples", str(max_parallel_samples)))
        if physical_guidance or contact_guidance:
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
        physical_active = feynman_kac or physical_guidance
        physical_potentials = (
            physical_guidance_potentials(
                physical_guidance, backend=self.backend, coordinate_feature="Boltz2 model-state coordinates"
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
        contact_contexts = (
            _contact_guidance_contexts(input, device=device, dtype=dtype) if feynman_kac or contact_guidance else ()
        )
        guidance_active = physical_guidance or contact_guidance
        scaled_guidance_update = torch.zeros(shape, device=device, dtype=dtype) if guidance_active else None
        denoised = None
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
            denoised_by_sample = torch.zeros_like(noisy_by_sample)
            denoiser_conditioning = cast(AtomDenoiserContext, conditioning["conditioning"])
            for batch_start in range(
                0,
                batch_size,
                max_parallel_samples,
            ):
                batch_stop = min(
                    batch_start + max_parallel_samples,
                    batch_size,
                )
                batch_count = batch_stop - batch_start
                chunk_samples = max(
                    1,
                    max_parallel_samples // batch_count,
                )
                if sample_chunk_size is not None:
                    chunk_samples = min(chunk_samples, sample_chunk_size)
                batch_conditioning = {
                    "single_inputs": cast(
                        Tensor,
                        conditioning["single_inputs"],
                    )[batch_start:batch_stop],
                    "single_trunk": cast(
                        Tensor,
                        conditioning["single_trunk"],
                    )[batch_start:batch_stop],
                    # The dense window layout is batch-independent, so only the batched tensors are sliced.
                    "conditioning": denoiser_conditioning._replace(
                        atom_query=denoiser_conditioning.atom_query[batch_start:batch_stop],
                        atom_conditioning=denoiser_conditioning.atom_conditioning[batch_start:batch_stop],
                        atom_encoder_bias=denoiser_conditioning.atom_encoder_bias[batch_start:batch_stop],
                        atom_decoder_bias=denoiser_conditioning.atom_decoder_bias[batch_start:batch_stop],
                        token_encoder_bias=denoiser_conditioning.token_encoder_bias[batch_start:batch_stop],
                    ),
                    "atom_to_token": cast(
                        Tensor,
                        conditioning["atom_to_token"],
                    )[batch_start:batch_stop],
                    "token_mask": cast(
                        Tensor,
                        conditioning["token_mask"],
                    )[batch_start:batch_stop],
                }
                for sample_start in range(
                    0,
                    num_effective_samples,
                    chunk_samples,
                ):
                    sample_stop = min(
                        sample_start + chunk_samples,
                        num_effective_samples,
                    )
                    sample_count = sample_stop - sample_start
                    denoised_by_sample[
                        batch_start:batch_stop,
                        sample_start:sample_stop,
                    ] = self.preconditioned_network_forward(
                        noisy_by_sample[
                            batch_start:batch_stop,
                            sample_start:sample_stop,
                        ],
                        sigma_hat,
                        atom_mask=base_atom_mask[batch_start:batch_stop],
                        **batch_conditioning,
                    )
            denoised = denoised_by_sample.flatten(0, 1)

            steering_t = 1.0 - index / (len(sigmas) - 1)
            should_resample = feynman_kac and (
                (index % feynman_kac_resampling_interval == 0 and noise_active[index]) or index == len(sigmas) - 2
            )
            if should_resample:
                energy = torch.zeros(
                    denoised.shape[0],
                    device=device,
                    dtype=dtype,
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
                if contact_contexts:
                    energy = (
                        energy
                        + contact_guidance_energy(
                            denoised,
                            contact_contexts,
                            num_samples=num_effective_samples,
                            t=steering_t,
                            backend=self.backend,
                        )
                        + template_guidance_energy(
                            denoised, contact_contexts, num_samples=num_effective_samples, backend=self.backend
                        )
                    )
                energy_trajectory = torch.cat(
                    (energy_trajectory, energy.unsqueeze(1)),
                    dim=1,
                )
                log_g = (
                    -energy if energy_trajectory.shape[1] == 1 else energy_trajectory[:, -2] - energy_trajectory[:, -1]
                )
                if scaled_guidance_update is not None and noise_active[index]:
                    likelihood_difference = (epsilon.square() - (epsilon + scaled_guidance_update).square()).sum(
                        dim=(-1, -2)
                    ) / (2 * noise_var)
                else:
                    likelihood_difference = torch.zeros_like(energy)
                resample_weights = torch.softmax(
                    (likelihood_difference + feynman_kac_lambda * log_g).reshape(-1, num_particles),
                    dim=1,
                )

            if guidance_active and index < len(sigmas) - 2:
                guidance_update = torch.zeros_like(denoised)
                guidance_potentials: list[tuple[Potential, tuple[ResolvedPotential, ...], float, int]] = []
                if physical_guidance and potential_inputs:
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
                if steering_t <= 0.25:
                    contact_weight = 0.0
                elif steering_t <= 0.75:
                    contact_weight = 0.5
                else:
                    contact_weight = 1.0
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
                    if contact_guidance:
                        if guidance_step % 4 == 0 and contact_weight:
                            energy_gradient = energy_gradient + contact_weight * contact_guidance_gradient(
                                guided_coordinates,
                                contact_contexts,
                                num_samples=num_effective_samples,
                                t=steering_t,
                                backend=self.backend,
                            )
                        if guidance_step % 2 == 0:
                            energy_gradient = energy_gradient + 0.1 * template_guidance_gradient(
                                guided_coordinates,
                                contact_contexts,
                                num_samples=num_effective_samples,
                                backend=self.backend,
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
                if index == len(sigmas) - 2:
                    num_effective_samples = num_requested_samples

            if self.align_reverse_diffusion:
                noisy = _weighted_rigid_align(
                    source=noisy, target=denoised, weight=expanded_atom_mask.to(noisy), backend=self.backend
                )
            derivative = (noisy - denoised) / sigma_hat
            coordinates = noisy + step_scale * (sigma_next - sigma_hat) * derivative
        return coordinates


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


class Boltz2ConfidenceHead(nn.Module):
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
        num_distogram_bins: int = 64,
        max_distance: float = 22.0,
        max_relative_residue: int = Boltz2Config.max_relative_residue,
        max_relative_chain: int = Boltz2Config.max_relative_chain,
        num_bond_types: int = 7,
        num_contact_classes: int = Boltz2Config.num_contact_classes,
        min_conditioning_cutoff: float = 4.0,
        max_conditioning_cutoff: float = 20.0,
        num_plddt_bins: int = 50,
        num_pae_bins: int = 64,
        num_pde_bins: int = 64,
        pair_dropout: float = 0.25,
        post_layer_norm: bool = False,
        normalize_single_input: bool = True,
        checkpoint_group_size: int = 1,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = backend
        self.max_relative_residue = max_relative_residue
        self.max_relative_chain = max_relative_chain
        self.input_single_norm = LayerNorm(single_size, backend=backend)
        self.single_norm: LayerNorm | None = None
        if normalize_single_input:
            self.single_norm = LayerNorm(single_size, backend=backend)
        self.input_single_projection = nn.Linear(single_size, single_size, bias=False)
        self.pair_norm = LayerNorm(pair_size, backend=backend)

        self.relative_position_embedder = RelativePositionEmbedder(
            4 * max_relative_residue + 2 * max_relative_chain + 7, pair_size
        )
        self.token_bond_projection = nn.Linear(1, pair_size, bias=False)
        self.token_bond_type_embedding = nn.Embedding(num_bond_types, pair_size)
        self.contact_conditioning = ContactConditioning(
            pair_size,
            min_cutoff=min_conditioning_cutoff,
            max_cutoff=max_conditioning_cutoff,
            num_classes=num_contact_classes,
        )

        self.pair_left_projection = nn.Linear(single_size, pair_size, bias=False)
        self.pair_right_projection = nn.Linear(single_size, pair_size, bias=False)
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
        self.output_head = Boltz2ConfidenceOutputHead(
            single_size=single_size,
            pair_size=pair_size,
            num_plddt_bins=num_plddt_bins,
            num_pae_bins=num_pae_bins,
            num_pde_bins=num_pde_bins,
        )

    def forward(
        self,
        single_inputs: Tensor,
        single: Tensor,
        pair: Tensor,
        coordinates: Tensor,
        *,
        residue_index: Tensor,
        chain_index: Tensor,
        entity_index: Tensor,
        symmetry_index: Tensor,
        token_index: Tensor,
        token_bonds: Tensor,
        type_bonds: Tensor,
        contact_conditioning: Tensor,
        contact_threshold: Tensor,
        token_representative_atom_index: Tensor,
        token_mask: Tensor,
        cyclic_period: Tensor | None = None,
    ) -> dict[str, Tensor]:
        r"""Predict confidence from trunk representations and coordinates."""
        coordinates = _boltz2_coordinates(coordinates)
        num_samples = coordinates.shape[-3]
        single_inputs = self.input_single_norm(single_inputs)
        if self.single_norm is not None:
            single = self.single_norm(single)
        single = single + self.input_single_projection(single_inputs)
        pair = self.pair_norm(pair)

        relative_features = generate_relative_position_features(
            residue_index=residue_index,
            chain_index=chain_index,
            entity_index=entity_index,
            symmetry_index=symmetry_index,
            token_index=token_index,
            cyclic_period=cyclic_period,
            max_relative_residue=self.max_relative_residue,
            max_relative_chain=self.max_relative_chain,
            dtype=single.dtype,
        )
        pair = pair + self.relative_position_embedder(relative_features)
        pair = pair + self.token_bond_projection(token_bonds.unsqueeze(-1).to(pair.dtype))
        pair = pair + self.token_bond_type_embedding(type_bonds.long())
        pair = pair + self.contact_conditioning(contact_conditioning.to(pair.dtype), contact_threshold.to(pair.dtype))

        pair = (
            pair
            + self.pair_left_projection(single_inputs).unsqueeze(-2)
            + self.pair_right_projection(single_inputs).unsqueeze(-3)
        )
        pair = pair + self.single_to_pair_product_out(
            self.single_to_pair_product_left(single_inputs).unsqueeze(-2)
            * self.single_to_pair_product_right(single_inputs).unsqueeze(-3)
        )
        single = insert_sample_axis(single, num_samples, dim=-3)
        pair = insert_sample_axis(pair, num_samples, dim=-4)
        representative = gather_atoms_by_index(
            coordinates,
            insert_sample_axis(token_representative_atom_index, num_samples, dim=-2),
        )
        distances = pairwise_distance(representative)
        distogram = (distances.unsqueeze(-1) > self.boundaries).sum(dim=-1).long()
        pair = pair + self.distance_embedding(distogram)

        pair_mask = insert_sample_axis(pair_mask_from_token_mask(token_mask, backend=self.backend), num_samples, dim=-3)
        single, pair = self.pairformer_stack(single, pair, pair_mask=pair_mask)

        chain_index = insert_sample_axis(chain_index, num_samples, dim=-2)
        return self.output_head(single, pair, chain_index)


class Boltz2ConfidenceOutputHead(nn.Module):
    r"""Project the confidence single/pair representations to pLDDT / resolved / PAE / PDE logits."""

    def __init__(
        self,
        single_size: int,
        pair_size: int,
        num_plddt_bins: int = 50,
        num_pae_bins: int = 64,
        num_pde_bins: int = 64,
    ) -> None:
        super().__init__()
        self.pae_intra_projection = nn.Linear(pair_size, num_pae_bins, bias=False)
        self.pae_inter_projection = nn.Linear(pair_size, num_pae_bins, bias=False)
        self.pde_intra_projection = nn.Linear(pair_size, num_pde_bins, bias=False)
        self.pde_inter_projection = nn.Linear(pair_size, num_pde_bins, bias=False)
        self.plddt_projection = nn.Linear(single_size, num_plddt_bins, bias=False)
        self.resolved_projection = nn.Linear(single_size, 2, bias=False)

    def forward(self, single: Tensor, pair: Tensor, chain_index: Tensor) -> dict[str, Tensor]:
        r"""Project confidence representations to prediction logits."""
        same_chain = (chain_index.unsqueeze(-1) == chain_index.unsqueeze(-2)).unsqueeze(-1)
        pae_logits = torch.where(same_chain, self.pae_intra_projection(pair), self.pae_inter_projection(pair))
        symmetric = pair + pair.transpose(-3, -2)
        pde_logits = torch.where(same_chain, self.pde_intra_projection(symmetric), self.pde_inter_projection(symmetric))
        return {
            "pae_logits": pae_logits,
            "pde_logits": pde_logits,
            "plddt_logits": self.plddt_projection(single),
            "resolved_logits": self.resolved_projection(single),
        }


class Boltz2AffinityHead(nn.Module):
    r"""Predict scalar binding affinity and a binder-class from trunk features and predicted atom geometry."""

    boundaries: Tensor

    def __init__(
        self,
        single_size: int = 384,
        pair_size: int = 128,
        num_blocks: int = 4,
        num_distogram_bins: int = 64,
        max_distance: float = 22.0,
        num_conditioning_transitions: int = 2,
        expansion: int = 2,
        triangle_attention_head_size: int = 32,
        num_triangle_attention_heads: int = 4,
        dropout: float = 0.0,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.pair_norm = LayerNorm(pair_size, backend=backend)
        self.pair_projection = nn.Linear(pair_size, pair_size, bias=False)
        self.single_to_pair_product_left = nn.Linear(single_size, pair_size, bias=False)
        self.single_to_pair_product_right = nn.Linear(single_size, pair_size, bias=False)
        self.distance_embedding = nn.Embedding(num_distogram_bins, pair_size)
        nn.init.zeros_(self.distance_embedding.weight)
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
        self.pairwise_conditioner = PairwiseConditioning(
            pair_size=pair_size,
            relative_position_size=pair_size,
            num_transitions=num_conditioning_transitions,
            expansion=expansion,
            backend=backend,
        )
        self.pair_update_stack = TrianglePairUpdateStack(
            num_blocks=num_blocks,
            pair_size=pair_size,
            triangle_attention_head_size=triangle_attention_head_size,
            num_triangle_attention_heads=num_triangle_attention_heads,
            dropout=dropout,
            block=LineDropoutTrianglePairUpdateBlock,
            backend=backend,
        )
        self.output_head = Boltz2AffinityOutputHead(single_size=single_size, pair_size=pair_size)

    def forward(
        self,
        *,
        single_inputs: Tensor,
        pair: Tensor,
        coordinates: Tensor,
        token_representative_atom_index: Tensor,
        token_mask: Tensor,
        ligand_mask: Tensor,
        receptor_mask: Tensor,
        num_samples: int = 1,
    ) -> dict[str, Tensor]:
        coordinates = _boltz2_coordinates(coordinates)
        pair = self.pair_projection(self.pair_norm(pair))
        pair = pair + self.single_to_pair_product_left(single_inputs).unsqueeze(-2)
        pair = pair + self.single_to_pair_product_right(single_inputs).unsqueeze(-3)
        pair = pair.repeat_interleave(num_samples, 0)

        representative_atom_index = token_representative_atom_index.repeat_interleave(num_samples, 0).long()
        representative = coordinates.gather(
            1,
            representative_atom_index.unsqueeze(-1).expand(-1, -1, coordinates.shape[-1]),
        )
        distances = pairwise_distance(representative)
        distogram = (distances.unsqueeze(-1) > self.boundaries).sum(dim=-1).long()
        pair = pair + self.pairwise_conditioner(pair, self.distance_embedding(distogram))

        token_mask = token_mask.repeat_interleave(num_samples, 0).bool()
        ligand_mask = ligand_mask.repeat_interleave(num_samples, 0).bool() & token_mask
        receptor_mask = receptor_mask.repeat_interleave(num_samples, 0).bool() & token_mask
        affinity_pair_mask = (
            ligand_mask.unsqueeze(-1) & receptor_mask.unsqueeze(-2)
            | receptor_mask.unsqueeze(-1) & ligand_mask.unsqueeze(-2)
            | ligand_mask.unsqueeze(-1) & ligand_mask.unsqueeze(-2)
        )
        pair = self.pair_update_stack(pair, pair_mask=affinity_pair_mask)
        return self.output_head(pair, affinity_pair_mask)


class Boltz2AffinityOutputHead(nn.Module):
    r"""Project pooled affinity pair features to value and binder-class logits."""

    def __init__(self, single_size: int = 384, pair_size: int = 128) -> None:
        super().__init__()
        self.pair_feature_feed_forward = FeedForward(pair_size, pair_size, single_size, activation="relu")
        self.affinity_value_feed_forward = FeedForward(
            single_size, single_size, 1, num_hidden_layers=2, activation="relu"
        )
        self.affinity_score_feed_forward = FeedForward(
            single_size, single_size, 1, num_hidden_layers=2, activation="relu"
        )
        self.binder_logit_projection = nn.Linear(1, 1)

    def forward(self, pair: Tensor, affinity_pair_mask: Tensor) -> dict[str, Tensor]:
        position = torch.ones_like(affinity_pair_mask[..., 0], dtype=torch.long).cumsum(-1)
        nondiagonal = position.unsqueeze(-1) != position.unsqueeze(-2)
        pool_mask = (affinity_pair_mask.bool() & nondiagonal).to(dtype=pair.dtype).unsqueeze(-1)
        pooled = torch.sum(pair * pool_mask, dim=(-3, -2)) / (torch.sum(pool_mask, dim=(-3, -2)) + 1e-7)
        pooled = F.relu(self.pair_feature_feed_forward(pooled))
        affinity_value = self.affinity_value_feed_forward(pooled).reshape(-1, 1)
        affinity_score = self.affinity_score_feed_forward(pooled).reshape(-1, 1)
        affinity_logits_binary = self.binder_logit_projection(affinity_score).reshape(-1, 1)
        return {
            "affinity_value": affinity_value,
            "affinity_logits_binary": affinity_logits_binary,
        }


def _contact_guidance_contexts(
    input: Boltz2Input,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[ContactGuidanceContext, ...]:
    r"""Lower coordinate-invariant contact and template guidance inputs once per sampler call."""
    contexts = []
    for batch_index in range(input.atom_mask.shape[0]):
        contact_pair_index = input.contact_pair_index[batch_index].to(device=device, dtype=torch.long)
        contact_threshold = input.contact_thresholds[batch_index].to(device=device, dtype=dtype)
        contact_union_index = input.contact_union_index[batch_index].to(device=device, dtype=torch.long)
        contact_union_masks = tuple(contact_union_index == union for union in contact_union_index.unique())
        if input.template_force_index is None:
            template_reference = None
            template_reference_mask = None
            template_frame_index = None
            template_threshold = None
        else:
            indices = input.template_force_index[batch_index].to(device=device, dtype=torch.long)
            template_reference = cast(Tensor, input.template_pseudo_beta_positions)[batch_index, indices].to(
                device=device, dtype=dtype
            )
            template_reference_mask = cast(Tensor, input.template_pseudo_beta_mask)[batch_index, indices].to(
                device=device, dtype=dtype
            )
            template_reference_mask = template_reference_mask * input.token_mask[batch_index].to(
                device=device, dtype=dtype
            )
            template_frame_index = cast(Tensor, input.template_visibility_index)[batch_index, indices].to(
                device=device, dtype=torch.long
            )
            template_threshold = cast(Tensor, input.template_force_threshold)[batch_index].to(
                device=device, dtype=dtype
            )
        token_representative_atom_index = input.token_representative_atom_index[batch_index].to(
            device=device, dtype=torch.long
        )
        atom_to_token = input.atom_to_token[batch_index].to(device=device, dtype=torch.long)
        contexts.append(
            ContactGuidanceContext(
                contact_pair_index=contact_pair_index,
                contact_threshold=contact_threshold,
                contact_union_masks=contact_union_masks,
                template_reference=template_reference,
                template_reference_mask=template_reference_mask,
                template_frame_index=template_frame_index,
                template_threshold=template_threshold,
                token_representative_atom_index=token_representative_atom_index,
                atom_to_token=atom_to_token,
            )
        )
    return tuple(contexts)


def _boltz2_confidence_scores(
    *,
    plddt_logits: Tensor,
    pae_logits: Tensor,
    pde_logits: Tensor,
    resolved_logits: Tensor,
    coordinates: Tensor,
    distogram_logits: Tensor,
    input: Boltz2Input,
    ranking_plddt_weight: float,
    ranking_ptm_weight: float,
    backend: str = "auto",
) -> dict[str, Tensor]:
    r"""Derive confidence scores and ranking metrics from confidence logits."""
    batch_size, num_samples = coordinates.shape[:2]
    # Autocast can lower the head projections. Decode scores at the coordinate precision.
    plddt = plddt_from_logits(plddt_logits.to(coordinates.dtype))
    pae_logits = pae_logits.to(coordinates.dtype)
    pae = categorical_mean(pae_logits, end=32.0)
    pde = categorical_mean(pde_logits.to(coordinates.dtype), end=32.0)

    token_mask = input.token_mask[:, None].to(device=coordinates.device, dtype=coordinates.dtype)
    chain_index = input.chain_index[:, None].to(device=coordinates.device)
    molecule_type = input.molecule_type[:, None].to(device=coordinates.device)
    representative_index = input.token_representative_atom_index[:, None, :, None].expand(
        -1,
        num_samples,
        -1,
        3,
    )
    representative = coordinates.gather(2, representative_index)
    distances = pairwise_distance(representative)
    different_chain = (chain_index.unsqueeze(-1) != chain_index.unsqueeze(-2)).to(coordinates.dtype)
    is_ligand = (molecule_type == 3).to(coordinates.dtype)
    interface_weight = interface_confidence_weights(
        distances,
        chain_index,
        is_ligand,
        token_mask,
        ligand_weight=20.0,
        interface_weight=10.0,
        background_weight=1.0,
    )
    mean_plddt = weighted_mean(plddt, token_mask, backend=backend)
    complex_iplddt = weighted_mean(plddt, interface_weight, backend=backend)

    distogram_probability = distogram_logits.softmax(dim=-1, dtype=coordinates.dtype)
    contact_bin_count = min(20, distogram_probability.shape[-1])
    predicted_contact = distogram_probability[..., :contact_bin_count].sum(dim=-1)[:, None]
    token_pair_mask = token_mask.bool().unsqueeze(-1) & token_mask.bool().unsqueeze(-2)
    position = torch.ones_like(token_mask, dtype=torch.long).cumsum(-1)
    token_pair_mask = token_pair_mask & (position.unsqueeze(-1) != position.unsqueeze(-2))
    contact_pair_weight = predicted_contact.masked_fill(~token_pair_mask, 0.0)
    complex_pde = weighted_mean(pde.flatten(-2), contact_pair_weight.flatten(-2), backend=backend)
    interface_pair_weight = contact_pair_weight.masked_fill(~different_chain.bool(), 0.0)
    complex_ipde = weighted_mean(pde.flatten(-2), interface_pair_weight.flatten(-2), backend=backend)

    design_mask = input.design_mask[:, None].to(device=coordinates.device, dtype=torch.bool)
    chain_design_mask = input.chain_design_mask[:, None].to(device=coordinates.device, dtype=torch.bool)
    target_mask = ~chain_design_mask
    chain_design_target_mask = token_pair_mask.bool() & (
        (chain_design_mask.unsqueeze(-1) & target_mask.unsqueeze(-2))
        | (target_mask.unsqueeze(-1) & chain_design_mask.unsqueeze(-2))
    )
    min_interaction_pae = minimum_confidence_error(pae, chain_design_target_mask)
    design_target_mask = token_pair_mask.bool() & (
        (design_mask.unsqueeze(-1) & target_mask.unsqueeze(-2))
        | (target_mask.unsqueeze(-1) & design_mask.unsqueeze(-2))
    )
    interaction_pae = weighted_mean(pae.flatten(-2), design_target_mask.flatten(-2), backend=backend)
    min_design_to_target_pae = minimum_confidence_error(pae, design_target_mask)
    has_design = design_mask.any(dim=-1)
    min_design_to_target_pae = torch.where(
        has_design,
        min_design_to_target_pae,
        min_design_to_target_pae.new_full(min_design_to_target_pae.shape, torch.nan),
    )

    ptm_scores = _boltz2_confidence_scope_scores(
        pae_logits.flatten(0, 1),
        coordinates=flatten_batch(coordinates),
        input=input,
        num_samples=num_samples,
        backend=backend,
    )
    ptm, iptm = (ptm_scores[name].reshape(batch_size, num_samples) for name in ("ptm", "iptm"))
    ptm_for_ranking = torch.where(torch.isclose(iptm, torch.zeros_like(iptm)), ptm, iptm)
    # Tensor divisors preserve the rounding of the ranking score on CUDA.
    plddt_scale = mean_plddt.new_tensor(100.0)
    weighted_score = ranking_plddt_weight * mean_plddt / plddt_scale + ranking_ptm_weight * ptm_for_ranking
    confidence_score = weighted_score / weighted_score.new_tensor(ranking_plddt_weight + ranking_ptm_weight)
    return {
        "plddt": plddt,
        "pae": pae,
        "pde": pde,
        "resolved_probability": resolved_probability_from_logits(resolved_logits.to(coordinates.dtype)),
        "mean_plddt": mean_plddt,
        "complex_iplddt": complex_iplddt,
        "complex_pde": complex_pde,
        "complex_ipde": complex_ipde,
        "confidence_score": confidence_score,
        "ptm": ptm,
        "iptm": iptm,
        "ligand_iptm": ptm_scores["ligand_iptm"].reshape(batch_size, num_samples),
        "protein_iptm": ptm_scores["protein_iptm"].reshape(batch_size, num_samples),
        "design_to_target_iptm": ptm_scores["design_to_target_iptm"].reshape(batch_size, num_samples),
        "design_residue_iptm": ptm_scores["design_residue_iptm"].reshape(batch_size, num_samples),
        "design_iptm": ptm_scores["design_iptm"].reshape(batch_size, num_samples),
        "design_iiptm": ptm_scores["design_iiptm"].reshape(batch_size, num_samples),
        "target_ptm": ptm_scores["target_ptm"].reshape(batch_size, num_samples),
        "design_ptm": ptm_scores["design_ptm"].reshape(batch_size, num_samples),
        "interaction_pae": interaction_pae,
        "min_interaction_pae": min_interaction_pae,
        "min_design_to_target_pae": min_design_to_target_pae,
        "design_ipsae_min": ptm_scores["design_ipsae_min"].reshape(batch_size, num_samples),
        "design_to_target_ipsae": ptm_scores["design_to_target_ipsae"].reshape(batch_size, num_samples),
        "target_to_design_ipsae": ptm_scores["target_to_design_ipsae"].reshape(batch_size, num_samples),
        "chain_pair_iptm": ptm_scores["chain_pair_iptm"].reshape(
            batch_size,
            num_samples,
            *ptm_scores["chain_pair_iptm"].shape[-2:],
        ),
    }


def _boltz2_confidence_scope_scores(
    pae_logits: Tensor,
    *,
    coordinates: Tensor,
    input: Boltz2Input,
    num_samples: int,
    backend: str = "auto",
) -> dict[str, Tensor]:
    r"""Prepare frame and design scopes and assemble their shared TM/iPSAE scores."""
    token_mask = input.token_mask.repeat_interleave(num_samples, dim=0).to(pae_logits)
    frame_mask = _boltz2_predicted_frame_mask(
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
    chain_design_mask = torch.where(has_design, input.chain_design_mask.bool(), design_mask)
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
    chain_pair_iptm = chain_pair_tm_scores(
        tm_expected,
        chain_index,
        torch.arange(num_chains, device=chain_values.device),
        pair_weights=pair_mask_ptm,
        backend=backend,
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
    }


def _boltz2_predicted_frame_mask(
    coordinates: Tensor,
    *,
    input: Boltz2Input,
    num_samples: int,
) -> Tensor:
    r"""Evaluate predicted coordinate frame geometry."""
    if input.frame_atom_index is None:
        fail("value_invalid", RequestRef("frame_atom_index", "None"))
    token_mask = input.token_mask.repeat_interleave(num_samples, 0).bool()
    atom_mask = input.atom_mask.repeat_interleave(num_samples, 0).bool()
    chain_index = input.chain_index.repeat_interleave(num_samples, 0)
    frame_index = _nearest_atom_frames(
        coordinates,
        input.frame_atom_index.repeat_interleave(num_samples, 0).long(),
        token_mask=token_mask & (input.molecule_type.repeat_interleave(num_samples, 0) == 3),
        center_index=input.token_representative_atom_index.repeat_interleave(num_samples, 0).long(),
        token_group=chain_index,
        atom_group=chain_index.gather(1, input.atom_to_token.repeat_interleave(num_samples, 0).long()),
        atom_mask=atom_mask,
        resolved=atom_mask,
    )

    frames = torch.take_along_dim(coordinates.unsqueeze(-2), frame_index.unsqueeze(-1), dim=-3)
    first = frames[..., 1, :] - frames[..., 0, :]
    second = frames[..., 1, :] - frames[..., 2, :]
    first_norm = torch.linalg.norm(first, dim=-1)
    second_norm = torch.linalg.norm(second, dim=-1)
    first_direction = first / (first_norm.unsqueeze(-1) + 1e-6)
    second_direction = second / (second_norm.unsqueeze(-1) + 1e-6)
    cosine = (first_direction * second_direction).sum(dim=-1)
    valid_geometry = (cosine.abs() < 0.9063) & (first_norm > 1e-2) & (second_norm > 1e-2)
    return valid_geometry & token_mask


def _gather_boltz2_structure_target(
    target: Boltz2StructureTarget,
    input: Boltz2Input,
    *,
    num_samples: int,
) -> tuple[Tensor, Tensor]:
    r"""Gather canonical truth onto the model atom axis."""
    positions = target.coordinates
    if positions.ndim != 4:
        fail("value_invalid", RequestRef("target.coordinates", str(tuple(positions.shape))))
    conformers = positions.shape[1]
    if conformers not in (1, num_samples):
        fail("value_invalid", RequestRef("target.coordinates", str(tuple(positions.shape))))
    if conformers == 1:
        positions = positions.expand(-1, num_samples, -1, -1)

    gathered, resolved = gather_model_coordinates(
        positions,
        insert_sample_axis(target.coordinate_mask, num_samples, dim=-2),
        insert_sample_axis(input.atom_index, num_samples, dim=-2),
        insert_sample_axis(input.atom_mask.to(torch.bool), num_samples, dim=-2),
    )
    return gathered, resolved[:, 0]


def _unflatten_sample_axis(tensor: Tensor, batch_size: int, num_samples: int) -> Tensor:
    r"""
    Split a flattened leading axis ``B*S`` back into an explicit ``(B, S, ...)`` sample axis.

    Args:
        tensor: Tensor whose leading dimension is ``batch_size * num_samples``.
        batch_size: Batch size ``B``.
        num_samples: Sample count ``S``.
    Returns:
        The tensor reshaped to ``(B, S, ...)``.
    """
    return tensor.reshape(batch_size, num_samples, *tensor.shape[1:])


def _boltz2_binary_features(values: Tensor, observed: Tensor, *, dtype: torch.dtype, feature: str) -> Tensor:
    r"""Lower exact integer one-hot/binary carriers before continuous arithmetic."""
    if values.is_floating_point():
        return values
    if values.dtype not in (torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        fail("value_invalid", RequestRef(feature, str(values.dtype)))
    binary = ((values == 0) | (values == 1) | ~observed).all()
    if torch.compiler.is_compiling():
        torch._assert_async(binary, "Boltz2 integer relation features must be binary")
    elif not bool(binary):
        fail("value_invalid", RequestRef(feature, "not binary"))
    return torch.where(observed, values, 0).to(dtype)


def _affinity_output(values: dict[str, Tensor]) -> Boltz2AffinityOutput:
    r"""Pack named affinity-head tensors into their public raw carrier."""
    return Boltz2AffinityOutput(
        affinity_value=values["affinity_value"],
        affinity_probability_binary=values["affinity_probability_binary"],
        affinity_value1=values["affinity_value1"],
        affinity_logits_binary1=values["affinity_logits_binary1"],
        affinity_probability_binary1=values["affinity_probability_binary1"],
        affinity_value2=values["affinity_value2"],
        affinity_logits_binary2=values["affinity_logits_binary2"],
        affinity_probability_binary2=values["affinity_probability_binary2"],
        batch_size=[values["affinity_value"].shape[0]],
    )


def _lower_feature_carrier(values: Tensor, available: Tensor | None, *, dtype: torch.dtype) -> Tensor:
    r"""Mask unavailable entries and lower integer or Boolean feature carriers without float64 promotion."""
    if values.is_complex():
        return values
    masked = values if available is None else torch.where(available, values, 0)
    if masked.is_floating_point():
        return masked
    return masked.to(dtype=dtype)


def _boltz2_coordinates(coordinates: Tensor, *, dtype: torch.dtype | None = None) -> Tensor:
    r"""Project a complete model-state coordinate field at a public boundary."""
    if coordinates.dim() == 0 or coordinates.shape[-1] != 3:
        fail("value_invalid", RequestRef("coordinates", str(tuple(coordinates.shape))))
    return project_model_coordinates(
        coordinates,
        torch.ones_like(coordinates[..., 0], dtype=torch.bool),
        dtype=dtype,
        feature="Boltz2 model-state coordinates",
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
class Boltz2Contact:
    r"""
    Learned Boltz-2 contact conditioning between two token-level endpoints.

    Polymer endpoints are residue occurrences and non-polymer endpoints are exact
    atom occurrences.

    Attributes:
        endpoint_a: First residue or non-polymer atom occurrence.
        endpoint_b: Second residue or non-polymer atom occurrence.
        max_distance: Contact threshold in angstroms.
        force: Whether the condition also contributes potential guidance.
    """

    endpoint_a: ComponentRef | AtomSite
    endpoint_b: ComponentRef | AtomSite
    max_distance: float = 6.0
    force: bool = False


@dataclass(frozen=True)
class Boltz2Pocket:
    r"""
    Define pocket conditioning.

    Attributes:
        binder: Molecular instance whose complete token set forms the binder side.
        contacts: Polymer residue or non-polymer atom occurrences on the pocket side.
        max_distance: Binder-to-pocket threshold in angstroms.
        force: Whether the pocket also contributes potential guidance.
    """

    binder: str
    contacts: tuple[ComponentRef | AtomSite, ...]
    max_distance: float = 6.0
    force: bool = False


@dataclass(frozen=True)
class Boltz2Template:
    r"""
    Boltz-2 template evidence with optional potential-guidance force.

    Attributes:
        template: Canonical structural template evidence.
        force: Whether each established template placement independently guides coordinate sampling.
        threshold: Flat-bottom template deviation threshold in angstroms.
            ``None`` applies force without a finite cutoff.
    """

    template: Template
    force: bool = False
    threshold: float | None = None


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


class Boltz2TrunkOutput(NamedTuple):
    r"""Named representations returned by the recycling trunk."""

    single_inputs: Tensor
    single: Tensor
    pair: Tensor
    distogram_logits: Tensor
    relative_position_encoding: Tensor


@tensorclass
class Boltz2StructureTarget:
    r"""
    Canonical structure truth for training.

    ``B`` is batch size and ``A_system`` is the number of canonical system atoms.
    ``R`` is the number of coordinate conformers.

    Local symmetry groups refer to the model atom axis.

    Attributes:
        coordinates: Canonical atom coordinates with shape ``(B, R, A_system, 3)`` in angstroms.
        coordinate_mask: Resolved-coordinate mask with shape ``(B, A_system)``.
        chain_span: Half-open canonical chain spans with shape ``(B, C, 2)``.
        chain_equivalence_index: Actual physical-evidence equivalence ids with
            shape ``(B, C)``.
        symmetry_atom_index: Current-axis atoms in each local symmetry
            group with shape ``(B, G, W)`` and ``-1`` padding.
        symmetry_permutation: Complete local permutations with shape
            ``(B, G, P, W)`` and ``-1`` padding.
        b_factor: Optional B factor of each token's representative atom with
            shape ``(B, N)``.
        b_factor_mask: Optional deposited-B-factor mask with shape ``(B, N)``.
    """

    coordinates: Tensor = field(metadata={"ragged_dims": (1,)})
    coordinate_mask: Tensor = field()
    chain_span: Tensor = field()
    chain_equivalence_index: Tensor = field()
    symmetry_atom_index: Tensor = field(metadata={"ragged_dims": (0, 1)})
    symmetry_permutation: Tensor = field(metadata={"ragged_dims": (0, 1, 2)})
    b_factor: Tensor | None = None
    b_factor_mask: Tensor | None = None


@tensorclass
class Boltz2Input:
    r"""
    Input tensors.

    The atom axis follows the prepared slot map. Prepared inputs use an empty tensorclass batch size.

    ``B`` is batch size, ``N`` token count, ``A`` atom count, and ``M`` MSA depth.
    ``T`` is the number of structural templates and ``F`` the number of forced templates.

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
        token_representative_atom_index: Representative atom index for each token with shape ``(B, N)``.
        residue_type_features: Residue one-hot features with shape ``(B, N, len(TOKENS))``.
        msa_profile: Canonical MSA profile with shape ``(B, N, len(TOKENS))``.
        deletion_mean: Mean MSA deletion value for each token with shape ``(B, N)``.
        token_bonds: Token-level bond adjacency with shape ``(B, N, N)``.
        type_bonds: Token-level bond type IDs with shape ``(B, N, N)``.
        contact_conditioning: Pairwise contact-class one-hot features with shape
            ``(B, N, N, num_contact_classes)``.
        contact_threshold: Pairwise contact thresholds with shape ``(B, N, N)``.
        contact_pair_index: Forced-contact atom pairs with shape ``(B, 2, P_contact)``.
        contact_union_index: Union-group id for each forced atom pair.
        contact_thresholds: Forced-contact upper bounds in angstroms.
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
        molecule_type: Molecular category IDs with shape ``(B, N)``.
        design_mask: Boolean mask selecting the exact canonical component
            occurrences designed by the calling protocol, with shape ``(B, N)``.
        chain_design_mask: Boolean mask selecting complete chains in the
            covalently connected design component, with shape ``(B, N)``.
        atom_index: Canonical atom index for each model atom with shape ``(B, A)`` and ``-1`` padding.
        frame_atom_index: Optional reference-frame atom indices with shape ``(B, N, 3)``.
        method_feature: Optional experimental-method ids.
        modified: Optional modified-residue flags.
        cyclic_period: Optional cyclic periods for relative positions with shape ``(B, N)``.
        msa_tokens: Optional canonical MSA classes with shape ``(B, M, N)``.
        has_deletion: Optional MSA deletion-presence flags with shape ``(B, M, N)``.
        deletion_value: Optional MSA deletion values with shape ``(B, M, N)``.
        msa_paired: Optional MSA pairing flags with shape ``(B, M, N)``.
        msa_mask: Optional MSA validity mask with shape ``(B, M, N)``.
        template_residue_type_features: Optional template residue one-hot features for the learned template embedder.
            Shape ``(B, T, N, len(TOKENS))``. Guidance-only templates leave this field absent.
        template_frame_rotations: Optional template frame rotations with shape
            ``(B, T, N, 3, 3)``.
        template_frame_translations: Optional template frame origins with shape
            ``(B, T, N, 3)``.
        template_frame_mask: Optional template frame validity mask with shape
            ``(B, T, N)``.
        template_pseudo_beta_positions: Optional template pseudo-beta (CB, Gly
            CA) positions with shape ``(B, T, N, 3)``.
        template_alpha_carbon_positions: Optional template CA positions with
            shape ``(B, T, N, 3)``.
        template_pseudo_beta_mask: Optional template pseudo-beta validity mask
            with shape ``(B, T, N)``.
        template_mask: Optional alignment-coverage mask with shape ``(B, T, N)``.
        template_visibility_index: Template visibility groups (upstream
            ``visibility_ids``) with shape ``(B, T, N)`` and int64 dtype: the
            tokens of an instance holding templated tokens carry their placement
            frame (``>= 0``; reused source chains have independent target-copy
            frames), every other instance a negative id of its own.
        template_force_index: Indices of the templates used for potential guidance, shape ``(B, F)``.
        template_force_threshold: Guidance thresholds in the same order as ``template_force_index``, shape ``(B, F)``.
        affinity_token_mask: Optional mask selecting the ligand tokens to score for affinity.
        affinity_mw: Optional molecular weight for the selected ligand, used only when affinity MW correction is on.
        affinity_msa_profile: Optional single-sequence profile used by the affinity heads.
        affinity_deletion_mean: Optional deletion mean used by the affinity heads.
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
    token_representative_atom_index: Tensor = field()
    residue_type_features: Tensor = field()
    msa_profile: Tensor = field()
    deletion_mean: Tensor = field()
    token_bonds: Tensor = field(metadata={"ragged_dims": (0, 1)})
    type_bonds: Tensor = field(metadata={"ragged_dims": (0, 1)})
    contact_conditioning: Tensor = field(metadata={"ragged_dims": (0, 1)})
    contact_threshold: Tensor = field(metadata={"ragged_dims": (0, 1)})
    contact_pair_index: Tensor = field(metadata={"ragged_dims": (1,)})
    contact_union_index: Tensor = field()
    contact_thresholds: Tensor = field()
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
    molecule_type: Tensor = field()
    design_mask: Tensor = field()
    chain_design_mask: Tensor = field()
    atom_index: Tensor = field()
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
    template_visibility_index: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    template_force_index: Tensor | None = None
    template_force_threshold: Tensor | None = None
    affinity_token_mask: Tensor | None = None
    affinity_mw: Tensor | None = None
    affinity_msa_profile: Tensor | None = None
    affinity_deletion_mean: Tensor | None = None


class Boltz2Representations(TensorCollection):
    r"""
    Raw trunk representations surfaced by ``Boltz2Model.representations``.

    Attributes:
        single: Trunk single representation with shape ``(B, N, C_single)``.
        pair: Trunk pair representation with shape ``(B, N, N, C_pair)``.
    """

    single: Tensor
    pair: Tensor


class Boltz2ConfidenceOutput(TensorCollection):
    r"""
    Raw confidence predictions and derived values.

    Attributes:
        single: Trunk single representation with shape ``(B, N, single_size)``.
        pair: Trunk pair representation with shape ``(B, N, N, pair_size)``.
        coordinates: Sampled atom coordinates with shape ``(B, S, A, 3)`` in angstroms.
        distogram_logits: Token-pair distance logits with shape ``(B, N, N, D)``.
        plddt_logits: Per-token confidence logits with shape ``(B, S, N, D_plddt)``.
        pae_logits: Token-pair aligned-error logits with shape ``(B, S, N, N, D_pae)``.
        pde_logits: Token-pair distance-error logits with shape ``(B, S, N, N, D_pde)``.
        resolved_logits: Per-token logits in ``[unresolved, resolved]`` order
            with shape ``(B, S, N, 2)``.
        b_factor_logits: Optional per-token B-factor logits with shape
            ``(B, N, D_b_factor)``.
        plddt: Expected pLDDT values on the ``0--100`` scale with shape ``(B, S, N)``.
        pae: Expected PAE in angstroms with shape ``(B, S, N, N)``.
        pde: Expected PDE in angstroms with shape ``(B, S, N, N)``.
        resolved_probability: Probability of resolved class one with shape
            ``(B, S, N)``.
        mean_plddt: Mean complex pLDDT with shape ``(B, S)``.
        complex_iplddt: Interface-weighted pLDDT with shape ``(B, S)``.
        complex_pde: Distogram-contact-weighted PDE with shape ``(B, S)``.
        complex_ipde: Interface distogram-contact-weighted PDE with shape
            ``(B, S)``.
        confidence_score: Ranking confidence with shape ``(B, S)``.
        ptm: Predicted TM score with shape ``(B, S)``.
        iptm: Interface predicted TM score with shape ``(B, S)``.
        ligand_iptm: Protein-ligand predicted TM score with shape ``(B, S)``.
        protein_iptm: Protein-protein predicted TM score with shape ``(B, S)``.
        chain_pair_iptm: Directed chain-pair predicted TM scores with shape
            ``(B, S, C, C)`` and ``[source/frame chain, target chain]`` axes. C is
            max canonical chain ID plus one; unused sparse IDs retain carrier rows.
        design_to_target_iptm: Exact designed-component to target predicted TM
            score with shape ``(B, S)``.
        design_residue_iptm: Predicted TM score between exact designed residues
            and tokens in other chains, with shape ``(B, S)``.
        design_iptm: Predicted TM score between the covalently propagated design
            component and target, with shape ``(B, S)``.
        design_iiptm: Predicted TM score between target and the spatially
            interacting part of the design component, with shape ``(B, S)``.
        target_ptm: Target-only predicted TM score with shape ``(B, S)``.
        design_ptm: Design-component-only predicted TM score with shape
            ``(B, S)``.
        interaction_pae: Mean expected PAE between exact designed components
            and target, with shape ``(B, S)``.
        min_interaction_pae: Minimum expected PAE between the covalently
            propagated design component and target, with shape ``(B, S)``.
        min_design_to_target_pae: Minimum expected PAE between exact designed
            components and target, with shape ``(B, S)``.
        design_ipsae_min: Minimum of the two directional design/target iPSAE
            scores with shape ``(B, S)``.
        design_to_target_ipsae: Design-to-target iPSAE with shape ``(B, S)``.
        target_to_design_ipsae: Target-to-design iPSAE with shape ``(B, S)``.
    """

    single: Tensor
    pair: Tensor
    coordinates: Tensor
    distogram_logits: Tensor
    plddt_logits: Tensor
    pae_logits: Tensor
    pde_logits: Tensor
    resolved_logits: Tensor
    b_factor_logits: OptionalTensor
    plddt: Tensor
    pae: Tensor
    pde: Tensor
    resolved_probability: Tensor
    mean_plddt: Tensor
    complex_iplddt: Tensor
    complex_pde: Tensor
    complex_ipde: Tensor
    confidence_score: Tensor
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
    interaction_pae: Tensor
    min_interaction_pae: Tensor
    min_design_to_target_pae: Tensor
    design_ipsae_min: Tensor
    design_to_target_ipsae: Tensor
    target_to_design_ipsae: Tensor


class Boltz2SamplingOutput(TensorCollection):
    r"""
    Predictions from one reverse-diffusion sampling call.

    Attributes:
        single: Trunk single representation with shape ``(B, N, single_size)``.
        pair: Trunk pair representation with shape ``(B, N, N, pair_size)``.
        coordinates: Sampled atom coordinates with shape ``(B, S, A, 3)`` in
            angstroms.
        distogram_logits: Token-pair distance logits with shape ``(B, N, N, D)``.
        b_factor_logits: Optional per-token B-factor logits with shape
            ``(B, N, D_b_factor)``.
        plddt_logits: Optional per-token confidence logits with shape ``(B, S, N, D_plddt)``.
        pae_logits: Optional token-pair aligned-error logits with shape ``(B, S, N, N, D_pae)``.
        pde_logits: Optional token-pair distance-error logits with shape ``(B, S, N, N, D_pde)``.
        resolved_logits: Optional per-token logits in ``[unresolved, resolved]`` order
            with shape ``(B, S, N, 2)``.
        plddt: Optional expected pLDDT values on the ``0--100`` scale with shape ``(B, S, N)``.
        pae: Optional expected PAE in angstroms with shape ``(B, S, N, N)``.
        pde: Optional expected PDE in angstroms with shape ``(B, S, N, N)``.
        resolved_probability: Optional probability of resolved class one with shape
            ``(B, S, N)``.
        mean_plddt: Optional mean complex pLDDT with shape ``(B, S)``.
        complex_iplddt: Optional interface-weighted pLDDT with shape ``(B, S)``.
        complex_pde: Optional distogram-contact-weighted PDE with shape ``(B, S)``.
        complex_ipde: Optional interface distogram-contact-weighted PDE with shape
            ``(B, S)``.
        confidence_score: Optional ranking confidence with shape ``(B, S)``.
        ptm: Optional predicted TM score with shape ``(B, S)``.
        iptm: Optional interface predicted TM score with shape ``(B, S)``.
        ligand_iptm: Optional protein-ligand predicted TM score with shape ``(B, S)``.
        protein_iptm: Optional protein-protein predicted TM score with shape ``(B, S)``.
        chain_pair_iptm: Optional directed chain-pair predicted TM scores with shape
            ``(B, S, C, C)`` and ``[source/frame chain, target chain]`` axes.
        design_to_target_iptm: Optional exact designed-component to target predicted TM
            score with shape ``(B, S)``.
        design_residue_iptm: Optional predicted TM score between exact designed residues
            and tokens in other chains, with shape ``(B, S)``.
        design_iptm: Optional predicted TM score between the covalently propagated design
            component and target, with shape ``(B, S)``.
        design_iiptm: Optional predicted TM score between target and the spatially
            interacting part of the design component, with shape ``(B, S)``.
        target_ptm: Optional target-only predicted TM score with shape ``(B, S)``.
        design_ptm: Optional design-component-only predicted TM score with shape
            ``(B, S)``.
        interaction_pae: Optional mean expected PAE between exact designed components
            and target, with shape ``(B, S)``.
        min_interaction_pae: Optional minimum expected PAE between the covalently
            propagated design component and target, with shape ``(B, S)``.
        min_design_to_target_pae: Optional minimum expected PAE between exact designed
            components and target, with shape ``(B, S)``.
        design_ipsae_min: Optional minimum of the two directional design/target iPSAE
            scores with shape ``(B, S)``.
        design_to_target_ipsae: Optional design-to-target iPSAE with shape ``(B, S)``.
        target_to_design_ipsae: Optional target-to-design iPSAE with shape ``(B, S)``.
    """

    single: Tensor
    pair: Tensor
    coordinates: Tensor
    distogram_logits: Tensor
    b_factor_logits: OptionalTensor
    plddt_logits: OptionalTensor
    pae_logits: OptionalTensor
    pde_logits: OptionalTensor
    resolved_logits: OptionalTensor
    plddt: OptionalTensor
    pae: OptionalTensor
    pde: OptionalTensor
    resolved_probability: OptionalTensor
    mean_plddt: OptionalTensor
    complex_iplddt: OptionalTensor
    complex_pde: OptionalTensor
    complex_ipde: OptionalTensor
    confidence_score: OptionalTensor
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
    interaction_pae: OptionalTensor
    min_interaction_pae: OptionalTensor
    min_design_to_target_pae: OptionalTensor
    design_ipsae_min: OptionalTensor
    design_to_target_ipsae: OptionalTensor
    target_to_design_ipsae: OptionalTensor


class Boltz2Output(TensorCollection):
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
        b_factor_logits: Optional token-level B-factor logits with shape
            ``(B, N, D_b_factor)``.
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
    b_factor_logits: OptionalTensor
    plddt_logits: OptionalTensor
    pde_logits: OptionalTensor
    resolved_logits: OptionalTensor
    pae_logits: OptionalTensor


class Boltz2AffinityOutput(TensorCollection):
    r"""
    Raw differentiable Boltz-2 affinity predictions with explicit sample axes.

    All fields have shape ``(B, S, 1)``.

    Attributes:
        affinity_value: Ensemble affinity value.
        affinity_probability_binary: Ensemble probability of binding.
        affinity_value1: First-head affinity value.
        affinity_logits_binary1: First-head binding logit.
        affinity_probability_binary1: First-head probability of binding.
        affinity_value2: Second-head affinity value.
        affinity_logits_binary2: Second-head binding logit.
        affinity_probability_binary2: Second-head probability of binding.
    """

    affinity_value: Tensor
    affinity_probability_binary: Tensor
    affinity_value1: Tensor
    affinity_logits_binary1: Tensor
    affinity_probability_binary1: Tensor
    affinity_value2: Tensor
    affinity_logits_binary2: Tensor
    affinity_probability_binary2: Tensor


class Boltz2AffinityScoreOutput(TensorCollection):
    r"""
    Raw output of the complete Boltz-2 affinity scoring protocol.

    Attributes:
        structure: Candidate structures and confidence predictions.
        affinity: Affinity values for the selected candidate.
        selected_sample_index: Highest-iPTM candidate index with shape ``(B,)``.
    """

    structure: Boltz2ConfidenceOutput
    affinity: Boltz2AffinityOutput
    selected_sample_index: Tensor
