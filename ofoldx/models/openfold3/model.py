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

r"""PyTorch OpenFold3 model."""

from __future__ import annotations

import operator
from contextlib import AbstractContextManager, nullcontext
from dataclasses import field, replace
from functools import partial
from typing import NamedTuple, cast

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from tensordict import TensorClass, tensorclass
from torch import Tensor, nn

from ...data.atom import LocalAtomGeometry
from ...data.molecular import MolecularSystem
from ...data.structure import Structure
from ...data.tokenization import TOKENS
from ...errors import RequestRef, fail
from ...functions import pair_mask_from_token_mask
from ...functions.diffusion.sampling import draw_normal_like
from ...functions.embedding import RelativePositionBuckets, generate_relative_position_features
from ...metrics import plddt_from_logits
from ...modules.atom import AtomConditioner, AtomPairEncoder, AtomToTokenEncoder, LocalAtomWindowing
from ...modules.attention import PerBlockPairBiasProjection
from ...modules.denoiser import CoordinateDenoiser
from ...modules.denoiser.coordinate import DenoisingConditioner
from ...modules.diffusion import CoordinateEdmSampler, EdmScheduler, HeunCoordinateEdmSampler
from ...modules.diffusion.sampling import CoordinateDenoiseContext, denoise_coordinates
from ...modules.diffusion.types import CoordinateDenoisingOutput
from ...modules.embedding import RelativePositionEmbedder
from ...modules.embedding.factorized import FactorizedPairLinear
from ...modules.head import ConfidenceHead, DistogramHead
from ...modules.msa import MsaEncoder
from ...modules.normalization import LayerNorm
from ...modules.pair import TrianglePairUpdateBlock, TrianglePairUpdateStack
from ...modules.pairformer import PairformerBlock, PairformerStack
from ...modules.transformer import AtomCrossAttentionTransformerEncoderBlock
from ..base import Model
from ..confidence import (
    RASA_DISORDER_CUTOFF,
    chain_types,
    confidence_tm_summary,
    fraction_disordered,
    has_clash,
    pae_bin_centers,
    predicted_tm_score_from_pae,
    ranking_score,
    tm_adjusted_pae,
)
from ..processing import (
    gather_model_coordinates,
    project_model_categories,
    project_model_coordinates,
    project_model_features,
)
from ..tensors import TensorCollection
from .config import OpenFold3Config, OpenFold3TemplateConfig


class OpenFold3Model(Model):
    r"""
    Predict biomolecular complex structures with OpenFold3.

    Training ``forward`` accepts [`OpenFold3Input`][] and [`OpenFold3StructureTarget`][].
    It returns [`OpenFold3Output`][] by default or [`CoordinateDenoisingOutput`][] for a diffusion-only
    objective.
    Explicit denoising and sampling return [`OpenFold3SamplingOutput`][].
    [`OpenFold3Pipeline`][ofoldx.models.openfold3.OpenFold3Pipeline] prepares inputs and
    decodes sampling tensors into public results.

    Args:
        config: Model architecture and inference configuration.

    Examples:
        >>> import torch
        >>> from ofoldx.models.openfold3 import OpenFold3Config, OpenFold3Model
        >>> with torch.device("meta"):
        ...     model = OpenFold3Model(OpenFold3Config())
        >>> model.training
        True
    """

    config_class = OpenFold3Config
    config: OpenFold3Config

    #: Whether the paired processor accepts aligned templates.
    _supports_template = True
    #: Whether the architecture includes the four-branch constraint embedder.
    _supports_constraints = False

    def __init__(self, config: OpenFold3Config | None = None) -> None:
        config = self.config_class() if config is None else config
        config.validate()
        super().__init__(config)
        if config.template is not None and not self._supports_template:
            fail("value_invalid", RequestRef("config.template", "set"), invariant="architecture_has_no_template_graph")
        self.input_embeddings = OpenFold3InputEmbeddings(
            single_size=config.single_size,
            atom_feature_size=config.atom_feature_size,
            atom_hidden_size=config.input_embeddings.atom_hidden_size,
            atom_pair_hidden_size=config.input_embeddings.atom_pair_hidden_size,
            num_atom_encoder_blocks=config.input_embeddings.num_atom_encoder_blocks,
            num_atom_encoder_attention_heads=config.input_embeddings.num_atom_encoder_attention_heads,
            num_query_atoms=config.input_embeddings.num_query_atoms,
            num_key_atoms=config.input_embeddings.num_key_atoms,
        )
        self.esm_encoder, self.esm_projection = self._build_esm(config)
        self.single_init_projection = nn.Linear(config.token_embedding_size, config.single_size, bias=False)
        self.pair_left_projection = nn.Linear(config.token_embedding_size, config.pair_size, bias=False)
        self.pair_right_projection = nn.Linear(config.token_embedding_size, config.pair_size, bias=False)
        self.relative_position_embedder = RelativePositionEmbedder(config.relative_position_size, config.pair_size)
        self.token_bond_projection = nn.Linear(1, config.pair_size, bias=False)
        self.constraint_embeddings = self._build_constraint_embeddings(config)
        self.pair_recycle_norm = LayerNorm(config.pair_size)
        self.pair_recycle_projection = nn.Linear(config.pair_size, config.pair_size, bias=False)
        ending_bias_pair_dims = (-2, -3) if config.transpose_ending_bias else (-3, -2)
        template = config.template
        self.template_embedder = (
            None
            if template is None
            else OpenFold3TemplateEmbedder(
                pair_size=config.pair_size,
                hidden_size=template.hidden_size,
                num_blocks=template.num_blocks,
                num_distogram_bins=template.num_distogram_bins,
                triangle_multiplication_hidden_size=template.triangle_multiplication_hidden_size,
                triangle_attention_head_size=template.triangle_attention_head_size,
                num_triangle_attention_heads=template.num_triangle_attention_heads,
                expansion=template.expansion,
                dropout=template.dropout,
                ending_bias_pair_dims=ending_bias_pair_dims,
            )
        )
        self.msa_trunk = MsaEncoder(
            msa_size=config.trunk.msa_size,
            pair_size=config.pair_size,
            msa_vocab_size=len(TOKENS),
            token_feature_size=config.token_embedding_size,
            num_stages=config.trunk.num_msa_stages,
            outer_product_hidden_size=config.trunk.msa_outer_product_hidden_size,
            num_msa_attention_heads=config.trunk.num_msa_attention_heads,
            msa_attention_head_size=config.trunk.msa_attention_head_size,
            triangle_multiplication_hidden_size=config.trunk.msa_triangle_multiplication_hidden_size,
            triangle_attention_head_size=config.trunk.msa_triangle_attention_head_size,
            num_triangle_attention_heads=config.trunk.num_msa_triangle_attention_heads,
            expansion=config.trunk.msa_expansion,
            msa_dropout=config.trunk.msa_dropout,
            pair_dropout=config.trunk.msa_pair_dropout,
            row_gate_hidden_size=None,
            ending_bias_pair_dims=ending_bias_pair_dims,
        )
        self.single_recycle_norm = LayerNorm(config.single_size)
        self.single_recycle_projection = nn.Linear(config.single_size, config.single_size, bias=False)
        self.pairformer_stack = PairformerStack(
            num_blocks=config.trunk.num_pairformer_blocks,
            single_size=config.single_size,
            pair_size=config.pair_size,
            triangle_multiplication_hidden_size=config.trunk.trunk_triangle_multiplication_hidden_size,
            triangle_attention_head_size=config.trunk.trunk_triangle_attention_head_size,
            num_triangle_attention_heads=config.trunk.num_trunk_triangle_attention_heads,
            num_pair_attention_heads=config.trunk.num_pair_attention_heads,
            expansion=config.trunk.trunk_expansion,
            dropout=config.trunk.trunk_pair_dropout,
            checkpoint_group_size=config.trunk.checkpoint_group_size,
            block=partial(PairformerBlock, ending_bias_pair_dims=ending_bias_pair_dims),
        )
        self.coordinate_denoiser = OpenFold3CoordinateDenoiser(
            num_encoder_blocks=config.denoiser.num_token_encoder_blocks,
            num_encoder_attention_heads=config.denoiser.num_token_encoder_attention_heads,
            sigma_data=config.denoiser.sigma_data,
            atom_hidden_size=config.denoiser.atom_hidden_size,
            atom_pair_hidden_size=config.denoiser.atom_pair_hidden_size,
            token_hidden_size=config.denoiser.token_hidden_size,
            single_size=config.single_size,
            pair_size=config.pair_size,
            token_feature_size=config.token_embedding_size,
            normalized_feature_size=config.token_feature_size,
            relative_position_size=config.relative_position_size,
            atom_feature_size=config.atom_feature_size,
            num_atom_encoder_blocks=config.denoiser.num_atom_encoder_blocks,
            num_atom_encoder_attention_heads=config.denoiser.num_atom_encoder_attention_heads,
            num_atom_decoder_blocks=config.denoiser.num_atom_decoder_blocks,
            num_atom_decoder_attention_heads=config.denoiser.num_atom_decoder_attention_heads,
            num_query_atoms=config.denoiser.num_query_atoms,
            num_key_atoms=config.denoiser.num_key_atoms,
            loop_sigma_threshold=None,
            loop_eval_passes=2,
        )
        sampler_type = {"euler": CoordinateEdmSampler, "heun": HeunCoordinateEdmSampler}[config.sampler.solver]
        self.coordinate_sampler = sampler_type(
            scheduler=EdmScheduler(
                max_noise_level=config.sampler.max_noise_level,
                min_noise_level=config.sampler.min_noise_level,
                rho=config.sampler.rho,
                sigma_data=config.denoiser.sigma_data,
                terminal_zero=False,
            ),
            churn_rate=config.sampler.churn_rate,
            min_churn_noise_level=config.sampler.min_churn_noise_level,
            noise_scale=config.sampler.noise_scale,
            step_scale=config.sampler.step_scale,
        )
        self.confidence_head = ConfidenceHead(
            token_feature_size=config.token_embedding_size,
            single_size=config.single_size,
            pair_size=config.pair_size,
            distance_bin_start=config.confidence.distance_bin_start,
            distance_bin_end=config.confidence.distance_bin_end,
            distance_bin_step=config.confidence.distance_bin_step,
            num_plddt_bins=config.confidence.num_plddt_bins,
            num_resolved_bins=config.confidence.num_resolved_bins,
            max_atoms_per_token=config.confidence.max_atoms_per_token,
            num_pae_bins=config.confidence.num_pae_bins,
            num_pde_bins=config.confidence.num_pde_bins,
            single_max_abs=config.confidence.single_max_abs,
        )
        self.confidence_pairformer_stack = PairformerStack(
            num_blocks=config.confidence.num_pairformer_blocks,
            single_size=config.single_size,
            pair_size=config.pair_size,
            triangle_multiplication_hidden_size=config.confidence.triangle_multiplication_hidden_size,
            triangle_attention_head_size=config.confidence.triangle_attention_head_size,
            num_triangle_attention_heads=config.confidence.num_triangle_attention_heads,
            num_pair_attention_heads=config.confidence.num_pair_attention_heads,
            expansion=config.confidence.expansion,
            dropout=config.confidence.pair_dropout,
            checkpoint_group_size=config.confidence.checkpoint_group_size,
            block=partial(PairformerBlock, ending_bias_pair_dims=ending_bias_pair_dims),
        )
        self.distogram_head = DistogramHead(config.pair_size, config.distogram.num_distogram_bins, bias=False)
        self.post_init()

    def initialize_parameters(self) -> None:
        r"""Zero-initialize recycling and confidence projections."""
        nn.init.zeros_(self.pair_recycle_projection.weight)
        nn.init.zeros_(self.single_recycle_projection.weight)
        if self.esm_projection is not None:
            nn.init.zeros_(self.esm_projection.weight)
        nn.init.zeros_(self.confidence_head.pair_projector.pae_projection.weight)
        nn.init.zeros_(self.confidence_head.pair_projector.pde_projection.weight)
        if self.constraint_embeddings is not None:
            self._initialize_constraint_embeddings()

    def forward(
        self,
        input: OpenFold3Input,
        target: OpenFold3StructureTarget,
        *,
        num_samples: int = 1,
        sample_chunk_size: int | None = None,
        compute_auxiliary_heads: bool = True,
        synchronize_noise_levels: bool = False,
        coordinate_augmentation: bool = True,
        augmentation_translation_scale: float = 1.0,
        noise_log_mean: float = -1.2,
        noise_log_std: float = 1.5,
        num_recycles: int | None = None,
        use_conditioning: bool = True,
        generator: torch.Generator | None = None,
    ) -> OpenFold3Output | CoordinateDenoisingOutput:
        r"""
        Denoise randomly corrupted target coordinates for diffusion training.

        Args:
            input: Model features with batch, token, and atom axes ``(B, N, A)``.
            target: Heavy-atom truth-pool coordinates and their current atom-axis
                mapping.
            num_samples: Number ``S`` of independently corrupted copies per input.
            sample_chunk_size: Maximum number of coordinate samples denoised
                together. ``None`` processes all samples together.
            compute_auxiliary_heads: Whether to compute the distogram and
                confidence heads. Disable for a diffusion-only objective.
            synchronize_noise_levels: Whether samples from one example share sigma.
            coordinate_augmentation: Whether to apply random rigid augmentation.
            augmentation_translation_scale: Standard deviation of augmentation
                translations in angstroms.
            noise_log_mean: Mean of the log-normal noise distribution.
            noise_log_std: Standard deviation of the log-normal noise distribution.
            num_recycles: Number of trunk passes, including the initial pass. ``None`` uses the configured value.
            use_conditioning: Whether trunk single and pair values condition the
                coordinate denoiser.
            generator: Optional generator for rigid augmentation, noise levels,
                and Gaussian coordinate noise.

        Returns:
            The complete [`OpenFold3Output`][] by default. When
                ``compute_auxiliary_heads=False``, only the denoised coordinates,
                augmented targets, and noise levels required by a diffusion objective
                are returned.

        Raises:
            InvalidRequestError: If ``num_samples`` or ``num_recycles`` is not positive.
            ValueError: If ``sample_chunk_size`` is not positive.
        """
        with self._routing_context(input):
            num_samples = operator.index(num_samples)
            if num_samples < 1:
                fail("value_invalid", RequestRef("num_samples", str(num_samples)))
            num_recycles = self.config.num_recycles if num_recycles is None else num_recycles
            if num_recycles < 1:
                fail("value_invalid", RequestRef("num_recycles", str(num_recycles)))

            representations = self._run_trunk(
                input,
                num_recycles=num_recycles,
                msa_indices=None,
                generator=generator,
            )

            target_coordinates, target_mask = _gather_openfold3_structure_target(target, input)
            target_coordinates = project_model_coordinates(
                target_coordinates,
                target_mask,
                dtype=representations.single.dtype,
                feature="OpenFold3 training target",
            ).to(device=representations.single.device)
            target_mask = target_mask.to(device=target_coordinates.device)
            with torch.autocast(device_type=target_coordinates.device.type, enabled=False):
                augmented_target_coordinates = self.coordinate_sampler.augment_target(
                    target_coordinates,
                    num_samples=num_samples,
                    atom_mask=target_mask,
                    augmentation=coordinate_augmentation,
                    translation_scale=augmentation_translation_scale,
                    generator=generator,
                )
                noise_template = target_mask.any(dim=-1).to(dtype=augmented_target_coordinates.dtype).unsqueeze(-1)
                if not synchronize_noise_levels:
                    noise_template = noise_template.expand(-1, num_samples)
                normal = draw_normal_like(noise_template, generator)
                noise_level = (
                    self.coordinate_denoiser.preconditioner.sigma_data * (noise_log_mean + noise_log_std * normal).exp()
                )
                if synchronize_noise_levels:
                    noise_level = noise_level.expand(-1, num_samples)
                coordinate_noise = draw_normal_like(augmented_target_coordinates, generator)
                noisy_coordinates = augmented_target_coordinates + noise_level[..., None, None] * coordinate_noise

                denoise_context = self._denoise_context(
                    input,
                    representations,
                    use_conditioning=use_conditioning,
                )
                denoise = self.coordinate_denoiser.prepare(denoise_context)
                coordinates = denoise_coordinates(
                    denoise,
                    context=denoise_context,
                    noisy_coordinates=noisy_coordinates,
                    noise_level=noise_level,
                    sample_chunk_size=sample_chunk_size,
                )

            if not compute_auxiliary_heads:
                return CoordinateDenoisingOutput(
                    coordinates=coordinates,
                    augmented_target_coordinates=augmented_target_coordinates,
                    noise_level=noise_level,
                    batch_size=[augmented_target_coordinates.shape[0]],
                )
            raw_output = self._assemble_output(input, representations, coordinates)
            return OpenFold3Output(
                single=raw_output.single,
                pair=raw_output.pair,
                coordinates=raw_output.coordinates,
                distogram_logits=raw_output.distogram_logits,
                plddt_logits=raw_output.plddt_logits,
                pae_logits=raw_output.pae_logits,
                pde_logits=raw_output.pde_logits,
                resolved_logits=raw_output.resolved_logits,
                augmented_target_coordinates=augmented_target_coordinates,
                noise_level=noise_level,
                batch_size=[augmented_target_coordinates.shape[0]],
            )

    def denoise(
        self,
        input: OpenFold3Input,
        *,
        noisy_coordinates: Tensor,
        noise_level: Tensor,
        num_recycles: int | None = None,
        use_conditioning: bool = True,
        generator: torch.Generator | None = None,
    ) -> OpenFold3SamplingOutput:
        r"""
        Denoise atom coordinates at explicitly supplied EDM noise levels.

        Args:
            input: Model features with batch, token, and atom axes ``(B, N, A)``.
            noisy_coordinates: Noisy coordinates with shape ``(B, S, A, 3)`` in
                angstroms.
            noise_level: EDM noise standard deviations with shape ``(B, S)`` in
                angstroms.
            num_recycles: Number of trunk passes, including the initial pass. ``None`` uses the configured value.
            use_conditioning: Whether trunk single and pair values condition the
                coordinate denoiser.
            generator: Optional generator for per-recycle MSA realization.

        Returns:
            [`OpenFold3SamplingOutput`][] with coordinates denoised at the supplied noise levels,
                final trunk representations, distogram logits, and confidence logits.

        Raises:
            InvalidRequestError: If ``num_recycles`` is not positive.
        """
        with self._routing_context(input):
            noisy_coordinates = self._project_noisy_coordinates(input, noisy_coordinates)
            num_recycles = self.config.num_recycles if num_recycles is None else num_recycles
            if num_recycles < 1:
                fail("value_invalid", RequestRef("num_recycles", str(num_recycles)))

            representations = self._run_trunk(
                input,
                num_recycles=num_recycles,
                msa_indices=None,
                generator=generator,
            )
            with torch.autocast(device_type=noisy_coordinates.device.type, enabled=False):
                denoise_context = self._denoise_context(
                    input,
                    representations,
                    use_conditioning=use_conditioning,
                )
                coordinates = self.coordinate_denoiser.prepare(denoise_context)(
                    denoise_context.to_denoising_input(
                        noisy_coordinates=noisy_coordinates,
                        noise_level=noise_level,
                    )
                )
            return self._assemble_output(input, representations, coordinates)

    @torch.no_grad()
    def sample(
        self,
        input: OpenFold3Input,
        *,
        num_samples: int | None = 5,
        num_recycles: int | None = None,
        num_sampling_steps: int | None = None,
        sample_chunk_size: int | None = None,
        churn_rate: float | None = None,
        noise_scale: float | None = None,
        step_scale: float | None = None,
        generator: torch.Generator | None = None,
    ) -> OpenFold3SamplingOutput:
        r"""
        Sample atom coordinates and return raw predictions.

        Args:
            input: Model features with batch, token, and atom axes ``(B, N, A)``.
            num_samples: Number of coordinate samples. ``None`` uses five.
            num_recycles: Number of trunk passes, including the initial pass. ``None`` uses the configured value.
            num_sampling_steps: Number of diffusion transitions. ``None`` uses the configured value.
            sample_chunk_size: Maximum number of coordinate samples denoised together.
            churn_rate: Per-call extra-noise fraction. ``None`` uses the configured value.
            noise_scale: Per-call churn Gaussian noise scale. ``None`` uses the configured value.
            step_scale: Per-call solver-step multiplier. ``None`` uses the configured value.
            generator: Optional generator for MSA subsampling, initial coordinates,
                stochastic churn, and per-step rigid augmentations.

        Returns:
            [`OpenFold3SamplingOutput`][] with sampled coordinates, final trunk representations,
                distogram logits, and confidence logits.

        Raises:
            InvalidRequestError: If a sampling count is not positive.
        """
        with self._routing_context(input):
            num_samples = 5 if num_samples is None else operator.index(num_samples)
            if num_samples < 1:
                fail("value_invalid", RequestRef("num_samples", str(num_samples)))
            if sample_chunk_size is not None:
                sample_chunk_size = operator.index(sample_chunk_size)
                if sample_chunk_size < 1:
                    fail("value_invalid", RequestRef("sample_chunk_size", str(sample_chunk_size)))
            num_recycles = self.config.num_recycles if num_recycles is None else num_recycles
            if num_recycles < 1:
                fail("value_invalid", RequestRef("num_recycles", str(num_recycles)))
            num_sampling_steps = (
                self.config.sampler.num_sampling_steps if num_sampling_steps is None else num_sampling_steps
            )
            if num_sampling_steps < 1:
                fail("value_invalid", RequestRef("num_sampling_steps", str(num_sampling_steps)))

            msa_indices = self._sample_trunk_msa_indices(input, num_recycles=num_recycles, generator=generator)
            representations = self._run_trunk(
                input,
                num_recycles=num_recycles,
                msa_indices=msa_indices,
                generator=generator,
            )
            coordinates = self._predict_coordinates(
                input,
                representations=representations,
                num_samples=num_samples,
                num_sampling_steps=num_sampling_steps,
                sample_chunk_size=sample_chunk_size,
                churn_rate=churn_rate,
                noise_scale=noise_scale,
                step_scale=step_scale,
                generator=generator,
            )
            return self._assemble_output(input, representations, coordinates)

    def _initialize_constraint_embeddings(self) -> None:
        r"""Initialize the optional constraint branches."""
        return None

    def _build_esm(self, config: OpenFold3Config) -> tuple[nn.Module | None, nn.Linear | None]:
        r"""Build the optional language-model token encoder and projection."""
        del config
        return None, None

    def _build_constraint_embeddings(self, config: OpenFold3Config) -> nn.Module | None:
        r"""Build the optional constraint branch modules."""
        del config
        return None

    def _assemble_output(
        self,
        input: OpenFold3Input,
        representations: OpenFold3TrunkOutput,
        coordinates: Tensor,
    ) -> OpenFold3SamplingOutput:
        r"""Compute distogram and confidence predictions from trunk representations and coordinates."""
        confidence_dtype = self.confidence_head.pair_embedder.pair_left_projection.weight.dtype
        pair_mask = pair_mask_from_token_mask(input.token_mask, backend=self.backend)
        plddt_logits, pae_logits, pde_logits, resolved_logits = self.confidence_head(
            representations.single.detach().to(dtype=confidence_dtype),
            pair=representations.pair.detach().to(dtype=confidence_dtype),
            token_embedding=representations.token_embedding.detach().to(dtype=confidence_dtype),
            predicted_coordinates=coordinates.detach(),
            token_representative_atom_index=input.token_representative_atom_index,
            atom_to_token=input.atom_to_token,
            atom_token_index=input.atom_token_index,
            pairformer_stack=self.confidence_pairformer_stack,
            pair_mask=pair_mask,
        )
        distogram_logits = self.distogram_head(representations.pair)
        return OpenFold3SamplingOutput(
            single=representations.single,
            pair=representations.pair,
            coordinates=coordinates,
            distogram_logits=distogram_logits,
            plddt_logits=plddt_logits,
            pae_logits=pae_logits,
            pde_logits=pde_logits,
            resolved_logits=resolved_logits,
            batch_size=[coordinates.shape[0]],
        )

    def _denoise_context(
        self,
        input: OpenFold3Input,
        representations: OpenFold3TrunkOutput,
        *,
        use_conditioning: bool = True,
    ) -> CoordinateDenoiseContext:
        r"""Assemble conditioning shared by ``forward``, ``denoise``, and ``sample``."""
        conditioning_single = representations.single if use_conditioning else 0 * representations.single
        conditioning_pair = representations.pair if use_conditioning else 0 * representations.pair
        return CoordinateDenoiseContext(
            atom_features=input.atom_features,
            atom_to_token=input.atom_to_token,
            reference_positions=input.reference_positions,
            reference_charges=input.reference_charges,
            reference_mask=input.reference_mask,
            atom_mask=input.atom_mask,
            token_embedding=representations.token_embedding,
            single=representations.single,
            conditioning_single=conditioning_single,
            conditioning_pair=conditioning_pair,
            relative_features=representations.relative_features,
            local_geometry=self.coordinate_denoiser.windowing(
                input.reference_positions,
                input.reference_space_id,
                input.atom_mask,
                input.reference_mask,
            ),
        )

    def _run_trunk(
        self,
        input: OpenFold3Input,
        *,
        num_recycles: int,
        msa_indices: tuple[Tensor, ...] | None = None,
        pair_recycling_dropout: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> OpenFold3TrunkOutput:
        r"""Embed the inputs and run the recycling trunk."""
        self._validate_template_features(input)
        with self._input_routing_context(input):
            token_embedding = self.input_embeddings(
                input.atom_features,
                token_features=input.token_features,
                reference_positions=input.reference_positions,
                reference_charges=input.reference_charges,
                reference_mask=input.reference_mask,
                atom_to_token=input.atom_to_token,
                atom_mask=input.atom_mask,
                token_mask=input.token_mask,
                local_geometry=self.input_embeddings.windowing(
                    input.reference_positions,
                    input.reference_space_id,
                    input.atom_mask,
                    input.reference_mask,
                ),
            )
        token_embedding = self._apply_esm(input, token_embedding)
        single_init = self.single_init_projection(token_embedding)
        relative_features = generate_relative_position_features(
            residue_index=input.residue_index,
            chain_index=input.chain_index,
            entity_index=input.entity_index,
            symmetry_index=input.symmetry_index,
            token_index=input.token_index,
            max_relative_residue=self.config.max_relative_residue,
            max_relative_chain=self.config.max_relative_chain,
            dtype=single_init.dtype,
        )
        pair_mask = pair_mask_from_token_mask(input.token_mask, backend=self.backend)
        pair_init = self._initial_pair(token_embedding, input, relative_features, pair_mask)
        single, pair = self._run_cycles(
            input,
            token_embedding,
            single_init,
            pair_init,
            pair_mask,
            num_recycles,
            msa_indices=msa_indices,
            pair_recycling_dropout=pair_recycling_dropout,
            generator=generator,
        )
        # The coordinate sampler runs outside trunk autocast.
        conditioner = self.coordinate_denoiser.conditioner
        token_embedding = token_embedding.to(dtype=conditioner.single_projection.weight.dtype)
        single = single.to(dtype=conditioner.single_projection.weight.dtype)
        pair = pair.to(dtype=conditioner.pair_projection.weight.dtype)
        return OpenFold3TrunkOutput(
            token_embedding=token_embedding,
            single=single,
            pair=pair,
            relative_features=replace(relative_features, dtype=pair.dtype),
        )

    def _run_cycles(
        self,
        input: OpenFold3Input,
        token_embedding: Tensor,
        single_init: Tensor,
        pair_init: Tensor,
        pair_mask: Tensor,
        num_recycles: int,
        *,
        msa_indices: tuple[Tensor, ...] | None = None,
        pair_recycling_dropout: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        r"""Run recycling with gradients on the final pass."""
        self._validate_secondary_structure(input)
        template_features = input.template_features
        if self.template_embedder is not None:
            same_chain_mask = input.chain_index[..., :, None] == input.chain_index[..., None, :]
        token_mask = input.token_mask.bool().unsqueeze(-2)
        scoring_token_mask, query_tokens = self._msa_pair_extras(input)
        grad_enabled = torch.is_grad_enabled()
        single = torch.zeros_like(single_init)
        pair = torch.zeros_like(pair_init)
        for cycle in range(num_recycles):
            last_recycle = cycle + 1 == num_recycles
            with torch.set_grad_enabled(grad_enabled and last_recycle):
                pair = self._recycled_pair(input, pair_init, pair, pair_recycling_dropout, pair_mask=pair_mask)
                if self.template_embedder is not None and template_features is not None:
                    pair = pair + self.template_embedder(
                        pair,
                        template_features,
                        same_chain_mask=same_chain_mask,
                        pair_mask=pair_mask,
                    )
                msa_tokens, msa_continuous_features, msa_mask = self._cycle_msa_features(
                    input,
                    msa_indices,
                    cycle,
                    token_mask,
                    pair_init.dtype,
                    generator=generator,
                )
                pair = self._run_msa_pair(
                    msa_tokens,
                    msa_continuous_features,
                    pair,
                    token_embedding,
                    pair_mask,
                    msa_mask,
                    scoring_token_mask,
                    query_tokens,
                )
                single = single_init + self.single_recycle_projection(self.single_recycle_norm(single))
                single, pair = self.pairformer_stack(single, pair, pair_mask=pair_mask)
        return single, pair

    def _run_msa_pair(
        self,
        msa_tokens: Tensor,
        msa_continuous_features: Tensor,
        pair: Tensor,
        token_embedding: Tensor,
        pair_mask: Tensor | None,
        msa_mask: Tensor,
        scoring_token_mask: Tensor | None = None,
        query_tokens: Tensor | None = None,
    ) -> Tensor:
        r"""Project recycle MSA rows and update the pair representation."""
        del scoring_token_mask, query_tokens
        return self.msa_trunk(
            msa_tokens,
            msa_continuous_features,
            pair,
            token_embedding,
            msa_mask=msa_mask,
            pair_mask=pair_mask,
            msa_transition_mask=msa_mask,
        )[1]

    def _recycled_pair(
        self,
        input: OpenFold3Input,
        pair_init: Tensor,
        pair: Tensor,
        pair_recycling_dropout: float = 0.0,
        *,
        pair_mask: Tensor | None = None,
    ) -> Tensor:
        r"""Add the recycled pair projection to the initial pair representation."""
        del input, pair_mask
        pair_update = self.pair_recycle_projection(self.pair_recycle_norm(pair))
        if pair_recycling_dropout:
            pair_update = F.dropout(pair_update, p=pair_recycling_dropout, training=True)
        return pair_init + pair_update

    def _cycle_msa_features(
        self,
        input: OpenFold3Input,
        msa_indices: tuple[Tensor, ...] | None,
        cycle: int,
        token_mask: Tensor,
        pair_dtype: torch.dtype,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        r"""Realize and featurize MSA rows for one recycling cycle."""
        del msa_indices, token_mask
        realized_msa_tokens, realized_deletion_counts, realized_msa_mask = _realize_openfold3_msa(
            input.msa_tokens,
            input.msa_deletion_counts,
            input.msa_mask,
            max_depth=self.config.msa_max_depth,
            generator=generator,
        )
        counts = realized_deletion_counts.to(dtype=pair_dtype)
        realized_msa_continuous_features = torch.stack(
            (
                (realized_deletion_counts > 0).to(dtype=pair_dtype),
                torch.atan(counts / 3.0) * (2.0 / torch.pi),
            ),
            dim=-1,
        )
        return realized_msa_tokens, realized_msa_continuous_features, realized_msa_mask

    def _validate_secondary_structure(self, input: OpenFold3Input) -> None:
        r"""Validate secondary-structure evidence presence and type."""
        del input

    def _msa_pair_extras(self, input: OpenFold3Input) -> tuple[Tensor | None, Tensor | None]:
        r"""Return row-gate masks for the MSA pair update."""
        del input
        return None, None

    def _validate_template_features(self, input: OpenFold3Input) -> None:
        r"""Validate template feature presence against the model's template graph."""
        del input

    def _apply_esm(self, input: OpenFold3Input, token_embedding: Tensor) -> Tensor:
        r"""Add optional language-model token features to the token embedding."""
        del input
        return token_embedding

    def _project_noisy_coordinates(self, input: OpenFold3Input, noisy_coordinates: Tensor) -> Tensor:
        r"""Project noisy coordinates at the denoiser boundary."""
        return project_model_coordinates(
            noisy_coordinates,
            input.atom_mask.to(torch.bool).unsqueeze(-2) & torch.ones_like(noisy_coordinates[..., 0], dtype=torch.bool),
            feature="OpenFold3 noisy coordinates",
        )

    def _initial_pair(
        self,
        token_embedding: Tensor,
        input: OpenFold3Input,
        relative_features: RelativePositionBuckets,
        pair_mask: Tensor,
    ) -> Tensor:
        r"""Build the initial masked pair representation from token, relative-position, and bond features."""
        left = self.pair_left_projection(token_embedding).unsqueeze(-2)
        right = self.pair_right_projection(token_embedding).unsqueeze(-3)
        token_bonds = input.token_bonds.to(device=token_embedding.device)
        pair = left + right
        pair = pair + self.relative_position_embedder(relative_features)
        pair = pair + self.token_bond_projection(token_bonds.unsqueeze(-1))
        return pair * pair_mask.unsqueeze(-1).to(dtype=pair.dtype)

    def _predict_coordinates(
        self,
        input: OpenFold3Input,
        *,
        representations: OpenFold3TrunkOutput,
        num_samples: int,
        num_sampling_steps: int,
        sample_chunk_size: int | None,
        churn_rate: float | None,
        noise_scale: float | None,
        step_scale: float | None,
        generator: torch.Generator | None,
    ) -> Tensor:
        r"""Sample coordinates with the EDM sampler."""
        with torch.autocast(device_type=input.reference_positions.device.type, enabled=False):
            context = self._denoise_context(input, representations)
            return self.coordinate_sampler(
                self.coordinate_denoiser.prepare(context),
                context=context,
                num_samples=num_samples,
                num_sampling_steps=num_sampling_steps,
                sample_chunk_size=sample_chunk_size,
                churn_rate=churn_rate,
                noise_scale=noise_scale,
                step_scale=step_scale,
                generator=generator,
            )

    def _sample_trunk_msa_indices(
        self,
        input: OpenFold3Input,
        *,
        num_recycles: int,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, ...] | None:
        r"""Return pre-sampled MSA row indices for trunk recycling, when the model pre-samples rows."""
        del input, num_recycles, generator
        return None

    def _routing_context(self, input: OpenFold3Input) -> AbstractContextManager[object]:
        r"""Return the execution-context manager for one model call."""
        del input
        return nullcontext()

    def _input_routing_context(self, input: OpenFold3Input) -> AbstractContextManager[object]:
        r"""Return the input-embedding routing context for one model call."""
        del input
        return nullcontext()


class OpenFold3CoordinateDenoiser(CoordinateDenoiser):
    r"""Coordinate denoiser matching the OpenFold3 raw-key and concatenated-relpos equations."""

    def __init__(
        self,
        num_encoder_blocks: int = 24,
        num_encoder_attention_heads: int = 16,
        *,
        sigma_data: float = 16.0,
        atom_hidden_size: int = 128,
        atom_pair_hidden_size: int = 16,
        token_hidden_size: int = 768,
        single_size: int = 384,
        pair_size: int = 128,
        token_feature_size: int | None = None,
        normalized_feature_size: int | None = None,
        relative_position_size: int = 139,
        atom_feature_size: int = OpenFold3Config.atom_features.size,
        num_atom_encoder_blocks: int = 3,
        num_atom_encoder_attention_heads: int = 4,
        num_atom_decoder_blocks: int = 3,
        num_atom_decoder_attention_heads: int = 4,
        num_query_atoms: int = 32,
        num_key_atoms: int = 128,
        loop_sigma_threshold: float | None = None,
        loop_eval_passes: int = 2,
        backend: str = "auto",
    ) -> None:
        token_feature_size = (
            OpenFold3Config().token_embedding_size if token_feature_size is None else token_feature_size
        )
        if normalized_feature_size is None:
            normalized_feature_size = 2 * len(TOKENS) + 1
        super().__init__(
            num_encoder_blocks=num_encoder_blocks,
            num_encoder_attention_heads=num_encoder_attention_heads,
            sigma_data=sigma_data,
            atom_hidden_size=atom_hidden_size,
            atom_pair_hidden_size=atom_pair_hidden_size,
            token_hidden_size=token_hidden_size,
            single_size=single_size,
            pair_size=pair_size,
            token_feature_size=token_feature_size,
            normalized_feature_size=normalized_feature_size,
            relative_position_size=relative_position_size,
            atom_feature_size=atom_feature_size,
            num_atom_encoder_blocks=num_atom_encoder_blocks,
            num_atom_encoder_attention_heads=num_atom_encoder_attention_heads,
            num_atom_decoder_blocks=num_atom_decoder_blocks,
            num_atom_decoder_attention_heads=num_atom_decoder_attention_heads,
            num_query_atoms=num_query_atoms,
            num_key_atoms=num_key_atoms,
            loop_sigma_threshold=loop_sigma_threshold,
            loop_eval_passes=loop_eval_passes,
            backend=backend,
        )
        self.conditioner = DenoisingConditioner(
            single_conditioning_size=single_size + token_feature_size,
            single_size=single_size,
            pair_input_size=pair_size + relative_position_size,
            pair_size=pair_size,
            relative_position_size=relative_position_size,
            normalized_feature_size=normalized_feature_size,
            relative_position_embedder=_openfold3_relative_position_one_hot,
            backend=backend,
        )
        self.atom_encoder.atom_transformer.transformer.blocks = nn.ModuleList(
            AtomCrossAttentionTransformerEncoderBlock(
                atom_hidden_size,
                atom_hidden_size,
                num_atom_encoder_attention_heads,
                backend=backend,
            )
            for _ in range(num_atom_encoder_blocks)
        )
        self.atom_decoder.atom_transformer.transformer.blocks = nn.ModuleList(
            AtomCrossAttentionTransformerEncoderBlock(
                atom_hidden_size,
                atom_hidden_size,
                num_atom_decoder_attention_heads,
                backend=backend,
            )
            for _ in range(num_atom_decoder_blocks)
        )


class OpenFold3InputEmbeddings(nn.Module):
    r"""Build token input embeddings for OpenFold3."""

    def __init__(
        self,
        single_size: int = 384,
        atom_feature_size: int = OpenFold3Config.atom_features.size,
        *,
        atom_hidden_size: int = 128,
        atom_pair_hidden_size: int = 16,
        num_atom_encoder_blocks: int = 3,
        num_atom_encoder_attention_heads: int = 4,
        num_query_atoms: int = 32,
        num_key_atoms: int = 128,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.windowing = LocalAtomWindowing(num_query_atoms, num_key_atoms)
        self.atom_conditioner = AtomConditioner(atom_feature_size, atom_hidden_size)
        self.atom_pair_encoder = AtomPairEncoder(atom_hidden_size, atom_pair_hidden_size)
        self.atom_pair_bias_projection = PerBlockPairBiasProjection(
            pair_size=atom_pair_hidden_size,
            num_blocks=num_atom_encoder_blocks,
            num_attention_heads=num_atom_encoder_attention_heads,
            bias=False,
            backend=backend,
        )
        self.atom_encoder = AtomToTokenEncoder(
            atom_hidden_size,
            single_size,
            num_atom_encoder_blocks,
            num_atom_encoder_attention_heads,
            block=AtomCrossAttentionTransformerEncoderBlock,
            backend=backend,
        )

    def forward(
        self,
        atom_features: Tensor,
        *,
        reference_positions: Tensor,
        reference_charges: Tensor,
        reference_mask: Tensor,
        token_features: Tensor,
        atom_to_token: Tensor,
        atom_mask: Tensor,
        local_geometry: LocalAtomGeometry,
        token_mask: Tensor | None = None,
    ) -> Tensor:
        reference_positions = project_model_coordinates(
            reference_positions,
            reference_mask.to(torch.bool) & atom_mask.to(torch.bool),
            feature="OpenFold3 embedding references",
        )
        atom_features = project_model_features(
            atom_features,
            atom_mask.to(torch.bool)[..., None],
            feature="OpenFold3 embedding atom features",
        )
        reference_charges = project_model_features(
            reference_charges,
            atom_mask.to(torch.bool)[..., None],
            feature="OpenFold3 embedding charges",
        )
        token_features = project_model_features(
            token_features,
            (
                torch.ones_like(token_features[..., 0], dtype=torch.bool)
                if token_mask is None
                else token_mask.to(torch.bool)
            )[..., None],
            feature="OpenFold3 token features",
        )
        atom_conditioning = self.atom_conditioner(
            atom_features,
            reference_positions=reference_positions,
            reference_charges=reference_charges,
            reference_mask=reference_mask,
        )
        atom_pair = self.atom_pair_encoder(atom_conditioning, local_geometry)
        token_single = self.atom_encoder(
            atom_conditioning,
            self.atom_pair_bias_projection(atom_pair),
            atom_mask,
            atom_to_token,
            token_features,
            local_geometry.window_info,
        )

        token_embedding = torch.cat([token_single, token_features.to(token_single)], dim=-1)

        if token_mask is not None:
            token_embedding = token_embedding * token_mask.unsqueeze(-1).to(dtype=token_embedding.dtype)
        return token_embedding


class OpenFold3TemplateEmbedder(nn.Module):
    r"""
    Embed template pair features for OpenFold3.

    Args:
        pair_size: Width of the trunk pair representation.
        hidden_size: Width of the internal template pair channel.
        num_blocks: Number of pair-only triangle update blocks.
        num_classes: Number of template residue types.
        num_distogram_bins: Number of template distance bins.
        triangle_multiplication_hidden_size: Hidden width of template triangle multiplication.
        triangle_attention_head_size: Per-head width of template triangle attention.
        num_triangle_attention_heads: Number of template triangle-attention heads.
        expansion: Template transition expansion factor.
        dropout: Dropout probability inside each template block.
        ending_bias_pair_dims: Pair axes supplying the ending-node attention bias.
        backend: Operator provider.
    """

    def __init__(
        self,
        pair_size: int = 128,
        hidden_size: int = 64,
        num_blocks: int = 2,
        num_classes: int = len(TOKENS),
        num_distogram_bins: int = 39,
        triangle_multiplication_hidden_size: int = 64,
        triangle_attention_head_size: int = 16,
        num_triangle_attention_heads: int = 4,
        expansion: int = 2,
        dropout: float = 0.25,
        ending_bias_pair_dims: tuple[int, int] = (-2, -3),
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.pair_norm = LayerNorm(pair_size, backend=backend)
        self.pair_projection = nn.Linear(pair_size, hidden_size, bias=False)
        self.template_projection = FactorizedPairLinear(
            pair_size=num_distogram_bins + 5,
            token_size=num_classes,
            output_size=hidden_size,
            pair_prefix_size=num_distogram_bins + 1,
            bias=False,
            backend=backend,
        )
        self.pair_update_stack = TrianglePairUpdateStack(
            num_blocks=num_blocks,
            pair_size=hidden_size,
            triangle_multiplication_hidden_size=triangle_multiplication_hidden_size,
            triangle_attention_head_size=triangle_attention_head_size,
            num_triangle_attention_heads=num_triangle_attention_heads,
            expansion=expansion,
            dropout=dropout,
            block=partial(TrianglePairUpdateBlock, ending_bias_pair_dims=ending_bias_pair_dims),
            backend=backend,
        )
        self.hidden_norm = LayerNorm(hidden_size, backend=backend)
        self.activation = nn.ReLU()
        self.output_projection = nn.Linear(hidden_size, pair_size, bias=False)

    def forward(
        self,
        pair: Tensor,
        templates: OpenFold3TemplateFeatures,
        *,
        same_chain_mask: Tensor,
        pair_mask: Tensor | None = None,
    ) -> Tensor:
        r"""
        Return the template update to the trunk pair representation.

        Args:
            pair: Trunk pair representation with shape ``[..., N, N, C_pair]``.
            templates: Template feature slots padded to four slots.
            same_chain_mask: Same-chain pair mask with shape ``[..., N, N]``.
            pair_mask: Optional valid-token pair mask with shape ``[..., N, N]``.

        Returns:
            Template update with the same shape as ``pair``.
        """
        templates = _project_openfold3_templates(templates, pair_mask=pair_mask, num_classes=self.num_classes)

        projected_pair = self.pair_projection(self.pair_norm(pair))
        update = torch.zeros_like(projected_pair)
        # The released multichain mask applies only to geometry; residue one-hot and pair projections remain intact.
        geometry_mask = same_chain_mask.bool()
        if pair_mask is not None:
            geometry_mask = geometry_mask & pair_mask.bool()
        geometry_mask = geometry_mask.to(dtype=pair.dtype)
        num_template_slots = OpenFold3TemplateConfig.num_template_slots
        for template_index in range(num_template_slots):
            geometry, residue_one_hot = self._template_features(
                templates,
                template_index=template_index,
                geometry_mask=geometry_mask,
            )
            template_pair = projected_pair + self.template_projection(geometry, residue_one_hot)
            template_pair = self.pair_update_stack(template_pair, pair_mask=pair_mask)
            update = update + self.hidden_norm(template_pair)
        return self.output_projection(self.activation(update / float(num_template_slots)))

    def _template_features(
        self,
        templates: OpenFold3TemplateFeatures,
        *,
        template_index: int,
        geometry_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        r"""Return geometry and one-hot residue features for one template."""
        dtype = templates.distogram.dtype
        residue_type_ids = templates.residue_type_ids[..., template_index, :]
        residue_one_hot = F.one_hot(residue_type_ids, num_classes=self.num_classes).to(dtype=dtype)
        geometry = torch.cat(
            (
                templates.distogram[..., template_index, :, :, :],
                templates.pseudo_beta_mask[..., template_index, :, :].to(dtype=dtype).unsqueeze(-1),
                templates.unit_vector[..., template_index, :, :, :],
                templates.backbone_frame_mask[..., template_index, :, :].to(dtype=dtype).unsqueeze(-1),
            ),
            dim=-1,
        )
        return geometry * geometry_mask.unsqueeze(-1), residue_one_hot


# Upstream standard polymer chain types: protein, RNA and DNA chains.
OPENFOLD3_STANDARD_CHAINS = ("polypeptide(L)", "polyribonucleotide", "polydeoxyribonucleotide")


def openfold3_pae_bin_centers(
    num_pae_bins: int, max_error_bin: float = 31.0, *, device: torch.device | None = None
) -> Tensor:
    r"""Return the PAE-bin center distances used to take the expected aligned error."""
    return pae_bin_centers(num_pae_bins, max_error_bin, device=device)


def openfold3_tm_adjusted_pae(
    pae_logits: Tensor,
    *,
    token_mask: Tensor,
    chain_index: Tensor,
    interface: bool,
    max_error_bin: float = 31.0,
) -> Tensor:
    r"""Return the per-token-pair TM-adjusted PAE from PAE logits."""
    return tm_adjusted_pae(
        pae_logits, token_mask=token_mask, chain_index=chain_index, interface=interface, max_error_bin=max_error_bin
    )


def openfold3_predicted_tm_score(
    adjusted_pae: Tensor,
    *,
    pair_mask: Tensor,
    chain_index: Tensor,
    interface: bool,
    backend: str = "auto",
) -> Tensor:
    r"""Reduce a TM-adjusted PAE matrix to a scalar pTM or ipTM."""
    return predicted_tm_score_from_pae(
        adjusted_pae, pair_mask=pair_mask, chain_index=chain_index, interface=interface, backend=backend
    )


def openfold3_confidence_summary(
    pae_logits: Tensor,
    *,
    frame_mask: Tensor,
    token_mask: Tensor,
    chain_index: Tensor,
    max_error_bin: float = 31.0,
    backend: str = "auto",
) -> tuple[Tensor, Tensor, Tensor]:
    r"""Compute pTM, ipTM, and the ptm_iptm_average from PAE logits."""
    return confidence_tm_summary(
        pae_logits,
        frame_mask=frame_mask,
        token_mask=token_mask,
        chain_index=chain_index,
        max_error_bin=max_error_bin,
        backend=backend,
    )


def openfold3_chain_types(system: MolecularSystem) -> NDArray[np.str_]:
    r"""Return the per-instance chain type in upstream nomenclature."""
    return chain_types(system)


def openfold3_fraction_disordered(structure: Structure, *, rasa_disorder_cutoff: float = RASA_DISORDER_CUTOFF) -> float:
    r"""Return the fraction of protein residues whose windowed rASA exceeds the disorder cutoff."""
    return fraction_disordered(structure, rasa_disorder_cutoff=rasa_disorder_cutoff)


def openfold3_has_clash(
    structure: Structure,
    cutoff_radius: float = 1.1,
    min_clashes_for_overlap: int = 100,
    min_fraction_for_overlap: float = 0.5,
) -> bool:
    r"""Whether the structure has at least one clashing polymer chain."""
    return has_clash(
        structure,
        cutoff_radius=cutoff_radius,
        min_clashes_for_overlap=min_clashes_for_overlap,
        min_fraction_for_overlap=min_fraction_for_overlap,
    )


def openfold3_ranking_score(ptm: float, iptm: float, fraction_disordered: float, has_clash: bool) -> float:
    r"""Return the OpenFold3 ranking score for one sample."""
    return ranking_score(ptm, iptm, fraction_disordered, has_clash)


def _openfold3_relative_position_one_hot(buckets: RelativePositionBuckets) -> Tensor:
    r"""Expand relative-position buckets into concatenated one-hot features."""
    residue = F.one_hot(buckets.residue_bucket.long(), num_classes=buckets.residue_size)
    token = F.one_hot(buckets.token_bucket.long(), num_classes=buckets.residue_size)
    same_entity = buckets.same_entity.unsqueeze(-1)
    chain = F.one_hot(buckets.chain_bucket.long(), num_classes=buckets.chain_size)
    return torch.cat([residue, token, same_entity, chain], dim=-1).to(dtype=buckets.dtype)


def _realize_openfold3_msa(
    msa_tokens: Tensor,
    deletion_counts: Tensor,
    msa_mask: Tensor,
    *,
    max_depth: int,
    generator: torch.Generator | None,
) -> tuple[Tensor, Tensor, Tensor]:
    r"""Independently permute valid MSA rows and gather one aligned realization."""
    valid_rows = msa_mask.to(torch.bool).any(dim=-1)
    permutation_keys = torch.empty_like(valid_rows, dtype=torch.get_default_dtype()).uniform_(generator=generator)
    permutation = permutation_keys.masked_fill(~valid_rows, -1.0).argsort(dim=-1, descending=True)
    selected_rows = permutation[..., :max_depth]
    row_indices = selected_rows.unsqueeze(-1)
    return (
        torch.take_along_dim(msa_tokens, row_indices, dim=-2),
        torch.take_along_dim(deletion_counts, row_indices, dim=-2),
        torch.take_along_dim(msa_mask, row_indices, dim=-2),
    )


def _gather_openfold3_structure_target(
    target: OpenFold3StructureTarget,
    input: OpenFold3Input,
) -> tuple[Tensor, Tensor]:
    r"""Gather canonical structure truth onto the current model atom axis."""
    return gather_model_coordinates(
        target.coordinates,
        target.coordinate_mask,
        input.atom_index,
        input.atom_mask,
    )


def _project_openfold3_templates(
    templates: OpenFold3TemplateFeatures,
    *,
    pair_mask: Tensor | None = None,
    token_mask: Tensor | None = None,
    num_classes: int = len(TOKENS),
) -> OpenFold3TemplateFeatures:
    r"""Exclude unavailable derived template payload before numerical lowering."""
    template = cast(OpenFold3TemplateFeatures, cast(TensorClass, templates).clone(recurse=False))
    pseudo_mask = template.pseudo_beta_mask.to(torch.bool)
    frame_mask = template.backbone_frame_mask.to(torch.bool)
    if pair_mask is not None:
        pseudo_mask = pseudo_mask & pair_mask.to(torch.bool).unsqueeze(-3)
        frame_mask = frame_mask & pair_mask.to(torch.bool).unsqueeze(-3)
    categories_valid = torch.ones_like(template.residue_type_ids, dtype=torch.bool)
    if token_mask is not None:
        categories_valid = categories_valid & token_mask.bool().unsqueeze(-2)
    template.residue_type_ids = project_model_categories(
        template.residue_type_ids, categories_valid, num_classes=num_classes, feature="OpenFold3 template classes"
    )
    template.distogram = project_model_features(
        template.distogram,
        pseudo_mask[..., None],
        feature="OpenFold3 template distogram",
    )
    template.unit_vector = project_model_features(
        template.unit_vector,
        frame_mask[..., None],
        feature="OpenFold3 template vectors",
    )
    return template


class OpenFold3TemplateFeatures(TensorClass):
    r"""
    Template features for OpenFold3.

    ``T`` is the number of template slots (four) and ``D`` is the number of distance bins.

    Attributes:
        distogram: Template distance features with shape ``(..., T, N, N, D)``.
        pseudo_beta_mask: Valid pseudo-beta pairs within one placement frame, with shape ``(..., T, N, N)``.
        residue_type_ids: Template residue type IDs with shape ``(..., T, N)``.
        unit_vector: Backbone-frame pair unit vectors with shape ``(..., T, N, N, 3)``.
        backbone_frame_mask: Valid backbone-frame pairs within one placement frame, with shape ``(..., T, N, N)``.
    """

    distogram: Tensor = field(metadata={"ragged_dims": (1, 2)})
    pseudo_beta_mask: Tensor = field(metadata={"ragged_dims": (1, 2)})
    residue_type_ids: Tensor = field(metadata={"ragged_dims": (1,)})
    unit_vector: Tensor = field(metadata={"ragged_dims": (1, 2)})
    backbone_frame_mask: Tensor = field(metadata={"ragged_dims": (1, 2)})


class OpenFold3TrunkOutput(NamedTuple):
    r"""Named representations returned by the OpenFold3 recycling trunk."""

    token_embedding: Tensor
    single: Tensor
    pair: Tensor
    relative_features: RelativePositionBuckets


@tensorclass
class OpenFold3StructureTarget:
    r"""
    Canonical structure truth for OpenFold3 training.

    ``B`` is batch size and ``A_system`` is the number of canonical system atoms.

    Attributes:
        coordinates: Canonical atom coordinates with shape ``(B, A_system, 3)`` in angstroms.
        coordinate_mask: Resolved-coordinate mask with shape ``(B, A_system)``.
    """

    coordinates: Tensor
    coordinate_mask: Tensor


@tensorclass
class OpenFold3Input:
    r"""
    Input tensors for OpenFold3.

    The atom axis follows the prepared slot map. Prepared inputs use an empty tensorclass batch size.

    ``B`` is batch size, ``N`` token count, ``A`` atom count, and ``M`` MSA depth.
    ``T`` is the number of structural templates.

    Attributes:
        token_mask: Valid-token mask with shape ``(B, N)``.
        frame_mask: Reference-based confidence-frame eligibility with shape ``(B, N)``.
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
        token_representative_atom_index: Representative atom index for each token with shape ``(B, N)``.
        token_features: Token identity, MSA profile, and deletion mean with shape ``(B, N, 2 * len(TOKENS) + 1)``.
        reference_mask: Reference-coordinate validity mask with shape ``(B, A)``.
        reference_charges: Reference formal charges with shape ``(B, A, 1)``.
        token_bonds: Token-level bond adjacency with shape ``(B, N, N)``.
        msa_tokens: Canonical MSA classes with shape ``(B, M, N)``.
        msa_deletion_counts: Raw int32 MSA deletion counts with shape ``(B, M, N)``.
        msa_mask: MSA validity mask with shape ``(B, M, N)``.
        atom_index: Canonical atom index for each model atom with shape ``(B, A)``.
        template_features: Optional features for ``T`` structural templates.
        frame_atom_index: Optional per-token confidence-frame atom indices with
            shape ``(B, N, 3)`` and ``-1`` for unavailable frame slots.
    """

    token_mask: Tensor
    frame_mask: Tensor
    residue_index: Tensor
    chain_index: Tensor
    entity_index: Tensor
    symmetry_index: Tensor
    token_index: Tensor
    atom_features: Tensor
    atom_to_token: Tensor
    atom_mask: Tensor
    reference_positions: Tensor
    reference_space_id: Tensor
    atom_token_index: Tensor
    token_representative_atom_index: Tensor
    token_features: Tensor
    reference_mask: Tensor
    reference_charges: Tensor
    token_bonds: Tensor = field(metadata={"ragged_dims": (0, 1)})
    msa_tokens: Tensor = field(metadata={"ragged_dims": (0, 1)})
    msa_deletion_counts: Tensor = field(metadata={"ragged_dims": (0, 1)})
    msa_mask: Tensor = field(metadata={"ragged_dims": (0, 1)})
    atom_index: Tensor = field()
    template_features: OpenFold3TemplateFeatures | None = None
    frame_atom_index: Tensor | None = None


class OpenFold3SamplingOutput(TensorCollection):
    r"""
    Predictions from one OpenFold3 denoising or sampling call.

    Attributes:
        single: Final trunk single representation with shape ``(B, N, single_size)``.
        pair: Final trunk pair representation with shape ``(B, N, N, pair_size)``.
        coordinates: Denoised atom coordinates with shape ``(B, S, A, 3)`` in
            angstroms.
        distogram_logits: Token-pair distance logits with shape ``(B, N, N, D)``.
        plddt_logits: Per-atom confidence logits with shape ``(B, S, A, D_plddt)``.
        pae_logits: Token-pair aligned-error logits with shape
            ``(B, S, N, N, D_pae)``.
        pde_logits: Token-pair distance-error logits with shape
            ``(B, S, N, N, D_pde)``.
        resolved_logits: Per-atom resolved-state logits with shape
            ``(B, S, A, D_resolved)``.
    """

    single: Tensor
    pair: Tensor
    coordinates: Tensor
    distogram_logits: Tensor
    plddt_logits: Tensor
    pae_logits: Tensor
    pde_logits: Tensor
    resolved_logits: Tensor

    @property
    def plddt(self) -> Tensor:
        r"""
        Return expected per-atom pLDDT.

        Returns:
            Confidence values with shape ``(B, S, A)`` on the ``0--100`` scale.
        """
        return plddt_from_logits(self.plddt_logits)


class OpenFold3Output(OpenFold3SamplingOutput):
    r"""
    Predictions from one OpenFold3 training denoising pass.

    Attributes:
        augmented_target_coordinates: Training targets after rigid augmentation,
            with shape ``(B, S, A, 3)`` in angstroms.
        noise_level: Training noise standard deviations with shape ``(B, S)`` in
            angstroms.
    """

    augmented_target_coordinates: Tensor
    noise_level: Tensor
