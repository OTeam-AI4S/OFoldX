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

r"""PyTorch Mol-1 model."""

from __future__ import annotations

import math
import operator
from contextlib import AbstractContextManager, nullcontext
from dataclasses import field
from typing import NamedTuple, cast

import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from tensordict import TensorClass, tensorclass
from torch import Tensor, nn

from ...data.atom import LocalAtomGeometry
from ...data.tokenization import TOKENS
from ...errors import RequestRef, fail
from ...functions import pair_mask_from_token_mask
from ...functions.diffusion.sampling import draw_normal_like
from ...functions.embedding import RelativePositionBuckets, generate_relative_position_features
from ...functions.msa import sample_msa_row_indices
from ...metrics.confidence import confidence_contact_probability, plddt_from_logits
from ...modules.atom import AtomConditioner, AtomPairEncoder, AtomToTokenEncoder, LocalAtomWindowing
from ...modules.attention import PerBlockPairBiasProjection
from ...modules.denoiser import CoordinateDenoiser
from ...modules.diffusion import CoordinateEdmSampler, EdmScheduler, HeunCoordinateEdmSampler
from ...modules.diffusion.sampling import CoordinateDenoiseContext, denoise_coordinates
from ...modules.diffusion.types import CoordinateDenoisingOutput
from ...modules.dropout import StructuredDropout
from ...modules.embedding import FactorizedPairLinear, RelativePositionEmbedder
from ...modules.head import ConfidenceHead, ConfidencePairEmbedder, DistogramHead, PairConfidenceProjector
from ...modules.msa import MsaEncoder
from ...modules.normalization import LayerNorm
from ...modules.pair import TriangleMultiplication, TrianglePairUpdateBlock, TrianglePairUpdateStack
from ...modules.pairformer import PairformerBlock, PairformerStack
from ...modules.transformer import NormalizedKeyAtomCrossAttentionTransformerEncoderBlock
from ...modules.transition import Transition
from ..base import Model
from ..confidence import confidence_summary
from ..processing import (
    gather_model_coordinates,
    project_model_coordinates,
    project_model_features,
)
from ..tensors import TensorCollection
from .config import Mol1Config, Mol1TemplateConfig, Mol1TrunkConfig


class Mol1Model(Model):
    r"""
    Predict biomolecular complex structures with Mol-1.

    Training ``forward`` accepts [`Mol1Input`][] and [`Mol1StructureTarget`][].
    It returns [`Mol1Output`][] by default or [`CoordinateDenoisingOutput`][] for a diffusion-only
    objective.
    Explicit denoising and sampling return [`Mol1SamplingOutput`][].
    [`Mol1Pipeline`][ofoldx.models.mol1.Mol1Pipeline] prepares inputs and
    decodes sampling tensors into public results.

    Training with ragged inputs and nonzero shared dropout does not support
    full-graph or regional compilation of the dropout path.

    Args:
        config: Model architecture and inference configuration.

    Examples:
        >>> import torch
        >>> from ofoldx.models.mol1 import Mol1Config, Mol1Model
        >>> with torch.device("meta"):
        ...     model = Mol1Model(Mol1Config())
        >>> model.training
        True
    """

    config_class = Mol1Config
    config: Mol1Config

    #: Whether the paired processor accepts aligned templates.
    _supports_template = True
    #: Whether the architecture includes the four-branch constraint embedder.
    _supports_constraints = False

    def __init__(self, config: Mol1Config | None = None) -> None:
        config = self.config_class() if config is None else config
        config.validate()
        super().__init__(config)
        if config.template is not None and not self._supports_template:
            fail("value_invalid", RequestRef("config.template", "set"), invariant="architecture_has_no_template_graph")
        self.input_embeddings = Mol1InputEmbeddings(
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
        self.pair_left_projection = nn.Linear(config.single_size, config.pair_size, bias=False)
        self.pair_right_projection = nn.Linear(config.single_size, config.pair_size, bias=False)
        self.relative_position_embedder = RelativePositionEmbedder(config.relative_position_size, config.pair_size)
        self.token_bond_projection = nn.Linear(1, config.pair_size, bias=False)
        self.constraint_embeddings = self._build_constraint_embeddings(config)
        self.pair_recycle_norm = LayerNorm(config.pair_size)
        self.pair_recycle_projection = nn.Linear(config.pair_size, config.pair_size, bias=False)
        template = config.template
        self.template_embedder = (
            None
            if template is None
            else Mol1TemplateEmbedder(
                pair_size=config.pair_size,
                hidden_size=template.hidden_size,
                num_blocks=template.num_blocks,
                num_distogram_bins=template.num_distogram_bins,
                triangle_multiplication_hidden_size=template.triangle_multiplication_hidden_size,
                triangle_attention_head_size=template.triangle_attention_head_size,
                num_triangle_attention_heads=template.num_triangle_attention_heads,
                expansion=template.expansion,
                dropout=template.dropout,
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
        )
        self.single_recycle_norm = LayerNorm(config.single_size)
        self.single_recycle_projection = nn.Linear(config.single_size, config.single_size, bias=False)
        self.pairformer_stack = Mol1PairformerStack(config.single_size, config.pair_size, config.trunk)
        self.coordinate_denoiser = CoordinateDenoiser(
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
        )
        sampler_type = {"euler": CoordinateEdmSampler, "heun": HeunCoordinateEdmSampler}[config.sampler.solver]
        self.coordinate_sampler = sampler_type(
            scheduler=EdmScheduler(
                max_noise_level=config.sampler.max_noise_level,
                min_noise_level=config.sampler.min_noise_level,
                rho=config.sampler.rho,
                sigma_data=config.denoiser.sigma_data,
            ),
            churn_rate=config.sampler.churn_rate,
            min_churn_noise_level=config.sampler.min_churn_noise_level,
            noise_scale=config.sampler.noise_scale,
            step_scale=config.sampler.step_scale,
        )
        self.confidence_head = Mol1ConfidenceHead(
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
        )
        self.distogram_head = DistogramHead(config.pair_size, config.distogram.num_distogram_bins)
        self.post_init()

    def initialize_parameters(self) -> None:
        r"""Zero-initialize recycling, ESM, confidence, constraint, and branch projections."""
        nn.init.zeros_(self.pair_recycle_projection.weight)
        nn.init.zeros_(self.single_recycle_projection.weight)
        if self.esm_projection is not None:
            nn.init.zeros_(self.esm_projection.weight)
        nn.init.zeros_(self.confidence_head.pair_projector.pae_projection.weight)
        nn.init.zeros_(self.confidence_head.pair_projector.pde_projection.weight)
        if self.constraint_embeddings is not None:
            self._initialize_constraint_embeddings()

    def _initialize_constraint_embeddings(self) -> None:
        r"""Initialize the optional constraint branches."""
        return None

    def _build_esm(self, config: Mol1Config) -> tuple[nn.Module | None, nn.Linear | None]:
        r"""Build the optional language-model token encoder and projection."""
        del config
        return None, None

    def _build_constraint_embeddings(self, config: Mol1Config) -> nn.Module | None:
        r"""Build the optional constraint branch modules."""
        del config
        return None

    def forward(
        self,
        input: Mol1Input,
        target: Mol1StructureTarget,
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
        msa_indices: tuple[Tensor, ...] | None = None,
        use_conditioning: bool = True,
        generator: torch.Generator | None = None,
    ) -> Mol1Output | CoordinateDenoisingOutput:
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
            msa_indices: Explicit MSA row indices for each recycling iteration.
                ``None`` uses every prepared MSA row.
            use_conditioning: Whether trunk single and pair values condition the
                coordinate denoiser.
            generator: Optional generator for rigid augmentation, noise levels,
                and Gaussian coordinate noise.

        Returns:
            The complete [`Mol1Output`][] by default. When
                ``compute_auxiliary_heads=False``, only the denoised coordinates,
                augmented targets, and noise levels required by a diffusion objective
                are returned.

        Raises:
            InvalidRequestError: If ``num_samples`` or ``num_recycles`` is not positive, or if ``msa_indices``
                does not contain one tensor per recycling iteration.
            ValueError: If ``sample_chunk_size`` is not positive.
        """
        with self._routing_context(input):
            num_samples = operator.index(num_samples)
            if num_samples < 1:
                fail("value_invalid", RequestRef("num_samples", str(num_samples)))
            num_recycles = self.config.num_recycles if num_recycles is None else num_recycles
            if num_recycles < 1:
                fail("value_invalid", RequestRef("num_recycles", str(num_recycles)))
            if msa_indices is not None and len(msa_indices) != num_recycles:
                fail("value_invalid", RequestRef("msa_indices", str(len(msa_indices))), num_recycles=num_recycles)

            representations = self._run_trunk(
                input,
                num_recycles=num_recycles,
                msa_indices=msa_indices,
                generator=generator,
            )

            target_coordinates, target_mask = _gather_mol1_structure_target(target, input)
            target_coordinates = project_model_coordinates(
                target_coordinates, target_mask, dtype=representations.single.dtype, feature="Mol-1 training target"
            ).to(device=representations.single.device)
            target_mask = target_mask.to(device=target_coordinates.device)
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
            return Mol1Output(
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
        input: Mol1Input,
        *,
        noisy_coordinates: Tensor,
        noise_level: Tensor,
        num_recycles: int | None = None,
        use_conditioning: bool = True,
    ) -> Mol1SamplingOutput:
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

        Returns:
            [`Mol1SamplingOutput`][] with coordinates denoised at the supplied noise levels,
                final trunk representations, distogram logits, and confidence logits.

        Raises:
            InvalidRequestError: If ``num_recycles`` is not positive.
        """
        with self._routing_context(input):
            noisy_coordinates = self._project_noisy_coordinates(input, noisy_coordinates)
            num_recycles = self.config.num_recycles if num_recycles is None else num_recycles
            if num_recycles < 1:
                fail("value_invalid", RequestRef("num_recycles", str(num_recycles)))

            representations = self._run_trunk(input, num_recycles=num_recycles)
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

    @torch.inference_mode()
    def sample(
        self,
        input: Mol1Input,
        *,
        num_samples: int | None = 5,
        num_recycles: int | None = None,
        num_sampling_steps: int | None = None,
        sample_chunk_size: int | None = None,
        churn_rate: float | None = None,
        step_scale: float | None = None,
        generator: torch.Generator | None = None,
    ) -> Mol1SamplingOutput:
        r"""
        Sample atom coordinates and return raw predictions.

        Args:
            input: Model features with batch, token, and atom axes ``(B, N, A)``.
            num_samples: Number of coordinate samples. ``None`` uses five.
            num_recycles: Number of trunk passes, including the initial pass. ``None`` uses the configured value.
            num_sampling_steps: Number of diffusion transitions. ``None`` uses the configured value.
            sample_chunk_size: Maximum number of coordinate samples denoised together.
            churn_rate: Per-call extra-noise fraction. ``None`` uses the configured value.
            step_scale: Per-call solver-step multiplier. ``None`` uses the configured value.
            generator: Optional generator for MSA subsampling, initial coordinates,
                stochastic churn, and per-step rigid augmentations.

        Returns:
            [`Mol1SamplingOutput`][] with sampled coordinates, final trunk representations,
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
                step_scale=step_scale,
                generator=generator,
            )
            return self._assemble_output(input, representations, coordinates)

    def _assemble_output(
        self,
        input: Mol1Input,
        representations: Mol1TrunkOutput,
        coordinates: Tensor,
    ) -> Mol1SamplingOutput:
        r"""Compute distogram and confidence predictions from trunk representations and coordinates."""
        single, pair = representations.single, representations.pair
        token_embedding = representations.token_embedding
        confidence_coordinates = coordinates
        if self.config.confidence.stop_gradient:
            single, pair, token_embedding = single.detach(), pair.detach(), token_embedding.detach()
            confidence_coordinates = confidence_coordinates.detach()
        plddt_logits, pae_logits, pde_logits, resolved_logits = self.confidence_head(
            single,
            pair=pair,
            token_embedding=token_embedding,
            predicted_coordinates=confidence_coordinates,
            token_representative_atom_index=input.token_representative_atom_index,
            atom_to_token=input.atom_to_token,
            atom_token_index=input.atom_token_index,
            pairformer_stack=self.confidence_pairformer_stack,
        )
        distogram_logits = self.distogram_head(representations.pair)
        return Mol1SamplingOutput(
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
        input: Mol1Input,
        representations: Mol1TrunkOutput,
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
        input: Mol1Input,
        *,
        num_recycles: int,
        msa_indices: tuple[Tensor, ...] | None = None,
        pair_recycling_dropout: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> Mol1TrunkOutput:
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
        pair_init = self._initial_pair(single_init, input, relative_features, pair_mask)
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
        return Mol1TrunkOutput(
            token_embedding=token_embedding,
            single=single,
            pair=pair,
            relative_features=relative_features,
        )

    def _run_cycles(
        self,
        input: Mol1Input,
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
        template_features = self._prepare_template_features(input)
        if self.template_embedder is not None:
            same_chain_mask = input.chain_index[..., :, None] == input.chain_index[..., None, :]
        token_mask = input.token_mask.bool().unsqueeze(-2)
        scoring_token_mask, query_tokens = self._msa_pair_extras(input)
        grad_enabled = torch.is_grad_enabled()
        checkpoint = (
            self.msa_trunk._gradient_checkpointing_func
            if self.msa_trunk.gradient_checkpointing and self.msa_trunk.training and grad_enabled
            else None
        )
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
                msa_args = (
                    msa_tokens,
                    msa_continuous_features,
                    pair,
                    token_embedding,
                    pair_mask,
                    msa_mask,
                    scoring_token_mask,
                    query_tokens,
                )
                if checkpoint is not None and last_recycle:
                    pair = checkpoint(self._run_msa_pair, *msa_args)
                else:
                    pair = self._run_msa_pair(*msa_args)
                del msa_args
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
        return self.msa_trunk(
            msa_tokens,
            msa_continuous_features,
            pair,
            token_embedding,
            msa_mask=msa_mask,
            pair_mask=pair_mask,
            scoring_token_mask=scoring_token_mask,
            query_tokens=query_tokens,
        )[1]

    def _recycled_pair(
        self,
        input: Mol1Input,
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

    def _prepare_template_features(self, input: Mol1Input) -> Mol1TemplateFeatures | None:
        r"""Return template features for a recycling pass."""
        return input.template_features

    def _cycle_msa_features(
        self,
        input: Mol1Input,
        msa_indices: tuple[Tensor, ...] | None,
        cycle: int,
        token_mask: Tensor,
        pair_dtype: torch.dtype,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        r"""Select and featurize MSA rows for one recycling cycle."""
        del pair_dtype, generator
        indices = None if msa_indices is None else msa_indices[cycle]
        msa_tokens, msa_continuous_features = self._msa_features(input, indices)
        msa_mask = token_mask & torch.ones_like(msa_tokens, dtype=torch.bool)
        return msa_tokens, msa_continuous_features, msa_mask

    def _validate_secondary_structure(self, input: Mol1Input) -> None:
        r"""Validate secondary-structure evidence presence and type."""
        del input

    def _msa_pair_extras(self, input: Mol1Input) -> tuple[Tensor | None, Tensor | None]:
        r"""Return row-gate masks for the MSA pair update."""
        del input
        return None, None

    def _msa_features(self, input: Mol1Input, indices: Tensor | None) -> tuple[Tensor, Tensor]:
        r"""Slice MSA rows and construct deletion features."""
        if indices is None:
            msa_tokens = input.msa_tokens
            deletion_counts = input.msa_deletion_counts
        else:
            msa_tokens = torch.index_select(input.msa_tokens, -2, indices)
            deletion_counts = torch.index_select(input.msa_deletion_counts, -2, indices)
        target_dtype = self.msa_trunk.msa_projection.weight.dtype
        counts = deletion_counts.to(dtype=target_dtype)
        has_deletion = counts.clamp(0, 1)
        deletion_value = torch.atan(counts / 3.0) * (2.0 / math.pi)
        continuous_features = torch.stack(
            (has_deletion, deletion_value),
            dim=-1,
        )
        return msa_tokens, continuous_features

    def _validate_template_features(self, input: Mol1Input) -> None:
        r"""Validate template feature presence against the model's template graph."""
        has_template_features = input.template_features is not None
        uses_template_features = self.template_embedder is not None
        if has_template_features != uses_template_features:
            fail(
                "value_invalid",
                RequestRef("template_features", "provided" if has_template_features else "None"),
                model="provided" if uses_template_features else "None",
            )

    def _apply_esm(self, input: Mol1Input, token_embedding: Tensor) -> Tensor:
        r"""Add optional language-model token features to the token embedding."""
        del input
        return token_embedding

    def _project_noisy_coordinates(self, input: Mol1Input, noisy_coordinates: Tensor) -> Tensor:
        r"""Project noisy coordinates at the denoiser boundary."""
        return project_model_coordinates(
            noisy_coordinates,
            input.atom_mask.to(torch.bool).unsqueeze(-2) & torch.ones_like(noisy_coordinates[..., 0], dtype=torch.bool),
            feature="Mol-1 noisy coordinates",
        )

    def _initial_pair(
        self,
        single: Tensor,
        input: Mol1Input,
        relative_features: RelativePositionBuckets,
        pair_mask: Tensor,
    ) -> Tensor:
        r"""Build the initial masked pair representation from single, relative-position, and bond features."""
        left = self.pair_left_projection(single).unsqueeze(-2)
        right = self.pair_right_projection(single).unsqueeze(-3)
        token_bonds = input.token_bonds.to(device=single.device)
        pair = left + right
        pair = pair + self.relative_position_embedder(relative_features)
        pair = pair + self.token_bond_projection(token_bonds.unsqueeze(-1))
        return pair * pair_mask.unsqueeze(-1).to(dtype=pair.dtype)

    def _predict_coordinates(
        self,
        input: Mol1Input,
        *,
        representations: Mol1TrunkOutput,
        num_samples: int,
        num_sampling_steps: int,
        sample_chunk_size: int | None,
        churn_rate: float | None,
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
                step_scale=step_scale,
                generator=generator,
            )

    def _sample_msa_indices(
        self,
        num_rows: int,
        device: torch.device,
        *,
        generator: torch.Generator | None,
    ) -> Tensor:
        r"""Draw one recycle MSA subset without privileging the query row."""
        random_device = device if generator is None else generator.device
        num_selected_rows = int(
            torch.randint(
                1,
                num_rows + 1,
                (),
                device=random_device,
                generator=generator,
            )
        )
        num_selected_rows = min(num_selected_rows, 16384)
        return torch.randperm(
            num_rows,
            device=random_device,
            generator=generator,
        )[
            :num_selected_rows
        ].to(device)

    def _sample_trunk_msa_indices(
        self,
        input: Mol1Input,
        *,
        num_recycles: int,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, ...] | None:
        r"""Return pre-sampled MSA row indices for trunk recycling, when the model pre-samples rows."""
        return tuple(
            (
                sample_msa_row_indices(input.msa_tokens, generator=generator)
                if isinstance(input.msa_tokens, NestedTensor)
                else self._sample_msa_indices(input.msa_tokens.shape[-2], input.msa_tokens.device, generator=generator)
            )
            for _ in range(num_recycles)
        )

    def _routing_context(self, input: Mol1Input) -> AbstractContextManager[object]:
        r"""Return the execution-context manager for one model call."""
        del input
        return nullcontext()

    def _input_routing_context(self, input: Mol1Input) -> AbstractContextManager[object]:
        r"""Return the input-embedding routing context for one model call."""
        del input
        return nullcontext()


class Mol1InputEmbeddings(nn.Module):
    r"""Build token input embeddings for Mol-1."""

    def __init__(
        self,
        single_size: int = 384,
        atom_feature_size: int = Mol1Config.atom_features.size,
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
            block=NormalizedKeyAtomCrossAttentionTransformerEncoderBlock,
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
            feature="Mol-1 embedding references",
        )
        atom_features = project_model_features(
            atom_features,
            atom_mask.to(torch.bool)[..., None],
            feature="Mol-1 embedding atom features",
        )
        reference_charges = project_model_features(
            reference_charges,
            atom_mask.to(torch.bool)[..., None],
            feature="Mol-1 embedding charges",
        )
        token_features = project_model_features(
            token_features,
            (
                torch.ones_like(token_features[..., 0], dtype=torch.bool)
                if token_mask is None
                else token_mask.to(torch.bool)
            )[..., None],
            feature="Mol-1 token features",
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


class Mol1TemplateEmbedder(nn.Module):
    r"""
    Embed the fixed four Mol-1 template slots into a pair update.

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
        backend: Operator provider.
    """

    def __init__(
        self,
        pair_size: int = 128,
        hidden_size: int = 64,
        num_blocks: int = 2,
        num_classes: int = len(TOKENS),
        num_distogram_bins: int = 39,
        triangle_multiplication_hidden_size: int = 128,
        triangle_attention_head_size: int = 32,
        num_triangle_attention_heads: int = 4,
        expansion: int = 2,
        dropout: float = 0.25,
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
            backend=backend,
        )
        self.hidden_norm = LayerNorm(hidden_size, backend=backend)
        self.activation = nn.ReLU()
        self.output_projection = nn.Linear(hidden_size, pair_size, bias=False)

    def forward(
        self,
        pair: Tensor,
        templates: Mol1TemplateFeatures,
        *,
        same_chain_mask: Tensor,
        pair_mask: Tensor | None = None,
    ) -> Tensor:
        r"""
        Return the released fixed-four normalized template pair update.

        Args:
            pair: Trunk pair representation with shape ``[..., N, N, C_pair]``.
            templates: Four padded template feature slots.
            same_chain_mask: Same-chain pair mask with shape ``[..., N, N]``.
            pair_mask: Optional valid-token pair mask with shape ``[..., N, N]``.

        Returns:
            Template update with the same shape as ``pair``.
        """
        templates = _project_mol1_templates(templates, pair_mask=pair_mask)

        projected_pair = self.pair_projection(self.pair_norm(pair))
        update = torch.zeros_like(projected_pair)
        # The released multichain mask applies only to geometry; residue one-hot and pair projections remain intact.
        geometry_mask = same_chain_mask.bool()
        if pair_mask is not None:
            geometry_mask = geometry_mask & pair_mask.bool()
        geometry_mask = geometry_mask.to(dtype=pair.dtype)
        num_template_slots = Mol1TemplateConfig.num_template_slots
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
        templates: Mol1TemplateFeatures,
        *,
        template_index: int,
        geometry_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        residue_type_ids = templates.residue_type_ids[..., template_index, :]
        residue_one_hot = F.one_hot(residue_type_ids, num_classes=self.num_classes).to(dtype=templates.distogram.dtype)
        geometry = torch.cat(
            (
                templates.distogram[..., template_index, :, :, :],
                templates.pseudo_beta_mask[..., template_index, :, :].unsqueeze(-1),
                templates.unit_vector[..., template_index, :, :, :],
                templates.backbone_frame_mask[..., template_index, :, :].unsqueeze(-1),
            ),
            dim=-1,
        )
        return geometry * geometry_mask.unsqueeze(-1), residue_one_hot


class Mol1PairformerStack(nn.Module):
    r"""Run the Mol-1 PairMixer and Pairformer stages at their configured pair widths."""

    def __init__(
        self,
        single_size: int,
        pair_size: int,
        config: Mol1TrunkConfig,
        *,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        mixer_size = config.pairmixer_pair_size if config.num_pairmixer_blocks else pair_size
        former_size = config.pairformer_pair_size if config.num_pairformer_blocks else mixer_size
        self.pairmixer_input_projection = (
            nn.Linear(pair_size, mixer_size, bias=False) if pair_size != mixer_size else nn.Identity()
        )
        self.pairmixer_stack = PairformerStack(
            num_blocks=config.num_pairmixer_blocks,
            single_size=single_size,
            pair_size=mixer_size,
            num_pair_attention_heads=config.num_pair_attention_heads,
            expansion=config.trunk_expansion,
            dropout=config.trunk_pair_dropout,
            checkpoint_group_size=config.checkpoint_group_size,
            block=Mol1PairmixerBlock,
            backend=backend,
        )
        self.pairformer_input_projection = (
            nn.Linear(mixer_size, former_size, bias=False) if mixer_size != former_size else nn.Identity()
        )
        self.pairformer_stack = PairformerStack(
            num_blocks=config.num_pairformer_blocks,
            single_size=single_size,
            pair_size=former_size,
            triangle_multiplication_hidden_size=former_size,
            triangle_attention_head_size=config.trunk_triangle_attention_head_size,
            num_triangle_attention_heads=config.num_trunk_triangle_attention_heads,
            num_pair_attention_heads=config.num_pair_attention_heads,
            expansion=config.trunk_expansion,
            dropout=config.trunk_pair_dropout,
            checkpoint_group_size=config.checkpoint_group_size,
            backend=backend,
        )
        self.output_projection = (
            nn.Linear(former_size, pair_size, bias=False) if former_size != pair_size else nn.Identity()
        )

    def forward(self, single: Tensor, pair: Tensor, pair_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        r"""Refine both representations and restore the resident pair width."""
        single, pair = self.pairmixer_stack(single, self.pairmixer_input_projection(pair), pair_mask=pair_mask)
        single, pair = self.pairformer_stack(single, self.pairformer_input_projection(pair), pair_mask=pair_mask)
        return single, self.output_projection(pair)


class Mol1PairmixerBlock(PairformerBlock):
    r"""Refine single and pair representations with the Mol-1 PairMixer block."""

    def build_pair_update(
        self,
        *,
        pair_size: int,
        triangle_multiplication_hidden_size: int,
        triangle_attention_head_size: int,
        num_triangle_attention_heads: int,
        expansion: int,
        dropout: float,
        ending_bias_pair_dims: tuple[int, int] = (-3, -2),
        backend: str = "auto",
    ) -> Mol1PairmixerUpdate:
        r"""Build the PairMixer pair update that runs before the single update."""
        return Mol1PairmixerUpdate(
            pair_size,
            expansion,
            dropout,
            ending_bias_pair_dims=ending_bias_pair_dims,
            backend=backend,
        )


class Mol1PairmixerUpdate(TrianglePairUpdateBlock):
    r"""Update pair representations with triangle multiplications and a transition."""

    def __init__(
        self,
        pair_size: int,
        expansion: int,
        dropout: float,
        *,
        ending_bias_pair_dims: tuple[int, int] = (-3, -2),
        backend: str = "auto",
    ) -> None:
        del ending_bias_pair_dims
        nn.Module.__init__(self)
        self.triangle_multiplication_outgoing = TriangleMultiplication(
            pair_size=pair_size, hidden_size=pair_size, direction="outgoing", backend=backend
        )
        self.triangle_multiplication_incoming = TriangleMultiplication(
            pair_size=pair_size, hidden_size=pair_size, direction="incoming", backend=backend
        )
        self.rowwise_dropout = StructuredDropout(dropout, broadcast_dims=-3)
        self.transition = Transition(pair_size, expansion=expansion, backend=backend)

    def triangle_update(self, pair: Tensor, pair_mask: Tensor | None = None) -> Tensor:
        r"""Apply the outgoing and incoming triangle multiplications."""
        pair = pair + self.rowwise_dropout(self.triangle_multiplication_outgoing(pair, pair_mask=pair_mask))
        return pair + self.rowwise_dropout(self.triangle_multiplication_incoming(pair, pair_mask=pair_mask))


class Mol1ConfidenceHead(ConfidenceHead):
    r"""
    Confidence head of the released Mol-1 model.

    Layer-normalizes the clamped single representation before the Pairformer stack, which adds a
    learned affine layer the shared head has no equivalent for, and supplies the Mol-1 pair
    embedder and pair projector.

    Args:
        token_feature_size: Width of the incoming per-token feature vector.
        single_size: Width of the single (token) representation.
        pair_size: Width of the pair representation.
        distance_bin_start: Lower edge of the representative-distance one-hot bins in Angstrom.
        distance_bin_end: Upper edge of the representative-distance one-hot bins in Angstrom.
        distance_bin_step: Width of each representative-distance bin in Angstrom.
        num_plddt_bins: Number of pLDDT bins.
        num_resolved_bins: Number of resolved-classification bins.
        max_atoms_per_token: Maximum atoms per token, sizing the per-offset weight tables.
        num_pae_bins: Number of predicted-aligned-error bins.
        num_pde_bins: Number of predicted-distance-error bins.
        single_max_abs: Optional clamp on the single representation before scoring.
        backend: Public backend request forwarded to the atom projector and the single norm.
    """

    def __init__(
        self,
        token_feature_size: int,
        single_size: int = 384,
        pair_size: int = 128,
        distance_bin_start: float = 3.25,
        distance_bin_end: float = 52.0,
        distance_bin_step: float = 1.25,
        num_plddt_bins: int = 50,
        num_resolved_bins: int = 2,
        max_atoms_per_token: int = 24,
        num_pae_bins: int = 64,
        num_pde_bins: int = 64,
        single_max_abs: float | None = 512.0,
        backend: str = "auto",
    ) -> None:
        super().__init__(
            token_feature_size=token_feature_size,
            single_size=single_size,
            pair_size=pair_size,
            distance_bin_start=distance_bin_start,
            distance_bin_end=distance_bin_end,
            distance_bin_step=distance_bin_step,
            num_plddt_bins=num_plddt_bins,
            num_resolved_bins=num_resolved_bins,
            max_atoms_per_token=max_atoms_per_token,
            num_pae_bins=num_pae_bins,
            num_pde_bins=num_pde_bins,
            single_max_abs=single_max_abs,
            backend=backend,
        )
        self.single_norm = LayerNorm(single_size, backend=backend)

    def build_pair_embedder(
        self,
        *,
        token_feature_size: int,
        pair_size: int,
        distance_bin_start: float,
        distance_bin_end: float,
        distance_bin_step: float,
    ) -> ConfidencePairEmbedder:
        r"""
        Returns:
            A [`Mol1ConfidencePairEmbedder`][ofoldx.models.mol1.model.Mol1ConfidencePairEmbedder].
        """
        return Mol1ConfidencePairEmbedder(
            token_feature_size=token_feature_size,
            pair_size=pair_size,
            distance_bin_start=distance_bin_start,
            distance_bin_end=distance_bin_end,
            distance_bin_step=distance_bin_step,
        )

    def build_pair_projector(
        self, *, pair_size: int, num_pae_bins: int, num_pde_bins: int, backend: str = "auto"
    ) -> PairConfidenceProjector:
        r"""
        Returns:
            A [`Mol1PairConfidenceProjector`][ofoldx.models.mol1.model.Mol1PairConfidenceProjector].
        """
        return Mol1PairConfidenceProjector(
            pair_size=pair_size,
            num_pae_bins=num_pae_bins,
            num_pde_bins=num_pde_bins,
            backend=backend,
        )

    def prepare_single(self, single: Tensor) -> Tensor:
        r"""
        Clamp the single representation, then layer-normalize it.

        Args:
            single: Trunk single representation.

        Returns:
            The clamped and normalized single representation.
        """
        return self.single_norm(super().prepare_single(single))


class Mol1ConfidencePairEmbedder(ConfidencePairEmbedder):
    r"""
    Confidence pair embedder of the released Mol-1 head.

    Adds a linear projection of the unbucketed representative-atom distance alongside the shared
    one-hot binned projection.
    """

    def __init__(
        self,
        token_feature_size: int,
        pair_size: int = 128,
        distance_bin_start: float = 3.25,
        distance_bin_end: float = 52.0,
        distance_bin_step: float = 1.25,
    ) -> None:
        super().__init__(
            token_feature_size=token_feature_size,
            pair_size=pair_size,
            distance_bin_start=distance_bin_start,
            distance_bin_end=distance_bin_end,
            distance_bin_step=distance_bin_step,
        )
        self.distance_projection = nn.Linear(1, pair_size, bias=False)

    def embed_distance(self, pair: Tensor, distance: Tensor) -> Tensor:
        r"""
        Add the one-hot binned distance projection, then the unbucketed distance projection.

        Args:
            pair: Pair state already carrying the left and right token projections.
            distance: Representative-atom distances in Angstrom, in ``float32``.

        Returns:
            The pair state with both distance contributions added.
        """
        pair = super().embed_distance(pair, distance)
        return pair + self.distance_projection(distance.unsqueeze(-1))


class Mol1PairConfidenceProjector(PairConfidenceProjector):
    r"""
    Pair confidence projector of the released Mol-1 head.

    Symmetrizes the pair representation before normalizing and projecting it into PDE logits,
    rather than projecting per ordered pair and symmetrizing the logits afterward.
    """

    def project_pde(self, pair: Tensor) -> Tensor:
        r"""
        Symmetrize the pair representation, then normalize and project it.

        Args:
            pair: Pair representation cast to the PDE projection dtype.

        Returns:
            PDE logits.
        """
        return self.pde_projection(self.pde_norm(pair + pair.transpose(-2, -3)))


def mol1_contact_probability(distogram_logits: Tensor) -> Tensor:
    r"""Decode the probability of distance below 8 Å."""
    return confidence_contact_probability(distogram_logits)


def mol1_confidence_summary(
    output: Mol1SamplingOutput,
    input: Mol1Input,
    *,
    contact_probability: Tensor | None = None,
    backend: str = "auto",
) -> dict[str, Tensor]:
    r"""
    Decode Mol-1 confidence predictions for one molecular assembly.

    Args:
        output: Raw predictions with an explicit sample axis.
        input: The corresponding processor output, with dense batch axis ``B = 1``.
        contact_probability: Optional contact probabilities already aligned to
            the output token axes, with shape ``(B, N, N)`` or
            ``(B, S, N, N)``. ``None`` decodes the shared distogram.
        backend: Operator provider.

    Returns:
        Named tensors for pLDDT, PAE, PDE, resolved and contact probabilities,
            global and chain confidence summaries, clashes, and ranking.
            Sample-dependent values retain the leading sample axis.
            Ranking is ``0.8 * ipTM + 0.2 * pTM - 100 * has_clash``.
            The ipTM term contributes zero for a single chain.

    Raises:
        ValueError: If either dense batch axis is not ``B = 1``, or an explicit
            contact probability has incompatible axes.
    """
    if not isinstance(output, Mol1SamplingOutput):
        output = Mol1SamplingOutput(**output)
    coordinates = project_model_coordinates(
        output.coordinates,
        input.atom_mask.to(torch.bool).unsqueeze(-2) & torch.ones_like(output.coordinates[..., 0], dtype=torch.bool),
        feature="Mol-1 confidence coordinates",
    )
    return confidence_summary(
        output,
        input,
        coordinates,
        contact_probability=contact_probability,
        backend=backend,
    )


def _gather_mol1_structure_target(
    target: Mol1StructureTarget,
    input: Mol1Input,
) -> tuple[Tensor, Tensor]:
    r"""Gather canonical structure truth onto the current model atom axis."""
    return gather_model_coordinates(
        target.coordinates,
        target.coordinate_mask,
        input.atom_index,
        input.atom_mask,
    )


def _project_mol1_templates(
    templates: Mol1TemplateFeatures, *, pair_mask: Tensor | None = None
) -> Mol1TemplateFeatures:
    r"""Exclude unavailable derived template payload before numerical lowering."""
    template = cast(Mol1TemplateFeatures, cast(TensorClass, templates).clone(recurse=False))
    pseudo_mask = template.pseudo_beta_mask.to(torch.bool)
    frame_mask = template.backbone_frame_mask.to(torch.bool)
    if pair_mask is not None:
        pseudo_mask = pseudo_mask & pair_mask.to(torch.bool).unsqueeze(-3)
        frame_mask = frame_mask & pair_mask.to(torch.bool).unsqueeze(-3)
    template.distogram = project_model_features(
        template.distogram,
        pseudo_mask[..., None],
        feature="Mol-1 template distogram",
    )
    template.unit_vector = project_model_features(
        template.unit_vector,
        frame_mask[..., None],
        feature="Mol-1 template vectors",
    )
    return template


@tensorclass
class Mol1TemplateFeatures:
    r"""
    Template features for Mol-1.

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


class Mol1TrunkOutput(NamedTuple):
    r"""Named representations returned by the Mol-1 recycling trunk."""

    token_embedding: Tensor
    single: Tensor
    pair: Tensor
    relative_features: RelativePositionBuckets


@tensorclass
class Mol1StructureTarget:
    r"""
    Canonical structure truth for Mol-1 training.

    ``B`` is batch size and ``A_system`` is the number of canonical system atoms.

    Attributes:
        coordinates: Canonical atom coordinates with shape ``(B, A_system, 3)`` in angstroms.
        coordinate_mask: Resolved-coordinate mask with shape ``(B, A_system)``.
        resolution: Experimental resolution with shape ``(B,)`` in angstroms.
        resolution_mask: Known-resolution mask with shape ``(B,)``.
    """

    coordinates: Tensor
    coordinate_mask: Tensor
    resolution: Tensor = field(metadata={"ragged_dims": ()})
    resolution_mask: Tensor = field(metadata={"ragged_dims": ()})


@tensorclass
class Mol1Input:
    r"""
    Input tensors for Mol-1.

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
        token_representative_atom_index: Representative atom index for each token with shape ``(B, N)``.
        frame_atom_index: Prepared reference-frame defining model atoms, with
            shape ``(B, N, 3)`` and ``-1`` for unavailable frame slots.
        frame_mask: Available, nondegenerate reference frames with shape ``(B, N)``.
        token_features: Token identity, MSA profile, and deletion mean with shape ``(B, N, 2 * len(TOKENS) + 1)``.
        reference_mask: Reference-coordinate validity mask with shape ``(B, A)``.
        reference_charges: Reference formal charges with shape ``(B, A, 1)``.
        token_bonds: Token-level bond adjacency with shape ``(B, N, N)``.
        msa_tokens: Canonical MSA classes with shape ``(B, M, N)``.
        msa_deletion_counts: Raw MSA deletion counts with shape ``(B, M, N)``.
        template_features: Four template slots for models with a template embedder. The processor pads these
            slots even when no template evidence is supplied. Models without a template embedder expect ``None``.
        atom_is_polymer: Whether each model atom belongs to a polymer instance, with shape ``(B, A)``.
        atom_index: Canonical atom index for each model atom with shape ``(B, A)``.
    """

    token_mask: Tensor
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
    frame_atom_index: Tensor
    frame_mask: Tensor
    token_features: Tensor
    reference_mask: Tensor
    reference_charges: Tensor
    token_bonds: Tensor = field(metadata={"ragged_dims": (0, 1)})
    msa_tokens: Tensor = field(metadata={"ragged_dims": (0, 1)})
    msa_deletion_counts: Tensor = field(metadata={"ragged_dims": (0, 1)})
    template_features: Mol1TemplateFeatures | None = field()
    atom_is_polymer: Tensor = field()
    atom_index: Tensor = field()


class Mol1SamplingOutput(TensorCollection):
    r"""
    Predictions from one Mol-1 denoising or sampling call.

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


class Mol1Output(Mol1SamplingOutput):
    r"""
    Predictions from one Mol-1 training denoising pass.

    Attributes:
        augmented_target_coordinates: Training targets after rigid augmentation,
            with shape ``(B, S, A, 3)`` in angstroms.
        noise_level: Training noise standard deviations with shape ``(B, S)`` in
            angstroms.
    """

    augmented_target_coordinates: Tensor
    noise_level: Tensor
