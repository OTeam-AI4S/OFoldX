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

r"""PyTorch AlphaFold 3 model."""

from __future__ import annotations

import copy
import operator
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import field, replace
from functools import partial
from typing import Any, NamedTuple, cast

import numpy as np
import torch
import torch.nn.functional as F
from multimolecule import graph
from numpy.typing import NDArray
from tensordict import TensorClass, tensorclass
from torch import Tensor, nn

from ...data.molecular import EntityType, MolecularSystem
from ...data.structure import Structure
from ...data.tokenization import TOKEN_INDEX, TOKENS, token_classes
from ...data.validation import pointer_to_index
from ...errors import RequestRef, StructureRef, fail
from ...metrics import plddt_from_logits, predicted_tm_score, tm_weight_from_pae
from ...modules.atom.encoders import (
    AtomConditioner,
    AtomPairEncoder,
    AtomToTokenEncoder,
    CoordinateAtomToTokenEncoder,
    TokenToAtomDecoder,
    TrunkToAtomConditioning,
)
from ...modules.atom.window import ClampedLocalAtomWindowing, LocalAtomGeometry
from ...modules.attention import PerBlockPairBiasProjection
from ...modules.backend import LayerNorm
from ...modules.backend import categorical_msa_projection as dispatch_categorical_msa_projection
from ...modules.backend import resolve_config_backend
from ...modules.backend.normalization import layer_norm_projection
from ...modules.compilation import HomogeneousBlockRegions
from ...modules.denoiser import DenoisingTokenRefiner
from ...modules.denoiser.coordinate import DenoisingConditioner
from ...modules.diffusion import (
    CoordinateDenoiseContext,
    CoordinateDenoiseFn,
    CoordinateDenoisingInput,
    CoordinateDenoisingOutput,
    CoordinateEdmSampler,
    EdmPreconditioner,
    EdmScheduler,
    HeunCoordinateEdmSampler,
    denoise_coordinates,
)
from ...modules.diffusion.sampling import draw_normal_like
from ...modules.embedding import (
    RelativePositionBuckets,
    RelativePositionEmbedder,
    generate_relative_position_features,
)
from ...modules.embedding.factorized import FactorizedPairLinear
from ...modules.functional import pair_mask_from_msa_mask, pair_mask_from_token_mask
from ...modules.head import ConfidenceHead, DistogramHead
from ...modules.msa import MsaUpdateBlock, PostProjectionOuterProductMean
from ...modules.pair import TrianglePairUpdateBlock, TrianglePairUpdateStack
from ...modules.pairformer import PairformerBlock, PairformerStack
from ...modules.transformer import AtomCrossAttentionTransformerEncoderBlock
from ...provenance import known
from ..base import Model
from ..processing import (
    batch_model_validation,
    gather_model_coordinates,
    project_model_categories,
    project_model_coordinates,
    project_model_counts,
    project_model_features,
    skip_model_validation,
)
from ..tensors import TensorCollection
from .config import AlphaFold3Config, AlphaFold3TrunkConfig


class AlphaFold3Model(Model):
    r"""
    Predict biomolecular complex structures with AlphaFold 3.

    Training ``forward`` accepts [`AlphaFold3Input`][] and [`AlphaFold3StructureTarget`][].
    It returns [`AlphaFold3Output`][] by default or [`CoordinateDenoisingOutput`][] for a diffusion-only
    objective.
    Explicit denoising and sampling return [`AlphaFold3SamplingOutput`][].
    [`AlphaFold3Pipeline`][ofoldx.models.alphafold3.AlphaFold3Pipeline] prepares inputs and
    decodes sampling tensors into public results.

    Args:
        config: Model architecture and inference configuration.

    Examples:
        Sample coordinates with a small untrained model and a locally defined molecule.

        >>> import torch
        >>> from ofoldx.chemistry import ComponentLibrary, Molecule, Recipe, build_system, read_smiles
        >>> from ofoldx.chemistry.definitions import artifact_columns
        >>> from ofoldx.data import Structure
        >>> from ofoldx.models.alphafold3 import AlphaFold3Config, AlphaFold3Model, AlphaFold3Processor
        >>> ligand = read_smiles("CO", component_id="LIG").component
        >>> library = ComponentLibrary(artifact_columns((ligand,)), provenance=None)
        >>> system, _, _ = build_system(Recipe({"ligand": Molecule(("LIG",))}, {"A": "ligand"}), library)
        >>> config = AlphaFold3Config(
        ...     single_size=16, pair_size=8, num_recycles=1,
        ...     template={"hidden_size": 8, "num_blocks": 1},
        ...     trunk={"num_pairformer_blocks": 1, "num_msa_stages": 1},
        ...     denoiser={"token_hidden_size": 16, "num_token_encoder_blocks": 1,
        ...               "num_token_encoder_attention_heads": 4, "num_atom_encoder_blocks": 1,
        ...               "num_atom_decoder_blocks": 1},
        ...     confidence={"num_pairformer_blocks": 1},
        ... )
        >>> model = AlphaFold3Model(config).eval().set_backend("eager")
        >>> prepared = AlphaFold3Processor.from_model(model).prepare_input(Structure.unobserved(system))
        >>> with torch.inference_mode():
        ...     output = model.sample(
        ...         prepared.features,
        ...         num_samples=1,
        ...         num_sampling_steps=1,
        ...         generator=torch.Generator().manual_seed(1016),
        ...     )
        >>> output.coordinates.shape
        torch.Size([1, 1, 2, 3])
    """

    config_class = AlphaFold3Config
    config: AlphaFold3Config

    def __init__(self, config: AlphaFold3Config | None = None) -> None:
        config = self.config_class() if config is None else config
        super().__init__(config)
        self.input_embeddings = AlphaFold3InputEmbeddings(
            single_size=config.single_size,
            atom_feature_size=config.atom_feature_size,
            atom_hidden_size=config.input_embeddings.atom_hidden_size,
            atom_pair_hidden_size=config.input_embeddings.atom_pair_hidden_size,
            num_atom_encoder_blocks=config.input_embeddings.num_atom_encoder_blocks,
            num_atom_encoder_attention_heads=config.input_embeddings.num_atom_encoder_attention_heads,
            num_query_atoms=config.input_embeddings.num_query_atoms,
            num_key_atoms=config.input_embeddings.num_key_atoms,
        )
        self.single_init_projection = nn.Linear(config.token_embedding_size, config.single_size, bias=False)
        self.pair_left_projection = nn.Linear(config.token_embedding_size, config.pair_size, bias=False)
        self.pair_right_projection = nn.Linear(config.token_embedding_size, config.pair_size, bias=False)
        self.relative_position_embedder = RelativePositionEmbedder(config.relative_position_size, config.pair_size)
        self.token_bond_projection = nn.Linear(1, config.pair_size, bias=False)
        self.pair_recycle_norm = LayerNorm(config.pair_size)
        self.pair_recycle_projection = nn.Linear(config.pair_size, config.pair_size, bias=False)
        self.template_embedder = AlphaFold3TemplateEmbedder(
            pair_size=config.pair_size,
            hidden_size=config.template.hidden_size,
            num_blocks=config.template.num_blocks,
            num_distogram_bins=config.template.num_distogram_bins,
            triangle_attention_head_size=config.template.triangle_attention_head_size,
            num_triangle_attention_heads=config.template.num_triangle_attention_heads,
            expansion=config.template.expansion,
        )
        self.msa_trunk = AlphaFold3MsaTrunk(
            msa_size=config.trunk.msa_size,
            pair_size=config.pair_size,
            token_feature_size=config.token_embedding_size,
            num_stages=config.trunk.num_msa_stages,
            outer_product_hidden_size=config.trunk.msa_outer_product_hidden_size,
            num_msa_attention_heads=config.trunk.num_msa_attention_heads,
            triangle_multiplication_hidden_size=config.trunk.msa_triangle_multiplication_hidden_size,
            triangle_attention_head_size=config.trunk.msa_triangle_attention_head_size,
            num_triangle_attention_heads=config.trunk.num_msa_triangle_attention_heads,
            expansion=config.trunk.msa_expansion,
            msa_dropout=config.trunk.msa_dropout,
            pair_dropout=config.trunk.msa_pair_dropout,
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
            block=partial(PairformerBlock, ending_bias_pair_dims=(-2, -3)),
        )
        self.coordinate_denoiser = AlphaFold3CoordinateDenoiser(
            num_encoder_blocks=config.denoiser.num_token_encoder_blocks,
            num_encoder_attention_heads=config.denoiser.num_token_encoder_attention_heads,
            sigma_data=config.denoiser.sigma_data,
            atom_hidden_size=config.denoiser.atom_hidden_size,
            atom_pair_hidden_size=config.denoiser.atom_pair_hidden_size,
            token_hidden_size=config.denoiser.token_hidden_size,
            single_size=config.single_size,
            pair_size=config.pair_size,
            token_feature_size=config.token_embedding_size,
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
            block=partial(PairformerBlock, ending_bias_pair_dims=(-2, -3)),
        )
        self.distogram_head = DistogramHead(config.pair_size, config.distogram.num_bins, bias=False)
        self.post_init()

    def initialize_parameters(self) -> None:
        r"""Zero-initialize recycling and confidence projections."""
        nn.init.zeros_(self.pair_recycle_projection.weight)
        nn.init.zeros_(self.single_recycle_projection.weight)
        nn.init.zeros_(self.confidence_head.pair_projector.pae_projection.weight)
        nn.init.zeros_(self.confidence_head.pair_projector.pde_projection.weight)

    def forward(
        self,
        input: AlphaFold3Input,
        target: AlphaFold3StructureTarget,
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
    ) -> AlphaFold3Output | CoordinateDenoisingOutput:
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
            generator: Optional generator for MSA realization, rigid augmentation,
                noise levels, and Gaussian coordinate noise.

        Returns:
            The complete [`AlphaFold3Output`][] by default. When
                ``compute_auxiliary_heads=False``, only the denoised coordinates,
                augmented targets, and noise levels required by a diffusion objective
                are returned.

        Raises:
            InvalidRequestError: If ``num_samples`` or ``num_recycles`` is not positive.
            ValueError: If ``sample_chunk_size`` is not positive.
        """
        input = _normalize_alphafold3_input(
            input,
            dtype=self.input_embeddings.atom_conditioner.atom_feature_projection.weight.dtype,
            max_atoms_per_token=self.confidence_head.atom_projector.plddt_weight.shape[0],
        )
        num_samples = operator.index(num_samples)
        if num_samples < 1:
            fail("value_invalid", RequestRef("num_samples", str(num_samples)))
        num_recycles = self.config.num_recycles if num_recycles is None else num_recycles
        if num_recycles < 1:
            fail("value_invalid", RequestRef("num_recycles", str(num_recycles)))

        representations = self._run_trunk(input, num_recycles=num_recycles, generator=generator)

        denoiser_dtype = self.coordinate_denoiser.atom_conditioner.atom_feature_projection.weight.dtype
        target_coordinates, target_mask = _gather_alphafold3_structure_target(target, input)
        target_coordinates = project_model_coordinates(
            target_coordinates, target_mask, dtype=denoiser_dtype, feature="AlphaFold3 training target"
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
        return AlphaFold3Output(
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
        input: AlphaFold3Input,
        *,
        noisy_coordinates: Tensor,
        noise_level: Tensor,
        num_recycles: int | None = None,
        use_conditioning: bool = True,
        generator: torch.Generator | None = None,
    ) -> AlphaFold3SamplingOutput:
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
            [`AlphaFold3SamplingOutput`][] with coordinates denoised at the supplied noise levels,
                final trunk representations, distogram logits, and confidence logits.

        Raises:
            InvalidRequestError: If ``num_recycles`` is not positive.
        """
        input = _normalize_alphafold3_input(
            input,
            dtype=self.input_embeddings.atom_conditioner.atom_feature_projection.weight.dtype,
            max_atoms_per_token=self.confidence_head.atom_projector.plddt_weight.shape[0],
        )
        num_recycles = self.config.num_recycles if num_recycles is None else num_recycles
        if num_recycles < 1:
            fail("value_invalid", RequestRef("num_recycles", str(num_recycles)))

        with skip_model_validation():
            representations = self._run_trunk(input, num_recycles=num_recycles, generator=generator)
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
        input: AlphaFold3Input,
        *,
        num_samples: int | None = 5,
        num_recycles: int | None = None,
        num_sampling_steps: int | None = None,
        sample_chunk_size: int | None = None,
        churn_rate: float | None = None,
        noise_scale: float | None = None,
        step_scale: float | None = None,
        generator: torch.Generator | None = None,
    ) -> AlphaFold3SamplingOutput:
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
            generator: Optional generator for MSA realization, initial coordinates,
                stochastic churn, and per-step rigid augmentations.

        Returns:
            [`AlphaFold3SamplingOutput`][] with sampled coordinates, final trunk representations,
                distogram logits, and confidence logits.

        Raises:
            InvalidRequestError: If a sampling count is not positive.
        """
        input = _normalize_alphafold3_input(
            input,
            dtype=self.input_embeddings.atom_conditioner.atom_feature_projection.weight.dtype,
            max_atoms_per_token=self.confidence_head.atom_projector.plddt_weight.shape[0],
        )
        num_samples = 5 if num_samples is None else operator.index(num_samples)
        if num_samples < 1:
            fail("value_invalid", RequestRef("num_samples", str(num_samples)))
        num_recycles = self.config.num_recycles if num_recycles is None else num_recycles
        if num_recycles < 1:
            fail("value_invalid", RequestRef("num_recycles", str(num_recycles)))
        num_sampling_steps = (
            self.config.sampler.num_sampling_steps if num_sampling_steps is None else num_sampling_steps
        )
        if num_sampling_steps < 1:
            fail("value_invalid", RequestRef("num_sampling_steps", str(num_sampling_steps)))

        with skip_model_validation():
            representations = self._run_trunk(input, num_recycles=num_recycles, generator=generator)
            with torch.autocast(device_type=input.reference_positions.device.type, enabled=False):
                denoise_context = self._denoise_context(input, representations)
                coordinates = self.coordinate_sampler(
                    self.coordinate_denoiser.prepare(denoise_context),
                    context=denoise_context,
                    num_samples=num_samples,
                    num_sampling_steps=num_sampling_steps,
                    sample_chunk_size=sample_chunk_size,
                    churn_rate=churn_rate,
                    noise_scale=noise_scale,
                    step_scale=step_scale,
                    generator=generator,
                )
            return self._assemble_output(input, representations, coordinates)

    def _assemble_output(
        self,
        input: AlphaFold3Input,
        representations: AlphaFold3TrunkOutput,
        coordinates: Tensor,
    ) -> AlphaFold3SamplingOutput:
        r"""Compute distogram and confidence predictions from trunk representations and coordinates."""
        token_embedding = representations.token_embedding
        single = representations.single
        pair = representations.pair
        pair_mask = pair_mask_from_token_mask(input.token_mask, backend=self.backend)
        confidence_dtype = self.confidence_head.pair_embedder.pair_left_projection.weight.dtype
        readout_dtype = self.confidence_head.atom_projector.plddt_weight.dtype
        autocast_active = confidence_dtype != torch.float64 and torch.is_autocast_enabled(single.device.type)
        mixed_confidence = (
            not autocast_active
            and confidence_dtype in (torch.bfloat16, torch.float16)
            and confidence_dtype != readout_dtype
        )

        def _run_confidence_pairformer(
            sample_single: Tensor, sample_pair: Tensor, *, pair_mask: Tensor | None = None
        ) -> tuple[Tensor, Tensor]:
            with torch.autocast(device_type=sample_single.device.type, dtype=confidence_dtype, enabled=True):
                sample_single, sample_pair = self.confidence_pairformer_stack(
                    sample_single, sample_pair, pair_mask=pair_mask
                )
            return sample_single.to(dtype=readout_dtype), sample_pair.to(dtype=readout_dtype)

        pairformer_stack = _run_confidence_pairformer if mixed_confidence else self.confidence_pairformer_stack
        plddt_logits, pae_logits, pde_logits, resolved_logits = self.confidence_head(
            single if autocast_active else single.to(dtype=confidence_dtype),
            pair=pair if autocast_active else pair.to(dtype=confidence_dtype),
            token_embedding=token_embedding if autocast_active else token_embedding.to(dtype=confidence_dtype),
            predicted_coordinates=coordinates,
            token_representative_atom_index=input.token_representative_atom_index,
            atom_to_token=input.atom_to_token,
            atom_token_index=input.atom_token_index,
            pairformer_stack=pairformer_stack,
            pair_mask=pair_mask,
        )
        distogram_pair = pair if autocast_active else pair.to(dtype=self.distogram_head.projection.weight.dtype)
        distogram_logits = self.distogram_head(distogram_pair)
        return AlphaFold3SamplingOutput(
            single=single,
            pair=pair,
            coordinates=coordinates,
            distogram_logits=distogram_logits,
            plddt_logits=plddt_logits,
            pae_logits=pae_logits,
            pde_logits=pde_logits,
            resolved_logits=resolved_logits,
            batch_size=[single.shape[0]],
        )

    def _denoise_context(
        self,
        input: AlphaFold3Input,
        representations: AlphaFold3TrunkOutput,
        *,
        use_conditioning: bool = True,
    ) -> CoordinateDenoiseContext:
        r"""Assemble conditioning shared by ``forward``, ``denoise``, and ``sample``."""
        denoiser_dtype = self.coordinate_denoiser.atom_conditioner.atom_feature_projection.weight.dtype
        single = representations.single.to(dtype=denoiser_dtype)
        pair = representations.pair.to(dtype=denoiser_dtype)
        token_embedding = representations.token_embedding.to(dtype=denoiser_dtype)
        relative_features = (
            replace(representations.relative_features, dtype=denoiser_dtype)
            if representations.relative_features.dtype != denoiser_dtype
            else representations.relative_features
        )
        conditioning_single = single if use_conditioning else 0 * single
        conditioning_pair = pair if use_conditioning else 0 * pair
        return CoordinateDenoiseContext(
            atom_features=input.atom_features,
            atom_to_token=input.atom_to_token,
            reference_positions=input.reference_positions,
            reference_charges=input.reference_charges,
            reference_mask=input.reference_mask,
            atom_mask=input.atom_mask,
            token_embedding=token_embedding,
            single=single,
            conditioning_single=conditioning_single,
            conditioning_pair=conditioning_pair,
            relative_features=relative_features,
            local_geometry=self.coordinate_denoiser.windowing(
                input.reference_positions,
                input.reference_space_id,
                input.atom_mask,
                input.reference_mask,
            ),
        )

    def _run_trunk(
        self,
        input: AlphaFold3Input,
        *,
        num_recycles: int,
        generator: torch.Generator | None,
    ) -> AlphaFold3TrunkOutput:
        r"""Embed the inputs and run the recycling trunk."""
        trunk_dtype = self.single_init_projection.weight.dtype
        norm_dtype = self.pair_recycle_norm.weight.dtype
        mixed_trunk = trunk_dtype in (torch.bfloat16, torch.float16) and trunk_dtype != norm_dtype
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
        device_type = token_embedding.device.type
        autocast_active = trunk_dtype != torch.float64 and torch.is_autocast_enabled(device_type)
        if not autocast_active:
            token_embedding = token_embedding.to(dtype=trunk_dtype)
        use_mixed_trunk = mixed_trunk and not autocast_active
        trunk_context = torch.autocast(device_type=device_type, dtype=trunk_dtype) if use_mixed_trunk else nullcontext()
        with trunk_context:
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
            single, pair = self._run_recycling(
                input,
                token_embedding,
                single_init,
                pair_init,
                pair_mask,
                num_recycles=num_recycles,
                generator=generator,
            )
        if use_mixed_trunk:
            single = single.to(dtype=norm_dtype)
            pair = pair.to(dtype=norm_dtype)
        return AlphaFold3TrunkOutput(
            token_embedding=token_embedding,
            single=single,
            pair=pair,
            relative_features=relative_features,
        )

    def _run_recycling(
        self,
        input: AlphaFold3Input,
        token_embedding: Tensor,
        single_init: Tensor,
        pair_init: Tensor,
        pair_mask: Tensor,
        *,
        num_recycles: int,
        generator: torch.Generator | None,
    ) -> tuple[Tensor, Tensor]:
        r"""Run recycling with gradients on the final pass."""
        template_features = input.template_features
        if template_features is not None:
            same_chain_mask = input.chain_index[..., :, None] == input.chain_index[..., None, :]
            template_mask = template_features.template_mask
            optional_features = {} if template_mask is None else {"template_mask": template_mask}
            template_features = AlphaFold3TemplateFeatures(
                distogram=template_features.distogram.to(dtype=pair_init.dtype),
                pseudo_beta_mask=template_features.pseudo_beta_mask.to(dtype=pair_init.dtype),
                residue_type_ids=template_features.residue_type_ids,
                unit_vector=template_features.unit_vector.to(dtype=pair_init.dtype),
                backbone_frame_mask=template_features.backbone_frame_mask.to(dtype=pair_init.dtype),
                batch_size=[template_features.distogram.shape[0]],
                **optional_features,
            )
        msa_tokens = input.msa_tokens
        msa_deletion_counts = input.msa_deletion_counts
        msa_mask = input.msa_mask

        single = torch.zeros_like(single_init)
        pair = torch.zeros_like(pair_init)
        grad_enabled = torch.is_grad_enabled()
        for cycle in range(num_recycles):
            last_recycle = cycle + 1 == num_recycles
            with torch.set_grad_enabled(grad_enabled and last_recycle):
                pair = pair_init + layer_norm_projection(
                    pair.to(dtype=pair_init.dtype), norm=self.pair_recycle_norm, projection=self.pair_recycle_projection
                )
                if template_features is not None:
                    pair = pair + self.template_embedder(
                        pair,
                        template_features,
                        same_chain_mask=same_chain_mask,
                        pair_mask=pair_mask,
                    )
                realized_msa_tokens, realized_deletion_counts, realized_msa_mask = _realize_alphafold3_msa(
                    msa_tokens,
                    msa_deletion_counts,
                    msa_mask,
                    max_depth=self.config.msa_max_depth,
                    generator=generator,
                )
                work_dtype = torch.promote_types(pair_init.dtype, torch.float32)
                if realized_deletion_counts.dtype == torch.float64 and work_dtype != torch.float64:
                    counts = realized_deletion_counts.clamp_max(1e7).to(work_dtype)
                else:
                    counts = realized_deletion_counts.to(work_dtype)
                realized_msa_continuous_features = torch.stack(
                    (
                        (realized_deletion_counts > 0).to(pair_init.dtype),
                        (torch.atan(counts / 3.0) * (2.0 / torch.pi)).to(pair_init.dtype),
                    ),
                    dim=-1,
                )
                _, pair = self.msa_trunk(
                    realized_msa_tokens,
                    realized_msa_continuous_features,
                    pair,
                    token_embedding,
                    msa_mask=realized_msa_mask,
                    pair_mask=pair_mask,
                )
                single = single_init + layer_norm_projection(
                    single.to(dtype=single_init.dtype),
                    norm=self.single_recycle_norm,
                    projection=self.single_recycle_projection,
                )
                single, pair = self.pairformer_stack(single, pair, pair_mask=pair_mask)
        return single, pair

    def _initial_pair(
        self,
        token_embedding: Tensor,
        input: AlphaFold3Input,
        relative_features: RelativePositionBuckets,
        pair_mask: Tensor,
    ) -> Tensor:
        r"""Build the initial masked pair representation from single, relative-position, and bond features."""
        left = self.pair_left_projection(token_embedding).unsqueeze(-2)
        right = self.pair_right_projection(token_embedding).unsqueeze(-3)
        token_bonds = input.token_bonds.to(device=token_embedding.device, dtype=token_embedding.dtype)
        pair = left + right
        pair = pair + self.relative_position_embedder(relative_features)
        pair = pair + self.token_bond_projection(token_bonds.unsqueeze(-1))
        return pair * pair_mask.unsqueeze(-1).to(dtype=pair.dtype)


class AlphaFold3InputEmbeddings(nn.Module):
    r"""Build token input embeddings for AlphaFold 3."""

    def __init__(
        self,
        single_size: int = 384,
        atom_feature_size: int = AlphaFold3Config.atom_features.size,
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
        self.windowing = ClampedLocalAtomWindowing(num_query_atoms, num_key_atoms)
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
        atom_dtype = self.atom_conditioner.atom_feature_projection.weight.dtype
        reference_positions = project_model_coordinates(
            reference_positions,
            reference_mask.to(torch.bool) & atom_mask.to(torch.bool),
            dtype=atom_dtype,
            feature="AlphaFold3 embedding references",
        )
        atom_features = project_model_features(
            atom_features,
            atom_mask.to(torch.bool)[..., None],
            dtype=atom_dtype,
            feature="AlphaFold3 embedding atom features",
        )
        reference_charges = project_model_features(
            reference_charges,
            atom_mask.to(torch.bool)[..., None],
            dtype=atom_dtype,
            feature="AlphaFold3 embedding charges",
        )
        token_features = project_model_features(
            token_features,
            (
                torch.ones_like(token_features[..., 0], dtype=torch.bool)
                if token_mask is None
                else token_mask.to(torch.bool)
            )[..., None],
            dtype=atom_dtype,
            feature="AlphaFold3 token features",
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


class AlphaFold3TemplateEmbedder(nn.Module):
    r"""
    Embed AlphaFold 3 template-derived pair features into the trunk pair representation.

    Args:
        pair_size: Width of the trunk pair representation this update is added into.
        hidden_size: Width of the internal template pair channel.
        num_blocks: Number of pair-only triangle update blocks; ``0`` disables the embedder.
        vocab_size: Residue-type vocabulary size (one block per side of the pair).
        num_distogram_bins: Number of distogram bins in the packed template features.
        triangle_attention_head_size: Per-head width of template triangle attention.
        num_triangle_attention_heads: Number of template triangle-attention heads.
        expansion: Transition expansion factor inside each triangle update block.
        backend: Backend selector forwarded to the triangle update blocks.
    """

    def __init__(
        self,
        pair_size: int = 128,
        hidden_size: int = 64,
        num_blocks: int = 0,
        vocab_size: int = len(TOKENS),
        num_distogram_bins: int = 39,
        triangle_attention_head_size: int = 32,
        num_triangle_attention_heads: int = 4,
        expansion: int = 2,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.num_blocks = num_blocks
        self.vocab_size = vocab_size
        self.pair_norm = LayerNorm(pair_size, backend=backend)
        self.pair_projection = nn.Linear(pair_size, hidden_size, bias=False)
        self.template_projection = FactorizedPairLinear(
            pair_size=num_distogram_bins + 5,
            token_size=vocab_size,
            output_size=hidden_size,
            pair_prefix_size=num_distogram_bins + 1,
            bias=False,
            backend=backend,
        )
        self.pair_update_stack = TrianglePairUpdateStack(
            dropout=0.0,
            block=partial(TrianglePairUpdateBlock, ending_bias_pair_dims=(-2, -3)),
            num_blocks=num_blocks,
            pair_size=hidden_size,
            triangle_multiplication_hidden_size=hidden_size,
            triangle_attention_head_size=triangle_attention_head_size,
            num_triangle_attention_heads=num_triangle_attention_heads,
            expansion=expansion,
            backend=backend,
        )
        self.hidden_norm = LayerNorm(hidden_size, backend=backend)
        self.activation = nn.ReLU()
        self.output_projection = nn.Linear(hidden_size, pair_size, bias=False)

    def forward(
        self,
        pair: Tensor,
        templates: AlphaFold3TemplateFeatures,
        *,
        same_chain_mask: Tensor,
        pair_mask: Tensor | None = None,
    ) -> Tensor:
        r"""
        Return template pair updates for an input pair representation.

        Args:
            pair: ``[..., N_token, N_token, pair_size]`` trunk pair representation.
            templates: Pre-packed AlphaFold 3 template features.
            same_chain_mask: Architectural same-target-instance pair restriction.
            pair_mask: Optional ``[..., N_token, N_token]`` pair validity mask forwarded to the
                triangle update blocks.

        Returns:
            ``[..., N_token, N_token, pair_size]`` template pair update. The
                update is zero when ``num_blocks == 0`` or the template count is zero.
        """
        templates = _project_alphafold3_templates(
            templates, dtype=pair.dtype, pair_mask=pair_mask, vocab_size=self.vocab_size
        )

        if self.num_blocks == 0 or templates.distogram.shape[-4] == 0:
            return pair.new_zeros(pair.shape)

        projected_pair = layer_norm_projection(pair, norm=self.pair_norm, projection=self.pair_projection)
        geometry_mask = same_chain_mask.bool()
        if pair_mask is not None:
            geometry_mask = geometry_mask & pair_mask.bool()
        template_updates = []
        for template_index in range(templates.distogram.shape[-4]):
            template_pair = self._single_template_update(
                projected_pair,
                templates=templates,
                template_index=template_index,
                pair_mask=pair_mask,
                geometry_mask=geometry_mask,
            )
            if templates.template_mask is not None:
                mask = templates.template_mask[..., template_index].to(
                    device=template_pair.device,
                    dtype=template_pair.dtype,
                )
                template_pair = template_pair * mask.reshape(*mask.shape, 1, 1, 1)
            template_updates.append(template_pair)

        update = torch.stack(template_updates, dim=-4).mean(dim=-4)
        return self.output_projection(self.activation(update))

    def _single_template_update(
        self,
        projected_pair: Tensor,
        *,
        templates: AlphaFold3TemplateFeatures,
        template_index: int,
        pair_mask: Tensor | None,
        geometry_mask: Tensor,
    ) -> Tensor:
        r"""Embed and refine one AlphaFold 3 template in the hidden pair channel."""
        geom, residue_one_hot = self._pack_features(templates, template_index)
        geom = geom.masked_fill(~geometry_mask.unsqueeze(-1), 0)
        template_pair = projected_pair + self.template_projection(geom, residue_one_hot)
        template_pair = self.pair_update_stack(template_pair, pair_mask=pair_mask)
        return self.hidden_norm(template_pair)

    def _pack_features(self, templates: AlphaFold3TemplateFeatures, template_index: int) -> tuple[Tensor, Tensor]:
        r"""Return geometric pair features and residue one-hot features for one template."""
        expected_residue_shape = templates.distogram.shape[:-2]
        if templates.residue_type_ids.shape != expected_residue_shape:
            fail("value_invalid", RequestRef("residue_type_ids", str(tuple(templates.residue_type_ids.shape))))
        residue_type_ids = templates.residue_type_ids[..., template_index, :]
        residue_one_hot = F.one_hot(residue_type_ids, num_classes=self.vocab_size).to(dtype=templates.distogram.dtype)

        geom = torch.cat(
            [
                templates.distogram[..., template_index, :, :, :],
                templates.pseudo_beta_mask[..., template_index, :, :].unsqueeze(-1),
                templates.unit_vector[..., template_index, :, :, :],
                templates.backbone_frame_mask[..., template_index, :, :].unsqueeze(-1),
            ],
            dim=-1,
        )
        return geom, residue_one_hot


class AlphaFold3MsaTrunk(HomogeneousBlockRegions, nn.Module):
    r"""
    AlphaFold 3 MSA trunk with homogeneous family-owned joint blocks and a final pair-only update.

    ``num_stages`` counts both the joint MSA/pair blocks and the distinct final pair-only stage.
    AlphaFold 3 runs no structured dropout and refines the pair with its own ending-node
    triangle-bias equation.
    """

    def __init__(
        self,
        msa_size: int = AlphaFold3TrunkConfig.msa_size,
        pair_size: int = 128,
        token_feature_size: int | None = None,
        num_stages: int = AlphaFold3TrunkConfig.num_msa_stages,
        outer_product_hidden_size: int = AlphaFold3TrunkConfig.msa_outer_product_hidden_size,
        num_msa_attention_heads: int = AlphaFold3TrunkConfig.num_msa_attention_heads,
        triangle_multiplication_hidden_size: int = AlphaFold3TrunkConfig.msa_triangle_multiplication_hidden_size,
        triangle_attention_head_size: int = AlphaFold3TrunkConfig.msa_triangle_attention_head_size,
        num_triangle_attention_heads: int = AlphaFold3TrunkConfig.num_msa_triangle_attention_heads,
        expansion: int = AlphaFold3TrunkConfig.msa_expansion,
        msa_dropout: float = AlphaFold3TrunkConfig.msa_dropout,
        pair_dropout: float = AlphaFold3TrunkConfig.msa_pair_dropout,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.msa_projection = nn.Linear(len(TOKENS) + 2, msa_size, bias=False)
        self.backend = resolve_config_backend(backend)
        token_feature_size = (
            AlphaFold3Config().token_embedding_size if token_feature_size is None else token_feature_size
        )
        self.token_projection = nn.Linear(token_feature_size, msa_size, bias=False)
        self.num_stages = num_stages
        self.gradient_checkpointing = False
        self.blocks = nn.ModuleList(
            AlphaFold3MsaPairBlock(
                msa_size=msa_size,
                pair_size=pair_size,
                outer_product_hidden_size=outer_product_hidden_size,
                num_msa_attention_heads=num_msa_attention_heads,
                triangle_multiplication_hidden_size=triangle_multiplication_hidden_size,
                triangle_attention_head_size=triangle_attention_head_size,
                num_triangle_attention_heads=num_triangle_attention_heads,
                expansion=expansion,
                msa_dropout=msa_dropout,
                pair_dropout=pair_dropout,
                backend=backend,
            )
            for _ in range(num_stages - 1)
        )
        self.final_pair_update = (
            AlphaFold3FinalMsaPairUpdate(
                msa_size=msa_size,
                pair_size=pair_size,
                outer_product_hidden_size=outer_product_hidden_size,
                triangle_multiplication_hidden_size=triangle_multiplication_hidden_size,
                triangle_attention_head_size=triangle_attention_head_size,
                num_triangle_attention_heads=num_triangle_attention_heads,
                expansion=expansion,
                pair_dropout=pair_dropout,
                backend=backend,
            )
            if num_stages
            else None
        )

    _gradient_checkpointing_func: Callable[..., tuple[Tensor, Tensor]]

    def forward(
        self,
        msa_tokens: Tensor,
        msa_continuous_features: Tensor,
        pair: Tensor,
        token_embedding: Tensor | None = None,
        *,
        msa_mask: Tensor | None = None,
        pair_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        available = torch.ones_like(msa_tokens, dtype=torch.bool) if msa_mask is None else msa_mask.bool()
        msa_tokens = project_model_categories(
            msa_tokens, available, num_classes=self.msa_projection.in_features - 2, feature="AlphaFold3 MSA tokens"
        )
        msa_continuous_features = project_model_features(
            msa_continuous_features, available[..., None], dtype=pair.dtype, feature="AlphaFold3 MSA features"
        )
        msa = dispatch_categorical_msa_projection(
            msa_tokens,
            msa_continuous_features,
            self.msa_projection.weight,
            backend=self.backend,
        )
        if token_embedding is not None:
            msa = msa + self.token_projection(token_embedding).unsqueeze(-3)
        if pair_mask is None and msa_mask is not None:
            pair_mask = pair_mask_from_msa_mask(msa_mask, backend=self.backend)
        msa_key_mask = _msa_attention_key_mask(msa_mask, pair) if self.blocks else None
        for block in self.blocks:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                msa, pair = self._gradient_checkpointing_func(
                    block.__call__,
                    msa,
                    pair,
                    msa_mask=msa_mask,
                    pair_mask=pair_mask,
                    msa_key_mask=msa_key_mask,
                )
            else:
                msa, pair = block(msa, pair, msa_mask=msa_mask, pair_mask=pair_mask, msa_key_mask=msa_key_mask)
        if self.final_pair_update is not None:
            pair = self.final_pair_update(msa, pair, msa_mask=msa_mask, pair_mask=pair_mask)
        return msa, pair


class AlphaFold3MsaPairBlock(nn.Module):
    r"""
    Joint AlphaFold 3 MSA/pair block with the family-owned triangle-bias equation.

    Uses the joint outer-product/MSA/pair residual order with dropout-free
    AlphaFold 3 updates. Every MSA query attends over the keys covered by at
    least one sampled MSA row. Triangle updates use the token-pair mask.
    """

    def __init__(
        self,
        msa_size: int = AlphaFold3TrunkConfig.msa_size,
        pair_size: int = 128,
        outer_product_hidden_size: int = AlphaFold3TrunkConfig.msa_outer_product_hidden_size,
        num_msa_attention_heads: int = AlphaFold3TrunkConfig.num_msa_attention_heads,
        triangle_multiplication_hidden_size: int = AlphaFold3TrunkConfig.msa_triangle_multiplication_hidden_size,
        triangle_attention_head_size: int = AlphaFold3TrunkConfig.msa_triangle_attention_head_size,
        num_triangle_attention_heads: int = AlphaFold3TrunkConfig.num_msa_triangle_attention_heads,
        expansion: int = AlphaFold3TrunkConfig.msa_expansion,
        msa_dropout: float = AlphaFold3TrunkConfig.msa_dropout,
        pair_dropout: float = AlphaFold3TrunkConfig.msa_pair_dropout,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.outer_product_mean = PostProjectionOuterProductMean(
            msa_size=msa_size,
            hidden_size=outer_product_hidden_size,
            pair_size=pair_size,
            backend=backend,
        )
        self.msa_update = MsaUpdateBlock(
            msa_size=msa_size,
            pair_size=pair_size,
            num_attention_heads=num_msa_attention_heads,
            expansion=expansion,
            dropout=msa_dropout,
            mask_mode="add",
            mask_value=-1e9,
            mask_in_projection_dtype=True,
            backend=backend,
        )
        self.triangle_pair_update = TrianglePairUpdateBlock(
            dropout=pair_dropout,
            ending_bias_pair_dims=(-2, -3),
            pair_size=pair_size,
            triangle_multiplication_hidden_size=triangle_multiplication_hidden_size,
            triangle_attention_head_size=triangle_attention_head_size,
            num_triangle_attention_heads=num_triangle_attention_heads,
            expansion=expansion,
            backend=backend,
        )

    def forward(
        self,
        msa: Tensor,
        pair: Tensor,
        *,
        msa_mask: Tensor | None = None,
        pair_mask: Tensor | None = None,
        msa_key_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        if msa_key_mask is None:
            msa_key_mask = _msa_attention_key_mask(msa_mask, pair)
        pair = pair + self.outer_product_mean(msa, msa_mask=msa_mask)
        msa = self.msa_update(msa, pair, pair_mask=msa_key_mask)
        return msa, self.triangle_pair_update(pair, pair_mask=pair_mask)


class AlphaFold3FinalMsaPairUpdate(nn.Module):
    r"""
    Final AlphaFold 3 MSA-stage update that refines only the pair representation.

    Uses outer-product mean followed by the dropout-free AlphaFold 3 pair update.
    """

    def __init__(
        self,
        msa_size: int = AlphaFold3TrunkConfig.msa_size,
        pair_size: int = 128,
        outer_product_hidden_size: int = AlphaFold3TrunkConfig.msa_outer_product_hidden_size,
        triangle_multiplication_hidden_size: int = AlphaFold3TrunkConfig.msa_triangle_multiplication_hidden_size,
        triangle_attention_head_size: int = AlphaFold3TrunkConfig.msa_triangle_attention_head_size,
        num_triangle_attention_heads: int = AlphaFold3TrunkConfig.num_msa_triangle_attention_heads,
        expansion: int = AlphaFold3TrunkConfig.msa_expansion,
        pair_dropout: float = AlphaFold3TrunkConfig.msa_pair_dropout,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.outer_product_mean = PostProjectionOuterProductMean(
            msa_size=msa_size,
            hidden_size=outer_product_hidden_size,
            pair_size=pair_size,
            backend=backend,
        )
        self.triangle_pair_update = TrianglePairUpdateBlock(
            dropout=pair_dropout,
            ending_bias_pair_dims=(-2, -3),
            pair_size=pair_size,
            triangle_multiplication_hidden_size=triangle_multiplication_hidden_size,
            triangle_attention_head_size=triangle_attention_head_size,
            num_triangle_attention_heads=num_triangle_attention_heads,
            expansion=expansion,
            backend=backend,
        )

    def forward(
        self,
        msa: Tensor,
        pair: Tensor,
        *,
        msa_mask: Tensor | None = None,
        pair_mask: Tensor | None = None,
    ) -> Tensor:
        pair = pair + self.outer_product_mean(msa, msa_mask=msa_mask)
        return self.triangle_pair_update(pair, pair_mask=pair_mask)


class AlphaFold3CoordinateDenoiser(nn.Module):
    r"""AlphaFold 3 coordinate-denoising composition."""

    _gradient_checkpointing_func: Callable[..., Any]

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
        relative_position_size: int | None = None,
        atom_feature_size: int = AlphaFold3Config.atom_features.size,
        num_atom_encoder_blocks: int = 3,
        num_atom_encoder_attention_heads: int = 4,
        num_atom_decoder_blocks: int = 3,
        num_atom_decoder_attention_heads: int = 4,
        num_query_atoms: int = 32,
        num_key_atoms: int = 128,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.gradient_checkpointing = False
        self.preconditioner = EdmPreconditioner(sigma_data=sigma_data)
        token_feature_size = (
            AlphaFold3Config().token_embedding_size if token_feature_size is None else token_feature_size
        )
        if relative_position_size is None:
            relative_position_size = AlphaFold3Config().relative_position_size
        self.conditioner = DenoisingConditioner(
            single_conditioning_size=single_size + token_feature_size,
            single_size=single_size,
            pair_input_size=pair_size + relative_position_size,
            pair_size=pair_size,
            relative_position_size=relative_position_size,
            normalized_feature_size=(
                2 * len(TOKENS) + 1 if normalized_feature_size is None else normalized_feature_size
            ),
            relative_position_embedder=_relative_position_one_hot,
            backend=backend,
        )
        self.windowing = ClampedLocalAtomWindowing(num_query_atoms, num_key_atoms)
        self.atom_conditioner = AtomConditioner(atom_feature_size, atom_hidden_size)
        self.trunk_conditioning = TrunkToAtomConditioning(
            single_size,
            pair_size,
            atom_hidden_size,
            atom_pair_hidden_size,
            bias=False,
            backend=backend,
        )
        self.atom_pair_encoder = AtomPairEncoder(atom_hidden_size, atom_pair_hidden_size)
        self.atom_encoder_pair_bias_projection = PerBlockPairBiasProjection(
            pair_size=atom_pair_hidden_size,
            num_blocks=num_atom_encoder_blocks,
            num_attention_heads=num_atom_encoder_attention_heads,
            bias=False,
            backend=backend,
        )
        self.atom_decoder_pair_bias_projection = PerBlockPairBiasProjection(
            pair_size=atom_pair_hidden_size,
            num_blocks=num_atom_decoder_blocks,
            num_attention_heads=num_atom_decoder_attention_heads,
            bias=False,
            backend=backend,
        )
        self.atom_encoder = CoordinateAtomToTokenEncoder(
            atom_hidden_size,
            token_hidden_size,
            num_atom_encoder_blocks,
            num_atom_encoder_attention_heads,
            block=AtomCrossAttentionTransformerEncoderBlock,
            backend=backend,
        )
        self.token_refiner = DenoisingTokenRefiner(
            num_blocks=num_encoder_blocks,
            num_attention_heads=num_encoder_attention_heads,
            token_hidden_size=token_hidden_size,
            single_size=single_size,
            pair_size=pair_size,
            backend=backend,
        )
        self.atom_decoder = TokenToAtomDecoder(
            token_hidden_size,
            atom_hidden_size,
            num_atom_decoder_blocks,
            num_atom_decoder_attention_heads,
            block=AtomCrossAttentionTransformerEncoderBlock,
            bias=False,
            backend=backend,
        )

    def prepare(
        self,
        inputs: CoordinateDenoiseContext | CoordinateDenoisingInput,
    ) -> CoordinateDenoiseFn:
        r"""Prepare shared conditioning and return denoising with owned output storage."""
        inputs = _normalize_alphafold3_denoising(
            inputs, dtype=self.atom_conditioner.atom_feature_projection.weight.dtype
        )
        prepared = self._checkpointed_context(inputs)

        def denoise(step_inputs: CoordinateDenoisingInput) -> Tensor:
            return self(step_inputs, prepared=prepared).clone()

        return denoise

    def forward(
        self,
        inputs: CoordinateDenoisingInput,
        *,
        prepared: _PreparedAlphaFold3DenoisingContext | None = None,
    ) -> Tensor:
        r"""
        Denoise atom coordinates with the AlphaFold 3 diffusion-head equation.

        Args:
            inputs: Coordinates, noise levels and their conditioning tensors.
            prepared: Invocation-local conditioning used by the callable returned
                by ``prepare``. ``None`` derives conditioning from ``inputs``.
        """
        if prepared is None:
            inputs = cast(
                CoordinateDenoisingInput,
                _normalize_alphafold3_denoising(
                    inputs, dtype=self.atom_conditioner.atom_feature_projection.weight.dtype
                ),
            )
            prepared = self._checkpointed_context(inputs)
        else:
            inputs = copy.copy(inputs)
            inputs.noisy_coordinates = project_model_coordinates(
                inputs.noisy_coordinates,
                inputs.atom_mask.to(torch.bool).unsqueeze(-2)
                & torch.ones_like(inputs.noisy_coordinates[..., 0], dtype=torch.bool),
                dtype=self.atom_conditioner.atom_feature_projection.weight.dtype,
                feature="AlphaFold3 noisy coordinates",
            )
        coordinate_update = self._predict_coordinate_update_prepared(inputs, prepared)
        return self.preconditioner.combine_update(
            inputs.noisy_coordinates,
            inputs.noise_level,
            coordinate_update,
        )

    def _checkpointed_context(
        self,
        inputs: CoordinateDenoiseContext | CoordinateDenoisingInput,
    ) -> _PreparedAlphaFold3DenoisingContext:
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            return self._gradient_checkpointing_func(self._prepare_context, inputs)
        return self._prepare_context(inputs)

    def _prepare_context(
        self,
        inputs: CoordinateDenoiseContext | CoordinateDenoisingInput,
    ) -> _PreparedAlphaFold3DenoisingContext:
        single, pair = self.conditioner.prepare_context(
            token_embedding=inputs.token_embedding,
            single=inputs.conditioning_single,
            pair=inputs.conditioning_pair,
            relative_features=inputs.relative_features,
        )
        atom_conditioning = self.atom_conditioner(
            inputs.atom_features,
            reference_positions=inputs.reference_positions,
            reference_charges=inputs.reference_charges,
            reference_mask=inputs.reference_mask,
        )
        atom_conditioning, local_pair = self.trunk_conditioning(
            atom_conditioning,
            inputs.single,
            pair,
            inputs.atom_to_token,
            inputs.local_geometry.window_info,
        )
        atom_pair = self.atom_pair_encoder(atom_conditioning, inputs.local_geometry, local_pair)
        return _PreparedAlphaFold3DenoisingContext(
            single,
            pair,
            atom_conditioning,
            self.atom_encoder_pair_bias_projection(atom_pair),
            self.atom_decoder_pair_bias_projection(atom_pair),
        )

    def _predict_coordinate_update_prepared(
        self,
        inputs: CoordinateDenoisingInput,
        prepared: _PreparedAlphaFold3DenoisingContext,
    ) -> Tensor:
        scaled_coordinates = self.preconditioner.scale_noisy_coordinates(
            inputs.noisy_coordinates,
            inputs.noise_level,
        )
        denoising_single = self.conditioner.condition_noise(
            self.preconditioner.c_noise(inputs.noise_level), prepared.single
        )
        window_info = inputs.local_geometry.window_info
        token_hidden, atom_query = self.atom_encoder(
            scaled_coordinates,
            prepared.atom_conditioning,
            prepared.atom_conditioning,
            prepared.atom_encoder_packed_bias,
            inputs.atom_mask,
            inputs.atom_to_token,
            denoising_single,
            window_info,
        )
        token_hidden = self.token_refiner(token_hidden, denoising_single, prepared.pair)
        return self.atom_decoder(
            token_hidden,
            atom_query,
            prepared.atom_conditioning,
            prepared.atom_decoder_packed_bias,
            inputs.atom_mask,
            inputs.atom_to_token,
            window_info,
        )


# ipTM contributes 0.8 and pTM contributes 0.2 to the combined score.
_IPTM_WEIGHT = 0.8


def alphafold3_pae_bin_centers(
    num_bins: int, max_error_bin: float = 31.0, *, device: torch.device | None = None
) -> Tensor:
    r"""
    Return the PAE-bin center distances used to take the expected aligned error.

    The first ``num_bins - 1`` centers evenly tile ``[0, max_error_bin]`` at
    half-step offsets; a final catch-all bin is appended one step beyond.

    Args:
        num_bins: Number of PAE logit bins.
        max_error_bin: Upper edge of the resolved (non-catch-all) bins in angstroms.
        device: Optional device for the returned tensor.

    Returns:
        ``[num_bins]`` bin-center distances in Angstrom.

    Raises:
        InvalidRequestError: If ``num_bins`` is less than three.
    """
    if num_bins < 3:
        fail("value_invalid", RequestRef("num_bins", str(num_bins)))
    breaks = torch.linspace(0.0, max_error_bin, num_bins - 1, device=device)
    step = breaks[1] - breaks[0]
    centers = breaks + step / 2
    return torch.cat([centers, centers[-1:] + step], dim=0)


def alphafold3_tm_adjusted_pae(
    pae_logits: Tensor,
    *,
    token_mask: Tensor,
    chain_index: Tensor,
    interface: bool,
    max_error_bin: float = 31.0,
) -> Tensor:
    r"""
    Return the per-token-pair TM-adjusted PAE from PAE logits.

    Softmaxes the logits into a distance-error distribution, weights each bin by its TM-score term
    ``1 / (1 + (d / d0)^2)``, and sums over bins. The TM-score length scale ``d0`` uses the interface
    token count (both chains of the pair) when ``interface`` is set, else the global
    token count. Global and chain-union calibrations differ only in their actual
    token counts; selecting cross-chain scoring targets is a separate reduction.

    Args:
        pae_logits: ``[..., N_token, N_token, num_bins]`` predicted-aligned-error logits.
        token_mask: ``[..., N_token]`` boolean mask of present tokens, including frameless points.
        chain_index: ``[..., N_token]`` chain index per token.
        interface: If ``True``, use the interface token count for ``d0``; else the global count.
        max_error_bin: Upper edge of the resolved PAE bins in angstroms.

    Returns:
        ``[..., N_token, N_token]`` TM-adjusted PAE.
    """
    num_bins = pae_logits.shape[-1]
    centers = alphafold3_pae_bin_centers(num_bins, max_error_bin, device=pae_logits.device).to(pae_logits.dtype)
    token_mask = token_mask.to(torch.bool)
    same_chain = chain_index.unsqueeze(-1) == chain_index.unsqueeze(-2)
    if interface:
        num_chain_tokens = (same_chain & token_mask.unsqueeze(-2)).sum(dim=-1)
        num_tokens = num_chain_tokens.unsqueeze(-1) + num_chain_tokens.unsqueeze(-2)
        num_tokens = num_tokens - torch.where(same_chain, num_chain_tokens.unsqueeze(-1), 0)
        num_tokens = num_tokens * (token_mask.unsqueeze(-1) & token_mask.unsqueeze(-2))
    else:
        num_tokens = token_mask.sum(dim=-1).unsqueeze(-1).unsqueeze(-1)
    return tm_weight_from_pae(pae_logits, num_tokens.to(pae_logits.dtype), bin_centers=centers)


def alphafold3_predicted_tm_score(
    adjusted_pae: Tensor,
    *,
    pair_mask: Tensor,
    chain_index: Tensor,
    interface: bool,
    backend: str = "auto",
) -> Tensor:
    r"""
    Reduce a TM-adjusted PAE matrix to a scalar pTM or ipTM.

    Restricts to cross-chain pairs when ``interface`` is set, row-normalizes the mask, takes the masked
    per-row average of the adjusted PAE, and returns the best row. Returns ``NaN`` when the (interface)
    mask is empty; single-chain systems therefore have no ipTM.

    Args:
        adjusted_pae: ``[..., N_token, N_token]`` TM-adjusted PAE.
        pair_mask: ``[..., N_token, N_token]`` eligibility of source frames and target points.
        chain_index: ``[..., N_token]`` chain index per token.
        interface: If ``True``, compute ipTM over cross-chain pairs; else pTM over all pairs.
        backend: Operator provider.

    Returns:
        ``[...]`` pTM or ipTM score.
    """
    mask = pair_mask.to(adjusted_pae.dtype)
    if interface:
        mask = mask * (chain_index.unsqueeze(-1) != chain_index.unsqueeze(-2)).to(adjusted_pae.dtype)
    score = predicted_tm_score(adjusted_pae, pair_weights=mask, backend=backend)
    empty = mask.sum(dim=(-2, -1)) == 0
    return torch.where(empty, torch.full_like(score, float("nan")), score)


def alphafold3_confidence_summary(
    pae_logits: Tensor,
    *,
    frame_mask: Tensor,
    token_mask: Tensor,
    chain_index: Tensor,
    max_error_bin: float = 31.0,
    backend: str = "auto",
) -> tuple[Tensor, Tensor, Tensor]:
    r"""
    Compute pTM, ipTM, and the ptm_iptm_average from PAE logits.

    The third element is ``0.8 * ipTM + 0.2 * pTM``, with pTM substituted for
    NaN ipTM on single-chain systems. The final ranking score additionally includes
    DSSP disorder and clash terms at the
    [`AlphaFold3Pipeline.postprocess`][ofoldx.models.alphafold3.AlphaFold3Pipeline.postprocess]
    result boundary.

    Args:
        pae_logits: ``[..., N_token, N_token, num_bins]`` predicted-aligned-error logits.
        frame_mask: ``[..., N_token]`` boolean mask of tokens with a valid frame.
        token_mask: ``[..., N_token]`` boolean mask of present target points and counted tokens.
        chain_index: ``[..., N_token]`` chain index per token.
        max_error_bin: Upper edge of the resolved PAE bins in angstroms.
        backend: Operator provider.

    Returns:
        Scalar pTM / ipTM / ptm_iptm_average summaries broadcast over the leading batch/sample axes.
    """
    frame_mask = frame_mask.to(torch.bool)
    token_mask = token_mask.to(torch.bool)
    pair_mask = (frame_mask & token_mask).unsqueeze(-1) & token_mask.unsqueeze(-2)
    pae_logits = torch.where(pair_mask.unsqueeze(-1), pae_logits, 0)
    global_adjusted = alphafold3_tm_adjusted_pae(
        pae_logits, token_mask=token_mask, chain_index=chain_index, interface=False, max_error_bin=max_error_bin
    )
    ptm = alphafold3_predicted_tm_score(
        global_adjusted, pair_mask=pair_mask, chain_index=chain_index, interface=False, backend=backend
    )
    iptm = alphafold3_predicted_tm_score(
        global_adjusted, pair_mask=pair_mask, chain_index=chain_index, interface=True, backend=backend
    )
    ptm_iptm_average = torch.where(torch.isnan(iptm), ptm, _IPTM_WEIGHT * iptm + (1.0 - _IPTM_WEIGHT) * ptm)
    return ptm, iptm, ptm_iptm_average


# Upstream chain types (``constants/mmcif_names.py``).
#: Upstream ``STANDARD_POLYMER_CHAIN_TYPES``: protein, RNA and DNA chains.
ALPHAFOLD3_STANDARD_CHAINS = ("polypeptide(L)", "polyribonucleotide", "polydeoxyribonucleotide")
_ENTITY_CHAINS = {
    EntityType.NONPOLYMER: "non-polymer",
    EntityType.BRANCHED: "branched",
    EntityType.MACROLIDE: "macrolide",
    EntityType.WATER: "water",
}


def alphafold3_chain_types(system: MolecularSystem) -> NDArray[np.str_]:
    r"""
    Per instance, its chain type as upstream names it: the stated polymer type of a polymer entity, else the entity
    type (``non-polymer``, ``branched``, ``macrolide``, ``water``).

    An instance whose entity type, or whose polymer entity's polymer type, is not KNOWN has no chain type to featurise
    or score it by: ``InsufficientInformationError(prepare_unknown_feature)`` naming the instance.
    """
    s = system.arrays()
    entity = s["instance_entity"]
    stated = known(s["entity_type_state"])
    polymer = stated & (s["entity_type"] == EntityType.POLYMER)
    for column, missing in (
        ("entity_type", ~stated),
        ("entity_polymer_type", polymer & ~known(s["entity_polymer_type_state"])),
    ):
        if missing[entity].any():
            fail("prepare_unknown_feature", StructureRef(instance=int(np.argmax(missing[entity]))), column=column)
    polymer_type = system.text("polymer_type", np.where(polymer, s["entity_polymer_type"], -1)).tolist()
    kinds = s["entity_type"].tolist()
    names = [polymer_type[e] if polymer[e] else _ENTITY_CHAINS[EntityType(k)] for e, k in enumerate(kinds)]
    return np.array(names, dtype=np.str_)[entity]


# Maximum accessible surface areas from Sander & Rost 1994
# (https://doi.org/10.1002/prot.340200303), used by AlphaFold-RSA; any other class reads ALA, as upstream.
_MAX_ACCESSIBLE_SURFACE_AREA = {
    TOKEN_INDEX[letter]: area
    for letter, area in {
        "A": 106.0,
        "R": 248.0,
        "N": 157.0,
        "D": 163.0,
        "C": 135.0,
        "Q": 198.0,
        "E": 194.0,
        "G": 84.0,
        "H": 184.0,
        "I": 169.0,
        "L": 164.0,
        "K": 205.0,
        "M": 188.0,
        "F": 197.0,
        "P": 136.0,
        "S": 130.0,
        "T": 142.0,
        "W": 227.0,
        "Y": 222.0,
        "V": 142.0,
    }.items()
}


# AlphaFold-RSA rASA disorder threshold.
_RASA_DISORDER_CUTOFF = 0.581
_RASA_WINDOW = 25


def alphafold3_fraction_disordered(
    structure: Structure, *, rasa_disorder_cutoff: float = _RASA_DISORDER_CUTOFF
) -> float:
    r"""
    AlphaFold-RSA disorder (upstream ``confidences.fraction_disordered``): the fraction of protein residues whose
    windowed relative accessible surface area exceeds ``rasa_disorder_cutoff``.

    Each polypeptide(L) chain is scored in isolation with the DSSP 4.4.7 accessibility calculation over its residues
    with placed N, CA, C and O, each area divided by its canonical class's Sander--Rost maximum (ALA for a class
    without one), clipped to one and averaged over a mirrored window of 25 residues; chains with the same class
    sequence share the first one's values, as upstream. The 0.581 operating point was fitted to CAID DisProt; it is a
    ranking descriptor, not a physical determination of disorder.

    Returns:
        The fraction in ``[0, 1]``; zero without a scored residue.
    """
    system = structure.system
    classes = token_classes(system).token
    pointer = system.instance_component_ptr
    rasa: list[float] = []
    seen: dict[tuple[int, ...], list[float]] = {}
    for instance in np.flatnonzero(alphafold3_chain_types(system) == "polypeptide(L)").tolist():
        key = tuple(classes[pointer[instance] : pointer[instance + 1]].tolist())
        if key not in seen:
            seen[key] = _windowed_solvent_accessible_area(structure, instance, classes)
        rasa.extend(seen[key])
    return float(np.mean(np.asarray(rasa) > rasa_disorder_cutoff)) if rasa else 0.0


# Query atoms per dense block of the clash search.
_CLASH_BLOCK = 1024


def alphafold3_has_clash(
    structure: Structure,
    cutoff_radius: float = 1.1,
    min_clashes_for_overlap: int = 100,
    min_fraction_for_overlap: float = 0.5,
) -> bool:
    r"""
    Whether the structure has at least one clashing polymer chain (upstream ``confidences.has_clash``).

    Over the placed atoms of polypeptide(L), RNA and DNA chains, an atom clashes when it lies within
    ``cutoff_radius`` angstrom of an atom of another chain or of a residue more than one position away; a chain
    overlaps when more than ``min_clashes_for_overlap`` of its atoms, or more than ``min_fraction_for_overlap`` of
    them, clash. Distances are in double precision, as upstream's ``cKDTree``, but the radius search is strict
    (``<``) where ``query_ball_point`` is inclusive. The search is dense, ``_CLASH_BLOCK`` query atoms at a time
    against every placed polymer atom: quadratic time, memory bounded by the block.
    """
    system = structure.system
    atom_component = pointer_to_index(system.component_atom_ptr)
    pointer = system.instance_component_ptr
    atom_instance = pointer_to_index(pointer)[atom_component]
    polymer = np.isin(alphafold3_chain_types(system), ALPHAFOLD3_STANDARD_CHAINS)[atom_instance]
    polymer &= structure.coordinate_mask
    atoms = np.flatnonzero(polymer)
    if not len(atoms):
        return False
    residue = atom_component[atoms] - pointer[atom_instance[atoms]]
    chain = atom_instance[atoms]
    points = torch.from_numpy(structure.coordinates[atoms])
    per_atom = np.zeros(len(atoms), dtype=bool)
    for start in range(0, len(atoms), _CLASH_BLOCK):
        query, partner = graph.radius(
            points, points[start : start + _CLASH_BLOCK], cutoff_radius, max_num_neighbors=len(atoms)
        )
        query = query.numpy() + start
        partner = partner.numpy()
        clashing = (np.abs(residue[query] - residue[partner]) > 1) | (chain[query] != chain[partner])
        per_atom[query[clashing]] = True
    totals = np.bincount(chain, minlength=len(pointer) - 1)
    clashes = np.bincount(chain[per_atom], minlength=len(pointer) - 1)
    overlap = (clashes > min_clashes_for_overlap) | (clashes > min_fraction_for_overlap * totals)
    return bool(overlap[totals > 0].any())


# DSSP and geometry terms evaluated after coordinates are decoded.
_FRACTION_DISORDERED_WEIGHT = 0.5
_CLASH_PENALIZATION_WEIGHT = 100.0


def alphafold3_ranking_score(ptm: float, iptm: float, fraction_disordered: float, has_clash: bool) -> float:
    r"""
    Return the AlphaFold 3 ranking score for one sample.

    ``ptm_iptm_average + 0.5 * fraction_disordered - 100 * has_clash``, with pTM
    substituted for the ipTM term when ipTM is ``NaN``.

    Args:
        ptm: The predicted global TM score.
        iptm: The interface predicted TM score (``NaN`` for single-chain systems).
        fraction_disordered: The AlphaFold-RSA disorder fraction in ``[0, 1]``.
        has_clash: Whether the structure has at least one clashing chain.

    Returns:
        The scalar ranking score (higher is better).
    """
    if np.isnan(iptm):
        ptm_iptm_average = ptm
    else:
        ptm_iptm_average = _IPTM_WEIGHT * iptm + (1.0 - _IPTM_WEIGHT) * ptm
    return (
        ptm_iptm_average
        + _FRACTION_DISORDERED_WEIGHT * fraction_disordered
        - _CLASH_PENALIZATION_WEIGHT * float(has_clash)
    )


def _msa_attention_key_mask(msa_mask: Tensor | None, pair: Tensor) -> Tensor | None:
    if msa_mask is None:
        return None
    return msa_mask.bool().any(dim=-2, keepdim=True).expand_as(pair[..., 0])


def _relative_position_one_hot(buckets: RelativePositionBuckets) -> Tensor:
    residue = F.one_hot(buckets.residue_bucket.long(), num_classes=buckets.residue_size)
    token = F.one_hot(buckets.token_bucket.long(), num_classes=buckets.residue_size)
    same_entity = buckets.same_entity.unsqueeze(-1)
    chain = F.one_hot(buckets.chain_bucket.long(), num_classes=buckets.chain_size)
    return torch.cat([residue, token, same_entity, chain], dim=-1).to(dtype=buckets.dtype)


def _realize_alphafold3_msa(
    msa_tokens: Tensor,
    deletion_counts: Tensor,
    msa_mask: Tensor,
    *,
    max_depth: int,
    generator: torch.Generator | None,
) -> tuple[Tensor, Tensor, Tensor]:
    r"""Independently permute valid MSA rows and gather one aligned realization."""
    valid_rows = msa_mask.to(torch.bool).any(dim=-1)
    permutation_keys = torch.empty_like(valid_rows, dtype=torch.float32).uniform_(generator=generator)
    permutation = permutation_keys.masked_fill(~valid_rows, -1.0).argsort(dim=-1, descending=True)
    selected_rows = permutation[..., : min(msa_tokens.shape[-2], max_depth)]
    row_indices = selected_rows.unsqueeze(-1)
    return (
        torch.take_along_dim(msa_tokens, row_indices, dim=-2),
        torch.take_along_dim(deletion_counts, row_indices, dim=-2),
        torch.take_along_dim(msa_mask, row_indices, dim=-2),
    )


def _windowed_solvent_accessible_area(structure: Structure, instance: int, classes: np.ndarray) -> list[float]:
    r"""
    Windowed per-residue rASA for one protein chain (AlphaFold-RSA): areas normalised by class, clipped to one,
    averaged over a reflect-padded window.
    """
    accessible = _dssp_accessible_area(structure, instance)
    if not accessible:
        return []
    rasa = [min(area / _MAX_ACCESSIBLE_SURFACE_AREA.get(int(classes[c]), 106.0), 1.0) for c, area in accessible]
    half_window = (_RASA_WINDOW - 1) // 2
    padded = np.pad(np.asarray(rasa, dtype=float), (half_window, half_window), "reflect")
    return (np.convolve(padded, np.ones(_RASA_WINDOW), "valid") / _RASA_WINDOW).tolist()


# DSSP 4.4.7 accessibility parameters.
_DSSP_ATOM_RADII = {"N": 1.65, "CA": 1.87, "C": 1.76, "O": 1.4}
_DSSP_SIDECHAIN_RADIUS = 1.8
_DSSP_WATER_RADIUS = 1.4
_NUM_DSSP_SURFACE_POINTS = 401


def _dssp_surface_dots() -> np.ndarray:
    r"""Return the 401-point Fibonacci sphere used by DSSP 4.4.7."""
    n = (_NUM_DSSP_SURFACE_POINTS - 1) // 2
    indices = np.arange(-n, n + 1, dtype=np.int32)
    golden_ratio = np.float32((1.0 + np.sqrt(np.float32(5.0))) / 2.0)
    latitude = np.arcsin(np.float32(2.0) * indices.astype(np.float32) / np.float32(_NUM_DSSP_SURFACE_POINTS))
    longitude = np.asarray(
        np.fmod(indices.astype(np.float64), np.float64(golden_ratio)) * 2.0 * np.pi / np.float64(golden_ratio),
        dtype=np.float32,
    )
    return np.stack(
        (
            np.sin(longitude) * np.cos(latitude),
            np.cos(longitude) * np.cos(latitude),
            np.sin(latitude),
        ),
        axis=-1,
    ).astype(np.float32)


_DSSP_SURFACE_DOTS = _dssp_surface_dots()
_DSSP_SURFACE_POINT_WEIGHT = np.float32(4.0 * np.pi / _NUM_DSSP_SURFACE_POINTS)


def _dssp_accessible_area(structure: Structure, instance: int) -> list[tuple[int, float]]:
    r"""
    ``(component, area)`` rows of one chain by the DSSP 4.4.7 accessibility calculation (its atom radii, 401-point
    Fibonacci sphere, water radius, overlap test and integer rounding, in single precision as DSSP).

    DSSP keeps the residues with placed N, CA, C and O and scores the chain in isolation over their placed heavy atoms.
    """
    system = structure.system
    names = system.text("atom", system.atom_symbol)
    heavy = system.atomic_number != 1
    placed = structure.coordinate_mask
    pointer = system.component_atom_ptr
    atom_coordinates: list[np.ndarray] = []
    atom_radii: list[float] = []
    atom_residue_indices: list[int] = []
    components: list[int] = []
    for component in range(
        int(system.instance_component_ptr[instance]), int(system.instance_component_ptr[instance + 1])
    ):
        atoms = np.arange(pointer[component], pointer[component + 1])
        by_name = {str(names[a]): a for a in atoms}
        if not all(name in by_name and placed[by_name[name]] for name in _DSSP_ATOM_RADII):
            continue
        sidechain = [a for a in atoms if heavy[a] and placed[a] and str(names[a]) not in _DSSP_ATOM_RADII]
        residue_index = len(components)
        components.append(component)
        for name, radius in _DSSP_ATOM_RADII.items():
            atom_coordinates.append(structure.coordinates[by_name[name]])
            atom_radii.append(radius)
            atom_residue_indices.append(residue_index)
        atom_coordinates.extend(structure.coordinates[sidechain])
        atom_radii.extend([_DSSP_SIDECHAIN_RADIUS] * len(sidechain))
        atom_residue_indices.extend([residue_index] * len(sidechain))
    if not components:
        return []

    coordinates = np.asarray(atom_coordinates, dtype=np.float32)
    scalar = coordinates.dtype.type
    radii = np.asarray(atom_radii, dtype=coordinates.dtype)
    residue_indices = np.asarray(atom_residue_indices, dtype=np.int64)
    atom_areas = np.empty(coordinates.shape[0], dtype=coordinates.dtype)
    surface_radii = radii + scalar(_DSSP_WATER_RADIUS)
    occlusion_radii = radii + scalar(_DSSP_WATER_RADIUS)

    for atom_index, (coordinate, surface_radius, occlusion_radius) in enumerate(
        zip(coordinates, surface_radii, occlusion_radii)
    ):
        relative = coordinates - coordinate
        center_distances_sq = np.sum(relative * relative, axis=-1)
        candidate_mask = (center_distances_sq > 0.0001) & (
            center_distances_sq < np.square(occlusion_radius + occlusion_radii)
        )
        candidates = relative[candidate_mask]
        candidate_radii_sq = np.square(occlusion_radii[candidate_mask])
        surface_points = _DSSP_SURFACE_DOTS.astype(coordinates.dtype, copy=False) * surface_radius
        if candidates.shape[0] == 0:
            free_count = _NUM_DSSP_SURFACE_POINTS
        else:
            point_distances_sq = np.sum(
                np.square(surface_points[:, None, :] - candidates[None, :, :]),
                axis=-1,
            )
            free_count = int(np.sum(np.all(candidate_radii_sq < point_distances_sq, axis=-1)))
        surface = scalar(0.0)
        for _ in range(free_count):
            surface = surface + scalar(_DSSP_SURFACE_POINT_WEIGHT)
        atom_areas[atom_index] = surface * surface_radius * surface_radius

    rows = []
    for residue_index, component in enumerate(components):
        area = scalar(0.0)
        for atom_area in atom_areas[residue_indices == residue_index]:
            area = area + atom_area
        rows.append((component, float(np.floor(area + scalar(0.5)))))
    return rows


def _gather_alphafold3_structure_target(
    target: AlphaFold3StructureTarget,
    input: AlphaFold3Input,
) -> tuple[Tensor, Tensor]:
    r"""Gather canonical structure truth onto the current model atom axis."""
    return gather_model_coordinates(
        target.coordinates,
        target.coordinate_mask,
        input.atom_index,
        input.atom_mask,
    )


def _project_alphafold3_templates(
    templates: AlphaFold3TemplateFeatures,
    *,
    dtype: torch.dtype | None = None,
    pair_mask: Tensor | None = None,
    token_mask: Tensor | None = None,
    vocab_size: int = len(TOKENS),
) -> AlphaFold3TemplateFeatures:
    r"""Exclude unavailable derived template payload before numerical lowering."""
    template = cast(AlphaFold3TemplateFeatures, cast(TensorClass, templates).clone(recurse=False))
    pair_valid = template.pseudo_beta_mask.to(torch.bool)
    frame_valid = template.backbone_frame_mask.to(torch.bool)
    if pair_mask is not None:
        pair_valid = pair_valid & pair_mask.to(torch.bool).unsqueeze(-3)
        frame_valid = frame_valid & pair_mask.to(torch.bool).unsqueeze(-3)
    template_valid = template.template_mask
    categories_valid = torch.ones_like(template.residue_type_ids, dtype=torch.bool)
    if template_valid is not None:
        categories_valid = categories_valid & template_valid.bool()[..., None]
    if token_mask is not None:
        categories_valid = categories_valid & token_mask.bool().unsqueeze(-2)
    template.residue_type_ids = project_model_categories(
        template.residue_type_ids, categories_valid, num_classes=vocab_size, feature="AlphaFold3 template classes"
    )
    if template_valid is not None:
        pair_valid = pair_valid & template_valid.to(torch.bool)[..., None, None]
        frame_valid = frame_valid & template_valid.to(torch.bool)[..., None, None]
    template.distogram = project_model_features(
        template.distogram, pair_valid[..., None], dtype=dtype, feature="AlphaFold3 template distogram"
    )
    template.unit_vector = project_model_features(
        template.unit_vector, frame_valid[..., None], dtype=dtype, feature="AlphaFold3 template vectors"
    )
    if dtype is not None:
        template.pseudo_beta_mask = template.pseudo_beta_mask.to(dtype=dtype)
        template.backbone_frame_mask = template.backbone_frame_mask.to(dtype=dtype)
    return template


def _normalize_alphafold3_input(
    input: AlphaFold3Input, *, dtype: torch.dtype, max_atoms_per_token: int
) -> AlphaFold3Input:
    r"""
    Normalize shared model inputs without changing source facts or prepared maps.

    Reference availability excludes reference payload; atom validity excludes
    padded feature rows. Template pair masks already include physical placement
    eligibility and remain the authority for their derived descriptors.
    """
    with batch_model_validation():
        return _normalize_alphafold3_input_impl(input, dtype=dtype, max_atoms_per_token=max_atoms_per_token)


def _normalize_alphafold3_input_impl(
    input: AlphaFold3Input, *, dtype: torch.dtype, max_atoms_per_token: int
) -> AlphaFold3Input:
    result = cast(AlphaFold3Input, cast(TensorClass, input).clone(recurse=False))
    atom_mask = input.atom_mask.to(torch.bool)
    offsets = torch.where(atom_mask, input.atom_token_index, 0)
    nonnegative = (offsets >= 0).all()
    if torch.compiler.is_compiling():
        torch._assert_async(nonnegative, "AlphaFold3 atom offsets must be nonnegative")
    elif not bool(nonnegative):
        fail("value_invalid", RequestRef("atom_token_index", "negative"))
    representable = (offsets < max_atoms_per_token).all()
    if torch.compiler.is_compiling():
        torch._assert_async(representable, "AlphaFold3 atom offsets exceed confidence capacity")
    elif not bool(representable):
        fail("model_capacity", RequestRef("atom_token_index", f"not below {max_atoms_per_token}"))
    result.atom_token_index = offsets
    token_mask = input.token_mask.to(torch.bool)
    pair_mask = token_mask[..., :, None] & token_mask[..., None, :]
    result.reference_positions = project_model_coordinates(
        input.reference_positions,
        input.reference_mask.to(torch.bool) & atom_mask,
        dtype=dtype,
        feature="AlphaFold3 reference positions",
    )
    result.atom_features = project_model_features(
        input.atom_features, atom_mask[..., None], dtype=dtype, feature="AlphaFold3 atom features"
    )
    result.reference_charges = project_model_features(
        input.reference_charges, atom_mask[..., None], dtype=dtype, feature="AlphaFold3 reference charges"
    )
    result.token_bonds = project_model_features(
        input.token_bonds, pair_mask, dtype=dtype, feature="AlphaFold3 token relations"
    )
    if input.template_features is not None:
        result.template_features = _project_alphafold3_templates(
            input.template_features,
            dtype=dtype,
            pair_mask=pair_mask,
            token_mask=token_mask,
        )
    msa_available = input.msa_mask.bool() & token_mask.unsqueeze(-2)
    result.msa_tokens = project_model_categories(
        input.msa_tokens, msa_available, num_classes=len(TOKENS), feature="AlphaFold3 MSA tokens"
    )
    result.msa_deletion_counts = project_model_counts(
        input.msa_deletion_counts, msa_available, feature="AlphaFold3 MSA deletion counts"
    )
    result.msa_mask = msa_available
    return result


def _normalize_alphafold3_denoising(
    inputs: CoordinateDenoiseContext | CoordinateDenoisingInput, *, dtype: torch.dtype
) -> CoordinateDenoiseContext | CoordinateDenoisingInput:
    atom_mask = inputs.atom_mask.to(torch.bool)
    reference_positions = project_model_coordinates(
        inputs.reference_positions,
        inputs.reference_mask.to(torch.bool) & atom_mask,
        dtype=dtype,
        feature="AlphaFold3 denoising references",
    )
    atom_features = project_model_features(
        inputs.atom_features, atom_mask[..., None], dtype=dtype, feature="AlphaFold3 denoising atom features"
    )
    reference_charges = project_model_features(
        inputs.reference_charges, atom_mask[..., None], dtype=dtype, feature="AlphaFold3 denoising charges"
    )
    normalized = copy.copy(inputs)
    normalized.reference_positions = reference_positions
    normalized.atom_features = atom_features
    normalized.reference_charges = reference_charges
    if isinstance(normalized, CoordinateDenoisingInput):
        normalized.noisy_coordinates = project_model_coordinates(
            normalized.noisy_coordinates,
            atom_mask.unsqueeze(-2) & torch.ones_like(normalized.noisy_coordinates[..., 0], dtype=torch.bool),
            dtype=dtype,
            feature="AlphaFold3 noisy coordinates",
        )
    return normalized


class AlphaFold3TemplateFeatures(TensorClass):
    r"""
    Template features for AlphaFold 3.

    ``T`` is the number of template slots and ``D`` is the number of distance bins.

    Attributes:
        distogram: Template distance features with shape ``(..., T, N, N, D)``.
        pseudo_beta_mask: Valid pseudo-beta pairs within one placement frame, with shape ``(..., T, N, N)``.
        residue_type_ids: Template residue type IDs with shape ``(..., T, N)``.
        unit_vector: Backbone-frame pair unit vectors with shape ``(..., T, N, N, 3)``.
        backbone_frame_mask: Valid backbone-frame pairs within one placement frame, with shape ``(..., T, N, N)``.
        template_mask: Optional per-template validity mask with shape ``(..., T)``.
    """

    distogram: Tensor = field(metadata={"ragged_dims": (1, 2)})
    pseudo_beta_mask: Tensor = field(metadata={"ragged_dims": (1, 2)})
    residue_type_ids: Tensor = field(metadata={"ragged_dims": (1,)})
    unit_vector: Tensor = field(metadata={"ragged_dims": (1, 2)})
    backbone_frame_mask: Tensor = field(metadata={"ragged_dims": (1, 2)})
    template_mask: Tensor | None = field(default=None, metadata={"ragged_dims": ()})


class AlphaFold3TrunkOutput(NamedTuple):
    r"""Named representations returned by the AlphaFold 3 recycling trunk."""

    token_embedding: Tensor
    single: Tensor
    pair: Tensor
    relative_features: RelativePositionBuckets


class _PreparedAlphaFold3DenoisingContext(NamedTuple):
    single: Tensor
    pair: Tensor
    atom_conditioning: Tensor
    atom_encoder_packed_bias: Tensor
    atom_decoder_packed_bias: Tensor


@tensorclass
class AlphaFold3StructureTarget:
    r"""
    Canonical structure truth for AlphaFold 3 training.

    ``B`` is batch size and ``A_system`` is the number of canonical system atoms.

    Attributes:
        coordinates: Canonical atom coordinates with shape ``(B, A_system, 3)`` in angstroms.
        coordinate_mask: Resolved-coordinate mask with shape ``(B, A_system)``.
    """

    coordinates: Tensor
    coordinate_mask: Tensor


@tensorclass
class AlphaFold3Input:
    r"""
    Input tensors for AlphaFold 3.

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
    atom_index: Tensor
    template_features: AlphaFold3TemplateFeatures | None = None


class AlphaFold3SamplingOutput(TensorCollection):
    r"""
    Predictions from one AlphaFold 3 denoising or sampling call.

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


class AlphaFold3Output(AlphaFold3SamplingOutput):
    r"""
    Predictions from one AlphaFold 3 training denoising pass.

    Attributes:
        augmented_target_coordinates: Training targets after rigid augmentation,
            with shape ``(B, S, A, 3)`` in angstroms.
        noise_level: Training noise standard deviations with shape ``(B, S)`` in
            angstroms.
    """

    augmented_target_coordinates: Tensor
    noise_level: Tensor
