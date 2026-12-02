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

r"""PyTorch OFoldNA model."""

from __future__ import annotations

import math
import operator
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from typing import Any, NamedTuple, cast

import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from tensordict import TensorClass, tensorclass
from torch import Tensor, nn
from transformers import EsmConfig, EsmModel

from ...data.atom import LocalAtomGeometry
from ...data.molecular import AtomSite, ComponentRef
from ...data.tokenization import TOKEN_INDEX, TOKENS
from ...errors import RequestRef, fail
from ...functions import pair_mask_from_token_mask, pairwise_distance
from ...functions.diffusion.sampling import draw_normal, draw_normal_like
from ...functions.embedding import RelativePositionBuckets, generate_relative_position_features
from ...functions.msa import sample_msa_row_indices
from ...metrics.confidence import confidence_contact_probability, plddt_from_logits
from ...modules.atom import AtomConditioner, AtomPairEncoder, AtomToTokenEncoder, LocalAtomWindowing
from ...modules.attention import MultiheadAttention, MultiheadAttentionProjection, PerBlockPairBiasProjection
from ...modules.denoiser import CoordinateDenoiser
from ...modules.diffusion import CoordinateEdmSampler, EdmScheduler, HeunCoordinateEdmSampler
from ...modules.diffusion.sampling import CoordinateDenoiseContext, denoise_coordinates
from ...modules.diffusion.types import CoordinateDenoisingOutput
from ...modules.embedding import FactorizedPairLinear, RelativePositionEmbedder
from ...modules.embedding.esm import esm_token_embedding
from ...modules.feedforward import FeedForward
from ...modules.guidance import (
    TfgChiralAtomPotential,
    TfgChiralAtomTerm,
    TfgExperimentalTorsionPotential,
    TfgExperimentalTorsionTerm,
    TfgGuidance,
    TfgInterchainBondPotential,
    TfgInterchainBondTerm,
    TfgLinearBondPotential,
    TfgLinearBondTerm,
    TfgPairwiseDistancePotential,
    TfgPairwiseDistanceTerm,
    TfgPlanarImproperPotential,
    TfgPlanarImproperTerm,
    TfgPotential,
    TfgStereobondPotential,
    TfgStereobondTerm,
    TfgVinaStericPotential,
    TfgVinaStericTerm,
    clone_for_grad,
    tfg_monte_carlo_noise,
)
from ...modules.head import ConfidenceHead, ConfidencePairEmbedder, DistogramHead, PairConfidenceProjector
from ...modules.msa import MsaEncoder
from ...modules.normalization import LayerNorm
from ...modules.pair import TrianglePairUpdateStack
from ...modules.pairformer import PairformerStack
from ...modules.potential import ExponentialInterpolation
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
from .config import (
    OFoldNAConfig,
    OFoldNASecondaryStructureConfig,
    OFoldNATemplateConfig,
)


class OFoldNAModel(Model):
    r"""
    Predict biomolecular complex structures with OFoldNA.

    Training ``forward`` accepts [`OFoldNAInput`][] and [`OFoldNAStructureTarget`][].
    It returns [`OFoldNAOutput`][] by default or [`CoordinateDenoisingOutput`][] for a diffusion-only
    objective.
    Explicit denoising and sampling return [`OFoldNASamplingOutput`][].
    [`OFoldNAPipeline`][ofoldx.models.ofoldna.OFoldNAPipeline] prepares inputs and
    decodes sampling tensors into public results.

    Optional secondary-structure evidence conditions the recycled pair representation, and sampling
    returns symmetric secondary-structure logits alongside structural predictions.

    Args:
        config: Model architecture and inference configuration.

    Examples:
        >>> import torch
        >>> from ofoldx.models.ofoldna import OFoldNAConfig, OFoldNAModel
        >>> with torch.device("meta"):
        ...     model = OFoldNAModel(OFoldNAConfig())
        >>> model.training
        True
    """

    config_class = OFoldNAConfig
    config: OFoldNAConfig

    #: Whether the paired processor accepts aligned templates.
    _supports_template = True
    #: Whether the architecture includes the four-branch constraint embedder.
    _supports_constraints = False

    def __init__(self, config: OFoldNAConfig | None = None) -> None:
        config = self.config_class() if config is None else config
        config.validate()
        super().__init__(config)
        if config.template is not None and not self._supports_template:
            fail("value_invalid", RequestRef("config.template", "set"), invariant="architecture_has_no_template_graph")
        self.input_embeddings = OFoldNAInputEmbeddings(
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
            else OFoldNATemplateEmbedder(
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
        self.secondary_structure_embedder = OFoldNASecondaryStructureEmbedder(
            config.pair_size, config.secondary_structure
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
        )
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
        self.confidence_head = OFoldNAConfidenceHead(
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
        self.secondary_structure_head = OFoldNASecondaryStructureHead(config.pair_size)
        self.post_init()

    def initialize_parameters(self) -> None:
        r"""Zero-initialize recycling, ESM, secondary-structure, confidence, and constraint projections."""
        nn.init.zeros_(self.pair_recycle_projection.weight)
        nn.init.zeros_(self.single_recycle_projection.weight)
        if self.esm_projection is not None:
            nn.init.zeros_(self.esm_projection.weight)
        nn.init.zeros_(self.confidence_head.pair_projector.pae_projection.weight)
        nn.init.zeros_(self.confidence_head.pair_projector.pde_projection.weight)
        if self.constraint_embeddings is not None:
            self._initialize_constraint_embeddings()
        nn.init.zeros_(self.secondary_structure_embedder.output_projection.weight)
        nn.init.zeros_(self.secondary_structure_head.output_projection.weight)
        nn.init.zeros_(self.secondary_structure_head.output_projection.bias)

    def _initialize_constraint_embeddings(self) -> None:
        r"""Initialize the OFoldNA constraint branches to their released starting weights."""
        if self.constraint_embeddings is None:
            return
        projection = self.constraint_embeddings.substructure_embeddings.block.attention.projection
        qkv_projections = (
            projection.query_projection,
            projection.key_projection,
            projection.value_projection,
        )
        for module in self.constraint_embeddings.modules():
            # The release's packed MHA QKV parameter is not an nn.Linear, so
            # its nonzero initializer survives the surrounding zero projections.
            if isinstance(module, nn.Linear) and module not in qkv_projections:
                nn.init.zeros_(module.weight)
        hidden_size = self.constraint_embeddings.substructure_embeddings.input_projection.out_features
        qkv_bound = math.sqrt(6.0 / (4 * hidden_size))
        for projection_module in qkv_projections:
            nn.init.uniform_(projection_module.weight, -qkv_bound, qkv_bound)
        for projection_module in (
            projection.query_projection,
            projection.value_projection,
            projection.output_projection,
        ):
            nn.init.zeros_(projection_module.bias)

    def _build_esm(self, config: OFoldNAConfig) -> tuple[nn.Module | None, nn.Linear | None]:
        r"""Build the optional language-model token encoder and projection."""
        esm = config.esm
        if esm is None:
            return None, None
        esm_encoder = EsmModel(
            EsmConfig(
                vocab_size=len(TOKENS),
                hidden_size=esm.hidden_size,
                num_hidden_layers=esm.num_layers,
                num_attention_heads=esm.num_attention_heads,
                intermediate_size=esm.intermediate_size,
                max_position_embeddings=esm.max_position_embeddings,
                rope_theta=esm.rope_theta,
                layer_norm_eps=esm.layer_norm_eps,
                hidden_dropout_prob=esm.hidden_dropout,
                attention_probs_dropout_prob=esm.attention_dropout,
                pad_token_id=TOKEN_INDEX["<pad>"],
                mask_token_id=TOKEN_INDEX["<mask>"],
                bos_token_id=TOKEN_INDEX["<cls>"],
                eos_token_id=TOKEN_INDEX["<eos>"],
                position_embedding_type=esm.position_embedding_type,
                emb_layer_norm_before=esm.emb_layer_norm_before,
                token_dropout=esm.token_dropout,
            ),
            add_pooling_layer=False,
        )
        # OFoldNA consumes only the final residue representation. The
        # separately released contact regression is not part of this graph.
        cast(Any, esm_encoder).contact_head = None
        esm_encoder.requires_grad_(False)
        esm_projection = nn.Linear(esm.hidden_size, config.token_embedding_size, bias=False)
        return esm_encoder, esm_projection

    def _build_constraint_embeddings(self, config: OFoldNAConfig) -> OFoldNAConstraintEmbeddings | None:
        r"""Build the optional constraint branch modules."""
        if not self._supports_constraints:
            return None
        return OFoldNAConstraintEmbeddings(config.pair_size)

    def forward(
        self,
        input: OFoldNAInput,
        target: OFoldNAStructureTarget,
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
    ) -> OFoldNAOutput | CoordinateDenoisingOutput:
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
            The complete [`OFoldNAOutput`][] by default. When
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

            target_coordinates, target_mask = _gather_ofoldna_structure_target(target, input)
            target_coordinates = project_model_coordinates(
                target_coordinates, target_mask, dtype=representations.single.dtype, feature="OFoldNA training target"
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
            return OFoldNAOutput(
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
        input: OFoldNAInput,
        *,
        noisy_coordinates: Tensor,
        noise_level: Tensor,
        num_recycles: int | None = None,
        use_conditioning: bool = True,
    ) -> OFoldNASamplingOutput:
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
            [`OFoldNASamplingOutput`][] with coordinates denoised at the supplied noise levels,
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
            return self._assemble_sampling_output(input, representations, coordinates)

    @torch.inference_mode()
    def sample(
        self,
        input: OFoldNAInput,
        *,
        num_samples: int | None = 5,
        num_recycles: int | None = None,
        num_sampling_steps: int | None = None,
        sample_chunk_size: int | None = None,
        churn_rate: float | None = None,
        step_scale: float | None = None,
        tfg_guidance: OFoldNATfgGuidance | None = None,
        generator: torch.Generator | None = None,
    ) -> OFoldNASamplingOutput:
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
            tfg_guidance: Training-free chemical guidance. ``None`` disables it;
                ``OFoldNATfgGuidance()`` uses the released enabled defaults.
            generator: Optional generator for MSA subsampling, initial coordinates,
                stochastic churn, and per-step rigid augmentations.

        Returns:
            [`OFoldNASamplingOutput`][] with sampled coordinates, final trunk representations,
                distogram logits, and confidence logits.

        Raises:
            InvalidRequestError: If a sampling or guidance iteration count is invalid,
                concrete guidance contains no potential term, or guidance is
                paired with input that has no prepared TFG geometry.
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
            tfg_potential = None
            if tfg_guidance is not None:
                if input.tfg_features is None:
                    fail("value_invalid", RequestRef("tfg_guidance", "set"), invariant="input_without_tfg_features")
                with torch.inference_mode(False), torch.no_grad():
                    tfg_potential = OFoldNATfgPotential(
                        clone_for_grad(input.tfg_features), tfg_guidance, backend=self.backend
                    )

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
                tfg_potential=tfg_potential,
                generator=generator,
            )
            return self._assemble_sampling_output(input, representations, coordinates)

    def _assemble_output(
        self,
        input: OFoldNAInput,
        representations: OFoldNATrunkOutput,
        coordinates: Tensor,
    ) -> OFoldNABaseSamplingOutput:
        r"""Compute distogram and confidence predictions from trunk representations and coordinates."""
        single, pair = representations.single, representations.pair
        token_embedding = representations.token_embedding
        confidence_coordinates = coordinates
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
        return OFoldNABaseSamplingOutput(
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

    def _assemble_sampling_output(
        self,
        input: OFoldNAInput,
        representations: OFoldNATrunkOutput,
        coordinates: Tensor,
    ) -> OFoldNASamplingOutput:
        r"""Assemble sampling output with secondary-structure logits from trunk representations and coordinates."""
        output = self._assemble_output(input, representations, coordinates)
        secondary_structure_logits = self.secondary_structure_head(representations.pair)
        return OFoldNASamplingOutput(
            single=output.single,
            pair=output.pair,
            coordinates=output.coordinates,
            distogram_logits=output.distogram_logits,
            plddt_logits=output.plddt_logits,
            pae_logits=output.pae_logits,
            pde_logits=output.pde_logits,
            resolved_logits=output.resolved_logits,
            secondary_structure_logits=secondary_structure_logits,
            batch_size=[coordinates.shape[0]],
        )

    def _denoise_context(
        self,
        input: OFoldNAInput,
        representations: OFoldNATrunkOutput,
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
        input: OFoldNAInput,
        *,
        num_recycles: int,
        msa_indices: tuple[Tensor, ...] | None = None,
        pair_recycling_dropout: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> OFoldNATrunkOutput:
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
        return OFoldNATrunkOutput(
            token_embedding=token_embedding,
            single=single,
            pair=pair,
            relative_features=relative_features,
        )

    def _run_cycles(
        self,
        input: OFoldNAInput,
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
        input: OFoldNAInput,
        pair_init: Tensor,
        pair: Tensor,
        pair_recycling_dropout: float = 0.0,
        *,
        pair_mask: Tensor | None = None,
    ) -> Tensor:
        r"""Add the recycled pair projection and secondary-structure evidence to the pair representation."""
        pair_update = self.pair_recycle_projection(self.pair_recycle_norm(pair))
        if pair_recycling_dropout:
            pair_update = F.dropout(pair_update, p=pair_recycling_dropout, training=True)
        pair = pair_init + pair_update
        contacts = input.secondary_structure
        secondary_mask = input.secondary_structure_mask
        if contacts is not None and secondary_mask is not None:
            pair = pair + self.secondary_structure_embedder(
                pair, input.token_features, contacts, secondary_mask, pair_mask=pair_mask
            )
        return pair

    def _prepare_template_features(self, input: OFoldNAInput) -> OFoldNATemplateFeatures | None:
        r"""Return template features for a recycling pass."""
        return input.template_features

    def _cycle_msa_features(
        self,
        input: OFoldNAInput,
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

    def _validate_secondary_structure(self, input: OFoldNAInput) -> None:
        r"""Validate secondary-structure evidence presence and type."""
        if not isinstance(input, OFoldNAInput):
            fail("value_invalid", RequestRef("input", type(input).__name__), expected="OFoldNAInput")
        contacts = input.secondary_structure
        secondary_mask = input.secondary_structure_mask
        if (contacts is None) != (secondary_mask is None):
            fail("value_invalid", RequestRef("secondary_structure", "missing values or mask"))

    def _msa_pair_extras(self, input: OFoldNAInput) -> tuple[Tensor | None, Tensor | None]:
        r"""Return row-gate masks for the MSA pair update."""
        del input
        return None, None

    def _msa_features(self, input: OFoldNAInput, indices: Tensor | None) -> tuple[Tensor, Tensor]:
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

    def _validate_template_features(self, input: OFoldNAInput) -> None:
        r"""Validate template feature presence against the model's template graph."""
        has_template_features = input.template_features is not None
        uses_template_features = self.template_embedder is not None
        if has_template_features != uses_template_features:
            fail(
                "value_invalid",
                RequestRef("template_features", "provided" if has_template_features else "None"),
                model="provided" if uses_template_features else "None",
            )

    def _apply_esm(self, input: OFoldNAInput, token_embedding: Tensor) -> Tensor:
        r"""Add optional language-model token features to the token embedding."""
        if self.esm_projection is not None:
            esm_embedding = esm_token_embedding(
                cast(EsmModel, self.esm_encoder),
                input.esm_tokens,
                input.esm_mask,
                input.token_to_esm_residue,
                input.token_has_esm,
            )
            token_embedding = token_embedding + self.esm_projection(esm_embedding)
        return token_embedding

    def _project_noisy_coordinates(self, input: OFoldNAInput, noisy_coordinates: Tensor) -> Tensor:
        r"""Project noisy coordinates at the denoiser boundary."""
        return project_model_coordinates(
            noisy_coordinates,
            input.atom_mask.to(torch.bool).unsqueeze(-2) & torch.ones_like(noisy_coordinates[..., 0], dtype=torch.bool),
            feature="OFoldNA noisy coordinates",
        )

    def _initial_pair(
        self,
        single: Tensor,
        input: OFoldNAInput,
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
        if self.constraint_embeddings is not None:
            pair = pair + self.constraint_embeddings(
                input.pocket,
                input.token_contact,
                input.atom_contact,
                input.substructure,
            )
        return pair * pair_mask.unsqueeze(-1).to(dtype=pair.dtype)

    def _predict_coordinates(
        self,
        input: OFoldNAInput,
        *,
        representations: OFoldNATrunkOutput,
        num_samples: int,
        num_sampling_steps: int,
        sample_chunk_size: int | None,
        churn_rate: float | None,
        step_scale: float | None,
        tfg_potential: OFoldNATfgPotential | None,
        generator: torch.Generator | None,
    ) -> Tensor:
        r"""Sample coordinates with optional training-free chemical guidance."""
        with torch.autocast(device_type=input.reference_positions.device.type, enabled=False):
            context = self._denoise_context(input, representations)
            if tfg_potential is not None:
                return self._predict_coordinates_with_tfg(
                    context=context,
                    num_samples=num_samples,
                    num_sampling_steps=num_sampling_steps,
                    sample_chunk_size=sample_chunk_size,
                    churn_rate=churn_rate,
                    step_scale=step_scale,
                    potential=tfg_potential,
                    generator=generator,
                )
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

    def _predict_coordinates_with_tfg(
        self,
        *,
        context: CoordinateDenoiseContext,
        num_samples: int,
        num_sampling_steps: int,
        sample_chunk_size: int | None,
        churn_rate: float | None,
        step_scale: float | None,
        potential: OFoldNATfgPotential,
        generator: torch.Generator | None,
    ) -> Tensor:
        r"""Run the guided reverse-diffusion loop."""
        guidance = potential.guidance
        churn_rate = self.coordinate_sampler.churn_rate if churn_rate is None else churn_rate
        step_scale = self.coordinate_sampler.step_scale if step_scale is None else step_scale
        noise_schedule = self.coordinate_sampler.scheduler(
            num_sampling_steps=num_sampling_steps,
            device=context.device,
            dtype=context.dtype,
        )
        if guidance.rho == 0.0:
            denoise = self.coordinate_denoiser.prepare(context)
        else:
            with torch.inference_mode(False), torch.no_grad():
                context = clone_for_grad(context)
                denoise = self.coordinate_denoiser.prepare(context)

        reference = context.reference_positions
        noise_template = reference.unsqueeze(-3).expand(
            *context.batch_shape,
            num_samples,
            reference.shape[-2],
            3,
        )
        coordinates = noise_schedule[0] * draw_normal_like(noise_template, generator)
        for step_index, (sigma_previous, sigma_next) in enumerate(zip(noise_schedule[:-1], noise_schedule[1:])):
            coordinates = self.coordinate_sampler.augment_target(
                coordinates,
                num_samples=1,
                generator=generator,
            ).squeeze(dim=-3)
            churn = torch.where(
                sigma_next > self.coordinate_sampler.min_churn_noise_level,
                sigma_next.new_tensor(churn_rate),
                sigma_next.new_zeros(()),
            )
            sigma_hat = sigma_previous * (churn + 1)
            delta_noise = torch.sqrt(sigma_hat**2 - sigma_previous**2)
            noisy_coordinates = coordinates + (
                self.coordinate_sampler.noise_scale * delta_noise * draw_normal_like(coordinates, generator)
            )
            noise_level = (
                sigma_hat.reshape((1,) * (len(context.batch_shape) + 1))
                .expand(
                    *context.batch_shape,
                    num_samples,
                )
                .to(dtype=coordinates.dtype)
            )
            normalized_time = 1.0 - step_index / max(1, num_sampling_steps)
            monte_carlo_noise = tfg_monte_carlo_noise(
                guidance,
                noisy_coordinates,
                generator=generator,
            )
            working_coordinates = noisy_coordinates
            next_coordinates = working_coordinates
            for outer_index in range(guidance.num_outer_steps):
                if guidance.rho == 0.0:
                    guided_coordinates = working_coordinates
                else:
                    with torch.inference_mode(False), torch.enable_grad():
                        differentiable_coordinates = working_coordinates.clone().requires_grad_(True)
                        denoised_for_guidance = denoise_coordinates(
                            denoise,
                            context=context,
                            noisy_coordinates=differentiable_coordinates,
                            noise_level=noise_level.clone(),
                            sample_chunk_size=sample_chunk_size,
                        )
                        log_probability = potential.log_probability(
                            denoised_for_guidance,
                            monte_carlo_noise.clone(),
                            time=normalized_time,
                            step_index=step_index,
                        )
                        noisy_gradient = torch.autograd.grad(
                            log_probability.sum(),
                            differentiable_coordinates,
                            retain_graph=False,
                            create_graph=False,
                        )[0]
                    guided_coordinates = working_coordinates + guidance.rho * noisy_gradient.detach()

                denoised_coordinates = denoise_coordinates(
                    denoise,
                    context=context,
                    noisy_coordinates=guided_coordinates,
                    noise_level=noise_level,
                    sample_chunk_size=sample_chunk_size,
                )
                denoised_coordinates = denoised_coordinates + potential.project(
                    denoised_coordinates,
                    time=normalized_time,
                    step_index=step_index,
                )
                for _ in range(guidance.num_inner_steps):
                    if guidance.mu == 0.0:
                        break
                    _, clean_gradient = potential.log_probability_and_gradient(
                        denoised_coordinates,
                        monte_carlo_noise,
                        time=normalized_time,
                        step_index=step_index,
                    )
                    denoised_coordinates = denoised_coordinates + guidance.mu * clean_gradient

                # The released TFG branch is one Euler update; it does not run
                # the ordinary sampler's optional second (Heun) denoising call.
                derivative = (guided_coordinates - denoised_coordinates) / noise_level[..., None, None]
                next_coordinates = guided_coordinates + (
                    step_scale * (sigma_next - noise_level)[..., None, None] * derivative
                )
                if outer_index + 1 < guidance.num_outer_steps:
                    outer_noise = draw_normal_like(next_coordinates, generator)
                    outer_noise_scale = torch.sqrt(noise_level**2 - sigma_next**2)
                    working_coordinates = next_coordinates + outer_noise_scale[..., None, None] * outer_noise
            coordinates = next_coordinates
        return coordinates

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
        input: OFoldNAInput,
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

    def _routing_context(self, input: OFoldNAInput) -> AbstractContextManager[object]:
        r"""Return the execution-context manager for one model call."""
        del input
        return nullcontext()

    def _input_routing_context(self, input: OFoldNAInput) -> AbstractContextManager[object]:
        r"""Return the input-embedding routing context for one model call."""
        del input
        return nullcontext()


class OFoldNAInputEmbeddings(nn.Module):
    r"""Build token input embeddings for OFoldNA."""

    def __init__(
        self,
        single_size: int = 384,
        atom_feature_size: int = OFoldNAConfig.atom_features.size,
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
            feature="OFoldNA embedding references",
        )
        atom_features = project_model_features(
            atom_features,
            atom_mask.to(torch.bool)[..., None],
            feature="OFoldNA embedding atom features",
        )
        reference_charges = project_model_features(
            reference_charges,
            atom_mask.to(torch.bool)[..., None],
            feature="OFoldNA embedding charges",
        )
        token_features = project_model_features(
            token_features,
            (
                torch.ones_like(token_features[..., 0], dtype=torch.bool)
                if token_mask is None
                else token_mask.to(torch.bool)
            )[..., None],
            feature="OFoldNA token features",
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


class OFoldNATemplateEmbedder(nn.Module):
    r"""
    Embed the fixed four OFoldNA template slots into a pair update.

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
        *,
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
        templates: OFoldNATemplateFeatures,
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
        templates = _project_ofoldna_templates(templates, pair_mask=pair_mask)

        projected_pair = self.pair_projection(self.pair_norm(pair))
        update = torch.zeros_like(projected_pair)
        # The released multichain mask applies only to geometry; residue one-hot and pair projections remain intact.
        geometry_mask = same_chain_mask.bool()
        if pair_mask is not None:
            geometry_mask = geometry_mask & pair_mask.bool()
        geometry_mask = geometry_mask.to(dtype=pair.dtype)
        num_template_slots = OFoldNATemplateConfig.num_template_slots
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
        templates: OFoldNATemplateFeatures,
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


class OFoldNAConstraintSubstructureBlock(nn.Module):
    r"""Post-norm self-attention and feed-forward residual block."""

    def __init__(
        self,
        *,
        hidden_size: int,
        num_attention_heads: int,
        intermediate_size: int,
        dropout: float,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.attention = MultiheadAttention(
            MultiheadAttentionProjection(
                hidden_size=hidden_size,
                num_attention_heads=num_attention_heads,
                query_bias=True,
                value_bias=True,
                output_bias=True,
            ),
            backend=backend,
            dropout=dropout,
        )
        self.attention_output_dropout = nn.Dropout(dropout)
        self.attention_norm = LayerNorm(hidden_size, backend=backend)
        self.feed_forward = FeedForward(
            hidden_size,
            intermediate_size,
            dropout=dropout,
            activation="relu",
        )
        self.feed_forward_output_dropout = nn.Dropout(dropout)
        self.feed_forward_norm = LayerNorm(hidden_size, backend=backend)

    def forward(self, hidden: Tensor) -> Tensor:
        hidden = self.attention_norm(hidden + self.attention_output_dropout(self.attention(hidden)))
        return self.feed_forward_norm(hidden + self.feed_forward_output_dropout(self.feed_forward(hidden)))


class OFoldNAConstraintSubstructureEmbeddings(nn.Module):
    r"""Embed the flattened token-pair substructure grid with a Transformer."""

    def __init__(self, pair_size: int = 128, *, backend: str = "auto") -> None:
        super().__init__()
        hidden_size = 128
        self.input_projection = nn.Linear(4, hidden_size, bias=False)
        self.block = OFoldNAConstraintSubstructureBlock(
            hidden_size=hidden_size,
            num_attention_heads=4,
            intermediate_size=hidden_size * 4,
            dropout=0.1,
            backend=backend,
        )
        self.output_projection = nn.Linear(hidden_size, pair_size, bias=False)

    def forward(self, substructure: Tensor) -> Tensor:
        flattened: Tensor
        if isinstance(substructure, NestedTensor):
            pair_counts = substructure.element_sizes()[:, :2].prod(dim=-1)
            flattened = cast(Tensor, substructure.packed_with_lengths(substructure.values(), pair_counts))
        else:
            flattened = substructure.flatten(-3, -2)
        hidden = self.block(self.input_projection(flattened))
        output = self.output_projection(hidden)
        if isinstance(substructure, NestedTensor):
            return substructure.packed_with_static_tail(cast(NestedTensor, output).values())
        return output.unflatten(-2, substructure.shape[-3:-1])


class OFoldNAConstraintEmbeddings(nn.Module):
    r"""Project and combine pocket, token-contact, atom-contact, and substructure constraints."""

    def __init__(self, pair_size: int = 128, *, backend: str = "auto") -> None:
        super().__init__()
        self.pocket_projection = nn.Linear(1, pair_size, bias=False)
        self.token_contact_projection = nn.Linear(2, pair_size, bias=False)
        self.atom_contact_projection = nn.Linear(2, pair_size, bias=False)
        self.substructure_embeddings = OFoldNAConstraintSubstructureEmbeddings(pair_size, backend=backend)

    def forward(
        self,
        pocket: Tensor,
        token_contact: Tensor,
        atom_contact: Tensor,
        substructure: Tensor,
    ) -> Tensor:
        return (
            self.pocket_projection(pocket)
            + self.token_contact_projection(token_contact)
            + self.atom_contact_projection(atom_contact)
            + self.substructure_embeddings(substructure)
        )


class OFoldNASecondaryStructureEmbedder(nn.Module):
    r"""
    Embed available secondary-structure contact maps into a pair update.

    Args:
        pair_size: Width of the trunk pair representation.
        config: Secondary-structure embedder configuration.
        backend: Operator provider.
    """

    def __init__(
        self,
        pair_size: int,
        config: OFoldNASecondaryStructureConfig,
        *,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.pair_norm = LayerNorm(pair_size, backend=backend)
        self.pair_projection = nn.Linear(pair_size, config.hidden_size, bias=False)
        self.input_projection = FactorizedPairLinear(
            pair_size=2,
            token_size=len(TOKENS),
            output_size=config.hidden_size,
            pair_prefix_size=0,
            bias=False,
            backend=backend,
        )
        self.pair_update_stack = TrianglePairUpdateStack(
            num_blocks=config.num_blocks,
            pair_size=config.hidden_size,
            triangle_multiplication_hidden_size=config.triangle_multiplication_hidden_size,
            triangle_attention_head_size=config.triangle_attention_head_size,
            num_triangle_attention_heads=config.num_triangle_attention_heads,
            expansion=config.expansion,
            dropout=config.dropout,
            backend=backend,
        )
        self.hidden_norm = LayerNorm(config.hidden_size, backend=backend)
        self.activation = nn.ReLU()
        self.output_projection = nn.Linear(config.hidden_size, pair_size, bias=False)

    def forward(
        self,
        pair: Tensor,
        token_features: Tensor,
        contacts: Tensor,
        mask: Tensor,
        *,
        pair_mask: Tensor,
    ) -> Tensor:
        r"""
        Return the mean update across the supplied secondary-structure sources.

        Args:
            pair: Trunk pair representation with shape ``(..., N, N, C_pair)``.
            token_features: Token identity, MSA profile, and deletion mean with shape ``(..., N, 2 * len(TOKENS) + 1)``.
            contacts: Secondary-structure maps with shape ``(..., K, N, N)``.
            mask: Available tokens per source with shape ``(..., K, N)``.
            pair_mask: Valid-token pair mask with shape ``(..., N, N)``.

        Returns:
            Secondary-structure update with the same shape as ``pair``.
        """
        num_tokens = token_features.shape[-2]
        if contacts.ndim != pair.ndim or contacts.shape[-2:] != (num_tokens, num_tokens):
            fail("value_invalid", RequestRef("secondary_structure", str(tuple(contacts.shape))))
        if mask.shape != contacts.shape[:-1] or contacts.shape[:-3] != pair.shape[:-3] or not contacts.shape[-3]:
            fail("value_invalid", RequestRef("secondary_structure_mask", str(tuple(mask.shape))))
        num_classes = len(TOKENS)
        residue_features = token_features[..., :num_classes]
        residue_class = residue_features.argmax(dim=-1)
        token_one_hot = torch.nn.functional.one_hot(residue_class, num_classes).to(dtype=pair.dtype)
        projected_pair = self.pair_projection(self.pair_norm(pair))
        update = torch.zeros_like(projected_pair)
        for source_contacts, token_valid in zip(contacts.unbind(dim=-3), mask.unbind(dim=-2)):
            token_valid = token_valid.bool()
            available = pair_mask.bool() & token_valid[..., :, None] & token_valid[..., None, :]
            contact = project_model_features(
                source_contacts,
                available,
                feature="OFoldNA secondary structure",
            )
            pair_features = torch.stack((contact, available.to(dtype=pair.dtype)), dim=-1)
            condition = self.input_projection(pair_features, token_one_hot)
            conditioned_pair = projected_pair + condition * available.unsqueeze(-1)
            conditioned_pair = self.pair_update_stack(conditioned_pair, pair_mask=pair_mask)
            update = update + self.hidden_norm(conditioned_pair)
        return self.output_projection(self.activation(update / (contacts.shape[-3] + 1e-7)))


class OFoldNANoisyStructureEmbedder(nn.Module):
    r"""
    Embed representative-atom distances and the current OFoldNA pair state.

    Args:
        pair_size: Width of the trunk pair representation. The released graph
            splits it into two equal projected halves.
        min_distance: First strict-open distance-bin lower edge in angstroms.
        max_distance: Last finite distance-bin lower edge in angstroms.
        num_distogram_bins: Number of strict-open distance bins.
        backend: Operator provider.
    """

    def __init__(
        self,
        pair_size: int = 128,
        min_distance: float = 3.25,
        max_distance: float = 50.75,
        num_distogram_bins: int = 39,
        *,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        if pair_size % 2:
            fail("value_invalid", RequestRef("pair_size", str(pair_size)), invariant="even")
        half_size = pair_size // 2
        self.pair_norm = LayerNorm(pair_size, backend=backend)
        self.min_distance = min_distance
        self.max_distance = max_distance
        self.num_distogram_bins = num_distogram_bins
        self.pair_projection = nn.Linear(pair_size, half_size, bias=False)
        self.structure_projection = nn.Linear(num_distogram_bins + 1, half_size, bias=False)
        self.transition = Transition(pair_size, expansion=2, backend=backend)

    def forward(
        self,
        pair: Tensor,
        structure_rep_positions: Tensor,
        structure_rep_mask: Tensor,
        *,
        add_noise: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        r"""
        Return one structure-conditioned pair update.

        Args:
            pair: Current pair state with shape ``(..., N, N, C_pair)``.
            structure_rep_positions: Representative coordinates with shape
                ``(..., N, 3)`` in angstroms.
            structure_rep_mask: Valid-coordinate mask with shape ``(..., N)``.
            add_noise: Standard deviation of optional Gaussian distance noise
                in angstroms.
            generator: Random generator used for the optional distance noise.

        Returns:
            Pair update with the same shape as ``pair``. Examples without any
                valid structure coordinate receive exactly zero.
        """
        structure_rep_positions = project_model_coordinates(
            structure_rep_positions,
            structure_rep_mask.to(torch.bool),
            feature="OFoldNA noisy structure conditioning",
        )
        distance = pairwise_distance(structure_rep_positions).unsqueeze(-1)
        if add_noise > 0.0:
            distance = (
                distance
                + draw_normal(
                    distance.shape,
                    device=distance.device,
                    dtype=distance.dtype,
                    generator=generator,
                )
                * add_noise
            )
        valid_pair = (structure_rep_mask.bool().unsqueeze(-1) & structure_rep_mask.bool().unsqueeze(-2)).unsqueeze(-1)
        lower_bins = torch.linspace(
            self.min_distance,
            self.max_distance,
            self.num_distogram_bins,
            device=distance.device,
            dtype=distance.dtype,
        )
        upper_bins = torch.cat((lower_bins[1:], lower_bins.new_tensor([torch.inf])))
        distance_bins = ((distance > lower_bins) & (distance < upper_bins)).to(dtype=pair.dtype)
        structure_features = torch.cat(
            (
                distance_bins * valid_pair.to(dtype=pair.dtype),
                valid_pair.to(dtype=pair.dtype),
            ),
            dim=-1,
        )
        hidden = torch.cat(
            (
                self.pair_projection(self.pair_norm(pair)),
                self.structure_projection(structure_features),
            ),
            dim=-1,
        )
        update = self.transition(hidden)
        has_valid_input = valid_pair.any(dim=(-3, -2, -1), keepdim=True)
        return update * has_valid_input.to(dtype=update.dtype)


class OFoldNATfgPotential(TfgPotential):
    r"""
    Compose OFoldNA's released training-free chemical potential.

    Static molecular geometry is prepared by a OFoldNA processor and supplied
    through [`OFoldNATfgFeatures`][]. The module owns only tensor equations and
    can therefore follow ordinary module device and dtype placement.

    Args:
        features: Static molecular geometry aligned to the model atom axis.
        guidance: Enabled terms, schedules, and predictor-corrector controls.
        backend: Operator provider.
    """

    _coordinate_feature = "OFoldNA model-state coordinates"

    def _potential_classes(self) -> dict[str, type[nn.Module]]:
        r"""Return the OFoldNA potential subclasses composed by this class."""
        return {
            "vina_steric": OFoldNAVinaStericPotential,
            "experimental_torsion": OFoldNAExperimentalTorsionPotential,
            "interchain_bond": OFoldNAInterchainBondPotential,
            "pairwise_distance": OFoldNAPairwiseDistancePotential,
            "chiral_atom": OFoldNAChiralAtomPotential,
            "stereobond": OFoldNAStereobondPotential,
            "planar_improper": OFoldNAPlanarImproperPotential,
            "linear_bond": OFoldNALinearBondPotential,
        }


class OFoldNAVinaStericPotential(TfgVinaStericPotential):
    r"""
    Penalize steric overlap between non-covalently connected OFoldNA chains.

    Args:
        atom_chain: Chain index for every atom.
        atom_vdw_radius: Van-der-Waals radius for every atom.
        interchain_bond_index: Covalent interchain atom pairs with shape ``(2, M)``.
    """

    _coordinate_feature = "OFoldNA model-state coordinates"


class OFoldNAExperimentalTorsionPotential(TfgExperimentalTorsionPotential):
    r"""
    Apply OFoldNA's RDKit experimental-torsion cosine series.

    Args:
        atom_index: Torsion atom quadruples with shape ``(4, M)``.
        force_constant: Six Fourier force constants per torsion.
        sign: Six Fourier signs per torsion.
        backend: Operator provider.
    """

    _coordinate_feature = "OFoldNA model-state coordinates"


class OFoldNAInterchainBondPotential(TfgInterchainBondPotential):
    r"""
    Apply the released upper-bound energy to covalent interchain bonds.

    Args:
        atom_index: Interchain atom pairs with shape ``(2, M)``.
    """

    _coordinate_feature = "OFoldNA model-state coordinates"


class OFoldNAPairwiseDistancePotential(TfgPairwiseDistancePotential):
    r"""
    Apply component-local bond, angle, and clash distance bounds.

    Args:
        atom_index: Atom pairs with shape ``(2, M)``.
        lower_bound: RDKit lower distance bounds.
        upper_bound: RDKit upper distance bounds.
        is_bond: Whether each pair is a direct bond.
        is_angle: Whether each pair spans a bond angle.
        atom_vdw_radius: Van-der-Waals radius for every model atom.
    """

    _coordinate_feature = "OFoldNA model-state coordinates"


class OFoldNAChiralAtomPotential(TfgChiralAtomPotential):
    r"""
    Preserve tetrahedral stereochemistry during OFoldNA sampling.

    Args:
        atom_index: Chiral dihedral quadruples with shape ``(4, M)``.
        orientation: Reference signs for the chiral dihedrals.
        atom_chain: Chain index for every model atom.
        backend: Operator provider.
    """

    _coordinate_feature = "OFoldNA model-state coordinates"


class OFoldNAStereobondPotential(TfgStereobondPotential):
    r"""
    Preserve declared E/Z double-bond geometry.

    Args:
        atom_index: Stereo-bond dihedral quadruples with shape ``(4, M)``.
        orientation: ``1`` for the reference trans-like orientation and ``0`` otherwise.
        backend: Operator provider.
    """

    _coordinate_feature = "OFoldNA model-state coordinates"


class OFoldNAPlanarImproperPotential(TfgPlanarImproperPotential):
    r"""
    Penalize non-planar three-neighbor sp2 centers.

    Args:
        atom_index: Improper-dihedral atom quadruples with shape ``(4, M)``.
    """

    _coordinate_feature = "OFoldNA model-state coordinates"


class OFoldNALinearBondPotential(TfgLinearBondPotential):
    r"""
    Keep substituents around non-aromatic triple bonds linear.

    Args:
        atom_index: Angle triples with shape ``(3, M)``.
    """

    _coordinate_feature = "OFoldNA model-state coordinates"


class OFoldNAVinaStericTerm(TfgVinaStericTerm):
    r"""
    Configure the interchain Vina steric TFG term.

    Attributes:
        interval: Evaluate every this many diffusion transitions.
        weight: Energy weight or normalized-time schedule.
        buffer: Fractional active-pair threshold below the van-der-Waals
            equilibrium distance.
    """


class OFoldNAExperimentalTorsionTerm(TfgExperimentalTorsionTerm):
    r"""
    Configure the experimental-torsion TFG term.

    Attributes:
        interval: Evaluate every this many diffusion transitions.
        weight: Energy weight or normalized-time schedule.
    """


class OFoldNAInterchainBondTerm(TfgInterchainBondTerm):
    r"""
    Configure the covalent interchain-bond TFG term.

    Attributes:
        interval: Evaluate every this many diffusion transitions.
        weight: Energy weight or normalized-time schedule.
        buffer: Flat-bottom upper bond distance in angstroms, or its schedule.
    """


class OFoldNAPairwiseDistanceTerm(TfgPairwiseDistanceTerm):
    r"""
    Configure the component-local bond, angle, and clash TFG term.

    Attributes:
        interval: Evaluate every this many diffusion transitions.
        weight: Energy weight or normalized-time schedule.
        enable_projection: Whether this term participates in projection.
        bond_buffer: Fractional slack for direct-bond bounds, or its schedule.
        angle_buffer: Fractional slack for angle-derived bounds, or its schedule.
        clash_buffer: Fractional slack for non-bonded lower bounds, or its schedule.
    """


class OFoldNAChiralAtomTerm(TfgChiralAtomTerm):
    r"""
    Configure the tetrahedral-chirality TFG term.

    Attributes:
        interval: Evaluate every this many diffusion transitions.
        weight: Energy weight or normalized-time schedule. Projection is
            independent of this weight.
        enable_projection: Whether this term participates in projection.
        buffer: Minimum signed chiral angle in radians, or its schedule.
        scale_x: Preserve affected-chain radii of gyration after projection.
    """


class OFoldNAStereobondTerm(TfgStereobondTerm):
    r"""
    Configure the stereogenic double-bond TFG term.

    Attributes:
        interval: Evaluate every this many diffusion transitions.
        weight: Energy weight or normalized-time schedule.
        buffer: Angular tolerance in radians, or its schedule.
    """


class OFoldNAPlanarImproperTerm(TfgPlanarImproperTerm):
    r"""
    Configure the planar-improper TFG term.

    Attributes:
        interval: Evaluate every this many diffusion transitions.
        weight: Energy weight or normalized-time schedule.
    """


class OFoldNALinearBondTerm(TfgLinearBondTerm):
    r"""
    Configure the linear-bond TFG term.

    Attributes:
        interval: Evaluate every this many diffusion transitions.
        weight: Energy weight or normalized-time schedule.
        buffer: Angular tolerance in radians, or its schedule.
    """


class OFoldNAExponentialInterpolation(ExponentialInterpolation):
    r"""
    Exponentially interpolate one scalar TFG parameter over normalized diffusion time.

    OFoldNA uses time one for the first, noisiest transition and approaches
    time zero at the end of sampling.

    Attributes:
        start: Value at normalized time zero.
        end: Value at normalized time one.
        alpha: Exponential warping strength. Zero selects linear interpolation.
    """


class OFoldNAConfidenceHead(ConfidenceHead):
    r"""
    Confidence head of the released OFoldNA model.

    Layer-normalizes the clamped single representation before the Pairformer stack, which adds a
    learned affine layer the shared head has no equivalent for, and supplies the OFoldNA pair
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
            A [`OFoldNAConfidencePairEmbedder`][ofoldx.models.ofoldna.model.OFoldNAConfidencePairEmbedder].
        """
        return OFoldNAConfidencePairEmbedder(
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
            A [`OFoldNAPairConfidenceProjector`][ofoldx.models.ofoldna.model.OFoldNAPairConfidenceProjector].
        """
        return OFoldNAPairConfidenceProjector(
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


class OFoldNAConfidencePairEmbedder(ConfidencePairEmbedder):
    r"""
    Confidence pair embedder of the released OFoldNA head.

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


class OFoldNAPairConfidenceProjector(PairConfidenceProjector):
    r"""
    Pair confidence projector of the released OFoldNA head.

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


class OFoldNASecondaryStructureHead(nn.Module):
    r"""
    Predict symmetric secondary-structure pair logits.

    Args:
        pair_size: Width of the trunk pair representation.
        backend: Operator provider.
    """

    def __init__(self, pair_size: int, *, backend: str = "auto") -> None:
        super().__init__()
        self.norm = LayerNorm(pair_size, backend=backend)
        self.projection = nn.Linear(pair_size, pair_size)
        self.input_projection = nn.Linear(pair_size, 4 * pair_size)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(0.1)
        self.output_projection = nn.Linear(4 * pair_size, 1)

    def forward(self, pair: Tensor) -> Tensor:
        pair = self.projection(self.norm(pair))
        pair = 0.5 * (pair + pair.transpose(-2, -3))
        return self.output_projection(self.dropout(self.activation(self.input_projection(pair)))).squeeze(-1)


def ofoldna_contact_probability(distogram_logits: Tensor) -> Tensor:
    r"""Decode the probability of distance below 8 Å."""
    return confidence_contact_probability(distogram_logits)


def ofoldna_confidence_summary(
    output: OFoldNASamplingOutput,
    input: OFoldNAInput,
    *,
    contact_probability: Tensor | None = None,
    backend: str = "auto",
) -> dict[str, Tensor]:
    r"""
    Decode OFoldNA confidence predictions for one molecular assembly.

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
    if not isinstance(output, OFoldNASamplingOutput):
        output = OFoldNASamplingOutput(**output)
    coordinates = project_model_coordinates(
        output.coordinates,
        input.atom_mask.to(torch.bool).unsqueeze(-2) & torch.ones_like(output.coordinates[..., 0], dtype=torch.bool),
        feature="OFoldNA confidence coordinates",
    )
    return confidence_summary(
        output,
        input,
        coordinates,
        contact_probability=contact_probability,
        backend=backend,
    )


def _gather_ofoldna_structure_target(
    target: OFoldNAStructureTarget,
    input: OFoldNAInput,
) -> tuple[Tensor, Tensor]:
    r"""Gather canonical structure truth onto the current model atom axis."""
    return gather_model_coordinates(
        target.coordinates,
        target.coordinate_mask,
        input.atom_index,
        input.atom_mask,
    )


def _project_ofoldna_templates(
    templates: OFoldNATemplateFeatures, *, pair_mask: Tensor | None = None
) -> OFoldNATemplateFeatures:
    r"""Exclude unavailable derived template payload before numerical lowering."""
    template = cast(OFoldNATemplateFeatures, cast(TensorClass, templates).clone(recurse=False))
    pseudo_mask = template.pseudo_beta_mask.to(torch.bool)
    frame_mask = template.backbone_frame_mask.to(torch.bool)
    if pair_mask is not None:
        pseudo_mask = pseudo_mask & pair_mask.to(torch.bool).unsqueeze(-3)
        frame_mask = frame_mask & pair_mask.to(torch.bool).unsqueeze(-3)
    template.distogram = project_model_features(
        template.distogram,
        pseudo_mask[..., None],
        feature="OFoldNA template distogram",
    )
    template.unit_vector = project_model_features(
        template.unit_vector,
        frame_mask[..., None],
        feature="OFoldNA template vectors",
    )
    return template


@tensorclass
class OFoldNATemplateFeatures:
    r"""
    Template features for OFoldNA.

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


@tensorclass
class OFoldNATfgFeatures:
    r"""
    Static molecular geometry consumed by OFoldNA training-free guidance.

    Index tensors are unbatched and use the model atom axis.

    Attributes:
        atom_chain: Chain index for every model atom with shape ``(A,)``.
        atom_vdw_radius: Van-der-Waals radius for every model atom with shape ``(A,)``.
        interchain_bond_index: Covalent interchain atom pairs with shape ``(2, M_bond)``.
        pairwise_distance_index: Component-local atom pairs with shape ``(2, M_pair)``.
        pairwise_distance_lower_bound: RDKit lower bounds with shape ``(M_pair,)``.
        pairwise_distance_upper_bound: RDKit upper bounds with shape ``(M_pair,)``.
        pairwise_distance_is_bond: Direct-bond mask with shape ``(M_pair,)``.
        pairwise_distance_is_angle: Bond-angle endpoint mask with shape ``(M_pair,)``.
        experimental_torsion_index: Torsion atom quadruples with shape ``(4, M_torsion)``.
        experimental_torsion_force_constant: Six Fourier force constants per torsion.
        experimental_torsion_sign: Six Fourier signs per torsion.
        linear_bond_index: Linear-angle atom triples with shape ``(3, M_linear)``.
        chiral_index: Chiral atom quadruples with shape ``(4, M_chiral)``.
        chiral_orientation: Reference chiral signs with shape ``(M_chiral,)``.
        stereobond_index: Stereo-bond quadruples with shape ``(4, M_stereo)``.
        stereobond_orientation: Reference stereo classes with shape ``(M_stereo,)``.
        planar_improper_index: Planar-improper quadruples with shape ``(4, M_planar)``.
    """

    atom_chain: Tensor
    atom_vdw_radius: Tensor
    interchain_bond_index: Tensor
    pairwise_distance_index: Tensor
    pairwise_distance_lower_bound: Tensor
    pairwise_distance_upper_bound: Tensor
    pairwise_distance_is_bond: Tensor
    pairwise_distance_is_angle: Tensor
    experimental_torsion_index: Tensor
    experimental_torsion_force_constant: Tensor
    experimental_torsion_sign: Tensor
    linear_bond_index: Tensor
    chiral_index: Tensor
    chiral_orientation: Tensor
    stereobond_index: Tensor
    stereobond_orientation: Tensor
    planar_improper_index: Tensor


@dataclass(frozen=True)
class OFoldNAAtomContact:
    r"""
    Set an upper distance bound between two atoms.

    Attributes:
        atom_a: First atom occurrence.
        atom_b: Second atom occurrence.
        max_distance: Maximum distance in angstroms.
    """

    atom_a: AtomSite
    atom_b: AtomSite
    max_distance: float

    def __post_init__(self) -> None:
        if self.atom_a == self.atom_b:
            fail("value_invalid", RequestRef("atom_b", str(self.atom_b)), invariant="distinct_atoms")
        if self.max_distance <= 0:  # [0, 0] is indistinguishable from no contact
            fail("value_invalid", RequestRef("max_distance", str(self.max_distance)))


@dataclass(frozen=True)
class OFoldNATokenContact:
    r"""
    Set an upper distance bound between token-level endpoints.

    Attributes:
        endpoint_a: First residue or atom endpoint.
        endpoint_b: Second residue or atom endpoint.
        max_distance: Maximum token-center distance in angstroms.

    Two atom endpoints are the atom channel (``OFoldNAAtomContact``).
    """

    endpoint_a: ComponentRef | AtomSite
    endpoint_b: ComponentRef | AtomSite
    max_distance: float

    def __post_init__(self) -> None:
        if isinstance(self.endpoint_a, AtomSite) and isinstance(self.endpoint_b, AtomSite):
            fail("value_invalid", RequestRef("endpoint_b", str(self.endpoint_b)), invariant="atom_channel")
        if self.max_distance <= 0:  # [0, 0] is indistinguishable from no contact
            fail("value_invalid", RequestRef("max_distance", str(self.max_distance)))


@dataclass(frozen=True)
class OFoldNAPocket:
    r"""
    Condition one binder chain to contact a set of residues.

    Attributes:
        binder: Molecular instance ID of the binder chain.
        contact_residues: Target residue occurrences outside the binder chain.
        max_distance: Maximum binder-to-residue distance in angstroms.
    """

    binder: str
    contact_residues: tuple[ComponentRef, ...]
    max_distance: float

    def __post_init__(self) -> None:
        if not self.contact_residues:
            fail("value_invalid", RequestRef("contact_residues", "()"))
        if self.max_distance <= 0:
            fail("value_invalid", RequestRef("max_distance", str(self.max_distance)))
        for residue in self.contact_residues:
            if residue.instance == self.binder:
                fail("value_invalid", RequestRef("contact_residues", str(residue)), invariant="outside_binder")


class OFoldNATrunkOutput(NamedTuple):
    r"""Named representations returned by the OFoldNA recycling trunk."""

    token_embedding: Tensor
    single: Tensor
    pair: Tensor
    relative_features: RelativePositionBuckets


@tensorclass
class OFoldNAStructureTarget:
    r"""
    Canonical structure truth for OFoldNA training.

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
class OFoldNAInput:
    r"""
    Input tensors for OFoldNA.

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
        esm_tokens: Canonical ESM2 tokens for distinct encoded protein sequences,
            with shape ``(B, E, L)``.
        esm_mask: Valid ESM2 sequence-token mask with shape ``(B, E, L)``.
        token_to_esm_residue: Flattened ESM sequence/residue index for each
            model token with shape ``(B, N)``.
        token_has_esm: Protein-token mask with shape ``(B, N)``.
        pocket: Directed pocket-distance features with shape ``(B, N, N, 1)``
            in angstroms.
        token_contact: Token-contact distance features with shape
            ``(B, N, N, 2)`` in angstroms.
        atom_contact: Atom-contact distance features with shape
            ``(B, N, N, 2)`` in angstroms.
        substructure: Substructure-condition features with shape
            ``(B, N, N, 4)``.
        structure_rep_positions: Explicit representative-token structure
            coordinates with shape ``(B, N, 3)`` in angstroms.
        structure_rep_mask: Valid explicit structure-coordinate mask with shape
            ``(B, N)``.
        template_features: Four template slots for models with a template embedder. The processor pads these
            slots even when no template evidence is supplied. Models without a template embedder expect ``None``.
        tfg_features: Optional static geometry prepared for training-free guidance.
        atom_is_polymer: Whether each model atom belongs to a polymer instance, with shape ``(B, A)``.
        atom_index: Canonical atom index for each model atom with shape ``(B, A)``.
        secondary_structure: Secondary-structure contact maps with shape ``(B, K, N, N)``.
        secondary_structure_mask: Available tokens for each source with shape ``(B, K, N)``.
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
    esm_tokens: Tensor = field(metadata={"ragged_dims": (0, 1)})
    esm_mask: Tensor = field(metadata={"ragged_dims": (0, 1)})
    token_to_esm_residue: Tensor = field()
    token_has_esm: Tensor = field()
    pocket: Tensor = field(metadata={"ragged_dims": (0, 1)})
    token_contact: Tensor = field(metadata={"ragged_dims": (0, 1)})
    atom_contact: Tensor = field(metadata={"ragged_dims": (0, 1)})
    substructure: Tensor = field(metadata={"ragged_dims": (0, 1)})
    structure_rep_positions: Tensor = field()
    structure_rep_mask: Tensor = field()
    template_features: OFoldNATemplateFeatures | None = field()
    tfg_features: OFoldNATfgFeatures | None = field()
    atom_is_polymer: Tensor = field()
    atom_index: Tensor = field()
    secondary_structure: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1, 2)})
    secondary_structure_mask: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})


class OFoldNABaseSamplingOutput(TensorCollection):
    r"""
    Predictions from one OFoldNA denoising or sampling call.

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


class OFoldNASamplingOutput(OFoldNABaseSamplingOutput):
    r"""
    Predictions from one OFoldNA denoising or sampling call.

    Attributes:
        secondary_structure_logits: Symmetric per-token-pair logits with shape ``(B, N, N)``.
    """

    secondary_structure_logits: Tensor


class OFoldNAOutput(OFoldNABaseSamplingOutput):
    r"""
    Predictions from one OFoldNA training denoising pass.

    Attributes:
        augmented_target_coordinates: Training targets after rigid augmentation,
            with shape ``(B, S, A, 3)`` in angstroms.
        noise_level: Training noise standard deviations with shape ``(B, S)`` in
            angstroms.
    """

    augmented_target_coordinates: Tensor
    noise_level: Tensor


@dataclass(frozen=True)
class OFoldNATfgGuidance(TfgGuidance):
    r"""
    Configure OFoldNA training-free chemical guidance.

    ``OFoldNATfgGuidance()`` is the released enabled configuration. Set an
    individual term to ``None`` to remove it.

    Attributes:
        rho: Strength of the gradient propagated through the denoiser to noisy
            coordinates.
        mu: Direct clean-coordinate log-probability ascent step size.
        monte_carlo_std: Standard deviation of clean-coordinate perturbations
            used for Monte Carlo smoothing.
        num_monte_carlo_samples: Number of Monte Carlo perturbations when the
            standard deviation is nonzero.
        num_outer_steps: TFG predictor-corrector iterations per diffusion transition.
        num_inner_steps: Direct clean-coordinate refinement iterations per outer step.
        num_projection_outer_steps: Passes over the chiral-then-pairwise projection order.
        num_projection_inner_steps: Projection updates for each enabled projection term.
        vina_steric: Interchain Vina steric term, or ``None``.
        experimental_torsion: Experimental-torsion term, or ``None``.
        interchain_bond: Covalent interchain-bond term, or ``None``.
        pairwise_distance: Component-local distance term, or ``None``.
        chiral_atom: Tetrahedral-chirality term, or ``None``.
        stereobond: Stereogenic double-bond term, or ``None``.
        planar_improper: Planar-improper term, or ``None``.
        linear_bond: Linear-bond term, or ``None``.
    """

    rho: float = 0.0
    mu: float = 0.1
    monte_carlo_std: float = 0.0
    num_monte_carlo_samples: int = 1
    num_outer_steps: int = 1
    num_inner_steps: int = 20
    num_projection_outer_steps: int = 2
    num_projection_inner_steps: int = 10
    vina_steric: OFoldNAVinaStericTerm | None = field(default_factory=lambda: OFoldNAVinaStericTerm())
    experimental_torsion: OFoldNAExperimentalTorsionTerm | None = field(
        default_factory=lambda: OFoldNAExperimentalTorsionTerm()
    )
    interchain_bond: OFoldNAInterchainBondTerm | None = field(default_factory=lambda: OFoldNAInterchainBondTerm())
    pairwise_distance: OFoldNAPairwiseDistanceTerm | None = field(default_factory=lambda: OFoldNAPairwiseDistanceTerm())
    chiral_atom: OFoldNAChiralAtomTerm | None = field(default_factory=lambda: OFoldNAChiralAtomTerm())
    stereobond: OFoldNAStereobondTerm | None = field(default_factory=lambda: OFoldNAStereobondTerm())
    planar_improper: OFoldNAPlanarImproperTerm | None = field(default_factory=lambda: OFoldNAPlanarImproperTerm())
    linear_bond: OFoldNALinearBondTerm | None = field(default_factory=lambda: OFoldNALinearBondTerm())
