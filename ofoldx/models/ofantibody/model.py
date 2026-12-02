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

r"""PyTorch OFAntibody model."""

from __future__ import annotations

import math
import operator
from collections.abc import Callable
from dataclasses import field
from typing import Any, NamedTuple

import torch
import torch.nn.functional as F
from tensordict import tensorclass
from torch import Tensor, nn

from ...data.atom import LocalAtomGeometry
from ...data.tokenization import TOKENS
from ...errors import RequestRef, fail
from ...functions import pair_mask_from_token_mask, weighted_mean
from ...functions.atom.coordinates import project_coordinates
from ...functions.diffusion.sampling import draw_normal, draw_normal_like
from ...functions.embedding import RelativePositionBuckets, generate_relative_position_features
from ...functions.geometry import apply_rigid_transform, uniform_random_rotation
from ...metrics import (
    categorical_expectation,
    categorical_mean,
    categorical_probability_below,
    plddt_from_logits,
    protenix_ranking_score,
    resolved_probability_from_logits,
)
from ...metrics.confidence import (
    confidence_bin_centers,
    confidence_chain_gpde,
    confidence_chain_plddt,
    confidence_has_clash,
    confidence_tm_scores,
)
from ...modules.atom import (
    AtomConditioner,
    AtomPairEncoder,
    AtomToTokenEncoder,
    CoordinateAtomToTokenEncoder,
    LocalAtomWindowing,
    TokenToAtomDecoder,
    TrunkToAtomConditioning,
)
from ...modules.attention import PerBlockPairBiasProjection
from ...modules.denoiser.coordinate import DenoisingConditioner
from ...modules.diffusion import CoordinateEdmSampler, EdmPreconditioner, EdmScheduler
from ...modules.diffusion.sampling import CoordinateDenoiseContext, denoise_coordinates
from ...modules.diffusion.types import CoordinateDenoiseFn, CoordinateDenoisingInput
from ...modules.embedding import RelativePositionEmbedder
from ...modules.head import ConfidencePairEmbedder, DistogramHead
from ...modules.msa import MsaEncoder
from ...modules.normalization import LayerNorm
from ...modules.pair import TrianglePairUpdateStack
from ...modules.pairformer import PairformerStack
from ...modules.transformer import (
    NormalizedKeyAtomCrossAttentionTransformerEncoderBlock,
    PairBiasedConditionedTransformerEncoder,
)
from ..base import Model
from ..confidence import NormalizedConfidenceHead, SymmetrizedPairConfidenceProjector
from ..processing import (
    gather_model_coordinates,
    project_model_coordinates,
    project_model_features,
)
from ..tensors import TensorCollection
from .config import OFAntibodyConfig, OFAntibodyHeadName


class OFAntibodyModel(Model):
    r"""
    Generate docked antigen--antibody structures and confidence predictions with OFAntibody.

    ``denoise`` evaluates explicitly supplied noisy coordinates at given noise levels.
    ``sample`` returns [`OFAntibodySamplingOutput`][].
    [`OFAntibodyBackbonePipeline`][ofoldx.models.ofantibody.OFAntibodyBackbonePipeline] prepares inputs and
    decodes sampling tensors into public results.

    Args:
        config: Model architecture configuration.

    Examples:
        >>> import torch
        >>> from ofoldx.models.ofantibody import OFAntibodyConfig, OFAntibodyModel
        >>> with torch.device("meta"):
        ...     model = OFAntibodyModel(OFAntibodyConfig())
        >>> model.training
        True
    """

    config_class = OFAntibodyConfig
    config: OFAntibodyConfig

    def __init__(self, config: OFAntibodyConfig | None = None) -> None:
        config = self.config_class() if config is None else config
        config.validate()
        super().__init__(config)
        self.input_embeddings = OFAntibodyInputEmbeddings(
            config.single_size,
            config.atom_feature_size,
            atom_hidden_size=config.input_embeddings.atom_hidden_size,
            atom_pair_hidden_size=config.input_embeddings.atom_pair_hidden_size,
            num_atom_encoder_blocks=config.input_embeddings.num_atom_encoder_blocks,
            num_atom_encoder_attention_heads=config.input_embeddings.num_atom_encoder_attention_heads,
            num_query_atoms=config.input_embeddings.num_query_atoms,
            num_key_atoms=config.input_embeddings.num_key_atoms,
            backend="auto",
        )
        input_feature_size = config.token_feature_size + config.design_feature_size
        token_embedding_size = config.single_size + input_feature_size
        relative_position_size = 4 * config.max_relative_residue + 2 * config.max_relative_chain + 7
        self.single_init_projection = nn.Linear(token_embedding_size, config.single_size, bias=False)
        self.pair_left_projection = nn.Linear(config.single_size, config.pair_size, bias=False)
        self.pair_right_projection = nn.Linear(config.single_size, config.pair_size, bias=False)
        self.relative_position_embedder = RelativePositionEmbedder(
            relative_position_size,
            config.pair_size,
        )
        self.token_bond_projection = nn.Linear(1, config.pair_size, bias=False)
        self.pair_recycle_norm = LayerNorm(config.pair_size)
        self.pair_recycle_projection = nn.Linear(config.pair_size, config.pair_size, bias=False)
        self.single_recycle_norm = LayerNorm(config.single_size)
        self.single_recycle_projection = nn.Linear(config.single_size, config.single_size, bias=False)
        self.constraint_embeddings = OFAntibodyConstraintEmbeddings(
            pair_size=config.pair_size,
            hidden_size=config.constraint_embeddings.hidden_size,
            num_blocks=config.constraint_embeddings.num_blocks,
            num_distogram_bins=config.constraint_embeddings.num_distogram_bins,
            min_distance=config.constraint_embeddings.min_distance,
            max_distance=config.constraint_embeddings.max_distance,
            dropout=config.constraint_embeddings.dropout,
            backend="auto",
        )
        self.msa_trunk = MsaEncoder(
            msa_size=config.trunk.msa_size,
            pair_size=config.pair_size,
            msa_vocab_size=len(TOKENS),
            token_feature_size=token_embedding_size,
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
            backend="auto",
        )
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
            backend="auto",
        )
        self.coordinate_denoiser = OFAntibodyMultiheadDenoiser(
            num_common_blocks=config.denoiser.num_common_blocks,
            num_head_blocks=config.denoiser.num_head_blocks,
            num_token_encoder_attention_heads=config.denoiser.num_token_encoder_attention_heads,
            heads=config.denoiser.heads,
            default_head=config.denoiser.default_head,
            sigma_data=config.denoiser.sigma_data,
            atom_hidden_size=config.denoiser.atom_hidden_size,
            atom_pair_hidden_size=config.denoiser.atom_pair_hidden_size,
            token_hidden_size=config.denoiser.token_hidden_size,
            single_size=config.single_size,
            pair_size=config.pair_size,
            token_feature_size=token_embedding_size,
            normalized_feature_size=input_feature_size,
            relative_position_size=relative_position_size,
            atom_feature_size=config.atom_feature_size,
            num_atom_encoder_blocks=config.denoiser.num_atom_encoder_blocks,
            num_atom_encoder_attention_heads=config.denoiser.num_atom_encoder_attention_heads,
            num_atom_decoder_blocks=config.denoiser.num_atom_decoder_blocks,
            num_atom_decoder_attention_heads=config.denoiser.num_atom_decoder_attention_heads,
            num_query_atoms=config.denoiser.num_query_atoms,
            num_key_atoms=config.denoiser.num_key_atoms,
            backend="auto",
        )
        self.coordinate_sampler = OFAntibodyEdmSampler(
            scheduler=EdmScheduler(
                max_noise_level=config.sampler.max_noise_level,
                min_noise_level=config.sampler.min_noise_level,
                rho=config.sampler.rho,
                sigma_data=config.denoiser.sigma_data,
            ),
            churn_rate=config.sampler.churn_rate,
            min_churn_noise_level=config.sampler.min_churn_noise_level,
            noise_scale=config.sampler.noise_scale,
            high_noise_step_scale=config.sampler.high_noise_step_scale,
            low_noise_step_scale=config.sampler.low_noise_step_scale,
            step_scale_threshold=config.sampler.step_scale_threshold,
        )
        self.confidence_head = OFAntibodyConfidenceHead(
            token_feature_size=token_embedding_size,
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
            backend="auto",
        )
        self.distogram_head = DistogramHead(config.pair_size, config.distogram.num_distogram_bins)
        self.post_init()

    def initialize_parameters(self) -> None:
        r"""Zero-initialize recycling and distogram projections."""
        nn.init.zeros_(self.pair_recycle_projection.weight)
        nn.init.zeros_(self.single_recycle_projection.weight)
        nn.init.zeros_(self.distogram_head.projection.weight)
        if self.distogram_head.projection.bias is not None:
            nn.init.zeros_(self.distogram_head.projection.bias)

    def forward(
        self,
        input: OFAntibodyInput,
        target: OFAntibodyStructureTarget | None = None,
        *,
        noisy_coordinates: Tensor | None = None,
        noise_level: Tensor | None = None,
        target_coordinates: Tensor | None = None,
        num_samples: int = 1,
        coordinate_augmentation: bool = True,
        compute_auxiliary_heads: bool = True,
        noise_log_mean: float = -1.2,
        noise_log_std: float = 1.5,
        num_recycles: int | None = None,
        decode_head: OFAntibodyHeadName | None = None,
        use_conditioning: bool = True,
        generator: torch.Generator | None = None,
    ) -> OFAntibodyDenoiseOutput | OFAntibodyOutput:
        r"""
        Run a differentiable OFAntibody denoising pass.

        When ``noisy_coordinates`` and ``noise_level`` are supplied explicitly, this delegates to
        [`denoise`][ofoldx.models.ofantibody.OFAntibodyModel.denoise]. Otherwise, target
        coordinates (gathered from ``target`` when supplied, else ``target_coordinates`` or
        ``input.reference_positions``) are optimally centered, optionally rigidly augmented per
        sample, corrupted with log-normal EDM noise, and denoised in a single differentiable pass.

        Args:
            input: Prepared OFAntibody input tensors.
            target: Optional canonical structure truth with ``coordinates`` and ``coordinate_mask``.
            noisy_coordinates: Optional noisy atom coordinates with shape ``(B, S, A, 3)``.
            noise_level: Optional EDM noise levels with shape ``(B, S)`` accompanying
                ``noisy_coordinates``.
            target_coordinates: Optional clean atom coordinates with shape ``(B, A, 3)`` used when
                ``target`` and ``noisy_coordinates`` are omitted. ``None`` uses
                ``input.reference_positions``.
            num_samples: Number ``S`` of independently corrupted copies per input.
            coordinate_augmentation: Whether to apply random rigid augmentation to each sample.
            compute_auxiliary_heads: Whether to compute confidence head logits alongside the
                distogram logits.
            noise_log_mean: Mean of the log-normal noise distribution.
            noise_log_std: Standard deviation of the log-normal noise distribution.
            num_recycles: Number of trunk passes, including the initial pass.
            decode_head: Diffusion head. ``None`` uses ``config.denoiser.default_head``.
            use_conditioning: Whether trunk single and pair representations condition the denoiser.
            generator: Optional generator for rigid augmentation, noise levels, and coordinate noise.

        Returns:
            [`OFAntibodyDenoiseOutput`][] for explicit noisy-coordinate inputs, or
            [`OFAntibodyOutput`][] with augmented targets, noise levels, and (when
            ``compute_auxiliary_heads=True``) confidence logits when noise is sampled here.
        """
        if noisy_coordinates is not None or noise_level is not None:
            if noisy_coordinates is None or noise_level is None:
                fail(
                    "value_invalid",
                    RequestRef(
                        "noisy_coordinates" if noisy_coordinates is None else "noise_level",
                        "None",
                    ),
                )
            return self.denoise(
                input,
                noisy_coordinates=noisy_coordinates,
                noise_level=noise_level,
                num_recycles=num_recycles,
                decode_head=decode_head,
                use_conditioning=use_conditioning,
            )
        num_samples = operator.index(num_samples)
        if num_samples < 1:
            fail("value_invalid", RequestRef("num_samples", str(num_samples)))
        num_recycles = self.config.num_recycles if num_recycles is None else operator.index(num_recycles)
        if num_recycles < 1:
            fail("value_invalid", RequestRef("num_recycles", str(num_recycles)))
        decode_head = self.config.denoiser.default_head if decode_head is None else decode_head
        representations = self._run_trunk(input, num_recycles=num_recycles)
        if target is not None:
            if input.atom_index is None:
                fail("value_invalid", RequestRef("input.atom_index", "None"))
            raw_target, mask = gather_model_coordinates(
                target.coordinates,
                target.coordinate_mask,
                input.atom_index,
                input.atom_mask,
                feature="OFAntibody training target",
            )
            clean_coordinates = raw_target
            mask = mask.to(device=representations.single.device, dtype=torch.bool)
        else:
            mask = input.atom_mask.to(torch.bool)
            clean_coordinates = input.reference_positions if target_coordinates is None else target_coordinates
        clean_coordinates = project_model_coordinates(
            clean_coordinates,
            mask,
            dtype=representations.single.dtype,
            feature="OFAntibody training target",
        ).to(device=representations.single.device)
        with torch.autocast(device_type=clean_coordinates.device.type, enabled=False):
            augmented_target, _ = _augment_ofantibody_target(
                clean_coordinates,
                mask,
                num_samples=num_samples,
                augmentation=coordinate_augmentation,
                translation_scale=1.0,
                generator=generator,
            )
            noise_template = mask.any(dim=-1).to(dtype=augmented_target.dtype).unsqueeze(-1)
            normal = draw_normal_like(noise_template.expand(-1, num_samples), generator)
            sampled_noise_level = (
                self.coordinate_denoiser.preconditioner.sigma_data * (noise_log_mean + noise_log_std * normal).exp()
            )
            coordinate_noise = draw_normal_like(augmented_target, generator)
            sampled_noisy_coordinates = augmented_target + sampled_noise_level[..., None, None] * coordinate_noise
            denoised = self._denoise_from_trunk(
                input,
                representations,
                noisy_coordinates=sampled_noisy_coordinates,
                noise_level=sampled_noise_level,
                decode_head=decode_head,
                use_conditioning=use_conditioning,
            )
        if compute_auxiliary_heads:
            assembled = self._assemble_output(input, representations, denoised.coordinates)
            return OFAntibodyOutput(
                single=assembled.single,
                pair=assembled.pair,
                coordinates=assembled.coordinates,
                distogram_logits=assembled.distogram_logits,
                plddt_logits=assembled.plddt_logits,
                pae_logits=assembled.pae_logits,
                pde_logits=assembled.pde_logits,
                resolved_logits=assembled.resolved_logits,
                augmented_target_coordinates=augmented_target,
                noise_level=sampled_noise_level,
                batch_size=[augmented_target.shape[0]],
            )
        return OFAntibodyOutput(
            single=denoised.single,
            pair=denoised.pair,
            coordinates=denoised.coordinates,
            distogram_logits=denoised.distogram_logits,
            augmented_target_coordinates=augmented_target,
            noise_level=sampled_noise_level,
            batch_size=[augmented_target.shape[0]],
        )

    def denoise(
        self,
        input: OFAntibodyInput,
        *,
        noisy_coordinates: Tensor,
        noise_level: Tensor,
        num_recycles: int | None = None,
        decode_head: OFAntibodyHeadName | None = None,
        use_conditioning: bool = True,
    ) -> OFAntibodyDenoiseOutput:
        r"""
        Denoise atom coordinates at explicitly supplied EDM noise levels.

        ``B`` is batch size, ``S`` is the coordinate-sample axis, ``N`` is token
        count, and ``A`` is atom count.

        Args:
            input: Prepared OFAntibody input tensors.
            noisy_coordinates: Noisy atom coordinates with shape ``(B, S, A, 3)`` in
                angstroms.
            noise_level: Diffusion noise levels with shape ``(B, S)``.
            num_recycles: Number of trunk passes, including the initial pass. ``None``
                uses the configured value.
            decode_head: Diffusion head. ``None`` uses ``config.denoiser.default_head``.
            use_conditioning: Whether trunk single and pair representations condition
                the coordinate denoiser.

        Returns:
            An [`OFAntibodyDenoiseOutput`][] with trunk representations, denoised
                ``coordinates`` of shape ``(B, S, A, 3)`` in angstroms, and token-pair
                distance logits.
        """
        noisy_coordinates = project_model_coordinates(
            noisy_coordinates,
            input.atom_mask[:, None, :].expand(noisy_coordinates.shape[:-1]),
            dtype=input.atom_features.dtype,
            feature="OFAntibody noisy coordinates",
        )
        num_recycles = self.config.num_recycles if num_recycles is None else operator.index(num_recycles)
        if num_recycles < 1:
            fail("value_invalid", RequestRef("num_recycles", str(num_recycles)))
        decode_head = self.config.denoiser.default_head if decode_head is None else decode_head

        representations = self._run_trunk(input, num_recycles=num_recycles)
        return self._denoise_from_trunk(
            input,
            representations,
            noisy_coordinates=noisy_coordinates,
            noise_level=noise_level,
            decode_head=decode_head,
            use_conditioning=use_conditioning,
        )

    @torch.no_grad()
    def sample(
        self,
        input: OFAntibodyInput,
        *,
        num_samples: int = 1,
        num_recycles: int | None = None,
        num_sampling_steps: int | None = None,
        sample_chunk_size: int | None = None,
        churn_rate: float | None = None,
        noise_scale: float | None = None,
        step_scale: float | None = None,
        decode_head: OFAntibodyHeadName | None = None,
        generator: torch.Generator | None = None,
    ) -> OFAntibodySamplingOutput:
        r"""
        Sample atom coordinates and return raw predictions.

        ``B`` is batch size, ``S`` is ``num_samples``, ``N`` is token count, and ``A``
        is atom count.

        Args:
            input: Prepared OFAntibody input tensors with ``B=1``.
            num_samples: Number of coordinate samples per trunk evaluation.
            num_recycles: Number of trunk passes, including the initial pass. ``None``
                uses the configured value.
            num_sampling_steps: Number of coordinate-diffusion steps. ``None`` uses
                ``config.sampler.num_sampling_steps``.
            sample_chunk_size: Maximum samples denoised simultaneously. ``None``
                evaluates all samples together.
            churn_rate: Optional stochastic churn rate override for the EDM sampler.
            noise_scale: Optional churn noise scale override for the EDM sampler.
            step_scale: Optional Euler step scale override for the EDM sampler. When
                ``None``, uses the configured piecewise noise-level step scale.
            decode_head: Diffusion head. ``None`` uses ``config.denoiser.default_head``.
            generator: Random generator used by coordinate sampling.

        Returns:
            An [`OFAntibodySamplingOutput`][] with ``single`` of shape
                ``(B, N, single_size)``, ``pair`` of shape
                ``(B, N, N, pair_size)``, ``coordinates`` of shape
                ``(B, S, A, 3)`` in angstroms, plus distogram and confidence logits.
        """
        num_samples = operator.index(1 if num_samples is None else num_samples)
        if num_samples < 1:
            fail("value_invalid", RequestRef("num_samples", str(num_samples)))
        num_recycles = self.config.num_recycles if num_recycles is None else operator.index(num_recycles)
        if num_recycles < 1:
            fail("value_invalid", RequestRef("num_recycles", str(num_recycles)))
        num_sampling_steps = (
            self.config.sampler.num_sampling_steps if num_sampling_steps is None else operator.index(num_sampling_steps)
        )
        if num_sampling_steps < 1:
            fail("value_invalid", RequestRef("num_sampling_steps", str(num_sampling_steps)))
        decode_head = self.config.denoiser.default_head if decode_head is None else decode_head

        representations = self._run_trunk(input, num_recycles=num_recycles)
        with torch.autocast(device_type=input.reference_positions.device.type, enabled=False):
            denoise_context = self._denoise_context(input, representations)
            coordinates = self.coordinate_sampler(
                self.coordinate_denoiser.prepare(denoise_context, decode_head=decode_head),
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
        input: OFAntibodyInput,
        representations: OFAntibodyTrunkOutput,
        coordinates: Tensor,
    ) -> OFAntibodySamplingOutput:
        r"""Compute distogram and confidence predictions from trunk representations and coordinates."""
        with torch.autocast(device_type=coordinates.device.type, enabled=False):
            plddt_logits, pae_logits, pde_logits, resolved_logits = self.confidence_head(
                representations.single.detach(),
                pair=representations.pair.detach(),
                token_embedding=representations.token_embedding.detach(),
                predicted_coordinates=coordinates.detach(),
                token_representative_atom_index=input.token_representative_atom_index,
                atom_to_token=input.atom_to_token,
                atom_token_index=input.atom_token_index,
                pairformer_stack=self.confidence_pairformer_stack,
            )
            distogram_logits = self.distogram_head(representations.pair)
        return OFAntibodySamplingOutput(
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

    def _denoise_from_trunk(
        self,
        input: OFAntibodyInput,
        representations: OFAntibodyTrunkOutput,
        *,
        noisy_coordinates: Tensor,
        noise_level: Tensor,
        use_conditioning: bool,
        decode_head: OFAntibodyHeadName,
        sample_chunk_size: int | None = None,
    ) -> OFAntibodyDenoiseOutput:
        r"""Denoise coordinates from precomputed trunk representations and project pairwise heads."""
        denoise_context = self._denoise_context(
            input,
            representations,
            use_conditioning=use_conditioning,
        )
        coordinates = denoise_coordinates(
            self.coordinate_denoiser.prepare(denoise_context, decode_head=decode_head),
            context=denoise_context,
            noisy_coordinates=noisy_coordinates,
            noise_level=noise_level,
            sample_chunk_size=sample_chunk_size,
        )
        return OFAntibodyDenoiseOutput(
            single=representations.single,
            pair=representations.pair,
            coordinates=coordinates,
            distogram_logits=self.distogram_head(representations.pair),
            batch_size=[coordinates.shape[0]],
        )

    def _denoise_context(
        self,
        input: OFAntibodyInput,
        representations: OFAntibodyTrunkOutput,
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
        input: OFAntibodyInput,
        *,
        num_recycles: int,
    ) -> OFAntibodyTrunkOutput:
        r"""Embed the inputs and run the recycling trunk."""
        token_embedding = self.input_embeddings(
            input.atom_features,
            token_features=input.token_features,
            design_features=input.design_features,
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
        single_init = self.single_init_projection(token_embedding)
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
        pair_mask = pair_mask_from_token_mask(input.token_mask, backend=self.backend)
        pair_init = self._initial_pair(single_init, input, relative_features, pair_mask)
        single, pair = self._run_cycles(
            input,
            token_embedding,
            single_init,
            pair_init,
            pair_mask,
            num_recycles,
        )
        return OFAntibodyTrunkOutput(
            token_embedding=token_embedding,
            single=single,
            pair=pair,
            relative_features=relative_features,
        )

    def _run_cycles(
        self,
        input: OFAntibodyInput,
        token_embedding: Tensor,
        single_init: Tensor,
        pair_init: Tensor,
        pair_mask: Tensor,
        num_recycles: int,
    ) -> tuple[Tensor, Tensor]:
        r"""Run recycling with gradients on the final pass."""
        msa_tokens, msa_continuous_features = self._full_msa_features(input, token_embedding)
        single = torch.zeros_like(single_init)
        pair = torch.zeros_like(pair_init)
        grad_enabled = torch.is_grad_enabled()
        for cycle in range(num_recycles):
            last_recycle = cycle + 1 == num_recycles
            with torch.set_grad_enabled(grad_enabled and last_recycle):
                pair = pair_init + self.pair_recycle_projection(self.pair_recycle_norm(pair))
                pair = pair + self.constraint_embeddings(
                    pair,
                    input.constraint_distances,
                    input.constraint_pair_mask,
                    pair_mask=pair_mask,
                )
                pair = self._run_msa_pair(
                    msa_tokens,
                    msa_continuous_features,
                    pair,
                    token_embedding,
                    pair_mask,
                    input.msa_mask,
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
    ) -> Tensor:
        r"""Project recycle MSA rows and update the pair representation."""
        return self.msa_trunk(
            msa_tokens,
            msa_continuous_features,
            pair,
            token_embedding,
            msa_mask=msa_mask,
            pair_mask=pair_mask,
        )[1]

    def _full_msa_features(
        self,
        input: OFAntibodyInput,
        token_embedding: Tensor,
    ) -> tuple[Tensor, Tensor]:
        r"""Construct deletion features for all MSA rows."""
        target_dtype = token_embedding.dtype
        deletion_counts = input.msa_deletion_counts
        if deletion_counts.dtype == torch.float64 and target_dtype != torch.float64:
            counts = deletion_counts.clamp_max(1e7).to(dtype=target_dtype)
        else:
            counts = deletion_counts.to(dtype=target_dtype)
        has_deletion = (deletion_counts > 0).to(dtype=target_dtype)
        deletion_value = (2 / math.pi) * torch.atan(counts / 3)
        return input.msa_tokens, torch.stack((has_deletion, deletion_value), dim=-1)

    def _initial_pair(
        self,
        single_init: Tensor,
        input: OFAntibodyInput,
        relative_features: RelativePositionBuckets,
        pair_mask: Tensor,
    ) -> Tensor:
        r"""Project the initial single state, relative positions, and token bonds into a masked pair state."""
        pair = self.pair_left_projection(single_init).unsqueeze(-2)
        pair = pair + self.pair_right_projection(single_init).unsqueeze(-3)
        pair = pair + self.relative_position_embedder(relative_features)
        pair = pair + self.token_bond_projection(input.token_bonds.unsqueeze(-1))
        return pair * pair_mask.unsqueeze(-1).to(dtype=pair.dtype)


class OFAntibodyMultiheadDenoiser(nn.Module):
    r"""Multi-head normalized-key coordinate denoiser with shared common blocks and per-head branches."""

    def __init__(
        self,
        *,
        num_common_blocks: int = 8,
        num_head_blocks: int = 16,
        num_token_encoder_attention_heads: int = 16,
        heads: tuple[str, ...] = ("crystal", "distill", "crystal_pdb"),
        default_head: OFAntibodyHeadName = "crystal",
        sigma_data: float = 16.0,
        atom_hidden_size: int = 128,
        atom_pair_hidden_size: int = 16,
        token_hidden_size: int = 768,
        single_size: int = 384,
        pair_size: int = 128,
        token_feature_size: int = 835,
        normalized_feature_size: int | None = None,
        relative_position_size: int = 139,
        atom_feature_size: int = OFAntibodyConfig.atom_features.size,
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
        self.heads = heads
        self.default_head = default_head
        self.preconditioner = EdmPreconditioner(sigma_data=sigma_data)
        self.conditioner = DenoisingConditioner(
            single_conditioning_size=single_size + token_feature_size,
            single_size=single_size,
            pair_input_size=2 * pair_size,
            pair_size=pair_size,
            relative_position_size=relative_position_size,
            normalized_feature_size=normalized_feature_size,
            backend=backend,
        )
        self.windowing = LocalAtomWindowing(num_query_atoms, num_key_atoms)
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
        self.atom_encoder = CoordinateAtomToTokenEncoder(
            atom_hidden_size,
            token_hidden_size,
            num_atom_encoder_blocks,
            num_atom_encoder_attention_heads,
            block=NormalizedKeyAtomCrossAttentionTransformerEncoderBlock,
            backend=backend,
        )
        self.single_norm = LayerNorm(single_size, bias=False, backend=backend)
        self.single_to_token_projection = nn.Linear(single_size, token_hidden_size, bias=False)
        self.common_token_encoder = PairBiasedConditionedTransformerEncoder(
            num_blocks=num_common_blocks,
            num_attention_heads=num_token_encoder_attention_heads,
            token_hidden_size=token_hidden_size,
            conditioning_size=single_size,
            pair_size=pair_size,
            backend=backend,
        )
        self.head_token_encoders = nn.ModuleDict(
            {
                head: PairBiasedConditionedTransformerEncoder(
                    num_blocks=num_head_blocks,
                    num_attention_heads=num_token_encoder_attention_heads,
                    token_hidden_size=token_hidden_size,
                    conditioning_size=single_size,
                    pair_size=pair_size,
                    backend=backend,
                )
                for head in heads
            }
        )
        self.token_norm = LayerNorm(token_hidden_size, bias=False, backend=backend)
        self.atom_decoder_pair_bias_projections = nn.ModuleDict(
            {
                head: PerBlockPairBiasProjection(
                    pair_size=atom_pair_hidden_size,
                    num_blocks=num_atom_decoder_blocks,
                    num_attention_heads=num_atom_decoder_attention_heads,
                    bias=False,
                    backend=backend,
                )
                for head in heads
            }
        )
        self.atom_decoders = nn.ModuleDict(
            {
                head: TokenToAtomDecoder(
                    token_hidden_size,
                    atom_hidden_size,
                    num_atom_decoder_blocks,
                    num_atom_decoder_attention_heads,
                    block=NormalizedKeyAtomCrossAttentionTransformerEncoderBlock,
                    bias=False,
                    backend=backend,
                )
                for head in heads
            }
        )

    _gradient_checkpointing_func: Callable[..., Any]

    def prepare(
        self,
        inputs: CoordinateDenoiseContext | CoordinateDenoisingInput,
        *,
        decode_head: str | None = None,
    ) -> CoordinateDenoiseFn:
        r"""Prepare shared conditioning and pair biases for one sampling trajectory."""
        head = self._resolve_head(decode_head)
        prepared = self._prepare_context(inputs, head=head)
        return lambda step_inputs: self(step_inputs, prepared=prepared, decode_head=head).clone()

    def forward(
        self,
        inputs: CoordinateDenoisingInput,
        *,
        prepared: _PreparedMultiheadDenoisingContext | None = None,
        decode_head: str | None = None,
    ) -> Tensor:
        head = self._resolve_head(decode_head)
        if prepared is None:
            prepared = self._prepare_context(inputs, head=head)
        observed = inputs.atom_mask.to(torch.bool)
        while observed.dim() < inputs.noisy_coordinates.dim() - 1:
            observed = observed.unsqueeze(-2)
        noisy_coordinates = project_coordinates(
            inputs.noisy_coordinates,
            observed & torch.ones_like(inputs.noisy_coordinates[..., 0], dtype=torch.bool),
            dtype=self.atom_encoder.noisy_position_projection.weight.dtype,
        )
        scaled_noisy_coordinates = self.preconditioner.scale_noisy_coordinates(noisy_coordinates, inputs.noise_level)
        denoising_single = self.conditioner.condition_noise(
            self.preconditioner.c_noise(inputs.noise_level), prepared.single
        )
        window_info = inputs.local_geometry.window_info
        token_hidden, atom_query = self.atom_encoder(
            scaled_noisy_coordinates,
            prepared.atom_conditioning,
            prepared.atom_conditioning,
            prepared.atom_encoder_packed_bias,
            inputs.atom_mask,
            inputs.atom_to_token,
            prepared.single,
            window_info,
        )
        token_hidden = token_hidden + self.single_to_token_projection(self.single_norm(denoising_single))
        token_hidden = self.common_token_encoder(token_hidden, denoising_single, prepared.pair)
        token_hidden = self.head_token_encoders[head](token_hidden, denoising_single, prepared.pair)
        token_hidden = self.token_norm(token_hidden)
        coordinate_update = self.atom_decoders[head](
            token_hidden,
            atom_query,
            prepared.atom_conditioning,
            prepared.atom_decoder_packed_bias,
            inputs.atom_mask,
            inputs.atom_to_token,
            window_info,
        )
        return self.preconditioner.combine_update(noisy_coordinates, inputs.noise_level, coordinate_update)

    def _prepare_context(
        self,
        inputs: CoordinateDenoiseContext | CoordinateDenoisingInput,
        *,
        head: str,
    ) -> _PreparedMultiheadDenoisingContext:
        checkpoint = (
            self._gradient_checkpointing_func
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled()
            else None
        )
        single, pair = self.conditioner.prepare_context(
            token_embedding=inputs.token_embedding,
            single=inputs.conditioning_single,
            pair=inputs.conditioning_pair,
            relative_features=inputs.relative_features,
            checkpoint=checkpoint,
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
        encoder_bias = self.atom_encoder_pair_bias_projection(atom_pair)
        decoder_bias = self.atom_decoder_pair_bias_projections[head](atom_pair)
        return _PreparedMultiheadDenoisingContext(
            single=single,
            pair=pair,
            atom_conditioning=atom_conditioning,
            atom_encoder_packed_bias=encoder_bias,
            atom_decoder_packed_bias=decoder_bias,
        )

    def _resolve_head(self, decode_head: str | None) -> str:
        selected = self.default_head if decode_head is None else decode_head
        if selected not in self.head_token_encoders:
            fail("value_invalid", RequestRef("decode_head", str(selected)))
        return selected


class OFAntibodyEdmSampler(CoordinateEdmSampler):
    r"""
    OFAntibody EDM coordinate sampler with noise-level-dependent Euler step scaling.

    Applies ``high_noise_step_scale`` (2.0) while ``sigma_next >= step_scale_threshold`` (0.65 Å)
    and ``low_noise_step_scale`` (1.0) once ``sigma_next < step_scale_threshold`` unless an
    explicit constant ``step_scale`` override is passed to ``forward``.
    """

    def __init__(
        self,
        *,
        scheduler: EdmScheduler | None = None,
        churn_rate: float = 0.8,
        min_churn_noise_level: float = 1.0,
        noise_scale: float = 1.003,
        high_noise_step_scale: float = 2.0,
        low_noise_step_scale: float = 1.0,
        step_scale_threshold: float = 0.65,
        backend: str = "auto",
    ) -> None:
        super().__init__(
            scheduler=scheduler,
            churn_rate=churn_rate,
            min_churn_noise_level=min_churn_noise_level,
            noise_scale=noise_scale,
            step_scale=high_noise_step_scale,
            backend=backend,
        )
        self.high_noise_step_scale = high_noise_step_scale
        self.low_noise_step_scale = low_noise_step_scale
        self.step_scale_threshold = step_scale_threshold

    def _step_scales(self, sigma_next: Tensor) -> Tensor:
        # Compare the schedule's stored values against the unrounded Python threshold.
        dtype = sigma_next.dtype
        cutoff = float(self.step_scale_threshold)
        if math.isnan(cutoff) or math.isinf(cutoff):
            threshold = cutoff
        elif cutoff > torch.finfo(dtype).max:
            threshold = float("inf")
        else:
            candidate = torch.tensor(cutoff, dtype=dtype)
            if float(candidate.item()) < cutoff:
                candidate = torch.nextafter(candidate, torch.tensor(float("inf"), dtype=dtype))
            threshold = float(candidate.item())
        return torch.where(
            sigma_next < threshold,
            sigma_next.new_full((), self.low_noise_step_scale),
            sigma_next.new_full((), self.high_noise_step_scale),
        )


class OFAntibodyInputEmbeddings(nn.Module):
    r"""Aggregate reference atoms into token embeddings and append OFAntibody token features."""

    def __init__(
        self,
        single_size: int = 384,
        atom_feature_size: int = OFAntibodyConfig.atom_features.size,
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
        design_features: Tensor,
        atom_to_token: Tensor,
        atom_mask: Tensor,
        local_geometry: LocalAtomGeometry,
        token_mask: Tensor | None = None,
    ) -> Tensor:
        valid_tokens = (
            torch.ones_like(token_features[..., 0], dtype=torch.bool) if token_mask is None else token_mask.bool()
        )
        atom_features = project_model_features(
            atom_features, atom_mask.bool()[..., None], feature="OFAntibody atom features"
        )
        reference_positions = project_model_coordinates(
            reference_positions, reference_mask.bool() & atom_mask.bool(), feature="OFAntibody reference positions"
        )
        reference_charges = project_model_features(
            reference_charges, atom_mask.bool()[..., None], feature="OFAntibody reference charges"
        )
        token_features = project_model_features(
            token_features, valid_tokens[..., None], feature="OFAntibody token features"
        )
        design_features = project_model_features(
            design_features, valid_tokens[..., None], feature="OFAntibody design features"
        )
        atom_conditioning = self.atom_conditioner(
            atom_features,
            reference_positions=reference_positions,
            reference_charges=reference_charges,
            reference_mask=reference_mask,
        )
        atom_pair = self.atom_pair_encoder(atom_conditioning, local_geometry)
        encoded = self.atom_encoder(
            atom_conditioning,
            self.atom_pair_bias_projection(atom_pair),
            atom_mask,
            atom_to_token,
            token_features,
            local_geometry.window_info,
        )
        output = torch.cat(
            [encoded, token_features.to(encoded), design_features.to(encoded)],
            dim=-1,
        )
        if token_mask is not None:
            output = output * token_mask.unsqueeze(-1).to(output.dtype)
        return output


class OFAntibodyConstraintEmbeddings(nn.Module):
    r"""
    Embed masked intra-group C-alpha distograms into the OFAntibody pair representation.

    Unconditioned pairs (cross-group pairs, generated CDR tokens, and flexible chains) are
    explicitly zeroed after one-hot binning so their linear projection contributes zero.
    """

    def __init__(
        self,
        *,
        pair_size: int = 128,
        hidden_size: int = 64,
        num_blocks: int = 2,
        num_distogram_bins: int = 39,
        min_distance: float = 3.25,
        max_distance: float = 50.75,
        dropout: float = 0.25,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.num_distogram_bins = num_distogram_bins
        self.min_distance = min_distance
        self.max_distance = max_distance
        self.pair_norm = LayerNorm(pair_size, backend=backend)
        self.pair_projection = nn.Linear(pair_size, hidden_size, bias=False)
        self.distogram_projection = nn.Linear(num_distogram_bins, hidden_size, bias=False)
        self.pair_update_stack = TrianglePairUpdateStack(
            num_blocks=num_blocks,
            pair_size=hidden_size,
            dropout=dropout,
            backend=backend,
        )
        self.hidden_norm = LayerNorm(hidden_size, backend=backend)
        self.activation = nn.ReLU()
        self.output_projection = nn.Linear(hidden_size, pair_size, bias=False)

    def forward(
        self,
        pair: Tensor,
        distances: Tensor,
        constraint_pair_mask: Tensor,
        *,
        pair_mask: Tensor | None = None,
    ) -> Tensor:
        active = constraint_pair_mask.bool()
        if pair_mask is not None:
            active = active & pair_mask.bool()
            pair = project_model_features(pair, pair_mask.bool()[..., None], feature="OFAntibody pair features")
        distances = project_model_features(distances, active, feature="OFAntibody constraint distances")
        boundaries = torch.linspace(
            self.min_distance,
            self.max_distance,
            self.num_distogram_bins - 1,
            device=distances.device,
            dtype=distances.dtype,
        )
        bins = (distances.unsqueeze(-1) > boundaries).sum(dim=-1)
        weight_dtype = self.distogram_projection.weight.dtype
        distogram = F.one_hot(bins, self.num_distogram_bins).to(weight_dtype) * active.unsqueeze(-1).to(weight_dtype)
        hidden = self.pair_projection(self.pair_norm(pair)) + self.distogram_projection(distogram)
        hidden = self.pair_update_stack(hidden, pair_mask=pair_mask)
        return self.output_projection(self.activation(self.hidden_norm(hidden)))


class OFAntibodyConfidencePairEmbedder(ConfidencePairEmbedder):
    r"""
    Confidence pair embedder of the released OFAntibody head.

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
            distance: Representative-atom distances in angstroms.

        Returns:
            The pair state with both distance contributions added.
        """
        pair = super().embed_distance(pair, distance)
        return pair + self.distance_projection(distance.to(pair.dtype).unsqueeze(-1))


class OFAntibodyPairConfidenceProjector(SymmetrizedPairConfidenceProjector):
    r"""Pair confidence projector of the released OFAntibody head."""


class OFAntibodyConfidenceHead(NormalizedConfidenceHead):
    r"""
    Confidence head of the released OFAntibody model.

    Layer-normalizes the clamped single representation before the Pairformer stack and
    supplies the OFAntibody pair embedder and pair projector.
    """

    _pair_embedder_class = OFAntibodyConfidencePairEmbedder
    _pair_projector_class = OFAntibodyPairConfidenceProjector


def ofantibody_contact_probability(distogram_logits: Tensor) -> Tensor:
    r"""Decode the probability of distance below 8 Å."""
    centers = confidence_bin_centers(
        distogram_logits,
        2.3125,
        21.6875,
        distogram_logits.shape[-1],
    )
    return categorical_probability_below(distogram_logits, centers, 8.0)


def ofantibody_confidence_summary(
    output: OFAntibodySamplingOutput,
    input: OFAntibodyInput,
    *,
    contact_probability: Tensor | None = None,
    backend: str = "auto",
) -> dict[str, Tensor]:
    r"""
    Decode OFAntibody confidence predictions for one molecular assembly.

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
    """
    if not isinstance(output, OFAntibodySamplingOutput):
        output = OFAntibodySamplingOutput(**output)
    coordinates = project_model_coordinates(
        output.coordinates,
        input.atom_mask.to(torch.bool).unsqueeze(-2) & torch.ones_like(output.coordinates[..., 0], dtype=torch.bool),
        feature="OFAntibody confidence coordinates",
    )

    if input.token_mask.shape[0] != 1 or coordinates.shape[0] != 1:
        fail("value_invalid", RequestRef("input", str(input.token_mask.shape[0])), invariant="batch_size_one")

    atom_selection = input.atom_mask[0].bool().nonzero(as_tuple=False).flatten()
    token_selection = input.token_mask[0].bool().nonzero(as_tuple=False).flatten()
    atom_output = atom_selection.to(output.plddt_logits.device)
    token_output = token_selection.to(output.pae_logits.device)
    plddt_logits = output.plddt_logits[0][:, atom_output]
    pae_logits = output.pae_logits[0][:, token_output][:, :, token_output]
    pde_tokens = token_selection.to(output.pde_logits.device)
    pde_logits = output.pde_logits[0][:, pde_tokens][:, :, pde_tokens]
    resolved_logits = output.resolved_logits[0][:, atom_selection.to(output.resolved_logits.device)]
    distogram_tokens = token_selection.to(output.distogram_logits.device)
    distogram_logits = output.distogram_logits[0][distogram_tokens][:, distogram_tokens]

    atom_plddt = plddt_from_logits(plddt_logits)
    pae_probability = pae_logits.softmax(dim=-1)
    pae = categorical_expectation(pae_probability, confidence_bin_centers(pae_logits, 0.0, 32.0, pae_logits.shape[-1]))
    pde = categorical_mean(pde_logits, end=32.0)
    resolved_probability = resolved_probability_from_logits(resolved_logits)
    if contact_probability is None:
        contact_probability = ofantibody_contact_probability(distogram_logits)
    elif contact_probability.ndim == 3 and contact_probability.shape[0] == 1:
        selected = token_selection.to(contact_probability.device)
        contact_probability = contact_probability[0][selected][:, selected]
    elif (
        contact_probability.ndim == 4
        and contact_probability.shape[0] == 1
        and contact_probability.shape[1] == coordinates.shape[1]
    ):
        selected = token_selection.to(contact_probability.device)
        contact_probability = contact_probability[0][:, selected][:, :, selected]
    else:
        fail("value_invalid", RequestRef("contact_probability", str(tuple(contact_probability.shape))))
    contact_probability = contact_probability.to(device=pde.device)
    token_has_frame = input.frame_mask[0][token_selection].to(torch.bool)
    token_chain = input.chain_index[0][token_selection].to(device=pae_logits.device, dtype=torch.long)
    compact_token_index = torch.full_like(input.token_mask[0], -1, dtype=torch.long)
    compact_token_index[token_selection] = torch.arange(token_selection.numel(), device=token_selection.device)
    atom_to_token = compact_token_index[input.atom_to_token[0][atom_selection].long()]
    if bool((atom_to_token < 0).any()):
        fail("value_invalid", RequestRef("input", "atom_to_token"), invariant="valid_atom_in_valid_token")
    atom_to_token = atom_to_token.to(device=pae_logits.device, dtype=torch.long)
    atom_is_polymer = input.atom_is_polymer[0][atom_selection].to(device=pae_logits.device, dtype=torch.bool)
    ptm, iptm, chain_ptm, chain_mean_partner_iptm, chain_pair_complex_iptm, chain_pair_mean_partner_iptm = (
        confidence_tm_scores(
            pae_probability,
            token_has_frame=token_has_frame,
            token_chain=token_chain,
            atom_to_token=atom_to_token,
            atom_is_polymer=atom_is_polymer,
            backend=backend,
        )
    )
    gpde = weighted_mean(pde.flatten(-2), contact_probability.flatten(-2), backend=backend)
    chain_gpde, chain_pair_gpde = confidence_chain_gpde(
        pde, contact_probability=contact_probability, token_chain=token_chain, backend=backend
    )
    chain_plddt, chain_pair_plddt = confidence_chain_plddt(
        atom_plddt,
        token_chain=token_chain,
        atom_to_token=atom_to_token,
    )
    has_clash = confidence_has_clash(
        coordinates[0][:, atom_selection.to(coordinates.device)],
        atom_to_token=atom_to_token,
        token_chain=token_chain,
        atom_is_polymer=atom_is_polymer,
    )
    ranking_iptm = None if chain_ptm.shape[-1] == 1 else iptm
    ranking_score = protenix_ranking_score(ptm, ranking_iptm, has_clash.to(ptm.dtype))
    return {
        "plddt": atom_plddt,
        "pae": pae,
        "pde": pde,
        "resolved_probability": resolved_probability,
        "contact_probability": contact_probability,
        "ptm": ptm,
        "iptm": iptm,
        "chain_ptm": chain_ptm,
        "chain_mean_partner_iptm": chain_mean_partner_iptm,
        "chain_pair_complex_iptm": chain_pair_complex_iptm,
        "chain_pair_mean_partner_iptm": chain_pair_mean_partner_iptm,
        "gpde": gpde,
        "chain_gpde": chain_gpde,
        "chain_pair_gpde": chain_pair_gpde,
        "chain_plddt": chain_plddt,
        "chain_pair_plddt": chain_pair_plddt,
        "has_clash": has_clash,
        "ranking_score": ranking_score,
    }


def _augment_ofantibody_target(
    coordinates: Tensor,
    coordinate_mask: Tensor,
    *,
    num_samples: int,
    augmentation: bool,
    translation_scale: float,
    generator: torch.Generator | None,
) -> tuple[Tensor, tuple[Tensor | None, Tensor, Tensor]]:
    coordinates = project_model_coordinates(coordinates, coordinate_mask, feature="OFAntibody augmentation coordinates")
    observed = coordinate_mask.to(dtype=torch.bool) & torch.ones_like(coordinates[..., 0], dtype=torch.bool)
    center = weighted_mean(coordinates.transpose(-1, -2), observed.unsqueeze(-2)).unsqueeze(-2)
    center = torch.where(observed.any(-1, keepdim=True).unsqueeze(-1), center, 0)
    centered = (coordinates - center).unsqueeze(-3).expand(-1, num_samples, -1, -1)
    batch_size = coordinates.shape[0]
    rotation: Tensor | None
    if augmentation:
        rotation = uniform_random_rotation(
            batch_size * num_samples,
            device=coordinates.device,
            dtype=coordinates.dtype,
            generator=generator,
        ).reshape(batch_size, num_samples, 3, 3)
        translation = translation_scale * draw_normal(
            (batch_size, num_samples, 3),
            device=coordinates.device,
            dtype=coordinates.dtype,
            generator=generator,
        )
        augmented = apply_rigid_transform(centered, rotation, translation)
    else:
        rotation = None
        translation = torch.zeros(
            batch_size,
            num_samples,
            3,
            device=coordinates.device,
            dtype=coordinates.dtype,
        )
        augmented = centered
    expanded_observed = observed.unsqueeze(-2).expand(-1, num_samples, -1)
    augmented = project_model_coordinates(augmented, expanded_observed, feature="OFAntibody augmented coordinates")
    return augmented, (rotation, translation, center)


class OFAntibodyTrunkOutput(NamedTuple):
    r"""Intermediate representations produced by one recycled OFAntibody trunk evaluation."""

    token_embedding: Tensor
    single: Tensor
    pair: Tensor
    relative_features: RelativePositionBuckets


class _PreparedMultiheadDenoisingContext(NamedTuple):
    single: Tensor
    pair: Tensor
    atom_conditioning: Tensor
    atom_encoder_packed_bias: Tensor
    atom_decoder_packed_bias: Tensor


@tensorclass
class OFAntibodyStructureTarget:
    r"""
    Canonical structure truth for OFAntibody training.

    ``B`` is batch size and ``A_system`` is the number of canonical system atoms.

    Attributes:
        coordinates: Canonical atom coordinates with shape ``(B, A_system, 3)`` in angstroms.
        coordinate_mask: Resolved-coordinate mask with shape ``(B, A_system)``.
    """

    coordinates: Tensor
    coordinate_mask: Tensor


@tensorclass
class OFAntibodyInput:
    r"""
    Input tensors for OFAntibody.

    The atom axis follows the prepared slot map.

    ``B`` is batch size, ``N`` token count, ``A`` atom count, and ``M`` MSA depth.
    Preparation produces one sample (``B=1``).

    Attributes:
        token_mask: Valid-token mask with shape ``(B, N)``.
        residue_index: Chain-local residue indices with shape ``(B, N)``.
        chain_index: Molecular-instance indices with shape ``(B, N)``.
        entity_index: Molecular-entity indices with shape ``(B, N)``.
        symmetry_index: Copy indices within each entity with shape ``(B, N)``.
        token_index: Token indices within each sample with shape ``(B, N)``.
        cyclic_period: Polymer cycle lengths with shape ``(B, N)``. A zero marks a noncyclic token.
        token_features: Per-token input features with shape ``(B, N, C_token)``.
            The channels encode canonical residue identity, MSA profile, deletion mean, and hotspot annotations.
            An arm-routing flag is added when ``multiclass`` is enabled.
        design_features: Generated-token indicators with shape ``(B, N, 1)``.
        token_bonds: Token-level bond adjacency with shape ``(B, N, N)``.
        atom_features: Reference atom features with shape ``(B, A, C_atom)``.
        atom_to_token: Token index for each atom with shape ``(B, A)``.
        atom_token_index: Atom indices within each token with shape ``(B, A)``.
        atom_mask: Valid-atom mask with shape ``(B, A)``.
        atom_is_polymer: Whether each model atom belongs to a polymer instance, with shape ``(B, A)``.
        reference_positions: Reference conformer coordinates with shape
            ``(B, A, 3)`` in angstroms.
        reference_space_id: Reference conformer group IDs with shape ``(B, A)``.
        reference_mask: Reference-coordinate validity mask with shape ``(B, A)``.
        reference_charges: Reference formal charges with shape ``(B, A, 1)``.
        constraint_distances: Intra-group C-alpha distances with shape ``(B, N, N)``.
        constraint_pair_mask: Available constraint pairs with shape ``(B, N, N)``.
        msa_tokens: Canonical MSA classes with shape ``(B, M, N)``.
        msa_deletion_counts: Raw int64 MSA deletion counts with shape ``(B, M, N)``.
        msa_mask: MSA validity mask with shape ``(B, M, N)``.
        token_representative_atom_index: Representative atom index for each token with shape
            ``(B, N)``.
        frame_atom_index: Prepared reference-frame defining model atoms, with
            shape ``(B, N, 3)`` and ``-1`` for unavailable frame slots.
        frame_mask: Available, nondegenerate reference frames with shape ``(B, N)``.
    """

    token_mask: Tensor
    residue_index: Tensor
    chain_index: Tensor
    entity_index: Tensor
    symmetry_index: Tensor
    token_index: Tensor
    cyclic_period: Tensor
    token_features: Tensor
    design_features: Tensor
    atom_features: Tensor
    atom_to_token: Tensor
    atom_token_index: Tensor
    atom_mask: Tensor
    atom_is_polymer: Tensor
    reference_positions: Tensor
    reference_space_id: Tensor
    reference_mask: Tensor
    reference_charges: Tensor
    token_representative_atom_index: Tensor
    frame_atom_index: Tensor
    frame_mask: Tensor
    token_bonds: Tensor = field(metadata={"ragged_dims": (0, 1)})
    constraint_distances: Tensor = field(metadata={"ragged_dims": (0, 1)})
    constraint_pair_mask: Tensor = field(metadata={"ragged_dims": (0, 1)})
    msa_tokens: Tensor = field(metadata={"ragged_dims": (0, 1)})
    msa_deletion_counts: Tensor = field(metadata={"ragged_dims": (0, 1)})
    msa_mask: Tensor = field(metadata={"ragged_dims": (0, 1)})
    atom_index: Tensor | None = None


class OFAntibodyDenoiseOutput(TensorCollection):
    r"""
    Predictions from one explicit OFAntibody denoising call.

    Attributes:
        single: Trunk single representation with shape ``(B, N, single_size)``.
        pair: Trunk pair representation with shape ``(B, N, N, pair_size)``.
        coordinates: Denoised atom coordinates with shape ``(B, S, A, 3)`` in
            angstroms.
        distogram_logits: Token-pair distance logits with shape ``(B, N, N, D)``.
    """

    single: Tensor
    pair: Tensor
    coordinates: Tensor
    distogram_logits: Tensor


class OFAntibodySamplingOutput(TensorCollection):
    r"""
    Predictions from one OFAntibody sampling call.

    Attributes:
        single: Trunk single representation with shape ``(B, N, single_size)``.
        pair: Trunk pair representation with shape ``(B, N, N, pair_size)``.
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


class OFAntibodyOutput(OFAntibodyDenoiseOutput):
    r"""
    Predictions from one OFAntibody differentiable denoising pass with sampled noise.

    Attributes:
        augmented_target_coordinates: Clean targets after optimal centering and optional rigid
            augmentation, with shape ``(B, S, A, 3)`` in angstroms.
        noise_level: Sampled EDM noise standard deviations with shape ``(B, S)`` in angstroms.
        plddt_logits: Optional per-atom confidence logits with shape ``(B, S, A, D_plddt)``.
        pae_logits: Optional token-pair aligned-error logits with shape ``(B, S, N, N, D_pae)``.
        pde_logits: Optional token-pair distance-error logits with shape ``(B, S, N, N, D_pde)``.
        resolved_logits: Optional per-atom resolved-state logits with shape ``(B, S, A, D_resolved)``.
    """

    augmented_target_coordinates: Tensor
    noise_level: Tensor
    plddt_logits: Tensor | None = None
    pae_logits: Tensor | None = None
    pde_logits: Tensor | None = None
    resolved_logits: Tensor | None = None

    @property
    def plddt(self) -> Tensor | None:
        r"""Return expected per-atom pLDDT on the ``0--100`` scale when confidence logits are present."""
        return None if self.plddt_logits is None else plddt_from_logits(self.plddt_logits)
