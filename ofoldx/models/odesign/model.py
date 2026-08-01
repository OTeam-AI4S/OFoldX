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

r"""PyTorch ODesign model."""

from __future__ import annotations

import math
import operator
from dataclasses import field, replace
from typing import NamedTuple, cast

import torch
import torch.nn.functional as F
from tensordict import TensorClass, tensorclass
from torch import Tensor, nn

from ...data.tokenization import TOKENS
from ...errors import RequestRef, fail
from ...modules.atom import (
    AtomConditioner,
    AtomPairEncoder,
    AtomToTokenEncoder,
    LocalAtomGeometry,
    LocalAtomWindowing,
)
from ...modules.attention import PerBlockPairBiasProjection
from ...modules.backend import LayerNorm
from ...modules.denoiser import CoordinateDenoiser
from ...modules.diffusion import (
    CoordinateDenoiseContext,
    CoordinateEdmSampler,
    EdmScheduler,
    denoise_coordinates,
)
from ...modules.diffusion.edm import lognormal_training_noise
from ...modules.diffusion.sampling import draw_normal, draw_normal_like
from ...modules.embedding import (
    RelativePositionBuckets,
    RelativePositionEmbedder,
    generate_relative_position_features,
)
from ...modules.functional import pair_mask_from_token_mask, weighted_mean
from ...modules.geometry import uniform_random_rotation
from ...modules.head import DistogramHead
from ...modules.msa import MsaEncoder
from ...modules.pair import TrianglePairUpdateStack
from ...modules.pairformer import PairformerStack
from ...modules.transformer import NormalizedKeyAtomCrossAttentionTransformerEncoderBlock
from ..base import Model
from ..processing import (
    batch_model_validation,
    project_model_categories,
    project_model_coordinates,
    project_model_counts,
    project_model_features,
    skip_model_validation,
)
from ..tensors import TensorCollection
from .config import ODesignConfig, ODesignPairwiseConfig


class ODesignModel(Model):
    r"""
    Generate all-atom biomolecular structures with ODesign.

    Accepts [`ODesignInput`][ofoldx.models.odesign.model.ODesignInput] or
    [`ODesignLigandInput`][ofoldx.models.odesign.model.ODesignLigandInput].
    Training calls return [`ODesignOutput`][ofoldx.models.odesign.model.ODesignOutput].

    Args:
        config: Model architecture configuration.

    Examples:
        Save and reload a compact ODesign repository.

        >>> from tempfile import TemporaryDirectory
        >>> from ofoldx import AutoModel, save_model
        >>> from ofoldx.models.odesign import ODesignConfig, ODesignModel, ODesignProcessor
        >>> config = ODesignConfig(
        ...     single_size=16, pair_size=8, num_recycles=2,
        ...     trunk={"num_pairformer_blocks": 1, "num_msa_stages": 1},
        ...     denoiser={"token_hidden_size": 16, "num_token_encoder_blocks": 1,
        ...               "num_atom_encoder_blocks": 1, "num_atom_decoder_blocks": 1},
        ... )
        >>> with TemporaryDirectory() as directory:
        ...     save_model(directory, model=ODesignModel(config), processor=ODesignProcessor())
        ...     restored = AutoModel.from_pretrained(directory)
        >>> isinstance(restored, ODesignModel), restored.config.num_recycles
        (True, 2)
    """

    config_class = ODesignConfig
    config: ODesignConfig

    def __init__(self, config: ODesignConfig | None = None) -> None:
        config = self.config_class() if config is None else config
        super().__init__(config)
        self.input_embeddings = ODesignInputEmbeddings(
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
        self.constraint_embeddings = ODesignConstraintEmbeddings(
            pair_size=config.pair_size,
            hidden_size=config.constraint_embeddings.hidden_size,
            num_blocks=config.constraint_embeddings.num_blocks,
            num_bins=config.constraint_embeddings.num_distogram_bins,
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
            backend="auto",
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
        self.coordinate_sampler = ODesignEdmSampler(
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
        self.distogram_head = DistogramHead(config.pair_size, config.pairwise.num_distogram_bins)
        self.token_bond_head = ODesignTokenBondHead(
            pair_size=config.pair_size,
            hidden_size=config.pairwise.bond_hidden_size,
            num_bond_classes=config.pairwise.num_bond_classes,
        )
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
        input: ODesignInput | ODesignLigandInput,
        target: ODesignStructureTarget,
        *,
        num_samples: int = 1,
        sample_chunk_size: int | None = None,
        synchronize_noise_levels: bool = False,
        coordinate_augmentation: bool = True,
        augmentation_translation_scale: float = 1.0,
        noise_log_mean: float = -1.2,
        noise_log_std: float = 1.5,
        num_recycles: int | None = None,
        use_conditioning: bool = True,
        generator: torch.Generator | None = None,
    ) -> ODesignOutput:
        r"""
        Denoise randomly corrupted target coordinates.

        ``B`` is batch size, ``S`` is the coordinate-sample axis, ``N`` is token
        count, and ``A`` is atom count.

        Args:
            input: Prepared ODesign input tensors.
            target: Coordinates aligned to the model atom axis.
            num_samples: Number ``S`` of independently corrupted copies per input.
            sample_chunk_size: Maximum samples per input evaluated by one
                denoiser call. ``None`` evaluates all samples together.
            synchronize_noise_levels: Whether samples from one input item share one
                noise level.
            coordinate_augmentation: Whether to rotate and translate the centered
                target independently for each sample.
            augmentation_translation_scale: Standard deviation of augmentation
                translations in angstroms.
            noise_log_mean: Mean of the log-normal noise distribution.
            noise_log_std: Standard deviation of the log-normal noise distribution.
            num_recycles: Number of trunk passes, including the initial pass. ``None``
                uses the configured value.
            use_conditioning: Whether trunk single and pair representations condition
                the coordinate denoiser.
            generator: Optional generator for rigid augmentation, noise levels, and
                coordinate noise.

        Returns:
            An [`ODesignOutput`][] with denoised ``coordinates`` in the target's
                original frame of shape ``(B, S, A, 3)``, ``noise_level`` of shape
                ``(B, S)``, trunk representations, and pairwise logits.
        """
        input = _normalize_odesign_input(input, dtype=self.single_init_projection.weight.dtype)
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
        num_recycles = operator.index(self.config.num_recycles if num_recycles is None else num_recycles)
        if num_recycles < 1:
            fail("value_invalid", RequestRef("num_recycles", str(num_recycles)))

        representations = self._run_trunk(input, num_recycles=num_recycles)
        target_mask = target.coordinate_mask.to(device=input.atom_features.device).bool() & input.atom_mask.bool()
        target_coordinates = project_model_coordinates(
            target.coordinates.to(device=input.atom_features.device),
            target_mask,
            dtype=input.atom_features.dtype,
            feature="ODesign target coordinates",
        )
        batch_size = target_coordinates.shape[0]
        augmented_target_coordinates, augmentation_transform = _augment_odesign_target(
            target_coordinates,
            target_mask,
            num_samples=num_samples,
            augmentation=coordinate_augmentation,
            translation_scale=augmentation_translation_scale,
            generator=generator,
        )
        num_noise_levels = batch_size if synchronize_noise_levels else batch_size * num_samples
        noise_level = lognormal_training_noise(
            num_noise_levels,
            sigma_data=self.coordinate_denoiser.preconditioner.sigma_data,
            log_mean=noise_log_mean,
            log_std=noise_log_std,
            device=target_coordinates.device,
            dtype=target_coordinates.dtype,
            generator=generator,
        )
        if synchronize_noise_levels:
            noise_level = noise_level.repeat_interleave(num_samples)
        noise_level = noise_level.reshape(batch_size, num_samples)
        coordinate_noise = draw_normal_like(augmented_target_coordinates, generator)
        fixed_coordinate_mask = target_mask & input.fixed_coordinate_mask.bool()
        fixed_coordinate_mask = fixed_coordinate_mask.unsqueeze(-2).expand(-1, num_samples, -1)
        coordinate_noise = coordinate_noise.masked_fill(fixed_coordinate_mask.unsqueeze(-1), 0)
        noisy_coordinates = augmented_target_coordinates + noise_level[..., None, None] * coordinate_noise
        denoise_output = self._denoise_from_trunk(
            input,
            representations,
            noisy_coordinates=noisy_coordinates,
            noise_level=noise_level,
            use_conditioning=use_conditioning,
            sample_chunk_size=sample_chunk_size,
        )
        augmented_coordinates = torch.where(
            fixed_coordinate_mask.unsqueeze(-1),
            augmented_target_coordinates,
            denoise_output.coordinates,
        )
        coordinates = _reverse_odesign_augmentation(
            augmented_coordinates,
            augmentation_transform,
        )
        coordinates = torch.where(
            fixed_coordinate_mask.unsqueeze(-1),
            target_coordinates.unsqueeze(-3).expand(-1, num_samples, -1, -1),
            coordinates,
        )
        return ODesignOutput(
            single=denoise_output.single,
            pair=denoise_output.pair,
            coordinates=coordinates,
            distogram_logits=denoise_output.distogram_logits,
            token_bond_logits=denoise_output.token_bond_logits,
            noise_level=noise_level,
            batch_size=[coordinates.shape[0]],
        )

    def denoise(
        self,
        input: ODesignInput | ODesignLigandInput,
        *,
        noisy_coordinates: Tensor,
        noise_level: Tensor,
        num_recycles: int | None = None,
        use_conditioning: bool = True,
    ) -> ODesignDenoiseOutput:
        r"""
        Denoise atom coordinates at explicitly supplied EDM noise levels.

        ``B`` is batch size, ``S`` is the coordinate-sample axis, ``N`` is token
        count, and ``A`` is atom count.

        Args:
            input: Prepared ODesign input tensors.
            noisy_coordinates: Noisy atom coordinates with shape ``(B, S, A, 3)`` in
                angstroms.
            noise_level: Diffusion noise levels with shape ``(B, S)``.
            num_recycles: Number of trunk passes, including the initial pass. ``None``
                uses the configured value.
            use_conditioning: Whether trunk single and pair representations condition
                the coordinate denoiser.

        Returns:
            An [`ODesignDenoiseOutput`][] with trunk representations, denoised
                ``coordinates`` of shape ``(B, S, A, 3)`` in angstroms, and pairwise
                logits.
        """
        with batch_model_validation():
            input = _normalize_odesign_input(input, dtype=self.single_init_projection.weight.dtype)
            noisy_coordinates = project_model_coordinates(
                noisy_coordinates,
                input.atom_mask[:, None, :].expand(noisy_coordinates.shape[:-1]),
                dtype=input.atom_features.dtype,
                feature="ODesign noisy coordinates",
            )
        num_recycles = operator.index(self.config.num_recycles if num_recycles is None else num_recycles)
        if num_recycles < 1:
            fail("value_invalid", RequestRef("num_recycles", str(num_recycles)))

        with skip_model_validation():
            representations = self._run_trunk(input, num_recycles=num_recycles)
            return self._denoise_from_trunk(
                input,
                representations,
                noisy_coordinates=noisy_coordinates,
                noise_level=noise_level,
                use_conditioning=use_conditioning,
            )

    @torch.inference_mode()
    def sample(
        self,
        input: ODesignInput | ODesignLigandInput,
        *,
        num_trunk_evaluations: int = 1,
        num_samples: int = 1,
        num_recycles: int | None = None,
        num_sampling_steps: int | None = None,
        sample_chunk_size: int | None = None,
        partial_diffusion_snr: float | None = None,
        churn_rate: float | None = None,
        noise_scale: float | None = None,
        step_scale: float | None = None,
        generator: torch.Generator | None = None,
    ) -> ODesignSamplingOutput:
        r"""
        Sample coordinates while retaining the model's pairwise predictions.

        ``K`` is ``num_trunk_evaluations``, ``B`` is batch size, ``S`` is ``num_samples``,
        ``N`` is token count, and ``A`` is atom count.

        Args:
            input: Prepared ODesign input tensors.
            num_trunk_evaluations: Number of independent trunk evaluations.
            num_samples: Number of coordinate samples per trunk evaluation.
            num_recycles: Number of trunk passes, including the initial pass. ``None``
                uses the configured value.
            num_sampling_steps: Number of coordinate-diffusion steps. ``None`` uses
                ``config.sampler.num_sampling_steps``.
            sample_chunk_size: Maximum samples denoised simultaneously. ``None``
                evaluates all samples together.
            partial_diffusion_snr: Signal-to-noise ratio for partial diffusion from
                ``input.observed_positions``. ``None`` starts from noise.
            churn_rate: Optional stochastic churn rate override for the EDM sampler.
            noise_scale: Optional churn noise scale override for the EDM sampler.
            step_scale: Optional Euler step scale override for the EDM sampler.
            generator: Random generator used by coordinate sampling.

        Returns:
            An [`ODesignSamplingOutput`][] with ``single`` of shape
                ``(B, K, N, single_size)``, ``pair`` of shape
                ``(B, K, N, N, pair_size)``, ``coordinates`` of shape
                ``(B, K, S, A, 3)`` in angstroms, ``distogram_logits`` of shape
                ``(B, K, N, N, D)``, and ``token_bond_logits`` of shape
                ``(B, K, N, N, C_bond)``.
        """
        input = _normalize_odesign_input(input, dtype=self.single_init_projection.weight.dtype)
        num_trunk_evaluations = operator.index(num_trunk_evaluations)
        if num_trunk_evaluations < 1:
            fail("value_invalid", RequestRef("num_trunk_evaluations", str(num_trunk_evaluations)))
        num_samples = operator.index(num_samples)
        if num_samples < 1:
            fail("value_invalid", RequestRef("num_samples", str(num_samples)))
        num_recycles = operator.index(self.config.num_recycles if num_recycles is None else num_recycles)
        if num_recycles < 1:
            fail("value_invalid", RequestRef("num_recycles", str(num_recycles)))
        num_sampling_steps = operator.index(
            self.config.sampler.num_sampling_steps if num_sampling_steps is None else num_sampling_steps
        )
        if num_sampling_steps < 1:
            fail("value_invalid", RequestRef("num_sampling_steps", str(num_sampling_steps)))
        partial_diffusion = partial_diffusion_snr is not None
        if partial_diffusion and not bool((input.observed_mask | ~input.atom_mask).all()):
            fail("value_invalid", RequestRef("partial_diffusion", "unobserved model atoms"))
        max_noise_level = 1 / math.sqrt(partial_diffusion_snr + 1e-6) if partial_diffusion_snr is not None else None

        singles = []
        pairs = []
        coordinates = []
        distograms = []
        bond_logits = []
        with skip_model_validation():
            for _ in range(num_trunk_evaluations):
                representations = self._run_trunk(input, num_recycles=num_recycles)
                singles.append(representations.single)
                pairs.append(representations.pair)
                denoiser_dtype = self.coordinate_denoiser.conditioner.pair_projection.weight.dtype
                sample_representations = representations._replace(
                    token_embedding=representations.token_embedding.to(dtype=denoiser_dtype),
                    single=representations.single.to(dtype=denoiser_dtype),
                    pair=representations.pair.to(dtype=denoiser_dtype),
                    relative_features=replace(representations.relative_features, dtype=denoiser_dtype),
                )
                with torch.autocast(device_type=input.reference_positions.device.type, enabled=False):
                    distograms.append(
                        self.distogram_head(representations.pair.to(dtype=self.distogram_head.projection.weight.dtype))
                    )
                    bond_logits.append(
                        self.token_bond_head(
                            representations.pair.to(dtype=self.token_bond_head.input_projection.weight.dtype)
                        )
                    )
                    denoise_context = self._denoise_context(input, sample_representations)
                    coordinates.append(
                        self.coordinate_sampler(
                            self.coordinate_denoiser.prepare(denoise_context),
                            context=denoise_context,
                            num_samples=num_samples,
                            num_sampling_steps=num_sampling_steps,
                            sample_chunk_size=sample_chunk_size,
                            initial_coordinates=input.observed_positions if partial_diffusion else None,
                            condition_coordinates=input.observed_positions,
                            condition_mask=input.fixed_coordinate_mask,
                            max_noise_level=max_noise_level,
                            churn_rate=churn_rate,
                            noise_scale=noise_scale,
                            step_scale=step_scale,
                            generator=generator,
                        )
                    )
        return ODesignSamplingOutput(
            single=torch.stack(singles, dim=1),
            pair=torch.stack(pairs, dim=1),
            coordinates=torch.stack(coordinates, dim=1),
            distogram_logits=torch.stack(distograms, dim=1),
            token_bond_logits=torch.stack(bond_logits, dim=1),
            batch_size=[input.atom_features.shape[0]],
        )

    def _denoise_from_trunk(
        self,
        input: ODesignInput | ODesignLigandInput,
        representations: ODesignTrunkOutput,
        *,
        noisy_coordinates: Tensor,
        noise_level: Tensor,
        use_conditioning: bool,
        sample_chunk_size: int | None = None,
    ) -> ODesignDenoiseOutput:
        r"""Denoise coordinates from precomputed trunk representations and project pairwise heads."""
        denoise_context = self._denoise_context(
            input,
            representations,
            use_conditioning=use_conditioning,
        )
        coordinates = denoise_coordinates(
            self.coordinate_denoiser.prepare(denoise_context),
            context=denoise_context,
            noisy_coordinates=noisy_coordinates,
            noise_level=noise_level,
            sample_chunk_size=sample_chunk_size,
        )
        return ODesignDenoiseOutput(
            single=representations.single,
            pair=representations.pair,
            coordinates=coordinates,
            distogram_logits=self.distogram_head(representations.pair),
            token_bond_logits=self.token_bond_head(representations.pair),
            batch_size=[coordinates.shape[0]],
        )

    def _denoise_context(
        self,
        input: ODesignInput | ODesignLigandInput,
        representations: ODesignTrunkOutput,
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
        input: ODesignInput | ODesignLigandInput,
        *,
        num_recycles: int,
    ) -> ODesignTrunkOutput:
        r"""Embed the inputs and run the recycling trunk."""
        local_geometry = self.input_embeddings.windowing(
            input.reference_positions,
            input.reference_space_id,
            input.atom_mask,
            input.reference_mask,
        )
        token_embedding = self.input_embeddings(
            input.atom_features,
            reference_positions=input.reference_positions,
            reference_charges=input.reference_charges,
            reference_mask=input.reference_mask,
            token_features=input.token_features,
            design_features=input.design_features,
            atom_to_token=input.atom_to_token,
            atom_mask=input.atom_mask,
            local_geometry=local_geometry,
            token_mask=input.token_mask,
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
        target_dtype = token_embedding.dtype
        work_dtype = torch.promote_types(target_dtype, torch.float32)
        if input.msa_deletion_counts.dtype == torch.float64 and work_dtype != torch.float64:
            deletion_counts = input.msa_deletion_counts.clamp_max(1e7).to(work_dtype)
        else:
            deletion_counts = input.msa_deletion_counts.to(work_dtype)
        msa_continuous_features = torch.stack(
            (
                (input.msa_deletion_counts > 0).to(target_dtype),
                ((2 / math.pi) * torch.atan(deletion_counts / 3)).to(target_dtype),
            ),
            dim=-1,
        )
        single = torch.zeros_like(single_init)
        pair = torch.zeros_like(pair_init)
        grad_enabled = torch.is_grad_enabled()
        for cycle in range(num_recycles):
            with torch.set_grad_enabled(grad_enabled and cycle == num_recycles - 1):
                pair = pair_init + self.pair_recycle_projection(self.pair_recycle_norm(pair))
                pair = pair + self.constraint_embeddings(
                    pair,
                    input.constraint_distogram,
                    pair_mask=pair_mask,
                )
                _, pair = self.msa_trunk(
                    input.msa_tokens,
                    msa_continuous_features,
                    pair,
                    token_embedding,
                    msa_mask=input.msa_mask,
                    pair_mask=pair_mask,
                )
                single = single_init + self.single_recycle_projection(self.single_recycle_norm(single))
                single, pair = self.pairformer_stack(single, pair, pair_mask=pair_mask)
        return ODesignTrunkOutput(
            token_embedding=token_embedding,
            single=single,
            pair=pair,
            relative_features=relative_features,
        )

    def _initial_pair(
        self,
        single: Tensor,
        input: ODesignInput | ODesignLigandInput,
        relative_features: RelativePositionBuckets,
        pair_mask: Tensor,
    ) -> Tensor:
        r"""Build the initial masked pair representation from single, relative-position, and bond features."""
        pair = self.pair_left_projection(single).unsqueeze(-2)
        pair = pair + self.pair_right_projection(single).unsqueeze(-3)
        pair = pair + self.relative_position_embedder(relative_features)
        pair = pair + self.token_bond_projection(input.token_bonds.unsqueeze(-1))
        return pair * pair_mask.unsqueeze(-1).to(pair.dtype)


class ODesignInputEmbeddings(nn.Module):
    r"""Aggregate reference atoms into token embeddings and append ODesign token features."""

    def __init__(
        self,
        single_size: int = 384,
        atom_feature_size: int = ODesignConfig.atom_features.size,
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
            atom_features, atom_mask.bool()[..., None], feature="ODesign atom features"
        )
        reference_positions = project_model_coordinates(
            reference_positions, reference_mask.bool() & atom_mask.bool(), feature="ODesign reference positions"
        )
        reference_charges = project_model_features(
            reference_charges, atom_mask.bool()[..., None], feature="ODesign reference charges"
        )
        token_features = project_model_features(
            token_features, valid_tokens[..., None], feature="ODesign token features"
        )
        design_features = project_model_features(
            design_features, valid_tokens[..., None], feature="ODesign design features"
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


class ODesignConstraintEmbeddings(nn.Module):
    r"""Embed pairwise target distances into the ODesign pair representation."""

    def __init__(
        self,
        *,
        pair_size: int = 128,
        hidden_size: int = 64,
        num_blocks: int = 2,
        num_bins: int = 39,
        min_distance: float = 3.25,
        max_distance: float = 50.75,
        dropout: float = 0.25,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.num_bins = num_bins
        self.min_distance = min_distance
        self.max_distance = max_distance
        self.pair_norm = LayerNorm(pair_size, backend=backend)
        self.pair_projection = nn.Linear(pair_size, hidden_size, bias=False)
        self.distogram_projection = nn.Linear(num_bins, hidden_size, bias=False)
        self.pair_update_stack = TrianglePairUpdateStack(
            num_blocks=num_blocks,
            pair_size=hidden_size,
            dropout=dropout,
            backend=backend,
        )
        self.hidden_norm = LayerNorm(hidden_size, backend=backend)
        self.activation = nn.ReLU()
        self.output_projection = nn.Linear(hidden_size, pair_size, bias=False)

    def forward(self, pair: Tensor, distances: Tensor, pair_mask: Tensor | None = None) -> Tensor:
        if pair_mask is not None:
            distances = project_model_features(
                distances, pair_mask.bool()[..., None], feature="ODesign constraint distances"
            )
            pair = project_model_features(pair, pair_mask.bool()[..., None], feature="ODesign pair features")
        boundaries = torch.linspace(
            self.min_distance,
            self.max_distance,
            self.num_bins - 1,
            device=distances.device,
            dtype=distances.dtype,
        )
        bins = (distances > boundaries).sum(dim=-1)
        distogram = F.one_hot(bins, self.num_bins).to(self.distogram_projection.weight)
        hidden = self.pair_projection(self.pair_norm(pair)) + self.distogram_projection(distogram)
        hidden = self.pair_update_stack(hidden, pair_mask=pair_mask)
        return self.output_projection(self.activation(self.hidden_norm(hidden)))


class ODesignEdmSampler(CoordinateEdmSampler):
    r"""
    ODesign EDM sampler: every step's random rotation and translation is undone after the update.

    The released ODesign generator reverses each step's augmentation, so sampling continues in the frame of the
    initial noise.
    """

    def _unaugment(self, coordinates: Tensor, transform: tuple[Tensor, Tensor, Tensor] | None) -> Tensor:
        return coordinates if transform is None else self._reverse_augmentation(coordinates, transform)


class ODesignTokenBondHead(nn.Module):
    r"""Predict whether each ODesign token pair is covalently connected."""

    def __init__(
        self,
        *,
        pair_size: int = 128,
        hidden_size: int = 128,
        num_bond_classes: int = ODesignPairwiseConfig.num_bond_classes,
    ) -> None:
        super().__init__()
        self.input_projection = nn.Linear(pair_size, hidden_size)
        self.output_projection = nn.Linear(hidden_size, num_bond_classes)

    def forward(self, pair: Tensor) -> Tensor:
        return self.output_projection(self.input_projection(pair))


def _augment_odesign_target(
    coordinates: Tensor,
    coordinate_mask: Tensor,
    *,
    num_samples: int,
    augmentation: bool,
    translation_scale: float,
    generator: torch.Generator | None,
) -> tuple[Tensor, tuple[Tensor | None, Tensor, Tensor]]:
    coordinates = project_model_coordinates(coordinates, coordinate_mask, feature="ODesign augmentation coordinates")
    center = weighted_mean(coordinates.transpose(-1, -2), coordinate_mask.unsqueeze(-2)).unsqueeze(-2)
    center = torch.where(coordinate_mask.any(-1, keepdim=True).unsqueeze(-1), center, 0)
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
        augmented = torch.einsum("bsad,bsde->bsae", centered, rotation)
        augmented = augmented + translation.unsqueeze(-2)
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
    augmented = torch.where(coordinate_mask[:, None, :, None], augmented, 0)
    return augmented, (rotation, translation, center)


def _reverse_odesign_augmentation(
    coordinates: Tensor,
    transform: tuple[Tensor | None, Tensor, Tensor],
) -> Tensor:
    rotation, translation, center = transform
    coordinates = coordinates - translation.unsqueeze(-2)
    if rotation is not None:
        coordinates = torch.einsum(
            "bsad,bsde->bsae",
            coordinates,
            rotation.transpose(-1, -2),
        )
    return coordinates + center.unsqueeze(-3)


def _normalize_odesign_input(
    input: ODesignInput | ODesignLigandInput, *, dtype: torch.dtype
) -> ODesignInput | ODesignLigandInput:
    r"""
    Project available geometry and valid model features without changing facts.

    Provisional slots with canonical index -1 remain active model rows. Reference
    geometry, source observations and chemical model features use separate masks.
    """
    with batch_model_validation():
        return _normalize_odesign_input_impl(input, dtype=dtype)


def _normalize_odesign_input_impl(
    input: ODesignInput | ODesignLigandInput, *, dtype: torch.dtype
) -> ODesignInput | ODesignLigandInput:
    result = cast(ODesignInput | ODesignLigandInput, cast(TensorClass, input).clone(recurse=False))
    atom_mask, token_mask = input.atom_mask.bool(), input.token_mask.bool()
    observed_mask = input.observed_mask.bool() & atom_mask
    valid_fixed = (~input.fixed_coordinate_mask.bool() | observed_mask).all()
    if torch.compiler.is_compiling():
        torch._assert_async(valid_fixed, "fixed ODesign atoms require available source coordinates")
    elif not bool(valid_fixed):
        fail("value_invalid", RequestRef("fixed_atoms", "unobserved source coordinates"))
    result.reference_positions = project_model_coordinates(
        input.reference_positions,
        input.reference_mask.bool() & atom_mask,
        dtype=dtype,
        feature="ODesign reference positions",
    )
    result.observed_positions = project_model_coordinates(
        input.observed_positions,
        observed_mask,
        dtype=dtype,
        feature="ODesign observed positions",
    )
    for name in ("atom_features", "reference_charges"):
        setattr(
            result,
            name,
            project_model_features(getattr(input, name), atom_mask[..., None], dtype=dtype, feature=f"ODesign {name}"),
        )
    for name in ("token_features", "design_features"):
        setattr(
            result,
            name,
            project_model_features(getattr(input, name), token_mask[..., None], dtype=dtype, feature=f"ODesign {name}"),
        )
    pair_mask = token_mask[..., :, None] & token_mask[..., None, :]
    result.token_bonds = project_model_features(
        input.token_bonds, pair_mask, dtype=dtype, feature="ODesign token relations"
    )
    result.constraint_distogram = project_model_features(
        input.constraint_distogram, pair_mask[..., None], dtype=dtype, feature="ODesign constraint distances"
    )
    msa_available = input.msa_mask.bool() & token_mask.unsqueeze(-2)
    result.msa_tokens = project_model_categories(
        input.msa_tokens, msa_available, num_classes=len(TOKENS), feature="ODesign MSA tokens"
    )
    result.msa_deletion_counts = project_model_counts(
        input.msa_deletion_counts, msa_available, feature="ODesign MSA deletion counts"
    )
    result.msa_mask = msa_available
    return result


class ODesignTrunkOutput(NamedTuple):
    r"""Intermediate representations produced by one recycled ODesign trunk evaluation."""

    token_embedding: Tensor
    single: Tensor
    pair: Tensor
    relative_features: RelativePositionBuckets


@tensorclass
class ODesignStructureTarget:
    r"""
    Ground-truth coordinates aligned to the ODesign atom axis.

    Attributes:
        coordinates: Target coordinates with shape ``(B, A, 3)``.
        coordinate_mask: Valid-coordinate mask with shape ``(B, A)``.
        covalent_bond_index: Undirected covalent target edges on the model atom
            axis, stored once with shape ``(B, E, 2)``.
        covalent_pair_mask: Known binary covalent status with shape ``(B, A, A)``.
    """

    coordinates: Tensor
    coordinate_mask: Tensor
    covalent_bond_index: Tensor
    covalent_pair_mask: Tensor = field(metadata={"ragged_dims": (0, 1)})


@tensorclass
class ODesignInput:
    r"""
    Prepared tensor input for [`ODesignModel`][ofoldx.models.odesign.model.ODesignModel].

    ``B`` is batch size, ``N`` token count, ``A`` atom count, and ``M`` MSA depth.
    Processors produce ``B=1``; multiple prepared inputs may be batched.

    Attributes:
        token_mask: Valid-token mask with shape ``(B, N)``.
        residue_index: Chain-local residue indices with shape ``(B, N)``.
        chain_index: Molecular-instance indices with shape ``(B, N)``.
        entity_index: Molecular-entity indices with shape ``(B, N)``.
        symmetry_index: Copy indices within each entity with shape ``(B, N)``.
        token_index: Token indices within each sample with shape ``(B, N)``.
        cyclic_period: Optional cyclic-position periods with shape ``(B, N)``.
        token_features: Canonical residue, MSA-profile, deletion, and hotspot
            features with shape ``(B, N, 2 * len(TOKENS) + 2)``.
        design_features: Unconditioned protein, RNA, DNA, and ligand identity
            states with shape ``(B, N, 4)``. The model prepends
            its atom embedding to both feature tensors.
        token_bonds: Token-level bond adjacency with shape ``(B, N, N)``.
        atom_features: Reference atom features with shape ``(B, A, config.atom_feature_size)``.
        atom_to_token: Token index for each atom with shape ``(B, A)``.
        atom_mask: Valid-atom mask with shape ``(B, A)``.
        atom_monomer: ``MonomerType`` of each atom's token with shape ``(B, A)``; the loss weights read it, and a
            ligand or provisional atom is ``NONE``.
        atom_token_mask: Tokens that are one atom each with shape ``(B, N)``.
        generated_atom_mask: Atom rows bound to no canonical atom with shape ``(B, A)``.
        reference_positions: Reference conformer coordinates with shape
            ``(B, A, 3)`` in angstroms.
        reference_space_id: Reference conformer group IDs with shape ``(B, A)``.
        reference_mask: Reference-coordinate validity mask with shape ``(B, A)``.
        reference_charges: Reference formal charges with shape ``(B, A, 1)``.
        observed_positions: Observed atom coordinates with shape ``(B, A, 3)`` in
            angstroms.
        observed_mask: Observed-coordinate validity mask with shape ``(B, A)``.
        fixed_coordinate_mask: Atoms fixed during sampling with shape ``(B, A)``.
        constraint_distogram: Observed pair distances with shape ``(B, N, N, 1)``.
        msa_tokens: Compact MSA token indices with shape ``(B, M, N)``.
        msa_deletion_counts: Raw int64 MSA deletion counts with shape ``(B, M, N)``.
        msa_mask: MSA validity mask with shape ``(B, M, N)``.
        token_representative_atom_index: Representative atom row of each token,
            used by the distogram target, with shape ``(B, N)``.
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
    token_bonds: Tensor = field(metadata={"ragged_dims": (0, 1)})
    atom_features: Tensor
    atom_to_token: Tensor
    atom_mask: Tensor
    atom_monomer: Tensor
    atom_token_mask: Tensor
    generated_atom_mask: Tensor
    reference_positions: Tensor
    reference_space_id: Tensor
    reference_mask: Tensor
    reference_charges: Tensor
    observed_positions: Tensor
    observed_mask: Tensor
    fixed_coordinate_mask: Tensor
    constraint_distogram: Tensor = field(metadata={"ragged_dims": (0, 1)})
    msa_tokens: Tensor = field(metadata={"ragged_dims": (0, 1)})
    msa_deletion_counts: Tensor = field(metadata={"ragged_dims": (0, 1)})
    msa_mask: Tensor = field(metadata={"ragged_dims": (0, 1)})
    token_representative_atom_index: Tensor


@tensorclass
class ODesignLigandInput:
    r"""
    Prepared tensor input for ligand generation with [`ODesignModel`][ofoldx.models.odesign.model.ODesignModel].

    Fields have the same shapes as [`ODesignInput`][]. ``generated_atom_mask``
    identifies the ordered provisional slots for generated coordinates and element probabilities.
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
    token_bonds: Tensor = field(metadata={"ragged_dims": (0, 1)})
    atom_features: Tensor
    atom_to_token: Tensor
    atom_mask: Tensor
    atom_monomer: Tensor
    atom_token_mask: Tensor
    generated_atom_mask: Tensor
    reference_positions: Tensor
    reference_space_id: Tensor
    reference_mask: Tensor
    reference_charges: Tensor
    observed_positions: Tensor
    observed_mask: Tensor
    fixed_coordinate_mask: Tensor
    constraint_distogram: Tensor = field(metadata={"ragged_dims": (0, 1)})
    msa_tokens: Tensor = field(metadata={"ragged_dims": (0, 1)})
    msa_deletion_counts: Tensor = field(metadata={"ragged_dims": (0, 1)})
    msa_mask: Tensor = field(metadata={"ragged_dims": (0, 1)})
    token_representative_atom_index: Tensor


class ODesignDenoiseOutput(TensorCollection):
    r"""
    Predictions from one explicit ODesign denoising call.

    Attributes:
        single: Trunk single representation with shape ``(B, N, single_size)``.
        pair: Trunk pair representation with shape ``(B, N, N, pair_size)``.
        coordinates: Denoised atom coordinates with shape ``(B, S, A, 3)`` in
            angstroms.
        distogram_logits: Token-pair distance logits with shape ``(B, N, N, D)``.
        token_bond_logits: Token-pair bond logits with shape
            ``(B, N, N, C_bond)``.
    """

    single: Tensor
    pair: Tensor
    coordinates: Tensor
    distogram_logits: Tensor
    token_bond_logits: Tensor


class ODesignSamplingOutput(TensorCollection):
    r"""
    Predictions from one ODesign sampling call.

    Attributes:
        single: Trunk single representations with shape ``(B, K, N, single_size)``.
        pair: Trunk pair representations with shape ``(B, K, N, N, pair_size)``.
        coordinates: Sampled atom coordinates with shape ``(B, K, S, A, 3)`` in
            angstroms.
        distogram_logits: Token-pair distance logits with shape
            ``(B, K, N, N, D)``.
        token_bond_logits: Token-pair bond logits with shape
            ``(B, K, N, N, C_bond)``.
    """

    single: Tensor
    pair: Tensor
    coordinates: Tensor
    distogram_logits: Tensor
    token_bond_logits: Tensor


class ODesignOutput(ODesignDenoiseOutput):
    r"""
    Predictions from stochastic target corruption and denoising.

    Attributes:
        single: Trunk single representation with shape ``(B, N, single_size)``.
        pair: Trunk pair representation with shape ``(B, N, N, pair_size)``.
        coordinates: Denoised atom coordinates in the target's original frame,
            with shape ``(B, S, A, 3)``.
        distogram_logits: Token-pair distance logits with shape ``(B, N, N, D)``.
        token_bond_logits: Token-pair bond logits with shape
            ``(B, N, N, C_bond)``.
        noise_level: Sampled EDM noise levels with shape ``(B, S)``.
    """

    noise_level: Tensor
