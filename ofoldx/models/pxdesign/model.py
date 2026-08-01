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

r"""PyTorch PXDesign model."""

from __future__ import annotations

import math
import operator
from dataclasses import field, replace
from typing import NamedTuple, cast

import torch
from danling.tensors import NestedTensor
from tensordict import TensorClass, tensorclass
from torch import Tensor, nn

from ...data.tokenization import TOKENS
from ...errors import RequestRef, fail
from ...functions import weighted_mean
from ...functions.batch import insert_sample_axis
from ...functions.diffusion.sampling import draw_normal, draw_normal_like
from ...functions.embedding import RelativePositionBuckets, generate_relative_position_features
from ...functions.geometry import apply_rigid_transform, uniform_random_rotation
from ...modules.atom import AtomConditioner, AtomPairEncoder, AtomToTokenEncoder, LocalAtomWindowing
from ...modules.attention import PerBlockPairBiasProjection
from ...modules.denoiser import CoordinateDenoiser
from ...modules.diffusion import CoordinateEdmSampler, EdmScheduler
from ...modules.diffusion.sampling import CoordinateDenoiseContext, denoise_coordinates
from ...modules.diffusion.types import CoordinateDenoiseFn
from ...modules.transformer import NormalizedKeyAtomCrossAttentionTransformerEncoderBlock
from ..base import Model
from ..processing import project_model_coordinates
from ..tensors import TensorCollection
from .config import PxDesignConfig


class PxDesignModel(Model):
    r"""
    Generate protein backbones with PXDesign.

    Training ``forward`` accepts [`PxDesignInput`][] and returns [`PxDesignOutput`][].
    Explicit denoising and sampling return [`PxDesignSamplingOutput`][].
    [`PxDesignPipeline`][ofoldx.models.pxdesign.PxDesignPipeline] prepares inputs and
    decodes sampling tensors into public results.

    Args:
        config: Model architecture and inference configuration.

    Examples:
        >>> import torch
        >>> from ofoldx.models.pxdesign import PxDesignConfig, PxDesignModel
        >>> with torch.device("meta"):
        ...     model = PxDesignModel(PxDesignConfig())
        >>> model.training
        True
    """

    config_class = PxDesignConfig
    config: PxDesignConfig

    def __init__(self, config: PxDesignConfig | None = None) -> None:
        config = self.config_class() if config is None else config
        config.validate()
        super().__init__(config)
        self.condition_embeddings = PxDesignConditionEmbeddings(config)
        denoiser = config.denoiser
        self.coordinate_denoiser = CoordinateDenoiser(
            num_encoder_blocks=denoiser.num_token_encoder_blocks,
            num_encoder_attention_heads=denoiser.num_token_encoder_attention_heads,
            sigma_data=denoiser.sigma_data,
            atom_hidden_size=denoiser.atom_hidden_size,
            atom_pair_hidden_size=denoiser.atom_pair_hidden_size,
            token_hidden_size=denoiser.token_hidden_size,
            single_size=config.single_size,
            pair_size=config.pair_size,
            token_feature_size=config.token_feature_size,
            relative_position_size=4 * config.max_relative_residue + 2 * config.max_relative_chain + 7,
            atom_feature_size=config.atom_feature_size,
            num_atom_encoder_blocks=denoiser.num_atom_encoder_blocks,
            num_atom_encoder_attention_heads=denoiser.num_atom_encoder_attention_heads,
            num_atom_decoder_blocks=denoiser.num_atom_decoder_blocks,
            num_atom_decoder_attention_heads=denoiser.num_atom_decoder_attention_heads,
            num_query_atoms=denoiser.num_query_atoms,
            num_key_atoms=denoiser.num_key_atoms,
        )
        sampler = config.sampler
        self.coordinate_sampler = PxDesignEdmSampler(
            scheduler=EdmScheduler(
                max_noise_level=sampler.max_noise_level,
                min_noise_level=sampler.min_noise_level,
                rho=sampler.rho,
                sigma_data=denoiser.sigma_data,
            ),
            churn_rate=sampler.churn_rate,
            min_churn_noise_level=sampler.min_churn_noise_level,
            noise_scale=sampler.noise_scale,
            min_step_scale=sampler.min_step_scale,
            max_step_scale=sampler.max_step_scale,
            step_scale_schedule=sampler.step_scale_schedule,
        )
        self.post_init()

    def forward(
        self,
        input: PxDesignInput,
        *,
        noisy_coordinates: Tensor | None = None,
        noise_level: Tensor | None = None,
        target: PxDesignStructureTarget | None = None,
        target_coordinates: Tensor | None = None,
        num_samples: int = 1,
        coordinate_augmentation: bool = True,
        noise_log_mean: float = -1.2,
        noise_log_std: float = 1.5,
        generator: torch.Generator | None = None,
    ) -> PxDesignSamplingOutput | PxDesignOutput:
        r"""
        Denoise randomly corrupted target coordinates for diffusion training.

        When ``noisy_coordinates`` and ``noise_level`` are supplied explicitly, this delegates to
        [`denoise`][ofoldx.models.pxdesign.PxDesignModel.denoise]. Otherwise, target coordinates
        are optionally rigidly augmented per sample and corrupted with log-normal EDM noise.

        Args:
            input: Prepared PXDesign input tensors.
            noisy_coordinates: Optional noisy atom coordinates with shape ``(B, S, A, 3)``.
            noise_level: Optional diffusion noise levels with shape ``(B, S)`` accompanying
                ``noisy_coordinates``.
            target: Optional aligned [`PxDesignStructureTarget`][] supplying clean coordinates
                and resolved-atom masks. Mutually exclusive with ``target_coordinates``.
            target_coordinates: Optional clean atom coordinates with shape ``(B, A, 3)`` used when
                ``noisy_coordinates`` and ``target`` are omitted. ``None`` uses
                ``input.reference_positions``.
            num_samples: Number ``S`` of independently corrupted copies per input.
            coordinate_augmentation: Whether to apply random rigid augmentation to each sample.
            noise_log_mean: Mean of the log-normal noise distribution.
            noise_log_std: Standard deviation of the log-normal noise distribution.
            generator: Optional generator for rigid augmentation, noise levels, and coordinate noise.

        Returns:
            [`PxDesignSamplingOutput`][] for explicit noisy-coordinate inputs, or
            [`PxDesignOutput`][] with augmented targets and noise levels when noise is sampled here.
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
            )
        if target is not None and target_coordinates is not None:
            fail(
                "value_invalid",
                RequestRef("target", "supplied with target_coordinates"),
                invariant="target_mutually_exclusive_with_target_coordinates",
            )
        num_samples = operator.index(num_samples)
        if num_samples < 1:
            fail("value_invalid", RequestRef("num_samples", str(num_samples)))
        representations = self.encode_condition(input)
        if target is not None:
            clean_coordinates = target.coordinates
            mask = input.atom_mask.to(torch.bool) & target.coordinate_mask.to(torch.bool)
        else:
            clean_coordinates = input.reference_positions if target_coordinates is None else target_coordinates
            mask = input.atom_mask.to(torch.bool)
        clean_coordinates = project_model_coordinates(
            clean_coordinates,
            mask,
            dtype=representations.single.dtype,
            feature="PXDesign training target",
        )
        augmented_target_coordinates, _ = _augment_target_coordinates(
            clean_coordinates,
            mask,
            num_samples=num_samples,
            augmentation=coordinate_augmentation,
            translation_scale=1.0,
            generator=generator,
        )
        noise_template = mask.any(dim=-1).to(dtype=augmented_target_coordinates.dtype).unsqueeze(-1)
        normal = draw_normal_like(noise_template.expand(-1, num_samples), generator)
        sampled_noise_level = (
            self.coordinate_denoiser.preconditioner.sigma_data * (noise_log_mean + noise_log_std * normal).exp()
        )
        coordinate_noise = draw_normal_like(augmented_target_coordinates, generator)
        sampled_noisy_coordinates = (
            augmented_target_coordinates + sampled_noise_level[..., None, None] * coordinate_noise
        )
        denoise_output = self._denoise_from_condition(
            input,
            representations,
            noisy_coordinates=sampled_noisy_coordinates,
            noise_level=sampled_noise_level,
            use_conditioning=True,
        )
        return PxDesignOutput(
            single=denoise_output.single,
            pair=denoise_output.pair,
            coordinates=denoise_output.coordinates,
            augmented_target_coordinates=augmented_target_coordinates,
            noise_level=sampled_noise_level,
            batch_size=[denoise_output.coordinates.shape[0]],
        )

    def denoise(
        self,
        input: PxDesignInput,
        *,
        noisy_coordinates: Tensor,
        noise_level: Tensor,
    ) -> PxDesignSamplingOutput:
        r"""
        Denoise atom coordinates at explicitly supplied EDM noise levels.

        ``B`` is batch size, ``S`` is the coordinate-sample axis, ``N`` is token
        count, and ``A`` is atom count.

        Args:
            input: Prepared PXDesign input tensors.
            noisy_coordinates: Noisy atom coordinates with shape ``(B, S, A, 3)`` in
                angstroms.
            noise_level: Diffusion noise levels with shape ``(B, S)``.

        Returns:
            A [`PxDesignSamplingOutput`][] with condition representations and denoised
                ``coordinates`` of shape ``(B, S, A, 3)`` in angstroms.
        """
        representations = self.encode_condition(input)
        return self._denoise_from_condition(
            input,
            representations,
            noisy_coordinates=noisy_coordinates,
            noise_level=noise_level,
            use_conditioning=True,
        )

    @torch.no_grad()
    def sample(
        self,
        input: PxDesignInput,
        *,
        num_samples: int = 100,
        num_sampling_steps: int | None = None,
        sample_chunk_size: int | None = 10,
        generator: torch.Generator | None = None,
    ) -> PxDesignSamplingOutput:
        r"""
        Sample atom coordinates and return raw predictions.

        ``B`` is batch size, ``S`` is ``num_samples``, ``N`` is token count, and ``A``
        is atom count.

        Args:
            input: Prepared PXDesign input tensors.
            num_samples: Number of coordinate samples per batch item.
            num_sampling_steps: Number of diffusion transitions. ``None`` uses the configured value.
            sample_chunk_size: Maximum samples denoised simultaneously. ``None``
                evaluates all samples together.
            generator: Random generator used for reference-conformer augmentation and
                coordinate sampling.

        Returns:
            A [`PxDesignSamplingOutput`][] with ``single`` of shape
                ``(B, N, single_size)``, ``pair`` of shape ``(B, N, N, pair_size)``,
                and ``coordinates`` of shape ``(B, S, A, 3)`` in angstroms.
        """
        num_samples = operator.index(num_samples)
        if num_samples < 1:
            fail("value_invalid", RequestRef("num_samples", str(num_samples)))
        num_sampling_steps = (
            self.config.sampler.num_sampling_steps if num_sampling_steps is None else operator.index(num_sampling_steps)
        )
        if num_sampling_steps < 1:
            fail("value_invalid", RequestRef("num_sampling_steps", str(num_sampling_steps)))

        input = _augment_reference_conformers(input, generator)
        representations = self.encode_condition(input)
        with torch.autocast(device_type=input.reference_positions.device.type, enabled=False):
            single_dtype = self.coordinate_denoiser.conditioner.single_projection.weight.dtype
            pair_dtype = self.coordinate_denoiser.conditioner.pair_projection.weight.dtype
            denoise_context = self._denoise_context(
                input,
                PxDesignConditionOutput(
                    token_embedding=representations.token_embedding.to(dtype=single_dtype),
                    single=representations.single.to(dtype=single_dtype),
                    pair=representations.pair.to(dtype=pair_dtype),
                    relative_features=replace(representations.relative_features, dtype=pair_dtype),
                ),
            )
            coordinates = self.coordinate_sampler(
                self.coordinate_denoiser.prepare(denoise_context),
                context=denoise_context,
                num_samples=num_samples,
                num_sampling_steps=num_sampling_steps,
                sample_chunk_size=sample_chunk_size,
                generator=generator,
            )
        return PxDesignSamplingOutput(
            single=representations.single,
            pair=representations.pair,
            coordinates=coordinates,
            batch_size=[coordinates.shape[0]],
        )

    def encode_condition(
        self,
        input: PxDesignInput,
    ) -> PxDesignConditionOutput:
        r"""
        Encode target, binder, and hotspot conditions.

        ``B`` is batch size and ``N`` is token count.

        Args:
            input: Prepared PXDesign input tensors.

        Returns:
            A [`PxDesignConditionOutput`][] containing ``token_embedding`` with shape
                ``(B, N, token_feature_size)``, ``single`` with shape
                ``(B, N, single_size)``, ``pair`` with shape ``(B, N, N, pair_size)``,
                and ``relative_features`` with leading shape ``(B, N, N)``.
        """
        token_embedding, pair = self.condition_embeddings(input)
        if isinstance(token_embedding, NestedTensor):
            packed = token_embedding.values()
            single = token_embedding.packed_with_static_tail(packed.new_zeros(packed.shape[0], self.config.single_size))
        else:
            single = token_embedding.new_zeros(*token_embedding.shape[:-1], self.config.single_size)
        relative_features = generate_relative_position_features(
            residue_index=input.residue_index,
            chain_index=input.chain_index,
            entity_index=input.entity_index,
            symmetry_index=input.symmetry_index,
            token_index=input.token_index,
            max_relative_residue=self.config.max_relative_residue,
            max_relative_chain=self.config.max_relative_chain,
            dtype=token_embedding.dtype,
        )
        return PxDesignConditionOutput(
            token_embedding=token_embedding,
            single=single,
            pair=pair,
            relative_features=relative_features,
        )

    def _denoise_from_condition(
        self,
        input: PxDesignInput,
        representations: PxDesignConditionOutput,
        *,
        noisy_coordinates: Tensor,
        noise_level: Tensor,
        use_conditioning: bool,
        sample_chunk_size: int | None = None,
    ) -> PxDesignSamplingOutput:
        r"""Denoise coordinates from precomputed condition representations."""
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
        return PxDesignSamplingOutput(
            single=representations.single,
            pair=representations.pair,
            coordinates=coordinates,
            batch_size=[coordinates.shape[0]],
        )

    def _denoise_context(
        self,
        input: PxDesignInput,
        representations: PxDesignConditionOutput,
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


class PxDesignEdmSampler(CoordinateEdmSampler):
    r"""The PXDesign EDM predictor-corrector sampling loop."""

    def __init__(
        self,
        *,
        scheduler: EdmScheduler | None = None,
        churn_rate: float = 1.0,
        min_churn_noise_level: float = 0.01,
        noise_scale: float = 1.003,
        min_step_scale: float = 1.0,
        max_step_scale: float = 2.5,
        step_scale_schedule: str = "piecewise_65",
        backend: str = "auto",
    ) -> None:
        super().__init__(
            scheduler=scheduler,
            churn_rate=churn_rate,
            min_churn_noise_level=min_churn_noise_level,
            noise_scale=noise_scale,
            step_scale=min_step_scale,
            backend=backend,
        )
        self.min_step_scale = min_step_scale
        self.max_step_scale = max_step_scale
        self.step_scale_schedule = step_scale_schedule

    def forward(  # type: ignore[override]
        self,
        denoise: CoordinateDenoiseFn,
        *,
        context: CoordinateDenoiseContext,
        num_samples: int = 1,
        num_sampling_steps: int = 400,
        sample_chunk_size: int | None = None,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        if num_samples < 1:
            fail("value_invalid", RequestRef("num_samples", str(num_samples)))
        if sample_chunk_size is not None and sample_chunk_size < 1:
            fail("value_invalid", RequestRef("sample_chunk_size", str(sample_chunk_size)))
        noise_schedule = self.scheduler(
            num_sampling_steps=num_sampling_steps,
            device=context.device,
            dtype=context.dtype,
        )
        chunk_size = num_samples if sample_chunk_size is None else min(sample_chunk_size, num_samples)
        reference = context.reference_positions
        coordinates = noise_schedule[0] * draw_normal_like(
            insert_sample_axis(reference, num_samples, dim=-3), generator
        )
        observed = context.atom_mask.bool()[..., None, :] & torch.ones_like(coordinates[..., 0], dtype=torch.bool)
        coordinates = project_model_coordinates(coordinates, observed, feature="PXDesign sampled coordinates")
        schedule_length = noise_schedule.shape[0]

        for step_index, (sigma_prev, sigma_next) in enumerate(zip(noise_schedule[:-1], noise_schedule[1:])):
            coordinates = project_model_coordinates(coordinates, observed, feature="PXDesign sampler coordinates")
            center = weighted_mean(coordinates.transpose(-1, -2), observed.unsqueeze(-2)).unsqueeze(-2)
            center = torch.where(observed.any(-1, keepdim=True).unsqueeze(-1), center, 0)
            coordinates = project_model_coordinates(
                coordinates - center, observed, feature="PXDesign centered coordinates"
            )
            batch_shape = coordinates.shape[:-2]
            random_device = coordinates.device if generator is None else generator.device
            rotations = (
                uniform_random_rotation(
                    math.prod(batch_shape),
                    device=random_device,
                    dtype=coordinates.dtype,
                    generator=generator,
                )
                .to(coordinates.device)
                .reshape(*batch_shape, 3, 3)
            )
            translations = draw_normal(
                (*batch_shape, 3),
                device=coordinates.device,
                dtype=coordinates.dtype,
                generator=generator,
            )
            coordinates = project_model_coordinates(
                apply_rigid_transform(coordinates, rotations, translations),
                observed,
                feature="PXDesign rigid augmentation",
            )

            gamma = torch.where(
                sigma_next > self.min_churn_noise_level,
                sigma_next.new_tensor(self.churn_rate),
                sigma_next.new_zeros(()),
            )
            sigma_hat = sigma_prev * (gamma + 1)
            churn = draw_normal_like(coordinates, generator)
            noisy_coordinates = project_model_coordinates(
                coordinates + (self.noise_scale * torch.sqrt(sigma_hat**2 - sigma_prev**2) * churn),
                observed,
                feature="PXDesign churn coordinates",
            )

            fraction = step_index / schedule_length
            minimum = float(self.min_step_scale)
            maximum = float(self.max_step_scale)
            if self.step_scale_schedule == "const":
                step_scale = minimum
            elif self.step_scale_schedule == "linear":
                step_scale = minimum + (maximum - minimum) * fraction
            elif self.step_scale_schedule == "poly":
                step_scale = minimum + (maximum - minimum) * fraction**2
            elif self.step_scale_schedule == "cos":
                step_scale = minimum + 0.5 * (maximum - minimum) * (1 - math.cos(math.pi * fraction))
            elif self.step_scale_schedule == "piecewise":
                step_scale = minimum if fraction < 0.5 else maximum
            elif self.step_scale_schedule == "piecewise_65":
                step_scale = minimum if fraction < 0.65 else maximum
            elif self.step_scale_schedule == "piecewise_70":
                step_scale = minimum if fraction < 0.70 else maximum
            else:
                fail("value_invalid", RequestRef("step_scale_schedule", self.step_scale_schedule))

            chunks: list[Tensor] = []
            for sample_start in range(0, num_samples, chunk_size):
                num_chunk_samples = min(chunk_size, num_samples - sample_start)
                sample_end = sample_start + num_chunk_samples
                chunk_noisy_coordinates = noisy_coordinates[..., sample_start:sample_end, :, :]
                leading_shape = noisy_coordinates.shape[:-3]
                sample_count = chunk_noisy_coordinates.shape[-3]
                noise_level = sigma_hat.reshape((1,) * (len(leading_shape) + 1)).expand(
                    *leading_shape,
                    sample_count,
                )
                denoised_coordinates = denoise(
                    context.to_denoising_input(
                        noisy_coordinates=chunk_noisy_coordinates,
                        noise_level=noise_level,
                    )
                )
                if (
                    isinstance(denoised_coordinates, NestedTensor)
                    and isinstance(chunk_noisy_coordinates, NestedTensor)
                    and (
                        denoised_coordinates.ragged_dims != chunk_noisy_coordinates.ragged_dims
                        or denoised_coordinates.packed_dim_order != chunk_noisy_coordinates.packed_dim_order
                    )
                ):
                    denoised_coordinates = denoised_coordinates.expand_as(chunk_noisy_coordinates)

                derivative = (chunk_noisy_coordinates - denoised_coordinates) / noise_level[..., None, None]
                next_coordinates = chunk_noisy_coordinates + step_scale * (sigma_next - sigma_hat) * derivative
                chunks.append(next_coordinates)
            coordinates = torch.cat(chunks, dim=-3)
        return project_model_coordinates(coordinates, observed, feature="PXDesign sampled output")


class PxDesignConditionEmbeddings(nn.Module):
    r"""
    Embed PXDesign atom, token, and conditional-template features.

    The centred [`windowing`][ofoldx.modules.atom.window.LocalAtomWindowing] builds the local atom geometry
    of the reference atoms, which are conditioned, have their local pairs encoded and projected to every
    block's attention bias, and are mean-pooled to tokens after local attention.
    """

    def __init__(self, config: PxDesignConfig, *, backend: str = "auto") -> None:
        super().__init__()
        embedder = config.condition_embeddings
        self.windowing = LocalAtomWindowing(embedder.num_query_atoms, embedder.num_key_atoms)
        self.atom_conditioner = AtomConditioner(config.atom_feature_size, embedder.atom_hidden_size)
        self.atom_pair_encoder = AtomPairEncoder(embedder.atom_hidden_size, embedder.atom_pair_hidden_size)
        self.atom_pair_bias_projection = PerBlockPairBiasProjection(
            pair_size=embedder.atom_pair_hidden_size,
            num_blocks=embedder.num_atom_encoder_blocks,
            num_attention_heads=embedder.num_atom_encoder_attention_heads,
            bias=False,
            backend=backend,
        )
        self.atom_encoder = AtomToTokenEncoder(
            embedder.atom_hidden_size,
            embedder.token_hidden_size,
            embedder.num_atom_encoder_blocks,
            embedder.num_atom_encoder_attention_heads,
            block=NormalizedKeyAtomCrossAttentionTransformerEncoderBlock,
            backend=backend,
        )
        # Design, pLDDT, and hotspot conditions each contribute one scalar.
        input_size = embedder.token_hidden_size + len(TOKENS) + 3
        self.input_projection = nn.Linear(input_size, config.token_feature_size)
        self.template_embedder = PxDesignConditionalTemplateEmbedder(
            pair_size=config.pair_size,
            num_distogram_bins=config.num_distogram_bins,
        )

    def forward(self, input: PxDesignInput) -> tuple[Tensor, Tensor]:
        local_geometry = self.windowing(
            input.reference_positions,
            input.reference_space_id,
            input.atom_mask,
            input.reference_mask,
        )
        atom_conditioning = self.atom_conditioner(
            input.atom_features,
            reference_positions=input.reference_positions,
            reference_charges=input.reference_charges,
            reference_mask=input.reference_mask,
        )
        atom_pair = self.atom_pair_encoder(atom_conditioning, local_geometry)
        atom_token_embedding = self.atom_encoder(
            atom_conditioning,
            self.atom_pair_bias_projection(atom_pair),
            input.atom_mask,
            input.atom_to_token,
            input.residue_type_features,
            local_geometry.window_info,
        )
        token_embedding = self.input_projection(
            torch.cat(
                (
                    atom_token_embedding,
                    input.residue_type_features.to(atom_token_embedding),
                    input.design_features.to(atom_token_embedding),
                    input.plddt.to(atom_token_embedding),
                    input.hotspot.to(atom_token_embedding),
                ),
                dim=-1,
            )
        )
        pair = self.template_embedder(
            input.template_distance_bins,
            input.template_pair_mask,
        )
        return token_embedding, pair.to(token_embedding)


class PxDesignConditionalTemplateEmbedder(nn.Module):
    r"""Embed conditional-template distance-bin IDs."""

    def __init__(self, pair_size: int = 128, num_distogram_bins: int = PxDesignConfig.num_distogram_bins) -> None:
        super().__init__()
        self.embedding = nn.Embedding(num_distogram_bins + 1, pair_size)

    def forward(self, template_distance_bins: Tensor, template_pair_mask: Tensor) -> Tensor:
        embedding_ids = template_pair_mask.to(dtype=torch.long) * (template_distance_bins.to(dtype=torch.long) + 1)
        return self.embedding(embedding_ids)


def _augment_target_coordinates(
    coordinates: Tensor,
    coordinate_mask: Tensor,
    *,
    num_samples: int,
    augmentation: bool,
    translation_scale: float,
    generator: torch.Generator | None,
) -> tuple[Tensor, tuple[Tensor | None, Tensor, Tensor]]:
    r"""Center coordinates and optionally apply rigid augmentation."""
    coordinates = project_model_coordinates(coordinates, coordinate_mask, feature="PXDesign augmentation coordinates")
    observed = coordinate_mask.to(dtype=torch.bool) & torch.ones_like(coordinates[..., 0], dtype=torch.bool)
    center = weighted_mean(coordinates.transpose(-1, -2), observed.unsqueeze(-2)).unsqueeze(-2)
    center = torch.where(observed.any(-1, keepdim=True).unsqueeze(-1), center, 0)
    sample_coordinates = (coordinates - center).unsqueeze(-3).expand(-1, num_samples, -1, -1)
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
        augmented = apply_rigid_transform(sample_coordinates, rotation, translation)
    else:
        rotation = None
        translation = torch.zeros(
            batch_size,
            num_samples,
            3,
            device=coordinates.device,
            dtype=coordinates.dtype,
        )
        augmented = sample_coordinates
    expanded_observed = observed.unsqueeze(-2).expand(-1, num_samples, -1)
    augmented = project_model_coordinates(augmented, expanded_observed, feature="PXDesign augmented coordinates")
    return augmented, (rotation, translation, center)


def _augment_reference_conformers(
    input: PxDesignInput,
    generator: torch.Generator | None,
) -> PxDesignInput:
    r"""Apply the independent per-residue reference augmentation."""
    available = input.reference_mask.bool() & input.atom_mask.bool()
    positions = input.reference_positions
    nested = isinstance(positions, NestedTensor)
    if nested:
        nested_positions = cast(NestedTensor, positions)
        nested_available = cast(NestedTensor, available)
        values = nested_positions.values()
        spaces = input.reference_space_id.values().to(dtype=torch.long)
        position_batch = nested_positions.packed_batch_indices(device=nested_positions.device, dtype=torch.long)
        available_values = nested_available.values().bool()
    else:
        values = positions
        spaces = input.reference_space_id.to(dtype=torch.long)
        batch_size, atom_count = positions.shape[:2]
        position_batch = (
            torch.arange(batch_size, device=positions.device, dtype=torch.long)
            .unsqueeze(-1)
            .expand(batch_size, atom_count)
            .reshape(-1)
        )
        available_values = available.bool().reshape(-1)
        values = values.reshape(-1, 3)
    spaces = spaces.reshape(-1)
    active = available_values & torch.ones_like(values[..., 0], dtype=torch.bool)
    if bool(active.any()):
        device = positions.device
        max_space = int(spaces.max().item()) + 1 if spaces.numel() else 1
        keys = position_batch * max_space + spaces
        active_keys = keys[active]
        unique_keys = torch.unique(active_keys, sorted=True)
        group_count = unique_keys.numel()
        group = torch.searchsorted(unique_keys, keys).clamp_max(max(group_count - 1, 0))
        in_group = active & (unique_keys[group] == keys)
        random_device = device if generator is None else generator.device
        translations = (
            2
            * torch.rand(
                group_count,
                3,
                device=random_device,
                dtype=values.dtype,
                generator=generator,
            ).to(device)
            - 1
        )
        rotations = uniform_random_rotation(
            group_count,
            device=random_device,
            dtype=values.dtype,
            generator=generator,
        ).to(device)
        group_weight = torch.zeros(group_count, device=device, dtype=values.dtype)
        group_weight.index_add_(
            0,
            group[in_group],
            torch.ones(int(in_group.sum()), device=device, dtype=values.dtype),
        )
        group_center = torch.zeros(group_count, 3, device=device, dtype=values.dtype)
        group_center.index_add_(0, group[in_group], values[in_group])
        group_center = group_center / group_weight.clamp_min(1).unsqueeze(-1)
        centered = values - group_center[group]
        augmented = torch.einsum(
            "ni,nij->nj",
            centered + translations[group],
            rotations[group].transpose(-1, -2),
        )
        values = torch.where(in_group.unsqueeze(-1), augmented, values)
    augmented_positions: Tensor
    if nested:
        augmented_positions = cast(NestedTensor, positions).packed_with_static_tail(values)
    else:
        augmented_positions = values.reshape(positions.shape)
    result = cast(PxDesignInput, cast(TensorClass, input).clone(recurse=False))
    result.reference_positions = project_model_coordinates(
        augmented_positions, available, feature="PXDesign references"
    )
    return result


class PxDesignConditionOutput(NamedTuple):
    r"""Intermediate representations produced by PXDesign condition encoding."""

    token_embedding: Tensor
    single: Tensor
    pair: Tensor
    relative_features: RelativePositionBuckets


@tensorclass
class PxDesignInput:
    r"""
    Input tensors for PXDesign.

    ``B`` is batch size, ``N`` token count, and ``A`` atom count.

    Attributes:
        residue_index: Chain-local residue indices with shape ``(B, N)``.
        chain_index: Molecular-instance indices with shape ``(B, N)``.
        entity_index: Molecular-entity indices with shape ``(B, N)``.
        symmetry_index: Copy indices within each entity with shape ``(B, N)``.
        token_index: Token indices within each sample with shape ``(B, N)``.
        atom_features: Reference atom features with shape ``(B, A, C_atom)``.
        atom_to_token: Token index for each atom with shape ``(B, A)``.
        atom_mask: Valid-atom mask with shape ``(B, A)``.
        reference_positions: Reference conformer coordinates with shape
            ``(B, A, 3)`` in angstroms.
        reference_space_id: Reference conformer group IDs with shape ``(B, A)``.
        reference_mask: Reference-coordinate validity mask with shape ``(B, A)``.
        reference_charges: Reference formal charges with shape ``(B, A, 1)``.
        residue_type_features: One-hot canonical-class features with shape
            ``(B, N, 72)``.
        design_features: Generated-token indicator with shape ``(B, N, 1)``.
        plddt: Per-token confidence condition with shape ``(B, N, 1)``.
        hotspot: Per-token hotspot condition with shape ``(B, N, 1)``.
        template_distance_bins: Integer distance-bin indices with shape ``(B, N, N)``.
        template_pair_mask: Valid-template-pair mask with shape ``(B, N, N)``.
    """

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
    reference_mask: Tensor
    reference_charges: Tensor
    residue_type_features: Tensor
    design_features: Tensor
    plddt: Tensor
    hotspot: Tensor
    template_distance_bins: Tensor = field(metadata={"ragged_dims": (0, 1)})
    template_pair_mask: Tensor = field(metadata={"ragged_dims": (0, 1)})


@tensorclass
class PxDesignStructureTarget:
    r"""
    Aligned structure truth on PXDesign's model atom axis.

    Attributes:
        coordinates: Clean atom coordinates in angstroms with shape ``(B, A, 3)`` or a
            batch-first ``NestedTensor`` of ``(A_i, 3)`` elements.
        coordinate_mask: Boolean resolved-atom mask with shape ``(B, A)`` or ragged equivalent.
        atom_is_nucleotide: Boolean DNA/RNA atom mask with shape ``(B, A)`` or ragged equivalent.
        bond_atom_index: Model-axis covalent bond endpoint indices ``(B, E, 2)`` or ragged equivalent.
        bond_mask: Boolean mask of observed covalent bonds ``(B, E)`` or ragged equivalent.
    """

    coordinates: Tensor = field(metadata={"ragged_dims": (0,)})
    coordinate_mask: Tensor = field(metadata={"ragged_dims": (0,)})
    atom_is_nucleotide: Tensor = field(metadata={"ragged_dims": (0,)})
    bond_atom_index: Tensor = field(metadata={"ragged_dims": (0,)})
    bond_mask: Tensor = field(metadata={"ragged_dims": (0,)})


class PxDesignSamplingOutput(TensorCollection):
    r"""
    Predictions from one PXDesign denoising or sampling call.

    Attributes:
        single: Condition single representation with shape ``(B, N, single_size)``.
        pair: Condition pair representation with shape ``(B, N, N, pair_size)``.
        coordinates: Predicted atom coordinates with shape ``(B, S, A, 3)`` in
            angstroms.
    """

    single: Tensor
    pair: Tensor
    coordinates: Tensor


class PxDesignOutput(PxDesignSamplingOutput):
    r"""
    Predictions from one PXDesign differentiable denoising pass with sampled noise.

    Attributes:
        augmented_target_coordinates: Clean target coordinates after optional rigid augmentation with shape
            ``(B, S, A, 3)`` in angstroms.
        noise_level: Sampled EDM noise standard deviations with shape ``(B, S)`` in angstroms.
    """

    augmented_target_coordinates: Tensor
    noise_level: Tensor
