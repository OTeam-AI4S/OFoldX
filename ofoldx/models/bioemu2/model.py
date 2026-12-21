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

r"""PyTorch BioEmu2 model."""

from __future__ import annotations

import math
import operator
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any, cast

import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from tensordict import tensorclass
from torch import Tensor, nn

from ...data.atom import LocalAtomWindowInfo
from ...data.tokenization import TOKENS
from ...errors import RequestRef, fail
from ...functions.atom.nested import gather_packed_atom_windows
from ...functions.atom.window import (
    atom_to_token_mean,
    gather_atom_windows,
    gather_key_windows,
    token_pair_to_atom_window_gather,
    token_to_atom_broadcast,
)
from ...functions.attention import projected_attention
from ...functions.backend import resolve_config_backend
from ...functions.batch import insert_sample_axis
from ...functions.diffusion import draw_normal, draw_normal_like
from ...functions.embedding import RelativePositionBuckets, generate_relative_position_features
from ...functions.geometry import quaternion_to_matrix, rotate_vectors, weighted_rigid_align
from ...functions.msa import categorical_msa_projection
from ...functions.normalization import layer_norm
from ...functions.pair import pair_mask_from_token_mask
from ...functions.reduction import weighted_mean
from ...modules.atom import LocalAtomWindowing
from ...modules.attention.multihead import GatedMultiheadAttentionProjection
from ...modules.attention.pair_bias import project_pair_bias
from ...modules.diffusion.edm import EdmPreconditioner
from ...modules.embedding import (
    ContactConditioning,
    FrozenFourierEmbedding,
    NormalizedFeatureProjection,
    RelativePositionEmbedder,
)
from ...modules.feedforward import SwiGluFeedForward
from ...modules.msa import MsaPairWeightedAveraging, OuterProductMean
from ...modules.normalization import LayerNorm
from ...modules.pair import TriangleMultiplication
from ...modules.transition import Transition
from ..base import Model
from ..tensors import TensorCollection
from .config import BIOEMU2_METHOD_TYPES, BioEmu2Config


class BioEmu2Model(Model):
    r"""
    Generate biomolecular structures and dynamics with BioEmu2.

    ``forward`` accepts [`BioEmu2Input`][] and returns ``BioEmu2TrunkEmbeddings``
    or [`BioEmu2DenoiseOutput`][] when noisy coordinates and noise levels are supplied.
    ``denoise`` evaluates explicitly supplied noisy coordinates at given noise levels.
    ``sample`` returns [`BioEmu2SamplingOutput`][].
    [`BioEmu2Pipeline`][ofoldx.models.bioemu2.BioEmu2Pipeline] prepares inputs and
    decodes sampling tensors into public results.

    Args:
        config: Complete architecture and sampling configuration.

    Notes:
        Inference embeddings are computed once per system and reused across all reverse
        diffusion steps. The sequence trunk and diffusion layers use the configured backend.

    Examples:
        >>> import torch
        >>> from ofoldx.models.bioemu2 import BioEmu2Config, BioEmu2Model
        >>> with torch.device("meta"):
        ...     model = BioEmu2Model(BioEmu2Config())
        >>> model.training
        True
    """

    config_class = BioEmu2Config
    config: BioEmu2Config

    def __init__(self, config: BioEmu2Config | None = None) -> None:
        config = self.config_class() if config is None else config
        config.validate()
        super().__init__(config)
        sequence = config.sequence_embedder
        self.input_embedder = BioEmu2InputEmbeddings(
            atom_size=config.atom_size,
            atom_pair_size=config.atom_pair_size,
            single_size=config.single_size,
            pair_size=config.pair_size,
            num_query_atoms=config.num_query_atoms,
            num_key_atoms=config.num_key_atoms,
            num_atom_encoder_blocks=config.num_atom_encoder_blocks,
            num_atom_encoder_attention_heads=config.num_atom_encoder_attention_heads,
            num_pocket_classes=config.num_pocket_classes,
            backend="auto",
        )
        self.sequence_embedder = BioEmu2SequenceTrunk(
            single_size=sequence.single_size,
            pair_size=sequence.pair_size,
            input_size=config.input_size,
            msa_size=sequence.msa_size,
            num_msa_blocks=sequence.num_msa_blocks,
            msa_dropout=sequence.msa_dropout,
            z_dropout=sequence.z_dropout,
            num_blocks=sequence.num_blocks,
            dropout=sequence.dropout,
            use_contact_conditioning=sequence.use_contact_conditioning,
            use_method_conditioning=sequence.use_method_conditioning,
            embed_method_into_pairs=sequence.embed_method_into_pairs,
            use_paired_feature=sequence.use_paired_feature,
            use_unconditional_branch=sequence.use_unconditional_branch,
            max_relative_residue=config.max_relative_residue,
            max_relative_chain=config.max_relative_chain,
            backend="auto",
        )
        self.rel_pos = RelativePositionEmbedder(config.relative_position_size, config.pair_size)
        self.token_bonds = nn.Linear(1, config.pair_size, bias=False)
        self.distogram_module = BioEmu2DistogramHead(config.pair_size, config.num_distogram_bins)
        self.structure_module = BioEmu2CoordinateDenoiser(
            single_size=config.single_size,
            pair_size=config.pair_size,
            atom_size=config.atom_size,
            atom_pair_size=config.atom_pair_size,
            input_size=config.input_size,
            feature_size=config.token_feature_size,
            diffusion_single_size=config.diffusion_single_size,
            diffusion_pair_size=config.diffusion_pair_size,
            num_blocks=config.num_diffusion_blocks,
            num_query_atoms=config.num_query_atoms,
            num_key_atoms=config.num_key_atoms,
            sigma_data=config.edm_schedule.sigma_data,
            fourier_embedding_size=config.fourier_embedding_size,
            num_atom_attention_heads=config.num_atom_attention_heads,
            num_token_attention_heads=config.num_token_attention_heads,
            num_conditioning_transitions=config.num_conditioning_transitions,
            use_lns=config.use_lns,
            use_dynamics_conditioning=config.use_dynamics_conditioning,
            downscale_condition_contrib=config.downscale_condition_contrib,
            num_dt_timescales=config.num_dt_timescales,
            max_relative_residue=config.max_relative_residue,
            max_relative_chain=config.max_relative_chain,
            backend="auto",
        )
        self.edm_schedule = EdmPreconditioner(sigma_data=config.edm_schedule.sigma_data)
        self.post_init()

    def initialize_parameters(self) -> None:
        r"""Zero-initialize configured output projections after all child modules are built."""
        if any(parameter.is_meta for parameter in self.parameters()):
            return
        with torch.no_grad():
            for module in self.modules():
                if isinstance(module, BioEmu2AttentionPairBias) and module.zero_init_output:
                    nn.init.zeros_(module.projection.output_projection.weight)

    def forward(
        self,
        input: BioEmu2Input,
        *,
        coords: Tensor | None = None,
        sigmas: Tensor | None = None,
        target: BioEmu2StructureTarget | None = None,
        num_recycles: int | None = None,
        num_samples: int = 1,
        coordinate_augmentation: bool = True,
        noise_log_mean: float = -1.2,
        noise_log_std: float = 1.5,
        generator: torch.Generator | None = None,
    ) -> BioEmu2TrunkEmbeddings | BioEmu2DenoiseOutput | BioEmu2Output:
        r"""
        Compute trunk embeddings, optionally followed by EDM denoising or training corruption.

        When ``target`` is supplied, runs the sequence trunk, optionally applies random rigid
        augmentation to clean target coordinates, samples log-normal EDM noise levels, and
        returns a [`BioEmu2Output`][] containing denoised predictions, augmented targets,
        noise levels, and distogram logits. When ``target`` is omitted, existing inference
        behavior (trunk embeddings, or direct denoising when ``coords`` and ``sigmas`` are
        supplied) is preserved.

        Args:
            input: Prepared canonical model features (dense or collated ``NestedTensor``).
            coords: Optional noisy atom coordinates in angstroms.
            sigmas: Optional noise levels matching ``coords``.
            target: Optional aligned structure target for differentiable EDM training.
            num_recycles: Optional recycling-pass count overriding the configuration.
            num_samples: Number ``S`` of independently corrupted copies per system when
                ``target`` is supplied.
            coordinate_augmentation: Whether to apply random rigid augmentation to each
                training sample.
            noise_log_mean: Mean of the log-normal EDM noise distribution.
            noise_log_std: Standard deviation of the log-normal EDM noise distribution.
            generator: Optional PyTorch generator for rigid augmentation and noise draws.

        Returns:
            Trunk embeddings, direct denoising outputs, or [`BioEmu2Output`][] when ``target``
            is supplied.
        """
        if target is not None:
            if coords is not None or sigmas is not None:
                fail(
                    "value_invalid",
                    RequestRef("target", "supplied with coords/sigmas"),
                    invariant="target_mutually_exclusive_with_coords_sigmas",
                )
            num_samples = operator.index(num_samples)
            if num_samples < 1:
                fail("value_invalid", RequestRef("num_samples", str(num_samples)), expected=">= 1")
        elif (coords is None) != (sigmas is None):
            fail(
                "value_invalid",
                RequestRef("coords" if coords is None else "sigmas", "missing"),
                invariant="coords_and_sigmas_together",
            )
        trunk = self.embed(input, num_recycles=num_recycles)
        if target is not None:
            context = self.compute_static_context(input, trunk)
            batch_size = input.atom_mask.shape[0]
            device = input.reference_positions.device
            dtype = trunk.single.dtype
            resolved = input.atom_mask.bool() & target.coordinate_mask.bool()
            clean_raw = target.coordinates.to(device=device, dtype=dtype)
            clean = torch.where(
                resolved.unsqueeze(-1),
                clean_raw,
                torch.zeros_like(clean_raw),
            )
            expanded_clean = insert_sample_axis(clean, num_samples, dim=-3)
            expanded_mask = insert_sample_axis(resolved, num_samples, dim=-2)
            if coordinate_augmentation:
                rotations, translations = _random_augmentation(
                    (batch_size, num_samples),
                    device=device,
                    dtype=dtype,
                    generator=generator,
                )
                augmented = _augment_coordinates(
                    expanded_clean,
                    rotations,
                    translations,
                    expanded_mask,
                )
            else:
                center = weighted_mean(
                    expanded_clean.transpose(-1, -2),
                    expanded_mask.unsqueeze(-2),
                ).unsqueeze(-2)
                has_atoms = expanded_mask.any(dim=-1, keepdim=True).unsqueeze(-1)
                center = torch.where(has_atoms, center, torch.zeros_like(center))
                augmented = (expanded_clean - center).masked_fill(~expanded_mask.unsqueeze(-1), 0.0)
            normal = draw_normal_like(
                torch.zeros((batch_size, num_samples), device=device, dtype=dtype),
                generator,
            )
            sampled_sigmas = self.config.edm_schedule.sigma_data * (noise_log_mean + noise_log_std * normal).exp()
            coord_noise = draw_normal_like(augmented, generator)
            noisy = augmented + sampled_sigmas[..., None, None] * coord_noise
            noisy = torch.where(expanded_mask.unsqueeze(-1), noisy, torch.zeros_like(noisy))
            denoised = self.denoise(
                context,
                trunk,
                noisy,
                sampled_sigmas,
            ).denoised_coords
            return BioEmu2Output(
                coordinates=denoised,
                augmented_target_coordinates=augmented,
                noise_level=sampled_sigmas,
                distogram_logits=trunk.distogram,
                batch_size=[batch_size],
            )
        if coords is None or sigmas is None:
            return trunk
        context = self.compute_static_context(input, trunk)
        return self.denoise(context, trunk, coords, sigmas)

    def denoise(
        self,
        context: BioEmu2StaticContext,
        trunk_embeddings: BioEmu2TrunkEmbeddings,
        coords: Tensor,
        sigmas: Tensor,
    ) -> BioEmu2DenoiseOutput:
        r"""
        Predict the EDM coordinate update and denoised coordinates.

        Args:
            context: Static context returned by :meth:`compute_static_context`.
            trunk_embeddings: Sequence-trunk outputs returned by :meth:`embed`.
            coords: Noisy atom coordinates in angstroms with shape ``(B, S, N_atom, 3)``
                or flattened ``(B * M, N_atom, 3)``.
            sigmas: Noise levels with shape ``(B, S)`` or flattened ``(B * M,)``.

        Returns:
            Unitless score-model output and EDM-denoised coordinates in angstroms,
            matching the rank of ``coords``.
        """
        batch_size = context.token_pad_mask.shape[0]
        if coords.ndim == 3:
            if coords.shape[0] % batch_size:
                fail(
                    "value_invalid",
                    RequestRef("coords", str(tuple(coords.shape))),
                    invariant="divisible_multiple_of_batch",
                )
            if sigmas.ndim != 1 or sigmas.shape[0] != coords.shape[0]:
                fail(
                    "value_invalid",
                    RequestRef("sigmas", str(tuple(sigmas.shape))),
                    expected=(coords.shape[0],),
                )
            multiplicity = coords.shape[0] // batch_size
            if isinstance(coords, NestedTensor):
                if multiplicity != 1:
                    fail(
                        "value_invalid",
                        RequestRef("coords", str(tuple(coords.shape))),
                        invariant="nested_multi_sample_requires_4d",
                    )
                out_4d = self.denoise(context, trunk_embeddings, coords.unsqueeze(1), sigmas.unsqueeze(1))
                return BioEmu2DenoiseOutput(
                    score=out_4d.score.squeeze(1),
                    denoised_coords=out_4d.denoised_coords.squeeze(1),
                )
            out_4d = self.denoise(
                context,
                trunk_embeddings,
                coords.unflatten(0, (batch_size, multiplicity)),
                sigmas.unflatten(0, (batch_size, multiplicity)),
            )
            return BioEmu2DenoiseOutput(
                score=out_4d.score.flatten(0, 1),
                denoised_coords=out_4d.denoised_coords.flatten(0, 1),
            )
        if coords.ndim != 4 or coords.shape[0] != batch_size:
            fail(
                "value_invalid",
                RequestRef("coords", str(tuple(coords.shape))),
                expected=(batch_size, "S", "N_atom", 3),
            )
        num_samples = coords.shape[1]
        if sigmas.ndim != 2 or sigmas.shape != (batch_size, num_samples):
            fail(
                "value_invalid",
                RequestRef("sigmas", str(tuple(sigmas.shape))),
                expected=(batch_size, num_samples),
            )
        preconditioned = self.edm_schedule.scale_noisy_coordinates(coords, sigmas)
        times = self.edm_schedule.c_noise(sigmas)
        with torch.autocast(device_type=coords.device.type, enabled=False):
            score = self.structure_module.denoise(
                context=context,
                single_inputs=trunk_embeddings.s_inputs,
                single_trunk=trunk_embeddings.single,
                noisy_coordinates=preconditioned,
                times=times,
            )["r_update"]
        if not isinstance(coords, NestedTensor) and score.shape[2] != coords.shape[2]:
            score = score[:, :, : coords.shape[2]]
        denoised = self.edm_schedule.combine_update(coords, sigmas, score)
        return BioEmu2DenoiseOutput(score=score, denoised_coords=denoised)

    def sample(
        self,
        input: BioEmu2Input,
        *,
        num_samples: int = 1,
        num_sampling_steps: int | None = None,
        step_scale: float | None = None,
        noise_scale: float | None = None,
        rho: float | None = None,
        mode: str | None = None,
        sample_chunk_size: int | None = None,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> BioEmu2SamplingOutput:
        r"""
        Sample biomolecular structures by EDM reverse diffusion.

        Args:
            input: Prepared canonical model features with batch size one.
            num_samples: Number of independent structures to sample.
            num_sampling_steps: Optional number of reverse-diffusion steps.
            step_scale: Optional step-size multiplier. ``None`` selects the configured
                equilibrium or structure-prediction value for ``mode``.
            noise_scale: Optional scale of the stochastic churn noise.
            rho: Optional EDM schedule exponent.
            mode: Optional sampling mode used to select the default ``step_scale``:
                ``"equilibrium"`` or ``"structure"``. ``None`` selects the equilibrium value.
            sample_chunk_size: Maximum number of samples denoised together. ``None``
                denoises all requested samples in one call.
            seed: Optional base seed, mutually exclusive with ``generator``.
            generator: Optional PyTorch generator, mutually exclusive with ``seed``.

        Returns:
            Sampled coordinates in angstroms on the padded atom axis together with the
            reusable trunk outputs and sampling metadata.

        Raises:
            InvalidRequestError: ``model_capacity`` when input batch size is not one, or
                ``value_invalid`` for malformed sampling arguments.
        """
        num_samples = operator.index(num_samples)
        if num_samples < 1:
            fail("value_invalid", RequestRef("num_samples", str(num_samples)))
        if input.token_mask.shape[0] != 1:
            fail(
                "model_capacity",
                RequestRef("input", str(input.token_mask.shape[0])),
                invariant="single_system_sampling",
            )
        if seed is not None and generator is not None:
            fail(
                "value_invalid",
                RequestRef("seed", str(seed)),
                invariant="seed_and_generator_mutually_exclusive",
            )
        resolved_mode = self.config.sampling.mode if mode is None else mode.lower()
        if resolved_mode not in {"equilibrium", "structure"}:
            fail("value_invalid", RequestRef("mode", str(mode)))
        sampler = self.config.sampler
        steps = sampler.num_sampling_steps if num_sampling_steps is None else operator.index(num_sampling_steps)
        if steps < 2:
            fail("value_invalid", RequestRef("num_sampling_steps", str(steps)), minimum=2)
        if step_scale is None:
            step_scale = (
                sampler.step_scale_structure if resolved_mode == "structure" else sampler.step_scale_equilibrium
            )
        if not math.isfinite(step_scale) or step_scale <= 0:
            fail("value_invalid", RequestRef("step_scale", str(step_scale)))
        effective_noise = sampler.noise_scale if noise_scale is None else noise_scale
        if not math.isfinite(effective_noise) or effective_noise < 0:
            fail("value_invalid", RequestRef("noise_scale", str(effective_noise)))
        effective_rho = sampler.rho if rho is None else rho
        chunk = num_samples if sample_chunk_size is None else operator.index(sample_chunk_size)
        if chunk < 1:
            fail("value_invalid", RequestRef("sample_chunk_size", str(chunk)))
        device = input.reference_positions.device
        if generator is None and seed is not None:
            generator = torch.Generator(device=device).manual_seed(int(seed))
        dtype = input.reference_positions.dtype
        with torch.no_grad():
            trunk = self.embed(input)
            context = self.compute_static_context(input, trunk)
            sigmas = _edm_sample_schedule(
                steps,
                sigma_min=self.config.edm_schedule.sigma_min,
                sigma_max=self.config.edm_schedule.sigma_max,
                sigma_data=self.config.edm_schedule.sigma_data,
                rho=effective_rho,
                device=device,
                dtype=dtype,
            )
            gammas = torch.where(
                sigmas > sampler.gamma_min,
                torch.full_like(sigmas, sampler.gamma_0),
                torch.zeros_like(sigmas),
            )
            transitions = [
                (float(sigmas[index]), float(sigmas[index + 1]), float(gammas[index + 1])) for index in range(steps)
            ]
            coordinate_chunks: list[Tensor] = []
            for start in range(0, num_samples, chunk):
                multiplicity = min(chunk, num_samples - start)
                coordinate_chunks.append(
                    self._sample_chunk(
                        input=input,
                        trunk=trunk,
                        context=context,
                        multiplicity=multiplicity,
                        noise_schedule=sigmas,
                        transitions=transitions,
                        step_scale=step_scale,
                        noise_scale=effective_noise,
                        align_reverse_diffusion=sampler.align_reverse_diffusion,
                        dtype=dtype,
                        device=device,
                        generator=generator,
                    )
                )
            coordinates = torch.cat(coordinate_chunks, dim=0).unsqueeze(0)
        metadata: dict[str, Any] = {
            "mode": resolved_mode,
            "num_sampling_steps": steps,
            "step_scale": float(step_scale),
            "noise_scale": float(effective_noise),
            "rho": float(effective_rho),
            "num_samples": num_samples,
            "sample_chunk_size": chunk,
            "seed": seed,
            "dynamics_conditioned": bool(
                self.config.use_dynamics_conditioning
                and input.is_dynamics_conditioned is not None
                and bool(input.is_dynamics_conditioned.any())
            ),
        }
        return BioEmu2SamplingOutput(
            coordinates=coordinates,
            single=trunk.single,
            pair=trunk.pair,
            s_inputs=trunk.s_inputs,
            relative_position_encoding=trunk.relative_position_encoding,
            distogram_logits=trunk.distogram,
            metadata=metadata,
        )

    def embed(
        self,
        input: BioEmu2Input,
        *,
        num_recycles: int | None = None,
    ) -> BioEmu2TrunkEmbeddings:
        r"""
        Compute the sequence-trunk embeddings reused by every denoising step.

        Args:
            input: Prepared canonical model features.
            num_recycles: Optional recycling-pass count overriding the configuration.

        Returns:
            Trunk single and pair representations, relative-position encoding, distogram logits,
            and the input embedder output.
        """
        steps = self.config.num_recycles if num_recycles is None else operator.index(num_recycles)
        if steps < 0:
            fail("value_invalid", RequestRef("num_recycles", str(steps)))
        pocket_feature = input.pocket_feature
        if pocket_feature is None:
            pocket_feature = torch.zeros_like(input.token_class)
        single_inputs = self.input_embedder(
            residue_type_features=input.residue_type_features,
            profile=input.msa_profile,
            deletion_mean=input.deletion_mean,
            pocket_feature=pocket_feature,
            ref_pos=input.reference_positions,
            ref_charge=input.reference_charges,
            ref_element=input.atomic_number,
            ref_atom_name_chars=input.atom_name_chars,
            ref_space_uid=input.reference_space_id,
            atom_pad_mask=input.atom_pad_mask,
            atom_to_token_ids=input.atom_to_token,
            token_pad_mask=input.token_mask,
        )
        single, pair = self.sequence_embedder(single_inputs, input, num_recycles=steps)
        buckets = _relative_position_buckets(
            input,
            max_relative_residue=self.config.max_relative_residue,
            max_relative_chain=self.config.max_relative_chain,
            dtype=pair.dtype,
        )
        relative_position_encoding = self.rel_pos(buckets)
        distogram = self.distogram_module(pair)
        return BioEmu2TrunkEmbeddings(
            s_inputs=single_inputs,
            single=single,
            pair=pair,
            relative_position_encoding=relative_position_encoding,
            distogram=distogram,
        )

    def compute_static_context(
        self,
        input: BioEmu2Input,
        trunk_embeddings: BioEmu2TrunkEmbeddings,
    ) -> BioEmu2StaticContext:
        r"""
        Compute the coordinate-independent diffusion context for one prepared system.

        Args:
            input: Prepared canonical model features.
            trunk_embeddings: Sequence-trunk outputs returned by :meth:`embed`.

        Returns:
            The pair conditioning and atom-encoder static context consumed by :meth:`denoise`.
        """
        with torch.autocast(device_type=input.reference_positions.device.type, enabled=False):
            return self.structure_module.compute_static_context(
                single_trunk=trunk_embeddings.single,
                pair_trunk=trunk_embeddings.pair,
                relative_position_encoding=trunk_embeddings.relative_position_encoding,
                input=input,
            )

    def propagate(
        self,
        input: BioEmu2Input,
        starting_coords: Tensor,
        lag_time_ns: float,
        *,
        num_samples: int = 1,
        num_sampling_steps: int | None = None,
        step_scale: float | None = None,
        noise_scale: float | None = None,
        rho: float | None = None,
        sample_chunk_size: int | None = None,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> BioEmu2SamplingOutput:
        r"""
        Sample time-lagged endpoints conditioned on a starting conformation.

        Args:
            input: Prepared canonical model features with batch size one.
            starting_coords: Starting atom coordinates in angstroms with shape ``(A, 3)`` or
                ``(1, A, 3)``.
            lag_time_ns: Positive time lag in nanoseconds; converted to picoseconds for the
                model's ``dt`` conditioning feature.
            num_samples: Number of endpoints to sample from the starting conformation.
            num_sampling_steps: Optional number of reverse-diffusion steps.
            step_scale: Optional step-size multiplier.
            noise_scale: Optional scale of the stochastic churn noise.
            rho: Optional EDM schedule exponent.
            sample_chunk_size: Maximum number of samples denoised together.
            seed: Optional base seed, mutually exclusive with ``generator``.
            generator: Optional PyTorch generator, mutually exclusive with ``seed``.

        Returns:
            Sampled endpoints aligned onto the starting conformation, together with trunk outputs.

        Raises:
            InvalidRequestError: ``model_capacity`` when the loaded model lacks dynamics
                conditioning, or ``value_invalid`` for malformed coordinates or lag.
        """
        if not self.config.use_dynamics_conditioning:
            fail(
                "model_capacity",
                RequestRef("config.use_dynamics_conditioning", "false"),
                invariant="dynamics_conditioning_required",
            )
        if not math.isfinite(lag_time_ns) or lag_time_ns <= 0:
            fail("value_invalid", RequestRef("lag_time_ns", str(lag_time_ns)))
        device = input.reference_positions.device
        coords = starting_coords.to(device=device)
        if coords.ndim == 2:
            coords = coords.unsqueeze(0)
        if coords.ndim != 3 or coords.shape[0] != 1:
            fail(
                "value_invalid",
                RequestRef("starting_coords", str(tuple(starting_coords.shape))),
                expected=("(A, 3)", "(1, A, 3)"),
            )
        atom_count = input.atom_pad_mask.shape[1]
        if coords.shape[1] != atom_count:
            fail(
                "value_invalid",
                RequestRef("starting_coords", str(tuple(coords.shape))),
                expected=(1, atom_count, 3),
            )
        if not bool(torch.isfinite(coords).all()):
            fail("value_invalid", RequestRef("starting_coords", "non-finite"))
        mask = input.atom_mask.bool()
        weight = mask.to(coords.dtype).unsqueeze(-1)
        count = weight.sum(dim=-2, keepdim=True).clamp_min(1.0)
        centered = coords - (coords * weight).sum(dim=-2, keepdim=True) / count
        centered = centered.masked_fill(~mask.unsqueeze(-1), 0.0)
        lag_ps = float(lag_time_ns) * 1000.0
        conditioned = replace(
            input,
            coords_cond=centered,
            is_dynamics_conditioned=torch.ones((1, 1), device=device).bool(),
            dt=centered.new_full((1, 1), lag_ps),
        )
        output = self.sample(
            conditioned,
            num_samples=num_samples,
            num_sampling_steps=num_sampling_steps,
            step_scale=step_scale,
            noise_scale=noise_scale,
            rho=rho,
            mode="equilibrium",
            sample_chunk_size=sample_chunk_size,
            seed=seed,
            generator=generator,
        )
        starting_target = coords.to(output.coordinates)
        mask_flat = mask[0].to(output.coordinates)
        aligned = []
        for endpoint in output.coordinates[0]:
            aligned.append(
                _rigidly_align_coordinates(
                    source=endpoint.unsqueeze(0),
                    target=starting_target,
                    weight=mask_flat.unsqueeze(0),
                    backend=self.backend,
                )[0]
            )
        output.coordinates = torch.stack(aligned, dim=0).unsqueeze(0)
        output.metadata = {
            **output.metadata,
            "lag_time_ns": float(lag_time_ns),
            "lag_time_ps": lag_ps,
            "propagation": True,
        }
        return output

    def _sample_chunk(
        self,
        *,
        input: BioEmu2Input,
        trunk: BioEmu2TrunkEmbeddings,
        context: BioEmu2StaticContext,
        multiplicity: int,
        noise_schedule: Tensor,
        transitions: list[tuple[float, float, float]],
        step_scale: float,
        noise_scale: float,
        align_reverse_diffusion: bool,
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> Tensor:
        r"""Run EDM reverse diffusion for one chunk of ``multiplicity`` samples."""
        atom_count = input.atom_pad_mask.shape[1]
        atom_mask = insert_sample_axis(input.atom_mask.bool(), multiplicity, dim=-2)
        coordinates = noise_schedule[0] * draw_normal(
            (1, multiplicity, atom_count, 3),
            device=device,
            dtype=dtype,
            generator=generator,
        )
        conditioned = (
            self.config.use_dynamics_conditioning
            and input.coords_cond is not None
            and (input.is_dynamics_conditioned is not None and bool(input.is_dynamics_conditioned.any()))
        )
        if conditioned:
            assert input.coords_cond is not None
            assert input.is_dynamics_conditioned is not None
            assert input.dt is not None
            context = replace(
                context,
                coords_cond=_expand_conditioning(
                    input.coords_cond,
                    multiplicity,
                    input.atom_pad_mask.shape[0],
                    name="coords_cond",
                ),
                is_dynamics_conditioned=_expand_flag_conditioning(
                    input.is_dynamics_conditioned,
                    multiplicity,
                    input.atom_pad_mask.shape[0],
                    name="is_dynamics_conditioned",
                ),
                dt=_expand_flag_conditioning(input.dt, multiplicity, input.atom_pad_mask.shape[0], name="dt"),
            )
        else:
            context = replace(context, coords_cond=None, is_dynamics_conditioned=None, dt=None)
        for sigma_current, sigma_next, gamma in transitions:
            rotation, translation = _random_augmentation(
                (1, multiplicity),
                device=device,
                dtype=dtype,
                generator=generator,
            )
            coordinates = _augment_coordinates(coordinates, rotation, translation, atom_mask)
            if conditioned:
                assert context.coords_cond is not None
                context = replace(
                    context,
                    coords_cond=_augment_coordinates(context.coords_cond, rotation, translation, atom_mask),
                )
            t_hat = sigma_current * (1.0 + gamma)
            noise_std = noise_scale * math.sqrt(max(t_hat * t_hat - sigma_current * sigma_current, 0.0))
            noise = noise_std * draw_normal(
                coordinates.shape,
                device=device,
                dtype=dtype,
                generator=generator,
            )
            noisy_coordinates = coordinates + noise
            noise_level = coordinates.new_full((1, multiplicity), t_hat)
            denoised = self.denoise(context, trunk, noisy_coordinates, noise_level).denoised_coords
            if align_reverse_diffusion:
                noisy_coordinates = _rigidly_align_coordinates(
                    source=noisy_coordinates,
                    target=denoised,
                    weight=atom_mask.to(noisy_coordinates),
                    backend=self.backend,
                )
            derivative = (noisy_coordinates - denoised) / t_hat
            coordinates = noisy_coordinates + step_scale * (sigma_next - t_hat) * derivative
        return coordinates[0]


class BioEmu2CoordinateDenoiser(nn.Module):
    r"""Predict coordinate updates with coupled atom and token diffusion streams."""

    _gradient_checkpointing_func: Callable[..., object]

    def __init__(
        self,
        single_size: int,
        pair_size: int,
        atom_size: int,
        atom_pair_size: int,
        input_size: int,
        feature_size: int,
        diffusion_single_size: int | None = None,
        diffusion_pair_size: int | None = None,
        num_blocks: int = 16,
        num_query_atoms: int = 32,
        num_key_atoms: int = 128,
        sigma_data: float = 16.0,
        fourier_embedding_size: int = 256,
        num_atom_attention_heads: int = 4,
        num_token_attention_heads: int = 16,
        num_conditioning_transitions: int = 2,
        use_lns: bool = True,
        use_dynamics_conditioning: bool = False,
        downscale_condition_contrib: bool = False,
        num_dt_timescales: int = 32,
        max_relative_residue: int = 32,
        max_relative_chain: int = 2,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.gradient_checkpointing = False
        diffusion_single_size = single_size if diffusion_single_size is None else diffusion_single_size
        diffusion_pair_size = pair_size if diffusion_pair_size is None else diffusion_pair_size
        self.diffusion_single_size = diffusion_single_size
        self.diffusion_pair_size = diffusion_pair_size
        self.num_query_atoms = num_query_atoms
        self.num_key_atoms = num_key_atoms
        self.sigma_data = sigma_data
        self.use_dynamics_conditioning = use_dynamics_conditioning
        self.s_trunk_to_a = nn.Sequential(
            LayerNorm(single_size, backend=backend),
            nn.Linear(single_size, diffusion_single_size, bias=False),
        )
        self.single_conditioner = BioEmu2SingleConditioning(
            sigma_data=sigma_data,
            single_size=single_size,
            input_size=input_size,
            diffusion_single_size=diffusion_single_size,
            fourier_embedding_size=fourier_embedding_size,
            num_transitions=num_conditioning_transitions,
            feature_size=feature_size,
            use_dt_conditioning=use_dynamics_conditioning,
            num_dt_timescales=num_dt_timescales,
            backend=backend,
        )
        self.pairwise_conditioner = BioEmu2PairwiseConditioning(
            pair_size=pair_size,
            diffusion_pair_size=diffusion_pair_size,
            token_relative_position_size=pair_size,
            num_transitions=num_conditioning_transitions,
            backend=backend,
        )
        self.atom_feature_embedder = BioEmu2AtomAttentionEncoder(
            atom_size=atom_size,
            atom_pair_size=atom_pair_size,
            single_size=single_size,
            pair_size=pair_size,
            num_query_atoms=num_query_atoms,
            num_key_atoms=num_key_atoms,
            structure_prediction=True,
            use_atom_encoder=False,
            use_atom_to_token_aggregation=False,
            use_dynamics_conditioning=use_dynamics_conditioning,
            downscale_condition_contrib=downscale_condition_contrib,
            num_dt_timescales=num_dt_timescales,
            backend=backend,
        )
        self.blocks = nn.ModuleList(
            [
                BioEmu2DualStreamDiffusionBlock(
                    diffusion_single_size=diffusion_single_size,
                    diffusion_pair_size=diffusion_pair_size,
                    atom_size=atom_size,
                    atom_pair_size=atom_pair_size,
                    num_query_atoms=num_query_atoms,
                    num_key_atoms=num_key_atoms,
                    num_atom_attention_heads=num_atom_attention_heads,
                    num_token_attention_heads=num_token_attention_heads,
                    layer_index=index,
                    use_lns=use_lns,
                    backend=backend,
                )
                for index in range(num_blocks)
            ]
        )
        self.r_token_to_a = nn.Linear(3, diffusion_single_size, bias=False)
        self.readout = BioEmu2CoordinateUpdateHead(
            atom_size=atom_size, single_size=diffusion_single_size, backend=backend
        )

    def compute_static_context(
        self,
        single_trunk: Tensor,
        pair_trunk: Tensor,
        relative_position_encoding: Tensor,
        input: BioEmu2Input,
    ) -> BioEmu2StaticContext:
        r"""Compute coordinate-independent pair and atom conditioning."""
        pair = self.pairwise_conditioner(
            pair_trunk=pair_trunk,
            relative_position_encoding=relative_position_encoding,
        )
        atom_encoder_context = self.atom_feature_embedder.compute_static_context(
            atom_ref_pos=input.reference_positions,
            ref_charge=input.reference_charges,
            ref_element=input.atomic_number,
            ref_atom_name_chars=input.atom_name_chars,
            atom_ref_space_uid=input.reference_space_id,
            atom_pad_mask=input.atom_pad_mask,
            atom_to_token_ids=input.atom_to_token,
            token_pad_mask=input.token_mask,
            single_trunk=single_trunk,
            pair_trunk=pair_trunk,
        )
        return BioEmu2StaticContext(
            z=pair,
            atom_encoder_context=atom_encoder_context,
            atom_mask=input.atom_mask,
            atom_pad_mask=input.atom_pad_mask,
            token_pad_mask=input.token_mask,
            atom_to_token_ids=input.atom_to_token,
            is_padded_atom=~input.atom_pad_mask,
            token_center_atom_index=input.token_center_atom_index,
            coords_cond=input.coords_cond,
            is_dynamics_conditioned=input.is_dynamics_conditioned,
            dt=input.dt,
        )

    def denoise(
        self,
        context: BioEmu2StaticContext,
        single_inputs: Tensor,
        single_trunk: Tensor,
        noisy_coordinates: Tensor,
        times: Tensor,
        multiplicity: int | None = None,
    ) -> dict[str, Tensor]:
        r"""Run the dynamic atom/token diffusion pass on noisy coordinates."""
        batch = context.atom_pad_mask.shape[0]
        if noisy_coordinates.ndim == 3:
            if noisy_coordinates.shape[0] % batch:
                fail(
                    "value_invalid",
                    RequestRef("noisy_coordinates", str(noisy_coordinates.shape[0])),
                    invariant="divisible_multiple_of_batch",
                )
            mult = noisy_coordinates.shape[0] // batch if multiplicity is None else multiplicity
            if noisy_coordinates.shape[0] != batch * mult:
                fail(
                    "value_invalid",
                    RequestRef("noisy_coordinates", str(noisy_coordinates.shape[0])),
                    expected=batch * mult,
                )
            if times.ndim != 1 or times.shape[0] != noisy_coordinates.shape[0]:
                fail(
                    "value_invalid",
                    RequestRef("times", str(tuple(times.shape))),
                    expected=(noisy_coordinates.shape[0],),
                )
            if isinstance(noisy_coordinates, NestedTensor):
                if mult != 1:
                    fail(
                        "value_invalid",
                        RequestRef("noisy_coordinates", str(tuple(noisy_coordinates.shape))),
                        invariant="nested_multi_sample_requires_4d",
                    )
                out_4d = self.denoise(
                    context=context,
                    single_inputs=single_inputs,
                    single_trunk=single_trunk,
                    noisy_coordinates=noisy_coordinates.unsqueeze(1),
                    times=times.unsqueeze(1),
                )
                return {
                    "r_update": out_4d["r_update"].squeeze(1),
                    "token_a": out_4d["token_a"].squeeze(1),
                }
            out_4d = self.denoise(
                context=context,
                single_inputs=single_inputs,
                single_trunk=single_trunk,
                noisy_coordinates=noisy_coordinates.unflatten(0, (batch, mult)),
                times=times.unflatten(0, (batch, mult)),
            )
            return {
                "r_update": out_4d["r_update"].flatten(0, 1),
                "token_a": out_4d["token_a"].flatten(0, 1),
            }
        if noisy_coordinates.ndim != 4 or noisy_coordinates.shape[0] != batch:
            fail(
                "value_invalid",
                RequestRef("noisy_coordinates", str(tuple(noisy_coordinates.shape))),
                expected=(batch, "S", "A", 3),
            )
        num_samples = noisy_coordinates.shape[1]
        if multiplicity is not None and multiplicity != num_samples:
            fail(
                "value_invalid",
                RequestRef("multiplicity", str(multiplicity)),
                expected=num_samples,
            )
        if times.ndim != 2 or times.shape != (batch, num_samples):
            fail(
                "value_invalid",
                RequestRef("times", str(tuple(times.shape))),
                expected=(batch, num_samples),
            )
        atom_mask = context.atom_mask.bool()
        noisy_coordinates = noisy_coordinates.masked_fill(~atom_mask.unsqueeze(-2).unsqueeze(-1), 0.0)
        coords_cond = None
        is_dynamics_conditioned = None
        dt = None
        if self.use_dynamics_conditioning and context.coords_cond is not None:
            if context.is_dynamics_conditioned is None or context.dt is None:
                fail(
                    "value_invalid",
                    RequestRef("dt", "missing"),
                    invariant="dynamics_conditioning_inputs",
                )
            coords_cond = _expand_conditioning(
                context.coords_cond,
                num_samples,
                batch,
                name="coords_cond",
            )
            is_dynamics_conditioned = _expand_flag_conditioning(
                context.is_dynamics_conditioned,
                num_samples,
                batch,
                name="is_dynamics_conditioned",
            )
            dt = _expand_flag_conditioning(context.dt, num_samples, batch, name="dt")
        single_conditioning, _ = self.single_conditioner(
            times=times,
            single_trunk=single_trunk,
            single_inputs=single_inputs,
            dt=dt,
            is_dynamics_conditioned=is_dynamics_conditioned,
        )
        _, atom, _, atom_pair = self.atom_feature_embedder.apply_dynamic(
            context.atom_encoder_context,
            noisy_coordinates=noisy_coordinates,
            coords_cond=coords_cond,
            is_dynamics_conditioned=is_dynamics_conditioned,
            dt=dt,
        )
        single = self.s_trunk_to_a(single_trunk).unsqueeze(-3)
        noisy_token_coordinates = _gather_center_tokens_from_atomic(
            noisy_coordinates,
            context.token_center_atom_index,
            context.token_pad_mask,
        )
        single = single + self.r_token_to_a(noisy_token_coordinates)
        window_info = context.atom_encoder_context.window_info
        checkpoint = (
            self._gradient_checkpointing_func
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled()
            else None
        )
        for block in self.blocks:
            if checkpoint is not None:
                block_call = partial(block.__call__, window_info=window_info)
                single, atom = cast(
                    tuple[Tensor, Tensor],
                    checkpoint(
                        block_call,
                        single,
                        context.z,
                        atom,
                        atom_pair,
                        single_conditioning,
                        context.atom_mask,
                        context.token_pad_mask,
                        context.atom_to_token_ids,
                        context.is_padded_atom,
                        context.token_center_atom_index,
                    ),
                )
            else:
                single, atom = block(
                    single,
                    context.z,
                    atom,
                    atom_pair,
                    single_conditioning,
                    context.atom_mask,
                    context.token_pad_mask,
                    context.atom_to_token_ids,
                    context.is_padded_atom,
                    context.token_center_atom_index,
                    window_info=window_info,
                )
        coordinate_update = self.readout(
            single=single,
            atom=atom,
            atom_to_token_ids=context.atom_to_token_ids,
            is_padded_atom=context.is_padded_atom,
        )
        return {"r_update": coordinate_update, "token_a": single}

    def forward(
        self,
        single_inputs: Tensor,
        single_trunk: Tensor,
        pair_trunk: Tensor,
        noisy_coordinates: Tensor,
        times: Tensor,
        relative_position_encoding: Tensor,
        input: BioEmu2Input,
        multiplicity: int | None = None,
    ) -> dict[str, Tensor]:
        r"""Compute static conditioning and run one denoising pass."""
        context = self.compute_static_context(
            single_trunk=single_trunk,
            pair_trunk=pair_trunk,
            relative_position_encoding=relative_position_encoding,
            input=input,
        )
        return self.denoise(
            context=context,
            single_inputs=single_inputs,
            single_trunk=single_trunk,
            noisy_coordinates=noisy_coordinates,
            times=times,
            multiplicity=multiplicity,
        )


class BioEmu2InputEmbeddings(nn.Module):
    r"""Build the canonical token input embedding from atom and token features."""

    def __init__(
        self,
        atom_size: int,
        atom_pair_size: int,
        single_size: int,
        pair_size: int,
        num_query_atoms: int,
        num_key_atoms: int,
        num_atom_encoder_blocks: int = 3,
        num_atom_encoder_attention_heads: int = 4,
        no_atom_encoder: bool = False,
        num_pocket_classes: int = 4,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.single_size = single_size
        self.num_pocket_classes = num_pocket_classes
        self.no_atom_encoder = no_atom_encoder
        if not no_atom_encoder:
            self.atom_attention_encoder = BioEmu2AtomAttentionEncoder(
                atom_size=atom_size,
                atom_pair_size=atom_pair_size,
                single_size=single_size,
                pair_size=pair_size,
                num_query_atoms=num_query_atoms,
                num_key_atoms=num_key_atoms,
                num_atom_encoder_blocks=num_atom_encoder_blocks,
                num_atom_encoder_attention_heads=num_atom_encoder_attention_heads,
                structure_prediction=False,
                backend=backend,
            )

    @property
    def output_dim(self) -> int:
        r"""Total width of the concatenated canonical token features."""
        return self.single_size + len(TOKENS) + len(TOKENS) + 1 + self.num_pocket_classes

    def forward(
        self,
        *,
        residue_type_features: Tensor,
        profile: Tensor,
        deletion_mean: Tensor,
        pocket_feature: Tensor,
        ref_pos: Tensor,
        ref_charge: Tensor,
        ref_element: Tensor,
        ref_atom_name_chars: Tensor,
        ref_space_uid: Tensor,
        atom_pad_mask: Tensor,
        atom_to_token_ids: Tensor,
        token_pad_mask: Tensor,
    ) -> Tensor:
        r"""Embed atom and token input features into one concatenated representation."""
        if self.no_atom_encoder:
            if isinstance(residue_type_features, NestedTensor):
                single = residue_type_features.packed_with_static_tail(
                    residue_type_features.values().new_zeros(
                        (*residue_type_features.values().shape[:-1], self.single_size)
                    )
                )
            else:
                single = torch.zeros_like(residue_type_features[..., :1]).expand(
                    *((-1,) * (residue_type_features.dim() - 1)), self.single_size
                )
        else:
            single, _, _, _ = self.atom_attention_encoder(
                atom_ref_pos=ref_pos,
                ref_charge=ref_charge,
                ref_element=ref_element,
                ref_atom_name_chars=ref_atom_name_chars,
                atom_ref_space_uid=ref_space_uid,
                atom_pad_mask=atom_pad_mask,
                atom_to_token_ids=atom_to_token_ids,
                token_pad_mask=token_pad_mask,
            )
        dtype = single.dtype
        pocket_one_hot = F.one_hot(pocket_feature, num_classes=self.num_pocket_classes).to(dtype=dtype)
        return torch.cat(
            (
                single,
                residue_type_features.to(dtype=dtype),
                profile.to(dtype=dtype),
                deletion_mean.to(dtype=dtype).unsqueeze(-1),
                pocket_one_hot,
            ),
            dim=-1,
        )


class BioEmu2SequenceTrunk(nn.Module):
    r"""Refine trunk representations with the PairMixer MSA and pair stacks."""

    def __init__(
        self,
        single_size: int,
        pair_size: int,
        input_size: int,
        msa_size: int = 64,
        num_msa_blocks: int = 4,
        msa_dropout: float = 0.15,
        z_dropout: float = 0.25,
        num_blocks: int = 48,
        dropout: float = 0.0,
        use_contact_conditioning: bool = True,
        use_method_conditioning: bool = True,
        embed_method_into_pairs: bool = False,
        use_paired_feature: bool = True,
        use_unconditional_branch: bool = False,
        max_relative_residue: int = 32,
        max_relative_chain: int = 2,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.use_contact_conditioning = use_contact_conditioning
        self.use_method_conditioning = use_method_conditioning
        self.use_unconditional_branch = use_unconditional_branch
        self.max_relative_residue = max_relative_residue
        self.max_relative_chain = max_relative_chain
        if embed_method_into_pairs and not use_method_conditioning:
            fail(
                "value_invalid",
                RequestRef("embed_method_into_pairs", "true"),
                invariant="method_conditioning_required",
            )
        self.s_init = nn.Linear(input_size, single_size, bias=False)
        self.z_init_1 = nn.Linear(input_size, pair_size, bias=False)
        self.z_init_2 = nn.Linear(input_size, pair_size, bias=False)
        self.token_bonds = nn.Linear(1, pair_size, bias=False)
        residue_size = 2 * (max_relative_residue + 1)
        chain_size = 2 * (max_relative_chain + 1)
        relative_size = 2 * residue_size + 1 + chain_size
        self.rel_pos = RelativePositionEmbedder(relative_size, pair_size)
        if use_contact_conditioning:
            self.contact_conditioning = ContactConditioning(
                pair_size,
                min_cutoff=4.0,
                max_cutoff=20.0,
                num_classes=5,
            )
        if use_method_conditioning:
            self.method_conditioning = BioEmu2MethodConditioning(
                single_size=single_size,
                pair_size=pair_size,
                embed_into_pairs=embed_method_into_pairs,
                backend=backend,
            )
        self.msa_module = BioEmu2PairMixerMsaStack(
            single_size=single_size,
            msa_size=msa_size,
            pair_size=pair_size,
            input_size=input_size,
            num_msa_blocks=num_msa_blocks,
            msa_dropout=msa_dropout,
            z_dropout=z_dropout,
            use_paired_feature=use_paired_feature,
            backend=backend,
        )
        self.pairmixer_module = BioEmu2PairMixerStack(
            single_size=single_size,
            pair_size=pair_size,
            num_blocks=num_blocks,
            dropout=dropout,
            backend=backend,
        )
        self.s_recycle = nn.Linear(single_size, single_size, bias=False)
        self.z_recycle = nn.Linear(pair_size, pair_size, bias=False)
        self.s_norm = LayerNorm(single_size, backend=backend)
        self.z_norm = LayerNorm(pair_size, backend=backend)
        if use_unconditional_branch:
            self.uncond_transition = Transition(pair_size, expansion=4, backend=backend)

    def forward(
        self,
        single_inputs: Tensor,
        input: BioEmu2Input,
        num_recycles: int = 0,
        unconditional: bool = False,
    ) -> tuple[Tensor, Tensor]:
        r"""Compute single and pair representations for the sequence trunk."""
        if not unconditional and num_recycles < 0:
            fail("value_invalid", RequestRef("num_recycles", str(num_recycles)))
        initial_single = self.s_init(single_inputs)
        initial_pair = self.z_init_1(single_inputs).unsqueeze(-2) + self.z_init_2(single_inputs).unsqueeze(-3)
        if self.use_method_conditioning:
            single_method, pair_method = self.method_conditioning(
                method_feature=input.method_feature,
                token_mask=input.token_mask,
            )
            initial_single = initial_single + single_method
            if pair_method is not None:
                initial_pair = initial_pair + pair_method
        initial_pair = initial_pair + self.rel_pos(
            _relative_position_buckets(
                input,
                max_relative_residue=self.max_relative_residue,
                max_relative_chain=self.max_relative_chain,
                dtype=initial_pair.dtype,
            )
        )
        initial_pair = initial_pair + self.token_bonds(input.token_bonds)
        pair_mask = pair_mask_from_token_mask(input.token_mask, backend=self.backend)
        if self.use_contact_conditioning:
            contacts = self.contact_conditioning(
                input.contact_conditioning.to(initial_pair.dtype),
                input.contact_threshold.to(initial_pair.dtype),
            )
            initial_pair = initial_pair + contacts.masked_fill(~pair_mask.unsqueeze(-1), 0.0)
        if unconditional:
            if not self.use_unconditional_branch:
                fail(
                    "model_capacity",
                    RequestRef("unconditional", "true"),
                    invariant="unconditional_branch_unavailable",
                )
            return initial_single, initial_pair + self.uncond_transition(self.z_norm(initial_pair))
        single = torch.zeros_like(initial_single)
        pair = torch.zeros_like(initial_pair)
        for _ in range(num_recycles + 1):
            single = initial_single + self.s_recycle(self.s_norm(single))
            pair = initial_pair + self.z_recycle(self.z_norm(pair))
            _, pair = self.msa_module(
                single=None,
                pair=pair,
                single_inputs=single_inputs,
                msa_tokens=input.msa_tokens,
                msa_mask=input.msa_mask,
                has_deletion=input.has_deletion,
                deletion_value=input.deletion_value,
                msa_paired=input.msa_paired,
                token_pad_mask=input.token_mask,
            )
            single, pair = self.pairmixer_module(single, pair, pair_mask=pair_mask)
        return single, pair


class BioEmu2MultiExponentialTimeEmbedding(nn.Module):
    r"""Multi-exponential decay embedding for lag times."""

    taus: Tensor

    def __init__(self, num_timescales: int, t_min: float = 1.0, t_max: float = 1e9) -> None:
        super().__init__()
        if num_timescales <= 0 or not 0 < t_min < t_max:
            fail("value_invalid", RequestRef("num_timescales", str(num_timescales)))
        taus = torch.logspace(
            start=math.log10(t_min),
            end=math.log10(t_max),
            steps=num_timescales,
        )
        self.register_buffer("taus", taus, persistent=False)

    def forward(self, times: Tensor) -> Tensor:
        r"""Return decay features for lag times with arbitrary leading prefix."""
        if times.ndim < 2 or times.shape[-1] != 1:
            times = times.unsqueeze(-1)
        return torch.exp(-times / self.taus)


class BioEmu2DampedHarmonicTimeEmbedding(nn.Module):
    r"""Embed lag times with exponentially damped harmonic features."""

    QUALITY_FACTORS: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0)

    taus: Tensor
    quality_factors: Tensor

    def __init__(
        self,
        num_timescales: int,
        t_min: float = 1.0,
        t_max: float = 1e9,
        quality_factors: tuple[float, ...] | None = None,
    ) -> None:
        super().__init__()
        if num_timescales <= 0 or not 0 < t_min < t_max:
            fail("value_invalid", RequestRef("num_timescales", str(num_timescales)))
        taus = torch.logspace(
            start=math.log10(t_min),
            end=math.log10(t_max),
            steps=num_timescales,
        )
        factors = self.QUALITY_FACTORS if quality_factors is None else quality_factors
        self.register_buffer("taus", taus, persistent=False)
        self.register_buffer("quality_factors", torch.tensor(factors), persistent=False)

    @property
    def output_dim(self) -> int:
        r"""Number of lag-time embedding features."""
        return int(self.taus.shape[0] * (1 + 2 * self.quality_factors.shape[0]))

    def forward(self, times: Tensor) -> Tensor:
        r"""Embed lag times with shape ``(*prefix, 1)`` or ``(*prefix,)``."""
        if times.ndim < 2 or times.shape[-1] != 1:
            times = times.unsqueeze(-1)
        prefix = times.shape[:-1]
        scaled_time = times / self.taus
        envelope = torch.exp(-scaled_time)
        quality_factors = self.quality_factors.to(dtype=times.dtype)
        phase = 2 * math.pi * quality_factors.unsqueeze(-1) * scaled_time.unsqueeze(-2)
        modulated = envelope.unsqueeze(-2) * torch.stack((torch.sin(phase), torch.cos(phase)), dim=0)
        sin_features = modulated[0].transpose(-1, -2).reshape(*prefix, -1)
        cos_features = modulated[1].transpose(-1, -2).reshape(*prefix, -1)
        return torch.cat((envelope, sin_features, cos_features), dim=-1)


class BioEmu2MethodConditioning(nn.Module):
    r"""Method-dependent additive biases for single and pair representations."""

    def __init__(
        self,
        single_size: int,
        pair_size: int,
        embed_into_pairs: bool = False,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        num_method_types = len(set(BIOEMU2_METHOD_TYPES.values()))
        self.embedding = nn.Embedding(num_method_types, single_size)
        self.embed_into_pairs = embed_into_pairs
        self.pair_embedding: nn.Embedding | None = (
            nn.Embedding(num_method_types, pair_size) if embed_into_pairs else None
        )

    def forward(
        self,
        method_feature: Tensor,
        token_mask: Tensor,
    ) -> tuple[Tensor, Tensor | None]:
        r"""Return single and optional pair method-conditioning biases."""
        single = self.embedding(method_feature).masked_fill(~token_mask.unsqueeze(-1), 0.0)
        if not self.embed_into_pairs:
            return single, None
        assert self.pair_embedding is not None
        per_token = self.pair_embedding(method_feature)
        pair = per_token.unsqueeze(-2) + per_token.unsqueeze(-3)
        pair_mask = pair_mask_from_token_mask(token_mask, backend=self.backend)
        pair = pair.masked_fill(~pair_mask.unsqueeze(-1), 0.0)
        return single, pair


class BioEmu2SingleConditioning(nn.Module):
    r"""Condition token representations on diffusion time, input features, and lag time."""

    def __init__(
        self,
        sigma_data: float,
        single_size: int = 384,
        input_size: int = 533,
        diffusion_single_size: int | None = None,
        fourier_embedding_size: int = 256,
        num_transitions: int = 2,
        expansion: int = 2,
        feature_size: int = 149,
        use_dt_conditioning: bool = False,
        num_dt_timescales: int = 32,
        eps: float = 1e-20,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.eps = eps
        self.sigma_data = sigma_data
        diffusion_single_size = diffusion_single_size if diffusion_single_size is not None else single_size
        projection_input_size = single_size + input_size
        self.single_embed = NormalizedFeatureProjection(
            projection_input_size,
            diffusion_single_size,
            feature_size=feature_size,
            bias=True,
            eps=1e-5,
        )
        self.fourier_embed = FrozenFourierEmbedding(fourier_embedding_size)
        self.fourier_norm = LayerNorm(fourier_embedding_size, backend=backend)
        self.fourier_to_single = nn.Linear(fourier_embedding_size, diffusion_single_size, bias=False)
        self.use_dt_conditioning = use_dt_conditioning
        if self.use_dt_conditioning:
            self.dt_embed = BioEmu2DampedHarmonicTimeEmbedding(num_timescales=num_dt_timescales)
            self.dt_embed_to_single = nn.Linear(self.dt_embed.output_dim, diffusion_single_size, bias=False)
        self.transitions = nn.ModuleList(
            [
                Transition(
                    diffusion_single_size,
                    expansion=expansion,
                    backend=backend,
                )
                for _ in range(num_transitions)
            ]
        )

    def forward(
        self,
        *,
        times: Tensor,
        single_trunk: Tensor,
        single_inputs: Tensor,
        dt: Tensor | None = None,
        is_dynamics_conditioned: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        r"""Condition token single representations on diffusion time and lag time."""
        single = self.single_embed(torch.cat((single_trunk, single_inputs), dim=-1))
        fourier_embed = self.fourier_embed(times)
        normalized_fourier = self.fourier_norm(fourier_embed)
        fourier_to_single = self.fourier_to_single(normalized_fourier)
        if times.ndim == 2 and single.ndim == 3:
            single = fourier_to_single.unsqueeze(-2) + single.unsqueeze(-3)
        else:
            single = fourier_to_single.unsqueeze(-2) + single
        if self.use_dt_conditioning and dt is not None and is_dynamics_conditioned is not None:
            cond_mask = is_dynamics_conditioned.bool()
            if dt.ndim == times.ndim:
                dt = dt.unsqueeze(-1)
            if cond_mask.ndim == times.ndim:
                cond_mask = cond_mask.unsqueeze(-1)
            safe_dt = torch.where(cond_mask, dt, torch.zeros_like(dt))
            lag_time_embedding = self.dt_embed(safe_dt)
            lag_time_conditioning = self.dt_embed_to_single(lag_time_embedding) * cond_mask.to(
                dtype=lag_time_embedding.dtype
            )
            single = lag_time_conditioning.unsqueeze(-2) + single
        for transition in self.transitions:
            single = transition(single) + single
        return single, normalized_fourier


class BioEmu2PairwiseConditioning(nn.Module):
    r"""Condition pair representations on trunk pair and relative-position features."""

    def __init__(
        self,
        pair_size: int,
        token_relative_position_size: int,
        diffusion_pair_size: int | None = None,
        num_transitions: int = 2,
        expansion: int = 2,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        diffusion_pair_size = diffusion_pair_size if diffusion_pair_size is not None else pair_size
        self.pairwise_initial_projection = nn.Sequential(
            LayerNorm(pair_size + token_relative_position_size, backend=backend),
            nn.Linear(pair_size + token_relative_position_size, diffusion_pair_size, bias=False),
        )
        self.transitions = nn.ModuleList(
            [
                Transition(
                    diffusion_pair_size,
                    expansion=expansion,
                    backend=backend,
                )
                for _ in range(num_transitions)
            ]
        )

    def forward(self, pair_trunk: Tensor, relative_position_encoding: Tensor) -> Tensor:
        r"""Condition pair representations from trunk and relative-position features."""
        pair = self.pairwise_initial_projection(torch.cat((pair_trunk, relative_position_encoding), dim=-1))
        for transition in self.transitions:
            pair = transition(pair) + pair
        return pair


class BioEmu2PairMixerMsaStack(nn.Module):
    r"""PairMixer MSA module with pair-weighted averaging and outer-product mean communication."""

    _gradient_checkpointing_func: Callable[..., object]

    def __init__(
        self,
        single_size: int,
        msa_size: int,
        pair_size: int,
        input_size: int,
        num_msa_blocks: int,
        msa_dropout: float,
        z_dropout: float,
        use_paired_feature: bool = False,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.gradient_checkpointing = False
        self.num_msa_blocks = num_msa_blocks
        self.msa_dropout = msa_dropout
        self.z_dropout = z_dropout
        self.use_paired_feature = use_paired_feature
        self.single_projection = nn.Linear(input_size, msa_size, bias=False)
        self.msa_projection = nn.Linear(
            len(TOKENS) + 2 + int(use_paired_feature),
            msa_size,
            bias=False,
        )
        self.blocks = nn.ModuleList(
            [
                BioEmu2PairMixerMsaBlock(
                    single_size,
                    msa_size,
                    pair_size,
                    msa_dropout,
                    z_dropout,
                    backend=backend,
                )
                for _ in range(num_msa_blocks)
            ]
        )

    def forward(
        self,
        single: Tensor | None,
        pair: Tensor,
        single_inputs: Tensor,
        msa_tokens: Tensor,
        msa_mask: Tensor,
        has_deletion: Tensor,
        deletion_value: Tensor,
        msa_paired: Tensor,
        token_pad_mask: Tensor,
    ) -> tuple[Tensor | None, Tensor]:
        r"""Mix MSA, pair, and optionally single representations."""
        dtype = self.msa_projection.weight.dtype
        continuous = torch.stack(
            (has_deletion.to(dtype=dtype), deletion_value.to(dtype=dtype)),
            dim=-1,
        )
        weight = self.msa_projection.weight
        if self.use_paired_feature:
            msa = categorical_msa_projection(
                msa_tokens,
                continuous,
                weight[:, :-1],
                backend=self.backend,
            ) + F.linear(msa_paired.to(dtype=dtype).unsqueeze(-1), weight[:, -1:])
        else:
            msa = categorical_msa_projection(msa_tokens, continuous, weight, backend=self.backend)
        msa = msa + self.single_projection(single_inputs).unsqueeze(-3)
        pair_mask = pair_mask_from_token_mask(token_pad_mask, backend=self.backend)
        checkpoint = (
            self._gradient_checkpointing_func
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled()
            else None
        )
        for block in self.blocks:
            if checkpoint is not None:
                single, pair, msa = cast(
                    tuple[Tensor | None, Tensor, Tensor],
                    checkpoint(block.__call__, single, pair, msa, pair_mask, msa_mask),
                )
            else:
                single, pair, msa = block(single, pair, msa, pair_mask, msa_mask)
        return single, pair


class BioEmu2PairMixerStack(nn.Module):
    r"""Pair-only refinement stack with triangle multiplication and transitions."""

    _gradient_checkpointing_func: Callable[..., object]

    def __init__(
        self,
        single_size: int,
        pair_size: int,
        num_blocks: int,
        dropout: float = 0.0,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.gradient_checkpointing = False
        self.blocks = nn.ModuleList(
            [BioEmu2PairMixerBlock(single_size, pair_size, dropout=dropout, backend=backend) for _ in range(num_blocks)]
        )

    def forward(self, single: Tensor, pair: Tensor, pair_mask: Tensor) -> tuple[Tensor, Tensor]:
        r"""Run every PairMixer layer in sequence."""
        checkpoint = (
            self._gradient_checkpointing_func
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled()
            else None
        )
        for block in self.blocks:
            if checkpoint is not None:
                single, pair = cast(tuple[Tensor, Tensor], checkpoint(block.__call__, single, pair, pair_mask))
            else:
                single, pair = block(single, pair, pair_mask)
        return single, pair


class BioEmu2AtomAttentionEncoder(nn.Module):
    r"""Encode reference atom features and windowed atom-pair geometry."""

    def __init__(
        self,
        atom_size: int,
        atom_pair_size: int,
        single_size: int,
        pair_size: int,
        num_query_atoms: int,
        num_key_atoms: int,
        num_atom_encoder_blocks: int = 3,
        num_atom_encoder_attention_heads: int = 4,
        structure_prediction: bool = True,
        activation_checkpointing: bool = False,
        use_atom_encoder: bool = True,
        use_atom_to_token_aggregation: bool = True,
        use_dynamics_conditioning: bool = False,
        downscale_condition_contrib: bool = False,
        num_dt_timescales: int = 32,
        max_elements: int = 128,
        num_atom_name_classes: int = 64,
        num_atom_name_chars: int = 4,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.num_query_atoms = num_query_atoms
        self.num_key_atoms = num_key_atoms
        self.structure_prediction = structure_prediction
        self.activation_checkpointing = activation_checkpointing
        self.use_atom_encoder = use_atom_encoder
        self.use_atom_to_token_aggregation = use_atom_to_token_aggregation
        self.windowing = LocalAtomWindowing(num_query_atoms, num_key_atoms)
        self.atom_continuous_projection = nn.Linear(4, atom_size, bias=False)
        self.element_embedding = nn.Embedding(max_elements, atom_size)
        self.atom_name_char_embeddings = nn.ModuleList(
            [nn.Embedding(num_atom_name_classes, atom_size) for _ in range(num_atom_name_chars)]
        )
        self.atom_pair_reference_position_embedding = nn.Linear(3, atom_pair_size, bias=False)
        self.atom_pair_reference_distance_embedding = nn.Linear(1, atom_pair_size, bias=False)
        self.atom_pair_mask_embedding = nn.Linear(1, atom_pair_size, bias=False)
        if structure_prediction:
            self.s_to_c_trans = nn.Sequential(
                LayerNorm(single_size, backend=backend),
                nn.Linear(single_size, atom_size, bias=False),
            )
            self.z_to_p_trans = nn.Sequential(
                LayerNorm(pair_size, backend=backend),
                nn.Linear(pair_size, atom_pair_size, bias=False),
            )
            self.r_to_q_trans = nn.Linear(3, atom_size, bias=False)
        self.use_dynamics_conditioning = use_dynamics_conditioning and structure_prediction
        self.downscale_condition_contrib = downscale_condition_contrib and self.use_dynamics_conditioning
        if self.use_dynamics_conditioning:
            self.cond_to_q_trans = nn.Linear(3, atom_size, bias=False)
            if self.downscale_condition_contrib:
                self.time_gate_embedding = BioEmu2MultiExponentialTimeEmbedding(num_timescales=num_dt_timescales)
                n_taus = self.time_gate_embedding.taus.shape[0]
                init_log_w = math.log(math.expm1(1.0 / n_taus))
                self.time_gate_log_weight = nn.Parameter(torch.full((n_taus,), init_log_w))
        self.c_to_p_trans_k = nn.Sequential(
            nn.ReLU(),
            nn.Linear(atom_size, atom_pair_size, bias=False),
        )
        self.c_to_p_trans_q = nn.Sequential(
            nn.ReLU(),
            nn.Linear(atom_size, atom_pair_size, bias=False),
        )
        self.p_mlp = nn.Sequential(
            nn.ReLU(),
            nn.Linear(atom_pair_size, atom_pair_size, bias=False),
            nn.ReLU(),
            nn.Linear(atom_pair_size, atom_pair_size, bias=False),
            nn.ReLU(),
            nn.Linear(atom_pair_size, atom_pair_size, bias=False),
        )
        if use_atom_encoder:
            self.atom_encoder_blocks = nn.ModuleList(
                [
                    BioEmu2ConditionedSlidingWindowTransformerBlock(
                        num_query_atoms=num_query_atoms,
                        num_key_atoms=num_key_atoms,
                        hidden_size=atom_size,
                        pair_size=atom_pair_size,
                        conditioning_size=atom_size,
                        num_attention_heads=num_atom_encoder_attention_heads,
                        intermediate_size=4 * atom_size,
                        backend=backend,
                    )
                    for _ in range(num_atom_encoder_blocks)
                ]
            )
        if use_atom_to_token_aggregation:
            self.atom_to_token_trans = nn.Sequential(
                nn.Linear(atom_size, 2 * single_size if structure_prediction else single_size, bias=False),
                nn.ReLU(),
            )

    def compute_static_context(
        self,
        atom_ref_pos: Tensor,
        ref_charge: Tensor,
        ref_element: Tensor,
        ref_atom_name_chars: Tensor,
        atom_ref_space_uid: Tensor,
        atom_pad_mask: Tensor,
        atom_to_token_ids: Tensor,
        token_pad_mask: Tensor,
        single_trunk: Tensor | None = None,
        pair_trunk: Tensor | None = None,
    ) -> BioEmu2AtomEncoderStaticContext:
        r"""Embed reference atom features and construct windowed atom-pair conditioning."""
        width = self.num_query_atoms
        if not isinstance(atom_ref_pos, NestedTensor) and atom_ref_pos.shape[1] % width:
            fail(
                "value_invalid",
                RequestRef("atom_axis", str(atom_ref_pos.shape[1])),
                invariant="divisible_by_query_window",
                window=width,
            )
        is_padded_atom = ~atom_pad_mask.bool()
        continuous = torch.cat((atom_ref_pos, ref_charge.unsqueeze(-1)), dim=-1)
        atom_conditioning = self.atom_continuous_projection(continuous) + self.element_embedding(ref_element)
        for char_ids, embed in zip(ref_atom_name_chars.unbind(-1), self.atom_name_char_embeddings, strict=True):
            atom_conditioning = atom_conditioning + embed(char_ids)
        atom_conditioning = atom_conditioning.masked_fill(is_padded_atom.unsqueeze(-1), 0.0)
        geometry = self.windowing(atom_ref_pos, atom_ref_space_uid, atom_pad_mask)
        displacement = -geometry.distance_vectors
        inverse_distance = 1.0 / (1.0 + (displacement * displacement).sum(dim=-1, keepdim=True))
        same_space = geometry.distance_mask
        atom_pair = (
            self.atom_pair_reference_position_embedding(displacement)
            + self.atom_pair_reference_distance_embedding(inverse_distance)
            + self.atom_pair_mask_embedding(same_space)
        )
        atom_pair = atom_pair.masked_fill(~same_space.bool(), 0.0)
        atom = atom_conditioning
        if self.structure_prediction:
            assert single_trunk is not None and pair_trunk is not None
            atom_conditioning = atom_conditioning + _broadcast_tokens_to_atoms(
                self.s_to_c_trans(single_trunk),
                atom_to_token_ids=atom_to_token_ids,
                is_padded_atom=is_padded_atom,
                backend=self.backend,
            )
            atom_pair_conditioning = _broadcast_token_pair_to_atom_window(
                self.z_to_p_trans(pair_trunk),
                atom_to_token_ids=atom_to_token_ids,
                window_info=geometry.window_info,
                backend=self.backend,
            )
            atom_pair = atom_pair + atom_pair_conditioning
        cond_q, cond_k = gather_atom_windows(atom_conditioning, geometry.window_info)
        atom_pair = atom_pair + self.c_to_p_trans_q(cond_q.unsqueeze(-2))
        atom_pair = atom_pair + self.c_to_p_trans_k(cond_k.unsqueeze(-3))
        atom_pair = atom_pair + self.p_mlp(atom_pair)
        atom_pair = geometry.window_info.pack_like(atom_ref_pos, atom_pair)
        return BioEmu2AtomEncoderStaticContext(
            q=atom,
            c=atom_conditioning,
            p=atom_pair,
            atom_pad_mask=atom_pad_mask,
            atom_to_token_ids=atom_to_token_ids,
            token_pad_mask=token_pad_mask,
            window_info=geometry.window_info,
        )

    def apply_dynamic(
        self,
        context: BioEmu2AtomEncoderStaticContext,
        noisy_coordinates: Tensor | None,
        coords_cond: Tensor | None = None,
        is_dynamics_conditioned: Tensor | None = None,
        dt: Tensor | None = None,
    ) -> tuple[Tensor | None, Tensor, Tensor, Tensor]:
        r"""Apply dynamic coordinates and optional conditioning to the static atom state."""
        atom = context.q
        atom_conditioning = context.c
        atom_pair = context.p
        if self.structure_prediction:
            if noisy_coordinates is None:
                fail("value_invalid", RequestRef("noisy_coordinates", "missing"), invariant="coordinates_required")
            if noisy_coordinates.ndim != 4:
                fail(
                    "value_invalid",
                    RequestRef("noisy_coordinates", str(tuple(noisy_coordinates.shape))),
                    expected="(B, S, A, 3)",
                )
            num_samples = noisy_coordinates.shape[1]
            atom = atom.unsqueeze(-3) + self.r_to_q_trans(noisy_coordinates)
            if self.use_dynamics_conditioning and coords_cond is not None and is_dynamics_conditioned is not None:
                conditioned_atom_update = self.cond_to_q_trans(coords_cond)
                cond_mask = is_dynamics_conditioned.bool()
                if cond_mask.ndim == 2:
                    cond_mask = cond_mask.unsqueeze(-1)
                if self.downscale_condition_contrib:
                    if dt is None:
                        fail(
                            "value_invalid",
                            RequestRef("dt", "missing"),
                            invariant="dynamics_lag_required",
                        )
                    dt_3d = dt.unsqueeze(-1) if dt.ndim == 2 else dt
                    safe_dt = torch.where(cond_mask, dt_3d, torch.zeros_like(dt_3d))
                    decay = self.time_gate_embedding(safe_dt)
                    gate = (decay * F.softplus(self.time_gate_log_weight)).sum(dim=-1, keepdim=True)
                    conditioned_atom_update = conditioned_atom_update * gate.unsqueeze(-1)
                atom = atom + conditioned_atom_update.masked_fill(~cond_mask.unsqueeze(-1), 0.0)
            atom_conditioning = insert_sample_axis(atom_conditioning, num_samples, dim=-3)
        if self.use_atom_encoder:
            for block in self.atom_encoder_blocks:
                atom = block(
                    atom,
                    atom_pair,
                    atom_conditioning,
                    mask=context.atom_pad_mask,
                    window_info=context.window_info,
                )
        if self.use_atom_to_token_aggregation:
            single = _scatter_mean_atoms_to_tokens(
                self.atom_to_token_trans(atom),
                atom_to_token_ids=context.atom_to_token_ids,
                atom_pad_mask=context.atom_pad_mask,
                token_pad_mask=context.token_pad_mask,
                backend=self.backend,
            )
        else:
            single = None
        return single, atom, atom_conditioning, atom_pair

    def forward(
        self,
        atom_ref_pos: Tensor,
        ref_charge: Tensor,
        ref_element: Tensor,
        ref_atom_name_chars: Tensor,
        atom_ref_space_uid: Tensor,
        atom_pad_mask: Tensor,
        atom_to_token_ids: Tensor,
        token_pad_mask: Tensor,
        single_trunk: Tensor | None = None,
        pair_trunk: Tensor | None = None,
        noisy_coordinates: Tensor | None = None,
        coords_cond: Tensor | None = None,
        is_dynamics_conditioned: Tensor | None = None,
        dt: Tensor | None = None,
    ) -> tuple[Tensor | None, Tensor, Tensor, Tensor]:
        r"""Embed atom features and optionally run the dynamic atom pass."""
        context = self.compute_static_context(
            atom_ref_pos=atom_ref_pos,
            ref_charge=ref_charge,
            ref_element=ref_element,
            ref_atom_name_chars=ref_atom_name_chars,
            atom_ref_space_uid=atom_ref_space_uid,
            atom_pad_mask=atom_pad_mask,
            atom_to_token_ids=atom_to_token_ids,
            token_pad_mask=token_pad_mask,
            single_trunk=single_trunk,
            pair_trunk=pair_trunk,
        )
        return self.apply_dynamic(
            context,
            noisy_coordinates=noisy_coordinates,
            coords_cond=coords_cond,
            is_dynamics_conditioned=is_dynamics_conditioned,
            dt=dt,
        )


class BioEmu2PairMixerMsaBlock(nn.Module):
    r"""PairMixer MSA layer with pair-weighted averaging, outer-product mean, and pair updates."""

    def __init__(
        self,
        single_size: int,
        msa_size: int,
        pair_size: int,
        msa_dropout: float,
        z_dropout: float,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.msa_dropout = msa_dropout
        self.z_dropout = z_dropout
        self.msa_transition = Transition(msa_size, expansion=4, backend=backend)
        self.pair_weighted_averaging = MsaPairWeightedAveraging(
            msa_size=msa_size,
            pair_size=pair_size,
            num_attention_heads=8,
            head_size=32,
            backend=backend,
        )
        self.triangle_multiplication_outgoing = TriangleMultiplication(
            pair_size=pair_size,
            hidden_size=pair_size,
            direction="outgoing",
            backend=backend,
        )
        self.triangle_multiplication_incoming = TriangleMultiplication(
            pair_size=pair_size,
            hidden_size=pair_size,
            direction="incoming",
            backend=backend,
        )
        self.z_transition = Transition(pair_size, expansion=4, backend=backend)
        self.outer_product_mean = OuterProductMean(
            msa_size=msa_size,
            hidden_size=32,
            pair_size=pair_size,
            backend=backend,
        )

    def forward(
        self,
        single: Tensor | None,
        pair: Tensor,
        msa: Tensor,
        pair_mask: Tensor,
        msa_mask: Tensor,
    ) -> tuple[Tensor | None, Tensor, Tensor]:
        r"""Apply MSA communication, outer-product mean, and pair updates."""
        update = self.pair_weighted_averaging(msa, pair, pair_mask=pair_mask)
        msa = msa + _axiswise_dropout(self.msa_dropout, update, self.training)
        msa = msa + self.msa_transition(msa)
        pair = pair + self.outer_product_mean(msa, msa_mask)
        pair = pair + _axiswise_dropout(
            self.z_dropout,
            self.triangle_multiplication_outgoing(pair, pair_mask=pair_mask),
            self.training,
        )
        pair = pair + _axiswise_dropout(
            self.z_dropout,
            self.triangle_multiplication_incoming(pair, pair_mask=pair_mask),
            self.training,
        )
        pair = pair + self.z_transition(pair)
        return single, pair, msa


class BioEmu2PairMixerBlock(nn.Module):
    r"""PairMixer layer with outgoing/incoming triangle multiplication and a transition."""

    def __init__(
        self,
        single_size: int,
        pair_size: int,
        dropout: float = 0.0,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.dropout = dropout
        self.triangle_multiplication_outgoing = TriangleMultiplication(
            pair_size=pair_size,
            hidden_size=pair_size,
            direction="outgoing",
            backend=backend,
        )
        self.triangle_multiplication_incoming = TriangleMultiplication(
            pair_size=pair_size,
            hidden_size=pair_size,
            direction="incoming",
            backend=backend,
        )
        self.transition_z = Transition(pair_size, expansion=4, backend=backend)

    def forward(self, single: Tensor, pair: Tensor, pair_mask: Tensor) -> tuple[Tensor, Tensor]:
        r"""Apply triangle multiplication and pair-transition residuals."""
        pair = pair + _axiswise_dropout(
            self.dropout,
            self.triangle_multiplication_outgoing(pair, pair_mask=pair_mask),
            self.training,
        )
        pair = pair + _axiswise_dropout(
            self.dropout,
            self.triangle_multiplication_incoming(pair, pair_mask=pair_mask),
            self.training,
        )
        pair = pair + self.transition_z(pair)
        return single, pair


class BioEmu2DualStreamDiffusionBlock(nn.Module):
    r"""Update the atom and token representations through two coupled diffusion streams."""

    def __init__(
        self,
        diffusion_single_size: int,
        diffusion_pair_size: int,
        atom_size: int,
        atom_pair_size: int,
        num_query_atoms: int = 32,
        num_key_atoms: int = 128,
        num_atom_attention_heads: int = 4,
        num_token_attention_heads: int = 16,
        layer_index: int = 0,
        use_lns: bool = True,
        coupling_expansion: int = 2,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.lns_scale = 1.0 / math.sqrt(layer_index + 1) if use_lns else 1.0
        self.coupling = BioEmu2DualStreamCoupling(
            diffusion_single_size=diffusion_single_size,
            atom_size=atom_size,
            lns_scale=self.lns_scale,
            expansion=coupling_expansion,
            backend=backend,
        )
        self.atom_block = BioEmu2ConditionedSlidingWindowTransformerBlock(
            num_query_atoms=num_query_atoms,
            num_key_atoms=num_key_atoms,
            hidden_size=atom_size,
            pair_size=atom_pair_size,
            conditioning_size=diffusion_single_size,
            num_attention_heads=num_atom_attention_heads,
            intermediate_size=4 * atom_size,
            lns_scale=self.lns_scale,
            backend=backend,
        )
        self.token_block = BioEmu2ConditionedTransformerBlock(
            hidden_size=diffusion_single_size,
            pair_size=diffusion_pair_size,
            conditioning_size=diffusion_single_size,
            num_attention_heads=num_token_attention_heads,
            intermediate_size=4 * diffusion_single_size,
            is_sliding_window=False,
            lns_scale=self.lns_scale,
            backend=backend,
        )

    def forward(
        self,
        single: Tensor,
        pair: Tensor,
        atom: Tensor,
        atom_pair: Tensor,
        single_conditioning: Tensor,
        atom_mask: Tensor,
        token_pad_mask: Tensor,
        atom_to_token_ids: Tensor,
        is_padded_atom: Tensor,
        token_center_atom_index: Tensor,
        *,
        window_info: LocalAtomWindowInfo | None = None,
    ) -> tuple[Tensor, Tensor]:
        r"""Run one dual-stream diffusion block."""
        batch = pair.shape[0]
        if atom_pair.shape[0] != batch:
            fail("value_invalid", RequestRef("atom_pair_conditioning", str(atom_pair.shape[0])), expected=batch)
        if single.ndim != 4 or atom.ndim != 4 or single.shape[:2] != atom.shape[:2] or single.shape[0] != batch:
            fail(
                "value_invalid",
                RequestRef("single", str(tuple(single.shape))),
                expected=(batch, atom.shape[1] if atom.ndim >= 2 else "S", "T", "C"),
            )
        atom_conditioning = _broadcast_tokens_to_atoms(
            single_conditioning,
            atom_to_token_ids=atom_to_token_ids,
            is_padded_atom=is_padded_atom,
            backend=self.backend,
        )
        atom = self.atom_block(
            atom,
            atom_pair,
            atom_conditioning,
            mask=atom_mask,
            window_info=window_info,
        )
        single = self.token_block(
            single,
            pair,
            single_conditioning,
            mask=token_pad_mask,
        )
        single, atom = self.coupling(
            single,
            atom,
            single_conditioning,
            atom_conditioning,
            atom_to_token_ids,
            is_padded_atom,
            token_center_atom_index,
            token_pad_mask,
        )
        return single, atom


class BioEmu2DualStreamCoupling(nn.Module):
    r"""Cross-stream coupling transitions joining token and atom residual streams."""

    def __init__(
        self,
        diffusion_single_size: int,
        atom_size: int,
        lns_scale: float = 1.0,
        expansion: int = 2,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.lns_scale = lns_scale
        hidden_size = expansion * (diffusion_single_size + atom_size)
        self.s_to_q_mixer = SwiGluFeedForward(
            diffusion_single_size + atom_size,
            hidden_size,
            atom_size,
            bias=False,
            backend=backend,
        )
        self.q_to_s_mixer = SwiGluFeedForward(
            diffusion_single_size + atom_size,
            hidden_size,
            diffusion_single_size,
            bias=False,
            backend=backend,
        )
        self.q_coupling_cond = nn.Sequential(
            LayerNorm(diffusion_single_size, backend=backend),
            nn.SiLU(),
            nn.Linear(diffusion_single_size, 3 * atom_size + 2 * diffusion_single_size),
        )
        self.s_coupling_cond = nn.Sequential(
            LayerNorm(diffusion_single_size, backend=backend),
            nn.SiLU(),
            nn.Linear(diffusion_single_size, 3 * diffusion_single_size + 2 * atom_size),
        )

    def forward(
        self,
        single: Tensor,
        atom: Tensor,
        single_conditioning: Tensor,
        atom_conditioning: Tensor,
        atom_to_token_ids: Tensor,
        is_padded_atom: Tensor,
        token_center_atom_index: Tensor,
        token_pad_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        r"""Apply both cross-stream coupling transitions."""
        diffusion_single_size = single.shape[-1]
        atom_size = atom.shape[-1]
        atom_scale, atom_shift, atom_gate = torch.split(
            self.q_coupling_cond(atom_conditioning),
            [diffusion_single_size + atom_size, diffusion_single_size + atom_size, atom_size],
            dim=-1,
        )
        single_scale, single_shift, single_gate = torch.split(
            self.s_coupling_cond(single_conditioning),
            [diffusion_single_size + atom_size, diffusion_single_size + atom_size, diffusion_single_size],
            dim=-1,
        )
        token_to_atom = _broadcast_tokens_to_atoms(
            single,
            atom_to_token_ids=atom_to_token_ids,
            is_padded_atom=is_padded_atom,
            backend=self.backend,
        )
        token_to_atom = torch.cat((token_to_atom, atom), dim=-1)
        token_to_atom = _ada_scale(
            self.s_to_q_mixer(
                self.lns_scale * _ada_ln(token_to_atom, alpha=atom_scale, beta=atom_shift, backend=self.backend)
            ),
            atom_gate,
        )
        atom_to_token = _gather_center_tokens_from_atomic(
            atom,
            token_center_atom_index,
            token_pad_mask,
        )
        atom_to_token = torch.cat((atom_to_token, single), dim=-1)
        atom_to_token = _ada_scale(
            self.q_to_s_mixer(
                self.lns_scale * _ada_ln(atom_to_token, alpha=single_scale, beta=single_shift, backend=self.backend)
            ),
            single_gate,
        )
        return single + atom_to_token, atom + token_to_atom


class BioEmu2ConditionedTransformerBlock(nn.Module):
    r"""DiT-style conditioned residual attention and transition layer."""

    def __init__(
        self,
        hidden_size: int,
        pair_size: int,
        conditioning_size: int,
        num_attention_heads: int,
        intermediate_size: int,
        *,
        is_sliding_window: bool = False,
        num_query_atoms: int | None = None,
        num_key_atoms: int | None = None,
        lns_scale: float = 1.0,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.lns_scale = lns_scale
        self.cond = nn.Sequential(
            LayerNorm(conditioning_size, backend=backend),
            nn.SiLU(),
            nn.Linear(conditioning_size, 6 * hidden_size),
        )
        if is_sliding_window:
            if num_query_atoms is None or num_key_atoms is None:
                fail(
                    "value_invalid",
                    RequestRef("num_query_atoms", "missing"),
                    invariant="sliding_window_geometry",
                )
            self.attention: nn.Module = BioEmu2SlidingWindowAttentionLayer(
                num_query_atoms=num_query_atoms,
                num_key_atoms=num_key_atoms,
                num_attention_heads=num_attention_heads,
                hidden_size=hidden_size,
                pair_size=pair_size,
                backend=backend,
            )
        else:
            self.attention = BioEmu2AttentionLayer(
                num_attention_heads=num_attention_heads,
                hidden_size=hidden_size,
                pair_size=pair_size,
                backend=backend,
            )
        self.transition = SwiGluFeedForward(
            hidden_size,
            intermediate_size,
            hidden_size,
            bias=False,
            backend=backend,
        )

    def forward(
        self,
        single: Tensor,
        pair: Tensor,
        single_conditioning: Tensor,
        mask: Tensor | None = None,
        *,
        window_info: LocalAtomWindowInfo | None = None,
    ) -> Tensor:
        r"""Apply conditioned attention and transition residuals."""
        attention_scale, attention_shift, attention_gate, transition_scale, transition_shift, transition_gate = (
            self.cond(single_conditioning).chunk(6, dim=-1)
        )
        attention_input = self.lns_scale * _ada_ln(
            single,
            alpha=attention_scale,
            beta=attention_shift,
            backend=self.backend,
        )
        if isinstance(self.attention, BioEmu2SlidingWindowAttentionLayer):
            update = self.attention(
                tokens=attention_input,
                pairs=pair,
                mask=mask,
                window_info=window_info,
            )
        else:
            update = self.attention(
                tokens=attention_input,
                pairs=pair,
                mask=mask,
            )
        single = single + _ada_scale(update, attention_gate)
        update = self.transition(
            self.lns_scale * _ada_ln(single, alpha=transition_scale, beta=transition_shift, backend=self.backend)
        )
        return single + _ada_scale(update, transition_gate)


class BioEmu2ConditionedSlidingWindowTransformerBlock(nn.Module):
    r"""Windowed-atom conditioned transformer block wrapper."""

    def __init__(self, num_query_atoms: int, num_key_atoms: int, **conditioned_layer_kwargs: Any) -> None:
        super().__init__()
        self.transformer_block = BioEmu2ConditionedTransformerBlock(
            **conditioned_layer_kwargs,
            is_sliding_window=True,
            num_query_atoms=num_query_atoms,
            num_key_atoms=num_key_atoms,
        )

    def forward(
        self,
        atom: Tensor,
        atom_pair: Tensor,
        atom_conditioning: Tensor,
        mask: Tensor | None = None,
        *,
        window_info: LocalAtomWindowInfo | None = None,
    ) -> Tensor:
        r"""Delegate to the underlying windowed conditioned transformer layer."""
        return self.transformer_block(atom, atom_pair, atom_conditioning, mask=mask, window_info=window_info)


class BioEmu2AttentionPairBias(nn.Module):
    r"""Full self-attention with additive pair bias and gated output projection."""

    def __init__(
        self,
        single_size: int,
        pair_size: int,
        num_attention_heads: int,
        *,
        initial_norm: bool = True,
        zero_init_output: bool = False,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        if single_size % num_attention_heads:
            fail(
                "value_invalid",
                RequestRef("num_attention_heads", str(num_attention_heads)),
                invariant="divides_single_width",
            )
        self.single_size = single_size
        self.pair_size = pair_size
        self.num_attention_heads = num_attention_heads
        self.backend = resolve_config_backend(backend)
        self.initial_norm = initial_norm
        self.zero_init_output = zero_init_output
        if initial_norm:
            self.single_norm = LayerNorm(single_size, backend=backend)
        self.projection = GatedMultiheadAttentionProjection(
            single_size,
            num_attention_heads,
            query_bias=True,
            output_bias=False,
        )
        self.pair_norm = LayerNorm(pair_size, bias=False, backend=backend)
        self.bias_projection = nn.Linear(pair_size, num_attention_heads, bias=False)

    def forward(
        self,
        single: Tensor,
        pair: Tensor,
        mask: Tensor,
    ) -> Tensor:
        r"""Apply full pair-biased self-attention."""
        batch = pair.shape[0]
        if single.ndim not in (3, 4) or single.shape[0] != batch:
            fail(
                "value_invalid",
                RequestRef("single", str(tuple(single.shape))),
                expected=(batch, "T", self.single_size),
            )
        has_sample = single.ndim == 4
        query = self.single_norm(single) if self.initial_norm else single
        query_projection, key_projection, value_projection = self.projection.project_unscaled(
            query,
            query,
            query,
        )
        bias = project_pair_bias(
            pair,
            norm=self.pair_norm,
            projection=self.bias_projection,
            output_layout="head_major",
        )
        output = cast(
            Tensor,
            projected_attention(
                query_projection,
                key_projection,
                value_projection,
                biases=(bias.unsqueeze(1) if has_sample else bias,),
                attention_mask=mask.unsqueeze(1) if has_sample else mask,
                scale=None,
                backend=self.backend,
            ),
        )
        return self.projection.merge(output.transpose(-2, -3), query)


class BioEmu2SlidingWindowAttentionPairBias(BioEmu2AttentionPairBias):
    r"""Sliding-window self-attention with additive pair bias for atom windows."""

    def __init__(
        self,
        single_size: int,
        pair_size: int,
        num_attention_heads: int,
        *,
        num_query_atoms: int = 32,
        num_key_atoms: int = 128,
        initial_norm: bool = True,
        zero_init_output: bool = False,
        backend: str = "auto",
    ) -> None:
        super().__init__(
            single_size,
            pair_size,
            num_attention_heads,
            initial_norm=initial_norm,
            zero_init_output=zero_init_output,
            backend=backend,
        )
        self.num_query_atoms = num_query_atoms
        self.num_key_atoms = num_key_atoms

    def forward(
        self,
        atom: Tensor,
        atom_pair: Tensor,
        mask: Tensor,
        *,
        window_info: LocalAtomWindowInfo | None = None,
    ) -> Tensor:
        r"""Apply sliding-window pair-biased self-attention."""
        head_size = self.single_size // self.num_attention_heads
        if isinstance(atom, NestedTensor):
            if window_info is None or window_info.packed_layout is None:
                fail(
                    "value_invalid",
                    RequestRef("window_info", "missing"),
                    invariant="packed_window_layout_required",
                )
            if not isinstance(atom_pair, NestedTensor) or not isinstance(mask, NestedTensor):
                fail(
                    "value_invalid",
                    RequestRef("atom_pair", type(atom_pair).__name__),
                    expected="NestedTensor",
                )
            if atom.ndim not in (3, 4):
                fail(
                    "value_invalid",
                    RequestRef("atom", str(tuple(atom.shape))),
                    expected=("(B, A, C)", "(B, S, A, C)"),
                )
            layout = window_info.packed_layout
            sampled = atom.ndim == 4
            query = self.single_norm(atom) if self.initial_norm else atom
            query_projection, key_projection, value_projection = self.projection.project_heads(query, query, query)
            q_vals = _packed_atom_major_values(cast(NestedTensor, query_projection))
            k_vals = _packed_atom_major_values(cast(NestedTensor, key_projection))
            v_vals = _packed_atom_major_values(cast(NestedTensor, value_projection))
            if not sampled:
                q_vals = q_vals.unsqueeze(1)
                k_vals = k_vals.unsqueeze(1)
                v_vals = v_vals.unsqueeze(1)
            window_query = gather_packed_atom_windows(q_vals, layout)[0].permute(0, 2, 3, 1, 4).contiguous()
            window_key = gather_packed_atom_windows(k_vals, layout)[1].permute(0, 2, 3, 1, 4).contiguous()
            window_value = gather_packed_atom_windows(v_vals, layout)[1].permute(0, 2, 3, 1, 4).contiguous()
            bias = project_pair_bias(
                atom_pair.values(),
                norm=self.pair_norm,
                projection=self.bias_projection,
                output_layout="head_major",
            ).unsqueeze(1)
            key_mask = gather_packed_atom_windows(mask.values().bool().unsqueeze(-1), layout)[1].squeeze(-1)
            output = cast(
                Tensor,
                projected_attention(
                    window_query,
                    window_key,
                    window_value,
                    biases=(bias,),
                    attention_mask=key_mask[:, None, None, :],
                    scale=None,
                    backend=self.backend,
                ),
            )
            out_vals = output.permute(0, 3, 1, 2, 4).flatten(0, 1).index_select(0, layout.atom_window_index)
            if not sampled:
                out_vals = out_vals.squeeze(1)
            out_flat = out_vals.flatten(-2)
            if sampled and atom.packed_dim_order == (1, 2, 0):
                out_flat = out_flat.transpose(1, 2)
            merged = atom.packed_with_static_tail(out_flat).unflatten(-1, (self.num_attention_heads, head_size))
            return self.projection.merge(merged, query)

        batch, num_windows, width, height, _ = atom_pair.shape
        if atom.ndim not in (3, 4) or atom.shape[0] != batch:
            fail(
                "value_invalid",
                RequestRef("atom", str(tuple(atom.shape))),
                expected=(batch, "S", num_windows * width, self.single_size),
            )
        squeeze_sample = atom.ndim == 3
        atom_4d = atom.unsqueeze(1) if squeeze_sample else atom
        num_samples = atom_4d.shape[1]
        num_atoms = atom_4d.shape[2]
        if num_atoms != num_windows * width:
            fail(
                "value_invalid",
                RequestRef("atom", str(num_atoms)),
                expected=num_windows * width,
            )
        query = self.single_norm(atom_4d) if self.initial_norm else atom_4d
        query_projection, key_projection, value_projection = self.projection.project_heads(query, query, query)
        total = batch * num_samples
        window_query = (
            query_projection.view(batch, num_samples, num_windows, width, self.num_attention_heads, head_size)
            .permute(0, 1, 2, 4, 3, 5)
            .contiguous()
        )
        flat_key = key_projection.reshape(total, num_atoms, self.single_size)
        flat_value = value_projection.reshape(total, num_atoms, self.single_size)
        key_index = None if window_info is None else window_info.key_index
        window_key = gather_key_windows(flat_key, width, height, key_index).view(
            batch,
            num_samples,
            num_windows,
            height,
            self.num_attention_heads,
            head_size,
        )
        window_value = gather_key_windows(flat_value, width, height, key_index).view(
            batch,
            num_samples,
            num_windows,
            height,
            self.num_attention_heads,
            head_size,
        )
        window_key = window_key.permute(0, 1, 2, 4, 3, 5).contiguous()
        window_value = window_value.permute(0, 1, 2, 4, 3, 5).contiguous()
        bias = project_pair_bias(
            atom_pair,
            norm=self.pair_norm,
            projection=self.bias_projection,
            output_layout="head_major",
        )
        context = (height - width) // 2
        key_mask = F.pad(mask.bool(), (context, context), value=False).unfold(
            dimension=1,
            size=height,
            step=width,
        )
        output = cast(
            Tensor,
            projected_attention(
                window_query,
                window_key,
                window_value,
                biases=(bias.unsqueeze(1),),
                attention_mask=key_mask.unsqueeze(1).unsqueeze(-2),
                scale=None,
                backend=self.backend,
            ),
        )
        merged = (
            output.transpose(-2, -3)
            .contiguous()
            .view(batch, num_samples, num_atoms, self.num_attention_heads, head_size)
        )
        result = self.projection.merge(merged, query)
        return result.squeeze(1) if squeeze_sample else result


class BioEmu2AttentionLayer(nn.Module):
    r"""Attention wrapper selecting full or sliding-window pair-biased attention."""

    def __init__(
        self,
        num_attention_heads: int,
        hidden_size: int = 384,
        pair_size: int = 128,
        *,
        is_sliding_window: bool = False,
        num_query_atoms: int | None = None,
        num_key_atoms: int | None = None,
        initial_norm: bool = False,
        zero_init_output: bool = False,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        if is_sliding_window:
            if num_query_atoms is None or num_key_atoms is None:
                fail(
                    "value_invalid",
                    RequestRef("num_query_atoms", "missing"),
                    invariant="sliding_window_geometry",
                )
            self.pair_bias_attn: BioEmu2AttentionPairBias = BioEmu2SlidingWindowAttentionPairBias(
                single_size=hidden_size,
                pair_size=pair_size,
                num_attention_heads=num_attention_heads,
                num_query_atoms=num_query_atoms,
                num_key_atoms=num_key_atoms,
                initial_norm=initial_norm,
                zero_init_output=zero_init_output,
                backend=backend,
            )
        else:
            self.pair_bias_attn = BioEmu2AttentionPairBias(
                single_size=hidden_size,
                pair_size=pair_size,
                num_attention_heads=num_attention_heads,
                initial_norm=initial_norm,
                zero_init_output=zero_init_output,
                backend=backend,
            )

    def forward(
        self,
        tokens: Tensor,
        pairs: Tensor,
        mask: Tensor | None = None,
        *,
        window_info: LocalAtomWindowInfo | None = None,
    ) -> Tensor:
        r"""Apply attention with pair bias."""
        if mask is None:
            fail("value_invalid", RequestRef("mask", "missing"), invariant="attention_mask_required")
        if isinstance(self.pair_bias_attn, BioEmu2SlidingWindowAttentionPairBias):
            return self.pair_bias_attn(tokens, pairs, mask, window_info=window_info)
        return self.pair_bias_attn(tokens, pairs, mask)


class BioEmu2SlidingWindowAttentionLayer(nn.Module):
    r"""Sliding-window attention wrapper for atom representations."""

    def __init__(
        self,
        num_query_atoms: int,
        num_key_atoms: int,
        **atom_attention_kwargs: Any,
    ) -> None:
        super().__init__()
        if num_query_atoms <= 1 or num_key_atoms <= 1:
            fail(
                "value_invalid",
                RequestRef("window", f"{num_query_atoms}/{num_key_atoms}"),
                invariant="window_gt_one",
            )
        self.num_query_atoms = num_query_atoms
        self.num_key_atoms = num_key_atoms
        self.attention_layer = BioEmu2AttentionLayer(
            **atom_attention_kwargs,
            is_sliding_window=True,
            num_query_atoms=num_query_atoms,
            num_key_atoms=num_key_atoms,
        )

    def forward(
        self,
        tokens: Tensor,
        pairs: Tensor,
        mask: Tensor | None = None,
        *,
        window_info: LocalAtomWindowInfo | None = None,
    ) -> Tensor:
        r"""Apply sliding-window attention to atom representations."""
        return self.attention_layer(tokens, pairs, mask=mask, window_info=window_info)


class BioEmu2CoordinateUpdateHead(nn.Module):
    r"""Predict per-atom coordinate updates from token and atom representations."""

    def __init__(
        self,
        atom_size: int,
        single_size: int,
        hidden_size: int | None = 384,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        if hidden_size is None:
            hidden_size = atom_size
        self.s_to_hidden = nn.Linear(single_size, hidden_size, bias=False)
        self.q_to_hidden = nn.Linear(atom_size, hidden_size, bias=False)
        self.output_projection = nn.Sequential(
            LayerNorm(hidden_size, bias=False, backend=backend),
            nn.Linear(hidden_size, 3, bias=False),
        )

    def forward(
        self,
        single: Tensor,
        atom: Tensor,
        atom_to_token_ids: Tensor,
        is_padded_atom: Tensor,
    ) -> Tensor:
        r"""Compute per-atom coordinate updates."""
        token_hidden = _broadcast_tokens_to_atoms(
            self.s_to_hidden(single),
            atom_to_token_ids=atom_to_token_ids,
            is_padded_atom=is_padded_atom,
            backend=self.backend,
        )
        atom_hidden = self.q_to_hidden(atom) + token_hidden
        return self.output_projection(atom_hidden)


class BioEmu2DistogramHead(nn.Module):
    r"""Project symmetric pair representations to distance-bin logits."""

    def __init__(self, pair_size: int, num_distogram_bins: int) -> None:
        super().__init__()
        self.distogram = nn.Linear(pair_size, num_distogram_bins)

    def forward(self, pair: Tensor) -> Tensor:
        r"""Predict distance-bin logits from symmetrized pair features."""
        return self.distogram(pair + pair.transpose(-2, -3))


def _packed_atom_major_values(tensor: NestedTensor) -> Tensor:
    r"""Return packed values with the single ragged axis first and static axes in logical order."""
    if len(tensor.ragged_dims) != 1:
        fail("value_invalid", RequestRef("ragged_dims", str(tensor.ragged_dims)), expected="single ragged dim")
    ragged_dim = tensor.ragged_dims[0]
    target_order = (ragged_dim, *(axis for axis in range(tensor.ndim - 1) if axis != ragged_dim))
    values = tensor.values()
    if tensor.packed_dim_order == target_order:
        return values
    permutation = tuple(tensor.packed_dim_order.index(axis) for axis in target_order)
    return values.permute(*permutation)


def _relative_position_buckets(
    input: BioEmu2Input,
    *,
    max_relative_residue: int,
    max_relative_chain: int,
    dtype: torch.dtype,
) -> RelativePositionBuckets:
    r"""Build pairwise relative-position buckets shared by trunk and input embedder."""
    if isinstance(input.residue_index, NestedTensor):
        device = input.residue_index.device
        offsets = input.residue_index.packed_offsets(device=device, dtype=torch.long)
        batch_indices = input.residue_index.packed_batch_indices(device=device, dtype=torch.long)
        local_index = torch.arange(batch_indices.shape[0], device=device, dtype=torch.long) - offsets.index_select(
            0, batch_indices
        )
        token_index: Tensor = input.residue_index.packed_like(local_index)
    else:
        batch, tokens = input.residue_index.shape
        token_index = torch.arange(tokens, device=input.residue_index.device).expand(batch, -1)
    return generate_relative_position_features(
        residue_index=input.residue_index,
        chain_index=input.chain_index,
        entity_index=input.entity_index,
        symmetry_index=input.symmetry_index,
        token_index=token_index,
        max_relative_residue=max_relative_residue,
        max_relative_chain=max_relative_chain,
        chain_gate="same_entity",
        dtype=dtype,
    )


def _ada_ln(x: Tensor, *, alpha: Tensor, beta: Tensor, backend: str = "auto") -> Tensor:
    r"""Apply adaptive layer normalization ``LN(x) * (1 + alpha) + beta``."""
    return layer_norm(x, (x.shape[-1],), weight=None, bias=None, eps=1e-5, backend=backend) * (1 + alpha) + beta


def _ada_scale(x: Tensor, gamma: Tensor) -> Tensor:
    r"""Apply adaptive scaling ``gamma * x``."""
    return gamma * x


def _axiswise_dropout(dropout: float, x: Tensor, training: bool, columnwise: bool = False) -> Tensor:
    r"""Apply axis-wise inverted dropout shared along one pair axis."""
    rate = dropout * training
    if rate == 0.0:
        return x
    if rate == 1.0:
        return torch.zeros_like(x)
    shape_carrier = torch.narrow(torch.narrow(x, -3 if columnwise else -2, 0, 1), -1, 0, 1)
    return x * F.dropout(torch.ones_like(shape_carrier), p=dropout, training=True)


def _broadcast_token_pair_to_atom_window(
    pair: Tensor,
    *,
    atom_to_token_ids: Tensor,
    window_info: LocalAtomWindowInfo,
    backend: str = "auto",
) -> Tensor:
    r"""Broadcast token-pair features onto centred windowed atom pairs."""
    query_window = window_info.num_query_atoms
    key_window = window_info.num_key_atoms
    if not isinstance(pair, NestedTensor) and pair.shape[1] != pair.shape[2]:
        fail("value_invalid", RequestRef("pair", str(tuple(pair.shape))), invariant="square_token_pair_axes")
    if not isinstance(atom_to_token_ids, NestedTensor) and atom_to_token_ids.shape[1] % query_window:
        fail(
            "value_invalid",
            RequestRef("atom_axis", str(atom_to_token_ids.shape[1])),
            invariant="divisible_by_query_window",
            window=query_window,
        )
    out = token_pair_to_atom_window_gather(
        pair,
        atom_to_token_ids.clamp_min(0),
        num_query_atoms=query_window,
        num_key_atoms=key_window,
        key_index=window_info.key_index,
        packed_layout=window_info.packed_layout,
        backend=backend,
    )
    out_values = window_info.values(out)
    return out_values.masked_fill(~window_info.attention_mask.unsqueeze(-1), 0.0)


def _broadcast_tokens_to_atoms(
    per_token: Tensor,
    *,
    atom_to_token_ids: Tensor,
    is_padded_atom: Tensor,
    backend: str = "auto",
) -> Tensor:
    r"""Broadcast token features onto atoms, zeroing padding atoms."""
    batch = atom_to_token_ids.shape[0]
    if per_token.ndim not in (3, 4) or per_token.shape[0] != batch:
        fail(
            "value_invalid",
            RequestRef("per_token", str(tuple(per_token.shape))),
            expected=(batch, "T", "C"),
        )
    atoms = token_to_atom_broadcast(per_token, atom_to_token_ids.clamp_min(0), backend=backend)
    mask = is_padded_atom.bool()
    if atoms.ndim == 4:
        mask = mask.unsqueeze(-2)
    return atoms.masked_fill(mask.unsqueeze(-1), 0.0)


def _gather_center_tokens_from_atomic(
    atomic: Tensor,
    token_center_atom_index: Tensor,
    token_mask: Tensor,
) -> Tensor:
    r"""Gather each token's center-atom feature, zeroing padded tokens."""
    batch = token_center_atom_index.shape[0]
    if atomic.ndim not in (3, 4) or atomic.shape[0] != batch:
        fail(
            "value_invalid",
            RequestRef("atomic", str(tuple(atomic.shape))),
            expected=(batch, "S", "A", "C"),
        )
    if isinstance(atomic, NestedTensor):
        if not isinstance(token_center_atom_index, NestedTensor) or not isinstance(token_mask, NestedTensor):
            fail(
                "value_invalid",
                RequestRef("token_center_atom_index", type(token_center_atom_index).__name__),
                expected="NestedTensor",
            )
        device = atomic.device
        atom_values = _packed_atom_major_values(atomic)
        atom_offsets = atomic.packed_offsets(device=device, dtype=torch.long)[:-1]
        token_batch = token_center_atom_index.packed_batch_indices(device=device, dtype=torch.long)
        local_center = token_center_atom_index.values().to(device=device, dtype=torch.long).clamp_min(0)
        flat_gather = atom_offsets.index_select(0, token_batch) + local_center
        selected = atom_values.index_select(0, flat_gather)
        valid = token_mask.values().bool().reshape(-1, *((1,) * (selected.ndim - 1)))
        selected = selected.masked_fill(~valid, 0.0)
        wrapped = token_center_atom_index.packed_with_static_tail(selected)
        return wrapped.transpose(1, 2) if atomic.ndim == 4 else wrapped
    num_tokens = token_center_atom_index.shape[1]
    width = atomic.shape[-1]
    if atomic.ndim == 4:
        num_samples = atomic.shape[1]
        index = (
            token_center_atom_index.clamp_min(0)
            .view(batch, 1, num_tokens, 1)
            .expand(batch, num_samples, num_tokens, width)
        )
        gathered = torch.gather(atomic, 2, index)
        return gathered.masked_fill(~token_mask.bool().view(batch, 1, num_tokens, 1), 0.0)
    index = token_center_atom_index.clamp_min(0).view(batch, num_tokens, 1).expand(batch, num_tokens, width)
    gathered = torch.gather(atomic, 1, index)
    return gathered.masked_fill(~token_mask.bool().view(batch, num_tokens, 1), 0.0)


def _scatter_mean_atoms_to_tokens(
    per_atom: Tensor,
    *,
    atom_to_token_ids: Tensor,
    atom_pad_mask: Tensor,
    token_pad_mask: Tensor,
    backend: str = "auto",
) -> Tensor:
    r"""Pool per-atom features onto tokens via the shared masked mean operator."""
    batch = atom_to_token_ids.shape[0]
    if per_atom.ndim not in (3, 4) or per_atom.shape[0] != batch:
        fail(
            "value_invalid",
            RequestRef("per_atom", str(tuple(per_atom.shape))),
            expected=(batch, "A", "C"),
        )
    return atom_to_token_mean(
        per_atom,
        atom_to_token_ids.clamp_min(0),
        token_reference=token_pad_mask.unsqueeze(-1),
        atom_mask=atom_pad_mask.bool(),
        backend=backend,
    )


def _expand_conditioning(
    tensor: Tensor,
    num_samples: int,
    batch: int,
    *,
    name: str,
) -> Tensor:
    r"""Expand per-system coordinate conditioning to explicit ``(B, S, A, 3)`` layout."""
    if tensor.ndim == 3:
        if tensor.shape[0] == batch:
            return insert_sample_axis(tensor, num_samples, dim=-3)
        if not isinstance(tensor, NestedTensor) and tensor.shape[0] == batch * num_samples:
            return tensor.unflatten(0, (batch, num_samples))
    if tensor.ndim == 4 and tensor.shape[0] == batch:
        if tensor.shape[1] == num_samples:
            return tensor
        if tensor.shape[1] == 1:
            return tensor.expand(batch, num_samples, *((-1,) * (tensor.ndim - 2)))
    fail(
        "value_invalid",
        RequestRef(name, str(tuple(tensor.shape))),
        expected=((batch, "A", 3), (batch, num_samples, "A", 3)),
    )


def _expand_flag_conditioning(
    tensor: Tensor,
    num_samples: int,
    batch: int,
    *,
    name: str,
) -> Tensor:
    r"""Normalize per-system flags or lag values to shape ``(B, S, 1)``."""
    if tensor.ndim == 1:
        if tensor.shape[0] == batch:
            return tensor.view(batch, 1, 1).expand(batch, num_samples, 1)
        if tensor.shape[0] == batch * num_samples:
            return tensor.view(batch, num_samples, 1)
    elif tensor.ndim == 2:
        if tensor.shape[0] == batch:
            if tensor.shape[1] == 1:
                return tensor.unsqueeze(1).expand(batch, num_samples, 1)
            if tensor.shape[1] == num_samples:
                return tensor.unsqueeze(-1)
        elif tensor.shape[0] == batch * num_samples and tensor.shape[1] == 1:
            return tensor.view(batch, num_samples, 1)
    elif tensor.ndim == 3 and tensor.shape[0] == batch and tensor.shape[2] == 1:
        if tensor.shape[1] == num_samples:
            return tensor
        if tensor.shape[1] == 1:
            return tensor.expand(batch, num_samples, 1)
    fail(
        "value_invalid",
        RequestRef(name, str(tuple(tensor.shape))),
        expected=((batch, 1), (batch, num_samples, 1)),
    )


def _edm_sample_schedule(
    num_sampling_steps: int,
    *,
    sigma_min: float,
    sigma_max: float,
    sigma_data: float,
    rho: float,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    r"""Construct the descending EDM noise schedule followed by a terminal zero."""
    inverse_rho = 1.0 / rho
    steps = torch.arange(num_sampling_steps, device=device, dtype=dtype)
    sigmas = (
        sigma_max**inverse_rho + steps / (num_sampling_steps - 1) * (sigma_min**inverse_rho - sigma_max**inverse_rho)
    ) ** rho
    sigmas = sigmas * sigma_data
    return F.pad(sigmas, (0, 1), value=0.0)


def _random_quaternions(
    shape: tuple[int, ...],
    *,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator | None,
) -> Tensor:
    r"""Draw scalar-first quaternions with a nonnegative scalar component."""
    quaternions = draw_normal(
        (*shape, 4),
        device=device,
        dtype=dtype,
        generator=generator,
    )
    squared_norm = (quaternions * quaternions).sum(dim=-1, keepdim=True)
    return quaternions / torch.copysign(torch.sqrt(squared_norm), quaternions[..., :1])


def _random_augmentation(
    shape: tuple[int, ...],
    *,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator | None,
) -> tuple[Tensor, Tensor]:
    r"""Generate random rotations and translations for EDM coordinate augmentation."""
    rotations = quaternion_to_matrix(_random_quaternions(shape, device=device, dtype=dtype, generator=generator))
    translations = draw_normal(
        (*shape, 1, 3),
        device=device,
        dtype=dtype,
        generator=generator,
    )
    return rotations, translations


def _rigidly_align_coordinates(
    *,
    source: Tensor,
    target: Tensor,
    weight: Tensor,
    backend: str = "auto",
) -> Tensor:
    r"""Align coordinates with SVD promoted only for the alignment kernel and cast back to ``source.dtype``."""
    work_dtype = torch.promote_types(source.dtype, torch.float32)
    aligned = weighted_rigid_align(
        source=source.to(dtype=work_dtype),
        target=target.to(dtype=work_dtype),
        weight=weight.to(dtype=work_dtype),
        backend=backend,
    )
    return aligned.to(dtype=source.dtype)


def _augment_coordinates(
    coordinates: Tensor,
    rotation: Tensor,
    translation: Tensor,
    atom_mask: Tensor,
) -> Tensor:
    r"""Center, rotate, and translate coordinates using non-padding atoms."""
    mask = atom_mask.bool()
    center = weighted_mean(coordinates.transpose(-1, -2), mask.unsqueeze(-2)).unsqueeze(-2)
    has_atoms = mask.any(dim=-1, keepdim=True).unsqueeze(-1)
    center = torch.where(has_atoms, center, torch.zeros_like(center))
    centered = coordinates - center
    with torch.autocast(device_type=coordinates.device.type, enabled=False):
        return rotate_vectors(centered, rotation) + translation


@dataclass(eq=False)
class BioEmu2Input:
    r"""
    Canonical prepared features for BioEmu2.

    All token and MSA class axes use the 72 classes of
    ``ofoldx.data.tokenization.TOKENS``.

    Attributes:
        token_class: Canonical token class ids with shape ``(B, T)``.
        residue_type_features: Canonical token-type one-hot features ``(B, T, len(TOKENS))``.
        token_mask: Valid-token mask ``(B, T)``.
        atom_to_token: Parent-token index for each atom ``(B, A)``; padding is ``-1``.
        atom_mask: Atom participation mask ``(B, A)``.
        atom_pad_mask: Valid atom mask excluding window padding ``(B, A)``.
        reference_positions: Centered reference atom coordinates ``(B, A, 3)`` in angstroms.
        reference_charges: Reference formal charges ``(B, A)``.
        atomic_number: Atomic numbers ``(B, A)``.
        atom_name_chars: Four offset-ASCII atom-name characters ``(B, A, 4)``.
        reference_space_id: Reference-space (residue/component) id per atom ``(B, A)``.
        token_center_atom_index: Center atom index for each token ``(B, T)``.
        residue_index: Component/residue index per token ``(B, T)``.
        chain_index: Chain/instance index per token ``(B, T)``.
        entity_index: Entity index per token ``(B, T)``.
        symmetry_index: Copy index within each entity ``(B, T)``.
        token_bonds: Token-pair bond adjacency with shape ``(B, T, T, 1)``.
        msa_tokens: Canonical MSA token classes ``(B, R, T)``.
        msa_mask: MSA row validity mask ``(B, R, T)``.
        has_deletion: Per-position deletion-present flags ``(B, R, T)``.
        deletion_value: Transformed deletion counts ``(B, R, T)``.
        msa_paired: Per-position paired-MSA flags ``(B, R, T)``.
        msa_profile: Canonical MSA profile features ``(B, T, len(TOKENS))``.
        deletion_mean: Mean deletion value per token ``(B, T)``.
        contact_conditioning: Contact-class one-hot features ``(B, T, T, 5)``.
        contact_threshold: Contact distance thresholds ``(B, T, T)`` in angstroms.
        method_feature: Per-token method-conditioning ids ``(B, T)``.
        pocket_feature: Optional pocket-class ids ``(B, T)``; zero when absent.
        coords_cond: Optional dynamics-conditioning coordinates ``(B, A, 3)``.
        is_dynamics_conditioned: Optional per-system conditioning flags ``(B, 1)``.
        dt: Optional lag time in picoseconds ``(B, 1)``.
        system_id: Optional identifier retained with the features.
    """

    token_class: Tensor
    residue_type_features: Tensor
    token_mask: Tensor
    atom_to_token: Tensor
    atom_mask: Tensor
    atom_pad_mask: Tensor
    reference_positions: Tensor
    reference_charges: Tensor
    atomic_number: Tensor
    atom_name_chars: Tensor
    reference_space_id: Tensor
    token_center_atom_index: Tensor
    residue_index: Tensor
    chain_index: Tensor
    entity_index: Tensor
    symmetry_index: Tensor
    token_bonds: Tensor = field(metadata={"ragged_dims": (0, 1)})
    msa_tokens: Tensor = field(metadata={"ragged_dims": (0, 1)})
    msa_mask: Tensor = field(metadata={"ragged_dims": (0, 1)})
    has_deletion: Tensor = field(metadata={"ragged_dims": (0, 1)})
    deletion_value: Tensor = field(metadata={"ragged_dims": (0, 1)})
    msa_paired: Tensor = field(metadata={"ragged_dims": (0, 1)})
    msa_profile: Tensor
    deletion_mean: Tensor
    contact_conditioning: Tensor = field(metadata={"ragged_dims": (0, 1)})
    contact_threshold: Tensor = field(metadata={"ragged_dims": (0, 1)})
    method_feature: Tensor
    pocket_feature: Tensor | None = None
    coords_cond: Tensor | None = None
    is_dynamics_conditioned: Tensor | None = field(default=None, metadata={"ragged_dims": ()})
    dt: Tensor | None = field(default=None, metadata={"ragged_dims": ()})
    system_id: str = ""

    def replace(self, **changes: Any) -> BioEmu2Input:
        r"""Return a copy with selected fields replaced."""
        return replace(self, **changes)


@tensorclass
class BioEmu2StructureTarget:
    r"""
    Aligned structure truth on BioEmu2's model atom axis.

    Attributes:
        coordinates: Atom coordinates in angstroms with shape ``(B, A, 3)`` or a batch-first
            ``NestedTensor`` of ``(A_i, 3)`` elements.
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


class BioEmu2Output(TensorCollection):
    r"""
    Outputs of one differentiable BioEmu2 EDM training pass.

    Attributes:
        coordinates: Denoised atom coordinates with shape ``(B, S, A, 3)`` in angstroms.
        augmented_target_coordinates: Rigidly augmented clean targets with shape
            ``(B, S, A, 3)`` in angstroms.
        noise_level: Sampled EDM noise standard deviations with shape ``(B, S)``.
        distogram_logits: Predicted token-pair distance-bin logits with shape
            ``(B, T, T, num_distogram_bins)``.
    """

    coordinates: Tensor
    augmented_target_coordinates: Tensor
    noise_level: Tensor
    distogram_logits: Tensor


@dataclass(eq=False)
class BioEmu2TrunkEmbeddings:
    r"""
    Reusable sequence-trunk outputs for BioEmu2 denoising.

    Attributes:
        s_inputs: Input embedder output with shape ``(B, T, input_size)``.
        single: Trunk single representation with shape ``(B, T, single_size)``.
        pair: Trunk pair representation with shape ``(B, T, T, pair_size)``.
        relative_position_encoding: Pair relative-position features ``(B, T, T, pair_size)``.
        distogram: Predicted distance-bin logits ``(B, T, T, num_distogram_bins)``.
    """

    s_inputs: Tensor
    single: Tensor
    pair: Tensor
    relative_position_encoding: Tensor
    distogram: Tensor


@dataclass(eq=False)
class BioEmu2DenoiseOutput:
    r"""
    Outputs of one BioEmu2 EDM denoising pass.

    Attributes:
        score: Unitless structure-module coordinate update ``(B * M, N_atom, 3)``.
        denoised_coords: Reconstructed coordinates in angstroms ``(B * M, N_atom, 3)``.
    """

    score: Tensor
    denoised_coords: Tensor


@dataclass(eq=False)
class BioEmu2SamplingOutput:
    r"""
    Raw outputs of one BioEmu2 sampling or propagation call.

    Attributes:
        coordinates: Sampled atom coordinates with shape ``(B, S, A_padded, 3)`` in angstroms.
        single: Trunk single representation ``(B, T, single_size)``.
        pair: Trunk pair representation ``(B, T, T, pair_size)``.
        s_inputs: Input embedder output ``(B, T, input_size)``.
        relative_position_encoding: Pair relative-position features ``(B, T, T, pair_size)``.
        distogram_logits: Predicted distance-bin logits ``(B, T, T, num_distogram_bins)``.
        metadata: Sampler configuration and provenance.
    """

    coordinates: Tensor
    single: Tensor
    pair: Tensor
    s_inputs: Tensor
    relative_position_encoding: Tensor
    distogram_logits: Tensor
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def num_samples(self) -> int:
        r"""Number of sampled structures."""
        return int(self.coordinates.shape[1])


@dataclass(eq=False)
class BioEmu2StaticContext:
    r"""
    Coordinate-independent diffusion context for one prepared system.

    Attributes:
        z: Conditioned token-pair representation ``(B, T, T, diffusion_pair_size)``.
        atom_encoder_context: Static atom-encoder outputs for the dynamic pass.
        atom_mask: Atom participation mask ``(B, N)``.
        atom_pad_mask: Valid-atom mask excluding window padding ``(B, N)``.
        token_pad_mask: Valid-token mask ``(B, T)``.
        atom_to_token_ids: Parent-token index per atom ``(B, N)``.
        is_padded_atom: True for window-padding atoms ``(B, N)``.
        token_center_atom_index: Center atom index per token ``(B, T)``.
        coords_cond: Optional conditioning coordinates ``(B, N, 3)`` or ``(B * M, N, 3)``.
        is_dynamics_conditioned: Optional per-sample conditioning flags.
        dt: Optional lag times in picoseconds.
    """

    z: Tensor
    atom_encoder_context: BioEmu2AtomEncoderStaticContext
    atom_mask: Tensor
    atom_pad_mask: Tensor
    token_pad_mask: Tensor
    atom_to_token_ids: Tensor
    is_padded_atom: Tensor
    token_center_atom_index: Tensor
    coords_cond: Tensor | None
    is_dynamics_conditioned: Tensor | None
    dt: Tensor | None


@dataclass(eq=False)
class BioEmu2AtomEncoderStaticContext:
    r"""Static atom representations cached between diffusion steps."""

    q: Tensor
    c: Tensor
    p: Tensor
    atom_pad_mask: Tensor
    atom_to_token_ids: Tensor
    token_pad_mask: Tensor
    window_info: LocalAtomWindowInfo
