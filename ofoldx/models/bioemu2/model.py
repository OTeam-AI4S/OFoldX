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
from torch import Tensor, nn

from ...data.tokenization import TOKENS
from ...errors import RequestRef, fail
from ...functions.atom.window import (
    atom_to_token_mean,
    gather_key_windows,
    token_pair_to_atom_window_gather,
    token_to_atom_broadcast,
)
from ...functions.attention import projected_attention
from ...functions.backend import resolve_config_backend
from ...functions.diffusion import draw_normal
from ...functions.embedding import RelativePositionBuckets, generate_relative_position_features
from ...functions.geometry import quaternion_to_matrix, weighted_rigid_align
from ...functions.msa import categorical_msa_projection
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
from .config import BIOEMU2_METHOD_TYPES, BioEmu2Config


class BioEmu2Model(Model):
    r"""
    Generate biomolecular structures and dynamics with BioEmu2.

    ``forward`` accepts [`BioEmu2Input`][] and returns [`BioEmu2DenoiseOutput`][].
    ``denoise`` evaluates explicitly supplied noisy coordinates at given noise levels.
    ``sample`` returns [`BioEmu2SamplingOutput`][].
    [`BioEmu2Pipeline`][ofoldx.models.bioemu2.BioEmu2Pipeline] prepares inputs and
    decodes sampling tensors into public results.

    Args:
        config: Complete architecture and sampling configuration.

    Notes:
        Inference embeddings are computed once per system and reused across all reverse
        diffusion steps. Both the sequence trunk and the diffusion layers dispatch their
        matching operations through OFoldX's backend layer; no cuEquivariance dependency is
        required.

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
        self.input_embedder = BioEmu2InputEmbedder(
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
        self.sequence_embedder = BioEmu2PairMixerSequenceEmbedder(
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
        self.distogram_module = BioEmu2DistogramModule(config.pair_size, config.num_distogram_bins)
        self.structure_module = BioEmu2DualStreamDiffusionModule(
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
        num_recycles: int | None = None,
    ) -> BioEmu2TrunkEmbeddings | BioEmu2DenoiseOutput:
        r"""
        Compute trunk embeddings, optionally followed by one EDM denoising pass.

        Args:
            input: Prepared canonical model features.
            coords: Optional noisy atom coordinates in angstroms.
            sigmas: Optional noise levels matching ``coords``.
            num_recycles: Optional recycling-pass count overriding the configuration.

        Returns:
            The trunk embeddings when ``coords`` and ``sigmas`` are omitted, or the denoising
            output when both are supplied.
        """
        trunk = self.embed(input, num_recycles=num_recycles)
        if coords is None and sigmas is None:
            return trunk
        if coords is None or sigmas is None:
            fail(
                "value_invalid",
                RequestRef("coords" if coords is None else "sigmas", "missing"),
                invariant="coords_and_sigmas_together",
            )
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
            coords: Noisy atom coordinates with shape ``(B * M, N_atom, 3)`` in angstroms.
            sigmas: Noise level for each coordinate sample with shape ``(B * M,)``.

        Returns:
            Unitless score-model output and EDM-denoised coordinates in angstroms.
        """
        batch_size = context.token_pad_mask.shape[0]
        if coords.shape[0] % batch_size:
            fail(
                "value_invalid",
                RequestRef("coords", str(tuple(coords.shape))),
                invariant="divisible_multiple_of_batch",
            )
        if sigmas.shape[0] != coords.shape[0]:
            fail(
                "value_invalid",
                RequestRef("sigmas", str(tuple(sigmas.shape))),
                expected=(coords.shape[0],),
            )
        multiplicity = coords.shape[0] // batch_size
        preconditioned = self.edm_schedule.c_in(sigmas)[:, None, None] * coords
        times = self.edm_schedule.c_noise(sigmas)
        with torch.autocast(device_type=coords.device.type, enabled=False):
            score = self.structure_module.denoise(
                context=context,
                s_inputs=trunk_embeddings.s_inputs,
                s_trunk=trunk_embeddings.single,
                r_noisy=preconditioned,
                times=times,
                multiplicity=multiplicity,
            )["r_update"]
        score = score[:, : coords.shape[1]]
        denoised = (
            self.edm_schedule.c_skip(sigmas)[:, None, None] * coords
            + self.edm_schedule.c_out(sigmas)[:, None, None] * score
        )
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
                        sigmas=sigmas,
                        transitions=transitions,
                        step_scale=step_scale,
                        noise_scale=effective_noise,
                        align_reverse_diffusion=sampler.align_reverse_diffusion,
                        generator=generator,
                        dtype=dtype,
                        device=device,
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
        s_inputs = self.input_embedder(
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
        single, pair = self.sequence_embedder(s_inputs, input, num_recycles=steps)
        buckets = _relative_position_buckets(
            input,
            max_relative_residue=self.config.max_relative_residue,
            max_relative_chain=self.config.max_relative_chain,
            dtype=pair.dtype,
        )
        relative_position_encoding = self.rel_pos(buckets)
        distogram = self.distogram_module(pair)
        return BioEmu2TrunkEmbeddings(
            s_inputs=s_inputs,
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
        return self.structure_module.compute_static_context(
            s_trunk=trunk_embeddings.single,
            z_trunk=trunk_embeddings.pair,
            relative_position_encoding=trunk_embeddings.relative_position_encoding,
            feats=input,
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
        sigmas: Tensor,
        transitions: list[tuple[float, float, float]],
        step_scale: float,
        noise_scale: float,
        align_reverse_diffusion: bool,
        generator: torch.Generator | None,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tensor:
        r"""Run EDM reverse diffusion for one chunk of ``multiplicity`` samples."""
        atom_count = input.atom_pad_mask.shape[1]
        atom_mask = input.atom_mask.bool().repeat_interleave(multiplicity, 0)
        coords = sigmas[0] * draw_normal(
            (multiplicity, atom_count, 3),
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
        for sigma_tm, sigma_t, gamma in transitions:
            rotation, translation = _random_augmentation(
                multiplicity,
                device=device,
                dtype=dtype,
                generator=generator,
            )
            coords = _augment_coordinates(coords, rotation, translation, atom_mask)
            if conditioned:
                assert context.coords_cond is not None
                context = replace(
                    context,
                    coords_cond=_augment_coordinates(context.coords_cond, rotation, translation, atom_mask),
                )
            t_hat = sigma_tm * (1.0 + gamma)
            noise_std = noise_scale * math.sqrt(max(t_hat * t_hat - sigma_tm * sigma_tm, 0.0))
            eps = noise_std * draw_normal(
                coords.shape,
                device=device,
                dtype=dtype,
                generator=generator,
            )
            noisy = coords + eps
            sigmas_step = coords.new_full((multiplicity,), t_hat)
            denoised = self.denoise(context, trunk, noisy, sigmas_step).denoised_coords
            if align_reverse_diffusion:
                noisy = _rigidly_align_coordinates(
                    source=noisy,
                    target=denoised,
                    weight=atom_mask.to(noisy),
                    backend=self.backend,
                )
            derivative = (noisy - denoised) / t_hat
            coords = noisy + step_scale * (sigma_t - t_hat) * derivative
        return coords


class BioEmu2InputEmbedder(nn.Module):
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
            a = torch.zeros(
                (residue_type_features.shape[0], residue_type_features.shape[1], self.single_size),
                device=residue_type_features.device,
                dtype=residue_type_features.dtype,
            )
        else:
            a, _, _, _ = self.atom_attention_encoder(
                atom_ref_pos=ref_pos,
                ref_charge=ref_charge,
                ref_element=ref_element,
                ref_atom_name_chars=ref_atom_name_chars,
                atom_ref_space_uid=ref_space_uid,
                atom_pad_mask=atom_pad_mask,
                atom_to_token_ids=atom_to_token_ids,
                token_pad_mask=token_pad_mask,
            )
        dtype = a.dtype
        pocket_onehot = F.one_hot(pocket_feature, num_classes=self.num_pocket_classes).to(dtype=dtype)
        return torch.cat(
            (
                a,
                residue_type_features.to(dtype=dtype),
                profile.to(dtype=dtype),
                deletion_mean.to(dtype=dtype).unsqueeze(-1),
                pocket_onehot,
            ),
            dim=-1,
        )


class BioEmu2PairMixerSequenceEmbedder(nn.Module):
    r"""PairMixer sequence embedder with an MSA module and pair-only refinement stack."""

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
        self.msa_module = BioEmu2PairMixerMsaModule(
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
        self.pairmixer_module = BioEmu2PairMixerModule(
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
        s_inputs: Tensor,
        feats: BioEmu2Input,
        num_recycles: int = 0,
        unconditional: bool = False,
    ) -> tuple[Tensor, Tensor]:
        r"""Compute single and pair representations for the sequence trunk."""
        if not unconditional and num_recycles < 0:
            fail("value_invalid", RequestRef("num_recycles", str(num_recycles)))
        s_init = self.s_init(s_inputs)
        z_init = self.z_init_1(s_inputs)[:, :, None, :] + self.z_init_2(s_inputs)[:, None, :, :]
        if self.use_method_conditioning:
            single_method, pair_method = self.method_conditioning(
                method_feature=feats.method_feature,
                token_mask=feats.token_mask,
            )
            s_init = s_init + single_method
            if pair_method is not None:
                z_init = z_init + pair_method
        z_init = z_init + self.rel_pos(
            _relative_position_buckets(
                feats,
                max_relative_residue=self.max_relative_residue,
                max_relative_chain=self.max_relative_chain,
                dtype=z_init.dtype,
            )
        )
        z_init = z_init + self.token_bonds(feats.token_bonds)
        pair_mask = feats.token_mask[:, :, None] & feats.token_mask[:, None, :]
        if self.use_contact_conditioning:
            contacts = self.contact_conditioning(
                feats.contact_conditioning.to(z_init.dtype),
                feats.contact_threshold.to(z_init.dtype),
            )
            z_init = z_init + contacts.masked_fill(~pair_mask.unsqueeze(-1), 0.0)
        if unconditional:
            if not self.use_unconditional_branch:
                fail(
                    "model_capacity",
                    RequestRef("unconditional", "true"),
                    invariant="unconditional_branch_unavailable",
                )
            return s_init, z_init + self.uncond_transition(self.z_norm(z_init))
        s = torch.zeros_like(s_init)
        z = torch.zeros_like(z_init)
        for _ in range(num_recycles + 1):
            s = s_init + self.s_recycle(self.s_norm(s))
            z = z_init + self.z_recycle(self.z_norm(z))
            _, z = self.msa_module(
                s=None,
                z=z,
                emb=s_inputs,
                msa_tokens=feats.msa_tokens,
                msa_mask=feats.msa_mask,
                has_deletion=feats.has_deletion,
                deletion_value=feats.deletion_value,
                msa_paired=feats.msa_paired,
                token_pad_mask=feats.token_mask,
            )
            s, z = self.pairmixer_module(s, z, pair_mask=pair_mask)
        return s, z


class BioEmu2DualStreamDiffusionModule(nn.Module):
    r"""Conditioned dual-stream atom/token diffusion module."""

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
        self.readout = BioEmu2ReadoutSuperposition(
            atom_size=atom_size, single_size=diffusion_single_size, backend=backend
        )

    def compute_static_context(
        self,
        s_trunk: Tensor,
        z_trunk: Tensor,
        relative_position_encoding: Tensor,
        feats: BioEmu2Input,
    ) -> BioEmu2StaticContext:
        r"""Compute coordinate-independent pair and atom conditioning."""
        z = self.pairwise_conditioner(
            z_trunk=z_trunk,
            token_rel_pos_feats=relative_position_encoding,
        )
        atom_encoder_context = self.atom_feature_embedder.compute_static_context(
            atom_ref_pos=feats.reference_positions,
            ref_charge=feats.reference_charges,
            ref_element=feats.atomic_number,
            ref_atom_name_chars=feats.atom_name_chars,
            atom_ref_space_uid=feats.reference_space_id,
            atom_pad_mask=feats.atom_pad_mask,
            atom_to_token_ids=feats.atom_to_token,
            token_pad_mask=feats.token_mask,
            s_trunk=s_trunk,
            z=z_trunk,
        )
        return BioEmu2StaticContext(
            z=z,
            atom_encoder_context=atom_encoder_context,
            atom_mask=feats.atom_mask,
            atom_pad_mask=feats.atom_pad_mask,
            token_pad_mask=feats.token_mask,
            atom_to_token_ids=feats.atom_to_token,
            is_padded_atom=~feats.atom_pad_mask,
            token_center_atom_index=feats.token_center_atom_index,
            coords_cond=feats.coords_cond,
            is_dynamics_conditioned=feats.is_dynamics_conditioned,
            dt=feats.dt,
        )

    def denoise(
        self,
        context: BioEmu2StaticContext,
        s_inputs: Tensor,
        s_trunk: Tensor,
        r_noisy: Tensor,
        times: Tensor,
        multiplicity: int,
    ) -> dict[str, Tensor]:
        r"""Run the dynamic atom/token diffusion pass on noisy coordinates."""
        batch = context.atom_pad_mask.shape[0]
        if r_noisy.shape[0] != batch * multiplicity:
            fail(
                "value_invalid",
                RequestRef("r_noisy", str(r_noisy.shape[0])),
                expected=batch * multiplicity,
            )
        atom_mask = context.atom_mask.bool().repeat_interleave(multiplicity, 0)
        r_noisy = r_noisy.masked_fill(~atom_mask[:, :, None], 0.0)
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
            if bool(context.is_dynamics_conditioned.any()):
                coords_cond = _expand_conditioning(
                    context.coords_cond,
                    multiplicity,
                    batch,
                    name="coords_cond",
                )
                is_dynamics_conditioned = _expand_flag_conditioning(
                    context.is_dynamics_conditioned,
                    multiplicity,
                    batch,
                    name="is_dynamics_conditioned",
                )
                dt = _expand_flag_conditioning(context.dt, multiplicity, batch, name="dt")
        c, _ = self.single_conditioner(
            times=times,
            s_trunk=s_trunk.repeat_interleave(multiplicity, 0),
            s_inputs=s_inputs.repeat_interleave(multiplicity, 0),
            dt=dt,
            is_dynamics_conditioned=is_dynamics_conditioned,
        )
        _, q, _, p = self.atom_feature_embedder.apply_dynamic(
            context.atom_encoder_context,
            r=r_noisy,
            multiplicity=multiplicity,
            coords_cond=coords_cond,
            is_dynamics_conditioned=is_dynamics_conditioned,
            dt=dt,
        )
        a = self.s_trunk_to_a(s_trunk).repeat_interleave(multiplicity, 0)
        r_noisy_token = _gather_center_tokens_from_atomic(
            r_noisy,
            context.token_center_atom_index,
            context.token_pad_mask,
            multiplicity,
        )
        a = a + self.r_token_to_a(r_noisy_token)
        checkpoint = (
            self._gradient_checkpointing_func
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled()
            else None
        )
        for block in self.blocks:
            if checkpoint is not None:
                block_call = partial(block.__call__, multiplicity=multiplicity)
                a, q = cast(
                    tuple[Tensor, Tensor],
                    checkpoint(
                        block_call,
                        a,
                        context.z,
                        q,
                        p,
                        c,
                        context.atom_mask,
                        context.token_pad_mask,
                        context.atom_to_token_ids,
                        context.is_padded_atom,
                        context.token_center_atom_index,
                    ),
                )
            else:
                a, q = block(
                    a,
                    context.z,
                    q,
                    p,
                    c,
                    context.atom_mask,
                    context.token_pad_mask,
                    context.atom_to_token_ids,
                    context.is_padded_atom,
                    context.token_center_atom_index,
                    multiplicity,
                )
        r_update = self.readout(
            a=a,
            q=q,
            atom_to_token_ids=context.atom_to_token_ids,
            is_padded_atom=context.is_padded_atom,
            multiplicity=multiplicity,
        )
        return {"r_update": r_update, "token_a": a}

    def forward(
        self,
        s_inputs: Tensor,
        s_trunk: Tensor,
        z_trunk: Tensor,
        r_noisy: Tensor,
        times: Tensor,
        relative_position_encoding: Tensor,
        feats: BioEmu2Input,
        multiplicity: int = 1,
    ) -> dict[str, Tensor]:
        r"""Compute static conditioning and run one denoising pass."""
        context = self.compute_static_context(
            s_trunk=s_trunk,
            z_trunk=z_trunk,
            relative_position_encoding=relative_position_encoding,
            feats=feats,
        )
        return self.denoise(
            context=context,
            s_inputs=s_inputs,
            s_trunk=s_trunk,
            r_noisy=r_noisy,
            times=times,
            multiplicity=multiplicity,
        )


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
        r"""Return decay features for lag times."""
        times = times.reshape(-1, 1)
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
        r"""Embed lag times from a column tensor with shape ``(B, 1)``."""
        scaled_time = times / self.taus[None, :]
        envelope = torch.exp(-scaled_time)
        quality_factors = self.quality_factors.to(dtype=times.dtype)
        phase = 2 * math.pi * quality_factors[None, :, None] * scaled_time[:, None, :]
        modulated = envelope[:, None, :] * torch.stack((torch.sin(phase), torch.cos(phase)), dim=0)
        sin_features = modulated[0].transpose(1, 2).reshape(times.shape[0], -1)
        cos_features = modulated[1].transpose(1, 2).reshape(times.shape[0], -1)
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
        pair = per_token[:, :, None, :] + per_token[:, None, :, :]
        pair_mask = token_mask[:, :, None] & token_mask[:, None, :]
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
        s_trunk: Tensor,
        s_inputs: Tensor,
        dt: Tensor | None = None,
        is_dynamics_conditioned: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        r"""Condition token single representations on diffusion time and lag time."""
        s = self.single_embed(torch.cat((s_trunk, s_inputs), dim=-1))
        fourier_embed = self.fourier_embed(times)
        normed_fourier = self.fourier_norm(fourier_embed)
        fourier_to_single = self.fourier_to_single(normed_fourier)
        s = fourier_to_single.unsqueeze(1) + s
        if self.use_dt_conditioning and dt is not None and is_dynamics_conditioned is not None:
            dt_embed = self.dt_embed(dt)
            dt_to_single = self.dt_embed_to_single(dt_embed) * is_dynamics_conditioned.to(dtype=dt_embed.dtype).reshape(
                -1, 1
            )
            s = dt_to_single.unsqueeze(1) + s
        for transition in self.transitions:
            s = transition(s) + s
        return s, normed_fourier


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

    def forward(self, z_trunk: Tensor, token_rel_pos_feats: Tensor) -> Tensor:
        r"""Condition pair representations from trunk and relative-position features."""
        z = self.pairwise_initial_projection(torch.cat((z_trunk, token_rel_pos_feats), dim=-1))
        for transition in self.transitions:
            z = transition(z) + z
        return z


class BioEmu2PairMixerMsaModule(nn.Module):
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
        s: Tensor | None,
        z: Tensor,
        emb: Tensor,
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
            m = categorical_msa_projection(
                msa_tokens,
                continuous,
                weight[:, :-1],
                backend=self.backend,
            ) + F.linear(msa_paired.to(dtype=dtype).unsqueeze(-1), weight[:, -1:])
        else:
            m = categorical_msa_projection(msa_tokens, continuous, weight, backend=self.backend)
        m = m + self.single_projection(emb).unsqueeze(1)
        token_mask = token_pad_mask.unsqueeze(-1) & token_pad_mask.unsqueeze(-2)
        checkpoint = (
            self._gradient_checkpointing_func
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled()
            else None
        )
        for block in self.blocks:
            if checkpoint is not None:
                s, z, m = cast(
                    tuple[Tensor | None, Tensor, Tensor], checkpoint(block.__call__, s, z, m, token_mask, msa_mask)
                )
            else:
                s, z, m = block(s, z, m, token_mask, msa_mask)
        return s, z


class BioEmu2PairMixerModule(nn.Module):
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

    def forward(self, s: Tensor, z: Tensor, pair_mask: Tensor) -> tuple[Tensor, Tensor]:
        r"""Run every PairMixer layer in sequence."""
        checkpoint = (
            self._gradient_checkpointing_func
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled()
            else None
        )
        for block in self.blocks:
            if checkpoint is not None:
                s, z = cast(tuple[Tensor, Tensor], checkpoint(block.__call__, s, z, pair_mask))
            else:
                s, z = block(s, z, pair_mask)
        return s, z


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
        s_trunk: Tensor | None = None,
        z: Tensor | None = None,
    ) -> BioEmu2AtomEncoderStaticContext:
        r"""Embed reference atom features and construct windowed atom-pair conditioning."""
        batch, num_atoms, _ = atom_ref_pos.shape
        width, height = self.num_query_atoms, self.num_key_atoms
        if num_atoms % width:
            fail(
                "value_invalid",
                RequestRef("atom_axis", str(num_atoms)),
                invariant="divisible_by_query_window",
                window=width,
            )
        is_padded_atom = ~atom_pad_mask.bool()
        continuous = torch.cat((atom_ref_pos, ref_charge.unsqueeze(-1)), dim=-1)
        c = (
            self.atom_continuous_projection(continuous)
            + self.element_embedding(ref_element)
            + sum(embed(ref_atom_name_chars[:, :, index]) for index, embed in enumerate(self.atom_name_char_embeddings))
        )
        c = c.masked_fill(is_padded_atom.unsqueeze(-1), 0.0)
        geometry = self.windowing(atom_ref_pos, atom_ref_space_uid, atom_pad_mask)
        displacement = -geometry.distance_vectors
        inverse_distance = 1.0 / (1.0 + (displacement * displacement).sum(dim=-1, keepdim=True))
        same_space = geometry.distance_mask
        p = (
            self.atom_pair_reference_position_embedding(displacement)
            + self.atom_pair_reference_distance_embedding(inverse_distance)
            + self.atom_pair_mask_embedding(same_space)
        )
        p = p.masked_fill(~same_space.bool(), 0.0)
        q = c
        if self.structure_prediction:
            assert s_trunk is not None and z is not None
            c = c + _broadcast_tokens_to_atoms(
                self.s_to_c_trans(s_trunk),
                atom_to_token_ids=atom_to_token_ids,
                is_padded_atom=is_padded_atom,
                multiplicity=1,
                backend=self.backend,
            )
            z_to_p = _broadcast_token_pair_to_atom_window(
                self.z_to_p_trans(z),
                atom_to_token_ids=atom_to_token_ids,
                is_padded_atom=is_padded_atom,
                query_window=width,
                key_window=height,
            )
            p = p + z_to_p
        num_windows = num_atoms // width
        p = p + self.c_to_p_trans_q(c.view(batch, num_windows, width, 1, c.shape[-1]))
        p = p + self.c_to_p_trans_k(gather_key_windows(c, width, height).unsqueeze(2))
        p = p + self.p_mlp(p)
        return BioEmu2AtomEncoderStaticContext(
            q=q,
            c=c,
            p=p,
            atom_pad_mask=atom_pad_mask,
            atom_to_token_ids=atom_to_token_ids,
            token_pad_mask=token_pad_mask,
        )

    def apply_dynamic(
        self,
        context: BioEmu2AtomEncoderStaticContext,
        r: Tensor | None,
        multiplicity: int,
        coords_cond: Tensor | None = None,
        is_dynamics_conditioned: Tensor | None = None,
        dt: Tensor | None = None,
    ) -> tuple[Tensor | None, Tensor, Tensor, Tensor]:
        r"""Apply dynamic coordinates and optional conditioning to the static atom state."""
        q = context.q
        c = context.c
        p = context.p
        if self.structure_prediction:
            if r is None:
                fail("value_invalid", RequestRef("r", "missing"), invariant="coordinates_required")
            q = q.repeat_interleave(multiplicity, 0) + self.r_to_q_trans(r)
            if self.use_dynamics_conditioning and coords_cond is not None and is_dynamics_conditioned is not None:
                cond_contrib = self.cond_to_q_trans(coords_cond)
                if self.downscale_condition_contrib:
                    if dt is None:
                        fail(
                            "value_invalid",
                            RequestRef("dt", "missing"),
                            invariant="dynamics_lag_required",
                        )
                    decay = self.time_gate_embedding(dt)
                    gate = (decay * F.softplus(self.time_gate_log_weight)).sum(dim=-1, keepdim=True)
                    cond_contrib = cond_contrib * gate.unsqueeze(-1)
                mask = ~is_dynamics_conditioned.bool().reshape(-1, 1, 1)
                q = q + cond_contrib.masked_fill(mask, 0.0)
        c = c.repeat_interleave(multiplicity, 0)
        if self.use_atom_encoder:
            for block in self.atom_encoder_blocks:
                q = block(
                    q,
                    p,
                    c,
                    mask=context.atom_pad_mask,
                    multiplicity=multiplicity,
                )
        if self.use_atom_to_token_aggregation:
            a = _scatter_mean_atoms_to_tokens(
                self.atom_to_token_trans(q),
                atom_to_token_ids=context.atom_to_token_ids,
                atom_pad_mask=context.atom_pad_mask,
                token_pad_mask=context.token_pad_mask,
                multiplicity=multiplicity,
                backend=self.backend,
            )
        else:
            a = None
        return a, q, c, p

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
        s_trunk: Tensor | None = None,
        z: Tensor | None = None,
        r: Tensor | None = None,
        multiplicity: int = 1,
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
            s_trunk=s_trunk,
            z=z,
        )
        return self.apply_dynamic(
            context,
            r=r,
            multiplicity=multiplicity,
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
        s: Tensor | None,
        z: Tensor,
        m: Tensor,
        token_mask: Tensor,
        msa_mask: Tensor,
    ) -> tuple[Tensor | None, Tensor, Tensor]:
        r"""Apply MSA communication, outer-product mean, and pair updates."""
        update = self.pair_weighted_averaging(m, z, pair_mask=token_mask)
        m = m + _axiswise_dropout(self.msa_dropout, update, self.training)
        m = m + self.msa_transition(m)
        z = z + self.outer_product_mean(m, msa_mask)
        z = z + _axiswise_dropout(
            self.z_dropout,
            self.triangle_multiplication_outgoing(z, pair_mask=token_mask),
            self.training,
        )
        z = z + _axiswise_dropout(
            self.z_dropout,
            self.triangle_multiplication_incoming(z, pair_mask=token_mask),
            self.training,
        )
        z = z + self.z_transition(z)
        return s, z, m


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

    def forward(self, s: Tensor, z: Tensor, pair_mask: Tensor) -> tuple[Tensor, Tensor]:
        r"""Apply triangle multiplication and pair-transition residuals."""
        z = z + _axiswise_dropout(
            self.dropout,
            self.triangle_multiplication_outgoing(z, pair_mask=pair_mask),
            self.training,
        )
        z = z + _axiswise_dropout(
            self.dropout,
            self.triangle_multiplication_incoming(z, pair_mask=pair_mask),
            self.training,
        )
        z = z + self.transition_z(z)
        return s, z


class BioEmu2DualStreamDiffusionBlock(nn.Module):
    r"""One dual-stream diffusion block with coupled token and atom residual streams."""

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
        s: Tensor,
        z: Tensor,
        q: Tensor,
        p: Tensor,
        c: Tensor,
        atom_mask: Tensor,
        token_pad_mask: Tensor,
        atom_to_token_ids: Tensor,
        is_padded_atom: Tensor,
        token_center_atom_index: Tensor,
        multiplicity: int = 1,
    ) -> tuple[Tensor, Tensor]:
        r"""Run one dual-stream diffusion block."""
        batch = z.shape[0]
        if p.shape[0] != batch:
            fail("value_invalid", RequestRef("atom_pair_conditioning", str(p.shape[0])), expected=batch)
        if s.shape[0] != q.shape[0] or q.shape[0] != batch * multiplicity:
            fail(
                "value_invalid",
                RequestRef("s", str(s.shape[0])),
                expected=batch * multiplicity,
            )
        c_to_q = _broadcast_tokens_to_atoms(
            c,
            atom_to_token_ids=atom_to_token_ids,
            is_padded_atom=is_padded_atom,
            multiplicity=multiplicity,
            backend=self.backend,
        )
        q = self.atom_block(
            q,
            p,
            c_to_q,
            mask=atom_mask,
            multiplicity=multiplicity,
        )
        s = self.token_block(
            s,
            z,
            c,
            mask=token_pad_mask,
            multiplicity=multiplicity,
        )
        s, q = self.coupling(
            s,
            q,
            c,
            c_to_q,
            atom_to_token_ids,
            is_padded_atom,
            token_center_atom_index,
            token_pad_mask,
            multiplicity,
        )
        return s, q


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
        s: Tensor,
        q: Tensor,
        c: Tensor,
        c_to_q: Tensor,
        atom_to_token_ids: Tensor,
        is_padded_atom: Tensor,
        token_center_atom_index: Tensor,
        token_pad_mask: Tensor,
        multiplicity: int = 1,
    ) -> tuple[Tensor, Tensor]:
        r"""Apply both cross-stream coupling transitions."""
        diffusion_single_size = s.shape[-1]
        atom_size = q.shape[-1]
        alpha3_q, beta3_q, gamma3_q = torch.split(
            self.q_coupling_cond(c_to_q),
            [diffusion_single_size + atom_size, diffusion_single_size + atom_size, atom_size],
            dim=-1,
        )
        alpha3_s, beta3_s, gamma3_s = torch.split(
            self.s_coupling_cond(c),
            [diffusion_single_size + atom_size, diffusion_single_size + atom_size, diffusion_single_size],
            dim=-1,
        )
        token_to_atom = _broadcast_tokens_to_atoms(
            s,
            atom_to_token_ids=atom_to_token_ids,
            is_padded_atom=is_padded_atom,
            multiplicity=multiplicity,
            backend=self.backend,
        )
        token_to_atom = torch.cat((token_to_atom, q), dim=-1)
        token_to_atom = _ada_scale(
            self.s_to_q_mixer(self.lns_scale * _ada_ln(token_to_atom, alpha=alpha3_q, beta=beta3_q)),
            gamma3_q,
        )
        atom_to_token = _gather_center_tokens_from_atomic(
            q,
            token_center_atom_index,
            token_pad_mask,
            multiplicity,
        )
        atom_to_token = torch.cat((atom_to_token, s), dim=-1)
        atom_to_token = _ada_scale(
            self.q_to_s_mixer(self.lns_scale * _ada_ln(atom_to_token, alpha=alpha3_s, beta=beta3_s)),
            gamma3_s,
        )
        return s + atom_to_token, q + token_to_atom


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
        x: Tensor,
        pairs: Tensor,
        c: Tensor,
        mask: Tensor | None = None,
        multiplicity: int = 1,
    ) -> Tensor:
        r"""Apply conditioned attention and transition residuals."""
        attn_alpha, attn_beta, attn_gamma, mlp_alpha, mlp_beta, mlp_gamma = self.cond(c).chunk(6, dim=-1)
        h = self.attention(
            tokens=self.lns_scale * _ada_ln(x, alpha=attn_alpha, beta=attn_beta),
            pairs=pairs,
            mask=mask,
            multiplicity=multiplicity,
        )
        x = x + _ada_scale(h, attn_gamma)
        h = self.transition(self.lns_scale * _ada_ln(x, alpha=mlp_alpha, beta=mlp_beta))
        return x + _ada_scale(h, mlp_gamma)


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
        x: Tensor,
        pairs: Tensor,
        c: Tensor,
        mask: Tensor | None = None,
        multiplicity: int = 1,
    ) -> Tensor:
        r"""Delegate to the underlying windowed conditioned transformer layer."""
        return self.transformer_block(x, pairs, c, mask=mask, multiplicity=multiplicity)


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
        s: Tensor,
        z: Tensor,
        mask: Tensor,
        multiplicity: int = 1,
    ) -> Tensor:
        r"""Apply full pair-biased self-attention."""
        batch = z.shape[0]
        if s.shape[0] != batch * multiplicity:
            fail("value_invalid", RequestRef("s", str(s.shape[0])), expected=batch * multiplicity)
        query = self.single_norm(s) if self.initial_norm else s
        tokens = query.view(batch, multiplicity, s.shape[1], self.single_size)
        query_projection, key_projection, value_projection = self.projection.project_unscaled(
            tokens,
            tokens,
            tokens,
        )
        bias = project_pair_bias(
            z,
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
                biases=(bias.unsqueeze(1),),
                attention_mask=mask[:, None, :],
                scale=None,
                backend=self.backend,
            ),
        )
        head_size = self.single_size // self.num_attention_heads
        merged = output.transpose(-2, -3).contiguous().view(s.shape[0], s.shape[1], self.num_attention_heads, head_size)
        return self.projection.merge(merged, query)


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
        s: Tensor,
        z: Tensor,
        mask: Tensor,
        multiplicity: int = 1,
    ) -> Tensor:
        r"""Apply sliding-window pair-biased self-attention."""
        batch, num_windows, width, height, _ = z.shape
        if s.shape[0] != batch * multiplicity:
            fail("value_invalid", RequestRef("s", str(s.shape[0])), expected=batch * multiplicity)
        num_atoms = s.shape[1]
        if num_atoms != num_windows * width:
            fail(
                "value_invalid",
                RequestRef("s", str(num_atoms)),
                expected=num_windows * width,
            )
        query = self.single_norm(s) if self.initial_norm else s
        q_all, k_all, v_all = self.projection.project_heads(query, query, query)
        head_size = self.single_size // self.num_attention_heads
        total = batch * multiplicity
        q = (
            q_all.view(batch, multiplicity, num_windows, width, self.num_attention_heads, head_size)
            .permute(0, 1, 2, 4, 3, 5)
            .contiguous()
        )
        k_flat = k_all.reshape(total, num_atoms, self.single_size)
        v_flat = v_all.reshape(total, num_atoms, self.single_size)
        k = gather_key_windows(k_flat, width, height).view(
            total,
            num_windows,
            height,
            self.num_attention_heads,
            head_size,
        )
        v = gather_key_windows(v_flat, width, height).view(
            total,
            num_windows,
            height,
            self.num_attention_heads,
            head_size,
        )
        k = k.view(batch, multiplicity, num_windows, height, self.num_attention_heads, head_size)
        v = v.view(batch, multiplicity, num_windows, height, self.num_attention_heads, head_size)
        k = k.permute(0, 1, 2, 4, 3, 5).contiguous()
        v = v.permute(0, 1, 2, 4, 3, 5).contiguous()
        bias = project_pair_bias(
            z,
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
                q,
                k,
                v,
                biases=(bias.unsqueeze(1),),
                attention_mask=key_mask.unsqueeze(1),
                scale=None,
                backend=self.backend,
            ),
        )
        merged = (
            output.transpose(-2, -3)
            .contiguous()
            .view(batch * multiplicity, num_atoms, self.num_attention_heads, head_size)
        )
        return self.projection.merge(merged, query)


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
        multiplicity: int = 1,
    ) -> Tensor:
        r"""Apply attention with pair bias."""
        if mask is None:
            fail("value_invalid", RequestRef("mask", "missing"), invariant="attention_mask_required")
        return self.pair_bias_attn(tokens, pairs, mask, multiplicity)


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
        multiplicity: int = 1,
    ) -> Tensor:
        r"""Apply sliding-window attention to flattened atom representations."""
        return self.attention_layer(tokens, pairs, mask=mask, multiplicity=multiplicity)


class BioEmu2ReadoutSuperposition(nn.Module):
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
        a: Tensor,
        q: Tensor,
        atom_to_token_ids: Tensor,
        is_padded_atom: Tensor,
        multiplicity: int = 1,
    ) -> Tensor:
        r"""Compute per-atom coordinate updates."""
        token_hidden = _broadcast_tokens_to_atoms(
            self.s_to_hidden(a),
            atom_to_token_ids=atom_to_token_ids,
            is_padded_atom=is_padded_atom,
            multiplicity=multiplicity,
            backend=self.backend,
        )
        atom_hidden = self.q_to_hidden(q) + token_hidden
        return self.output_projection(atom_hidden)


class BioEmu2DistogramModule(nn.Module):
    r"""Project symmetric pair representations to distance-bin logits."""

    def __init__(self, pair_size: int, num_distogram_bins: int) -> None:
        super().__init__()
        self.distogram = nn.Linear(pair_size, num_distogram_bins)

    def forward(self, z: Tensor) -> Tensor:
        r"""Compute symmetric distance-bin logits from pair features."""
        return self.distogram(z + z.transpose(-2, -3))


def _relative_position_buckets(
    input: BioEmu2Input,
    *,
    max_relative_residue: int,
    max_relative_chain: int,
    dtype: torch.dtype,
) -> RelativePositionBuckets:
    r"""Build pairwise relative-position buckets shared by trunk and input embedder."""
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


def _ada_ln(x: Tensor, *, alpha: Tensor, beta: Tensor) -> Tensor:
    r"""Apply adaptive layer normalization ``LN(x) * (1 + alpha) + beta``."""
    return F.layer_norm(x, (x.shape[-1],), weight=None, bias=None) * (1 + alpha) + beta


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
    view = x[:, 0:1, :, 0:1] if columnwise else x[:, :, 0:1, 0:1]
    keep = (torch.rand_like(view) > rate) * (1.0 / (1.0 - rate))
    return keep * x


def _broadcast_token_pair_to_atom_window(
    z: Tensor,
    *,
    atom_to_token_ids: Tensor,
    is_padded_atom: Tensor,
    query_window: int,
    key_window: int,
) -> Tensor:
    r"""Broadcast token-pair features onto centred windowed atom pairs."""
    batch, num_atoms = atom_to_token_ids.shape
    if z.shape[1] != z.shape[2]:
        fail("value_invalid", RequestRef("z", str(tuple(z.shape))), invariant="square_token_pair_axes")
    if num_atoms % query_window:
        fail(
            "value_invalid",
            RequestRef("atom_axis", str(num_atoms)),
            invariant="divisible_by_query_window",
            window=query_window,
        )
    context = (key_window - query_window) // 2
    if context < 0 or (key_window - query_window) % 2:
        fail(
            "value_invalid",
            RequestRef("key_window", str(key_window)),
            invariant="valid_key_window",
        )
    num_windows = num_atoms // query_window
    out = token_pair_to_atom_window_gather(
        z,
        atom_to_token_ids.clamp_min(0),
        num_query_atoms=query_window,
        num_key_atoms=key_window,
    )
    pad_queries = is_padded_atom.bool().view(batch, num_windows, query_window)
    pad_keys = F.pad(is_padded_atom.bool(), (context, context), value=True).unfold(
        dimension=1,
        size=key_window,
        step=query_window,
    )
    out = out.masked_fill(pad_queries.view(batch, num_windows, query_window, 1, 1), 0.0)
    out = out.masked_fill(pad_keys.view(batch, num_windows, 1, key_window, 1), 0.0)
    return out


def _broadcast_tokens_to_atoms(
    per_token: Tensor,
    *,
    atom_to_token_ids: Tensor,
    is_padded_atom: Tensor,
    multiplicity: int = 1,
    backend: str = "auto",
) -> Tensor:
    r"""Broadcast token features onto atoms with multiplicity, zeroing padding atoms."""
    batch, num_atoms = atom_to_token_ids.shape
    num_tokens, width = per_token.shape[-2], per_token.shape[-1]
    if per_token.shape[0] != batch * multiplicity:
        fail(
            "value_invalid",
            RequestRef("per_token", str(per_token.shape[0])),
            expected=batch * multiplicity,
        )
    tokens = per_token.view(batch, multiplicity, num_tokens, width)
    routed = atom_to_token_ids.clamp_min(0).unsqueeze(1)
    atoms = token_to_atom_broadcast(tokens, routed, backend=backend)
    atoms = atoms.reshape(batch * multiplicity, num_atoms, width)
    mask = is_padded_atom.bool().unsqueeze(1).expand(batch, multiplicity, num_atoms)
    return atoms.masked_fill(mask.reshape(batch * multiplicity, num_atoms, 1), 0.0)


def _gather_center_tokens_from_atomic(
    atomic: Tensor,
    token_center_atom_index: Tensor,
    token_mask: Tensor,
    multiplicity: int = 1,
) -> Tensor:
    r"""Gather each token's center-atom feature, zeroing padded tokens."""
    batch, num_tokens = token_center_atom_index.shape
    num_atoms, width = atomic.shape[-2], atomic.shape[-1]
    if atomic.shape[0] != batch * multiplicity:
        fail(
            "value_invalid",
            RequestRef("atomic", str(atomic.shape[0])),
            expected=batch * multiplicity,
        )
    index = (
        token_center_atom_index.clamp_min(0)
        .view(batch, 1, num_tokens, 1)
        .expand(batch, multiplicity, num_tokens, width)
    )
    gathered = torch.gather(atomic.view(batch, multiplicity, num_atoms, width), 2, index)
    gathered = gathered.masked_fill(~token_mask.bool().view(batch, 1, num_tokens, 1), 0.0)
    return gathered.reshape(batch * multiplicity, num_tokens, width)


def _scatter_mean_atoms_to_tokens(
    per_atom: Tensor,
    *,
    atom_to_token_ids: Tensor,
    atom_pad_mask: Tensor,
    token_pad_mask: Tensor,
    multiplicity: int,
    backend: str = "auto",
) -> Tensor:
    r"""Pool per-atom features onto tokens via the shared masked mean operator."""
    batch, num_atoms = atom_to_token_ids.shape
    num_tokens, width = token_pad_mask.shape[1], per_atom.shape[-1]
    if per_atom.shape[0] != batch * multiplicity:
        fail(
            "value_invalid",
            RequestRef("per_atom", str(per_atom.shape[0])),
            expected=batch * multiplicity,
        )
    atoms = per_atom.view(batch, multiplicity, num_atoms, width)
    index = atom_to_token_ids.clamp_min(0).unsqueeze(1)
    mask = atom_pad_mask.bool().unsqueeze(1).expand(batch, multiplicity, num_atoms)
    reference = token_pad_mask.new_ones((batch, num_tokens, 1))
    pooled = atom_to_token_mean(
        atoms,
        index,
        token_reference=reference,
        atom_mask=mask,
        backend=backend,
    )
    return pooled.reshape(batch * multiplicity, num_tokens, width)


def _expand_conditioning(
    tensor: Tensor,
    multiplicity: int,
    batch: int,
    *,
    name: str,
) -> Tensor:
    r"""Expand per-system conditioning to one row per multiplicity sample."""
    if tensor.shape[0] == batch:
        return (
            tensor.unsqueeze(1)
            .expand(batch, multiplicity, *tensor.shape[1:])
            .reshape(batch * multiplicity, *tensor.shape[1:])
        )
    if tensor.shape[0] == batch * multiplicity:
        return tensor
    fail(
        "value_invalid",
        RequestRef(name, str(tensor.shape[0])),
        expected=(batch, batch * multiplicity),
    )


def _expand_flag_conditioning(
    tensor: Tensor,
    multiplicity: int,
    batch: int,
    *,
    name: str,
) -> Tensor:
    r"""Normalize per-system flags or lag values to shape ``(B * M, 1)``."""
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(-1)
    if tensor.ndim != 2:
        fail("value_invalid", RequestRef(name, str(tuple(tensor.shape))), expected=(batch, 1))
    if tensor.shape[0] == batch:
        if tensor.shape[1] == 1:
            return tensor.expand(batch, multiplicity).reshape(batch * multiplicity, 1)
        if tensor.shape[1] == multiplicity:
            return tensor.reshape(batch * multiplicity, 1)
        fail(
            "value_invalid",
            RequestRef(name, str(tuple(tensor.shape))),
            expected=(batch, 1),
        )
    if tensor.shape[0] == batch * multiplicity:
        if tensor.shape[1] != 1:
            fail("value_invalid", RequestRef(name, str(tuple(tensor.shape))), expected=(batch * multiplicity, 1))
        return tensor
    fail(
        "value_invalid",
        RequestRef(name, str(tuple(tensor.shape))),
        expected=(batch, batch * multiplicity),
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
    count: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator | None,
) -> Tensor:
    r"""Draw scalar-first quaternions with a nonnegative scalar component."""
    quaternions = draw_normal(
        (count, 4),
        device=device,
        dtype=dtype,
        generator=generator,
    )
    squared_norm = (quaternions * quaternions).sum(dim=1)
    return quaternions / torch.copysign(torch.sqrt(squared_norm), quaternions[:, 0])[:, None]


def _random_augmentation(
    count: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator | None,
) -> tuple[Tensor, Tensor]:
    r"""Generate random rotations and translations for EDM coordinate augmentation."""
    rotations = quaternion_to_matrix(_random_quaternions(count, device=device, dtype=dtype, generator=generator))
    translations = draw_normal(
        (count, 1, 3),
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
    coords: Tensor,
    rotation: Tensor,
    translation: Tensor,
    atom_mask: Tensor,
) -> Tensor:
    r"""Center, rotate, and translate coordinates using non-padding atoms."""
    mask = atom_mask[..., None].to(dtype=coords.dtype)
    centered = coords - (coords * mask).sum(dim=-2, keepdim=True) / mask.sum(dim=-2, keepdim=True)
    return torch.einsum("...md,...ds->...ms", centered, rotation) + translation


@dataclass(eq=False)
class BioEmu2Input:
    r"""
    Canonical prepared features for BioEmu2.

    All token and MSA class axes use the 72 classes of
    [`TOKENS`][ofoldx.data.tokenization.TOKENS].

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
    token_bonds: Tensor
    msa_tokens: Tensor
    msa_mask: Tensor
    has_deletion: Tensor
    deletion_value: Tensor
    msa_paired: Tensor
    msa_profile: Tensor
    deletion_mean: Tensor
    contact_conditioning: Tensor
    contact_threshold: Tensor
    method_feature: Tensor
    pocket_feature: Tensor | None = None
    coords_cond: Tensor | None = None
    is_dynamics_conditioned: Tensor | None = None
    dt: Tensor | None = None
    system_id: str = ""

    def replace(self, **changes: Any) -> BioEmu2Input:
        r"""Return a copy with selected fields replaced."""
        return replace(self, **changes)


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
