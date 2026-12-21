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

r"""PyTorch BioEmu model."""

from __future__ import annotations

import abc
import math
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any, NotRequired, TypeAlias, cast

import numpy as np
import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from tensordict import tensorclass
from torch import Tensor, nn

from ...data.tokenization import TOKENS
from ...errors import RequestRef, fail
from ...functions.batch import repeat_batch, unflatten_batch
from ...functions.diffusion import draw_normal, draw_normal_like, so3_exp_map
from ...functions.feedforward import dropout as apply_dropout
from ...modules.normalization import LayerNorm
from ..base import Model
from ..tensors import TensorCollection
from .config import BioEmuConfig


class BioEmuModel(Model):
    r"""
    Generate equilibrium protein backbone ensembles with BioEmu.

    ``forward`` accepts [`BioEmuInput`][] and returns [`BioEmuScoreOutput`][].
    ``denoise`` runs reverse diffusion and can retain gradients at selected DPM steps.
    ``sample`` returns [`BioEmuSamplingOutput`][].
    [`BioEmuPipeline`][ofoldx.models.bioemu.BioEmuPipeline] prepares inputs and
    decodes sampling tensors into public results.

    Args:
        config: Complete architecture, corruption-process, sampler, and embedding
            configuration.

    Notes:
        The default sampler is the unsteered second-order DPM-Solver with 50 steps and zero
        inter-step noise. Residue-type node labels and optional learned residue and
        residue-pair embeddings use the 72 canonical token classes of
        ``ofoldx.data.tokenization.TOKENS``.

        The model uses batch-first tensor inputs and outputs. Dense ``Tensor`` batches have leading
        batch axis ``B`` with residue axis ``L``; variable-length batches use ``danling.tensors.NestedTensor``
        fields with exact per-protein lengths. Sampling returns dense ``(B, S, L, 3)`` frames or a
        batch-leading ``NestedTensor`` of per-protein ``(S, L_i, 3)`` elements.

    Examples:
        >>> import torch
        >>> from ofoldx.models.bioemu import BioEmuConfig, BioEmuModel
        >>> with torch.device("meta"):
        ...     model = BioEmuModel(BioEmuConfig())
        >>> model.training
        True
    """

    config_class = BioEmuConfig
    config: BioEmuConfig

    def __init__(self, config: BioEmuConfig | None = None) -> None:
        config = self.config_class() if config is None else config
        config.validate()
        super().__init__(config)
        score = config.score_model
        self.score_module = BioEmuScoreModule(
            hidden_size=score.hidden_size,
            pair_size=score.pair_size,
            num_blocks=score.num_blocks,
            num_attention_heads=score.num_attention_heads,
            intermediate_size=score.intermediate_size,
            num_relative_position_buckets=score.num_relative_position_buckets,
            max_relative_position_distance=score.max_relative_position_distance,
            dropout=score.dropout,
            extra_residue_embeds=score.extra_residue_embeds,
            single_embedding_dim=config.embedding.single_dim,
            pair_embedding_dim=config.embedding.pair_dim,
        )
        self._sde_cache: dict[str, dict[str, _Sde]] = {}
        self.post_init()

    def initialize_parameters(self) -> None:
        r"""Initialize custom attention and residue-embedding parameters; standard layers keep PyTorch defaults."""
        if any(parameter.is_meta for parameter in self.parameters()):
            return
        with torch.no_grad():
            for module in self.modules():
                if isinstance(module, BioEmuInvariantPointAttention):
                    nn.init.uniform_(module.learned_point_weight, 0.0, 1.0)
                elif isinstance(module, BioEmuEncoderBlock) and module.extra_residue_embeds:
                    nn.init.zeros_(module.single_residue_scale)
                    nn.init.zeros_(module.pair_residue_scale)

    def forward(
        self,
        input: BioEmuInput,
        t: Tensor | None = None,
        *,
        target: BioEmuStructureTarget | None = None,
        min_time: float | None = None,
        generator: torch.Generator | None = None,
    ) -> BioEmuScoreOutput:
        r"""
        Predict the scaled translation and inverse-rotation score fields.

        When ``target`` is omitted, ``t`` is required and this performs direct score evaluation
        for inference. When ``target`` is supplied, diffusion times are sampled from
        ``U(eps_t, 1.0)`` when ``t`` is omitted, clean backbone frames are corrupted with
        BioEmu's cosine VP-SDE and IGSO(3) SO(3) SDE, and the returned
        [`BioEmuScoreOutput`][] carries the corresponding denoising score-matching targets.

        Args:
            input: Prepared batched dense or nested features.
            t: Diffusion times with shape ``(batch_size,)`` or a single time. Optional when
                ``target`` is supplied.
            target: Optional clean backbone frame targets in BioEmu's nanometer unit.
            min_time: Optional lower bound ``eps_t`` for uniform time sampling when ``target``
                is supplied and ``t`` is omitted. Defaults to ``config.sdes.node_orientations.min_time``.
            generator: Optional PyTorch generator for time sampling and SDE corruption.

        Returns:
            Canonical score outputs matching the input's dense or nested batch layout.
        """
        parameter = next(self.parameters(), None)
        features = self._prepare_input(input, parameter)
        batch_size = _tensor_batch_size(features.single_embeds)
        if target is None:
            if t is None:
                fail("value_invalid", RequestRef("t", "None"), expected="diffusion time when target is omitted")
            pos, node_orientations = _default_frame_state(features)
            pos_score, orientation_score = self._score_batch(features, pos, node_orientations, t)
            return BioEmuScoreOutput(
                pos=pos_score,
                node_orientations=orientation_score,
                batch_size=[batch_size],
            )
        device = features.single_embeds.device
        work_dtype = features.single_embeds.dtype
        target_batch = target.to(device=device, non_blocking=device.type == "cuda")  # type: ignore[attr-defined]
        sdes = self._sdes_for_device(device, parameter)
        pos_sde = cast(_CosineVpSde, sdes["pos"])
        so3_sde = cast(_So3Sde, sdes["node_orientations"])
        if t is None:
            eps_t = float(self.config.sdes.node_orientations.min_time) if min_time is None else float(min_time)
            if not 0.0 < eps_t < 1.0:
                fail("value_invalid", RequestRef("min_time", str(eps_t)), expected="(0, 1)")
            rand_device = device if generator is None else generator.device
            u = torch.rand((batch_size,), device=rand_device, dtype=work_dtype, generator=generator).to(device)
            time = eps_t + (1.0 - eps_t) * u
        else:
            time = _expand_time(t.to(device=device, dtype=work_dtype), batch_size)
        valid_mask = _combine_residue_masks(features.residue_mask, target_batch.residue_mask)
        clean_pos = _center_frame_positions(target_batch.pos.to(dtype=work_dtype), valid_mask)
        clean_rot = target_batch.node_orientations.to(dtype=work_dtype)
        with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
            pos_mean, pos_std = pos_sde.marginal_prob(clean_pos, time)
            pos_noise = draw_normal_like(clean_pos, generator)
            noisy_pos = pos_mean + pos_std * pos_noise
            target_pos = -pos_noise
            noisy_rot, rot_score_true, rot_scaling = _sample_marginal_with_rotvec(
                so3_sde, clean_rot, time, generator=generator
            )
            target_rot = rot_score_true / rot_scaling
        _, pos_std_scalar = pos_sde.mean_coeff_and_std(
            torch.ones((batch_size, 1), device=device, dtype=work_dtype),
            time,
        )
        pos_score, orientation_score = self._score_batch(features, noisy_pos, noisy_rot, time)
        return BioEmuScoreOutput(
            pos=pos_score,
            node_orientations=orientation_score,
            target_pos=target_pos,
            target_node_orientations=target_rot,
            time=time,
            pos_std=pos_std_scalar.reshape(batch_size),
            orientation_score_scaling=rot_scaling,
            residue_mask=valid_mask,
            batch_size=[batch_size],
        )

    def denoise(
        self,
        input: BioEmuInput,
        *,
        batch_size: int,
        sampler: str | None = None,
        num_sampling_steps: int | None = None,
        noise_scale: float | None = None,
        max_time: float | None = None,
        min_time: float | None = None,
        record_grad_steps: set[int] | None = None,
        trajectory_callback: Callable[[float, BioEmuSamplingOutput], None] | None = None,
        generator: torch.Generator | None = None,
    ) -> BioEmuSamplingOutput:
        r"""
        Run reverse diffusion for a repeated context batch.

        Args:
            input: Prepared batched dense or nested features.
            batch_size: Number of replicas generated for every input protein in this denoising batch.
            sampler: Optional override ``"dpm"`` or ``"heun"``; defaults to configuration.
            num_sampling_steps: Optional number of reverse steps overriding the sampler default.
            noise_scale: Optional stochasticity override.
            max_time: Optional upper integration time override.
            min_time: Optional lower integration time override.
            record_grad_steps: Optional DPM step indices whose score evaluations retain gradients;
                defaults to none. Only the ``dpm`` sampler supports gradient recording.
            trajectory_callback: Optional callback receiving ``(time, output)`` after each recorded
                step, where ``output`` is a canonical sampling output with one sample axis per input.
            generator: Optional PyTorch generator for all stochastic draws.

        Returns:
            The denoised frames with a sample axis of size ``batch_size`` for every input protein.
        """
        if batch_size < 1:
            fail("value_invalid", RequestRef("batch_size", str(batch_size)), expected=">= 1")
        parameter = next(self.parameters(), None)
        features = self._prepare_input(input, parameter)
        reference = features.single_embeds
        batch_count = _tensor_batch_size(reference)
        expanded = _repeat_bioemu_input(features, batch_size)
        device = expanded.single_embeds.device
        sdes = self._sdes_for_device(device, parameter)
        public_callback: Callable[[float, _SamplerState], None] | None = None
        if trajectory_callback is not None:

            def adapted_callback(time: float, state: _SamplerState) -> None:
                trajectory_callback(
                    float(time),
                    self._pack_state(state, batch_count=batch_count, count=batch_size),
                )

            public_callback = adapted_callback

        state = self._run_sampler(
            sdes,
            expanded,
            sampler=sampler,
            num_sampling_steps=num_sampling_steps,
            noise_scale=noise_scale,
            max_time=max_time,
            min_time=min_time,
            record_grad_steps=record_grad_steps,
            generator=generator,
            trajectory_callback=public_callback,
        )
        return self._pack_state(state, batch_count=batch_count, count=batch_size)

    @torch.no_grad()
    def sample(
        self,
        input: BioEmuInput,
        *,
        num_samples: int = 1,
        sampler: str | None = None,
        num_sampling_steps: int | None = None,
        noise_scale: float | None = None,
        return_trajectory: bool | None = None,
        trajectory_stride: int | None = None,
        generator: torch.Generator | None = None,
    ) -> BioEmuSamplingOutput:
        r"""
        Sample conformational ensembles for a batch of prepared protein sequences.

        Sampling applies the configured score-network dropout even in evaluation mode, as in BioEmu.
        Samples are generated in chunks sized by the configured
        ``sampling.reference_batch_size`` and ``sampling.reference_length`` values with the
        quadratic length scaling ``max(1, int(reference_batch_size * (reference_length / L)**2))``
        capped by ``num_samples``. Here ``L`` is the residue length of the input, or the maximum
        residue length in a ragged batch. Observations are returned on CPU with frame translations
        in nanometers and rotation matrices with shapes ``(B, num_samples, L, 3)`` and
        ``(B, num_samples, L, 3, 3)`` for dense inputs, or batch-leading ``NestedTensor`` elements
        ``(num_samples, L_i, 3)`` and ``(num_samples, L_i, 3, 3)`` for ragged inputs.

        Args:
            input: Prepared batched dense or nested features.
            num_samples: Number of independent conformations to generate per input protein.
            sampler: Optional sampler override.
            num_sampling_steps: Optional reverse-step override.
            noise_scale: Optional noise-scale override.
            return_trajectory: Whether to return stacked denoising states.
            trajectory_stride: Stride for trajectory snapshots.
            generator: Optional PyTorch generator for all stochastic draws.

        Returns:
            Canonical tensor-only ensemble frames and optional trajectory.
        """
        if num_samples < 1:
            fail("value_invalid", RequestRef("num_samples", str(num_samples)))
        sampling_config = self.config.sampling
        record = sampling_config.return_trajectory if return_trajectory is None else bool(return_trajectory)
        stride = sampling_config.trajectory_stride if trajectory_stride is None else trajectory_stride
        if trajectory_stride is not None and stride < 1:
            fail("value_invalid", RequestRef("trajectory_stride", str(stride)))
        parameter = next(self.parameters(), None)
        features = self._prepare_input(input, parameter)
        batch_count = _tensor_batch_size(features.single_embeds)
        batch_size = sampling_config.batch_size(features.num_residues, num_samples)
        device = features.single_embeds.device
        sdes = self._sdes_for_device(device, parameter)
        position_chunks: list[Tensor] = []
        node_orientation_chunks: list[Tensor] = []
        trajectory_times: list[float] | None = None
        trajectory_pos: list[Tensor] = []
        trajectory_node_orientations: list[Tensor] = []
        for start in range(0, num_samples, batch_size):
            count = min(batch_size, num_samples - start)
            expanded = _repeat_bioemu_input(features, count)
            snapshots: list[tuple[float, Tensor, Tensor]] = []

            def callback(
                time: float,
                state: _SamplerState,
                *,
                _snapshots: list[tuple[float, Tensor, Tensor]] = snapshots,
            ) -> None:
                if not record:
                    return
                _snapshots.append(
                    (
                        float(time),
                        state.pos.detach().clone(),
                        state.node_orientations.detach().clone(),
                    )
                )

            final_state = self._run_sampler(
                sdes,
                expanded,
                sampler=sampler,
                num_sampling_steps=num_sampling_steps,
                noise_scale=noise_scale,
                max_time=None,
                min_time=None,
                generator=generator,
                trajectory_callback=callback if record else None,
            )
            position_chunks.append(unflatten_batch(final_state.pos, (batch_count, count)))
            node_orientation_chunks.append(unflatten_batch(final_state.node_orientations, (batch_count, count)))
            if record and snapshots:
                selected = snapshots[::stride] if stride > 1 else snapshots
                if stride > 1 and selected[-1] is not snapshots[-1]:
                    selected.append(snapshots[-1])
                if trajectory_times is None:
                    trajectory_times = [entry[0] for entry in selected]
                trajectory_pos.append(
                    torch.stack(
                        [unflatten_batch(entry[1], (batch_count, count)) for entry in selected],
                        dim=2,
                    )
                )
                trajectory_node_orientations.append(
                    torch.stack(
                        [unflatten_batch(entry[2], (batch_count, count)) for entry in selected],
                        dim=2,
                    )
                )
        pos = torch.cat(position_chunks, dim=1).detach().cpu()
        node_orientations = torch.cat(node_orientation_chunks, dim=1).detach().cpu()
        trajectory = None
        if record and trajectory_times is not None and trajectory_pos:
            time_values = torch.tensor(trajectory_times, dtype=pos.dtype)
            time_values = time_values.unsqueeze(0).expand(batch_count, -1).contiguous()
            trajectory = BioEmuTrajectory(
                times=time_values,
                pos=torch.cat(trajectory_pos, dim=1).detach().cpu(),
                node_orientations=torch.cat(trajectory_node_orientations, dim=1).detach().cpu(),
                batch_size=[batch_count],
            )
        output_kwargs: dict[str, Any] = {
            "pos": pos,
            "node_orientations": node_orientations,
            "batch_size": [batch_count],
        }
        if trajectory is not None:
            output_kwargs["trajectory"] = trajectory
        return BioEmuSamplingOutput(**cast(Any, output_kwargs))

    def _apply(self, fn: Callable[[Tensor], Tensor], recurse: bool = True) -> BioEmuModel:
        before = {(tensor.device, tensor.dtype) for tensor in (*self.parameters(), *self.buffers())}
        result = super()._apply(fn, recurse)
        after = {(tensor.device, tensor.dtype) for tensor in (*result.parameters(), *result.buffers())}
        cache = getattr(result, "_sde_cache", None)
        if cache is not None and before != after:
            cache.clear()
        return result

    def _prepare_input(self, input: BioEmuInput, parameter: Tensor | None) -> BioEmuInput:
        r"""Move one BioEmu batch to the model device."""
        device = parameter.device if parameter is not None else input.single_embeds.device
        return input.to(device=device, non_blocking=device.type == "cuda")  # type: ignore[attr-defined]

    def _score_batch(
        self,
        batch: BioEmuInput,
        pos: Tensor,
        node_orientations: Tensor,
        t: Tensor,
        *,
        dropout: Callable[[Tensor], Tensor] | None = None,
    ) -> tuple[Tensor, Tensor]:
        r"""Evaluate the score module over a native dense or nested batch and frame state."""
        time = _expand_time(t, _tensor_batch_size(batch.single_embeds)) * 1000.0
        return self.score_module(
            translations=pos,
            node_orientations=node_orientations.transpose(-1, -2),
            t=time,
            single=batch.single_embeds,
            pair=batch.pair_embeds,
            node_labels=batch.node_labels,
            exist_mask=_existing_mask(batch.residue_mask),
            residue_mask=batch.residue_mask,
            pos_is_known=batch.pos_is_known,
            dropout=dropout,
        )

    def _pack_state(
        self,
        state: _SamplerState,
        *,
        batch_count: int,
        count: int,
    ) -> BioEmuSamplingOutput:
        r"""Group repeated sampler state into canonical dense or nested sample output."""
        return BioEmuSamplingOutput(
            **cast(
                Any,
                {
                    "pos": unflatten_batch(state.pos, (batch_count, count)),
                    "node_orientations": unflatten_batch(state.node_orientations, (batch_count, count)),
                    "batch_size": [batch_count],
                },
            )
        )

    def _run_sampler(
        self,
        sdes: Mapping[str, _Sde],
        batch: BioEmuInput,
        *,
        sampler: str | None,
        num_sampling_steps: int | None,
        noise_scale: float | None,
        max_time: float | None,
        min_time: float | None,
        trajectory_callback: Callable[[float, _SamplerState], None] | None,
        record_grad_steps: set[int] | None = None,
        generator: torch.Generator | None,
    ) -> _SamplerState:
        r"""Run the configured reverse sampler on one already repeated dense or nested feature batch."""
        denoiser_config = self.config.denoiser
        selected = denoiser_config.sampler if sampler is None else sampler
        device = batch.single_embeds.device
        if selected == "dpm":
            dpm_config = denoiser_config.dpm
            steps = dpm_config.num_steps if num_sampling_steps is None else num_sampling_steps
            effective_noise = dpm_config.noise_scale if noise_scale is None else noise_scale
            effective_min = dpm_config.min_time if min_time is None else min_time
            effective_max = dpm_config.max_time if max_time is None else max_time
            if steps < 2:
                fail("value_invalid", RequestRef("num_sampling_steps", str(steps)), expected=">= 2")
            if not 0.0 <= effective_min < effective_max < 1.0:
                fail(
                    "value_invalid",
                    RequestRef("denoiser.dpm", f"min_time={effective_min}, max_time={effective_max}"),
                    expected="0 <= min_time < max_time < 1",
                )
            if not effective_noise >= 0.0:
                fail("value_invalid", RequestRef("noise_scale", str(effective_noise)), expected=">= 0")
            return _dpm_solver(
                sdes,
                batch,
                num_steps=steps,
                score_model=self,
                max_time=effective_max,
                min_time=effective_min,
                device=device,
                noise_scale=effective_noise,
                record_grad_steps=record_grad_steps,
                generator=generator,
                trajectory_callback=trajectory_callback,
            )
        if selected == "heun":
            if record_grad_steps:
                fail(
                    "value_invalid",
                    RequestRef("record_grad_steps", str(record_grad_steps)),
                    expected="dpm sampler for gradient recording",
                )
            heun_config = denoiser_config.heun
            steps = heun_config.num_steps if num_sampling_steps is None else num_sampling_steps
            effective_noise = heun_config.noise_scale if noise_scale is None else noise_scale
            effective_min = heun_config.min_time if min_time is None else min_time
            effective_max = heun_config.max_time if max_time is None else max_time
            if steps < 2:
                fail("value_invalid", RequestRef("num_sampling_steps", str(steps)), expected=">= 2")
            if not 0.0 <= effective_min < effective_max <= 1.0:
                fail(
                    "value_invalid",
                    RequestRef("denoiser.heun", f"min_time={effective_min}, max_time={effective_max}"),
                    expected="0 <= min_time < max_time <= 1",
                )
            if not effective_noise >= 0.0:
                fail("value_invalid", RequestRef("noise_scale", str(effective_noise)), expected=">= 0")
            return _heun_denoiser(
                sdes=sdes,
                num_steps=steps,
                min_time=effective_min,
                max_time=effective_max,
                device=device,
                batch=batch,
                score_model=self,
                noise_scale=effective_noise,
                generator=generator,
                trajectory_callback=trajectory_callback,
            )
        fail("value_invalid", RequestRef("sampler", str(selected)), expected=("dpm", "heun"))

    def _sdes_for_device(self, device: torch.device, parameter: Tensor | None = None) -> dict[str, _Sde]:
        r"""Return cached corruption processes placed on ``device``."""
        if parameter is not None:
            dtype = parameter.dtype
        else:
            first_parameter = next(self.parameters(), None)
            dtype = first_parameter.dtype if first_parameter is not None else torch.get_default_dtype()
        return self._build_sdes(device, dtype)

    def _build_sdes(self, device: torch.device, dtype: torch.dtype) -> dict[str, _Sde]:
        cache_key = f"{device}:{dtype}"
        cached = self._sde_cache.get(cache_key)
        if cached is not None:
            so3_sde = cast(_So3Sde, cached["node_orientations"])
            if so3_sde.sigma_grid.device == device and so3_sde.sigma_grid.dtype == dtype:
                return cached
            self._sde_cache.clear()
        with torch.inference_mode(False):
            so3_config = self.config.sdes.node_orientations
            so3_sde = _DiGSo3Sde(
                min_time=so3_config.min_time,
                num_noise_levels=so3_config.num_noise_levels,
                num_angle_bins=so3_config.num_angle_bins,
                angle_grid_exponent=so3_config.angle_grid_exponent,
                max_fourier_degree=so3_config.max_fourier_degree,
                min_noise_std=so3_config.min_noise_std,
                max_noise_std=so3_config.max_noise_std,
                tolerance=so3_config.tolerance,
                cache_dir=so3_config.cache_dir,
                overwrite_cache=so3_config.overwrite_cache,
                lazy=True,
            ).to(device=device, dtype=dtype)
            sdes: dict[str, _Sde] = {
                "node_orientations": so3_sde,
                "pos": _CosineVpSde(cosine_offset=self.config.sdes.pos.cosine_offset),
            }
        self._sde_cache[cache_key] = sdes
        return sdes


class BioEmuScoreModule(nn.Module):
    r"""
    Conditional score module over backbone frame translations and inverse rotations.

    Output translations are invariant to global pose rotations after the module's internal
    frame transform and are returned in the input frame; inverse rotation vectors are invariant.
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        pair_size: int,
        num_blocks: int,
        num_attention_heads: int,
        intermediate_size: int,
        num_relative_position_buckets: int,
        max_relative_position_distance: int,
        dropout: float,
        extra_residue_embeds: bool,
        single_embedding_dim: int,
        pair_embedding_dim: int,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.single_embedding_dim = single_embedding_dim
        self.pair_embedding_dim = pair_embedding_dim
        self.single_norm = LayerNorm(single_embedding_dim)
        self.single_projection = nn.Linear(single_embedding_dim, hidden_size, bias=False)
        self.time_embedding = BioEmuSinusoidalTimeEmbedding(embedding_size=hidden_size)
        self.pair_norm = LayerNorm(pair_embedding_dim)
        self.pair_projection = nn.Linear(pair_embedding_dim, pair_size, bias=False)
        self.relative_position_bias = BioEmuRelativePositionBias(
            num_relative_position_buckets=num_relative_position_buckets,
            max_relative_position_distance=max_relative_position_distance,
            output_size=pair_size,
        )
        self.structure_module = BioEmuStructureModule(
            hidden_size=hidden_size,
            pair_size=pair_size,
            num_blocks=num_blocks,
            num_attention_heads=num_attention_heads,
            intermediate_size=intermediate_size,
            dropout=dropout,
            extra_residue_embeds=extra_residue_embeds,
        )

    def forward(
        self,
        translations: Tensor,
        node_orientations: Tensor,
        t: Tensor,
        *,
        single: Tensor,
        pair: Tensor,
        node_labels: Tensor,
        exist_mask: Tensor,
        residue_mask: Tensor,
        pos_is_known: Tensor | None,
        dropout: Callable[[Tensor], Tensor] | None = None,
    ) -> tuple[Tensor, Tensor]:
        r"""Predict translation and inverse-rotation scores for a native dense or nested batch."""
        valid_mask = exist_mask.bool() & residue_mask.bool()
        if pos_is_known is not None:
            valid_mask = valid_mask & pos_is_known.bool()
        filled_mask = (~valid_mask) & valid_mask.any(dim=-1, keepdim=True)

        single = self.single_projection(self.single_norm(single))
        single = single + self.time_embedding(t).to(dtype=single.dtype).unsqueeze(-2)
        pair = self.pair_projection(self.pair_norm(pair))
        positions = torch.cumsum(torch.ones_like(node_labels, dtype=torch.long), dim=-1) - 1
        relative_positions = positions.unsqueeze(-1) - positions.unsqueeze(-2)
        pair = pair + self.relative_position_bias(relative_positions)
        bias = filled_mask.to(dtype=single.dtype).masked_fill(filled_mask, float("-inf"))
        bias = bias.unsqueeze(-2).unsqueeze(-2)

        translation_score, rotation_score = self.structure_module(
            translations,
            node_orientations,
            single,
            pair,
            bias,
            node_labels=node_labels,
            exist_mask=exist_mask,
            dropout=dropout,
        )
        translation_score = torch.matmul(
            node_orientations.transpose(-1, -2),
            translation_score.unsqueeze(-1),
        ).squeeze(-1)
        return translation_score, rotation_score


class BioEmuStructureModule(nn.Module):
    r"""Invariant encoder and diffusion head predicting frame translation and rotation updates."""

    def __init__(
        self,
        *,
        hidden_size: int,
        pair_size: int,
        num_blocks: int,
        num_attention_heads: int,
        intermediate_size: int,
        dropout: float,
        extra_residue_embeds: bool,
    ) -> None:
        super().__init__()
        self.encoder = BioEmuEncoder(
            hidden_size=hidden_size,
            pair_size=pair_size,
            num_blocks=num_blocks,
            num_attention_heads=num_attention_heads,
            intermediate_size=intermediate_size,
            dropout=dropout,
            extra_residue_embeds=extra_residue_embeds,
        )
        self.diffusion_head = BioEmuDiffusionHead(hidden_size=hidden_size)

    def forward(
        self,
        translations: Tensor,
        node_orientations: Tensor,
        single: Tensor,
        pair: Tensor,
        bias: Tensor,
        *,
        node_labels: Tensor,
        exist_mask: Tensor,
        dropout: Callable[[Tensor], Tensor] | None = None,
    ) -> tuple[Tensor, Tensor]:
        r"""Predict translation and inverse-rotation updates for residue frames."""
        single = self.encoder(
            single,
            pair,
            translations,
            node_orientations,
            bias,
            node_labels,
            exist_mask,
            dropout=dropout,
        )
        return self.diffusion_head(single)


class BioEmuSinusoidalTimeEmbedding(nn.Module):
    r"""Sinusoidal embedding for a scalar diffusion time."""

    def __init__(
        self,
        embedding_size: int,
        max_period: int = 10000,
        min_input: float = 0.0,
        max_input: float = 1000.0,
    ) -> None:
        super().__init__()
        self.embedding_size = embedding_size
        self.half_embedding_size = self.embedding_size // 2
        self.min_input = min_input
        self.max_input = max_input
        self.embedding_factor = -math.log(max_period) / (self.half_embedding_size - 1)

    def forward(self, time: Tensor) -> Tensor:
        r"""Embed scalar diffusion times with sinusoidal features."""
        scaled = (time - self.min_input) * 1000.0 / (self.max_input - self.min_input)
        frequencies = torch.exp(
            torch.arange(self.half_embedding_size, device=time.device, dtype=time.dtype) * self.embedding_factor
        )
        angles = scaled[:, None] * frequencies[None, :]
        return torch.cat((angles.sin(), angles.cos()), dim=-1)


class BioEmuRelativePositionBias(nn.Module):
    r"""Learnable pair bias over bucketed relative sequence positions."""

    def __init__(
        self, num_relative_position_buckets: int, max_relative_position_distance: int, output_size: int
    ) -> None:
        super().__init__()
        self.num_relative_position_buckets = num_relative_position_buckets
        self.max_relative_position_distance = max_relative_position_distance
        self.embedding = nn.Embedding(self.num_relative_position_buckets, output_size)

    def forward(self, relative_position: Tensor) -> Tensor:
        r"""Embed the bucketed relative sequence positions."""
        buckets = self._relative_position_bucket(
            relative_position,
            num_relative_position_buckets=self.num_relative_position_buckets,
            max_relative_position_distance=self.max_relative_position_distance,
        )
        return self.embedding(buckets)

    @staticmethod
    def _relative_position_bucket(
        relative_position: Tensor,
        num_relative_position_buckets: int,
        max_relative_position_distance: int,
    ) -> Tensor:
        num_relative_position_buckets //= 2
        ret = (relative_position < 0).to(relative_position) * num_relative_position_buckets
        relative_position = torch.abs(relative_position)
        max_exact = num_relative_position_buckets // 2
        is_small = relative_position < max_exact
        val_if_large = (
            max_exact
            + (
                torch.log(relative_position / max_exact)
                / math.log(max_relative_position_distance / max_exact)
                * (num_relative_position_buckets - max_exact)
            ).long()
        )
        val_if_large = val_if_large.clamp(max=num_relative_position_buckets - 1)
        ret += torch.where(is_small, relative_position, val_if_large)
        return ret


class BioEmuEncoder(nn.Module):
    r"""Stack of invariant point attention encoder layers."""

    _gradient_checkpointing_func: Callable[..., Tensor]

    def __init__(
        self,
        *,
        hidden_size: int,
        pair_size: int,
        num_blocks: int,
        num_attention_heads: int,
        intermediate_size: int,
        dropout: float,
        extra_residue_embeds: bool,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            BioEmuEncoderBlock(
                hidden_size=hidden_size,
                pair_size=pair_size,
                num_attention_heads=num_attention_heads,
                intermediate_size=intermediate_size,
                dropout=dropout,
                extra_residue_embeds=extra_residue_embeds,
            )
            for _ in range(num_blocks)
        )
        self.gradient_checkpointing = False

    def forward(
        self,
        single: Tensor,
        pair: Tensor,
        translations: Tensor,
        node_orientations: Tensor,
        bias: Tensor,
        node_labels: Tensor,
        exist_mask: Tensor,
        dropout: Callable[[Tensor], Tensor] | None = None,
    ) -> Tensor:
        r"""Refine the single representation through the invariant point attention blocks."""
        checkpointing = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        for block in self.blocks:
            if checkpointing:
                single = self._gradient_checkpointing_func(
                    block.__call__,
                    single,
                    pair,
                    translations,
                    node_orientations,
                    bias,
                    node_labels,
                    exist_mask,
                    dropout,
                )
            else:
                single = block(
                    single,
                    pair,
                    translations,
                    node_orientations,
                    bias,
                    node_labels=node_labels,
                    exist_mask=exist_mask,
                    dropout=dropout,
                )
        return single


class BioEmuEncoderBlock(nn.Module):
    r"""Pre-norm invariant point attention layer followed by a feed-forward block."""

    def __init__(
        self,
        *,
        hidden_size: int,
        pair_size: int,
        num_attention_heads: int,
        intermediate_size: int,
        dropout: float,
        extra_residue_embeds: bool,
    ) -> None:
        super().__init__()
        self.extra_residue_embeds = extra_residue_embeds
        if self.extra_residue_embeds:
            num_tokens = len(TOKENS)
            self.single_residue_multiplier = nn.Embedding(num_tokens, hidden_size)
            self.single_residue_bias = nn.Embedding(num_tokens, hidden_size)
            self.pair_residue_multiplier = nn.Embedding(num_tokens * num_tokens, pair_size)
            self.pair_residue_bias = nn.Embedding(num_tokens * num_tokens, pair_size)
            self.single_residue_scale = nn.Parameter(torch.empty(()))
            self.pair_residue_scale = nn.Parameter(torch.empty(()))
        self.attention_norm = LayerNorm(hidden_size)
        self.attention = BioEmuInvariantPointAttention(
            hidden_size=hidden_size,
            pair_size=pair_size,
            num_attention_heads=num_attention_heads,
        )
        self.transition_norm = LayerNorm(hidden_size)
        self.transition_input_projection = nn.Linear(hidden_size, intermediate_size)
        self.transition_output_projection = nn.Linear(intermediate_size, hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        single: Tensor,
        pair: Tensor,
        translations: Tensor,
        node_orientations: Tensor,
        bias: Tensor,
        node_labels: Tensor,
        exist_mask: Tensor,
        dropout: Callable[[Tensor], Tensor] | None = None,
    ) -> Tensor:
        r"""Apply invariant point attention and feed-forward residuals."""
        if self.extra_residue_embeds:
            labels = node_labels.long()
            existing = exist_mask.bool()
            node_multiplier = self.single_residue_multiplier(labels) * existing.unsqueeze(-1)
            node_bias = self.single_residue_bias(labels) * existing.unsqueeze(-1)
            num_tokens = len(TOKENS)
            pair_labels = labels.unsqueeze(2) * num_tokens + labels.unsqueeze(1)
            pair_existing = existing.unsqueeze(2) & existing.unsqueeze(1)
            pair_multiplier = self.pair_residue_multiplier(pair_labels) * pair_existing[..., None]
            pair_bias = self.pair_residue_bias(pair_labels) * pair_existing[..., None]
            single = single + self.single_residue_scale * (single * node_multiplier + node_bias)
            pair = pair + self.pair_residue_scale * (pair * pair_multiplier + pair_bias)
        if dropout is None:
            dropout = self.dropout
        update = self.attention(self.attention_norm(single), pair, translations, node_orientations, bias)
        single = single + dropout(update)
        hidden = self.transition_input_projection(self.transition_norm(single))
        update = self.transition_output_projection(dropout(F.gelu(hidden)))
        return single + dropout(update)


class BioEmuInvariantPointAttention(nn.Module):
    r"""Invariant point attention over scalar, point, and pair features."""

    def __init__(self, *, hidden_size: int, pair_size: int, num_attention_heads: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.head_size = hidden_size // num_attention_heads
        self.scalar_query_projection = nn.Linear(hidden_size, hidden_size, bias=False)
        self.scalar_key_projection = nn.Linear(hidden_size, hidden_size, bias=False)
        self.scalar_value_projection = nn.Linear(hidden_size, hidden_size, bias=False)
        self.scalar_weight = 1.0 / math.sqrt(3 * self.head_size)
        self.point_query_projection = nn.Linear(hidden_size, num_attention_heads * 3 * 4, bias=False)
        self.point_key_projection = nn.Linear(hidden_size, num_attention_heads * 3 * 4, bias=False)
        self.point_value_projection = nn.Linear(hidden_size, num_attention_heads * 3 * 8, bias=False)
        self.point_weight = 1.0 / math.sqrt(3 * 4 * 9 / 2)
        self.learned_point_weight = nn.Parameter(torch.empty(num_attention_heads))
        self.pair_weight = 1.0 / math.sqrt(3)
        self.pair_bias_projection = nn.Linear(pair_size, num_attention_heads, bias=False)
        self.pair_value_projection = nn.Linear(pair_size, hidden_size, bias=False)
        self.output_projection = nn.Linear(
            hidden_size * 2 + num_attention_heads * 8 * 4,
            hidden_size,
            bias=True,
        )

    def forward(
        self,
        single: Tensor,
        pair: Tensor,
        translations: Tensor,
        node_orientations: Tensor,
        bias: Tensor,
    ) -> Tensor:
        r"""Attend to scalar, point, and pair features in the residue frames."""
        translation = translations
        rotation = node_orientations.transpose(-1, -2)
        scalar_query = self.scalar_query_projection(single).reshape(
            *single.shape[:-1],
            self.num_attention_heads,
            -1,
        )
        scalar_key = self.scalar_key_projection(single).reshape(
            *single.shape[:-1],
            self.num_attention_heads,
            -1,
        )
        scalar_value = self.scalar_value_projection(single).reshape(
            *single.shape[:-1],
            self.num_attention_heads,
            -1,
        )
        scalar_attention = torch.einsum("bihc,bjhc->bhij", scalar_query * self.scalar_weight, scalar_key)

        point_query_local = self.point_query_projection(single).reshape(
            *single.shape[:-1],
            self.num_attention_heads,
            -1,
            3,
        )
        point_key_local = self.point_key_projection(single).reshape(
            *single.shape[:-1],
            self.num_attention_heads,
            -1,
            3,
        )
        point_value_local = self.point_value_projection(single).reshape(
            *single.shape[:-1],
            self.num_attention_heads,
            -1,
            3,
        )

        def apply_affine(point: Tensor, translation_tensor: Tensor, rotation_tensor: Tensor) -> Tensor:
            return torch.matmul(rotation_tensor.unsqueeze(2).unsqueeze(2), point.unsqueeze(-1)).squeeze(
                -1
            ) + translation_tensor.unsqueeze(2).unsqueeze(2)

        point_query_global = apply_affine(point_query_local, translation, rotation)
        point_key_global = apply_affine(point_key_local, translation, rotation)
        point_value_global = apply_affine(point_value_local, translation, rotation)

        point_attention = torch.norm(
            point_query_global.unsqueeze(2) - point_key_global.unsqueeze(1),
            dim=-1,
        )
        point_weight = self.point_weight * F.softplus(self.learned_point_weight)
        point_attention = (
            -0.5
            * point_weight.reshape(1, self.num_attention_heads, 1, 1)
            * torch.sum(point_attention, dim=-1).permute(0, 3, 1, 2)
        )
        pair_attention = self.pair_weight * self.pair_bias_projection(pair).permute(0, 3, 1, 2)
        attention = torch.softmax(scalar_attention + point_attention + pair_attention + bias, dim=-1)

        output_scalar = torch.einsum("bhij,bjhc->bihc", attention, scalar_value)
        output_scalar = output_scalar.reshape(*output_scalar.shape[:2], -1)
        with torch.autocast(device_type=attention.device.type, enabled=False):
            output_point_global = torch.einsum("bhij,bjhcp->bihcp", attention, point_value_global)
        output_point_local = torch.matmul(
            rotation.transpose(-1, -2).unsqueeze(2).unsqueeze(2),
            (output_point_global - translation.unsqueeze(2).unsqueeze(2)).unsqueeze(-1),
        ).squeeze(-1)
        output_point_norm = torch.norm(output_point_local, dim=-1)
        output_point_norm = output_point_norm.reshape(*output_point_norm.shape[:2], -1)
        output_point_local = output_point_local.reshape(*output_point_local.shape[:2], -1)

        pair_value = self.pair_value_projection(pair).reshape(
            *pair.shape[:-1],
            self.num_attention_heads,
            -1,
        )
        output_pair = torch.einsum("bhij,bijhc->bihc", attention, pair_value)
        output_pair = output_pair.reshape(*output_pair.shape[:2], -1)
        output_features = torch.cat(
            [output_scalar, output_point_local, output_pair, output_point_norm],
            dim=-1,
        )
        return self.output_projection(output_features)


class BioEmuVectorHead(nn.Module):
    r"""Layer-normalized MLP projecting a single representation to a 3-vector."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.input_norm = LayerNorm(hidden_size)
        self.hidden_projection = nn.Linear(hidden_size, hidden_size)
        self.activation = nn.ReLU()
        self.output_projection = nn.Linear(hidden_size, 3)

    def forward(self, hidden: Tensor) -> Tensor:
        r"""Project the single representation to three components."""
        hidden = self.input_norm(hidden)
        hidden = self.hidden_projection(hidden)
        hidden = self.activation(hidden)
        return self.output_projection(hidden)


class BioEmuDiffusionHead(nn.Module):
    r"""Predict translation and inverse-rotation vectors from the invariant representation."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.translation_head = BioEmuVectorHead(hidden_size=hidden_size)
        self.rotation_head = BioEmuVectorHead(hidden_size=hidden_size)

    def forward(self, hidden: Tensor) -> tuple[Tensor, Tensor]:
        r"""Predict translation and inverse-rotation vectors."""
        return self.translation_head(hidden), self.rotation_head(hidden)


class _So3LookupCache:
    r"""Read and write SO(3) lookup tables in compressed NumPy archives."""

    def __init__(self, cache_dir: str, cache_file: str, overwrite: bool = False) -> None:
        if not cache_file.endswith(".npz"):
            fail("value_invalid", RequestRef("cache_file", str(cache_file)), expected="filename ending with .npz")
        self.cache_dir = cache_dir
        self.cache_file = cache_file
        self.cache_path = os.path.join(cache_dir, cache_file)
        self.overwrite = overwrite

    @property
    def path_exists(self) -> bool:
        r"""Return whether the lookup archive exists."""
        return os.path.exists(self.cache_path)

    @property
    def dir_exists(self) -> bool:
        r"""Return whether the lookup archive directory exists."""
        return os.path.exists(self.cache_dir)

    def delete_cache(self) -> None:
        r"""Remove the cache file when present."""
        if self.path_exists:
            os.remove(self.cache_path)

    def load_cache(self) -> dict[str, Tensor]:
        r"""Load cached tensors from the archive."""
        if not self.path_exists:
            fail("value_invalid", RequestRef("cache_path", self.cache_path), reason="file not found")
        with np.load(self.cache_path) as data:
            return {name: torch.from_numpy(data[name]) for name in data.files}

    def save_cache(self, data: Mapping[str, Tensor]) -> None:
        r"""Save tensors as a ``.npz`` archive, respecting the overwrite flag."""
        if not self.dir_exists:
            os.makedirs(self.cache_dir, exist_ok=True)
        if self.path_exists:
            if not self.overwrite:
                return
            self.delete_cache()
        arrays: dict[str, np.ndarray[Any, Any]] = {}
        for key, value in data.items():
            arrays[key] = value.detach().cpu().numpy()
        np.savez(self.cache_path, **cast(Any, arrays))


class _So3Sampler(nn.Module):
    r"""Inverse-CDF axis-angle sampler for IGSO(3) or uniform SO(3) rotation draws."""

    sigma_grid: Tensor
    omega_grid: Tensor
    cdf_igso3: Tensor

    def __init__(
        self,
        *,
        so3_type: str,
        num_angle_bins: int,
        sigma_grid: Tensor,
        angle_grid_exponent: int,
        tolerance: float,
        interpolate: bool,
        max_fourier_degree: int = 0,
        cache_dir: str | None,
        overwrite_cache: bool,
    ) -> None:
        super().__init__()
        self.so3_type = so3_type
        self.num_angle_bins = int(num_angle_bins)
        self.angle_grid_exponent = int(angle_grid_exponent)
        self.tolerance = float(tolerance)
        self.interpolate = bool(interpolate)
        self.max_fourier_degree = int(max_fourier_degree)
        self.register_buffer("sigma_grid", sigma_grid, persistent=False)
        omega_grid, cdf_igso3 = self._setup_lookup(sigma_grid, cache_dir, overwrite_cache)
        self.register_buffer("omega_grid", omega_grid, persistent=False)
        self.register_buffer("cdf_igso3", cdf_igso3, persistent=False)

    def get_sigma_idx(self, sigma: Tensor) -> Tensor:
        r"""Map continuous sigmas to bucket indices in the table."""
        if self.so3_type == "uso3":
            return torch.zeros_like(sigma).long()
        return torch.bucketize(sigma, self.sigma_grid)

    def expansion_function(self, omega_grid: Tensor, sigma_grid: Tensor) -> Tensor:
        r"""Evaluate the radial expansion on the look-up angle grid."""
        if self.so3_type == "igso3":
            return _generate_igso3_lookup_table(
                omega_grid,
                sigma_grid,
                max_fourier_degree=self.max_fourier_degree,
                tolerance=self.tolerance,
            )
        return torch.ones(1, omega_grid.shape[0], device=omega_grid.device, dtype=omega_grid.dtype)

    def sample_vector(
        self,
        num_noise_levels: int,
        num_samples: int,
        *,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        r"""Draw uniformly distributed rotation axes."""
        vectors = draw_normal(
            (num_noise_levels, num_samples, 3),
            device=self.sigma_grid.device,
            dtype=self.sigma_grid.dtype,
            generator=generator,
        )
        return vectors / torch.norm(vectors, dim=2, keepdim=True)

    def sample_angle(
        self,
        sigma: Tensor,
        num_samples: int,
        *,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        r"""Draw angles by inverting the tabulated cumulative distribution."""
        sigma_indices = self.get_sigma_idx(sigma)
        cdf = self.cdf_igso3[sigma_indices, :]
        shape = (*sigma_indices.shape, num_samples)
        uniform = torch.rand(
            shape,
            device=sigma_indices.device,
            dtype=cdf.dtype,
            generator=generator,
        )
        idx_stop = torch.sum(cdf[..., None] < uniform[:, None, :], dim=1).long()
        if not self.interpolate:
            clamped = idx_stop.clamp(max=self.omega_grid.shape[0] - 1)
            return torch.gather(self.omega_grid.expand(*sigma_indices.shape, -1), dim=1, index=clamped)
        idx_start = torch.clamp(idx_stop - 1, min=0)
        cdf_start = torch.gather(cdf, dim=1, index=idx_start)
        idx_stop_safe = idx_stop.clamp(max=self.cdf_igso3.shape[1] - 1)
        cdf_stop = torch.gather(cdf, dim=1, index=idx_stop_safe)
        cdf_delta = torch.clamp(cdf_stop - cdf_start, min=self.tolerance)
        weight = torch.clamp((uniform - cdf_start) / cdf_delta, min=0.0, max=1.0)
        omega_start = self.omega_grid[idx_start]
        omega_stop = self.omega_grid[idx_stop_safe]
        return omega_start + weight * (omega_stop - omega_start)

    def sample(self, sigma: Tensor, num_samples: int, *, generator: torch.Generator | None = None) -> Tensor:
        r"""Draw rotation matrices with shape ``(..., num_samples, 3, 3)``."""
        vectors = self.sample_vector(sigma.shape[0], num_samples, generator=generator)
        angles = self._process_angles(sigma, self.sample_angle(sigma, num_samples, generator=generator))
        return so3_exp_map(vectors * angles[..., None])

    def sample_shape(
        self,
        num_noise_levels: int,
        num_samples: int,
        *,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        r"""Draw uniform SO(3) rotation matrices for prior sampling."""
        sigma = torch.zeros(num_noise_levels, device=self.sigma_grid.device, dtype=self.sigma_grid.dtype)
        return self.sample(sigma, num_samples, generator=generator)

    def _setup_lookup(
        self,
        sigma_grid: Tensor,
        cache_dir: str | None,
        overwrite_cache: bool,
    ) -> tuple[Tensor, Tensor]:
        if cache_dir is not None:
            cache = _So3LookupCache(cache_dir, self._get_cache_name(), overwrite=overwrite_cache)
            if cache.path_exists and not overwrite_cache:
                data = cache.load_cache()
                omega_grid, cdf_igso3 = data["omega_grid"], data["cdf_igso3"]
            else:
                omega_grid, cdf_igso3 = self._generate_lookup(sigma_grid)
                cache.save_cache({"omega_grid": omega_grid, "cdf_igso3": cdf_igso3})
        else:
            omega_grid, cdf_igso3 = self._generate_lookup(sigma_grid)
        return (
            omega_grid.to(device=sigma_grid.device, dtype=sigma_grid.dtype),
            cdf_igso3.to(device=sigma_grid.device, dtype=sigma_grid.dtype),
        )

    def _get_cache_name(self) -> str:
        prefix = (
            f"cache_{self.so3_type}_s{torch.min(self.sigma_grid).cpu().item():04.3f}-"
            f"{torch.max(self.sigma_grid).cpu().item():04.3f}-{self.sigma_grid.shape[0]:d}_"
        )
        if self.so3_type == "igso3":
            return f"{prefix}l{self.max_fourier_degree:d}_o{self.num_angle_bins:d}-{self.angle_grid_exponent:d}.npz"
        return f"{prefix}o{self.num_angle_bins:d}-{self.angle_grid_exponent:d}.npz"

    @torch.no_grad()
    def _generate_lookup(self, sigma_grid: Tensor) -> tuple[Tensor, Tensor]:
        device = sigma_grid.device
        sigma = sigma_grid.to(torch.float64)
        omega_grid = torch.linspace(0.0, 1.0, self.num_angle_bins + 1, device=device, dtype=torch.float64)
        omega_grid = (omega_grid**self.angle_grid_exponent) * math.pi
        pdf = self.expansion_function(omega_grid, sigma) * _uniform_so3_density(omega_grid)
        cdf = _integrate_trapezoid_cumulative(pdf, omega_grid)
        cdf = cdf / cdf[:, -1][:, None]
        return omega_grid[1:].to(sigma_grid.dtype), cdf.to(sigma_grid.dtype)

    def _process_angles(self, sigma: Tensor, angles: Tensor) -> Tensor:
        if self.so3_type == "igso3":
            return torch.where(sigma[..., None] < self.tolerance, torch.zeros_like(angles), angles)
        return angles


class _So3Score(nn.Module):
    r"""Score and loss scaling for the IGSO(3) diffusion process."""

    l_grid: Tensor
    sigma_grid: Tensor
    score_scaling: Tensor

    def __init__(
        self,
        *,
        num_angle_bins: int,
        sigma_grid: Tensor,
        angle_grid_exponent: int,
        max_fourier_degree: int,
        tolerance: float,
        cache_dir: str | None,
        overwrite_cache: bool,
    ) -> None:
        super().__init__()
        self.max_fourier_degree = max_fourier_degree
        self.tolerance = tolerance
        self.num_angle_bins = num_angle_bins
        self.angle_grid_exponent = angle_grid_exponent
        self.register_buffer(
            "l_grid",
            torch.arange(max_fourier_degree + 1, device=sigma_grid.device),
            persistent=False,
        )
        self.register_buffer("sigma_grid", sigma_grid, persistent=False)
        self.register_buffer(
            "score_scaling",
            self._setup_scaling(sigma_grid, cache_dir, overwrite_cache),
            persistent=False,
        )

    def get_sigma_idx(self, sigma: Tensor) -> Tensor:
        r"""Map continuous sigmas to bucket indices in the table."""
        return torch.bucketize(sigma, self.sigma_grid)

    def get_score_scaling(self, sigma: Tensor) -> Tensor:
        r"""Return detached score-scaling values at the nearest sigma buckets."""
        return self.score_scaling[self.get_sigma_idx(sigma)].detach()

    def forward(self, sigma: Tensor, rotation_vectors: Tensor) -> Tensor:
        r"""Compute SO(3) scores in rotation-vector representation."""
        angles = torch.norm(rotation_vectors, dim=-1)
        dlog = _dlog_igso3_expansion(angles, sigma, self.l_grid, tolerance=self.tolerance)
        return rotation_vectors / (angles[..., None] + self.tolerance) * dlog[..., None]

    def _setup_scaling(
        self,
        sigma_grid: Tensor,
        cache_dir: str | None,
        overwrite_cache: bool,
    ) -> Tensor:
        if cache_dir is not None:
            cache = _So3LookupCache(cache_dir, self._get_cache_name(), overwrite=overwrite_cache)
            if cache.path_exists and not overwrite_cache:
                scaling = cache.load_cache()["score_scaling"]
            else:
                scaling = self._compute_score_scaling(sigma_grid)
                cache.save_cache({"score_scaling": scaling})
        else:
            scaling = self._compute_score_scaling(sigma_grid)
        return scaling.to(device=sigma_grid.device, dtype=sigma_grid.dtype)

    def _get_cache_name(self) -> str:
        return (
            f"cache_score-scaling_s{torch.min(self.sigma_grid).cpu().item():04.3f}-"
            f"{torch.max(self.sigma_grid).cpu().item():04.3f}-{self.sigma_grid.shape[0]:d}_l"
            f"{self.l_grid.shape[0]:d}_o{self.num_angle_bins:d}-{self.angle_grid_exponent:d}.npz"
        )

    def _compute_score_scaling(self, sigma_grid: Tensor) -> Tensor:
        device = sigma_grid.device
        sigma = sigma_grid.to(torch.float64)
        omega_grid = torch.linspace(0.0, 1.0, self.num_angle_bins, device=device, dtype=torch.float64)
        omega_grid = (omega_grid**self.angle_grid_exponent) * math.pi
        pdf = _generate_igso3_lookup_table(
            omega_grid,
            sigma,
            max_fourier_degree=self.max_fourier_degree,
            tolerance=self.tolerance,
        )
        pdf = pdf * _uniform_so3_density(omega_grid)[None, :]
        pdf = torch.abs(pdf)
        dlog = _generate_dlog_igso3_lookup_table(
            omega_grid,
            sigma,
            max_fourier_degree=self.max_fourier_degree,
            tolerance=self.tolerance,
        )
        scaling = torch.sqrt(torch.sum(dlog.square() * pdf, dim=1) / (3.0 * torch.sum(pdf, dim=1) + self.tolerance))
        return scaling.to(device=device, dtype=sigma_grid.dtype)


class _Sde(abc.ABC):
    r"""Stochastic differential equation defining a diffusion corruption process."""

    @abc.abstractmethod
    def sde(self, x: Tensor, t: Tensor, batch_idx: Tensor | None = None) -> tuple[Tensor, Tensor]:
        r"""Return drift and diffusion coefficients at time ``t``."""
        raise NotImplementedError

    @property
    def T(self) -> float:
        r"""Terminal time of the corruption process."""
        return self.t_end

    @property
    def t_end(self) -> float:
        r"""End time of the corruption process."""
        return 1.0

    @abc.abstractmethod
    def marginal_prob(self, x: Tensor, t: Tensor, batch_idx: Tensor | None = None) -> tuple[Tensor, Tensor]:
        r"""Return mean and standard deviation of the marginal distribution at time ``t``."""
        raise NotImplementedError

    def mean_coeff_and_std(self, x: Tensor, t: Tensor, batch_idx: Tensor | None = None) -> tuple[Tensor, Tensor]:
        r"""Return the scalar mean coefficient and standard deviation at time ``t``."""
        return self.marginal_prob(torch.ones_like(x), t, batch_idx)

    def sample_marginal(
        self,
        x: Tensor,
        t: Tensor,
        batch_idx: Tensor | None = None,
        *,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        r"""Sample the marginal distribution at time ``t`` given clean ``x``."""
        mean, std = self.marginal_prob(x=x, t=t, batch_idx=batch_idx)
        z = draw_normal_like(x, generator)
        return mean + std * z

    def prior_sampling(
        self,
        shape: torch.Size | tuple[int, ...],
        device: torch.device | str | None = None,
        *,
        dtype: torch.dtype | None = None,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        r"""Sample from the terminal prior distribution."""
        raise NotImplementedError


class _VpSde(_Sde):
    r"""Variance-preserving SDE with schedule hooks ``beta`` and ``_marginal_mean_coeff``."""

    @abc.abstractmethod
    def beta(self, t: Tensor) -> Tensor:
        r"""Noise schedule ``beta(t)``."""
        raise NotImplementedError

    def marginal_prob(self, x: Tensor, t: Tensor, batch_idx: Tensor | None = None) -> tuple[Tensor, Tensor]:
        r"""Return the variance-preserving marginal mean and standard deviation."""
        compute_dtype = _schedule_dtype(x, t)
        mean_coeff = self._marginal_mean_coeff(t.to(dtype=compute_dtype))
        std_coeff = torch.sqrt(torch.clamp(1.0 - mean_coeff.square(), min=0.0))
        mean = _maybe_expand(mean_coeff, batch_idx, x)
        std = _maybe_expand(std_coeff, batch_idx, x)
        if compute_dtype is not x.dtype:
            mean = (mean * x.to(dtype=compute_dtype)).to(dtype=x.dtype)
            std = std.to(dtype=x.dtype)
        else:
            mean = mean * x
        return mean, std

    def sigma(self, t: Tensor) -> Tensor:
        r"""Marginal standard deviation at time ``t``."""
        return self.marginal_prob(t, t)[1]

    def prior_sampling(
        self,
        shape: torch.Size | tuple[int, ...],
        device: torch.device | str | None = None,
        *,
        dtype: torch.dtype | None = None,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        r"""Sample the terminal translation prior."""
        target_device = torch.device("cpu") if device is None else torch.device(device)
        target_dtype = torch.get_default_dtype() if dtype is None else dtype
        return draw_normal(
            tuple(int(dim) for dim in shape), device=target_device, dtype=target_dtype, generator=generator
        )

    def sde(self, x: Tensor, t: Tensor, batch_idx: Tensor | None = None) -> tuple[Tensor, Tensor]:
        r"""Evaluate the translation drift and diffusion coefficients."""
        beta_t = self.beta(t)
        drift = -0.5 * _maybe_expand(beta_t, batch_idx, x) * x
        diffusion = _maybe_expand(torch.sqrt(beta_t), batch_idx, x)
        return drift, diffusion

    @abc.abstractmethod
    def _marginal_mean_coeff(self, t: Tensor) -> Tensor:
        r"""Mean coefficient ``exp(-0.5 * integral_0^t beta(s) ds)``."""
        raise NotImplementedError


class _CosineVpSde(_VpSde):
    r"""Variance-preserving SDE with a cosine noise schedule."""

    def __init__(self, s: float = 0.008, *, cosine_offset: float | None = None) -> None:
        if cosine_offset is not None:
            s = cosine_offset
        self.s = float(s)
        self.cosine_offset = self.s
        self.c = math.cos(self.s / (1.0 + self.s) * math.pi / 2.0)

    def beta(self, t: Tensor) -> Tensor:
        r"""Evaluate the instantaneous variance rate of the cosine schedule."""
        return torch.tan((t + self.s) / (1.0 + self.s) * math.pi / 2.0) * math.pi / (1.0 + self.s)

    def _marginal_mean_coeff(self, t: Tensor) -> Tensor:
        mean_coeff = torch.cos((t + self.s) / (1.0 + self.s) * math.pi / 2.0) / self.c
        return torch.clamp(mean_coeff, min=0.0, max=1.0)


class _So3Sde(_Sde, nn.Module):
    r"""Variance-exploding Brownian diffusion on SO(3) with lazily materialized lookup tables."""

    sigma_grid: Tensor

    def __init__(
        self,
        *,
        min_time: float = 1e-4,
        num_noise_levels: int = 1000,
        num_angle_bins: int = 1000,
        angle_grid_exponent: int = 3,
        max_fourier_degree: int = 1000,
        tolerance: float = 1e-6,
        cache_dir: str | None = None,
        overwrite_cache: bool = False,
        lazy: bool = True,
    ) -> None:
        nn.Module.__init__(self)
        self.min_time = float(min_time)
        self.num_noise_levels = int(num_noise_levels)
        self.num_angle_bins = int(num_angle_bins)
        self.angle_grid_exponent = int(angle_grid_exponent)
        self.max_fourier_degree = int(max_fourier_degree)
        self.tolerance = float(tolerance)
        self.overwrite_cache = bool(overwrite_cache)
        self.cache_dir = os.path.expanduser(cache_dir) if cache_dir is not None else None
        with torch.inference_mode(False):
            sigma_grid = self._marginal_std(torch.linspace(self.min_time, self.t_end, self.num_noise_levels))
            self.register_buffer("sigma_grid", sigma_grid, persistent=False)
        self.orientation_sampler: _So3Sampler | None = None
        self.uniform_sampler: _So3Sampler | None = None
        self.score_scaler: _So3Score | None = None
        if not lazy:
            self._ensure_tables()

    @abc.abstractmethod
    def beta(self, t: Tensor) -> Tensor:
        r"""Diffusion coefficient ``g(t)`` of the SO(3) SDE."""
        raise NotImplementedError

    def get_score_scaling(
        self,
        t: Tensor,
        batch_idx: Tensor | None = None,
    ) -> Tensor:
        r"""Return the tabulated score scaling factor at time ``t``."""
        _, _, score_function = self._ensure_tables()
        sigma = self._marginal_std(t)
        score_scaling = score_function.get_score_scaling(sigma)
        return _maybe_expand(score_scaling, batch_idx)

    def compute_score(
        self,
        rotation_vectors: Tensor,
        t: Tensor,
        batch_idx: Tensor | None = None,
    ) -> Tensor:
        r"""Compute the SO(3) score in rotation-vector representation at time ``t``."""
        _, _, score_function = self._ensure_tables()
        sigma = self._marginal_std(t)
        sigma = _maybe_expand(sigma, batch_idx)
        return score_function(sigma, rotation_vectors)

    @torch.no_grad()
    def sample_marginal(
        self,
        x: Tensor,
        t: Tensor,
        batch_idx: Tensor | None = None,
        *,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        r"""Sample an IGSO(3) marginal rotation around clean frame ``x`` at time ``t``."""
        mean, _ = self.marginal_prob(x=x, t=t, batch_idx=batch_idx)
        _, orientation_sampler, _ = self._ensure_tables()
        if isinstance(mean, NestedTensor):
            batch_indices = mean.packed_batch_indices(device=t.device, dtype=torch.long)
            node_sigma = self._marginal_std(t)[batch_indices]
            values = mean.values()
            rotation = orientation_sampler.sample(node_sigma, num_samples=1, generator=generator)
            sample = torch.einsum("nij,nsjk->nsik", values, rotation).squeeze(1)
            return mean.packed_with_static_tail(sample)
        mean_values = mean.reshape(-1, 3, 3)
        node_count = int(mean_values.shape[0])
        sigma = self._marginal_std(t)
        if batch_idx is not None:
            node_sigma = sigma[batch_idx]
        elif sigma.shape[0] == node_count:
            node_sigma = sigma
        elif mean.ndim >= 2 and sigma.shape[0] == mean.shape[0]:
            repeats = node_count // int(sigma.shape[0])
            node_sigma = sigma.repeat_interleave(repeats)
        elif sigma.shape[0] == 1:
            node_sigma = sigma.expand(node_count)
        else:
            node_sigma = sigma.reshape(-1)
        rotation = orientation_sampler.sample(node_sigma, num_samples=1, generator=generator)
        sample = torch.einsum("nij,nsjk->nsik", mean_values, rotation).squeeze(1)
        return sample.reshape(*mean.shape[:-2], 3, 3)

    def sde(self, x: Tensor, t: Tensor, batch_idx: Tensor | None = None) -> tuple[Tensor, Tensor]:
        r"""Evaluate the rotational drift and diffusion coefficients."""
        beta_t = self.beta(t)
        drift = torch.zeros_like(x[..., 0])
        diffusion = _maybe_expand(beta_t, batch_idx, drift)
        return drift, diffusion

    def mean_coeff_and_std(
        self,
        x: Tensor,
        t: Tensor,
        batch_idx: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        r"""Return the marginal mean coefficient and standard deviation."""
        mean, std = self.marginal_prob(torch.ones_like(x[..., 0]), t, batch_idx)
        std = _broadcast_like(std, mean)
        return mean, std

    def prior_sampling(
        self,
        shape: torch.Size | tuple[int, ...],
        device: torch.device | str | None = None,
        *,
        dtype: torch.dtype | None = None,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        r"""Sample the terminal rotation prior."""
        _, uso3, _ = self._ensure_tables()
        shape = tuple(int(dim) for dim in shape)
        if any(dim < 1 for dim in shape):
            fail("value_invalid", RequestRef("shape", str(shape)), expected="positive dimensions")
        if len(shape) > 2:
            if tuple(shape[-2:]) != (3, 3):
                fail(
                    "value_invalid",
                    RequestRef("shape", str(shape)),
                    expected="trailing (3, 3) rotation axes",
                )
            shape = shape[:-2]
        if len(shape) > 2:
            fail(
                "value_invalid",
                RequestRef("shape", str(shape)),
                expected="at most two leading dimensions after (3, 3) axes",
            )
        if not shape:
            fail("value_invalid", RequestRef("shape", str(shape)), expected="at least one leading dimension")
        remove_aux_dim = len(shape) == 1
        if remove_aux_dim:
            shape = (*shape, 1)
        samples = uso3.sample_shape(shape[0], shape[1], generator=generator)
        target_dtype = samples.dtype if dtype is None else dtype
        if device is not None or target_dtype != samples.dtype:
            samples = samples.to(device=device, dtype=target_dtype)
        if remove_aux_dim:
            samples = samples.squeeze(-3)
        return samples

    def _ensure_tables(self) -> tuple[_So3Sampler, _So3Sampler, _So3Score]:
        r"""Materialize sampling and scoring lookup modules on the current buffer device."""
        if self.orientation_sampler is not None and self.uniform_sampler is not None and self.score_scaler is not None:
            return self.orientation_sampler, self.uniform_sampler, self.score_scaler
        with torch.inference_mode(False), torch.no_grad():
            sigma_grid = self.sigma_grid
            orientation_sampler = _So3Sampler(
                so3_type="igso3",
                num_angle_bins=self.num_angle_bins,
                sigma_grid=sigma_grid,
                angle_grid_exponent=self.angle_grid_exponent,
                tolerance=self.tolerance,
                interpolate=True,
                max_fourier_degree=self.max_fourier_degree,
                cache_dir=self.cache_dir,
                overwrite_cache=self.overwrite_cache,
            )
            uniform_sampler = _So3Sampler(
                so3_type="uso3",
                num_angle_bins=self.num_angle_bins,
                sigma_grid=sigma_grid,
                angle_grid_exponent=self.angle_grid_exponent,
                tolerance=self.tolerance,
                interpolate=True,
                cache_dir=self.cache_dir,
                overwrite_cache=self.overwrite_cache,
            )
            score_scaler = _So3Score(
                num_angle_bins=self.num_angle_bins,
                sigma_grid=sigma_grid,
                angle_grid_exponent=self.angle_grid_exponent,
                max_fourier_degree=self.max_fourier_degree,
                tolerance=self.tolerance,
                cache_dir=self.cache_dir,
                overwrite_cache=self.overwrite_cache,
            )
            self.orientation_sampler = orientation_sampler
            self.uniform_sampler = uniform_sampler
            self.score_scaler = score_scaler
        return orientation_sampler, uniform_sampler, score_scaler

    @abc.abstractmethod
    def _marginal_std(self, t: Tensor) -> Tensor:
        r"""Marginal standard deviation at time ``t``."""
        raise NotImplementedError


class _DiGSo3Sde(_So3Sde):
    r"""Variance-exploding SO(3) SDE with a geometric noise schedule."""

    def __init__(
        self,
        *,
        min_time: float = 1e-4,
        num_noise_levels: int = 1000,
        num_angle_bins: int = 2000,
        angle_grid_exponent: int = 3,
        max_fourier_degree: int = 2000,
        min_noise_std: float = 0.02,
        max_noise_std: float = 1.65,
        tolerance: float = 1e-7,
        cache_dir: str | None = None,
        overwrite_cache: bool = False,
        lazy: bool = True,
    ) -> None:
        self.min_noise_std = float(min_noise_std)
        self.max_noise_std = float(max_noise_std)
        super().__init__(
            min_time=min_time,
            num_noise_levels=num_noise_levels,
            num_angle_bins=num_angle_bins,
            angle_grid_exponent=angle_grid_exponent,
            max_fourier_degree=max_fourier_degree,
            tolerance=tolerance,
            cache_dir=cache_dir,
            overwrite_cache=overwrite_cache,
            lazy=lazy,
        )

    def beta(self, t: Tensor) -> Tensor:
        r"""Evaluate the instantaneous variance rate of the geometric schedule."""
        sigma = self._marginal_std(t)
        return sigma * math.sqrt(2.0 * math.log(self.max_noise_std / self.min_noise_std))

    def marginal_prob(self, x: Tensor, t: Tensor, batch_idx: Tensor | None = None) -> tuple[Tensor, Tensor]:
        r"""Return the rotation and geometric-schedule marginal standard deviation."""
        std = _maybe_expand(self._marginal_std(t), batch_idx, x)
        return x, std

    def _marginal_std(self, t: Tensor) -> Tensor:
        return self.min_noise_std * (self.max_noise_std / self.min_noise_std) ** t


class _EulerMaruyamaPredictor:
    r"""Euler--Maruyama reverse predictor with SO(3)-aware matrix updates."""

    def __init__(
        self,
        *,
        corruption: _Sde,
        noise_weight: float = 1.0,
        marginal_concentration_factor: float = 1.0,
    ) -> None:
        self.corruption = corruption
        self.noise_weight = float(noise_weight)
        self.marginal_concentration_factor = float(marginal_concentration_factor)

    def reverse_drift_and_diffusion(
        self,
        *,
        x: Tensor,
        t: Tensor,
        batch_idx: Tensor | None,
        score: Tensor,
    ) -> tuple[Tensor, Tensor]:
        r"""Evaluate the reverse drift and diffusion coefficients."""
        score_weight = 0.5 * self.marginal_concentration_factor * (1.0 + self.noise_weight**2)
        drift, diffusion = self.corruption.sde(x=x, t=t, batch_idx=batch_idx)
        drift = drift - diffusion**2 * score * score_weight
        return drift, diffusion

    def update_given_drift_and_diffusion(
        self,
        *,
        x: Tensor,
        dt: Tensor,
        drift: Tensor,
        diffusion: Tensor,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        r"""Advance one reverse step using supplied drift and diffusion coefficients."""
        z = draw_normal_like(drift, generator)
        if isinstance(self.corruption, _So3Sde):
            mean = _apply_rotvec_to_rotation(x, drift * dt)
            sample = _apply_rotvec_to_rotation(
                mean,
                self.noise_weight * diffusion * torch.sqrt(dt.abs()) * z,
            )
        else:
            mean = x + drift * dt
            sample = mean + self.noise_weight * diffusion * torch.sqrt(dt.abs()) * z
        return sample, mean

    def update_given_score(
        self,
        *,
        x: Tensor,
        t: Tensor,
        dt: Tensor,
        batch_idx: Tensor | None,
        score: Tensor,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        r"""Apply one reverse predictor update from an explicit score."""
        drift, diffusion = self.reverse_drift_and_diffusion(x=x, t=t, batch_idx=batch_idx, score=score)
        return self.update_given_drift_and_diffusion(
            x=x,
            dt=dt,
            drift=drift,
            diffusion=diffusion,
            generator=generator,
        )

    def forward_sde_step(
        self,
        x: Tensor,
        t: Tensor,
        dt: Tensor,
        batch_idx: Tensor | None,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        r"""Advance one forward step of the corruption process."""
        drift, diffusion = self.corruption.sde(x=x, t=t, batch_idx=batch_idx)
        return self.update_given_drift_and_diffusion(
            x=x,
            dt=dt,
            drift=drift,
            diffusion=diffusion,
            generator=generator,
        )


def _apply_rotvec_to_rotation(rotation_matrices: Tensor, rotation_vectors: Tensor) -> Tensor:
    r"""Right-multiply dense or nested rotation matrices by the exponential of rotation vectors."""
    if isinstance(rotation_matrices, NestedTensor):
        matrices = rotation_matrices.values()
        vectors = rotation_vectors.values() if isinstance(rotation_vectors, NestedTensor) else rotation_vectors
        values = torch.einsum("...ij,...jk->...ik", matrices, so3_exp_map(vectors))
        return rotation_matrices.packed_with_static_tail(values)
    return torch.einsum("...ij,...jk->...ik", rotation_matrices, so3_exp_map(rotation_vectors))


def _euler_predictor_set(sdes: Mapping[str, _Sde], *, noise_weight: float) -> dict[str, _EulerMaruyamaPredictor]:
    """Build one Euler--Maruyama predictor per channel."""
    return {
        name: _EulerMaruyamaPredictor(corruption=sde, noise_weight=noise_weight, marginal_concentration_factor=1.0)
        for name, sde in sdes.items()
    }


def _uniform_so3_density(omega: Tensor) -> Tensor:
    r"""Density over the uniform angle distribution on SO(3)."""
    return (1.0 - torch.cos(omega)) / math.pi


def _as_expansion_batch(omega: Tensor, sigma: Tensor) -> tuple[Tensor, Tensor]:
    r"""Broadcast angle and sigma vectors to equal shapes for expansion evaluation."""
    return torch.broadcast_tensors(omega, sigma)


def _schedule_dtype(*tensors: Tensor) -> torch.dtype:
    r"""Floating-point precision promoted across the supplied caller tensors."""
    dtype = tensors[0].dtype
    for tensor in tensors[1:]:
        dtype = torch.promote_types(dtype, tensor.dtype)
    return dtype


def _igso3_expansion(omega: Tensor, sigma: Tensor, l_grid: Tensor, tolerance: float = 1e-7) -> Tensor:
    r"""Truncated IGSO(3) angle density without the uniform-SO(3) prefactor."""
    omega, sigma = _as_expansion_batch(omega, sigma)
    shape = omega.shape
    omega = omega.reshape(-1)
    sigma = sigma.reshape(-1)
    denom_sin = torch.sin(0.5 * omega)
    l_fac_1 = 2.0 * l_grid + 1.0
    l_fac_2 = -l_grid * (l_grid + 1.0)
    numerator_sin = torch.sin((l_grid[None, :] + 0.5) * omega[:, None])
    exponential_term = l_fac_1[None, :] * torch.exp(l_fac_2[None, :] * sigma[:, None].square() / 2.0)
    f_igso = torch.sum(exponential_term * numerator_sin, dim=1)
    f_limw = torch.sum(exponential_term * l_fac_1[None, :], dim=1)
    f_igso = f_igso / (denom_sin + tolerance)
    f_igso = torch.where(omega <= tolerance, f_limw, f_igso)
    f_igso = torch.where(
        torch.logical_or(torch.isinf(f_igso), torch.isnan(f_igso)),
        torch.zeros_like(f_igso),
        f_igso,
    )
    return f_igso.reshape(shape)


def _digso3_expansion(omega: Tensor, sigma: Tensor, l_grid: Tensor, tolerance: float = 1e-7) -> Tensor:
    r"""Derivative of the truncated IGSO(3) angle density with respect to the angle."""
    omega, sigma = _as_expansion_batch(omega, sigma)
    shape = omega.shape
    omega = omega.reshape(-1)
    sigma = sigma.reshape(-1)
    denom_cos = 1.0 - torch.cos(omega)
    l_fac_1 = 2.0 * l_grid + 1.0
    l_fac_2 = l_grid + 1.0
    l_fac_3 = -l_grid * l_fac_2
    numerator = l_grid[None, :] * torch.sin(l_fac_2[None, :] * omega[:, None]) - l_fac_2[None, :] * torch.sin(
        l_grid[None, :] * omega[:, None]
    )
    derivative = torch.sum(
        l_fac_1[None, :] * torch.exp(l_fac_3[None, :] * sigma[:, None].square() / 2.0) * numerator,
        dim=1,
    )
    derivative = derivative / (denom_cos + tolerance)
    derivative = torch.where(omega <= tolerance, torch.zeros_like(derivative), derivative)
    derivative = torch.where(
        torch.logical_or(torch.isinf(derivative), torch.isnan(derivative)),
        torch.zeros_like(derivative),
        derivative,
    )
    return derivative.reshape(shape)


def _dlog_igso3_expansion(omega: Tensor, sigma: Tensor, l_grid: Tensor, tolerance: float = 1e-7) -> Tensor:
    r"""Derivative of the log IGSO(3) angle density."""
    density = _igso3_expansion(omega, sigma, l_grid, tolerance=tolerance)
    derivative = _digso3_expansion(omega, sigma, l_grid, tolerance=tolerance)
    return derivative / (density + tolerance)


@torch.no_grad()
def _integrate_trapezoid_cumulative(f_grid: Tensor, x_grid: Tensor) -> Tensor:
    r"""Cumulative trapezoid integral of rows of ``f_grid`` over ``x_grid``."""
    f_sum = f_grid[..., :-1] + f_grid[..., 1:]
    delta_x = torch.diff(x_grid, dim=-1)
    return torch.cumsum((f_sum * delta_x[None, :]) / 2.0, dim=-1)


@torch.no_grad()
def _generate_lookup_table(
    base_function: Callable[..., Tensor],
    omega_grid: Tensor,
    sigma_grid: Tensor,
    max_fourier_degree: int,
    tolerance: float = 1e-7,
) -> Tensor:
    r"""Evaluate an expansion function over a ``(num_sigma, num_omega)`` grid."""
    l_grid = torch.arange(max_fourier_degree + 1, device=omega_grid.device, dtype=omega_grid.dtype)
    table = torch.zeros(len(sigma_grid), len(omega_grid), device=omega_grid.device, dtype=omega_grid.dtype)
    for index in range(len(sigma_grid)):
        table[index] = base_function(
            omega_grid,
            sigma_grid[index].expand_as(omega_grid),
            l_grid,
            tolerance=tolerance,
        )
    return table


def _generate_igso3_lookup_table(
    omega_grid: Tensor,
    sigma_grid: Tensor,
    max_fourier_degree: int,
    tolerance: float = 1e-7,
) -> Tensor:
    r"""Tabulate the IGSO(3) angle density."""
    return _generate_lookup_table(
        _igso3_expansion,
        omega_grid,
        sigma_grid,
        max_fourier_degree=max_fourier_degree,
        tolerance=tolerance,
    )


def _generate_dlog_igso3_lookup_table(
    omega_grid: Tensor,
    sigma_grid: Tensor,
    max_fourier_degree: int,
    tolerance: float = 1e-7,
) -> Tensor:
    r"""Tabulate the log-derivative of the IGSO(3) angle density."""
    return _generate_lookup_table(
        _dlog_igso3_expansion,
        omega_grid,
        sigma_grid,
        max_fourier_degree=max_fourier_degree,
        tolerance=tolerance,
    )


def _broadcast_like(x: Tensor, like: Tensor | None) -> Tensor:
    r"""Broadcast a schedule value against a dense or nested reference layout."""
    if like is None or isinstance(x, NestedTensor):
        return x
    if isinstance(like, NestedTensor):
        if x.ndim == 0:
            return x
        values = like.values()
        if x.ndim != 1:
            return x
        if x.shape[0] == len(like):
            coefficient = x[like.packed_batch_indices(device=x.device, dtype=torch.long)]
        elif x.shape[0] == values.shape[0]:
            coefficient = x
        else:
            return x
        packed = coefficient.reshape(values.shape[0], *([1] * (values.ndim - 1)))
        return like.packed_with_static_tail(packed)
    return x[(...,) + (None,) * (like.ndim - x.ndim)]


def _maybe_expand(
    x: Tensor,
    batch: Tensor | None = None,
    like: Tensor | None = None,
) -> Tensor:
    r"""Broadcast a per-sample schedule value over dense or nested batch layouts."""
    if like is None:
        if batch is None:
            return x
        return x[batch]
    if batch is not None:
        if isinstance(x, NestedTensor):
            return x
        coefficient = x[batch] if x.ndim > 0 else x
        if isinstance(like, NestedTensor):
            values = like.values()
            if coefficient.ndim == 1 and values.ndim > 1:
                coefficient = coefficient.reshape(coefficient.shape[0], *([1] * (values.ndim - 1)))
            return like.packed_with_static_tail(coefficient)
        if coefficient.ndim == 1 and like.ndim >= 2:
            leading = math.prod(int(dim) for dim in like.shape[:-1])
            if coefficient.numel() == leading:
                coefficient = coefficient.reshape(*like.shape[:-1])
        return _broadcast_like(coefficient, like)
    return _broadcast_like(x, like)


def _tensor_batch_size(value: Tensor) -> int:
    r"""Return the logical leading batch size of a dense or nested tensor."""
    if isinstance(value, NestedTensor):
        return len(value)
    return int(value.shape[0])


def _existing_mask(residue_mask: Tensor) -> Tensor:
    r"""Return an all-true token mask matching a dense or nested residue-mask layout."""
    return torch.ones_like(residue_mask, dtype=torch.bool)


def _default_frame_state(input: BioEmuInput) -> tuple[Tensor, Tensor]:
    r"""Create or return batch-leading dense or nested frame state for score evaluation."""
    reference = input.single_embeds
    if isinstance(reference, NestedTensor):
        values = reference.values()
        total = int(values.shape[0])
        pos = input.pos if input.pos is not None else reference.packed_with_static_tail(values.new_zeros((total, 3)))
        if input.node_orientations is not None:
            orientations = input.node_orientations
        else:
            eye = torch.eye(3, device=reference.device, dtype=reference.dtype).expand(total, 3, 3).contiguous()
            orientations = reference.packed_with_static_tail(eye)
        return pos, orientations
    batch_size, length = int(reference.shape[0]), int(reference.shape[1])
    pos = input.pos if input.pos is not None else reference.new_zeros((batch_size, length, 3))
    if input.node_orientations is not None:
        orientations = input.node_orientations
    else:
        orientations = (
            torch.eye(3, device=reference.device, dtype=reference.dtype).expand(batch_size, length, 3, 3).contiguous()
        )
    return pos, orientations


def _repeat_bioemu_input(input: BioEmuInput, repeats: int) -> BioEmuInput:
    r"""Repeat complete dense or nested batch elements in interleaved batch-major order."""
    return BioEmuInput(  # type: ignore[call-arg]
        single_embeds=repeat_batch(input.single_embeds, repeats),
        pair_embeds=repeat_batch(input.pair_embeds, repeats),
        node_labels=repeat_batch(input.node_labels, repeats),
        residue_mask=repeat_batch(input.residue_mask, repeats),
        pos=None if input.pos is None else repeat_batch(input.pos, repeats),
        node_orientations=None if input.node_orientations is None else repeat_batch(input.node_orientations, repeats),
        pos_is_known=None if input.pos_is_known is None else repeat_batch(input.pos_is_known, repeats),
    )


def _sample_prior_state(
    sdes: Mapping[str, _Sde],
    batch: BioEmuInput,
    *,
    device: torch.device | str,
    generator: torch.Generator | None,
) -> _SamplerState:
    r"""Sample terminal frame priors for a repeated dense or nested feature batch."""
    reference = batch.single_embeds
    dtype = reference.dtype
    so3_sde = cast(_So3Sde, sdes["node_orientations"])
    if isinstance(reference, NestedTensor):
        total = int(reference.values().shape[0])
        pos_values = sdes["pos"].prior_sampling((total, 3), device=device, dtype=dtype, generator=generator)
        orientation_values = so3_sde.prior_sampling(
            (total, 3, 3),
            device=device,
            dtype=dtype,
            generator=generator,
        )
        return _SamplerState(
            pos=reference.packed_with_static_tail(pos_values),
            node_orientations=reference.packed_with_static_tail(orientation_values),
        )
    batch_size, length = int(reference.shape[0]), int(reference.shape[1])
    total = batch_size * length
    pos_values = sdes["pos"].prior_sampling((total, 3), device=device, dtype=dtype, generator=generator)
    orientation_values = so3_sde.prior_sampling(
        (total, 3, 3),
        device=device,
        dtype=dtype,
        generator=generator,
    )
    return _SamplerState(
        pos=pos_values.reshape(batch_size, length, 3),
        node_orientations=orientation_values.reshape(batch_size, length, 3, 3),
    )


def _first_scalar(value: Tensor) -> Tensor:
    r"""Return the first scalar of a dense or nested schedule tensor."""
    if isinstance(value, NestedTensor):
        return value.values().reshape(-1)[0]
    return value.reshape(-1)[0]


def _expand_time(t: Tensor, batch_size: int) -> Tensor:
    r"""Normalize scalar, per-sample, or nested diffusion times to one value per batch element."""
    if isinstance(t, NestedTensor):
        values = t.values()
        if values.numel() != len(t):
            fail("value_invalid", RequestRef("t", "nested per-graph times"), expected="one scalar per batch element")
        t = values.reshape(len(t))
    if t.ndim == 0:
        t = t.reshape(1)
    if t.shape[0] == 1 and batch_size > 1:
        t = t.expand(batch_size)
    if t.shape[0] != batch_size:
        fail("value_invalid", RequestRef("t", str(tuple(t.shape))), expected=batch_size)
    return t


def _get_score(
    batch: BioEmuInput,
    state: _SamplerState,
    t: Tensor,
    score_model: BioEmuModel,
    sdes: Mapping[str, _Sde],
    generator: torch.Generator | None,
) -> dict[str, Tensor]:
    r"""Evaluate the score network with the released sampler's active dropout."""
    dropout = partial(apply_dropout, p=score_model.config.score_model.dropout, generator=generator)
    pos_output, orientation_output = score_model._score_batch(
        batch, state.pos, state.node_orientations, t, dropout=dropout
    )
    so3_sde = cast(_So3Sde, sdes["node_orientations"])
    node_orientations_score = orientation_output * _maybe_expand(
        so3_sde.get_score_scaling(t),
        like=orientation_output,
    )
    _, pos_std = sdes["pos"].marginal_prob(
        x=torch.ones_like(pos_output),
        t=t,
    )
    pos_score = pos_output / pos_std
    return {"node_orientations": node_orientations_score, "pos": pos_score}


def _call_trajectory_callback(
    callback: Callable[[float, _SamplerState], None] | None,
    time: float,
    state: _SamplerState,
) -> None:
    r"""Report a trajectory snapshot when a callback is supplied."""
    if callback is not None:
        callback(float(time), state)


def _sampling_schedule(
    max_time: float,
    min_time: float,
    num_steps: int,
    device: torch.device | str,
    time_dtype: torch.dtype,
) -> tuple[Tensor, Tensor]:
    r"""Build solver timestamps without low-precision spacing or endpoint cancellation."""
    schedule_dtype = time_dtype
    timesteps = torch.linspace(max_time, min_time, num_steps, device=device, dtype=schedule_dtype)
    dt = -torch.tensor((max_time - min_time) / (num_steps - 1), device=device, dtype=schedule_dtype)
    return timesteps.to(dtype=time_dtype), dt.to(dtype=time_dtype)


def _heun_denoiser(
    *,
    sdes: Mapping[str, _Sde],
    num_steps: int,
    min_time: float,
    max_time: float,
    device: torch.device | str,
    batch: BioEmuInput,
    score_model: BioEmuModel,
    noise_scale: float,
    trajectory_callback: Callable[[float, _SamplerState], None] | None = None,
    generator: torch.Generator | None = None,
) -> _SamplerState:
    r"""Sample from the prior and denoise with the stochastic second-order Heun integrator."""
    if num_steps < 2:
        fail("value_invalid", RequestRef("num_steps", str(num_steps)), expected=">= 2")
    device = torch.device(device)
    if isinstance(score_model, nn.Module):
        score_model = score_model.to(device)
    state = _sample_prior_state(sdes, batch, device=device, generator=generator)
    time_dtype = state.pos.dtype
    timesteps, dt = _sampling_schedule(max_time, min_time, num_steps, device, time_dtype)
    fields = tuple(sdes)
    predictors = _euler_predictor_set(sdes, noise_weight=0.0)
    noisers = _euler_predictor_set(sdes, noise_weight=1.0)
    batch_size = _tensor_batch_size(batch.single_embeds)
    zero_diffusion = torch.zeros((), device=device, dtype=time_dtype)
    one_diffusion = torch.ones((), device=device, dtype=time_dtype)
    _call_trajectory_callback(trajectory_callback, 1.0, state)

    for index in range(num_steps):
        t = timesteps[index].to(device=device, dtype=time_dtype).expand(batch_size)
        t_next = t + dt
        t_hat = t - noise_scale * dt if (index > 0 and t[0] > 0.0 and t[0] < 1.0) else t
        vals_hat: dict[str, Tensor] = {}
        for sde_name in fields:
            vals_hat[sde_name] = noisers[sde_name].forward_sde_step(
                x=getattr(state, sde_name),
                t=t,
                dt=(t_hat - t)[0],
                batch_idx=None,
                generator=generator,
            )[0]
        state_hat = _SamplerState(pos=vals_hat["pos"], node_orientations=vals_hat["node_orientations"])

        score = _get_score(
            batch=batch, state=state_hat, t=t_hat, score_model=score_model, sdes=sdes, generator=generator
        )
        drift_hat: dict[str, Tensor] = {}
        for sde_name in fields:
            drift_hat[sde_name], _ = predictors[sde_name].reverse_drift_and_diffusion(
                x=getattr(state_hat, sde_name),
                t=t_hat,
                batch_idx=None,
                score=score[sde_name],
            )

        updated: dict[str, Tensor] = {}
        for sde_name in fields:
            updated_state, _ = predictors[sde_name].update_given_drift_and_diffusion(
                x=getattr(state_hat, sde_name),
                dt=(t_next - t_hat)[0],
                drift=drift_hat[sde_name],
                diffusion=zero_diffusion,
                generator=generator,
            )
            updated[sde_name] = updated_state
        state = _SamplerState(pos=updated["pos"], node_orientations=updated["node_orientations"])

        if t_next[0] > 0.0:
            score = _get_score(
                batch=batch, state=state, t=t_next, score_model=score_model, sdes=sdes, generator=generator
            )
            drifts: dict[str, Tensor] = {}
            avg_drift: dict[str, Tensor] = {}
            for sde_name in fields:
                drifts[sde_name], _ = predictors[sde_name].reverse_drift_and_diffusion(
                    x=getattr(state, sde_name),
                    t=t_next,
                    batch_idx=None,
                    score=score[sde_name],
                )
                avg_drift[sde_name] = (drifts[sde_name] + drift_hat[sde_name]) / 2.0
            final: dict[str, Tensor] = {}
            for sde_name in fields:
                final_state, _ = predictors[sde_name].update_given_drift_and_diffusion(
                    x=getattr(state_hat, sde_name),
                    dt=(t_next - t_hat)[0],
                    drift=avg_drift[sde_name],
                    diffusion=one_diffusion,
                    generator=generator,
                )
                final[sde_name] = final_state
            state = _SamplerState(pos=final["pos"], node_orientations=final["node_orientations"])
        _call_trajectory_callback(trajectory_callback, float(t_next[0]), state)
    return state


def _time_from_log_snr(sde: _CosineVpSde, log_snr: Tensor) -> Tensor:
    r"""Convert log signal-to-noise ratio back to time for the cosine schedule."""
    compute_dtype = _schedule_dtype(log_snr)
    log_snr_compute = log_snr.to(dtype=compute_dtype)
    f_lambda = -0.5 * torch.log(torch.exp(-2.0 * log_snr_compute) + 1.0)
    cosine = torch.cos(
        torch.tensor(
            math.pi * sde.cosine_offset / 2.0 / (1.0 + sde.cosine_offset),
            device=log_snr.device,
            dtype=compute_dtype,
        )
    )
    exponent = f_lambda + torch.log(cosine)
    acos_argument = torch.exp(exponent).clamp(min=0.0, max=1.0)
    time = 2.0 * (1.0 + sde.cosine_offset) / math.pi * torch.acos(acos_argument) - sde.cosine_offset
    return time.to(dtype=log_snr.dtype)


def _dpm_coefficients(
    pos_sde: _CosineVpSde,
    batch_pos: Tensor,
    t: Tensor,
    t_next: Tensor,
    batch_idx: Tensor | None,
) -> _DpmCoefficients:
    r"""Evaluate DPM-Solver coefficients in the promoted input dtype."""
    compute_dtype = torch.promote_types(batch_pos.dtype, t.dtype)
    work_pos = batch_pos.to(dtype=compute_dtype)
    work_t = t.to(dtype=compute_dtype)
    work_t_next = t_next.to(dtype=compute_dtype)
    signal_scale, noise_std = pos_sde.mean_coeff_and_std(x=work_pos, t=work_t, batch_idx=batch_idx)
    log_snr = torch.log(signal_scale / noise_std)
    next_signal_scale, next_noise_std = pos_sde.mean_coeff_and_std(
        x=work_pos,
        t=work_t_next,
        batch_idx=batch_idx,
    )
    next_log_snr = torch.log(next_signal_scale / next_noise_std)
    log_snr_step = next_log_snr - log_snr
    midpoint_log_snr = (log_snr + next_log_snr) / 2.0
    midpoint_time = _time_from_log_snr(sde=pos_sde, log_snr=midpoint_log_snr)
    midpoint_time = _first_scalar(midpoint_time).expand_as(work_t)
    midpoint_signal_scale, midpoint_noise_std = pos_sde.mean_coeff_and_std(
        x=work_pos,
        t=midpoint_time,
        batch_idx=batch_idx,
    )
    output_dtype = batch_pos.dtype
    return _DpmCoefficients(
        signal_scale=signal_scale.to(dtype=output_dtype),
        noise_std=noise_std.to(dtype=output_dtype),
        next_signal_scale=next_signal_scale.to(dtype=output_dtype),
        next_noise_std=next_noise_std.to(dtype=output_dtype),
        midpoint_signal_scale=midpoint_signal_scale.to(dtype=output_dtype),
        midpoint_noise_std=midpoint_noise_std.to(dtype=output_dtype),
        log_snr_step=log_snr_step.to(dtype=output_dtype),
        midpoint_time=midpoint_time.to(dtype=output_dtype),
    )


def _so3_step(
    so3_sde: _So3Sde,
    node_orientations: Tensor,
    score: Tensor,
    t: Tensor,
    dt: Tensor,
    batch_idx: Tensor | None,
    noise_weight: float,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    r"""Advance the rotational SDE by one reverse step."""
    predictor = _EulerMaruyamaPredictor(
        corruption=so3_sde,
        noise_weight=noise_weight,
        marginal_concentration_factor=1.0,
    )
    drift, diffusion = predictor.reverse_drift_and_diffusion(
        x=node_orientations,
        score=score,
        t=t,
        batch_idx=batch_idx,
    )
    return predictor.update_given_drift_and_diffusion(
        x=node_orientations,
        drift=drift,
        diffusion=diffusion,
        dt=dt,
        generator=generator,
    )


def _predict_midpoint(
    state: _SamplerState,
    coefficients: _DpmCoefficients,
    score_pos: Tensor,
    score_so3: Tensor,
    so3_sde: _So3Sde,
    t: Tensor,
    batch_idx: Tensor | None,
    generator: torch.Generator | None = None,
) -> _SamplerState:
    r"""Predict midpoint translations and rotations for the second-order solver."""
    updated_pos = coefficients.midpoint_signal_scale / coefficients.signal_scale * state.pos + (
        coefficients.midpoint_noise_std
        * coefficients.noise_std
        * (torch.exp(coefficients.log_snr_step / 2.0) - 1.0)
        * score_pos
    )
    so3_sample, _ = _so3_step(
        so3_sde=so3_sde,
        node_orientations=state.node_orientations,
        score=score_so3,
        t=t,
        dt=coefficients.midpoint_time[0] - t[0],
        batch_idx=batch_idx,
        noise_weight=0.0,
        generator=generator,
    )
    return _SamplerState(pos=updated_pos, node_orientations=so3_sample)


def _second_order_step(
    state: _SamplerState,
    coefficients: _DpmCoefficients,
    score_pos_midpoint: Tensor,
    score_so3_t: Tensor,
    score_so3_midpoint: Tensor,
    so3_sde: _So3Sde,
    t: Tensor,
    t_next: Tensor,
    batch_idx: Tensor | None,
    generator: torch.Generator | None = None,
) -> _SamplerState:
    r"""Deterministic second-order DPM-Solver-2 midpoint update."""
    pos_next = coefficients.next_signal_scale / coefficients.signal_scale * state.pos + (
        coefficients.next_noise_std
        * coefficients.midpoint_noise_std
        * (torch.exp(coefficients.log_snr_step) - 1.0)
        * score_pos_midpoint
    )
    dt_hat = t_next[0] - t[0]
    dt_midpoint = coefficients.midpoint_time[0] - t[0]
    score_correction = 0.5 * (score_so3_midpoint - score_so3_t) / dt_midpoint * dt_hat
    so3_sample, _ = _so3_step(
        so3_sde=so3_sde,
        node_orientations=state.node_orientations,
        score=score_so3_midpoint + score_correction,
        t=coefficients.midpoint_time,
        dt=dt_hat,
        batch_idx=batch_idx,
        noise_weight=0.0,
        generator=generator,
    )
    return _SamplerState(pos=pos_next, node_orientations=so3_sample)


def _dpm_solver(
    sdes: Mapping[str, _Sde],
    batch: BioEmuInput,
    num_steps: int,
    score_model: BioEmuModel,
    max_time: float,
    min_time: float,
    device: torch.device | str,
    noise_scale: float = 0.0,
    *,
    record_grad_steps: set[int] | None = None,
    trajectory_callback: Callable[[float, _SamplerState], None] | None = None,
    generator: torch.Generator | None = None,
) -> _SamplerState:
    r"""Unsteered DPM-Solver-2 denoiser on the joint position/SO(3) SDE."""
    grad_is_enabled = torch.is_grad_enabled()
    recorded_steps = set() if record_grad_steps is None else set(record_grad_steps)
    if max_time >= 1.0:
        fail("value_invalid", RequestRef("max_time", str(max_time)), expected="< 1.0")
    if num_steps < 2:
        fail("value_invalid", RequestRef("num_steps", str(num_steps)), expected=">= 2")
    device = torch.device(device)
    if isinstance(score_model, nn.Module):
        score_model = score_model.to(device)
    pos_sde = cast(_CosineVpSde, sdes["pos"])
    so3_sde = cast(_So3Sde, sdes["node_orientations"]).to(device)
    state = _sample_prior_state(sdes, batch, device=device, generator=generator)
    time_dtype = state.pos.dtype
    timesteps, dt = _sampling_schedule(max_time, min_time, num_steps, device, time_dtype)
    fields = tuple(sdes)
    noisers = _euler_predictor_set(sdes, noise_weight=1.0)
    batch_size = _tensor_batch_size(batch.single_embeds)
    _call_trajectory_callback(trajectory_callback, 1.0, state)
    for index in range(num_steps - 1):
        t = timesteps[index].to(device=device, dtype=time_dtype).expand(batch_size)
        t_hat = t - noise_scale * dt if (index > 0 and t[0] > 0.0 and t[0] < 1.0) else t
        t_next = t + dt
        vals_hat: dict[str, Tensor] = {}
        for sde_name in fields:
            vals_hat[sde_name] = noisers[sde_name].forward_sde_step(
                x=getattr(state, sde_name),
                t=t,
                dt=(t_hat - t)[0],
                batch_idx=None,
                generator=generator,
            )[0]
        state_hat = _SamplerState(pos=vals_hat["pos"], node_orientations=vals_hat["node_orientations"])
        with torch.set_grad_enabled(grad_is_enabled and (index in recorded_steps)):
            score = _get_score(
                batch=batch,
                state=state_hat,
                t=t_hat,
                score_model=score_model,
                sdes=sdes,
                generator=generator,
            )
        coefficients = _dpm_coefficients(pos_sde, state_hat.pos, t_hat, t_next, None)
        state_midpoint = _predict_midpoint(
            state=state_hat,
            coefficients=coefficients,
            score_pos=score["pos"],
            score_so3=score["node_orientations"],
            so3_sde=so3_sde,
            t=t_hat,
            batch_idx=None,
            generator=generator,
        )
        with torch.set_grad_enabled(grad_is_enabled and (index in recorded_steps)):
            score_midpoint = _get_score(
                batch=batch,
                state=state_midpoint,
                t=coefficients.midpoint_time,
                score_model=score_model,
                sdes=sdes,
                generator=generator,
            )
        state = _second_order_step(
            state=state_hat,
            coefficients=coefficients,
            score_pos_midpoint=score_midpoint["pos"],
            score_so3_t=score["node_orientations"],
            score_so3_midpoint=score_midpoint["node_orientations"],
            so3_sde=so3_sde,
            t=t_hat,
            t_next=t_next,
            batch_idx=None,
            generator=generator,
        )
        _call_trajectory_callback(trajectory_callback, float(t_next[0]), state)
    return state


@tensorclass
class BioEmuInput:
    r"""
    Prepared batched tensor features for BioEmu.

    ``B`` is the batch size and ``L`` is the residue-axis extent. Prepared single-protein inputs carry
    leading batch size one.

    Attributes:
        single_embeds: Evoformer single representation with width
            ``BioEmuEmbeddingConfig.single_dim`` (384 by default), shape ``(B, L, single_dim)``
            or a batch-first ``NestedTensor`` of per-protein ``(L_i, single_dim)`` elements with
            ``ragged_dims=(0,)``.
        pair_embeds: Dense Evoformer pair representation with shape
            ``(B, L, L, pair_dim)`` or a batch-first ``NestedTensor`` of per-protein
            ``(L_i, L_i, pair_dim)`` elements with ``ragged_dims=(0, 1)``, where ``pair_dim`` is
            ``BioEmuEmbeddingConfig.pair_dim`` (128 by default).
        node_labels: Canonical token classes of ``ofoldx.data.tokenization.TOKENS`` with shape
            ``(B, L)`` or a batch-first ``NestedTensor`` of per-protein ``(L_i,)`` elements.
        residue_mask: Boolean residue mask with shape ``(B, L)`` or a batch-first
            ``NestedTensor`` of per-protein ``(L_i,)`` elements.
        pos: Optional frame translations with shape ``(B, L, 3)`` or a ``NestedTensor`` of
            per-protein ``(L_i, 3)`` elements.
        node_orientations: Optional frame rotations with shape ``(B, L, 3, 3)`` or a
            ``NestedTensor`` of per-protein ``(L_i, 3, 3)`` elements.
        pos_is_known: Optional mask selecting known frame translations when scoring masked contexts.
    """

    single_embeds: Tensor = field(metadata={"ragged_dims": (0,)})
    pair_embeds: Tensor = field(metadata={"ragged_dims": (0, 1)})
    node_labels: Tensor = field(metadata={"ragged_dims": (0,)})
    residue_mask: Tensor = field(metadata={"ragged_dims": (0,)})
    pos: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})
    node_orientations: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})
    pos_is_known: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})

    @property
    def num_residues(self) -> int:
        r"""Number of residues along the sequence axis (the maximum length for a ragged batch)."""
        if isinstance(self.node_labels, NestedTensor):
            sizes = self.node_labels.element_sizes(device=self.node_labels.device, dtype=torch.long)
            return int(sizes[:, 0].max().item())
        return int(self.node_labels.shape[-1])


def _combine_residue_masks(input_mask: Tensor, target_mask: Tensor) -> Tensor:
    r"""Intersect input and target boolean residue masks across dense or nested batches."""
    if isinstance(input_mask, NestedTensor):
        return input_mask.packed_with_static_tail(input_mask.values().bool() & target_mask.values().bool())
    return input_mask.bool() & target_mask.bool()


def _center_frame_positions(pos: Tensor, mask: Tensor) -> Tensor:
    r"""Center dense or nested frame translations over valid residues."""
    with torch.autocast(device_type=pos.device.type, enabled=False):
        active = mask.bool().unsqueeze(-1)
        count = active.to(pos.dtype).sum(dim=-2, keepdim=True).clamp_min(1.0)
        center = torch.where(active, pos, 0.0).sum(dim=-2, keepdim=True) / count
        return torch.where(active, pos - center, 0.0)


def _sample_marginal_with_rotvec(
    so3_sde: _So3Sde,
    rotations: Tensor,
    t: Tensor,
    *,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    r"""Sample ``R_t = R_0 @ exp(omega_vec)`` together with its IGSO(3) tangent score and scaling."""
    _, orientation_sampler, score_scaler = so3_sde._ensure_tables()
    if isinstance(rotations, NestedTensor):
        batch_indices = rotations.packed_batch_indices(device=t.device, dtype=torch.long)
        node_sigma = so3_sde._marginal_std(t)[batch_indices]
        values = rotations.values()
        axes = orientation_sampler.sample_vector(node_sigma.shape[0], 1, generator=generator)
        angles = orientation_sampler._process_angles(
            node_sigma, orientation_sampler.sample_angle(node_sigma, 1, generator=generator)
        )
        rotvec = (axes * angles[..., None]).squeeze(1).to(dtype=values.dtype)
        delta_rot = so3_exp_map(rotvec)
        noisy_values = torch.einsum("nij,njk->nik", values, delta_rot)
        score_true = score_scaler(node_sigma, rotvec).to(dtype=values.dtype)
        scaling = score_scaler.get_score_scaling(node_sigma).to(dtype=values.dtype).unsqueeze(-1)
        return (
            rotations.packed_with_static_tail(noisy_values),
            rotations.packed_with_static_tail(score_true),
            rotations.packed_with_static_tail(scaling),
        )
    flat = rotations.reshape(-1, 3, 3)
    node_count = int(flat.shape[0])
    batch_size = int(rotations.shape[0])
    repeats = node_count // batch_size
    batch_indices = torch.arange(batch_size, device=t.device, dtype=torch.long).repeat_interleave(repeats)
    node_sigma = so3_sde._marginal_std(t)[batch_indices]
    axes = orientation_sampler.sample_vector(node_sigma.shape[0], 1, generator=generator)
    angles = orientation_sampler._process_angles(
        node_sigma, orientation_sampler.sample_angle(node_sigma, 1, generator=generator)
    )
    rotvec = (axes * angles[..., None]).squeeze(1).to(dtype=flat.dtype)
    delta_rot = so3_exp_map(rotvec)
    noisy = torch.einsum("nij,njk->nik", flat, delta_rot).reshape(*rotations.shape)
    score_true = score_scaler(node_sigma, rotvec).to(dtype=flat.dtype).reshape(*rotations.shape[:-2], 3)
    scaling = score_scaler.get_score_scaling(node_sigma).to(dtype=flat.dtype).reshape(*rotations.shape[:-2], 1)
    return noisy, score_true, scaling


@tensorclass
class BioEmuStructureTarget:
    r"""
    Clean backbone frame targets for BioEmu denoising score-matching training.

    Attributes:
        pos: Centered C-alpha frame translations in nanometers (angstroms multiplied by ``0.1``)
            with shape ``(B, L, 3)`` or a batch-first ``NestedTensor`` of ``(L_i, 3)`` elements.
        node_orientations: Proper backbone frame rotation matrices built from ``(N, CA, C)``
            with shape ``(B, L, 3, 3)`` or a batch-first ``NestedTensor`` of ``(L_i, 3, 3)`` elements.
        residue_mask: Boolean mask selecting residues whose ``N``, ``CA``, and ``C`` atoms are
            all observed, with shape ``(B, L)`` or a batch-first ``NestedTensor`` of ``(L_i,)`` elements.
    """

    pos: Tensor = field(metadata={"ragged_dims": (0,)})
    node_orientations: Tensor = field(metadata={"ragged_dims": (0,)})
    residue_mask: Tensor = field(metadata={"ragged_dims": (0,)})


if TYPE_CHECKING:
    _OptionalBioEmuTensor: TypeAlias = Tensor | None
else:
    _OptionalBioEmuTensor = NotRequired[Tensor]


class BioEmuScoreOutput(TensorCollection):
    r"""
    Score-network outputs for one BioEmu batch.

    Dense inputs produce dense fields with shape ``(B, L, 3)`` and the matching ragged input
    produces batch-first ``NestedTensor`` fields over the residue axis. Training calls that
    supply ``target`` also populate the denoising score-matching target and time context.

    Attributes:
        pos: Predicted scaled translation score with shape ``(B, L, 3)`` or ragged equivalent.
        node_orientations: Predicted scaled inverse-rotation score with shape ``(B, L, 3)`` or
            ragged equivalent.
        target_pos: Optional scaled translation DSM target (``-noise``) matching ``pos``.
        target_node_orientations: Optional scaled SO(3) DSM target
            (``igso3_score / score_scaling``) matching ``node_orientations``.
        time: Optional sampled diffusion times with shape ``(B,)``.
        pos_std: Optional VP-SDE marginal standard deviations with shape ``(B,)``.
        orientation_score_scaling: Optional IGSO(3) score-scaling factors matching ``pos``
            without its trailing coordinate axis.
        residue_mask: Optional combined valid-residue mask matching the score layout.
    """

    pos: Tensor
    node_orientations: Tensor
    target_pos: _OptionalBioEmuTensor
    target_node_orientations: _OptionalBioEmuTensor
    time: _OptionalBioEmuTensor
    pos_std: _OptionalBioEmuTensor
    orientation_score_scaling: _OptionalBioEmuTensor
    residue_mask: _OptionalBioEmuTensor


class BioEmuTrajectory(TensorCollection):
    r"""
    Optional reverse-diffusion trajectory retained for trajectory output.

    All fields are tensors and are stored directly in the canonical ``TensorCollection`` source.
    Inherited ``clone``, ``detach``, ``select``, and ``to`` operations move and detach every tensor.

    Attributes:
        times: Diffusion times with batch-leading shape ``(B, T)`` for public model and pipeline
            outputs; per-target rows use shape ``(T,)``.
        pos: Frame translations with leading batch axis.
        node_orientations: Frame rotation matrices with leading batch axis.
    """

    times: Tensor
    pos: Tensor
    node_orientations: Tensor


if TYPE_CHECKING:
    _OptionalBioEmuTrajectory: TypeAlias = BioEmuTrajectory | None
else:
    _OptionalBioEmuTrajectory = NotRequired[BioEmuTrajectory]


class BioEmuSamplingOutput(TensorCollection):
    r"""
    Ensemble of sampled BioEmu backbone frames.

    This output carries only tensor-bearing fields. Sequence and provenance metadata live in the
    pipeline and [`BioEmuFoldResult`][ofoldx.models.bioemu.BioEmuFoldResult] layers. Inherited
    ``clone``, ``detach``, ``select``, and ``to`` operations preserve and move every tensor field.

    Attributes:
        pos: Frame translations in the model's nanometer unit with shape ``(B, num_samples, L, 3)``
            for dense batches, or a batch-leading ``NestedTensor`` of per-protein
            ``(num_samples, L_i, 3)`` elements for ragged batches.
        node_orientations: Frame rotation matrices with matching shapes and trailing ``(3, 3)``.
        trajectory: Optional batch-leading reverse-diffusion trajectory tensor collection.
    """

    pos: Tensor | NestedTensor
    node_orientations: Tensor | NestedTensor
    trajectory: _OptionalBioEmuTrajectory

    @property
    def num_samples(self) -> int:
        r"""Number of sampled structures per input protein."""
        if isinstance(self.pos, NestedTensor):
            return int(self.pos[0].shape[0]) if len(self.pos) else 0
        if self.pos.ndim == 4:
            return int(self.pos.shape[1])
        return int(self.pos.shape[0])


@dataclass(eq=False)
class _SamplerState:
    r"""Batch-leading dense or nested frame state followed by one reverse sampler."""

    pos: Tensor
    node_orientations: Tensor


@dataclass
class _DpmCoefficients:
    r"""Coefficients for one DPM-Solver reverse step."""

    signal_scale: Tensor
    noise_std: Tensor
    next_signal_scale: Tensor
    next_noise_std: Tensor
    midpoint_signal_scale: Tensor
    midpoint_noise_std: Tensor
    log_snr_step: Tensor
    midpoint_time: Tensor
