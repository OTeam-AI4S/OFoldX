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

r"""PyTorch RFdiffusion3 model."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import field
from typing import TYPE_CHECKING, Any, NotRequired, TypeAlias, cast

import torch
from danling.tensors import NestedTensor
from multimolecule.graph import scatter_mean
from tensordict import tensorclass
from torch import Tensor, nn
from torch.nn import functional as F

from ...data.tokenization import (
    STANDARD_AMINO_ACID_TOKENS,
    STANDARD_DNA_TOKENS,
    STANDARD_RNA_TOKENS,
    TOKEN_INDEX,
    TOKENS,
)
from ...errors import RequestRef, fail
from ...functions import pair_mask_from_token_mask
from ...functions.atom.window import atom_to_token_mean
from ...functions.attention import projected_attention as _dispatch_projected_attention
from ...functions.backend import resolve_config_backend
from ...functions.batch import flatten_batch, nested_batch_dim, repeat_batch, unflatten_batch
from ...functions.diffusion.sampling import draw_normal
from ...functions.embedding import RelativePositionBuckets, generate_relative_position_features
from ...modules.embedding import FrozenFourierEmbedding, RelativePositionEmbedder
from ...modules.feedforward import SwiGluFeedForward
from ..base import Model
from ..processing import project_model_coordinates
from ..tensors import TensorCollection
from .config import RfDiffusion3Config

if TYPE_CHECKING:
    OptionalTensor: TypeAlias = Tensor | None
else:
    OptionalTensor = NotRequired[Tensor]


class RfDiffusion3Model(Model):
    r"""
    Design all-atom biomolecular structures and sequences with RFdiffusion3.

    Training ``forward`` accepts [`RfDiffusion3Input`][] and returns [`RfDiffusion3Output`][] from one
    differentiable denoising pass.
    Sampling returns [`RfDiffusion3SamplingOutput`][].
    [`RfDiffusion3Pipeline`][ofoldx.models.rfdiffusion3.RfDiffusion3Pipeline] prepares inputs and
    decodes sampling tensors into public results.

    Args:
        config: Model architecture and inference configuration.

    Notes:
        Input features use the 72 canonical token classes of ``ofoldx.data.tokenization.TOKENS``.
        Prepared features carry a leading example axis ``B`` (dense batch one or dense padded batches;
        ragged batches use batch-first ``NestedTensor`` fields from the shared ``training.collate``).
        ``forward`` performs one denoising step in both training and evaluation modes; full reverse
        diffusion runs only in ``sample``, where ``num_samples`` selects the diffusion-sample axis ``D``.
        Features, projected coordinates, timesteps, schedules, and outputs follow the active model
        floating dtype after ``pipeline.to(dtype=...)`` or model ``.to(dtype)``.

    Examples:
        >>> import torch
        >>> from ofoldx.models.rfdiffusion3 import RfDiffusion3Config, RfDiffusion3Model
        >>> with torch.device("meta"):
        ...     model = RfDiffusion3Model(RfDiffusion3Config())
        >>> model.training
        True
    """

    config_class = RfDiffusion3Config
    config: RfDiffusion3Config

    def __init__(self, config: RfDiffusion3Config | None = None) -> None:
        config = self.config_class() if config is None else config
        config.validate()
        super().__init__(config)
        self.config = config
        token_config = config.token_initializer
        atom_transformer_config = token_config.atom_transformer
        diffusion_config = config.diffusion_module
        self.token_initializer = RfDiffusion3TokenInitializer(
            single_size=config.single_size,
            pair_size=config.pair_size,
            atom_size=config.atom_size,
            atom_pair_size=config.atom_pair_size,
            relative_position_encoding=dict(token_config.relative_position_encoding),
            num_pairformer_blocks=token_config.num_pairformer_blocks,
            pairformer_block=dict(token_config.pairformer_block),
            downcast=dict(diffusion_config.downcast),
            token_features=dict(token_config.token_features),
            atom_features=dict(token_config.atom_features),
            transition_expansion=token_config.transition_expansion,
            atom_transformer={
                "num_blocks": atom_transformer_config.num_blocks,
                "block": dict(atom_transformer_config.atom_transformer_block),
            },
        )
        decoder_config = dict(diffusion_config.atom_attention_decoder)
        decoder_config["upcast"] = dict(diffusion_config.upcast)
        decoder_config["downcast"] = dict(diffusion_config.downcast)
        token_encoder_config = dict(diffusion_config.diffusion_token_encoder)
        token_encoder_config["sigma_data"] = diffusion_config.sigma_data
        self.diffusion_module = RfDiffusion3DiffusionModule(
            atom_size=config.atom_size,
            atom_pair_size=config.atom_pair_size,
            single_size=config.single_size,
            pair_size=config.pair_size,
            token_size=diffusion_config.token_size,
            time_embedding_size=diffusion_config.time_embedding_size,
            sigma_data=diffusion_config.sigma_data,
            prediction_type=diffusion_config.prediction_type,
            num_attention_neighbours=diffusion_config.num_attention_neighbours,
            num_attention_keys=diffusion_config.num_attention_keys,
            num_recycles=diffusion_config.num_recycles,
            num_distance_bins=diffusion_config.num_distance_bins,
            min_distance=diffusion_config.min_distance,
            max_distance=diffusion_config.max_distance,
            atom_attention_encoder=dict(diffusion_config.atom_attention_encoder),
            diffusion_token_encoder=token_encoder_config,
            diffusion_transformer=dict(diffusion_config.diffusion_transformer),
            atom_attention_decoder=decoder_config,
            downcast=dict(diffusion_config.downcast),
        )
        sampler_config = dict(config.sampler)
        self.guidance_features = list(sampler_config.pop("guidance_features", []))
        sampler_class = (
            RfDiffusion3DiffusionSampler if config.sampler.kind == "default" else RfDiffusion3SymmetryDiffusionSampler
        )
        self.sampler = sampler_class(**sampler_config)
        self.post_init()

    def initialize_parameters(self) -> None:
        r"""Apply non-default initialization to module-owned RFdiffusion3 projections and gates."""
        for module in self.modules():
            if isinstance(module, RfDiffusion3FeatureProjection):
                bound = math.sqrt(6.0 / float(module.total_embedding_features + module.output_size))
                nn.init.uniform_(module.weight, -bound, bound)
            elif isinstance(module, RfDiffusion3MultiDimLinear):
                nn.init.xavier_uniform_(module.weight)
            elif isinstance(module, RfDiffusion3GateLinear):
                if module.bias is not None:
                    nn.init.constant_(module.bias, -2.0)
            elif isinstance(module, RfDiffusion3GatedCrossAttention):
                for projection in (
                    module.query_projection,
                    module.key_projection,
                    module.value_projection,
                    module.gate_projection,
                    module.output_projection,
                ):
                    nn.init.xavier_uniform_(projection.weight)

    def forward(
        self,
        input: RfDiffusion3Input,
        target: RfDiffusion3StructureTarget | None = None,
        *,
        noisy_coordinates: Tensor | None = None,
        timestep: Tensor | None = None,
        num_recycles: int | None = None,
        generator: torch.Generator | None = None,
    ) -> RfDiffusion3Output:
        r"""
        Run one differentiable denoising step over a dense or nested batch.

        When ``target`` is supplied and ``noisy_coordinates`` is ``None``, ``forward`` runs
        in EDM training mode: it samples a log-normal noise level :math:`\sigma`, centers and
        randomly rotates the clean target coordinates, adds Gaussian noise on diffused atoms
        while preserving fixed motif coordinates, runs one denoising pass, and attaches
        ``augmented_target_coordinates`` and ``noise_level`` on the output.

        Args:
            input: Prepared batch-leading RFdiffusion3 feature collection. Dense
                padded tensors and batch-first ``NestedTensor`` fields are accepted.
            target: Optional clean coordinate and token truth activating EDM training mode.
            noisy_coordinates: Optional noisy coordinates with shape ``(B, D, L, 3)``
                overriding ``input.noisy_coordinates``.
            timestep: Optional diffusion timesteps with shape ``(B, D)`` overriding
                ``input.timestep``.
            num_recycles: Optional number of shared-weight denoising passes.
            generator: Optional random generator used when sampling training noise and augmentation.

        Returns:
            [`RfDiffusion3Output`][ofoldx.models.rfdiffusion3.RfDiffusion3Output] with
            denoised coordinates and sequence outputs. Nested atom/token inputs return
            matching batch-first ``NestedTensor`` fields.
        """
        if not isinstance(input, RfDiffusion3Input):
            fail("value_invalid", RequestRef("input", type(input).__name__))
        dtype = next(self.parameters()).dtype
        features = _ensure_sequence_masks(cast(dict[str, Any], cast(Any, input).to_dict()), self)
        batch_size = _nested_batch_length(input.atom_to_token)
        num_atoms = int(input.atom_to_token.shape[1])
        augmented_target_coordinates: Tensor | None = None
        if target is not None and noisy_coordinates is None:
            coordinates, noise_level, augmented_target_coordinates = self._corrupt_for_training(
                input, target, batch_size=batch_size, dtype=dtype, timestep=timestep, generator=generator
            )
        else:
            if noisy_coordinates is not None:
                coordinates = _normalize_forward_coordinates(
                    noisy_coordinates, batch_size, num_atoms, dtype=dtype, atom_mask=features["atom_valid"]
                )
            else:
                coordinates = input.noisy_coordinates
            num_samples = int(coordinates.shape[1])
            if timestep is not None:
                noise_level = _normalize_forward_timestep(timestep, batch_size, num_samples, coordinates.device, dtype)
            else:
                noise_level = _normalize_forward_timestep(
                    input.timestep, batch_size, num_samples, coordinates.device, dtype
                )
        initializer_outputs = self.token_initializer(features)
        outputs = self.diffusion_module(
            coordinates,
            noise_level,
            features,
            **initializer_outputs,
            num_recycles=num_recycles,
        )
        out_kwargs: dict[str, Any] = {
            "coordinates": outputs["coordinates"],
            "sequence_logits": outputs.get("sequence_logits"),
            "sequence_indices": outputs.get("sequence_indices"),
            "batch_size": [batch_size],
        }
        if augmented_target_coordinates is not None:
            out_kwargs["augmented_target_coordinates"] = augmented_target_coordinates
            out_kwargs["noise_level"] = noise_level
        return RfDiffusion3Output(**out_kwargs)

    def _corrupt_for_training(
        self,
        input: RfDiffusion3Input,
        target: RfDiffusion3StructureTarget,
        *,
        batch_size: int,
        dtype: torch.dtype,
        timestep: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        r"""Sample log-normal EDM noise level, augment target coordinates, and add noise on diffused atoms."""
        device = input.atom_to_token.device
        num_samples = input.noisy_coordinates.shape[1] if input.noisy_coordinates.ndim == 4 else 1
        if timestep is not None:
            noise_level = _normalize_forward_timestep(timestep, batch_size, num_samples, device, torch.float32)
        else:
            log_sigma = draw_normal((batch_size, num_samples), device=device, dtype=torch.float32, generator=generator)
            noise_level = torch.exp(-1.2 + 1.5 * log_sigma).clamp(1e-4, 160.0)

        with torch.autocast(device_type=device.type, enabled=False):
            coordinates = target.coordinates.to(device=device, dtype=torch.float32)
            observed = target.coordinate_mask.to(device=device, dtype=torch.bool)
            fixed = input.is_motif_atom_with_fixed_coord.to(device=device, dtype=torch.bool)
            layout = input.atom_to_token
            if isinstance(layout, NestedTensor) and (
                not isinstance(coordinates, NestedTensor) or not isinstance(fixed, NestedTensor)
            ):
                batch = layout.packed_batch_indices()
                local = layout.packed_local_indices()
                if not isinstance(coordinates, NestedTensor):
                    coordinates = layout.packed_with_static_tail(coordinates[batch, local])
                    observed = layout.packed_with_static_tail(observed[batch, local])
                if not isinstance(fixed, NestedTensor):
                    fixed = layout.packed_with_static_tail(fixed[batch, local])
            positions = coordinates.unsqueeze(1)
            centered = _mask_nodes(positions - _masked_mean(positions, observed), observed).squeeze(1)
            matrices = draw_normal(
                (batch_size, num_samples, 3, 3), device=device, dtype=torch.float32, generator=generator
            )
            q, _ = torch.linalg.qr(matrices)
            reflected = torch.linalg.det(q) < 0
            first = torch.where(reflected[..., None, None], -q[..., :1], q[..., :1])
            rotation = torch.cat((first, q[..., 1:]), dim=-1)
            augmented = torch.einsum("...lc,...sdc->...lsd", centered, rotation)
            reference = augmented.values() if isinstance(augmented, NestedTensor) else augmented
            noise = draw_normal(reference.shape, device=device, dtype=torch.float32, generator=generator)
            if isinstance(augmented, NestedTensor):
                noise = augmented.packed_like(noise)
            noisy = augmented + noise_level[:, None, :, None] * noise
            noisy = torch.where(fixed[..., None, None], augmented, noisy)
        return noisy.transpose(1, 2).to(dtype), noise_level.to(dtype), augmented.transpose(1, 2).to(dtype)

    @torch.no_grad()
    def sample(
        self,
        input: RfDiffusion3Input,
        *,
        num_samples: int = 8,
        num_recycles: int | None = None,
        num_sampling_steps: int | None = None,
        return_trajectory: bool = False,
        generator: torch.Generator | None = None,
    ) -> RfDiffusion3SamplingOutput:
        r"""
        Sample one or more designs from prepared batched or nested features.

        Args:
            input: Prepared RFdiffusion3 feature collection. Dense padded batches and
                batch-first ragged ``NestedTensor`` batches are supported directly.
            num_samples: Diffusion batch size (number of independently sampled structures per
                example). The diffusion axis of ``noisy_coordinates`` must be ``1`` (expanded
                to ``num_samples``) or exactly ``num_samples``.
            num_recycles: Optional denoising-pass count override.
            num_sampling_steps: Optional reverse-diffusion step-count override.
            return_trajectory: Whether to retain per-step coordinate, timestep, and entropy
                trajectories.
            generator: Optional torch generator used for stochastic sampling.

        Returns:
            [`RfDiffusion3SamplingOutput`][ofoldx.models.rfdiffusion3.RfDiffusion3SamplingOutput]
            with final coordinates ``(B, D, L, 3)`` (or nested atom fields), sequence outputs,
            and optional trajectories.
        """
        if not isinstance(input, RfDiffusion3Input):
            fail("value_invalid", RequestRef("input", type(input).__name__))
        if num_samples < 1:
            fail("value_invalid", RequestRef("num_samples", str(num_samples)), minimum=1)
        if num_sampling_steps is not None:
            num_sampling_steps = int(num_sampling_steps)
            if num_sampling_steps < 2:
                fail(
                    "value_invalid",
                    RequestRef("num_sampling_steps", str(num_sampling_steps)),
                    minimum=2,
                )
        if num_recycles is not None:
            num_recycles = int(num_recycles)
            if num_recycles < 0:
                fail("value_invalid", RequestRef("num_recycles", str(num_recycles)), minimum=0)
        training = [(module, module.training) for module in self.modules()]
        self.eval()
        try:
            prepared_features = _ensure_sequence_masks(cast(dict[str, Any], cast(Any, input).to_dict()), self)
            batch_size = _nested_batch_length(prepared_features["atom_valid"])
            coordinates = _sample_coordinates(input.noisy_coordinates, num_samples, batch_size=batch_size)
            initializer_outputs = self.token_initializer(prepared_features)
            return self._run_sampler(
                prepared_features,
                initializer_outputs,
                coordinates,
                num_sampling_steps=num_sampling_steps,
                num_recycles=num_recycles,
                return_trajectory=return_trajectory,
                generator=generator,
            )
        finally:
            for module, enabled in training:
                module.training = enabled

    def repository_config(self) -> dict[str, Any]:
        r"""Return the JSON-compatible configuration stored in a model repository."""

        def plain(value: Any) -> Any:
            if isinstance(value, Mapping):
                return {str(key): plain(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [plain(item) for item in value]
            if isinstance(value, torch.dtype):
                return str(value).removeprefix("torch.")
            return value

        return plain(self.config)

    def _validate_sampler_features(self, features: Mapping[str, Any]) -> None:
        r"""Require the configured sampler kind and prepared symmetry features to agree."""
        rotations = features.get("symmetry_rotations")
        has_symmetry = rotations is not None and rotations.ndim >= 3 and rotations.shape[-3] > 0
        kind = self.sampler.kind
        if kind == "symmetry" and not has_symmetry:
            fail(
                "value_invalid",
                RequestRef("symmetry_rotations", "missing"),
                reason="symmetry sampling requires prepared symmetry features",
            )
        if kind != "symmetry" and has_symmetry:
            fail(
                "value_invalid",
                RequestRef("symmetry_rotations", "present"),
                reason="symmetry features require sampler.kind='symmetry'",
            )

    def _run_sampler(
        self,
        features: dict[str, Any],
        initializer_outputs: Mapping[str, Tensor],
        coordinates: Tensor,
        *,
        num_sampling_steps: int | None,
        num_recycles: int | None,
        return_trajectory: bool = False,
        generator: torch.Generator | None,
    ) -> RfDiffusion3SamplingOutput:
        r"""Run the configured padded reverse-diffusion sampler."""
        self._validate_sampler_features(features)
        sampler = copy.copy(self.sampler)
        if num_sampling_steps is not None:
            sampler.num_sampling_steps = num_sampling_steps
        if num_recycles is not None:
            sampler.num_recycles = num_recycles
        if sampler.use_classifier_free_guidance and sampler.guidance_scale == 1.0:
            sampler.use_classifier_free_guidance = False
        use_guidance = bool(sampler.use_classifier_free_guidance)
        reference_features = None
        reference_initializer_outputs = None
        if use_guidance:
            reference_features = _cfg_reference(features, self.guidance_features)
            reference_features = _ensure_sequence_masks(reference_features, self)
            reference_initializer_outputs = self.token_initializer(reference_features)

        result = sampler.sample(
            coordinates=coordinates,
            features=features,
            initializer_outputs=initializer_outputs,
            diffusion_module=self.diffusion_module,
            reference_features=reference_features,
            reference_initializer_outputs=reference_initializer_outputs,
            return_trajectory=return_trajectory,
            generator=generator,
        )
        return _sampling_output(result)


class RfDiffusion3DiffusionModule(nn.Module):
    r"""RFdiffusion3 denoising network operating on all-atom coordinates and tokens."""

    def __init__(
        self,
        *,
        atom_size: int,
        atom_pair_size: int,
        token_size: int,
        single_size: int,
        pair_size: int,
        time_embedding_size: int,
        sigma_data: float,
        prediction_type: str,
        num_attention_neighbours: int,
        num_attention_keys: int,
        num_recycles: int,
        num_distance_bins: int,
        min_distance: float,
        max_distance: float,
        atom_attention_encoder: Mapping[str, Any],
        diffusion_token_encoder: Mapping[str, Any],
        diffusion_transformer: Mapping[str, Any],
        atom_attention_decoder: Mapping[str, Any],
        downcast: Mapping[str, Any],
    ) -> None:
        super().__init__()
        self.sigma_data = sigma_data
        self.atom_size = atom_size
        self.atom_pair_size = atom_pair_size
        self.token_size = token_size
        self.single_size = single_size
        self.pair_size = pair_size
        self.prediction_type = prediction_type
        self.num_attention_neighbours = num_attention_neighbours
        self.num_attention_keys = num_attention_keys
        self.num_recycles = num_recycles
        self.num_distance_bins = num_distance_bins
        self.min_distance = min_distance
        self.max_distance = max_distance
        self.noisy_position_projection = nn.Linear(3, atom_size, bias=False)
        self.time_fourier_embeddings = nn.ModuleList(
            [FrozenFourierEmbedding(time_embedding_size), FrozenFourierEmbedding(time_embedding_size)]
        )
        self.time_projections = nn.ModuleList(
            [
                nn.Sequential(nn.RMSNorm(time_embedding_size), nn.Linear(time_embedding_size, atom_size, bias=False)),
                nn.Sequential(nn.RMSNorm(time_embedding_size), nn.Linear(time_embedding_size, single_size, bias=False)),
            ]
        )
        self.atom_conditioning_projection = nn.Sequential(
            nn.RMSNorm(atom_size),
            nn.Linear(atom_size, atom_size, bias=False),
        )
        self.coordinate_pooler = RfDiffusion3CoordinatePooler(token_size)
        self.atom_to_single = RfDiffusion3AtomDowncast(
            atom_size=atom_size,
            token_size=single_size,
            conditioning_size=None,
            **dict(downcast),
        )
        self.atom_encoder = RfDiffusion3AtomAttentionEncoder(
            atom_size=atom_size,
            conditioning_size=atom_size,
            atom_pair_size=atom_pair_size,
            **dict(atom_attention_encoder),
        )
        self.atom_to_token = RfDiffusion3AtomDowncast(
            atom_size=atom_size,
            token_size=token_size,
            conditioning_size=single_size,
            **dict(downcast),
        )
        self.token_encoder = RfDiffusion3DiffusionTokenEncoder(
            single_size=single_size,
            pair_size=pair_size,
            atom_pair_size=atom_pair_size,
            num_distance_bins=num_distance_bins,
            min_distance=min_distance,
            max_distance=max_distance,
            **dict(diffusion_token_encoder),
        )
        self.token_transformer = RfDiffusion3DiffusionTransformer(
            token_size=token_size,
            token_pair_size=pair_size,
            single_size=single_size,
            **dict(diffusion_transformer),
        )
        self.decoder = RfDiffusion3AtomAttentionDecoder(
            atom_size=atom_size,
            atom_pair_size=atom_pair_size,
            token_size=token_size,
            single_size=single_size,
            **dict(atom_attention_decoder),
        )
        self.coordinate_update_projection = nn.Sequential(
            nn.RMSNorm((atom_size,)),
            nn.Linear(atom_size, 3, bias=False),
        )
        self.sequence_head = RfDiffusion3SequenceHead(token_size)

    def forward(
        self,
        noisy_coordinates: Tensor,
        timestep: Tensor,
        features: Mapping[str, Any],
        *,
        atom_initial: Tensor,
        atom_conditioning: Tensor,
        atom_pair: Tensor,
        single: Tensor,
        pair: Tensor,
        num_recycles: int | None = None,
    ) -> dict[str, Tensor]:
        r"""
        Denoise all-atom coordinates on native batch axes.

        Args:
            noisy_coordinates: Noisy coordinates with shape ``(B, D, L, 3)``.
            timestep: EDM noise levels with shape ``(B, D)``.
            features: Prepared feature mapping with leading B axis.
            atom_initial: Initial per-atom hidden state.
            atom_conditioning: Initial per-atom conditioning state.
            atom_pair: Initial atom-pair state.
            single: Initial token single state.
            pair: Initial token-pair state.
            num_recycles: Optional denoising-pass count override.

        Returns:
            Canonical denoising outputs with coordinates, sequence logits and sequence indices.
        """
        model_dtype = self.noisy_position_projection.weight.dtype
        features = _prepare_feature_mapping(features, dtype=model_dtype)
        noisy_coordinates = noisy_coordinates.to(device=features["atom_to_token"].device, dtype=model_dtype)
        timestep = timestep.to(dtype=model_dtype)
        return _denoise(
            self,
            noisy_coordinates,
            timestep,
            features,
            atom_initial,
            atom_conditioning,
            atom_pair,
            single,
            pair,
            num_recycles=num_recycles,
        )

    def scale_positions_in(self, noisy_coordinates: Tensor, timestep: Tensor) -> Tensor:
        r"""Scale noisy coordinates according to the configured prediction parameterisation."""
        timestep = _broadcast_timestep(timestep).to(device=noisy_coordinates.device, dtype=noisy_coordinates.dtype)
        if self.prediction_type == "edm":
            denominator = torch.sqrt(timestep**2 + self.sigma_data**2)
            return noisy_coordinates / denominator
        if self.prediction_type == "unconditioned":
            return torch.zeros_like(noisy_coordinates)
        if self.prediction_type == "noise_pred":
            return noisy_coordinates
        fail("value_invalid", RequestRef("prediction_type", str(self.prediction_type)))

    def scale_positions_out(self, coordinate_update: Tensor, noisy_coordinates: Tensor, timestep: Tensor) -> Tensor:
        r"""Convert the raw network output into denoised coordinates."""
        timestep = _broadcast_timestep(timestep).to(device=noisy_coordinates.device, dtype=noisy_coordinates.dtype)
        if self.prediction_type == "edm":
            denominator = self.sigma_data**2 + timestep**2
            noisy_scale = self.sigma_data**2 / denominator
            update_scale = self.sigma_data * timestep / torch.sqrt(denominator)
            return noisy_scale * noisy_coordinates + update_scale * coordinate_update
        if self.prediction_type == "unconditioned":
            return coordinate_update
        if self.prediction_type == "noise_pred":
            return noisy_coordinates + coordinate_update
        fail("value_invalid", RequestRef("prediction_type", str(self.prediction_type)))

    def embed_timestep(self, timestep: Tensor, index: int) -> Tensor:
        r"""Embed per-atom diffusion times through a Fourier branch, masking zero times."""
        min_value = torch.finfo(timestep.dtype).tiny
        embedding = self.time_fourier_embeddings[index](
            0.25 * torch.log(torch.clamp(timestep, min=min_value) / self.sigma_data)
        )
        projected = self.time_projections[index](embedding)
        return projected * (timestep > 0).to(dtype=projected.dtype).unsqueeze(-1)


class RfDiffusion3TokenInitializer(nn.Module):
    r"""Embed token and atom features into the initial diffusion states."""

    def __init__(
        self,
        single_size: int,
        pair_size: int,
        atom_size: int,
        atom_pair_size: int,
        relative_position_encoding: Mapping[str, Any],
        num_pairformer_blocks: int,
        pairformer_block: Mapping[str, Any],
        downcast: Mapping[str, Any],
        token_features: Mapping[str, int | None],
        atom_features: Mapping[str, int | None],
        atom_transformer: Mapping[str, Any],
        transition_expansion: int = 2,
    ) -> None:
        super().__init__()
        self.gradient_checkpointing = False
        self.token_feature_embedder = RfDiffusion3FeatureEmbedder(token_features, single_size)
        self.token_transition = RfDiffusion3Transition(single_size, expansion=transition_expansion)
        self.atom_feature_embedder = RfDiffusion3FeatureEmbedder(atom_features, single_size)
        self.atom_to_token = RfDiffusion3AtomDowncast(
            atom_size=single_size,
            token_size=single_size,
            conditioning_size=None,
            **dict(downcast),
        )
        self.atom_transition = RfDiffusion3Transition(single_size, expansion=transition_expansion)
        self.single_projection = nn.Sequential(
            nn.RMSNorm(single_size),
            nn.Linear(single_size, single_size, bias=False),
        )
        self.pair_left_projection = nn.Linear(single_size, pair_size, bias=False)
        self.pair_right_projection = nn.Linear(single_size, pair_size, bias=False)
        self.max_residue_offset = int(relative_position_encoding["max_residue_offset"])
        self.max_chain_offset = int(relative_position_encoding["max_chain_offset"])
        self.num_token_position_bins = 2 * self.max_residue_offset + 3
        chain_bins = 2 * self.max_chain_offset + 2
        relative_input_size = 2 * self.num_token_position_bins + 1 + chain_bins
        self.relative_position_embedding = RelativePositionEmbedder(
            input_size=relative_input_size,
            pair_size=pair_size,
        )
        self.token_bond_projection = nn.Linear(1, pair_size, bias=False)
        self.reference_frame_pair_embedder = RfDiffusion3PairDistanceEmbedder(pair_size, embed_frame=False)
        self.pairformer_blocks = nn.ModuleList(
            [
                RfDiffusion3PairformerBlock(
                    single_size=single_size,
                    pair_size=pair_size,
                    **dict(pairformer_block),
                )
                for _ in range(num_pairformer_blocks)
            ]
        )
        self.relative_position_embedding_refine = RelativePositionEmbedder(
            input_size=relative_input_size,
            pair_size=pair_size,
        )
        self.pair_merge_projection = nn.Sequential(
            nn.RMSNorm(pair_size * 2),
            nn.Linear(pair_size * 2, pair_size, bias=False),
        )
        self.pair_transitions = nn.ModuleList(
            [RfDiffusion3Transition(pair_size, expansion=transition_expansion) for _ in range(2)]
        )
        self.atom_state_embedder = RfDiffusion3FeatureEmbedder(atom_features, atom_size)
        self.single_to_atom_projection = nn.Sequential(
            nn.RMSNorm(single_size),
            nn.Linear(single_size, atom_size, bias=False),
        )
        self.motif_distance_embedder = RfDiffusion3SinusoidalDistanceEmbedder(atom_pair_size=atom_pair_size)
        self.reference_distance_embedder = RfDiffusion3PairDistanceEmbedder(atom_pair_size, embed_frame=False)
        self.atom_pair_left_projection = nn.Sequential(
            nn.ReLU(),
            nn.Linear(atom_size, atom_pair_size, bias=False),
        )
        self.atom_pair_right_projection = nn.Sequential(
            nn.ReLU(),
            nn.Linear(atom_size, atom_pair_size, bias=False),
        )
        self.pair_to_atom_pair_projection = nn.Sequential(
            nn.RMSNorm(pair_size),
            nn.Linear(pair_size, atom_pair_size, bias=False),
        )
        self.atom_pair_feed_forward = nn.Sequential(
            nn.ReLU(),
            nn.Linear(atom_pair_size, atom_pair_size, bias=False),
            nn.ReLU(),
            nn.Linear(atom_pair_size, atom_pair_size, bias=False),
            nn.ReLU(),
            nn.Linear(atom_pair_size, atom_pair_size, bias=False),
        )
        self.atom_pair_projection = nn.Linear(atom_pair_size, atom_pair_size, bias=False)
        self.atom_pair_to_pair_projection = nn.Linear(atom_pair_size, pair_size, bias=False)
        if int(atom_transformer["num_blocks"]) > 0:
            self.atom_transformer: RfDiffusion3AtomAttentionEncoder | None = RfDiffusion3AtomAttentionEncoder(
                atom_size=atom_size,
                conditioning_size=None,
                atom_pair_size=atom_pair_size,
                atom_transformer_block=dict(atom_transformer["block"]),
                num_blocks=int(atom_transformer["num_blocks"]),
            )
        else:
            self.atom_transformer = None

    def forward(self, features: Mapping[str, Any]) -> Mapping[str, Tensor]:
        r"""Compute initial token and atom representations from batched prepared features."""
        features = _prepare_feature_mapping(features, dtype=self.pair_left_projection.weight.dtype)
        return _initialize_tokens(self, features)

    def _relative_position_buckets(self, features: Mapping[str, Tensor]) -> RelativePositionBuckets:
        r"""Build canonical relative-position buckets from token metadata."""
        chain_index = features["chain_index"]
        cyclic_period: Tensor | NestedTensor | None = None
        cyclic_ids = features.get("cyclic_asym_ids")
        if cyclic_ids is not None and cyclic_ids.numel() > 0:
            cyclic_ids = cyclic_ids.long()
            if isinstance(cyclic_ids, NestedTensor):
                cyclic_nested = cast(NestedTensor, cyclic_ids)
                chain = cast(NestedTensor, chain_index.long())
                residue = cast(NestedTensor, features["residue_index"].long())
                token_valid = cast(NestedTensor, features["token_valid"].bool())
                device = chain.device
                batch_count = int(chain.shape[0])
                c_values = cyclic_nested.values().long()
                c_batch = cyclic_nested.packed_batch_indices(device=device)
                c_offsets = cyclic_nested.packed_offsets(device=device, dtype=torch.long)
                c_local = torch.arange(c_values.shape[0], device=device) - c_offsets[c_batch]
                max_columns = int(cyclic_nested.element_sizes()[:, 0].max().item()) if c_values.numel() else 0
                token_batch = chain.packed_batch_indices(device=device)
                chain_values = chain.values()
                residue_values = residue.values()
                valid_values = token_valid.values().bool()
                period_values = torch.zeros_like(residue_values)
                for column in range(max_columns):
                    column_mask = c_local == column
                    if not bool(column_mask.any()):
                        continue
                    ids_column = torch.full((batch_count,), -1, dtype=torch.long, device=device)
                    ids_column[c_batch[column_mask]] = c_values[column_mask]
                    token_ids = ids_column[token_batch]
                    selected = (token_ids >= 0) & valid_values & (chain_values == token_ids)
                    if bool(selected.any()):
                        lengths = torch.zeros((batch_count,), dtype=torch.long, device=device).scatter_reduce_(
                            0,
                            token_batch[selected],
                            residue_values[selected] + 1,
                            reduce="amax",
                            include_self=True,
                        )
                        period_values[selected] = lengths[token_batch[selected]]
                cyclic_period = residue.packed_with_static_tail(period_values)
            else:
                cyclic_tensor = cast(Tensor, cyclic_ids)
                if cyclic_tensor.ndim == 1:
                    cyclic_tensor = cyclic_tensor.unsqueeze(0)
                cyclic_period_dense = torch.zeros_like(cast(Tensor, features["residue_index"]))
                valid_token = cast(Tensor, features["token_valid"])
                for index in range(cyclic_tensor.shape[1]):
                    ids = cyclic_tensor[:, index]
                    active = (ids >= 0) & valid_token.any(-1)
                    selected = active[:, None] & (chain_index == ids[:, None])
                    lengths = torch.where(selected, features["residue_index"] + 1, 0).amax(-1)
                    cyclic_period_dense = torch.where(
                        selected,
                        lengths[:, None].expand_as(cyclic_period_dense),
                        cyclic_period_dense,
                    )
                cyclic_period = cyclic_period_dense
        buckets = generate_relative_position_features(
            residue_index=features["residue_index"],
            chain_index=chain_index,
            entity_index=features["entity_id"],
            symmetry_index=features["symmetry_copy_index"],
            token_index=features["token_index"],
            cyclic_period=cyclic_period,
            max_relative_residue=self.max_residue_offset,
            max_relative_chain=self.max_chain_offset,
            chain_gate="same_entity",
            dtype=self.relative_position_embedding.output_projection.weight.dtype,
        )
        unindexed = features["unindexing_pair_mask"].bool()
        buckets.residue_bucket = torch.where(unindexed, self.num_token_position_bins - 1, buckets.residue_bucket)
        buckets.token_bucket = torch.where(unindexed, self.num_token_position_bins - 1, buckets.token_bucket)
        buckets.residue_size = self.num_token_position_bins
        buckets.chain_size = 2 * self.max_chain_offset + 2
        return buckets


class RfDiffusion3FeatureEmbedder(nn.Module):
    r"""Sum factorised linear embeddings of named one-dimensional features."""

    def __init__(self, features: Mapping[str, int | None], output_size: int) -> None:
        super().__init__()
        self.features = {name: size for name, size in features.items() if size is not None}
        total_input_size = sum(size for size in self.features.values() if size is not None)
        self.feature_projections = nn.ModuleDict(
            {
                name: RfDiffusion3FeatureProjection(size, total_input_size, output_size)
                for name, size in self.features.items()
                if size is not None
            }
        )

    def forward(self, features: Mapping[str, Tensor], length: int) -> Tensor:
        r"""Project each named feature flat to ``length`` positions and sum the contributions."""
        reference = next(
            (v for name in self.feature_projections if isinstance((v := features[name]), NestedTensor)),
            None,
        )
        parts: list[Tensor] = []
        for name, projection in self.feature_projections.items():
            layer = cast(nn.Linear, projection)
            value = features[name].to(dtype=layer.weight.dtype)
            if reference is not None:
                if isinstance(value, NestedTensor):
                    value = reference.packed_with_static_tail(value.values().reshape(length, layer.in_features))
                else:
                    batch = reference.packed_batch_indices(device=value.device)
                    local = reference.packed_local_indices()
                    value = reference.packed_with_static_tail(
                        value[batch, local].reshape(batch.numel(), layer.in_features)
                    )
                parts.append(layer(value))
            else:
                parts.append(layer(value.reshape(length, layer.in_features)))
        if reference is not None:
            total = parts[0]
            for item in parts[1:]:
                total = total + item
            return total
        return torch.stack(parts).sum(dim=0)


class RfDiffusion3FeatureProjection(nn.Linear):
    r"""One input block of a factorised embedding with Xavier-scaled weights."""

    def __init__(
        self,
        input_size: int,
        total_embedding_features: int,
        output_size: int,
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        self.total_embedding_features = total_embedding_features
        self.output_size = output_size
        super().__init__(input_size, output_size, bias=False, device=device, dtype=dtype)


class RfDiffusion3PairDistanceEmbedder(nn.Module):
    r"""Pairwise relative-position or inverse-distance pair feature embedder."""

    def __init__(self, pair_size: int, embed_frame: bool = True) -> None:
        super().__init__()
        self.include_frame_features = embed_frame
        if embed_frame:
            self.displacement_projection = nn.Linear(3, pair_size, bias=False)
        self.inverse_distance_projection = nn.Linear(1, pair_size, bias=False)
        self.mask_projection = nn.Linear(1, pair_size, bias=False)

    def forward(self, reference_positions: Tensor, valid_mask: Tensor) -> Tensor:
        displacement = reference_positions.unsqueeze(-2) - reference_positions.unsqueeze(-3)
        if self.include_frame_features:
            return self._embed_relative_frame(displacement, valid_mask)
        norm = torch.linalg.norm(displacement, dim=-1, keepdim=True) ** 2
        norm = torch.clamp(norm, min=1e-6)
        inverse_distance = 1 / (1 + norm)
        pair = self.inverse_distance_projection(inverse_distance) * valid_mask
        pair = pair + self.mask_projection(valid_mask.to(pair.dtype)) * valid_mask
        return pair

    def _embed_relative_frame(self, displacement: Tensor, valid_mask: Tensor) -> Tensor:
        r"""Embed relative displacement vectors and valid masks following AlphaFold 3."""
        pair = self.displacement_projection(displacement) * valid_mask
        inverse_distance = 1 / (1 + torch.linalg.norm(displacement, dim=-1, keepdim=True) ** 2)
        pair = pair + self.inverse_distance_projection(inverse_distance) * valid_mask
        pair = pair + self.mask_projection(valid_mask.to(pair.dtype)) * valid_mask
        return pair


class RfDiffusion3SinusoidalDistanceEmbedder(nn.Module):
    r"""Sinusoidal pairwise distance embedding with a learned valid-mask bias."""

    def __init__(self, atom_pair_size: int, num_frequencies: int = 32) -> None:
        super().__init__()
        if atom_pair_size % 2:
            fail(
                "value_invalid",
                RequestRef("atom_pair_size", str(atom_pair_size)),
                reason="output embedding width must be even",
            )
        self.num_frequencies = num_frequencies
        self.atom_pair_size = atom_pair_size
        self.distance_projection = nn.Linear(2 * num_frequencies, atom_pair_size, bias=False)
        self.mask_projection = nn.Linear(1, atom_pair_size, bias=False)

    def forward(self, positions: Tensor, valid_mask: Tensor) -> Tensor:
        displacement = positions.unsqueeze(-2) - positions.unsqueeze(-3)
        distances = torch.linalg.norm(displacement, dim=-1)
        half_dim = self.num_frequencies
        frequency = torch.exp(
            -math.log(10000.0) * torch.arange(0, half_dim, dtype=distances.dtype, device=distances.device) / half_dim
        )
        angles = distances.unsqueeze(-1) * frequency
        sincos = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        pair = self.distance_projection(sincos) * valid_mask
        pair = pair + self.mask_projection(valid_mask.to(pair.dtype)) * valid_mask
        return pair


class RfDiffusion3AtomAttentionEncoder(nn.Module):
    r"""Local atom transformer over token-grouped atom features."""

    def __init__(
        self,
        atom_size: int,
        conditioning_size: int | None,
        atom_pair_size: int,
        atom_transformer_block: Mapping[str, Any],
        num_blocks: int,
    ) -> None:
        super().__init__()
        self.gradient_checkpointing = False
        self.blocks = nn.ModuleList(
            [
                RfDiffusion3ConditionedBlock(
                    atom_size=atom_size,
                    conditioning_size=conditioning_size,
                    atom_pair_size=atom_pair_size,
                    **dict(atom_transformer_block),
                )
                for _ in range(num_blocks)
            ]
        )

    _gradient_checkpointing_func: Callable[..., Any]

    def forward(
        self,
        hidden: Tensor,
        conditioning: Tensor | None,
        pair: Tensor | None,
        *,
        indices: Tensor | None = None,
        features: Mapping[str, Tensor] | None = None,
        coordinates: Tensor | None = None,
        full: bool = False,
    ) -> Tensor:
        for block in self.blocks:
            if _checkpoint_enabled(self):
                hidden = self._gradient_checkpointing_func(
                    block.__call__,
                    hidden,
                    conditioning,
                    pair,
                    indices=indices,
                    features=features,
                    coordinates=coordinates,
                    full=full,
                )
            else:
                hidden = block(
                    hidden,
                    conditioning,
                    pair,
                    indices=indices,
                    features=features,
                    coordinates=coordinates,
                    full=full,
                )
        return hidden


class RfDiffusion3DiffusionTokenEncoder(nn.Module):
    r"""Encode noisy coordinates, self-distogram and initial token states."""

    def __init__(
        self,
        single_size: int,
        pair_size: int,
        atom_pair_size: int,
        sigma_data: float,
        num_pairformer_blocks: int,
        pairformer_block: Mapping[str, Any],
        use_distogram: bool,
        use_self: bool,
        use_sinusoidal_distogram_embedder: bool = True,
        num_distance_bins: int = 65,
        min_distance: float = 1.0,
        max_distance: float = 30.0,
        transition_expansion: int = 2,
    ) -> None:
        super().__init__()
        self.gradient_checkpointing = False
        self.single_transitions = nn.ModuleList(
            [RfDiffusion3Transition(single_size, expansion=transition_expansion) for _ in range(2)]
        )
        self.num_distogram_bins = num_distance_bins
        self.min_distance = min_distance
        self.max_distance = max_distance
        self.use_self = use_self
        self.use_distogram = use_distogram
        self.use_sinusoidal_distogram_embedder = use_sinusoidal_distogram_embedder
        num_noise_bins = self.num_distogram_bins
        self.distance_sigma_data = sigma_data
        if self.use_distogram and self.use_sinusoidal_distogram_embedder:
            self.distance_embedder = RfDiffusion3SinusoidalDistanceEmbedder(atom_pair_size=pair_size)
            num_noise_bins = pair_size
        concatenated_size = (
            pair_size + int(self.use_distogram) * num_noise_bins + int(self.use_self) * self.num_distogram_bins
        )
        self.pair_projection = nn.Sequential(
            nn.RMSNorm(concatenated_size),
            nn.Linear(concatenated_size, pair_size, bias=False),
        )
        self.pair_transitions = nn.ModuleList(
            [RfDiffusion3Transition(pair_size, expansion=transition_expansion) for _ in range(2)]
        )
        self.pairformer_blocks = nn.ModuleList(
            [
                RfDiffusion3PairformerBlock(
                    single_size=single_size,
                    pair_size=pair_size,
                    **dict(pairformer_block),
                )
                for _ in range(num_pairformer_blocks)
            ]
        )

    def forward(
        self,
        features: Mapping[str, Any],
        coordinates: Tensor,
        single_initial: Tensor,
        pair_initial: Tensor,
        self_pair_distogram: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        r"""Encode the diffusion pair and single states on native batch axes."""
        prepared_features = _prepare_feature_mapping(features, dtype=next(self.parameters()).dtype)
        if coordinates.ndim != 3 or coordinates.shape[-1] != 3:
            fail(
                "value_invalid",
                RequestRef("coordinates", f"shape={tuple(coordinates.shape)}"),
                expected="(N, L, 3)",
            )
        token_valid = prepared_features["token_valid"]
        atom_valid = prepared_features["atom_valid"]
        single = single_initial
        for transition in self.single_transitions:
            single = _mask_nodes(single + _run_transition(self, transition, single), token_valid)
        parts: list[Tensor] = [pair_initial]
        if self.use_distogram:
            representative_coordinates = _token_coordinates(coordinates, prepared_features)
            if self.use_sinusoidal_distogram_embedder:
                fixed_atoms = prepared_features["is_motif_atom_with_fixed_coord"].bool() & atom_valid
                fixed = (
                    _gather_nodes(fixed_atoms.unsqueeze(-1), prepared_features["representative_atom"]).squeeze(-1) > 0
                )
                same_time = fixed.unsqueeze(-1) == fixed.unsqueeze(-2)
                valid = same_time & _pair_valid(token_valid)
                distances = self.distance_embedder(representative_coordinates, valid.unsqueeze(-1))
            else:
                distances = _bucketize_scaled_distogram(
                    representative_coordinates,
                    min_distance=self.min_distance,
                    max_distance=self.max_distance,
                    sigma_data=self.distance_sigma_data,
                    num_distogram_bins=self.num_distogram_bins,
                )
                distances = _mask_pairs(distances, token_valid)
            parts.append(_mask_pairs(distances, token_valid))
        if self.use_self:
            pair_distogram = self_pair_distogram
            if pair_distogram is None:
                if isinstance(pair_initial, NestedTensor):
                    pair_distogram = pair_initial.packed_with_static_tail(
                        torch.zeros(
                            (pair_initial.values().shape[0], self.num_distogram_bins),
                            dtype=pair_initial.dtype,
                            device=pair_initial.device,
                        )
                    )
                else:
                    pair_distogram = pair_initial.new_zeros(*pair_initial.shape[:-1], self.num_distogram_bins)
            parts.append(_mask_pairs(pair_distogram, token_valid))
        pair = _mask_pairs(self.pair_projection(torch.cat(parts, dim=-1)), token_valid)
        for transition in self.pair_transitions:
            pair = _mask_pairs(pair + _run_transition(self, transition, pair), token_valid)
        for block in self.pairformer_blocks:
            next_single, pair = _run_pairformer(self, block, single, pair, token_valid)
            single = next_single if next_single is not None else single
        return single, pair


class RfDiffusion3DiffusionTransformer(nn.Module):
    r"""Sequence-local token transformer with structure-derived attention indices."""

    def __init__(
        self,
        token_size: int,
        token_pair_size: int,
        single_size: int,
        num_blocks: int,
        transformer_block: Mapping[str, Any],
        num_registers: int | None = None,
        num_local_tokens: int = 8,
        num_attention_keys: int = 32,
    ) -> None:
        super().__init__()
        if num_registers not in (None, 0):
            fail(
                "model_capacity",
                RequestRef("num_registers", str(num_registers)),
                reason="register tokens are not represented",
            )
        self.gradient_checkpointing = False
        self.num_local_tokens = num_local_tokens
        self.num_attention_keys = num_attention_keys
        self.blocks = nn.ModuleList(
            [
                RfDiffusion3ConditionedBlock(
                    atom_size=token_size,
                    conditioning_size=single_size,
                    atom_pair_size=token_pair_size,
                    **dict(transformer_block),
                )
                for _ in range(num_blocks)
            ]
        )

    _gradient_checkpointing_func: Callable[..., Any]

    def forward(
        self,
        token_inputs: Tensor,
        single: Tensor,
        pair: Tensor,
        features: Mapping[str, Tensor],
        coordinates: Tensor,
        full: bool = False,
    ) -> Tensor:
        indices = _create_attention_indices(
            coordinates=coordinates,
            features=features,
            atom_to_token=torch.arange(token_inputs.shape[1], device=token_inputs.device),
            num_attention_keys=self.num_attention_keys,
            num_attention_neighbours=self.num_local_tokens,
        )
        for block in self.blocks:
            if _checkpoint_enabled(self):
                token_inputs = self._gradient_checkpointing_func(
                    block.__call__, token_inputs, single, pair, indices=indices, full=full
                )
            else:
                token_inputs = block(token_inputs, single, pair, indices=indices, full=full)
        return token_inputs


class RfDiffusion3AtomAttentionDecoder(nn.Module):
    r"""Upcast, atom-transformer and downcast decoder loop."""

    def __init__(
        self,
        atom_size: int,
        atom_pair_size: int,
        token_size: int,
        single_size: int,
        atom_transformer_block: Mapping[str, Any],
        upcast: Mapping[str, Any],
        downcast: Mapping[str, Any],
        num_blocks: int,
    ) -> None:
        super().__init__()
        self.gradient_checkpointing = False
        self.num_blocks = num_blocks
        self.upcast = nn.ModuleList(
            [
                RfDiffusion3AtomUpcast(token_size=token_size, atom_size=atom_size, **dict(upcast))
                for _ in range(num_blocks)
            ]
        )
        self.atom_transformer = nn.ModuleList(
            [
                RfDiffusion3ConditionedBlock(
                    atom_size=atom_size,
                    conditioning_size=atom_size,
                    atom_pair_size=atom_pair_size,
                    **dict(atom_transformer_block),
                )
                for _ in range(num_blocks)
            ]
        )
        self.downcast = RfDiffusion3AtomDowncast(
            atom_size=atom_size,
            token_size=token_size,
            conditioning_size=single_size,
            **dict(downcast),
        )

    _gradient_checkpointing_func: Callable[..., Any]

    def forward(
        self,
        token_inputs: Tensor,
        single: Tensor,
        pair: Tensor,
        atom_hidden: Tensor,
        atom_conditioning: Tensor,
        atom_pair: Tensor,
        atom_to_token: Tensor,
        indices: Tensor,
    ) -> tuple[Tensor, Tensor, dict[str, Any]]:
        for index in range(self.num_blocks):
            if _checkpoint_enabled(self):
                atom_hidden = self._gradient_checkpointing_func(
                    self.upcast[index].__call__,
                    atom_hidden,
                    token_inputs,
                    atom_to_token,
                )
            else:
                atom_hidden = self.upcast[index](atom_hidden, token_inputs, atom_to_token=atom_to_token)
            if _checkpoint_enabled(self):
                atom_hidden = self._gradient_checkpointing_func(
                    self.atom_transformer[index].__call__,
                    atom_hidden,
                    atom_conditioning,
                    atom_pair,
                    indices=indices,
                )
            else:
                atom_hidden = self.atom_transformer[index](
                    atom_hidden,
                    atom_conditioning,
                    atom_pair,
                    indices=indices,
                )
        if _checkpoint_enabled(self):
            token_inputs = self._gradient_checkpointing_func(
                self.downcast.__call__,
                atom_hidden.detach(),
                token_inputs.detach(),
                single.detach(),
                atom_to_token,
            )
        else:
            token_inputs = self.downcast(
                atom_hidden.detach(),
                token_inputs.detach(),
                single.detach(),
                atom_to_token=atom_to_token,
            )
        return token_inputs, atom_hidden, {}


class RfDiffusion3ConditionedBlock(nn.Module):
    r"""One structure-local attention and conditioned transition block."""

    def __init__(
        self,
        *,
        atom_size: int,
        conditioning_size: int | None,
        atom_pair_size: int,
        num_attention_heads: int,
        query_key_norm: bool,
        dropout: float,
        num_attention_neighbours: int,
        num_attention_keys: int,
        transition_expansion: int = 2,
        omit_attention_transition_residual: bool = False,
        dense_attention_backend: str = "vanilla",
    ) -> None:
        super().__init__()
        self.omit_attention_transition_residual = omit_attention_transition_residual
        self.conditioning_size = conditioning_size
        self.attention = RfDiffusion3ConditionedPairBiasedAttention(
            atom_size=atom_size,
            conditioning_size=conditioning_size,
            atom_pair_size=atom_pair_size,
            num_attention_heads=num_attention_heads,
            query_key_norm=query_key_norm,
            num_attention_neighbours=num_attention_neighbours,
            num_attention_keys=num_attention_keys,
            dense_attention_backend=dense_attention_backend,
        )
        self.attention_dropout = nn.Dropout(dropout)
        if conditioning_size is not None:
            self.transition: RfDiffusion3ConditionedTransition | RfDiffusion3Transition = (
                RfDiffusion3ConditionedTransition(
                    hidden_size=atom_size,
                    conditioning_size=conditioning_size,
                    expansion=transition_expansion,
                )
            )
        else:
            self.transition = RfDiffusion3Transition(atom_size, expansion=4)

    def forward(
        self,
        hidden: Tensor,
        conditioning: Tensor | None,
        pair: Tensor | None,
        *,
        indices: Tensor | None = None,
        features: Mapping[str, Tensor] | None = None,
        coordinates: Tensor | None = None,
        full: bool = False,
    ) -> Tensor:
        hidden = hidden + self.attention_dropout(
            self.attention(
                hidden,
                conditioning,
                pair,
                indices=indices,
                features=features,
                coordinates=coordinates,
                full=full,
            )
        )
        if conditioning is not None:
            assert isinstance(self.transition, RfDiffusion3ConditionedTransition)
            hidden = hidden + self.transition(hidden, conditioning)
        else:
            assert isinstance(self.transition, RfDiffusion3Transition)
            hidden = hidden + self.transition(hidden)
        return hidden


class RfDiffusion3PairformerBlock(nn.Module):
    r"""Pairformer block without triangle operations."""

    def __init__(
        self,
        single_size: int,
        pair_size: int,
        attention_pair_bias: Mapping[str, Any],
        transition_expansion: int = 4,
        dropout: float = 0.0,
        use_triangle_attention: bool = False,
        use_triangle_multiplication: bool = False,
    ) -> None:
        super().__init__()
        self.pair_transition = RfDiffusion3Transition(pair_size, expansion=transition_expansion)
        if single_size > 0:
            self.pair_attention = RfDiffusion3PairBiasedAttention(
                single_size=single_size,
                single_conditioning_size=0,
                pair_size=pair_size,
                **dict(attention_pair_bias),
            )
            self.single_transition = RfDiffusion3Transition(single_size, expansion=transition_expansion)

    def forward(self, single: Tensor | None, pair: Tensor) -> tuple[Tensor | None, Tensor]:
        pair = pair + self.pair_transition(pair)
        if single is not None:
            single = single + self.pair_attention(single, pair)
            single = single + self.single_transition(single)
        return single, pair


class RfDiffusion3ConditionedPairBiasedAttention(nn.Module):
    r"""Conditioned pair-biased attention over atom or token features with sparse key selection."""

    def __init__(
        self,
        atom_size: int,
        conditioning_size: int | None,
        atom_pair_size: int,
        num_attention_heads: int,
        query_key_norm: bool = True,
        num_attention_neighbours: int = 2,
        num_attention_keys: int = 128,
        dense_attention_backend: str = "vanilla",
    ) -> None:
        super().__init__()
        self.dense_attention_backend = _validate_attention_backend(dense_attention_backend)
        self.hidden_size = atom_size
        self.num_attention_heads = num_attention_heads
        self.query_key_norm = query_key_norm
        self.num_attention_neighbours = num_attention_neighbours
        self.num_attention_keys = num_attention_keys
        if conditioning_size is not None:
            self.adaptive_norm = RfDiffusion3AdaptiveLayerNorm(
                hidden_size=atom_size,
                conditioning_size=conditioning_size,
            )
        else:
            self.input_norm = nn.RMSNorm(atom_size)
        self.query_projection = nn.Linear(atom_size, atom_size, bias=False)
        self.key_projection = nn.Linear(atom_size, atom_size, bias=False)
        self.value_projection = nn.Linear(atom_size, atom_size, bias=False)
        self.gate_projection = nn.Linear(atom_size, atom_size, bias=False)
        if query_key_norm:
            self.query_norm = nn.RMSNorm(atom_size)
            self.key_norm = nn.RMSNorm(atom_size)
        self.pair_bias_projection = nn.Linear(atom_pair_size, num_attention_heads, bias=False)
        self.output_projection = nn.Linear(atom_size, atom_size, bias=False)
        if conditioning_size is not None:
            self.conditioning_gate_projection = RfDiffusion3GateLinear(conditioning_size, atom_size)

    @property
    def backend(self) -> str:
        r"""Shared backend request used by the attention core."""
        return _attention_dispatch_backend(self)

    @backend.setter
    def backend(self, value: str) -> None:
        self.dense_attention_backend = _validate_attention_backend(value)

    def forward(
        self,
        hidden: Tensor,
        conditioning: Tensor | None,
        pair: Tensor | None,
        indices: Tensor | None = None,
        features: Mapping[str, Tensor] | None = None,
        coordinates: Tensor | None = None,
        full: bool = False,
    ) -> Tensor:
        if indices is None:
            if features is None:
                fail(
                    "value_invalid",
                    RequestRef("indices", "None"),
                    reason="attention indices or prepared features are required",
                )
            indices = _create_attention_indices(
                features=features,
                num_attention_keys=self.num_attention_keys,
                num_attention_neighbours=self.num_attention_neighbours,
                coordinates=coordinates,
            )
        if pair is None:
            fail("value_invalid", RequestRef("pair", "None"), reason="pair representation is required")
        if conditioning is not None:
            normalized = self.adaptive_norm(hidden, conditioning)
        else:
            normalized = self.input_norm(hidden)
        query = self.query_projection(normalized)
        key = self.key_projection(normalized)
        value = self.value_projection(normalized)
        gate = torch.sigmoid(self.gate_projection(normalized))
        if self.query_key_norm:
            query, key = self.query_norm(query), self.key_norm(key)
        bias = self.pair_bias_projection(pair)
        if full:
            query_heads, key_heads, value_heads = (
                item.unflatten(-1, (self.num_attention_heads, -1)).transpose(-3, -2) for item in (query, key, value)
            )
            bias_heads = bias.movedim(-1, -3)
            allowed = _indices_to_mask(indices)
            if allowed.ndim == 4:
                allowed = allowed.any(dim=-3)
            allowed = allowed.unsqueeze(-3)
            if bias_heads.shape[0] != query_heads.shape[0]:
                bias_heads = bias_heads.unsqueeze(0).expand(query_heads.shape[0], -1, -1, -1)
            if allowed.shape[0] != query_heads.shape[0]:
                allowed = allowed.unsqueeze(0).expand(query_heads.shape[0], -1, -1, -1)
            attention_output = (
                _dense_pair_attention(
                    query_heads,
                    key_heads,
                    value_heads,
                    bias_heads,
                    scale=(self.hidden_size // self.num_attention_heads) ** -0.5,
                    allowed=allowed,
                    backend=_attention_dispatch_backend(self),
                )
                .transpose(-3, -2)
                .flatten(-2)
                * gate
            )
        else:
            attention_output = _sparse_pairwise_attention(
                query=query,
                key=key,
                value=value,
                bias=bias,
                gate=gate,
                indices=indices,
                num_attention_heads=self.num_attention_heads,
                full=full,
            )
        output = self.output_projection(attention_output)
        if conditioning is not None:
            output = torch.sigmoid(self.conditioning_gate_projection(conditioning)) * output
        return output


class RfDiffusion3PairBiasedAttention(nn.Module):
    r"""Pair-biased single attention over the single representation."""

    def __init__(
        self,
        single_size: int,
        single_conditioning_size: int,
        pair_size: int,
        num_attention_heads: int,
        query_key_norm: bool = False,
        dense_attention_backend: str = "vanilla",
    ) -> None:
        super().__init__()
        if single_conditioning_size != 0:
            fail(
                "model_capacity",
                RequestRef("single_conditioning_size", str(single_conditioning_size)),
                reason="single representation conditioning is not represented",
            )
        self.num_attention_heads = num_attention_heads
        self.single_size = single_size
        self.pair_size = pair_size
        self.head_size = single_size // num_attention_heads
        self.dense_attention_backend = _validate_attention_backend(dense_attention_backend)
        self.single_norm = nn.RMSNorm((single_size,))
        self.query_projection = RfDiffusion3MultiDimLinear(single_size, (num_attention_heads, self.head_size))
        self.key_projection = RfDiffusion3MultiDimLinear(
            single_size, (num_attention_heads, self.head_size), bias=False, norm=query_key_norm
        )
        self.value_projection = RfDiffusion3MultiDimLinear(
            single_size, (num_attention_heads, self.head_size), bias=False, norm=query_key_norm
        )
        self.pair_norm = nn.RMSNorm((pair_size,))
        self.pair_bias_projection = nn.Linear(pair_size, num_attention_heads, bias=False)
        self.gate_projection = RfDiffusion3MultiDimLinear(
            single_size, (num_attention_heads, self.head_size), bias=False
        )
        self.output_projection = nn.Linear(single_size, single_size, bias=False)

    @property
    def backend(self) -> str:
        r"""Shared backend request used by the attention core."""
        return _attention_dispatch_backend(self)

    @backend.setter
    def backend(self, value: str) -> None:
        self.dense_attention_backend = _validate_attention_backend(value)

    def forward(self, hidden: Tensor, pair: Tensor) -> Tensor:
        hidden = self.single_norm(hidden)
        query = self.query_projection(hidden)
        key = self.key_projection(hidden)
        value = self.value_projection(hidden)
        bias = self.pair_bias_projection(self.pair_norm(pair))
        gate = torch.sigmoid(self.gate_projection(hidden))
        query = query / math.sqrt(self.head_size)
        updated = _dense_pair_attention(
            query.transpose(-3, -2),
            key.transpose(-3, -2),
            value.transpose(-3, -2),
            bias.movedim(-1, -3),
            scale=1.0,
            backend=_attention_dispatch_backend(self),
        ).transpose(-3, -2)
        updated = (gate * updated).flatten(start_dim=-2)
        return self.output_projection(updated)


class RfDiffusion3CoordinatePooler(nn.Module):
    r"""Project coordinates and mean-pool them onto the token axis."""

    def __init__(self, token_size: int) -> None:
        super().__init__()
        self.token_size = token_size
        self.projection = nn.Linear(3, token_size, bias=False)

    def forward(self, coordinates: Tensor, atom_to_token: Tensor) -> Tensor:
        projected = self.projection(coordinates)
        if isinstance(atom_to_token, NestedTensor) or isinstance(coordinates, NestedTensor):
            if not isinstance(atom_to_token, NestedTensor) or not isinstance(coordinates, NestedTensor):
                raise ValueError("nested coordinate pooling requires NestedTensor coordinates and atom_to_token")
            device = coordinates.device
            atom_batch = atom_to_token.packed_batch_indices(device=device)
            token_ids = atom_to_token.long().values()
            batch_count = _nested_batch_length(atom_to_token)
            token_lengths = torch.zeros(batch_count, dtype=torch.long, device=device).scatter_reduce_(
                0, atom_batch, token_ids + 1, reduce="amax", include_self=True
            )
            lengths_cpu = token_lengths.clamp_min(1).to(device="cpu", dtype=torch.long)
            token_reference = atom_to_token.packed_with_lengths(
                atom_to_token.new_zeros((int(lengths_cpu.sum().item()),)), lengths_cpu
            )
            return atom_to_token_mean(
                projected,
                atom_to_token.long(),
                token_reference=token_reference,
                atom_mask=None,
                backend="auto",
            )
        num_tokens = int(atom_to_token.max().item()) + 1
        source = projected.movedim(-2, 0)
        pooled = scatter_mean(source, atom_to_token.long(), dim=0, dim_size=num_tokens)
        return pooled.movedim(0, -2)


class RfDiffusion3AtomDowncast(nn.Module):
    r"""Downcast token-grouped atom features back to token features."""

    def __init__(
        self,
        atom_size: int,
        token_size: int,
        conditioning_size: int | None = None,
        method: str = "mean",
        cross_attention_block: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.method = method
        self.token_size = token_size
        self.atom_size = atom_size
        if self.method == "mean":
            self.atom_projection = nn.Linear(atom_size, token_size, bias=False)
        elif self.method == "cross_attention":
            self.cross_attention = RfDiffusion3GatedCrossAttention(
                query_size=token_size,
                key_value_size=atom_size,
                **dict(cross_attention_block or {}),
            )
        else:
            fail("value_invalid", RequestRef("downcast.method", str(self.method)))
        if conditioning_size is not None:
            self.conditioning_projection: nn.Sequential | None = nn.Sequential(
                nn.RMSNorm((conditioning_size,)),
                nn.Linear(conditioning_size, token_size, bias=False),
            )
        else:
            self.conditioning_projection = None

    def forward(
        self,
        atom_hidden: Tensor,
        token_features: Tensor | None = None,
        conditioning: Tensor | None = None,
        atom_to_token: Tensor | None = None,
    ) -> Tensor:
        if atom_to_token is None:
            fail("value_invalid", RequestRef("atom_to_token", "None"), reason="atom-to-token index is required")
        valid_mask = _atom_valid_mask(atom_to_token)
        squeeze = atom_hidden.ndim == 2
        if squeeze:
            atom_hidden = atom_hidden.unsqueeze(0)
        if token_features is not None and token_features.ndim == 2:
            token_features = token_features.unsqueeze(0)
        if conditioning is not None and conditioning.ndim == 2:
            conditioning = conditioning.unsqueeze(0)
        grouped = _atoms_to_token_grid(atom_hidden, valid_mask)
        token_features = self.forward_atom_rows(grouped, token_features, conditioning, valid_mask=valid_mask)
        if squeeze:
            token_features = token_features.squeeze(0)
        return token_features

    def forward_atom_rows(
        self,
        atom_hidden: Tensor,
        token_features: Tensor | None,
        conditioning: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        if self.method == "mean":
            assert valid_mask is not None
            token_update = self.atom_projection(atom_hidden).sum(-2) / valid_mask.sum(-1, keepdim=True)
        elif self.method == "cross_attention":
            assert token_features is not None and valid_mask is not None
            attention_mask = valid_mask[..., None, :]
            token_update = self.cross_attention(
                query=token_features[..., None, :],
                key_value=atom_hidden,
                attention_mask=attention_mask,
            ).squeeze(-2)
        updated = token_features + token_update if token_features is not None else token_update
        if self.conditioning_projection is not None:
            assert conditioning is not None
            updated = updated + self.conditioning_projection(conditioning)
        return updated


class RfDiffusion3AtomUpcast(nn.Module):
    r"""Expand token features onto token-grouped atom features."""

    def __init__(
        self,
        token_size: int,
        atom_size: int,
        method: str = "broadcast",
        cross_attention_block: Mapping[str, Any] | None = None,
        num_splits: int = 6,
    ) -> None:
        super().__init__()
        self.method = method
        self.num_splits = num_splits
        if self.method == "broadcast":
            self.projection = nn.Sequential(
                nn.RMSNorm((token_size,)),
                nn.Linear(token_size, atom_size, bias=False),
            )
        elif self.method == "cross_attention":
            self.cross_attention = RfDiffusion3GatedCrossAttention(
                query_size=atom_size,
                key_value_size=token_size // self.num_splits,
                **dict(cross_attention_block or {}),
            )
        else:
            fail("value_invalid", RequestRef("upcast.method", str(self.method)))

    def forward(self, hidden: Tensor, token_features: Tensor, atom_to_token: Tensor) -> Tensor:
        valid_mask = _atom_valid_mask(atom_to_token)
        grouped = _atoms_to_token_grid(hidden, valid_mask)
        grouped = self.forward_atom_rows(grouped, token_features, valid_mask)
        return _token_grid_to_atoms(grouped, valid_mask)

    def forward_atom_rows(
        self,
        atom_hidden: Tensor,
        token_features: Tensor | None,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        if self.method == "broadcast":
            assert token_features is not None
            atom_hidden = atom_hidden + self.projection(token_features)[..., None, :]
        elif self.method == "cross_attention":
            assert token_features is not None and valid_mask is not None
            batch_size, num_tokens, token_size = token_features.shape
            split_tokens = token_features.reshape(batch_size, num_tokens, self.num_splits, -1)
            num_atoms_per_token = atom_hidden.shape[2]
            attention_mask = torch.ones(
                (num_tokens, num_atoms_per_token, self.num_splits),
                device=token_features.device,
                dtype=torch.bool,
            )
            attention_mask[~valid_mask, :] = False
            atom_hidden = atom_hidden + self.cross_attention(
                query=atom_hidden,
                key_value=split_tokens,
                attention_mask=attention_mask,
            )
        return atom_hidden


class RfDiffusion3GatedCrossAttention(nn.Module):
    r"""Multi-head gated cross-attention over token-grouped atom features."""

    def __init__(
        self,
        query_size: int,
        key_value_size: int,
        pair_size: int | None = None,
        model_size: int = 128,
        num_attention_heads: int = 4,
        query_key_norm: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_attention_heads = num_attention_heads
        self.attention_scale = 1 / math.sqrt(model_size // num_attention_heads)
        if model_size % num_attention_heads:
            fail(
                "value_invalid",
                RequestRef("model_size", str(model_size)),
                reason="model_size must be divisible by num_attention_heads",
            )
        self.backend = resolve_config_backend("auto")
        self.query_key_norm = query_key_norm
        self.query_norm = nn.RMSNorm(query_size)
        self.context_norm = nn.RMSNorm(key_value_size)
        self.gate_projection = nn.Linear(query_size, model_size, bias=False)
        self.query_projection = nn.Linear(query_size, model_size, bias=False)
        self.key_projection = nn.Linear(key_value_size, model_size, bias=False)
        self.value_projection = nn.Linear(key_value_size, model_size, bias=False)
        if self.query_key_norm:
            self.key_rms_norm = nn.RMSNorm(model_size)
            self.query_rms_norm = nn.RMSNorm(model_size)
        if pair_size is not None:
            self.pair_bias_norm = nn.RMSNorm(pair_size)
            self.pair_bias_projection = nn.Linear(pair_size, num_attention_heads, bias=False)
        self.output_projection = nn.Linear(model_size, query_size)
        self.output_dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: Tensor,
        key_value: Tensor,
        attention_mask: Tensor | None = None,
        pair_bias: Tensor | None = None,
    ) -> Tensor:
        return _gated_cross_attention(self, query, key_value, attention_mask, pair_bias)


class RfDiffusion3MultiDimLinear(nn.Linear):
    r"""A linear projection whose output is reshaped to a trailing multi-dimensional shape."""

    def __init__(
        self,
        input_size: int,
        output_shape: tuple[int, ...],
        norm: bool = False,
        bias: bool = True,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        self.output_shape = tuple(output_shape)
        output_size = int(math.prod(self.output_shape))
        super().__init__(input_size, output_size, bias=bias, device=device, dtype=dtype)
        if norm:
            self.normalization: nn.RMSNorm | None = nn.RMSNorm((output_size,))
        else:
            self.normalization = None

    def forward(self, hidden: Tensor) -> Tensor:
        output = super().forward(hidden)
        if self.normalization is not None:
            output = self.normalization(output)
        return output.unflatten(-1, self.output_shape) if self.output_shape else output


class RfDiffusion3GateLinear(nn.Linear):
    r"""Linear layer with bias initialised to the adaLN-zero gate value ``-2``."""

    def __init__(self, input_size: int, output_size: int) -> None:
        super().__init__(input_size, output_size)


class RfDiffusion3AdaptiveLayerNorm(nn.Module):
    r"""RMS-normalized adaptive layer norm with a sigmoid gain and bias shift."""

    def __init__(self, hidden_size: int, conditioning_size: int) -> None:
        super().__init__()
        self.hidden_norm = nn.RMSNorm((hidden_size,), elementwise_affine=False)
        self.conditioning_norm = nn.RMSNorm((conditioning_size,))
        self.gain_projection = nn.Linear(conditioning_size, hidden_size)
        self.shift_projection = nn.Linear(conditioning_size, hidden_size, bias=False)

    def forward(self, hidden: Tensor, conditioning: Tensor) -> Tensor:
        normalized_hidden = self.hidden_norm(hidden)
        normalized_conditioning = self.conditioning_norm(conditioning)
        return torch.sigmoid(self.gain_projection(normalized_conditioning)) * normalized_hidden + self.shift_projection(
            normalized_conditioning
        )


class RfDiffusion3Transition(nn.Module):
    r"""Pre-normalized SwiGLU transition using RMS normalization."""

    def __init__(self, hidden_size: int, expansion: int = 2, *, backend: str = "auto") -> None:
        super().__init__()
        self.input_norm = nn.RMSNorm(hidden_size)
        self.feed_forward = SwiGluFeedForward(hidden_size, hidden_size * expansion, backend=backend)

    @property
    def backend(self) -> str:
        r"""Shared backend request used by the feed-forward projection."""
        return self.feed_forward.backend

    @backend.setter
    def backend(self, value: str) -> None:
        self.feed_forward.backend = resolve_config_backend(value)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.feed_forward(self.input_norm(hidden))


class RfDiffusion3ConditionedTransition(nn.Module):
    r"""SwiGLU transition with adaptive conditioning and gated output projection."""

    def __init__(self, hidden_size: int, conditioning_size: int, expansion: int = 2, backend: str = "auto") -> None:
        super().__init__()
        self.adaptive_norm = RfDiffusion3AdaptiveLayerNorm(
            hidden_size=hidden_size,
            conditioning_size=conditioning_size,
        )
        self.feed_forward = SwiGluFeedForward(hidden_size, hidden_size * expansion, backend=backend)
        self.conditioning_gate_projection = RfDiffusion3GateLinear(conditioning_size, hidden_size)

    @property
    def backend(self) -> str:
        r"""Shared backend request used by the feed-forward projection."""
        return self.feed_forward.backend

    @backend.setter
    def backend(self, value: str) -> None:
        self.feed_forward.backend = resolve_config_backend(value)

    def forward(self, hidden: Tensor, conditioning: Tensor) -> Tensor:
        hidden = self.adaptive_norm(hidden, conditioning)
        update = self.feed_forward(hidden)
        return torch.sigmoid(self.conditioning_gate_projection(conditioning)) * update


class RfDiffusion3SequenceHead(nn.Module):
    r"""Linear sequence head over the 72 canonical OFoldX token classes."""

    valid_output_mask: Tensor

    def __init__(self, token_size: int) -> None:
        super().__init__()
        self.register_buffer("valid_output_mask", canonical_sequence_mask(device="cpu"), persistent=False)
        self.projection = nn.Linear(token_size, len(TOKENS))

    def forward(self, hidden: Tensor) -> tuple[Tensor, Tensor]:
        logits = self.projection(hidden)
        return logits, self.decode(logits)

    def decode(self, logits: Tensor) -> Tensor:
        r"""Decode masked sequence logits into canonical token indices."""
        valid = self.valid_output_mask.to(logits.device)
        if isinstance(logits, NestedTensor):
            values = F.softmax(logits.values().masked_fill(~valid, float("-inf")), dim=-1)
            return logits.packed_with_static_tail(values.argmax(dim=-1))
        probabilities = F.softmax(logits.masked_fill(~valid[None, None, :], float("-inf")), dim=-1)
        return probabilities.argmax(dim=-1)


class RfDiffusion3DiffusionSampler:
    r"""EDM/AF3 reverse-diffusion sampler with optional motif alignment and CFG."""

    _supports_classifier_free_guidance = True
    _requires_high_stochasticity = False
    _default_kind = "default"

    def __init__(
        self,
        *,
        kind: str | None = None,
        solver: str = "af3",
        num_sampling_steps: int = 200,
        min_time: float = 0.0,
        max_time: float = 1.0,
        sigma_data: float = 16.0,
        min_noise_level: float = 4e-4,
        max_noise_level: float = 160.0,
        noise_schedule_exponent: int = 7,
        initial_stochasticity: float = 0.6,
        stochasticity_min_noise_level: float = 1.0,
        noise_scale: float = 1.003,
        step_scale: float = 1.5,
        allow_realignment: bool = False,
        insert_motif_at_end: bool = True,
        center_option: str = "all",
        translation_noise_scale: float = 1.0,
        origin_jitter_scale: float = 0.0,
        fraction_of_steps_to_fix_motif: float = 0.0,
        skip_few_diffusion_steps: bool = False,
        use_classifier_free_guidance: bool = False,
        guidance_scale: float = 1.5,
        guidance_max_time: float | None = None,
        num_recycles: int | None = None,
        symmetry_step_fraction: float = 0.9,
        gamma_min2: float = 0.0,
    ) -> None:
        kind = self._default_kind if kind is None else kind
        if kind not in {"default", "symmetry"}:
            fail("value_invalid", RequestRef("kind", str(kind)), expected=("default", "symmetry"))
        if solver != "af3":
            fail("value_invalid", RequestRef("solver", str(solver)), expected=("af3",))
        if self._requires_high_stochasticity and initial_stochasticity <= 0.5:
            fail(
                "value_invalid",
                RequestRef("sampler.initial_stochasticity", str(initial_stochasticity)),
                reason="symmetry sampling requires initial_stochasticity > 0.5",
            )
        self.kind = kind
        self.solver = solver
        self.num_sampling_steps = num_sampling_steps
        self.min_time = min_time
        self.max_time = max_time
        self.sigma_data = sigma_data
        self.min_noise_level = min_noise_level
        self.max_noise_level = max_noise_level
        self.noise_schedule_exponent = noise_schedule_exponent
        self.initial_stochasticity = initial_stochasticity
        self.stochasticity_min_noise_level = stochasticity_min_noise_level
        self.noise_scale = noise_scale
        self.step_scale = step_scale
        self.allow_realignment = allow_realignment
        self.insert_motif_at_end = insert_motif_at_end
        self.center_option = center_option
        self.translation_noise_scale = translation_noise_scale
        self.origin_jitter_scale = origin_jitter_scale
        self.fraction_of_steps_to_fix_motif = fraction_of_steps_to_fix_motif
        self.skip_few_diffusion_steps = skip_few_diffusion_steps
        self.use_classifier_free_guidance = use_classifier_free_guidance
        self.guidance_scale = guidance_scale
        self.guidance_max_time = guidance_max_time
        self.num_recycles = num_recycles
        self.symmetry_step_fraction = symmetry_step_fraction
        self.gamma_min2 = gamma_min2

    def sample(
        self,
        *,
        coordinates: Tensor,
        features: Mapping[str, Any],
        initializer_outputs: Mapping[str, Any],
        diffusion_module: Any,
        reference_features: Mapping[str, Any] | None = None,
        reference_initializer_outputs: Mapping[str, Any] | None = None,
        return_trajectory: bool = False,
        generator: torch.Generator | None = None,
    ) -> dict[str, Any]:
        r"""Run the shared EDM rollout over dense or batch-first NestedTensor features."""
        if coordinates.ndim != 4 or coordinates.shape[-1] != 3:
            raise ValueError("sampler.sample expects coordinates with shape (B,D,L,3)")
        valid = features.get("atom_valid", features.get("atom_mask"))
        if valid is None:
            features = _ensure_validity(features)
            valid = features["atom_valid"]
        valid = valid.bool()
        fixed = valid & features["is_motif_atom_with_fixed_coord"].bool()
        diffuse = valid & ~fixed
        batch_size, num_samples = _nested_batch_length(coordinates), int(coordinates.shape[1])
        nested_coordinates = isinstance(coordinates, NestedTensor)
        symmetric = self.kind == "symmetry"
        if symmetric and getattr(self, "use_classifier_free_guidance", False):
            raise ValueError("Symmetry and classifier-free guidance cannot be combined")
        device = coordinates.device
        dtype = coordinates.dtype
        if nested_coordinates:
            atom_batch = valid.packed_batch_indices(device=device)
            coordinate_values = coordinates.values()
            fixed_values = fixed.values().bool()

            def draw_coordinate_noise() -> Tensor:
                return torch.randn(coordinate_values.shape, generator=generator, dtype=dtype, device=device)

            def wrap_coordinate_values(values: Tensor) -> Tensor:
                return cast(NestedTensor, coordinates).packed_like(values.to(dtype=dtype, device=device))

            def draw_sample_noise(shape: tuple[int, ...]) -> Tensor:
                return torch.randn(shape, generator=generator, dtype=dtype, device=device)

            def expand_sample_noise(noise: Tensor) -> Tensor:
                if noise.shape[-2] == 1:
                    values = noise.index_select(0, atom_batch).squeeze(-2)
                else:
                    values = noise
                return cast(NestedTensor, coordinates).packed_like(values.to(dtype=dtype, device=device))

        else:
            atom_batch = None
            fixed_values = None

            def draw_coordinate_noise() -> Tensor:
                return torch.randn(coordinates.shape, generator=generator, dtype=dtype, device=device)

            def wrap_coordinate_values(values: Tensor) -> Tensor:
                return values

            def draw_sample_noise(shape: tuple[int, ...]) -> Tensor:
                return torch.randn(shape, generator=generator, dtype=dtype, device=device)

            def expand_sample_noise(noise: Tensor) -> Tensor:
                return noise

        partial = _prepare_partial(features)
        schedule = self._construct_inference_noise_schedule(device, partial, dtype=dtype)
        if len(schedule) < 2:
            raise ValueError("Diffusion schedule requires at least two timesteps")
        current_times = schedule[1:]
        gamma_active = current_times > self.stochasticity_min_noise_level
        cfg_active = torch.ones_like(gamma_active)
        if self.guidance_max_time is not None:
            cfg_active = current_times > self.guidance_max_time
        symmetry_active = torch.zeros_like(gamma_active)
        if symmetric:
            threshold = self._symmetry_stochasticity_threshold(schedule)
            if threshold is not None:
                symmetry_active = current_times > float(threshold)
        decisions = torch.stack((gamma_active, cfg_active, symmetry_active), -1).cpu().tolist()
        x = _mask_nodes(
            coordinates + _mask_nodes(wrap_coordinate_values(schedule[0] * draw_coordinate_noise()), diffuse),
            valid,
        )
        if self.origin_jitter_scale > 0 and not symmetric:
            jitter = expand_sample_noise(draw_sample_noise((batch_size, num_samples, 1, 3))) * self.origin_jitter_scale
            x = _mask_nodes(x + _mask_nodes(jitter, fixed), valid)
        noisy_traj: list[Tensor] = []
        denoised_traj: list[Tensor] = []
        entropy_traj: list[Tensor] = []
        times: list[Tensor] = []
        threshold = (len(schedule) - 1) * self.fraction_of_steps_to_fix_motif

        def augmentation(step: Any, current: Tensor, **kwargs: Any) -> Tensor:
            angles = draw_sample_noise((batch_size, num_samples, 3))
            translation = draw_sample_noise((batch_size, num_samples, 1, 3))
            scale = kwargs.pop("translation_noise_scale", self.translation_noise_scale)
            return self._augment(
                current,
                coordinates,
                features,
                _rotation_from_noise(angles),
                translation * scale,
                **kwargs,
            )

        outputs: dict[str, Any] = {}
        for step, (previous, current) in enumerate(zip(schedule, schedule[1:])):
            use_gamma, use_cfg, use_symmetry = decisions[step]
            if self.allow_realignment:
                if symmetric:
                    x = augmentation(step, x, translation_noise_scale=1.0)
                else:
                    x = augmentation(
                        step,
                        x,
                        center_option=self.center_option,
                        centering_affects_motif=max(step - 1, 0) >= threshold,
                        translation_noise_scale=self.translation_noise_scale if step >= threshold else 0.0,
                    )
            gamma = self.initial_stochasticity if use_gamma else 0.0
            t_hat = previous * (1 + gamma)
            noise_scale = self.noise_scale * (t_hat.square() - previous.square()).sqrt()
            noise = wrap_coordinate_values(noise_scale * draw_coordinate_noise())
            noisy = _mask_nodes(x + _mask_nodes(noise, diffuse), valid)
            out = diffusion_module(
                noisy,
                t_hat.expand(batch_size, num_samples),
                features,
                **initializer_outputs,
                num_recycles=self.num_recycles,
            )
            denoised_raw = out.get("coordinates", out.get("X_L"))
            denoised = _mask_nodes(denoised_raw, valid)
            if symmetric and use_symmetry:
                denoised = _apply_symmetry(denoised, features, self.allow_realignment)
            delta = (noisy - denoised) / t_hat
            if getattr(self, "use_classifier_free_guidance", False) and self.guidance_scale != 1.0 and use_cfg:
                if reference_features is None or reference_initializer_outputs is None:
                    raise ValueError("CFG requires separately initialized reference features")
                ref_valid = reference_features.get("atom_valid", reference_features.get("atom_mask"))
                if ref_valid is None:
                    ref_valid = torch.ones_like(valid, dtype=torch.bool)
                ref_valid = ref_valid.bool()
                if ref_valid.shape[-1] != noisy.shape[-2]:
                    if isinstance(ref_valid, NestedTensor) or isinstance(noisy, NestedTensor):
                        raise ValueError("CFG reference feature capacity differs from the nested batch layout")
                    pad = noisy.shape[-2] - ref_valid.shape[-1]
                    if pad < 0:
                        raise ValueError("CFG reference feature capacity exceeds the batch capacity")
                    ref_valid = torch.nn.functional.pad(ref_valid, (0, pad), value=False)
                ref_noisy = _mask_nodes(noisy, ref_valid)
                ref = diffusion_module(
                    ref_noisy,
                    t_hat.expand(batch_size, num_samples),
                    reference_features,
                    **reference_initializer_outputs,
                    num_recycles=self.num_recycles,
                )
                reference_coordinates = ref.get("coordinates", ref.get("X_L"))
                delta_ref = _mask_nodes((ref_noisy - reference_coordinates) / t_hat, ref_valid)
                delta = delta + (self.guidance_scale - 1) * (delta - delta_ref)
            x = _mask_nodes(noisy + self.step_scale * (current - t_hat) * delta, valid)
            if return_trajectory:
                trajectory_denominator = torch.sqrt(t_hat.square() + self.sigma_data**2)
                noisy_traj.append(
                    _mask_nodes(
                        (noisy / trajectory_denominator) * self.sigma_data,
                        valid,
                    )
                )
                denoised_traj.append(denoised)
                times.append(t_hat)
                logits = out.get("sequence_logits", out.get("sequence_logits_I"))
                if logits is not None:
                    token_valid = features.get("token_valid", features.get("token_mask")).bool()
                    if isinstance(logits, NestedTensor):
                        probabilities = F.softmax(logits.values(), dim=-1)
                        entropy = -(probabilities * (probabilities + 1e-10).log()).sum(-1)
                        valid_tokens = token_valid.values().bool()
                        entropy = torch.where(valid_tokens[:, None], entropy, torch.zeros_like(entropy))
                        entropy_reference = logits.select(-1, 0)
                        entropy_traj.append(cast(NestedTensor, entropy_reference).packed_like(entropy).cpu())
                    else:
                        probabilities = logits.softmax(-1)
                        entropy = torch.where(
                            token_valid[:, None],
                            -(probabilities * (probabilities + 1e-10).log()).sum(-1),
                            torch.zeros_like(probabilities.sum(-1)),
                        )
                        entropy_traj.append(entropy.cpu())
            outputs = out
        if self.allow_realignment:
            final = augmentation(
                "final",
                x,
                translation_noise_scale=1.0,
                reinsert_motif=self.insert_motif_at_end,
            )
            if symmetric:
                final = _apply_symmetry(final, features, self.allow_realignment)
            final = _masked_align(coordinates, final, fixed)
            if nested_coordinates:
                has_fixed = (
                    torch.zeros(batch_size, dtype=torch.long, device=device)
                    .scatter_reduce_(0, atom_batch, fixed_values.long(), reduce="amax", include_self=True)
                    .bool()
                )
                select_final = has_fixed.index_select(0, atom_batch)[:, None, None]
                x = _mask_nodes(
                    cast(NestedTensor, x).packed_like(torch.where(select_final, final.values(), x.values())),
                    valid,
                )
            else:
                x = _mask_nodes(torch.where(fixed.any(-1)[:, None, None, None], final, x), valid)
        coordinates_output = _mask_nodes(x, valid)
        logits_out = outputs.get("sequence_logits", outputs.get("sequence_logits_I"))
        indices_out = outputs.get("sequence_indices", outputs.get("sequence_indices_I"))
        if logits_out is not None:
            token_valid = features.get("token_valid", features.get("token_mask")).bool()
            logits_out = _mask_nodes(logits_out, token_valid)
        if indices_out is not None:
            token_valid = features.get("token_valid", features.get("token_mask")).bool()
            if isinstance(indices_out, NestedTensor):
                values = torch.where(
                    token_valid.values().bool()[:, None],
                    indices_out.values(),
                    torch.zeros_like(indices_out.values()),
                )
                indices_out = indices_out.packed_like(values)
            else:
                indices_out = torch.where(token_valid[:, None], indices_out, torch.zeros_like(indices_out))
        return {
            "coordinates": coordinates_output,
            "sequence_logits": logits_out,
            "sequence_indices": indices_out,
            "noisy_coordinates_trajectory": noisy_traj if return_trajectory else [],
            "denoised_coordinates_trajectory": denoised_traj if return_trajectory else [],
            "timesteps": times if return_trajectory else [],
            "sequence_entropy_trajectory": entropy_traj if return_trajectory else [],
            "X_L": coordinates_output,
            "sequence_logits_I": logits_out,
            "sequence_indices_I": indices_out,
            "X_noisy_L_traj": noisy_traj if return_trajectory else [],
            "X_denoised_L_traj": denoised_traj if return_trajectory else [],
            "t_hats": times if return_trajectory else [],
            "sequence_entropy_traj": entropy_traj if return_trajectory else [],
        }

    def _construct_inference_noise_schedule(
        self,
        device: torch.device,
        partial_t: Tensor | None = None,
        *,
        dtype: torch.dtype | None = None,
    ) -> Tensor:
        r"""Build the decreasing EDM noise schedule, optionally truncated to a partial-diffusion time."""
        if self.num_sampling_steps < 2:
            fail(
                "value_invalid",
                RequestRef("num_sampling_steps", str(self.num_sampling_steps)),
                minimum=2,
            )
        target_dtype = torch.get_default_dtype() if dtype is None else dtype
        t = torch.linspace(
            self.min_time,
            self.max_time,
            self.num_sampling_steps,
            device=device,
            dtype=target_dtype,
        )
        exponent = self.noise_schedule_exponent
        min_root = self.min_noise_level ** (1 / exponent)
        max_root = self.max_noise_level ** (1 / exponent)
        noise_schedule = self.sigma_data * (max_root + t * (min_root - max_root)) ** exponent
        if partial_t is not None:
            partial_value = float(partial_t.mean())
            filtered = noise_schedule[noise_schedule <= partial_value]
            noise_schedule = filtered if len(filtered) else noise_schedule[-1:]
        return noise_schedule

    def _symmetry_stochasticity_threshold(self, noise_schedule: Tensor) -> float | None:
        r"""Return the noise level below which symmetry projection stops, or ``None`` when disabled."""
        return None

    def _augment(
        self,
        x: Tensor,
        original: Tensor,
        features: Mapping[str, Any],
        rotation: Tensor,
        translation: Tensor,
        *,
        center_option: str = "all",
        centering_affects_motif: bool = True,
        reinsert_motif: bool = True,
    ) -> Tensor:
        r"""Reinsert aligned motif, recenter and apply a rigid augmentation per example."""
        valid = features.get("atom_valid", features.get("atom_mask")).bool()
        fixed = features["is_motif_atom_with_fixed_coord"].bool() & valid
        if isinstance(x, NestedTensor) or isinstance(valid, NestedTensor):
            if not isinstance(x, NestedTensor) or not isinstance(valid, NestedTensor):
                raise ValueError("nested augmentation requires NestedTensor coordinates and validity")
            batch_count = _nested_batch_length(valid)
            atom_batch = valid.packed_batch_indices(device=x.device)
            valid_values = valid.values().bool()
            fixed_values = fixed.values().bool()
            x = _mask_nodes(x, valid)
            x_values = x.values()
            if reinsert_motif:
                aligned = _masked_align(x, original, fixed)
                x_values = torch.where(fixed_values[:, None, None], aligned.values(), x_values)
            if center_option == "motif":
                chosen = fixed_values
            elif center_option == "diffuse":
                chosen = valid_values & ~fixed_values
            else:
                chosen = valid_values
            has_chosen = (
                torch.zeros(batch_count, dtype=torch.long, device=x.device)
                .scatter_reduce_(0, atom_batch, chosen.long(), reduce="amax", include_self=True)
                .bool()
            )
            chosen = torch.where(has_chosen[atom_batch], chosen, valid_values)
            center, _ = _nested_masked_mean_stats(x_values, chosen, atom_batch, batch_count)
            movable = valid_values if centering_affects_motif else valid_values & ~fixed_values
            centered = torch.where(
                movable[:, None, None],
                x_values - center.index_select(0, atom_batch),
                x_values,
            )
            if translation.ndim == 4 and translation.shape[-2] == 1:
                translation = translation[:, :, 0]
            rotation_atoms = rotation.index_select(0, atom_batch)
            transformed = torch.matmul(centered.unsqueeze(-2), rotation_atoms.transpose(-1, -2)).squeeze(
                -2
            ) + translation.index_select(0, atom_batch)
            return _mask_nodes(cast(NestedTensor, x).packed_like(transformed), valid)
        x = _mask_nodes(x, valid)
        if reinsert_motif:
            aligned = _masked_align(x, original, fixed)
            x = torch.where(fixed[:, None, :, None], aligned, x)
        if center_option == "motif":
            chosen = fixed
        elif center_option == "diffuse":
            chosen = valid & ~fixed
        else:
            chosen = valid
        chosen = torch.where(chosen.any(-1, keepdim=True), chosen, valid)
        center = _masked_mean(x, chosen)
        movable = valid if centering_affects_motif else valid & ~fixed
        x = torch.where(movable[:, None, :, None], x - center, x)
        return _mask_nodes(x @ rotation.transpose(-1, -2) + translation, valid)


class RfDiffusion3SymmetryDiffusionSampler(RfDiffusion3DiffusionSampler):
    r"""Reverse-diffusion sampler with per-step point-group symmetry projection."""

    _supports_classifier_free_guidance = False
    _requires_high_stochasticity = True
    _default_kind = "symmetry"

    def _symmetry_stochasticity_threshold(self, noise_schedule: Tensor) -> float | None:
        index = min(
            int(len(noise_schedule) * self.symmetry_step_fraction),
            len(noise_schedule) - 1,
        )
        return float(noise_schedule[index])


def canonical_sequence_mask(*, device: torch.device | str | None = None) -> Tensor:
    r"""Return the boolean sequence-head mask over the canonical standard classes."""
    indices = torch.tensor(
        [
            TOKEN_INDEX[token]
            for token in (
                *STANDARD_AMINO_ACID_TOKENS,
                *STANDARD_RNA_TOKENS,
                *STANDARD_DNA_TOKENS,
            )
        ],
        dtype=torch.long,
        device=device,
    )
    mask = torch.zeros(len(TOKENS), dtype=torch.bool, device=device)
    mask[indices] = True
    return mask


def _nested_batch_length(value: Tensor | NestedTensor) -> int:
    r"""Return the logical batch cardinality of a dense or nested tensor."""
    return int(value.shape[nested_batch_dim(value)]) if isinstance(value, NestedTensor) else int(value.shape[0])


def _checkpoint_enabled(owner: Any) -> bool:
    return (
        bool(getattr(owner, "gradient_checkpointing", False))
        and getattr(owner, "training", False)
        and torch.is_grad_enabled()
        and hasattr(owner, "_gradient_checkpointing_func")
    )


def _field(features: Mapping[str, Any], *names: str) -> Tensor | None:
    for name in names:
        value = features.get(name)
        if value is not None:
            return value
    return None


def _pair_valid(valid: Tensor) -> Tensor:
    r"""Return the ``(..., N, N)`` logical pair mask for node validity."""
    return valid.unsqueeze(-1) & valid.unsqueeze(-2)


def _mask_nodes(x: Tensor, valid: Tensor) -> Tensor:
    r"""Zero channel values at invalid node positions."""
    if isinstance(x, NestedTensor) or isinstance(valid, NestedTensor):
        if not isinstance(x, NestedTensor) or not isinstance(valid, NestedTensor):
            raise ValueError("nested node masking requires NestedTensor operands")
        extra = x.dim() - valid.dim()
        nested_mask = valid
        if extra == 1:
            nested_mask = nested_mask.unsqueeze(-1)
        elif extra == 2:
            nested_mask = nested_mask.unsqueeze(-2).unsqueeze(-1)
        elif extra != 0:
            raise ValueError("unsupported node mask ranks")
        return torch.where(nested_mask, x, 0)
    if x.ndim == 4 and valid.ndim == 2 and valid.shape[0] == x.shape[0]:
        mask = valid[:, None, :, None]
    elif x.ndim == 5 and valid.ndim == 2 and valid.shape[0] == x.shape[0]:
        mask = valid[:, None, None, :, None]
    else:
        mask = valid[..., None]
    return torch.where(mask, x, 0)


def _mask_pairs(x: Tensor, valid: Tensor) -> Tensor:
    r"""Zero channel values at invalid node pairs."""
    pair_mask = _pair_valid(valid)
    if isinstance(x, NestedTensor) or isinstance(valid, NestedTensor):
        if not isinstance(x, NestedTensor) or not isinstance(valid, NestedTensor):
            raise ValueError("nested pair masking requires NestedTensor operands")
        extra = x.dim() - pair_mask.dim()
        if extra == 1:
            mask = pair_mask.unsqueeze(-1)
        elif extra == 0:
            mask = pair_mask
        else:
            raise ValueError("unsupported pair mask ranks")
        return torch.where(mask, x, 0)
    if x.ndim == 5 and valid.ndim == 2 and valid.shape[0] == x.shape[0]:
        mask = pair_mask[:, None, ..., None]
    else:
        mask = pair_mask[..., None]
    return torch.where(mask, x, 0)


def _masked_softmax(logits: Tensor, valid: Tensor) -> Tensor:
    r"""Softmax over valid keys; all-invalid rows return zeros."""
    has_keys = valid.any(-1, keepdim=True)
    safe = torch.where(has_keys, logits.masked_fill(~valid, float("-inf")), 0)
    return torch.where(valid, safe.softmax(-1), 0)


def _pairwise_distances(x: Tensor) -> Tensor:
    r"""Compute pairwise Euclidean distances in the active precision."""
    displacement = x.unsqueeze(-2) - x.unsqueeze(-3)
    return torch.linalg.norm(displacement, dim=-1)


def _flatten_leading(tensor: Tensor, lead: tuple[int, ...]) -> Tensor:
    return tensor.reshape(-1, *tensor.shape[len(lead) :])


def _sorted_neighbors(x: Tensor) -> Tensor:
    r"""Sort integer neighbor indices along the trailing key axis."""
    return x.sort(-1).values.contiguous()


def _nested_node_layout(reference: NestedTensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    r"""Return batch, example offsets, local indices, and lengths of packed node rows."""
    device = reference.device
    batch = reference.packed_batch_indices(device=device)
    offsets = reference.packed_offsets(device=device, dtype=torch.long)
    local = torch.arange(reference.values().shape[0], device=device) - offsets[batch]
    lengths = reference.element_sizes()[:, 0].to(device=device, dtype=torch.long)[batch]
    return batch, offsets, local, lengths


def _nested_pair_layout(
    reference: NestedTensor,
) -> tuple[NestedTensor, Tensor, Tensor, Tensor]:
    r"""Return pair mask layout and per-slot batch, row, and column indices."""
    pair = cast(NestedTensor, pair_mask_from_token_mask(reference.bool(), backend="auto"))
    device = reference.device
    batch = pair.packed_batch_indices(device=device)
    offsets = pair.packed_offsets(device=device, dtype=torch.long)
    local = torch.arange(pair.values().shape[0], device=device) - offsets[batch]
    lengths = reference.element_sizes()[:, 0].to(device=device, dtype=torch.long)[batch].clamp_min(1)
    row = torch.div(local, lengths, rounding_mode="floor")
    col = local - row * lengths
    return pair, batch, row, col


def _nested_masked_mean_stats(
    values: Tensor, mask_values: Tensor, atom_batch: Tensor, batch_count: int
) -> tuple[Tensor, Tensor]:
    r"""Return per-example means ``(B, D, 3)`` and counts over packed atom rows."""
    weights = mask_values[:, None, None]
    weighted = torch.where(weights, values, torch.zeros_like(values))
    sums = values.new_zeros((batch_count, *values.shape[1:])).index_add_(0, atom_batch, weighted)
    counts = values.new_zeros((batch_count,)).index_add_(0, atom_batch, mask_values.to(values.dtype))
    return sums / counts.clamp_min(1).reshape(batch_count, *((1,) * (values.dim() - 1))), counts


def _masked_mean(x: Tensor, mask: Tensor) -> Tensor:
    r"""Mean over a masked position axis ``(B,D,N,3)`` with per-example weights."""
    if isinstance(x, NestedTensor) or isinstance(mask, NestedTensor):
        if not isinstance(x, NestedTensor) or not isinstance(mask, NestedTensor):
            raise ValueError("nested masked mean requires NestedTensor coordinates and mask")
        batch_count = _nested_batch_length(mask)
        mask_values = mask.values().bool()
        atom_batch = mask.packed_batch_indices(device=x.device)
        mean, _ = _nested_masked_mean_stats(x.values(), mask_values, atom_batch, batch_count)
        return x.packed_like(mean.index_select(0, atom_batch))
    weights = mask[:, None, :, None]
    return torch.where(weights, x, 0).sum(-2, keepdim=True) / weights.sum(-2, keepdim=True).clamp(min=1)


def _masked_align(target: Tensor, moving: Tensor, mask: Tensor) -> Tensor:
    r"""Independent weighted Kabsch alignment, with translation-only degenerate fallback."""
    if isinstance(target, NestedTensor) or isinstance(moving, NestedTensor) or isinstance(mask, NestedTensor):
        if not (
            isinstance(target, NestedTensor) and isinstance(moving, NestedTensor) and isinstance(mask, NestedTensor)
        ):
            raise ValueError("nested masked alignment requires NestedTensor operands")
        batch_count = _nested_batch_length(mask)
        mask_values = mask.values().bool()
        atom_batch = mask.packed_batch_indices(device=target.device)
        target_values = target.values()
        moving_values = moving.values()
        center_t, counts = _nested_masked_mean_stats(target_values, mask_values, atom_batch, batch_count)
        center_m, _ = _nested_masked_mean_stats(moving_values, mask_values, atom_batch, batch_count)
        weights = mask_values[:, None, None]
        t = torch.where(weights, target_values - center_t.index_select(0, atom_batch), 0)
        m = torch.where(weights, moving_values - center_m.index_select(0, atom_batch), 0)
        covariance = torch.zeros(
            (batch_count, target_values.shape[1], 3, 3),
            dtype=target_values.dtype,
            device=target_values.device,
        ).index_add_(0, atom_batch, torch.einsum("adi,adj->adij", m, t))
        identity = torch.eye(3, device=target.device, dtype=target_values.dtype).expand_as(covariance)
        enough = (counts >= 3)[:, None, None, None]
        covariance = torch.where(enough, covariance, identity)
        with torch.amp.autocast(device_type=target.device.type, enabled=False):
            svd_dtype = torch.promote_types(target_values.dtype, torch.float32)
            u, singular, vh = torch.linalg.svd(covariance.to(dtype=svd_dtype))
            correction = torch.ones_like(singular)
            correction[..., -1] = torch.where(torch.linalg.det(u @ vh) < 0, -1.0, 1.0)
            rotation = (u * correction.unsqueeze(-2)) @ vh
        nondegenerate = (singular[..., 1] > singular[..., 0] * 1e-6)[..., None, None] & enough
        rotation = torch.where(nondegenerate, rotation.to(target_values.dtype), identity)
        rotation_atoms = rotation.index_select(0, atom_batch)
        aligned = torch.matmul(
            (moving_values - center_m.index_select(0, atom_batch)).unsqueeze(-2),
            rotation_atoms,
        ).squeeze(-2) + center_t.index_select(0, atom_batch)
        any_mask = (counts > 0).index_select(0, atom_batch)[:, None, None]
        return moving.packed_like(torch.where(any_mask, aligned, moving_values))
    center_t, center_m = _masked_mean(target, mask), _masked_mean(moving, mask)
    weights = mask[:, None, :, None]
    t = torch.where(weights, target - center_t, 0)
    m = torch.where(weights, moving - center_m, 0)
    covariance = m.transpose(-1, -2) @ t
    identity = torch.eye(3, device=target.device, dtype=target.dtype).expand_as(covariance)
    enough = (mask.sum(-1) >= 3)[:, None, None, None]
    covariance = torch.where(enough, covariance, identity)
    with torch.amp.autocast(device_type=target.device.type, enabled=False):
        svd_dtype = torch.promote_types(target.dtype, torch.float32)
        u, singular, vh = torch.linalg.svd(covariance.to(dtype=svd_dtype))
        correction = torch.ones_like(singular)
        correction[..., -1] = torch.where(torch.linalg.det(u @ vh) < 0, -1.0, 1.0)
        rotation = (u * correction.unsqueeze(-2)) @ vh
    nondegenerate = (singular[..., 1] > singular[..., 0] * 1e-6)[..., None, None] & enough
    rotation = torch.where(nondegenerate, rotation.to(target.dtype), identity)
    aligned = (moving - center_m) @ rotation + center_t
    return torch.where(mask.any(-1)[:, None, None, None], aligned, moving)


def _rotation_from_noise(z: Tensor) -> Tensor:
    r"""Match the legacy independent uniform Euler-angle distribution, vectorized."""
    angles = 0.5 * (1 + torch.erf(z / 2**0.5)) * (2 * torch.pi)
    x, y, z0 = angles.unbind(-1)
    cx, cy, cz, sx, sy, sz = x.cos(), y.cos(), z0.cos(), x.sin(), y.sin(), z0.sin()
    entries = (
        cz * cy,
        cz * sy * sx - sz * cx,
        cz * sy * cx + sz * sx,
        sz * cy,
        sz * sy * sx + cz * cx,
        sz * sy * cx - cz * sx,
        -sy,
        cy * sx,
        cy * cx,
    )
    return torch.stack(entries, -1).unflatten(-1, (3, 3))


def _apply_symmetry(x: Tensor, features: Mapping[str, Any], allow_realignment: bool) -> Tensor:
    r"""Apply per-entity symmetry maps to native coordinates ``(B,D,L,3)``."""
    valid = features.get("atom_valid", features.get("atom_mask")).bool()
    entity = features.get("symmetry_entity_id", features.get("sym_entity_id"))
    if entity is None or "symmetry_source" not in features or "symmetry_apply" not in features:
        features = _ensure_symmetry_maps(features)
    entity = features.get("symmetry_entity_id", features.get("sym_entity_id"))
    if isinstance(x, NestedTensor) or isinstance(valid, NestedTensor):
        if not isinstance(x, NestedTensor) or not isinstance(valid, NestedTensor):
            raise ValueError("nested symmetry application requires NestedTensor coordinates and validity")
        batch_count = _nested_batch_length(valid)
        atom_batch = valid.packed_batch_indices(device=x.device)
        atom_offsets = valid.packed_offsets(device=x.device, dtype=torch.long)
        valid_values = valid.values().bool()
        movable = valid_values & (entity.long().values() != -1)
        fixed_values = (
            features["is_motif_atom_with_fixed_coord"].bool().values()
            & features.get("is_symmetry_asymmetric_unit", features.get("is_sym_asu")).bool().values()
            & movable
        )
        has_fixed = (
            torch.zeros(batch_count, dtype=torch.long, device=x.device)
            .scatter_reduce_(0, atom_batch, fixed_values.long(), reduce="amax", include_self=True)
            .bool()
        )
        held_motif = has_fixed & (not allow_realignment)
        recenter_batch = (~held_motif) & ("partial_t" not in features or features.get("partial_t") is None)
        center, _ = _nested_masked_mean_stats(x.values(), movable, atom_batch, batch_count)
        recenter = movable & recenter_batch[atom_batch]
        centered_values = torch.where(
            recenter[:, None, None],
            x.values() - center.index_select(0, atom_batch),
            x.values(),
        )
        source_values = features["symmetry_source"].long().values()
        source_global = atom_offsets[atom_batch] + source_values
        original_values = centered_values.index_select(0, source_global)
        rotation = features["symmetry_rotation"].to(x.dtype).values().unsqueeze(1).expand(-1, x.shape[1], 3, 3)
        translation = features["symmetry_translation"].to(x.dtype).values().unsqueeze(1)
        transformed = torch.matmul(original_values.unsqueeze(-2), rotation).squeeze(-2) + translation
        apply_values = features["symmetry_apply"].bool().values()
        result = torch.where(apply_values[:, None, None], transformed, centered_values)
        return _mask_nodes(x.packed_like(result), valid)
    movable = valid & (entity != -1)
    fixed = (
        features["is_motif_atom_with_fixed_coord"].bool()
        & features.get("is_symmetry_asymmetric_unit", features.get("is_sym_asu")).bool()
        & movable
    )
    held_motif = fixed.any(-1) & (not allow_realignment)
    recenter = (
        (~held_motif)[:, None, None, None]
        if "partial_t" not in features or features.get("partial_t") is None
        else False
    )
    center = _masked_mean(x, movable)
    centered = torch.where(movable[:, None, :, None] & recenter, x - center, x)
    original = _gather_nodes(centered, features["symmetry_source"].long())
    transformed = torch.einsum("bdlc,blce->bdle", original, features["symmetry_rotation"].to(x.dtype))
    transformed = transformed + features["symmetry_translation"][:, None].to(x.dtype)
    return _mask_nodes(
        torch.where(features["symmetry_apply"][:, None, :, None], transformed, centered),
        valid,
    )


def _ensure_symmetry_maps(features: Mapping[str, Any]) -> dict[str, Any]:
    r"""Build per-atom symmetry source and rigid-transform maps on native batch axes."""
    valid = features.get("atom_valid", features.get("atom_mask"))
    if valid is None:
        raise ValueError("Symmetry requires atom validity")
    valid = valid.bool()
    rotations = features.get("symmetry_rotations")
    translations = features.get("symmetry_translations")
    entities = features.get("symmetry_entity_id")
    tids = features.get("symmetry_transform_id")
    asu = features.get("is_symmetry_asymmetric_unit")
    if rotations is None or translations is None:
        raise ValueError("Symmetry requires symmetry_rotation features")
    if entities is None or tids is None or asu is None:
        raise ValueError("Symmetry requires entity, transform and ASU features")
    out = dict(features)
    if isinstance(valid, NestedTensor):
        if not (
            isinstance(rotations, NestedTensor)
            and isinstance(translations, NestedTensor)
            and isinstance(entities, NestedTensor)
            and isinstance(tids, NestedTensor)
            and isinstance(asu, NestedTensor)
        ):
            raise ValueError("nested symmetry maps require NestedTensor feature fields")
        device = valid.device
        batch_count = _nested_batch_length(valid)
        atom_batch = valid.packed_batch_indices(device=device)
        atom_offsets = valid.packed_offsets(device=device, dtype=torch.long)
        total_atoms = int(valid.values().shape[0])
        atom_local = torch.arange(total_atoms, device=device) - atom_offsets[atom_batch]
        valid_values = valid.values().bool()
        entity_values = entities.long().values()
        transform_values = tids.long().values()
        asu_values = asu.bool().values() & valid_values
        source_values = atom_local.clone()
        rotation_values = torch.eye(3, device=device, dtype=rotations.dtype).expand(total_atoms, 3, 3).clone()
        translation_values = torch.zeros(total_atoms, 3, device=device, dtype=translations.dtype)
        apply_values = torch.zeros(total_atoms, dtype=torch.bool, device=device)
        active = valid_values & (entity_values != -1)
        if bool(active.any()):
            max_entity = int(entity_values[active].max().item())
            entity_span = max(max_entity + 2, 2)
            entity_key = atom_batch * entity_span + (entity_values + 1)
            asu_mask = active & asu_values
            asu_flat = entity_key[asu_mask]
            key_count = batch_count * entity_span
            asu_counts = (
                torch.bincount(asu_flat, minlength=key_count)
                if asu_flat.numel()
                else torch.zeros(key_count, dtype=torch.long, device=device)
            )
            active_asu_count = asu_counts[entity_key]
            target_mask = active & (active_asu_count > 0)
            if bool((target_mask & (transform_values < 0)).any()):
                raise ValueError("Symmetry transform identifiers must be non-negative")
            transform_offsets = rotations.packed_offsets(device=device, dtype=torch.long)
            transform_counts = rotations.element_sizes()[:, 0].to(device=device, dtype=torch.long)
            transform_span = max(int(transform_counts.max().item()) if transform_counts.numel() else 0, 1)
            if bool((target_mask & (transform_values >= transform_counts[atom_batch])).any()):
                raise ValueError("Symmetry transform identifiers exceed the transform table")
            if bool(target_mask.any()):
                target_key = entity_key * transform_span + transform_values
                target_flat = target_key[target_mask]
                target_counts = (
                    torch.bincount(target_flat, minlength=key_count * transform_span)
                    if target_flat.numel()
                    else torch.zeros(key_count * transform_span, dtype=torch.long, device=device)
                )
                if bool((target_counts[target_flat] != active_asu_count[target_mask]).any()):
                    raise ValueError("Symmetry subunit/ASU sizes or transform IDs are inconsistent")
                asu_indices = torch.nonzero(asu_mask, as_tuple=False).reshape(-1)
                asu_keys = entity_key[asu_indices]
                asu_sorted = asu_indices[torch.argsort(asu_keys, stable=True)]
                asu_starts = asu_counts.cumsum(0) - asu_counts
                target_indices = torch.nonzero(target_mask, as_tuple=False).reshape(-1)
                target_keys = entity_key[target_indices]
                target_sorted = target_indices[torch.argsort(target_keys, stable=True)]
                target_sorted_keys = target_key[target_sorted]
                target_starts = target_counts.cumsum(0) - target_counts
                ranks = torch.arange(target_sorted.numel(), device=device) - target_starts[target_sorted_keys]
                target_entities = entity_key[target_sorted]
                source_global = asu_sorted[asu_starts[target_entities] + ranks]
                source_values[target_sorted] = atom_local[source_global]
                target_transform_ids = transform_values[target_sorted]
                target_batches = atom_batch[target_sorted]
                rotation_row = transform_offsets[target_batches] + target_transform_ids
                rotation_values[target_sorted] = rotations.values()[rotation_row].to(rotation_values.dtype)
                translation_values[target_sorted] = translations.values()[rotation_row].to(translation_values.dtype)
                apply_values[target_sorted] = True
        out["symmetry_source"] = valid.packed_with_static_tail(source_values)
        out["symmetry_rotation"] = valid.packed_with_static_tail(rotation_values)
        out["symmetry_translation"] = valid.packed_with_static_tail(translation_values)
        out["symmetry_apply"] = valid.packed_with_static_tail(apply_values)
        return out
    b, length = _nested_batch_length(valid), int(valid.shape[1])
    device = rotations.device
    source = torch.arange(length, device=device).expand(b, length).clone()
    eye = torch.eye(3, device=device, dtype=rotations.dtype).expand(b, length, 3, 3)
    rotation_atom = eye.clone()
    translation_atom = torch.zeros(b, length, 3, device=translations.device, dtype=translations.dtype)
    apply = torch.zeros(b, length, dtype=torch.bool, device=device)
    entities = entities.long()
    tids = tids.long()
    asu = asu.bool() & valid
    active = valid & (entities != -1)
    if bool(active.any()):
        max_entity = int(entities[active].max().item())
        entity_span = max(max_entity + 2, 2)
        batch = torch.arange(b, device=device)[:, None].expand(b, length)
        entity_key = batch * entity_span + (entities + 1)
        asu_mask = active & asu
        asu_flat = entity_key[asu_mask]
        key_count = b * entity_span
        asu_counts = (
            torch.bincount(asu_flat, minlength=key_count)
            if asu_flat.numel()
            else torch.zeros(key_count, dtype=torch.long, device=device)
        )
        active_asu_count = asu_counts[entity_key]
        target_mask = active & (active_asu_count > 0)
        if bool((target_mask & (tids < 0)).any()):
            raise ValueError("Symmetry transform identifiers must be non-negative")
        num_transforms = int(rotations.shape[1])
        if bool((target_mask & (tids >= max(num_transforms, 1))).any()):
            raise ValueError("Symmetry transform identifiers exceed the transform table")
        if bool(target_mask.any()):
            transform_span = max(num_transforms, 1)
            target_key = entity_key * transform_span + tids
            target_flat = target_key[target_mask]
            target_counts = (
                torch.bincount(target_flat, minlength=key_count * transform_span)
                if target_flat.numel()
                else torch.zeros(key_count * transform_span, dtype=torch.long, device=device)
            )
            if bool((target_counts[target_flat] != active_asu_count[target_mask]).any()):
                raise ValueError("Symmetry subunit/ASU sizes or transform IDs are inconsistent")
            asu_indices = asu_mask.reshape(-1).nonzero(as_tuple=False).squeeze(1)
            asu_keys = entity_key.reshape(-1)[asu_indices]
            asu_order = torch.argsort(asu_keys, stable=True)
            asu_sorted = asu_indices[asu_order]
            asu_starts = asu_counts.cumsum(0) - asu_counts
            target_indices = target_mask.reshape(-1).nonzero(as_tuple=False).squeeze(1)
            target_keys = target_key.reshape(-1)[target_indices]
            target_order = torch.argsort(target_keys, stable=True)
            target_sorted = target_indices[target_order]
            target_sorted_keys = target_keys[target_order]
            target_starts = target_counts.cumsum(0) - target_counts
            ranks = torch.arange(target_sorted.numel(), device=device) - target_starts[target_sorted_keys]
            target_entities = entity_key.reshape(-1)[target_sorted]
            source_flat = asu_sorted[asu_starts[target_entities] + ranks]
            target_rows = target_sorted // length
            target_cols = target_sorted % length
            source[target_rows, target_cols] = source_flat % length
            target_transform_ids = tids.reshape(-1)[target_sorted]
            rotation_atom[target_rows, target_cols] = rotations[target_rows, target_transform_ids].to(
                rotation_atom.dtype
            )
            translation_atom[target_rows, target_cols] = translations[target_rows, target_transform_ids].to(
                translation_atom.dtype
            )
            apply[target_rows, target_cols] = True
    out["symmetry_source"] = source
    out["symmetry_rotation"] = rotation_atom
    out["symmetry_translation"] = translation_atom
    out["symmetry_apply"] = apply
    return out


def _bucketize_scaled_distogram(
    coordinates: Tensor,
    min_distance: float = 1,
    max_distance: float = 30,
    sigma_data: float = 16,
    num_distogram_bins: int = 65,
) -> Tensor:
    r"""One-hot bucketise EDM-scaled pairwise distances."""
    displacement = coordinates.unsqueeze(-2) - coordinates.unsqueeze(-3)
    distances = torch.linalg.norm(displacement, dim=-1)
    min_scaled, max_scaled = min_distance / sigma_data, max_distance / sigma_data
    bins = torch.linspace(min_scaled, max_scaled, num_distogram_bins - 1, device=distances.device)
    if isinstance(distances, NestedTensor):
        bin_indices = torch.bucketize(distances.values(), bins)
        one_hot = F.one_hot(bin_indices, num_classes=len(bins) + 1).to(dtype=coordinates.dtype)
        return distances.packed_with_static_tail(one_hot)
    bin_indices = torch.bucketize(distances, bins)
    return F.one_hot(bin_indices, num_classes=len(bins) + 1).to(dtype=coordinates.dtype)


def _broadcast_timestep(timestep: Tensor) -> Tensor:
    r"""Append singleton coordinate axes to a per-sample or per-atom timestep."""
    if timestep.ndim == 1:
        return timestep.unsqueeze(-1).unsqueeze(-1)
    if timestep.ndim == 2:
        return timestep.unsqueeze(-1)
    return timestep


def _validate_attention_backend(backend: str) -> str:
    r"""Validate and return the dense attention backend name.

    ``"vanilla"`` is retained as the backward-compatible eager PyTorch alias.
    """
    if backend == "vanilla":
        return backend
    try:
        return resolve_config_backend(backend)
    except ValueError as error:
        fail(
            "value_invalid",
            RequestRef("dense_attention_backend", str(backend)),
            expected=("auto", "vanilla", "eager", "sdpa", "oops"),
            reason=str(error),
        )


def _attention_dispatch_backend(module: nn.Module) -> str:
    r"""Resolve the shared backend request owned by an attention module."""
    backend = getattr(module, "dense_attention_backend", "vanilla")
    return "eager" if backend == "vanilla" else backend


def _use_dense_sdpa(module: nn.Module, tensor: Tensor) -> bool:
    r"""Return whether dense attention should use scaled dot-product attention."""
    backend = getattr(module, "dense_attention_backend", "vanilla")
    return backend in {"sdpa", "oops"} or (backend == "auto" and tensor.device.type == "mps" and not module.training)


def _dense_pair_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    bias: Tensor,
    *,
    scale: float,
    allowed: Tensor | None = None,
    backend: str = "auto",
) -> Tensor:
    r"""Scaled dot-product attention on ``(..., H, Q, C)`` with additive pair bias.

    The attention core is dispatched through the shared OFoldX backend layer so
    OOps/SDPA/eager implementations share one canonical call path.
    """
    return cast(
        Tensor,
        _dispatch_projected_attention(
            query,
            key,
            value,
            biases=(bias,),
            attention_mask=allowed,
            scale=scale,
            backend=backend,
        ),
    )


def _indices_to_mask(neighbor_indices: Tensor) -> Tensor:
    r"""Convert ``(L, k)`` or ``(B, L, k)`` neighbour indices to a boolean key mask."""
    neighbor_indices = neighbor_indices.to(dtype=torch.long)
    if neighbor_indices.ndim == 2:
        num_positions = neighbor_indices.shape[0]
        mask = torch.zeros((num_positions, num_positions), dtype=torch.bool, device=neighbor_indices.device)
        mask.scatter_(1, neighbor_indices, torch.ones_like(neighbor_indices, dtype=torch.bool))
    elif neighbor_indices.ndim == 3:
        batch_size, num_positions, _ = neighbor_indices.shape
        mask = torch.zeros((batch_size, num_positions, num_positions), dtype=torch.bool, device=neighbor_indices.device)
        mask.scatter_(2, neighbor_indices, torch.ones_like(neighbor_indices, dtype=torch.bool))
    else:
        fail("value_invalid", RequestRef("neigh_idx", str(neighbor_indices.ndim)), expected="2 or 3")
    return mask


def _sparse_pairwise_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    bias: Tensor,
    indices: Tensor,
    num_attention_heads: int,
    gather_bias: bool = True,
    gate: Tensor | None = None,
    full: bool = False,
) -> Tensor:
    r"""Attention restricted to the keys named by ``indices`` with pair bias."""
    batch_size, length, channels = query.shape
    num_keys = indices.shape[-1]
    if full:
        return _dense_pairwise_attention(
            query=query,
            key=key,
            value=value,
            bias=bias,
            num_attention_heads=num_attention_heads,
            valid_mask=_indices_to_mask(indices),
            gate=gate,
        )
    batch_index = torch.arange(batch_size, device=query.device).view(-1, 1, 1)
    if indices.shape[0] == 1 and batch_size != 1:
        expanded_indices = indices.expand(batch_size, -1, -1)
    else:
        expanded_indices = indices
    gathered_key = key[batch_index, expanded_indices].contiguous()
    gathered_value = value[batch_index, expanded_indices].contiguous()
    if gather_bias:
        query_index = torch.arange(length, device=query.device).view(1, length, 1).expand(batch_size, -1, num_keys)
        if bias.ndim == 3:
            gathered_bias = bias[query_index, expanded_indices, :]
        elif bias.ndim == 4:
            gathered_bias = bias[batch_index, query_index, expanded_indices, :]
        else:
            fail("value_invalid", RequestRef("bias", f"shape={tuple(bias.shape)}"))
    else:
        if bias.shape != (batch_size, length, num_keys, num_attention_heads):
            fail("value_invalid", RequestRef("bias", f"shape={tuple(bias.shape)}"))
        gathered_bias = bias
    gathered_bias = gathered_bias.contiguous()
    query = query.reshape(batch_size, length, num_attention_heads, channels // num_attention_heads)
    gathered_key = gathered_key.reshape(
        batch_size, length, num_keys, num_attention_heads, channels // num_attention_heads
    )
    gathered_value = gathered_value.reshape(
        batch_size, length, num_keys, num_attention_heads, channels // num_attention_heads
    )
    gathered_bias = gathered_bias.reshape(batch_size, length, num_keys, num_attention_heads)
    query = query.permute(0, 2, 1, 3)
    gathered_key = gathered_key.permute(0, 3, 1, 2, 4)
    gathered_value = gathered_value.permute(0, 3, 1, 2, 4)
    gathered_bias = gathered_bias.permute(0, 3, 1, 2)
    attention = torch.einsum("...ld,...lkd->...lk", query, gathered_key)
    attention = attention / math.sqrt(channels // num_attention_heads)
    attention = attention + gathered_bias
    attention = torch.softmax(attention, dim=-1)
    output = torch.einsum("...ij,...ijc->...ic", attention, gathered_value)
    if gate is not None:
        gate = gate.reshape(batch_size, length, num_attention_heads, channels // num_attention_heads).permute(
            0, 2, 1, 3
        )
        output = output * gate
    output = output.permute(0, 2, 1, 3).reshape(batch_size, length, channels).contiguous()
    return output


def _dense_pairwise_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    bias: Tensor,
    num_attention_heads: int,
    valid_mask: Tensor | None = None,
    gate: Tensor | None = None,
) -> Tensor:
    r"""Dense pair-biased attention with optional validity mask and gating."""
    batch_size, length, channels = query.shape
    num_keys = length
    query = query.reshape(batch_size, length, num_attention_heads, channels // num_attention_heads).permute(0, 2, 1, 3)
    key = key.reshape(batch_size, num_keys, num_attention_heads, channels // num_attention_heads).permute(0, 2, 1, 3)
    value = value.reshape(batch_size, num_keys, num_attention_heads, channels // num_attention_heads).permute(
        0, 2, 1, 3
    )
    if bias.ndim == 3:
        bias = bias.unsqueeze(0).expand(batch_size, -1, -1, -1)
    bias = bias.reshape(batch_size, length, num_keys, num_attention_heads).permute(0, 3, 1, 2)
    attention = torch.einsum("...ld,...kd->...lk", query, key)
    attention = attention / math.sqrt(channels // num_attention_heads)
    attention = attention + bias
    if valid_mask is not None:
        attention = attention.masked_fill(~valid_mask.unsqueeze(1), float("-inf"))
    attention = torch.softmax(attention, dim=-1)
    output = torch.einsum("...ij,...jc->...ic", attention, value)
    if gate is not None:
        gate = gate.reshape(batch_size, length, num_attention_heads, channels // num_attention_heads).permute(
            0, 2, 1, 3
        )
        output = output * gate
    return output.permute(0, 2, 1, 3).reshape(batch_size, length, channels).contiguous()


def _atom_valid_mask(atom_to_token: Tensor, max_atoms_per_token: int | None = None) -> Tensor:
    r"""Return a ``(n_tokens, A)`` mask marking atoms present in each token."""
    _tokens, counts = torch.unique(atom_to_token, return_counts=True)
    num_slots = int(counts.max()) if max_atoms_per_token is None else int(max_atoms_per_token)
    atom_index_grid = torch.arange(num_slots, device=atom_to_token.device)[None, :]
    return atom_index_grid < counts[:, None]


def _atoms_to_token_grid(atom_hidden: Tensor, valid_mask: Tensor) -> Tensor:
    r"""Scatter flat atoms ``(B, L, C)`` into ``(B, I, A, C)`` token padding."""
    batch_size, _, channels = atom_hidden.shape
    num_tokens, num_slots = valid_mask.shape
    flat_indices = valid_mask.flatten().nonzero(as_tuple=False).squeeze(1)
    grid = atom_hidden.new_zeros(batch_size, num_tokens * num_slots, channels)
    grid = grid.index_copy(1, flat_indices, atom_hidden)
    return grid.reshape(batch_size, num_tokens, num_slots, channels)


def _token_grid_to_atoms(token_grid: Tensor, valid_mask: Tensor) -> Tensor:
    r"""Gather ``(B, I, A, C)`` back into flat atoms ``(B, L, C)``."""
    batch_size, num_tokens, num_slots, channels = token_grid.shape
    flat_indices = valid_mask.flatten().nonzero(as_tuple=False).squeeze(1)
    return token_grid.reshape(batch_size, num_tokens * num_slots, channels).index_select(1, flat_indices)


@torch.no_grad()
def _local_attention_mask(
    atom_to_token: Tensor,
    num_sequence_neighbours: int,
    max_keys: int,
    chain_id: Tensor | None = None,
    base_mask: Tensor | None = None,
) -> Tensor:
    r"""Build an ``(L, L)`` mask of whole sequence-neighbour tokens within ``max_keys``."""
    device = atom_to_token.device
    length = atom_to_token.shape[0]
    max_keys = min(max_keys, length)
    num_tokens = int(atom_to_token.max()) + 1
    atoms_per_token = torch.zeros(num_tokens, device=device, dtype=torch.long)
    atoms_per_token.scatter_add_(0, atom_to_token.long(), torch.ones_like(atom_to_token, dtype=torch.long))
    token_indices = torch.arange(num_tokens, device=device)
    token_diff = (token_indices[:, None] - token_indices[None, :]).abs()
    atom_indices = torch.arange(length, device=device)
    atom_diff = (atom_indices[:, None] - atom_indices[None, :]).abs()
    token_mask = token_diff <= num_sequence_neighbours
    token_i = atom_to_token[:, None]
    token_j = atom_to_token[None, :]
    mask = token_mask[token_i, token_j]
    mask = mask & (atom_diff <= (max_keys // 2))
    queries_per_token = torch.zeros((length, num_tokens), device=device, dtype=torch.long)
    queries_per_token.scatter_add_(1, atom_to_token.long()[None, :].expand(length, -1).contiguous(), mask.long())
    fully_included = queries_per_token == atoms_per_token[None, :]
    atoms_fully_included = torch.zeros((num_tokens, num_tokens), device=device, dtype=torch.long)
    atoms_fully_included.index_add_(0, atom_to_token.long(), fully_included.long())
    full_token_mask = atoms_fully_included == atoms_per_token[:, None]
    full_token_mask = full_token_mask[token_i, token_j]
    mask &= full_token_mask
    if chain_id is not None:
        same_chain = chain_id.unsqueeze(-1) == chain_id.unsqueeze(-2)
        mask = mask & same_chain
    if base_mask is not None:
        mask = mask & base_mask
    return mask


def _extend_attention_mask(mask: Tensor, distances: Tensor, max_keys: int) -> Tensor:
    r"""Extend forced neighbours with nearest distance keys to exactly ``max_keys`` per row."""
    if distances.ndim == 2:
        distances = distances.unsqueeze(0)
    batch_size, length, _ = distances.shape
    max_keys = min(max_keys, length)
    if mask.shape != (length, length) or distances.shape != (batch_size, length, length):
        fail(
            "value_invalid",
            RequestRef("mask", f"shape={tuple(mask.shape)}"),
            reason="attention mask and distance shapes disagree",
        )
    device = distances.device
    inf = torch.tensor(float("inf"), dtype=distances.dtype, device=device)
    all_row_indices = torch.arange(length, device=device).unsqueeze(0).expand(length, length)
    indices = torch.where(mask.contiguous(), all_row_indices, inf).sort(dim=1)[0][:, :max_keys]
    distances = torch.where(mask.contiguous(), inf, distances)
    filler_indices = torch.topk(distances, max_keys, dim=-1, largest=False).indices.flip(dims=[-1])
    to_fill = (indices == inf).expand_as(filler_indices).contiguous()
    indices = indices.expand_as(filler_indices).contiguous()
    indices = torch.where(to_fill, filler_indices, indices)
    return indices.long()


def _sparse_attention_indices(
    token_index: Tensor,
    distances: Tensor,
    num_sequence_neighbours: int,
    max_keys: int,
    chain_id: Tensor | None = None,
    base_mask: Tensor | None = None,
) -> Tensor:
    r"""Build sorted sparse attention key indices from local and neighbour masks."""
    mask = _local_attention_mask(
        token_index,
        num_sequence_neighbours,
        max_keys,
        chain_id=chain_id,
        base_mask=base_mask,
    )
    indices = _extend_attention_mask(mask, distances, max_keys)
    indices, _ = torch.sort(indices, dim=-1)
    if indices.shape[-1] != max_keys:
        fail("value_invalid", RequestRef("max_keys", str(max_keys)))
    return indices.detach()


@torch.no_grad()
def _interchain_sparse_attention_indices(
    atom_to_token: Tensor,
    distances: Tensor,
    num_sequence_neighbours: int,
    intra_chain_keys: int,
    inter_chain_keys: int,
    chain_id: Tensor,
    base_mask: Tensor,
) -> Tensor:
    r"""Reserve a fraction of attention keys for inter-chain contacts."""
    inter_chain_cutoff = 12.0
    length = distances.shape[-1]
    inter_chain_keys = min(inter_chain_keys, length)
    same_chain = chain_id[:, None] == chain_id[None, :]
    local = (atom_to_token[:, None] - atom_to_token[None, :]).abs() <= num_sequence_neighbours
    inf = float("inf")
    inter_distances = distances.masked_fill(~(base_mask & ~same_chain) | (distances >= inter_chain_cutoff), inf)
    for chain in torch.unique(chain_id).tolist():
        columns = chain_id == chain
        chain_distances = inter_distances[..., columns]
        inter_distances[..., columns] = chain_distances.argsort(-1).argsort(-1) * inter_chain_cutoff + chain_distances
    reserved_distances, reserved = torch.topk(inter_distances, inter_chain_keys, dim=-1, largest=False)
    filled = torch.isfinite(reserved_distances)
    intra_distances = torch.where(same_chain, distances, distances + (distances.max() + 1.0))
    intra_distances.masked_fill_(base_mask & same_chain & local, -1.0)
    intra_distances.masked_fill_(~base_mask, inf)
    intra_distances.scatter_(
        -1,
        reserved,
        torch.where(filled, inf, intra_distances.gather(-1, reserved)),
    )
    intra_chain_indices = torch.topk(
        intra_distances, min(intra_chain_keys + inter_chain_keys, length), dim=-1, largest=False
    ).indices
    inter_chain_indices = torch.where(
        filled, reserved, intra_chain_indices[..., intra_chain_keys : intra_chain_keys + inter_chain_keys]
    )
    return torch.cat([intra_chain_indices[..., :intra_chain_keys], inter_chain_indices], dim=-1).detach()


@torch.no_grad()
def _create_attention_indices(
    features: Mapping[str, Tensor],
    num_attention_keys: int,
    num_attention_neighbours: int,
    coordinates: Tensor | None = None,
    atom_to_token: Tensor | None = None,
) -> Tensor:
    r"""Create sparse structure- and sequence-local attention key indices."""
    atom_to_token = features["atom_to_token"] if atom_to_token is None else atom_to_token
    device = coordinates.device if coordinates is not None else atom_to_token.device
    length = len(atom_to_token)
    if coordinates is None:
        dtype = (
            features["reference_positions"].dtype if "reference_positions" in features else torch.get_default_dtype()
        )
        # Deterministic zero-coordinate fallback keeps canonical execution RNG-free.
        coordinates = torch.zeros((1, length, 3), device=device, dtype=dtype)
    distances = _pairwise_distances(coordinates)
    base_mask = ~features["unindexing_pair_mask"][atom_to_token[None, :], atom_to_token[:, None]]
    actual_keys = min(num_attention_keys, length)
    chain_ids = features["chain_index"][atom_to_token] if "chain_index" in features else None
    if chain_ids is not None and len(torch.unique(chain_ids)) > 3:
        inter_chain_keys = max(32, actual_keys // 4)
        intra_chain_keys = actual_keys - inter_chain_keys
        return _interchain_sparse_attention_indices(
            atom_to_token,
            distances,
            num_sequence_neighbours=num_attention_neighbours,
            intra_chain_keys=intra_chain_keys,
            inter_chain_keys=inter_chain_keys,
            chain_id=chain_ids,
            base_mask=base_mask,
        )
    return _sparse_attention_indices(
        atom_to_token,
        distances,
        num_sequence_neighbours=num_attention_neighbours,
        max_keys=actual_keys,
        chain_id=chain_ids,
        base_mask=base_mask,
    )


def _gather_nodes(x: Tensor, indices: Tensor) -> Tensor:
    r"""Gather nodes along the leading ragged node axis, never crossing examples."""
    if isinstance(x, NestedTensor) or isinstance(indices, NestedTensor):
        if not isinstance(x, NestedTensor) or not isinstance(indices, NestedTensor):
            raise ValueError("nested node gathering requires NestedTensor source and indices")
        if x.ragged_dims != (0,):
            raise ValueError("nested node gathering requires a leading ragged node axis")
        device = x.device
        offsets = x.packed_offsets(device=device, dtype=torch.long)
        batch = indices.packed_batch_indices(device=device)
        index = offsets[batch] + indices.values().long()
        gathered = x.values().index_select(0, index)
        return indices.packed_with_static_tail(gathered)
    b = int(x.shape[0])
    channels = x.shape[-1]
    middle = x.shape[1:-2]
    flat = indices.reshape(b, -1)
    if not middle:
        index = flat[:, :, None].expand(b, flat.shape[1], channels)
        return torch.gather(x, 1, index).reshape(b, *indices.shape[1:], channels)
    index = flat[:, None, :, None].expand(b, middle[0], flat.shape[1], channels)
    return torch.gather(x, 2, index).reshape(b, *middle, *indices.shape[1:], channels)


def _group_atoms(x: Tensor, features: dict[str, Any]) -> Tensor:
    r"""Scatter compact atom features ``(..., L, C)`` into ``(..., I, A, C)`` slots."""
    if isinstance(x, NestedTensor) or isinstance(features["atom_valid"], NestedTensor):
        if not isinstance(x, NestedTensor) or not isinstance(features["atom_slots"], NestedTensor):
            raise ValueError("nested atom grouping requires NestedTensor atom features and slots")
        nested_x = cast(NestedTensor, _mask_nodes(cast(NestedTensor, x), features["atom_valid"]))
        slots = cast(NestedTensor, cast(NestedTensor, features["atom_slots"]).long())
        device = nested_x.device
        offsets = nested_x.packed_offsets(device=device, dtype=torch.long)
        batch = slots.packed_batch_indices(device=device)
        index = offsets[batch] + slots.values().long()
        gathered = nested_x.values().index_select(0, index)
        grouped = slots.packed_with_static_tail(gathered)
        return torch.where(features["slot_valid"].unsqueeze(-1), grouped, 0)
    grouped_dense = _gather_nodes(_mask_nodes(x, features["atom_valid"]), features["atom_slots"])
    slot_valid = features["slot_valid"]
    if grouped_dense.ndim == 5 and slot_valid.ndim == 3:
        slot_valid = slot_valid[:, None]
    return torch.where(slot_valid[..., None], grouped_dense, 0)


def _ungroup_atoms(x: Tensor, features: dict[str, Any]) -> Tensor:
    r"""Gather token-grid features ``(..., I, A, C)`` back to compact atoms ``(..., L, C)``."""
    if isinstance(x, NestedTensor) or isinstance(features["atom_valid"], NestedTensor):
        if not isinstance(x, NestedTensor) or not isinstance(features["atom_slot_inverse"], NestedTensor):
            raise ValueError("nested atom ungrouping requires NestedTensor grid features and inverse slots")
        inverse = cast(NestedTensor, cast(NestedTensor, features["atom_slot_inverse"]).long())
        nested_x = cast(NestedTensor, x)
        device = nested_x.device
        offsets = nested_x.packed_offsets(device=device, dtype=torch.long)
        batch = inverse.packed_batch_indices(device=device)
        index = offsets[batch] + inverse.values().long()
        gathered = nested_x.values().index_select(0, index)
        return _mask_nodes(cast(NestedTensor, inverse.packed_with_static_tail(gathered)), features["atom_valid"])
    flat = x.flatten(-3, -2)
    return _mask_nodes(_gather_nodes(flat, features["atom_slot_inverse"]), features["atom_valid"])


def _pool_atoms(x: Tensor, features: dict[str, Any]) -> Tensor:
    r"""Mean-pool compact atom features ``(..., L, C)`` onto tokens ``(..., I, C)``."""
    if isinstance(x, NestedTensor) or isinstance(features["token_valid"], NestedTensor):
        if not isinstance(x, NestedTensor):
            raise ValueError("nested atom pooling requires NestedTensor atom features")
        atom_to_token = cast(NestedTensor, features["atom_to_token"])
        token_valid = cast(NestedTensor, features["token_valid"])
        atom_valid = cast(NestedTensor, features["atom_valid"])
        values = x.values()
        token_values = atom_to_token.values().long()
        atom_batch = atom_to_token.packed_batch_indices(device=values.device)
        token_offsets = token_valid.packed_offsets(device=values.device, dtype=torch.long)
        index = token_offsets[atom_batch] + token_values
        dtype = values.dtype
        tail_shape = tuple(values.shape[1:])
        out = torch.zeros(
            (token_valid.values().shape[0], *tail_shape),
            dtype=dtype,
            device=values.device,
        )
        weights = atom_valid.values().to(dtype)
        weight_shape = (-1,) + (1,) * len(tail_shape)
        weighted = values * weights.reshape(weight_shape)
        out.index_add_(0, index, weighted)
        counts = torch.zeros(token_valid.values().shape[0], dtype=dtype, device=values.device)
        counts.index_add_(0, index, weights)
        pooled = token_valid.packed_with_static_tail(out / counts.clamp_min(1).reshape(weight_shape))
        return _mask_nodes(pooled, features["token_valid"])
    grouped = _group_atoms(x, features)
    count = features["slot_valid"].sum(-1).clamp(min=1)
    if grouped.ndim == 5 and count.ndim == 2:
        denominator = count[:, None, :, None]
    else:
        denominator = count[..., None]
    mean = grouped.sum(-2) / denominator
    return _mask_nodes(mean, features["token_valid"])


def _pool_pairs(x: Tensor, features: dict[str, Any]) -> Tensor:
    r"""Mean-pool atom-pair features ``(..., L, L, C)`` onto ``(..., I, I, C)``."""
    if isinstance(x, NestedTensor) or isinstance(features["token_valid"], NestedTensor):
        if not isinstance(x, NestedTensor) or not isinstance(features["token_valid"], NestedTensor):
            raise ValueError("nested pair pooling requires NestedTensor atom-pair features and tokens")
        atom_pair, token_pair, atom_row, atom_col, _tok_row, target = _nested_atom_token_pair_indices(features)
        atom_valid_values = features["atom_valid"].bool().values()
        weights = atom_valid_values[atom_row] & atom_valid_values[atom_col]
        values = _mask_pairs(x, features["atom_valid"]).values()
        dtype = values.dtype
        output = torch.zeros(
            (token_pair.values().shape[0], x.shape[-1]),
            dtype=dtype,
            device=values.device,
        )
        counts = torch.zeros(token_pair.values().shape[0], dtype=dtype, device=values.device)
        weight_values = weights.to(dtype)
        output.index_add_(0, target, values * weight_values[:, None])
        counts.index_add_(0, target, weight_values)
        pooled = token_pair.packed_with_static_tail(output / counts.clamp_min(1)[:, None])
        return _mask_pairs(pooled, features["token_valid"])
    if x.ndim == 4:
        return _pool_pairs(x.unsqueeze(-4), features).squeeze(-4)
    b, d = x.shape[:2]
    i = features["token_valid"].shape[-1]
    tok = features["atom_to_token"]
    if tok.ndim == 2:
        tok = tok[:, None].expand(b, d, -1)
    assignment = F.one_hot(tok.long(), i)
    assignment = assignment * features["atom_valid"][:, None, :, None]
    count = assignment.sum(2)
    denominator = (count[:, :, :, None] * count[:, :, None, :]).clamp(min=1)
    x = _mask_pairs(x, features["atom_valid"][:, None])
    assignment = assignment.to(x.dtype)
    sums = torch.einsum("bdli,bdlmc,bdmj->bdijc", assignment, x, assignment)
    means = sums / denominator[..., None]
    valid = features["token_valid"]
    if valid.ndim == 2:
        valid = valid[:, None].expand(b, d, -1)
    return _mask_pairs(means, valid)


def _nested_atom_token_pair_indices(
    features: Mapping[str, Any],
) -> tuple[NestedTensor, NestedTensor, Tensor, Tensor, Tensor, Tensor]:
    r"""Map packed atom-pair rows onto token-pair rows and packed indices."""
    atom_valid = features["atom_valid"].bool()
    token_valid = features["token_valid"].bool()
    atom_to_token = features["atom_to_token"].long()
    device = atom_valid.device
    atom_pair, atom_batch, atom_row, atom_col = _nested_pair_layout(atom_valid)
    token_pair = cast(NestedTensor, pair_mask_from_token_mask(token_valid, backend="auto"))
    atom_batch_index, atom_offsets, _atom_local_index, _atom_lengths = _nested_node_layout(atom_valid)
    _token_batch, token_offsets, _token_local, _token_lengths = _nested_node_layout(token_valid)
    atom_row_global = atom_offsets[atom_batch] + atom_row
    atom_col_global = atom_offsets[atom_batch] + atom_col
    token_values = atom_to_token.values().long()
    token_row_local = token_values[atom_row_global]
    token_col_local = token_values[atom_col_global]
    token_lengths = token_valid.element_sizes()[:, 0].to(device=device, dtype=torch.long)[atom_batch].clamp_min(1)
    token_offsets_chunk = token_pair.packed_offsets(device=device, dtype=torch.long)
    target_index = token_offsets_chunk[atom_batch] + token_row_local * token_lengths + token_col_local
    return atom_pair, token_pair, atom_row_global, atom_col_global, token_row_local, target_index


def _nested_grid_to_token_indices(grid: NestedTensor, token_reference: NestedTensor) -> Tensor:
    r"""Map every packed token-grid row to its packed token row and local slot."""
    device = grid.device
    total_grid = int(grid.values().shape[0])
    batch = grid.packed_batch_indices(device=device)
    grid_offsets = grid.packed_offsets(device=device, dtype=torch.long)
    local = torch.arange(total_grid, device=device) - grid_offsets[batch]
    columns = grid.element_sizes()[:, 1].to(device=device, dtype=torch.long)[batch].clamp_min(1)
    token_local = torch.div(local, columns, rounding_mode="floor")
    token_offsets = token_reference.packed_offsets(device=device, dtype=torch.long)
    return token_offsets[batch] + token_local


def _nested_gated_cross_attention_upcast(
    module: Any,
    query_grid: NestedTensor,
    key_token: NestedTensor,
    slot_valid: NestedTensor,
) -> NestedTensor:
    r"""Apply gated cross-attention from token splits to per-token atom slots."""
    query = module.query_norm(query_grid)
    key_value = module.context_norm(key_token)
    gate = torch.sigmoid(module.gate_projection(query))
    query = module.query_projection(query)
    key = module.key_projection(key_value)
    value = module.value_projection(key_value)
    if module.query_key_norm:
        key = module.key_rms_norm(key)
        query = module.query_rms_norm(query)
    token_row = _nested_grid_to_token_indices(query_grid, key_token)
    q_values = query.values()
    gate_values = gate.values()
    k_values = key.values()
    v_values = value.values()
    total_grid = q_values.shape[0]
    num_keys = k_values.shape[1]
    heads = module.num_attention_heads
    channels = q_values.shape[-1]
    head_size = channels // heads
    q_heads = q_values.reshape(total_grid, heads, head_size)
    k_heads = k_values.index_select(0, token_row).reshape(total_grid, num_keys, heads, head_size).permute(0, 2, 1, 3)
    v_heads = v_values.index_select(0, token_row).reshape(total_grid, num_keys, heads, head_size).permute(0, 2, 1, 3)
    logits = torch.einsum("nhd,nhkd->nhk", q_heads, k_heads) * module.attention_scale
    attention = torch.softmax(logits, dim=-1)
    attended = torch.einsum("nhk,nhkd->nhd", attention, v_heads)
    gate_heads = gate_values.reshape(total_grid, heads, head_size)
    output = (attended * gate_heads).reshape(total_grid, channels)
    output = torch.where(slot_valid.values().bool()[:, None], output, 0)
    output = module.output_dropout(module.output_projection(output))
    return query_grid.packed_with_static_tail(output)


def _nested_gated_cross_attention_downcast(
    module: Any,
    token_query: NestedTensor,
    atom_grid: NestedTensor,
    slot_valid: NestedTensor,
) -> NestedTensor:
    r"""Apply gated cross-attention from per-token atom slots back onto tokens."""
    query = module.query_norm(token_query)
    key_value = module.context_norm(atom_grid)
    gate = torch.sigmoid(module.gate_projection(query))
    query = module.query_projection(query)
    key = module.key_projection(key_value)
    value = module.value_projection(key_value)
    if module.query_key_norm:
        key = module.key_rms_norm(key)
        query = module.query_rms_norm(query)
    token_row = _nested_grid_to_token_indices(atom_grid, token_query)
    q_values = query.values()
    gate_values = gate.values()
    k_values = key.values()
    v_values = value.values()
    total_tokens = q_values.shape[0]
    total_grid = k_values.shape[0]
    heads = module.num_attention_heads
    channels = q_values.shape[-1]
    head_size = channels // heads
    compute_dtype = q_values.dtype
    q_heads = q_values.reshape(total_tokens, heads, head_size)
    k_heads = k_values.reshape(total_grid, heads, head_size)
    v_heads = v_values.reshape(total_grid, heads, head_size)
    q_per_grid = q_heads.index_select(0, token_row)
    logits = torch.einsum("nhd,nhd->nh", q_per_grid, k_heads) * module.attention_scale
    valid_grid = slot_valid.values().bool()
    masked_logits = logits.masked_fill(~valid_grid[:, None], float("-inf"))
    max_logits = torch.full((total_tokens, heads), float("-inf"), dtype=compute_dtype, device=logits.device)
    max_logits.scatter_reduce_(
        0,
        token_row[:, None].expand(total_grid, heads),
        masked_logits,
        reduce="amax",
        include_self=True,
    )
    safe_max = torch.where(torch.isfinite(max_logits), max_logits, torch.zeros_like(max_logits))
    shifted = masked_logits - safe_max.index_select(0, token_row)
    weights = torch.where(
        valid_grid[:, None] & torch.isfinite(shifted),
        torch.exp(shifted),
        torch.zeros_like(shifted),
    )
    denominator = torch.zeros((total_tokens, heads), dtype=compute_dtype, device=logits.device).index_add_(
        0, token_row, weights
    )
    weights = weights / denominator.index_select(0, token_row).clamp_min(1e-12)
    weighted = v_heads * weights[..., None]
    attended = torch.zeros((total_tokens, heads, head_size), dtype=compute_dtype, device=logits.device).index_add_(
        0,
        token_row,
        weighted,
    )
    gate_heads = gate_values.reshape(total_tokens, heads, head_size)
    output = (attended.to(q_values.dtype) * gate_heads).reshape(total_tokens, channels)
    output = module.output_dropout(module.output_projection(output))
    return token_query.packed_with_static_tail(output)


def _gated_cross_attention(
    module: Any,
    query: Tensor,
    key_value: Tensor,
    attention_mask: Tensor | None,
    pair_bias: Tensor | None = None,
) -> Tensor:
    r"""Apply the module's gated cross-attention over arbitrary leading positions.

    ``query`` has shape ``(N, P, Q, C_q)``, ``key_value`` has shape
    ``(N, P, K, C_kv)`` and ``attention_mask`` broadcasts to ``(N, P, Q, K)``.
    The attention core dispatches through the shared OFoldX backend layer.
    """
    query = module.query_norm(query)
    key_value = module.context_norm(key_value)
    gate = torch.sigmoid(module.gate_projection(query))
    query = module.query_projection(query)
    key = module.key_projection(key_value)
    value = module.value_projection(key_value)
    if module.query_key_norm:
        key = module.key_rms_norm(key)
        query = module.query_rms_norm(query)
    n, p, nq, c = query.shape
    nk = key.shape[2]
    h = module.num_attention_heads
    ds = c // h
    flat_query = query.reshape(n * p, nq, h, ds).transpose(1, 2)
    flat_key = key.reshape(n * p, nk, h, ds).transpose(1, 2)
    flat_value = value.reshape(n * p, nk, h, ds).transpose(1, 2)
    biases: tuple[Tensor, ...] | None = None
    if pair_bias is not None:
        bias = module.pair_bias_projection(module.pair_bias_norm(pair_bias))
        bias = bias.reshape(n, p, nq, nk, h).permute(0, 1, 4, 2, 3).reshape(n * p, h, nq, nk)
        biases = (bias,)
    mask = attention_mask
    if mask is not None:
        if mask.ndim == 3:
            if tuple(mask.shape) in {(p, nq, nk), (nq, 1, nk)}:
                mask = mask.unsqueeze(0)
            else:
                fail(
                    "value_invalid",
                    RequestRef("attention_mask", f"shape={tuple(mask.shape)}"),
                    expected=(p, nq, nk),
                )
        if mask.ndim == 2:
            mask = mask[None, None]
        if mask.ndim != 4:
            fail(
                "value_invalid",
                RequestRef("attention_mask", f"shape={tuple(mask.shape)}"),
                expected=(n, p, nq, nk),
            )
        mask = mask.expand(n, p, nq, nk).reshape(n * p, nq, nk)
    attended = _dispatch_projected_attention(
        flat_query,
        flat_key,
        flat_value,
        biases=biases,
        attention_mask=mask,
        scale=module.attention_scale,
        backend=module.backend,
    )
    attended = cast(Tensor, attended).reshape(n, p, h, nq, ds)
    gate_heads = gate.reshape(n, p, nq, h, ds).permute(0, 1, 3, 2, 4)
    output = (attended * gate_heads).permute(0, 1, 3, 2, 4).reshape(n, p, nq, c)
    return module.output_dropout(module.output_projection(output))


def _expand_slot_valid(features: dict[str, Any], lead: tuple[int, ...]) -> Tensor:
    slot_valid = features["slot_valid"]
    # Masks in prepared features are B-leading. Add diffusion axes when the
    # operation carries an explicit D axis beyond the example batch.
    if len(lead) == 2 and slot_valid.shape[0] == lead[0] and slot_valid.ndim == 3:
        slot_valid = slot_valid[:, None].expand(lead[0], lead[1], *slot_valid.shape[1:])
    return slot_valid


def _downcast(
    module: Any,
    atom_hidden: Tensor,
    token_features: Tensor | None,
    conditioning: Tensor | None,
    features: dict[str, Any],
) -> Tensor:
    r"""Downcast compact atom features onto token features with validity masks."""
    if isinstance(atom_hidden, NestedTensor) or isinstance(features["atom_valid"], NestedTensor):
        if not isinstance(atom_hidden, NestedTensor) or not isinstance(
            token_features if token_features is not None else features["token_valid"], NestedTensor
        ):
            raise ValueError("nested downcast requires NestedTensor atom and token features")
        if module.method == "mean":
            update = module.atom_projection(_pool_atoms(atom_hidden, features))
        elif module.method == "cross_attention":
            if token_features is None:
                raise ValueError("Cross-attention downcast requires token features")
            grouped = _group_atoms(atom_hidden, features)
            update = _nested_gated_cross_attention_downcast(
                module.cross_attention,
                cast(NestedTensor, token_features),
                cast(NestedTensor, grouped),
                cast(NestedTensor, features["slot_valid"]),
            )
        else:
            raise ValueError(f"Unsupported downcast method: {module.method!r}")
        updated = token_features + update if token_features is not None else update
        if module.conditioning_projection is not None:
            if conditioning is None:
                raise ValueError("Downcast conditioning projection requires conditioning features")
            updated = updated + module.conditioning_projection(conditioning)
        return _mask_nodes(updated, features["token_valid"])
    lead = tuple(atom_hidden.shape[:-2])
    grouped = _group_atoms(atom_hidden, features)
    if module.method == "mean":
        projected = module.atom_projection(grouped)
        count = features["slot_valid"].sum(-1).clamp(min=1)
        if projected.ndim == 5 and count.ndim == 2:
            denominator = count[:, None, :, None]
        else:
            denominator = count[..., None]
        update = projected.sum(-2) / denominator
    elif module.method == "cross_attention":
        if token_features is None:
            raise ValueError("Cross-attention downcast requires token features")
        slot_valid = _expand_slot_valid(features, lead)
        gflat = _flatten_leading(grouped, lead)
        tflat = _flatten_leading(token_features, lead)
        valid_flat = slot_valid.reshape(-1, slot_valid.shape[-2], slot_valid.shape[-1])
        mask = valid_flat[:, :, None, :]
        update = _gated_cross_attention(
            module.cross_attention,
            tflat.unsqueeze(-2),
            gflat,
            mask,
        ).squeeze(-2)
        update = update.reshape(*lead, token_features.shape[-2], -1)
    else:
        raise ValueError(f"Unsupported downcast method: {module.method!r}")
    updated = token_features + update if token_features is not None else update
    if module.conditioning_projection is not None:
        if conditioning is None:
            raise ValueError("Downcast conditioning projection requires conditioning features")
        updated = updated + module.conditioning_projection(conditioning)
    return _mask_nodes(updated, features["token_valid"])


def _upcast(module: Any, atom_hidden: Tensor, token_features: Tensor, features: dict[str, Any]) -> Tensor:
    r"""Expand token features onto token-grouped atom slots with validity masks."""
    if isinstance(atom_hidden, NestedTensor) or isinstance(token_features, NestedTensor):
        if not isinstance(atom_hidden, NestedTensor) or not isinstance(token_features, NestedTensor):
            raise ValueError("nested upcast requires NestedTensor atom and token features")
        grouped = cast(NestedTensor, _group_atoms(atom_hidden, features))
        token_nested = cast(NestedTensor, token_features)
        if module.method == "broadcast":
            projected = module.projection(token_nested)
            token_row = _nested_grid_to_token_indices(grouped, token_nested)
            expanded = projected.values().index_select(0, token_row)
            grouped = grouped.packed_with_static_tail(grouped.values() + expanded)
        elif module.method == "cross_attention":
            split = token_nested.unflatten(-1, (module.num_splits, -1))
            update = _nested_gated_cross_attention_upcast(
                module.cross_attention,
                grouped,
                cast(NestedTensor, split),
                cast(NestedTensor, features["slot_valid"]),
            )
            grouped = grouped.packed_with_static_tail(grouped.values() + update.values())
        else:
            raise ValueError(f"Unsupported upcast method: {module.method!r}")
        return _ungroup_atoms(grouped, features)
    lead = tuple(atom_hidden.shape[:-2])
    dense_grouped = _group_atoms(atom_hidden, features)
    if module.method == "broadcast":
        dense_grouped = dense_grouped + module.projection(token_features).unsqueeze(-2)
    elif module.method == "cross_attention":
        split = token_features.unflatten(-1, (module.num_splits, -1))
        slot_valid = _expand_slot_valid(features, lead)
        mask = slot_valid[..., None].expand(*lead, slot_valid.shape[-2], slot_valid.shape[-1], module.num_splits)
        gflat = _flatten_leading(dense_grouped, lead)
        sflat = _flatten_leading(split, lead)
        mflat = mask.reshape(-1, mask.shape[-3], mask.shape[-2], mask.shape[-1])
        dense_update = _gated_cross_attention(module.cross_attention, gflat, sflat, mflat)
        dense_grouped = dense_grouped + dense_update.reshape(dense_grouped.shape)
    else:
        raise ValueError(f"Unsupported upcast method: {module.method!r}")
    return _ungroup_atoms(dense_grouped, features)


def _derive_topology_nested(features: dict[str, Any], b: int, length: int, i: int) -> None:
    r"""Fill token-slot topology on packed batch-first NestedTensor fields."""
    atom_to_token = features["atom_to_token"].long()
    atom_mask = features["atom_valid"].bool()
    token_mask = features["token_valid"].bool()
    device = atom_to_token.device
    if features.get("representative_atom") is None:
        atom_values = atom_to_token.values()
        token_values = token_mask.values()
        atom_batch = atom_to_token.packed_batch_indices(device=device)
        atom_offsets = atom_to_token.packed_offsets(device=device, dtype=torch.long)
        token_offsets = token_mask.packed_offsets(device=device, dtype=torch.long)
        atom_local = torch.arange(atom_values.shape[0], device=device) - atom_offsets[atom_batch]
        valid_atom = atom_mask.values().bool()
        total_tokens = int(token_values.shape[0])
        total_atoms = int(atom_values.shape[0])
        sentinel = total_atoms + 1
        token_global = token_offsets[atom_batch] + atom_values
        fallback = torch.full((total_tokens,), sentinel, dtype=torch.long, device=device)
        valid_target_tokens = token_global[valid_atom]
        fallback.scatter_reduce_(
            0,
            valid_target_tokens,
            atom_local[valid_atom],
            reduce="amin",
            include_self=True,
        )
        fallback = torch.where(fallback < sentinel, fallback, torch.zeros_like(fallback))
        flag = features.get("is_alpha_carbon")
        if flag is None:
            flag = features.get("is_central")
        if flag is None:
            rep = fallback
        else:
            flag_values = (flag.values() if isinstance(flag, NestedTensor) else flag.reshape(-1)).bool()
            chosen = torch.full((total_tokens,), sentinel, dtype=torch.long, device=device)
            chosen_atoms = valid_atom & flag_values
            chosen.scatter_reduce_(
                0,
                token_global[chosen_atoms],
                atom_local[chosen_atoms],
                reduce="amin",
                include_self=True,
            )
            rep = torch.where(chosen < sentinel, chosen, fallback)
        atom_lengths = atom_mask.element_sizes()[:, 0].to(device=device, dtype=torch.long).clamp_min(1)
        rep = torch.where(
            token_values.bool(),
            rep.clamp(min=0, max=int(atom_lengths.max().item()) - 1),
            0,
        )
        features["representative_atom"] = token_mask.packed_with_static_tail(rep)
    else:
        rep = features["representative_atom"].long()
        if rep.ndim != 2 or int(rep.shape[0]) != b:
            fail(
                "value_invalid",
                RequestRef("representative_atom", f"shape={tuple(rep.shape)}"),
                expected=(b, i),
            )
        max_atom = max(int(atom_mask.shape[1]) - 1, 0)
        features["representative_atom"] = torch.where(
            token_mask,
            rep.clamp(0, max_atom),
            0,
        )
    if (
        features.get("atom_slots") is None
        or features.get("slot_valid") is None
        or features.get("atom_slot_inverse") is None
    ):
        atom_values = atom_to_token.long().values()
        atom_valid_values = atom_mask.values().bool()
        token_valid_values = token_mask.values().bool()
        atom_offsets = atom_to_token.packed_offsets(device=device, dtype=torch.long)
        token_offsets = token_mask.packed_offsets(device=device, dtype=torch.long)
        atom_batch = atom_to_token.packed_batch_indices(device=device)
        token_batch = token_mask.packed_batch_indices(device=device)
        total_atoms = int(atom_values.shape[0])
        total_tokens = int(token_valid_values.shape[0])
        atom_local = torch.arange(total_atoms, device=device) - atom_offsets[atom_batch]
        token_global = token_offsets[atom_batch] + atom_values
        valid_indices = torch.nonzero(atom_valid_values, as_tuple=False).reshape(-1)
        counts_tok = torch.zeros(total_tokens, dtype=torch.long, device=device)
        if valid_indices.numel():
            counts_tok.index_add_(0, token_global[valid_indices], torch.ones_like(valid_indices, dtype=torch.long))
        order = torch.argsort(token_global[valid_indices], stable=True) if valid_indices.numel() else valid_indices
        sorted_atoms = valid_indices[order]
        sorted_tokens = token_global[sorted_atoms]
        starts = torch.cat((counts_tok.new_zeros(1), counts_tok.cumsum(0)[:-1]))
        slot_rank = (
            torch.arange(sorted_atoms.numel(), device=device, dtype=torch.long) - starts[sorted_tokens]
            if sorted_atoms.numel()
            else torch.zeros(0, dtype=torch.long, device=device)
        )
        batch_max = torch.zeros(b, dtype=torch.long, device=device).scatter_reduce_(
            0, token_batch, counts_tok, reduce="amax", include_self=True
        )
        batch_max = batch_max.clamp_min(1)
        row_lengths = token_mask.element_sizes()[:, 0].to(dtype=torch.long)
        col_lengths = batch_max.to(device="cpu", dtype=torch.long)
        grid_offsets = torch.cat((torch.zeros(1, dtype=torch.long), (row_lengths * col_lengths).cumsum(0)))
        total_grid = int((row_lengths * col_lengths).sum().item())
        slots_values = torch.zeros(total_grid, dtype=torch.long, device=device)
        slot_valid_values = torch.zeros(total_grid, dtype=torch.bool, device=device)
        inverse_values = torch.zeros(total_atoms, dtype=torch.long, device=device)
        if sorted_atoms.numel():
            sorted_batch = atom_batch[sorted_atoms]
            sorted_local_token = sorted_tokens - token_offsets[sorted_batch]
            sorted_A = batch_max[sorted_batch]
            grid_position = grid_offsets.to(device)[sorted_batch] + sorted_local_token * sorted_A + slot_rank
            slots_values[grid_position] = atom_local[sorted_atoms]
            slot_valid_values[grid_position] = True
            inverse_values[sorted_atoms] = sorted_local_token * sorted_A + slot_rank
        features["atom_slots"] = token_mask.packed_with_rectangular_lengths(slots_values, row_lengths, col_lengths)
        features["slot_valid"] = token_mask.packed_with_rectangular_lengths(slot_valid_values, row_lengths, col_lengths)
        features["atom_slot_inverse"] = atom_mask.packed_with_static_tail(inverse_values)
    else:
        slots = features["atom_slots"].long()
        slot_valid = features["slot_valid"].bool()
        inverse = features["atom_slot_inverse"].long()
        if slots.ndim != 3 or slot_valid.ndim != 3:
            fail(
                "value_invalid",
                RequestRef("atom_slots", f"shape={tuple(slots.shape)}"),
                expected=(b, i, "A"),
            )
        if inverse.ndim != 2 or int(inverse.shape[0]) != b:
            fail(
                "value_invalid",
                RequestRef("atom_slot_inverse", f"shape={tuple(inverse.shape)}"),
                expected=(b, "L"),
            )
        slot_valid = slot_valid & token_mask.unsqueeze(-1)
        max_atom = max(int(atom_mask.shape[1]) - 1, 0)
        slots = torch.where(slot_valid, slots.clamp(0, max_atom), 0)
        features["atom_slots"] = slots
        features["slot_valid"] = slot_valid
        max_grid = max(int(token_mask.shape[1]) * max(int(slots.shape[-1]), 1) - 1, 0)
        features["atom_slot_inverse"] = torch.where(atom_mask, inverse.clamp(0, max_grid), 0)


def _derive_topology(features: dict[str, Any], b: int, length: int, i: int) -> None:
    r"""Fill canonical token-slot topology fields when an input omits them."""
    if any(
        isinstance(value, NestedTensor)
        for value in (
            features.get("atom_to_token"),
            features.get("atom_valid"),
            features.get("token_valid"),
        )
    ):
        _derive_topology_nested(features, b, length, i)
        return
    atom_to_token = features["atom_to_token"].long()
    atom_mask = features["atom_valid"]
    token_mask = features["token_valid"]
    if features.get("representative_atom") is None:
        flag = features.get("is_alpha_carbon")
        if flag is None:
            flag = features.get("is_central")
        index = torch.arange(length, device=atom_to_token.device).expand(b, length)
        token_index = atom_to_token.clamp(0, max(i - 1, 0))
        fallback = torch.full((b, i), length, dtype=torch.long, device=atom_to_token.device).scatter_reduce_(
            1, token_index, torch.where(atom_mask, index, length), reduce="amin", include_self=True
        )
        if flag is None:
            rep = fallback
        else:
            chosen = torch.full((b, i), length, dtype=torch.long, device=atom_to_token.device).scatter_reduce_(
                1,
                token_index,
                torch.where(flag.bool() & atom_mask, index, length),
                reduce="amin",
                include_self=True,
            )
            rep = torch.where(chosen < length, chosen, fallback)
        rep = torch.where(token_mask, rep.clamp(0, max(length - 1, 0)), 0)
        features["representative_atom"] = rep
    else:
        rep = features["representative_atom"].long()
        if rep.shape != (b, i):
            fail(
                "value_invalid",
                RequestRef("representative_atom", f"shape={tuple(rep.shape)}"),
                expected=(b, i),
            )
        features["representative_atom"] = torch.where(token_mask, rep.clamp(0, max(length - 1, 0)), 0)
    if (
        features.get("atom_slots") is None
        or features.get("slot_valid") is None
        or features.get("atom_slot_inverse") is None
    ):
        token_ids = features["atom_to_token"].long()
        score = torch.where(
            atom_mask,
            token_ids * max(length, 1) + torch.arange(length, device=atom_to_token.device),
            max(length, 1) * max(i, 1) + length,
        )
        _, order = torch.sort(score, dim=1)
        sorted_tok = token_ids.gather(1, order)
        counts = torch.zeros((b, i), dtype=torch.long, device=atom_to_token.device)
        counts.scatter_add_(1, token_ids.clamp(0, max(i - 1, 0)), atom_mask.long())
        a = max(int(counts.max().item()) if counts.numel() else 1, 1)
        starts = counts.cumsum(-1) - counts
        slots = torch.zeros((b, i, a), dtype=torch.long, device=atom_to_token.device)
        slot_valid = torch.zeros((b, i, a), dtype=torch.bool, device=atom_to_token.device)
        token_axis = torch.arange(i, device=atom_to_token.device)
        for slot in range(a):
            position = (starts + slot).clamp(0, max(length - 1, 0))
            atom_index = order.gather(1, position)
            valid = (slot < counts) & token_mask
            valid = valid & (sorted_tok.gather(1, position) == token_axis[None, :])
            slots[..., slot] = torch.where(valid, atom_index, 0)
            slot_valid[..., slot] = valid
        grid_index = token_axis[None, :, None] * a + torch.arange(a, device=atom_to_token.device)[None, None, :]
        batch_axis = torch.arange(b, device=atom_to_token.device)[:, None, None]
        flat_slots = (batch_axis * length + slots)[slot_valid]
        flat_grid = grid_index.expand(b, i, a)[slot_valid]
        inverse_flat = torch.zeros(b * length, dtype=torch.long, device=atom_to_token.device)
        if flat_slots.numel():
            inverse_flat[flat_slots] = flat_grid
        inverse = inverse_flat.reshape(b, length)
        features["atom_slots"] = slots
        features["slot_valid"] = slot_valid
        features["atom_slot_inverse"] = torch.where(atom_mask, inverse, 0)
    else:
        slots = features["atom_slots"].long()
        slot_valid = features["slot_valid"].bool()
        inverse = features["atom_slot_inverse"].long()
        if slots.ndim != 3 or slot_valid.shape != slots.shape or slots.shape[:2] != (b, i):
            fail(
                "value_invalid",
                RequestRef("atom_slots", f"shape={tuple(slots.shape)}"),
                expected=(b, i, "A"),
            )
        if inverse.shape != (b, length):
            fail(
                "value_invalid",
                RequestRef("atom_slot_inverse", f"shape={tuple(inverse.shape)}"),
                expected=(b, length),
            )
        slot_valid = slot_valid & token_mask[..., None]
        slots = torch.where(slot_valid, slots.clamp(0, max(length - 1, 0)), 0)
        features["atom_slots"] = slots
        features["slot_valid"] = slot_valid
        features["atom_slot_inverse"] = torch.where(
            atom_mask, inverse.clamp(0, max(i * max(slots.shape[-1], 1) - 1, 0)), 0
        )


def _build_sequence_mask(
    features: Mapping[str, Any],
    *,
    level: str,
    neighbors: int,
    keys: int | None = None,
) -> Tensor:
    r"""Build a native ``(B, N, N)`` sequence-neighbor keep-mask."""
    prefix = "atom" if level == "atom" else "token"
    valid = _field(features, f"{prefix}_valid", f"{prefix}_mask")
    if valid is None:
        atom_to_token = _field(features, "atom_to_token", "atom_to_token_map")
        if atom_to_token is None:
            raise ValueError("sequence masks require atom_to_token features")
        if prefix == "atom":
            valid = torch.ones_like(atom_to_token, dtype=torch.bool)
        else:
            chain = _field(features, "chain_index", "asym_id")
            if chain is None:
                chain = atom_to_token
            valid = torch.ones_like(chain, dtype=torch.bool)
    assert valid is not None
    valid = valid.bool()
    if isinstance(valid, NestedTensor):
        return _build_sequence_mask_nested(features, valid, level=level, neighbors=neighbors, keys=keys)
    if valid.ndim == 1:
        valid = valid.unsqueeze(0)
    b, n = int(valid.shape[0]), int(valid.shape[1])
    device = valid.device
    k = n if keys is None else min(int(keys), n)
    tok_all = _field(features, "atom_to_token", "atom_to_token_map")
    if tok_all is None:
        raise ValueError("sequence masks require atom_to_token features")
    if level == "atom":
        if tok_all.ndim == 1:
            tok_all = tok_all.unsqueeze(0)
        tok = tok_all.long()
        if tok.shape[0] == 1 and b != 1:
            tok = tok.expand(b, -1)
        token_valid = _field(features, "token_valid", "token_mask")
        if token_valid is None:
            raise ValueError("atom sequence masks require token validity")
        num_tokens = max(token_valid.shape[-1], 1)
        tok = tok.clamp(min=0, max=num_tokens - 1)
    else:
        tok = torch.arange(n, device=device).unsqueeze(0).expand(b, -1)
        num_tokens = n
    token_index = torch.arange(num_tokens, device=device)
    token_neighbors = (token_index[:, None] - token_index[None, :]).abs() <= int(neighbors)
    node_diff = (torch.arange(n, device=device)[:, None] - torch.arange(n, device=device)[None, :]).abs()
    within_window = node_diff <= (k // 2)
    mask = (
        token_neighbors[tok[:, :, None], tok[:, None, :]] & within_window[None] & valid[:, :, None] & valid[:, None, :]
    )
    atoms_per_token = torch.zeros((b, num_tokens), dtype=torch.long, device=device).scatter_add_(1, tok, valid.long())
    node_tokens = tok[:, None, :].expand(b, n, -1)
    queries_per_token = torch.zeros((b, n, num_tokens), dtype=torch.long, device=device).scatter_add_(
        2, node_tokens, mask.long()
    )
    fully_included = queries_per_token == atoms_per_token[:, None, :]
    atom_fully_included = torch.zeros((b, num_tokens, num_tokens), dtype=torch.long, device=device).scatter_add_(
        1, tok[:, :, None].expand(b, -1, num_tokens), fully_included.long()
    )
    full_token_mask = atom_fully_included == atoms_per_token[:, :, None]
    batch_index = torch.arange(b, device=device)[:, None, None]
    mask = mask & full_token_mask[batch_index, tok[:, :, None], tok[:, None, :]]
    chains_all = _field(features, "chain_index", "asym_id")
    if chains_all is not None:
        if chains_all.ndim == 1:
            chains_all = chains_all.unsqueeze(0)
        if chains_all.shape[0] == 1 and b != 1:
            chains_all = chains_all.expand(b, -1)
        batch2 = torch.arange(b, device=device)[:, None]
        if level == "atom":
            chains = chains_all[batch2, tok.clamp(max=max(chains_all.shape[-1] - 1, 0))]
        else:
            chains = chains_all[..., :n]
        if chains.shape[-1] < n:
            chains = torch.nn.functional.pad(chains, (0, n - chains.shape[-1]))
        mask = mask & (chains[:, :, None] == chains[:, None, :])
    unindexing = _field(features, "unindexing_pair_mask")
    if unindexing is not None:
        if unindexing.ndim == 2:
            unindexing = unindexing.unsqueeze(0)
        if unindexing.shape[0] == 1 and b != 1:
            unindexing = unindexing.expand(b, -1, -1)
        max_token = max(unindexing.shape[-1] - 1, 0)
        base_tokens = tok.clamp(max=max_token)
        mask = mask & ~unindexing[batch_index, base_tokens[:, :, None], base_tokens[:, None, :]]
    return mask


def _build_sequence_mask_nested(
    features: Mapping[str, Any],
    valid: NestedTensor,
    *,
    level: str,
    neighbors: int,
    keys: int | None,
) -> Tensor:
    r"""Build a sequence-neighbor keep-mask on packed NestedTensor pair layouts."""
    device = valid.device
    pair_reference, batch, row, col = _nested_pair_layout(valid)
    node_batch, node_offsets, _local, node_lengths = _nested_node_layout(valid)
    valid_values = valid.values().bool()
    if level == "atom":
        atom_to_token = features["atom_to_token"].long()
        atom_row = node_offsets[batch] + row
        atom_col = node_offsets[batch] + col
        window = node_lengths[batch] if keys is None else node_lengths[batch].clamp(max=int(keys))
        mask = valid_values[atom_row] & valid_values[atom_col] & ((row - col).abs() <= (window // 2))
        token_values = atom_to_token.values().long()
        tok_row = token_values[atom_row]
        tok_col = token_values[atom_col]
        mask = mask & ((tok_row - tok_col).abs() <= int(neighbors))
        token_valid = _field(features, "token_valid", "token_mask")
        if token_valid is not None and isinstance(token_valid, NestedTensor):
            token_valid_nested = cast(NestedTensor, cast(NestedTensor, token_valid).bool())
            token_values_valid = token_valid_nested.values().bool()
            _, token_offsets, _token_local, _token_lengths = _nested_node_layout(token_valid_nested)
            total_tokens_raw = int(token_values_valid.shape[0])
            total_tokens = max(total_tokens_raw, 1)
            atom_batch = cast(NestedTensor, atom_to_token).packed_batch_indices(device=device)
            atom_token_global = token_offsets[atom_batch] + token_values
            token_counts = torch.zeros(total_tokens_raw, dtype=torch.long, device=device).index_add_(
                0,
                atom_token_global[valid_values],
                torch.ones_like(atom_token_global[valid_values], dtype=torch.long),
            )
            query_token = token_offsets[batch] + tok_row
            target_token = token_offsets[batch] + tok_col
            mask = mask & token_values_valid[query_token] & token_values_valid[target_token]
            key = atom_row * total_tokens + target_token
            unique_keys, inverse = torch.unique(key, return_inverse=True)
            counts = torch.zeros(unique_keys.shape[0], dtype=torch.long, device=device).index_add_(
                0, inverse, mask.long()
            )
            fully_included = counts[inverse] == token_counts[target_token]
            token_key = query_token * total_tokens + target_token
            unique_token_keys, inverse_token = torch.unique(token_key, return_inverse=True)
            token_counts_full = torch.zeros(unique_token_keys.shape[0], dtype=torch.long, device=device).index_add_(
                0, inverse_token, fully_included.long()
            )
            mask = mask & (token_counts_full[inverse_token] == token_counts[query_token])
        else:
            query_token = tok_row
            target_token = tok_col
        chains_all = _field(features, "chain_index", "asym_id")
        if chains_all is not None and isinstance(chains_all, NestedTensor):
            chain_values = chains_all.long().values()
            mask = mask & (chain_values[query_token] == chain_values[target_token])
        unindexing = _field(features, "unindexing_pair_mask")
        if unindexing is not None and isinstance(unindexing, NestedTensor):
            token_valid = _field(features, "token_valid", "token_mask")
            if token_valid is None or not isinstance(token_valid, NestedTensor):
                token_valid = valid
            token_valid_nested = cast(NestedTensor, cast(NestedTensor, token_valid).bool())
            token_pair = cast(NestedTensor, pair_mask_from_token_mask(token_valid_nested, backend="auto"))
            token_pair_offsets = token_pair.packed_offsets(device=device, dtype=torch.long)
            token_lengths_example = token_valid_nested.element_sizes()[:, 0].to(device=device, dtype=torch.long)[batch]
            token_pair_index = token_pair_offsets[batch] + tok_row * token_lengths_example + tok_col
            unindexing_values = unindexing.bool().values()
            if unindexing_values.numel():
                mask = mask & ~unindexing_values[token_pair_index.clamp(max=unindexing_values.shape[0] - 1)]
        return pair_reference.packed_with_static_tail(mask)

    token_row = node_offsets[batch] + row
    token_col = node_offsets[batch] + col
    window = node_lengths[batch] if keys is None else node_lengths[batch].clamp(max=int(keys))
    mask = (
        valid_values[token_row]
        & valid_values[token_col]
        & ((row - col).abs() <= (window // 2))
        & ((row - col).abs() <= int(neighbors))
    )
    chains_all = _field(features, "chain_index", "asym_id")
    if chains_all is not None and isinstance(chains_all, NestedTensor):
        chain_values = chains_all.long().values()
        mask = mask & (chain_values[token_row] == chain_values[token_col])
    unindexing = _field(features, "unindexing_pair_mask")
    if unindexing is not None and isinstance(unindexing, NestedTensor):
        pair_offsets = pair_reference.packed_offsets(device=device, dtype=torch.long)
        local = row * node_lengths[batch].clamp_min(1) + col
        unindexing_values = unindexing.bool().values()
        if unindexing_values.numel():
            index = pair_offsets[batch] + local
            mask = mask & ~unindexing_values[index.clamp(max=unindexing_values.shape[0] - 1)]
    return pair_reference.packed_with_static_tail(mask)


def _select_neighbors(
    x: Tensor,
    valid: Tensor,
    sequence_mask: Tensor,
    k_max: int,
    forced_neighbors: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    r"""Select forced sequence neighbors followed by nearest geometric neighbors.

    Args:
        x: Coordinates or other position tensor with shape ``(B, D, N, C)``.
        valid: Node validity with shape ``(B, N)``.
        sequence_mask: Forced topology mask with shape ``(B, N, N)``.
        k_max: Maximum number of selected keys.
        forced_neighbors: Optional precomputed forced neighbor indices with shape
            ``(B, N, K)`` and sentinel ``N``.

    Returns:
        Sorted neighbor indices ``(B, D, N, K)`` and their validity ``(B, D, N, K)``.
    """
    if isinstance(x, NestedTensor) or isinstance(valid, NestedTensor):
        if not isinstance(x, NestedTensor) or not isinstance(valid, NestedTensor):
            raise ValueError("nested neighbor selection requires NestedTensor positions and validity")
        if not isinstance(sequence_mask, NestedTensor):
            raise ValueError("nested neighbor selection requires a NestedTensor sequence mask")
        if x.ndim != 3 or valid.ndim != 2:
            raise ValueError("nested neighbor selection expects (B, L, 3) positions and (B, L) validity")
        device = x.device
        max_length = valid.shape[-1]
        if max_length == 0 or int(k_max) < 1:
            empty = valid.packed_with_static_tail(
                torch.zeros((valid.values().shape[0], max(int(k_max), 0)), dtype=torch.long, device=device)
            )
            empty_valid = valid.packed_with_static_tail(
                torch.zeros((valid.values().shape[0], max(int(k_max), 0)), dtype=torch.bool, device=device)
            )
            return empty, empty_valid
        k = min(int(k_max), max_length)
        valid = valid.bool()
        x_masked = _mask_nodes(x, valid)
        distances = _pairwise_distances(x_masked)
        allowed = _pair_valid(valid)
        forced_mask = sequence_mask.bool() & allowed
        inf = torch.full((), float("inf"), dtype=distances.dtype, device=device)
        masked_distances = distances.masked_fill(forced_mask, inf).masked_fill(~allowed, inf)
        sorted_distance, sorted_index = torch.sort(masked_distances, dim=-1)
        nested_valid = cast(NestedTensor, valid)
        pair_ref, pair_batch, pair_row, pair_col = _nested_pair_layout(nested_valid)
        sentinel = max_length
        col_nested = pair_ref.packed_with_static_tail(pair_col)
        forced_keys = torch.where(forced_mask, col_nested, sentinel)
        forced_sorted, _ = torch.sort(forced_keys, dim=-1)
        node_batch, node_offsets, node_local, node_lengths = _nested_node_layout(nested_valid)
        pair_offsets = pair_ref.packed_offsets(device=device, dtype=torch.long)
        row_start = pair_offsets[node_batch] + node_local * node_lengths
        k_index = torch.arange(k, device=device)
        safe_k = torch.minimum(k_index[None, :], (node_lengths - 1).clamp_min(0)[:, None])
        gather_index = row_start[:, None] + safe_k
        valid_cols = k_index[None, :] < node_lengths[:, None]
        forced_flat = forced_sorted.values().reshape(-1)
        gather_forced = torch.where(
            valid_cols,
            forced_flat[gather_index],
            torch.full_like(forced_flat[gather_index], sentinel),
        )
        forced_selected = torch.where(valid_cols, gather_forced, sentinel)
        sorted_index_flat = sorted_index.values().reshape(-1)
        sorted_distance_flat = sorted_distance.values().reshape(-1)
        nearest_index = sorted_index_flat[gather_index]
        nearest_distance = sorted_distance_flat[gather_index]
        nearest_valid = valid_cols & torch.isfinite(nearest_distance)
        nearest_index = torch.where(nearest_valid, nearest_index, sentinel)
        forced_in_slots = forced_selected < sentinel
        forced_count = forced_in_slots.sum(-1)
        positions = k_index[None, :] - forced_count[:, None]
        safe_positions = positions.clamp(0, k - 1)
        nearest_for_slots = nearest_index.gather(1, safe_positions)
        fill_mask = (~forced_in_slots) & (positions >= 0) & (positions < k)
        selected = torch.where(forced_in_slots, forced_selected, torch.where(fill_mask, nearest_for_slots, sentinel))
        selected, _ = torch.sort(selected, dim=-1)
        row_valid = valid.values().bool()
        neighbor_valid = (selected < node_lengths[:, None]) & row_valid[:, None]
        safe_selected = torch.where(
            neighbor_valid,
            selected,
            (node_lengths - 1).clamp_min(0)[:, None],
        )
        nested_valid = cast(NestedTensor, valid)
        indices = nested_valid.packed_with_static_tail(safe_selected)
        validity = nested_valid.packed_with_static_tail(neighbor_valid)
        return indices, validity
    squeeze_d = x.ndim == 3
    if squeeze_d:
        x = x.unsqueeze(1)
    if valid.ndim == 3 and valid.shape[1] == 1:
        valid = valid[:, 0]
    b, d, n, _ = x.shape
    k = min(int(k_max), n)
    x = _mask_nodes(x, valid)
    distances = _pairwise_distances(x)
    allowed = _pair_valid(valid)[:, None]
    forced = sequence_mask[:, None] & allowed
    distances = distances.masked_fill(forced | ~allowed, float("inf"))
    nearest = distances.topk(k, largest=False, dim=-1).indices
    effective_k = valid.sum(-1).clamp(max=k)
    position = torch.arange(k, device=x.device)
    reverse = (effective_k[:, None] - 1 - position).clamp(min=0)
    nearest = nearest.gather(-1, reverse[:, None, None].expand(b, d, n, k))
    if forced_neighbors is None:
        grid = torch.arange(n, device=x.device)
        selected = _sorted_neighbors(torch.where(forced, grid, n))[..., :k]
    else:
        selected = forced_neighbors[:, None]
    selected = selected.expand(b, d, n, k)
    selected = torch.where(selected == n, nearest, selected)
    slot_valid = valid[:, None, :, None] & (position < effective_k[:, None])[:, None, None]
    selected = torch.where(slot_valid, selected, n)
    selected = _sorted_neighbors(selected)
    neighbor_valid = (selected < n) & valid[:, None, :, None]
    dense_indices = selected.clamp(max=max(n - 1, 0))
    if squeeze_d:
        return dense_indices[:, 0], neighbor_valid[:, 0]
    return dense_indices, neighbor_valid


def _nested_indices_to_pair_mask(
    valid: NestedTensor, indices: NestedTensor, neighbor_valid: NestedTensor
) -> NestedTensor:
    r"""Scatter sparse neighbor validity into a native pair keep-mask."""
    device = valid.device
    pair_ref, _, _, _ = _nested_pair_layout(valid)
    batch = valid.packed_batch_indices(device=device)
    offsets = valid.packed_offsets(device=device, dtype=torch.long)
    total_nodes = int(valid.values().shape[0])
    local = torch.arange(total_nodes, device=device) - offsets[batch]
    lengths = valid.element_sizes()[:, 0].to(device=device, dtype=torch.long)[batch].clamp_min(1)
    pair_offsets = pair_ref.packed_offsets(device=device, dtype=torch.long)
    index_values = indices.values().long()
    allowed = neighbor_valid.values().bool() & (index_values >= 0) & (index_values < lengths[:, None])
    flat = pair_offsets[batch][:, None] + local[:, None] * lengths[:, None] + index_values
    pair_values = torch.zeros(pair_ref.values().shape[0], dtype=torch.bool, device=device)
    pair_values.index_put_((flat[allowed],), torch.ones(flat[allowed].shape, dtype=torch.bool, device=device))
    return pair_ref.packed_with_static_tail(pair_values)


def _local_attention_nested(
    module: Any,
    q: Tensor,
    s: Tensor | None,
    pairs: Tensor | None,
    indices: Tensor,
    neighbor_valid: Tensor,
    valid: Tensor,
    *,
    full: bool = False,
    gathered: bool = False,
    sdpa: bool = False,
) -> Tensor:
    r"""Apply sparse, gathered, or dense pair-biased attention on NestedTensor rows."""
    if pairs is None:
        raise ValueError("Pair representation is required for local attention")
    if not (
        isinstance(q, NestedTensor)
        and isinstance(pairs, NestedTensor)
        and isinstance(indices, NestedTensor)
        and isinstance(neighbor_valid, NestedTensor)
        and isinstance(valid, NestedTensor)
    ):
        raise ValueError("nested local attention requires NestedTensor activations and indices")
    if s is not None and not isinstance(s, NestedTensor):
        raise ValueError("nested local attention requires NestedTensor conditioning")
    if q.dim() != 3:
        raise ValueError("nested local attention expects token-axis NestedTensor activations")
    q = _mask_nodes(q, valid)
    normalized = module.adaptive_norm(q, s) if s is not None else module.input_norm(q)
    query = module.query_projection(normalized)
    key = module.key_projection(normalized)
    value = module.value_projection(normalized)
    gate = torch.sigmoid(module.gate_projection(normalized))
    if module.query_key_norm:
        query, key = module.query_norm(query), module.key_norm(key)
    bias_nested = module.pair_bias_projection(pairs)
    heads = module.num_attention_heads
    channels = query.values().shape[-1]
    head_size = channels // heads
    if full or sdpa:
        allowed_mask = _nested_indices_to_pair_mask(valid, indices, neighbor_valid)
        query_heads = query.unflatten(-1, (heads, head_size)).transpose(-3, -2)
        key_heads = key.unflatten(-1, (heads, head_size)).transpose(-3, -2)
        value_heads = value.unflatten(-1, (heads, head_size)).transpose(-3, -2)
        bias_heads = bias_nested.movedim(-1, -3)
        attended = _dense_pair_attention(
            query_heads,
            key_heads,
            value_heads,
            bias_heads,
            scale=head_size**-0.5,
            allowed=allowed_mask,
            backend=_attention_dispatch_backend(module),
        )
        attended = attended.transpose(-3, -2).flatten(-2) * gate
    else:
        device = valid.device
        offsets = valid.packed_offsets(device=device, dtype=torch.long)
        batch = valid.packed_batch_indices(device=device)
        total_nodes = int(valid.values().shape[0])
        local = torch.arange(total_nodes, device=device) - offsets[batch]
        lengths = valid.element_sizes()[:, 0].to(device=device, dtype=torch.long)[batch].clamp_min(1)
        index_values = indices.values().long()
        key_index = offsets[batch][:, None] + index_values
        query_values = query.values()
        key_values = key.values()
        value_values = value.values()
        gate_values = gate.values()
        num_keys = index_values.shape[1]
        k_heads = key_values.index_select(0, key_index.reshape(-1)).reshape(total_nodes, num_keys, heads, head_size)
        v_heads = value_values.index_select(0, key_index.reshape(-1)).reshape(total_nodes, num_keys, heads, head_size)
        q_heads = query_values.reshape(total_nodes, heads, head_size)
        gate_heads = gate_values.reshape(total_nodes, heads, head_size)
        if gathered and bias_nested.shape[-2] == num_keys:
            bias_values = bias_nested.values().reshape(total_nodes, num_keys, heads)
        else:
            pair_ref, _pair_batch, _pair_row, _pair_col = _nested_pair_layout(valid)
            pair_offsets = pair_ref.packed_offsets(device=device, dtype=torch.long)
            bias_index = pair_offsets[batch][:, None] + local[:, None] * lengths[:, None] + index_values
            bias_values = (
                bias_nested.values().index_select(0, bias_index.reshape(-1)).reshape(total_nodes, num_keys, heads)
            )
        logits = torch.einsum("nhd,nkhd->nhk", q_heads, k_heads) * (head_size**-0.5)
        logits = logits + bias_values.permute(0, 2, 1)
        neighbor = neighbor_valid.values().bool()
        probabilities = _masked_softmax(logits, neighbor[:, None, :])
        attended_heads = torch.einsum("nhk,nkhd->nhd", probabilities, v_heads) * gate_heads
        attended = query.packed_with_static_tail(attended_heads.reshape(total_nodes, channels))
    result = module.output_projection(attended)
    if s is not None:
        result = torch.sigmoid(module.conditioning_gate_projection(s)) * result
    return _mask_nodes(result, valid)


def _local_attention_flat(
    module: Any,
    q: Tensor,
    s: Tensor | None,
    pairs: Tensor | None,
    indices: Tensor,
    neighbor_valid: Tensor,
    valid: Tensor,
    *,
    full: bool = False,
    gathered: bool = False,
    sdpa: bool = False,
) -> Tensor:
    r"""Apply padding-safe pair-biased attention using module-owned projections."""
    if isinstance(q, NestedTensor) or isinstance(valid, NestedTensor):
        return _local_attention_nested(
            module,
            q,
            s,
            pairs,
            indices,
            neighbor_valid,
            valid,
            full=full,
            gathered=gathered,
            sdpa=sdpa,
        )
    if pairs is None:
        raise ValueError("Pair representation is required for local attention")
    q = _mask_nodes(q, valid)
    normalized = module.adaptive_norm(q, s) if s is not None else module.input_norm(q)
    query = module.query_projection(normalized)
    key = module.key_projection(normalized)
    value = module.value_projection(normalized)
    gate = torch.sigmoid(module.gate_projection(normalized))
    if module.query_key_norm:
        query, key = module.query_norm(query), module.key_norm(key)
    # Pair-bias projection may be pre-gathered on the key axis for sparse calls.
    if gathered and pairs.shape[-2] == indices.shape[-1]:
        bias = module.pair_bias_projection(pairs)
    else:
        bias = module.pair_bias_projection(pairs)
    b, n, c = query.shape
    h = module.num_attention_heads
    ds = c // h
    qh = query.reshape(b, n, h, ds).transpose(1, 2)
    kh = key.reshape(b, n, h, ds).transpose(1, 2)
    vh = value.reshape(b, n, h, ds).transpose(1, 2)
    gh = gate.reshape(b, n, h, ds).transpose(1, 2)
    if full or sdpa:
        counts = torch.zeros((b, n, n), dtype=torch.int32, device=q.device)
        counts = counts.scatter_add(-1, indices.long().clamp(0, max(n - 1, 0)), neighbor_valid.to(torch.int32))
        allowed = counts > 0
        if bias.ndim == 4 and bias.shape[1] == n and bias.shape[2] == n:
            bh = bias.permute(0, 3, 1, 2)
        else:
            bh = bias.reshape(b, n, n, h).permute(0, 3, 1, 2)
        attended = _dense_pair_attention(
            qh,
            kh,
            vh,
            bh,
            scale=ds**-0.5,
            allowed=allowed.unsqueeze(1),
            backend=_attention_dispatch_backend(module),
        )
        result = (attended * gh).transpose(1, 2).reshape(b, n, c)
    else:
        k_index = indices.long().clamp(0, max(n - 1, 0))
        # Gather keys/values per query without crossing examples.
        keys = key[torch.arange(b, device=q.device)[:, None, None], k_index]
        values = value[torch.arange(b, device=q.device)[:, None, None], k_index]
        k_heads = keys.reshape(b, n, k_index.shape[-1], h, ds).permute(0, 3, 1, 2, 4)
        v_heads = values.reshape(b, n, k_index.shape[-1], h, ds).permute(0, 3, 1, 2, 4)
        if gathered and bias.shape[-2] == indices.shape[-1]:
            gathered_bias = bias.reshape(b, n, k_index.shape[-1], h)
        else:
            q_index = torch.arange(n, device=q.device)[None, :, None].expand(b, n, k_index.shape[-1])
            gathered_bias = bias[torch.arange(b, device=q.device)[:, None, None], q_index, k_index]
        logits = torch.einsum("bhqd,bhqkd->bhqk", qh, k_heads) * (ds**-0.5)
        logits = logits + gathered_bias.permute(0, 3, 1, 2)
        probs = _masked_softmax(logits, neighbor_valid[:, None])
        attended = torch.einsum("bhqk,bhqkd->bhqd", probs, v_heads) * gh
        result = attended.transpose(1, 2).reshape(b, n, c)
    result = module.output_projection(result)
    if s is not None:
        result = torch.sigmoid(module.conditioning_gate_projection(s)) * result
    return _mask_nodes(result, valid)


def _prepare_attention_axes(
    q: Tensor,
    s: Tensor | None,
    pairs: Tensor | None,
    indices: Tensor,
    neighbor_valid: Tensor,
    valid: Tensor,
):
    b, d, n, _ = q.shape
    lead = (b, d)

    def expand_leading(tensor: Tensor, *, diff_axis: bool = True) -> Tensor:
        if tensor.ndim == 5 and tensor.shape[0] == b:
            if tensor.shape[1] == 1 and d != 1:
                tensor = tensor.expand(b, d, *tensor.shape[2:])
            elif tensor.shape[1] != d:
                raise ValueError("Diffusion-axis sizes disagree in batched attention")
            return tensor
        if tensor.ndim == 4 and tensor.shape[0] == b:
            return tensor.unsqueeze(1).expand(b, d, *tensor.shape[1:]) if d != 1 else tensor.unsqueeze(1)
        return tensor

    def flatten_index(tensor: Tensor) -> Tensor:
        if tensor.ndim == 4:
            if tensor.shape[1] == 1 and d != 1:
                tensor = tensor.expand(b, d, *tensor.shape[2:])
        elif tensor.ndim == 3 and tensor.shape[0] == b:
            tensor = tensor.unsqueeze(1).expand(b, d, *tensor.shape[1:])
        return tensor.reshape(b * d, *tensor.shape[2:])

    if s is not None and s.ndim == 4:
        if s.shape[1] == 1 and d != 1:
            s = s.expand(b, d, *s.shape[2:])
        s = s.reshape(b * d, *s.shape[2:])
    elif s is not None and s.ndim == 3 and s.shape[0] == b:
        s = s.unsqueeze(1).expand(b, d, *s.shape[1:]).reshape(b * d, *s.shape[1:])
    if pairs is not None:
        if pairs.ndim == 5:
            if pairs.shape[0] != b:
                raise ValueError("Pair batch size disagrees with queries")
            if pairs.shape[1] == 1 and d != 1:
                pairs = pairs.expand(b, d, *pairs.shape[2:])
            elif pairs.shape[1] != d:
                raise ValueError("Pair diffusion axis disagrees with queries")
            pairs = pairs.reshape(b * d, *pairs.shape[2:])
        elif pairs.ndim == 4 and pairs.shape[0] == b:
            pairs = pairs.unsqueeze(1).expand(b, d, *pairs.shape[1:]).reshape(b * d, *pairs.shape[1:])
    indices = flatten_index(indices)
    neighbor_valid = flatten_index(neighbor_valid)
    if valid.ndim == 2 and valid.shape[0] == b:
        valid = valid.unsqueeze(1).expand(b, d, *valid.shape[1:])
    valid = valid.reshape(b * d, valid.shape[-1])
    return q.reshape(b * d, n, q.shape[-1]), s, pairs, indices, neighbor_valid, valid, lead


def _local_attention(
    module: Any,
    q: Tensor,
    s: Tensor | None,
    pairs: Tensor | None,
    indices: Tensor,
    neighbor_valid: Tensor,
    valid: Tensor,
    *,
    full: bool = False,
    gathered: bool = False,
    sdpa: bool = False,
) -> Tensor:
    r"""Apply padding-safe pair-biased attention using module-owned projections."""
    if isinstance(q, NestedTensor) or isinstance(valid, NestedTensor):
        return _local_attention_flat(
            module,
            q,
            s,
            pairs,
            indices,
            neighbor_valid,
            valid,
            full=full,
            gathered=gathered,
            sdpa=sdpa,
        )
    if q.ndim == 4:
        qf, sf, pf, indf, nvf, vf, lead = _prepare_attention_axes(q, s, pairs, indices, neighbor_valid, valid)
        out = _local_attention_flat(
            module,
            qf,
            sf,
            pf,
            indf,
            nvf,
            vf,
            full=full,
            gathered=gathered,
            sdpa=sdpa,
        )
        return out.reshape(*lead, out.shape[-2], out.shape[-1])
    return _local_attention_flat(
        module,
        q,
        s,
        pairs,
        indices,
        neighbor_valid,
        valid,
        full=full,
        gathered=gathered,
        sdpa=sdpa,
    )


def _run_transition(owner: Any, transition: Any, x: Tensor) -> Tensor:
    if _checkpoint_enabled(owner):
        return owner._gradient_checkpointing_func(transition.__call__, x)
    return transition(x)


def _run_pairformer(
    owner: Any, block: Any, single: Tensor | None, pair: Tensor, valid: Tensor
) -> tuple[Tensor | None, Tensor]:
    if _checkpoint_enabled(owner):
        return owner._gradient_checkpointing_func(_pairformer, block, single, pair, valid)
    return _pairformer(block, single, pair, valid)


def _transformer_block_impl(
    block: Any,
    q: Tensor,
    s: Tensor | None,
    pairs: Tensor | None,
    indices: Tensor,
    neighbor_valid: Tensor,
    valid: Tensor,
    full: bool,
    sdpa: bool,
    gathered: bool,
) -> Tensor:
    return _transformer_block(
        block,
        q,
        s,
        pairs,
        indices,
        neighbor_valid,
        valid,
        full=full,
        sdpa=sdpa,
        gathered=gathered,
    )


def _run_block(
    owner: Any,
    block: Any,
    q: Tensor,
    s: Tensor | None,
    pairs: Tensor | None,
    indices: Tensor,
    neighbor_valid: Tensor,
    valid: Tensor,
    *,
    full: bool = False,
    sdpa: bool = False,
    gathered: bool = False,
) -> Tensor:
    if _checkpoint_enabled(owner):
        return owner._gradient_checkpointing_func(
            _transformer_block_impl,
            block,
            q,
            s,
            pairs,
            indices,
            neighbor_valid,
            valid,
            full,
            sdpa,
            gathered,
        )
    return _transformer_block(
        block,
        q,
        s,
        pairs,
        indices,
        neighbor_valid,
        valid,
        full=full,
        sdpa=sdpa,
        gathered=gathered,
    )


def _transformer_block(
    module: Any,
    q: Tensor,
    s: Tensor | None,
    pairs: Tensor | None,
    indices: Tensor,
    neighbor_valid: Tensor,
    valid: Tensor,
    full: bool = False,
    gathered: bool = False,
    sdpa: bool = False,
) -> Tensor:
    r"""Apply one attention-plus-transition transformer block with masks."""
    q = _mask_nodes(q, valid)
    attention_output = _local_attention(
        module.attention,
        q,
        s,
        pairs,
        indices,
        neighbor_valid,
        valid,
        full=full,
        gathered=gathered,
        sdpa=sdpa,
    )
    q = _mask_nodes(q + module.attention_dropout(attention_output), valid)
    if s is not None:
        update = module.transition(q, s)
    else:
        update = module.transition(q)
    return _mask_nodes(q + update, valid)


def _pairformer_attention(module: Any, hidden: Tensor, pair: Tensor, valid: Tensor) -> Tensor:
    normalized = module.single_norm(hidden)
    query = module.query_projection(normalized)
    key = module.key_projection(normalized)
    value = module.value_projection(normalized)
    bias = module.pair_bias_projection(module.pair_norm(pair))
    gate = torch.sigmoid(module.gate_projection(normalized))
    query = query / math.sqrt(module.head_size)
    mask = _pair_valid(valid)
    updated = _dense_pair_attention(
        query.transpose(-3, -2),
        key.transpose(-3, -2),
        value.transpose(-3, -2),
        bias.movedim(-1, -3),
        scale=1.0,
        allowed=mask.unsqueeze(1),
        backend=_attention_dispatch_backend(module),
    ).transpose(-3, -2)
    updated = (gate * updated).flatten(start_dim=-2)
    return _mask_nodes(module.output_projection(updated), valid)


def _pairformer(module: Any, single: Tensor | None, pair: Tensor, valid: Tensor) -> tuple[Tensor | None, Tensor]:
    r"""Run one pairformer block in the active model precision."""
    pair = _mask_pairs(pair + module.pair_transition(pair), valid)
    if single is not None:
        single = _mask_nodes(
            single + _pairformer_attention(module.pair_attention, single, pair, valid),
            valid,
        )
        single = _mask_nodes(single + module.single_transition(single), valid)
    return single, pair


def _embed_features(module: RfDiffusion3FeatureEmbedder, features: dict[str, Any], valid: Tensor) -> Tensor:
    r"""Project the valid positions and restore the leading axes before masking."""
    if isinstance(valid, NestedTensor):
        projected = module(features, valid.values().shape[0])
    else:
        projected = module(features, valid.numel()).unflatten(0, valid.shape)
    return _mask_nodes(projected, valid)


def _token_pairs_to_atoms(z: Tensor, features: dict[str, Any]) -> Tensor:
    r"""Gather token-pair features ``(B, I, I, C)`` at every atom pair."""
    if isinstance(z, NestedTensor) or isinstance(features["atom_valid"], NestedTensor):
        if not isinstance(z, NestedTensor) or not isinstance(features["token_valid"], NestedTensor):
            raise ValueError("nested token-pair gather requires NestedTensor pair features and tokens")
        atom_pair, token_pair, _atom_row, _atom_col, tok_row, target = _nested_atom_token_pair_indices(features)
        device = z.device
        token_offsets = token_pair.packed_offsets(device=device, dtype=torch.long)
        z_offsets = z.packed_offsets(device=device, dtype=torch.long)
        batch = atom_pair.packed_batch_indices(device=device)
        pair_index = z_offsets[batch] + target - token_offsets[batch]
        gathered = z.values().index_select(0, pair_index)
        result = atom_pair.packed_with_static_tail(gathered)
        return _mask_pairs(result, features["atom_valid"])
    tok = features["atom_to_token"].long()
    b, _, _, c = z.shape
    length = tok.shape[-1]
    rows = torch.gather(
        z,
        1,
        tok[:, :, None, None].expand(b, length, z.shape[2], c),
    )
    index = tok[:, None, :, None].expand(b, length, length, c)
    return _mask_pairs(torch.gather(rows, 2, index), features["atom_valid"])


def _normalize_representative_indices(features: dict[str, Any]) -> Tensor:
    rep = features.get("representative_atom")
    if rep is not None:
        return rep.long()
    is_ca = features.get("is_alpha_carbon")
    if is_ca is None:
        is_ca = features.get("is_central")
    if is_ca is None:
        raise ValueError("Prepared features require representative_atom")
    return is_ca.long()


def _initialize_tokens(module: Any, features: dict[str, Any]) -> dict[str, Tensor]:
    r"""Run the token initializer over batched prepared features."""
    av, tv = features["atom_valid"], features["token_valid"]
    single = _embed_features(module.token_feature_embedder, features, tv)
    single = _mask_nodes(single + _run_transition(module, module.token_transition, single), tv)
    single = _downcast(
        module.atom_to_token,
        _embed_features(module.atom_feature_embedder, features, av),
        single,
        None,
        features,
    )
    single = _mask_nodes(single + _run_transition(module, module.atom_transition, single), tv)
    single = _mask_nodes(module.single_projection(single), tv)
    pair = module.pair_left_projection(single).unsqueeze(-3) + module.pair_right_projection(single).unsqueeze(-2)
    buckets = module._relative_position_buckets(features)
    pair = pair + module.relative_position_embedding(buckets)
    pair = pair + module.token_bond_projection(features["token_bonds"].unsqueeze(-1).to(dtype=pair.dtype))
    reps = _normalize_representative_indices(features)
    reference_position = _gather_nodes(features["reference_positions"], reps)
    uid = _gather_nodes(features["reference_space_id"].unsqueeze(-1), reps).squeeze(-1)
    allowed = (uid.unsqueeze(-1) == uid.unsqueeze(-2)) & _pair_valid(tv)
    pair = _mask_pairs(
        pair + module.reference_frame_pair_embedder(reference_position, allowed.unsqueeze(-1)),
        tv,
    )
    for block in module.pairformer_blocks:
        next_single, pair = _run_pairformer(module, block, single, pair, tv)
        single = next_single if next_single is not None else single
    pair = module.pair_merge_projection(torch.cat([pair, module.relative_position_embedding_refine(buckets)], dim=-1))
    pair = _mask_pairs(pair, tv)
    for transition in module.pair_transitions:
        pair = _mask_pairs(pair + _run_transition(module, transition, pair), tv)
    atom_initial = _embed_features(module.atom_state_embedder, features, av)
    single_to_atom = _gather_nodes(module.single_to_atom_projection(single), features["atom_to_token"].long())
    atom_conditioning = _mask_nodes(atom_initial + single_to_atom, av)
    fixed = features["is_motif_atom_with_fixed_coord"].bool() & av
    atom_pair = module.motif_distance_embedder(features["motif_positions"], _pair_valid(fixed).unsqueeze(-1))
    uid_atom = features["reference_space_id"]
    same_token = uid_atom.unsqueeze(-1) == uid_atom.unsqueeze(-2)
    has_sequence = features["is_motif_atom_with_fixed_seq"].bool() & av
    atom_pair = atom_pair + module.reference_distance_embedder(
        features["reference_positions"],
        (same_token & _pair_valid(has_sequence)).unsqueeze(-1),
    )
    atom_pair = atom_pair + (
        module.atom_pair_left_projection(atom_conditioning).unsqueeze(-2)
        + module.atom_pair_right_projection(atom_conditioning).unsqueeze(-3)
    )
    atom_pair = atom_pair + _token_pairs_to_atoms(module.pair_to_atom_pair_projection(pair), features)
    atom_pair = _mask_pairs(atom_pair + module.atom_pair_feed_forward(atom_pair), av)
    projected = module.atom_pair_projection(atom_pair)
    pooled = _pool_pairs(projected, features)
    pair = _mask_pairs(pair + module.atom_pair_to_pair_projection(pooled), tv)
    if module.atom_transformer is not None:
        # The atom transformer uses zero coordinates and its own topology policy.
        first_block = module.atom_transformer.blocks[0]
        keys = int(getattr(first_block.attention, "num_attention_keys", 128))
        neighbors = int(getattr(first_block.attention, "num_attention_neighbours", 4))
        sequence_mask = _build_sequence_mask_from_features(features, "atom", neighbors, keys=keys)
        coordinates = torch.zeros_like(features["reference_positions"], dtype=atom_conditioning.dtype)
        indices, neighbor_valid = _select_neighbors(coordinates, av, sequence_mask, keys)
        for block in module.atom_transformer.blocks:
            atom_conditioning = _run_block(
                module.atom_transformer,
                block,
                atom_conditioning,
                None,
                atom_pair,
                indices,
                neighbor_valid,
                av,
            )
    atom_initial = atom_initial.unsqueeze(1)
    atom_conditioning = atom_conditioning.unsqueeze(1)
    atom_pair = atom_pair.unsqueeze(1)
    single = single.unsqueeze(1)
    pair = pair.unsqueeze(1)
    return {
        "atom_initial": atom_initial,
        "atom_conditioning": atom_conditioning,
        "atom_pair": atom_pair,
        "single": single,
        "pair": pair,
    }


def _build_sequence_mask_from_features(
    features: dict[str, Any], level: str, neighbors: int, *, keys: int | None = None
) -> Tensor:

    return _build_sequence_mask(features, level=level, neighbors=neighbors, keys=keys)


def _prepare_feature_mapping(
    features: Mapping[str, Any],
    *,
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    r"""Validate and normalize a prepared B-leading feature mapping for module entry."""
    out = dict(features)
    if dtype is not None:
        for key, value in list(out.items()):
            if isinstance(value, Tensor) and value.is_floating_point():
                out[key] = value.to(dtype=dtype)
    atom = out.get("atom_to_token")
    if not isinstance(atom, Tensor):
        fail("value_invalid", RequestRef("atom_to_token", "missing"))
    if atom.ndim != 2:
        fail(
            "value_invalid",
            RequestRef("atom_to_token", f"shape={tuple(atom.shape)}"),
            expected="(B, L)",
        )
    batch_size, num_atoms = int(atom.shape[0]), int(atom.shape[1])
    residue_type_features = out.get("residue_type_features")
    if (
        not isinstance(residue_type_features, Tensor)
        or residue_type_features.ndim != 3
        or int(residue_type_features.shape[0]) != batch_size
    ):
        fail(
            "value_invalid",
            RequestRef(
                "residue_type_features",
                (
                    f"shape={tuple(residue_type_features.shape)}"
                    if isinstance(residue_type_features, Tensor)
                    else "missing"
                ),
            ),
            expected=f"({batch_size}, I, C)",
        )
    num_tokens = int(residue_type_features.shape[1])
    if out.get("atom_mask") is None:
        out["atom_mask"] = torch.ones_like(atom, dtype=torch.bool)
    if out.get("token_mask") is None:
        token_reference = out.get("chain_index")
        if token_reference is None:
            token_reference = residue_type_features.argmax(-1)
        out["token_mask"] = torch.ones_like(token_reference, dtype=torch.bool)
    out["atom_mask"] = out["atom_mask"].bool()
    out["token_mask"] = out["token_mask"].bool()
    if out["atom_mask"].shape != atom.shape:
        fail(
            "value_invalid",
            RequestRef("atom_mask", f"shape={tuple(out['atom_mask'].shape)}"),
            expected=(batch_size, num_atoms),
        )
    if out["token_mask"].shape != (batch_size, num_tokens):
        fail(
            "value_invalid",
            RequestRef("token_mask", f"shape={tuple(out['token_mask'].shape)}"),
            expected=(batch_size, num_tokens),
        )
    out = _ensure_validity(out)
    _derive_topology(out, batch_size, num_atoms, num_tokens)
    return out


def _ensure_sequence_masks(features: Mapping[str, Any], model: RfDiffusion3Model) -> dict[str, Any]:
    r"""Build model-owned sequence-local masks when absent from prepared features."""
    return _ensure_prepared(features, model.diffusion_module)


def _ensure_validity(features: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(features)
    if "atom_valid" not in out or out["atom_valid"] is None:
        out["atom_valid"] = (
            out["atom_mask"].bool()
            if out.get("atom_mask") is not None
            else torch.ones_like(out["atom_to_token"], dtype=torch.bool)
        )
    if "token_valid" not in out or out["token_valid"] is None:
        if out.get("token_mask") is not None:
            out["token_valid"] = out["token_mask"].bool()
        else:
            reference = out.get("chain_index")
            if reference is None:
                reference = out["residue_type_features"].argmax(-1)
            out["token_valid"] = torch.ones_like(reference, dtype=torch.bool)
    out["atom_valid"] = out["atom_valid"].bool()
    out["token_valid"] = out["token_valid"].bool()
    out["atom_mask"] = out["atom_valid"]
    out["token_mask"] = out["token_valid"]
    return out


def _sample_coordinates(reference_coordinates: Tensor, num_samples: int, batch_size: int = 1) -> Tensor:
    r"""Validate and expand reference coordinates to ``(B, D, L, 3)``."""
    if reference_coordinates.ndim == 2:
        reference_coordinates = reference_coordinates.unsqueeze(0).unsqueeze(0)
        reference_coordinates = reference_coordinates.expand(batch_size, 1, -1, -1)
    if reference_coordinates.ndim == 3:
        if batch_size != 1:
            fail(
                "value_invalid",
                RequestRef("noisy_coordinates", f"shape={tuple(reference_coordinates.shape)}"),
                expected="(B, D, L, 3)",
            )
        reference_coordinates = reference_coordinates.unsqueeze(0)
    if reference_coordinates.ndim != 4 or reference_coordinates.shape[-1] != 3:
        fail(
            "value_invalid",
            RequestRef("noisy_coordinates", f"shape={tuple(reference_coordinates.shape)}"),
            expected="(B, D, L, 3)",
        )
    if reference_coordinates.shape[0] != batch_size:
        fail(
            "value_invalid",
            RequestRef("noisy_coordinates", f"shape={tuple(reference_coordinates.shape)}"),
            batch_size=batch_size,
        )
    if reference_coordinates.shape[1] not in (1, num_samples):
        fail(
            "value_invalid",
            RequestRef("noisy_coordinates", f"shape={tuple(reference_coordinates.shape)}"),
            batch_size=num_samples,
            expected="first diffusion dimension 1 or num_samples",
        )
    if reference_coordinates.shape[1] == 1 and num_samples > 1:
        sizes = list(reference_coordinates.shape)
        sizes[0] = batch_size
        sizes[1] = num_samples
        return reference_coordinates.expand(*sizes)
    return reference_coordinates


def _normalize_forward_coordinates(
    coordinates: Tensor,
    b: int,
    l: int,
    *,
    dtype: torch.dtype,
    atom_mask: Tensor,
) -> Tensor:
    r"""Normalize an optional forward coordinate override to ``(B,D,L,3)``."""
    if not isinstance(coordinates, NestedTensor):
        if coordinates.ndim == 2:
            coordinates = coordinates.unsqueeze(0).unsqueeze(0)
        elif coordinates.ndim == 3:
            coordinates = coordinates.unsqueeze(0)
    if coordinates.ndim != 4 or coordinates.shape[0] != b or coordinates.shape[2] != l or coordinates.shape[-1] != 3:
        fail(
            "value_invalid",
            RequestRef("noisy_coordinates", f"shape={tuple(coordinates.shape)}"),
            expected=(b, "D", l, 3),
        )
    if isinstance(coordinates, NestedTensor):
        observed = torch.isfinite(coordinates).all(dim=-1) & atom_mask.unsqueeze(1)
    else:
        observed = torch.isfinite(coordinates).all(dim=-1) & atom_mask[:, None, :]
    return project_model_coordinates(
        coordinates,
        observed,
        dtype=dtype,
        feature="RFdiffusion3 noisy coordinates",
    )


def _normalize_forward_timestep(timestep: Tensor, b: int, d: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    r"""Broadcast a valid scalar, per-example or per-diffusion timestep to ``(B,D)``."""
    timestep = timestep.to(device=device, dtype=dtype)
    if timestep.ndim == 0:
        return timestep.reshape(1, 1).expand(b, d)
    if timestep.ndim == 1:
        if timestep.numel() == 1:
            return timestep.reshape(1, 1).expand(b, d)
        if b == 1 and timestep.shape[0] == d:
            return timestep.unsqueeze(0)
        if d == 1 and timestep.shape[0] == b:
            return timestep.unsqueeze(1)
        if timestep.shape[0] == d:
            return timestep.unsqueeze(0).expand(b, d)
        if timestep.shape[0] == b:
            return timestep.unsqueeze(1).expand(b, d)
        fail(
            "value_invalid",
            RequestRef("timestep", f"shape={tuple(timestep.shape)}"),
            expected=(b, d),
        )
    if timestep.ndim == 2:
        if tuple(timestep.shape) == (b, d):
            return timestep
        if timestep.shape == (1, d):
            return timestep.expand(b, d)
        if timestep.shape == (b, 1):
            return timestep.expand(b, d)
        if timestep.shape == (1, 1):
            return timestep.expand(b, d)
    fail(
        "value_invalid",
        RequestRef("timestep", f"shape={tuple(timestep.shape)}"),
        expected=(b, d),
    )


def _cfg_reference(features: Mapping[str, Any], guidance_features: Sequence[str]) -> dict[str, Any]:
    r"""Create native CFG reference features with unindexed suffix tails invalidated."""
    out = dict(features)
    atom_valid = out.get("atom_valid", out.get("atom_mask"))
    token_valid = out.get("token_valid", out.get("token_mask"))
    if atom_valid is None or token_valid is None:
        raise ValueError("CFG requires atom and token validity masks")
    atom_valid = atom_valid.bool()
    token_valid = token_valid.bool()
    atom_unindexed = out.get("is_motif_atom_unindexed")
    token_unindexed = out.get("is_motif_token_unindexed")
    if atom_unindexed is None:
        atom_unindexed = torch.zeros_like(atom_valid, dtype=torch.bool)
    if token_unindexed is None:
        token_unindexed = torch.zeros_like(token_valid, dtype=torch.bool)
    atom_unindexed = atom_unindexed.bool() & atom_valid
    token_unindexed = token_unindexed.bool() & token_valid

    def prefix_mask(unindexed: Tensor, valid: Tensor) -> Tensor:
        if isinstance(valid, NestedTensor):
            if not isinstance(unindexed, NestedTensor):
                unindexed = valid.packed_with_static_tail(unindexed.values())
            device = valid.device
            valid_values = valid.values().bool()
            unindexed_values = unindexed.values().bool() & valid_values
            lengths = valid.element_sizes()[:, 0].to(device=device, dtype=torch.long)
            batch_count = int(lengths.shape[0])
            batch = valid.packed_batch_indices(device=device)
            offsets = valid.packed_offsets(device=device, dtype=torch.long)
            local = torch.arange(valid_values.numel(), device=device) - offsets[batch]
            any_unindexed = (
                torch.zeros(batch_count, dtype=torch.long, device=device)
                .scatter_reduce_(0, batch, unindexed_values.long(), reduce="amax", include_self=True)
                .bool()
            )
            sentinel = int(lengths.max().item()) + 1 if batch_count else 1
            first = torch.full((batch_count,), sentinel, dtype=torch.long, device=device).scatter_reduce_(
                0, batch[unindexed_values], local[unindexed_values], reduce="amin", include_self=True
            )
            cutoff = torch.where(any_unindexed, first, lengths)
            prefix = valid_values & (local < cutoff[batch])
            tail_valid = valid_values & (local >= cutoff[batch])
            bad_batch = (
                torch.zeros(batch_count, dtype=torch.long, device=device)
                .scatter_reduce_(0, batch, (tail_valid & ~unindexed_values).long(), reduce="amax", include_self=True)
                .bool()
            )
            if bool((any_unindexed & bad_batch).any()):
                raise ValueError("CFG requires unindexed motif features to form a suffix")
            return valid.packed_with_static_tail(prefix)
        length = valid.shape[-1]
        any_unindexed = unindexed.any(-1)
        first = torch.argmax(unindexed.to(torch.long), dim=-1)
        cutoff = torch.where(any_unindexed, first, torch.full_like(first, length))
        index = torch.arange(length, device=valid.device)[None, :]
        prefix = valid & (index < cutoff[:, None])
        tail_valid = valid & (index >= cutoff[:, None])
        if bool(any_unindexed.any()):
            bad = any_unindexed & (tail_valid & ~unindexed).any(-1)
            if bool(bad.any()):
                raise ValueError("CFG requires unindexed motif features to form a suffix")
        return prefix

    ref_atom_valid = prefix_mask(atom_unindexed, atom_valid)
    ref_token_valid = prefix_mask(token_unindexed, token_valid)
    out["atom_valid"] = ref_atom_valid
    out["atom_mask"] = ref_atom_valid
    out["token_valid"] = ref_token_valid
    out["token_mask"] = ref_token_valid
    for name in guidance_features:
        value = out.get(name)
        if isinstance(value, Tensor):
            out[name] = torch.zeros_like(value)
    for key in (
        "atom_sequence_mask",
        "token_sequence_mask",
        "atom_forced_neighbors",
        "token_forced_neighbors",
    ):
        out.pop(key, None)
    return out


def _sampling_output(result: Mapping[str, Any]) -> RfDiffusion3SamplingOutput:
    r"""Collect a canonical sampler result into the public batch-first collection."""
    stacked_noisy = result.get("noisy_coordinates_trajectory")
    stacked_denoised = result.get("denoised_coordinates_trajectory")
    stacked_entropy = result.get("sequence_entropy_trajectory")
    batch_size = _nested_batch_length(result["coordinates"])
    noisy_trajectory = torch.stack(stacked_noisy, dim=1) if stacked_noisy else None
    denoised_trajectory = torch.stack(stacked_denoised, dim=1) if stacked_denoised else None
    entropy_trajectory = torch.stack(stacked_entropy, dim=1) if stacked_entropy else None
    timesteps = (
        torch.stack(result["timesteps"]).reshape(1, -1).expand(batch_size, -1) if result.get("timesteps") else None
    )
    values: dict[str, Any] = {
        "coordinates": result["coordinates"],
        "sequence_logits": result.get("sequence_logits"),
        "sequence_indices": result.get("sequence_indices"),
        "noisy_coordinates_trajectory": noisy_trajectory,
        "denoised_coordinates_trajectory": denoised_trajectory,
        "timesteps": timesteps,
        "sequence_entropy_trajectory": entropy_trajectory,
    }
    values = {key: value for key, value in values.items() if value is not None}
    return RfDiffusion3SamplingOutput(values, batch_size=[batch_size])  # type: ignore[call-arg]


def _expand_features(features: Mapping[str, Any], d: int) -> dict[str, Any]:
    r"""Expand B-leading static features to interleaved ``B*D`` batch elements."""
    base = _ensure_validity(features)
    b = _nested_batch_length(base["atom_valid"])
    out: dict[str, Any] = {}
    for key, value in base.items():
        if not isinstance(value, Tensor) or value.ndim == 0:
            out[key] = value
            continue
        if int(value.shape[0]) == b:
            out[key] = repeat_batch(value, d)
        else:
            out[key] = value
    out["atom_to_token"] = out["atom_to_token"].long()
    return out


def _repeat_state(state: Tensor, b: int, d: int) -> Tensor:
    r"""Expand a canonical B-leading initializer state to ``B*D`` batch elements."""
    if state.ndim < 2 or int(state.shape[0]) != b:
        raise ValueError("Initializer state must carry the prepared example batch axis")
    if int(state.shape[1]) == 1:
        return repeat_batch(state.squeeze(1), d)
    if int(state.shape[1]) == d:
        return flatten_batch(state)
    raise ValueError("Initializer state diffusion axis must be 1 or match diffusion samples")


def _token_coordinates(coordinates: Tensor, features: Mapping[str, Any]) -> Tensor:
    reps = features.get("representative_atom")
    if reps is None:
        reps = features.get("is_alpha_carbon")
        if reps is None:
            reps = features.get("is_central")
        if reps is None:
            raise ValueError("Prepared features require representative_atom")
        reps = reps.long()
    return _gather_nodes(coordinates, reps)


def _denoise(
    module: Any,
    X_noisy_L: Tensor,
    t: Tensor,
    features: Mapping[str, Any],
    atom_initial: Tensor,
    atom_conditioning: Tensor,
    atom_pair: Tensor,
    single: Tensor,
    pair: Tensor,
    *,
    num_recycles: int | None = None,
) -> dict[str, Tensor]:
    r"""Run one padded denoising call over ``(B,D,L,3)`` coordinates and ``(B,D)`` times."""

    if X_noisy_L.ndim != 4 or X_noisy_L.shape[-1] != 3:
        raise ValueError("denoising expects noisy_coordinates with shape (B,D,L,3)")
    nested_coordinates = isinstance(X_noisy_L, NestedTensor)
    b, d = int(X_noisy_L.shape[0]), int(X_noisy_L.shape[1])
    length = int(X_noisy_L.shape[2])
    n = b * d
    if t.ndim == 1:
        t = t[:, None].expand(b, d)
    if t.ndim != 2 or tuple(t.shape) != (b, d):
        raise ValueError("denoising expects timestep with shape (B,D)")
    features = _ensure_prepared(features, module)
    fn = _expand_features(features, d)
    av = fn["atom_valid"]
    tv = fn["token_valid"]
    if nested_coordinates:
        x = _mask_nodes(flatten_batch(X_noisy_L), av)
    else:
        x = _mask_nodes(X_noisy_L.reshape(n, length, 3), av)
    times = t.to(device=x.device, dtype=x.dtype).reshape(n)
    atom_times = times[:, None] * (av & ~fn["is_motif_atom_with_fixed_coord"].bool()).to(x.dtype)
    token_times = times[:, None] * (tv & ~fn["is_motif_token_with_fully_fixed_coord"].bool()).to(x.dtype)
    uniform = module.scale_positions_in(x, times)
    r = module.scale_positions_in(x, atom_times)
    atom_initial_n = _repeat_state(atom_initial, b, d)
    atom_conditioning_n = _repeat_state(atom_conditioning, b, d)
    atom_pair_n = _repeat_state(atom_pair, b, d)
    single_n = _repeat_state(single, b, d)
    pair_n = _repeat_state(pair, b, d)
    q = _mask_nodes(
        atom_initial_n + module.noisy_position_projection(r),
        av,
    )
    c = _mask_nodes(
        atom_conditioning_n + module.embed_timestep(atom_times, 0),
        av,
    )
    c = _mask_nodes(c + module.atom_conditioning_projection(c), av)
    token_inputs = _pool_atoms(module.coordinate_pooler.projection(r), fn)
    s = _downcast(module.atom_to_single, atom_conditioning_n, single_n, None, fn)
    s = _mask_nodes(s + module.embed_timestep(token_times, 1), tv)
    indices, neighbor_valid = _select_neighbors(
        x,
        av,
        fn["atom_sequence_mask"],
        module.num_attention_keys,
        fn.get("atom_forced_neighbors"),
    )
    for block in module.atom_encoder.blocks:
        q = _run_block(
            module.atom_encoder,
            block,
            q,
            c,
            atom_pair_n,
            indices,
            neighbor_valid,
            av,
        )
    token_inputs = _downcast(module.atom_to_token, q, token_inputs, s, fn)
    passes = max(1, int(module.num_recycles if num_recycles is None else num_recycles))
    if num_recycles is not None and int(num_recycles) < 0:
        raise ValueError("num_recycles must be non-negative")
    recycled: Tensor | None = None
    previous_x: Tensor | None = None
    for pass_index in range(passes):
        context = torch.no_grad() if pass_index < passes - 1 else nullcontext()
        with context:
            if torch.is_grad_enabled():
                torch.clear_autocast_cache()
            single_pass, pair_pass = module.token_encoder(
                fn,
                uniform,
                s,
                pair_n,
                self_pair_distogram=recycled,
            )
            token_coordinates = _token_coordinates(x if previous_x is None else previous_x, fn)
            token_indices, token_nv = _select_neighbors(
                token_coordinates,
                tv,
                fn["token_sequence_mask"],
                module.token_transformer.num_attention_keys,
                fn.get("token_forced_neighbors"),
            )
            ai = token_inputs
            for block in module.token_transformer.blocks:
                ai = _run_block(
                    module.token_transformer,
                    block,
                    ai,
                    single_pass,
                    pair_pass,
                    token_indices,
                    token_nv,
                    tv,
                    full=True,
                    sdpa=_use_dense_sdpa(block.attention, ai),
                )
            qi = q
            for up, block in zip(module.decoder.upcast, module.decoder.atom_transformer):
                qi = _upcast(up, qi, ai, fn)
                qi = _run_block(
                    module.decoder.atom_transformer,
                    block,
                    qi,
                    c,
                    atom_pair_n,
                    indices,
                    neighbor_valid,
                    av,
                )
            if _checkpoint_enabled(module.decoder):
                ai = module.decoder._gradient_checkpointing_func(
                    _downcast,
                    module.decoder.downcast,
                    qi.detach(),
                    ai.detach(),
                    single_pass.detach(),
                    fn,
                )
            else:
                ai = _downcast(
                    module.decoder.downcast,
                    qi.detach(),
                    ai.detach(),
                    single_pass.detach(),
                    fn,
                )
            coordinate_update = module.coordinate_update_projection(qi)
            previous_x = _mask_nodes(
                module.scale_positions_out(coordinate_update, x, atom_times),
                av,
            )
            logits = _mask_nodes(module.sequence_head.projection(ai), tv)
            selected = module.sequence_head.decode(logits)
            selected = torch.where(tv, selected, torch.zeros_like(selected))
            ca_coordinates = _token_coordinates(previous_x.detach(), fn)
            recycled = _mask_pairs(
                _bucketize_scaled_distogram(
                    ca_coordinates,
                    min_distance=module.min_distance,
                    max_distance=module.max_distance,
                    sigma_data=1.0,
                    num_distogram_bins=module.num_distance_bins,
                ),
                tv,
            )
    assert previous_x is not None
    coordinates = _mask_nodes(previous_x, av)
    logits_out = _mask_nodes(logits, tv)
    indices_selected = torch.where(tv, selected, torch.zeros_like(selected))
    if nested_coordinates:
        coordinates = unflatten_batch(coordinates, (b, d))
        logits_out = unflatten_batch(logits_out, (b, d))
        indices_out = unflatten_batch(indices_selected, (b, d))
    else:
        coordinates = coordinates.reshape(b, d, length, 3)
        logits_out = logits_out.reshape(b, d, tv.shape[1], -1)
        indices_out = indices_selected.reshape(b, d, tv.shape[1])
    return {
        "coordinates": coordinates,
        "sequence_logits": logits_out,
        "sequence_indices": indices_out,
        "X_L": coordinates,
        "sequence_logits_I": logits_out,
        "sequence_indices_I": indices_out,
    }


def _ensure_prepared(features: Mapping[str, Any], module: Any) -> dict[str, Any]:
    r"""Ensure validity masks and sequence-local topology are present."""
    out = _ensure_validity(features)
    if "atom_sequence_mask" not in out or "token_sequence_mask" not in out:
        out["atom_sequence_mask"] = _build_sequence_mask(
            out,
            level="atom",
            neighbors=module.num_attention_neighbours,
            keys=module.num_attention_keys,
        )
        out["token_sequence_mask"] = _build_sequence_mask(
            out,
            level="token",
            neighbors=module.token_transformer.num_local_tokens,
            keys=module.token_transformer.num_attention_keys,
        )
    return out


def _prepare_partial(features: Mapping[str, Any]) -> Tensor | None:
    partial = features.get("partial_t")
    if partial is None:
        return None
    valid = features.get("atom_valid", features.get("atom_mask")).bool()
    if isinstance(partial, NestedTensor) or isinstance(valid, NestedTensor):
        if not isinstance(partial, NestedTensor) or not isinstance(valid, NestedTensor):
            raise ValueError("nested partial diffusion requires NestedTensor timestep and validity")
        values = partial.values().to(dtype=partial.dtype, device=valid.device)
        valid_values = valid.values().bool()
        batch = valid.packed_batch_indices(device=valid.device)
        batch_count = _nested_batch_length(valid)
        weighted = torch.where(valid_values, values, torch.zeros_like(values))
        sums = values.new_zeros((batch_count,)).index_add_(0, batch, weighted)
        counts = values.new_zeros((batch_count,)).index_add_(0, batch, valid_values.to(values.dtype))
        values = sums / counts.clamp_min(1)
        has_valid = (
            torch.zeros(batch_count, dtype=torch.long, device=valid.device)
            .scatter_reduce_(0, batch, valid_values.long(), reduce="amax", include_self=True)
            .bool()
        )
        real = values[has_valid]
    else:
        if partial.ndim == 1:
            partial = partial.unsqueeze(0).expand(valid.shape[0], -1)
        values = (partial.to(valid.device) * valid).sum(-1) / valid.sum(-1).clamp(min=1)
        real = values[valid.any(-1)]
    if real.numel() and not bool(torch.all(real == real[0])):
        raise ValueError("Partial diffusion schedules differ; partition this batch")
    return real[:1] if real.numel() else None


@tensorclass
class RfDiffusion3Input:
    r"""
    Prepared batched RFdiffusion3 feature tensors.

    ``B`` is the example-batch axis, ``L`` is the flat atom-slot axis, ``I`` is the token
    axis, ``S`` is the symmetry-transform axis, and ``D`` is the diffusion-sample axis.
    The processor prepares dense batch-one inputs (batch size ``[1]``). Dense batches
    stack along ``B``; variable-length batches collated with
    ``ofoldx.models.training.collate`` use batch-first ``NestedTensor`` fields whose
    declared ragged axes follow these shapes.

    Attributes:
        atom_to_token: Token index of every atom slot with shape ``(B, L)``.
        reference_atom_name_characters: Four-character atom-name one-hot features with shape
            ``(B, L, 4, atom_name_vocab_size)``.
        reference_positions: Reference coordinates of fixed or ligand atoms with shape ``(B, L, 3)`` in
            angstroms.
        reference_mask: Reference-position availability mask with shape ``(B, L, 1)``.
        reference_elements: Element one-hot features with shape ``(B, L, element_vocab_size)``.
        reference_charges: Reference formal charges with shape ``(B, L, 1)``.
        reference_space_id: Reference-space identifier per atom slot with shape ``(B, L)``.
        reference_positions_ground_truth: Boolean reference-position truth mask with shape
            ``(B, L, 1)``.
        has_zero_occupancy: Boolean zero-occupancy flag with shape ``(B, L)``.
        motif_positions: Motif coordinates with shape ``(B, L, 3)`` in angstroms.
        reference_atomwise_rasa: Per-atom relative SASA features with shape ``(B, L, rasa_bins)``.
        active_donor: Hydrogen-bond donor features with shape ``(B, L, 1)``.
        active_acceptor: Hydrogen-bond acceptor features with shape ``(B, L, 1)``.
        is_atom_level_hotspot: Atom-level hotspot features with shape ``(B, L, 1)``.
        is_backbone: Backbone atom mask with shape ``(B, L)``.
        is_sidechain: Side-chain atom mask with shape ``(B, L)``.
        is_virtual: Virtual atom mask with shape ``(B, L)``.
        is_central: Central atom mask per token with shape ``(B, L)``.
        is_alpha_carbon: Alpha-carbon atom mask with shape ``(B, L)``.
        is_motif_atom_with_fixed_coord: Fixed-coordinate motif atom mask with shape ``(B, L)``.
        is_motif_atom_unindexed: Unindexed motif atom mask with shape ``(B, L)``.
        is_motif_atom_with_fixed_seq: Visible sequence motif atom mask with shape ``(B, L)``.
        symmetry_entity_id: Symmetry entity identifier per atom slot with shape ``(B, L)``; ``-1``
            for fixed motifs.
        symmetry_transform_id: Symmetry transform index per atom slot with shape ``(B, L)``; ``-1``
            for fixed motifs.
        symmetry_rotations: Point-group rotation matrices with shape ``(B, S, 3, 3)``.
        symmetry_translations: Point-group translation vectors with shape ``(B, S, 3)`` in angstroms.
        is_symmetry_asymmetric_unit: Asymmetric-unit atom mask with shape ``(B, L)``.
        residue_index: Residue index within its chain with shape ``(B, I)``.
        token_index: Global token index with shape ``(B, I)``.
        chain_index: Chain identifier per token with shape ``(B, I)``.
        entity_id: Entity identifier per token with shape ``(B, I)``.
        symmetry_copy_index: Symmetry-copy index of each token within its entity with shape
            ``(B, I)``.
        residue_type_features: Canonical residue-type one-hot features with shape
            ``(B, I, len(TOKENS))`` in ``ofoldx.data.tokenization.TOKENS`` order; hidden identities
            use ``<mask>``.
        is_protein: Protein token mask with shape ``(B, I)``.
        is_rna: RNA token mask with shape ``(B, I)``.
        is_dna: DNA token mask with shape ``(B, I)``.
        is_ligand: Non-polymer token mask with shape ``(B, I)``.
        is_atomized: Atomized component token mask with shape ``(B, I)``.
        terminus_type: Chain-terminus indicators with shape ``(B, I, 2)``.
        is_polar: Polar-residue token mask with shape ``(B, I)``.
        reference_motif_token_type: Motif token class one-hot features with shape ``(B, I, 3)``.
        reference_plddt: Reference pLDDT features with shape ``(B, I, 1)``.
        is_non_loopy: Non-loop token features with shape ``(B, I, 1)``.
        is_motif_token_unindexed: Unindexed motif token mask with shape ``(B, I)``.
        is_motif_token_with_fully_fixed_coord: Fully fixed-coordinate token mask with shape
            ``(B, I)``.
        token_bonds: Boolean token-bond adjacency with shape ``(B, I, I)``.
        unindexing_pair_mask: Pair mask isolating unindexed motif tokens with shape ``(B, I, I)``.
        noisy_coordinates: Reference or noisy coordinates with shape ``(B, D, L, 3)`` (``D = 1`` in
            processor output) in angstroms.
        timestep: Diffusion timesteps with shape ``(B, D)`` (``D = 1`` in processor output).
        partial_t: Optional per-atom partial-diffusion timestep with shape ``(B, L)``.
        cyclic_asym_ids: Optional cyclic chain identifiers with shape ``(B, C)``; padding uses ``-1``.
        cyclic_asym_ids_mask: Optional validity mask for ``cyclic_asym_ids`` with shape ``(B, C)``.
        atom_mask: Optional atom-validity mask with shape ``(B, L)``.
        token_mask: Optional token-validity mask with shape ``(B, I)``.
        slot_valid: Optional token-slot validity mask with shape ``(B, I, A)``.
        representative_atom: Optional representative atom index per token with shape ``(B, I)``.
        atom_slots: Optional compact atom indices arranged by token slot with shape ``(B, I, A)``.
        atom_slot_inverse: Optional flat atom-to-slot inverse with shape ``(B, L)``.
        is_motif_atom_unindexed_motif_breakpoint: Optional unindexed motif break flags with shape ``(B, L)``.
    """

    atom_to_token: Tensor = field(metadata={"ragged_dims": (0,)})
    reference_atom_name_characters: Tensor = field(metadata={"ragged_dims": (0,)})
    reference_positions: Tensor = field(metadata={"ragged_dims": (0,)})
    reference_mask: Tensor = field(metadata={"ragged_dims": (0,)})
    reference_elements: Tensor = field(metadata={"ragged_dims": (0,)})
    reference_charges: Tensor = field(metadata={"ragged_dims": (0,)})
    reference_space_id: Tensor = field(metadata={"ragged_dims": (0,)})
    reference_positions_ground_truth: Tensor = field(metadata={"ragged_dims": (0,)})
    has_zero_occupancy: Tensor = field(metadata={"ragged_dims": (0,)})
    motif_positions: Tensor = field(metadata={"ragged_dims": (0,)})
    reference_atomwise_rasa: Tensor = field(metadata={"ragged_dims": (0,)})
    active_donor: Tensor = field(metadata={"ragged_dims": (0,)})
    active_acceptor: Tensor = field(metadata={"ragged_dims": (0,)})
    is_atom_level_hotspot: Tensor = field(metadata={"ragged_dims": (0,)})
    is_backbone: Tensor = field(metadata={"ragged_dims": (0,)})
    is_sidechain: Tensor = field(metadata={"ragged_dims": (0,)})
    is_virtual: Tensor = field(metadata={"ragged_dims": (0,)})
    is_central: Tensor = field(metadata={"ragged_dims": (0,)})
    is_alpha_carbon: Tensor = field(metadata={"ragged_dims": (0,)})
    is_motif_atom_with_fixed_coord: Tensor = field(metadata={"ragged_dims": (0,)})
    is_motif_atom_unindexed: Tensor = field(metadata={"ragged_dims": (0,)})
    is_motif_atom_with_fixed_seq: Tensor = field(metadata={"ragged_dims": (0,)})
    symmetry_entity_id: Tensor = field(metadata={"ragged_dims": (0,)})
    symmetry_transform_id: Tensor = field(metadata={"ragged_dims": (0,)})
    symmetry_rotations: Tensor = field(metadata={"ragged_dims": (0,)})
    symmetry_translations: Tensor = field(metadata={"ragged_dims": (0,)})
    is_symmetry_asymmetric_unit: Tensor = field(metadata={"ragged_dims": (0,)})
    residue_index: Tensor = field(metadata={"ragged_dims": (0,)})
    token_index: Tensor = field(metadata={"ragged_dims": (0,)})
    chain_index: Tensor = field(metadata={"ragged_dims": (0,)})
    entity_id: Tensor = field(metadata={"ragged_dims": (0,)})
    symmetry_copy_index: Tensor = field(metadata={"ragged_dims": (0,)})
    residue_type_features: Tensor = field(metadata={"ragged_dims": (0,)})
    is_protein: Tensor = field(metadata={"ragged_dims": (0,)})
    is_rna: Tensor = field(metadata={"ragged_dims": (0,)})
    is_dna: Tensor = field(metadata={"ragged_dims": (0,)})
    is_ligand: Tensor = field(metadata={"ragged_dims": (0,)})
    is_atomized: Tensor = field(metadata={"ragged_dims": (0,)})
    terminus_type: Tensor = field(metadata={"ragged_dims": (0,)})
    is_polar: Tensor = field(metadata={"ragged_dims": (0,)})
    reference_motif_token_type: Tensor = field(metadata={"ragged_dims": (0,)})
    reference_plddt: Tensor = field(metadata={"ragged_dims": (0,)})
    is_non_loopy: Tensor = field(metadata={"ragged_dims": (0,)})
    is_motif_token_unindexed: Tensor = field(metadata={"ragged_dims": (0,)})
    is_motif_token_with_fully_fixed_coord: Tensor = field(metadata={"ragged_dims": (0,)})
    token_bonds: Tensor = field(metadata={"ragged_dims": (0, 1)})
    unindexing_pair_mask: Tensor = field(metadata={"ragged_dims": (0, 1)})
    noisy_coordinates: Tensor = field(metadata={"ragged_dims": (1,)})
    timestep: Tensor = field(metadata={"ragged_dims": ()})
    partial_t: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})
    cyclic_asym_ids: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})
    cyclic_asym_ids_mask: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})
    atom_mask: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})
    token_mask: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})
    slot_valid: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    representative_atom: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})
    atom_slots: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    atom_slot_inverse: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})
    is_motif_atom_unindexed_motif_breakpoint: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})


class RfDiffusion3SamplingOutput(TensorCollection):
    r"""
    Final coordinates and stacked reverse-diffusion trajectories.

    Attributes:
        coordinates: Final atom coordinates with shape ``(B, D, L, 3)`` in angstroms.
        sequence_logits: Canonical sequence-class logits with shape ``(B, D, I, len(TOKENS))``.
        sequence_indices: Decoded canonical token-class indices with shape ``(B, D, I)``.
        noisy_coordinates_trajectory: Scaled noisy coordinates per step with shape ``(B, T, D, L, 3)``.
        denoised_coordinates_trajectory: Denoised coordinates per step with shape ``(B, T, D, L, 3)``.
        timesteps: EDM noise levels per step with shape ``(B, T)``.
        sequence_entropy_trajectory: Sequence entropy per step with shape ``(B, T, D, I)``.
    """

    coordinates: OptionalTensor
    sequence_logits: OptionalTensor
    sequence_indices: OptionalTensor
    noisy_coordinates_trajectory: OptionalTensor
    denoised_coordinates_trajectory: OptionalTensor
    timesteps: OptionalTensor
    sequence_entropy_trajectory: OptionalTensor


class RfDiffusion3Output(TensorCollection):
    r"""
    Denoised coordinates, sequence logits and sequence classes from one denoising step.

    Attributes:
        coordinates: Predicted clean atom coordinates with shape ``(B, D, L, 3)`` in angstroms.
        sequence_logits: Canonical sequence-class logits with shape ``(B, D, I, len(TOKENS))``.
        sequence_indices: Decoded canonical token-class indices with shape ``(B, D, I)``.
        augmented_target_coordinates: Optional centered and randomly rotated target coordinates
            with shape ``(B, D, L, 3)`` attached during training.
        noise_level: Optional EDM noise standard deviations with shape ``(B, D)`` attached
            during training.
    """

    coordinates: OptionalTensor
    sequence_logits: OptionalTensor
    sequence_indices: OptionalTensor
    augmented_target_coordinates: OptionalTensor
    noise_level: OptionalTensor


@tensorclass
class RfDiffusion3StructureTarget:
    r"""
    Clean flat-atom coordinate and token truth for RFdiffusion3 EDM training.

    Attributes:
        coordinates: Target atom coordinates with shape ``(B, L, 3)`` in angstroms.
        coordinate_mask: Resolved target atom mask with shape ``(B, L)``.
        token_mask: Valid token mask with shape ``(B, I)``.
        token_ids: Unmasked canonical token class indices with shape ``(B, I)``.
    """

    coordinates: Tensor = field(metadata={"ragged_dims": (0,)})
    coordinate_mask: Tensor = field(metadata={"ragged_dims": (0,)})
    token_mask: Tensor = field(metadata={"ragged_dims": (0,)})
    token_ids: Tensor = field(metadata={"ragged_dims": (0,)})
