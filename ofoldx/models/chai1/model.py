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

r"""PyTorch Chai-1 model."""

from __future__ import annotations

import math
import operator
from collections.abc import Callable, Mapping
from dataclasses import field
from functools import partial
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import torch
import torch.nn as nn
from danling.tensors import NestedTensor
from tensordict import TensorClass, tensorclass
from torch import Tensor
from torch.nn import functional as F

from ...data import residue_constants
from ...data.atom import LocalAtomWindowInfo
from ...data.tokenization import AMINO_ACID_ONE_TO_THREE, TOKEN_INDEX, TOKENS
from ...errors import RequestRef, fail
from ...functions import (
    gaussian_radial_basis,
    pair_mask_from_token_mask,
    pair_norm_projection,
    pairwise_distance,
    weighted_mean,
)
from ...functions.atom.coordinates import gather_atoms_by_index
from ...functions.atom.window import gather_atom_windows, token_to_atom_broadcast
from ...functions.attention import projected_attention
from ...functions.backend import resolve_config_backend
from ...functions.batch import flatten_batch, repeat_batch, unflatten_batch
from ...functions.diffusion.edm import lognormal_training_noise
from ...functions.diffusion.sampling import draw_normal_like
from ...functions.normalization import layer_norm
from ...metrics.confidence import (
    categorical_expectation,
    categorical_mean,
    confidence_bin_centers,
    confidence_chain_gpde,
    confidence_chain_plddt,
    confidence_contact_probability,
    confidence_has_clash,
    confidence_tm_scores,
    plddt_from_logits,
    predicted_tm_score,
    protenix_ranking_score,
    tm_weight_from_pae,
)
from ...modules.atom import (
    AtomToTokenMean,
    LocalAtomAttention,
    LocalAtomWindowing,
    TokenPairToLocalAtomPairBroadcast,
    TokenToAtomBroadcast,
)
from ...modules.attention import (
    GatedMultiheadAttentionProjection,
    MultiheadAttention,
    PairBiasedSelfAttention,
    TriangleAttention,
)
from ...modules.diffusion import CoordinateEdmSampler, EdmPreconditioner, EdmScheduler
from ...modules.diffusion.types import CoordinateDenoisingOutput
from ...modules.embedding.esm import build_esm2_encoder, esm_token_embedding
from ...modules.embedding.fourier import FrozenFourierEmbedding
from ...modules.feedforward import SwiGluFeedForward
from ...modules.msa import MsaPairWeightedAveraging
from ...modules.normalization import LayerNorm
from ...modules.pair import TriangleMultiplication
from ...modules.transition import Transition
from ..base import Model
from ..layout import DENSE_ATOM_SLOTS
from ..processing import (
    gather_model_coordinates,
    project_model_coordinates,
)
from ..tensors import OptionalTensor, TensorCollection
from .config import (
    CHAI1_FOURIER_EMBEDDING_SIZE,
    CHAI1_PLDDT_ATOM_TYPE_COUNT,
    DENSE_ATOM_SLOT_COUNT,
    Chai1Config,
)

#: Canonical pLDDT atom-row names, ordered alphabetically over the shared protein atom37 table.
CHAI1_PLDDT_ATOM_NAMES: tuple[str, ...] = tuple(sorted(residue_constants.atom_types))
_CHAI1_PLDDT_PROTEIN_COLUMNS = tuple(residue_constants.atom_types)
_CHAI1_PLDDT_PROTEIN_ROW = {name: row for row, name in enumerate(CHAI1_PLDDT_ATOM_NAMES)}
_CHAI1_PLDDT_COLUMN_FOR_PROTEIN_POSITION = tuple(
    _CHAI1_PLDDT_PROTEIN_ROW[name] for name in _CHAI1_PLDDT_PROTEIN_COLUMNS
)
#: Heavy-atom orders of standard nucleotide tokens; columns align positionally with protein atom columns.
_CHAI1_PLDDT_NUCLEOTIDE_ATOMS: dict[str, tuple[str, ...]] = {
    "A": (
        "O4'",
        "C1'",
        "C2'",
        "OP1",
        "P",
        "OP2",
        "O5'",
        "C5'",
        "C4'",
        "C3'",
        "O3'",
        "O2'",
        "N1",
        "C2",
        "N3",
        "C4",
        "C5",
        "C6",
        "N6",
        "N7",
        "C8",
        "N9",
    ),
    "C": (
        "O4'",
        "C1'",
        "C2'",
        "OP1",
        "P",
        "OP2",
        "O5'",
        "C5'",
        "C4'",
        "C3'",
        "O3'",
        "O2'",
        "N1",
        "C2",
        "O2",
        "N3",
        "C4",
        "N4",
        "C5",
        "C6",
    ),
    "G": (
        "O4'",
        "C1'",
        "C2'",
        "OP1",
        "P",
        "OP2",
        "O5'",
        "C5'",
        "C4'",
        "C3'",
        "O3'",
        "O2'",
        "N1",
        "C2",
        "N2",
        "N3",
        "C4",
        "C5",
        "C6",
        "O6",
        "N7",
        "C8",
        "N9",
    ),
    "U": (
        "O4'",
        "C1'",
        "C2'",
        "OP1",
        "P",
        "OP2",
        "O5'",
        "C5'",
        "C4'",
        "C3'",
        "O3'",
        "O2'",
        "N1",
        "C2",
        "O2",
        "N3",
        "C4",
        "O4",
        "C5",
        "C6",
    ),
    "DA": (
        "O4'",
        "C1'",
        "C2'",
        "OP1",
        "P",
        "OP2",
        "O5'",
        "C5'",
        "C4'",
        "C3'",
        "O3'",
        "N9",
        "C4",
        "N3",
        "C2",
        "N1",
        "C6",
        "C5",
        "N7",
        "C8",
        "N6",
    ),
    "DC": (
        "O4'",
        "C1'",
        "C2'",
        "OP1",
        "P",
        "OP2",
        "O5'",
        "C5'",
        "C4'",
        "C3'",
        "O3'",
        "N1",
        "C2",
        "O2",
        "N3",
        "C4",
        "N4",
        "C5",
        "C6",
    ),
    "DG": (
        "O4'",
        "C1'",
        "C2'",
        "OP1",
        "P",
        "OP2",
        "O5'",
        "C5'",
        "C4'",
        "C3'",
        "O3'",
        "N9",
        "C4",
        "N3",
        "C2",
        "N1",
        "C6",
        "C5",
        "N7",
        "C8",
        "N2",
        "O6",
    ),
    "DT": (
        "O4'",
        "C1'",
        "C2'",
        "OP1",
        "P",
        "OP2",
        "O5'",
        "C5'",
        "C4'",
        "C3'",
        "O3'",
        "N1",
        "C2",
        "O2",
        "N3",
        "C4",
        "O4",
        "C5",
        "C7",
        "C6",
    ),
}

#: Canonical pLDDT atom row assigned to absent or unknown token atom slots.
CHAI1_PLDDT_DEFAULT_ATOM_ROW: int = _CHAI1_PLDDT_PROTEIN_ROW["N"]


# ---------------------------------------------------------------------------
# Model and internal modules
# ---------------------------------------------------------------------------


class Chai1Model(Model):
    r"""
    Predict biomolecular complex structures with Chai-1.

    Training ``forward`` accepts [`Chai1Input`][] and [`Chai1StructureTarget`][].
    It returns [`Chai1Output`][] by default or [`CoordinateDenoisingOutput`][] for a diffusion-only
    objective.
    Explicit denoising and sampling return [`Chai1SamplingOutput`][].
    [`Chai1Pipeline`][ofoldx.models.chai1.Chai1Pipeline] prepares inputs and
    decodes sampling tensors into public results.

    Args:
        config: Model architecture and inference configuration.

    Examples:
        >>> import torch
        >>> from ofoldx.models.chai1 import Chai1Config, Chai1Model
        >>> with torch.device("meta"):
        ...     model = Chai1Model(Chai1Config())
        >>> model.training
        True
    """

    config_class = Chai1Config
    config: Chai1Config

    def __init__(self, config: Chai1Config | None = None) -> None:
        config = self.config_class() if config is None else config
        super().__init__(config)
        config.validate()
        trunk = config.trunk
        denoiser = config.denoiser
        confidence = config.confidence
        sampler = config.sampler
        self.input_embeddings = Chai1InputEmbeddings(config)
        self.single_recycle_norm = LayerNorm(config.single_size, eps=trunk.eps)
        self.single_recycle_projection = nn.Linear(config.single_size, config.single_size, bias=False)
        self.pair_recycle_norm = LayerNorm(config.pair_size, eps=trunk.eps)
        self.pair_recycle_projection = nn.Linear(config.pair_size, config.pair_size, bias=False)
        self.template_embedder = Chai1TemplateEmbedder(
            pair_size=config.pair_size,
            hidden_size=config.template.hidden_size,
            num_blocks=config.template.num_blocks,
            num_distogram_bins=config.template.num_distogram_bins,
            num_classes=config.template.num_classes,
            residue_embedding_size=config.template.residue_embedding_size,
            triangle_multiplication_hidden_size=config.template.triangle_multiplication_hidden_size,
            triangle_attention_head_size=config.template.triangle_attention_head_size,
            num_triangle_attention_heads=config.template.num_triangle_attention_heads,
            expansion=config.template.expansion,
            eps=config.template.eps,
        )
        self.msa_trunk = Chai1MsaTrunk(
            single_size=config.single_size,
            pair_size=config.pair_size,
            msa_size=trunk.msa_size,
            msa_input_size=config.msa_input_size,
            eps=trunk.eps,
            num_stages=trunk.num_msa_stages,
            num_triangle_attention_heads=trunk.num_msa_triangle_attention_heads,
            num_msa_attention_heads=trunk.num_msa_attention_heads,
            msa_attention_head_size=trunk.msa_attention_head_size,
            triangle_multiplication_hidden_size=trunk.msa_triangle_multiplication_hidden_size,
            triangle_attention_head_size=trunk.msa_triangle_attention_head_size,
            expansion=trunk.msa_expansion,
            outer_product_eps=trunk.outer_product_eps,
        )
        self.pairformer_stack = Chai1PairformerStack(
            num_blocks=trunk.num_pairformer_blocks,
            single_size=config.single_size,
            pair_size=config.pair_size,
            eps=trunk.eps,
            num_triangle_attention_heads=trunk.num_trunk_triangle_attention_heads,
            triangle_attention_head_size=trunk.trunk_triangle_attention_head_size,
            triangle_multiplication_hidden_size=trunk.trunk_triangle_multiplication_hidden_size,
            num_pair_attention_heads=trunk.num_pair_attention_heads,
            pair_attention_head_size=(config.single_size // trunk.num_pair_attention_heads),
            expansion=trunk.trunk_expansion,
        )
        head_size = denoiser.token_hidden_size // denoiser.num_token_encoder_attention_heads
        self.coordinate_denoiser = Chai1CoordinateDenoiser(
            single_size=config.single_size,
            token_hidden_size=denoiser.token_hidden_size,
            pair_size=config.pair_size,
            atom_hidden_size=denoiser.atom_hidden_size,
            atom_pair_hidden_size=denoiser.atom_pair_hidden_size,
            num_token_encoder_attention_heads=denoiser.num_token_encoder_attention_heads,
            head_size=head_size,
            num_token_encoder_blocks=denoiser.num_token_encoder_blocks,
            num_atom_encoder_blocks=denoiser.num_atom_encoder_blocks,
            num_atom_encoder_attention_heads=denoiser.num_atom_encoder_attention_heads,
            num_atom_decoder_blocks=denoiser.num_atom_decoder_blocks,
            num_atom_decoder_attention_heads=denoiser.num_atom_decoder_attention_heads,
            num_query_atoms=denoiser.num_query_atoms,
            num_key_atoms=denoiser.num_key_atoms,
            fourier_embedding_size=CHAI1_FOURIER_EMBEDDING_SIZE,
            expansion=2,
            sigma_data=denoiser.sigma_data,
        )
        self.coordinate_sampler = Chai1CoordinateSampler(
            max_noise_level=sampler.max_noise_level,
            min_noise_level=sampler.min_noise_level,
            rho=sampler.rho,
            churn_rate=sampler.churn_rate,
            min_churn_noise_level=sampler.min_churn_noise_level,
            noise_scale=sampler.noise_scale,
            step_scale=sampler.step_scale,
            sigma_data=denoiser.sigma_data,
            second_order=sampler.solver == "heun",
        )
        self.confidence_head = Chai1ConfidenceHead(
            single_size=config.single_size,
            pair_size=config.pair_size,
            num_pae_bins=confidence.num_pae_bins,
            num_pde_bins=confidence.num_pde_bins,
            num_plddt_bins=confidence.num_plddt_bins,
            num_plddt_atom_types=confidence.num_plddt_atom_types,
            num_atom_distance_bins=confidence.num_atom_distance_bins,
            distance_bin_start=confidence.distance_bin_start,
            distance_bin_end=confidence.distance_bin_end,
            eps=confidence.eps,
        )
        self.confidence_pairformer_stack = Chai1ConfidencePairformerStack(
            num_blocks=confidence.num_pairformer_blocks,
            single_size=config.single_size,
            pair_size=config.pair_size,
            eps=confidence.eps,
            num_pair_attention_heads=confidence.num_pair_attention_heads,
            pair_attention_head_size=confidence.pair_attention_head_size,
            triangle_multiplication_hidden_size=confidence.triangle_multiplication_hidden_size,
            num_triangle_attention_heads=confidence.num_triangle_attention_heads,
            triangle_attention_head_size=confidence.triangle_attention_head_size,
            expansion=confidence.expansion,
        )
        distogram_config = config.template_distogram
        self.distogram_head = Chai1DistogramHead(
            config.template.num_distogram_bins,
            minimum=distogram_config.min_distance,
            maximum=distogram_config.max_distance,
        )
        self.esm_encoder = None if config.esm is None else build_esm2_encoder(config.esm)
        self.post_init()

    def initialize_parameters(self) -> None:
        r"""Initialize fused attention, atom-pair bias, and outer-product parameters."""
        for module in self.modules():
            if isinstance(module, Chai1WindowedAttention):
                fan_in = module.qkv_weight.shape[-1]
                bound = 1.0 / math.sqrt(fan_in)
                nn.init.uniform_(module.qkv_weight, -bound, bound)
                nn.init.zeros_(module.query_bias)
            elif isinstance(module, Chai1DiffusionBlock):
                nn.init.zeros_(module.query_bias)
            elif isinstance(module, Chai1AtomPairBiasProjection):
                nn.init.normal_(module.weights, mean=0.0, std=0.02)
            elif isinstance(module, Chai1OuterProductMean):
                fan_in = module.weight_ab.shape[-2] * module.weight_ab.shape[-1]
                bound = 1.0 / math.sqrt(fan_in)
                nn.init.uniform_(module.weight_ab, -bound, bound)

    def load_repository_state_dict(
        self,
        state_dict: Mapping[str, Tensor],
        *,
        token: str | None = None,
        cache_dir: Path | None = None,
        local_files_only: bool = False,
    ) -> None:
        r"""Restore repository state and rebuild deterministic non-persistent buffers."""
        super().load_repository_state_dict(
            state_dict, token=token, cache_dir=cache_dir, local_files_only=local_files_only
        )
        self.rebuild_deterministic_buffers()

    def rebuild_deterministic_buffers(
        self,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        r"""Rebuild configuration-derived buffers on the target device and dtype."""
        parameters = list(self.parameters())
        target_device = torch.device("cpu") if device is None else torch.device(device)
        if device is None and parameters and parameters[0].device.type != "meta":
            target_device = parameters[0].device
        target_dtype = torch.get_default_dtype() if dtype is None else dtype
        if dtype is None and parameters and parameters[0].is_floating_point():
            target_dtype = parameters[0].dtype
        for module in self.modules():
            if isinstance(module, Chai1RadialRestraintEmbedding):
                min_radius, max_radius, num_radii = module._radii
                module.register_buffer(
                    "centers",
                    torch.linspace(min_radius, max_radius, num_radii, device=target_device, dtype=target_dtype),
                    persistent=False,
                )
                module.register_buffer(
                    "squared_cutoff",
                    torch.tensor(16.0, device=target_device, dtype=target_dtype),
                    persistent=False,
                )
            elif isinstance(module, Chai1ConfidenceHead):
                module.register_buffer(
                    "atom_distance_bin_edges",
                    torch.linspace(
                        module.distance_bin_start,
                        module.distance_bin_end,
                        max(module.num_atom_distance_bins - 1, 1),
                        device=target_device,
                        dtype=target_dtype,
                    ),
                    persistent=False,
                )
            elif isinstance(module, Chai1DistogramHead):
                module.register_buffer(
                    "centers",
                    torch.linspace(
                        module.minimum,
                        module.maximum,
                        module.num_distogram_bins,
                        device=target_device,
                        dtype=target_dtype,
                    ),
                    persistent=False,
                )

    def forward(
        self,
        input: Chai1Input,
        target: Chai1StructureTarget,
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
        generator: torch.Generator | None = None,
    ) -> Chai1Output | CoordinateDenoisingOutput:
        r"""
        Denoise randomly corrupted target coordinates for diffusion training.

        Args:
            input: Prepared model features with a leading batch axis or a ragged ``NestedTensor`` batch.
            target: Canonical structure target with system coordinates and observed-coordinate mask.
            num_samples: Number ``S`` of independently corrupted copies per input.
            sample_chunk_size: Maximum number of coordinate samples denoised together.
            compute_auxiliary_heads: Whether to compute PAE, PDE, pLDDT, and distogram outputs.
            synchronize_noise_levels: Whether samples from one example share a noise level.
            coordinate_augmentation: Whether to apply random rigid augmentation.
            augmentation_translation_scale: Standard deviation of augmentation translations in angstroms.
            noise_log_mean: Mean of the log-normal noise distribution.
            noise_log_std: Standard deviation of the log-normal noise distribution.
            num_recycles: Number of trunk passes, including the initial pass. ``None`` uses the configured value.
            generator: Optional generator for rigid augmentation, noise levels, and Gaussian coordinate noise.
        """
        dtype = next(self.parameters()).dtype
        num_samples = operator.index(num_samples)
        if num_samples < 1:
            fail("value_invalid", RequestRef("num_samples", str(num_samples)), minimum=1)
        if sample_chunk_size is not None:
            sample_chunk_size = operator.index(sample_chunk_size)
            if sample_chunk_size < 1:
                fail("value_invalid", RequestRef("sample_chunk_size", str(sample_chunk_size)), minimum=1)
        num_recycles = self.config.num_recycles if num_recycles is None else operator.index(num_recycles)
        if num_recycles < 1:
            fail("value_invalid", RequestRef("num_recycles", str(num_recycles)), minimum=1)
        embedded = self._embed(input)
        single, pair = self._run_trunk(input, embedded, num_recycles=num_recycles)
        target_coordinates, target_mask = gather_model_coordinates(
            target.coordinates,
            target.coordinate_mask,
            input.atom_index,
            input.atom_mask,
            feature="Chai1 training target",
        )
        target_coordinates = project_model_coordinates(
            target_coordinates, target_mask, dtype=dtype, feature="Chai1 training target"
        )
        batch_size = int(input.token_mask.shape[0])
        device = target_coordinates.device
        if target_mask.device != device:
            target_mask = target_mask.to(device=device)
        num_noise_levels = batch_size if synchronize_noise_levels else batch_size * num_samples
        noise_level = self.coordinate_denoiser.noise_distribution(
            num_noise_levels,
            device=device,
            dtype=dtype,
            log_mean=noise_log_mean,
            log_std=noise_log_std,
            generator=generator,
        )
        if synchronize_noise_levels:
            noise_level = noise_level.unsqueeze(-1).expand(-1, num_samples)
        else:
            noise_level = noise_level.reshape(batch_size, num_samples)
        augmented_target = self.coordinate_sampler.augment_target(
            target_coordinates,
            num_samples=num_samples,
            atom_mask=target_mask,
            augmentation=coordinate_augmentation,
            translation_scale=augmentation_translation_scale,
            generator=generator,
        )
        noise = draw_normal_like(augmented_target, generator)
        noisy_coordinates = augmented_target + noise * noise_level[..., None, None]
        coordinates = self._denoise_static(
            input,
            embedded,
            single,
            pair,
            noisy_coordinates,
            noise_level,
            sample_chunk_size=sample_chunk_size,
        )
        if not compute_auxiliary_heads:
            return CoordinateDenoisingOutput(
                coordinates=coordinates,
                augmented_target_coordinates=augmented_target,
                noise_level=noise_level,
                batch_size=[batch_size],
            )
        output = self._assemble_output(input, embedded, single, pair, coordinates)
        return Chai1Output(
            single=output.single,
            pair=output.pair,
            coordinates=output.coordinates,
            distogram_logits=output.distogram_logits,
            plddt_logits=output.plddt_logits,
            pae_logits=output.pae_logits,
            pde_logits=output.pde_logits,
            augmented_target_coordinates=augmented_target,
            noise_level=noise_level,
            batch_size=[batch_size],
        )

    @torch.no_grad()
    def sample(
        self,
        input: Chai1Input,
        *,
        num_samples: int | None = None,
        num_recycles: int | None = None,
        num_sampling_steps: int | None = None,
        sample_chunk_size: int | None = None,
        generator: torch.Generator | None = None,
    ) -> Chai1SamplingOutput:
        r"""
        Sample atom coordinates and return raw predictions.

        Args:
            input: Prepared model features with a leading batch axis or a ragged ``NestedTensor`` batch.
            num_samples: Number of coordinate samples. ``None`` uses five.
            num_recycles: Number of trunk passes, including the initial pass. ``None`` uses the configured value.
            num_sampling_steps: Number of diffusion transitions. ``None`` uses the configured value.
            sample_chunk_size: Maximum number of samples denoised together.
            generator: Optional generator for coordinate noise and step augmentation.
        """
        num_samples = 5 if num_samples is None else operator.index(num_samples)
        num_recycles = self.config.num_recycles if num_recycles is None else operator.index(num_recycles)
        num_sampling_steps = (
            self.config.sampler.num_sampling_steps if num_sampling_steps is None else operator.index(num_sampling_steps)
        )
        if sample_chunk_size is not None:
            sample_chunk_size = operator.index(sample_chunk_size)
            if sample_chunk_size < 1:
                fail("value_invalid", RequestRef("sample_chunk_size", str(sample_chunk_size)), minimum=1)
        if num_samples < 1:
            fail("value_invalid", RequestRef("num_samples", str(num_samples)), minimum=1)
        if num_recycles < 1:
            fail("value_invalid", RequestRef("num_recycles", str(num_recycles)), minimum=1)
        if num_sampling_steps < 1:
            fail("value_invalid", RequestRef("num_sampling_steps", str(num_sampling_steps)), minimum=1)
        embedded = self._embed(input)
        single, pair = self._run_trunk(input, embedded, num_recycles=num_recycles)

        def denoise(coordinates: Tensor | NestedTensor, noise_level: Tensor) -> Tensor | NestedTensor:
            return self._denoise_static(
                input,
                embedded,
                single,
                pair,
                coordinates,
                noise_level,
            )

        coordinates = self.coordinate_sampler.sample(
            denoise,
            reference_positions=input.reference_positions,
            atom_mask=input.atom_mask,
            num_samples=num_samples,
            num_sampling_steps=num_sampling_steps,
            sample_chunk_size=sample_chunk_size,
            generator=generator,
        )
        return self._assemble_output(input, embedded, single, pair, coordinates)

    def denoise(
        self,
        input: Chai1Input,
        *,
        noisy_coordinates: Tensor | NestedTensor,
        noise_level: Tensor,
        num_recycles: int | None = None,
    ) -> Chai1SamplingOutput:
        r"""
        Denoise atom coordinates at explicitly supplied noise levels.

        Args:
            input: Prepared model features with a leading batch axis or a ``NestedTensor`` batch.
            noisy_coordinates: Noisy coordinates with shape ``(B, S, A, 3)`` or a ragged
                ``NestedTensor`` with sample and atom axes.
            noise_level: Noise standard deviations with shape ``(B, S)``.
            num_recycles: Number of trunk passes, including the initial pass. ``None`` uses the configured value.

        Returns:
            [`Chai1SamplingOutput`][] with denoised coordinates, trunk states, distogram logits,
            and confidence logits.
        """
        noisy_coordinates = _project_noisy_coordinates(
            input.atom_mask,
            noisy_coordinates,
            feature="Chai1 noisy coordinates",
        )
        num_recycles = self.config.num_recycles if num_recycles is None else operator.index(num_recycles)
        if num_recycles < 1:
            fail("value_invalid", RequestRef("num_recycles", str(num_recycles)), minimum=1)
        embedded = self._embed(input)
        single, pair = self._run_trunk(input, embedded, num_recycles=num_recycles)
        coordinates = self._denoise_static(
            input,
            embedded,
            single,
            pair,
            noisy_coordinates,
            noise_level,
        )
        return self._assemble_output(input, embedded, single, pair, coordinates)

    def _assemble_output(
        self,
        input: Chai1Input,
        embedded: Chai1EmbeddedFeatures,
        single: Tensor | NestedTensor,
        pair: Tensor | NestedTensor,
        coordinates: Tensor | NestedTensor,
    ) -> Chai1SamplingOutput:
        r"""Compute confidence and distogram outputs over every sample on the sample axis."""
        num_samples = coordinates.shape[1]
        pae_values: list[Tensor | NestedTensor] = []
        pde_values: list[Tensor | NestedTensor] = []
        plddt_values: list[Tensor | NestedTensor] = []
        distogram_values: list[Tensor | NestedTensor] = []
        for sample_index in range(num_samples):
            sample_coordinates = coordinates.select(1, sample_index)
            pae, pde, plddt = self.confidence_head(
                embedded.single_initial.detach(),
                single.detach(),
                pair.detach(),
                input.token_mask,
                sample_coordinates.detach(),
                input.token_representative_atom_index,
                input.atom_to_token,
                input.atom_token_index,
                pairformer_stack=self.confidence_pairformer_stack,
            )
            distogram = self.distogram_head(
                sample_coordinates,
                input.token_representative_atom_index,
            )
            pae_values.append(pae)
            pde_values.append(pde)
            plddt_values.append(plddt)
            distogram_values.append(distogram)
        return Chai1SamplingOutput(
            single=single,
            pair=pair,
            coordinates=coordinates,
            distogram_logits=torch.stack(distogram_values, dim=1),
            plddt_logits=torch.stack(plddt_values, dim=1),
            pae_logits=torch.stack(pae_values, dim=1),
            pde_logits=torch.stack(pde_values, dim=1),
            batch_size=[int(input.token_mask.shape[0])],
        )

    def _run_trunk(
        self,
        input: Chai1Input,
        embedded: Chai1EmbeddedFeatures,
        *,
        num_recycles: int,
    ) -> tuple[Tensor | NestedTensor, Tensor | NestedTensor]:
        r"""Embed the templates and MSA and run the recycling trunk."""
        template_features = self.template_embedder.embed(
            input.template_distogram,
            input.template_mask,
            input.template_residue_type,
            input.template_unit_vector,
        )
        template_mask = _template_pair_mask_from_residue_type(input.template_residue_type)
        msa = self.msa_trunk.embed(input)
        single = embedded.single_initial
        pair = embedded.pair_initial
        for _ in range(num_recycles):
            recycled_single = embedded.single_initial + _linear(
                self.single_recycle_projection,
                self.single_recycle_norm(single),
            )
            recycled_pair = embedded.pair_initial + _linear(
                self.pair_recycle_projection,
                self.pair_recycle_norm(pair),
            )
            recycled_pair = self.template_embedder(
                recycled_pair,
                template_features,
                template_mask,
                pair_mask=input.token_pair_mask,
            )
            pair_before_msa = recycled_pair
            _, recycled_pair = self.msa_trunk(
                msa,
                recycled_pair,
                recycled_single,
                msa_mask=input.msa_mask,
                pair_mask=input.token_pair_mask,
            )
            recycled_pair = pair_before_msa + recycled_pair
            recycled_single, recycled_pair = self.pairformer_stack(
                recycled_single,
                recycled_pair,
                single_mask=input.token_mask,
                pair_mask=input.token_pair_mask,
            )
            single, pair = recycled_single, recycled_pair
        return single, pair

    def _embed(self, input: Chai1Input) -> Chai1EmbeddedFeatures:
        r"""Embed the inputs for the trunk and coordinate denoiser."""
        if self.esm_encoder is not None and input.esm_tokens is not None:
            if input.esm_mask is None or input.token_to_esm_residue is None or input.token_has_esm is None:
                fail("value_invalid", RequestRef("esm_tokens", "incomplete_esm_features"))
            embeddings = esm_token_embedding(
                self.esm_encoder, input.esm_tokens, input.esm_mask, input.token_to_esm_residue, input.token_has_esm
            )
            input = cast(
                Chai1Input, cast(TensorClass, input).replace(esm_embeddings=embeddings.to(input.esm_embeddings.dtype))
            )
        return self.input_embeddings(input)

    def _denoise_static(
        self,
        input: Chai1Input,
        embedded: Chai1EmbeddedFeatures,
        single: Tensor | NestedTensor,
        pair: Tensor | NestedTensor,
        coordinates: Tensor | NestedTensor,
        noise_level: Tensor,
        *,
        sample_chunk_size: int | None = None,
    ) -> Tensor | NestedTensor:
        r"""Run the coordinate denoiser over optional sample chunks using shared static conditioning."""
        window_info = self.coordinate_denoiser.windowing.window_info(input.atom_mask)
        window_info.attention_mask = window_info.values(input.atom_pair_mask)

        def run(coords: Tensor | NestedTensor, sigma: Tensor) -> Tensor | NestedTensor:
            return self.coordinate_denoiser(
                embedded.single_structure,
                embedded.pair_structure,
                single,
                pair,
                embedded.atom_structure,
                embedded.atom_pair_structure,
                input.atom_mask,
                window_info,
                input.token_mask,
                coords,
                sigma,
                input.atom_to_token,
            )

        if sample_chunk_size is None:
            return run(coordinates, noise_level)
        num_samples = coordinates.shape[1]
        chunks: list[Tensor | NestedTensor] = []
        for start in range(0, num_samples, sample_chunk_size):
            stop = min(start + sample_chunk_size, num_samples)
            chunks.append(run(coordinates.narrow(1, start, stop - start), noise_level[:, start:stop]))
        return torch.cat(chunks, dim=1)


class Chai1CoordinateDenoiser(nn.Module):
    r"""Chai-1 all-atom coordinate diffusion denoiser."""

    def __init__(
        self,
        *,
        single_size: int = 384,
        token_hidden_size: int = 768,
        pair_size: int = 256,
        atom_hidden_size: int = 128,
        atom_pair_hidden_size: int = 16,
        num_token_encoder_attention_heads: int = 16,
        head_size: int = 48,
        num_token_encoder_blocks: int = 16,
        num_atom_encoder_blocks: int = 3,
        num_atom_encoder_attention_heads: int = 4,
        num_atom_decoder_blocks: int = 3,
        num_atom_decoder_attention_heads: int = 4,
        num_query_atoms: int = 32,
        num_key_atoms: int = 128,
        fourier_embedding_size: int = 256,
        expansion: int = 2,
        sigma_data: float = 16.0,
        eps: float = 1e-5,
        attention_eps: float = 0.1,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.sigma_data = sigma_data
        self.attention_eps = attention_eps
        self.preconditioner = EdmPreconditioner(sigma_data=sigma_data)
        self.windowing = LocalAtomWindowing(num_query_atoms, num_key_atoms)
        self.conditioning = Chai1DiffusionConditioning(
            single_size=single_size,
            pair_size=pair_size,
            fourier_embedding_size=fourier_embedding_size,
            expansion=expansion,
            eps=eps,
            backend=backend,
        )
        self.atom_encoder = Chai1AtomAttentionEncoder(
            atom_hidden_size=atom_hidden_size,
            atom_pair_hidden_size=atom_pair_hidden_size,
            num_attention_heads=num_atom_encoder_attention_heads,
            single_size=single_size,
            token_hidden_size=token_hidden_size,
            pair_size=pair_size,
            num_blocks=num_atom_encoder_blocks,
            num_query_atoms=num_query_atoms,
            num_key_atoms=num_key_atoms,
            expansion=expansion,
            eps=eps,
            attention_eps=attention_eps,
            backend=backend,
        )
        self.structure_to_token_projection = nn.Linear(single_size, token_hidden_size, bias=False)
        self.transformer = Chai1DiffusionTransformer(
            num_blocks=num_token_encoder_blocks,
            hidden_size=token_hidden_size,
            conditioning_size=single_size,
            pair_size=pair_size,
            num_attention_heads=num_token_encoder_attention_heads,
            head_size=head_size,
            expansion=expansion,
            eps=eps,
            attention_eps=attention_eps,
            backend=backend,
        )
        self.token_norm = LayerNorm(token_hidden_size, eps=eps, backend=backend)
        self.atom_conditioning_norm = LayerNorm(atom_hidden_size, eps=eps, backend=backend)
        self.atom_decoder = Chai1AtomAttentionDecoder(
            atom_hidden_size=atom_hidden_size,
            atom_pair_hidden_size=atom_pair_hidden_size,
            num_attention_heads=num_atom_decoder_attention_heads,
            token_hidden_size=token_hidden_size,
            num_blocks=num_atom_decoder_blocks,
            num_query_atoms=num_query_atoms,
            num_key_atoms=num_key_atoms,
            expansion=expansion,
            eps=eps,
            attention_eps=attention_eps,
            backend=backend,
        )

    def noise_distribution(
        self,
        batch_size: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
        log_mean: float = -1.2,
        log_std: float = 1.5,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        return lognormal_training_noise(
            batch_size,
            sigma_data=self.sigma_data,
            log_mean=log_mean,
            log_std=log_std,
            device=device,
            dtype=dtype,
            generator=generator,
        )

    def forward(
        self,
        token_single_initial_repr: Tensor | NestedTensor,
        token_pair_initial_repr: Tensor | NestedTensor,
        token_single_trunk_repr: Tensor | NestedTensor,
        token_pair_trunk_repr: Tensor | NestedTensor,
        atom_single_input_feats: Tensor | NestedTensor,
        atom_block_pair_input_feats: Tensor | NestedTensor,
        atom_mask: Tensor | NestedTensor,
        window_info: LocalAtomWindowInfo,
        token_mask: Tensor | NestedTensor,
        atom_noised_coords: Tensor | NestedTensor,
        noise_sigma: Tensor,
        atom_to_token: Tensor | NestedTensor,
    ) -> Tensor | NestedTensor:
        r"""Predicted clean coordinates for one noise level and one or more samples."""
        if atom_noised_coords.dim() == 3:
            atom_noised_coords = atom_noised_coords.unsqueeze(1)
        if atom_noised_coords.dim() != 4:
            raise ValueError("atom_noised_coords must have shape (B, S, A, 3) or (B, A, 3)")
        batch_size, num_samples = int(atom_noised_coords.shape[0]), int(atom_noised_coords.shape[1])
        sigma, _ = _noise_sigma_2d(noise_sigma, batch_size)
        if sigma.shape[1] == 1 and num_samples > 1:
            sigma = sigma.expand(batch_size, num_samples)
        if sigma.shape[1] != num_samples:
            raise ValueError(f"noise_sigma has {sigma.shape[1]} samples but coordinates have {num_samples}")

        conditioned_single, conditioned_pair = self.conditioning(
            token_single_initial_repr,
            token_pair_initial_repr,
            token_single_trunk_repr,
            token_pair_trunk_repr,
            sigma,
        )
        if conditioned_single.dim() != 4:
            conditioned_single = conditioned_single.unsqueeze(1)
        expanded_single = flatten_batch(conditioned_single)
        expanded_trunk_single = self._expand_for_samples(token_single_trunk_repr, num_samples)
        expanded_pair = self._expand_for_samples(conditioned_pair, num_samples)
        expanded_atom_single = self._expand_for_samples(atom_single_input_feats, num_samples)
        expanded_atom_pair = self._expand_for_samples(atom_block_pair_input_feats, num_samples)
        expanded_atom_mask = self._expand_for_samples(atom_mask.bool(), num_samples)
        expanded_token_mask = self._expand_for_samples(token_mask.bool(), num_samples)
        expanded_atom_to_token = self._expand_for_samples(atom_to_token.long(), num_samples)
        if num_samples == 1:
            expanded_window_info = window_info
        elif window_info.packed_layout is not None:
            expanded_window_info = self.windowing.window_info(expanded_atom_mask)
            mask = window_info.pack_like(atom_mask, window_info.attention_mask)
            expanded_window_info.attention_mask = self._expand_for_samples(mask, num_samples).values()
        else:
            expanded_window_info = LocalAtomWindowInfo(
                attention_mask=cast(Tensor, self._expand_for_samples(window_info.attention_mask, num_samples)),
                key_index=(
                    None
                    if window_info.key_index is None
                    else cast(Tensor, self._expand_for_samples(window_info.key_index, num_samples))
                ),
                valid_extent=(
                    None
                    if window_info.valid_extent is None
                    else window_info.valid_extent.repeat_interleave(num_samples, dim=0)
                ),
                packed_layout=None,
            )
        scaled_coords = self.preconditioner.scale_noisy_coordinates(atom_noised_coords, sigma)
        expanded_coords = flatten_batch(scaled_coords)

        atom_cond, atom_pair, token_structure, atom_feature = self.atom_encoder(
            expanded_atom_single,
            expanded_atom_pair,
            expanded_atom_to_token,
            expanded_trunk_single,
            expanded_pair,
            expanded_coords,
            expanded_atom_mask,
            expanded_window_info,
        )
        token_features = token_structure + self.structure_to_token_projection(expanded_single)
        token_features = self.transformer(
            token_features,
            expanded_single,
            expanded_pair,
            mask=expanded_token_mask,
        )
        token_decoder = self.token_norm(token_features)
        atom_cond_decoder = self.atom_conditioning_norm(atom_cond)
        unit_error = self.atom_decoder(
            atom_feature,
            atom_cond_decoder,
            token_decoder,
            expanded_atom_to_token,
            atom_pair,
            expanded_atom_mask,
            expanded_window_info,
        )
        unit_error = unflatten_batch(unit_error, (batch_size, num_samples))
        return self.preconditioner.combine_update(atom_noised_coords, sigma, unit_error)

    @staticmethod
    def _expand_for_samples(tensor: Tensor | NestedTensor, num_samples: int) -> Tensor | NestedTensor:
        if num_samples == 1:
            return tensor
        return repeat_batch(tensor, num_samples)


class Chai1EdmScheduler(EdmScheduler):
    r"""Place the noise levels at the midpoints of the released Chai-1 time grid."""

    def forward(
        self,
        num_sampling_steps: int = 199,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        max_noise_level: float | None = None,
    ) -> Tensor:
        num_levels = num_sampling_steps + 1
        times = torch.linspace(0, 1, 2 * num_levels + 1, device=device, dtype=dtype)[1::2]
        high = self.max_noise_level if max_noise_level is None else max_noise_level
        return (
            self.sigma_data
            * (times * self.min_noise_level ** (1 / self.rho) + (1 - times) * high ** (1 / self.rho)) ** self.rho
        )


class Chai1CoordinateSampler(CoordinateEdmSampler):
    r"""Reverse-diffusion sampler for Chai-1 coordinate generation."""

    def __init__(
        self,
        *,
        max_noise_level: float,
        min_noise_level: float,
        rho: float,
        churn_rate: float,
        min_churn_noise_level: float,
        noise_scale: float,
        step_scale: float,
        sigma_data: float = 16.0,
        second_order: bool = False,
    ) -> None:
        super().__init__(
            scheduler=Chai1EdmScheduler(
                max_noise_level=max_noise_level,
                min_noise_level=min_noise_level,
                rho=rho,
                sigma_data=sigma_data,
            ),
            churn_rate=churn_rate,
            min_churn_noise_level=min_churn_noise_level,
            noise_scale=noise_scale,
            step_scale=step_scale,
        )
        self.second_order = bool(second_order)

    def sample(
        self,
        denoise: Callable[[Tensor, Tensor], Tensor],
        *,
        reference_positions: Tensor,
        atom_mask: Tensor | None,
        num_samples: int,
        num_sampling_steps: int,
        sample_chunk_size: int | None = None,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        r"""Sample coordinates from a step denoiser that accepts noisy coordinates and noise levels."""
        return self._sample(
            denoise,
            reference_positions=reference_positions,
            atom_mask=atom_mask,
            device=reference_positions.device,
            dtype=reference_positions.dtype,
            num_samples=num_samples,
            num_sampling_steps=num_sampling_steps,
            sample_chunk_size=sample_chunk_size,
            initial_coordinates=None,
            condition_coordinates=None,
            condition_mask=None,
            max_noise_level=None,
            churn_rate=min(self.churn_rate / (num_sampling_steps + 1), math.sqrt(2) - 1),
            noise_scale=self.noise_scale,
            step_scale=self.step_scale,
            generator=generator,
        )

    def _step(
        self,
        denoise: Callable[[Tensor, Tensor], Tensor],
        coordinates: Tensor,
        sigma_prev: Tensor,
        sigma_next: Tensor,
        *,
        coordinate_noise: Tensor,
        churn_rate: float,
        noise_scale: float,
        step_scale: float | Tensor,
        **kwargs,
    ) -> Tensor:
        r"""Apply Chai-1 churn and the correction evaluated at the Euler prediction."""
        active = (sigma_prev >= self.min_churn_noise_level) & (sigma_prev <= self.scheduler.max_noise_level)
        sigma_hat = sigma_prev * (1 + active.to(sigma_prev.dtype) * churn_rate)
        noise_std = (sigma_hat.square() - sigma_prev.square()).clamp_min(1e-6).sqrt()
        noisy = coordinates + (noise_scale * coordinate_noise) * noise_std
        shape = coordinates.shape[:-2]
        derivative = (noisy - denoise(noisy, sigma_hat.expand(shape))) / sigma_hat
        step = step_scale * (sigma_next - sigma_hat)
        prediction = noisy + step * derivative
        if self.second_order:
            correction = (prediction - denoise(prediction, sigma_next.expand(shape))) / sigma_next
            prediction = prediction + step * ((correction + derivative) / 2)
        return prediction


class Chai1InputEmbeddings(nn.Module):
    r"""Project Chai-1 raw features and run the token/atom input encoder."""

    def __init__(self, config: Chai1Config, *, backend: str = "auto") -> None:
        super().__init__()
        self.config = config
        self.backend = resolve_config_backend(backend)
        self.windowing = LocalAtomWindowing(
            config.input_embeddings.num_query_atoms, config.input_embeddings.num_key_atoms
        )
        self.atom_conditioner = Chai1AtomConditioner(config, backend=backend)
        self.atom_pair_encoder = Chai1AtomPairEncoder(config, backend=backend)
        self.atom_pair_bias_projection = Chai1AtomPairBiasProjection(
            input_size=config.input_embeddings.atom_pair_hidden_size,
            num_blocks=config.input_embeddings.num_atom_encoder_blocks,
            num_attention_heads=config.input_embeddings.num_atom_encoder_attention_heads,
            backend=backend,
        )
        self.atom_encoder = Chai1AtomEncoder(config, backend=backend)

    def forward(self, inputs: Chai1Input) -> Chai1EmbeddedFeatures:
        atom_repr = self.atom_conditioner(inputs)
        atom_pair_repr = self.atom_pair_encoder(inputs)
        atom_single_init, atom_single_structure = _split_last(atom_repr, 2)
        atom_pair_init, atom_pair_structure = _split_last(atom_pair_repr, 2)
        window_info = self.windowing.window_info(inputs.atom_mask)
        window_info.attention_mask = window_info.values(inputs.atom_pair_mask)
        (
            token_single_trunk,
            token_single_structure_out,
            token_pair_trunk,
            token_pair_structure,
        ) = self.atom_encoder(
            inputs,
            atom_single_init,
            atom_pair_init,
            window_info,
            inputs.atom_mask,
            inputs.atom_to_token,
            self.atom_pair_bias_projection,
        )
        return Chai1EmbeddedFeatures(
            single_initial=token_single_trunk,
            pair_initial=token_pair_trunk,
            single_structure=token_single_structure_out,
            pair_structure=token_pair_structure,
            atom_structure=atom_single_structure,
            atom_pair_structure=atom_pair_structure,
        )


class Chai1AtomConditioner(nn.Module):
    r"""Project raw reference atom features into the input atom representation."""

    def __init__(self, config: Chai1Config, *, backend: str = "auto") -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.atom_projection = nn.Linear(config.atom_feature_size, 2 * config.input_embeddings.atom_hidden_size)

    def forward(self, inputs: Chai1Input) -> Tensor | NestedTensor:
        device = self.atom_projection.weight.device
        atom_name_one_hot = inputs.atom_name_features.to(device=device)
        atom_charge = inputs.reference_charges.to(device=device)
        if atom_charge.shape[-1] != 1:
            atom_charge = atom_charge.unsqueeze(-1)
        atom_element_one_hot = inputs.reference_elements.to(device=device)
        atom_mask_value = inputs.reference_mask.to(device=device)
        if atom_mask_value.shape[-1] != 1:
            atom_mask_value = atom_mask_value.unsqueeze(-1)
        atom_pos = inputs.reference_positions.to(device=device) * 0.1
        features = torch.cat(
            (atom_name_one_hot, atom_charge, atom_element_one_hot, atom_mask_value, atom_pos),
            dim=-1,
        )
        return self.atom_projection(features)


class Chai1AtomPairEncoder(nn.Module):
    r"""Project raw blocked atom-pair features into the input atom-pair representation."""

    def __init__(self, config: Chai1Config, *, backend: str = "auto") -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.num_atom_pair_distance_bins = config.num_atom_pair_distance_bins
        self.atom_pair_projection = nn.Linear(
            config.atom_pair_input_size, 2 * config.input_embeddings.atom_pair_hidden_size
        )

    def forward(self, inputs: Chai1Input) -> Tensor | NestedTensor:
        device = self.atom_pair_projection.weight.device
        inverse = inputs.atom_pair_inverse_squared_distance.to(device=device)
        features = torch.stack((inverse, inputs.atom_pair_mask.to(inverse)), dim=-1)
        one_hot = F.one_hot(
            inputs.atom_pair_distance_class.to(device=device).long(),
            num_classes=self.num_atom_pair_distance_bins,
        ).to(dtype=features.dtype)
        return self.atom_pair_projection(torch.cat((one_hot, features), dim=-1))


class Chai1AtomPairBiasProjection(nn.Module):
    r"""Normalize blocked pair features and project shared per-layer attention-bias weights."""

    def __init__(
        self, input_size: int = 16, num_blocks: int = 3, num_attention_heads: int = 4, *, backend: str = "auto"
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.norm = LayerNorm(input_size, backend=backend)
        self.weights = nn.Parameter(torch.empty(num_blocks, num_attention_heads, input_size))
        self.num_blocks = num_blocks
        self.num_attention_heads = num_attention_heads

    def forward(self, feats: Tensor | NestedTensor) -> Tensor | NestedTensor:
        normed = self.norm(feats)
        weights = self.weights.reshape(-1, self.weights.shape[-1])
        return F.linear(normed, weights)


class Chai1TokenFeatureEmbedding(nn.Module):
    r"""Project raw token and token-pair feature tensors."""

    def __init__(self, config: Chai1Config, *, backend: str = "auto") -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.token_projection = nn.Linear(config.token_input_size, config.single_size)
        self.token_distance_restraint = Chai1RadialRestraintEmbedding(
            width=config.token_distance_restraint_width,
            min_radius=config.token_distance_restraint_min,
            max_radius=config.token_distance_restraint_max,
            num_radii=config.restraint_radii,
            backend=backend,
        )
        self.token_pair_pocket_restraint = Chai1RadialRestraintEmbedding(
            width=config.pocket_restraint_width,
            min_radius=config.pocket_restraint_min,
            max_radius=config.pocket_restraint_max,
            num_radii=config.restraint_radii,
            backend=backend,
        )
        self.token_pair_projection = nn.Linear(config.token_pair_input_size, 2 * config.pair_size)
        self.token_bond_projection = nn.Linear(1, 2 * config.pair_size, bias=False)

    def forward(self, inputs: Chai1Input) -> tuple[Tensor | NestedTensor, Tensor | NestedTensor]:
        device = self.token_projection.weight.device
        token_fields = (
            inputs.chain_crop_mask,
            inputs.esm_embeddings,
            inputs.distillation_features,
            inputs.deletion_mean,
            inputs.msa_profile,
            inputs.missing_chain_contact,
            inputs.residue_type,
            inputs.b_factor_features,
            inputs.token_plddt_features,
        )
        token_features = torch.cat(
            tuple(value.to(device=device) for value in token_fields),
            dim=-1,
        )
        token_repr = self.token_projection(token_features)
        distance = self.token_distance_restraint(inputs.distance_restraint)
        pocket = self.token_pair_pocket_restraint(inputs.pocket_restraint)
        pair_fields = (
            inputs.docking_features,
            inputs.relative_chain_features,
            inputs.relative_entity_features,
            inputs.relative_sequence_features,
            inputs.relative_token_features,
            distance,
            pocket,
        )
        token_pair_features = torch.cat(
            tuple(value.to(device=device) if index < 5 else value for index, value in enumerate(pair_fields)),
            dim=-1,
        )
        token_pair_repr = self.token_pair_projection(token_pair_features)
        if inputs.token_bonds is not None:
            bonds = inputs.token_bonds.to(device=device, dtype=token_pair_repr.dtype)
            if bonds.ndim == token_pair_repr.ndim - 1:
                bonds = bonds.unsqueeze(-1)
            token_pair_repr = token_pair_repr + self.token_bond_projection(bonds)
        return token_repr, token_pair_repr


class Chai1RadialRestraintEmbedding(nn.Module):
    r"""Encode distance restraints as validity-masked radial-basis features."""

    centers: Tensor
    squared_cutoff: Tensor

    def __init__(
        self,
        *,
        width: float,
        min_radius: float,
        max_radius: float,
        num_radii: int,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.width = width
        self._radii = (float(min_radius), float(max_radius), int(num_radii))
        device = torch.get_default_device()
        if device.type == "meta":
            device = torch.device("cpu")
        self.register_buffer(
            "centers",
            torch.linspace(min_radius, max_radius, num_radii, device=device),
            persistent=False,
        )
        self.register_buffer("squared_cutoff", torch.tensor(16.0, device=device), persistent=False)

    def forward(self, distances: Tensor | NestedTensor) -> Tensor | NestedTensor:
        if isinstance(distances, NestedTensor):
            values = distances.values()
            out = self._forward_dense(values)
            return distances.packed_with_static_tail(out)
        return self._forward_dense(distances)

    def _forward_dense(self, distances: Tensor) -> Tensor:
        missing = distances == -1
        safe = torch.where(missing, torch.zeros_like(distances), distances).squeeze(-1)
        centers = self.centers.to(device=safe.device, dtype=safe.dtype)
        squared = ((centers - safe.unsqueeze(-1)) / self.width).square()
        admitted = squared < self.squared_cutoff.to(device=safe.device, dtype=safe.dtype)
        rbf = gaussian_radial_basis(safe, centers, self.width) * admitted.to(dtype=safe.dtype)
        valid = missing.to(dtype=rbf.dtype)
        return torch.cat([rbf * (1.0 - valid), valid], dim=-1)


class Chai1AtomEncoder(nn.Module):
    r"""Encode token and local atom features into initial trunk and structure representations."""

    def __init__(self, config: Chai1Config, *, backend: str = "auto") -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.token_embedding = Chai1TokenFeatureEmbedding(config, backend=backend)
        self.local_atom_encoder = Chai1LocalAtomEncoder(
            single_size=config.single_size,
            atom_hidden_size=config.input_embeddings.atom_hidden_size,
            atom_pair_hidden_size=config.input_embeddings.atom_pair_hidden_size,
            num_attention_heads=config.input_embeddings.num_atom_encoder_attention_heads,
            num_blocks=config.input_embeddings.num_atom_encoder_blocks,
            num_query_atoms=config.input_embeddings.num_query_atoms,
            num_key_atoms=config.input_embeddings.num_key_atoms,
            expansion=2,
            eps=1e-5,
            attention_eps=0.1,
            backend=backend,
        )
        self.single_trunk_projection = nn.Linear(2 * config.single_size, config.single_size, bias=False)
        self.single_structure_projection = nn.Linear(2 * config.single_size, config.single_size, bias=False)
        self.single_to_pair_outer_sum_projection = nn.Linear(config.single_size, 2 * config.pair_size, bias=False)
        self.pair_trunk_projection = nn.Linear(config.pair_size, config.pair_size, bias=False)

    def forward(
        self,
        inputs: Chai1Input,
        atom_single_input_feats: Tensor | NestedTensor,
        atom_pair_input_feats: Tensor | NestedTensor,
        window_info: LocalAtomWindowInfo,
        atom_single_mask: Tensor | NestedTensor,
        atom_token_indices: Tensor | NestedTensor,
        pair_bias_projection: Chai1AtomPairBiasProjection,
    ) -> tuple[Tensor | NestedTensor, Tensor | NestedTensor, Tensor | NestedTensor, Tensor | NestedTensor]:
        token_single_input_feats, token_pair_repr = self.token_embedding(inputs)
        token_pair_input_feats, token_pair_structure = token_pair_repr.chunk(2, dim=-1)
        pooled = self.local_atom_encoder(
            atom_single_input_feats,
            atom_pair_input_feats,
            window_info,
            atom_single_mask,
            atom_token_indices,
            token_reference=token_single_input_feats,
            pair_bias_projection=pair_bias_projection,
        )
        token_single = torch.cat((pooled, token_single_input_feats), dim=-1)
        token_single_trunk = self.single_trunk_projection(token_single)
        token_single_structure = self.single_structure_projection(token_single)
        outer = self.single_to_pair_outer_sum_projection(token_single_trunk)
        outer_left, outer_right = outer.chunk(2, dim=-1)
        pair_outer = outer_left.unsqueeze(-2) + outer_right.unsqueeze(-3)
        token_pair_trunk = self.pair_trunk_projection(token_pair_input_feats + pair_outer)
        return token_single_trunk, token_single_structure, token_pair_trunk, token_pair_structure


class Chai1LocalAtomEncoder(nn.Module):
    r"""Encode local atom features into token representations with scatter pooling."""

    def __init__(
        self,
        *,
        single_size: int = 384,
        atom_hidden_size: int = 128,
        atom_pair_hidden_size: int = 16,
        num_attention_heads: int = 4,
        num_blocks: int = 3,
        num_query_atoms: int = 32,
        num_key_atoms: int = 128,
        expansion: int = 2,
        eps: float = 1e-5,
        attention_eps: float = 0.1,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.eps = eps
        self.atom_conditioning_projection = nn.Linear(atom_hidden_size, atom_hidden_size, bias=False)
        self.condition_norm = LayerNorm(atom_hidden_size, elementwise_affine=False, eps=eps, backend=backend)
        self.pair_update = Chai1AtomPairUpdateBlock(atom_hidden_size, atom_pair_hidden_size, backend=backend)
        self.atom_transformer = Chai1LocalAtomTransformer(
            atom_hidden_size,
            atom_hidden_size,
            num_attention_heads=num_attention_heads,
            eps=attention_eps,
            cond_bias=True,
            gate_bias=True,
            num_blocks=num_blocks,
            atom_pair_hidden_size=atom_pair_hidden_size,
            expansion=expansion,
            backend=backend,
            owns_pair_bias=False,
        )
        self.token_projection = nn.Linear(atom_hidden_size, single_size, bias=False)
        self.atom_to_token_mean = AtomToTokenMean(backend=backend)

    def forward(
        self,
        atom_single_input_feats: Tensor | NestedTensor,
        block_atom_pair_feat: Tensor | NestedTensor,
        window_info: LocalAtomWindowInfo,
        atom_single_mask: Tensor | NestedTensor,
        atom_token_indices: Tensor | NestedTensor,
        *,
        token_reference: Tensor | NestedTensor | None = None,
        pair_bias_projection: Chai1AtomPairBiasProjection | None = None,
    ) -> Tensor | NestedTensor:
        x = _linear(self.atom_conditioning_projection, atom_single_input_feats)
        cond = self.condition_norm(x)
        cond_h, cond_w = _atom_windows(cond, window_info)
        pair = self.pair_update(block_atom_pair_feat, cond_h, cond_w)
        pair_bias = pair_bias_projection(pair) if pair_bias_projection is not None else None
        if pair_bias is not None:
            feat = self.atom_transformer(
                x, cond, atom_mask=atom_single_mask, window_info=window_info, pair_bias=pair_bias
            )
        else:
            feat = self.atom_transformer(x, cond, pair, atom_single_mask, window_info)
        atom_single = F.relu(_linear(self.token_projection, feat))
        if token_reference is None:
            token_reference = x
        return self.atom_to_token_mean(
            atom_single,
            atom_token_indices,
            token_reference,
            atom_single_mask,
        )


class Chai1LocalAtomTransformer(nn.Module):
    r"""Stack local atom attention layers under a blocked pair-bias projection."""

    _gradient_checkpointing_func: Callable[..., Any]

    def __init__(
        self,
        hidden_size: int,
        conditioning_size: int,
        *,
        num_attention_heads: int = 4,
        eps: float = 0.1,
        cond_bias: bool = True,
        gate_bias: bool = True,
        num_blocks: int = 3,
        atom_pair_hidden_size: int = 16,
        expansion: int = 2,
        owns_pair_bias: bool = True,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.gradient_checkpointing = False
        self.pair_bias_projection = (
            Chai1AtomPairBiasProjection(
                atom_pair_hidden_size,
                num_blocks,
                num_attention_heads,
                backend=backend,
            )
            if owns_pair_bias
            else None
        )
        self.local_attention = LocalAtomAttention(
            num_blocks=num_blocks,
            num_attention_heads=num_attention_heads,
            hidden_size=hidden_size,
            conditioning_size=conditioning_size,
            block=partial(  # type: ignore[arg-type]
                Chai1AtomTransformerBlock,
                eps=eps,
                cond_bias=cond_bias,
                gate_bias=gate_bias,
                expansion=expansion,
                backend=backend,
            ),
            backend=backend,
        )

    def forward(
        self,
        feat: Tensor | NestedTensor,
        cond: Tensor | NestedTensor,
        pair_feat: Tensor | NestedTensor | None = None,
        atom_mask: Tensor | NestedTensor | None = None,
        window_info: LocalAtomWindowInfo | None = None,
        *,
        pair_bias: Tensor | NestedTensor | None = None,
    ) -> Tensor | NestedTensor:
        if pair_bias is None:
            if self.pair_bias_projection is None or pair_feat is None:
                raise ValueError("local atom transformer requires pair features or a prepared pair bias")
            pair_bias = self.pair_bias_projection(pair_feat)
        if atom_mask is None or window_info is None:
            raise ValueError("local atom transformer requires atom_mask and window_info")
        mask = window_info.pack_like(pair_bias, window_info.attention_mask)
        pair_bias = pair_bias.masked_fill(~mask.unsqueeze(-1), -1e4)
        return self.local_attention(feat, cond, pair_bias, atom_mask, window_info)


class Chai1AtomTransformerBlock(nn.Module):
    r"""One released local atom transformer layer with parallel attention and transition residuals."""

    def __init__(
        self,
        hidden_size: int,
        conditioning_size: int,
        num_attention_heads: int,
        *,
        eps: float = 0.1,
        cond_bias: bool = True,
        gate_bias: bool = True,
        expansion: int = 2,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.attention = Chai1WindowedAttention(
            hidden_size,
            conditioning_size,
            num_attention_heads=num_attention_heads,
            eps=eps,
            gate_bias=gate_bias,
            backend=backend,
        )
        self.transition = Chai1ConditionedTransition(
            hidden_size,
            conditioning_size,
            cond_bias=cond_bias,
            eps=eps,
            expansion=expansion,
            backend=backend,
        )

    def forward(
        self,
        hidden: Tensor,
        conditioning: Tensor,
        bias: Tensor,
        attention_mask: Tensor | None = None,
        to_keys: Callable[[Tensor], Tensor] | None = None,
    ) -> Tensor:
        attention = self.attention(hidden, conditioning, bias, attention_mask=attention_mask, to_keys=to_keys)
        transition = self.transition(hidden, conditioning)
        return hidden + attention + transition


class Chai1WindowedAttention(nn.Module):
    r"""Conditioning-modulated local attention with a pair-derived additive bias."""

    def __init__(
        self,
        hidden_size: int,
        conditioning_size: int,
        *,
        num_attention_heads: int = 4,
        eps: float = 0.1,
        gate_bias: bool = True,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.eps = eps
        self.num_attention_heads = num_attention_heads
        self.head_size = hidden_size // num_attention_heads
        self.input_norm = LayerNorm(hidden_size, elementwise_affine=False, eps=eps, backend=backend)
        self.modulation = Chai1AdaptiveModulation(hidden_size, conditioning_size, backend=backend)
        self.qkv_weight = nn.Parameter(torch.empty(3, num_attention_heads, self.head_size, hidden_size))
        self.query_bias = nn.Parameter(torch.zeros(num_attention_heads, self.head_size))
        self.gate_projection = nn.Linear(conditioning_size, hidden_size, bias=gate_bias)

    def forward(
        self,
        feat: Tensor,
        cond: Tensor,
        attn_bias: Tensor,
        *,
        attention_mask: Tensor | None = None,
        to_keys: Callable[[Tensor], Tensor] | None = None,
    ) -> Tensor:
        x = self.input_norm(feat)
        x_mod = self.modulation(x, cond)
        q = self._project(x_mod, 0) + self.query_bias
        key_source = to_keys(x_mod) if to_keys is not None else x_mod
        k = self._project(key_source, 1)
        v = self._project(key_source, 2)
        q = q.transpose(-2, -3)
        k = k.transpose(-2, -3)
        v = v.transpose(-2, -3)
        bias = attn_bias.movedim(-1, -3)
        out = cast(
            Tensor,
            projected_attention(
                q,
                k,
                v,
                biases=(bias,),
                attention_mask=attention_mask,
                scale=self.head_size**-0.5,
                backend=self.backend,
            ),
        )
        out = out.transpose(-2, -3).flatten(-2)
        gate = torch.sigmoid(self.gate_projection(cond))
        return out * gate

    def _project(self, x: Tensor, chunk: int) -> Tensor:
        # The released checkpoint stores Q/K/V as one packed parameter rather than three Linear modules.
        weight = self.qkv_weight[chunk].reshape(self.num_attention_heads * self.head_size, x.shape[-1])
        return F.linear(x, weight).unflatten(-1, (self.num_attention_heads, self.head_size))


class Chai1ConditionedTransition(nn.Module):
    r"""Conditioning-modulated SwiGLU transition returning an additive update."""

    def __init__(
        self,
        hidden_size: int,
        conditioning_size: int,
        *,
        cond_bias: bool = True,
        eps: float = 1e-5,
        expansion: int = 2,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.eps = eps
        self.input_norm = LayerNorm(hidden_size, elementwise_affine=False, eps=eps, backend=backend)
        self.modulation = Chai1AdaptiveModulation(hidden_size, conditioning_size, backend=backend)
        self.feed_forward = SwiGluFeedForward(hidden_size, expansion * hidden_size, backend=backend)
        self.conditioning_gate_projection = nn.Linear(conditioning_size, hidden_size, bias=cond_bias)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        x_norm = self.input_norm(x)
        x_mod = self.modulation(x_norm, cond)
        y = self.feed_forward(x_mod)
        gate = torch.sigmoid(self.conditioning_gate_projection(cond))
        return y * gate


class Chai1AdaptiveModulation(nn.Module):
    r"""Apply adaptive scale-and-shift modulation from a conditioning vector."""

    def __init__(self, hidden_size: int, conditioning_size: int, backend: str = "auto") -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.projection = nn.Linear(conditioning_size, 2 * hidden_size, bias=False)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        scale, shift = self.projection(cond).chunk(2, dim=-1)
        return x * (scale + 1.0) + shift


class Chai1AtomPairUpdateBlock(nn.Module):
    r"""Update atom-pair features with conditioning outer sums and a feed-forward update."""

    def __init__(self, atom_hidden_size: int = 128, atom_pair_hidden_size: int = 16, backend: str = "auto") -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.left_projection = nn.Linear(atom_hidden_size, atom_pair_hidden_size, bias=False)
        self.right_projection = nn.Linear(atom_hidden_size, atom_pair_hidden_size, bias=False)
        self.mlp_input_projection = nn.Linear(atom_pair_hidden_size, atom_pair_hidden_size, bias=False)
        self.mlp_output_projection = nn.Linear(atom_pair_hidden_size, atom_pair_hidden_size, bias=False)

    def forward(
        self,
        pair_feat: Tensor | NestedTensor,
        cond_h: Tensor | NestedTensor,
        cond_w: Tensor | NestedTensor,
    ) -> Tensor | NestedTensor:
        nested = isinstance(pair_feat, NestedTensor)
        if nested:
            if not isinstance(cond_h, NestedTensor) or not isinstance(cond_w, NestedTensor):
                raise ValueError("nested atom-pair update requires nested conditioning windows")
            pair_values = pair_feat.values()
            h_in = cond_h.values()
            w_in = cond_w.values()
        else:
            if isinstance(cond_h, NestedTensor) or isinstance(cond_w, NestedTensor):
                raise ValueError("dense atom-pair update requires dense conditioning windows")
            pair_values = pair_feat
            h_in = cond_h
            w_in = cond_w
        h = self.left_projection(F.relu(h_in))
        w = self.right_projection(F.relu(w_in))
        conditioned = pair_values + h.unsqueeze(-2) + w.unsqueeze(-3)
        hidden = F.relu(self.mlp_input_projection(conditioned))
        output = conditioned + self.mlp_output_projection(hidden)
        return cast(NestedTensor, pair_feat).packed_like(output) if nested else output


class Chai1TemplateEmbedder(nn.Module):
    r"""Embed Chai-1 templates and update the trunk pair representation."""

    _gradient_checkpointing_func: Callable[..., Any]

    def __init__(
        self,
        *,
        pair_size: int = 256,
        hidden_size: int = 64,
        num_blocks: int = 2,
        num_distogram_bins: int = 39,
        num_classes: int = len(TOKENS),
        residue_embedding_size: int = 32,
        triangle_multiplication_hidden_size: int = 64,
        triangle_attention_head_size: int = 32,
        num_triangle_attention_heads: int = 4,
        expansion: int = 2,
        eps: float = 1e-5,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.gradient_checkpointing = False
        self.template_residue_type = Chai1TemplateResidueTypeEmbedding(
            num_classes,
            residue_embedding_size,
            backend=backend,
        )
        self.template_projection = nn.Linear(num_distogram_bins + 2 + residue_embedding_size + 3, hidden_size)
        self.pair_norm = LayerNorm(pair_size, eps=eps, backend=backend)
        self.pair_projection = nn.Linear(pair_size, hidden_size, bias=False)
        self.blocks = nn.ModuleList(
            [
                Chai1TemplatePairformerBlock(
                    hidden_size,
                    eps=eps,
                    triangle_multiplication_hidden_size=triangle_multiplication_hidden_size,
                    triangle_attention_head_size=triangle_attention_head_size,
                    num_triangle_attention_heads=num_triangle_attention_heads,
                    expansion=expansion,
                    backend=backend,
                )
                for _ in range(num_blocks)
            ]
        )
        self.template_norm = LayerNorm(hidden_size, eps=eps, backend=backend)
        self.output_projection = nn.Linear(hidden_size, pair_size, bias=False)

    def forward(
        self,
        pair: Tensor | NestedTensor,
        template_feats: Tensor | NestedTensor,
        template_mask: Tensor | NestedTensor,
        pair_mask: Tensor | NestedTensor,
    ) -> Tensor | NestedTensor:
        if template_feats.shape[-4] == 0:
            return pair
        pair_in = self.pair_projection(self.pair_norm(pair))
        active_mask = template_mask.bool() & pair_mask.bool().unsqueeze(1)
        z = pair_in.unsqueeze(1) + template_feats
        checkpoint = (
            self._gradient_checkpointing_func
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled()
            else None
        )
        for block in self.blocks:
            z = checkpoint(block.__call__, z, active_mask) if checkpoint is not None else block(z, mask=active_mask)
        z = self.template_norm(z)
        z = z * active_mask.unsqueeze(-1).to(dtype=z.dtype)
        z = z.sum(dim=1)
        active = template_mask.bool().any(dim=(-2, -1))
        batch_size = int(z.shape[0])
        denominator = active.to(dtype=z.dtype).sum(dim=1).clamp(min=1.0).view(batch_size, 1, 1, 1)
        return pair + self.output_projection(F.relu(z / denominator))

    def embed(
        self,
        template_distogram: Tensor | NestedTensor,
        template_mask: Tensor | NestedTensor,
        template_residue_type: Tensor | NestedTensor,
        template_unit_vector: Tensor | NestedTensor,
    ) -> Tensor | NestedTensor:
        device = self.template_projection.weight.device
        residue = self.template_residue_type(template_residue_type).to(device=device)
        features = torch.cat(
            (
                template_distogram.to(device=device),
                template_mask.to(device=device),
                residue,
                template_unit_vector.to(device=device),
            ),
            dim=-1,
        )
        return self.template_projection(features)


class Chai1TemplateResidueTypeEmbedding(nn.Module):
    r"""Embed template residue types and sum pairwise residue-type embeddings."""

    def __init__(self, num_classes: int = len(TOKENS), residue_embedding_size: int = 32, backend: str = "auto") -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.embedding = nn.Embedding(num_classes, residue_embedding_size)

    def forward(self, residue_types: Tensor | NestedTensor) -> Tensor | NestedTensor:
        base = self.embedding(residue_types.long())
        if base.dim() < 3:
            raise ValueError("template residue types must have at least (T, N) axes")
        return base.unsqueeze(-2) + base.unsqueeze(-3)


class Chai1TemplatePairformerBlock(nn.Module):
    r"""Apply one template pairformer block with triangle updates and a transition."""

    def __init__(
        self,
        pair_size: int = 64,
        eps: float = 1e-5,
        triangle_multiplication_hidden_size: int = 64,
        triangle_attention_head_size: int = 32,
        num_triangle_attention_heads: int = 4,
        expansion: int = 2,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.triangle_multiplication = Chai1TriangleMultiplication(
            pair_size,
            hidden_size=triangle_multiplication_hidden_size,
            backend=backend,
        )
        self.triangle_attention = Chai1TriangleAttentionPair(
            pair_size,
            num_attention_heads=num_triangle_attention_heads,
            head_size=triangle_attention_head_size,
            eps=eps,
            backend=backend,
        )
        self.pair_transition = Transition(pair_size, expansion=expansion, backend=backend)

    def forward(self, z: Tensor, mask: Tensor | None = None) -> Tensor:
        update = self.triangle_multiplication(z, mask) + self.triangle_attention(z, mask) + self.pair_transition(z)
        return z + update


class Chai1MsaTrunk(nn.Module):
    r"""Chai-1 MSA encoder with pair-weighted averaging, outer-product mean, and pair updates."""

    _gradient_checkpointing_func: Callable[..., Any]

    def __init__(
        self,
        *,
        single_size: int = 384,
        pair_size: int = 256,
        msa_size: int = 64,
        msa_input_size: int = len(TOKENS) + 9,
        eps: float = 1e-5,
        num_stages: int = 4,
        num_triangle_attention_heads: int = 4,
        num_msa_attention_heads: int = 8,
        msa_attention_head_size: int = 32,
        triangle_multiplication_hidden_size: int = 256,
        triangle_attention_head_size: int = 64,
        expansion: int = 2,
        msa_expansion: int = 4,
        outer_product_eps: float = 0.1,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.gradient_checkpointing = False
        self.num_stages = num_stages
        self.msa_projection = nn.Linear(msa_input_size, msa_size)
        self.single_projection = nn.Linear(single_size, msa_size, bias=False)
        self.outer_product_mean = nn.ModuleList(
            [
                Chai1OuterProductMean(
                    msa_size=msa_size,
                    pair_size=pair_size,
                    num_attention_heads=num_msa_attention_heads,
                    eps=eps,
                    output_eps=outer_product_eps,
                    backend=backend,
                )
                for _ in range(num_stages)
            ]
        )
        self.msa_transitions = nn.ModuleList(
            [Transition(msa_size, expansion=msa_expansion, backend=backend) for _ in range(max(num_stages - 1, 0))]
        )
        self.msa_pair_weighted_averaging = nn.ModuleList(
            [
                Chai1MsaPairWeightedAveraging(
                    msa_size=msa_size,
                    pair_size=pair_size,
                    num_attention_heads=num_msa_attention_heads,
                    head_size=msa_attention_head_size,
                    eps=eps,
                    backend=backend,
                )
                for _ in range(max(num_stages - 1, 0))
            ]
        )
        self.triangle_multiplications = nn.ModuleList(
            [
                Chai1TriangleMultiplication(
                    pair_size,
                    hidden_size=triangle_multiplication_hidden_size,
                    backend=backend,
                )
                for _ in range(num_stages)
            ]
        )
        self.pair_transitions = nn.ModuleList(
            [Transition(pair_size, expansion=msa_expansion, backend=backend) for _ in range(num_stages)]
        )
        self.triangle_attentions = nn.ModuleList(
            [
                Chai1TriangleAttentionPair(
                    pair_size,
                    num_attention_heads=num_triangle_attention_heads,
                    head_size=triangle_attention_head_size,
                    eps=eps,
                    backend=backend,
                )
                for _ in range(num_stages)
            ]
        )

    def forward(
        self,
        msa: Tensor | NestedTensor,
        pair: Tensor | NestedTensor,
        single: Tensor | NestedTensor,
        msa_mask: Tensor | NestedTensor | None = None,
        pair_mask: Tensor | NestedTensor | None = None,
    ) -> tuple[Tensor | NestedTensor, Tensor | NestedTensor]:
        projected_single = self.single_projection(single)
        msa = msa + projected_single.unsqueeze(-3)
        checkpoint = (
            self._gradient_checkpointing_func
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled()
            else None
        )
        for stage in range(self.num_stages):
            if checkpoint is None:
                msa, pair = self._stage(stage, msa, pair, msa_mask, pair_mask)
            else:
                msa, pair = checkpoint(self._stage, stage, msa, pair, msa_mask, pair_mask)
        return msa, pair

    def embed(self, inputs: Chai1Input) -> Tensor | NestedTensor:
        device = self.msa_projection.weight.device
        features = torch.cat(
            tuple(
                value.to(device=device)
                for value in (
                    inputs.msa_paired,
                    inputs.msa_source_features,
                    inputs.deletion_value,
                    inputs.has_deletion,
                    inputs.msa_one_hot,
                )
            ),
            dim=-1,
        )
        return self.msa_projection(features)

    def _stage(
        self,
        stage: int,
        msa: Tensor,
        pair: Tensor,
        msa_mask: Tensor | None,
        pair_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        pair = pair + self.outer_product_mean[stage](msa, mask=msa_mask)
        old_msa = msa
        updates = []
        if stage < len(self.msa_transitions):
            updates.append(self.msa_transitions[stage](old_msa))
        if stage < len(self.msa_pair_weighted_averaging):
            updates.append(
                self.msa_pair_weighted_averaging[stage](
                    old_msa,
                    pair,
                    msa_mask=msa_mask,
                    pair_mask=pair_mask,
                )
            )
        if updates:
            msa = old_msa
            for update in updates:
                msa = msa + update
        old_pair = pair
        pair = old_pair + self.triangle_multiplications[stage](old_pair, pair_mask=pair_mask)
        pair = pair + self.pair_transitions[stage](old_pair)
        pair = pair + self.triangle_attentions[stage](pair, pair_mask=pair_mask)
        return msa, pair


class Chai1MsaPairWeightedAveraging(MsaPairWeightedAveraging):
    r"""Pair-conditioned MSA averaging with row/token masking and nested support."""

    def __init__(
        self,
        *,
        msa_size: int = 64,
        pair_size: int = 256,
        num_attention_heads: int = 8,
        head_size: int = 32,
        eps: float = 1e-5,
        backend: str = "auto",
    ) -> None:
        super().__init__(
            msa_size=msa_size,
            pair_size=pair_size,
            num_attention_heads=num_attention_heads,
            head_size=head_size,
            mask_mode="replace",
            mask_value=-10000.0,
            backend=backend,
        )
        self.msa_norm = LayerNorm(msa_size, eps=eps, backend=backend)
        self.pair_norm = LayerNorm(pair_size, eps=eps, backend=backend)

    def forward(  # type: ignore[override]
        self,
        msa: Tensor | NestedTensor,
        pair: Tensor | NestedTensor,
        msa_mask: Tensor | NestedTensor | None = None,
        pair_mask: Tensor | NestedTensor | None = None,
    ) -> Tensor | NestedTensor:
        # The shared pair-weighted-average operator masks pair logits only. Chai-1 also
        # zeroes projected values at masked MSA rows/tokens, so this path keeps the
        # released row-mask contraction while reusing the backend-dispatched pair norm
        # projection and depth-chunked MSA updates.
        num_attention_heads = int(self.pair_projection.out_features)
        head_size = int(self.value_projection.out_features) // num_attention_heads
        logits = pair_norm_projection(
            pair,
            self.pair_norm.weight,
            self.pair_norm.bias,
            self.pair_projection.weight,
            eps=self.pair_norm.eps,
            output_layout="head_major",
            backend=self.backend,
        )
        if pair_mask is not None:
            logits = logits.masked_fill(~pair_mask.bool().unsqueeze(1), -10000.0)
        with torch.autocast(device_type=logits.device.type, enabled=False):
            weights = torch.softmax(logits, dim=-1).to(dtype=msa.dtype)
        depth = int(msa.shape[-3])
        if depth == 0:
            return torch.zeros_like(msa)
        outputs: list[Tensor | NestedTensor] = []
        for start in range(0, depth, 8192):
            stop = min(start + 8192, depth)
            chunk = msa[..., start:stop, :, :]
            chunk_norm = layer_norm(
                chunk,
                (chunk.shape[-1],),
                self.msa_norm.weight,
                self.msa_norm.bias,
                self.msa_norm.eps,
                backend=self.backend,
            )
            values = self.value_projection(chunk_norm).unflatten(-1, (num_attention_heads, head_size))
            gates = self.gate_projection(chunk_norm).unflatten(-1, (num_attention_heads, head_size))
            if msa_mask is not None:
                values = values.masked_fill(~msa_mask[..., start:stop, :, None, None].bool(), 0.0)
            averaged = torch.einsum("...hij,...sjhd->...sihd", weights, values)
            gated = (averaged * torch.sigmoid(gates)).flatten(-2)
            outputs.append(self.output_projection(gated))
        return torch.cat(outputs, dim=-3)


class Chai1OuterProductMean(nn.Module):
    r"""Project MSA features into pair representations by contracting triples of attention heads."""

    def __init__(
        self,
        *,
        msa_size: int = 64,
        pair_size: int = 256,
        num_attention_heads: int = 8,
        eps: float = 1e-5,
        output_eps: float = 0.1,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.eps = eps
        self.weight_ab = nn.Parameter(torch.empty(2, num_attention_heads, num_attention_heads, msa_size))
        self.output_size = num_attention_heads * num_attention_heads * num_attention_heads
        self.output_norm = LayerNorm(self.output_size, eps=output_eps, backend=backend)
        self.output_projection = nn.Linear(self.output_size, pair_size, bias=True)

    def forward(self, msa: Tensor | NestedTensor, mask: Tensor | NestedTensor | None = None) -> Tensor | NestedTensor:
        # Match the released depth chunking (4096 rows) so large MSA depths do not
        # materialize the full projected outer product at once. The released Chai-1
        # outer-product equation is a head-triple contraction, not the shared mean
        # outer-product operator, so it stays as explicit einsums.
        w0, w1 = self.weight_ab[0], self.weight_ab[1]
        total: Tensor | NestedTensor | None = None
        depth = int(msa.shape[-3])
        spans = (
            ((0, depth),) if depth == 0 else tuple((start, min(start + 4096, depth)) for start in range(0, depth, 4096))
        )
        for start, stop in spans:
            chunk = msa[..., start:stop, :, :]
            x = layer_norm(chunk, (chunk.shape[-1],), None, None, self.eps, backend=self.backend)
            if mask is not None:
                x = x.masked_fill(~mask[..., start:stop, :, None].bool(), 0.0)
            proj0 = torch.einsum("abc,...mnc->...mnab", w0, x)
            proj1 = torch.einsum("abc,...mnc->...mnab", w1, x)
            contrib = torch.einsum("...mnpq,...mkps->...nkpqs", proj0, proj1).flatten(-3)
            total = contrib if total is None else total + contrib
        assert total is not None
        return self.output_projection(self.output_norm(total))


class Chai1PairformerStack(nn.Module):
    r"""Homogeneous stack of Chai-1 pairformer blocks."""

    _gradient_checkpointing_func: Callable[..., Any]

    def __init__(
        self,
        *,
        num_blocks: int = 48,
        single_size: int = 384,
        pair_size: int = 256,
        eps: float = 1e-5,
        num_triangle_attention_heads: int = 8,
        triangle_attention_head_size: int = 64,
        triangle_multiplication_hidden_size: int = 256,
        num_pair_attention_heads: int = 16,
        pair_attention_head_size: int = 24,
        expansion: int = 2,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.gradient_checkpointing = False
        self.num_blocks = num_blocks
        self.blocks = nn.ModuleList(
            [
                Chai1PairformerBlock(
                    single_size=single_size,
                    pair_size=pair_size,
                    eps=eps,
                    num_triangle_attention_heads=num_triangle_attention_heads,
                    triangle_attention_head_size=triangle_attention_head_size,
                    triangle_multiplication_hidden_size=triangle_multiplication_hidden_size,
                    num_pair_attention_heads=num_pair_attention_heads,
                    pair_attention_head_size=pair_attention_head_size,
                    expansion=expansion,
                    backend=backend,
                )
                for _ in range(num_blocks)
            ]
        )

    def forward(
        self,
        single: Tensor | NestedTensor,
        pair: Tensor | NestedTensor,
        single_mask: Tensor | NestedTensor | None = None,
        pair_mask: Tensor | NestedTensor | None = None,
    ) -> tuple[Tensor | NestedTensor, Tensor | NestedTensor]:
        if not (self.gradient_checkpointing and self.training and torch.is_grad_enabled()):
            for block in self.blocks:
                single, pair = block(single, pair, single_mask=single_mask, pair_mask=pair_mask)
            return single, pair
        checkpoint = self._gradient_checkpointing_func
        for block in self.blocks:
            single, pair = checkpoint(block.__call__, single, pair, single_mask, pair_mask)
        return single, pair


class Chai1PairformerBlock(nn.Module):
    r"""One Chai-1 pairformer block with parallel residual pair and single updates."""

    def __init__(
        self,
        *,
        single_size: int = 384,
        pair_size: int = 256,
        eps: float = 1e-5,
        num_triangle_attention_heads: int = 8,
        triangle_attention_head_size: int = 64,
        triangle_multiplication_hidden_size: int = 256,
        num_pair_attention_heads: int = 16,
        pair_attention_head_size: int = 24,
        expansion: int = 2,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.triangle_multiplication = Chai1TriangleMultiplication(
            pair_size, hidden_size=triangle_multiplication_hidden_size, backend=backend
        )
        self.triangle_attention = Chai1TriangleAttentionPair(
            pair_size,
            num_attention_heads=num_triangle_attention_heads,
            head_size=triangle_attention_head_size,
            eps=eps,
            backend=backend,
        )
        self.pair_transition = Transition(pair_size, expansion=expansion, backend=backend)
        self.single_transition = Transition(single_size, expansion=expansion, backend=backend)
        self.pair_attention = Chai1PairBiasedAttention(
            single_size,
            pair_size,
            num_attention_heads=num_pair_attention_heads,
            head_size=pair_attention_head_size,
            eps=eps,
            backend=backend,
        )

    def forward(
        self,
        single: Tensor | NestedTensor,
        pair: Tensor | NestedTensor,
        single_mask: Tensor | NestedTensor | None = None,
        pair_mask: Tensor | NestedTensor | None = None,
    ) -> tuple[Tensor | NestedTensor, Tensor | NestedTensor]:
        old_pair, old_single = pair, single
        pair_update = (
            self.triangle_multiplication(old_pair, pair_mask)
            + self.triangle_attention(old_pair, pair_mask)
            + self.pair_transition(old_pair)
        )
        attention_update = self.pair_attention(old_single, old_pair, pair_mask=pair_mask)
        if single_mask is not None:
            attention_update = attention_update * single_mask.to(dtype=attention_update.dtype).unsqueeze(-1)
        single_update = attention_update + self.single_transition(old_single)
        return old_single + single_update, old_pair + pair_update


class Chai1PairBiasedAttention(PairBiasedSelfAttention):
    r"""Pair-biased single attention with a unit gate offset inside the sigmoid gate."""

    def __init__(
        self,
        hidden_size: int = 384,
        pair_size: int = 256,
        num_attention_heads: int = 16,
        head_size: int = 24,
        eps: float = 1e-5,
        backend: str = "auto",
    ) -> None:
        super().__init__(hidden_size, pair_size, num_attention_heads, backend)
        self.backend = resolve_config_backend(backend)
        self.hidden_norm = LayerNorm(hidden_size, eps=eps, backend=backend)
        self.pair_norm = LayerNorm(pair_size, bias=True, eps=eps, backend=backend)
        self.attention = MultiheadAttention(
            Chai1GatedMultiheadAttentionProjection(
                hidden_size,
                num_attention_heads=num_attention_heads,
                head_size=head_size,
            ),
            backend=backend,
        )


class Chai1GatedMultiheadAttentionProjection(GatedMultiheadAttentionProjection):
    r"""Gated head projection that adds one before the sigmoid output gate."""

    def merge(self, output: Tensor, query: Tensor) -> Tensor:
        gate = torch.sigmoid(self.gate_projection(query) + 1.0)
        gate = gate.view(*query.shape[:-1], self.num_attention_heads, self.head_size)
        return self.output_projection((output * gate).reshape(*query.shape[:-1], self.inner_size))


class Chai1TriangleMultiplication(nn.Module):
    r"""Run bidirectional triangle multiplication as two shared directional updates."""

    def __init__(self, pair_size: int = 256, *, hidden_size: int | None = None, backend: str = "auto") -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        width = pair_size if hidden_size is None else hidden_size
        self.outgoing = Chai1TriangleMultiplicationDirection(
            pair_size, hidden_size=width, direction="outgoing", backend=backend
        )
        self.incoming = Chai1TriangleMultiplicationDirection(
            pair_size, hidden_size=width, direction="incoming", backend=backend
        )

    def forward(
        self, pair: Tensor | NestedTensor, pair_mask: Tensor | NestedTensor | None = None
    ) -> Tensor | NestedTensor:
        outgoing = self.outgoing(pair, pair_mask=pair_mask)
        incoming = self.incoming(
            pair,
            pair_mask=None if pair_mask is None else pair_mask.transpose(-1, -2),
        )
        return outgoing + incoming


class Chai1TriangleMultiplicationDirection(TriangleMultiplication):
    r"""Shared triangle multiplication with affine-free output normalization."""

    def __init__(
        self,
        pair_size: int = 256,
        *,
        hidden_size: int | None = None,
        direction: Literal["incoming", "outgoing"] = "outgoing",
        backend: str = "auto",
    ) -> None:
        super().__init__(
            pair_size=pair_size,
            hidden_size=pair_size if hidden_size is None else hidden_size,
            direction=direction,
            projection_bias=False,
            backend=backend,
        )
        self.output_norm = LayerNorm(pair_size, elementwise_affine=False, backend=backend)


class Chai1TriangleAttentionPair(nn.Module):
    r"""Run bidirectional triangle attention as two shared directional updates."""

    def __init__(
        self,
        pair_size: int = 256,
        *,
        num_attention_heads: int = 4,
        head_size: int = 64,
        eps: float = 1e-5,
        backend: str = "auto",
    ) -> None:
        del eps
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.starting_node = Chai1TriangleAttention(
            pair_size,
            head_size=head_size,
            num_attention_heads=num_attention_heads,
            bias_pair_dims=(-3, -2),
            backend=backend,
        )
        self.ending_node = Chai1TriangleAttention(
            pair_size,
            head_size=head_size,
            num_attention_heads=num_attention_heads,
            bias_pair_dims=(-2, -3),
            backend=backend,
        )

    def forward(
        self, pair: Tensor | NestedTensor, pair_mask: Tensor | NestedTensor | None = None
    ) -> Tensor | NestedTensor:
        starting = self.starting_node(pair, pair_mask=pair_mask)
        ending = self.ending_node(
            pair.transpose(-3, -2),
            pair_mask=None if pair_mask is None else pair_mask.transpose(-1, -2),
        )
        return starting + ending


class Chai1TriangleAttention(TriangleAttention):
    r"""Shared triangle attention with affine-free pair normalization."""

    def __init__(
        self,
        pair_size: int = 256,
        *,
        head_size: int = 32,
        num_attention_heads: int = 4,
        bias_pair_dims: tuple[int, int] = (-3, -2),
        backend: str = "auto",
    ) -> None:
        super().__init__(
            pair_size=pair_size,
            head_size=head_size,
            num_attention_heads=num_attention_heads,
            bias_pair_dims=bias_pair_dims,
            backend=backend,
        )
        self.backend = resolve_config_backend(backend)
        self.pair_norm = LayerNorm(pair_size, elementwise_affine=False, backend=backend)


class Chai1DiffusionConditioning(nn.Module):
    r"""Condition Chai-1 token and pair representations on noise levels."""

    def __init__(
        self,
        *,
        single_size: int = 384,
        pair_size: int = 256,
        fourier_embedding_size: int = 256,
        expansion: int = 2,
        eps: float = 1e-5,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.pair_input_norm = LayerNorm(2 * pair_size, eps=eps, backend=backend)
        self.pair_input_projection = nn.Linear(2 * pair_size, pair_size, bias=False)
        self.single_input_norm = LayerNorm(2 * single_size, eps=eps, backend=backend)
        self.single_input_projection = nn.Linear(2 * single_size, single_size, bias=False)
        self.fourier_embedding = FrozenFourierEmbedding(fourier_embedding_size)
        self.fourier_norm = LayerNorm(fourier_embedding_size, eps=eps, backend=backend)
        self.fourier_projection = nn.Linear(fourier_embedding_size, single_size, bias=False)
        self.single_transitions = nn.ModuleList(
            [Transition(single_size, expansion=expansion, backend=backend) for _ in range(2)]
        )
        self.pair_transitions = nn.ModuleList(
            [Transition(pair_size, expansion=expansion, backend=backend) for _ in range(2)]
        )
        self.single_norm = LayerNorm(single_size, eps=eps, backend=backend)
        self.pair_norm = LayerNorm(pair_size, eps=eps, backend=backend)

    def forward(
        self,
        token_single_initial_repr: Tensor | NestedTensor,
        token_pair_initial_repr: Tensor | NestedTensor,
        token_single_trunk_repr: Tensor | NestedTensor,
        token_pair_trunk_repr: Tensor | NestedTensor,
        noise_sigma: Tensor,
    ) -> tuple[Tensor | NestedTensor, Tensor | NestedTensor]:
        pair_features = torch.cat((token_pair_trunk_repr, token_pair_initial_repr), dim=-1)
        pair = _linear(self.pair_input_projection, self.pair_input_norm(pair_features))
        for transition in self.pair_transitions:
            pair = pair + transition(pair)
        single_features = torch.cat((token_single_initial_repr, token_single_trunk_repr), dim=-1)
        single = _linear(self.single_input_projection, self.single_input_norm(single_features))
        batch_size = int(single.shape[0])
        sigma, has_sample = _noise_sigma_2d(noise_sigma, batch_size)
        sigma_clamped = sigma.clamp_min(torch.finfo(sigma.dtype).eps)
        fourier = self.fourier_embedding(torch.log(sigma_clamped) * 0.25)
        fourier = self.fourier_projection(self.fourier_norm(fourier))
        sample_count = int(sigma.shape[1])
        if sample_count == 1 and not has_sample:
            single = single + fourier[:, 0].unsqueeze(1)
        else:
            single = single.unsqueeze(1) + fourier.unsqueeze(2)
        for transition in self.single_transitions:
            single = single + transition(single)
        return self.single_norm(single), self.pair_norm(pair)


class Chai1DiffusionTransformer(nn.Module):
    r"""Run a stack of pair-biased diffusion-transformer layers."""

    _gradient_checkpointing_func: Callable[..., Any]

    def __init__(
        self,
        *,
        num_blocks: int = 16,
        hidden_size: int = 768,
        conditioning_size: int = 384,
        pair_size: int = 256,
        num_attention_heads: int = 16,
        head_size: int = 48,
        expansion: int = 2,
        eps: float = 1e-5,
        attention_eps: float = 0.1,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.gradient_checkpointing = False
        self.blocks = nn.ModuleList(
            [
                Chai1DiffusionBlock(
                    hidden_size=hidden_size,
                    conditioning_size=conditioning_size,
                    pair_size=pair_size,
                    num_attention_heads=num_attention_heads,
                    head_size=head_size,
                    expansion=expansion,
                    eps=eps,
                    attention_eps=attention_eps,
                    backend=backend,
                )
                for _ in range(num_blocks)
            ]
        )

    def forward(
        self,
        token_features: Tensor | NestedTensor,
        conditioning: Tensor | NestedTensor,
        pair: Tensor | NestedTensor,
        mask: Tensor | NestedTensor | None = None,
    ) -> Tensor | NestedTensor:
        for block in self.blocks:
            token_features = block(token_features, conditioning, pair, mask=mask)
        return token_features


class Chai1DiffusionBlock(nn.Module):
    r"""Apply one pair-biased diffusion-transformer layer with an adaptive transition."""

    def __init__(
        self,
        *,
        hidden_size: int = 768,
        conditioning_size: int = 384,
        pair_size: int = 256,
        num_attention_heads: int = 16,
        head_size: int = 48,
        expansion: int = 2,
        eps: float = 1e-5,
        attention_eps: float = 0.1,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.eps = eps
        self.attention_eps = attention_eps
        self.num_attention_heads = num_attention_heads
        self.head_size = head_size
        self.query_bias = nn.Parameter(torch.zeros(num_attention_heads, head_size))
        self.transition = Chai1ConditionedTransition(
            hidden_size,
            conditioning_size,
            expansion=expansion,
            eps=attention_eps,
            backend=backend,
        )
        self.adaptive_modulation = Chai1AdaptiveModulation(hidden_size, conditioning_size, backend=backend)
        self.input_norm = LayerNorm(hidden_size, elementwise_affine=False, eps=attention_eps, backend=backend)
        self.qkv_projection = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
        self.gate_projection = nn.Linear(conditioning_size, hidden_size)
        self.pair_norm = LayerNorm(pair_size, eps=eps, backend=backend)
        self.pair_bias_projection = nn.Linear(pair_size, num_attention_heads, bias=False)
        self.output_projection = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(
        self,
        token_features: Tensor,
        conditioning: Tensor,
        pair: Tensor,
        mask: Tensor | None = None,
    ) -> Tensor:
        x_norm = self.input_norm(token_features)
        x_mod = self.adaptive_modulation(x_norm, conditioning)
        qkv = self.qkv_projection(x_mod).unflatten(-1, (self.num_attention_heads, 3 * self.head_size))
        q, k, v = qkv.chunk(3, dim=-1)
        q = q + self.query_bias.view(1, 1, self.num_attention_heads, self.head_size)
        q = q.transpose(-2, -3)
        k = k.transpose(-2, -3)
        v = v.transpose(-2, -3)
        pair_bias = self.pair_bias_projection(self.pair_norm(pair)).permute(0, 3, 1, 2)
        if mask is not None:
            pair_mask = mask.bool().unsqueeze(-1) & mask.bool().unsqueeze(-2)
            pair_bias = pair_bias.masked_fill(~pair_mask.unsqueeze(1), -10000.0)
        attention = cast(
            Tensor,
            projected_attention(
                q,
                k,
                v,
                biases=(pair_bias,),
                attention_mask=None,
                scale=self.head_size**-0.5,
                backend=self.backend,
            ),
        )
        attention = attention.transpose(-2, -3).flatten(-2)
        out = self.output_projection(attention)
        gate = torch.sigmoid(self.gate_projection(conditioning))
        attention_update = out * gate
        transition_update = self.transition(token_features, conditioning)
        return token_features + (attention_update + transition_update)


class Chai1AtomAttentionEncoder(nn.Module):
    r"""Encode atom features and coordinates conditioned on token and trunk representations."""

    def __init__(
        self,
        *,
        atom_hidden_size: int = 128,
        atom_pair_hidden_size: int = 16,
        num_attention_heads: int = 4,
        single_size: int = 384,
        token_hidden_size: int = 768,
        pair_size: int = 256,
        num_blocks: int = 3,
        num_query_atoms: int = 32,
        num_key_atoms: int = 128,
        expansion: int = 2,
        eps: float = 1e-5,
        attention_eps: float = 0.1,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.eps = eps
        self.atom_conditioning_projection = nn.Linear(atom_hidden_size, atom_hidden_size, bias=False)
        self.token_norm = LayerNorm(single_size, eps=eps, backend=backend)
        self.token_projection = nn.Linear(single_size, atom_hidden_size, bias=False)
        self.token_to_atom_broadcast = TokenToAtomBroadcast(backend=backend)
        self.atom_cond_norm = LayerNorm(atom_hidden_size, elementwise_affine=False, eps=eps, backend=backend)
        self.position_projection = nn.Linear(3, atom_hidden_size, bias=False)
        self.pair_update = Chai1AtomPairUpdateBlock(atom_hidden_size, atom_pair_hidden_size, backend=backend)
        self.token_pair_to_atom_pair = TokenPairToLocalAtomPairBroadcast(backend=backend)
        self.atom_transformer = Chai1LocalAtomTransformer(
            atom_hidden_size,
            atom_hidden_size,
            num_attention_heads=num_attention_heads,
            eps=attention_eps,
            cond_bias=True,
            gate_bias=True,
            num_blocks=num_blocks,
            atom_pair_hidden_size=atom_pair_hidden_size,
            expansion=expansion,
            backend=backend,
        )
        self.token_output_projection = nn.Linear(atom_hidden_size, token_hidden_size, bias=False)
        self.pair_norm = LayerNorm(pair_size, eps=eps, backend=backend)
        self.pair_projection = nn.Linear(pair_size, atom_pair_hidden_size, bias=False)
        self.atom_to_token_mean = AtomToTokenMean(backend=backend)

    def forward(
        self,
        atom_single_input_feats: Tensor | NestedTensor,
        atom_block_pair_input_feats: Tensor | NestedTensor,
        atom_tokens: Tensor | NestedTensor,
        token_single: Tensor | NestedTensor,
        token_pair: Tensor | NestedTensor,
        atom_coords: Tensor | NestedTensor,
        atom_mask: Tensor | NestedTensor,
        window_info: LocalAtomWindowInfo,
    ) -> tuple[Tensor | NestedTensor, Tensor | NestedTensor, Tensor | NestedTensor, Tensor | NestedTensor]:
        raw_cond = _linear(self.atom_conditioning_projection, atom_single_input_feats)
        token_proj = _linear(self.token_projection, self.token_norm(token_single))
        token_atom = self.token_to_atom_broadcast(token_proj, atom_tokens)
        atom_cond = self.atom_cond_norm(raw_cond + token_atom)
        prev_pos = _linear(self.position_projection, atom_coords)
        single_repr = raw_cond + prev_pos
        delta_pair = _linear(self.pair_projection, self.pair_norm(token_pair))
        token_atom_pair = self.token_pair_to_atom_pair(delta_pair, atom_tokens, window_info)
        cond_h, cond_w = _atom_windows(atom_cond, window_info)
        pair = self.pair_update(
            atom_block_pair_input_feats + token_atom_pair,
            cond_h,
            cond_w,
        )
        feat = self.atom_transformer(single_repr, atom_cond, pair, atom_mask, window_info)
        token_structure_repr = F.relu(_linear(self.token_output_projection, feat))
        token_single_structure_repr = self.atom_to_token_mean(
            token_structure_repr,
            atom_tokens,
            token_single,
            atom_mask,
        )
        return atom_cond, pair, token_single_structure_repr, feat


class Chai1AtomAttentionDecoder(nn.Module):
    r"""Decode atom position updates from atom features and token representations."""

    def __init__(
        self,
        *,
        atom_hidden_size: int = 128,
        atom_pair_hidden_size: int = 16,
        num_attention_heads: int = 4,
        token_hidden_size: int = 768,
        num_blocks: int = 3,
        num_query_atoms: int = 32,
        num_key_atoms: int = 128,
        expansion: int = 2,
        eps: float = 1e-5,
        attention_eps: float = 0.1,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.token_projection = nn.Linear(token_hidden_size, atom_hidden_size, bias=False)
        self.token_to_atom_broadcast = TokenToAtomBroadcast(backend=backend)
        self.atom_transformer = Chai1LocalAtomTransformer(
            atom_hidden_size,
            atom_hidden_size,
            num_attention_heads=num_attention_heads,
            eps=attention_eps,
            cond_bias=True,
            gate_bias=True,
            num_blocks=num_blocks,
            atom_pair_hidden_size=atom_pair_hidden_size,
            expansion=expansion,
            backend=backend,
        )
        self.position_norm = LayerNorm(atom_hidden_size, eps=eps, backend=backend)
        self.position_projection = nn.Linear(atom_hidden_size, 3, bias=False)

    def forward(
        self,
        atom_feat: Tensor | NestedTensor,
        atom_cond: Tensor | NestedTensor,
        single_token: Tensor | NestedTensor,
        atom_tokens: Tensor | NestedTensor,
        pair_feat: Tensor | NestedTensor,
        atom_mask: Tensor | NestedTensor,
        window_info: LocalAtomWindowInfo,
    ) -> Tensor | NestedTensor:
        tok_atom = self.token_to_atom_broadcast(_linear(self.token_projection, single_token), atom_tokens)
        single_repr = atom_feat + tok_atom
        feat = self.atom_transformer(single_repr, atom_cond, pair_feat, atom_mask, window_info)
        return _linear(self.position_projection, self.position_norm(feat))


class Chai1ConfidenceHead(nn.Module):
    r"""Chai-1 confidence projections and representative-atom distance embedding."""

    atom_distance_bin_edges: Tensor

    def __init__(
        self,
        *,
        single_size: int = 384,
        pair_size: int = 256,
        num_pae_bins: int = 64,
        num_pde_bins: int = 64,
        num_plddt_bins: int = 50,
        num_plddt_atom_types: int = CHAI1_PLDDT_ATOM_TYPE_COUNT,
        num_atom_distance_bins: int = 16,
        distance_bin_start: float = 3.375,
        distance_bin_end: float = 21.375,
        eps: float = 1e-5,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.eps = eps
        self.num_plddt_atom_types = num_plddt_atom_types
        self.num_plddt_bins = num_plddt_bins
        self.num_pae_bins = num_pae_bins
        self.num_pde_bins = num_pde_bins
        self.num_atom_distance_bins = num_atom_distance_bins
        self.distance_bin_start = distance_bin_start
        self.distance_bin_end = distance_bin_end
        self.single_to_pair_projection = nn.Linear(single_size, 2 * pair_size, bias=False)
        self.atom_distance_projection = nn.Linear(num_atom_distance_bins, pair_size, bias=False)
        buffer_device = self.atom_distance_projection.weight.device
        if buffer_device.type == "meta":
            buffer_device = torch.device("cpu")
        self.register_buffer(
            "atom_distance_bin_edges",
            torch.linspace(
                distance_bin_start,
                distance_bin_end,
                max(num_atom_distance_bins - 1, 1),
                device=buffer_device,
            ),
            persistent=False,
        )
        self.plddt_norm = LayerNorm(single_size, elementwise_affine=False, eps=eps, backend=backend)
        self.pae_norm = LayerNorm(pair_size, elementwise_affine=False, eps=eps, backend=backend)
        self.plddt_projection = nn.Linear(single_size, num_plddt_atom_types * num_plddt_bins, bias=False)
        self.pae_projection = nn.Linear(pair_size, num_pae_bins, bias=False)
        self.pde_projection = nn.Linear(pair_size, num_pde_bins, bias=False)

    def forward(
        self,
        single_initial: Tensor | NestedTensor,
        single: Tensor | NestedTensor,
        pair: Tensor | NestedTensor,
        token_mask: Tensor | NestedTensor,
        coordinates: Tensor | NestedTensor,
        token_representative_atom_index: Tensor | NestedTensor,
        atom_to_token: Tensor | NestedTensor,
        atom_token_index: Tensor | NestedTensor,
        *,
        pairformer_stack: Chai1ConfidencePairformerStack,
    ) -> tuple[Tensor | NestedTensor, Tensor | NestedTensor, Tensor | NestedTensor]:
        projection = self.single_to_pair_projection(single_initial)
        proj_i, proj_j = projection.chunk(2, dim=-1)
        pair = pair + proj_i.unsqueeze(-2) + proj_j.unsqueeze(-3)
        ref_coords = gather_atoms_by_index(coordinates, token_representative_atom_index.long())
        dists = pairwise_distance(ref_coords)
        edges = self.atom_distance_bin_edges.to(device=ref_coords.device, dtype=dists.dtype)
        bins = torch.searchsorted(edges, dists).clamp(max=self.num_atom_distance_bins - 1).long()
        atom_pair = F.one_hot(bins, num_classes=self.num_atom_distance_bins).to(dtype=pair.dtype)
        pair = pair + self.atom_distance_projection(atom_pair)
        pair_mask = pair_mask_from_token_mask(token_mask.to(torch.bool), backend=self.backend)
        single, pair = pairformer_stack(
            single,
            pair,
            single_mask=token_mask.to(torch.bool),
            pair_mask=pair_mask,
        )
        single_norm = self.plddt_norm(single)
        token_logits = self.plddt_projection(single_norm)
        safe_atom_token = atom_to_token.clamp(0, max(int(single.shape[1]) - 1, 0)).long()
        atom_logits = token_to_atom_broadcast(token_logits, safe_atom_token, backend=self.backend)
        atom_logits = atom_logits.unflatten(-1, (self.num_plddt_atom_types, self.num_plddt_bins))
        safe_atom_token_index = atom_token_index.clamp(0, max(self.num_plddt_atom_types - 1, 0)).long()
        gather_index = safe_atom_token_index[..., None, None].expand(
            *safe_atom_token_index.shape, 1, self.num_plddt_bins
        )
        plddt_logits = atom_logits.gather(-2, gather_index).squeeze(-2)
        pair_norm = self.pae_norm(pair)
        pae_logits = self.pae_projection(pair_norm)
        pde_logits = self.pde_projection(pair_norm + pair_norm.transpose(-3, -2))
        return pae_logits, pde_logits, plddt_logits


class Chai1ConfidencePairformerStack(nn.Module):
    r"""Homogeneous stack of confidence pairformer blocks."""

    _gradient_checkpointing_func: Callable[..., Any]

    def __init__(
        self,
        *,
        num_blocks: int = 4,
        single_size: int = 384,
        pair_size: int = 256,
        eps: float = 1e-5,
        num_pair_attention_heads: int = 16,
        pair_attention_head_size: int = 24,
        triangle_multiplication_hidden_size: int = 256,
        num_triangle_attention_heads: int = 4,
        triangle_attention_head_size: int = 64,
        expansion: int = 2,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.gradient_checkpointing = False
        self.num_blocks = num_blocks
        self.blocks = nn.ModuleList(
            [
                Chai1ConfidenceBlock(
                    single_size=single_size,
                    pair_size=pair_size,
                    eps=eps,
                    num_pair_attention_heads=num_pair_attention_heads,
                    pair_attention_head_size=pair_attention_head_size,
                    triangle_multiplication_hidden_size=triangle_multiplication_hidden_size,
                    num_triangle_attention_heads=num_triangle_attention_heads,
                    triangle_attention_head_size=triangle_attention_head_size,
                    expansion=expansion,
                    backend=backend,
                )
                for _ in range(num_blocks)
            ]
        )

    def forward(
        self,
        single: Tensor | NestedTensor,
        pair: Tensor | NestedTensor,
        single_mask: Tensor | NestedTensor | None = None,
        pair_mask: Tensor | NestedTensor | None = None,
    ) -> tuple[Tensor | NestedTensor, Tensor | NestedTensor]:
        checkpoint = (
            self._gradient_checkpointing_func
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled()
            else None
        )
        for block in self.blocks:
            if checkpoint is None:
                single, pair = block(single, pair, single_mask=single_mask, pair_mask=pair_mask)
            else:
                single, pair = checkpoint(block.__call__, single, pair, single_mask, pair_mask)
        return single, pair


class Chai1ConfidenceBlock(nn.Module):
    r"""Apply one confidence-head pairformer block to single and pair representations."""

    def __init__(
        self,
        *,
        single_size: int = 384,
        pair_size: int = 256,
        eps: float = 1e-5,
        num_pair_attention_heads: int = 16,
        pair_attention_head_size: int = 24,
        triangle_multiplication_hidden_size: int = 256,
        num_triangle_attention_heads: int = 4,
        triangle_attention_head_size: int = 64,
        expansion: int = 2,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.triangle_multiplication = Chai1TriangleMultiplication(
            pair_size,
            hidden_size=triangle_multiplication_hidden_size,
            backend=backend,
        )
        self.triangle_attention = Chai1ConfidenceTriangleAttention(
            pair_size,
            num_attention_heads=num_triangle_attention_heads,
            head_size=triangle_attention_head_size,
            eps=eps,
            backend=backend,
        )
        self.pair_transition = Transition(pair_size, expansion=expansion, backend=backend)
        self.single_transition = Transition(single_size, expansion=expansion, backend=backend)
        self.pair_attention = Chai1PairBiasedAttention(
            single_size,
            pair_size,
            num_attention_heads=num_pair_attention_heads,
            head_size=pair_attention_head_size,
            eps=eps,
            backend=backend,
        )

    def forward(
        self,
        single: Tensor | NestedTensor,
        pair: Tensor | NestedTensor,
        single_mask: Tensor | NestedTensor | None = None,
        pair_mask: Tensor | NestedTensor | None = None,
    ) -> tuple[Tensor | NestedTensor, Tensor | NestedTensor]:
        old_pair, old_single = pair, single
        pair_update = (
            self.triangle_multiplication(old_pair, pair_mask)
            + self.triangle_attention(old_pair, pair_mask)
            + self.pair_transition(old_pair)
        )
        attention_update = self.pair_attention(old_single, old_pair, pair_mask=pair_mask)
        if single_mask is not None:
            attention_update = attention_update * single_mask.to(dtype=attention_update.dtype).unsqueeze(-1)
        single_update = attention_update + self.single_transition(old_single)
        return old_single + single_update, old_pair + pair_update


class Chai1ConfidenceTriangleAttention(nn.Module):
    r"""Apply fused two-direction triangle attention inside the confidence head."""

    def __init__(
        self,
        pair_size: int = 256,
        *,
        num_attention_heads: int = 4,
        head_size: int = 64,
        eps: float = 1e-5,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        if num_attention_heads < 1 or head_size < 1 or pair_size != num_attention_heads * head_size:
            fail(
                "value_invalid",
                RequestRef(
                    "confidence.triangle_attention",
                    f"{num_attention_heads}x{head_size}",
                ),
                pair_size=pair_size,
            )
        self.backend = resolve_config_backend(backend)
        self.pair_size = pair_size
        self.num_attention_heads = num_attention_heads
        self.head_size = head_size
        self.pair_norm = LayerNorm(pair_size, eps=eps, backend=backend)
        self.qkvg_projection = nn.Linear(pair_size, 8 * pair_size + 2 * num_attention_heads, bias=False)
        self.output_projection = nn.Linear(2 * pair_size, 2 * pair_size, bias=False)

    def forward(self, pair: Tensor | NestedTensor, mask: Tensor | NestedTensor | None = None) -> Tensor | NestedTensor:
        c = pair.shape[-1]
        x = self.pair_norm(pair)
        y = self.qkvg_projection(x)
        qkvg, bias_features = y.split([8 * c, 2 * self.num_attention_heads], dim=-1)
        bias_features = bias_features.unflatten(-1, (2, self.num_attention_heads)).permute(0, 3, 4, 1, 2)
        if mask is not None:
            bias_features = bias_features.masked_fill(~mask.bool().unsqueeze(1).unsqueeze(1), -10000.0)
        qkvg1, qkvg2 = qkvg.chunk(2, dim=-1)
        qkvg2 = qkvg2.transpose(-3, -2)

        def direction(value: Tensor | NestedTensor, index: int) -> Tensor | NestedTensor:
            parts = value.unflatten(-1, (4, self.num_attention_heads, self.head_size)).unbind(dim=-3)
            projected = [part.permute(0, 1, 3, 2, 4) for part in parts]
            q, k, v, gate = projected
            bias = bias_features.select(1, index).unsqueeze(1)
            attention = cast(
                Tensor,
                projected_attention(
                    q,
                    k,
                    v,
                    biases=(bias,),
                    attention_mask=None,
                    scale=self.head_size**-0.5,
                    backend=self.backend,
                ),
            )
            return attention * torch.sigmoid(gate)

        out0 = direction(qkvg1, 0)
        out1 = direction(qkvg2, 1)
        out = torch.stack((out0, out1), dim=1)
        out = out.permute(0, 2, 4, 1, 3, 5).flatten(-3)
        out = self.output_projection(out).unflatten(-1, (2, self.num_attention_heads, self.head_size))
        out = out.permute(0, 3, 1, 2, 4, 5).flatten(-2)
        attention_start, attention_end = out.unbind(dim=1)
        return attention_start + attention_end


class Chai1DistogramHead(nn.Module):
    r"""Parameter-free synthetic distogram head over representative-atom distances."""

    centers: Tensor

    def __init__(
        self,
        num_distogram_bins: int = 39,
        *,
        minimum: float = 3.25,
        maximum: float = 50.75,
    ) -> None:
        super().__init__()
        if num_distogram_bins < 2 or maximum <= minimum:
            raise ValueError("distogram head requires at least two increasing bins")
        self.num_distogram_bins = num_distogram_bins
        self.minimum = minimum
        self.maximum = maximum
        device = torch.get_default_device()
        if device.type == "meta":
            device = torch.device("cpu")
        self.register_buffer(
            "centers",
            torch.linspace(minimum, maximum, num_distogram_bins, device=device),
            persistent=False,
        )

    def forward(
        self,
        coordinates: Tensor | NestedTensor,
        token_representative_atom_index: Tensor | NestedTensor,
    ) -> Tensor | NestedTensor:
        ref_coords = gather_atoms_by_index(coordinates, token_representative_atom_index.long())
        distances = pairwise_distance(ref_coords)
        centers = self.centers.to(device=distances.device, dtype=distances.dtype)
        return -(distances.unsqueeze(-1) - centers).square()


def chai1_contact_probability(
    distogram_logits: Tensor,
    *,
    minimum: float = 3.25,
    maximum: float = 50.75,
    threshold: float = 8.0,
) -> Tensor:
    r"""Decode the probability of inter-token distance below ``threshold``."""
    return confidence_contact_probability(
        distogram_logits,
        minimum=minimum,
        maximum=maximum,
        threshold=threshold,
    )


def chai1_ranking_score(
    ptm: Tensor,
    iptm: Tensor | None,
    has_clash: Tensor,
) -> Tensor:
    r"""Compute the canonical complex ranking score ``0.8 * ipTM + 0.2 * pTM - 100 * has_clash``."""
    return protenix_ranking_score(ptm, iptm, has_clash)


def chai1_predicted_tm_score(
    pae_logits: Tensor,
    *,
    token_mask: Tensor,
    frame_mask: Tensor | None = None,
    backend: str = "auto",
) -> Tensor:
    r"""Compute pTM from PAE logits with reference-frame source eligibility."""
    token_mask = token_mask.to(torch.bool)
    frame_mask = token_mask if frame_mask is None else frame_mask.to(torch.bool) & token_mask
    num_tokens = token_mask.sum(dim=-1).to(device=pae_logits.device, dtype=pae_logits.dtype)
    centers = confidence_bin_centers(pae_logits, 0.0, 32.0, pae_logits.shape[-1])
    expected = tm_weight_from_pae(pae_logits, num_tokens, bin_centers=centers)
    pair_weights = (frame_mask.unsqueeze(-1) & token_mask.unsqueeze(-2)).to(expected.dtype)
    return predicted_tm_score(expected, pair_weights=pair_weights, backend=backend)


def chai1_confidence_summary(
    output: Chai1SamplingOutput,
    input: Chai1Input,
    *,
    contact_probability: Tensor | None = None,
    backend: str = "auto",
) -> dict[str, Tensor]:
    r"""
    Decode Chai-1 confidence predictions for one dense molecular assembly.

    Args:
        output: Raw predictions with an explicit sample axis.
        input: The corresponding processor output, with dense batch axis ``B = 1``.
        contact_probability: Optional contact probabilities aligned to output token axes
            with shape ``(B, N, N)``, ``(N, N)``, or ``(B, S, N, N)``.
        backend: Operator provider.

    Returns:
        Named sample-leading tensors for pLDDT, PAE, PDE, contact probabilities,
        TM/pTM/ipTM summaries, gPDE, chain summaries, clashes, and ranking score.
    """
    if not isinstance(output, Chai1SamplingOutput):
        output = Chai1SamplingOutput(**output)
    if input.token_mask.shape[0] != 1 or output.coordinates.shape[0] != 1:
        fail(
            "value_invalid",
            RequestRef("input", str(input.token_mask.shape[0])),
            invariant="batch_size_one",
        )
    atom_selection = input.atom_mask[0].bool().nonzero(as_tuple=False).flatten()
    token_selection = input.token_mask[0].bool().nonzero(as_tuple=False).flatten()
    atom_output = atom_selection.to(output.plddt_logits.device)
    token_output = token_selection.to(output.pae_logits.device)
    plddt_logits = output.plddt_logits[0][:, atom_output]
    pae_logits = output.pae_logits[0][:, token_output][:, :, token_output]
    pde_tokens = token_selection.to(output.pde_logits.device)
    pde_logits = output.pde_logits[0][:, pde_tokens][:, :, pde_tokens]
    distogram_tokens = token_selection.to(output.distogram_logits.device)
    distogram_logits = output.distogram_logits[0][:, distogram_tokens][:, :, distogram_tokens]

    atom_plddt = plddt_from_logits(plddt_logits)
    pae_probability = pae_logits.softmax(dim=-1)
    centers = confidence_bin_centers(pae_logits, 0.0, 32.0, pae_logits.shape[-1])
    pae = categorical_expectation(pae_probability, centers)
    pde = categorical_mean(pde_logits, end=32.0)
    if contact_probability is None:
        contact_probability = chai1_contact_probability(distogram_logits)
    else:
        contact_probability = contact_probability.to(device=pde.device)
        if contact_probability.ndim == 2:
            contact_probability = contact_probability.unsqueeze(0)
        elif contact_probability.ndim == 3 and contact_probability.shape[0] == 1:
            selected = token_selection.to(contact_probability.device)
            contact_probability = contact_probability[0][selected][:, selected]
        elif contact_probability.ndim == 4 and contact_probability.shape[0] == 1:
            selected = token_selection.to(contact_probability.device)
            contact_probability = contact_probability[0][:, selected][:, :, selected]
        else:
            fail("value_invalid", RequestRef("contact_probability", str(tuple(contact_probability.shape))))
    contact_probability = contact_probability.to(device=pde.device)
    if contact_probability.ndim == 2:
        contact_probability = contact_probability.unsqueeze(0)
    if contact_probability.shape[0] == 1 and pde.shape[0] > 1:
        contact_probability = contact_probability.expand_as(pde)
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
    gpde = weighted_mean(
        pde.flatten(-2),
        contact_probability.flatten(-2),
        backend=backend,
    )
    chain_gpde, chain_pair_gpde = confidence_chain_gpde(
        pde,
        contact_probability=contact_probability,
        token_chain=token_chain,
        backend=backend,
    )
    chain_plddt, chain_pair_plddt = confidence_chain_plddt(
        atom_plddt,
        token_chain=token_chain,
        atom_to_token=atom_to_token,
    )
    selected_coordinates = output.coordinates[0][:, atom_selection.to(output.coordinates.device)]
    has_clash = confidence_has_clash(
        selected_coordinates,
        atom_to_token=atom_to_token,
        token_chain=token_chain,
        atom_is_polymer=atom_is_polymer,
    )
    ranking_iptm = None if chain_ptm.shape[-1] == 1 else iptm
    ranking_score = chai1_ranking_score(ptm, ranking_iptm, has_clash.to(ptm.dtype))
    return {
        "plddt": atom_plddt,
        "pae": pae,
        "pde": pde,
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


def chai1_plddt_atom_rows(tokens: np.ndarray, atom_slots: np.ndarray) -> np.ndarray:
    r"""Return canonical pLDDT atom-row indices for token classes and dense atom slots."""
    table = np.asarray(CHAI1_PLDDT_ATOM_ROWS, dtype=np.int64)
    return table[np.asarray(tokens, dtype=np.int64), np.asarray(atom_slots, dtype=np.int64)]


def _build_chai1_plddt_atom_rows() -> tuple[tuple[int, ...], ...]:
    component_by_token: dict[str, str] = dict(AMINO_ACID_ONE_TO_THREE)
    for token in TOKENS:
        if token.startswith("RNA_"):
            base = token.removeprefix("RNA_")
            if base in "ACGU":
                component_by_token[token] = base
        elif token.startswith("DNA_"):
            base = token.removeprefix("DNA_")
            if base in "ACGT":
                component_by_token[token] = "D" + base
    rows = [[CHAI1_PLDDT_DEFAULT_ATOM_ROW] * DENSE_ATOM_SLOT_COUNT for _ in TOKENS]
    for token_name, component in component_by_token.items():
        dense = DENSE_ATOM_SLOTS.get(component)
        if dense is None:
            continue
        if component in _CHAI1_PLDDT_NUCLEOTIDE_ATOMS:
            order = _CHAI1_PLDDT_NUCLEOTIDE_ATOMS[component]
            row_by_name = {
                name: _CHAI1_PLDDT_COLUMN_FOR_PROTEIN_POSITION[position] for position, name in enumerate(order)
            }
        else:
            row_by_name = {name: _CHAI1_PLDDT_PROTEIN_ROW[name] for name in dense if name in _CHAI1_PLDDT_PROTEIN_ROW}
        unknown = set(dense).difference(row_by_name).difference({"OP3"})
        if unknown:
            raise ValueError(f"pLDDT atom-row table is missing canonical atom names for {component}: {sorted(unknown)}")
        for atom_name, slot in dense.items():
            if slot >= DENSE_ATOM_SLOT_COUNT:
                raise ValueError(f"dense atom slot {slot} exceeds DENSE_ATOM_SLOT_COUNT for {component}")
            rows[TOKEN_INDEX[token_name]][slot] = row_by_name.get(atom_name, CHAI1_PLDDT_DEFAULT_ATOM_ROW)
    return tuple(tuple(row) for row in rows)


#: ``[len(TOKENS), DENSE_ATOM_SLOT_COUNT]`` canonical token/dense-slot to pLDDT atom-row map.
CHAI1_PLDDT_ATOM_ROWS: tuple[tuple[int, ...], ...] = _build_chai1_plddt_atom_rows()


def _cat_last(reference: Tensor | NestedTensor, *tensors: Tensor | NestedTensor) -> Tensor | NestedTensor:
    r"""Concatenate feature channels while preserving NestedTensor topology."""
    if isinstance(reference, NestedTensor):
        parts = [
            reference.values(),
            *(value.values() if isinstance(value, NestedTensor) else value for value in tensors),
        ]
        return reference.packed_with_static_tail(torch.cat(parts, dim=-1))
    return torch.cat((reference, *tensors), dim=-1)


def _cat_all(*tensors: Tensor | NestedTensor) -> Tensor | NestedTensor:
    r"""Concatenate every supplied tensor on its last axis, preserving the first tensor's layout."""
    reference = tensors[0]
    if isinstance(reference, NestedTensor):
        parts = [value.values() if isinstance(value, NestedTensor) else value for value in tensors]
        return reference.packed_with_static_tail(torch.cat(parts, dim=-1))
    if any(isinstance(value, NestedTensor) for value in tensors):
        raise ValueError("dense concatenation requires all operands to be dense")
    return torch.cat(tensors, dim=-1)


def _linear(module: nn.Linear, tensor: Tensor | NestedTensor) -> Tensor | NestedTensor:
    r"""Apply a linear projection while preserving NestedTensor topology."""
    if isinstance(tensor, NestedTensor):
        return tensor.packed_with_static_tail(F.linear(tensor.values(), module.weight, module.bias))
    return module(tensor)


def _split_last(tensor: Tensor | NestedTensor, chunks: int = 2) -> tuple[Tensor | NestedTensor, ...]:
    r"""Split the last feature axis into equal chunks while preserving NestedTensor topology."""
    if isinstance(tensor, NestedTensor):
        return tuple(tensor.packed_with_static_tail(part) for part in tensor.values().chunk(chunks, dim=-1))
    return tensor.chunk(chunks, dim=-1)


def _pair_broadcast_token(
    token: Tensor | NestedTensor,
    pair_reference: Tensor | NestedTensor,
    *,
    row: bool,
) -> Tensor | NestedTensor:
    r"""Broadcast a token-axis tensor over the query (row) or key (column) axis of a token-pair tensor."""
    if not isinstance(pair_reference, NestedTensor):
        if isinstance(token, NestedTensor):
            raise ValueError("dense token-pair broadcast requires a dense token tensor")
        return token.unsqueeze(-2) if row else token.unsqueeze(-3)
    if not isinstance(token, NestedTensor):
        raise ValueError("nested token-pair broadcast requires a NestedTensor token tensor")
    pair_lengths = pair_reference.element_sizes()[:, 0].to(device=token.device, dtype=torch.long)
    token_lengths = token.element_sizes()[:, 0].to(device=token.device, dtype=torch.long)
    pair_counts = pair_lengths.square()
    total = int(pair_counts.sum().item())
    batch = torch.repeat_interleave(
        torch.arange(pair_lengths.shape[0], device=token.device, dtype=torch.long),
        pair_counts,
        output_size=total,
    )
    pair_offsets = F.pad(pair_counts.cumsum(0), (1, 0))
    local = torch.arange(total, device=token.device, dtype=torch.long) - pair_offsets.index_select(0, batch)
    lengths = pair_lengths.index_select(0, batch)
    query_local = torch.div(local, lengths, rounding_mode="floor")
    key_local = local - query_local * lengths
    token_offsets = F.pad(token_lengths.cumsum(0), (1, 0))
    indices = token_offsets.index_select(0, batch) + (query_local if row else key_local)
    return pair_reference.packed_with_static_tail(token.values().index_select(0, indices))


def _atom_windows(
    atom_tensor: Tensor | NestedTensor,
    window_info: LocalAtomWindowInfo,
) -> tuple[Tensor | NestedTensor, Tensor | NestedTensor]:
    r"""Return query and key atom windows, preserving window topology."""
    if isinstance(atom_tensor, NestedTensor):
        layout = window_info.packed_layout
        if layout is None:
            raise ValueError("nested atom windows require a packed layout")
        values = atom_tensor.values()
        q_values = values.index_select(0, layout.query_atom_index.reshape(-1)).reshape(
            *layout.query_atom_index.shape, *values.shape[1:]
        )
        k_values = values.index_select(0, layout.key_atom_index.reshape(-1)).reshape(
            *layout.key_atom_index.shape, *values.shape[1:]
        )
        return (
            window_info.pack_like(atom_tensor, q_values),
            window_info.pack_like(atom_tensor, k_values),
        )
    return gather_atom_windows(atom_tensor, window_info)


def _project_noisy_coordinates(
    atom_mask: Tensor | NestedTensor,
    coordinates: Tensor | NestedTensor,
    *,
    feature: str,
) -> Tensor | NestedTensor:
    r"""Project unavailable noisy coordinates to zero under the atom mask."""
    observed = atom_mask.to(torch.bool)
    if coordinates.dim() == 4:
        observed = unflatten_batch(
            repeat_batch(observed, int(coordinates.shape[1])),
            (int(coordinates.shape[0]), int(coordinates.shape[1])),
        )
    elif coordinates.dim() != 3:
        raise ValueError("noisy coordinates must have shape (B, A, 3) or (B, S, A, 3)")
    if observed.shape != coordinates.shape[:-1]:
        raise ValueError("noisy coordinates must have shape (B, A, 3) or (B, S, A, 3)")
    return project_model_coordinates(coordinates, observed, feature=feature)


def _noise_sigma_2d(noise_sigma: Tensor, batch_size: int) -> tuple[Tensor, bool]:
    r"""Normalize a scalar/batch/sample noise-level tensor to ``(B, S)`` and report an explicit sample axis."""
    sigma = noise_sigma
    if not isinstance(sigma, Tensor):
        raise TypeError("noise_sigma must be a Tensor")
    while sigma.dim() > 2 and sigma.shape[-1] == 1:
        sigma = sigma.squeeze(-1)
    if sigma.dim() == 0:
        sigma = sigma.reshape(1).expand(batch_size)
    elif sigma.dim() == 1:
        if sigma.numel() == 1:
            sigma = sigma.expand(batch_size)
        if sigma.numel() != batch_size:
            raise ValueError(f"noise_sigma batch size {sigma.numel()} does not match model batch size {batch_size}")
    elif sigma.dim() == 2:
        if sigma.shape[0] != batch_size:
            if sigma.numel() == batch_size:
                sigma = sigma.reshape(batch_size, 1)
            else:
                raise ValueError(f"noise_sigma shape {tuple(sigma.shape)} does not match model batch size {batch_size}")
    else:
        raise ValueError(f"noise_sigma must be scalar, (B,), or (B, S), got {tuple(sigma.shape)}")
    has_sample = sigma.dim() == 2
    if sigma.dim() == 1:
        sigma = sigma[:, None]
    return sigma, has_sample


def _template_pair_mask_from_residue_type(template_residue_type: Tensor | NestedTensor) -> Tensor | NestedTensor:
    r"""Build the token-pair validity mask of templates from template residue types."""
    gap = TOKEN_INDEX["-"]
    ids = template_residue_type.long()
    if ids.dim() >= 4 and ids.shape[-1] == 1:
        ids = ids.squeeze(-1)
    token_valid = ids != gap
    return token_valid.unsqueeze(-1) & token_valid.unsqueeze(-2)


@tensorclass
class Chai1StructureTarget:
    r"""
    Canonical structure truth for Chai-1 training.

    ``B`` is batch size and ``A_system`` is the number of canonical system atoms.

    Attributes:
        coordinates: Canonical atom coordinates with shape ``(B, A_system, 3)`` in angstroms.
        coordinate_mask: Resolved-coordinate mask with shape ``(B, A_system)``.
    """

    coordinates: Tensor
    coordinate_mask: Tensor


@tensorclass
class Chai1Input:
    r"""
    Input tensors for Chai-1.

    Prepared inputs use an empty tensorclass batch size. ``B`` is batch size, ``N`` token count,
    ``A`` atom count, ``M`` MSA depth, and ``T`` template count. Dense fields share a leading batch
    axis; ragged batches use ``NestedTensor`` fields with the ragged axes declared below.

    Attributes:
        esm_embeddings: Explicit per-token embeddings or zeros when omitted.
        atom_pair_distance_class: Binned distances over local query and key windows.
        atom_pair_inverse_squared_distance: Inverse squared distance feature for each local atom pair.
        atom_pair_mask: Valid local pairs sharing a reference coordinate space.
        atom_token_index: Canonical pLDDT atom-row index within each atom's token with shape ``(B, A)``.
        frame_mask: Reference-based confidence-frame eligibility with shape ``(B, N)``.
        esm_tokens: Canonical protein sequences when embeddings were not supplied.
        esm_mask: Valid residues and boundary tokens of each ESM sequence.
        token_to_esm_residue: Flattened ESM residue index for each structure token.
        token_has_esm: Which structure tokens receive a protein embedding.
    """

    template_distogram: Tensor = field(metadata={"ragged_dims": (1, 2)})
    template_mask: Tensor = field(metadata={"ragged_dims": (1, 2)})
    template_residue_type: Tensor = field(metadata={"ragged_dims": (1,)})
    template_unit_vector: Tensor = field(metadata={"ragged_dims": (1, 2)})
    chain_crop_mask: Tensor = field(metadata={"ragged_dims": (0,)})
    esm_embeddings: Tensor = field(metadata={"ragged_dims": (0,)})
    distillation_features: Tensor = field(metadata={"ragged_dims": (0,)})
    deletion_mean: Tensor = field(metadata={"ragged_dims": (0,)})
    msa_profile: Tensor = field(metadata={"ragged_dims": (0,)})
    missing_chain_contact: Tensor = field(metadata={"ragged_dims": (0,)})
    residue_type: Tensor = field(metadata={"ragged_dims": (0,)})
    b_factor_features: Tensor = field(metadata={"ragged_dims": (0,)})
    token_plddt_features: Tensor = field(metadata={"ragged_dims": (0,)})
    atom_pair_distance_class: Tensor = field(metadata={"ragged_dims": (0,)})
    atom_pair_inverse_squared_distance: Tensor = field(metadata={"ragged_dims": (0,)})
    atom_pair_mask: Tensor = field(metadata={"ragged_dims": (0,)})
    msa_paired: Tensor = field(metadata={"ragged_dims": (0, 1)})
    msa_source_features: Tensor = field(metadata={"ragged_dims": (0, 1)})
    deletion_value: Tensor = field(metadata={"ragged_dims": (0, 1)})
    has_deletion: Tensor = field(metadata={"ragged_dims": (0, 1)})
    msa_one_hot: Tensor = field(metadata={"ragged_dims": (0, 1)})
    msa_mask: Tensor = field(metadata={"ragged_dims": (0, 1)})
    docking_features: Tensor = field(metadata={"ragged_dims": (0, 1)})
    relative_chain_features: Tensor = field(metadata={"ragged_dims": (0, 1)})
    relative_entity_features: Tensor = field(metadata={"ragged_dims": (0, 1)})
    relative_sequence_features: Tensor = field(metadata={"ragged_dims": (0, 1)})
    relative_token_features: Tensor = field(metadata={"ragged_dims": (0, 1)})
    distance_restraint: Tensor = field(metadata={"ragged_dims": (0, 1)})
    pocket_restraint: Tensor = field(metadata={"ragged_dims": (0, 1)})
    atom_name_features: Tensor = field(metadata={"ragged_dims": (0,)})
    reference_charges: Tensor = field(metadata={"ragged_dims": (0,)})
    reference_elements: Tensor = field(metadata={"ragged_dims": (0,)})
    reference_mask: Tensor = field(metadata={"ragged_dims": (0,)})
    reference_positions: Tensor = field(metadata={"ragged_dims": (0,)})
    atom_to_token: Tensor = field(metadata={"ragged_dims": (0,)})
    atom_token_index: Tensor = field(metadata={"ragged_dims": (0,)})
    token_representative_atom_index: Tensor = field(metadata={"ragged_dims": (0,)})
    frame_mask: Tensor = field(metadata={"ragged_dims": (0,)})
    chain_index: Tensor = field(metadata={"ragged_dims": (0,)})
    atom_is_polymer: Tensor = field(metadata={"ragged_dims": (0,)})
    token_mask: Tensor = field(metadata={"ragged_dims": (0,)})
    token_pair_mask: Tensor = field(metadata={"ragged_dims": (0, 1)})
    atom_mask: Tensor = field(metadata={"ragged_dims": (0,)})
    atom_index: Tensor = field(metadata={"ragged_dims": (0,)})
    esm_tokens: OptionalTensor = field(default=None, metadata={"ragged_dims": (0, 1)})
    esm_mask: OptionalTensor = field(default=None, metadata={"ragged_dims": (0, 1)})
    token_to_esm_residue: OptionalTensor = field(default=None, metadata={"ragged_dims": (0,)})
    token_has_esm: OptionalTensor = field(default=None, metadata={"ragged_dims": (0,)})
    token_bonds: OptionalTensor = field(default=None, metadata={"ragged_dims": (0, 1)})
    frame_atom_index: OptionalTensor = field(default=None, metadata={"ragged_dims": (0,)})


class Chai1EmbeddedFeatures(TensorCollection):
    r"""Embedded features produced by feature projection and token embedding."""

    single_initial: Tensor
    pair_initial: Tensor
    single_structure: Tensor
    pair_structure: Tensor
    atom_structure: Tensor
    atom_pair_structure: Tensor


class Chai1SamplingOutput(TensorCollection):
    r"""
    Predictions from one Chai-1 denoising or sampling call.

    Attributes:
        single: Final trunk single representation with shape ``(B, N, single_size)``.
        pair: Final trunk pair representation with shape ``(B, N, N, pair_size)``.
        coordinates: Atom coordinates with shape ``(B, S, A, 3)`` in angstroms.
        distogram_logits: Synthetic token-pair distogram logits with shape ``(B, S, N, N, D_dist)``.
        plddt_logits: Per-atom pLDDT logits with shape ``(B, S, A, D_plddt)``.
        pae_logits: Token-pair aligned-error logits with shape ``(B, S, N, N, D_pae)``.
        pde_logits: Token-pair distance-error logits with shape ``(B, S, N, N, D_pde)``.
    """

    single: Tensor
    pair: Tensor
    coordinates: Tensor
    distogram_logits: Tensor
    plddt_logits: Tensor
    pae_logits: Tensor
    pde_logits: Tensor

    @property
    def plddt(self) -> Tensor:
        r"""Expected per-atom pLDDT with shape ``(B, S, A)`` on the ``0--100`` scale."""
        return plddt_from_logits(self.plddt_logits)

    @property
    def pae(self) -> Tensor:
        r"""Expected aligned error with shape ``(B, S, N, N)`` in angstroms."""
        return categorical_mean(self.pae_logits, start=0.0, end=32.0)

    @property
    def pde(self) -> Tensor:
        r"""Expected distance error with shape ``(B, S, N, N)`` in angstroms."""
        return categorical_mean(self.pde_logits, start=0.0, end=32.0)


class Chai1Output(Chai1SamplingOutput):
    r"""
    Predictions from one Chai-1 training denoising pass.

    Attributes:
        augmented_target_coordinates: Training targets after rigid augmentation with shape
            ``(B, S, A, 3)`` in angstroms.
        noise_level: Training noise standard deviations with shape ``(B, S)`` in angstroms.
    """

    augmented_target_coordinates: Tensor
    noise_level: Tensor
