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

r"""PyTorch RoseTTAFold3 model."""

from __future__ import annotations

import math
import operator
from collections.abc import Mapping, Sequence
from dataclasses import field
from functools import partial
from typing import Any, Literal, cast

import numpy as np
import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from numpy.typing import NDArray
from tensordict import TensorClass, tensorclass
from torch import Tensor, nn

from ...data.molecular import EntityType, MolecularSystem
from ...data.structure import Structure
from ...data.tokenization import STANDARD_AMINO_ACID_TOKEN_IDS, TOKEN_INDEX, TOKENS, token_classes
from ...data.validation import pointer_to_index
from ...errors import RequestRef, StructureRef, fail
from ...functions import pair_mask_from_token_mask, pairwise_distance, weighted_mean
from ...functions.atom.coordinates import project_coordinates
from ...functions.atom.encoders import insert_prefix_axes
from ...functions.atom.window import gather_atom_windows
from ...functions.batch import flatten_batch, nested_batch_dim, repeat_batch, unflatten_batch
from ...functions.diffusion.sampling import draw_normal_like
from ...functions.embedding import generate_relative_position_features
from ...functions.geometry import apply_rigid_transform, virtual_beta_carbon
from ...functions.pair import triangle_multiplication as dispatch_triangle_multiplication
from ...metrics import plddt_from_logits, tm_weight_from_pae
from ...modules.atom import (
    AtomConditioner,
    AtomPairEncoder,
    AtomToTokenEncoder,
    CoordinateAtomToTokenEncoder,
    LocalAtomWindowing,
    TokenToAtomDecoder,
    TrunkToAtomConditioning,
)
from ...modules.attention import (
    GatedMultiheadAttentionProjection,
    MultiheadAttention,
    PairBiasedSelfAttention,
    PerBlockPairBiasProjection,
    TriangleAttention,
)
from ...modules.diffusion import CoordinateEdmSampler, EdmScheduler, PairwiseConditioning, SingleConditioning
from ...modules.diffusion.edm import EdmPreconditioner
from ...modules.diffusion.types import CoordinateDenoisingOutput
from ...modules.dropout import AxialDropout
from ...modules.embedding import NormalizedFeatureProjection, RelativePositionEmbedder
from ...modules.head import DistogramHead
from ...modules.msa import MsaPairWeightedAveraging, OuterProductMeanBase
from ...modules.normalization import LayerNorm
from ...modules.pair import TriangleMultiplication, TrianglePairUpdateBlock
from ...modules.pairformer import PairformerBlock, PairformerStack
from ...modules.transformer import ConditionedTransformerEncoder, ConditionedTransformerEncoderBlock, attention_update
from ...modules.transition import ConditionedTransition, Transition
from ...provenance import known
from ..base import Model
from ..processing import (
    gather_model_coordinates,
    project_model_coordinates,
    project_model_features,
)
from ..tensors import TensorCollection
from .config import (
    RosettaFold3AtomAttentionEncoderDiffusionConfig,
    RosettaFold3AtomFeaturesConfig,
    RosettaFold3AtomTransformerConfig,
    RosettaFold3Config,
    RosettaFold3DiffusionTransformerBlockConfig,
    RosettaFold3DistanceBinsConfig,
    RosettaFold3MsaModuleConfig,
    RosettaFold3PairformerBlockConfig,
    RosettaFold3TokenDiffusionTransformerConfig,
)


class RosettaFold3Model(Model):
    r"""
    Predict biomolecular complex structures with RoseTTAFold3.

    Training ``forward`` accepts [`RosettaFold3Input`][] and
    [`RosettaFold3StructureTarget`][].
    It returns [`RosettaFold3Output`][] by default or [`CoordinateDenoisingOutput`][] for a diffusion-only
    objective.
    Explicit denoising and sampling return [`RosettaFold3SamplingOutput`][].
    [`RosettaFold3Pipeline`][ofoldx.models.rosettafold3.RosettaFold3Pipeline] prepares inputs and
    decodes sampling tensors into public results.

    Args:
        config: Model architecture and inference configuration.

    Examples:
        >>> import torch
        >>> from ofoldx.models.rosettafold3 import RosettaFold3Config, RosettaFold3Model
        >>> with torch.device("meta"):
        ...     model = RosettaFold3Model(RosettaFold3Config())
        >>> model.training
        True
    """

    config_class = RosettaFold3Config
    config: RosettaFold3Config

    def __init__(self, config: RosettaFold3Config | None = None) -> None:
        config = self.config_class() if config is None else config
        super().__init__(config)
        feature_config = config.input_embeddings.input_feature_embedder
        atom_encoder_config = feature_config.atom_attention_encoder
        atom_feature_size = config.atom_feature_size
        if atom_feature_size != config.atom_features.feature_widths["ref_pos"] + config.atom_features.feature_widths[
            "ref_charge"
        ] + (
            config.atom_features.feature_widths["ref_mask"]
            + config.atom_features.feature_widths["ref_element"]
            + config.atom_features.feature_widths["ref_atom_name_chars"]
            + config.atom_features.feature_widths["ref_pos_ground_truth"]
            + config.atom_features.feature_widths["has_atom_level_embedding"]
        ):
            fail("value_invalid", RequestRef("atom_features", str(atom_feature_size)))
        rest_feature_size = (
            atom_feature_size
            - config.atom_features.feature_widths["ref_pos"]
            - config.atom_features.feature_widths["ref_charge"]
        )
        self.input_embeddings = RosettaFold3InputEmbeddings(
            features=feature_config.features,
            single_size=config.single_size,
            atom_hidden_size=config.atom_hidden_size,
            atom_pair_hidden_size=config.atom_pair_hidden_size,
            atom_feature_size=rest_feature_size,
            atom_features=atom_encoder_config.atom_features,
            atom_transformer=atom_encoder_config.atom_transformer,
            use_inverse_squared_distance=atom_encoder_config.use_inverse_squared_distance,
            use_atom_level_embedding=atom_encoder_config.use_atom_level_embedding,
            atom_level_embedding_size=atom_encoder_config.atom_level_embedding_size,
            atom_level_embedding_conformers=atom_encoder_config.atom_level_embedding_conformers,
        )
        self.single_init_projection = nn.Linear(config.token_embedding_size, config.single_size, bias=False)
        self.pair_left_projection = nn.Linear(config.token_embedding_size, config.pair_size, bias=False)
        self.pair_right_projection = nn.Linear(config.token_embedding_size, config.pair_size, bias=False)
        self.relative_position_embedder = RelativePositionEmbedder(
            input_size=config.relative_position_size,
            pair_size=config.pair_size,
        )
        self.token_bond_projection = nn.Linear(1, config.pair_size, bias=False)
        self.pair_recycle_norm = LayerNorm(config.pair_size)
        self.pair_recycle_projection = nn.Linear(config.pair_size, config.pair_size, bias=False)
        template_config = config.trunk.template_embedder
        self.template_embedder = RosettaFold3TemplateEmbedder(
            pair_size=config.pair_size,
            hidden_size=template_config.hidden_size,
            raw_template_size=template_config.raw_template_size,
            num_blocks=template_config.num_blocks,
            triangle_multiplication_hidden_size=template_config.triangle_multiplication_hidden_size,
            triangle_attention_head_size=template_config.triangle_attention_head_size,
            num_triangle_attention_heads=template_config.num_triangle_attention_heads,
            expansion=template_config.expansion,
            dropout=template_config.dropout,
            sigma_data=config.denoiser.sigma_data,
        )
        self.msa_module = RosettaFold3MsaModule(
            pair_size=config.pair_size,
            msa_config=config.trunk.msa_module,
            token_embedding_size=config.token_embedding_size,
        )
        self.single_recycle_norm = LayerNorm(config.single_size)
        self.single_recycle_projection = nn.Linear(config.single_size, config.single_size, bias=False)
        pairformer_config = config.trunk.pairformer_block
        self.pairformer_stack = PairformerStack(
            num_blocks=config.trunk.num_pairformer_blocks,
            single_size=config.single_size,
            pair_size=config.pair_size,
            triangle_multiplication_hidden_size=pairformer_config.triangle_multiplication.hidden_size,
            triangle_attention_head_size=pairformer_config.triangle_attention.head_size,
            num_triangle_attention_heads=pairformer_config.triangle_attention.num_attention_heads,
            num_pair_attention_heads=pairformer_config.attention_pair_bias.num_attention_heads,
            expansion=pairformer_config.expansion,
            dropout=pairformer_config.dropout,
            block=partial(
                RosettaFold3PairformerBlock,
                query_bias=pairformer_config.attention_pair_bias.query_bias,
                triangle_multiplication_bias=pairformer_config.triangle_multiplication.bias,
                ending_bias_pair_dims=(-2, -3),
            ),
        )
        self.distogram_head = DistogramHead(
            pair_size=config.pair_size,
            num_bins=config.distogram_head.num_distogram_bins,
        )
        denoiser_config = config.denoiser
        self.coordinate_denoiser = RosettaFold3DiffusionModule(
            sigma_data=denoiser_config.sigma_data,
            atom_hidden_size=config.atom_hidden_size,
            atom_pair_hidden_size=config.atom_pair_hidden_size,
            atom_feature_size=rest_feature_size,
            token_hidden_size=denoiser_config.token_hidden_size,
            single_size=config.single_size,
            pair_size=config.pair_size,
            token_embedding_size=config.token_embedding_size,
            token_feature_size=config.token_feature_size,
            relative_position_size=config.relative_position_size,
            max_relative_residue=config.relative_position_encoding.max_relative_residue,
            max_relative_chain=config.relative_position_encoding.max_relative_chain,
            prediction_type=denoiser_config.prediction_type,
            conditioning_config=denoiser_config.conditioning,
            atom_encoder_config=denoiser_config.atom_encoder,
            transformer_config=denoiser_config.transformer,
            atom_decoder_config=denoiser_config.atom_decoder,
        )
        confidence_config = config.confidence
        self.confidence_head = RosettaFold3ConfidenceHead(
            single_size=config.single_size,
            pair_size=config.pair_size,
            token_embedding_size=config.token_embedding_size,
            token_feature_size=config.token_feature_size,
            num_pairformer_blocks=confidence_config.num_pairformer_blocks,
            pairformer_config=confidence_config.pairformer,
            num_pae_bins=confidence_config.num_pae_bins,
            num_pde_bins=confidence_config.num_pde_bins,
            num_plddt_bins=confidence_config.num_plddt_bins,
            num_resolved_bins=confidence_config.num_resolved_bins,
            max_atoms_per_token=confidence_config.max_atoms_per_token,
            predicted_distance_bins=confidence_config.predicted_distance_bins,
            c_beta_distance_bins=confidence_config.c_beta_distance_bins,
            use_c_beta_distances=confidence_config.use_c_beta_distances,
            symmetrize_c_beta_logits=confidence_config.symmetrize_c_beta_logits,
            use_af3_style_binning_and_final_layer_norms=confidence_config.use_af3_style_binning_and_final_layer_norms,
            layer_norm_along_feature_dimension=confidence_config.layer_norm_along_feature_dimension,
        )
        self.post_init()

    def initialize_parameters(self) -> None:
        r"""Apply the non-default RF3 initializations owned by the model graph."""

        def initialize_xavier(linear: nn.Linear) -> None:
            nn.init.xavier_uniform_(linear.weight)
            if linear.bias is not None:
                nn.init.zeros_(linear.bias)

        for module in self.modules():
            if isinstance(module, RosettaFold3DiffusionAtomEncoder) and module.use_chiral_features:
                nn.init.zeros_(module.chiral_projection.weight)
            elif isinstance(module, RosettaFold3ConformerEmbeddingEncoder):
                nn.init.zeros_(module.output_projection.weight)
            elif isinstance(module, RosettaFold3ConditionedBlock):
                projection = cast(RosettaFold3GatedAttentionProjection, module.attention.projection)
                for linear in (
                    projection.query_projection,
                    projection.key_projection,
                    projection.value_projection,
                    projection.gate_projection,
                ):
                    initialize_xavier(linear)
                output_gate = cast(nn.Linear, module.output_gate_projection)
                if output_gate.bias is not None:
                    nn.init.constant_(output_gate.bias, -2.0)
                transition = cast(ConditionedTransition, module.transition)
                if transition.conditioning_gate_projection is not None:
                    nn.init.constant_(transition.conditioning_gate_projection.bias, -2.0)
            elif isinstance(module, RosettaFold3PairBiasedAttention):
                pair_projection = cast(GatedMultiheadAttentionProjection, module.attention.projection)
                for linear in (
                    pair_projection.query_projection,
                    pair_projection.key_projection,
                    pair_projection.value_projection,
                    pair_projection.gate_projection,
                ):
                    initialize_xavier(linear)
            elif isinstance(module, TriangleMultiplication):
                nn.init.kaiming_normal_(module.left_projection.weight, nonlinearity="linear")
                nn.init.kaiming_normal_(module.right_projection.weight, nonlinearity="linear")
            elif isinstance(module, TriangleAttention):
                nn.init.kaiming_normal_(module.bias_projection.weight, nonlinearity="linear")
                triangle_projection = cast(GatedMultiheadAttentionProjection, module.attention.projection)
                for linear in (
                    triangle_projection.query_projection,
                    triangle_projection.key_projection,
                    triangle_projection.value_projection,
                ):
                    initialize_xavier(linear)
                gate_projection = cast(nn.Linear, triangle_projection.gate_projection)
                nn.init.zeros_(gate_projection.weight)
                if gate_projection.bias is not None:
                    nn.init.ones_(gate_projection.bias)
                output_projection = cast(nn.Linear, triangle_projection.output_projection)
                nn.init.zeros_(output_projection.weight)
                if output_projection.bias is not None:
                    nn.init.zeros_(output_projection.bias)
            elif isinstance(module, RosettaFold3ConfidenceHead):
                for submodule in module.modules():
                    if isinstance(submodule, nn.Linear):
                        initialize_xavier(submodule)
        nn.init.zeros_(self.distogram_head.projection.weight)
        if self.distogram_head.projection.bias is not None:
            nn.init.zeros_(self.distogram_head.projection.bias)

    def forward(
        self,
        input: RosettaFold3Input,
        target: RosettaFold3StructureTarget,
        *,
        num_samples: int = 1,
        num_recycles: int | None = None,
        coordinate_augmentation: bool = True,
        augmentation_translation_scale: float = 1.0,
        compute_auxiliary_heads: bool = True,
        generator: torch.Generator | None = None,
    ) -> RosettaFold3Output | CoordinateDenoisingOutput:
        r"""
        Denoise randomly corrupted target coordinates for diffusion training.

        Args:
            input: Model features with batch, token, and atom axes ``(B, N, A)``.
            target: Heavy-atom truth-pool coordinates and their current atom-axis
                mapping.
            num_samples: Number ``S`` of independently corrupted copies per input.
            num_recycles: Number of trunk passes, including the initial pass. ``None`` uses the configured value.
            coordinate_augmentation: Whether to apply random rigid augmentation.
            augmentation_translation_scale: Standard deviation of augmentation
                translations in angstroms.
            compute_auxiliary_heads: Whether to compute the distogram and confidence
                heads. Disable for a diffusion-only objective.
            generator: Optional generator for MSA realization, rigid augmentation,
                noise levels, and Gaussian coordinate noise.

        Returns:
            The complete [`RosettaFold3Output`][] by default. When
                ``compute_auxiliary_heads=False``, only the denoised coordinates,
                augmented targets, and noise levels required by a diffusion objective
                are returned.

        Raises:
            InvalidRequestError: If ``num_samples`` or ``num_recycles`` is not positive.
        """
        dtype, device = self._model_dtype_device()
        num_samples = operator.index(num_samples)
        if num_samples < 1:
            fail("value_invalid", RequestRef("num_samples", str(num_samples)))
        num_recycles = self.config.num_recycles if num_recycles is None else num_recycles
        if num_recycles < 1:
            fail("value_invalid", RequestRef("num_recycles", str(num_recycles)))
        batch_size = _nested_batch_length(input.token_mask)
        if batch_size < 1:
            fail("value_invalid", RequestRef("batch_size", str(batch_size)), minimum=1)
        target_coordinates, target_mask = _gather_target_coordinates(
            target.coordinates,
            target.coordinate_mask,
            input.atom_index,
            input.atom_mask,
            dtype=dtype,
            device=device,
        )
        truth = torch.where(
            target_mask.unsqueeze(-1),
            target_coordinates,
            torch.zeros((), dtype=target_coordinates.dtype, device=target_coordinates.device),
        )
        flat_truth = repeat_batch(truth, num_samples)
        flat_mask = repeat_batch(target_mask, num_samples)
        raw_f, recycling, distogram = self._run_trunk(
            input,
            dtype=dtype,
            num_recycles=num_recycles,
            generator=generator,
        )
        augmented = _center_random_augmentation_nested(
            flat_truth,
            flat_mask,
            augmentation_translation_scale,
            generator=generator,
            augmentation=coordinate_augmentation,
        )
        levels = noise_scale_distribution(
            (batch_size * num_samples,),
            generator=generator,
            sigma_data=self.config.denoiser.sigma_data,
            device=device,
        ).to(device=device, dtype=dtype)
        noise = _draw_coordinate_noise(flat_truth, flat_mask, generator)
        level_scale = levels.reshape(-1, *((1,) * (augmented.dim() - 1)))
        x_noisy = augmented + level_scale * noise
        flat_raw = self._repeat_features(raw_f, num_samples)
        token_embedding = repeat_batch(recycling["token_embedding"], num_samples)
        single = repeat_batch(recycling["single"], num_samples)
        pair = repeat_batch(recycling["pair"], num_samples)
        x_pred = self.coordinate_denoiser(
            x_noisy,
            levels,
            flat_raw,
            token_embedding,
            single,
            pair,
        )
        noise_level = levels.reshape(batch_size, num_samples)
        noise_level_out: Tensor | NestedTensor
        if isinstance(input.atom_mask, NestedTensor) or isinstance(input.token_mask, NestedTensor):
            noise_level_out = _nested_rows(noise_level)
        else:
            noise_level_out = noise_level
        if not compute_auxiliary_heads:
            return CoordinateDenoisingOutput(
                coordinates=unflatten_batch(x_pred, (batch_size, num_samples)),
                augmented_target_coordinates=unflatten_batch(augmented, (batch_size, num_samples)),
                noise_level=noise_level_out,
                batch_size=[batch_size],
            )
        confidence = self._confidence(flat_raw, token_embedding, single, pair, x_pred)
        plddt_logits = _map_atom_logits(
            confidence["plddt_logits"], flat_raw["atom_to_token"], flat_raw["atom_token_index"]
        )
        resolved_logits = _map_atom_logits(
            confidence["resolved_logits"], flat_raw["atom_to_token"], flat_raw["atom_token_index"]
        )
        return RosettaFold3Output(  # type: ignore[call-arg]
            single=recycling["single"],
            pair=recycling["pair"],
            coordinates=unflatten_batch(x_pred, (batch_size, num_samples)),
            distogram_logits=distogram,
            plddt_logits=unflatten_batch(plddt_logits, (batch_size, num_samples)),
            pae_logits=unflatten_batch(confidence["pae_logits"], (batch_size, num_samples)),
            pde_logits=unflatten_batch(confidence["pde_logits"], (batch_size, num_samples)),
            resolved_logits=unflatten_batch(resolved_logits, (batch_size, num_samples)),
            augmented_target_coordinates=unflatten_batch(augmented, (batch_size, num_samples)),
            noise_level=noise_level_out,
            batch_size=[batch_size],
        )

    def denoise(
        self,
        input: RosettaFold3Input,
        *,
        noisy_coordinates: Tensor,
        noise_level: Tensor,
        num_recycles: int | None = None,
        generator: torch.Generator | None = None,
    ) -> RosettaFold3SamplingOutput:
        r"""
        Denoise atom coordinates at explicitly supplied EDM noise levels.

        Args:
            input: Model features with batch, token, and atom axes ``(B, N, A)``.
            noisy_coordinates: Noisy coordinates with shape ``(B, S, A, 3)`` in
                angstroms.
            noise_level: EDM noise standard deviations with shape ``(B, S)`` in
                angstroms.
            num_recycles: Number of trunk passes, including the initial pass. ``None`` uses the configured value.
            generator: Optional generator for per-recycle MSA realization.

        Returns:
            [`RosettaFold3SamplingOutput`][] with coordinates denoised at the supplied noise levels,
                final trunk representations, distogram logits, and confidence logits.

        Raises:
            InvalidRequestError: If ``num_recycles`` is not positive.
        """
        dtype, device = self._model_dtype_device()
        num_recycles = self.config.num_recycles if num_recycles is None else num_recycles
        if num_recycles < 1:
            fail("value_invalid", RequestRef("num_recycles", str(num_recycles)))
        batch_size = _nested_batch_length(input.token_mask)
        if batch_size < 1:
            fail("value_invalid", RequestRef("batch_size", str(batch_size)), minimum=1)
        flat_noisy, flat_levels, num_samples = _flatten_noisy_inputs(
            noisy_coordinates,
            noise_level,
            input=input,
            batch_size=batch_size,
            dtype=dtype,
            device=device,
        )
        raw_f, recycling, distogram = self._run_trunk(
            input,
            dtype=dtype,
            num_recycles=num_recycles,
            generator=generator,
        )
        flat_raw = self._repeat_features(raw_f, num_samples)
        token_embedding = repeat_batch(recycling["token_embedding"], num_samples)
        single = repeat_batch(recycling["single"], num_samples)
        pair = repeat_batch(recycling["pair"], num_samples)
        x_pred = self.coordinate_denoiser(
            flat_noisy,
            flat_levels,
            flat_raw,
            token_embedding,
            single,
            pair,
        )
        confidence = self._confidence(flat_raw, token_embedding, single, pair, x_pred)
        plddt_logits = _map_atom_logits(
            confidence["plddt_logits"], flat_raw["atom_to_token"], flat_raw["atom_token_index"]
        )
        resolved_logits = _map_atom_logits(
            confidence["resolved_logits"], flat_raw["atom_to_token"], flat_raw["atom_token_index"]
        )
        return RosettaFold3SamplingOutput(  # type: ignore[call-arg]
            single=recycling["single"],
            pair=recycling["pair"],
            coordinates=unflatten_batch(x_pred, (batch_size, num_samples)),
            distogram_logits=distogram,
            plddt_logits=unflatten_batch(plddt_logits, (batch_size, num_samples)),
            pae_logits=unflatten_batch(confidence["pae_logits"], (batch_size, num_samples)),
            pde_logits=unflatten_batch(confidence["pde_logits"], (batch_size, num_samples)),
            resolved_logits=unflatten_batch(resolved_logits, (batch_size, num_samples)),
            batch_size=[batch_size],
        )

    @torch.inference_mode()
    def sample(
        self,
        input: RosettaFold3Input,
        *,
        num_samples: int | None = 5,
        num_recycles: int | None = None,
        num_sampling_steps: int | None = None,
        churn_rate: float | None = None,
        noise_scale: float | None = None,
        step_scale: float | None = None,
        generator: torch.Generator | None = None,
    ) -> RosettaFold3SamplingOutput:
        r"""
        Sample atom coordinates and return raw predictions.

        Args:
            input: Model features with batch, token, and atom axes ``(B, N, A)``.
            num_samples: Number of coordinate samples. ``None`` uses five.
            num_recycles: Number of trunk passes, including the initial pass. ``None`` uses the configured value.
            num_sampling_steps: Number of diffusion transitions. ``None`` uses the configured value.
            churn_rate: Per-call extra-noise fraction. ``None`` uses the configured value.
            noise_scale: Per-call churn Gaussian noise scale. ``None`` uses the configured value.
            step_scale: Per-call solver-step multiplier. ``None`` uses the configured value.
            generator: Optional generator for MSA realization, initial coordinates,
                stochastic churn, and per-step rigid augmentations.

        Returns:
            [`RosettaFold3SamplingOutput`][] with sampled coordinates, final trunk representations,
                distogram logits, and confidence logits.

        Raises:
            InvalidRequestError: If a sampling count is not positive.
        """
        dtype, device = self._model_dtype_device()
        num_samples = 5 if num_samples is None else operator.index(num_samples)
        if num_samples < 1:
            fail("value_invalid", RequestRef("num_samples", str(num_samples)))
        num_recycles = self.config.num_recycles if num_recycles is None else num_recycles
        if num_recycles < 1:
            fail("value_invalid", RequestRef("num_recycles", str(num_recycles)))
        num_sampling_steps = (
            self.config.sampler.num_sampling_steps if num_sampling_steps is None else operator.index(num_sampling_steps)
        )
        if num_sampling_steps < 1:
            fail("value_invalid", RequestRef("num_sampling_steps", str(num_sampling_steps)))
        batch_size = _nested_batch_length(input.token_mask)
        if batch_size < 1:
            fail("value_invalid", RequestRef("batch_size", str(batch_size)), minimum=1)
        sampler = self._sampler(
            num_sampling_steps,
            churn_rate=churn_rate,
            noise_scale=noise_scale,
            step_scale=step_scale,
        )
        raw_f, recycling, distogram = self._run_trunk(
            input,
            dtype=dtype,
            num_recycles=num_recycles,
            generator=generator,
        )
        flat_raw = self._repeat_features(raw_f, num_samples)
        token_embedding = repeat_batch(recycling["token_embedding"], num_samples)
        single = repeat_batch(recycling["single"], num_samples)
        pair = repeat_batch(recycling["pair"], num_samples)
        with torch.autocast(device_type=device.type, enabled=False):
            rollout = sampler.sample(
                token_embedding=token_embedding,
                single=single,
                pair=pair,
                f=flat_raw,
                diffusion_module=self.coordinate_denoiser,
                diffusion_batch_size=1,
                generator=generator,
                augmentation=self.config.inference_augmentation,
                translation_scale=self.config.inference_augmentation_translation_scale,
            )
        x_pred = rollout["coordinates"]
        confidence = self._confidence(flat_raw, token_embedding, single, pair, x_pred)
        plddt_logits = _map_atom_logits(
            confidence["plddt_logits"], flat_raw["atom_to_token"], flat_raw["atom_token_index"]
        )
        resolved_logits = _map_atom_logits(
            confidence["resolved_logits"], flat_raw["atom_to_token"], flat_raw["atom_token_index"]
        )
        return RosettaFold3SamplingOutput(  # type: ignore[call-arg]
            single=recycling["single"],
            pair=recycling["pair"],
            coordinates=unflatten_batch(x_pred, (batch_size, num_samples)),
            distogram_logits=distogram,
            plddt_logits=unflatten_batch(plddt_logits, (batch_size, num_samples)),
            pae_logits=unflatten_batch(confidence["pae_logits"], (batch_size, num_samples)),
            pde_logits=unflatten_batch(confidence["pde_logits"], (batch_size, num_samples)),
            resolved_logits=unflatten_batch(resolved_logits, (batch_size, num_samples)),
            batch_size=[batch_size],
        )

    def _model_dtype_device(self) -> tuple[torch.dtype, torch.device]:
        weight = self.coordinate_denoiser.atom_encoder.atom_conditioner.atom_feature_projection.weight
        return weight.dtype, weight.device

    def _run_trunk(
        self,
        input: RosettaFold3Input,
        *,
        dtype: torch.dtype,
        num_recycles: int,
        generator: torch.Generator | None,
    ) -> tuple[dict[str, Any], dict[str, Tensor], Tensor]:
        r"""Build raw features, run the recycled trunk, and compute distogram logits."""
        raw_f = self._raw_features(
            input,
            dtype=dtype,
            num_recycles=num_recycles,
            generator=generator,
        )
        recycling = self._run_cycles(raw_f, num_recycles=num_recycles)
        distogram = self.distogram_head(recycling["pair"])
        return raw_f, recycling, distogram

    def _confidence(
        self,
        raw_f: Mapping[str, Any],
        token_embedding: Tensor,
        single: Tensor,
        pair: Tensor,
        coordinates: Tensor,
    ) -> dict[str, Tensor]:
        r"""Evaluate confidence logits over a flattened dense or nested batch."""
        return self.confidence_head(
            token_embedding,
            single,
            pair,
            coordinates,
            raw_f["seq"],
            raw_f["token_representative_atom_index"],
            raw_f["frame_atom_index"],
            token_mask=raw_f["token_mask"],
            pair_mask=raw_f["pair_mask"],
            atom_mask=raw_f["atom_mask"],
        )

    def _raw_features(
        self,
        input: RosettaFold3Input,
        *,
        dtype: torch.dtype,
        num_recycles: int,
        generator: torch.Generator | None,
    ) -> dict[str, Any]:
        r"""Build a batched, dense or nested raw RF3 feature mapping."""
        encoder = self.config.input_embeddings.input_feature_embedder.atom_attention_encoder
        return _build_rosettafold3_raw_features(
            input,
            dtype=dtype,
            msa_max_depth=self.config.msa_max_depth,
            msa_cycles=max(self.config.msa_stack_cycles, num_recycles),
            raw_msa_size=self.config.trunk.msa_module.msa_embedder.raw_msa_size,
            atom_features_config=self.config.atom_features,
            atom_feature_names=encoder.atom_features,
            num_distogram_bins=int(self.config.trunk.template_embedder.raw_template_size) - 2,
            atom_level_embedding_size=encoder.atom_level_embedding_size,
            atom_level_embedding_conformers=encoder.atom_level_embedding_conformers,
            generator=generator,
        )

    def _repeat_features(self, raw_f: Mapping[str, Any], num_samples: int) -> dict[str, Any]:
        r"""Repeat static batch features over the sample axis for flattened diffusion."""
        trunk_only = {
            "has_atom_level_embedding",
            "ref_pos",
            "ref_charge",
            "ref_mask",
            "ref_element",
            "ref_atom_name_chars",
            "ref_pos_ground_truth",
            "msa",
            "msa_stack",
            "msa_mask",
            "msa_mask_stack",
            "token_bonds",
            "has_distogram_condition",
            "distogram_condition_noise_scale",
            "distogram_condition",
        }
        return {
            key: repeat_batch(value, num_samples) if isinstance(value, (Tensor, NestedTensor)) else value
            for key, value in raw_f.items()
            if key not in trunk_only
        }

    def _embed_inputs(self, raw_f: Mapping[str, Any]) -> dict[str, Any]:
        r"""Build initial single and pair representations from raw features."""
        token_embedding = self.input_embeddings(raw_f)
        single_init = self.single_init_projection(token_embedding)
        pair_init = self.pair_left_projection(token_embedding).unsqueeze(-3) + self.pair_right_projection(
            token_embedding
        ).unsqueeze(-2)
        relative_buckets = generate_relative_position_features(
            residue_index=raw_f["residue_index"],
            chain_index=raw_f["chain_index"],
            entity_index=raw_f["entity_index"],
            symmetry_index=raw_f["symmetry_index"],
            token_index=raw_f["token_index"],
            cyclic_period=raw_f.get("cyclic_period"),
            max_relative_residue=self.config.relative_position_encoding.max_relative_residue,
            max_relative_chain=self.config.relative_position_encoding.max_relative_chain,
            chain_gate="same_entity",
            dtype=pair_init.dtype,
        )
        pair_init = pair_init + self.relative_position_embedder(relative_buckets).to(pair_init.dtype)
        pair_init = pair_init + self.token_bond_projection(raw_f["token_bonds"].unsqueeze(-1).to(pair_init.dtype))
        pair_mask = raw_f["pair_mask"]
        pair_init = pair_init * pair_mask.unsqueeze(-1).to(pair_init.dtype)
        return {
            "token_embedding": token_embedding,
            "single_init": single_init,
            "pair_init": pair_init,
            "relative_buckets": relative_buckets,
        }

    def _run_cycles(
        self,
        raw_f: Mapping[str, Any],
        *,
        num_recycles: int,
    ) -> dict[str, Tensor]:
        r"""Run the recycled trunk and return the final representations."""
        embedded = self._embed_inputs(raw_f)
        token_embedding = embedded["token_embedding"]
        single = torch.zeros_like(embedded["single_init"])
        pair = torch.zeros_like(embedded["pair_init"])
        pair_mask = raw_f["pair_mask"]
        token_mask = raw_f["token_mask"]
        msa_stack = raw_f.get("msa_stack")
        msa_mask_stack = raw_f.get("msa_mask_stack")
        grad_enabled = torch.is_grad_enabled()
        for cycle in range(num_recycles):
            last_recycle = cycle + 1 == num_recycles
            with torch.set_grad_enabled(grad_enabled and last_recycle):
                if torch.is_grad_enabled():
                    torch.clear_autocast_cache()
                pair = embedded["pair_init"] + self.pair_recycle_projection(
                    self.pair_recycle_norm(pair.to(dtype=embedded["pair_init"].dtype))
                )
                pair = pair * pair_mask.unsqueeze(-1).to(pair.dtype)
                pair = pair + self.template_embedder(raw_f, pair, pair_mask=pair_mask)
                msa = msa_stack[cycle] if msa_stack is not None else raw_f["msa"]
                msa_mask = msa_mask_stack[cycle] if msa_mask_stack is not None else raw_f["msa_mask"]
                pair = self.msa_module(
                    msa,
                    token_embedding,
                    pair,
                    msa_mask=msa_mask,
                    pair_mask=pair_mask,
                )
                single = embedded["single_init"] + self.single_recycle_projection(
                    self.single_recycle_norm(single.to(dtype=embedded["single_init"].dtype))
                )
                single, pair = self.pairformer_stack(single, pair, pair_mask=pair_mask)
                single = single * token_mask.unsqueeze(-1).to(single.dtype)
                pair = pair * pair_mask.unsqueeze(-1).to(pair.dtype)
        return {
            "token_embedding": token_embedding,
            "single": single,
            "pair": pair,
        }

    def _sampler(
        self,
        num_sampling_steps: int | None,
        *,
        churn_rate: float | None = None,
        noise_scale: float | None = None,
        step_scale: float | None = None,
    ) -> RosettaFold3DiffusionSampler:
        r"""Build the configured diffusion sampler at the requested step count and per-call overrides."""
        sampler_config = self.config.sampler
        if float(sampler_config.sigma_data) != float(self.config.denoiser.sigma_data):
            fail(
                "value_invalid",
                RequestRef("sampler.sigma_data", str(sampler_config.sigma_data)),
                model_sigma_data=self.config.denoiser.sigma_data,
            )
        options: dict[str, Any] = {
            "num_sampling_steps": (
                sampler_config.num_sampling_steps if num_sampling_steps is None else num_sampling_steps
            ),
            "min_time": sampler_config.min_time,
            "max_time": sampler_config.max_time,
            "sigma_data": self.config.denoiser.sigma_data,
            "max_noise_level": sampler_config.max_noise_level,
            "min_noise_level": sampler_config.min_noise_level,
            "schedule_exponent": sampler_config.schedule_exponent,
            "churn_rate": sampler_config.churn_rate if churn_rate is None else churn_rate,
            "min_churn_noise_level": sampler_config.min_churn_noise_level,
            "noise_scale": sampler_config.noise_scale if noise_scale is None else noise_scale,
            "step_scale": sampler_config.step_scale if step_scale is None else step_scale,
        }
        return RosettaFold3DiffusionSampler(**options)


class RosettaFold3InputEmbeddings(nn.Module):
    r"""Project atom features and concatenate them with per-token type and MSA-profile features."""

    def __init__(
        self,
        features: Sequence[str],
        single_size: int,
        atom_hidden_size: int,
        atom_pair_hidden_size: int,
        atom_feature_size: int,
        atom_features: Sequence[str],
        atom_transformer: RosettaFold3AtomTransformerConfig,
        use_inverse_squared_distance: bool,
        use_atom_level_embedding: bool,
        atom_level_embedding_size: int,
        atom_level_embedding_conformers: int,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.features = list(features)
        self.features_to_unsqueeze = ["deletion_mean"]
        self.atom_encoder = RosettaFold3PairformerAtomEncoder(
            token_size=single_size,
            atom_hidden_size=atom_hidden_size,
            atom_pair_hidden_size=atom_pair_hidden_size,
            atom_feature_size=atom_feature_size,
            atom_features=atom_features,
            atom_transformer=atom_transformer,
            use_inverse_squared_distance=use_inverse_squared_distance,
            use_atom_level_embedding=use_atom_level_embedding,
            atom_level_embedding_size=atom_level_embedding_size,
            atom_level_embedding_conformers=atom_level_embedding_conformers,
            backend=backend,
        )

    def forward(self, feature_map: Mapping[str, Any]) -> Tensor:
        token_hidden = self.atom_encoder(feature_map)
        parts = [token_hidden]
        for feature in self.features:
            value = feature_map[feature]
            if feature in self.features_to_unsqueeze and (value.ndim == 0 or value.shape[-1] != 1):
                value = value.unsqueeze(-1)
            parts.append(value.to(dtype=token_hidden.dtype))
        return torch.cat(parts, dim=-1)


class RosettaFold3AtomConditioner(AtomConditioner):
    r"""RF3 atom conditioner: source raw-charge projection without arcsinh rescaling."""

    def forward(
        self,
        atom_features: Tensor,
        *,
        reference_positions: Tensor,
        reference_charges: Tensor,
        reference_mask: Tensor,
    ) -> Tensor:
        absent = ~reference_mask.bool().unsqueeze(-1)
        reference_positions = project_coordinates(reference_positions, reference_mask.to(torch.bool))
        reference_charges = reference_charges.masked_fill(absent, 0)
        atom_features = atom_features.masked_fill(absent, 0)
        conditioning = self.reference_position_projection(reference_positions)
        conditioning = conditioning + self.reference_charge_projection(reference_charges)
        conditioning = conditioning + self.atom_feature_projection(atom_features)
        if isinstance(conditioning, NestedTensor):
            if not isinstance(reference_mask, NestedTensor):
                raise ValueError("packed atom conditioning requires a NestedTensor reference_mask")
            mask_values = reference_mask.values().unsqueeze(-1).to(device=conditioning.device, dtype=conditioning.dtype)
            return conditioning.packed_with_static_tail(conditioning.values() * mask_values)
        if isinstance(reference_mask, NestedTensor):
            raise ValueError("dense atom conditioning requires a dense reference_mask")
        return conditioning * reference_mask.reshape(*conditioning.shape[:-1], 1).to(
            device=conditioning.device, dtype=conditioning.dtype
        )


class RosettaFold3AtomPairEncoder(AtomPairEncoder):
    r"""Shared atom-pair encoder with optional RF3 inverse-distance legacy mode."""

    def __init__(
        self,
        atom_hidden_size: int,
        atom_pair_hidden_size: int,
        *,
        use_inverse_squared_distance: bool = True,
    ) -> None:
        super().__init__(atom_hidden_size, atom_pair_hidden_size)
        self.use_inverse_squared_distance = use_inverse_squared_distance

    def forward(
        self,
        atom_states: Tensor | NestedTensor,
        geometry: Any,
        pair: Tensor | NestedTensor | None = None,
    ) -> Tensor | NestedTensor:
        if self.use_inverse_squared_distance:
            return super().forward(atom_states, geometry, pair)
        info = geometry.window_info
        query, key = gather_atom_windows(atom_states, info)
        distance_vectors = geometry.distance_vectors
        valid = geometry.distance_mask
        prefix_ndim = max(query.dim() - 3, distance_vectors.dim() - 4)
        distance_vectors = insert_prefix_axes(distance_vectors, distance_vectors.dim() - 4, prefix_ndim)
        valid = insert_prefix_axes(valid, valid.dim() - 4, prefix_ndim)
        query = insert_prefix_axes(query, query.dim() - 3, prefix_ndim)
        key = insert_prefix_axes(key, key.dim() - 3, prefix_ndim)
        inverse_distance = 1 / (1 + torch.linalg.norm(distance_vectors, dim=-1, keepdim=True))
        valid_float = valid.to(dtype=distance_vectors.dtype)
        state = self.distance_vector_projection(distance_vectors) * valid_float
        state = state + self.inverse_distance_projection(inverse_distance) * valid_float
        state = state + self.distance_mask_projection(valid_float)
        state = (
            state
            + self.left_atom_projection(F.relu(query).unsqueeze(-2))
            + self.right_atom_projection(F.relu(key).unsqueeze(-3))
        )
        if pair is not None:
            pair_values = info.values(pair)
            pair_prefix_ndim = pair_values.dim() - 4
            target_ndim = max(prefix_ndim, pair_prefix_ndim)
            state = insert_prefix_axes(state, prefix_ndim, target_ndim)
            state = state + insert_prefix_axes(pair_values, pair_prefix_ndim, target_ndim)
        state = state + self.feed_forward(F.relu(state))
        return info.pack_like(atom_states, state)


class RosettaFold3ConformerEmbeddingEncoder(nn.Module):
    r"""Average learned per-conformer atom embeddings into one atom hidden state."""

    def __init__(
        self,
        atom_level_embedding_size: int,
        atom_pair_hidden_size: int,
        atom_hidden_size: int,
        num_conformers: int,
        dropout: float = 0.1,
        use_layer_norm: bool = True,
    ) -> None:
        super().__init__()
        self.num_conformers = num_conformers
        self.atom_level_embedding_size = atom_level_embedding_size
        width = atom_level_embedding_size
        self.hidden_projections = nn.ModuleList(
            [
                nn.Linear(width, width // 2),
                nn.Linear(width // 2, width // 4),
                nn.Linear(width // 4, width // 8),
                nn.Linear(width // 8, atom_pair_hidden_size),
            ]
        )
        self.dropout = nn.Dropout(dropout)
        self.output_projection = nn.Linear(
            num_conformers * atom_pair_hidden_size,
            atom_hidden_size,
            bias=False,
        )
        self.output_norm: nn.Module = LayerNorm(atom_hidden_size) if use_layer_norm else nn.Identity()

    def forward(self, atom_level_embeddings: Tensor) -> Tensor:
        r"""Encode exactly the configured number of conformer embeddings without zero padding."""
        if len(atom_level_embeddings.shape) < 3:
            raise ValueError("atom_level_embeddings must have shape (..., n_conformers, n_atom, dim)")
        if atom_level_embeddings.shape[-3] != self.num_conformers:
            raise ValueError(
                f"Number of conformers must be {self.num_conformers}, got {atom_level_embeddings.shape[-3]}"
            )
        if atom_level_embeddings.shape[-1] > self.atom_level_embedding_size:
            atom_level_embeddings = atom_level_embeddings[..., : self.atom_level_embedding_size]
        elif atom_level_embeddings.shape[-1] < self.atom_level_embedding_size:
            raise ValueError(
                f"Atom-level embedding dimension {atom_level_embeddings.shape[-1]} is less than "
                f"the expected dimension {self.atom_level_embedding_size}"
            )
        processed: Tensor | NestedTensor = atom_level_embeddings
        for index, projection in enumerate(self.hidden_projections):
            processed = projection(processed)
            if index + 1 < len(self.hidden_projections):
                processed = self.dropout(F.relu(processed))
        reshaped = processed.movedim(-3, -2).flatten(-2)
        return self.output_norm(self.output_projection(reshaped))


class RosettaFold3AtomAttentionEncoder(nn.Module):
    r"""Shared RF3 atom conditioning, local geometry, pair encoding, and bias projection."""

    def __init__(
        self,
        *,
        atom_hidden_size: int,
        atom_pair_hidden_size: int,
        atom_feature_size: int,
        num_blocks: int,
        num_attention_heads: int,
        num_query_atoms: int,
        num_key_atoms: int,
        use_inverse_squared_distance: bool,
        use_atom_level_embedding: bool,
        atom_level_embedding_size: int,
        atom_level_embedding_conformers: int,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.atom_hidden_size = atom_hidden_size
        self.atom_pair_hidden_size = atom_pair_hidden_size
        self.use_atom_level_embedding = use_atom_level_embedding
        self.windowing = LocalAtomWindowing(num_query_atoms, num_key_atoms)
        self.atom_conditioner = RosettaFold3AtomConditioner(atom_feature_size, atom_hidden_size)
        if self.use_atom_level_embedding:
            self.atom_level_embedding_encoder = RosettaFold3ConformerEmbeddingEncoder(
                atom_level_embedding_size=atom_level_embedding_size,
                atom_pair_hidden_size=atom_pair_hidden_size,
                atom_hidden_size=atom_hidden_size,
                num_conformers=atom_level_embedding_conformers,
            )
        self.atom_pair_encoder = RosettaFold3AtomPairEncoder(
            atom_hidden_size,
            atom_pair_hidden_size,
            use_inverse_squared_distance=use_inverse_squared_distance,
        )
        self.pair_bias_projection = PerBlockPairBiasProjection(
            pair_size=atom_pair_hidden_size,
            num_blocks=num_blocks,
            num_attention_heads=num_attention_heads,
            bias=True,
            backend=backend,
        )

    def _conditioning(self, feature_map: Mapping[str, Any]) -> Tensor:
        conditioning = self.atom_conditioner(
            feature_map["atom_features_1d"],
            reference_positions=feature_map["reference_positions"],
            reference_charges=feature_map["reference_charges"],
            reference_mask=feature_map["reference_mask"],
        )
        if self.use_atom_level_embedding:
            embedding = feature_map.get("atom_level_embedding")
            if embedding is not None:
                encoded = self.atom_level_embedding_encoder(embedding).to(conditioning.dtype)
                embed_mask = feature_map["atom_level_embedding_mask"].to(encoded.dtype).unsqueeze(-1)
                conditioning = conditioning + encoded * embed_mask
        return conditioning

    def _geometry(self, feature_map: Mapping[str, Any]) -> Any:
        return self.windowing(
            feature_map["reference_positions"],
            feature_map["reference_space_id"],
            feature_map["atom_mask"],
            feature_map["reference_mask"],
        )


class RosettaFold3PairformerAtomEncoder(RosettaFold3AtomAttentionEncoder):
    r"""Encode reference atom features into token inputs for the recycled trunk."""

    def __init__(
        self,
        *,
        token_size: int,
        atom_hidden_size: int,
        atom_pair_hidden_size: int,
        atom_feature_size: int,
        atom_features: Sequence[str],
        atom_transformer: RosettaFold3AtomTransformerConfig,
        use_inverse_squared_distance: bool,
        use_atom_level_embedding: bool,
        atom_level_embedding_size: int,
        atom_level_embedding_conformers: int,
        backend: str = "auto",
    ) -> None:
        del atom_features
        block = atom_transformer.transformer.block
        super().__init__(
            atom_hidden_size=atom_hidden_size,
            atom_pair_hidden_size=atom_pair_hidden_size,
            atom_feature_size=atom_feature_size,
            num_blocks=atom_transformer.transformer.num_blocks,
            num_attention_heads=block.num_attention_heads,
            num_query_atoms=atom_transformer.num_query_atoms,
            num_key_atoms=atom_transformer.num_key_atoms,
            use_inverse_squared_distance=use_inverse_squared_distance,
            use_atom_level_embedding=use_atom_level_embedding,
            atom_level_embedding_size=atom_level_embedding_size,
            atom_level_embedding_conformers=atom_level_embedding_conformers,
            backend=backend,
        )
        self.encoder = AtomToTokenEncoder(
            atom_hidden_size,
            token_size,
            atom_transformer.transformer.num_blocks,
            block.num_attention_heads,
            block=cast(
                Any,
                partial(
                    RosettaFold3ConditionedBlock,
                    transition_expansion=block.transition_expansion,
                    query_bias=block.query_bias,
                    query_key_normalization=block.query_key_normalization,
                    separate_residual_connections=block.separate_residual_connections,
                ),
            ),
            backend=backend,
        )

    def forward(self, feature_map: Mapping[str, Any]) -> Tensor:
        atom_mask = feature_map["atom_mask"]
        token_mask = feature_map["token_mask"]
        geometry = self._geometry(feature_map)
        conditioning = self._conditioning(feature_map)
        atom_pair = self.atom_pair_encoder(conditioning, geometry)
        bias = self.pair_bias_projection(atom_pair)
        token = self.encoder(
            conditioning,
            bias,
            atom_mask,
            feature_map["atom_to_token"],
            feature_map["token_features"][..., :1],
            geometry.window_info,
        )
        return token * token_mask.unsqueeze(-1).to(token.dtype)


class RosettaFold3DiffusionAtomEncoder(RosettaFold3AtomAttentionEncoder):
    r"""Encode noisy and reference atom geometry for the diffusion module."""

    def __init__(
        self,
        *,
        token_size: int,
        trunk_single_size: int,
        pair_size: int,
        atom_hidden_size: int,
        atom_pair_hidden_size: int,
        atom_feature_size: int,
        atom_features: Sequence[str],
        atom_transformer: RosettaFold3AtomTransformerConfig,
        use_inverse_squared_distance: bool,
        use_chiral_features: bool,
        stop_gradient_on_chiral_center: bool,
        use_atom_level_embedding: bool,
        atom_level_embedding_size: int,
        atom_level_embedding_conformers: int,
        backend: str = "auto",
    ) -> None:
        del atom_features
        block = atom_transformer.transformer.block
        super().__init__(
            atom_hidden_size=atom_hidden_size,
            atom_pair_hidden_size=atom_pair_hidden_size,
            atom_feature_size=atom_feature_size,
            num_blocks=atom_transformer.transformer.num_blocks,
            num_attention_heads=block.num_attention_heads,
            num_query_atoms=atom_transformer.num_query_atoms,
            num_key_atoms=atom_transformer.num_key_atoms,
            use_inverse_squared_distance=use_inverse_squared_distance,
            use_atom_level_embedding=use_atom_level_embedding,
            atom_level_embedding_size=atom_level_embedding_size,
            atom_level_embedding_conformers=atom_level_embedding_conformers,
            backend=backend,
        )
        self.use_chiral_features = use_chiral_features
        self.stop_gradient_on_chiral_center = stop_gradient_on_chiral_center
        self.trunk_conditioning = TrunkToAtomConditioning(
            trunk_single_size,
            pair_size,
            atom_hidden_size,
            atom_pair_hidden_size,
            bias=True,
            backend=backend,
        )
        self.encoder = CoordinateAtomToTokenEncoder(
            atom_hidden_size,
            token_size,
            atom_transformer.transformer.num_blocks,
            block.num_attention_heads,
            block=cast(
                Any,
                partial(
                    RosettaFold3ConditionedBlock,
                    transition_expansion=block.transition_expansion,
                    query_bias=block.query_bias,
                    query_key_normalization=block.query_key_normalization,
                    separate_residual_connections=block.separate_residual_connections,
                ),
            ),
            backend=backend,
        )
        if self.use_chiral_features:
            self.chiral_projection = nn.Linear(3, atom_hidden_size, bias=False)
        ordered = ["windowing", "atom_conditioner"]
        if self.use_atom_level_embedding:
            ordered.append("atom_level_embedding_encoder")
        ordered.extend(["trunk_conditioning", "atom_pair_encoder", "pair_bias_projection"])
        if self.use_chiral_features:
            ordered.append("chiral_projection")
        ordered.append("encoder")
        modules = vars(self)["_modules"]
        self._modules = {name: modules[name] for name in ordered}

    def forward(
        self,
        feature_map: Mapping[str, Any],
        noisy_positions: Tensor | NestedTensor,
        trunk_single: Tensor | NestedTensor,
        trunk_pair: Tensor | NestedTensor,
    ) -> tuple[Tensor | NestedTensor, Tensor | NestedTensor, Tensor | NestedTensor, Tensor | NestedTensor]:
        geometry = self._geometry(feature_map)
        base_conditioning = self._conditioning(feature_map)
        conditioning, local_pair = self.trunk_conditioning(
            base_conditioning,
            trunk_single,
            trunk_pair,
            feature_map["atom_to_token"],
            geometry.window_info,
        )
        pair = self.atom_pair_encoder(conditioning, geometry, local_pair)
        bias = self.pair_bias_projection(pair)
        atom_query = base_conditioning
        if self.use_chiral_features:
            chiral_gradient = _chiral_gradient_batched(
                noisy_positions.detach(),
                feature_map.get("chiral_centers"),
                feature_map.get("chiral_center_dihedral_angles"),
                self.stop_gradient_on_chiral_center,
                feature_map["atom_mask"],
            ).nan_to_num()
            atom_query = atom_query + self.chiral_projection(chiral_gradient.to(atom_query.dtype))
        token, atom_query_out = self.encoder(
            noisy_positions,
            atom_query,
            conditioning,
            bias,
            feature_map["atom_mask"],
            feature_map["atom_to_token"],
            feature_map["token_features"][..., :1],
            geometry.window_info,
        )
        return token, atom_query_out, conditioning, pair


class RosettaFold3GatedAttentionProjection(GatedMultiheadAttentionProjection):
    r"""RF3 gated attention projection with hidden-width query/key layer normalization."""

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int = 16,
        *,
        query_bias: bool = False,
        query_key_normalization: bool = True,
        backend: str = "auto",
    ) -> None:
        super().__init__(
            hidden_size,
            num_attention_heads=num_attention_heads,
            query_bias=query_bias,
            output_bias=False,
            gate_bias=False,
        )
        self.query_key_normalization = query_key_normalization
        if query_key_normalization:
            self.query_norm = LayerNorm(hidden_size, backend=backend)
            self.key_norm = LayerNorm(hidden_size, backend=backend)

    def project_heads(self, query: Tensor, key: Tensor, value: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        query_projection = self.query_projection(query)
        key_projection = self.key_projection(key)
        value_projection = self.value_projection(value)
        if self.query_key_normalization:
            query_projection = self.query_norm(query_projection)
            key_projection = self.key_norm(key_projection)
        heads = (self.num_attention_heads, self.head_size)
        if isinstance(query_projection, NestedTensor):
            return (
                query_projection.unflatten(-1, heads),
                key_projection.unflatten(-1, heads),
                value_projection.unflatten(-1, heads),
            )
        return (
            query_projection.view(*query_projection.shape[:-1], *heads),
            key_projection.view(*key_projection.shape[:-1], *heads),
            value_projection.view(*value_projection.shape[:-1], *heads),
        )


class RosettaFold3ConditionedBlock(ConditionedTransformerEncoderBlock):
    r"""RF3 conditioned Transformer block with configurable residual topology and q/k norms."""

    def __init__(
        self,
        hidden_size: int,
        conditioning_size: int,
        num_attention_heads: int,
        *,
        transition_expansion: int = 2,
        query_bias: bool = False,
        query_key_normalization: bool = True,
        separate_residual_connections: bool = False,
        backend: str = "auto",
    ) -> None:
        self._query_bias = query_bias
        self._query_key_normalization = query_key_normalization
        self._separate_residual_connections = separate_residual_connections
        super().__init__(
            hidden_size,
            conditioning_size,
            num_attention_heads,
            transition=partial(ConditionedTransition, expansion=transition_expansion),
            backend=backend,
        )

    def attention_projection(
        self, hidden_size: int, num_attention_heads: int, backend: str
    ) -> GatedMultiheadAttentionProjection:
        return RosettaFold3GatedAttentionProjection(
            hidden_size,
            num_attention_heads,
            query_bias=self._query_bias,
            query_key_normalization=self._query_key_normalization,
            backend=backend,
        )

    def forward(
        self,
        hidden: Tensor,
        conditioning: Tensor,
        bias: Tensor,
        attention_mask: Tensor | None = None,
        to_keys: Any = None,
    ) -> Tensor:
        normalized = self.conditioned_norm(hidden, conditioning)
        update = attention_update(
            normalized,
            normalized,
            conditioning,
            bias,
            attention_mask,
            to_keys,
            attention=self.attention,
            output_gate_projection=self.output_gate_projection,
        )
        if not self._separate_residual_connections:
            return hidden + update + self.transition(hidden, conditioning)
        hidden = hidden + update
        return hidden + self.transition(hidden, conditioning)


class RosettaFold3DiffusionTransformer(ConditionedTransformerEncoder):
    r"""Stack of RF3 token or atom diffusion blocks with per-block pair attention biases."""

    def __init__(
        self,
        token_hidden_size: int,
        conditioning_size: int,
        pair_size: int,
        num_blocks: int,
        block_config: RosettaFold3DiffusionTransformerBlockConfig,
        num_query_atoms: int = 32,
        num_key_atoms: int = 128,
        backend: str = "auto",
    ) -> None:
        del num_query_atoms, num_key_atoms
        super().__init__(
            num_blocks=num_blocks,
            num_attention_heads=block_config.num_attention_heads,
            hidden_size=token_hidden_size,
            conditioning_size=conditioning_size,
            block=partial(
                RosettaFold3ConditionedBlock,
                transition_expansion=block_config.transition_expansion,
                query_bias=block_config.query_bias,
                query_key_normalization=block_config.query_key_normalization,
                separate_residual_connections=bool(block_config.separate_residual_connections),
            ),
            backend=backend,
        )
        blocks = self.blocks
        self._modules.pop("blocks", None)
        self.pair_size = pair_size
        self.pair_bias_projection = PerBlockPairBiasProjection(
            pair_size=pair_size,
            num_blocks=num_blocks,
            num_attention_heads=block_config.num_attention_heads,
            bias=True,
            backend=backend,
        )
        self.blocks = blocks

    def forward(  # type: ignore[override]
        self,
        hidden: Tensor,
        conditioning: Tensor,
        pair: Tensor,
        pair_mask: Tensor | None = None,
    ) -> Tensor:
        if not self.blocks:
            return hidden
        bias = self.pair_bias_projection(pair)
        bias = torch.unflatten(bias, -1, (len(self.blocks), bias.shape[-1] // len(self.blocks)))
        checkpoint = self._gradient_checkpointing_func if _checkpoint_enabled(self) else None
        for index, block in enumerate(self.blocks):
            block_bias = bias[..., index, :]
            if checkpoint is not None:
                hidden = checkpoint(block.__call__, hidden, conditioning, block_bias, pair_mask, None)
            else:
                hidden = block(hidden, conditioning, block_bias, pair_mask)
        return hidden


class RosettaFold3AtomAttentionDecoder(TokenToAtomDecoder):
    r"""Shared token-to-atom decoder with RF3 per-block pair attention projection."""

    def __init__(
        self,
        token_hidden_size: int,
        atom_hidden_size: int,
        atom_pair_hidden_size: int,
        atom_transformer: RosettaFold3AtomTransformerConfig,
        num_attention_heads: int | None = None,
        backend: str = "auto",
    ) -> None:
        block = atom_transformer.transformer.block
        heads = block.num_attention_heads if num_attention_heads is None else num_attention_heads
        super().__init__(
            token_hidden_size,
            atom_hidden_size,
            atom_transformer.transformer.num_blocks,
            heads,
            block=cast(
                Any,
                partial(
                    RosettaFold3ConditionedBlock,
                    transition_expansion=block.transition_expansion,
                    query_bias=block.query_bias,
                    query_key_normalization=block.query_key_normalization,
                    separate_residual_connections=block.separate_residual_connections,
                ),
            ),
            bias=True,
            backend=backend,
        )
        pair_bias_projection = PerBlockPairBiasProjection(
            pair_size=atom_pair_hidden_size,
            num_blocks=atom_transformer.transformer.num_blocks,
            num_attention_heads=heads,
            bias=True,
            backend=backend,
        )
        inherited = vars(self)["_modules"]
        self._modules = {}
        self.pair_bias_projection = pair_bias_projection
        self._modules.update(inherited)

    def forward(
        self,
        token: Tensor | NestedTensor,
        atom_query: Tensor | NestedTensor,
        atom_conditioning: Tensor | NestedTensor,
        atom_pair: Tensor | NestedTensor,
        atom_mask: Tensor | NestedTensor,
        atom_to_token: Tensor | NestedTensor,
        window_info: Any,
    ) -> Tensor | NestedTensor:
        bias = self.pair_bias_projection(atom_pair)
        return super().forward(
            token,
            atom_query,
            atom_conditioning,
            bias,
            atom_mask,
            atom_to_token,
            window_info,
        )


class RosettaFold3PairBiasedAttention(PairBiasedSelfAttention):
    r"""Shared pair-biased single attention with RF3's configurable query bias."""

    def __init__(
        self,
        single_size: int,
        pair_size: int,
        num_attention_heads: int,
        query_bias: bool = False,
        backend: str = "auto",
    ) -> None:
        nn.Module.__init__(self)
        self.hidden_norm = LayerNorm(single_size, backend=backend)
        self.pair_norm = LayerNorm(pair_size, bias=True, backend=backend)
        self.bias_projection = nn.Linear(pair_size, num_attention_heads, bias=False)
        self.attention = MultiheadAttention(
            GatedMultiheadAttentionProjection(
                single_size,
                num_attention_heads=num_attention_heads,
                query_bias=query_bias,
                output_bias=False,
                gate_bias=False,
            ),
            backend=backend,
        )


class RosettaFold3TriangleMultiplication(TriangleMultiplication):
    r"""Shared triangle multiplication with RF3's row-count normalization."""

    def __init__(
        self,
        pair_size: int,
        hidden_size: int,
        *,
        direction: Literal["incoming", "outgoing"],
        bias: bool = True,
        backend: str = "auto",
    ) -> None:
        super().__init__(
            pair_size=pair_size,
            hidden_size=hidden_size,
            direction=direction,
            projection_bias=False,
            backend=backend,
        )
        if not bias:
            self.input_norm.bias = None  # type: ignore[assignment]
            self.output_norm.bias = None  # type: ignore[assignment]

    def forward(
        self,
        pair: Tensor | NestedTensor,
        pair_mask: Tensor | NestedTensor | None = None,
        *,
        chunk_size: int | None = None,
    ) -> Tensor | NestedTensor:
        length = pair.shape[-2]
        return dispatch_triangle_multiplication(
            pair,
            pair_mask,
            direction=self.direction,
            input_norm_weight=self.input_norm.weight,
            input_norm_bias=self.input_norm.bias,
            left_value_weight=self.left_projection.weight,
            left_gate_weight=self.left_gate_projection.weight,
            right_value_weight=self.right_projection.weight / float(length),
            right_gate_weight=self.right_gate_projection.weight,
            output_norm_weight=self.output_norm.weight,
            output_norm_bias=self.output_norm.bias,
            output_weight=self.output_projection.weight,
            output_gate_weight=self.gate_projection.weight,
            input_norm_eps=self.input_norm.eps,
            output_norm_eps=self.output_norm.eps,
            backend=self.backend,
            left_value_bias=self.left_projection.bias,
            left_gate_bias=self.left_gate_projection.bias,
            right_value_bias=self.right_projection.bias,
            right_gate_bias=self.right_gate_projection.bias,
            output_bias=self.output_projection.bias,
            output_gate_bias=self.gate_projection.bias,
            chunk_size=self.chunk_size if chunk_size is None else chunk_size,
        )


class RosettaFold3PairUpdateBlock(TrianglePairUpdateBlock):
    r"""Shared triangle pair update block with RF3 attention biases and dropout axes."""

    def __init__(
        self,
        pair_size: int,
        triangle_multiplication_hidden_size: int = 128,
        triangle_attention_head_size: int = 32,
        num_triangle_attention_heads: int = 4,
        expansion: int = 4,
        dropout: float = 0.25,
        *,
        triangle_multiplication_outgoing_hidden_size: int | None = None,
        triangle_multiplication_incoming_hidden_size: int | None = None,
        triangle_attention_starting_head_size: int | None = None,
        triangle_attention_starting_heads: int | None = None,
        triangle_attention_ending_head_size: int | None = None,
        triangle_attention_ending_heads: int | None = None,
        triangle_multiplication_bias: bool = True,
        triangle_multiplication_outgoing_bias: bool | None = None,
        triangle_multiplication_incoming_bias: bool | None = None,
        ending_bias_pair_dims: tuple[int, int] = (-2, -3),
        backend: str = "auto",
    ) -> None:
        out_bias = (
            triangle_multiplication_bias
            if triangle_multiplication_outgoing_bias is None
            else triangle_multiplication_outgoing_bias
        )
        in_bias = (
            triangle_multiplication_bias
            if triangle_multiplication_incoming_bias is None
            else triangle_multiplication_incoming_bias
        )
        out_hidden = (
            triangle_multiplication_hidden_size
            if triangle_multiplication_outgoing_hidden_size is None
            else triangle_multiplication_outgoing_hidden_size
        )
        in_hidden = (
            triangle_multiplication_hidden_size
            if triangle_multiplication_incoming_hidden_size is None
            else triangle_multiplication_incoming_hidden_size
        )
        start_head_size = (
            triangle_attention_head_size
            if triangle_attention_starting_head_size is None
            else triangle_attention_starting_head_size
        )
        start_heads = (
            num_triangle_attention_heads
            if triangle_attention_starting_heads is None
            else triangle_attention_starting_heads
        )
        end_head_size = (
            triangle_attention_head_size
            if triangle_attention_ending_head_size is None
            else triangle_attention_ending_head_size
        )
        end_heads = (
            num_triangle_attention_heads if triangle_attention_ending_heads is None else triangle_attention_ending_heads
        )
        super().__init__(
            pair_size=pair_size,
            triangle_multiplication_hidden_size=triangle_multiplication_hidden_size,
            triangle_attention_head_size=triangle_attention_head_size,
            num_triangle_attention_heads=num_triangle_attention_heads,
            expansion=expansion,
            dropout=dropout,
            ending_bias_pair_dims=ending_bias_pair_dims,
            backend=backend,
        )
        self.triangle_multiplication_outgoing = RosettaFold3TriangleMultiplication(
            pair_size=pair_size,
            hidden_size=out_hidden,
            direction="outgoing",
            bias=out_bias,
            backend=backend,
        )
        self.triangle_multiplication_incoming = RosettaFold3TriangleMultiplication(
            pair_size=pair_size,
            hidden_size=in_hidden,
            direction="incoming",
            bias=in_bias,
            backend=backend,
        )
        self.triangle_attention_starting_node = TriangleAttention(
            pair_size=pair_size,
            head_size=start_head_size,
            num_attention_heads=start_heads,
            output_bias=True,
            gate_bias=True,
            gate_bias_init=1.0,
            bias_pair_dims=(-3, -2),
            backend=backend,
        )
        self.triangle_attention_ending_node = TriangleAttention(
            pair_size=pair_size,
            head_size=end_head_size,
            num_attention_heads=end_heads,
            output_bias=True,
            gate_bias=True,
            gate_bias_init=1.0,
            bias_pair_dims=ending_bias_pair_dims,
            backend=backend,
        )
        self.rowwise_dropout = AxialDropout(broadcast_dim=-2, probability=dropout)
        self.columnwise_dropout = AxialDropout(broadcast_dim=-3, probability=dropout)
        ordered = [
            "triangle_multiplication_outgoing",
            "rowwise_dropout",
            "triangle_multiplication_incoming",
            "triangle_attention_starting_node",
            "triangle_attention_ending_node",
            "columnwise_dropout",
            "transition",
        ]
        modules = vars(self)["_modules"]
        self._modules = {name: modules[name] for name in ordered}

    def _triangle_update(
        self,
        pair: Tensor,
        pair_mask: Tensor | None = None,
        *,
        inplace_first: bool = False,
    ) -> Tensor:
        del inplace_first
        pair = pair + self.rowwise_dropout(self.triangle_multiplication_outgoing(pair, pair_mask=pair_mask))
        pair = pair + self.rowwise_dropout(self.triangle_multiplication_incoming(pair, pair_mask=pair_mask))
        pair = pair + self.rowwise_dropout(self.triangle_attention_starting_node(pair, pair_mask=pair_mask))
        end_pair_mask = None if pair_mask is None else pair_mask.transpose(-1, -2)
        ending_update = self.triangle_attention_ending_node(pair.transpose(-3, -2), pair_mask=end_pair_mask)
        return pair + self.columnwise_dropout(ending_update.transpose(-3, -2))


class RosettaFold3PairformerBlock(PairformerBlock):
    r"""RF3 Pairformer block using shared pair and single primitives."""

    def __init__(
        self,
        single_size: int,
        pair_size: int,
        triangle_multiplication_hidden_size: int,
        triangle_attention_head_size: int,
        num_triangle_attention_heads: int,
        num_pair_attention_heads: int,
        expansion: int,
        dropout: float,
        *,
        query_bias: bool = False,
        triangle_multiplication_bias: bool = True,
        ending_bias_pair_dims: tuple[int, int] = (-2, -3),
        backend: str = "auto",
    ) -> None:
        self._query_bias = query_bias
        self._triangle_multiplication_bias = triangle_multiplication_bias
        super().__init__(
            single_size=single_size,
            pair_size=pair_size,
            triangle_multiplication_hidden_size=triangle_multiplication_hidden_size,
            triangle_attention_head_size=triangle_attention_head_size,
            num_triangle_attention_heads=num_triangle_attention_heads,
            num_pair_attention_heads=num_pair_attention_heads,
            expansion=expansion,
            dropout=dropout,
            ending_bias_pair_dims=ending_bias_pair_dims,
            backend=backend,
        )
        self.pair_attention = RosettaFold3PairBiasedAttention(
            single_size=single_size,
            pair_size=pair_size,
            num_attention_heads=num_pair_attention_heads,
            query_bias=query_bias,
            backend=backend,
        )

    def build_pair_update(
        self,
        *,
        pair_size: int,
        triangle_multiplication_hidden_size: int,
        triangle_attention_head_size: int,
        num_triangle_attention_heads: int,
        expansion: int,
        dropout: float,
        ending_bias_pair_dims: tuple[int, int] = (-3, -2),
        backend: str = "auto",
    ) -> TrianglePairUpdateBlock:
        return RosettaFold3PairUpdateBlock(
            pair_size=pair_size,
            triangle_multiplication_hidden_size=triangle_multiplication_hidden_size,
            triangle_attention_head_size=triangle_attention_head_size,
            num_triangle_attention_heads=num_triangle_attention_heads,
            expansion=expansion,
            dropout=dropout,
            triangle_multiplication_bias=self._triangle_multiplication_bias,
            ending_bias_pair_dims=ending_bias_pair_dims,
            backend=backend,
        )


class RosettaFold3MsaEmbedder(nn.Module):
    r"""Project raw MSA rows and add the single-input projection."""

    def __init__(self, raw_msa_size: int, token_embedding_size: int, msa_size: int) -> None:
        super().__init__()
        self.msa_projection = nn.Linear(raw_msa_size, msa_size, bias=False)
        self.token_projection = nn.Linear(token_embedding_size, msa_size, bias=False)

    def forward(
        self,
        msa: Tensor | NestedTensor,
        token_embedding: Tensor | NestedTensor,
        msa_mask: Tensor | NestedTensor | None = None,
    ) -> Tensor | NestedTensor:
        projected = self.msa_projection(msa) + self.token_projection(token_embedding).unsqueeze(-3)
        if msa_mask is not None:
            projected = projected * msa_mask.unsqueeze(-1).to(projected.dtype)
        return projected


class RosettaFold3MsaModule(nn.Module):
    r"""RF3 MSA module using shared MSA, transition, and pair-update operators."""

    def __init__(
        self,
        pair_size: int,
        msa_config: RosettaFold3MsaModuleConfig,
        token_embedding_size: int,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.num_blocks = msa_config.num_blocks
        self.msa_size = msa_config.msa_size
        self.msa_embedder = RosettaFold3MsaEmbedder(
            raw_msa_size=msa_config.msa_embedder.raw_msa_size,
            token_embedding_size=token_embedding_size,
            msa_size=msa_config.msa_size,
        )
        self.outer_product = OuterProductMeanBase(
            msa_size=msa_config.msa_size,
            hidden_size=msa_config.outer_product.outer_product_size,
            pair_size=pair_size,
            denominator_eps=0.0,
            divide_before_projection=True,
            clamp_denominator=False,
            projection_bias=True,
            backend=backend,
        )
        weighted = msa_config.pair_weighted_averaging
        self.pair_weighted_averaging = MsaPairWeightedAveraging(
            msa_size=msa_config.msa_size,
            pair_size=pair_size,
            num_attention_heads=weighted.num_attention_heads,
            head_size=weighted.head_size,
            backend=backend,
        )
        self.msa_dropout = AxialDropout(broadcast_dim=-2, probability=msa_config.msa_dropout)
        self.msa_transition = Transition(
            msa_config.msa_size,
            expansion=msa_config.msa_transition.expansion,
            backend=backend,
        )
        outgoing = msa_config.triangle_multiplication_outgoing
        incoming = msa_config.triangle_multiplication_incoming
        starting = msa_config.triangle_attention_starting
        ending = msa_config.triangle_attention_ending
        self.pair_update = RosettaFold3PairUpdateBlock(
            pair_size=pair_size,
            expansion=msa_config.pair_transition.expansion,
            dropout=msa_config.pair_dropout,
            triangle_multiplication_outgoing_hidden_size=outgoing.hidden_size,
            triangle_multiplication_incoming_hidden_size=incoming.hidden_size,
            triangle_multiplication_outgoing_bias=outgoing.bias,
            triangle_multiplication_incoming_bias=incoming.bias,
            triangle_attention_starting_head_size=starting.head_size,
            triangle_attention_starting_heads=starting.num_attention_heads,
            triangle_attention_ending_head_size=ending.head_size,
            triangle_attention_ending_heads=ending.num_attention_heads,
            ending_bias_pair_dims=(-2, -3),
            backend=backend,
        )
        self.gradient_checkpointing = False

    _gradient_checkpointing_func: Any

    def _run_block(
        self,
        msa: Tensor | NestedTensor,
        pair: Tensor | NestedTensor,
        msa_mask: Tensor | NestedTensor | None,
        pair_mask: Tensor | NestedTensor | None,
    ) -> tuple[Tensor | NestedTensor, Tensor | NestedTensor]:
        pair = pair + self.outer_product(msa, msa_mask)
        update = self.pair_weighted_averaging(msa, pair, pair_mask=pair_mask)
        msa = msa + self.msa_dropout(update)
        msa = msa + self.msa_transition(msa)
        if msa_mask is not None:
            msa = msa * msa_mask.unsqueeze(-1).to(msa.dtype)
        return msa, self.pair_update(pair, pair_mask=pair_mask)

    def forward(
        self,
        msa_rows: Tensor | NestedTensor,
        token_embedding: Tensor | NestedTensor,
        pair: Tensor | NestedTensor,
        *,
        msa_mask: Tensor | NestedTensor | None = None,
        pair_mask: Tensor | NestedTensor | None = None,
    ) -> Tensor | NestedTensor:
        msa = self.msa_embedder(msa_rows, token_embedding, msa_mask=msa_mask)
        checkpoint = self._gradient_checkpointing_func if _checkpoint_enabled(self) else None
        for _ in range(self.num_blocks):
            if checkpoint is not None:
                msa, pair = checkpoint(self._run_block, msa, pair, msa_mask, pair_mask)
            else:
                msa, pair = self._run_block(msa, pair, msa_mask, pair_mask)
        return pair


class RosettaFold3TemplateEmbedder(nn.Module):
    r"""Embed noisy ground-truth distogram conditioning as a pair template update."""

    def __init__(
        self,
        pair_size: int,
        hidden_size: int,
        raw_template_size: int,
        num_blocks: int,
        triangle_multiplication_hidden_size: int,
        triangle_attention_head_size: int,
        num_triangle_attention_heads: int,
        expansion: int,
        dropout: float,
        sigma_data: float,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.sigma_data = sigma_data
        self.template_projection = nn.Linear(raw_template_size, hidden_size, bias=False)
        self.pair_norm = LayerNorm(pair_size, backend=backend)
        self.pair_projection = nn.Linear(pair_size, hidden_size, bias=False)
        self.pair_update_blocks = nn.ModuleList(
            [
                RosettaFold3PairUpdateBlock(
                    pair_size=hidden_size,
                    triangle_multiplication_hidden_size=triangle_multiplication_hidden_size,
                    triangle_attention_head_size=triangle_attention_head_size,
                    num_triangle_attention_heads=num_triangle_attention_heads,
                    expansion=expansion,
                    dropout=dropout,
                    ending_bias_pair_dims=(-2, -3),
                    backend=backend,
                )
                for _ in range(num_blocks)
            ]
        )
        self.gradient_checkpointing = False
        self.output_norm = LayerNorm(hidden_size, backend=backend)
        self.output_projection = nn.Linear(hidden_size, pair_size, bias=False)

    _gradient_checkpointing_func: Any

    def forward(
        self,
        feature_map: Mapping[str, Any],
        pair: Tensor | NestedTensor,
        pair_mask: Tensor | NestedTensor | None = None,
    ) -> Tensor | NestedTensor:
        has_condition = feature_map["has_distogram_condition"]
        if pair_mask is not None:
            has_condition = has_condition.bool() & pair_mask.bool()
        noise_scale = feature_map["distogram_condition_noise_scale"]
        distogram = feature_map["distogram_condition"]
        joint_noise_scale = torch.sqrt(noise_scale.unsqueeze(-2) ** 2 + noise_scale.unsqueeze(-1) ** 2)
        joint_noise_level = noise_scale_to_noise_level(joint_noise_scale, sigma_data=self.sigma_data)
        template_features = torch.cat(
            [
                distogram,
                has_condition.unsqueeze(-1).to(dtype=distogram.dtype),
                joint_noise_level.unsqueeze(-1).to(dtype=distogram.dtype),
            ],
            dim=-1,
        )
        template_features = template_features * has_condition.unsqueeze(-1).to(dtype=template_features.dtype)
        template_channels = self.template_projection(template_features.to(dtype=self.template_projection.weight.dtype))
        template_pair = self.pair_projection(self.pair_norm(pair)) + template_channels.to(pair.dtype)
        if pair_mask is not None:
            template_pair = template_pair * pair_mask.unsqueeze(-1).to(template_pair.dtype)
        checkpoint = self._gradient_checkpointing_func if _checkpoint_enabled(self) else None
        for block in self.pair_update_blocks:
            if checkpoint is not None:
                template_pair = checkpoint(block.__call__, template_pair, pair_mask)
            else:
                template_pair = block(template_pair, pair_mask=pair_mask)
        template_pair = self.output_norm(template_pair)
        update = self.output_projection(F.relu(template_pair))
        if pair_mask is not None:
            update = update * pair_mask.unsqueeze(-1).to(update.dtype)
        return update


class RosettaFold3DiffusionConditioning(nn.Module):
    r"""Condition trunk single and pair representations on noise level and relative positions."""

    def __init__(
        self,
        sigma_data: float,
        single_size: int,
        pair_size: int,
        token_embedding_size: int,
        token_feature_size: int,
        relative_position_size: int,
        fourier_embedding_size: int,
        num_transitions: int,
        expansion: int,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.sigma_data = sigma_data
        self.relative_position_embedder = RelativePositionEmbedder(
            input_size=relative_position_size,
            pair_size=pair_size,
        )
        self.pairwise_conditioning = PairwiseConditioning(
            pair_size=pair_size,
            relative_position_size=pair_size,
            num_transitions=num_transitions,
            expansion=expansion,
            backend=backend,
        )
        self.single_conditioning = SingleConditioning(
            input_size=single_size + token_embedding_size,
            output_size=single_size,
            fourier_embedding_size=fourier_embedding_size,
            num_transitions=num_transitions,
            expansion=expansion,
            single_projection_bias=True,
            normalized_feature_size=token_feature_size,
            backend=backend,
        )

    def forward(
        self,
        noise_level: Tensor,
        feature_map: Mapping[str, Any],
        single_inputs: Tensor,
        single_trunk: Tensor,
        pair_trunk: Tensor,
    ) -> tuple[Tensor, Tensor]:
        relative_buckets = generate_relative_position_features(
            residue_index=feature_map["residue_index"],
            chain_index=feature_map["chain_index"],
            entity_index=feature_map["entity_index"],
            symmetry_index=feature_map["symmetry_index"],
            token_index=feature_map["token_index"],
            cyclic_period=feature_map.get("cyclic_period"),
            max_relative_residue=feature_map["max_relative_residue"],
            max_relative_chain=feature_map["max_relative_chain"],
            chain_gate="same_entity",
            dtype=pair_trunk.dtype,
        )
        relative_positions = self.relative_position_embedder(relative_buckets).to(pair_trunk.dtype)
        pair = self.pairwise_conditioning(pair_trunk, relative_positions)
        scaled_noise = 0.25 * torch.log(noise_level / self.sigma_data)
        single = self.single_conditioning.prepare(single_trunk, single_inputs)
        noise = self.single_conditioning.noise_projection(
            self.single_conditioning.noise_norm(self.single_conditioning.noise_embedding(scaled_noise))
        )
        single = single + noise.unsqueeze(-2)
        for transition in self.single_conditioning.transitions:
            single = single + transition(single)
        return single, pair


class RosettaFold3DiffusionModule(nn.Module):
    r"""RF3 coordinate diffusion denoiser built on shared atom and conditioning modules."""

    def __init__(
        self,
        sigma_data: float,
        atom_hidden_size: int,
        atom_pair_hidden_size: int,
        atom_feature_size: int,
        token_hidden_size: int,
        single_size: int,
        pair_size: int,
        token_embedding_size: int,
        token_feature_size: int,
        relative_position_size: int,
        max_relative_residue: int,
        max_relative_chain: int,
        prediction_type: str,
        conditioning_config: Any,
        atom_encoder_config: RosettaFold3AtomAttentionEncoderDiffusionConfig,
        transformer_config: RosettaFold3TokenDiffusionTransformerConfig,
        atom_decoder_config: Any,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.sigma_data = sigma_data
        self.prediction_type = prediction_type
        self.max_relative_residue = max_relative_residue
        self.max_relative_chain = max_relative_chain
        self.conditioning = RosettaFold3DiffusionConditioning(
            sigma_data=sigma_data,
            single_size=single_size,
            pair_size=pair_size,
            token_embedding_size=token_embedding_size,
            token_feature_size=token_feature_size,
            relative_position_size=relative_position_size,
            fourier_embedding_size=conditioning_config.fourier_embedding_size,
            num_transitions=conditioning_config.num_transitions,
            expansion=conditioning_config.expansion,
            backend=backend,
        )
        self.preconditioner = EdmPreconditioner(sigma_data=sigma_data)
        self.atom_encoder = RosettaFold3DiffusionAtomEncoder(
            token_size=token_hidden_size,
            trunk_single_size=single_size,
            pair_size=pair_size,
            atom_hidden_size=atom_hidden_size,
            atom_pair_hidden_size=atom_pair_hidden_size,
            atom_feature_size=atom_feature_size,
            atom_features=atom_encoder_config.atom_features,
            atom_transformer=atom_encoder_config.atom_transformer,
            use_inverse_squared_distance=atom_encoder_config.use_inverse_squared_distance,
            use_chiral_features=atom_encoder_config.use_chiral_features,
            stop_gradient_on_chiral_center=atom_encoder_config.stop_gradient_on_chiral_center,
            use_atom_level_embedding=atom_encoder_config.use_atom_level_embedding,
            atom_level_embedding_size=atom_encoder_config.atom_level_embedding_size,
            atom_level_embedding_conformers=atom_encoder_config.atom_level_embedding_conformers,
            backend=backend,
        )
        self.single_to_token_norm = LayerNorm(single_size, backend=backend)
        self.single_to_token_projection = nn.Linear(single_size, token_hidden_size, bias=False)
        self.transformer = RosettaFold3DiffusionTransformer(
            token_hidden_size=token_hidden_size,
            conditioning_size=single_size,
            pair_size=pair_size,
            num_blocks=transformer_config.num_blocks,
            block_config=transformer_config.block,
            backend=backend,
        )
        self.output_norm = LayerNorm(token_hidden_size, backend=backend)
        self.atom_decoder = RosettaFold3AtomAttentionDecoder(
            token_hidden_size=token_hidden_size,
            atom_hidden_size=atom_hidden_size,
            atom_pair_hidden_size=atom_pair_hidden_size,
            atom_transformer=atom_decoder_config.atom_transformer,
            backend=backend,
        )

    def forward(
        self,
        noisy_coordinates: Tensor | NestedTensor,
        noise_level: Tensor,
        feature_map: Mapping[str, Any],
        token_embedding: Tensor | NestedTensor,
        single: Tensor | NestedTensor,
        pair: Tensor | NestedTensor,
    ) -> Tensor | NestedTensor:
        condition_map = {
            **feature_map,
            "max_relative_residue": self.max_relative_residue,
            "max_relative_chain": self.max_relative_chain,
        }
        conditioned_single, conditioned_pair = self.conditioning(
            noise_level,
            condition_map,
            token_embedding,
            single,
            pair,
        )
        if self.prediction_type == "edm":
            scaled_coordinates = self.preconditioner.scale_noisy_coordinates(noisy_coordinates, noise_level)
        elif self.prediction_type == "unconditioned":
            scaled_coordinates = torch.zeros_like(noisy_coordinates)
        elif self.prediction_type == "noise_pred":
            scaled_coordinates = noisy_coordinates
        else:
            fail("value_invalid", RequestRef("prediction_type", str(self.prediction_type)))
        token_hidden, atom_query, atom_conditioning, atom_pair = self.atom_encoder(
            feature_map,
            scaled_coordinates,
            single,
            conditioned_pair,
        )
        token_hidden = token_hidden + self.single_to_token_projection(self.single_to_token_norm(conditioned_single)).to(
            token_hidden.dtype
        )
        token_hidden = self.transformer(
            token_hidden,
            conditioned_single,
            conditioned_pair,
            pair_mask=feature_map["pair_mask"],
        )
        token_hidden = self.output_norm(token_hidden)
        coordinate_update = self.atom_decoder(
            token_hidden,
            atom_query,
            atom_conditioning,
            atom_pair,
            feature_map["atom_mask"],
            feature_map["atom_to_token"],
            atom_window_info(feature_map, self.atom_encoder),
        )
        if self.prediction_type == "edm":
            return self.preconditioner.combine_update(noisy_coordinates, noise_level, coordinate_update)
        if self.prediction_type == "unconditioned":
            return coordinate_update
        if self.prediction_type == "noise_pred":
            return noisy_coordinates + coordinate_update
        fail("value_invalid", RequestRef("prediction_type", str(self.prediction_type)))
        raise AssertionError("unreachable")


class RosettaFold3ConfidenceInputProjection(NormalizedFeatureProjection):
    r"""
    Normalize canonical token features with checkpoint-defined moments and project to pair inputs.

    The shared [`NormalizedFeatureProjection`][ofoldx.modules.embedding.NormalizedFeatureProjection]
    normalizes each token along its feature axis. Confidence inputs support both per-token and
    masked per-structure normalization while keeping the canonical moment buffers and projection state.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        *,
        feature_size: int,
        layer_norm_along_feature_dimension: bool,
        bias: bool = False,
    ) -> None:
        super().__init__(input_size, output_size, feature_size=feature_size, bias=bias)
        self.layer_norm_along_feature_dimension = layer_norm_along_feature_dimension

    def forward(
        self,
        input: Tensor | NestedTensor,
        token_mask: Tensor | NestedTensor | None = None,
    ) -> Tensor | NestedTensor:
        r"""Normalize ``input`` with checkpoint moments and apply the affine projection."""
        dtype = input.dtype
        with torch.autocast(device_type=input.device.type, enabled=False):
            if isinstance(input, NestedTensor):
                packed = input.values()
                mask_values = (
                    token_mask.values().to(torch.bool)
                    if isinstance(token_mask, NestedTensor)
                    else torch.ones_like(packed[..., 0], dtype=torch.bool)
                )
            else:
                packed = input
                if token_mask is None:
                    mask_values = torch.ones_like(packed[..., 0], dtype=torch.bool)
                else:
                    mask_values = token_mask.to(torch.bool).expand_as(packed[..., 0])
            prefix, tail = packed.to(dtype=dtype).split((self.prefix_size, self.feature_sum.shape[0]), dim=-1)
            origin = self.feature_origin.to(dtype)
            gram = self.feature_gram.to(dtype)
            width = self.normalization_width.to(dtype)
            feature_sum = (tail * self.feature_sum.to(dtype)).sum(dim=-1, keepdim=True)
            if self.layer_norm_along_feature_dimension:
                mean = (prefix.sum(dim=-1, keepdim=True) + feature_sum) / width
                prefix = prefix - mean
                tail = tail - mean * origin
                tail_square = (tail * (tail @ gram)).sum(dim=-1, keepdim=True).clamp_min(0)
                variance = (prefix.square().sum(dim=-1, keepdim=True) + tail_square) / width
                normalized = torch.cat((prefix, tail), dim=-1) * torch.rsqrt(variance + self.eps)
                normalized = torch.where(mask_values.unsqueeze(-1), normalized, torch.zeros_like(normalized))
            else:
                token_square = prefix.square().sum(dim=-1) + (tail * (tail @ gram)).sum(dim=-1).clamp_min(0)
                token_sum = prefix.sum(dim=-1) + feature_sum.squeeze(-1)
                masked_sum = torch.where(mask_values, token_sum, torch.zeros_like(token_sum))
                masked_square = torch.where(mask_values, token_square, torch.zeros_like(token_square))
                if isinstance(input, NestedTensor):
                    batch = input.packed_batch_indices()
                    batch_size = _nested_batch_length(input)
                    total_sum = masked_sum.new_zeros(batch_size).index_add(0, batch, masked_sum)
                    total_square = masked_square.new_zeros(batch_size).index_add(0, batch, masked_square)
                    total_count = (
                        mask_values.to(dtype).new_zeros(batch_size).index_add(0, batch, mask_values.to(dtype)) * width
                    )
                    safe = total_count.clamp_min(1)
                    mean = total_sum / safe
                    variance = (total_square / safe - mean.square()).clamp_min(0)
                    shape = (batch.shape[0],) + (1,) * (prefix.dim() - 1)
                    prefix = prefix - mean.index_select(0, batch).reshape(shape)
                    tail = tail - (mean.index_select(0, batch).reshape(shape)) * origin
                    normalized = torch.cat((prefix, tail), dim=-1) * torch.rsqrt(
                        variance.index_select(0, batch).reshape(shape) + self.eps
                    )
                else:
                    reduce_dims = tuple(range(1, masked_sum.dim()))
                    count = mask_values.reshape(mask_values.shape[0], -1).to(dtype).sum(dim=1) * width
                    safe = count.clamp_min(1)
                    mean = masked_sum.sum(dim=reduce_dims) / safe
                    variance = (masked_square.sum(dim=reduce_dims) / safe - mean.square()).clamp_min(0)
                    shape = (packed.shape[0],) + (1,) * (prefix.dim() - 1)
                    mean = mean.reshape(shape)
                    variance = variance.reshape(shape)
                    prefix = prefix - mean
                    tail = tail - mean * origin
                    normalized = torch.cat((prefix, tail), dim=-1) * torch.rsqrt(variance + self.eps)
                normalized = torch.where(mask_values.unsqueeze(-1), normalized, torch.zeros_like(normalized))
        projected = F.linear(normalized.to(packed.dtype), self.weight, self.bias)
        if isinstance(input, NestedTensor):
            return input.packed_with_static_tail(projected)
        return projected


class RosettaFold3ConfidenceHead(nn.Module):
    r"""RF3 auxiliary confidence head projecting trunk representations to confidence logits."""

    def __init__(
        self,
        single_size: int,
        pair_size: int,
        token_embedding_size: int,
        token_feature_size: int,
        num_pairformer_blocks: int,
        pairformer_config: RosettaFold3PairformerBlockConfig,
        num_pae_bins: int,
        num_pde_bins: int,
        num_plddt_bins: int,
        num_resolved_bins: int,
        max_atoms_per_token: int,
        predicted_distance_bins: RosettaFold3DistanceBinsConfig,
        c_beta_distance_bins: RosettaFold3DistanceBinsConfig,
        use_c_beta_distances: bool = False,
        symmetrize_c_beta_logits: bool = True,
        use_af3_style_binning_and_final_layer_norms: bool = True,
        layer_norm_along_feature_dimension: bool = False,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = backend
        if max_atoms_per_token < 1:
            fail("value_invalid", RequestRef("max_atoms_per_token", str(max_atoms_per_token)), minimum=1)
        if token_embedding_size < token_feature_size:
            fail(
                "value_invalid",
                RequestRef("confidence_head.token_embedding_size", str(token_embedding_size)),
                minimum=token_feature_size,
            )
        self.single_size = single_size
        self.pair_size = pair_size
        self.num_pae_bins = num_pae_bins
        self.num_pde_bins = num_pde_bins
        self.num_plddt_bins = num_plddt_bins
        self.num_resolved_bins = num_resolved_bins
        self.max_atoms_per_token = max_atoms_per_token
        self.predicted_distance_bins = predicted_distance_bins
        self.c_beta_distance_bins = c_beta_distance_bins
        self.single_input_projection = RosettaFold3ConfidenceInputProjection(
            token_embedding_size,
            2 * pair_size,
            feature_size=token_feature_size,
            layer_norm_along_feature_dimension=layer_norm_along_feature_dimension,
            bias=False,
        )
        self.layer_norm_along_feature_dimension = layer_norm_along_feature_dimension
        self.use_af3_style_binning_and_final_layer_norms = use_af3_style_binning_and_final_layer_norms
        self.use_c_beta_distances = use_c_beta_distances
        self.symmetrize_c_beta_logits = symmetrize_c_beta_logits
        self.distance_projection = nn.Linear(predicted_distance_bins.num_categories, pair_size, bias=False)
        if self.use_c_beta_distances:
            self.cb_distance_projection = nn.Linear(c_beta_distance_bins.num_categories, pair_size, bias=False)
        self.pairformer_stack = PairformerStack(
            num_blocks=num_pairformer_blocks,
            single_size=single_size,
            pair_size=pair_size,
            triangle_multiplication_hidden_size=pairformer_config.triangle_multiplication.hidden_size,
            triangle_attention_head_size=pairformer_config.triangle_attention.head_size,
            num_triangle_attention_heads=pairformer_config.triangle_attention.num_attention_heads,
            num_pair_attention_heads=pairformer_config.attention_pair_bias.num_attention_heads,
            expansion=pairformer_config.expansion,
            dropout=pairformer_config.dropout,
            block=partial(
                RosettaFold3PairformerBlock,
                query_bias=pairformer_config.attention_pair_bias.query_bias,
                triangle_multiplication_bias=pairformer_config.triangle_multiplication.bias,
                ending_bias_pair_dims=(-2, -3),
            ),
        )
        if use_af3_style_binning_and_final_layer_norms:
            self.pde_norm = LayerNorm(pair_size, backend=backend)
        self.pde_projection = nn.Linear(pair_size, num_pde_bins, bias=False)
        if use_af3_style_binning_and_final_layer_norms:
            self.pae_norm = LayerNorm(pair_size, backend=backend)
        self.pae_projection = nn.Linear(pair_size, num_pae_bins, bias=False)
        if use_af3_style_binning_and_final_layer_norms:
            self.plddt_norm = LayerNorm(single_size, backend=backend)
        self.plddt_projection = nn.Linear(single_size, max_atoms_per_token * num_plddt_bins, bias=False)
        if use_af3_style_binning_and_final_layer_norms:
            self.resolved_norm = LayerNorm(single_size, backend=backend)
        self.resolved_projection = nn.Linear(
            single_size,
            max_atoms_per_token * num_resolved_bins,
            bias=False,
        )

    def _layer_norm(
        self,
        value: Tensor | NestedTensor,
        mask: Tensor | NestedTensor | None,
    ) -> Tensor | NestedTensor:
        if self.layer_norm_along_feature_dimension:
            normalized = F.layer_norm(value, normalized_shape=(value.shape[-1],))
            if mask is not None:
                normalized = torch.where(mask.unsqueeze(-1).to(torch.bool), normalized, torch.zeros_like(normalized))
            return normalized
        return _masked_global_normalize(value, mask)

    def _distance_one_hot(
        self,
        distance: Tensor | NestedTensor,
        bins: RosettaFold3DistanceBinsConfig,
    ) -> Tensor | NestedTensor:
        indices = _discretize_distance_matrix_batched(
            distance,
            num_distance_bins=bins.num_distance_bins,
            min_distance=bins.min_distance,
            max_distance=bins.max_distance,
        )
        classes = bins.num_categories
        one_hot = F.one_hot(indices.long(), num_classes=classes)
        return one_hot.to(dtype=distance.dtype)

    def forward(
        self,
        single_inputs: Tensor | NestedTensor,
        single_trunk: Tensor | NestedTensor,
        pair_trunk: Tensor | NestedTensor,
        predicted_coordinates: Tensor | NestedTensor | None,
        seq: Tensor | NestedTensor,
        representative_atom_index: Tensor | NestedTensor,
        frame_atom_index: Tensor | NestedTensor | None = None,
        *,
        token_mask: Tensor | NestedTensor | None = None,
        pair_mask: Tensor | NestedTensor | None = None,
        atom_mask: Tensor | NestedTensor | None = None,
    ) -> dict[str, Tensor | NestedTensor]:
        r"""Predict PAE, PDE, atom-wise pLDDT, and resolved-state logits."""
        del atom_mask
        single_trunk = single_trunk.detach()
        pair_trunk = pair_trunk.detach()
        if predicted_coordinates is not None:
            predicted_coordinates = predicted_coordinates.detach()
        single_inputs = single_inputs.detach()
        seq = seq.detach()
        if pair_mask is None and token_mask is not None:
            pair_mask = pair_mask_from_token_mask(token_mask, backend=self.backend)
        single_trunk = self._layer_norm(single_trunk, token_mask)
        pair_trunk = self._layer_norm(pair_trunk, pair_mask)
        projected_inputs = self.single_input_projection(single_inputs, token_mask=token_mask)
        right = projected_inputs[..., : self.pair_size]
        left = projected_inputs[..., self.pair_size :]
        pair_trunk = pair_trunk + (right.unsqueeze(-2) + left.unsqueeze(-3))
        if pair_mask is not None:
            pair_trunk = pair_trunk * pair_mask.unsqueeze(-1).to(pair_trunk.dtype)
        if predicted_coordinates is not None:
            predicted_pairs = _gather_representative_coordinates(predicted_coordinates, representative_atom_index)
            distance = pairwise_distance(predicted_pairs)
            distance_one_hot = self._distance_one_hot(distance, self.predicted_distance_bins).to(
                dtype=self.distance_projection.weight.dtype
            )
            pair_trunk = pair_trunk + self.distance_projection(distance_one_hot).to(pair_trunk.dtype)
            if self.use_c_beta_distances:
                if frame_atom_index is None:
                    fail("value_invalid", RequestRef("frame_atom_index", "None"))
                cb_distance = _c_beta_distances_batched(
                    predicted_coordinates,
                    seq,
                    representative_atom_index,
                    frame_atom_index,
                )
                cb_one_hot = self._distance_one_hot(cb_distance, self.c_beta_distance_bins).to(
                    dtype=self.cb_distance_projection.weight.dtype
                )
                cb_logits = self.cb_distance_projection(cb_one_hot).to(pair_trunk.dtype)
                if self.symmetrize_c_beta_logits:
                    cb_logits = _broadcast_token_logits_pair(cb_logits)
                else:
                    cb_logits = _broadcast_token_logits_query(cb_logits)
                pair_trunk = pair_trunk + cb_logits

        if self.use_af3_style_binning_and_final_layer_norms:
            single_trunk, pair_trunk = self.pairformer_stack(single_trunk, pair_trunk, pair_mask=pair_mask)
            left_distance = self.pde_projection(self.pde_norm(pair_trunk))
            pde_logits = left_distance + left_distance.transpose(-2, -3)
            pae_logits = self.pae_projection(self.pae_norm(pair_trunk))
            plddt_logits = self.plddt_projection(self.plddt_norm(single_trunk))
            resolved_logits = self.resolved_projection(self.resolved_norm(single_trunk))
        else:
            single_residual = single_trunk.clone()
            pair_residual = pair_trunk.clone()
            single_trunk, pair_trunk = self.pairformer_stack(single_trunk, pair_trunk, pair_mask=pair_mask)
            single_trunk = single_residual + single_trunk
            pair_trunk = pair_residual + pair_trunk
            pde_logits = self.pde_projection(pair_trunk + pair_trunk.transpose(-2, -3))
            pae_logits = self.pae_projection(pair_trunk)
            plddt_logits = self.plddt_projection(single_trunk)
            resolved_logits = self.resolved_projection(single_trunk)
        plddt_logits = plddt_logits.reshape(*single_trunk.shape[:-1], self.max_atoms_per_token, self.num_plddt_bins)
        resolved_logits = resolved_logits.reshape(
            *single_trunk.shape[:-1], self.max_atoms_per_token, self.num_resolved_bins
        )
        return {
            "pde_logits": pde_logits,
            "pae_logits": pae_logits,
            "plddt_logits": plddt_logits,
            "resolved_logits": resolved_logits,
        }


class RosettaFold3NoiseSchedule(EdmScheduler):
    r"""
    Configure the RoseTTAFold3 linear-time EDM noise schedule.

    Unlike the shared [`EdmScheduler`][ofoldx.modules.diffusion.schedule.EdmScheduler], which emits
    ``num_sampling_steps + 1`` descending levels ending at zero, RF3 evaluates its schedule at
    ``num_sampling_steps`` evenly spaced times from ``min_time`` to ``max_time`` inclusive and uses
    adjacent levels as transitions, so its final level remains nonzero.
    """

    def __init__(
        self,
        *,
        min_time: float,
        max_time: float,
        sigma_data: float,
        max_noise_level: float,
        min_noise_level: float,
        schedule_exponent: float,
    ) -> None:
        super().__init__(
            max_noise_level=max_noise_level,
            min_noise_level=min_noise_level,
            rho=schedule_exponent,
            sigma_data=sigma_data,
        )
        self.min_time = min_time
        self.max_time = max_time

    def forward(
        self,
        num_sampling_steps: int = 200,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype,
        max_noise_level: float | None = None,
    ) -> Tensor:
        r"""Return the RF3 schedule levels used by each pair of consecutive rollout states."""
        if num_sampling_steps < 1:
            raise ValueError(f"num_sampling_steps must be positive, got {num_sampling_steps}")
        maximum = self.max_noise_level if max_noise_level is None else max_noise_level
        if not math.isfinite(maximum) or maximum <= 0:
            raise ValueError("max_noise_level must be a finite positive number")
        times = torch.linspace(self.min_time, self.max_time, num_sampling_steps, device=device, dtype=dtype)
        schedule = (
            self.sigma_data
            * (maximum ** (1 / self.rho) + times * (self.min_noise_level ** (1 / self.rho) - maximum ** (1 / self.rho)))
            ** self.rho
        ).to(dtype=dtype)
        return schedule


class RosettaFold3DiffusionSampler(CoordinateEdmSampler):
    r"""
    Diffusion rollout sampler for RoseTTAFold3.

    The sampler keeps the released RF3 schedule endpoints and Euler-angle augmentation distribution,
    while reusing the shared
    [`CoordinateEdmSampler`][ofoldx.modules.diffusion.sampling.CoordinateEdmSampler] churn,
    noise-injection, and Euler update arithmetic.
    """

    def __init__(
        self,
        *,
        num_sampling_steps: int,
        min_time: float,
        max_time: float,
        sigma_data: float,
        max_noise_level: float,
        min_noise_level: float,
        schedule_exponent: float,
        churn_rate: float,
        min_churn_noise_level: float,
        noise_scale: float,
        step_scale: float,
    ) -> None:
        super().__init__(
            scheduler=RosettaFold3NoiseSchedule(
                min_time=min_time,
                max_time=max_time,
                sigma_data=sigma_data,
                max_noise_level=max_noise_level,
                min_noise_level=min_noise_level,
                schedule_exponent=schedule_exponent,
            ),
            churn_rate=churn_rate,
            min_churn_noise_level=min_churn_noise_level,
            noise_scale=noise_scale,
            step_scale=step_scale,
        )
        self.num_sampling_steps = num_sampling_steps
        self.min_time = min_time
        self.max_time = max_time
        self.sigma_data = sigma_data
        self.max_noise_level = max_noise_level
        self.min_noise_level = min_noise_level
        self.schedule_exponent = schedule_exponent
        self.churn_rate = churn_rate
        self.min_churn_noise_level = min_churn_noise_level
        self.noise_scale = noise_scale
        self.step_scale = step_scale
        self.augmentation = True
        self.translation_scale = 1.0

    def _construct_inference_noise_schedule(self, device: torch.device, dtype: torch.dtype | None = None) -> Tensor:
        r"""Construct the inference noise schedule."""
        return self.scheduler(
            num_sampling_steps=self.num_sampling_steps,
            device=device,
            dtype=torch.get_default_dtype() if dtype is None else dtype,
        )

    def _augment(
        self,
        coordinates: Tensor | NestedTensor,
        *,
        atom_mask: Tensor | NestedTensor | None,
        generator: torch.Generator | None,
    ) -> tuple[Tensor | NestedTensor, tuple[Tensor, Tensor, Tensor] | None]:
        r"""Centre and rigidly augment RF3 coordinates before one diffusion transition."""
        if atom_mask is None:
            observed: Tensor | NestedTensor = torch.ones_like(coordinates[..., 0], dtype=torch.bool)
        else:
            observed = atom_mask.to(device=coordinates.device, dtype=torch.bool)
            if isinstance(observed, NestedTensor) != isinstance(coordinates, NestedTensor):
                if isinstance(coordinates, NestedTensor):
                    nested_observed = cast(NestedTensor, observed)
                    nested_coordinates = cast(NestedTensor, coordinates)
                    observed = cast(NestedTensor, nested_coordinates[..., 0]).nested_like(nested_observed, strict=False)
                else:
                    observed = torch.ones_like(coordinates[..., 0], dtype=torch.bool)
            elif isinstance(observed, NestedTensor):
                observed = observed & torch.ones_like(coordinates[..., 0], dtype=torch.bool)
            else:
                observed = observed.expand_as(coordinates[..., 0])
        augmented = _center_random_augmentation_nested(
            coordinates,
            observed,
            self.translation_scale,
            generator=generator,
            augmentation=self.augmentation,
        )
        return augmented, None

    def sample(
        self,
        *,
        token_embedding: Tensor | NestedTensor,
        single: Tensor | NestedTensor,
        pair: Tensor | NestedTensor,
        f: Mapping[str, Any],
        diffusion_module: nn.Module,
        diffusion_batch_size: int | None = None,
        generator: torch.Generator | None = None,
        augmentation: bool = True,
        translation_scale: float = 1.0,
    ) -> dict[str, Any]:
        r"""Perform a complete diffusion rollout over a flattened dense or nested batch."""
        del diffusion_batch_size
        self.augmentation = augmentation
        self.translation_scale = translation_scale
        device = token_embedding.device
        reference_positions = f["reference_positions"]
        schedule_dtype = (
            reference_positions.dtype if reference_positions.is_floating_point() else torch.get_default_dtype()
        )
        noise_schedule = self._construct_inference_noise_schedule(device=device, dtype=schedule_dtype)
        atom_mask = f.get("atom_mask")
        if atom_mask is None:
            atom_mask = torch.ones_like(reference_positions[..., 0], dtype=torch.bool)
        coordinates = noise_schedule[0] * _draw_coordinate_noise(reference_positions, atom_mask, generator)

        def step_denoise(noisy_coordinates: Tensor | NestedTensor, noise_level: Tensor) -> Tensor | NestedTensor:
            return diffusion_module(
                noisy_coordinates,
                noise_level,
                f,
                token_embedding,
                single,
                pair,
            )

        for sigma_prev, sigma_next in zip(noise_schedule[:-1], noise_schedule[1:], strict=True):
            coordinates, _ = self._augment(coordinates, atom_mask=atom_mask, generator=generator)
            noise = _draw_coordinate_noise(coordinates, atom_mask, generator)
            coordinates = self._step(
                step_denoise,
                coordinates,
                sigma_prev,
                sigma_next,
                atom_mask=atom_mask,
                coordinate_noise=noise,
                churn_rate=self.churn_rate,
                noise_scale=self.noise_scale,
                step_scale=self.step_scale,
            )
        return {"coordinates": coordinates}


def _nested_batch_length(value: Tensor | NestedTensor) -> int:
    r"""Return the logical batch cardinality of a dense or nested tensor."""
    return int(value.shape[nested_batch_dim(value)]) if isinstance(value, NestedTensor) else int(value.shape[0])


def _any_true(value: Tensor | NestedTensor) -> bool:
    r"""Return whether any element of a dense or nested boolean tensor is true."""
    raw = value.values() if isinstance(value, NestedTensor) else value
    return bool(raw.any())


def _checkpoint_enabled(owner: Any) -> bool:
    return (
        bool(getattr(owner, "gradient_checkpointing", False))
        and getattr(owner, "training", False)
        and torch.is_grad_enabled()
        and hasattr(owner, "_gradient_checkpointing_func")
    )


def _nested_rows(tensor: Tensor) -> NestedTensor:
    r"""Wrap a dense batch tensor as a fixed-shape per-row NestedTensor."""
    if tensor.dim() == 0:
        fail("value_invalid", RequestRef("tensor", "scalar"), expected="a batched tensor")
    batch_size = int(tensor.shape[0])
    tail = tuple(int(dim) for dim in tensor.shape[1:])
    shape_tensor = (
        torch.tensor(tail, dtype=torch.long).expand(batch_size, len(tail)).clone()
        if tail
        else torch.empty((batch_size, 0), dtype=torch.long)
    )
    return NestedTensor.from_packed(
        tensor.contiguous(),
        torch.arange(batch_size + 1, dtype=torch.long),
        shape_tensor,
        ragged_dims=(),
        outer_size=tuple(tensor.shape),
        batch_first=True,
    )


def _masked_global_normalize(
    values: Tensor | NestedTensor,
    mask: Tensor | NestedTensor | None,
    *,
    eps: float = 1e-5,
) -> Tensor | NestedTensor:
    r"""Normalize every batch element over its valid trailing entries."""
    if isinstance(values, NestedTensor):
        if mask is None:
            valid = torch.ones_like(values.values()[..., 0], dtype=torch.bool)
        elif isinstance(mask, NestedTensor):
            valid = mask.values().to(torch.bool)
        else:
            valid = torch.ones_like(values.values()[..., 0], dtype=torch.bool)
        packed = values.values()
        batch = values.packed_batch_indices()
        batch_size = _nested_batch_length(values)
        work_dtype = packed.dtype
        data = packed
        mask_values = valid.reshape(-1)
        data = data * mask_values.reshape(*mask_values.shape, *((1,) * (data.dim() - 1))).to(data.dtype)
        trailing = tuple(range(1, data.dim()))
        sums = data.sum(dim=trailing)
        squares = data.square().sum(dim=trailing)
        counts = mask_values.to(work_dtype) * math.prod(data.shape[1:])
        total_sum = sums.new_zeros(batch_size).index_add(0, batch, sums)
        total_square = squares.new_zeros(batch_size).index_add(0, batch, squares)
        total_count = counts.new_zeros(batch_size).index_add(0, batch, counts)
        safe = total_count.clamp_min(1)
        mean = total_sum / safe
        variance = (total_square / safe - mean.square()).clamp_min(0)
        centered = (
            data - mean.index_select(0, batch).reshape(batch.shape[0], *((1,) * (data.dim() - 1)))
        ) * torch.rsqrt(variance.index_select(0, batch).reshape(batch.shape[0], *((1,) * (data.dim() - 1))) + eps)
        centered = centered * mask_values.reshape(*mask_values.shape, *((1,) * (data.dim() - 1))).to(centered.dtype)
        return values.packed_with_static_tail(centered)
    if mask is None:
        valid = torch.ones_like(values[..., 0], dtype=torch.bool)
    else:
        valid = mask.bool()
        while valid.dim() < values.dim() - 1:
            valid = valid.unsqueeze(-2)
        valid = valid.expand_as(values[..., 0])
    work_dtype = values.dtype
    data = torch.where(valid.unsqueeze(-1), values, torch.zeros((), dtype=work_dtype, device=values.device))
    trailing = tuple(range(1, values.dim()))
    total_sum = data.sum(dim=trailing)
    total_square = data.square().sum(dim=trailing)
    total_count = valid.to(work_dtype).sum(dim=tuple(range(1, valid.dim()))) * values.shape[-1]
    safe = total_count.clamp_min(1)
    mean = total_sum / safe
    variance = (total_square / safe - mean.square()).clamp_min(0)
    shape = (values.shape[0],) + (1,) * (values.dim() - 1)
    normalized = (values - mean.reshape(shape)) * torch.rsqrt(variance.reshape(shape) + eps)
    normalized = torch.where(valid.unsqueeze(-1), normalized, torch.zeros_like(normalized))
    return normalized


def _center_coordinates_nested(
    coordinates: Tensor | NestedTensor, coordinate_mask: Tensor | NestedTensor
) -> Tensor | NestedTensor:
    r"""Centre valid atoms per batch element while preserving dense or nested layout."""
    observed = coordinate_mask.to(torch.bool)
    if isinstance(coordinates, NestedTensor):
        packed = coordinates.values()
        mask_values = observed.values() if isinstance(observed, NestedTensor) else observed
        mask_values = mask_values.reshape(-1, 1)
        batch = coordinates.packed_batch_indices()
        batch_size = _nested_batch_length(coordinates)
        work_dtype = packed.dtype
        masked = torch.where(mask_values, packed, torch.zeros((), dtype=work_dtype, device=packed.device))
        sums = torch.zeros((batch_size, 3), dtype=work_dtype, device=packed.device).index_add(0, batch, masked)
        counts = torch.zeros((batch_size, 1), dtype=work_dtype, device=packed.device).index_add(
            0, batch, mask_values.to(work_dtype)
        )
        centroid = sums / counts.clamp_min(1)
        centered = (packed - centroid.index_select(0, batch)) * mask_values.to(packed.dtype)
        return coordinates.packed_with_static_tail(centered)
    while observed.dim() < coordinates.dim() - 1:
        observed = observed.unsqueeze(-2)
    observed = observed.expand_as(coordinates[..., 0])
    centroid = weighted_mean(coordinates.transpose(-1, -2), observed.unsqueeze(-2)).unsqueeze(-2)
    centroid = torch.where(observed.any(dim=-1, keepdim=True).unsqueeze(-1), centroid, 0)
    return project_coordinates(coordinates - centroid, observed)


def _random_rotation(
    size: Sequence[int],
    generator: torch.Generator | None = None,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> Tensor:
    r"""
    Sample rotations from uniform X, Y and Z-axis Euler angles.

    This intentionally differs from [`uniform_random_rotation`][ofoldx.functions.geometry.uniform_random_rotation],
    which samples Haar-uniform SO(3) matrices from a quaternion: the released RF3 augmentation draws independent
    uniform Euler angles, so keeping that distribution preserves checkpoint inference behavior.
    """
    random_device = device if generator is None else generator.device
    theta_x = torch.rand(tuple(size), device=random_device, generator=generator, dtype=dtype) * 2 * math.pi
    theta_y = torch.rand(tuple(size), device=random_device, generator=generator, dtype=dtype) * 2 * math.pi
    theta_z = torch.rand(tuple(size), device=random_device, generator=generator, dtype=dtype) * 2 * math.pi
    cx, sx = torch.cos(theta_x), torch.sin(theta_x)
    cy, sy = torch.cos(theta_y), torch.sin(theta_y)
    cz, sz = torch.cos(theta_z), torch.sin(theta_z)
    zero = torch.zeros_like(cx)
    one = torch.ones_like(cx)
    rx = torch.stack(
        (
            torch.stack((one, zero, zero), dim=-1),
            torch.stack((zero, cx, -sx), dim=-1),
            torch.stack((zero, sx, cx), dim=-1),
        ),
        dim=-2,
    )
    ry = torch.stack(
        (
            torch.stack((cy, zero, sy), dim=-1),
            torch.stack((zero, one, zero), dim=-1),
            torch.stack((-sy, zero, cy), dim=-1),
        ),
        dim=-2,
    )
    rz = torch.stack(
        (
            torch.stack((cz, -sz, zero), dim=-1),
            torch.stack((sz, cz, zero), dim=-1),
            torch.stack((zero, zero, one), dim=-1),
        ),
        dim=-2,
    )
    return (rz @ ry @ rx).to(device=device)


def _random_augmentation_nested(
    coordinates: Tensor | NestedTensor,
    translation_scale: float,
    *,
    generator: torch.Generator | None = None,
    augmentation: bool = True,
) -> Tensor | NestedTensor:
    r"""Apply a per-batch random rigid transform preserving dense or nested layout.

    Masked atoms are re-zeroed after the transform. Without augmentation the
    coordinates stay centred without any random rotation or translation.
    """
    if not augmentation:
        return coordinates
    batch_size = _nested_batch_length(coordinates)
    rotation = _random_rotation((batch_size,), generator=generator, device=coordinates.device, dtype=coordinates.dtype)
    translation = translation_scale * draw_normal_like(
        torch.empty((batch_size, 1, 3), dtype=coordinates.dtype, device=coordinates.device),
        generator,
    )
    if isinstance(coordinates, NestedTensor):
        packed = coordinates.values()
        batch = coordinates.packed_batch_indices().to(coordinates.device)
        batch_rotation = rotation.index_select(0, batch)
        batch_translation = translation.squeeze(-2).index_select(0, batch)
        transformed = torch.bmm(packed.unsqueeze(1), batch_rotation.transpose(1, 2)).squeeze(1) + batch_translation
        return coordinates.packed_with_static_tail(transformed.to(coordinates.dtype))
    return apply_rigid_transform(coordinates, rotation, translation.squeeze(-2))


def _center_random_augmentation_nested(
    coordinates: Tensor | NestedTensor,
    coordinate_mask: Tensor | NestedTensor,
    translation_scale: float,
    *,
    generator: torch.Generator | None = None,
    augmentation: bool = True,
) -> Tensor | NestedTensor:
    r"""Centre valid coordinates then apply a random rigid transform and re-mask."""
    observed = coordinate_mask.to(torch.bool)
    centered = _center_coordinates_nested(coordinates, observed)
    transformed = _random_augmentation_nested(
        centered,
        translation_scale,
        generator=generator,
        augmentation=augmentation,
    )
    if isinstance(transformed, NestedTensor):
        if isinstance(observed, NestedTensor):
            mask_values = observed.values().to(device=transformed.device, dtype=torch.bool).reshape(-1, 1)
        else:
            mask_values = observed.to(device=transformed.device, dtype=torch.bool).reshape(-1, 1)
        if mask_values.shape[0] != transformed.values().shape[0]:
            raise ValueError("coordinate mask and nested coordinates layouts do not match")
        values = torch.where(mask_values, transformed.values(), torch.zeros_like(transformed.values()))
        return transformed.packed_with_static_tail(values)
    while observed.dim() < transformed.dim() - 1:
        observed = observed.unsqueeze(-2)
    observed = observed.to(device=transformed.device, dtype=torch.bool).expand_as(transformed[..., 0])
    return project_coordinates(transformed, observed)


def _draw_coordinate_noise(
    coordinates: Tensor | NestedTensor,
    coordinate_mask: Tensor | NestedTensor,
    generator: torch.Generator | None,
) -> Tensor | NestedTensor:
    r"""Draw standard-normal noise at valid atom positions in canonical sample order."""
    if isinstance(coordinates, NestedTensor):
        packed = coordinates.values()
        mask_values = coordinate_mask.values() if isinstance(coordinate_mask, NestedTensor) else coordinate_mask
        mask_flat = mask_values.to(torch.bool).reshape(-1)
        while mask_flat.dim() > 1:
            mask_flat = mask_flat.reshape(-1)
        count = int(mask_flat.sum())
        drawn = draw_normal_like(
            torch.empty((count, packed.shape[-1]), dtype=packed.dtype, device=packed.device), generator
        )
        noise = packed.new_zeros(packed.shape)
        if count:
            noise[mask_flat] = drawn.to(noise.dtype)
        return coordinates.packed_with_static_tail(noise)
    valid = coordinate_mask.to(torch.bool)
    while valid.dim() < coordinates.dim() - 1:
        valid = valid.unsqueeze(-2)
    valid = valid.expand_as(coordinates[..., 0]).reshape(-1)
    count = int(valid.sum())
    drawn = draw_normal_like(
        torch.empty((count, coordinates.shape[-1]), dtype=coordinates.dtype, device=coordinates.device), generator
    )
    noise = coordinates.new_zeros(coordinates.shape)
    if count:
        noise.view(-1, coordinates.shape[-1])[valid] = drawn.to(noise.dtype)
    return noise


def atom_window_info(feature_map: Mapping[str, Any], atom_encoder: RosettaFold3AtomAttentionEncoder) -> Any:
    r"""Return the local atom-window partition for repeated feature maps."""
    return atom_encoder.windowing(
        feature_map["reference_positions"],
        feature_map["reference_space_id"],
        feature_map["atom_mask"],
        feature_map["reference_mask"],
    ).window_info


def _discretize_distance_matrix_batched(
    distance_matrix: Tensor | NestedTensor,
    num_distance_bins: int = 38,
    min_distance: float = 3.25,
    max_distance: float = 50.75,
) -> Tensor | NestedTensor:
    r"""Discretize dense or nested distances into equally spaced bins with a catch-all final bin."""
    bin_width = (max_distance - min_distance) / num_distance_bins
    bins = (
        torch.arange(num_distance_bins, device=distance_matrix.device, dtype=distance_matrix.dtype) * bin_width
        + min_distance
    )
    return torch.bucketize(distance_matrix, bins)


def _gather_representative_coordinates(
    coordinates: Tensor | NestedTensor,
    representative_atom_index: Tensor | NestedTensor,
) -> Tensor | NestedTensor:
    r"""Gather each token's representative coordinates for dense or nested layouts."""
    if isinstance(coordinates, NestedTensor):
        if not isinstance(representative_atom_index, NestedTensor):
            raise ValueError("nested coordinates require a NestedTensor representative_atom_index")
        atom_offsets = coordinates.ragged_level_offsets(0, device=coordinates.device, dtype=torch.long)
        batch = representative_atom_index.packed_batch_indices().to(coordinates.device)
        index = atom_offsets.index_select(0, batch) + representative_atom_index.values().long()
        gathered = coordinates.values().index_select(0, index)
        return representative_atom_index.packed_with_static_tail(gathered)
    if isinstance(representative_atom_index, NestedTensor):
        raise ValueError("dense coordinates require a dense representative_atom_index")
    if representative_atom_index.ndim != coordinates.ndim - 1:
        if representative_atom_index.ndim == 1:
            representative_atom_index = representative_atom_index.unsqueeze(0).expand(coordinates.shape[0], -1)
        else:
            raise ValueError("representative_atom_index axes must match coordinates leading axes")
    gathered = torch.gather(
        coordinates,
        1,
        representative_atom_index.long().unsqueeze(-1).expand(-1, -1, coordinates.shape[-1]),
    )
    return gathered


def _c_beta_distances_batched(
    coordinates: Tensor | NestedTensor,
    token_classes: Tensor | NestedTensor,
    representative_atom_index: Tensor | NestedTensor,
    frame_atom_index: Tensor | NestedTensor,
) -> Tensor | NestedTensor:
    r"""Compute per-token C-beta geometry distances on dense or nested coordinates."""
    standard = torch.tensor(STANDARD_AMINO_ACID_TOKEN_IDS, device=coordinates.device, dtype=torch.long)
    if isinstance(coordinates, NestedTensor):
        token_classes_nested = cast(NestedTensor, token_classes)
        representative_nested = cast(NestedTensor, representative_atom_index)
        frame_nested = cast(NestedTensor, frame_atom_index)
        atom_offsets = coordinates.ragged_level_offsets(0, device=coordinates.device, dtype=torch.long)
        token_batch = token_classes_nested.packed_batch_indices().to(coordinates.device)
        frame = frame_nested.values().long()
        global_frame = atom_offsets.index_select(0, token_batch).unsqueeze(-1) + frame
        stacked = coordinates.values().index_select(0, global_frame.reshape(-1)).reshape(*frame.shape, 3)
        nitrogen, alpha_carbon, carbon = stacked[..., 0, :], stacked[..., 1, :], stacked[..., 2, :]
        observed_index = atom_offsets.index_select(0, token_batch) + representative_nested.values().long()
        observed_beta = coordinates.values().index_select(0, observed_index)
        classes = token_classes_nested.values().long()
        is_valid = torch.isin(classes, standard) & (classes != TOKEN_INDEX["G"])
        batch = token_classes_nested.packed_batch_indices().to(coordinates.device)
        all_standard = torch.ones_like(classes, dtype=torch.bool)
        all_standard.scatter_reduce_(0, batch, torch.isin(classes, standard), reduce="amin", include_self=True)
        is_valid = is_valid & all_standard.index_select(0, batch)
        ideal_beta = virtual_beta_carbon(nitrogen, alpha_carbon, carbon)
        distances = torch.norm(observed_beta - ideal_beta, dim=-1)
        distances = torch.where(is_valid, distances, torch.zeros_like(distances))
        return token_classes_nested.packed_with_static_tail(distances)
    if isinstance(token_classes, NestedTensor) or isinstance(representative_atom_index, NestedTensor):
        raise ValueError("dense coordinates require dense token index tensors")
    frame = frame_atom_index.long()
    if frame.ndim == 2:
        frame = frame.unsqueeze(0).expand(coordinates.shape[0], -1, -1)
    nitrogen = torch.gather(coordinates, 1, frame[..., 0].unsqueeze(-1).expand(-1, -1, 3))
    alpha_carbon = torch.gather(coordinates, 1, frame[..., 1].unsqueeze(-1).expand(-1, -1, 3))
    carbon = torch.gather(coordinates, 1, frame[..., 2].unsqueeze(-1).expand(-1, -1, 3))
    representative = representative_atom_index.long()
    if representative.ndim == 1:
        representative = representative.unsqueeze(0).expand(coordinates.shape[0], -1)
    observed_beta = torch.gather(
        coordinates,
        1,
        representative.unsqueeze(-1).expand(-1, -1, 3),
    )
    classes = token_classes.long()
    if classes.ndim == 1:
        classes = classes.unsqueeze(0).expand(coordinates.shape[0], -1)
    standard_mask = torch.isin(classes, standard) & (classes != TOKEN_INDEX["G"])
    is_valid_beta = standard_mask & torch.isin(classes, standard).all(dim=-1, keepdim=True)
    ideal_beta = virtual_beta_carbon(nitrogen, alpha_carbon, carbon)
    distances = torch.norm(observed_beta - ideal_beta, dim=-1)
    return torch.where(is_valid_beta, distances, torch.zeros_like(distances))


def _broadcast_token_logits_pair(logits: Tensor | NestedTensor) -> Tensor | NestedTensor:
    r"""Build ``[..., N, N, C]`` from token logits ``[..., N, C]`` by symmetrized outer sum."""
    return logits.unsqueeze(-2) + logits.unsqueeze(-3)


def _broadcast_token_logits_query(logits: Tensor | NestedTensor) -> Tensor | NestedTensor:
    r"""Broadcast token logits over the pair query axis, keeping one entry per key token."""
    return logits.unsqueeze(-3)


def _chiral_gradient_batched(
    coordinates: Tensor | NestedTensor,
    chiral_centers: Tensor | NestedTensor | None,
    chiral_center_dihedral_angles: Tensor | NestedTensor | None,
    stop_gradient_on_chiral_center: bool,
    atom_mask: Tensor | NestedTensor | None = None,
) -> Tensor | NestedTensor:
    r"""Closed-form chiral dihedral gradients for dense or nested batched coordinates."""
    if chiral_centers is None or chiral_center_dihedral_angles is None:
        return torch.zeros_like(coordinates)
    centers_raw = chiral_centers.values() if isinstance(chiral_centers, NestedTensor) else chiral_centers
    if centers_raw.numel() == 0:
        return torch.zeros_like(coordinates)
    if isinstance(coordinates, NestedTensor):
        if not isinstance(chiral_centers, NestedTensor):
            raise ValueError("nested coordinates require nested chiral centers")
        atom_offsets = coordinates.ragged_level_offsets(0, device=coordinates.device, dtype=torch.long)
        batch = chiral_centers.packed_batch_indices().to(coordinates.device)
        centers = chiral_centers.values().long().reshape(-1, 4)
        global_centers = atom_offsets.index_select(0, batch).unsqueeze(-1) + centers
        gathered = coordinates.values().index_select(0, global_centers.reshape(-1)).reshape(-1, 4, 3)
        angles = (
            chiral_center_dihedral_angles.values()
            if isinstance(chiral_center_dihedral_angles, NestedTensor)
            else chiral_center_dihedral_angles
        )
        gradients = _dihedral_mse_gradient(
            gathered[..., 0, :],
            gathered[..., 1, :],
            gathered[..., 2, :],
            gathered[..., 3, :],
            angles,
        )
        if stop_gradient_on_chiral_center:
            gradients = gradients.clone()
            gradients[..., 0, :] = 0.0
        flat_gradients = coordinates.values().new_zeros(coordinates.values().shape)
        flat_gradients.index_add_(0, global_centers.flatten(), gradients.flatten(0, 1).to(flat_gradients.dtype))
        if atom_mask is not None:
            mask_values = atom_mask.values() if isinstance(atom_mask, NestedTensor) else atom_mask
            flat_gradients = flat_gradients * mask_values.to(flat_gradients.dtype).unsqueeze(-1)
        return coordinates.packed_with_static_tail(flat_gradients)
    if isinstance(chiral_centers, NestedTensor):
        raise ValueError("dense coordinates require dense chiral centers")
    lead = coordinates.shape[:-2]
    centers = chiral_centers.long()
    if centers.ndim == 2:
        centers = centers.unsqueeze(0).expand(coordinates.shape[0], -1, -1)
    angles = chiral_center_dihedral_angles
    if angles.ndim == 1:
        angles = angles.unsqueeze(0).expand(coordinates.shape[0], -1)
    batch_size = coordinates.shape[0]
    batch_index = torch.arange(batch_size, device=coordinates.device).unsqueeze(-1).unsqueeze(-1)
    gathered = coordinates[batch_index, centers]
    gradients = _dihedral_mse_gradient(
        gathered[..., 0, :],
        gathered[..., 1, :],
        gathered[..., 2, :],
        gathered[..., 3, :],
        angles,
    )
    if stop_gradient_on_chiral_center:
        gradients = gradients.clone()
        gradients[..., 0, :] = 0.0
    flat_gradients = coordinates.new_zeros(coordinates.shape)
    flat_centers = centers.reshape(batch_size, -1, 1).expand(batch_size, -1, 3)
    flat_gradients.scatter_add_(1, flat_centers, gradients.reshape(batch_size, -1, 3).to(flat_gradients.dtype))
    if atom_mask is not None:
        mask = atom_mask.to(torch.bool)
        if mask.ndim == 1:
            mask = mask.unsqueeze(0)
        flat_gradients = flat_gradients * mask.unsqueeze(-1).to(flat_gradients.dtype)
    if lead != coordinates.shape[:-2]:
        flat_gradients = flat_gradients.reshape(*lead, coordinates.shape[-2], 3)
    return flat_gradients


def _gather_target_coordinates(
    coordinates: Tensor | NestedTensor,
    coordinate_mask: Tensor | NestedTensor,
    atom_index: Tensor | NestedTensor,
    atom_mask: Tensor | NestedTensor,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[Tensor | NestedTensor, Tensor | NestedTensor]:
    r"""Gather canonical target coordinates through ``atom_index`` on dense or nested layouts."""
    if isinstance(atom_index, NestedTensor):
        if not isinstance(atom_mask, NestedTensor):
            raise ValueError("nested atom indices require a nested atom_mask")
        batch = atom_index.packed_batch_indices().to(device=coordinates.device)
        index_values = atom_index.values().long()
        valid_index = index_values >= 0
        lengths = (
            coordinates.element_sizes()[:, 0].to(device=coordinates.device, dtype=torch.long)
            if isinstance(coordinates, NestedTensor)
            else torch.full((_nested_batch_length(atom_index),), coordinates.shape[1], device=device, dtype=torch.long)
        )
        if bool(((index_values < -1) | (index_values >= lengths.index_select(0, batch))).any()):
            fail("value_invalid", RequestRef("atom_index", "out of range"))
        safe = index_values.clamp_min(0)
        if isinstance(coordinates, NestedTensor):
            offsets = coordinates.ragged_level_offsets(0, device=coordinates.device, dtype=torch.long)
            global_index = offsets.index_select(0, batch) + safe
            gathered = coordinates.values().index_select(0, global_index)
            mask_values = coordinate_mask.values() if isinstance(coordinate_mask, NestedTensor) else coordinate_mask
            observed = mask_values.index_select(0, global_index) & valid_index
            gathered = gathered * observed.unsqueeze(-1).to(gathered.dtype)
            observed = observed & atom_mask.values().to(torch.bool)
            lengths_model = atom_index.element_sizes()[:, 0]
            gathered_out = atom_index.packed_with_static_tail(gathered.to(dtype=dtype, device=device))
            observed_out = atom_index.packed_with_lengths(observed, lengths_model)
            return gathered_out, observed_out
        total_atoms = coordinates.shape[1]
        global_index = batch * total_atoms + safe
        flat_coordinates = coordinates.to(device=device).reshape(-1, 3)
        flat_mask = coordinate_mask.to(device=device, dtype=torch.bool).reshape(-1)
        gathered = flat_coordinates.index_select(0, global_index)
        observed = flat_mask.index_select(0, global_index) & valid_index & atom_mask.values().to(torch.bool)
        gathered = gathered * observed.unsqueeze(-1).to(gathered.dtype)
        lengths_model = atom_index.element_sizes()[:, 0]
        return (
            atom_index.packed_with_static_tail(gathered.to(dtype=dtype, device=device)),
            atom_index.packed_with_lengths(observed, lengths_model),
        )
    if isinstance(atom_mask, NestedTensor) or isinstance(coordinates, NestedTensor):
        raise ValueError("dense atom indices require dense target coordinates")
    gathered, observed = gather_model_coordinates(coordinates, coordinate_mask, atom_index, atom_mask)
    gathered = project_model_coordinates(
        gathered,
        observed,
        dtype=dtype,
        feature="RoseTTAFold3 training target",
    ).to(device=device)
    return gathered, observed.to(device=device)


def _flatten_noisy_inputs(
    noisy_coordinates: Tensor | NestedTensor,
    noise_level: Tensor | NestedTensor,
    *,
    input: RosettaFold3Input,
    batch_size: int,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[Tensor | NestedTensor, Tensor, int]:
    r"""Flatten dense or nested ``(B, S, A, 3)`` coordinates and ``(B, S)`` noise levels."""
    nested_input = isinstance(input.atom_mask, NestedTensor)
    if isinstance(noisy_coordinates, NestedTensor):
        if not nested_input:
            raise ValueError("dense input atom layout requires dense noisy coordinates")
        if len(noisy_coordinates.shape) != 4 or int(noisy_coordinates.shape[0]) != batch_size:
            fail(
                "value_invalid",
                RequestRef("noisy_coordinates", str(tuple(noisy_coordinates.shape))),
                expected=f"({batch_size}, samples, atoms, 3)",
            )
        num_samples = int(noisy_coordinates.shape[1])
        if int(noisy_coordinates.shape[-1]) != 3:
            fail(
                "value_invalid",
                RequestRef("noisy_coordinates", str(tuple(noisy_coordinates.shape))),
                expected="XYZ final axis",
            )
        flat_noisy = flatten_batch(noisy_coordinates)
        flat_noisy = _project_noisy_coordinates(
            flat_noisy, input=input, num_samples=num_samples, dtype=dtype, device=device
        )
    else:
        if noisy_coordinates.ndim != 4 or noisy_coordinates.shape[0] != batch_size or noisy_coordinates.shape[-1] != 3:
            fail(
                "value_invalid",
                RequestRef("noisy_coordinates", str(tuple(noisy_coordinates.shape))),
                expected=f"({batch_size}, samples, atoms, 3)",
            )
        num_samples = int(noisy_coordinates.shape[1])
        if nested_input:
            flat_dense = flatten_batch(noisy_coordinates)
            mask_layout = cast(NestedTensor, repeat_batch(cast(NestedTensor, input.atom_mask), num_samples))
            flat_noisy = _project_dense_to_nested(flat_dense, mask_layout, dtype=dtype, device=device)
        else:
            if noisy_coordinates.shape[2] != input.atom_mask.shape[1]:
                fail(
                    "value_invalid",
                    RequestRef("noisy_coordinates", str(tuple(noisy_coordinates.shape))),
                    expected=f"({batch_size}, {num_samples}, {input.atom_mask.shape[1]}, 3)",
                )
            flat_noisy = flatten_batch(noisy_coordinates.to(device=device, dtype=dtype))
    if isinstance(noise_level, NestedTensor):
        if list(noise_level.shape) != [batch_size, num_samples]:
            fail(
                "value_invalid",
                RequestRef("noise_level", str(tuple(noise_level.shape))),
                expected=f"({batch_size}, {num_samples})",
            )
        flat_levels = noise_level.values().reshape(-1).to(device=device, dtype=dtype)
    else:
        if noise_level.ndim != 2 or noise_level.shape != (batch_size, num_samples):
            fail(
                "value_invalid",
                RequestRef("noise_level", str(tuple(noise_level.shape))),
                expected=f"({batch_size}, {num_samples})",
            )
        flat_levels = noise_level.to(device=device, dtype=dtype).reshape(-1)
    return flat_noisy, flat_levels, num_samples


def _project_dense_to_nested(
    dense: Tensor,
    atom_mask: NestedTensor,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> NestedTensor:
    layout = cast(
        NestedTensor,
        torch.cat([atom_mask.unsqueeze(-1).to(dtype=dtype)] * dense.shape[-1], dim=-1),
    )
    nested = cast(NestedTensor, layout.nested_like(dense.to(device=device, dtype=dtype), strict=False))
    mask_values = atom_mask.values().to(device=device, dtype=torch.bool)
    return nested.packed_with_static_tail(nested.values() * mask_values.unsqueeze(-1).to(dtype=dtype))


def _project_noisy_coordinates(
    noisy: Tensor | NestedTensor,
    *,
    input: RosettaFold3Input,
    num_samples: int,
    dtype: torch.dtype,
    device: torch.device,
) -> Tensor | NestedTensor:
    if isinstance(noisy, NestedTensor):
        mask = cast(NestedTensor, repeat_batch(cast(NestedTensor, input.atom_mask), num_samples))
        nested_noisy = noisy if noisy.ragged_dims == (0,) else cast(NestedTensor, flatten_batch(noisy))
        mask_values = mask.values().to(device=nested_noisy.device, dtype=torch.bool)
        values = nested_noisy.values().to(device=device, dtype=dtype)
        values = values * mask_values.unsqueeze(-1).to(dtype=dtype)
        return nested_noisy.packed_with_static_tail(values)
    mask = cast(NestedTensor, repeat_batch(input.atom_mask, num_samples))
    return _project_dense_to_nested(noisy, mask, dtype=dtype, device=device)


def _map_atom_logits(
    logits: Tensor | NestedTensor,
    atom_to_token: Tensor | NestedTensor,
    atom_token_index: Tensor | NestedTensor,
) -> Tensor | NestedTensor:
    r"""Gather token-slot logits ``(..., N, max_atoms_per_token, D)`` onto the atom axis."""
    slots = logits.shape[-2]
    if isinstance(logits, NestedTensor):
        if not isinstance(atom_to_token, NestedTensor) or not isinstance(atom_token_index, NestedTensor):
            raise ValueError("nested token logits require nested atom indices")
        token_values = atom_to_token.values().long()
        slot_values = atom_token_index.values().long()
        if bool(((slot_values < 0) | (slot_values >= slots)).any()):
            fail("model_capacity", RequestRef("atom_token_index", f"not below {slots}"))
        logit_values = logits.values()
        batch = atom_to_token.packed_batch_indices().to(logits.device)
        offsets = logits.ragged_level_offsets(0, device=logits.device, dtype=torch.long)
        token_rows = offsets.index_select(0, batch) + token_values
        selected = logit_values[token_rows, slot_values]
        return atom_to_token.packed_with_static_tail(selected)
    if isinstance(atom_to_token, NestedTensor) or isinstance(atom_token_index, NestedTensor):
        raise ValueError("dense token logits require dense atom indices")
    token_slots = atom_token_index.long()
    if bool(((token_slots < 0) | (token_slots >= slots)).any()):
        fail("model_capacity", RequestRef("atom_token_index", f"not below {slots}"))
    if logits.ndim == 4 and atom_to_token.ndim == 2:
        batch = torch.arange(logits.shape[0], device=logits.device).unsqueeze(-1).expand_as(atom_to_token)
        return logits[batch, atom_to_token.long(), token_slots]
    return logits[:, atom_to_token.long(), token_slots, :]


def _dihedral_mse_gradient(
    a: Tensor,
    b: Tensor,
    c: Tensor,
    d: Tensor,
    true_dihedral_angles: Tensor,
    eps: float = 1e-6,
) -> Tensor:
    r"""Closed-form gradient of dihedral-angle squared error with respect to four atom positions."""
    og_shape = a.shape
    target_shape = og_shape[:-1]
    target_numel = math.prod(target_shape)
    if true_dihedral_angles.shape != target_shape:
        if true_dihedral_angles.numel() == target_numel:
            true_dihedral_angles = true_dihedral_angles.reshape(target_shape)
        elif len(target_shape) > 1 and true_dihedral_angles.numel() == target_shape[-1]:
            true_dihedral_angles = true_dihedral_angles.reshape(
                *([1] * (len(target_shape) - 1)), target_shape[-1]
            ).expand(target_shape)
        elif true_dihedral_angles.numel() == 1:
            true_dihedral_angles = true_dihedral_angles.expand(target_shape)
        else:
            fail(
                "value_invalid",
                RequestRef("chiral_center_dihedral_angles", str(tuple(true_dihedral_angles.shape))),
                expected=tuple(target_shape),
            )
    true_dihedral_angles = true_dihedral_angles.contiguous()
    a = a.reshape(-1, 3)
    b = b.reshape(-1, 3)
    c = c.reshape(-1, 3)
    d = d.reshape(-1, 3)
    true_dihedral_angles = true_dihedral_angles.reshape(-1)
    batch_size = a.shape[0]
    identity = torch.eye(3, device=a.device, dtype=a.dtype).unsqueeze(0).repeat(batch_size, 1, 1)
    b0 = a - b
    b1 = c - b
    b2 = d - c
    b1_norm = torch.norm(b1, dim=-1, keepdim=True)
    b1n = b1 / (b1_norm + eps)
    v = b0 - torch.sum(b0 * b1n, dim=-1, keepdim=True) * b1n
    w = b2 - torch.sum(b2 * b1n, dim=-1, keepdim=True) * b1n
    x = torch.sum(v * w, dim=-1)
    y = torch.sum(torch.cross(b1n, v, dim=-1) * w, dim=-1)
    dihedral_angles = torch.atan2(y + eps, x + eps)
    db0_db = -identity
    db1_db = -identity
    db1_dc = identity
    db2_dc = -identity
    db0_da = identity
    db2_dd = identity
    dmse_ddih = 2 * (dihedral_angles - true_dihedral_angles)
    ddih_dx = -y / (x**2 + y**2 + eps)
    ddih_dy = x / (x**2 + y**2 + eps)
    dy_dv = -torch.cross(b1n, w, dim=-1)
    dy_dw = torch.cross(b1n, v, dim=-1)
    dx_dv = w
    dx_dw = v
    dw_db1n = -torch.sum(b2 * b1n, dim=-1, keepdim=True).unsqueeze(-1) * identity - torch.bmm(
        b2.unsqueeze(-1), b1n.unsqueeze(1)
    )
    db1n_db1 = (b1_norm + eps).unsqueeze(-1) * identity / (b1_norm**2 + eps).unsqueeze(-1) - torch.bmm(
        b1.unsqueeze(-1), b1.unsqueeze(1)
    ) / (b1_norm**2 + eps).unsqueeze(-1)
    dv_db1n = -torch.sum(b0 * b1n, dim=-1, keepdim=True).unsqueeze(-1) * identity - torch.bmm(
        b0.unsqueeze(-1), b1n.unsqueeze(1)
    )
    dv_db0 = identity - torch.bmm(b1n.unsqueeze(-1), b1n.unsqueeze(1))
    dw_db2 = identity - torch.bmm(b1n.unsqueeze(-1), b1n.unsqueeze(1))
    ddih_dx = ddih_dx.view(-1, 1, 1)
    ddih_dy = ddih_dy.view(-1, 1, 1)
    dmse_ddih = dmse_ddih.view(-1, 1, 1)
    dx_dv = dx_dv.unsqueeze(1)
    dx_dw = dx_dw.unsqueeze(1)
    dy_dv = dy_dv.unsqueeze(1)
    dy_dw = dy_dw.unsqueeze(1)
    dv_da = torch.matmul(dv_db0, db0_da)
    ddih_da = torch.bmm((ddih_dx * dx_dv), dv_da) + torch.bmm((ddih_dy * dy_dv), dv_da)
    dmse_da = torch.bmm(dmse_ddih, ddih_da)
    db1n_db = torch.matmul(db1n_db1, db1_db)
    dv_db = torch.matmul(dv_db0, db0_db) + torch.matmul(dv_db1n.transpose(-1, -2), db1n_db)
    dw_db = torch.matmul(dw_db1n.transpose(-1, -2), db1n_db)
    dx_db = torch.bmm(dx_dv, dv_db) + torch.bmm(dx_dw, dw_db)
    dy_db = torch.bmm(dy_dv, dv_db) + torch.bmm(dy_dw, dw_db)
    ddih_db = torch.bmm(ddih_dx, dx_db) + torch.bmm(ddih_dy, dy_db)
    dmse_db = torch.bmm(dmse_ddih, ddih_db)
    db1n_dc = torch.matmul(db1n_db1, db1_dc)
    dv_dc = torch.matmul(dv_db1n.transpose(-1, -2), db1n_dc)
    dw_dc = torch.matmul(dw_db2, db2_dc) + torch.matmul(dw_db1n.transpose(-1, -2), db1n_dc)
    dx_dc = torch.bmm(dx_dv, dv_dc) + torch.bmm(dx_dw, dw_dc)
    dy_dc = torch.bmm(dy_dv, dv_dc) + torch.bmm(dy_dw, dw_dc)
    ddih_dc = torch.bmm(ddih_dx, dx_dc) + torch.bmm(ddih_dy, dy_dc)
    dmse_dc = torch.bmm(dmse_ddih, ddih_dc)
    dw_dd = torch.matmul(dw_db2, db2_dd)
    ddih_dd = torch.bmm((ddih_dx * dx_dw), dw_dd) + torch.bmm((ddih_dy * dy_dw), dw_dd)
    dmse_dd = torch.bmm(dmse_ddih, ddih_dd)
    dmse_da = dmse_da.view(og_shape).unsqueeze(-2)
    dmse_db = dmse_db.view(og_shape).unsqueeze(-2)
    dmse_dc = dmse_dc.view(og_shape).unsqueeze(-2)
    dmse_dd = dmse_dd.view(og_shape).unsqueeze(-2)
    return torch.cat([dmse_da, dmse_db, dmse_dc, dmse_dd], dim=-2)


def noise_scale_to_noise_level(noise_scale: Tensor | float, *, sigma_data: float = 16.0, eps: float = 1e-8) -> Tensor:
    r"""Convert a noise scale in angstroms to its standard-normal noise level."""
    noise_scale_tensor = torch.as_tensor(noise_scale)
    return (torch.log(torch.clamp(noise_scale_tensor, min=eps) / sigma_data) + 1.2) / 1.5


def noise_level_to_noise_scale(noise_level: Tensor | float, *, sigma_data: float = 16.0) -> Tensor:
    r"""Convert a standard-normal noise level to its noise scale in angstroms."""
    return sigma_data * torch.exp((torch.as_tensor(noise_level) * 1.5) - 1.2)


def noise_scale_distribution(
    size: Sequence[int],
    *,
    generator: torch.Generator | None = None,
    sigma_data: float = 16.0,
    device: torch.device | None = None,
) -> Tensor:
    r"""Sample log-normal noise scales in angstroms."""
    sample_device = device if generator is None else generator.device
    noise_level = torch.randn(tuple(size), generator=generator, device=sample_device)
    return noise_level_to_noise_scale(noise_level, sigma_data=sigma_data)


def discretize_distance_matrix(
    distance_matrix: Tensor,
    num_distance_bins: int = 38,
    min_distance: float = 3.25,
    max_distance: float = 50.75,
) -> Tensor:
    r"""Discretize distances into equally spaced bins with a catch-all final bin."""
    return cast(
        Tensor, _discretize_distance_matrix_batched(distance_matrix, num_distance_bins, min_distance, max_distance)
    )


def c_beta_distances(
    coordinates: Tensor,
    token_classes: Tensor,
    representative_atom_index: Tensor,
    frame_atom_index: Tensor,
) -> Tensor:
    r"""Compute per-token distances between observed and ideal C-beta positions."""
    return cast(
        Tensor,
        _c_beta_distances_batched(coordinates, token_classes, representative_atom_index, frame_atom_index),
    )


_IPTM_WEIGHT = 0.8


def _realize_msa_batched(
    msa_tokens: Tensor | NestedTensor,
    deletion_counts: Tensor | NestedTensor,
    msa_mask: Tensor | NestedTensor,
    *,
    max_depth: int,
    generator: torch.Generator | None,
    msa_pairing: Tensor | NestedTensor | None = None,
) -> tuple[Tensor | NestedTensor, Tensor | NestedTensor, Tensor | NestedTensor, Tensor | NestedTensor | None]:
    r"""Uniformly sample MSA rows while preserving query row 0 and padding-free RNG.

    Mirrors AtomWorks ``uniformly_select_rows(..., preserve_first_index=True)``:
    when ``n_rows <= max_depth`` all rows are kept in order without consuming RNG;
    otherwise row 0 is kept and only rows ``1..n_rows-1`` are permuted.
    """
    max_depth = operator.index(max_depth)
    if max_depth < 1:
        fail("value_invalid", RequestRef("max_depth", str(max_depth)), minimum=1)
    device = msa_tokens.device
    random_device = device if generator is None else generator.device

    if isinstance(msa_tokens, NestedTensor):
        if not isinstance(deletion_counts, NestedTensor) or not isinstance(msa_mask, NestedTensor):
            raise ValueError("nested MSA fields require nested deletion counts and mask")
        if msa_pairing is not None and not isinstance(msa_pairing, NestedTensor):
            raise ValueError("nested MSA pairing requires nested pairing")
        sizes = msa_tokens.element_sizes(device=device)
        row_counts = sizes[:, 0].to(dtype=torch.long)
        token_lengths = sizes[:, 1].to(dtype=torch.long)
        batch_size = int(row_counts.numel())
        total_rows = int(row_counts.sum().item())
        if total_rows == 0:
            empty_lengths = torch.zeros(batch_size, dtype=torch.long)
            col_lengths = token_lengths.to(device="cpu", dtype=torch.long)

            def empty_field(field: Tensor | NestedTensor | None) -> Tensor | NestedTensor | None:
                if field is None:
                    return None
                if not isinstance(field, NestedTensor):
                    raise ValueError("nested MSA fields must share the nested layout")
                return field.packed_with_rectangular_lengths(
                    field.values().new_empty((0, *field.values().shape[1:])), empty_lengths, col_lengths
                )

            return (
                empty_field(msa_tokens),  # type: ignore[return-value]
                empty_field(deletion_counts),  # type: ignore[return-value]
                empty_field(msa_mask),  # type: ignore[return-value]
                empty_field(msa_pairing),
            )
        row_batch = torch.repeat_interleave(
            torch.arange(batch_size, device=device, dtype=torch.long), row_counts, output_size=total_rows
        )
        row_local = msa_tokens.packed_local_indices(0, device=device, dtype=torch.long)
        row_token_lengths = token_lengths[row_batch]
        mask_values = msa_mask.values().to(dtype=torch.get_default_dtype())
        row_valid = torch.segment_reduce(mask_values, "max", lengths=row_token_lengths, unsafe=True) > 0
        is_first = row_local == 0
        active = is_first | row_valid
        active_counts = torch.zeros(batch_size, dtype=torch.long, device=device).scatter_add_(
            0, row_batch, active.to(dtype=torch.long)
        )
        overflow = active_counts > max_depth
        if bool(overflow.any()):
            random_keys = torch.empty(total_rows, device=random_device).uniform_(generator=generator).to(device)
        else:
            random_keys = torch.zeros(total_rows, device=device)
        priority = torch.where(overflow[row_batch], random_keys, -row_local.to(dtype=random_keys.dtype))
        candidate_rows = torch.nonzero(active & ~is_first, as_tuple=False).reshape(-1)
        first_rows = torch.nonzero(is_first, as_tuple=False).reshape(-1)
        first_batches = row_batch[first_rows]
        first_order = torch.argsort(first_batches, stable=True)
        first_rows = first_rows[first_order]
        first_batches = first_batches[first_order]
        if candidate_rows.numel():
            candidate_batch = row_batch[candidate_rows]
            order = torch.argsort(priority[candidate_rows], descending=True, stable=True)
            order = order[torch.argsort(candidate_batch[order], stable=True)]
            sorted_candidates = candidate_rows[order]
            sorted_batches = candidate_batch[order]
            candidate_counts = active_counts - 1
            starts = candidate_counts.cumsum(0) - candidate_counts
            ranks = torch.arange(sorted_candidates.numel(), device=device, dtype=torch.long) - starts[sorted_batches]
            keep = ranks < max_depth - 1
            kept_rows = sorted_candidates[keep]
            kept_batches = sorted_batches[keep]
            kept_ranks = ranks[keep]
        else:
            kept_rows = candidate_rows
            kept_batches = row_batch[candidate_rows]
            kept_ranks = torch.empty_like(kept_rows)
        selected_rows = torch.cat((first_rows, kept_rows))
        selected_batches = torch.cat((first_batches, kept_batches))
        local_order = torch.cat((torch.zeros(first_rows.numel(), dtype=torch.long, device=device), kept_ranks + 1))
        order = torch.argsort(local_order, stable=True)
        order = order[torch.argsort(selected_batches[order], stable=True)]
        source_rows = selected_rows[order]
        output_batches = selected_batches[order]
        row_lengths_cpu = torch.bincount(output_batches, minlength=batch_size).to(device="cpu", dtype=torch.long)
        col_lengths_cpu = token_lengths.to(device="cpu", dtype=torch.long)
        row_offsets = msa_tokens.ragged_level_offsets(1, device=device, dtype=torch.long)
        source_starts = row_offsets[source_rows]
        output_row_tokens = token_lengths[output_batches]
        total_entries = int(output_row_tokens.sum().item())
        output_starts = torch.cat((torch.zeros(1, dtype=torch.long, device=device), output_row_tokens.cumsum(0)[:-1]))
        entry_rows = torch.repeat_interleave(
            torch.arange(source_rows.numel(), device=device, dtype=torch.long),
            output_row_tokens,
            output_size=total_entries,
        )
        source_index = (
            source_starts[entry_rows]
            + torch.arange(total_entries, device=device, dtype=torch.long)
            - output_starts[entry_rows]
        )

        def realize(field: Tensor | NestedTensor | None) -> Tensor | NestedTensor | None:
            if field is None:
                return None
            if not isinstance(field, NestedTensor):
                raise ValueError("nested MSA fields must share the nested layout")
            values = field.values()
            selected = values.index_select(0, source_index)
            return field.packed_with_rectangular_lengths(selected, row_lengths_cpu, col_lengths_cpu)

        return (
            realize(msa_tokens),  # type: ignore[return-value]
            realize(deletion_counts),  # type: ignore[return-value]
            realize(msa_mask),  # type: ignore[return-value]
            realize(msa_pairing),
        )

    tokens = msa_tokens
    deletions = deletion_counts
    mask = msa_mask
    pairing = msa_pairing
    batch_size = int(tokens.shape[0])
    rows = int(tokens.shape[-2])
    out_rows = min(rows, max_depth)
    row_valid = mask.to(torch.bool).any(dim=-1)
    candidates_valid = row_valid[:, 1:]
    candidate_counts = candidates_valid.sum(dim=-1)
    active_counts = candidate_counts + 1
    overflow = active_counts > max_depth
    if rows > 1:
        if bool(overflow.any()):
            random_keys = (
                torch.empty((batch_size, rows - 1), device=random_device).uniform_(generator=generator).to(device)
            )
        else:
            random_keys = torch.zeros((batch_size, rows - 1), device=device)
        local_rows = torch.arange(1, rows, device=device).to(dtype=random_keys.dtype).unsqueeze(0)
        priority = torch.where(overflow[:, None], random_keys, -local_rows)
        priority = priority.masked_fill(~candidates_valid, -torch.inf)
        order = torch.argsort(priority, dim=1, descending=True, stable=True)
        candidate_order = order + 1
        extra_slots = out_rows - 1
        if extra_slots > 0:
            taken = torch.minimum(candidate_counts, torch.full_like(candidate_counts, extra_slots))
            extra_valid = torch.arange(extra_slots, device=device).unsqueeze(0) < taken.unsqueeze(1)
            extra_rows = torch.where(
                extra_valid, candidate_order[:, :extra_slots], torch.zeros_like(extra_valid, dtype=torch.long)
            )
            selected_index = torch.cat((torch.zeros(batch_size, 1, dtype=torch.long, device=device), extra_rows), dim=1)
            row_keep = torch.cat((torch.ones(batch_size, 1, dtype=torch.bool, device=device), extra_valid), dim=1)
        else:
            selected_index = torch.zeros(batch_size, 1, dtype=torch.long, device=device)
            row_keep = torch.ones(batch_size, 1, dtype=torch.bool, device=device)
    else:
        selected_index = torch.zeros(batch_size, 1, dtype=torch.long, device=device)
        row_keep = torch.ones(batch_size, 1, dtype=torch.bool, device=device)

    def gather_rows(value: Tensor) -> Tensor:
        index = selected_index.reshape(batch_size, out_rows, *((1,) * (value.ndim - 2))).expand(
            batch_size, out_rows, *value.shape[2:]
        )
        return torch.gather(value, 1, index)

    selected_mask = gather_rows(mask.to(torch.bool)) & row_keep.reshape(batch_size, out_rows, *((1,) * (mask.ndim - 2)))
    selected_tokens = gather_rows(tokens)
    selected_deletions = gather_rows(deletions)
    selected_pairing = None if pairing is None else gather_rows(pairing)
    return selected_tokens, selected_deletions, selected_mask, selected_pairing


def _msa_rows_batched(
    tokens: Tensor | NestedTensor,
    deletions: Tensor | NestedTensor,
    mask: Tensor | NestedTensor,
    *,
    raw_msa_size: int,
    dtype: torch.dtype,
    pairing: Tensor | NestedTensor | None = None,
) -> Tensor | NestedTensor:
    r"""Convert canonical tokens and deletion counts into raw RF3 MSA features."""
    one_hot = F.one_hot(tokens.long().clamp(0, len(TOKENS) - 1), len(TOKENS)).to(dtype=dtype)
    one_hot = one_hot * mask.unsqueeze(-1).to(dtype=dtype)
    counts = deletions.to(dtype=dtype).clamp_min(0)
    has_deletion = (counts > 0).to(dtype=dtype).unsqueeze(-1)
    deletion_value = (torch.atan(counts / 3.0) * (2.0 / torch.pi)).unsqueeze(-1)
    features = [one_hot, has_deletion, deletion_value]
    if raw_msa_size >= len(TOKENS) + 3:
        if pairing is None:
            paired = torch.ones(*tokens.shape, 1, dtype=dtype, device=tokens.device)
        else:
            paired = pairing.to(dtype=dtype).unsqueeze(-1)
        features.append(paired)
    rows = torch.cat(features, dim=-1)
    if raw_msa_size < rows.shape[-1]:
        rows = rows[..., :raw_msa_size]
    return rows


def _align_embedding_mask(
    embedding: Tensor | NestedTensor,
    atom_mask: Tensor | NestedTensor,
    atom_level_embedding_mask: Tensor | NestedTensor,
) -> Tensor | NestedTensor:
    r"""Align an atom-level embedding mask to the conformer tensor's dense or nested layout."""
    if isinstance(embedding, NestedTensor):
        if not isinstance(atom_mask, NestedTensor) or not isinstance(atom_level_embedding_mask, NestedTensor):
            fail("value_invalid", RequestRef("atom_level_embedding", "layout mismatch"))
        if embedding.element_sizes()[:, 1].tolist() != atom_level_embedding_mask.element_sizes()[:, 0].tolist():
            fail("value_invalid", RequestRef("atom_level_embedding", "atom axis does not match atom_mask"))
        if embedding.ragged_dims != (1,):
            fail(
                "value_invalid",
                RequestRef("atom_level_embedding", str(embedding.ragged_dims)),
                expected="(1,)",
            )
        packed = embedding.values()
        mask_values = atom_level_embedding_mask.to(device=embedding.device, dtype=torch.bool).values()
        if packed.ndim != 3 or int(mask_values.numel()) != int(packed.shape[0]):
            fail("value_invalid", RequestRef("atom_level_embedding", "layout mismatch"))
        aligned = mask_values.reshape(-1, 1, 1).expand(-1, int(packed.shape[1]), int(packed.shape[2])).contiguous()
        return embedding.packed_with_static_tail(aligned)
    if isinstance(atom_level_embedding_mask, NestedTensor):
        fail("value_invalid", RequestRef("atom_level_embedding", "dense embedding requires dense atom mask"))
    return atom_level_embedding_mask.to(torch.bool)[:, None, :, None]


def _build_rosettafold3_raw_features(
    input: RosettaFold3Input,
    *,
    dtype: torch.dtype,
    msa_max_depth: int,
    msa_cycles: int,
    raw_msa_size: int,
    atom_features_config: RosettaFold3AtomFeaturesConfig,
    atom_feature_names: Sequence[str],
    num_distogram_bins: int,
    atom_level_embedding_size: int,
    atom_level_embedding_conformers: int,
    generator: torch.Generator | None = None,
) -> dict[str, Any]:
    r"""Build a batched dense-or-nested RF3 feature dictionary."""
    atom_features = input.atom_features
    token_features = input.token_features
    atom_device = atom_features.device
    token_device = token_features.device
    atom_mask = input.atom_mask.to(torch.bool)
    token_mask = input.token_mask.to(torch.bool)
    pair_mask = pair_mask_from_token_mask(token_mask, backend="auto")
    msa_mask = input.msa_mask.to(torch.bool) & token_mask.unsqueeze(-2)
    if int(atom_features.shape[-1]) != atom_features_config.size:
        fail(
            "value_invalid",
            RequestRef("atom_features", str(atom_features.shape[-1])),
            model=atom_features_config.size,
        )
    slices = atom_features_config.slices(atom_feature_names)
    reference_mask = input.reference_mask.to(torch.bool) & atom_mask
    reference_positions = input.reference_positions.to(device=atom_device, dtype=dtype)
    reference_charges = input.reference_charges.to(device=atom_device, dtype=dtype)
    ref_element = atom_features[..., slices["ref_element"]].to(device=atom_device, dtype=dtype)
    ref_atom_name_chars = atom_features[..., slices["ref_atom_name_chars"]].to(device=atom_device, dtype=dtype)
    reference_position_ground_truth = atom_features[..., slices["ref_pos_ground_truth"]].to(
        device=atom_device, dtype=dtype
    )
    has_atom_level_embedding = atom_features[..., slices["has_atom_level_embedding"]].to(
        device=atom_device, dtype=dtype
    )
    atom_features_1d = torch.cat(
        [
            reference_mask.to(device=atom_device, dtype=dtype).unsqueeze(-1),
            ref_element,
            ref_atom_name_chars,
            reference_position_ground_truth,
            has_atom_level_embedding,
        ],
        dim=-1,
    )
    has_embedding_mask = (has_atom_level_embedding > 0).any(dim=-1) & atom_mask
    embedding = input.atom_level_embedding
    embedding_mask: Tensor | NestedTensor | None = None
    if embedding is not None:
        if len(embedding.shape) != 4:
            fail(
                "value_invalid",
                RequestRef("atom_level_embedding", str(tuple(embedding.shape))),
                expected="(batch, conformers, atoms, atom_level_embedding_size)",
            )
        if int(embedding.shape[-3]) != atom_level_embedding_conformers:
            fail(
                "value_invalid",
                RequestRef("atom_level_embedding", str(tuple(embedding.shape))),
                expected=(atom_level_embedding_conformers, int(embedding.shape[-2]), atom_level_embedding_size),
            )
        if int(embedding.shape[-1]) != atom_level_embedding_size:
            fail(
                "value_invalid",
                RequestRef("atom_level_embedding", str(tuple(embedding.shape))),
                expected=(atom_level_embedding_conformers, int(embedding.shape[-2]), atom_level_embedding_size),
            )
        if isinstance(embedding, NestedTensor):
            if not isinstance(atom_mask, NestedTensor):
                fail("value_invalid", RequestRef("atom_level_embedding", "nested embedding requires nested atom_mask"))
            if embedding.element_sizes()[:, 1].tolist() != atom_mask.element_sizes()[:, 0].tolist():
                fail("value_invalid", RequestRef("atom_level_embedding", "atom axis does not match atom_mask"))
        else:
            if isinstance(atom_mask, NestedTensor):
                fail("value_invalid", RequestRef("atom_level_embedding", "dense embedding requires dense atom_mask"))
            if int(embedding.shape[-2]) != int(atom_mask.shape[-1]):
                fail("value_invalid", RequestRef("atom_level_embedding", "atom axis does not match atom_mask"))
        if not embedding.is_floating_point():
            fail(
                "value_invalid",
                RequestRef("atom_level_embedding", str(embedding.dtype)),
                expected="floating point tensor",
            )
        embedding_mask = _align_embedding_mask(embedding, atom_mask, has_embedding_mask)
        embedding = project_model_features(
            embedding,
            embedding_mask.bool(),
            dtype=dtype,
            feature="RoseTTAFold3 atom-level embeddings",
        )
        if not _any_true(has_embedding_mask):
            embedding = None
            embedding_mask = None
    elif _any_true(has_embedding_mask):
        fail("value_invalid", RequestRef("atom_level_embedding", "missing"))
    reference_space_id = input.reference_space_id.to(device=atom_device).long()
    atom_to_token = input.atom_to_token.to(device=atom_device).long()
    atom_token_index = input.atom_token_index.to(device=atom_device).long()
    token_features = token_features.to(device=token_device, dtype=dtype)
    num_classes = len(TOKENS)
    token_type = token_features[..., :num_classes]
    profile = token_features[..., num_classes : 2 * num_classes]
    if token_features.shape[-1] > 2 * num_classes:
        deletion_mean = token_features[..., 2 * num_classes : 2 * num_classes + 1]
    else:
        deletion_mean = token_features[..., -1:]
    seq = input.seq
    if seq is None:
        seq = token_type.argmax(dim=-1)
    seq = seq.to(device=atom_device).long()
    token_bonds = input.token_bonds.to(device=token_device, dtype=dtype)
    msa_tokens = input.msa_tokens.to(device=token_device).long()
    msa_deletions = input.msa_deletion_counts.to(device=token_device)
    msa_pairing = input.msa_pairing.to(device=token_device) if input.msa_pairing is not None else None
    cycles = max(1, msa_cycles)
    msa_stack_list: list[Tensor | NestedTensor] = []
    msa_mask_stack_list: list[Tensor | NestedTensor] = []
    for _ in range(cycles):
        realized_tokens, realized_deletions, realized_mask, realized_pairing = _realize_msa_batched(
            msa_tokens,
            msa_deletions,
            msa_mask,
            max_depth=msa_max_depth,
            generator=generator,
            msa_pairing=msa_pairing,
        )
        rows = _msa_rows_batched(
            realized_tokens,
            realized_deletions,
            realized_mask,
            raw_msa_size=raw_msa_size,
            dtype=dtype,
            pairing=realized_pairing,
        ).to(device=atom_device)
        msa_stack_list.append(rows)
        msa_mask_stack_list.append(realized_mask.to(device=atom_device, dtype=torch.bool))
    msa_stack = tuple(msa_stack_list)
    msa_mask_stack = tuple(msa_mask_stack_list)
    template = input.template_features
    if template is not None:
        has_condition = template.has_distogram_condition.to(device=token_device, dtype=dtype)
        noise_scale = template.distogram_condition_noise_scale.to(device=token_device, dtype=dtype)
        distogram_condition = template.distogram_condition.to(device=token_device, dtype=dtype)
        if int(distogram_condition.shape[-1]) != num_distogram_bins:
            fail(
                "value_invalid",
                RequestRef("template_features.distogram_condition", str(distogram_condition.shape[-1])),
                model=num_distogram_bins,
            )
    else:
        has_condition = pair_mask.to(device=token_device, dtype=dtype) * 0
        noise_scale = token_mask.to(device=token_device, dtype=dtype) * 0
        pair_zero = pair_mask.to(device=token_device, dtype=dtype).unsqueeze(-1) * 0
        distogram_condition = torch.cat([pair_zero] * num_distogram_bins, dim=-1)
    chiral_centers = input.chiral_centers
    chiral_angles = input.chiral_center_dihedral_angles
    if chiral_centers is not None:
        chiral_centers = chiral_centers.to(device=atom_device).long()
    if chiral_angles is not None:
        chiral_angles = chiral_angles.to(device=atom_device, dtype=dtype)
    rep_atoms = input.token_representative_atom_index.to(device=atom_device).long()
    frame_atom_index = input.frame_atom_index
    if frame_atom_index is None:
        frame_atom_index = torch.cat([rep_atoms.unsqueeze(-1)] * 3, dim=-1)
    else:
        frame_atom_index = frame_atom_index.to(device=atom_device).long()
    chain_index = input.chain_index.to(device=token_device).long()
    residue_index = input.residue_index.to(device=token_device).long()
    entity_index = input.entity_index.to(device=token_device).long()
    symmetry_index = input.symmetry_index.to(device=token_device).long()
    token_index = input.token_index.to(device=token_device).long()
    return {
        "atom_mask": atom_mask,
        "token_mask": token_mask,
        "pair_mask": pair_mask,
        "msa_mask": msa_mask,
        "reference_mask": reference_mask,
        "reference_positions": reference_positions,
        "reference_charges": reference_charges,
        "atom_features_1d": atom_features_1d,
        "atom_level_embedding": embedding,
        "atom_level_embedding_mask": has_embedding_mask,
        "has_atom_level_embedding": has_atom_level_embedding,
        "ref_pos": reference_positions,
        "ref_charge": reference_charges,
        "ref_mask": reference_mask.to(dtype=dtype),
        "ref_element": ref_element,
        "ref_atom_name_chars": ref_atom_name_chars,
        "ref_pos_ground_truth": reference_position_ground_truth,
        "reference_space_id": reference_space_id,
        "atom_to_token": atom_to_token,
        "atom_token_index": atom_token_index,
        "chiral_centers": chiral_centers,
        "chiral_center_dihedral_angles": chiral_angles,
        "token_type": token_type,
        "profile": profile,
        "deletion_mean": deletion_mean,
        "token_features": token_features,
        "token_bonds": token_bonds,
        "msa": msa_stack[0],
        "msa_stack": msa_stack,
        "msa_mask_stack": msa_mask_stack,
        "has_distogram_condition": has_condition,
        "distogram_condition_noise_scale": noise_scale,
        "distogram_condition": distogram_condition,
        "seq": seq,
        "token_representative_atom_index": rep_atoms,
        "frame_atom_index": frame_atom_index,
        "chain_index": chain_index,
        "residue_index": residue_index,
        "entity_index": entity_index,
        "symmetry_index": symmetry_index,
        "token_index": token_index,
        "cyclic_period": input.cyclic_period,
    }


def rosettafold3_pae_bin_centers(
    num_pae_bins: int, max_error_bin: float = 31.0, *, device: torch.device | None = None
) -> Tensor:
    r"""
    Return the PAE-bin center distances used to take the expected aligned error.

    The first ``num_pae_bins - 1`` centers evenly tile ``[0, max_error_bin]`` at
    half-step offsets; a final catch-all bin is appended one step beyond.

    Args:
        num_pae_bins: Number of PAE logit bins.
        max_error_bin: Upper edge of the resolved (non-catch-all) bins in angstroms.
        device: Optional device for the returned tensor.

    Returns:
        ``[num_pae_bins]`` bin-center distances in Angstrom.

    Raises:
        InvalidRequestError: If ``num_pae_bins`` is less than three.
    """
    if num_pae_bins < 3:
        fail("value_invalid", RequestRef("num_pae_bins", str(num_pae_bins)))
    breaks = torch.linspace(0.0, max_error_bin, num_pae_bins - 1, device=device)
    step = breaks[1] - breaks[0]
    centers = breaks + step / 2
    return torch.cat([centers, centers[-1:] + step], dim=0)


def rosettafold3_tm_adjusted_pae(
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
    ``1 / (1 + (d / d0)^2)``, and sums over bins. The TM-score length scale ``d0`` uses the global
    present token count, matching upstream RF3; selecting cross-chain scoring targets is a separate
    reduction.

    Args:
        pae_logits: ``[..., N_token, N_token, num_pae_bins]`` predicted-aligned-error logits.
        token_mask: ``[..., N_token]`` boolean mask of present tokens, including frameless points.
        chain_index: ``[..., N_token]`` chain index per token.
        interface: If ``True``, use the interface token count for ``d0``; else the global count.
        max_error_bin: Upper edge of the resolved PAE bins in angstroms.

    Returns:
        ``[..., N_token, N_token]`` TM-adjusted PAE.
    """
    del interface, chain_index
    num_pae_bins = pae_logits.shape[-1]
    centers = rosettafold3_pae_bin_centers(num_pae_bins, max_error_bin, device=pae_logits.device).to(pae_logits.dtype)
    token_mask = token_mask.to(torch.bool)
    num_tokens = token_mask.sum(dim=-1).unsqueeze(-1).unsqueeze(-1).to(pae_logits.dtype)
    return tm_weight_from_pae(pae_logits, num_tokens, bin_centers=centers)


def rosettafold3_predicted_tm_score(
    adjusted_pae: Tensor,
    *,
    pair_mask: Tensor,
    chain_index: Tensor | None = None,
    interface: bool = False,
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
    del backend
    mask = pair_mask.to(adjusted_pae.dtype)
    if interface and chain_index is not None:
        mask = mask * (chain_index.unsqueeze(-1) != chain_index.unsqueeze(-2)).to(adjusted_pae.dtype)
    row_mean = (adjusted_pae * mask).sum(dim=-1) / (mask.sum(dim=-1) + 1e-6)
    score = row_mean.max(dim=-1).values
    empty = mask.sum(dim=(-2, -1)) == 0
    return torch.where(empty, torch.full_like(score, float("nan")), score)


def rosettafold3_confidence_summary(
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
    NaN ipTM on single-chain systems. The final ranking score adds the clash term at the
    [`RosettaFold3Pipeline.postprocess`][ofoldx.models.rosettafold3.RosettaFold3Pipeline.postprocess]
    result boundary.

    Args:
        pae_logits: ``[..., N_token, N_token, num_pae_bins]`` predicted-aligned-error logits.
        frame_mask: ``[..., N_token]`` boolean mask of tokens with a valid frame; accepted for API compatibility.
        token_mask: ``[..., N_token]`` boolean mask of present target points and counted tokens.
        chain_index: ``[..., N_token]`` chain index per token.
        max_error_bin: Upper edge of the resolved PAE bins in angstroms.
        backend: Operator provider.

    Returns:
        Scalar pTM / ipTM / ptm_iptm_average summaries broadcast over the leading batch/sample axes.
    """
    del frame_mask
    token_mask = token_mask.to(torch.bool)
    chain_index = chain_index.to(device=pae_logits.device)
    pair_mask = token_mask.unsqueeze(-1) & token_mask.unsqueeze(-2)
    pae_logits = torch.where(pair_mask.unsqueeze(-1), pae_logits, 0)
    global_adjusted = rosettafold3_tm_adjusted_pae(
        pae_logits,
        token_mask=token_mask,
        chain_index=chain_index,
        interface=False,
        max_error_bin=max_error_bin,
    )
    ptm = rosettafold3_predicted_tm_score(
        global_adjusted, pair_mask=pair_mask, chain_index=chain_index, interface=False, backend=backend
    )
    iptm = rosettafold3_predicted_tm_score(
        global_adjusted, pair_mask=pair_mask, chain_index=chain_index, interface=True, backend=backend
    )
    ptm_iptm_average = torch.where(torch.isnan(iptm), ptm, _IPTM_WEIGHT * iptm + (1.0 - _IPTM_WEIGHT) * ptm)
    return ptm, iptm, ptm_iptm_average


#: Standard polymer chain type names: protein, RNA and DNA chains.
ROSETTAFOLD3_STANDARD_CHAINS = ("polypeptide(L)", "polyribonucleotide", "polydeoxyribonucleotide")
_ENTITY_CHAINS = {
    EntityType.NONPOLYMER: "non-polymer",
    EntityType.BRANCHED: "branched",
    EntityType.MACROLIDE: "macrolide",
    EntityType.WATER: "water",
}


def rosettafold3_chain_types(system: MolecularSystem) -> NDArray[np.str_]:
    r"""
    Per instance, its chain type: the stated polymer type of a polymer entity,
    else the entity type (``non-polymer``, ``branched``, ``macrolide``, ``water``).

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
# (https://doi.org/10.1002/prot.340200303), used by AlphaFold-RSA; classes without a listed area use ALA.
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


def rosettafold3_fraction_disordered(
    structure: Structure, *, rasa_disorder_cutoff: float = _RASA_DISORDER_CUTOFF
) -> float:
    r"""
    AlphaFold-RSA disorder: the fraction of protein residues whose windowed relative accessible surface area
    exceeds ``rasa_disorder_cutoff``.

    Each polypeptide(L) chain is scored in isolation with the DSSP 4.4.7 accessibility calculation over its residues
    with placed N, CA, C and O, each area divided by its canonical class's Sander--Rost maximum (ALA for a class
    without one), clipped to one and averaged over a mirrored window of 25 residues; chains with the same class
    sequence share the first one's values. The 0.581 operating point was fitted to CAID DisProt; it is a
    structural descriptor, not a physical determination of disorder.

    Returns:
        The fraction in ``[0, 1]``; zero without a scored residue.
    """
    system = structure.system
    classes = token_classes(system).token
    pointer = system.instance_component_ptr
    rasa: list[float] = []
    seen: dict[tuple[int, ...], list[float]] = {}
    for instance in np.flatnonzero(rosettafold3_chain_types(system) == "polypeptide(L)").tolist():
        key = tuple(classes[pointer[instance] : pointer[instance + 1]].tolist())
        if key not in seen:
            seen[key] = _windowed_solvent_accessible_area(structure, instance, classes)
        rasa.extend(seen[key])
    return float(np.mean(np.asarray(rasa) > rasa_disorder_cutoff)) if rasa else 0.0


_POLYMER_CHAINS = (
    "polypeptide(L)",
    "polypeptide(D)",
    "cyclic-pseudo-peptide",
    "peptide nucleic acid",
    "polyribonucleotide",
    "polydeoxyribonucleotide",
    "polydeoxyribonucleotide/polyribonucleotide hybrid",
)


def rosettafold3_has_clash(
    structure: Structure,
    cutoff_radius: float = 1.1,
    min_clashes_for_overlap: int = 100,
    min_fraction_for_overlap: float = 0.5,
) -> bool:
    r"""
    Whether the structure has at least one clashing polymer chain.

    Over placed polymer atoms, an atom clashes when it lies within ``cutoff_radius`` angstrom
    of an atom of another polymer chain. A chain overlap requires more than
    ``min_clashes_for_overlap`` clashes or more than ``min_fraction_for_overlap`` of its atoms.
    """
    system = structure.system
    atom_component = pointer_to_index(system.component_atom_ptr)
    pointer = system.instance_component_ptr
    atom_instance = pointer_to_index(pointer)[atom_component]
    chain = rosettafold3_chain_types(system)
    placed = structure.coordinate_mask
    polymer_instances = [
        instance for instance in np.unique(atom_instance[placed]).tolist() if str(chain[instance]) in _POLYMER_CHAINS
    ]
    if len(polymer_instances) < 2:
        return False
    instance_atoms = {
        int(instance): np.flatnonzero(placed & (atom_instance == instance)) for instance in polymer_instances
    }
    for first_index, first in enumerate(polymer_instances):
        atoms_first = instance_atoms[int(first)]
        if not len(atoms_first):
            continue
        points_first = torch.from_numpy(structure.coordinates[atoms_first])
        for second in polymer_instances[first_index + 1 :]:
            atoms_second = instance_atoms[int(second)]
            if not len(atoms_second):
                continue
            points_second = torch.from_numpy(structure.coordinates[atoms_second])
            distances = torch.cdist(points_first, points_second)
            num_clashes = int((distances < cutoff_radius).sum())
            denominator = max(len(atoms_first), len(atoms_second)) + 1e-6
            if num_clashes > min_clashes_for_overlap or num_clashes / denominator > min_fraction_for_overlap:
                return True
    return False


def rosettafold3_ranking_score(ptm: float, iptm: float, fraction_disordered: float, has_clash: bool) -> float:
    r"""
    Return the RoseTTAFold3 ranking score for one sample.

    ``0.8 * ipTM + 0.2 * pTM - 100 * has_clash``, with pTM substituted for the ipTM
    term when ipTM is ``NaN``; ``fraction_disordered`` is accepted for OFoldX API
    compatibility and does not enter the upstream RF3 formula.
    """
    del fraction_disordered
    if np.isnan(iptm):
        iptm = ptm
    return _IPTM_WEIGHT * float(iptm) + (1.0 - _IPTM_WEIGHT) * float(ptm) - 100.0 * float(bool(has_clash))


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
    names = system.reference_atom_names()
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


class RosettaFold3TemplateFeatures(TensorClass):
    r"""
    Ground-truth distogram conditioning features for RoseTTAFold3.

    Attributes:
        distogram_condition: One-hot noised distance bins with shape ``(..., N, N, 64)``.
        has_distogram_condition: Pair conditioning mask with shape ``(..., N, N)``.
        distogram_condition_noise_scale: Per-token noise scale with shape ``(..., N)`` in angstroms.
    """

    distogram_condition: Tensor = field(metadata={"ragged_dims": (0, 1)})
    has_distogram_condition: Tensor = field(metadata={"ragged_dims": (0, 1)})
    distogram_condition_noise_scale: Tensor = field(metadata={"ragged_dims": (0,)})


@tensorclass
class RosettaFold3StructureTarget:
    r"""
    Canonical structure truth for RoseTTAFold3 training.

    Attributes:
        coordinates: Canonical heavy-atom coordinates with shape ``(B, A_system, 3)`` in angstroms.
        coordinate_mask: Resolved-coordinate mask with shape ``(B, A_system)``.
    """

    coordinates: Tensor
    coordinate_mask: Tensor


@tensorclass
class RosettaFold3Input:
    r"""
    Input tensors for RoseTTAFold3.

    Dense tensors carry one leading batch axis. Token-, atom-, MSA-, and
    distogram-conditioning pair-axis fields may instead be
    ``danling.tensors.NestedTensor`` for ragged batches; the conformer count
    ``C`` is fixed by configuration while its atom axis follows the ragged atom
    layout. ``N`` is the token count, ``A`` the atom count, and ``M`` the MSA
    depth.

    Attributes:
        token_mask: Valid-token mask with shape ``(B, N)``.
        frame_mask: Confidence-frame eligibility with shape ``(B, N)``.
        residue_index: Chain-local residue indices with shape ``(B, N)``.
        chain_index: Molecular-instance indices with shape ``(B, N)``.
        entity_index: Molecular-entity indices with shape ``(B, N)``.
        symmetry_index: Copy indices within each entity with shape ``(B, N)``.
        token_index: Token indices in the prepared layout with shape ``(B, N)``.
        atom_features: Concatenated RF3 atom features ``(B, A, C_atom_features)``.
        atom_to_token: Token index for each atom with shape ``(B, A)``.
        atom_mask: Valid-atom mask with shape ``(B, A)``.
        reference_positions: Reference conformer coordinates with shape ``(B, A, 3)``.
        reference_space_id: Reference conformer group IDs with shape ``(B, A)``.
        atom_token_index: RF3 23-slot confidence atom indices within each token with shape ``(B, A)``.
        token_representative_atom_index: Representative atom index per token ``(B, N)``.
        token_features: Token one-hot, MSA profile, and deletion mean ``(B, N, 2 * len(TOKENS) + 1)``.
        reference_mask: Reference-coordinate validity mask with shape ``(B, A)``.
        reference_charges: Reference formal charges with shape ``(B, A, 1)``.
        token_bonds: Token-level bond adjacency with shape ``(B, N, N)``.
        msa_tokens: Canonical MSA tokens with shape ``(B, M, N)``.
        msa_deletion_counts: Raw MSA deletion counts with shape ``(B, M, N)``.
        msa_mask: MSA validity mask with shape ``(B, M, N)``.
        msa_pairing: Optional MSA paired-row indicator with shape ``(B, M, N)``.
        atom_index: Canonical atom index for each model atom with shape ``(B, A)``.
        template_features: Optional noised ground-truth distogram conditioning.
        seq: Optional token classes with shape ``(B, N)``.
        chiral_centers: Optional chiral center atom quartets with shape ``(B, N_chiral, 4)``.
        chiral_center_dihedral_angles: Optional target dihedral angles with shape ``(B, N_chiral)``.
        atom_level_embedding: Optional conformer embeddings with shape
            ``(B, C, A, atom_level_embedding_size)`` where ``C`` is the configured conformer count.
            ``None`` denotes missing embeddings; the matching atom feature
            ``has_atom_level_embedding`` carries the per-atom availability mask.
        frame_atom_index: Optional per-token ``(N, CA, C)`` atom indices with shape ``(B, N, 3)``.
        cyclic_period: Optional per-token cyclic chain length with shape ``(B, N)``; zero leaves
            residue offsets linear.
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
    atom_index: Tensor
    token_bonds: Tensor = field(metadata={"ragged_dims": (0, 1)})
    msa_tokens: Tensor = field(metadata={"ragged_dims": (0, 1)})
    msa_deletion_counts: Tensor = field(metadata={"ragged_dims": (0, 1)})
    msa_mask: Tensor = field(metadata={"ragged_dims": (0, 1)})
    template_features: RosettaFold3TemplateFeatures | None = None
    seq: Tensor | None = None
    chiral_centers: Tensor | None = None
    chiral_center_dihedral_angles: Tensor | None = None
    atom_level_embedding: Tensor | None = field(default=None, metadata={"ragged_dims": (1,)})
    frame_atom_index: Tensor | None = None
    msa_pairing: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    cyclic_period: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})


class RosettaFold3SamplingOutput(TensorCollection):
    r"""
    Predictions from one RoseTTAFold3 denoising or sampling call.

    Fields are dense tensors for dense inputs or ``NestedTensor`` values preserving
    the ragged batch axes for nested inputs.

    Attributes:
        single: Final trunk single representation with shape ``(B, N, single_size)``.
        pair: Final trunk pair representation with shape ``(B, N, N, pair_size)``.
        coordinates: Denoised atom coordinates with shape ``(B, S, A, 3)`` in angstroms.
        distogram_logits: Token-pair distance logits with shape ``(B, N, N, num_distogram_bins)``.
        plddt_logits: Per-atom pLDDT logits with shape ``(B, S, A, num_plddt_bins)``.
        pae_logits: Token-pair aligned-error logits with shape ``(B, S, N, N, num_pae_bins)``.
        pde_logits: Token-pair distance-error logits with shape ``(B, S, N, N, num_pde_bins)``.
        resolved_logits: Per-atom resolved-state logits with shape ``(B, S, A, num_resolved_bins)``.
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
        r"""Return expected per-atom pLDDT on the ``0--100`` scale."""
        if isinstance(self.plddt_logits, NestedTensor):
            logits = self.plddt_logits
            values = plddt_from_logits(logits.values())
            return logits.packed_with_static_tail(values)
        return plddt_from_logits(self.plddt_logits)


class RosettaFold3Output(RosettaFold3SamplingOutput):
    r"""
    Predictions from one RoseTTAFold3 training denoising pass.

    Attributes:
        augmented_target_coordinates: Augmented training targets with shape ``(B, S, A, 3)``.
        noise_level: Training noise standard deviations with shape ``(B, S)`` in angstroms.
    """

    augmented_target_coordinates: Tensor
    noise_level: Tensor
