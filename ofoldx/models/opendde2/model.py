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

r"""PyTorch OpenDDE v2 model."""

from __future__ import annotations

import math
import operator
from dataclasses import field, replace
from enum import IntEnum
from typing import NamedTuple, cast

import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from tensordict import TensorClass, tensorclass
from torch import Tensor, nn

from ...data.tokenization import TOKEN_INDEX, TOKENS
from ...errors import RequestRef, fail
from ...metrics import (
    categorical_expectation,
    categorical_mean,
    categorical_probability_below,
    mean_partner_tm_scores,
    plddt_from_logits,
    predicted_tm_score,
    resolved_probability_from_logits,
    tm_bin_weights,
)
from ...modules.atom import AtomConditioner, AtomPairEncoder, AtomToTokenEncoder, LocalAtomGeometry, LocalAtomWindowing
from ...modules.attention import PairBiasedSelfAttention, PerBlockPairBiasProjection
from ...modules.backend import LayerNorm
from ...modules.backend.normalization import layer_norm_projection
from ...modules.denoiser import CoordinateDenoiser
from ...modules.diffusion import (
    CoordinateDenoiseContext,
    CoordinateDenoisingOutput,
    CoordinateEdmSampler,
    EdmScheduler,
    denoise_coordinates,
)
from ...modules.diffusion.sampling import draw_normal_like
from ...modules.embedding import (
    FactorizedPairLinear,
    RelativePositionBuckets,
    RelativePositionEmbedder,
    generate_relative_position_features,
)
from ...modules.functional import pair_mask_from_token_mask, pairwise_distance, weighted_mean
from ...modules.head import ConfidenceHead, ConfidencePairEmbedder, DistogramHead, PairConfidenceProjector
from ...modules.msa import MsaEncoder
from ...modules.pair import TrianglePairUpdateBlock, TrianglePairUpdateStack
from ...modules.pairformer import PairformerStack
from ...modules.transformer import NormalizedKeyAtomCrossAttentionTransformerEncoderBlock
from ...modules.transition import Transition
from ..base import Model
from ..processing import (
    batch_model_validation,
    gather_model_coordinates,
    project_model_coordinates,
    project_model_features,
    skip_model_validation,
)
from ..tensors import TensorCollection
from .config import OpenDDE2Config, OpenDDE2StructuralTokenConfig, OpenDDE2TemplateConfig


class OpenDDE2Model(Model):
    r"""
    Predict biomolecular complex structures with OpenDDE v2.

    The residue trunk processes the input before the structural-token stack
    refines diffusion conditioning. Distances and confidence use the residue
    axis, while final coordinates use the prepared atom axis.

    Training ``forward`` accepts [`OpenDDE2Input`][] and [`OpenDDE2StructureTarget`][].
    It returns [`OpenDDE2Output`][] by default or [`CoordinateDenoisingOutput`][] for a diffusion-only
    objective.
    Explicit denoising and sampling return [`OpenDDE2SamplingOutput`][].
    [`OpenDDE2Pipeline`][ofoldx.models.opendde2.OpenDDE2Pipeline] prepares inputs and
    decodes sampling tensors into public results.

    Args:
        config: Model architecture and inference configuration. Defaults to a
            new instance of ``config_class``.

    Examples:
        Sample coordinates with a small untrained model and a locally defined molecule.

        >>> import torch
        >>> from ofoldx.chemistry.construction import Molecule, Recipe, build_system
        >>> from ofoldx.chemistry.definitions import ComponentLibrary, artifact_columns
        >>> from ofoldx.chemistry.smiles import read_smiles
        >>> from ofoldx.data.structure import Structure
        >>> from ofoldx.models.opendde2 import OpenDDE2Config, OpenDDE2Model, OpenDDE2Processor
        >>> ligand = read_smiles("CO", component_id="LIG").component
        >>> library = ComponentLibrary(artifact_columns((ligand,)), provenance=None)
        >>> system, _, _ = build_system(Recipe({"ligand": Molecule(("LIG",))}, {"A": "ligand"}), library)
        >>> config = OpenDDE2Config(
        ...     single_size=16, pair_size=8, atom_token_size=16, diffusion_pair_size=8, num_recycles=1,
        ...     trunk={"num_pairformer_blocks": 1, "num_pair_attention_heads": 4,
        ...            "triangle_attention_head_size": 4, "num_msa_stages": 1},
        ...     template={"hidden_size": 8, "num_blocks": 1},
        ...     structural_tokens={"num_refiner_blocks": 1, "num_pair_attention_heads": 4},
        ...     denoiser={"token_hidden_size": 16, "num_token_encoder_blocks": 1,
        ...               "num_atom_encoder_blocks": 1, "num_atom_decoder_blocks": 1},
        ...     confidence={"num_pairformer_blocks": 1, "num_pair_attention_heads": 4},
        ... )
        >>> model = OpenDDE2Model(config).eval().set_backend("eager")
        >>> processor = OpenDDE2Processor.from_model(model)
        >>> prepared = processor.prepare_input(Structure.unobserved(system))
        >>> with torch.inference_mode():
        ...     prediction = model.sample(
        ...         prepared.features,
        ...         num_samples=1,
        ...         num_sampling_steps=1,
        ...         generator=torch.Generator().manual_seed(1016),
        ...     )
        >>> prediction.coordinates.shape
        torch.Size([1, 1, 2, 3])
    """

    config_class = OpenDDE2Config
    config: OpenDDE2Config

    def __init__(self, config: OpenDDE2Config | None = None) -> None:
        config = self.config_class() if config is None else config
        super().__init__(config)
        single_size, pair_size = config.single_size, config.pair_size
        trunk, template, confidence = config.trunk, config.template, config.confidence
        head_size = trunk.triangle_attention_head_size
        input_embeddings = config.input_embeddings
        self.input_embeddings = OpenDDE2InputEmbeddings(
            single_size=config.atom_token_size,
            atom_feature_size=config.atom_feature_size,
            atom_hidden_size=input_embeddings.atom_hidden_size,
            atom_pair_hidden_size=input_embeddings.atom_pair_hidden_size,
            num_atom_encoder_blocks=input_embeddings.num_atom_encoder_blocks,
            num_atom_encoder_attention_heads=input_embeddings.num_atom_encoder_attention_heads,
            num_query_atoms=input_embeddings.num_query_atoms,
            num_key_atoms=input_embeddings.num_key_atoms,
        )
        self.single_init_projection = nn.Linear(config.token_embedding_size, single_size, bias=False)
        self.pair_left_projection = nn.Linear(single_size, pair_size, bias=False)
        self.pair_right_projection = nn.Linear(single_size, pair_size, bias=False)
        self.relative_position_embedder = RelativePositionEmbedder(config.relative_position_size, pair_size)
        self.token_bond_projection = nn.Linear(1, pair_size, bias=False)
        self.constraint_projection = nn.Linear(config.constraint_feature_size, pair_size, bias=False)
        self.pair_recycle_norm = LayerNorm(pair_size)
        self.pair_recycle_projection = nn.Linear(pair_size, pair_size, bias=False)
        self.single_recycle_norm = LayerNorm(single_size)
        self.single_recycle_projection = nn.Linear(single_size, single_size, bias=False)
        self.template_embedder = OpenDDE2TemplateEmbedder(
            pair_size=pair_size,
            hidden_size=template.hidden_size,
            num_blocks=template.num_blocks,
            num_distogram_bins=template.num_distogram_bins,
            triangle_multiplication_hidden_size=template.triangle_multiplication_hidden_size,
            triangle_attention_head_size=template.triangle_attention_head_size,
            num_triangle_attention_heads=template.num_triangle_attention_heads,
            expansion=template.expansion,
            dropout=template.dropout,
        )
        self.msa_trunk = MsaEncoder(
            msa_size=trunk.msa_size,
            pair_size=pair_size,
            msa_vocab_size=len(TOKENS),
            token_feature_size=config.token_embedding_size,
            num_stages=trunk.num_msa_stages,
            outer_product_hidden_size=trunk.msa_outer_product_hidden_size,
            num_msa_attention_heads=trunk.num_msa_attention_heads,
            msa_attention_head_size=trunk.msa_attention_head_size,
            triangle_multiplication_hidden_size=pair_size,
            triangle_attention_head_size=head_size,
            num_triangle_attention_heads=pair_size // head_size,
            expansion=trunk.msa_expansion,
            msa_dropout=trunk.msa_dropout,
            pair_dropout=trunk.msa_pair_dropout,
            msa_update_first=True,
        )
        self.pairformer_stack = PairformerStack(
            num_blocks=trunk.num_pairformer_blocks,
            single_size=single_size,
            pair_size=pair_size,
            triangle_multiplication_hidden_size=pair_size,
            triangle_attention_head_size=head_size,
            num_triangle_attention_heads=pair_size // head_size,
            num_pair_attention_heads=trunk.num_pair_attention_heads,
            expansion=trunk.trunk_expansion,
            dropout=trunk.trunk_pair_dropout,
            checkpoint_group_size=trunk.checkpoint_group_size,
        )
        self.structural_token_expander = OpenDDE2StructuralTokenExpander(
            config.token_embedding_size, single_size, pair_size, config.structural_tokens
        )
        self.structural_token_refiner = OpenDDE2StructuralTokenRefiner(
            single_size, pair_size, head_size, config.structural_tokens
        )
        self.diffusion_pair_norm = LayerNorm(pair_size, bias=False)
        self.diffusion_pair_projection = nn.Linear(pair_size, config.diffusion_pair_size, bias=False)
        denoiser, sampler = config.denoiser, config.sampler
        self.coordinate_denoiser = CoordinateDenoiser(
            num_encoder_blocks=denoiser.num_token_encoder_blocks,
            num_encoder_attention_heads=denoiser.num_token_encoder_attention_heads,
            sigma_data=denoiser.sigma_data,
            atom_hidden_size=denoiser.atom_hidden_size,
            atom_pair_hidden_size=denoiser.atom_pair_hidden_size,
            token_hidden_size=denoiser.token_hidden_size,
            single_size=single_size,
            pair_size=config.diffusion_pair_size,
            token_feature_size=config.token_embedding_size,
            normalized_feature_size=config.token_feature_size,
            relative_position_size=config.relative_position_size,
            atom_feature_size=config.atom_feature_size,
            num_atom_encoder_blocks=denoiser.num_atom_encoder_blocks,
            num_atom_encoder_attention_heads=denoiser.num_atom_encoder_attention_heads,
            num_atom_decoder_blocks=denoiser.num_atom_decoder_blocks,
            num_atom_decoder_attention_heads=denoiser.num_atom_decoder_attention_heads,
            num_query_atoms=denoiser.num_query_atoms,
            num_key_atoms=denoiser.num_key_atoms,
        )
        self.coordinate_sampler = CoordinateEdmSampler(
            scheduler=EdmScheduler(
                max_noise_level=sampler.max_noise_level,
                min_noise_level=sampler.min_noise_level,
                rho=sampler.rho,
                sigma_data=denoiser.sigma_data,
            ),
            churn_rate=sampler.churn_rate,
            min_churn_noise_level=sampler.min_churn_noise_level,
            noise_scale=sampler.noise_scale,
            step_scale=sampler.step_scale,
        )
        self.confidence_head = OpenDDE2ConfidenceHead(
            token_feature_size=config.token_embedding_size,
            single_size=single_size,
            pair_size=pair_size,
            distance_bin_start=confidence.distance_bin_start,
            distance_bin_end=confidence.distance_bin_end,
            distance_bin_step=confidence.distance_bin_step,
            num_plddt_bins=confidence.num_plddt_bins,
            num_resolved_bins=confidence.num_resolved_bins,
            max_atoms_per_token=confidence.max_atoms_per_token,
            num_pae_bins=confidence.num_pae_bins,
            num_pde_bins=confidence.num_pde_bins,
        )
        self.confidence_pairformer_stack = PairformerStack(
            num_blocks=confidence.num_pairformer_blocks,
            single_size=single_size,
            pair_size=pair_size,
            triangle_multiplication_hidden_size=pair_size,
            triangle_attention_head_size=head_size,
            num_triangle_attention_heads=pair_size // head_size,
            num_pair_attention_heads=confidence.num_pair_attention_heads,
            expansion=confidence.expansion,
            dropout=confidence.pair_dropout,
            checkpoint_group_size=confidence.checkpoint_group_size,
        )
        self.distogram_head = DistogramHead(pair_size, config.distogram.num_bins)
        self.post_init()

    def initialize_parameters(self) -> None:
        r"""Zero-initialize the recycling, confidence, and constraint projections."""
        nn.init.zeros_(self.pair_recycle_projection.weight)
        nn.init.zeros_(self.single_recycle_projection.weight)
        nn.init.zeros_(self.confidence_head.pair_projector.pae_projection.weight)
        nn.init.zeros_(self.confidence_head.pair_projector.pde_projection.weight)
        nn.init.zeros_(self.constraint_projection.weight)

    def forward(
        self,
        input: OpenDDE2Input,
        target: OpenDDE2StructureTarget,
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
    ) -> OpenDDE2Output | CoordinateDenoisingOutput:
        r"""
        Denoise randomly corrupted target coordinates for diffusion training.

        Args:
            input: Processed residue and structural-token features with batch, token, and atom axes ``(B, N, A)``.
            target: Canonical structure coordinates and their observed mask.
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
            generator: Optional generator for rigid augmentation, noise levels,
                and Gaussian coordinate noise.

        Returns:
            The complete [`OpenDDE2Output`][] by default. When
                ``compute_auxiliary_heads=False``, only the denoised coordinates,
                augmented targets, and noise levels required by a diffusion objective
                are returned.

        Raises:
            InvalidRequestError: If ``num_samples`` or ``num_recycles`` is not positive.
            ValueError: If ``sample_chunk_size`` is not positive.
        """
        num_samples = operator.index(num_samples)
        if num_samples < 1:
            fail("value_invalid", RequestRef("num_samples", str(num_samples)))
        num_recycles = self.config.num_recycles if num_recycles is None else operator.index(num_recycles)
        if num_recycles < 1:
            fail("value_invalid", RequestRef("num_recycles", str(num_recycles)))

        residue = input.residue
        representations = self._run_trunk(residue, num_recycles=num_recycles, generator=generator)

        denoiser_dtype = self.coordinate_denoiser.atom_encoder.noisy_position_projection.weight.dtype
        target_coordinates, target_mask = _gather_opendde2_structure_target(target, residue)
        target_coordinates = project_model_coordinates(
            target_coordinates, target_mask, dtype=denoiser_dtype, feature="OpenDDE v2 training target"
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

        denoise_context = self._denoise_context(input, representations)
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
        raw_output = self._assemble_output(residue, representations, coordinates)
        return OpenDDE2Output(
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
        input: OpenDDE2Input,
        *,
        noisy_coordinates: Tensor,
        noise_level: Tensor,
        num_recycles: int | None = None,
    ) -> OpenDDE2SamplingOutput:
        r"""
        Denoise atom coordinates at explicitly supplied EDM noise levels.

        Args:
            input: Processed residue and structural-token features with batch, token, and atom axes ``(B, N, A)``.
            noisy_coordinates: Noisy coordinates with shape ``(B, S, A, 3)`` in
                angstroms.
            noise_level: EDM noise standard deviations with shape ``(B, S)`` in
                angstroms.
            num_recycles: Number of trunk passes, including the initial pass. ``None`` uses the configured value.

        Returns:
            [`OpenDDE2SamplingOutput`][] with coordinates denoised at the supplied noise levels,
                final trunk representations, distogram logits, and confidence logits.

        Raises:
            InvalidRequestError: If ``num_recycles`` is not positive.
        """
        num_recycles = self.config.num_recycles if num_recycles is None else operator.index(num_recycles)
        if num_recycles < 1:
            fail("value_invalid", RequestRef("num_recycles", str(num_recycles)))

        representations = self._run_trunk(input.residue, num_recycles=num_recycles)

        denoise_context = self._denoise_context(input, representations)
        coordinates = self.coordinate_denoiser.prepare(denoise_context)(
            denoise_context.to_denoising_input(
                noisy_coordinates=noisy_coordinates,
                noise_level=noise_level,
            )
        )
        return self._assemble_output(input.residue, representations, coordinates)

    @torch.inference_mode()
    def sample(
        self,
        input: OpenDDE2Input,
        *,
        num_samples: int | None = 5,
        num_recycles: int | None = None,
        num_sampling_steps: int | None = None,
        sample_chunk_size: int | None = None,
        churn_rate: float | None = None,
        step_scale: float | None = None,
        generator: torch.Generator | None = None,
    ) -> OpenDDE2SamplingOutput:
        r"""
        Sample atom coordinates and return raw predictions.

        Args:
            input: Processor output for one or more molecular assemblies.
            num_samples: Number of coordinate samples. ``None`` uses the configured value.
            num_recycles: Number of trunk passes, including the initial pass. ``None`` uses the configured value.
            num_sampling_steps: Number of diffusion steps. ``None`` uses the configured value.
            sample_chunk_size: Maximum number of coordinate samples denoised together.
            churn_rate: Per-call extra-noise fraction. ``None`` uses the configured value.
            step_scale: Per-call solver-step multiplier. ``None`` uses the configured value.
            generator: Optional generator for initial coordinates, stochastic churn,
                and per-step rigid augmentations.

        Returns:
            [`OpenDDE2SamplingOutput`][] with sampled coordinates, final trunk representations,
                distogram logits, and confidence logits.

        Raises:
            InvalidRequestError: If ``num_samples``, ``num_recycles``, or ``num_sampling_steps`` is not positive.
        """
        num_samples = self.config.num_samples if num_samples is None else operator.index(num_samples)
        if num_samples < 1:
            fail("value_invalid", RequestRef("num_samples", str(num_samples)))
        if sample_chunk_size is not None:
            sample_chunk_size = operator.index(sample_chunk_size)
            if sample_chunk_size < 1:
                fail("value_invalid", RequestRef("sample_chunk_size", str(sample_chunk_size)))
        num_recycles = self.config.num_recycles if num_recycles is None else operator.index(num_recycles)
        if num_recycles < 1:
            fail("value_invalid", RequestRef("num_recycles", str(num_recycles)))
        num_sampling_steps = (
            self.config.sampler.num_sampling_steps if num_sampling_steps is None else operator.index(num_sampling_steps)
        )
        if num_sampling_steps < 1:
            fail("value_invalid", RequestRef("num_sampling_steps", str(num_sampling_steps)))

        residue = input.residue
        with batch_model_validation():
            representations = self._run_trunk(residue, num_recycles=num_recycles, generator=generator)

        with skip_model_validation():
            coordinates = self._predict_coordinates(
                input,
                representations=representations,
                num_samples=num_samples,
                num_sampling_steps=num_sampling_steps,
                sample_chunk_size=sample_chunk_size,
                churn_rate=churn_rate,
                step_scale=step_scale,
                generator=generator,
            )
            return self._assemble_output(residue, representations, coordinates)

    def _assemble_output(
        self,
        residue: OpenDDE2ResidueInput,
        representations: OpenDDE2TrunkOutput,
        coordinates: Tensor,
    ) -> OpenDDE2SamplingOutput:
        r"""Compute distogram and confidence predictions from trunk representations and coordinates."""
        confidence_dtype = self.confidence_head.single_norm.weight.dtype
        distogram_dtype = self.distogram_head.projection.weight.dtype
        with torch.autocast(device_type=coordinates.device.type, enabled=False):
            plddt_logits, pae_logits, pde_logits, resolved_logits = self.confidence_head(
                representations.single.to(dtype=confidence_dtype),
                pair=representations.pair.to(dtype=confidence_dtype),
                token_embedding=representations.token_embedding.to(dtype=confidence_dtype),
                predicted_coordinates=coordinates.to(dtype=confidence_dtype),
                token_representative_atom_index=residue.token_representative_atom_index,
                atom_to_token=residue.atom_to_token,
                atom_token_index=residue.atom_token_index,
                pairformer_stack=self.confidence_pairformer_stack,
            )
            distogram_logits = self.distogram_head(representations.pair.to(dtype=distogram_dtype))
        return OpenDDE2SamplingOutput(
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

    def _structural_representations(
        self,
        input: OpenDDE2Input,
        representations: OpenDDE2TrunkOutput,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor | None, RelativePositionBuckets]:
        r"""Expand residue trunk representations to structural tokens and compute relative buckets."""
        token_embedding, single, pair = representations
        residue = input.residue
        parent = input.structural.parent_index
        token_embedding, single, pair, bias = self.structural_token_expander(
            input.structural, token_embedding, single, pair
        )
        single, pair = self.structural_token_refiner(single, pair, bias)

        def select(values: Tensor) -> Tensor:
            if isinstance(parent, NestedTensor):
                return NestedTensor(
                    [value.index_select(-1, item) for value, item in zip(values, parent, strict=True)],
                    ragged_dims=(0,),
                    batch_first=parent.batch_first,
                    padding_value=parent.padding_value,
                    mask_value=parent.mask_value,
                )
            return values.index_select(-1, parent)

        relative_features = generate_relative_position_features(
            residue_index=select(residue.residue_index),
            chain_index=select(residue.chain_index),
            entity_index=select(residue.entity_index),
            symmetry_index=select(residue.symmetry_index),
            token_index=input.structural_token_index,
            max_relative_residue=self.config.max_relative_residue,
            max_relative_chain=self.config.max_relative_chain,
            dtype=single.dtype,
        )
        return token_embedding, single, pair, bias, relative_features

    def _build_denoise_context(
        self,
        input: OpenDDE2Input,
        token_embedding: Tensor,
        single: Tensor,
        pair: Tensor,
        bias: Tensor | None,
        relative_features: RelativePositionBuckets,
    ) -> CoordinateDenoiseContext:
        r"""Build coordinate-denoiser conditioning from structural-token representations."""
        residue = input.residue
        return CoordinateDenoiseContext(
            atom_features=residue.atom_features,
            atom_to_token=input.structural_atom_to_token,
            reference_positions=residue.reference_positions,
            reference_charges=residue.reference_charges,
            reference_mask=residue.reference_mask,
            atom_mask=residue.atom_mask,
            token_embedding=token_embedding,
            single=single,
            conditioning_single=single,
            conditioning_pair=self.diffusion_pair_projection(self.diffusion_pair_norm(pair)),
            relative_features=relative_features,
            local_geometry=self.coordinate_denoiser.windowing(
                residue.reference_positions, residue.reference_space_id, residue.atom_mask, residue.reference_mask
            ),
            token_attention_bias=bias,
        )

    def _denoise_context(
        self,
        input: OpenDDE2Input,
        representations: OpenDDE2TrunkOutput,
    ) -> CoordinateDenoiseContext:
        r"""Assemble conditioning shared by ``forward`` and ``denoise``."""
        return self._build_denoise_context(input, *self._structural_representations(input, representations))

    def _run_trunk(
        self,
        input: OpenDDE2ResidueInput,
        *,
        num_recycles: int,
        generator: torch.Generator | None = None,
    ) -> OpenDDE2TrunkOutput:
        r"""Embed the inputs and run the recycling trunk."""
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
        single, pair = self._run_recycling(
            input,
            token_embedding,
            single_init,
            pair_init,
            pair_mask,
            num_recycles,
            generator=generator,
        )
        return OpenDDE2TrunkOutput(token_embedding=token_embedding, single=single, pair=pair)

    def _run_recycling(
        self,
        input: OpenDDE2ResidueInput,
        token_embedding: Tensor,
        single_init: Tensor,
        pair_init: Tensor,
        pair_mask: Tensor,
        num_recycles: int,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        r"""Run recycling with gradients on the final pass."""
        msa_tokens, msa_continuous_features = self._msa_features(input)
        msa_mask = input.token_mask.bool().unsqueeze(-2) & torch.ones_like(msa_tokens, dtype=torch.bool)
        template_features = input.template_features
        if template_features is not None:
            same_chain_mask = input.chain_index[..., :, None] == input.chain_index[..., None, :]
        grad_enabled = torch.is_grad_enabled()
        checkpoint = (
            self.msa_trunk._gradient_checkpointing_func
            if self.msa_trunk.gradient_checkpointing and self.msa_trunk.training and grad_enabled
            else None
        )
        msa_depth = self.config.trunk.msa_depth
        gap_token = TOKEN_INDEX["-"]
        single = torch.zeros_like(single_init)
        pair = torch.zeros_like(pair_init)
        for cycle in range(num_recycles):
            last_recycle = cycle + 1 == num_recycles
            with torch.set_grad_enabled(grad_enabled and last_recycle):
                pair = pair_init + self.pair_recycle_projection(self.pair_recycle_norm(pair))
                if template_features is not None:
                    pair = pair + self.template_embedder(
                        pair, template_features, same_chain_mask=same_chain_mask, pair_mask=pair_mask
                    )
                row_index = self._sample_msa_indices(
                    msa_tokens, msa_depth, gap_token=gap_token, msa_mask=msa_mask, generator=generator
                )
                # tokens/mask: [..., N_msa, N_tok]; continuous: [..., N_msa, N_tok, 2]
                cycle_msa_tokens = msa_tokens.index_select(-2, row_index)
                cycle_msa_continuous = msa_continuous_features.index_select(-3, row_index)
                cycle_msa_mask = msa_mask.index_select(-2, row_index)
                msa_args = (
                    cycle_msa_tokens,
                    cycle_msa_continuous,
                    pair,
                    token_embedding,
                    pair_mask,
                    cycle_msa_mask,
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

    def _msa_features(self, input: OpenDDE2ResidueInput) -> tuple[Tensor, Tensor]:
        r"""Slice MSA rows and construct deletion features."""
        target_dtype = self.msa_trunk.msa_projection.weight.dtype
        work_dtype = torch.promote_types(target_dtype, torch.float32)
        deletion_counts = input.msa_deletion_counts
        if deletion_counts.dtype == torch.float64 and work_dtype != torch.float64:
            counts = deletion_counts.clamp_max(1e7).to(dtype=work_dtype)
        else:
            counts = deletion_counts.to(dtype=work_dtype)
        has_deletion = counts.clamp(0, 1).to(dtype=target_dtype)
        deletion_value = (torch.atan(counts / 3.0) * (2.0 / math.pi)).to(dtype=target_dtype)
        return input.msa_tokens, torch.stack((has_deletion, deletion_value), dim=-1)

    def _initial_pair(
        self,
        single: Tensor,
        input: OpenDDE2ResidueInput,
        relative_features: RelativePositionBuckets,
        pair_mask: Tensor,
    ) -> Tensor:
        r"""Build the initial masked pair representation from single, relative-position, and bond features."""
        left = self.pair_left_projection(single).unsqueeze(-2)
        right = self.pair_right_projection(single).unsqueeze(-3)
        token_bonds = input.token_bonds.to(device=single.device, dtype=single.dtype)
        pair = left + right
        pair = pair + self.relative_position_embedder(relative_features)
        pair = pair + self.token_bond_projection(token_bonds.unsqueeze(-1))
        if input.distance_constraint is not None:
            pair = pair + self.constraint_projection(
                input.distance_constraint.to(device=single.device, dtype=single.dtype)
            )
        return pair * pair_mask.unsqueeze(-1).to(dtype=pair.dtype)

    def _predict_coordinates(
        self,
        input: OpenDDE2Input,
        *,
        representations: OpenDDE2TrunkOutput,
        num_samples: int,
        num_sampling_steps: int,
        sample_chunk_size: int | None,
        churn_rate: float | None,
        step_scale: float | None,
        generator: torch.Generator | None,
    ) -> Tensor:
        r"""Sample coordinates with the EDM sampler."""
        token_embedding, single, pair, bias, relative_features = self._structural_representations(
            input, representations
        )
        denoiser_dtype = self.diffusion_pair_norm.weight.dtype
        with torch.autocast(device_type=input.residue.reference_positions.device.type, enabled=False):
            denoise_context = self._build_denoise_context(
                input,
                token_embedding.to(dtype=denoiser_dtype),
                single.to(dtype=denoiser_dtype),
                pair.to(dtype=denoiser_dtype),
                None if bias is None else bias.to(dtype=denoiser_dtype),
                replace(relative_features, dtype=denoiser_dtype),
            )
            return self.coordinate_sampler(
                self.coordinate_denoiser.prepare(denoise_context),
                context=denoise_context,
                num_samples=num_samples,
                num_sampling_steps=num_sampling_steps,
                sample_chunk_size=sample_chunk_size,
                churn_rate=churn_rate,
                step_scale=step_scale,
                generator=generator,
            )

    def _sample_msa_indices(
        self,
        msa_tokens: Tensor,
        num_msa: int,
        *,
        gap_token: int,
        msa_mask: Tensor,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        r"""Select recycle MSA rows, shuffling non-empty rows ahead of all-gap or masked rows."""
        if isinstance(msa_tokens, NestedTensor):
            return NestedTensor(
                [
                    self._sample_msa_indices(rows, num_msa, gap_token=gap_token, msa_mask=mask, generator=generator)
                    for rows, mask in zip(msa_tokens, msa_mask, strict=True)
                ],
                ragged_dims=(0,),
                batch_first=msa_tokens.batch_first,
                padding_value=msa_tokens.padding_value,
                mask_value=msa_tokens.mask_value,
            )

        msa_len = msa_tokens.shape[-2]
        device = msa_tokens.device
        num_msa = max(0, min(int(num_msa), msa_len))
        if num_msa == 0:
            return torch.empty(0, dtype=torch.long, device=device)

        row_mask = msa_mask.bool()
        row_valid = row_mask.any(dim=-1)
        if row_valid.ndim > 1:
            row_valid = row_valid.reshape(-1, msa_len).any(dim=0)
        if bool(torch.all(row_valid)):
            row_valid = (msa_tokens != gap_token).any(dim=-1)
            if row_valid.ndim > 1:
                row_valid = row_valid.reshape(-1, msa_len).any(dim=0)

        valid_idx = row_valid.nonzero(as_tuple=False).squeeze(-1)
        invalid_idx = (~row_valid).nonzero(as_tuple=False).squeeze(-1)
        random_device = device if generator is None else generator.device
        selected: list[Tensor] = []
        take_valid = min(valid_idx.numel(), num_msa)
        if take_valid > 0:
            perm = torch.randperm(valid_idx.numel(), device=random_device, generator=generator)[:take_valid].to(device)
            selected.append(valid_idx[perm])
        take_invalid = num_msa - take_valid
        if take_invalid > 0 and invalid_idx.numel() > 0:
            perm = torch.randperm(invalid_idx.numel(), device=random_device, generator=generator)[:take_invalid].to(
                device
            )
            selected.append(invalid_idx[perm])
        return torch.cat(selected, dim=0)


class OpenDDE2InputEmbeddings(nn.Module):
    r"""Build token input embeddings for OpenDDE v2."""

    def __init__(
        self,
        single_size: int = 384,
        atom_feature_size: int = OpenDDE2Config.atom_features.size,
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
        atom_dtype = self.atom_conditioner.atom_feature_projection.weight.dtype
        reference_positions = project_model_coordinates(
            reference_positions,
            reference_mask.to(torch.bool) & atom_mask.to(torch.bool),
            dtype=atom_dtype,
            feature="OpenDDE2 embedding references",
        )
        atom_features = project_model_features(
            atom_features,
            atom_mask.to(torch.bool)[..., None],
            dtype=atom_dtype,
            feature="OpenDDE2 embedding atom features",
        )
        reference_charges = project_model_features(
            reference_charges,
            atom_mask.to(torch.bool)[..., None],
            dtype=atom_dtype,
            feature="OpenDDE2 embedding charges",
        )
        token_features = project_model_features(
            token_features,
            (
                torch.ones_like(token_features[..., 0], dtype=torch.bool)
                if token_mask is None
                else token_mask.to(torch.bool)
            )[..., None],
            dtype=atom_dtype,
            feature="OpenDDE2 embedding token features",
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


class OpenDDE2TemplateEmbedder(nn.Module):
    r"""
    Embed the fixed four OpenDDE v2 template slots into a pair update.

    Args:
        pair_size: Width of the trunk pair representation.
        hidden_size: Width of the internal template pair channel.
        num_blocks: Number of pair-only triangle update blocks.
        vocab_size: Number of template residue types.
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
        vocab_size: int = len(TOKENS),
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
        self.vocab_size = vocab_size
        self.pair_norm = LayerNorm(pair_size, backend=backend)
        self.pair_projection = nn.Linear(pair_size, hidden_size, bias=False)
        self.template_projection = FactorizedPairLinear(
            pair_size=num_distogram_bins + 5,
            token_size=vocab_size,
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
        templates: OpenDDE2TemplateFeatures,
        *,
        same_chain_mask: Tensor,
        pair_mask: Tensor,
    ) -> Tensor:
        r"""
        Return the released fixed-four normalized template pair update.

        Args:
            pair: Trunk pair representation with shape ``[..., N, N, C_pair]``.
            templates: Four padded template feature slots.
            same_chain_mask: Same-chain pair mask with shape ``[..., N, N]``.
            pair_mask: Valid-token pair mask with shape ``[..., N, N]``.

        Returns:
            Template update with the same shape as ``pair``.
        """
        templates = _project_opendde2_templates(templates, dtype=pair.dtype, pair_mask=pair_mask)

        projected_pair = self.pair_projection(self.pair_norm(pair))
        update = torch.zeros_like(projected_pair)
        # The released multichain mask applies only to geometry; residue one-hot and pair projections remain intact.
        geometry_mask = (same_chain_mask & pair_mask.bool()).to(dtype=pair.dtype)
        num_template_slots = OpenDDE2TemplateConfig.num_template_slots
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
        templates: OpenDDE2TemplateFeatures,
        *,
        template_index: int,
        geometry_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        residue_type_ids = templates.residue_type_ids[..., template_index, :]
        residue_one_hot = F.one_hot(residue_type_ids, num_classes=self.vocab_size).to(dtype=templates.distogram.dtype)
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


class OpenDDE2StructuralTokenExpander(nn.Module):
    r"""Expand residue activations to their trained structural-token representations."""

    def __init__(
        self, token_feature_size: int, single_size: int, pair_size: int, config: OpenDDE2StructuralTokenConfig
    ) -> None:
        super().__init__()
        self.pair_chunk_size = config.pair_chunk_size
        self.num_roles = len(OpenDDE2StructuralRole)
        self.single_split_mlp = nn.Sequential(
            nn.LayerNorm(single_size),
            nn.Linear(single_size, 2 * single_size, bias=False),
            nn.SiLU(),
            nn.Linear(2 * single_size, single_size, bias=False),
        )
        self.single_input_role_embedding = nn.Embedding(self.num_roles, token_feature_size)
        self.single_role_embedding = nn.Embedding(self.num_roles, single_size)
        self.pair_block_proj = nn.ModuleList(
            nn.Linear(pair_size, pair_size, bias=False) for _ in range(self.num_roles**2)
        )
        self.same_parent_embedding = nn.Embedding(2, pair_size)
        self.same_residue_twin_embedding = nn.Embedding(2, pair_size)
        self.prev_bb_chain_embedding = nn.Embedding(2, pair_size)
        self.next_bb_chain_embedding = nn.Embedding(2, pair_size)
        self.role_pair_type_embedding = nn.Embedding(8, pair_size)
        self.attn_bias_same_parent = nn.Parameter(torch.full((), config.attention_bias_init))
        self.attn_bias_same_residue_twin = nn.Parameter(torch.full((), config.attention_bias_init))
        self.attn_bias_prev_bb_chain = nn.Parameter(torch.full((), config.attention_bias_init))
        self.attn_bias_next_bb_chain = nn.Parameter(torch.full((), config.attention_bias_init))
        self.attn_bias_role_pair_type = nn.Parameter(torch.zeros(8))

        with torch.no_grad():
            nn.init.kaiming_normal_(self.single_split_mlp[1].weight)
            nn.init.zeros_(self.single_split_mlp[3].weight)
            for projection in self.pair_block_proj:
                nn.init.zeros_(projection.weight)
            for embedding in (self.single_input_role_embedding, self.single_role_embedding):
                std = config.role_init_std
                nn.init.trunc_normal_(embedding.weight, std=std, a=-2.0 * std, b=2.0 * std)
            for embedding in (
                self.same_parent_embedding,
                self.same_residue_twin_embedding,
                self.prev_bb_chain_embedding,
                self.next_bb_chain_embedding,
            ):
                std = config.pair_feature_init_std
                embedding.weight[0].zero_()
                nn.init.trunc_normal_(embedding.weight[1], std=std, a=-2.0 * std, b=2.0 * std)
            std = config.pair_feature_init_std
            nn.init.trunc_normal_(self.role_pair_type_embedding.weight, std=std, a=-2.0 * std, b=2.0 * std)

    def forward(
        self, input: OpenDDE2StructuralTokenInput, token_features: Tensor, single: Tensor, pair: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        r"""Return gathered input and trunk activations with the structural attention bias."""
        if isinstance(input.parent_index, NestedTensor):
            outputs = []
            for batch_index in range(len(input.parent_index)):
                structural = OpenDDE2StructuralTokenInput(  # type: ignore[call-arg]
                    parent_index=input.parent_index[batch_index],
                    role_index=input.role_index[batch_index],
                    chain_index=input.chain_index[batch_index],
                    previous_parent_index=input.previous_parent_index[batch_index],
                    next_parent_index=input.next_parent_index[batch_index],
                    batch_size=[],
                )
                outputs.append(
                    self(
                        structural,
                        token_features[batch_index].unsqueeze(0),
                        single[batch_index].unsqueeze(0),
                        pair[batch_index].unsqueeze(0),
                    )
                )
            tokens, singles, pairs, biases = zip(*outputs, strict=True)
            batch_first = input.parent_index.batch_first
            padding_value = input.parent_index.padding_value
            mask_value = input.parent_index.mask_value
            return (
                NestedTensor(
                    [value.squeeze(0) for value in tokens],
                    ragged_dims=(0,),
                    batch_first=batch_first,
                    padding_value=padding_value,
                    mask_value=mask_value,
                ),
                NestedTensor(
                    [value.squeeze(0) for value in singles],
                    ragged_dims=(0,),
                    batch_first=batch_first,
                    padding_value=padding_value,
                    mask_value=mask_value,
                ),
                NestedTensor(
                    [value.squeeze(0) for value in pairs],
                    ragged_dims=(0, 1),
                    batch_first=batch_first,
                    padding_value=padding_value,
                    mask_value=mask_value,
                ),
                NestedTensor(
                    list(biases),
                    ragged_dims=(0, 1),
                    batch_first=batch_first,
                    padding_value=padding_value,
                    mask_value=mask_value,
                ),
            )
        token_features = token_features.index_select(-2, input.parent_index)
        token_features = token_features + self.single_input_role_embedding(input.role_index).to(token_features.dtype)
        single = single.index_select(-2, input.parent_index)
        single = single + self.single_split_mlp(single) + self.single_role_embedding(input.role_index).to(single.dtype)
        parts = [
            self._pair_chunk(pair, input, start, min(start + self.pair_chunk_size, len(input.parent_index)))
            for start in range(0, len(input.parent_index), self.pair_chunk_size)
        ]
        pairs, biases = zip(*parts, strict=True)
        return token_features, single, torch.cat(pairs, dim=-3), torch.cat(biases, dim=-2)

    def _pair_chunk(
        self, pair: Tensor, input: OpenDDE2StructuralTokenInput, start: int, stop: int
    ) -> tuple[Tensor, Tensor]:
        parent = input.parent_index
        role = input.role_index
        query = slice(start, stop)
        kinds = OpenDDE2StructuralRole
        backbone = (role == kinds.PROTEIN_BACKBONE) | (role == kinds.DNA_BACKBONE) | (role == kinds.RNA_BACKBONE)
        sidechain = role == kinds.PROTEIN_SIDECHAIN
        base = (role == kinds.DNA_BASE) | (role == kinds.RNA_BASE)
        same_parent = parent[query, None] == parent[None, :]
        same_chain = input.chain_index[query, None] == input.chain_index[None, :]
        both_backbone = backbone[query, None] & backbone[None, :]
        alternate = sidechain | base
        twins = same_parent & (
            (backbone[query, None] & alternate[None, :]) | (alternate[query, None] & backbone[None, :])
        )
        previous = both_backbone & same_chain & (input.previous_parent_index[query, None] == parent[None, :])
        following = both_backbone & same_chain & (input.next_parent_index[query, None] == parent[None, :])

        pair_type = role.new_full((stop - start, len(role)), 7)
        pair_type[both_backbone] = 0
        pair_type[backbone[query, None] & sidechain[None, :]] = 1
        pair_type[sidechain[query, None] & backbone[None, :]] = 2
        pair_type[sidechain[query, None] & sidechain[None, :]] = 3
        pair_type[backbone[query, None] & base[None, :]] = 4
        pair_type[base[query, None] & backbone[None, :]] = 5
        pair_type[base[query, None] & base[None, :]] = 6

        values = pair.index_select(-3, parent[query]).index_select(-2, parent)
        delta = torch.zeros_like(values)
        role_pairs = role[query, None] * self.num_roles + role[None, :]
        for pair_index, projection in enumerate(self.pair_block_proj):
            selected = role_pairs == pair_index
            delta[..., selected, :] = projection(values[..., selected, :]).to(delta.dtype)
        masks = (same_parent, twins, previous, following)
        embeddings = (
            self.same_parent_embedding,
            self.same_residue_twin_embedding,
            self.prev_bb_chain_embedding,
            self.next_bb_chain_embedding,
        )
        biases = (
            self.attn_bias_same_parent,
            self.attn_bias_same_residue_twin,
            self.attn_bias_prev_bb_chain,
            self.attn_bias_next_bb_chain,
        )
        pair_bias = embeddings[0](masks[0].long()).to(values.dtype)
        attention_bias = biases[0].to(values.dtype) * masks[0].to(values.dtype)
        for embedding, bias, mask in zip(embeddings[1:], biases[1:], masks[1:], strict=True):
            pair_bias = pair_bias + embedding(mask.long()).to(values.dtype)
            attention_bias = attention_bias + bias.to(values.dtype) * mask.to(values.dtype)
        pair_bias = pair_bias + self.role_pair_type_embedding(pair_type).to(values.dtype)
        attention_bias = attention_bias + self.attn_bias_role_pair_type[pair_type].to(values.dtype)
        return (values + delta) + pair_bias, attention_bias


class OpenDDE2StructuralTokenRefiner(nn.Module):
    r"""Run the released structural-token Pairformer stack."""

    def __init__(
        self,
        single_size: int,
        pair_size: int,
        triangle_head_size: int,
        config: OpenDDE2StructuralTokenConfig,
        *,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            OpenDDE2StructuralTokenBlock(single_size, pair_size, triangle_head_size, config, backend=backend)
            for _ in range(config.num_refiner_blocks)
        )

    def forward(self, single: Tensor, pair: Tensor, bias: Tensor) -> tuple[Tensor, Tensor]:
        r"""Return refined structural-token activations."""
        for block in self.blocks:
            single, pair = block(single, pair, bias)
        return single, pair


class OpenDDE2StructuralTokenBlock(nn.Module):
    r"""Refine structural-token activations under their directed attention bias."""

    def __init__(
        self,
        single_size: int,
        pair_size: int,
        triangle_head_size: int,
        config: OpenDDE2StructuralTokenConfig,
        *,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.pair_update = TrianglePairUpdateBlock(
            pair_size=pair_size,
            triangle_multiplication_hidden_size=pair_size,
            triangle_attention_head_size=triangle_head_size,
            num_triangle_attention_heads=pair_size // triangle_head_size,
            expansion=config.pair_expansion,
            dropout=config.pair_dropout,
            backend=backend,
        )
        self.pair_attention = PairBiasedSelfAttention(
            hidden_size=single_size,
            pair_size=pair_size,
            num_attention_heads=config.num_pair_attention_heads,
            backend=backend,
        )
        self.single_transition = Transition(single_size, expansion=config.single_expansion, backend=backend)

    def forward(self, single: Tensor, pair: Tensor, bias: Tensor) -> tuple[Tensor, Tensor]:
        r"""Return one updated single and pair activation."""
        pair = self.pair_update(pair)
        attention = self.pair_attention
        normalized = attention.hidden_norm(single)
        pair_bias = layer_norm_projection(pair, norm=attention.pair_norm, projection=attention.bias_projection)
        single = single + attention.attention(normalized, biases=(pair_bias.movedim(-1, -3), bias.unsqueeze(-3)))
        single = single + self.single_transition(single)
        return single, pair


class OpenDDE2ConfidenceHead(ConfidenceHead):
    r"""
    Confidence head of the released OpenDDE v2 model.

    Layer-normalizes the clamped single representation before the Pairformer stack, which adds a
    learned affine layer the shared head has no equivalent for, and supplies the OpenDDE v2 pair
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
        r"""Build the OpenDDE v2 confidence pair embedder."""
        return OpenDDE2ConfidencePairEmbedder(
            token_feature_size=token_feature_size,
            pair_size=pair_size,
            distance_bin_start=distance_bin_start,
            distance_bin_end=distance_bin_end,
            distance_bin_step=distance_bin_step,
        )

    def build_pair_projector(
        self, *, pair_size: int, num_pae_bins: int, num_pde_bins: int, backend: str = "auto"
    ) -> PairConfidenceProjector:
        r"""Build the OpenDDE v2 pair confidence projector."""
        return OpenDDE2PairConfidenceProjector(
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


class OpenDDE2ConfidencePairEmbedder(ConfidencePairEmbedder):
    r"""
    Confidence pair embedder of the released OpenDDE v2 head.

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
        return pair + self.distance_projection(distance.to(pair.dtype).unsqueeze(-1))


class OpenDDE2PairConfidenceProjector(PairConfidenceProjector):
    r"""
    Pair confidence projector of the released OpenDDE v2 head.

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


def opendde2_contact_probability(distogram_logits: Tensor) -> Tensor:
    r"""Decode the probability of distance below 8 Å."""
    centers = _opendde2_bin_centers(
        distogram_logits,
        2.3125,
        21.6875,
        distogram_logits.shape[-1],
    )
    return categorical_probability_below(distogram_logits, centers, 8.0)


def opendde2_confidence_summary(
    output: OpenDDE2SamplingOutput,
    input: OpenDDE2ResidueInput,
    *,
    contact_probability: Tensor | None = None,
    backend: str = "auto",
) -> dict[str, Tensor]:
    r"""
    Decode OpenDDE v2 confidence predictions for one molecular assembly.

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
            Ranking is ``0.8 * ipTM + 0.2 * pTM - 100 * has_clash``; no
            disorder estimator is provided.

    Raises:
        ValueError: If either dense batch axis is not ``B = 1``, or an explicit
            contact probability has incompatible axes.
    """
    if not isinstance(output, OpenDDE2SamplingOutput):
        output = OpenDDE2SamplingOutput(**output)
    coordinates = project_model_coordinates(
        output.coordinates,
        input.atom_mask.to(torch.bool).unsqueeze(-2) & torch.ones_like(output.coordinates[..., 0], dtype=torch.bool),
        feature="OpenDDE2 confidence coordinates",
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
    pae = categorical_expectation(pae_probability, _opendde2_bin_centers(pae_logits, 0.0, 32.0, pae_logits.shape[-1]))
    pde = categorical_mean(pde_logits, end=32.0)
    resolved_probability = resolved_probability_from_logits(resolved_logits)
    if contact_probability is None:
        contact_probability = opendde2_contact_probability(distogram_logits)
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
        _opendde2_tm_scores(
            pae_probability,
            token_has_frame=token_has_frame,
            token_chain=token_chain,
            atom_to_token=atom_to_token,
            atom_is_polymer=atom_is_polymer,
            backend=backend,
        )
    )
    gpde = weighted_mean(pde.flatten(-2), contact_probability.flatten(-2), backend=backend)
    chain_gpde, chain_pair_gpde = _opendde2_chain_gpde(
        pde, contact_probability=contact_probability, token_chain=token_chain, backend=backend
    )
    chain_plddt, chain_pair_plddt = _opendde2_chain_plddt(
        atom_plddt,
        token_chain=token_chain,
        atom_to_token=atom_to_token,
    )
    has_clash = _opendde2_has_clash(
        coordinates[0][:, atom_selection.to(coordinates.device)],
        atom_to_token=atom_to_token,
        token_chain=token_chain,
        atom_is_polymer=atom_is_polymer,
    )
    ranking_score = 0.8 * iptm + 0.2 * ptm - 100.0 * has_clash.to(ptm.dtype)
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


def _opendde2_bin_centers(
    tensor: Tensor,
    minimum: float,
    maximum: float,
    num_bins: int,
) -> Tensor:
    r"""Return the evenly spaced confidence-bin centers."""
    width = (maximum - minimum) / num_bins
    return (
        torch.linspace(
            minimum,
            maximum - width,
            num_bins,
            device=tensor.device,
            dtype=tensor.dtype,
        )
        + 0.5 * width
    )


def _opendde2_tm_scores(
    pae_probability: Tensor,
    *,
    token_has_frame: Tensor,
    token_chain: Tensor,
    atom_to_token: Tensor,
    atom_is_polymer: Tensor,
    backend: str = "auto",
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    r"""Compute global and chain TM summaries."""
    token_has_frame = token_has_frame.to(device=pae_probability.device, dtype=torch.bool)
    token_chain = token_chain.to(device=pae_probability.device, dtype=torch.long)

    def calculate(probability: Tensor, has_frame: Tensor, chain: Tensor) -> tuple[Tensor, Tensor]:
        num_tokens = has_frame.shape[0]
        centers = _opendde2_bin_centers(probability, 0.0, 32.0, probability.shape[-1])
        token_pair_tm = categorical_expectation(probability, tm_bin_weights(centers, num_tokens))
        ptm_score = predicted_tm_score(token_pair_tm, reference_weights=has_frame, backend=backend)
        different_chain = chain[None, :] != chain[:, None]
        iptm_score = predicted_tm_score(
            token_pair_tm,
            pair_weights=different_chain,
            reference_weights=has_frame & different_chain.any(dim=-1),
            backend=backend,
        )
        return ptm_score, iptm_score

    ptm, iptm = calculate(pae_probability, token_has_frame, token_chain)
    chains, chain_inverse = torch.unique(token_chain, return_inverse=True)
    chain_masks = tuple(token_chain == chain for chain in chains)
    batch_shape = pae_probability.shape[:-3]
    chain_ptm = pae_probability.new_zeros(batch_shape + (len(chains),))
    chain_pair_complex_iptm = pae_probability.new_zeros(batch_shape + (len(chains), len(chains)))
    for first_index, first_mask in enumerate(chain_masks):
        first_probability = pae_probability[..., first_mask, :, :][..., :, first_mask, :]
        chain_ptm[..., first_index] = calculate(
            first_probability,
            token_has_frame[first_mask],
            token_chain[first_mask],
        )[0]
        for second_index in range(first_index + 1, len(chains)):
            pair_mask = first_mask | chain_masks[second_index]
            pair_probability = pae_probability[..., pair_mask, :, :][..., :, pair_mask, :]
            pair_iptm = calculate(
                pair_probability,
                token_has_frame[pair_mask],
                token_chain[pair_mask],
            )[1]
            chain_pair_complex_iptm[..., first_index, second_index] = pair_iptm
            chain_pair_complex_iptm[..., second_index, first_index] = pair_iptm

    atom_to_token = atom_to_token.to(device=pae_probability.device, dtype=torch.long)
    atom_is_polymer = atom_is_polymer.to(device=pae_probability.device, dtype=torch.bool)
    token_is_ligand = (
        torch.zeros_like(token_chain).scatter_add(
            0,
            atom_to_token,
            (~atom_is_polymer).long(),
        )
        > 0
    )
    chain_has_frame = torch.zeros_like(chains).scatter_add(0, chain_inverse, token_has_frame.long()) > 0
    chain_mean_partner_iptm = mean_partner_tm_scores(
        chain_pair_complex_iptm,
        pair_mask=chain_has_frame[:, None] | chain_has_frame[None, :],
        backend=backend,
    )

    # Retain the at-least-half criterion without rounding odd chain sizes down.
    chain_is_ligand = tuple(2 * token_is_ligand[mask].sum() >= mask.sum() for mask in chain_masks)
    chain_pair_mean_partner_iptm = torch.zeros_like(chain_pair_complex_iptm)
    for first_index in range(len(chains)):
        for second_index in range(len(chains)):
            if first_index == second_index:
                continue
            if chain_is_ligand[first_index]:
                value = chain_mean_partner_iptm[..., first_index]
            elif chain_is_ligand[second_index]:
                value = chain_mean_partner_iptm[..., second_index]
            else:
                value = 0.5 * (chain_mean_partner_iptm[..., first_index] + chain_mean_partner_iptm[..., second_index])
            chain_pair_mean_partner_iptm[..., first_index, second_index] = value
    return (
        ptm,
        iptm,
        chain_ptm,
        chain_mean_partner_iptm,
        chain_pair_complex_iptm,
        chain_pair_mean_partner_iptm,
    )


def _opendde2_chain_gpde(
    token_pair_pde: Tensor,
    *,
    contact_probability: Tensor,
    token_chain: Tensor,
    backend: str = "auto",
) -> tuple[Tensor, Tensor]:
    r"""Compute chain and chain-pair gPDE summaries."""
    token_chain = token_chain.to(device=token_pair_pde.device, dtype=torch.long)
    contact_probability = contact_probability.to(device=token_pair_pde.device)
    chains = torch.unique(token_chain)
    mean_dtype = torch.promote_types(token_pair_pde.dtype, contact_probability.dtype)
    chain_gpde = torch.zeros(token_pair_pde.shape[:-2] + (len(chains),), device=token_pair_pde.device, dtype=mean_dtype)
    chain_pair_gpde = torch.zeros(
        token_pair_pde.shape[:-2] + (len(chains), len(chains)), device=token_pair_pde.device, dtype=mean_dtype
    )

    def calculate(row_mask: Tensor, column_mask: Tensor) -> Tensor:
        contact = contact_probability[..., row_mask, :][..., column_mask]
        pde = token_pair_pde[..., row_mask, :][..., column_mask]
        return weighted_mean(pde.flatten(-2), contact.flatten(-2), backend=backend)

    chain_masks = tuple(token_chain == chain for chain in chains)
    for first_index, first_mask in enumerate(chain_masks):
        chain_gpde[..., first_index] = calculate(first_mask, first_mask)
        for second_index in range(first_index + 1, len(chains)):
            value = calculate(first_mask, chain_masks[second_index])
            chain_pair_gpde[..., first_index, second_index] = value
            chain_pair_gpde[..., second_index, first_index] = value
    return chain_gpde, chain_pair_gpde


def _opendde2_chain_plddt(
    atom_plddt: Tensor,
    *,
    token_chain: Tensor,
    atom_to_token: Tensor,
) -> tuple[Tensor, Tensor]:
    r"""Compute chain and chain-pair pLDDT summaries on the 0–100 scale."""
    token_chain = token_chain.to(device=atom_plddt.device, dtype=torch.long)
    atom_to_token = atom_to_token.to(device=atom_plddt.device, dtype=torch.long)
    chains = torch.unique(token_chain)
    atom_chain = token_chain[atom_to_token]
    chain_plddt = atom_plddt.new_zeros(atom_plddt.shape[:-1] + (len(chains),))
    chain_pair_plddt = atom_plddt.new_zeros(atom_plddt.shape[:-1] + (len(chains), len(chains)))
    for first_index, first_chain in enumerate(chains):
        first_mask = atom_chain == first_chain
        chain_plddt[..., first_index] = atom_plddt[..., first_mask].mean(dim=-1)
        for second_index, second_chain in enumerate(chains):
            if first_index == second_index:
                continue
            pair_mask = first_mask | (atom_chain == second_chain)
            chain_pair_plddt[..., first_index, second_index] = atom_plddt[..., pair_mask].mean(dim=-1)
    return chain_plddt, chain_pair_plddt


def _opendde2_has_clash(
    coordinates: Tensor,
    *,
    atom_to_token: Tensor,
    token_chain: Tensor,
    atom_is_polymer: Tensor,
) -> Tensor:
    r"""Apply the AF3-style inter-polymer-chain clash rule."""
    atom_to_token = atom_to_token.to(device=coordinates.device, dtype=torch.long)
    token_chain = token_chain.to(device=coordinates.device, dtype=torch.long)
    atom_chain = token_chain[atom_to_token]
    atom_is_polymer = atom_is_polymer.to(device=coordinates.device, dtype=torch.bool)
    polymer_chains = torch.unique(atom_chain[atom_is_polymer])
    has_clash = torch.zeros(coordinates.shape[0], dtype=torch.bool, device=coordinates.device)
    for first_index, first_chain in enumerate(polymer_chains):
        first_mask = atom_is_polymer & (atom_chain == first_chain)
        for second_chain in polymer_chains[first_index + 1 :]:
            second_mask = atom_is_polymer & (atom_chain == second_chain)
            distances = pairwise_distance(coordinates[:, first_mask], coordinates[:, second_mask])
            clashes = (distances < 1.1).sum(dim=(-1, -2))
            shorter_chain = min(int(first_mask.sum()), int(second_mask.sum()))
            has_clash |= (clashes > 100) | (clashes / shorter_chain > 0.5)
    return has_clash


def _gather_opendde2_structure_target(
    target: OpenDDE2StructureTarget,
    input: OpenDDE2ResidueInput,
) -> tuple[Tensor, Tensor]:
    r"""Gather canonical structure truth onto the current model atom axis."""
    return gather_model_coordinates(
        target.coordinates,
        target.coordinate_mask,
        input.atom_index,
        input.atom_mask,
    )


def _project_opendde2_templates(
    templates: OpenDDE2TemplateFeatures, *, dtype: torch.dtype | None = None, pair_mask: Tensor | None = None
) -> OpenDDE2TemplateFeatures:
    r"""Exclude unavailable derived template payload before numerical lowering."""
    template = cast(OpenDDE2TemplateFeatures, cast(TensorClass, templates).clone(recurse=False))
    pseudo_mask = template.pseudo_beta_mask.to(torch.bool)
    frame_mask = template.backbone_frame_mask.to(torch.bool)
    if pair_mask is not None:
        pseudo_mask = pseudo_mask & pair_mask.to(torch.bool).unsqueeze(-3)
        frame_mask = frame_mask & pair_mask.to(torch.bool).unsqueeze(-3)
    template.distogram = project_model_features(
        template.distogram,
        pseudo_mask[..., None],
        dtype=dtype,
        feature="OpenDDE2 template distogram",
    )
    template.unit_vector = project_model_features(
        template.unit_vector,
        frame_mask[..., None],
        dtype=dtype,
        feature="OpenDDE2 template vectors",
    )
    if dtype is not None:
        template.pseudo_beta_mask = template.pseudo_beta_mask.to(dtype=dtype)
        template.backbone_frame_mask = template.backbone_frame_mask.to(dtype=dtype)
    return template


@tensorclass
class OpenDDE2TemplateFeatures:
    r"""
    Template features for OpenDDE v2.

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


class OpenDDE2StructuralRole(IntEnum):
    r"""Identify a structural token within its parent residue."""

    ATOM = 0
    PROTEIN_BACKBONE = 1
    PROTEIN_SIDECHAIN = 2
    DNA_BACKBONE = 3
    DNA_BASE = 4
    RNA_BACKBONE = 5
    RNA_BASE = 6


@tensorclass
class OpenDDE2StructuralTokenInput:
    r"""
    Map fixed-input structural tokens to residues and their sequence neighbours.

    Attributes:
        parent_index: Residue index of each structural token.
        role_index: Structural role index of each structural token.
        chain_index: Chain index of each structural token.
        previous_parent_index: Previous residue index within the same chain, or ``-1``.
        next_parent_index: Next residue index within the same chain, or ``-1``.
    """

    parent_index: Tensor = field(metadata={"batched": False})
    role_index: Tensor = field(metadata={"batched": False})
    chain_index: Tensor = field(metadata={"batched": False})
    previous_parent_index: Tensor = field(metadata={"batched": False})
    next_parent_index: Tensor = field(metadata={"batched": False})


@tensorclass
class OpenDDE2ResidueInput:
    r"""Store residue-level and atom-level features for fixed-input prediction."""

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
    template_features: OpenDDE2TemplateFeatures | None
    atom_is_polymer: Tensor
    atom_index: Tensor
    distance_constraint: Tensor | None = None


class OpenDDE2TrunkOutput(NamedTuple):
    r"""Named representations returned by the OpenDDE v2 recycling trunk."""

    token_embedding: Tensor
    single: Tensor
    pair: Tensor


@tensorclass
class OpenDDE2StructureTarget:
    r"""
    Canonical structure truth for OpenDDE v2 training.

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
class OpenDDE2Input:
    r"""
    Provide the residue features and structural-token correspondence for a fixed input.

    Attributes:
        residue: Residue-token and atom features for the trunk.
        structural: Mapping from structural tokens to their residues.
        structural_atom_to_token: Structural-token index of each prepared atom.
        structural_token_index: Index of each structural token.
    """

    residue: OpenDDE2ResidueInput
    structural: OpenDDE2StructuralTokenInput
    structural_atom_to_token: Tensor
    structural_token_index: Tensor


class OpenDDE2SamplingOutput(TensorCollection):
    r"""
    Predictions from one OpenDDE v2 denoising or sampling call.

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


class OpenDDE2Output(OpenDDE2SamplingOutput):
    r"""
    Predictions from one OpenDDE v2 training denoising pass.

    Attributes:
        augmented_target_coordinates: Training targets after rigid augmentation,
            with shape ``(B, S, A, 3)`` in angstroms.
        noise_level: Training noise standard deviations with shape ``(B, S)`` in
            angstroms.
    """

    augmented_target_coordinates: Tensor
    noise_level: Tensor
