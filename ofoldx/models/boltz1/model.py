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

r"""PyTorch Boltz-1 model."""

from __future__ import annotations

import math
import operator
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import IntEnum
from functools import partial
from typing import NamedTuple, TypeAlias, cast

import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from tensordict import TensorClass, tensorclass
from torch import Tensor, nn

from ...data.molecular import ComponentRef
from ...data.tokenization import TOKENS
from ...errors import RequestRef, fail
from ...metrics import (
    categorical_mean,
    chain_pair_tm_scores,
    interface_confidence_weights,
    plddt_from_logits,
    predicted_tm_score,
    tm_weight_from_pae,
)
from ...modules.atom.coordinates import gather_atoms_by_index
from ...modules.atom.encoders import (
    AtomPairEncoder,
    AtomToTokenEncoder,
    CoordinateAtomToTokenEncoder,
    TokenToAtomDecoder,
)
from ...modules.atom.window import LocalAtomWindowing
from ...modules.attention import PerBlockPairBiasProjection
from ...modules.backend import LayerNorm, categorical_msa_projection
from ...modules.batch import insert_sample_axis
from ...modules.denoiser import AtomDenoiserConditioning, AtomDenoiserContext
from ...modules.diffusion.conditioning import SingleConditioning
from ...modules.diffusion.edm import EdmPreconditioner, edm_loss_weight, lognormal_training_noise
from ...modules.diffusion.sampling import draw_normal, draw_normal_like
from ...modules.diffusion.schedule import karras_noise_schedule
from ...modules.embedding.fourier import FrozenFourierEmbedding
from ...modules.embedding.normalized import NormalizedFeatureProjection
from ...modules.embedding.position import RelativePositionEmbedder, generate_relative_position_features
from ...modules.functional import pair_mask_from_token_mask, pairwise_distance, weighted_mean
from ...modules.geometry import rotate_vectors, uniform_random_rotation, weighted_rigid_align
from ...modules.head.confidence import TokenConfidenceOutputHead
from ...modules.head.distogram import DistogramHead
from ...modules.msa import MsaPairBlock
from ...modules.pair import LineDropoutTrianglePairUpdateBlock, TrianglePairUpdateStack
from ...modules.pairformer import LineDropoutPairformerBlock, PairformerStack
from ...modules.potential import (
    chain_center_separation,
    indexed_distance,
    indexed_distance_with_gradient,
    indexed_signed_dihedral,
    indexed_signed_dihedral_with_gradient,
    linear_flat_bottom_derivative,
    linear_flat_bottom_energy,
)
from ...modules.transformer import (
    ConditionedTransformerEncoder,
    ConditionedTransformerEncoderBlock,
)
from ...modules.transition import TripleProductConditionedTransition
from ..base import Model
from ..processing import (
    batch_model_validation,
    gather_model_coordinates,
    project_model_categories,
    project_model_coordinates,
    project_model_features,
    skip_model_validation,
)
from ..tensors import OptionalTensor, TensorCollection
from .config import Boltz1Config, Boltz1DenoiserConfig

_Boltz1PotentialArguments: TypeAlias = tuple[Tensor, Tensor | None, Tensor | None]


_Boltz1PotentialLowering: TypeAlias = tuple[
    Tensor,
    tuple[Tensor, ...],
    tuple[Tensor, Tensor, int] | None,
]


_Boltz1ResolvedPotential: TypeAlias = tuple[
    Tensor,
    _Boltz1PotentialArguments,
    tuple[Tensor, Tensor, int] | None,
]


_VDW_RADII = (
    1.2,
    1.4,
    2.2,
    1.9,
    1.8,
    1.7,
    1.6,
    1.55,
    1.5,
    1.54,
    2.4,
    2.2,
    2.1,
    2.1,
    1.95,
    1.8,
    1.8,
    1.88,
    2.8,
    2.4,
    2.3,
    2.15,
    2.05,
    2.05,
    2.05,
    2.05,
    2.0,
    2.0,
    2.0,
    2.1,
    2.1,
    2.1,
    2.05,
    1.9,
    1.9,
    2.02,
    2.9,
    2.55,
    2.4,
    2.3,
    2.15,
    2.1,
    2.05,
    2.05,
    2.0,
    2.05,
    2.1,
    2.2,
    2.2,
    2.25,
    2.2,
    2.1,
    2.1,
    2.16,
    3.0,
    2.7,
    2.5,
    2.48,
    2.47,
    2.45,
    2.43,
    2.42,
    2.4,
    2.38,
    2.37,
    2.35,
    2.33,
    2.32,
    2.3,
    2.28,
    2.27,
    2.25,
    2.2,
    2.1,
    2.05,
    2.0,
    2.0,
    2.05,
    2.1,
    2.05,
    2.2,
    2.3,
    2.3,
    2.0,
    2.0,
    2.0,
    2.0,
    2.0,
    2.0,
    2.4,
    2.0,
    2.3,
    2.0,
    2.0,
    2.0,
    2.0,
    2.0,
    2.0,
    2.0,
    2.0,
    2.0,
    2.0,
    2.0,
    2.0,
    2.0,
    2.0,
    2.0,
    2.0,
    2.0,
    2.0,
    2.0,
    2.0,
    2.0,
    2.0,
    2.0,
    2.0,
    2.0,
    2.0,
)


class Boltz1Model(Model):
    r"""
    Predict biomolecular complex structures with Boltz-1.

    Training ``forward`` accepts [`Boltz1Input`][] and [`Boltz1StructureTarget`][].
    It returns [`Boltz1Output`][].
    Sampling returns [`Boltz1SamplingOutput`][].
    [`Boltz1Pipeline`][ofoldx.models.boltz1.Boltz1Pipeline] prepares inputs and
    decodes sampling tensors into public results.

    Args:
        config: Model architecture and inference configuration.

    Examples:
        Sample coordinates with a small untrained model and a locally defined molecule.

        >>> import torch
        >>> from ofoldx.chemistry.construction import Molecule, Recipe, build_system
        >>> from ofoldx.chemistry.definitions import ComponentLibrary, artifact_columns
        >>> from ofoldx.chemistry.smiles import read_smiles
        >>> from ofoldx.data.structure import Structure
        >>> from ofoldx.models.boltz1 import Boltz1Config, Boltz1Model, Boltz1Processor
        >>> library = ComponentLibrary(artifact_columns(()), provenance=None)
        >>> component = read_smiles("CCO", component_id="LIG").component
        >>> recipe = Recipe({"A": Molecule(("LIG",))}, {"A": "A"})
        >>> system, _, _ = build_system(recipe, library, {"LIG": component})
        >>> config = Boltz1Config({
        ...     "num_recycles": 1, "use_msa": False, "confidence": {"enabled": False},
        ...     "input_embeddings": {"num_atom_encoder_blocks": 1},
        ...     "trunk": {"num_pairformer_blocks": 1},
        ...     "denoiser": {"num_atom_encoder_blocks": 1, "num_atom_decoder_blocks": 1, "num_token_encoder_blocks": 1},
        ... })
        >>> model = Boltz1Model(config).eval().set_backend("eager")
        >>> inputs = Boltz1Processor.from_model(model).prepare_input(Structure.unobserved(system)).features
        >>> with torch.inference_mode():
        ...     output = model.sample(inputs, num_sampling_steps=1, generator=torch.Generator().manual_seed(1016))
        >>> output.coordinates.shape
        torch.Size([1, 1, 3, 3])
    """

    config_class = Boltz1Config
    config: Boltz1Config

    def __init__(self, config: Boltz1Config | None = None) -> None:
        config = self.config_class() if config is None else config
        super().__init__(config)
        single_size, pair_size = config.single_size, config.pair_size
        input_embeddings_config = config.input_embeddings
        input_size = single_size + 2 * len(TOKENS) + 1 + len(Boltz1PocketClass)
        trunk = config.trunk
        denoiser_config = config.denoiser

        self.input_embeddings = Boltz1InputEmbeddings(
            single_size=single_size,
            atom_hidden_size=config.atom_hidden_size,
            atom_pair_hidden_size=config.atom_pair_hidden_size,
            atom_feature_size=config.atom_feature_size,
            num_query_atoms=denoiser_config.num_query_atoms,
            num_key_atoms=denoiser_config.num_key_atoms,
            num_atom_encoder_blocks=input_embeddings_config.num_atom_encoder_blocks,
            num_atom_encoder_attention_heads=input_embeddings_config.num_atom_encoder_attention_heads,
            use_atom_encoder=input_embeddings_config.use_atom_encoder,
            backend="auto",
        )

        self.single_init_projection = nn.Linear(input_size, single_size, bias=False)
        self.pair_left_projection = nn.Linear(input_size, pair_size, bias=False)
        self.pair_right_projection = nn.Linear(input_size, pair_size, bias=False)
        self.relative_position_embedder = RelativePositionEmbedder(config.relative_position_size, pair_size)
        self.token_bond_projection = nn.Linear(1, pair_size, bias=False)

        self.single_recycle_norm = LayerNorm(single_size)
        self.single_recycle_projection = nn.Linear(single_size, single_size, bias=False)
        self.pair_recycle_norm = LayerNorm(pair_size)
        self.pair_recycle_projection = nn.Linear(pair_size, pair_size, bias=False)

        self.msa_trunk: Boltz1MsaTrunk | None = None
        if config.use_msa:
            self.msa_trunk = Boltz1MsaTrunk(
                single_size=input_size,
                pair_size=pair_size,
                msa_size=trunk.msa_size,
                num_blocks=trunk.num_msa_blocks,
                use_paired_feature=trunk.use_paired_feature,
                outer_product_hidden_size=trunk.msa_outer_product_hidden_size,
                msa_dropout=trunk.msa_dropout,
                pair_dropout=trunk.msa_pair_dropout,
                num_msa_attention_heads=trunk.num_msa_attention_heads,
                msa_attention_head_size=trunk.msa_attention_head_size,
                triangle_attention_head_size=trunk.msa_triangle_attention_head_size,
                num_triangle_attention_heads=trunk.num_msa_triangle_attention_heads,
                backend="auto",
            )
        self.pairformer_stack: PairformerStack | None = None
        self.pair_update_stack: TrianglePairUpdateStack | None = None
        if trunk.update_single:
            self.pairformer_stack = PairformerStack(
                num_blocks=trunk.num_pairformer_blocks,
                single_size=single_size,
                pair_size=pair_size,
                triangle_attention_head_size=trunk.trunk_triangle_attention_head_size,
                num_triangle_attention_heads=trunk.num_trunk_triangle_attention_heads,
                num_pair_attention_heads=trunk.num_pair_attention_heads,
                dropout=trunk.trunk_pair_dropout,
                checkpoint_group_size=trunk.checkpoint_group_size,
                block=LineDropoutPairformerBlock,
                backend="auto",
            )
        else:
            self.pair_update_stack = TrianglePairUpdateStack(
                num_blocks=trunk.num_pairformer_blocks,
                pair_size=pair_size,
                triangle_attention_head_size=trunk.trunk_triangle_attention_head_size,
                num_triangle_attention_heads=trunk.num_trunk_triangle_attention_heads,
                dropout=trunk.trunk_pair_dropout,
                block=LineDropoutTrianglePairUpdateBlock,
                backend="auto",
            )
        self.distogram_head = DistogramHead(
            pair_size=pair_size,
            num_bins=config.num_distogram_bins,
        )

        self.denoiser_conditioning = AtomDenoiserConditioning(
            single_size=single_size,
            pair_size=pair_size,
            atom_hidden_size=denoiser_config.atom_hidden_size,
            atom_pair_hidden_size=denoiser_config.atom_pair_hidden_size,
            atom_feature_size=config.atom_feature_size,
            num_query_atoms=denoiser_config.num_query_atoms,
            num_key_atoms=denoiser_config.num_key_atoms,
            num_atom_encoder_blocks=denoiser_config.num_atom_encoder_blocks,
            num_atom_encoder_attention_heads=denoiser_config.num_atom_attention_heads,
            num_atom_decoder_blocks=denoiser_config.num_atom_decoder_blocks,
            num_atom_decoder_attention_heads=denoiser_config.num_atom_attention_heads,
            num_token_encoder_blocks=denoiser_config.num_token_encoder_blocks,
            num_token_encoder_attention_heads=denoiser_config.num_token_encoder_attention_heads,
            num_conditioning_transitions=denoiser_config.num_conditioning_transitions,
            atom_feature_bias=False,
            backend="auto",
        )
        denoiser = Boltz1Denoiser(
            input_size=input_size,
            single_size=single_size,
            atom_hidden_size=denoiser_config.atom_hidden_size,
            fourier_embedding_size=config.fourier_embedding_size,
            num_atom_encoder_blocks=denoiser_config.num_atom_encoder_blocks,
            num_atom_encoder_attention_heads=denoiser_config.num_atom_attention_heads,
            num_token_encoder_blocks=denoiser_config.num_token_encoder_blocks,
            num_token_encoder_attention_heads=denoiser_config.num_token_encoder_attention_heads,
            num_atom_decoder_blocks=denoiser_config.num_atom_decoder_blocks,
            num_atom_decoder_attention_heads=denoiser_config.num_atom_attention_heads,
            num_conditioning_transitions=denoiser_config.num_conditioning_transitions,
            backend="auto",
        )
        self.coordinate_diffusion = Boltz1CoordinateDiffusion(
            denoiser,
            config,
            sigma_data=denoiser_config.sigma_data,
            align_reverse_diffusion=denoiser_config.align_reverse_diffusion,
            accumulate_token_representations=config.confidence.enabled and config.confidence.use_single_diffusion,
            token_size=single_size,
            fourier_embedding_size=config.fourier_embedding_size,
        )

        confidence = config.confidence
        self.confidence_head: Boltz1TrunkImitationConfidenceHead | Boltz1TrunkReuseConfidenceHead | None = None
        if confidence.enabled:
            if confidence.imitate_trunk:
                self.confidence_head = Boltz1TrunkImitationConfidenceHead(
                    input_size=input_size,
                    single_size=single_size,
                    pair_size=pair_size,
                    atom_hidden_size=config.atom_hidden_size,
                    atom_pair_hidden_size=config.atom_pair_hidden_size,
                    atom_feature_size=config.atom_feature_size,
                    num_query_atoms=denoiser_config.num_query_atoms,
                    num_key_atoms=denoiser_config.num_key_atoms,
                    num_atom_encoder_blocks=input_embeddings_config.num_atom_encoder_blocks,
                    num_atom_encoder_attention_heads=input_embeddings_config.num_atom_encoder_attention_heads,
                    num_blocks=trunk.num_pairformer_blocks,
                    num_pair_attention_heads=trunk.num_pair_attention_heads,
                    num_distogram_bins=confidence.num_distogram_bins,
                    max_distance=confidence.max_distance,
                    num_plddt_bins=confidence.num_plddt_bins,
                    num_pae_bins=confidence.num_pae_bins,
                    num_pde_bins=confidence.num_pde_bins,
                    compute_pae=confidence.compute_pae,
                    add_single_to_pair_product=confidence.add_single_to_pair_product,
                    use_single_diffusion=confidence.use_single_diffusion,
                    ranking_plddt_weight=confidence.ranking_plddt_weight,
                    ranking_ptm_weight=confidence.ranking_ptm_weight,
                    use_atom_encoder=input_embeddings_config.use_atom_encoder,
                    use_msa=config.use_msa,
                    msa_size=trunk.msa_size,
                    use_paired_feature=trunk.use_paired_feature,
                    num_msa_blocks=trunk.num_msa_blocks,
                    outer_product_hidden_size=trunk.msa_outer_product_hidden_size,
                    msa_dropout=trunk.msa_dropout,
                    msa_pair_dropout=trunk.msa_pair_dropout,
                    pair_dropout=trunk.trunk_pair_dropout,
                    update_single=trunk.update_single,
                    num_msa_attention_heads=trunk.num_msa_attention_heads,
                    msa_attention_head_size=trunk.msa_attention_head_size,
                    msa_triangle_attention_head_size=trunk.msa_triangle_attention_head_size,
                    num_msa_triangle_attention_heads=trunk.num_msa_triangle_attention_heads,
                    triangle_attention_head_size=trunk.trunk_triangle_attention_head_size,
                    num_triangle_attention_heads=trunk.num_trunk_triangle_attention_heads,
                    max_relative_residue=config.max_relative_residue,
                    max_relative_chain=config.max_relative_chain,
                    checkpoint_group_size=trunk.checkpoint_group_size,
                    backend="auto",
                )
            else:
                self.confidence_head = Boltz1TrunkReuseConfidenceHead(
                    input_size=input_size,
                    single_size=single_size,
                    pair_size=pair_size,
                    num_blocks=confidence.num_pairformer_blocks,
                    num_pair_attention_heads=confidence.num_pair_attention_heads,
                    triangle_attention_head_size=confidence.triangle_attention_head_size,
                    num_triangle_attention_heads=confidence.num_triangle_attention_heads,
                    num_distogram_bins=confidence.num_distogram_bins,
                    max_distance=confidence.max_distance,
                    num_plddt_bins=confidence.num_plddt_bins,
                    num_pae_bins=confidence.num_pae_bins,
                    num_pde_bins=confidence.num_pde_bins,
                    compute_pae=confidence.compute_pae,
                    add_single_to_pair_product=confidence.add_single_to_pair_product,
                    add_single_input_to_single=confidence.add_single_input_to_single,
                    add_pair_input_to_pair=confidence.add_pair_input_to_pair,
                    use_single_diffusion=confidence.use_single_diffusion,
                    ranking_plddt_weight=confidence.ranking_plddt_weight,
                    ranking_ptm_weight=confidence.ranking_ptm_weight,
                    pair_dropout=confidence.pair_dropout,
                    update_single=confidence.update_single,
                    max_relative_residue=config.max_relative_residue,
                    max_relative_chain=config.max_relative_chain,
                    checkpoint_group_size=confidence.checkpoint_group_size,
                    backend="auto",
                )
        self.post_init()

    def initialize_parameters(self) -> None:
        r"""Zero-initialize recycling projections."""
        nn.init.zeros_(self.single_recycle_projection.weight)
        nn.init.zeros_(self.pair_recycle_projection.weight)

    def forward(
        self,
        input: Boltz1Input,
        target: Boltz1StructureTarget,
        *,
        num_samples: int = 1,
        sample_chunk_size: int | None = None,
        synchronize_noise_levels: bool = True,
        coordinate_augmentation: bool = True,
        augmentation_translation_scale: float = 1.0,
        noise_log_mean: float = -1.2,
        noise_log_std: float = 1.5,
        num_recycles: int | None = None,
        msa_max_depth: int | None = None,
        generator: torch.Generator | None = None,
    ) -> Boltz1Output:
        r"""
        Denoise randomly corrupted target coordinates for diffusion training.

        Args:
            input: Model-visible structure and evidence features.
            target: Canonical target structure before cropping.
            num_samples: Number ``S`` of independently corrupted copies per input.
            sample_chunk_size: Maximum samples per input evaluated by one
                denoiser call. ``None`` evaluates all samples together.
            synchronize_noise_levels: Whether samples from one example share sigma.
            coordinate_augmentation: Whether to apply random rigid augmentation.
            augmentation_translation_scale: Standard deviation of augmentation
                translations in angstroms.
            noise_log_mean: Mean of the log-normal noise distribution.
            noise_log_std: Standard deviation of the log-normal noise distribution.
            num_recycles: Number of trunk passes, including the initial pass. ``None`` uses the configured value.
            msa_max_depth: Optional MSA rows sampled independently for every
                MSA-module invocation. ``None`` retains every processed row.
            generator: Optional generator for MSA row sampling, rigid augmentation, log-normal noise levels,
                and Gaussian coordinate noise.

        Returns:
            Trunk single and pair representations, denoised and augmented target coordinates with shape
                ``(B, S, A, 3)``, noise levels with shape ``(B, S)`` in angstroms, and distogram logits with shape
                ``(B, N, N, D)``.
        """
        input = _normalize_boltz1_input(input, dtype=self.single_init_projection.weight.dtype)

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
        with skip_model_validation():
            representations = self._run_trunk(
                input,
                num_recycles=num_recycles,
                msa_max_depth=msa_max_depth,
                generator=generator,
            )
            conditioning = self._build_denoiser_conditioning(representations, input)
        target_coordinates, target_mask = _gather_boltz1_structure_target(
            target,
            input,
        )
        with skip_model_validation():
            denoised_coordinates, augmented_target_coordinates, noise_level = (
                self.coordinate_diffusion.denoise_training(
                    target_coordinates,
                    input.atom_mask,
                    coordinate_mask=target_mask,
                    num_samples=num_samples,
                    sample_chunk_size=sample_chunk_size,
                    synchronize_noise_levels=synchronize_noise_levels,
                    coordinate_augmentation=coordinate_augmentation,
                    augmentation_translation_scale=augmentation_translation_scale,
                    noise_log_mean=noise_log_mean,
                    noise_log_std=noise_log_std,
                    single_inputs=representations.single_inputs,
                    single_trunk=representations.single,
                    conditioning=conditioning,
                    atom_to_token=input.atom_to_token,
                    token_mask=input.token_mask,
                    generator=generator,
                )
            )
        batch_size = representations.single.shape[0]
        return Boltz1Output(
            single=representations.single,
            pair=representations.pair,
            coordinates=denoised_coordinates,
            distogram_logits=representations.distogram_logits,
            augmented_target_coordinates=augmented_target_coordinates,
            noise_level=noise_level,
            batch_size=[batch_size],
        )

    def confidence(
        self,
        input: Boltz1Input,
        *,
        num_samples: int = 1,
        num_recycles: int | None = None,
        num_sampling_steps: int | None = None,
        sample_chunk_size: int | None = None,
        msa_max_depth: int | None = None,
        step_scale: float | None = None,
        generator: torch.Generator | None = None,
    ) -> Boltz1ConfidenceOutput:
        r"""
        Return raw confidence predictions with explicit sample axes.

        Args:
            input: Model-visible structure and evidence features.
            num_samples: Number of coordinate samples. Defaults to one.
            num_recycles: Number of trunk passes, including the initial pass. ``None`` uses the configured value.
            num_sampling_steps: Number of diffusion transitions. ``None`` uses the configured value.
            msa_max_depth: Optional MSA rows sampled independently for every
                MSA-module invocation. ``None`` retains every processed row.
            step_scale: Optional scale on each reverse-diffusion Euler update.
            generator: Optional generator for MSA row sampling and coordinate sampling.

        Returns:
            [`Boltz1ConfidenceOutput`][] with trunk representations, sampled coordinates, confidence logits,
                and derived confidence values.

        Raises:
            AttributeError: If the model has no confidence head.
            InvalidRequestError: ``value_invalid`` if ``num_samples`` is not positive.

        Notes:
            Trunk and coordinate-sampling tensors are detached; gradients are retained through the confidence head
            when autograd is enabled.
        """
        if self.confidence_head is None:
            raise AttributeError("this Boltz1Model has no confidence head")
        input = _normalize_boltz1_input(input, dtype=self.single_init_projection.weight.dtype)

        num_samples = operator.index(num_samples)
        if num_samples < 1:
            fail("value_invalid", RequestRef("num_samples", str(num_samples)))
        if sample_chunk_size is not None:
            sample_chunk_size = operator.index(sample_chunk_size)
            if sample_chunk_size < 1:
                fail("value_invalid", RequestRef("sample_chunk_size", str(sample_chunk_size)))
        with torch.no_grad(), skip_model_validation():
            representations = self._run_trunk(
                input,
                num_recycles=num_recycles,
                msa_max_depth=msa_max_depth,
                generator=generator,
            )
            coordinates, diffusion_token_representations = self._sample_coordinates(
                representations,
                input,
                num_sampling_steps=num_sampling_steps,
                step_scale=step_scale,
                num_samples=num_samples,
                sample_chunk_size=sample_chunk_size,
                return_token_representations=self.config.confidence.use_single_diffusion,
                generator=generator,
            )
        with skip_model_validation():
            return self._confidence_from_representations(
                representations,
                input,
                coordinates,
                single_diffusion=diffusion_token_representations,
                msa_max_depth=msa_max_depth,
                generator=generator,
            )

    def representations(
        self,
        input: Boltz1Input,
        *,
        num_recycles: int | None = None,
        msa_max_depth: int | None = None,
        generator: torch.Generator | None = None,
    ) -> Boltz1Representations:
        r"""
        Return the final single and pair trunk representations.

        Args:
            input: Model features with token axis length ``N``.
            num_recycles: Number of trunk passes, including the initial pass. ``None`` uses the configured value.
            msa_max_depth: Optional MSA rows sampled independently for every
                MSA-module invocation. ``None`` retains every processed row.
            generator: Optional generator advanced by MSA row sampling.

        Returns:
            Single representations with shape ``(B, N, C_single)`` and pair
                representations with shape ``(B, N, N, C_pair)``. Gradients are
                retained when autograd is enabled.
        """
        input = _normalize_boltz1_input(input, dtype=self.single_init_projection.weight.dtype)

        with skip_model_validation():
            representations = self._run_trunk(
                input,
                num_recycles=num_recycles,
                msa_max_depth=msa_max_depth,
                generator=generator,
            )
        return Boltz1Representations(
            single=representations.single,
            pair=representations.pair,
            batch_size=[representations.single.shape[0]],
        )

    @torch.inference_mode()
    def sample(
        self,
        input: Boltz1Input,
        *,
        num_samples: int = 1,
        num_recycles: int | None = None,
        num_sampling_steps: int | None = None,
        sample_chunk_size: int | None = None,
        msa_max_depth: int | None = None,
        step_scale: float | None = None,
        compute_confidence: bool = True,
        use_potentials: bool = False,
        feynman_kac: bool = False,
        physical_guidance: bool = False,
        num_particles: int = 3,
        feynman_kac_lambda: float = 4.0,
        feynman_kac_resampling_interval: int = 3,
        num_guidance_steps: int = 20,
        generator: torch.Generator | None = None,
    ) -> Boltz1SamplingOutput:
        r"""
        Run the trunk, coordinate sampler, and optional confidence head.

        Args:
            input: Model-visible structure and evidence features.
            num_samples: Number of coordinate samples. Defaults to one.
            num_recycles: Number of trunk passes, including the initial pass. ``None`` uses the configured value.
            num_sampling_steps: Number of diffusion transitions. ``None`` uses the configured value.
            msa_max_depth: Optional MSA rows sampled independently for every
                MSA-module invocation. ``None`` retains every processed row.
            step_scale: Optional scale on each reverse-diffusion Euler update.
            compute_confidence: Whether to run the confidence head when configured on the model.
            use_potentials: Enable the released Feynman--Kac and
                physical-guidance preset.
            feynman_kac: Whether to use particle resampling.
            physical_guidance: Whether to apply physical-potential gradients.
            num_particles: Number of particles per requested sample under
                Feynman--Kac steering.
            feynman_kac_lambda: Energy-log-weight scale used for particle
                resampling.
            feynman_kac_resampling_interval: Reverse-diffusion step interval
                between particle resampling operations.
            num_guidance_steps: Gradient updates applied at each guided
                reverse-diffusion step.
            generator: Optional generator for MSA row sampling, initial
                coordinates, churn noise, rigid augmentations, and
                potential-guided resampling.

        Returns:
            Trunk single and pair representations, sampled atom coordinates with shape ``(B, S, A, 3)``,
                distogram logits, and optional confidence predictions.

        Raises:
            InvalidRequestError: ``value_invalid`` if ``num_samples`` is not positive.
        """
        input = _normalize_boltz1_input(input, dtype=self.single_init_projection.weight.dtype)

        num_samples = operator.index(num_samples)
        if num_samples < 1:
            fail("value_invalid", RequestRef("num_samples", str(num_samples)))
        if sample_chunk_size is not None:
            sample_chunk_size = operator.index(sample_chunk_size)
            if sample_chunk_size < 1:
                fail("value_invalid", RequestRef("sample_chunk_size", str(sample_chunk_size)))
        with skip_model_validation():
            representations = self._run_trunk(
                input,
                num_recycles=num_recycles,
                msa_max_depth=msa_max_depth,
                generator=generator,
            )
            confidence_head = self.confidence_head if compute_confidence else None
            coordinates, diffusion_token_representations = self._sample_coordinates(
                representations,
                input,
                num_sampling_steps=num_sampling_steps,
                step_scale=step_scale,
                num_samples=num_samples,
                sample_chunk_size=sample_chunk_size,
                return_token_representations=confidence_head is not None
                and self.config.confidence.use_single_diffusion,
                use_potentials=use_potentials,
                feynman_kac=feynman_kac,
                physical_guidance=physical_guidance,
                num_particles=num_particles,
                feynman_kac_lambda=feynman_kac_lambda,
                feynman_kac_resampling_interval=feynman_kac_resampling_interval,
                num_guidance_steps=num_guidance_steps,
                generator=generator,
            )
            if confidence_head is None:
                return Boltz1SamplingOutput(
                    single=representations.single,
                    pair=representations.pair,
                    coordinates=coordinates,
                    distogram_logits=representations.distogram_logits,
                    batch_size=[coordinates.shape[0]],
                )
            confidence = self._confidence_from_representations(
                representations,
                input,
                coordinates,
                single_diffusion=diffusion_token_representations,
                msa_max_depth=msa_max_depth,
                generator=generator,
            )
        return Boltz1SamplingOutput(
            **{name: value for name in confidence.keys() if (value := getattr(confidence, name)) is not None},
            batch_size=[coordinates.shape[0]],
        )

    def _confidence_from_representations(
        self,
        representations: Boltz1TrunkOutput,
        input: Boltz1Input,
        coordinates: Tensor,
        *,
        single_diffusion: Tensor | None = None,
        msa_max_depth: int | None = None,
        generator: torch.Generator | None = None,
    ) -> Boltz1ConfidenceOutput:
        r"""Evaluate the confidence head from precomputed trunk representations."""
        confidence_head = cast(Boltz1ConfidenceHead, self.confidence_head)
        confidence_logits, distances = confidence_head(
            representations.single_inputs,
            representations.single,
            representations.pair,
            coordinates,
            input=input,
            single_diffusion=single_diffusion,
            msa_max_depth=msa_max_depth,
            generator=generator,
        )
        values = dict(confidence_logits)
        values.update(
            _boltz1_confidence_scores(
                confidence_logits,
                distances=distances,
                input=input,
                predicted_distogram_logits=representations.distogram_logits,
                coordinates=coordinates,
                ranking_plddt_weight=confidence_head.ranking_plddt_weight,
                ranking_ptm_weight=confidence_head.ranking_ptm_weight,
                backend=self.backend,
            )
        )
        return Boltz1ConfidenceOutput(
            single=representations.single,
            pair=representations.pair,
            coordinates=coordinates,
            distogram_logits=representations.distogram_logits,
            plddt_logits=values["plddt_logits"],
            pde_logits=values["pde_logits"],
            resolved_logits=values["resolved_logits"],
            plddt=values["plddt"],
            pde=values["pde"],
            mean_plddt=values["mean_plddt"],
            complex_iplddt=values["complex_iplddt"],
            complex_pde=values["complex_pde"],
            complex_ipde=values["complex_ipde"],
            confidence_score=values["confidence_score"],
            **{
                name: value
                for name in (
                    "pae_logits",
                    "pae",
                    "ptm",
                    "iptm",
                    "ligand_iptm",
                    "protein_iptm",
                    "chain_pair_iptm",
                )
                if (value := values.get(name)) is not None
            },
            batch_size=[coordinates.shape[0]],
        )

    def _run_trunk(
        self,
        input: Boltz1Input,
        *,
        num_recycles: int | None = None,
        msa_max_depth: int | None = None,
        generator: torch.Generator | None = None,
    ) -> Boltz1TrunkOutput:
        r"""Embed the inputs and run the recycling trunk."""
        num_recycles = operator.index(self.config.num_recycles if num_recycles is None else num_recycles)
        if num_recycles < 1:
            fail("value_invalid", RequestRef("num_recycles", str(num_recycles)))
        single_inputs, single_init, pair_init, relative_position_encoding = self._initial_representations(input)
        token_mask = input.token_mask
        pair_mask = pair_mask_from_token_mask(token_mask, backend=self.backend)

        single = torch.zeros_like(single_init)
        pair = torch.zeros_like(pair_init)
        for cycle in range(num_recycles):
            grad_enabled = torch.is_grad_enabled() and cycle == num_recycles - 1
            with torch.set_grad_enabled(grad_enabled):
                single = single_init + self.single_recycle_projection(self.single_recycle_norm(single))
                pair = pair_init + self.pair_recycle_projection(self.pair_recycle_norm(pair))
                if self.msa_trunk is not None and input.msa_tokens is not None:
                    pair = pair + cast(Boltz1MsaTrunk, self.msa_trunk)(
                        pair,
                        single_inputs,
                        msa_tokens=input.msa_tokens,
                        has_deletion=cast(Tensor, input.has_deletion),
                        deletion_value=cast(Tensor, input.deletion_value),
                        is_paired=cast(Tensor, input.msa_paired),
                        msa_mask=cast(Tensor, input.msa_mask),
                        token_mask=token_mask,
                        pair_mask=pair_mask,
                        msa_max_depth=msa_max_depth,
                        generator=generator,
                    )
                if self.pairformer_stack is not None:
                    single, pair = self.pairformer_stack(single, pair, pair_mask=pair_mask)
                else:
                    pair = cast(TrianglePairUpdateStack, self.pair_update_stack)(
                        pair,
                        pair_mask=pair_mask,
                    )
        return Boltz1TrunkOutput(
            single_inputs=single_inputs,
            single=cast(Tensor, single),
            pair=pair,
            distogram_logits=self.distogram_head(pair),
            relative_position_encoding=relative_position_encoding,
        )

    def _initial_representations(self, input: Boltz1Input) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        r"""Build the initial token and pair representations."""
        single_inputs = self.input_embeddings(
            atom_features=input.atom_features,
            reference_positions=input.reference_positions,
            atom_mask=input.atom_mask,
            reference_space_id=input.reference_space_id,
            atom_to_token=input.atom_to_token,
            residue_type_features=input.residue_type_features,
            msa_profile=input.msa_profile,
            deletion_mean=input.deletion_mean,
            pocket_feature=input.pocket_feature,
        )

        single_init = self.single_init_projection(single_inputs)
        pair_init = self.pair_left_projection(single_inputs).unsqueeze(-2)
        pair_init = pair_init + self.pair_right_projection(single_inputs).unsqueeze(-3)

        relative_features = generate_relative_position_features(
            residue_index=input.residue_index,
            chain_index=input.chain_index,
            entity_index=input.entity_index,
            symmetry_index=input.symmetry_index,
            token_index=input.token_index,
            cyclic_period=input.cyclic_period,
            max_relative_residue=self.config.max_relative_residue,
            max_relative_chain=self.config.max_relative_chain,
            chain_gate="not_same_chain",
            dtype=single_init.dtype,
        )
        relative_position_encoding = self.relative_position_embedder(relative_features)
        pair_init = pair_init + relative_position_encoding
        pair_init = pair_init + self.token_bond_projection(input.token_bonds.unsqueeze(-1).to(pair_init.dtype))
        return single_inputs, single_init, pair_init, relative_position_encoding

    def _sample_coordinates(
        self,
        representations: Boltz1TrunkOutput,
        input: Boltz1Input,
        *,
        num_sampling_steps: int | None,
        step_scale: float | None,
        num_samples: int,
        sample_chunk_size: int | None = None,
        return_token_representations: bool,
        use_potentials: bool = False,
        feynman_kac: bool = False,
        physical_guidance: bool = False,
        num_particles: int = 3,
        feynman_kac_lambda: float = 4.0,
        feynman_kac_resampling_interval: int = 3,
        num_guidance_steps: int = 20,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        r"""Sample atom coordinates with the reverse-diffusion sampler."""
        denoiser_dtype = self.single_init_projection.weight.dtype
        sample_representations = Boltz1TrunkOutput(
            single_inputs=representations.single_inputs.to(dtype=denoiser_dtype),
            single=representations.single.to(dtype=denoiser_dtype),
            pair=representations.pair.to(dtype=denoiser_dtype),
            distogram_logits=representations.distogram_logits,
            relative_position_encoding=representations.relative_position_encoding.to(dtype=denoiser_dtype),
        )
        with torch.autocast(device_type=input.reference_positions.device.type, enabled=False):
            conditioning = self._build_denoiser_conditioning(sample_representations, input)
            sample = self.coordinate_diffusion._sample(
                input.atom_mask,
                num_sampling_steps=num_sampling_steps,
                step_scale=step_scale,
                num_samples=num_samples,
                sample_chunk_size=sample_chunk_size,
                return_token_representations=return_token_representations,
                feynman_kac=feynman_kac or use_potentials,
                physical_guidance=physical_guidance or use_potentials,
                num_particles=num_particles,
                feynman_kac_lambda=feynman_kac_lambda,
                feynman_kac_resampling_interval=feynman_kac_resampling_interval,
                num_guidance_steps=num_guidance_steps,
                generator=generator,
                single_inputs=sample_representations.single_inputs,
                single_trunk=sample_representations.single,
                conditioning=conditioning,
                atom_to_token=input.atom_to_token,
                token_mask=input.token_mask,
                features=(
                    _boltz1_steering_features(
                        input,
                        atom_features=input.atom_features,
                        element_slice=self.config.atom_features.element_slice,
                    )
                    if use_potentials or feynman_kac or physical_guidance
                    else None
                ),
            )
        if return_token_representations:
            return cast(tuple[Tensor, Tensor], sample)
        return cast(Tensor, sample), None

    def _build_denoiser_conditioning(
        self,
        representations: Boltz1TrunkOutput,
        input: Boltz1Input,
    ) -> AtomDenoiserContext:
        r"""Precompute trunk-conditioned features for the coordinate denoiser."""
        return self.denoiser_conditioning(
            representations.single,
            representations.pair,
            representations.relative_position_encoding,
            atom_features=input.atom_features,
            reference_positions=input.reference_positions,
            atom_mask=input.atom_mask,
            reference_space_id=input.reference_space_id,
            atom_to_token=input.atom_to_token,
        )


class Boltz1InputEmbeddings(nn.Module):
    r"""Build token input embeddings for Boltz-1."""

    def __init__(
        self,
        single_size: int = 384,
        atom_hidden_size: int = 128,
        atom_pair_hidden_size: int = 16,
        atom_feature_size: int = Boltz1Config.atom_features.size,
        num_query_atoms: int = 32,
        num_key_atoms: int = 128,
        num_atom_encoder_blocks: int = 3,
        num_atom_encoder_attention_heads: int = 4,
        use_atom_encoder: bool = True,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.single_size = single_size
        self.windowing: LocalAtomWindowing | None = None
        self.atom_pair_encoder: AtomPairEncoder | None = None
        self.atom_feature_projection: nn.Linear | None = None
        self.atom_pair_bias_projection: PerBlockPairBiasProjection | None = None
        self.atom_encoder: AtomToTokenEncoder | None = None
        if use_atom_encoder:
            self.windowing = LocalAtomWindowing(num_query_atoms, num_key_atoms)
            self.atom_pair_encoder = AtomPairEncoder(atom_hidden_size, atom_pair_hidden_size)
            self.atom_feature_projection = nn.Linear(atom_feature_size, atom_hidden_size, bias=False)
            self.atom_pair_bias_projection = PerBlockPairBiasProjection(
                pair_size=atom_pair_hidden_size,
                num_blocks=num_atom_encoder_blocks,
                num_attention_heads=num_atom_encoder_attention_heads,
                backend=backend,
            )
            self.atom_encoder = AtomToTokenEncoder(
                atom_hidden_size,
                single_size,
                num_atom_encoder_blocks,
                num_atom_encoder_attention_heads,
                block=ConditionedTransformerEncoderBlock,
                backend=backend,
            )

    def forward(
        self,
        *,
        atom_features: Tensor,
        reference_positions: Tensor,
        atom_mask: Tensor,
        reference_space_id: Tensor,
        atom_to_token: Tensor,
        residue_type_features: Tensor,
        msa_profile: Tensor,
        deletion_mean: Tensor,
        pocket_feature: Tensor | None = None,
    ) -> Tensor:
        feature_dtype = None if self.atom_feature_projection is None else self.atom_feature_projection.weight.dtype
        atom_available = atom_mask.bool()
        reference_positions = project_model_coordinates(
            reference_positions,
            atom_available,
            dtype=feature_dtype,
            feature="Boltz1 embedding references",
        )
        atom_features = project_model_features(
            atom_features,
            atom_available[..., None],
            dtype=feature_dtype,
            feature="Boltz1 embedding atom features",
        )
        residue_type_features = project_model_features(
            residue_type_features,
            torch.ones_like(residue_type_features, dtype=torch.bool),
            dtype=feature_dtype,
            feature="Boltz1 complete embedding residue features",
        )
        msa_profile = project_model_features(
            msa_profile,
            torch.ones_like(msa_profile, dtype=torch.bool),
            dtype=feature_dtype,
            feature="Boltz1 complete embedding MSA profile",
        )
        deletion_mean = project_model_features(
            deletion_mean,
            torch.ones_like(deletion_mean, dtype=torch.bool),
            dtype=feature_dtype,
            feature="Boltz1 complete embedding deletion features",
        )
        if pocket_feature is not None:
            pocket_feature = project_model_features(
                pocket_feature,
                torch.ones_like(pocket_feature, dtype=torch.bool),
                dtype=feature_dtype,
                feature="Boltz1 complete embedding pocket features",
            )
        atom_encoder = self.atom_encoder
        if atom_encoder is None:
            token_from_atom = torch.zeros_like(residue_type_features[..., :1]).expand(
                *([-1] * (residue_type_features.dim() - 1)),
                self.single_size,
            )
        else:
            geometry = cast(LocalAtomWindowing, self.windowing)(reference_positions, reference_space_id, atom_mask)
            atom_single = cast(nn.Linear, self.atom_feature_projection)(atom_features)
            atom_pair = cast(AtomPairEncoder, self.atom_pair_encoder)(atom_single, geometry)
            token_from_atom = atom_encoder(
                atom_single,
                cast(PerBlockPairBiasProjection, self.atom_pair_bias_projection)(atom_pair),
                atom_mask,
                atom_to_token,
                residue_type_features,
                geometry.window_info,
            )
        if pocket_feature is None:
            pocket_reference = residue_type_features[..., :1]
            # UNSPECIFIED occupies the first column.
            pocket_feature = torch.cat(
                (
                    torch.ones_like(pocket_reference),
                    torch.zeros_like(pocket_reference).expand(
                        *([-1] * (pocket_reference.dim() - 1)),
                        len(Boltz1PocketClass) - 1,
                    ),
                ),
                dim=-1,
            )
        single = torch.cat(
            [
                token_from_atom,
                residue_type_features.to(token_from_atom.dtype),
                msa_profile.to(token_from_atom.dtype),
                deletion_mean.unsqueeze(-1).to(token_from_atom.dtype),
                pocket_feature.to(token_from_atom.dtype),
            ],
            dim=-1,
        )
        return single


class Boltz1MsaTrunk(nn.Module):
    r"""Build Boltz-1 MSA features and refine the pair representation."""

    def __init__(
        self,
        single_size: int = 384,
        pair_size: int = 128,
        msa_size: int = 64,
        num_blocks: int = 4,
        use_paired_feature: bool = False,
        outer_product_hidden_size: int = 32,
        msa_dropout: float = 0.15,
        pair_dropout: float = 0.25,
        num_msa_attention_heads: int = 8,
        msa_attention_head_size: int = 32,
        triangle_attention_head_size: int = 32,
        num_triangle_attention_heads: int = 4,
        expansion: int = 4,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = backend
        self.use_paired_feature = use_paired_feature
        self.msa_projection = nn.Linear(
            len(TOKENS) + 2 + int(use_paired_feature),
            msa_size,
            bias=False,
        )
        self.token_projection = nn.Linear(single_size, msa_size, bias=False)
        self.num_blocks = num_blocks
        self.gradient_checkpointing = False
        self.blocks = nn.ModuleList(
            MsaPairBlock(
                mask_mode="add",
                msa_size=msa_size,
                pair_size=pair_size,
                outer_product_hidden_size=outer_product_hidden_size,
                num_msa_attention_heads=num_msa_attention_heads,
                msa_attention_head_size=msa_attention_head_size,
                expansion=expansion,
                msa_dropout=msa_dropout,
                pair_dropout=pair_dropout,
                pair_block=partial(
                    LineDropoutTrianglePairUpdateBlock,
                    triangle_attention_head_size=triangle_attention_head_size,
                    num_triangle_attention_heads=num_triangle_attention_heads,
                ),
                backend=backend,
            )
            for _ in range(num_blocks)
        )

    _gradient_checkpointing_func: Callable[..., tuple[Tensor, Tensor]]

    def forward(
        self,
        pair: Tensor,
        single_inputs: Tensor,
        *,
        msa_tokens: Tensor,
        has_deletion: Tensor,
        deletion_value: Tensor,
        is_paired: Tensor,
        msa_mask: Tensor,
        token_mask: Tensor,
        pair_mask: Tensor,
        msa_max_depth: int | None = None,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        msa_mask = msa_mask.bool() & token_mask.bool().unsqueeze(-2)
        msa_tokens = project_model_categories(
            msa_tokens, msa_mask, num_classes=len(TOKENS), feature="Boltz1 MSA tokens"
        )
        has_deletion = project_model_features(
            _lower_feature_carrier(has_deletion, msa_mask, dtype=pair.dtype),
            msa_mask,
            dtype=pair.dtype,
            feature="Boltz1 deletion presence",
        )
        deletion_value = project_model_features(
            deletion_value, msa_mask, dtype=pair.dtype, feature="Boltz1 deletion feature"
        )
        if self.use_paired_feature:
            is_paired = project_model_features(
                _lower_feature_carrier(is_paired, msa_mask, dtype=pair.dtype),
                msa_mask,
                dtype=pair.dtype,
                feature="Boltz1 MSA pairing",
            )
        if msa_max_depth is not None:
            msa_max_depth = operator.index(msa_max_depth)
            if msa_max_depth < 1:
                fail("value_invalid", RequestRef("msa_max_depth", str(msa_max_depth)))
            random_device = msa_tokens.device if generator is None else generator.device
            indices = torch.randperm(
                msa_tokens.shape[-2],
                device=random_device,
                generator=generator,
            )[
                :msa_max_depth
            ].to(msa_tokens.device)
            msa_tokens = msa_tokens[..., indices, :]
            has_deletion = has_deletion[..., indices, :]
            deletion_value = deletion_value[..., indices, :]
            is_paired = is_paired[..., indices, :]
            msa_mask = msa_mask[..., indices, :]
        continuous_features = torch.stack((has_deletion.to(pair.dtype), deletion_value.to(pair.dtype)), dim=-1)
        weight = self.msa_projection.weight
        if self.use_paired_feature:
            msa = categorical_msa_projection(
                msa_tokens, continuous_features, weight[:, :-1], backend=self.backend
            ) + F.linear(is_paired.unsqueeze(-1).to(pair.dtype), weight[:, -1:])
        else:
            msa = categorical_msa_projection(msa_tokens, continuous_features, weight, backend=self.backend)
        msa = msa + self.token_projection(single_inputs).unsqueeze(-3)
        for block in self.blocks:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                msa, pair = self._gradient_checkpointing_func(
                    block.__call__,
                    msa,
                    pair,
                    msa_mask=msa_mask,
                    pair_mask=pair_mask,
                )
            else:
                msa, pair = block(msa, pair, msa_mask=msa_mask, pair_mask=pair_mask)
        return pair


class Boltz1Denoiser(nn.Module):
    r"""
    Predict coordinate updates with the Boltz-1 EDM score network.

    The conditioning includes the full ``s_inputs`` representation.
    """

    def __init__(
        self,
        input_size: int,
        single_size: int = 384,
        atom_hidden_size: int = 128,
        fourier_embedding_size: int = 256,
        num_atom_encoder_blocks: int = 3,
        num_atom_encoder_attention_heads: int = 4,
        num_token_encoder_blocks: int = 24,
        num_token_encoder_attention_heads: int = 8,
        num_atom_decoder_blocks: int = 3,
        num_atom_decoder_attention_heads: int = 4,
        num_conditioning_transitions: int = 2,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        hidden = 2 * single_size
        self.single_conditioner = SingleConditioning(
            single_size + input_size,
            hidden,
            fourier_embedding_size=fourier_embedding_size,
            num_transitions=num_conditioning_transitions,
            normalized_feature_size=input_size - single_size,
            backend=backend,
        )
        self.atom_encoder = CoordinateAtomToTokenEncoder(
            atom_hidden_size,
            hidden,
            num_atom_encoder_blocks,
            num_atom_encoder_attention_heads,
            block=ConditionedTransformerEncoderBlock,
            backend=backend,
        )
        self.single_to_token_norm = LayerNorm(hidden, backend=backend)
        self.single_to_token_projection = nn.Linear(hidden, hidden, bias=False)
        self.token_encoder = ConditionedTransformerEncoder(
            num_blocks=num_token_encoder_blocks,
            num_attention_heads=num_token_encoder_attention_heads,
            hidden_size=hidden,
            conditioning_size=hidden,
            block=ConditionedTransformerEncoderBlock,
            backend=backend,
        )
        self.token_norm = LayerNorm(hidden, backend=backend)
        self.atom_decoder = TokenToAtomDecoder(
            hidden,
            atom_hidden_size,
            num_atom_decoder_blocks,
            num_atom_decoder_attention_heads,
            block=ConditionedTransformerEncoderBlock,
            backend=backend,
        )

    def forward(
        self,
        single_inputs: Tensor,
        single_trunk: Tensor,
        noisy_positions: Tensor,
        noise_level: Tensor,
        conditioning: AtomDenoiserContext,
        *,
        atom_mask: Tensor,
        atom_to_token: Tensor,
        token_mask: Tensor,
        return_token_representations: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        noisy_positions = project_model_coordinates(
            noisy_positions,
            atom_mask.to(torch.bool).unsqueeze(-2) & torch.ones_like(noisy_positions[..., 0], dtype=torch.bool),
            dtype=self.atom_encoder.noisy_position_projection.weight.dtype,
            feature="Boltz1 noisy positions",
        )
        single = self.single_conditioner(noise_level, single_trunk, single_inputs)
        token_representations, atom_query = self.atom_encoder(
            noisy_positions,
            conditioning.atom_query,
            conditioning.atom_conditioning,
            conditioning.atom_encoder_bias,
            atom_mask,
            atom_to_token,
            single_trunk,
            conditioning.window_info,
        )
        token_representations = token_representations + self.single_to_token_projection(
            self.single_to_token_norm(single)
        )
        token_representations = self.token_encoder(
            token_representations,
            single,
            conditioning.token_encoder_bias,
            token_mask,
        )
        token_representations = self.token_norm(token_representations)
        coordinate_update = self.atom_decoder(
            token_representations,
            atom_query,
            conditioning.atom_conditioning,
            conditioning.atom_decoder_bias,
            atom_mask,
            atom_to_token,
            conditioning.window_info,
        )
        if return_token_representations:
            return coordinate_update, token_representations
        return coordinate_update


class Boltz1CoordinateDiffusion(nn.Module):
    r"""
    Sample coordinates with the Boltz-1 EDM denoiser.

    The sampler can also return the final diffusion token representation.
    """

    def __init__(
        self,
        denoiser: Boltz1Denoiser,
        config: Boltz1Config,
        sigma_data: float = Boltz1DenoiserConfig.sigma_data,
        align_reverse_diffusion: bool = Boltz1DenoiserConfig.align_reverse_diffusion,
        noise_log_mean: float = -1.2,
        noise_log_std: float = 1.5,
        *,
        accumulate_token_representations: bool = False,
        token_size: int = 384,
        fourier_embedding_size: int = 256,
    ) -> None:
        super().__init__()
        self.config = config
        self.backend = "auto"
        self.sigma_data = sigma_data
        self.preconditioner = EdmPreconditioner(sigma_data=sigma_data)
        self.denoiser = denoiser
        self.align_reverse_diffusion = align_reverse_diffusion
        self.noise_log_mean = noise_log_mean
        self.noise_log_std = noise_log_std
        self.output_token_feature_update: Boltz1OutputTokenFeatureUpdate | None = None
        if accumulate_token_representations:
            self.output_token_feature_update = Boltz1OutputTokenFeatureUpdate(
                token_size=token_size, fourier_embedding_size=fourier_embedding_size
            )

    def noise_distribution(
        self,
        batch_size: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
        log_mean: float | None = None,
        log_std: float | None = None,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        log_mean = self.noise_log_mean if log_mean is None else log_mean
        log_std = self.noise_log_std if log_std is None else log_std
        return lognormal_training_noise(
            batch_size,
            sigma_data=self.sigma_data,
            log_mean=log_mean,
            log_std=log_std,
            device=device,
            dtype=dtype,
            generator=generator,
        )

    def loss_weight(self, sigma: Tensor) -> Tensor:
        return edm_loss_weight(sigma, self.sigma_data)

    def sample_schedule(
        self,
        num_sampling_steps: int | None = None,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        sampler = self.config.sampler
        return karras_noise_schedule(
            operator.index(sampler.num_sampling_steps if num_sampling_steps is None else num_sampling_steps),
            max_noise_level=sampler.max_noise_level,
            min_noise_level=sampler.min_noise_level,
            rho=sampler.rho,
            sigma_data=self.sigma_data,
            device=device,
            dtype=dtype,
        )

    def preconditioned_network_forward(
        self,
        noisy_coordinates: Tensor,
        sigma: Tensor | float,
        *,
        return_token_representations: bool = False,
        **conditioning: object,
    ) -> Tensor | tuple[Tensor, Tensor]:
        atom_mask = cast(Tensor, conditioning["atom_mask"]).to(torch.bool)
        noisy_coordinates = project_model_coordinates(
            noisy_coordinates,
            atom_mask.unsqueeze(-2) & torch.ones_like(noisy_coordinates[..., 0], dtype=torch.bool),
            dtype=self.denoiser.atom_encoder.noisy_position_projection.weight.dtype,
            feature="Boltz1 noisy coordinates",
        )
        batch_size = noisy_coordinates.shape[0]
        num_samples = noisy_coordinates.shape[-3]
        sigma = torch.as_tensor(sigma, device=noisy_coordinates.device)
        if sigma.dim() == 1:
            sigma = sigma.unsqueeze(-1)
        sigma = sigma.expand(batch_size, num_samples)
        update = self.denoiser(
            noisy_positions=self.preconditioner.scale_noisy_coordinates(noisy_coordinates, sigma),
            noise_level=self.preconditioner.c_noise(sigma),
            return_token_representations=return_token_representations,
            **conditioning,
        )
        if return_token_representations:
            update, token_representations = cast(tuple[Tensor, Tensor], update)
        else:
            update = cast(Tensor, update)
        denoised = self.preconditioner.combine_update(noisy_coordinates, sigma, update)
        if return_token_representations:
            return denoised, token_representations
        return denoised

    def denoise_training(
        self,
        target_coordinates: Tensor,
        atom_mask: Tensor,
        *,
        coordinate_mask: Tensor | None = None,
        num_samples: int = 1,
        sample_chunk_size: int | None = None,
        synchronize_noise_levels: bool = True,
        coordinate_augmentation: bool = True,
        augmentation_translation_scale: float = 1.0,
        noise_log_mean: float = -1.2,
        noise_log_std: float = 1.5,
        single_inputs: Tensor,
        single_trunk: Tensor,
        conditioning: AtomDenoiserContext,
        atom_to_token: Tensor,
        token_mask: Tensor,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        sample_chunk_size = num_samples if sample_chunk_size is None else min(sample_chunk_size, num_samples)
        dtype = self.denoiser.atom_encoder.noisy_position_projection.weight.dtype
        device = single_trunk.device
        observed = (
            atom_mask.to(torch.bool)
            if coordinate_mask is None
            else coordinate_mask.to(torch.bool) & atom_mask.to(torch.bool)
        )
        target = (
            project_model_coordinates(target_coordinates, observed, dtype=dtype, feature="Boltz1 training target")
            .to(device=device)
            .unsqueeze(-3)
        )
        target = target.expand(
            *target.shape[:-3],
            num_samples,
            *target.shape[-2:],
        )
        # Only observed target points define the target's centroid and placement.
        # Missing truth remains distinct from valid model slots to be predicted.
        augmentation_mask = observed.to(device=device)
        batch_size = target_coordinates.shape[0]
        noise_batch_size = batch_size if synchronize_noise_levels else batch_size * num_samples
        noise_level = self.noise_distribution(
            noise_batch_size,
            device=device,
            dtype=dtype,
            log_mean=noise_log_mean,
            log_std=noise_log_std,
            generator=generator,
        )
        if synchronize_noise_levels:
            noise_level = noise_level.unsqueeze(-1).expand(batch_size, num_samples)
        else:
            noise_level = noise_level.reshape(batch_size, num_samples)
        augmented_target_coordinates = self._augment_target(
            target,
            augmentation_mask,
            coordinate_augmentation=coordinate_augmentation,
            translation_scale=augmentation_translation_scale,
            generator=generator,
        )
        random_device = augmented_target_coordinates.device if generator is None else generator.device
        noise = torch.empty_like(augmented_target_coordinates, device=random_device).normal_(generator=generator)
        noise = noise.to(augmented_target_coordinates.device)
        noisy_coordinates = augmented_target_coordinates + noise_level[..., None, None] * noise
        denoised_chunks = []
        for sample_start in range(0, num_samples, sample_chunk_size):
            sample_end = min(sample_start + sample_chunk_size, num_samples)
            num_chunk_samples = sample_end - sample_start
            noisy_chunk = torch.narrow(noisy_coordinates, -3, sample_start, num_chunk_samples)
            noise_level_chunk = torch.narrow(noise_level, -1, sample_start, num_chunk_samples)
            denoised_chunk = self.preconditioned_network_forward(
                noisy_chunk,
                noise_level_chunk,
                atom_mask=atom_mask,
                return_token_representations=False,
                single_inputs=single_inputs,
                single_trunk=single_trunk,
                conditioning=conditioning,
                atom_to_token=atom_to_token,
                token_mask=token_mask,
            )
            denoised_chunks.append(cast(Tensor, denoised_chunk))
        denoised_coordinates = denoised_chunks[0] if len(denoised_chunks) == 1 else torch.cat(denoised_chunks, dim=-3)
        return cast(Tensor, denoised_coordinates), augmented_target_coordinates, noise_level

    def _augment_target(
        self,
        coordinates: Tensor,
        mask: Tensor,
        *,
        coordinate_augmentation: bool,
        translation_scale: float,
        generator: torch.Generator | None,
    ) -> Tensor:
        observed = mask.to(torch.bool).unsqueeze(-2) & torch.ones_like(coordinates[..., 0], dtype=torch.bool)
        coordinates = project_model_coordinates(coordinates, observed, feature="Boltz1 augmentation target")
        centroid = weighted_mean(coordinates.transpose(-1, -2), observed.unsqueeze(-2)).unsqueeze(-2)
        centroid = torch.where(observed.any(-1, keepdim=True).unsqueeze(-1), centroid, 0)
        coordinates = project_model_coordinates(coordinates - centroid, observed, feature="Boltz1 centered target")
        if not coordinate_augmentation:
            return coordinates
        random_device = coordinates.device if generator is None else generator.device
        rotation = uniform_random_rotation(
            math.prod(coordinates.shape[:-2]),
            device=random_device,
            dtype=coordinates.dtype,
            generator=generator,
        ).to(coordinates.device)
        rotation = rotation.reshape(*coordinates.shape[:-2], 3, 3)
        translation = draw_normal(
            (*coordinates.shape[:-2], 1, 3),
            device=coordinates.device,
            dtype=coordinates.dtype,
            generator=generator,
        )
        return project_model_coordinates(
            rotate_vectors(coordinates, rotation) + translation_scale * translation,
            observed,
            feature="Boltz1 augmented target",
        )

    def _sample(
        self,
        atom_mask: Tensor,
        *,
        num_sampling_steps: int | None = None,
        step_scale: float | None = None,
        num_samples: int = 1,
        sample_chunk_size: int | None = None,
        return_token_representations: bool = False,
        feynman_kac: bool = False,
        physical_guidance: bool = False,
        num_particles: int = 3,
        feynman_kac_lambda: float = 4.0,
        feynman_kac_resampling_interval: int = 3,
        num_guidance_steps: int = 20,
        generator: torch.Generator | None = None,
        **conditioning: object,
    ) -> Tensor | tuple[Tensor, Tensor]:
        single_trunk = cast(Tensor, conditioning["single_trunk"])
        device, dtype = single_trunk.device, single_trunk.dtype
        sampler = self.config.sampler
        step_scale = sampler.step_scale if step_scale is None else step_scale
        features = cast(dict[str, Tensor] | None, conditioning.pop("features", None))
        guidance_active = physical_guidance and num_guidance_steps > 0
        if not feynman_kac and not guidance_active:
            return self._sample_ordinary(
                atom_mask,
                num_sampling_steps=num_sampling_steps,
                step_scale=step_scale,
                num_samples=num_samples,
                sample_chunk_size=sample_chunk_size,
                return_token_representations=return_token_representations,
                conditioning=conditioning,
                generator=generator,
            )
        if isinstance(atom_mask, NestedTensor):
            raise NotImplementedError("packed Boltz-1 sampling does not yet support Feynman-Kac or potentials")
        potentials = (
            _boltz1_potentials(physical_guidance, backend=self.backend) if feynman_kac or guidance_active else ()
        )
        num_requested_samples = num_samples
        num_effective_samples = num_samples * num_particles if feynman_kac else num_samples
        base_atom_mask = atom_mask
        expanded_atom_mask = atom_mask.repeat_interleave(num_effective_samples, 0)
        shape = (*expanded_atom_mask.shape, 3)
        sigmas = self.sample_schedule(num_sampling_steps, device=device, dtype=dtype)
        gammas = torch.where(sigmas > sampler.min_churn_noise_level, sampler.churn_rate, 0.0)
        sigma_hats = sigmas[:-1] * (1 + gammas[1:])
        noise_variances = sampler.noise_scale**2 * (sigma_hats**2 - sigmas[:-1] ** 2)
        noise_active = tuple((noise_variances > 0).tolist()) if feynman_kac else ()
        potential_inputs: list[
            tuple[
                Boltz1Potential,
                tuple[_Boltz1PotentialLowering, ...],
                tuple[_Boltz1ResolvedPotential, ...] | None,
            ]
        ] = []
        potential_schedule: list[tuple[dict[str, float | int], ...]] = []
        steering_slices: tuple[slice, ...] = ()
        if potentials:
            steering_features = cast(dict[str, Tensor], features)
            for potential in potentials:
                lowerings = tuple(
                    potential._lower(steering_features, batch_index) for batch_index in range(atom_mask.shape[0])
                )
                scientific_parameters_are_scheduled = any(
                    isinstance(value, Boltz1ParameterSchedule)
                    for name, value in potential.parameters.items()
                    if name not in {"guidance_interval", "guidance_weight", "resampling_weight"}
                )
                resolved = None
                if not scientific_parameters_are_scheduled:
                    parameters = potential.compute_parameters(1.0)
                    resolved = tuple(
                        potential._cast_arguments(
                            potential._resolve_parameters(lowering, parameters, dtype=dtype),
                            device=device,
                            dtype=dtype,
                        )
                        for lowering in lowerings
                    )
                potential_inputs.append((potential, lowerings, resolved))
            for index in range(len(sigmas) - 1):
                steering_t = 1.0 - (index / max(len(sigmas) - 1, 1))
                potential_schedule.append(
                    tuple(potential.compute_parameters(steering_t) for potential, _, _ in potential_inputs)
                )
            steering_slices = tuple(
                slice(
                    batch_index * num_effective_samples,
                    (batch_index + 1) * num_effective_samples,
                )
                for batch_index in range(atom_mask.shape[0])
            )

        coordinates = sigmas[0] * draw_normal(shape, device=device, dtype=dtype, generator=generator)
        if feynman_kac:
            num_groups = atom_mask.shape[0] * num_requested_samples
            energy_traj = torch.empty((expanded_atom_mask.shape[0], 0), device=device, dtype=dtype)
            resample_weights = torch.ones(num_groups, num_particles, device=device, dtype=dtype)
        else:
            energy_traj = torch.empty((0, 0), device=device, dtype=dtype)
            resample_weights = torch.empty((0, 0), device=device, dtype=dtype)
        if guidance_active:
            scaled_guidance_update = torch.zeros(shape, dtype=dtype, device=device)
        else:
            scaled_guidance_update = None
        denoised = None
        token_representations = None
        token_a = None
        # Potential guidance interleaves particle resampling, coordinate updates,
        # and token-feature accumulation with the reverse-diffusion steps.
        # Keep the schedule scalars as tensors. The Python loop fixes the number of denoising calls, while the
        # per-step tensor math remains free of host synchronizations on the ordinary (unsteered) sampling path.
        for index in range(len(sigmas) - 1):
            sigma_next = sigmas[index + 1]
            random_device = device if generator is None else generator.device
            rotation = uniform_random_rotation(
                expanded_atom_mask.shape[0],
                device=random_device,
                dtype=coordinates.dtype,
                generator=generator,
            ).to(device)
            translation = draw_normal(
                (expanded_atom_mask.shape[0], 1, 3),
                device=device,
                dtype=dtype,
                generator=generator,
            )
            coordinates = (
                torch.einsum("bmd,bds->bms", coordinates - coordinates.mean(-2, keepdim=True), rotation) + translation
            )
            if denoised is not None:
                denoised = (
                    torch.einsum("bmd,bds->bms", denoised - denoised.mean(-2, keepdim=True), rotation) + translation
                )
            if scaled_guidance_update is not None:
                scaled_guidance_update = torch.einsum("bmd,bds->bms", scaled_guidance_update, rotation)

            sigma_hat = sigma_hats[index]
            noise_var = noise_variances[index]
            noisy = coordinates + torch.sqrt(torch.clamp(noise_var, min=0.0)) * draw_normal(
                shape, device=device, dtype=dtype, generator=generator
            )
            noisy_explicit = noisy.reshape(
                base_atom_mask.shape[0],
                num_effective_samples,
                *noisy.shape[1:],
            )
            chunk_size = (
                num_effective_samples
                if sample_chunk_size is None
                else min(num_effective_samples, operator.index(sample_chunk_size))
            )
            denoised_chunks: list[Tensor] = []
            token_chunks: list[Tensor] = []
            for sample_start in range(0, num_effective_samples, chunk_size):
                num_chunk_samples = min(chunk_size, num_effective_samples - sample_start)
                chunk_out = self.preconditioned_network_forward(
                    torch.narrow(noisy_explicit, -3, sample_start, num_chunk_samples),
                    sigma_hat,
                    atom_mask=base_atom_mask,
                    return_token_representations=return_token_representations,
                    **conditioning,
                )
                if return_token_representations:
                    d_chunk, t_chunk = cast(tuple[Tensor, Tensor], chunk_out)
                    denoised_chunks.append(d_chunk)
                    token_chunks.append(t_chunk)
                else:
                    denoised_chunks.append(cast(Tensor, chunk_out))
            denoised_explicit = denoised_chunks[0] if len(denoised_chunks) == 1 else torch.cat(denoised_chunks, dim=-3)
            denoised = denoised_explicit.flatten(0, 1)
            if return_token_representations:
                token_a_explicit = token_chunks[0] if len(token_chunks) == 1 else torch.cat(token_chunks, dim=-3)
                token_a = token_a_explicit.flatten(0, 1).detach()

            should_resample = feynman_kac and (
                (index % feynman_kac_resampling_interval == 0 and noise_active[index]) or index == len(sigmas) - 2
            )
            active_potentials: list[
                tuple[
                    Boltz1Potential,
                    tuple[_Boltz1ResolvedPotential, ...],
                    float,
                    float,
                    int,
                ]
            ] = []
            if should_resample or (guidance_active and index < len(sigmas) - 2):
                for (potential, lowerings, static_arguments), parameters in zip(
                    potential_inputs,
                    potential_schedule[index],
                    strict=True,
                ):
                    arguments = static_arguments
                    if arguments is None:
                        arguments = tuple(
                            potential._cast_arguments(
                                potential._resolve_parameters(lowering, parameters, dtype=dtype),
                                device=device,
                                dtype=dtype,
                            )
                            for lowering in lowerings
                        )
                    active_potentials.append(
                        (
                            potential,
                            arguments,
                            float(parameters["resampling_weight"]),
                            float(parameters["guidance_weight"]),
                            max(int(parameters["guidance_interval"]), 1),
                        )
                    )
            if should_resample:
                energy = torch.zeros(denoised.shape[0], device=device, dtype=denoised.dtype)
                for potential, arguments, resampling_weight, _, _ in active_potentials:
                    if resampling_weight > 0:
                        for row_arguments, row_slice in zip(arguments, steering_slices, strict=True):
                            energy[row_slice] = energy[row_slice] + resampling_weight * potential._compute(
                                denoised[row_slice],
                                row_arguments,
                            )
                energy_traj = torch.cat((energy_traj, energy.unsqueeze(1)), dim=1)
                log_g = -energy if energy_traj.shape[1] == 1 else energy_traj[:, -2] - energy_traj[:, -1]
                if scaled_guidance_update is not None and noise_active[index]:
                    ll_difference = (
                        (noisy - coordinates) ** 2 - (noisy - coordinates + scaled_guidance_update) ** 2
                    ).sum(dim=(-1, -2)) / (2 * noise_var)
                else:
                    ll_difference = torch.zeros_like(energy)
                resample_weights = torch.softmax(
                    (ll_difference + feynman_kac_lambda * log_g).reshape(-1, num_particles),
                    dim=1,
                )

            if guidance_active and index < len(sigmas) - 2:
                guidance_update = torch.zeros_like(denoised)
                for guidance_step in range(num_guidance_steps):
                    energy_gradient = torch.zeros_like(denoised)
                    guided_coordinates = denoised + guidance_update
                    for potential, arguments, _, guidance_weight, interval in active_potentials:
                        if guidance_weight > 0 and guidance_step % interval == 0:
                            for row_arguments, row_slice in zip(arguments, steering_slices, strict=True):
                                energy_gradient[row_slice] = energy_gradient[
                                    row_slice
                                ] + guidance_weight * potential._compute_gradient(
                                    guided_coordinates[row_slice],
                                    row_arguments,
                                )
                    guidance_update = guidance_update - energy_gradient
                denoised = denoised + guidance_update
                scaled_guidance_update = guidance_update * -step_scale * (sigma_next - sigma_hat) / sigma_hat

            if should_resample:
                sample_count = num_particles if index < len(sigmas) - 2 else 1
                random_device = resample_weights.device if generator is None else generator.device
                resample_indices = (
                    torch.multinomial(
                        resample_weights.to(random_device),
                        sample_count,
                        replacement=True,
                        generator=generator,
                    ).to(device)
                    + num_particles * torch.arange(resample_weights.shape[0], device=device).unsqueeze(-1)
                ).flatten()
                coordinates = coordinates[resample_indices]
                noisy = noisy[resample_indices]
                expanded_atom_mask = expanded_atom_mask[resample_indices]
                denoised = denoised[resample_indices]
                energy_traj = energy_traj[resample_indices]
                if scaled_guidance_update is not None:
                    scaled_guidance_update = scaled_guidance_update[resample_indices]
                if token_representations is not None:
                    token_representations = token_representations[resample_indices]
                if token_a is not None:
                    token_a = token_a[resample_indices]
                if index == len(sigmas) - 2:
                    num_effective_samples = num_requested_samples
            if return_token_representations:
                output_token_feature_update = self.output_token_feature_update
                if output_token_feature_update is not None:
                    if token_representations is None:
                        token_representations = torch.zeros_like(cast(Tensor, token_a))
                    token_a = cast(Tensor, token_a)
                    sigma = sigma_hat.expand(token_a.shape[0]).to(device=token_a.device)
                    token_representations = output_token_feature_update(
                        noise_level=self.preconditioner.c_noise(sigma),
                        accumulated=token_representations,
                        next_representation=token_a,
                    )
                elif token_a is not None:
                    token_representations = token_a
            if self.align_reverse_diffusion:
                noisy = weighted_rigid_align(
                    source=noisy, target=denoised, weight=expanded_atom_mask, backend=self.backend
                )
            derivative = (noisy - denoised) / sigma_hat
            coordinates = noisy + step_scale * (sigma_next - sigma_hat) * derivative
        coordinates = coordinates.reshape(base_atom_mask.shape[0], num_requested_samples, *coordinates.shape[1:])
        if not return_token_representations:
            return coordinates
        token_representations = cast(Tensor, token_representations)
        return coordinates, token_representations.reshape(
            base_atom_mask.shape[0],
            num_requested_samples,
            *token_representations.shape[1:],
        )

    def _sample_ordinary(
        self,
        atom_mask: Tensor,
        *,
        num_sampling_steps: int | None,
        step_scale: float,
        num_samples: int,
        sample_chunk_size: int | None = None,
        return_token_representations: bool,
        conditioning: dict[str, object],
        generator: torch.Generator | None,
    ) -> Tensor | tuple[Tensor, Tensor]:
        r"""Run ordinary Boltz-1 reverse diffusion with an explicit sample axis."""
        single_trunk = cast(Tensor, conditioning["single_trunk"])
        device, dtype = single_trunk.device, single_trunk.dtype
        expanded_atom_mask = atom_mask.unsqueeze(-2)
        expanded_atom_mask = expanded_atom_mask.expand(
            *expanded_atom_mask.shape[:-2],
            num_samples,
            expanded_atom_mask.shape[-1],
        )
        coordinate_template = expanded_atom_mask.unsqueeze(-1).expand(
            *expanded_atom_mask.shape,
            3,
        )
        sampler = self.config.sampler
        sigmas = self.sample_schedule(num_sampling_steps, device=device, dtype=dtype)
        gammas = torch.where(sigmas > sampler.min_churn_noise_level, sampler.churn_rate, 0.0)
        sigma_hats = sigmas[:-1] * (1 + gammas[1:])
        noise_variances = sampler.noise_scale**2 * (sigma_hats**2 - sigmas[:-1] ** 2)

        coordinates = sigmas[0] * draw_normal_like(coordinate_template.to(dtype=dtype), generator)
        token_representations = None
        token_a = None
        for index in range(len(sigmas) - 1):
            sigma_hat = sigma_hats[index]
            random_device = device if generator is None else generator.device
            rotation = uniform_random_rotation(
                math.prod(coordinates.shape[:-2]),
                device=random_device,
                dtype=coordinates.dtype,
                generator=generator,
            ).to(device)
            rotation = rotation.reshape(*coordinates.shape[:-2], 3, 3)
            translation = draw_normal_like(torch.narrow(coordinates, -2, 0, 1), generator)
            coordinates = rotate_vectors(coordinates - coordinates.mean(-2, keepdim=True), rotation) + translation

            noise_var = noise_variances[index]
            noisy = coordinates + torch.sqrt(torch.clamp(noise_var, min=0.0)) * draw_normal_like(coordinates, generator)
            chunk_size = (
                num_samples if sample_chunk_size is None else min(num_samples, operator.index(sample_chunk_size))
            )
            denoised_chunks: list[Tensor] = []
            token_chunks: list[Tensor] = []
            for sample_start in range(0, num_samples, chunk_size):
                num_chunk_samples = min(chunk_size, num_samples - sample_start)
                chunk_noisy = noisy[..., sample_start : sample_start + num_chunk_samples, :, :]
                chunk_out = self.preconditioned_network_forward(
                    chunk_noisy,
                    sigma_hat,
                    atom_mask=atom_mask,
                    return_token_representations=return_token_representations,
                    **conditioning,
                )
                if return_token_representations:
                    d_chunk, t_chunk = cast(tuple[Tensor, Tensor], chunk_out)
                    denoised_chunks.append(d_chunk)
                    token_chunks.append(t_chunk)
                else:
                    denoised_chunks.append(cast(Tensor, chunk_out))
            denoised = denoised_chunks[0] if len(denoised_chunks) == 1 else torch.cat(denoised_chunks, dim=-3)
            if return_token_representations:
                token_a = (token_chunks[0] if len(token_chunks) == 1 else torch.cat(token_chunks, dim=-3)).detach()
                output_token_feature_update = self.output_token_feature_update
                if output_token_feature_update is not None:
                    if token_representations is None:
                        token_representations = torch.zeros_like(token_a)
                    sample_sigma = sigma_hat.expand(token_a.shape[0], token_a.shape[-3]).to(
                        device=token_a.device,
                    )
                    token_representations = output_token_feature_update(
                        noise_level=self.preconditioner.c_noise(sample_sigma),
                        accumulated=token_representations,
                        next_representation=token_a,
                    )
                else:
                    token_representations = token_a
            if self.align_reverse_diffusion:
                noisy = weighted_rigid_align(
                    source=noisy, target=denoised, weight=expanded_atom_mask, backend=self.backend
                )
            derivative = (noisy - denoised) / sigma_hat
            coordinates = noisy + step_scale * (sigmas[index + 1] - sigma_hat) * derivative
        return (coordinates, cast(Tensor, token_representations)) if return_token_representations else coordinates


class Boltz1OutputTokenFeatureUpdate(nn.Module):
    r"""Accumulate the diffusion-token representation across reverse-diffusion steps for confidence conditioning."""

    def __init__(self, *, token_size: int = 384, fourier_embedding_size: int = 256) -> None:
        super().__init__()
        hidden = 2 * token_size
        self.next_norm = LayerNorm(hidden)
        self.noise_embedding = FrozenFourierEmbedding(fourier_embedding_size)
        self.noise_norm = LayerNorm(fourier_embedding_size)
        self.transition = TripleProductConditionedTransition(hidden, hidden + fourier_embedding_size)

    def forward(self, *, noise_level: Tensor, accumulated: Tensor, next_representation: Tensor) -> Tensor:
        next_representation = self.next_norm(next_representation)
        fourier = self.noise_norm(self.noise_embedding(noise_level))
        fourier = next_representation[..., :1] * 0 + fourier.unsqueeze(-2)
        conditioning = torch.cat([accumulated, fourier], dim=-1)
        return accumulated + self.transition(next_representation, conditioning)


class Boltz1ConfidenceConditioning(nn.Module):
    r"""Condition confidence single and pair representations on sampled coordinates."""

    diffusion_single_norm: nn.Module | None
    diffusion_single_projection: nn.Linear | None
    pair_left_projection: nn.Linear | None
    pair_right_projection: nn.Linear | None
    single_to_pair_product_left: nn.Linear | None
    single_to_pair_product_right: nn.Linear | None
    single_to_pair_product_out: nn.Linear | None
    boundaries: Tensor
    distance_embedding: nn.Embedding

    def __init__(
        self,
        *,
        input_size: int,
        single_size: int,
        pair_size: int,
        num_distogram_bins: int,
        max_distance: float,
        add_single_to_pair_product: bool,
        use_single_diffusion: bool,
        normalize_inputs: bool = False,
        add_single_input_to_single: bool = False,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = backend
        if use_single_diffusion:
            self.diffusion_single_norm = LayerNorm(2 * single_size, backend=backend)
            self.diffusion_single_projection = nn.Linear(2 * single_size, single_size, bias=False)
        else:
            self.diffusion_single_norm = None
            self.diffusion_single_projection = None

        self.pair_size = pair_size
        self.product_size = 2 * pair_size if add_single_to_pair_product else 0
        self.single_input_size = single_size if add_single_input_to_single else 0
        self.pair_left_projection = None
        self.pair_right_projection = None
        self.single_to_pair_product_left = None
        self.single_to_pair_product_right = None
        self.input_projection: NormalizedFeatureProjection | None = None
        if normalize_inputs:
            self.input_projection = NormalizedFeatureProjection(
                input_size,
                2 * pair_size + self.product_size + self.single_input_size,
                feature_size=input_size - single_size,
            )
        else:
            self.pair_left_projection = nn.Linear(input_size, pair_size, bias=False)
            self.pair_right_projection = nn.Linear(input_size, pair_size, bias=False)
        if add_single_to_pair_product and not normalize_inputs:
            self.single_to_pair_product_left = nn.Linear(input_size, pair_size, bias=False)
            self.single_to_pair_product_right = nn.Linear(input_size, pair_size, bias=False)
        self.single_to_pair_product_out = (
            nn.Linear(pair_size, pair_size, bias=False) if add_single_to_pair_product else None
        )

        self.distance_embedding = nn.Embedding(num_distogram_bins, pair_size)
        # The boundaries follow from the configuration, so they are computed rather than stored.
        # A model built on the meta device still needs real boundaries, since loading never fills them.
        buffer_device = self.distance_embedding.weight.device
        if buffer_device.type == "meta":
            buffer_device = torch.device("cpu")
        self.register_buffer(
            "boundaries",
            torch.linspace(2.0, max_distance, num_distogram_bins - 1, device=buffer_device),
            persistent=False,
        )

    def forward(
        self,
        single_inputs: Tensor,
        single: Tensor,
        pair: Tensor,
        coordinates: Tensor,
        *,
        token_representative_atom_index: Tensor,
        token_mask: Tensor,
        single_diffusion: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        coordinates = _boltz1_coordinates(coordinates)
        num_samples = coordinates.shape[-3]
        pair_left, pair_right, product, single_input = self._project_inputs(single_inputs)
        single = insert_sample_axis(single, num_samples, dim=-3)
        if single_input is not None:
            single = single + single_input.unsqueeze(-3)
        if self.diffusion_single_projection is not None and self.diffusion_single_norm is not None:
            single = single + self.diffusion_single_projection(
                self.diffusion_single_norm(cast(Tensor, single_diffusion))
            )

        pair = insert_sample_axis(pair, num_samples, dim=-4)
        pair = pair + pair_left[..., None, :, None, :]
        pair = pair + pair_right[..., None, None, :, :]
        if product is not None and self.single_to_pair_product_out is not None:
            product_left, product_right = product
            pair_product = self.single_to_pair_product_out(product_left.unsqueeze(-2) * product_right.unsqueeze(-3))
            pair = pair + pair_product.unsqueeze(-4)

        representative_coordinates = gather_atoms_by_index(
            coordinates,
            insert_sample_axis(token_representative_atom_index, num_samples, dim=-2),
        )
        distances = pairwise_distance(representative_coordinates)
        distogram = (distances.unsqueeze(-1) > self.boundaries).sum(dim=-1).long()
        pair = pair + self.distance_embedding(distogram)

        pair_mask = insert_sample_axis(pair_mask_from_token_mask(token_mask, backend=self.backend), num_samples, dim=-3)
        single_inputs = insert_sample_axis(single_inputs, num_samples, dim=-3)
        return single_inputs, single, pair, distances, pair_mask

    def _project_inputs(
        self, single_inputs: Tensor
    ) -> tuple[Tensor, Tensor, tuple[Tensor, Tensor] | None, Tensor | None]:
        if self.input_projection is not None:
            left, right, product, single = self.input_projection(single_inputs).split(
                (self.pair_size, self.pair_size, self.product_size, self.single_input_size), dim=-1
            )
            product_pair = (
                (product[..., : self.pair_size], product[..., self.pair_size :]) if self.product_size else None
            )
            return left, right, product_pair, single if self.single_input_size else None

        product_pair = None
        if self.single_to_pair_product_left is not None and self.single_to_pair_product_right is not None:
            product_pair = self.single_to_pair_product_left(single_inputs), self.single_to_pair_product_right(
                single_inputs
            )
        return (
            cast(nn.Linear, self.pair_left_projection)(single_inputs),
            cast(nn.Linear, self.pair_right_projection)(single_inputs),
            product_pair,
            None,
        )


class Boltz1ConfidenceHead(nn.Module, ABC):
    r"""Predict confidence metrics for Boltz-1 structures."""

    conditioning: Boltz1ConfidenceConditioning
    output_head: TokenConfidenceOutputHead

    def forward(
        self,
        single_inputs: Tensor,
        single: Tensor,
        pair: Tensor,
        coordinates: Tensor,
        *,
        input: Boltz1Input,
        single_diffusion: Tensor | None = None,
        msa_max_depth: int | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[dict[str, Tensor], Tensor]:
        coordinates = _boltz1_coordinates(coordinates)
        single_inputs, single, pair = self._prepare_representations(
            single_inputs,
            single,
            pair,
            input=input,
        )
        single_inputs, single, pair, distances, pair_mask = self.conditioning(
            single_inputs,
            single,
            pair,
            coordinates,
            token_representative_atom_index=input.token_representative_atom_index,
            token_mask=input.token_mask,
            single_diffusion=single_diffusion,
        )
        single, pair = self._refine_representations(
            single,
            pair,
            single_inputs=single_inputs,
            input=input,
            pair_mask=pair_mask,
            msa_max_depth=msa_max_depth,
            generator=generator,
        )
        return self.output_head(single, pair), distances

    @abstractmethod
    def _prepare_representations(
        self,
        single_inputs: Tensor,
        single: Tensor,
        pair: Tensor,
        *,
        input: Boltz1Input,
    ) -> tuple[Tensor, Tensor, Tensor]: ...

    @abstractmethod
    def _refine_representations(
        self,
        single: Tensor,
        pair: Tensor,
        *,
        single_inputs: Tensor,
        input: Boltz1Input,
        pair_mask: Tensor,
        msa_max_depth: int | None,
        generator: torch.Generator | None,
    ) -> tuple[Tensor, Tensor]: ...


class Boltz1TrunkImitationConfidenceHead(Boltz1ConfidenceHead):
    r"""Rebuild and refine a confidence-specific copy of the Boltz-1 trunk representations."""

    def __init__(
        self,
        input_size: int,
        single_size: int = 384,
        pair_size: int = 128,
        atom_hidden_size: int = 128,
        atom_pair_hidden_size: int = 16,
        atom_feature_size: int = Boltz1Config.atom_features.size,
        num_query_atoms: int = 32,
        num_key_atoms: int = 128,
        num_atom_encoder_blocks: int = 3,
        num_atom_encoder_attention_heads: int = 4,
        num_blocks: int = 48,
        num_pair_attention_heads: int = 16,
        num_distogram_bins: int = 64,
        max_distance: float = 22.0,
        num_plddt_bins: int = 50,
        num_pae_bins: int = 64,
        num_pde_bins: int = 64,
        compute_pae: bool = True,
        add_single_to_pair_product: bool = True,
        use_single_diffusion: bool = True,
        ranking_plddt_weight: float = 4.0,
        ranking_ptm_weight: float = 1.0,
        use_atom_encoder: bool = True,
        use_msa: bool = True,
        msa_size: int = 64,
        use_paired_feature: bool = False,
        num_msa_blocks: int = 4,
        outer_product_hidden_size: int = 32,
        msa_dropout: float = 0.15,
        msa_pair_dropout: float = 0.25,
        pair_dropout: float = 0.25,
        update_single: bool = True,
        num_msa_attention_heads: int = 8,
        msa_attention_head_size: int = 32,
        msa_triangle_attention_head_size: int = 32,
        num_msa_triangle_attention_heads: int = 4,
        triangle_attention_head_size: int = 32,
        num_triangle_attention_heads: int = 4,
        max_relative_residue: int = Boltz1Config.max_relative_residue,
        max_relative_chain: int = Boltz1Config.max_relative_chain,
        checkpoint_group_size: int = 1,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.ranking_plddt_weight = ranking_plddt_weight
        self.ranking_ptm_weight = ranking_ptm_weight
        self.max_relative_residue = max_relative_residue
        self.max_relative_chain = max_relative_chain
        self.input_embeddings = Boltz1InputEmbeddings(
            single_size=single_size,
            atom_hidden_size=atom_hidden_size,
            atom_pair_hidden_size=atom_pair_hidden_size,
            atom_feature_size=atom_feature_size,
            num_query_atoms=num_query_atoms,
            num_key_atoms=num_key_atoms,
            num_atom_encoder_blocks=num_atom_encoder_blocks,
            num_atom_encoder_attention_heads=num_atom_encoder_attention_heads,
            use_atom_encoder=use_atom_encoder,
            backend=backend,
        )
        self.single_init_projection = nn.Linear(input_size, single_size, bias=False)
        self.pair_left_projection = nn.Linear(input_size, pair_size, bias=False)
        self.pair_right_projection = nn.Linear(input_size, pair_size, bias=False)
        self.relative_position_embedder = RelativePositionEmbedder(
            4 * max_relative_residue + 2 * max_relative_chain + 7, pair_size
        )
        self.token_bond_projection = nn.Linear(1, pair_size, bias=False)
        self.single_recycle_norm = LayerNorm(single_size, backend=backend)
        self.single_recycle_projection = nn.Linear(single_size, single_size, bias=False)
        self.pair_recycle_norm = LayerNorm(pair_size, backend=backend)
        self.pair_recycle_projection = nn.Linear(pair_size, pair_size, bias=False)
        nn.init.zeros_(self.single_recycle_projection.weight)
        nn.init.zeros_(self.pair_recycle_projection.weight)

        self.conditioning = Boltz1ConfidenceConditioning(
            input_size=input_size,
            single_size=single_size,
            pair_size=pair_size,
            num_distogram_bins=num_distogram_bins,
            max_distance=max_distance,
            add_single_to_pair_product=add_single_to_pair_product,
            use_single_diffusion=use_single_diffusion,
            backend=backend,
        )

        self.msa_trunk: Boltz1MsaTrunk | None = None
        if use_msa:
            self.msa_trunk = Boltz1MsaTrunk(
                single_size=input_size,
                pair_size=pair_size,
                msa_size=msa_size,
                num_blocks=num_msa_blocks,
                use_paired_feature=use_paired_feature,
                outer_product_hidden_size=outer_product_hidden_size,
                msa_dropout=msa_dropout,
                pair_dropout=msa_pair_dropout,
                num_msa_attention_heads=num_msa_attention_heads,
                msa_attention_head_size=msa_attention_head_size,
                triangle_attention_head_size=msa_triangle_attention_head_size,
                num_triangle_attention_heads=num_msa_triangle_attention_heads,
                backend=backend,
            )
        self.pairformer_stack: PairformerStack | None = None
        self.pair_update_stack: TrianglePairUpdateStack | None = None
        if update_single:
            self.pairformer_stack = PairformerStack(
                num_blocks=num_blocks,
                single_size=single_size,
                pair_size=pair_size,
                triangle_attention_head_size=triangle_attention_head_size,
                num_triangle_attention_heads=num_triangle_attention_heads,
                num_pair_attention_heads=num_pair_attention_heads,
                dropout=pair_dropout,
                checkpoint_group_size=checkpoint_group_size,
                block=LineDropoutPairformerBlock,
                backend=backend,
            )
        else:
            self.pair_update_stack = TrianglePairUpdateStack(
                num_blocks=num_blocks,
                pair_size=pair_size,
                triangle_attention_head_size=triangle_attention_head_size,
                num_triangle_attention_heads=num_triangle_attention_heads,
                dropout=pair_dropout,
                block=LineDropoutTrianglePairUpdateBlock,
                backend=backend,
            )
        self.final_single_norm = LayerNorm(single_size, backend=backend)
        self.final_pair_norm = LayerNorm(pair_size, backend=backend)
        self.output_head = TokenConfidenceOutputHead(
            single_size=single_size,
            pair_size=pair_size,
            num_plddt_bins=num_plddt_bins,
            num_pae_bins=num_pae_bins if compute_pae else None,
            num_pde_bins=num_pde_bins,
        )

    def _prepare_representations(
        self,
        single_inputs: Tensor,
        single: Tensor,
        pair: Tensor,
        *,
        input: Boltz1Input,
    ) -> tuple[Tensor, Tensor, Tensor]:
        single_inputs = self.input_embeddings(
            atom_features=input.atom_features,
            reference_positions=input.reference_positions,
            atom_mask=input.atom_mask,
            reference_space_id=input.reference_space_id,
            atom_to_token=input.atom_to_token,
            residue_type_features=input.residue_type_features,
            msa_profile=input.msa_profile,
            deletion_mean=input.deletion_mean,
            pocket_feature=input.pocket_feature,
        )
        single_init = self.single_init_projection(single_inputs)
        pair_init = self.pair_left_projection(single_inputs).unsqueeze(-2)
        pair_init = pair_init + self.pair_right_projection(single_inputs).unsqueeze(-3)
        relative_features = generate_relative_position_features(
            residue_index=input.residue_index,
            chain_index=input.chain_index,
            entity_index=input.entity_index,
            symmetry_index=input.symmetry_index,
            token_index=input.token_index,
            cyclic_period=input.cyclic_period,
            max_relative_residue=self.max_relative_residue,
            max_relative_chain=self.max_relative_chain,
            chain_gate="not_same_chain",
            dtype=single.dtype,
        )
        pair_init = pair_init + self.relative_position_embedder(relative_features)
        pair_init = pair_init + self.token_bond_projection(input.token_bonds.unsqueeze(-1).to(pair_init.dtype))
        single = single_init + self.single_recycle_projection(self.single_recycle_norm(single))
        pair = pair_init + self.pair_recycle_projection(self.pair_recycle_norm(pair))
        return single_inputs, single, pair

    def _refine_representations(
        self,
        single: Tensor,
        pair: Tensor,
        *,
        single_inputs: Tensor,
        input: Boltz1Input,
        pair_mask: Tensor,
        msa_max_depth: int | None,
        generator: torch.Generator | None,
    ) -> tuple[Tensor, Tensor]:
        if self.msa_trunk is not None and input.msa_tokens is not None:
            num_samples = single.shape[-3]
            pair = pair + cast(Boltz1MsaTrunk, self.msa_trunk)(
                pair,
                single_inputs,
                msa_tokens=insert_sample_axis(input.msa_tokens, num_samples, dim=-3),
                has_deletion=insert_sample_axis(cast(Tensor, input.has_deletion), num_samples, dim=-3),
                deletion_value=insert_sample_axis(cast(Tensor, input.deletion_value), num_samples, dim=-3),
                is_paired=insert_sample_axis(cast(Tensor, input.msa_paired), num_samples, dim=-3),
                msa_mask=insert_sample_axis(cast(Tensor, input.msa_mask), num_samples, dim=-3),
                token_mask=insert_sample_axis(input.token_mask, num_samples, dim=-2),
                pair_mask=pair_mask,
                msa_max_depth=msa_max_depth,
                generator=generator,
            )
        if self.pairformer_stack is not None:
            single, pair = self.pairformer_stack(single, pair, pair_mask=pair_mask)
        else:
            pair = cast(TrianglePairUpdateStack, self.pair_update_stack)(
                pair,
                pair_mask=pair_mask,
            )
        return self.final_single_norm(single), self.final_pair_norm(pair)


class Boltz1TrunkReuseConfidenceHead(Boltz1ConfidenceHead):
    r"""Normalize and refine the trunk representations supplied by the Boltz-1 model."""

    def __init__(
        self,
        input_size: int,
        single_size: int = 384,
        pair_size: int = 128,
        num_blocks: int = 48,
        num_pair_attention_heads: int = 16,
        triangle_attention_head_size: int = 32,
        num_triangle_attention_heads: int = 4,
        num_distogram_bins: int = 64,
        max_distance: float = 22.0,
        num_plddt_bins: int = 50,
        num_pae_bins: int = 64,
        num_pde_bins: int = 64,
        compute_pae: bool = True,
        add_single_to_pair_product: bool = True,
        add_single_input_to_single: bool = True,
        add_pair_input_to_pair: bool = True,
        use_single_diffusion: bool = True,
        ranking_plddt_weight: float = 4.0,
        ranking_ptm_weight: float = 1.0,
        pair_dropout: float = 0.25,
        update_single: bool = True,
        max_relative_residue: int = Boltz1Config.max_relative_residue,
        max_relative_chain: int = Boltz1Config.max_relative_chain,
        checkpoint_group_size: int = 1,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.ranking_plddt_weight = ranking_plddt_weight
        self.ranking_ptm_weight = ranking_ptm_weight
        self.max_relative_residue = max_relative_residue
        self.max_relative_chain = max_relative_chain
        self.single_norm: LayerNorm | None = None
        if update_single:
            self.single_norm = LayerNorm(single_size, backend=backend)
        self.pair_norm = LayerNorm(pair_size, backend=backend)
        self.relative_position_embedder: RelativePositionEmbedder | None = None
        self.token_bond_projection: nn.Linear | None = None
        if add_pair_input_to_pair:
            self.relative_position_embedder = RelativePositionEmbedder(
                4 * max_relative_residue + 2 * max_relative_chain + 7, pair_size
            )
            self.token_bond_projection = nn.Linear(1, pair_size, bias=False)

        self.conditioning = Boltz1ConfidenceConditioning(
            input_size=input_size,
            single_size=single_size,
            pair_size=pair_size,
            num_distogram_bins=num_distogram_bins,
            max_distance=max_distance,
            add_single_to_pair_product=add_single_to_pair_product,
            use_single_diffusion=use_single_diffusion,
            normalize_inputs=True,
            add_single_input_to_single=add_single_input_to_single,
            backend=backend,
        )

        self.pairformer_stack: PairformerStack | None = None
        self.pair_update_stack: TrianglePairUpdateStack | None = None
        if update_single:
            self.pairformer_stack = PairformerStack(
                num_blocks=num_blocks,
                single_size=single_size,
                pair_size=pair_size,
                triangle_attention_head_size=triangle_attention_head_size,
                num_triangle_attention_heads=num_triangle_attention_heads,
                num_pair_attention_heads=num_pair_attention_heads,
                dropout=pair_dropout,
                checkpoint_group_size=checkpoint_group_size,
                block=LineDropoutPairformerBlock,
                backend=backend,
            )
        else:
            self.pair_update_stack = TrianglePairUpdateStack(
                num_blocks=num_blocks,
                pair_size=pair_size,
                triangle_attention_head_size=triangle_attention_head_size,
                num_triangle_attention_heads=num_triangle_attention_heads,
                dropout=pair_dropout,
                block=LineDropoutTrianglePairUpdateBlock,
                backend=backend,
            )
        self.output_head = TokenConfidenceOutputHead(
            single_size=single_size,
            pair_size=pair_size,
            num_plddt_bins=num_plddt_bins,
            num_pae_bins=num_pae_bins if compute_pae else None,
            num_pde_bins=num_pde_bins,
        )

    def _prepare_representations(
        self,
        single_inputs: Tensor,
        single: Tensor,
        pair: Tensor,
        *,
        input: Boltz1Input,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if self.single_norm is not None:
            single = self.single_norm(single)
        pair = self.pair_norm(pair)
        if self.relative_position_embedder is not None and self.token_bond_projection is not None:
            relative_features = generate_relative_position_features(
                residue_index=input.residue_index,
                chain_index=input.chain_index,
                entity_index=input.entity_index,
                symmetry_index=input.symmetry_index,
                token_index=input.token_index,
                cyclic_period=input.cyclic_period,
                max_relative_residue=self.max_relative_residue,
                max_relative_chain=self.max_relative_chain,
                chain_gate="not_same_chain",
                dtype=pair.dtype,
            )
            pair = pair + self.relative_position_embedder(relative_features)
            pair = pair + self.token_bond_projection(input.token_bonds.unsqueeze(-1).to(pair.dtype))
        return single_inputs, single, pair

    def _refine_representations(
        self,
        single: Tensor,
        pair: Tensor,
        *,
        single_inputs: Tensor,
        input: Boltz1Input,
        pair_mask: Tensor,
        msa_max_depth: int | None,
        generator: torch.Generator | None,
    ) -> tuple[Tensor, Tensor]:
        if self.pairformer_stack is not None:
            return self.pairformer_stack(single, pair, pair_mask=pair_mask)
        pair = cast(TrianglePairUpdateStack, self.pair_update_stack)(
            pair,
            pair_mask=pair_mask,
        )
        return single, pair


class Boltz1ParameterSchedule:
    r"""Abstract base for a steering-parameter schedule evaluated over normalized sampling time."""

    def compute(self, time: float) -> float:
        raise NotImplementedError


class Boltz1ExponentialInterpolationSchedule(Boltz1ParameterSchedule):
    r"""Interpolate between ``start`` and ``end`` with an exponential curvature ``alpha`` (linear when ``alpha=0``)."""

    def __init__(self, *, start: float, end: float, alpha: float) -> None:
        self.start = start
        self.end = end
        self.alpha = alpha

    def compute(self, time: float) -> float:
        if self.alpha == 0:
            return self.start + (self.end - self.start) * time
        return self.start + (self.end - self.start) * (math.exp(self.alpha * time) - 1) / (math.exp(self.alpha) - 1)


class Boltz1PiecewiseStepSchedule(Boltz1ParameterSchedule):
    r"""Step schedule that returns the value for the first ``thresholds`` bracket containing ``time``."""

    def __init__(self, *, thresholds: list[float], values: list[float]) -> None:
        self.thresholds = thresholds
        self.values = values

    def compute(self, time: float) -> float:
        index = 0
        while index < len(self.thresholds) and time > self.thresholds[index]:
            index += 1
        return self.values[index]


class Boltz1Potential:
    r"""Base class for a Boltz-1x physical potential over predicted coordinates."""

    def __init__(
        self, parameters: Mapping[str, float | int | Boltz1ParameterSchedule], *, backend: str = "auto"
    ) -> None:
        self.backend = backend
        self.parameters = parameters

    def compute_parameters(self, time: float) -> dict[str, float | int]:
        return {
            name: value.compute(time) if isinstance(value, Boltz1ParameterSchedule) else value
            for name, value in self.parameters.items()
        }

    def compute(
        self, coordinates: Tensor, features: dict[str, Tensor], parameters: Mapping[str, float | int]
    ) -> Tensor:
        coordinates = _boltz1_coordinates(coordinates)
        return self._compute(coordinates, self.compute_args(features, parameters, dtype=coordinates.dtype))

    def compute_gradient(
        self,
        coordinates: Tensor,
        features: dict[str, Tensor],
        parameters: Mapping[str, float | int],
    ) -> Tensor:
        coordinates = _boltz1_coordinates(coordinates)
        return self._compute_gradient(coordinates, self.compute_args(features, parameters, dtype=coordinates.dtype))

    def compute_args(
        self,
        features: dict[str, Tensor],
        parameters: Mapping[str, float | int],
        *,
        dtype: torch.dtype | None = None,
    ) -> _Boltz1ResolvedPotential:
        return self._resolve_parameters(
            self._lower(features, 0),
            parameters,
            dtype=dtype,
        )

    def compute_function(
        self,
        value: Tensor,
        k: Tensor,
        lower_bounds: Tensor | None,
        upper_bounds: Tensor | None,
        *,
        compute_derivative: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        raise NotImplementedError

    def compute_variable(
        self, coordinates: Tensor, index: Tensor, *, compute_gradient: bool = False
    ) -> Tensor | tuple[Tensor, Tensor]:
        raise NotImplementedError

    def _compute(self, coordinates: Tensor, arguments: _Boltz1ResolvedPotential) -> Tensor:
        index, args, _ = arguments
        if index.shape[1] == 0:
            return torch.zeros(coordinates.shape[:-2], dtype=coordinates.dtype, device=coordinates.device)
        value = cast(Tensor, self.compute_variable(coordinates, index, compute_gradient=False))
        energy = cast(Tensor, self.compute_function(value, *args, compute_derivative=False))
        return energy.sum(dim=-1)

    def _compute_gradient(self, coordinates: Tensor, arguments: _Boltz1ResolvedPotential) -> Tensor:
        index, args, _ = arguments
        if index.shape[1] == 0:
            return torch.zeros_like(coordinates)
        value, grad_value = self.compute_variable(coordinates, index, compute_gradient=True)
        _, d_energy = self.compute_function(value, *args, compute_derivative=True)
        prod = d_energy.tile(grad_value.shape[-3]).unsqueeze(-1) * grad_value.flatten(start_dim=-3, end_dim=-2)
        return torch.zeros_like(coordinates).scatter_reduce(
            -2,
            index.flatten(start_dim=0, end_dim=1).unsqueeze(-1).expand((*coordinates.shape[:-2], -1, 3)),
            prod,
            "sum",
        )

    def _lower(self, features: dict[str, Tensor], batch_index: int) -> _Boltz1PotentialLowering:
        raise NotImplementedError

    def _resolve_parameters(
        self,
        lowering: _Boltz1PotentialLowering,
        parameters: Mapping[str, float | int],
        *,
        dtype: torch.dtype | None = None,
    ) -> _Boltz1ResolvedPotential:
        raise NotImplementedError

    def _cast_arguments(
        self,
        arguments: _Boltz1ResolvedPotential,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> _Boltz1ResolvedPotential:
        index, (k, lower_bounds, upper_bounds), com_args = arguments
        return (
            index,
            (
                k.to(device=device, dtype=dtype),
                None if lower_bounds is None else lower_bounds.to(device=device, dtype=dtype),
                None if upper_bounds is None else upper_bounds.to(device=device, dtype=dtype),
            ),
            com_args,
        )


class Boltz1FlatBottomPotential(Boltz1Potential):
    r"""Flat-bottom energy: zero inside ``[lower_bounds, upper_bounds]`` and linear with slope ``k`` outside."""

    def compute_function(
        self,
        value: Tensor,
        k: Tensor,
        lower_bounds: Tensor | None,
        upper_bounds: Tensor | None,
        *,
        compute_derivative: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        if lower_bounds is None:
            lower_bounds = torch.full_like(value, float("-inf"))
        if upper_bounds is None:
            upper_bounds = torch.full_like(value, float("inf"))
        lower_bounds = lower_bounds.to(device=value.device, dtype=value.dtype)
        upper_bounds = upper_bounds.to(device=value.device, dtype=value.dtype)
        k = k.to(device=value.device, dtype=value.dtype)
        energy = linear_flat_bottom_energy(value, k, lower_bounds, upper_bounds)
        if not compute_derivative:
            return energy
        return energy, linear_flat_bottom_derivative(value, k, lower_bounds, upper_bounds)


class Boltz1DistancePotential(Boltz1Potential):
    r"""Geometric quantity mixin computing pairwise atom distances from a 2-row index."""

    def compute_variable(
        self, coordinates: Tensor, index: Tensor, *, compute_gradient: bool = False
    ) -> Tensor | tuple[Tensor, Tensor]:
        coordinates = _boltz1_coordinates(coordinates)
        if not compute_gradient:
            return indexed_distance(coordinates, index)
        return indexed_distance_with_gradient(coordinates, index)


class Boltz1DihedralPotential(Boltz1Potential):
    r"""Geometric quantity mixin computing signed dihedral angles from a 4-row index."""

    def compute_variable(
        self, coordinates: Tensor, index: Tensor, *, compute_gradient: bool = False
    ) -> Tensor | tuple[Tensor, Tensor]:
        coordinates = _boltz1_coordinates(coordinates)
        if not compute_gradient:
            return indexed_signed_dihedral(coordinates, index, backend=self.backend)
        return indexed_signed_dihedral_with_gradient(coordinates, index, backend=self.backend)


class Boltz1AbsoluteDihedralPotential(Boltz1DihedralPotential):
    r"""Dihedral variant that returns the absolute angle, with the gradient sign flipped where the angle is negative."""

    def compute_variable(
        self, coordinates: Tensor, index: Tensor, *, compute_gradient: bool = False
    ) -> Tensor | tuple[Tensor, Tensor]:
        coordinates = _boltz1_coordinates(coordinates)
        if not compute_gradient:
            return torch.abs(cast(Tensor, super().compute_variable(coordinates, index, compute_gradient=False)))
        phi, grad = cast(tuple[Tensor, Tensor], super().compute_variable(coordinates, index, compute_gradient=True))
        grad = torch.where((phi < 0)[..., None, :, None], -grad, grad)
        return torch.abs(phi), grad


class Boltz1PoseBustersPotential(Boltz1DistancePotential, Boltz1FlatBottomPotential):
    r"""PoseBusters bond/angle/clash potential over molecular distance bounds."""

    def _lower(self, features: dict[str, Tensor], batch_index: int) -> _Boltz1PotentialLowering:
        pair_index = features["geometry_pair_index"][batch_index]
        available = features["atom_mask"][batch_index].bool()[pair_index].all(dim=0)
        pair_index = pair_index[:, available]
        lower_bounds = features["geometry_lower_bounds"][batch_index][available]
        upper_bounds = features["geometry_upper_bounds"][batch_index][available]
        bond_mask = features["geometry_bond_mask"][batch_index][available]
        angle_mask = features["geometry_angle_mask"][batch_index][available]
        pair_radii = _boltz1_pair_vdw_radii(features["reference_elements"][batch_index], pair_index)
        bond_cutoffs = 0.35 + pair_radii.mean(dim=0)
        return pair_index, (lower_bounds, upper_bounds, bond_mask, angle_mask, bond_cutoffs), None

    def _resolve_parameters(
        self,
        lowering: _Boltz1PotentialLowering,
        parameters: Mapping[str, float | int],
        *,
        dtype: torch.dtype | None = None,
    ) -> _Boltz1ResolvedPotential:
        pair_index, raw_arguments, com_args = lowering
        lower_bounds, upper_bounds, bond_mask, angle_mask, bond_cutoffs = raw_arguments
        if dtype is None:
            dtype = torch.promote_types(lower_bounds.dtype, torch.promote_types(upper_bounds.dtype, bond_cutoffs.dtype))
        lower_bounds = lower_bounds.to(dtype=dtype).clone()
        upper_bounds = upper_bounds.to(dtype=dtype).clone()
        bond_cutoffs = bond_cutoffs.to(dtype=dtype)
        bond_buffer = float(parameters["bond_buffer"])
        angle_buffer = float(parameters["angle_buffer"])
        clash_buffer = float(parameters["clash_buffer"])
        lower_bounds[bond_mask & ~angle_mask] *= 1.0 - bond_buffer
        upper_bounds[bond_mask & ~angle_mask] *= 1.0 + bond_buffer
        lower_bounds[~bond_mask & angle_mask] *= 1.0 - angle_buffer
        upper_bounds[~bond_mask & angle_mask] *= 1.0 + angle_buffer
        lower_bounds[bond_mask & angle_mask] *= 1.0 - min(bond_buffer, angle_buffer)
        upper_bounds[bond_mask & angle_mask] *= 1.0 + min(bond_buffer, angle_buffer)
        lower_bounds[~bond_mask & ~angle_mask] *= 1.0 - clash_buffer
        upper_bounds[~bond_mask & ~angle_mask] = float("inf")
        lower_bounds[~bond_mask] = torch.max(
            lower_bounds[~bond_mask],
            bond_cutoffs[~bond_mask],
        )
        upper_bounds[bond_mask] = torch.min(
            upper_bounds[bond_mask],
            bond_cutoffs[bond_mask],
        )
        return pair_index, (torch.ones_like(lower_bounds), lower_bounds, upper_bounds), com_args


class Boltz1ConnectionsPotential(Boltz1DistancePotential, Boltz1FlatBottomPotential):
    r"""Distance potential pulling cross-chain connected atom pairs within a fixed upper-bound buffer."""

    def _lower(self, features: dict[str, Tensor], batch_index: int) -> _Boltz1PotentialLowering:
        pair_index = features["connected_atom_index"][batch_index]
        return pair_index, (torch.ones(pair_index.shape[1], device=pair_index.device),), None

    def _resolve_parameters(
        self,
        lowering: _Boltz1PotentialLowering,
        parameters: Mapping[str, float | int],
        *,
        dtype: torch.dtype | None = None,
    ) -> _Boltz1ResolvedPotential:
        pair_index, (template,), com_args = lowering
        upper_bounds = template.to(dtype=dtype) * float(parameters["buffer"])
        return pair_index, (torch.ones_like(upper_bounds), None, upper_bounds), com_args


class Boltz1VdwOverlapPotential(Boltz1DistancePotential, Boltz1FlatBottomPotential):
    r"""Van-der-Waals clash potential penalizing non-bonded, cross-chain atom pairs closer than their summed radii."""

    def _lower(self, features: dict[str, Tensor], batch_index: int) -> _Boltz1PotentialLowering:
        atom_chain_index = features["chain_index"].gather(1, features["atom_to_token"])[batch_index]
        atom_mask = features["atom_mask"][batch_index].bool()
        num_chains = torch.bincount(atom_chain_index).shape[0]
        chain_sizes = torch.bincount(
            atom_chain_index[atom_mask],
            minlength=num_chains,
        )
        single_ion_mask = (chain_sizes > 1)[atom_chain_index]
        pair_index = torch.triu_indices(
            atom_chain_index.shape[0],
            atom_chain_index.shape[0],
            1,
            device=atom_chain_index.device,
        )
        pair_mask = atom_mask[pair_index].all(dim=0)
        pair_ion_mask = single_ion_mask[pair_index[0]] & single_ion_mask[pair_index[1]]
        connected_chain_index = features["connected_chain_index"][batch_index]
        connected_chain_matrix = torch.eye(
            num_chains,
            device=atom_chain_index.device,
            dtype=torch.bool,
        )
        if connected_chain_index.shape[1] > 0:
            connected_chain_matrix[connected_chain_index[0], connected_chain_index[1]] = True
            connected_chain_matrix[connected_chain_index[1], connected_chain_index[0]] = True
        connected_chain_mask = connected_chain_matrix[
            atom_chain_index[pair_index[0]],
            atom_chain_index[pair_index[1]],
        ]
        pair_index = pair_index[:, pair_mask & pair_ion_mask & ~connected_chain_mask]
        pair_radii = _boltz1_pair_vdw_radii(features["reference_elements"][batch_index], pair_index)
        unbuffered_bounds = pair_radii.sum(dim=0)
        return pair_index, (unbuffered_bounds,), None

    def _resolve_parameters(
        self,
        lowering: _Boltz1PotentialLowering,
        parameters: Mapping[str, float | int],
        *,
        dtype: torch.dtype | None = None,
    ) -> _Boltz1ResolvedPotential:
        pair_index, (unbuffered_bounds,), com_args = lowering
        lower_bounds = unbuffered_bounds.to(dtype=dtype) * (1.0 - float(parameters["buffer"]))
        return pair_index, (torch.ones_like(lower_bounds), lower_bounds, None), com_args


class Boltz1SymmetricChainComPotential(Boltz1DistancePotential, Boltz1FlatBottomPotential):
    r"""Distance potential separating arithmetic centers of same-entity symmetric chain pairs."""

    def _compute(self, coordinates: Tensor, arguments: _Boltz1ResolvedPotential) -> Tensor:
        pair_index, (slope, lower_bound, _), com_args = arguments
        atom_chain, atom_mask, num_chains = cast(tuple[Tensor, Tensor, int], com_args)
        return cast(
            Tensor,
            chain_center_separation(
                coordinates,
                atom_chain,
                atom_mask,
                num_chains,
                pair_index,
                cast(Tensor, lower_bound).to(coordinates),
                slope.to(coordinates),
                compute_gradient=False,
            ),
        )

    def _compute_gradient(self, coordinates: Tensor, arguments: _Boltz1ResolvedPotential) -> Tensor:
        pair_index, (slope, lower_bound, _), com_args = arguments
        atom_chain, atom_mask, num_chains = cast(tuple[Tensor, Tensor, int], com_args)
        _, gradient = chain_center_separation(
            coordinates,
            atom_chain,
            atom_mask,
            num_chains,
            pair_index,
            cast(Tensor, lower_bound).to(coordinates),
            slope.to(coordinates),
            compute_gradient=True,
        )
        return gradient

    def _lower(self, features: dict[str, Tensor], batch_index: int) -> _Boltz1PotentialLowering:
        atom_chain_index = features["chain_index"].gather(1, features["atom_to_token"])[batch_index]
        atom_mask = features["atom_mask"][batch_index].bool()
        pair_index = features["symmetric_chain_index"][batch_index]
        active_chains = torch.unique(atom_chain_index[atom_mask])
        pair_index = pair_index[:, torch.isin(pair_index, active_chains).all(dim=0)]
        num_chains = torch.bincount(atom_chain_index).shape[0]
        chain_sizes = torch.bincount(
            atom_chain_index[atom_mask],
            minlength=num_chains,
        )
        single_ion_mask = chain_sizes > 1
        pair_index = pair_index[:, single_ion_mask[pair_index[0]] & single_ion_mask[pair_index[1]]]
        lower_bounds = torch.ones(pair_index.shape[1], device=pair_index.device)
        return pair_index, (lower_bounds,), (atom_chain_index, atom_mask, num_chains)

    def _resolve_parameters(
        self,
        lowering: _Boltz1PotentialLowering,
        parameters: Mapping[str, float | int],
        *,
        dtype: torch.dtype | None = None,
    ) -> _Boltz1ResolvedPotential:
        pair_index, (template,), com_args = lowering
        lower_bounds = template.to(dtype=dtype) * float(parameters["buffer"])
        return pair_index, (torch.ones_like(lower_bounds), lower_bounds, None), com_args


class Boltz1StereobondPotential(Boltz1AbsoluteDihedralPotential, Boltz1FlatBottomPotential):
    r"""Absolute-dihedral potential enforcing E/Z stereo-bond orientations toward 0 or pi."""

    def _lower(self, features: dict[str, Tensor], batch_index: int) -> _Boltz1PotentialLowering:
        index = features["stereobond_index"][batch_index]
        orientation = features["stereobond_trans"][batch_index].bool()
        return index, (orientation,), None

    def _resolve_parameters(
        self,
        lowering: _Boltz1PotentialLowering,
        parameters: Mapping[str, float | int],
        *,
        dtype: torch.dtype | None = None,
    ) -> _Boltz1ResolvedPotential:
        index, (orientation,), com_args = lowering
        buffer = float(parameters["buffer"])
        lower_bounds = torch.zeros(orientation.shape, device=orientation.device, dtype=dtype)
        upper_bounds = torch.zeros(orientation.shape, device=orientation.device, dtype=dtype)
        lower_bounds[orientation] = torch.pi - buffer
        upper_bounds[orientation] = float("inf")
        lower_bounds[~orientation] = float("-inf")
        upper_bounds[~orientation] = buffer
        return index, (torch.ones_like(lower_bounds), lower_bounds, upper_bounds), com_args


class Boltz1ChiralAtomPotential(Boltz1DihedralPotential, Boltz1FlatBottomPotential):
    r"""Signed-dihedral potential enforcing chiral-center handedness by sign of the improper dihedral."""

    def _lower(self, features: dict[str, Tensor], batch_index: int) -> _Boltz1PotentialLowering:
        index = features["chiral_atom_index"][batch_index]
        orientation = features["chiral_atom_positive"][batch_index].bool()
        return index, (orientation,), None

    def _resolve_parameters(
        self,
        lowering: _Boltz1PotentialLowering,
        parameters: Mapping[str, float | int],
        *,
        dtype: torch.dtype | None = None,
    ) -> _Boltz1ResolvedPotential:
        index, (orientation,), com_args = lowering
        buffer = float(parameters["buffer"])
        lower_bounds = torch.zeros(orientation.shape, device=orientation.device, dtype=dtype)
        upper_bounds = torch.zeros(orientation.shape, device=orientation.device, dtype=dtype)
        lower_bounds[orientation] = buffer
        upper_bounds[orientation] = float("inf")
        lower_bounds[~orientation] = float("-inf")
        upper_bounds[~orientation] = -buffer
        return index, (torch.ones_like(lower_bounds), lower_bounds, upper_bounds), com_args


class Boltz1PlanarBondPotential(Boltz1AbsoluteDihedralPotential, Boltz1FlatBottomPotential):
    r"""Absolute-dihedral potential enforcing planarity around double bonds via improper dihedrals near zero."""

    def _lower(self, features: dict[str, Tensor], batch_index: int) -> _Boltz1PotentialLowering:
        double_bond_index = features["planar_bond_index"][batch_index].T
        improper_map = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 3]], device=double_bond_index.device).T
        improper_index = double_bond_index[:, improper_map].swapaxes(0, 1).flatten(start_dim=1)
        return improper_index, (), None

    def _resolve_parameters(
        self,
        lowering: _Boltz1PotentialLowering,
        parameters: Mapping[str, float | int],
        *,
        dtype: torch.dtype | None = None,
    ) -> _Boltz1ResolvedPotential:
        improper_index, _, com_args = lowering
        upper_bounds = torch.full(
            (improper_index.shape[1],),
            float(parameters["buffer"]),
            device=improper_index.device,
            dtype=dtype,
        )
        return improper_index, (torch.ones_like(upper_bounds), None, upper_bounds), com_args


def _boltz1_steering_features(input: Boltz1Input, *, atom_features: Tensor, element_slice: slice) -> dict[str, Tensor]:
    r"""
    Assemble the Boltz-1x steering feature dict consumed by the physical potentials.

    Args:
        input: The Boltz-1 input batch (source of the constraint index/mask tensors).
        atom_features: Atom features with shape ``(B, M, atom_feature_size)``.
        element_slice: Element channels in the atom features.

    Returns:
        Mapping from steering feature name to a device-placed tensor (empty tensors when a feature is absent).
    """
    device = atom_features.device
    return {
        "atom_to_token": input.atom_to_token.to(device=device),
        "chain_index": input.chain_index.to(device=device, dtype=torch.long),
        "atom_mask": input.atom_mask.to(device=device),
        "reference_elements": atom_features[..., element_slice].to(device=device),
        "geometry_pair_index": input.geometry_pair_index.to(device=device, dtype=torch.long),
        "geometry_bond_mask": input.geometry_bond_mask.to(device=device, dtype=torch.bool),
        "geometry_angle_mask": input.geometry_angle_mask.to(device=device, dtype=torch.bool),
        "geometry_upper_bounds": input.geometry_upper_bounds.to(device=device),
        "geometry_lower_bounds": input.geometry_lower_bounds.to(device=device),
        "chiral_atom_index": input.chiral_atom_index.to(device=device, dtype=torch.long),
        "chiral_atom_positive": input.chiral_atom_positive.to(device=device, dtype=torch.bool),
        "stereobond_index": input.stereobond_index.to(device=device, dtype=torch.long),
        "stereobond_trans": input.stereobond_trans.to(device=device, dtype=torch.bool),
        "planar_bond_index": input.planar_bond_index.to(device=device, dtype=torch.long),
        "connected_chain_index": input.connected_chain_index.to(device=device, dtype=torch.long),
        "connected_atom_index": input.connected_atom_index.to(device=device, dtype=torch.long),
        "symmetric_chain_index": input.symmetric_chain_index.to(device=device, dtype=torch.long),
    }


def _boltz1_potentials(physical_guidance: bool, *, backend: str = "auto") -> tuple[Boltz1Potential, ...]:
    r"""Instantiate the scheduled Boltz-1x physical potentials."""
    guidance_weight = 1.0 if physical_guidance else 0.0
    return (
        Boltz1SymmetricChainComPotential(
            {
                "guidance_interval": 4,
                "guidance_weight": 0.5 * guidance_weight,
                "resampling_weight": 0.5,
                "buffer": Boltz1ExponentialInterpolationSchedule(start=1.0, end=5.0, alpha=-2.0),
            },
            backend=backend,
        ),
        Boltz1VdwOverlapPotential(
            {
                "guidance_interval": 5,
                "guidance_weight": (
                    Boltz1PiecewiseStepSchedule(thresholds=[0.4], values=[0.125, 0.0]) if guidance_weight else 0.0
                ),
                "resampling_weight": Boltz1PiecewiseStepSchedule(thresholds=[0.6], values=[0.01, 0.0]),
                "buffer": 0.225,
            },
            backend=backend,
        ),
        Boltz1ConnectionsPotential(
            {
                "guidance_interval": 1,
                "guidance_weight": 0.15 * guidance_weight,
                "resampling_weight": 1.0,
                "buffer": 2.0,
            },
            backend=backend,
        ),
        Boltz1PoseBustersPotential(
            {
                "guidance_interval": 1,
                "guidance_weight": 0.01 * guidance_weight,
                "resampling_weight": 0.1,
                "bond_buffer": 0.125,
                "angle_buffer": 0.125,
                "clash_buffer": 0.10,
            },
            backend=backend,
        ),
        Boltz1ChiralAtomPotential(
            {
                "guidance_interval": 1,
                "guidance_weight": 0.10 * guidance_weight,
                "resampling_weight": 1.0,
                "buffer": 0.52360,
            },
            backend=backend,
        ),
        Boltz1StereobondPotential(
            {
                "guidance_interval": 1,
                "guidance_weight": 0.05 * guidance_weight,
                "resampling_weight": 1.0,
                "buffer": 0.52360,
            },
            backend=backend,
        ),
        Boltz1PlanarBondPotential(
            {
                "guidance_interval": 1,
                "guidance_weight": 0.05 * guidance_weight,
                "resampling_weight": 1.0,
                "buffer": 0.26180,
            },
            backend=backend,
        ),
    )


def _boltz1_pair_vdw_radii(reference_elements: Tensor, pair_index: Tensor) -> Tensor:
    r"""Read supported radii only for participating, exactly Z-encoded pair endpoints."""
    selected = reference_elements[pair_index]
    if not pair_index.numel():
        return selected.new_empty(pair_index.shape)
    valid = ((selected == 0) | (selected == 1)).all(dim=-1) & (selected.sum(dim=-1) == 1)
    if not bool(valid.all()):
        fail("value_invalid", RequestRef("reference_elements", "not exact atomic-number one-hot rows"))
    atomic_numbers = selected.argmax(dim=-1)
    if bool((atomic_numbers == 0).any()):
        fail("value_invalid", RequestRef("reference_elements", "atomic number 0"))
    radii = _vdw_radii(selected.device, dtype=selected.dtype)[atomic_numbers]
    if bool((radii <= 0).any()):
        fail("model_capacity", RequestRef("reference_elements", "no van-der-Waals radius"))
    return radii


def _vdw_radii(device: torch.device, *, dtype: torch.dtype | None = None) -> Tensor:
    r"""
    Build the per-element (atomic-number-indexed) van-der-Waals radius lookup table.

    Args:
        device: Device to allocate the table on.
        dtype: Optional floating-point dtype for the lookup table.

    Returns:
        A `[128]` float tensor indexed by atomic number (index 0 and unused entries are zero).
    """
    radii = torch.zeros(128, dtype=dtype, device=device)
    radii[1:119] = torch.tensor(_VDW_RADII, dtype=dtype, device=device)
    return radii


def _boltz1_confidence_scores(
    logits: dict[str, Tensor],
    *,
    distances: Tensor,
    input: Boltz1Input,
    predicted_distogram_logits: Tensor,
    coordinates: Tensor,
    ranking_plddt_weight: float,
    ranking_ptm_weight: float,
    backend: str = "auto",
) -> dict[str, Tensor]:
    r"""
    Derive Boltz-1 ranking metrics (complex/interface pLDDT, PDE, pTM/ipTM, confidence score) from the logits.

    Args:
        logits: The confidence logits dict from the confidence heads.
        distances: `[B, S, N, N]` representative-atom distances used for interface contact masks.
        input: The Boltz-1 input batch.
        predicted_distogram_logits: `[B, N, N, num_bins]` trunk distogram logits for contact probabilities.
        coordinates: `[B, S, M, 3]` sampled coordinates used for pTM frames.
        ranking_plddt_weight: Weight on complex pLDDT in the combined confidence score.
        ranking_ptm_weight: Weight on pTM/ipTM in the combined confidence score.
        backend: Operator provider.

    Returns:
        Mapping from score name to tensor (per-token metrics and per-sample complex/interface aggregates).
    """
    plddt = plddt_from_logits(logits["plddt_logits"])
    num_samples = coordinates.shape[-3]
    token_mask = insert_sample_axis(input.token_mask, num_samples, dim=-2).to(plddt)
    mean_plddt = weighted_mean(plddt, token_mask, backend=backend)

    molecule_type = _molecule_type_for_confidence(input, num_samples, plddt.device)
    is_ligand_token = (molecule_type == 3).to(plddt)
    chain_index = insert_sample_axis(input.chain_index, num_samples, dim=-2)
    is_different_chain = (chain_index.unsqueeze(-1) != chain_index.unsqueeze(-2)).to(plddt)
    iplddt_weight = interface_confidence_weights(distances, chain_index, is_ligand_token, token_mask)
    # A single-chain, ligand-free complex has an identically zero weight, so this is NaN by design: a monomer
    # has no interface and the interface pLDDT is undefined rather than zero.
    complex_iplddt = weighted_mean(plddt, iplddt_weight, backend=backend)

    pde = categorical_mean(logits["pde_logits"], end=32.0)
    predicted_distogram_probability = torch.softmax(
        insert_sample_axis(predicted_distogram_logits, num_samples, dim=-4),
        dim=-1,
    )
    contact_bins = min(20, predicted_distogram_probability.shape[-1])
    prob_contact = predicted_distogram_probability[..., :contact_bins].sum(dim=-1)
    token_index = insert_sample_axis(input.token_index, num_samples, dim=-2)
    same_token = (chain_index.unsqueeze(-1) == chain_index.unsqueeze(-2)) & (
        token_index.unsqueeze(-1) == token_index.unsqueeze(-2)
    )
    valid_pair = token_mask.bool().unsqueeze(-1) & token_mask.bool().unsqueeze(-2) & ~same_token
    token_pair_weight = prob_contact.masked_fill(~valid_pair, 0.0)
    complex_pde = weighted_mean(pde.flatten(-2), token_pair_weight.flatten(-2), backend=backend)
    interface_pair_weight = token_pair_weight.masked_fill(~is_different_chain.bool(), 0.0)
    complex_ipde = weighted_mean(pde.flatten(-2), interface_pair_weight.flatten(-2), backend=backend)

    scores = {
        "plddt": plddt,
        "pde": pde,
        "mean_plddt": mean_plddt,
        "complex_iplddt": complex_iplddt,
        "complex_pde": complex_pde,
        "complex_ipde": complex_ipde,
    }
    pae_logits = logits.get("pae_logits")
    if pae_logits is not None:
        pae = categorical_mean(pae_logits, end=32.0)
        frame_mask = _boltz1_coordinate_frames(coordinates, input=input)[1].to(pae_logits)
        pair_mask = frame_mask.unsqueeze(-1) * token_mask.unsqueeze(-2) * token_mask.unsqueeze(-1)
        interface_mask = pair_mask * is_different_chain.to(pae_logits)
        num_bins = pae_logits.shape[-1]
        bin_centers = (torch.arange(num_bins, device=pae_logits.device, dtype=pae_logits.dtype) + 0.5) * (
            32.0 / num_bins
        )
        num_residues = token_mask.sum(dim=-1, keepdim=True)
        tm_expected = tm_weight_from_pae(pae_logits, num_residues.unsqueeze(-1), bin_centers=bin_centers)
        is_ligand = (molecule_type == 3).to(pae_logits)
        is_protein = (molecule_type == 0).to(pae_logits)
        ligand_mask = interface_mask * (
            is_ligand.unsqueeze(-1) * is_protein.unsqueeze(-2) + is_protein.unsqueeze(-1) * is_ligand.unsqueeze(-2)
        )
        protein_mask = interface_mask * is_protein.unsqueeze(-1) * is_protein.unsqueeze(-2)
        chain_values = input.chain_index.values() if isinstance(input.chain_index, NestedTensor) else input.chain_index
        chain_indices = torch.unique(chain_values).tolist()
        chain_pair_iptm = chain_pair_tm_scores(
            tm_expected, chain_index, chain_indices, pair_weights=pair_mask, backend=backend
        )
        ptm_scores = {
            "ptm": predicted_tm_score(tm_expected, pair_weights=pair_mask, backend=backend),
            "iptm": predicted_tm_score(tm_expected, pair_weights=interface_mask, backend=backend),
            "ligand_iptm": predicted_tm_score(tm_expected, pair_weights=ligand_mask, backend=backend),
            "protein_iptm": predicted_tm_score(tm_expected, pair_weights=protein_mask, backend=backend),
            "chain_pair_iptm": chain_pair_iptm,
        }
        scores["pae"] = pae
        scores.update(ptm_scores)
        ptm_for_ranking = torch.where(
            torch.isclose(ptm_scores["iptm"], torch.zeros_like(ptm_scores["iptm"])),
            ptm_scores["ptm"],
            ptm_scores["iptm"],
        )
        scores["confidence_score"] = (
            ranking_plddt_weight * (mean_plddt / 100.0) + ranking_ptm_weight * ptm_for_ranking
        ) / (ranking_plddt_weight + ranking_ptm_weight)
    else:
        scores["confidence_score"] = mean_plddt / 100.0
    return scores


def _boltz1_coordinate_frames(
    coordinates: Tensor,
    *,
    input: Boltz1Input,
    atom_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    r"""
    Construct canonical polymer and coordinate-dependent nonpolymer frames.

    Args:
        coordinates: `[B, S, M, 3]` coordinate realizations.
        input: The Boltz-1 input batch.
        atom_mask: Optional realization-specific resolved-atom mask.

    Returns:
        Frame indices `[B, S, N, 3]` and valid-frame mask `[B, S, N]`.
    """
    num_samples = coordinates.shape[-3]
    frame_index = (
        insert_sample_axis(input.frame_atom_index, num_samples, dim=-3)
        .to(
            device=coordinates.device,
            dtype=torch.long,
        )
        .clone()
    )
    chain_index = input.chain_index
    molecule_type = input.molecule_type
    atom_to_token = input.atom_to_token.long()
    atom_chain_index = torch.gather(chain_index, dim=-1, index=atom_to_token)
    structural_atom_mask = input.atom_mask.bool()
    if atom_mask is None:
        atom_mask = insert_sample_axis(structural_atom_mask, num_samples, dim=-2)
    else:
        atom_mask = atom_mask.to(device=coordinates.device, dtype=torch.bool)

    for batch_index in range(input.token_mask.shape[0]):
        ligand_chains = torch.unique(
            chain_index[batch_index][input.token_mask[batch_index].bool() & (molecule_type[batch_index] == 3)]
        ).tolist()
        for chain in ligand_chains:
            chain_tokens = torch.nonzero(
                input.token_mask[batch_index].bool()
                & (molecule_type[batch_index] == 3)
                & (chain_index[batch_index] == chain),
                as_tuple=False,
            ).flatten()
            chain_atoms = torch.nonzero(
                structural_atom_mask[batch_index] & (atom_chain_index[batch_index] == chain),
                as_tuple=False,
            ).flatten()
            if len(chain_atoms) < 3:
                continue
            centers = input.token_center_atom_index[batch_index, chain_tokens].to(
                device=coordinates.device, dtype=torch.long
            )
            center_coords = coordinates[batch_index][..., centers, :]
            chain_coords = coordinates[batch_index][..., chain_atoms, :]
            distances = pairwise_distance(center_coords, chain_coords)
            center_resolved = atom_mask[batch_index][..., centers]
            chain_resolved = atom_mask[batch_index][..., chain_atoms]
            valid_pair = (center_resolved.unsqueeze(-1) & chain_resolved.unsqueeze(-2)) & (
                centers.unsqueeze(-1) != chain_atoms.unsqueeze(-2)
            )
            nearest = distances.masked_fill(~valid_pair, torch.inf).argsort(dim=-1)[..., :2]
            batch_frame_index = frame_index[batch_index]
            centers_expanded = centers.expand(batch_frame_index.shape[:-2] + centers.shape)
            batch_frame_index[..., chain_tokens, :] = torch.stack(
                (chain_atoms[nearest[..., 0]], centers_expanded, chain_atoms[nearest[..., 1]]), dim=-1
            )

    flat_index = frame_index.flatten(-2, -1)
    frames = gather_atoms_by_index(coordinates, flat_index).unflatten(-2, (-1, 3))
    frame_resolved = torch.gather(atom_mask, dim=-1, index=flat_index).unflatten(-1, (-1, 3)).all(dim=-1)
    center_index = insert_sample_axis(input.token_center_atom_index, num_samples, dim=-2).to(
        device=coordinates.device,
        dtype=torch.long,
    )
    center_resolved = torch.gather(atom_mask, dim=-1, index=center_index)
    first = frames[..., 1, :] - frames[..., 0, :]
    second = frames[..., 1, :] - frames[..., 2, :]
    first_norm = torch.linalg.norm(first, dim=-1)
    second_norm = torch.linalg.norm(second, dim=-1)
    first_direction = first / (first_norm.unsqueeze(-1) + 1e-6)
    second_direction = second / (second_norm.unsqueeze(-1) + 1e-6)
    cosine = (first_direction * second_direction).sum(dim=-1)
    valid_geometry = (
        (cosine.abs() < 0.9063)
        & (first_norm > 1e-2)
        & (second_norm > 1e-2)
        & frame_resolved
        & center_resolved
        & insert_sample_axis(input.token_mask, num_samples, dim=-2).to(
            device=coordinates.device,
            dtype=torch.bool,
        )
    )
    return frame_index, valid_geometry


def _molecule_type_for_confidence(input: Boltz1Input, num_samples: int, device: torch.device) -> Tensor:
    r"""
    Add the confidence sample axis to the per-token molecule type classification.

    Args:
        input: The Boltz-1 input batch.
        num_samples: Number of samples per input.
        device: Target device.

    Returns:
        A `[B, S, N]` long tensor of molecule types.
    """
    return insert_sample_axis(input.molecule_type, num_samples, dim=-2).to(device=device, dtype=torch.long)


def _gather_boltz1_structure_target(
    target: Boltz1StructureTarget,
    input: Boltz1Input,
) -> tuple[Tensor, Tensor]:
    r"""Gather canonical truth onto the model atom axis."""
    return gather_model_coordinates(
        target.coordinates, target.coordinate_mask, input.atom_index, input.atom_mask.to(torch.bool)
    )


def _lower_feature_carrier(values: Tensor, available: Tensor | None, *, dtype: torch.dtype) -> Tensor:
    r"""Mask unavailable entries and lower integer or Boolean feature carriers without float64 promotion."""
    if values.is_complex():
        return values
    masked = values if available is None else torch.where(available, values, 0)
    if masked.is_floating_point():
        return masked
    carrier_dtype = (
        dtype if masked.dtype in (torch.bool, torch.uint8, torch.int8) else torch.promote_types(dtype, torch.float32)
    )
    return masked.to(dtype=carrier_dtype)


def _normalize_boltz1_input(input: Boltz1Input, *, dtype: torch.dtype) -> Boltz1Input:
    r"""
    Return finite Boltz features; references are complete model conformers.
    Reference completeness is processor admission, not source observation
    completeness. Valid model slots and observed training targets remain distinct.
    """
    with batch_model_validation():
        result = cast(Boltz1Input, cast(TensorClass, input).clone(recurse=False))
        atom_mask = input.atom_mask.to(torch.bool)
        token_mask = input.token_mask.to(torch.bool)
        result.reference_positions = project_model_coordinates(
            input.reference_positions, atom_mask, dtype=dtype, feature="Boltz1 reference positions"
        )
        for name, mask in (
            ("atom_features", atom_mask[..., None]),
            ("residue_type_features", token_mask[..., None]),
            ("msa_profile", token_mask[..., None]),
            ("deletion_mean", token_mask),
            ("token_bonds", token_mask[..., :, None] & token_mask[..., None, :]),
            ("pocket_feature", token_mask[..., None]),
        ):
            values = getattr(input, name)
            if values is not None:
                setattr(result, name, project_model_features(values, mask, dtype=dtype, feature=f"Boltz1 {name}"))
        if input.msa_tokens is not None:
            msa_available = token_mask.unsqueeze(-2) & torch.ones_like(input.msa_tokens, dtype=torch.bool)
            if input.msa_mask is not None:
                msa_available = msa_available & input.msa_mask.bool()
            result.msa_mask = msa_available
            result.msa_tokens = project_model_categories(
                input.msa_tokens, msa_available, num_classes=len(TOKENS), feature="Boltz1 MSA tokens"
            )
            for name in ("has_deletion", "deletion_value", "msa_paired"):
                values = getattr(input, name)
                if values is not None:
                    values = _lower_feature_carrier(values, msa_available, dtype=dtype)
                    setattr(
                        result,
                        name,
                        project_model_features(values, msa_available, dtype=dtype, feature=f"Boltz1 {name}"),
                    )
        return result


def _boltz1_coordinates(coordinates: Tensor, *, dtype: torch.dtype | None = None) -> Tensor:
    r"""Project a complete model-state coordinate field at a public boundary."""
    if coordinates.dim() == 0 or coordinates.shape[-1] != 3:
        fail("value_invalid", RequestRef("coordinates", str(tuple(coordinates.shape))))
    return project_model_coordinates(
        coordinates,
        torch.ones_like(coordinates[..., 0], dtype=torch.bool),
        dtype=dtype,
        feature="Boltz1 model-state coordinates",
    )


@dataclass(frozen=True)
class Boltz1Pocket:
    r"""
    Define pocket conditioning for Boltz-1.

    The encoding admits a single binder chain and an explicitly declared
    contact-residue list; the 6 A cutoff is the training-time contact definition and
    is not recomputed at fold time. Training-only sampling controls are not
    representable.

    Attributes:
        binder: The ``instance_id`` of the single binder chain.
        pocket: `ComponentRef` values naming the pocket contact residues.
    """

    binder: str
    pocket: tuple[ComponentRef, ...] = ()


class Boltz1PocketClass(IntEnum):
    r"""Columns of the Boltz-1 pocket one-hot features."""

    UNSPECIFIED = 0
    UNSELECTED = 1
    POCKET = 2
    BINDER = 3


class Boltz1TrunkOutput(NamedTuple):
    r"""Named representations returned by the Boltz-1 recycling trunk."""

    single_inputs: Tensor
    single: Tensor
    pair: Tensor
    distogram_logits: Tensor
    relative_position_encoding: Tensor


@tensorclass
class Boltz1StructureTarget:
    r"""
    Canonical structure truth for Boltz-1 training.

    ``B`` is batch size and ``A_system`` is the number of canonical system atoms.

    Local symmetry groups refer to the model atom axis.

    Attributes:
        coordinates: Canonical atom coordinates with shape ``(B, A_system, 3)`` in angstroms.
        coordinate_mask: Resolved-coordinate mask with shape ``(B, A_system)``.
        chain_span: Half-open canonical chain spans with shape ``(B, C, 2)``.
        chain_equivalence_index: Actual physical-evidence equivalence ids with
            shape ``(B, C)``.
        symmetry_atom_index: Current-axis atoms in each local symmetry
            group with shape ``(B, G, W)`` and ``-1`` padding.
        symmetry_permutation: Complete local permutations with shape
            ``(B, G, P, W)`` and ``-1`` padding.
    """

    coordinates: Tensor
    coordinate_mask: Tensor
    chain_span: Tensor
    chain_equivalence_index: Tensor
    symmetry_atom_index: Tensor = field(metadata={"ragged_dims": (0, 1)})
    symmetry_permutation: Tensor = field(metadata={"ragged_dims": (0, 1, 2)})


@tensorclass
class Boltz1Input:
    r"""
    Input tensors for Boltz-1.

    The atom axis follows the prepared slot map. Prepared inputs use an empty tensorclass batch size.

    ``B`` is batch size, ``N`` token count, ``A`` atom count, and ``M`` MSA depth.

    Attributes:
        token_mask: Valid-token mask with shape ``(B, N)``.
        residue_index: Chain-local residue indices with shape ``(B, N)``.
        chain_index: Molecular-instance indices with shape ``(B, N)``.
        entity_index: Molecular-entity indices with shape ``(B, N)``.
        symmetry_index: Copy indices within each entity with shape ``(B, N)``.
        token_index: Token indices in the prepared layout with shape ``(B, N)``.
        atom_features: Reference atom features with shape ``(B, A, C_atom)``.
        atom_to_token: Token index for each atom with shape ``(B, A)``.
        atom_mask: Valid-atom mask with shape ``(B, A)``.
        reference_positions: Reference conformer coordinates with shape ``(B, A, 3)`` in angstroms.
        reference_space_id: Reference conformer group IDs with shape ``(B, A)``.
        atom_token_index: Atom indices within each token with shape ``(B, A)``.
        token_center_atom_index: Center atom index for each token with shape ``(B, N)``.
        token_representative_atom_index: Representative atom index for each token with shape ``(B, N)``.
        residue_type_features: Residue one-hot features with shape ``(B, N, len(TOKENS))``.
        msa_profile: Canonical MSA profile with shape ``(B, N, len(TOKENS))``.
        deletion_mean: Mean MSA deletion value for each token with shape ``(B, N)``.
        token_bonds: Token-level bond adjacency with shape ``(B, N, N)``.
        molecule_type: Molecular category IDs with shape ``(B, N)``.
        geometry_pair_index: Atom-pair indices for molecular distance bounds with shape ``(B, 2, P)``.
        geometry_bond_mask: Mask of directly bonded geometry pairs with shape ``(B, P)``.
        geometry_angle_mask: Mask of two-bond angle endpoint pairs with shape ``(B, P)``.
        geometry_upper_bounds: Upper distance bounds with shape ``(B, P)`` in angstroms.
        geometry_lower_bounds: Lower distance bounds with shape ``(B, P)`` in angstroms.
        chiral_atom_index: Chiral-center improper-dihedral atom indices with shape ``(B, 4, C)``.
        chiral_atom_positive: Positive-dihedral flag for each chiral-center constraint with shape ``(B, C)``.
        stereobond_index: Stereo-bond dihedral atom indices with shape ``(B, 4, S)``.
        stereobond_trans: Trans flag for each declared control-atom tuple with shape ``(B, S)``.
        planar_bond_index: Planar double-bond atom indices with shape ``(B, 6, D)``.
        connected_chain_index: Covalently joined chain pairs with shape ``(B, 2, K)``.
        connected_atom_index: Covalently joined atom pairs with shape ``(B, 2, K)``.
        symmetric_chain_index: Same-entity chain-copy pairs with shape ``(B, 2, Q)``.
        frame_atom_index: Reference-frame atom indices with shape ``(B, N, 3)``.
        atom_index: Canonical atom index for each model atom with shape ``(B, A)`` and ``-1`` padding.
        cyclic_period: Optional cyclic periods for relative positions with shape ``(B, N)``.
        msa_tokens: Optional canonical MSA classes with shape ``(B, M, N)``.
        has_deletion: Optional MSA deletion-presence flags with shape ``(B, M, N)``.
        deletion_value: Optional MSA deletion values with shape ``(B, M, N)``.
        msa_paired: Optional MSA pairing flags with shape ``(B, M, N)``.
        msa_mask: Optional MSA validity mask with shape ``(B, M, N)``.
        pocket_feature: Optional one-hot pocket features with shape ``(B, N, 4)``. The classes are
            ``UNSPECIFIED``, ``UNSELECTED``, ``POCKET``, and ``BINDER``. ``None`` uses ``UNSPECIFIED`` for all tokens.
    """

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
    token_center_atom_index: Tensor
    token_representative_atom_index: Tensor
    residue_type_features: Tensor
    msa_profile: Tensor
    deletion_mean: Tensor
    token_bonds: Tensor = field(metadata={"ragged_dims": (0, 1)})
    molecule_type: Tensor
    geometry_pair_index: Tensor = field(metadata={"ragged_dims": (1,)})
    geometry_bond_mask: Tensor
    geometry_angle_mask: Tensor
    geometry_upper_bounds: Tensor
    geometry_lower_bounds: Tensor
    chiral_atom_index: Tensor = field(metadata={"ragged_dims": (1,)})
    chiral_atom_positive: Tensor
    stereobond_index: Tensor = field(metadata={"ragged_dims": (1,)})
    stereobond_trans: Tensor
    planar_bond_index: Tensor = field(metadata={"ragged_dims": (1,)})
    connected_chain_index: Tensor = field(metadata={"ragged_dims": (1,)})
    connected_atom_index: Tensor = field(metadata={"ragged_dims": (1,)})
    symmetric_chain_index: Tensor = field(metadata={"ragged_dims": (1,)})
    frame_atom_index: Tensor
    atom_index: Tensor
    cyclic_period: Tensor | None = None
    msa_tokens: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    has_deletion: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    deletion_value: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    msa_paired: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    msa_mask: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    pocket_feature: Tensor | None = None


class Boltz1Representations(TensorCollection):
    r"""
    Raw Boltz-1 trunk representations surfaced by ``Boltz1Model.representations``.

    Attributes:
        single: Trunk single representation with shape ``(B, N, C_single)``.
        pair: Trunk pair representation with shape ``(B, N, N, C_pair)``.
    """

    single: Tensor
    pair: Tensor


class Boltz1ConfidenceOutput(TensorCollection):
    r"""
    Raw Boltz-1 confidence predictions and derived values.

    Attributes:
        single: Trunk single representation with shape ``(B, N, single_size)``.
        pair: Trunk pair representation with shape ``(B, N, N, pair_size)``.
        coordinates: Sampled atom coordinates with shape ``(B, S, A, 3)`` in angstroms.
        distogram_logits: Detached token-pair distance logits with shape ``(B, N, N, D)``.
        plddt_logits: Per-token confidence logits with shape ``(B, S, N, D_plddt)``.
        pde_logits: Token-pair distance-error logits with shape ``(B, S, N, N, D_pde)``.
        resolved_logits: Per-token logits in ``[unresolved, resolved]`` order
            with shape ``(B, S, N, 2)``.
        plddt: Expected pLDDT values on the ``0--100`` scale with shape ``(B, S, N)``.
        pde: Expected PDE in angstroms with shape ``(B, S, N, N)``.
        mean_plddt: Mean complex pLDDT with shape ``(B, S)``.
        complex_iplddt: Interface-weighted pLDDT with shape ``(B, S)``.
        complex_pde: Distogram-contact-weighted PDE with shape ``(B, S)``.
        complex_ipde: Interface distogram-contact-weighted PDE with shape
            ``(B, S)``.
        confidence_score: Ranking confidence with shape ``(B, S)``.
        pae_logits: Optional token-pair aligned-error logits with shape ``(B, S, N, N, D_pae)``.
        pae: Optional expected PAE in angstroms with shape ``(B, S, N, N)``.
        ptm: Optional predicted TM score with shape ``(B, S)``.
        iptm: Optional interface predicted TM score with shape ``(B, S)``.
        ligand_iptm: Optional protein-ligand predicted TM score with shape
            ``(B, S)``.
        protein_iptm: Optional protein-protein predicted TM score with shape
            ``(B, S)``.
        chain_pair_iptm: Optional ordered chain-pair predicted TM scores with
            shape ``(B, S, C, C)`` in sorted unique modeled canonical chain-ID order.
    """

    single: Tensor
    pair: Tensor
    coordinates: Tensor
    distogram_logits: Tensor
    plddt_logits: Tensor
    pde_logits: Tensor
    resolved_logits: Tensor
    plddt: Tensor
    pde: Tensor
    mean_plddt: Tensor
    complex_iplddt: Tensor
    complex_pde: Tensor
    complex_ipde: Tensor
    confidence_score: Tensor
    pae_logits: OptionalTensor
    pae: OptionalTensor
    ptm: OptionalTensor
    iptm: OptionalTensor
    ligand_iptm: OptionalTensor
    protein_iptm: OptionalTensor
    chain_pair_iptm: OptionalTensor


class Boltz1SamplingOutput(TensorCollection):
    r"""
    Predictions from one Boltz-1 reverse-diffusion sampling call.

    Attributes:
        single: Trunk single representation with shape ``(B, N, single_size)``.
        pair: Trunk pair representation with shape ``(B, N, N, pair_size)``.
        coordinates: Sampled atom coordinates with shape ``(B, S, A, 3)`` in
            angstroms.
        distogram_logits: Detached token-pair distance logits with shape ``(B, N, N, D)``.
        plddt_logits: Optional per-token confidence logits with shape ``(B, S, N, D_plddt)``.
        pde_logits: Optional token-pair distance-error logits with shape ``(B, S, N, N, D_pde)``.
        resolved_logits: Optional per-token logits in ``[unresolved, resolved]`` order
            with shape ``(B, S, N, 2)``.
        plddt: Optional expected pLDDT values on the ``0--100`` scale with shape ``(B, S, N)``.
        pde: Optional expected PDE in angstroms with shape ``(B, S, N, N)``.
        mean_plddt: Optional mean complex pLDDT with shape ``(B, S)``.
        complex_iplddt: Optional interface-weighted pLDDT with shape ``(B, S)``.
        complex_pde: Optional distogram-contact-weighted PDE with shape ``(B, S)``.
        complex_ipde: Optional interface distogram-contact-weighted PDE with shape
            ``(B, S)``.
        confidence_score: Optional ranking confidence with shape ``(B, S)``.
        pae_logits: Optional token-pair aligned-error logits with shape ``(B, S, N, N, D_pae)``.
        pae: Optional expected PAE in angstroms with shape ``(B, S, N, N)``.
        ptm: Optional predicted TM score with shape ``(B, S)``.
        iptm: Optional interface predicted TM score with shape ``(B, S)``.
        ligand_iptm: Optional protein-ligand predicted TM score with shape
            ``(B, S)``.
        protein_iptm: Optional protein-protein predicted TM score with shape
            ``(B, S)``.
        chain_pair_iptm: Optional ordered chain-pair predicted TM scores with
            shape ``(B, S, C, C)`` in sorted unique modeled canonical chain-ID order.
    """

    single: Tensor
    pair: Tensor
    coordinates: Tensor
    distogram_logits: Tensor
    plddt_logits: OptionalTensor
    pde_logits: OptionalTensor
    resolved_logits: OptionalTensor
    plddt: OptionalTensor
    pde: OptionalTensor
    mean_plddt: OptionalTensor
    complex_iplddt: OptionalTensor
    complex_pde: OptionalTensor
    complex_ipde: OptionalTensor
    confidence_score: OptionalTensor
    pae_logits: OptionalTensor
    pae: OptionalTensor
    ptm: OptionalTensor
    iptm: OptionalTensor
    ligand_iptm: OptionalTensor
    protein_iptm: OptionalTensor
    chain_pair_iptm: OptionalTensor


class Boltz1Output(TensorCollection):
    r"""
    Predictions from one Boltz-1 training denoising pass.

    Attributes:
        single: Trunk single representation with shape ``(B, N, single_size)``.
        pair: Trunk pair representation with shape ``(B, N, N, pair_size)``.
        coordinates: Denoised atom coordinates with shape ``(B, S, A, 3)`` in
            angstroms.
        distogram_logits: Token-pair distance logits with shape ``(B, N, N, D)``.
        augmented_target_coordinates: Training targets after rigid augmentation,
            with shape ``(B, S, A, 3)`` in angstroms.
        noise_level: Training noise standard deviations with shape ``(B, S)`` in
            angstroms.
    """

    single: Tensor
    pair: Tensor
    coordinates: Tensor
    distogram_logits: Tensor
    augmented_target_coordinates: Tensor
    noise_level: Tensor
