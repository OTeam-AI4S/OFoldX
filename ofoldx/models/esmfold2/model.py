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

r"""PyTorch ESMFold2 model."""

from __future__ import annotations

import math
import operator
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import field
from types import EllipsisType
from typing import Any, NamedTuple, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate import init_empty_weights
from danling.tensors import NestedTensor
from multimolecule import EsmCConfig, EsmCForMaskedLM, EsmCModel
from tensordict import tensorclass
from torch import Tensor

from ...data.tokenization import TOKEN_INDEX, TOKENS
from ...errors import RequestRef, fail
from ...functions import banded_pair_mask, weighted_mean
from ...functions.attention import projected_attention
from ...functions.batch import flatten_batch, repeat_batch, unflatten_batch
from ...functions.diffusion.sampling import draw_normal, draw_normal_like
from ...functions.diffusion.schedule import karras_noise_schedule
from ...functions.embedding.position import generate_relative_position_features
from ...functions.geometry import quaternion_to_rotation, rotate_vectors, weighted_rigid_align
from ...functions.msa import categorical_msa_projection
from ...metrics import (
    categorical_mean,
    chain_pair_mean_tm_scores,
    chain_pair_tm_scores,
    interface_confidence_weights,
    plddt_from_logits,
    predicted_tm_score,
    tm_weight_from_pae,
)
from ...modules.adaptive_norm import AdaptiveLayerNorm
from ...modules.atom import AtomToTokenMean, TokenToAtomBroadcast
from ...modules.attention import GatedMultiheadAttentionProjection, MultiheadAttention
from ...modules.diffusion.conditioning import condition_pair
from ...modules.diffusion.edm import EdmPreconditioner
from ...modules.diffusion.sampling import CoordinateEdmSampler
from ...modules.diffusion.types import StepDenoiseFn
from ...modules.embedding.fourier import FrozenFourierEmbedding
from ...modules.embedding.normalized import NormalizedFeatureProjection
from ...modules.embedding.position import RelativePositionEmbedder
from ...modules.feedforward import FeedForward, SwiGluFeedForward
from ...modules.head import DistogramHead
from ...modules.msa import MsaPairWeightedAveraging, OuterProductMean, PostProjectionOuterProductMean
from ...modules.normalization import LayerNorm
from ...modules.pair import TriangleMultiplication
from ...modules.transformer import conditioned_transformer_block
from ...modules.transition import ConditionedTransition, Transition
from ..base import Model
from ..convert import canonical_word_embeddings
from ..processing import (
    project_model_categories,
    project_model_coordinates,
    project_model_features,
)
from ..tensors import OptionalTensor, TensorCollection
from .config import (
    EsmFold2AtomEncoderConfig,
    EsmFold2Config,
    EsmFold2DenoiserConfig,
    EsmFold2ExperimentalConfig,
)

_NONPOLYMER_ID = 3


_ESMC_ARCHITECTURE_FIELDS = (
    "hidden_size",
    "num_hidden_layers",
    "num_attention_heads",
    "intermediate_size",
    "hidden_act",
    "hidden_dropout",
    "attention_dropout",
    "max_position_embeddings",
    "initializer_range",
    "layer_norm_eps",
    "attention_bias",
    "feedforward_bias",
    "attention_layer_norm_bias",
    "qk_layer_norm",
    "qk_layer_norm_bias",
    "final_layer_norm_bias",
    "residue_scaling_factor",
)


class EsmFold2Model(Model):
    r"""
    Predict protein structures with ESMFold2.

    ``denoise`` evaluates explicitly supplied noisy coordinates at given noise levels.
    ``sample`` returns [`EsmFold2SamplingOutput`][].
    [`EsmFold2Pipeline`][ofoldx.models.esmfold2.EsmFold2Pipeline] prepares inputs and
    decodes sampling tensors into public results.

    Args:
        config: Model architecture and inference configuration.
        esmc: Frozen ESMC language-model trunk. ``None`` initializes one on the canonical
            token axis from ``config.esmc``; a supplied trunk is canonicalized onto ``TOKENS``.

    Notes:
        The input token axis, ESMC token IDs, ESMC embeddings, and all language-model heads use the
        72 canonical classes of ``ofoldx.data.tokenization.TOKENS``.

    Examples:
        >>> import torch
        >>> from ofoldx.models.esmfold2 import EsmFold2Config, EsmFold2Model
        >>> with torch.device("meta"):
        ...     model = EsmFold2Model(EsmFold2Config())
        >>> model.training
        True
    """

    config_class = EsmFold2Config
    config: EsmFold2Config

    def __init__(self, config: EsmFold2Config | None = None, *, esmc: EsmCModel | None = None) -> None:
        config = self.config_class() if config is None else config
        config.validate()
        config.esmc.vocab_size = len(TOKENS)
        super().__init__(config)
        self.language_model_dropout = config.language_model_encoder.dropout
        self.per_loop_language_model_dropout = config.language_model_encoder.per_loop_dropout
        self.msa_encoder_overwrite = config.msa_encoder_overwrite
        input_size = config.input_embeddings.input_size
        pair_size = config.pair_size

        self.input_embeddings = EsmFold2InputEmbeddings(config)
        self.pair_left_projection = nn.Linear(input_size, pair_size, bias=False)
        self.pair_right_projection = nn.Linear(input_size, pair_size, bias=False)
        self.relative_position_embedder = RelativePositionEmbedder(
            4 * config.max_relative_residue + 2 * config.max_relative_chain + 7,
            pair_size,
        )
        self.token_bond_projection = nn.Linear(1, pair_size, bias=False)
        if esmc is None:
            esmc = EsmCModel(canonical_esmc_config(config.esmc), add_pooling_layer=False)
        else:
            esmc = canonicalize_esmc_model(esmc)
        self.esmc = esmc
        self.esmc.requires_grad_(False)
        self.language_model_pair_encoder = EsmFold2LanguageModelPairEncoder(
            pair_size,
            config.esmc.hidden_size,
            config.esmc.num_hidden_layers,
        )

        parcae_decay_init = math.sqrt(1.0 / 5.0)
        parcae_delta_init = -math.log(parcae_decay_init)
        self.parcae_log_delta = nn.Parameter(
            torch.full(
                (pair_size,),
                parcae_delta_init + math.log(-math.expm1(-parcae_delta_init)),
            )
        )
        self.parcae_log_decay = nn.Parameter(torch.zeros(pair_size))
        self.parcae_input_matrix = nn.Parameter(torch.eye(pair_size))

        if config.language_model_encoder.enabled:
            self.language_model_encoder: EsmFold2FoldingStack | None = EsmFold2FoldingStack(
                config.language_model_encoder.num_blocks,
                pair_size,
                expansion=config.folding_stack.expansion,
            )
        else:
            self.language_model_encoder = None

        msa_config = config.msa_encoder
        self.msa_encoder: EsmFold2MsaEncoder | None = None
        if msa_config.enabled:
            self.msa_encoder = EsmFold2MsaEncoder(
                msa_size=msa_config.msa_size,
                pair_size=pair_size,
                input_size=input_size,
                hidden_size=msa_config.hidden_size,
                num_stages=msa_config.num_stages,
                num_msa_attention_heads=msa_config.num_msa_attention_heads,
                msa_attention_head_size=msa_config.msa_attention_head_size,
            )

        self.parcae_input_norm = LayerNorm(pair_size)
        folding_stack_config = config.folding_stack
        self.folding_stack = EsmFold2FoldingStack(
            folding_stack_config.num_blocks,
            pair_size,
            expansion=folding_stack_config.expansion,
        )
        self.parcae_readout = nn.Linear(pair_size, pair_size, bias=False)
        self.parcae_coda = EsmFold2FoldingStack(
            config.parcae.num_coda_blocks,
            pair_size,
            expansion=config.parcae.expansion,
        )

        self.distogram_head = DistogramHead(pair_size, config.diffusion_structure_head.num_distogram_bins)
        self.diffusion_structure_head = EsmFold2DiffusionStructureHead(config)
        self.confidence_head = EsmFold2ConfidenceHead(config)
        self.post_init()

    def initialize_parameters(self) -> None:
        r"""Initialize Parcae dynamics, readout, and zero-initialized residual projections."""
        if any(parameter.is_meta for parameter in self.parameters()):
            return
        with torch.no_grad():
            parcae_decay_init = math.sqrt(1.0 / 5.0)
            parcae_delta_init = -math.log(parcae_decay_init)
            self.parcae_log_delta.fill_(parcae_delta_init + math.log(-math.expm1(-parcae_delta_init)))
            nn.init.zeros_(self.parcae_log_decay)
            nn.init.eye_(self.parcae_input_matrix)
            nn.init.eye_(self.parcae_readout.weight)
            _initialize_esmfold2_modules(self)

    def repository_config(self) -> dict[str, Any]:
        r"""
        Build the serialized configuration dictionary for a saved repository.

        Returns:
            Configuration values augmented with external ESMC dtype metadata when referenced.
        """
        values = super().repository_config()
        if self.config.esmc_repository is not None:
            dtypes = {parameter.dtype for parameter in self.esmc.parameters() if parameter.is_floating_point()}
            supported = {torch.float16, torch.bfloat16, torch.float32, torch.float64}
            if len(dtypes) != 1 or not dtypes <= supported:
                fail("value_invalid", RequestRef("esmc_dtype", repr(dtypes)), expected="one supported floating dtype")
            values["esmc_dtype"] = str(next(iter(dtypes))).removeprefix("torch.")
        return values

    def repository_state_dict(self) -> dict[str, Tensor]:
        r"""
        Return the state dictionary persisted in a saved repository.

        Returns:
            Parameter and buffer tensors owned by the folding head.
        """
        state = super().repository_state_dict()
        if self.config.esmc_repository is None:
            return state
        return {name: value for name, value in state.items() if not name.startswith("esmc.")}

    def load_repository_state_dict(self, state_dict: Mapping[str, Tensor], *, token: str | None = None) -> None:
        r"""
        Load folding-head and referenced ESMC weights from a saved repository.

        Args:
            state_dict: Folding-head parameter and buffer mapping.
            token: Optional Hugging Face token for referenced ESMC downloads.
        """
        if self.config.esmc_repository is None:
            super().load_repository_state_dict(state_dict, token=token)
            return
        external = {f"esmc.{name}" for name in self.esmc.state_dict()}
        incompatible = self.load_state_dict(state_dict, strict=False, assign=True)
        if set(incompatible.missing_keys) != external or incompatible.unexpected_keys:
            raise RuntimeError("ESMFold2 repository must contain exactly the folding-head parameters")
        dtype = None
        dtype_name = self.config.esmc_dtype
        if dtype_name is not None:
            dtypes = {
                "float16": torch.float16,
                "bfloat16": torch.bfloat16,
                "float32": torch.float32,
                "float64": torch.float64,
            }
            if dtype_name not in dtypes:
                fail("value_invalid", RequestRef("esmc_dtype", repr(dtype_name)), expected=tuple(dtypes))
            dtype = dtypes[dtype_name]
        esmc, loading = cast(
            tuple[EsmCModel, dict[str, Any]],
            EsmCModel.from_pretrained(
                self.config.esmc_repository,
                revision=self.config.esmc_revision,
                add_pooling_layer=False,
                output_loading_info=True,
                token=token,
                dtype=dtype,
            ),
        )
        if loading["missing_keys"]:
            raise RuntimeError(f"ESMC repository has missing encoder weights: {loading['missing_keys']!r}")
        expected = canonical_esmc_config(self.config.esmc)
        differences = {
            name: (getattr(expected, name), getattr(esmc.config, name, None)) for name in _ESMC_ARCHITECTURE_FIELDS
        }
        differences = {name: value for name, value in differences.items() if value[0] != value[1]}
        if differences:
            raise RuntimeError(f"ESMC repository configuration does not match the folding head: {differences!r}")
        state = canonicalize_esmc_state_dict(esmc.state_dict(), vocab_size=esmc.config.vocab_size)
        self.esmc.load_state_dict(state, strict=True, assign=True)
        if dtype is not None:
            self.esmc.to(dtype=dtype)

    def forward(
        self,
        input: EsmFold2Input,
        *,
        target_coordinates: Tensor | None = None,
        noisy_coordinates: Tensor | None = None,
        noise_level: Tensor | None = None,
        num_samples: int = 1,
        coordinate_augmentation: bool = True,
        noise_log_mean: float = -1.2,
        noise_log_std: float = 1.5,
        num_recycles: int | None = None,
        residue_type_probabilities: Tensor | None = None,
        language_model_mask_probability: float | None = None,
        language_model_dropout: float | None = None,
        msa_max_depth: int | None = 1024,
        msa_column_mask_rate: float = 0.1,
        msa_subsample_at_inference: bool = True,
        generator: torch.Generator | None = None,
    ) -> EsmFold2Output:
        r"""
        Run a differentiable ESMFold2 denoising pass for training or explicit noisy inputs.

        When ``noisy_coordinates`` and ``noise_level`` are supplied explicitly, delegates directly to
        :meth:`denoise`. Otherwise, augments ``target_coordinates`` (defaulting to
        ``input.reference_positions``), draws log-normal EDM noise levels and Gaussian coordinate
        perturbations across ``num_samples``, and denoises them in one differentiable pass.
        """
        if noisy_coordinates is not None or noise_level is not None:
            if noisy_coordinates is None or noise_level is None:
                fail(
                    "value_invalid",
                    RequestRef("noisy_coordinates" if noisy_coordinates is None else "noise_level", "None"),
                )
            return self.denoise(
                input,
                noisy_coordinates=noisy_coordinates,
                noise_level=noise_level,
                num_recycles=num_recycles,
                residue_type_probabilities=residue_type_probabilities,
                language_model_mask_probability=language_model_mask_probability,
                language_model_dropout=language_model_dropout,
                msa_max_depth=msa_max_depth,
                msa_column_mask_rate=msa_column_mask_rate,
                msa_subsample_at_inference=msa_subsample_at_inference,
                generator=generator,
            )

        num_samples = operator.index(num_samples)
        if num_samples <= 0:
            fail("value_invalid", RequestRef("num_samples", str(num_samples)))
        denoiser_dtype = self.diffusion_structure_head.denoiser.atom_encoder.coordinate_projection.weight.dtype
        base_coordinates = input.reference_positions if target_coordinates is None else target_coordinates
        base_coordinates = _esmfold2_coordinates(
            base_coordinates,
            dtype=denoiser_dtype,
            feature="ESMFold2 target coordinates",
        )
        batch_size = input.token_index.shape[0]
        expanded_target = repeat_batch(base_coordinates, num_samples)
        if coordinate_augmentation:
            expanded_target, _ = self.diffusion_structure_head.center_random_augmentation(
                expanded_target,
                generator=generator,
            )
        normal = draw_normal(
            (batch_size, num_samples),
            device=expanded_target.device,
            dtype=denoiser_dtype,
            generator=generator,
        )
        sampled_noise_level = self.diffusion_structure_head.sigma_data * (noise_log_mean + noise_log_std * normal).exp()
        coordinate_noise = unflatten_batch(draw_normal_like(expanded_target, generator), (batch_size, num_samples))
        sampled_noisy_coordinates = (
            unflatten_batch(expanded_target, (batch_size, num_samples))
            + sampled_noise_level[..., None, None] * coordinate_noise
        )
        return self.denoise(
            input,
            noisy_coordinates=sampled_noisy_coordinates,
            noise_level=sampled_noise_level,
            num_recycles=num_recycles,
            residue_type_probabilities=residue_type_probabilities,
            language_model_mask_probability=language_model_mask_probability,
            language_model_dropout=language_model_dropout,
            msa_max_depth=msa_max_depth,
            msa_column_mask_rate=msa_column_mask_rate,
            msa_subsample_at_inference=msa_subsample_at_inference,
            generator=generator,
        )

    def denoise(
        self,
        input: EsmFold2Input,
        *,
        noisy_coordinates: Tensor,
        noise_level: Tensor,
        num_recycles: int | None = None,
        residue_type_probabilities: Tensor | None = None,
        language_model_mask_probability: float | None = None,
        language_model_dropout: float | None = None,
        msa_max_depth: int | None = 1024,
        msa_column_mask_rate: float = 0.1,
        msa_subsample_at_inference: bool = True,
        generator: torch.Generator | None = None,
    ) -> EsmFold2Output:
        r"""
        Denoise explicit noisy atom coordinates in one differentiable step.

        ``B`` is batch size, ``S`` is sample count, ``N`` is token count, and
        ``A`` is atom count.

        Args:
            input: Processed molecular input.
            noisy_coordinates: Noisy atom coordinates with shape ``(B, S, A, 3)``
                in angstroms.
            noise_level: Diffusion noise levels with shape ``(B, S)``.
            num_recycles: Number of trunk passes, including the initial pass. ``None`` uses the configured value.
            residue_type_probabilities: Optional continuous residue features with shape
                ``(B, N, 72)``. The atom topology and language-model inputs remain
                those supplied in ``input``. Gradients propagate to these features.
            language_model_mask_probability: Probability of masking each nonspecial
                language-model token. ``None`` uses the configured value.
            language_model_dropout: Dropout probability for language-model pair features.
                ``None`` uses the configured value.
            msa_max_depth: Maximum number of MSA rows sampled per recurrent pass. ``None``
                keeps all rows.
            msa_column_mask_rate: Probability of masking a column in nonquery MSA rows.
            msa_subsample_at_inference: Whether to resample MSA rows on each recurrent pass
                during inference.
            generator: Random generator used for token masking, dropout, and MSA sampling.

        Returns:
            An [`EsmFold2Output`][] containing denoised coordinates and raw
                confidence logits.
        """
        noisy_coordinates = _esmfold2_coordinates(
            noisy_coordinates,
            dtype=self.input_embeddings.atom_encoder.atom_projection.weight.dtype,
            feature="ESMFold2 noisy coordinates",
        )

        single_inputs, pair, auxiliary = self._encode_inputs_and_trunk(
            token_index=input.token_index,
            residue_index=input.residue_index,
            chain_index=input.chain_index,
            symmetry_index=input.symmetry_index,
            entity_index=input.entity_index,
            residue_type_ids=input.residue_type_ids,
            residue_type_probabilities=residue_type_probabilities,
            token_bonds=input.token_bonds,
            reference_positions=input.reference_positions,
            reference_elements=input.reference_elements,
            reference_charges=input.reference_charges,
            reference_atom_name_characters=input.reference_atom_name_characters,
            reference_space_id=input.reference_space_id,
            atom_to_token=input.atom_to_token,
            deletion_mean=input.deletion_mean,
            msa_tokens=input.msa_tokens,
            has_deletion=input.has_deletion,
            deletion_value=input.deletion_value,
            msa_mask=input.msa_mask,
            esm_tokens=input.esm_tokens,
            esm_mask=input.esm_mask,
            token_to_esmc=input.token_to_esmc,
            token_has_esmc=input.token_has_esmc,
            esmc_hidden_states=input.esmc_hidden_states,
            num_recycles=num_recycles,
            language_model_mask_probability=language_model_mask_probability,
            language_model_dropout=language_model_dropout,
            msa_max_depth=msa_max_depth,
            msa_column_mask_rate=msa_column_mask_rate,
            msa_subsample_at_inference=msa_subsample_at_inference,
            generator=generator,
        )
        atom_to_token = auxiliary["atom_to_token"]
        batch_size, num_samples = noisy_coordinates.shape[:2]

        with torch.autocast(device_type=noisy_coordinates.device.type, enabled=False):
            denoiser_output = self.diffusion_structure_head.denoiser(
                noisy_coordinates=flatten_batch(noisy_coordinates),
                noise_level=noise_level.flatten(),
                reference_positions=input.reference_positions,
                reference_charges=input.reference_charges,
                reference_element_features=auxiliary["reference_element_features"],
                reference_atom_name_character_features=auxiliary["reference_atom_name_character_features"],
                reference_space_id=input.reference_space_id,
                atom_to_token=atom_to_token,
                single_inputs=single_inputs,
                pair=pair,
                relative_position_encoding=auxiliary["relative_position_encoding"],
                num_samples=num_samples,
            )
        coordinates = cast(Tensor, denoiser_output["denoised_coordinates"])

        confidence = self.confidence_head(
            single_inputs=single_inputs,
            pair=pair,
            coordinates=coordinates,
            token_representative_atom_index=input.token_representative_atom_index,
            atom_to_token=atom_to_token,
            chain_index=input.chain_index,
            molecule_type=input.molecule_type,
            relative_position_encoding=auxiliary["relative_position_encoding"],
            token_bonds_encoding=auxiliary["token_bonds_encoding"],
            num_samples=num_samples,
        )
        return EsmFold2Output(
            coordinates=unflatten_batch(coordinates, (batch_size, num_samples)),
            distogram_logits=auxiliary["distogram_logits"],
            plddt_logits=unflatten_batch(confidence["plddt_logits"], (batch_size, num_samples)),
            pae_logits=unflatten_batch(confidence["pae_logits"], (batch_size, num_samples)),
            pde_logits=unflatten_batch(confidence["pde_logits"], (batch_size, num_samples)),
            resolved_logits=unflatten_batch(confidence["resolved_logits"], (batch_size, num_samples)),
            batch_size=[batch_size],
        )

    @torch.inference_mode()
    def sample(
        self,
        input: EsmFold2Input,
        *,
        num_samples: int = 1,
        num_recycles: int | None = None,
        num_sampling_steps: int | None = None,
        sample_chunk_size: int | None = None,
        residue_type_probabilities: Tensor | None = None,
        language_model_mask_probability: float | None = None,
        language_model_dropout: float | None = None,
        msa_max_depth: int | None = 1024,
        msa_column_mask_rate: float = 0.1,
        msa_subsample_at_inference: bool = True,
        max_inference_sigma: float | None | EllipsisType = ...,
        noise_scale: float | None = None,
        step_scale: float | None = None,
        denoising_early_exit_rmsd: float | None = None,
        generator: torch.Generator | None = None,
    ) -> EsmFold2SamplingOutput:
        r"""
        Predict sampled atom coordinates and confidence tensors.

        Args:
            input: Processed molecular input.
            num_samples: Number of coordinate samples.
            num_recycles: Number of trunk passes, including the initial pass. ``None`` uses the
                configured value.
            num_sampling_steps: Number of diffusion sampling steps. ``None`` uses the
                configured value.
            residue_type_probabilities: Optional continuous residue features aligned
                to the processed token axis, with shape ``(B, N, 72)``.
            language_model_mask_probability: Probability of masking each nonspecial
                language-model token. ``None`` uses the configured value.
            language_model_dropout: Dropout probability for language-model pair features.
                ``None`` uses the configured value.
            msa_max_depth: Maximum number of MSA rows sampled per recurrent pass. ``None``
                keeps all rows.
            msa_column_mask_rate: Probability of masking a column in nonquery MSA rows.
            msa_subsample_at_inference: Whether to resample MSA rows on each recurrent pass
                during inference.
            max_inference_sigma: Largest diffusion sigma included in sampling. Omission
                uses the configured cap; ``None`` keeps the full schedule.
            noise_scale: Sampler noise multiplier. ``None`` uses the configured value.
            step_scale: Sampler step-size multiplier. ``None`` uses the configured value.
            denoising_early_exit_rmsd: Aligned RMSD threshold, in angstroms, for ending
                denoising early. ``None`` disables early exit.
            generator: PyTorch random generator controlling stochastic inference.

        Returns:
            An [`EsmFold2SamplingOutput`][] with explicit batch and sample axes.
        """

        if num_samples <= 0:
            fail("value_invalid", RequestRef("num_samples", str(num_samples)))
        if sample_chunk_size is not None:
            sample_chunk_size = operator.index(sample_chunk_size)
            if sample_chunk_size <= 0:
                fail("value_invalid", RequestRef("sample_chunk_size", str(sample_chunk_size)))

        raw = self._fold_tensors(
            token_index=input.token_index,
            residue_index=input.residue_index,
            chain_index=input.chain_index,
            symmetry_index=input.symmetry_index,
            entity_index=input.entity_index,
            molecule_type=input.molecule_type,
            residue_type_ids=input.residue_type_ids,
            residue_type_probabilities=residue_type_probabilities,
            token_bonds=input.token_bonds,
            reference_positions=input.reference_positions,
            reference_elements=input.reference_elements,
            reference_charges=input.reference_charges,
            reference_atom_name_characters=input.reference_atom_name_characters,
            reference_space_id=input.reference_space_id,
            atom_to_token=input.atom_to_token,
            token_representative_atom_index=input.token_representative_atom_index,
            deletion_mean=input.deletion_mean,
            msa_tokens=input.msa_tokens,
            has_deletion=input.has_deletion,
            deletion_value=input.deletion_value,
            msa_mask=input.msa_mask,
            esm_tokens=input.esm_tokens,
            esm_mask=input.esm_mask,
            token_to_esmc=input.token_to_esmc,
            token_has_esmc=input.token_has_esmc,
            esmc_hidden_states=input.esmc_hidden_states,
            num_recycles=num_recycles,
            num_samples=num_samples,
            num_sampling_steps=num_sampling_steps,
            sample_chunk_size=sample_chunk_size,
            language_model_mask_probability=language_model_mask_probability,
            language_model_dropout=language_model_dropout,
            msa_max_depth=msa_max_depth,
            msa_column_mask_rate=msa_column_mask_rate,
            msa_subsample_at_inference=msa_subsample_at_inference,
            max_inference_sigma=max_inference_sigma,
            noise_scale=noise_scale,
            step_scale=step_scale,
            denoising_early_exit_rmsd=denoising_early_exit_rmsd,
            generator=generator,
        )

        def samples(name: str) -> Tensor:
            r"""Reshape a flattened sample tensor back to ``(B, S, ...)``."""
            return unflatten_batch(raw[name], (batch_size, num_samples))

        batch_size = input.token_index.shape[0]
        return EsmFold2SamplingOutput(
            coordinates=samples("coordinates"),
            distogram_logits=raw["distogram_logits"],
            plddt_logits=samples("plddt_logits"),
            plddt=samples("plddt"),
            plddt_per_atom=samples("plddt_per_atom"),
            plddt_ca=samples("plddt_ca"),
            mean_plddt=samples("mean_plddt"),
            complex_iplddt=samples("complex_iplddt"),
            pae_logits=samples("pae_logits"),
            pae=samples("pae"),
            pde_logits=samples("pde_logits"),
            pde=samples("pde"),
            resolved_logits=samples("resolved_logits"),
            ptm=samples("ptm"),
            iptm=samples("iptm"),
            chain_pair_iptm=samples("chain_pair_iptm"),
            chain_pair_mean_tm=samples("chain_pair_mean_tm"),
            batch_size=[batch_size],
        )

    def _discretized_dynamics(self) -> tuple[Tensor, Tensor]:
        r"""Compute discretized Parcae decay and input-projection weights."""
        delta = F.softplus(self.parcae_log_delta)
        decay = torch.exp(-delta * torch.exp(self.parcae_log_decay))
        input_matrix = delta[:, None] * self.parcae_input_matrix
        return decay, input_matrix

    def _init_pair_state(self, reference: Tensor, generator: torch.Generator | None) -> Tensor:
        r"""Draw truncated-normal initial Parcae pair states."""
        std = math.sqrt(2.0 / (5.0 * reference.shape[-1]))
        state = torch.empty_like(reference)
        nn.init.trunc_normal_(
            state,
            mean=0.0,
            std=std,
            a=-3 * std,
            b=3 * std,
            generator=generator,
        )
        return state

    def _run_one_loop(
        self,
        *,
        pair_state: Tensor,
        initial_pair: Tensor,
        language_model_pair: Tensor,
        decay: Tensor,
        input_matrix: Tensor,
        num_recycles: int,
        msa_tokens: Tensor | None,
        msa_mask: Tensor | None,
        has_deletion: Tensor | None,
        deletion_value: Tensor | None,
        single_inputs: Tensor,
        msa_max_depth: int | None,
        msa_subsample_at_inference: bool,
        language_model_dropout: float | None,
        generator: torch.Generator | None,
    ) -> Tensor:
        r"""Run the Parcae recurrent pair-update loop across recycling passes."""
        # Keep this loop in a helper so each iteration's pair activations can be
        # released before the distogram and sampling heads run.
        if language_model_dropout is None:
            dropout = self.language_model_dropout
            per_loop_language_model_dropout = self.per_loop_language_model_dropout and dropout > 0.0
        else:
            dropout = language_model_dropout
            per_loop_language_model_dropout = dropout > 0.0

        for _ in range(num_recycles):
            if per_loop_language_model_dropout:
                loop_language_model_pair = _dropout(language_model_pair, dropout, generator)
            else:
                loop_language_model_pair = language_model_pair

            refined_language_model_pair: Tensor | None = None
            if self.language_model_encoder is not None:
                refined_language_model_pair = self.language_model_encoder(
                    loop_language_model_pair.to(initial_pair.dtype),
                )

            injected_pair = initial_pair
            if self.language_model_encoder is None:
                injected_pair = injected_pair + loop_language_model_pair.to(injected_pair.dtype)

            if self.msa_encoder is not None and msa_tokens is not None:
                # Fresh row subsample each iteration (column mask was applied
                # once in forward, before this loop).
                (
                    sampled_msa_tokens,
                    sampled_msa_mask,
                    sampled_has_deletion,
                    sampled_deletion_value,
                ) = _maybe_subsample_msa(
                    msa_tokens,
                    msa_mask,
                    has_deletion,
                    deletion_value,
                    max_depth=msa_max_depth,
                    enabled=msa_subsample_at_inference,
                    generator=generator,
                )
                permuted_tokens = sampled_msa_tokens.permute(0, 2, 1)
                msa_attention = (
                    sampled_msa_mask.permute(0, 2, 1).to(initial_pair.dtype)
                    if sampled_msa_mask is not None
                    else torch.ones_like(permuted_tokens, dtype=initial_pair.dtype)
                )
                has_deletion_features = (
                    sampled_has_deletion.permute(0, 2, 1).to(initial_pair.dtype)
                    if sampled_has_deletion is not None
                    else torch.zeros_like(permuted_tokens, dtype=initial_pair.dtype)
                )
                deletion_features = (
                    sampled_deletion_value.permute(0, 2, 1)
                    if sampled_deletion_value is not None
                    else torch.zeros_like(permuted_tokens, dtype=initial_pair.dtype)
                )
                if sampled_msa_mask is None or sampled_msa_mask.dtype == torch.bool:
                    msa_pair_update = self.msa_encoder(
                        pair=injected_pair,
                        single_inputs=single_inputs,
                        msa_residue_features=None,
                        has_deletion=has_deletion_features,
                        deletion_value=deletion_features,
                        msa_mask=msa_attention,
                        msa_tokens=permuted_tokens,
                    ).to(injected_pair.dtype)
                else:
                    msa_residue_features = F.one_hot(
                        permuted_tokens.long(),
                        num_classes=len(TOKENS),
                    ).to(initial_pair.dtype)
                    # The bias-free MSA projection requires zeroed padding.
                    msa_residue_features = msa_residue_features * msa_attention.unsqueeze(-1)
                    msa_pair_update = self.msa_encoder(
                        pair=injected_pair,
                        single_inputs=single_inputs,
                        msa_residue_features=msa_residue_features,
                        has_deletion=has_deletion_features,
                        deletion_value=deletion_features,
                        msa_mask=msa_attention,
                    ).to(injected_pair.dtype)
                injected_pair = msa_pair_update if self.msa_encoder_overwrite else (injected_pair + msa_pair_update)

            if refined_language_model_pair is not None:
                injected_pair = injected_pair + refined_language_model_pair.to(injected_pair.dtype)

            normalized_injected_pair = self.parcae_input_norm(injected_pair)
            pair_state = decay * pair_state + F.linear(
                normalized_injected_pair.to(pair_state.dtype),
                input_matrix,
            )
            pair_state = self.folding_stack(pair_state)
        return pair_state

    def _encode_inputs_and_trunk(
        self,
        *,
        token_index: Tensor,
        residue_index: Tensor,
        chain_index: Tensor,
        symmetry_index: Tensor,
        entity_index: Tensor,
        residue_type_ids: Tensor,
        token_bonds: Tensor,
        reference_positions: Tensor,
        reference_elements: Tensor,
        reference_charges: Tensor,
        reference_atom_name_characters: Tensor,
        reference_space_id: Tensor,
        atom_to_token: Tensor,
        deletion_mean: Tensor | None = None,
        msa_tokens: Tensor | None = None,
        has_deletion: Tensor | None = None,
        deletion_value: Tensor | None = None,
        msa_mask: Tensor | None = None,
        esm_tokens: Tensor | None = None,
        esm_mask: Tensor | None = None,
        token_to_esmc: Tensor | None = None,
        token_has_esmc: Tensor | None = None,
        esmc_hidden_states: Tensor | None = None,
        residue_type_probabilities: Tensor | None = None,
        num_recycles: int | None = None,
        language_model_mask_probability: float | None = None,
        language_model_dropout: float | None = None,
        msa_max_depth: int | None = 1024,
        msa_column_mask_rate: float = 0.1,
        msa_subsample_at_inference: bool = True,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        r"""Run the shared trunk and emit single and pair representations plus auxiliary tensors."""
        num_recycles = self.config.num_recycles if num_recycles is None else num_recycles
        if num_recycles <= 0:
            fail("value_invalid", RequestRef("num_recycles", str(num_recycles)))

        residue_type_features = _residue_type_features(
            residue_type_ids, residue_type_probabilities, reference_positions.dtype
        )

        if msa_tokens is not None:
            available = torch.ones_like(msa_tokens, dtype=torch.bool) if msa_mask is None else msa_mask.bool()
            msa_tokens = project_model_categories(
                msa_tokens, available, num_classes=len(TOKENS), feature="ESMFold2 MSA tokens"
            )
            if has_deletion is not None:
                has_deletion = project_model_features(
                    _lower_feature_carrier(has_deletion, available, dtype=reference_positions.dtype),
                    available,
                    dtype=reference_positions.dtype,
                    feature="ESMFold2 deletion presence",
                )
            if deletion_value is not None:
                deletion_value = project_model_features(
                    deletion_value, available, dtype=reference_positions.dtype, feature="ESMFold2 deletion feature"
                )
        if msa_tokens is not None:
            msa_profile = _compute_msa_profile(msa_tokens, msa_mask, dtype=reference_positions.dtype)
        else:
            # Without an alignment the target sequence is the profile: both planes are the canonical classes, so a
            # non-polymer token's mass already sits on ``OTHER``.
            msa_profile = residue_type_features

        if deletion_mean is None:
            deletion_mean = torch.zeros_like(residue_type_ids, dtype=reference_positions.dtype)

        atom_encoder_config = self.config.input_embeddings.atom_encoder
        reference_element_features = F.one_hot(
            reference_elements.long(), num_classes=atom_encoder_config.element_vocab_size
        ).to(reference_positions.dtype)
        reference_atom_name_character_features = F.one_hot(
            reference_atom_name_characters.long(), num_classes=atom_encoder_config.atom_name_vocab_size
        ).to(reference_positions.dtype)

        single_inputs = self.input_embeddings(
            residue_type_features=residue_type_features,
            msa_profile=msa_profile,
            deletion_mean=deletion_mean,
            reference_positions=reference_positions,
            reference_space_id=reference_space_id,
            reference_charges=reference_charges,
            reference_element_features=reference_element_features,
            reference_atom_name_character_features=reference_atom_name_character_features,
            atom_to_token=atom_to_token,
        )

        initial_pair = self.pair_left_projection(single_inputs).unsqueeze(2) + self.pair_right_projection(
            single_inputs
        ).unsqueeze(1)

        relative_features = generate_relative_position_features(
            residue_index=residue_index,
            chain_index=chain_index,
            entity_index=entity_index,
            symmetry_index=symmetry_index,
            token_index=token_index,
            max_relative_residue=self.config.max_relative_residue,
            max_relative_chain=self.config.max_relative_chain,
            chain_gate="not_same_chain",
            dtype=initial_pair.dtype,
        )
        relative_position_encoding = self.relative_position_embedder(relative_features)
        token_bonds_encoding = self.token_bond_projection(token_bonds.to(dtype=self.token_bond_projection.weight.dtype))
        initial_pair = initial_pair + relative_position_encoding + token_bonds_encoding

        if esmc_hidden_states is None:
            if esm_tokens is None or esm_mask is None or token_to_esmc is None or token_has_esmc is None:
                raise RuntimeError("ESMFold2 requires ESMC inputs or expert-provided esmc_hidden_states")
            esmc_hidden_states = _compute_esmc_hidden_states(
                self.esmc,
                esm_tokens,
                esm_mask,
                token_to_esmc,
                token_has_esmc,
                language_model_mask_probability=(
                    language_model_mask_probability
                    if language_model_mask_probability is not None
                    else self.config.language_model_mask_probability
                ),
                generator=generator,
            )
        language_model_pair = self.language_model_pair_encoder(esmc_hidden_states)
        del esmc_hidden_states

        pair_state = self._init_pair_state(initial_pair, generator)

        decay, input_matrix = self._discretized_dynamics()
        decay = decay.view(1, 1, 1, -1).to(device=pair_state.device, dtype=pair_state.dtype)
        input_matrix = input_matrix.to(device=pair_state.device, dtype=pair_state.dtype)

        # Inference-time MSA diversity: column mask is applied once here
        # (shared across recycling loops); row subsampling is deferred to
        # per-iter inside _run_one_loop (fresh subset per loop).
        if self.msa_encoder is not None and msa_tokens is not None:
            msa_mask = _maybe_apply_msa_column_masking(
                msa_mask,
                rate=msa_column_mask_rate,
                generator=generator,
            )

        # Method call (not inline loop) frees per-iteration pair locals.
        pair_state = self._run_one_loop(
            pair_state=pair_state,
            initial_pair=initial_pair,
            language_model_pair=language_model_pair,
            decay=decay,
            input_matrix=input_matrix,
            num_recycles=num_recycles,
            msa_tokens=msa_tokens,
            msa_mask=msa_mask,
            has_deletion=has_deletion,
            deletion_value=deletion_value,
            single_inputs=single_inputs,
            msa_max_depth=msa_max_depth,
            msa_subsample_at_inference=msa_subsample_at_inference,
            language_model_dropout=language_model_dropout,
            generator=generator,
        )
        pair_state = self.parcae_readout(pair_state)
        pair_state = self.parcae_coda(pair_state)
        del initial_pair, language_model_pair, decay, input_matrix

        head_dtype = self.distogram_head.projection.weight.dtype
        pair_state = pair_state.to(dtype=head_dtype)
        single_inputs = single_inputs.to(dtype=head_dtype)
        relative_position_encoding = relative_position_encoding.to(dtype=head_dtype)
        token_bonds_encoding = token_bonds_encoding.to(dtype=head_dtype)
        distogram_logits = self.distogram_head(pair_state)

        auxiliary: dict[str, Tensor] = {
            "relative_position_encoding": relative_position_encoding,
            "token_bonds_encoding": token_bonds_encoding,
            "reference_element_features": reference_element_features,
            "reference_atom_name_character_features": reference_atom_name_character_features,
            "atom_to_token": atom_to_token,
            "distogram_logits": distogram_logits,
        }
        return single_inputs, pair_state, auxiliary

    def _fold_tensors(
        self,
        token_index: Tensor,
        residue_index: Tensor,
        chain_index: Tensor,
        symmetry_index: Tensor,
        entity_index: Tensor,
        molecule_type: Tensor,
        residue_type_ids: Tensor,
        token_bonds: Tensor,
        reference_positions: Tensor,
        reference_elements: Tensor,
        reference_charges: Tensor,
        reference_atom_name_characters: Tensor,
        reference_space_id: Tensor,
        atom_to_token: Tensor,
        token_representative_atom_index: Tensor,
        deletion_mean: Tensor | None = None,
        msa_tokens: Tensor | None = None,
        has_deletion: Tensor | None = None,
        deletion_value: Tensor | None = None,
        msa_mask: Tensor | None = None,
        esm_tokens: Tensor | None = None,
        esm_mask: Tensor | None = None,
        token_to_esmc: Tensor | None = None,
        token_has_esmc: Tensor | None = None,
        esmc_hidden_states: Tensor | None = None,
        residue_type_probabilities: Tensor | None = None,
        num_recycles: int | None = None,
        num_samples: int | None = None,
        num_sampling_steps: int | None = None,
        sample_chunk_size: int | None = None,
        language_model_mask_probability: float | None = None,
        language_model_dropout: float | None = None,
        msa_max_depth: int | None = 1024,
        msa_column_mask_rate: float = 0.1,
        msa_subsample_at_inference: bool = True,
        max_inference_sigma: float | None | EllipsisType = ...,
        noise_scale: float | None = None,
        step_scale: float | None = None,
        denoising_early_exit_rmsd: float | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, Tensor]:
        r"""Run trunk encoding, diffusion coordinate sampling, and confidence evaluation."""
        num_samples = 1 if num_samples is None else num_samples

        single_inputs, pair, auxiliary = self._encode_inputs_and_trunk(
            token_index=token_index,
            residue_index=residue_index,
            chain_index=chain_index,
            symmetry_index=symmetry_index,
            entity_index=entity_index,
            residue_type_ids=residue_type_ids,
            residue_type_probabilities=residue_type_probabilities,
            token_bonds=token_bonds,
            reference_positions=reference_positions,
            reference_elements=reference_elements,
            reference_charges=reference_charges,
            reference_atom_name_characters=reference_atom_name_characters,
            reference_space_id=reference_space_id,
            atom_to_token=atom_to_token,
            deletion_mean=deletion_mean,
            msa_tokens=msa_tokens,
            has_deletion=has_deletion,
            deletion_value=deletion_value,
            msa_mask=msa_mask,
            esm_tokens=esm_tokens,
            esm_mask=esm_mask,
            token_to_esmc=token_to_esmc,
            token_has_esmc=token_has_esmc,
            esmc_hidden_states=esmc_hidden_states,
            num_recycles=num_recycles,
            language_model_mask_probability=language_model_mask_probability,
            language_model_dropout=language_model_dropout,
            msa_max_depth=msa_max_depth,
            msa_column_mask_rate=msa_column_mask_rate,
            msa_subsample_at_inference=msa_subsample_at_inference,
            generator=generator,
        )
        relative_position_encoding = auxiliary["relative_position_encoding"]
        token_bonds_encoding = auxiliary["token_bonds_encoding"]
        reference_element_features = auxiliary["reference_element_features"]
        reference_atom_name_character_features = auxiliary["reference_atom_name_character_features"]
        atom_to_token = auxiliary["atom_to_token"]
        distogram_logits = auxiliary["distogram_logits"]

        with torch.autocast(device_type=reference_positions.device.type, enabled=False):
            structure_output = self.diffusion_structure_head.sample(
                pair=pair,
                single_inputs=single_inputs,
                relative_position_encoding=relative_position_encoding,
                reference_positions=reference_positions,
                reference_charges=reference_charges,
                reference_element_features=reference_element_features,
                reference_atom_name_character_features=reference_atom_name_character_features,
                reference_space_id=reference_space_id,
                atom_to_token=atom_to_token,
                num_samples=num_samples,
                num_sampling_steps=num_sampling_steps,
                sample_chunk_size=sample_chunk_size,
                max_inference_sigma=max_inference_sigma,
                noise_scale=noise_scale,
                step_scale=step_scale,
                return_atom_representations=False,
                denoising_early_exit_rmsd=denoising_early_exit_rmsd,
                generator=generator,
            )

            coordinates = cast(Tensor, structure_output["coordinates"])
            output: dict[str, Tensor] = {"distogram_logits": distogram_logits, "coordinates": coordinates}

            confidence_output = self.confidence_head(
                single_inputs=single_inputs,
                pair=pair,
                coordinates=coordinates,
                token_representative_atom_index=token_representative_atom_index,
                atom_to_token=atom_to_token,
                chain_index=chain_index,
                molecule_type=molecule_type,
                num_samples=num_samples,
                relative_position_encoding=relative_position_encoding,
                token_bonds_encoding=token_bonds_encoding,
            )
        output.update(confidence_output)
        output["residue_index"] = residue_index
        output["entity_index"] = entity_index
        return output


class EsmFold2ExperimentalModel(Model):
    r"""
    Generate protein structures with ESMFold2 in the recurrent experimental graph.

    ``forward`` returns distogram logits.
    ``sample`` returns [`EsmFold2ExperimentalSamplingOutput`][].
    [`EsmFold2ExperimentalPipeline`][ofoldx.models.esmfold2.EsmFold2ExperimentalPipeline] prepares inputs and
    decodes sampling tensors into public results.

    Args:
        config: Model architecture and inference configuration.
        esmc: Frozen ESMC masked-language model. ``None`` initializes the complete child graph
            on the canonical token axis from ``config.esmc``; a supplied model is canonicalized onto ``TOKENS``.
    """

    config_class = EsmFold2ExperimentalConfig
    config: EsmFold2ExperimentalConfig
    _repository_esmc: tuple[nn.Module, nn.Module] | None

    def __init__(
        self,
        config: EsmFold2ExperimentalConfig | None = None,
        *,
        esmc: EsmCForMaskedLM | None = None,
    ) -> None:
        config = self.config_class() if config is None else config
        config.validate()
        config.esmc.vocab_size = len(TOKENS)
        super().__init__(config)
        self._repository_esmc = None
        self.use_msa_features = config.use_msa_features
        self.language_model_dropout = config.language_model_dropout
        self.force_language_model_dropout = config.force_language_model_dropout
        input_size = config.input_embeddings.input_size
        pair_size = config.pair_size

        self.input_embeddings = EsmFold2InputEmbeddings(config)
        self.pair_left_projection = nn.Linear(input_size, pair_size, bias=False)
        self.pair_right_projection = nn.Linear(input_size, pair_size, bias=False)
        self.relative_position_embedder = RelativePositionEmbedder(
            4 * config.max_relative_residue + 2 * config.max_relative_chain + 7,
            pair_size,
        )
        self.token_bond_projection = nn.Linear(1, pair_size, bias=False)

        if esmc is None:
            esmc = EsmCForMaskedLM(canonical_esmc_config(config.esmc))
        else:
            esmc = canonicalize_esmc_masked_language_model(esmc)
        lm_head = esmc.lm_head
        # The head's forward reads ``lm_head.bias`` directly; keep that canonical
        # parameter and remove only the duplicate Linear registration.
        lm_head.decoder.bias = None
        trunk = esmc.model
        trunk.requires_grad_(False)
        self.esmc = trunk.eval()
        lm_head.requires_grad_(False)
        self.esmc_lm_head = lm_head.eval()
        self.language_model_pair_encoder = EsmFold2LanguageModelPairEncoder(
            pair_size,
            config.esmc.hidden_size,
            config.esmc.num_hidden_layers,
        )

        self.recycling_norm = LayerNorm(pair_size)
        self.recycling_projection = nn.Linear(pair_size, pair_size, bias=False)

        msa_config = config.msa_encoder
        self.msa_encoder: EsmFold2ExperimentalMsaEncoder | None = None
        if msa_config.enabled:
            # Every experimental MSA stage is one homogeneous block.
            self.msa_encoder = EsmFold2ExperimentalMsaEncoder(
                msa_size=msa_config.msa_size,
                pair_size=pair_size,
                input_size=input_size,
                hidden_size=msa_config.hidden_size,
                num_blocks=msa_config.num_stages,
                num_msa_attention_heads=msa_config.num_msa_attention_heads,
                msa_attention_head_size=msa_config.msa_attention_head_size,
            )

        folding_stack_config = config.folding_stack
        self.folding_stack = EsmFold2FoldingStack(
            folding_stack_config.num_blocks,
            pair_size,
            expansion=folding_stack_config.expansion,
        )

        self.distogram_head = DistogramHead(pair_size, config.diffusion_structure_head.num_distogram_bins)
        self.diffusion_structure_head = EsmFold2DiffusionStructureHead(config)
        # Distogram-only configurations omit the confidence head.
        self.confidence_head: EsmFold2ExperimentalConfidenceHead | None = (
            EsmFold2ExperimentalConfidenceHead(config) if config.confidence.enabled else None
        )
        self.post_init()

    def initialize_parameters(self) -> None:
        r"""Initialize the recycling projection and zero-initialized residual projections."""
        if any(parameter.is_meta for parameter in self.parameters()):
            return
        with torch.no_grad():
            nn.init.zeros_(self.recycling_projection.weight)
            _initialize_esmfold2_modules(self)

    def repository_config(self) -> dict[str, Any]:
        r"""
        Build the serialized configuration dictionary for a saved repository.

        Returns:
            Configuration values augmented with external ESMC dtype metadata when referenced.
        """
        values = super().repository_config()
        if self.config.esmc_repository is not None:
            for key, module in (("esmc_dtype", self.esmc), ("esmc_lm_head_dtype", self.esmc_lm_head)):
                dtypes = {parameter.dtype for parameter in module.parameters() if parameter.is_floating_point()}
                supported = {torch.float16, torch.bfloat16, torch.float32, torch.float64}
                if len(dtypes) != 1 or not dtypes <= supported:
                    fail("value_invalid", RequestRef(key, repr(dtypes)), expected="one supported floating dtype")
                values[key] = str(next(iter(dtypes))).removeprefix("torch.")
        return values

    def repository_state_dict(self) -> dict[str, Tensor]:
        r"""
        Return the state dictionary persisted in a saved repository.

        Returns:
            Parameter and buffer tensors owned by the folding head.
        """
        state = super().repository_state_dict()
        if self.config.esmc_repository is None:
            return state
        return {name: value for name, value in state.items() if not name.startswith(("esmc.", "esmc_lm_head."))}

    def load_repository_state_dict(self, state_dict: Mapping[str, Tensor], *, token: str | None = None) -> None:
        r"""
        Load folding-head and referenced ESMC weights from a saved repository.

        Args:
            state_dict: Folding-head parameter and buffer mapping.
            token: Optional Hugging Face token for referenced ESMC downloads.
        """
        if self.config.esmc_repository is None:
            super().load_repository_state_dict(state_dict, token=token)
            return
        external = {
            *(f"esmc.{name}" for name in self.esmc.state_dict()),
            *(f"esmc_lm_head.{name}" for name in self.esmc_lm_head.state_dict()),
        }
        incompatible = self.load_state_dict(state_dict, strict=False, assign=True)
        if set(incompatible.missing_keys) != external or incompatible.unexpected_keys:
            raise RuntimeError("experimental ESMFold2 repository must contain exactly the folding-head parameters")
        reused = self._repository_esmc
        if reused is not None:
            trunk, lm_head = reused
            self.esmc.load_state_dict(trunk.state_dict(), strict=True, assign=True)
            self.esmc_lm_head.load_state_dict(lm_head.state_dict(), strict=True, assign=True)
            self._repository_esmc = None
            return
        esmc, loading = cast(
            tuple[EsmCForMaskedLM, dict[str, Any]],
            EsmCForMaskedLM.from_pretrained(
                self.config.esmc_repository,
                revision=self.config.esmc_revision,
                output_loading_info=True,
                token=token,
            ),
        )
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
            if loading.get(key):
                raise RuntimeError(f"ESMC repository has invalid masked-language-model weights: {loading[key]!r}")
        expected = canonical_esmc_config(self.config.esmc)
        differences = {
            name: (getattr(expected, name), getattr(esmc.config, name, None)) for name in _ESMC_ARCHITECTURE_FIELDS
        }
        differences = {name: value for name, value in differences.items() if value[0] != value[1]}
        if differences:
            raise RuntimeError(f"ESMC repository configuration does not match the folding head: {differences!r}")
        dtypes = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
            "float64": torch.float64,
        }
        for name, module in (("esmc_dtype", esmc.model), ("esmc_lm_head_dtype", esmc.lm_head)):
            dtype = getattr(self.config, name)
            if dtype is not None:
                if dtype not in dtypes:
                    fail("value_invalid", RequestRef(name, repr(dtype)), expected=tuple(dtypes))
                module.to(dtype=dtypes[dtype])
        trunk_state, head_state = canonicalize_esmc_masked_lm_state(
            esmc.state_dict(), vocab_size=esmc.config.vocab_size
        )
        self.esmc.load_state_dict(trunk_state, strict=True, assign=True)
        self.esmc_lm_head.load_state_dict(head_state, strict=True, assign=True)

    def configure_language_model_dropout(self, dropout: float, *, force_during_inference: bool = True) -> None:
        r"""
        Configure dropout on ESMC-derived pair features.

        Args:
            dropout: Dropout probability used by subsequent calls.
            force_during_inference: Whether to apply the dropout outside training mode.
        """
        self.language_model_dropout = dropout
        self.force_language_model_dropout = force_during_inference

    def forward(
        self,
        input: EsmFold2Input,
        *,
        residue_type_probabilities: Tensor | None = None,
        num_recycles: int | None = None,
        language_model_mask_probability: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> EsmFold2ExperimentalOutput:
        r"""
        Predict differentiable distogram logits from discrete or soft residue types.

        ``B`` is batch size and ``N`` is token count.

        Args:
            input: Processed target-binder input.
            residue_type_probabilities: Optional soft residue-type probabilities with
                shape ``(B, N, 72)``. Gradients from ``distogram_logits`` propagate to
                this tensor.
            num_recycles: Number of trunk passes, including the initial pass. ``None`` uses the configured value.
            language_model_mask_probability: Probability of masking each nonspecial
                language-model token.
            generator: Caller-owned PyTorch random generator.

        Returns:
            An [`EsmFold2ExperimentalOutput`][] carrying ``distogram_logits`` with shape ``(B, N, N, D)``.
        """
        trunk = self._encode_and_trunk(
            input,
            residue_type_probabilities=residue_type_probabilities,
            num_recycles=num_recycles,
            language_model_mask_probability=language_model_mask_probability,
            generator=generator,
        )
        return EsmFold2ExperimentalOutput(
            distogram_logits=trunk.distogram_logits,
            batch_size=[input.token_index.shape[0]],
        )

    @torch.inference_mode()
    def sample(
        self,
        input: EsmFold2Input,
        *,
        num_samples: int = 1,
        num_recycles: int | None = None,
        num_sampling_steps: int | None = None,
        sample_chunk_size: int | None = None,
        residue_type_probabilities: Tensor | None = None,
        language_model_mask_probability: float = 0.0,
        max_inference_sigma: float | None | EllipsisType = ...,
        noise_scale: float | None = None,
        step_scale: float | None = None,
        generator: torch.Generator | None = None,
    ) -> EsmFold2ExperimentalSamplingOutput:
        r"""
        Predict sampled atom coordinates and confidence tensors.

        Args:
            input: Processed molecular input.
            num_samples: Number of coordinate samples.
            num_recycles: Number of trunk passes, including the initial pass. ``None`` uses the
                configured value.
            num_sampling_steps: Number of diffusion sampling steps. ``None`` uses the
                configured value.
            residue_type_probabilities: Optional continuous residue features aligned
                to the processed token axis, with shape ``(B, N, 72)``.
            language_model_mask_probability: Probability of masking each nonspecial
                language-model token.
            max_inference_sigma: Largest diffusion sigma included in sampling. Omission
                uses the configured cap; ``None`` keeps the full schedule.
            noise_scale: Sampler noise multiplier. ``None`` uses the configured value.
            step_scale: Sampler step-size multiplier. ``None`` uses the configured value.
            generator: PyTorch random generator controlling stochastic inference.

        Returns:
            An [`EsmFold2ExperimentalSamplingOutput`][] with explicit batch and sample axes.
        """

        if num_samples <= 0:
            fail("value_invalid", RequestRef("num_samples", str(num_samples)))
        if sample_chunk_size is not None:
            sample_chunk_size = operator.index(sample_chunk_size)
            if sample_chunk_size <= 0:
                fail("value_invalid", RequestRef("sample_chunk_size", str(sample_chunk_size)))

        trunk = self._encode_and_trunk(
            input,
            residue_type_probabilities=residue_type_probabilities,
            num_recycles=num_recycles,
            language_model_mask_probability=language_model_mask_probability,
            generator=generator,
        )
        return self._sample_from_trunk(
            input,
            trunk,
            num_samples=num_samples,
            num_sampling_steps=num_sampling_steps,
            sample_chunk_size=sample_chunk_size,
            max_inference_sigma=max_inference_sigma,
            noise_scale=noise_scale,
            step_scale=step_scale,
            generator=generator,
        )

    def _encode_and_trunk(
        self,
        input: EsmFold2Input,
        *,
        residue_type_probabilities: Tensor | None,
        num_recycles: int | None,
        language_model_mask_probability: float,
        generator: torch.Generator | None,
    ) -> EsmFold2ExperimentalTrunkOutput:
        r"""Run the recurrent trunk and return single/pair/distogram plus sampler auxiliary."""
        residue_type_ids = input.residue_type_ids
        num_recycles = self.config.num_recycles if num_recycles is None else num_recycles
        if num_recycles <= 0:
            fail("value_invalid", RequestRef("num_recycles", str(num_recycles)))

        # Soft one-hot design sequence overrides the discrete residue types on the
        # differentiable embedder path; the atom features stay tied to the argmax
        # residues supplied in the input.
        residue_type_features = _residue_type_features(
            residue_type_ids, residue_type_probabilities, input.reference_positions.dtype
        )

        deletion_mean = torch.zeros_like(residue_type_ids, dtype=input.reference_positions.dtype)

        msa_tokens = input.msa_tokens
        msa_features: Tensor | None = None
        msa_mask = input.msa_mask
        if self.use_msa_features and (residue_type_probabilities is not None or msa_tokens is None):
            # The target sequence supplies the single-row MSA when no evidence is present.
            msa_profile = residue_type_features
            msa_features = msa_profile.unsqueeze(1)
            msa_mask = torch.ones_like(residue_type_ids, dtype=torch.bool).unsqueeze(1)
        elif msa_tokens is not None:
            msa_profile = _compute_msa_profile(msa_tokens, msa_mask, dtype=input.reference_positions.dtype)
        else:
            msa_profile = residue_type_features

        if not self.use_msa_features:
            msa_profile = torch.zeros_like(msa_profile)
            deletion_mean = torch.zeros_like(deletion_mean)
            msa_tokens = None
            msa_features = None

        atom_encoder_config = self.config.input_embeddings.atom_encoder
        reference_element_features = F.one_hot(
            input.reference_elements.long(), num_classes=atom_encoder_config.element_vocab_size
        ).to(input.reference_positions.dtype)
        reference_atom_name_character_features = F.one_hot(
            input.reference_atom_name_characters.long(), num_classes=atom_encoder_config.atom_name_vocab_size
        ).to(input.reference_positions.dtype)
        atom_to_token = input.atom_to_token

        single_inputs = self.input_embeddings(
            residue_type_features=residue_type_features,
            msa_profile=msa_profile,
            deletion_mean=deletion_mean,
            reference_positions=input.reference_positions,
            reference_space_id=input.reference_space_id,
            reference_charges=input.reference_charges,
            reference_element_features=reference_element_features,
            reference_atom_name_character_features=reference_atom_name_character_features,
            atom_to_token=atom_to_token,
        )

        initial_pair = self.pair_left_projection(single_inputs).unsqueeze(2) + self.pair_right_projection(
            single_inputs
        ).unsqueeze(1)
        relative_features = generate_relative_position_features(
            residue_index=input.residue_index,
            chain_index=input.chain_index,
            entity_index=input.entity_index,
            symmetry_index=input.symmetry_index,
            token_index=input.token_index,
            max_relative_residue=self.config.max_relative_residue,
            max_relative_chain=self.config.max_relative_chain,
            chain_gate="not_same_chain",
            dtype=initial_pair.dtype,
        )
        relative_position_encoding = self.relative_position_embedder(relative_features)
        token_bonds_encoding = self.token_bond_projection(
            input.token_bonds.to(dtype=self.token_bond_projection.weight.dtype)
        )
        initial_pair = initial_pair + relative_position_encoding + token_bonds_encoding

        esmc_hidden_states = input.esmc_hidden_states
        if esmc_hidden_states is None:
            if input.esm_tokens is None or input.esm_mask is None or input.token_to_esmc is None:
                raise RuntimeError("ESMFold2 experimental requires ESMC inputs or esmc_hidden_states")
            esmc_hidden_states = _compute_esmc_hidden_states(
                self.esmc,
                input.esm_tokens,
                input.esm_mask,
                input.token_to_esmc,
                input.token_has_esmc,
                language_model_mask_probability=language_model_mask_probability,
                generator=generator,
            )
        language_model_pair = self.language_model_pair_encoder(esmc_hidden_states)
        if self.language_model_dropout > 0 and (self.training or self.force_language_model_dropout):
            language_model_pair = _dropout(language_model_pair, self.language_model_dropout, generator)
        initial_pair = initial_pair + language_model_pair.to(initial_pair.dtype)
        del esmc_hidden_states, language_model_pair

        pair = torch.zeros_like(initial_pair)
        for _ in range(num_recycles):
            pair = initial_pair + self.recycling_projection(self.recycling_norm(pair))
            if self.msa_encoder is not None and (msa_tokens is not None or msa_features is not None):
                if msa_features is not None:
                    msa_residue_features = msa_features.permute(0, 2, 1, 3)
                    msa_attention = (
                        msa_mask.permute(0, 2, 1).to(input.reference_positions.dtype)
                        if msa_mask is not None
                        else torch.ones_like(msa_residue_features[..., 0])
                    )
                    msa_residue_features = msa_residue_features * msa_attention.unsqueeze(-1)
                    zero_deletion_features = torch.zeros_like(msa_residue_features[..., 0], dtype=msa_attention.dtype)
                    pair = pair + self.msa_encoder(
                        pair=pair,
                        single_inputs=single_inputs,
                        msa_residue_features=msa_residue_features,
                        has_deletion=zero_deletion_features,
                        deletion_value=zero_deletion_features,
                        msa_mask=msa_attention,
                    ).to(pair.dtype)
                elif msa_mask is None or msa_mask.dtype == torch.bool:
                    permuted_tokens = cast(Tensor, msa_tokens).permute(0, 2, 1)
                    msa_attention = (
                        msa_mask.permute(0, 2, 1).to(input.reference_positions.dtype)
                        if msa_mask is not None
                        else torch.ones_like(permuted_tokens, dtype=input.reference_positions.dtype)
                    )
                    zero_deletion_features = torch.zeros_like(permuted_tokens, dtype=msa_attention.dtype)
                    pair = pair + self.msa_encoder(
                        pair=pair,
                        single_inputs=single_inputs,
                        msa_residue_features=None,
                        has_deletion=zero_deletion_features,
                        deletion_value=zero_deletion_features,
                        msa_mask=msa_attention,
                        msa_tokens=permuted_tokens,
                    ).to(pair.dtype)
                else:
                    msa_residue_features = F.one_hot(
                        cast(Tensor, msa_tokens).permute(0, 2, 1).long(),
                        num_classes=len(TOKENS),
                    ).to(input.reference_positions.dtype)
                    msa_attention = msa_mask.permute(0, 2, 1).to(input.reference_positions.dtype)
                    msa_residue_features = msa_residue_features * msa_attention.unsqueeze(-1)
                    zero_deletion_features = torch.zeros_like(msa_residue_features[..., 0], dtype=msa_attention.dtype)
                    pair = pair + self.msa_encoder(
                        pair=pair,
                        single_inputs=single_inputs,
                        msa_residue_features=msa_residue_features,
                        has_deletion=zero_deletion_features,
                        deletion_value=zero_deletion_features,
                        msa_mask=msa_attention,
                    ).to(pair.dtype)
            pair = self.folding_stack(pair)

        distogram_logits = self.distogram_head(pair)
        return EsmFold2ExperimentalTrunkOutput(
            single_inputs=single_inputs,
            pair=pair,
            distogram_logits=distogram_logits,
            relative_position_encoding=relative_position_encoding,
            token_bonds_encoding=token_bonds_encoding,
            reference_element_features=reference_element_features,
            reference_atom_name_character_features=reference_atom_name_character_features,
            atom_to_token=atom_to_token,
        )

    def _sample_from_trunk(
        self,
        input: EsmFold2Input,
        trunk: EsmFold2ExperimentalTrunkOutput,
        *,
        num_samples: int,
        num_sampling_steps: int | None,
        sample_chunk_size: int | None = None,
        max_inference_sigma: float | None | EllipsisType,
        noise_scale: float | None,
        step_scale: float | None,
        generator: torch.Generator | None,
    ) -> EsmFold2ExperimentalSamplingOutput:
        r"""Sample coordinates and optional confidence tensors from trunk outputs."""
        head_dtype = self.diffusion_structure_head.denoiser.atom_decoder.coordinate_projection.weight.dtype
        pair = trunk.pair.to(dtype=head_dtype)
        single_inputs = trunk.single_inputs.to(dtype=head_dtype)
        relative_position_encoding = trunk.relative_position_encoding.to(dtype=head_dtype)
        token_bonds_encoding = trunk.token_bonds_encoding.to(dtype=head_dtype)
        with torch.autocast(device_type=input.reference_positions.device.type, enabled=False):
            structure_output = self.diffusion_structure_head.sample(
                pair=pair,
                single_inputs=single_inputs,
                relative_position_encoding=relative_position_encoding,
                reference_positions=input.reference_positions,
                reference_charges=input.reference_charges,
                reference_element_features=trunk.reference_element_features.to(dtype=head_dtype),
                reference_atom_name_character_features=trunk.reference_atom_name_character_features.to(
                    dtype=head_dtype
                ),
                reference_space_id=input.reference_space_id,
                atom_to_token=trunk.atom_to_token,
                num_samples=num_samples,
                num_sampling_steps=num_sampling_steps,
                sample_chunk_size=sample_chunk_size,
                max_inference_sigma=max_inference_sigma,
                noise_scale=noise_scale,
                step_scale=step_scale,
                return_atom_representations=False,
                generator=generator,
            )
            coordinates = unflatten_batch(
                cast(Tensor, structure_output["coordinates"]), (batch_size := input.token_index.shape[0], num_samples)
            )
            confidence = (
                self.confidence_head(
                    single_inputs=single_inputs,
                    pair=pair,
                    coordinates=coordinates,
                    token_representative_atom_index=input.token_representative_atom_index,
                    atom_to_token=trunk.atom_to_token,
                    chain_index=input.chain_index,
                    molecule_type=input.molecule_type,
                    relative_position_encoding=relative_position_encoding,
                    token_bonds_encoding=token_bonds_encoding,
                )
                if self.confidence_head is not None
                else {}
            )
        return EsmFold2ExperimentalSamplingOutput(
            coordinates=coordinates,
            distogram_logits=trunk.distogram_logits,
            **confidence,
            batch_size=[batch_size],
        )


class EsmFold2InputEmbeddings(nn.Module):
    r"""Embeds input features including atom-level encoding via SWA attention."""

    def __init__(
        self,
        config: EsmFold2Config | EsmFold2ExperimentalConfig,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        atom_encoder_config = config.input_embeddings.atom_encoder

        self.atom_encoder = EsmFold2AtomEncoder(
            atom_hidden_size=atom_encoder_config.atom_hidden_size,
            token_hidden_size=atom_encoder_config.token_hidden_size,
            num_blocks=atom_encoder_config.num_blocks,
            num_attention_heads=atom_encoder_config.num_attention_heads,
            sliding_window_size=atom_encoder_config.sliding_window_size,
            expansion=atom_encoder_config.expansion,
            spatial_rope_base_frequency=atom_encoder_config.spatial_rope_base_frequency,
            num_spatial_rope_pairs_per_axis=atom_encoder_config.num_spatial_rope_pairs_per_axis,
            num_reference_space_rope_pairs=atom_encoder_config.num_reference_space_rope_pairs,
            reference_space_rope_base_frequency=atom_encoder_config.reference_space_rope_base_frequency,
            atom_feature_size=atom_encoder_config.atom_feature_size,
            backend=backend,
        )

    def forward(
        self,
        residue_type_features: Tensor,
        msa_profile: Tensor,
        deletion_mean: Tensor,
        reference_positions: Tensor,
        reference_space_id: Tensor,
        reference_charges: Tensor,
        reference_element_features: Tensor,
        reference_atom_name_character_features: Tensor,
        atom_to_token: Tensor,
    ) -> Tensor:
        token_features, _atom_query, _atom_conditioning, _intermediates = self.atom_encoder(
            reference_positions=reference_positions,
            reference_space_id=reference_space_id,
            reference_charges=reference_charges,
            reference_element_features=reference_element_features,
            reference_atom_name_character_features=reference_atom_name_character_features,
            atom_to_token=atom_to_token,
            token_reference=residue_type_features,
        )
        return torch.cat(
            [
                token_features,
                residue_type_features.to(dtype=token_features.dtype),
                msa_profile.to(dtype=token_features.dtype),
                deletion_mean.unsqueeze(-1).to(dtype=token_features.dtype),
            ],
            dim=-1,
        )


class EsmFold2LanguageModelPairEncoder(nn.Module):
    r"""Project and combine ESMC layer states into the pair representation."""

    def __init__(self, pair_size: int = 256, hidden_size: int = 2560, num_layers: int = 80) -> None:
        super().__init__()

        self.hidden_norm = LayerNorm(hidden_size)
        self.hidden_projection = nn.Linear(hidden_size, pair_size, bias=False)
        self.layer_weights = nn.Parameter(torch.zeros(num_layers + 1))
        self.single_to_pair = EsmFold2SingleToPair(pair_size, pair_size, pair_size)
        self.output_norm = LayerNorm(pair_size)

    def forward(self, hidden_states: Tensor) -> Tensor:
        if not torch.is_autocast_enabled(hidden_states.device.type):
            hidden_states = hidden_states.to(dtype=self.layer_weights.dtype)
        language_model_pair = self.hidden_projection(self.hidden_norm(hidden_states))  # [B, L, 81, pair_size]
        weights = self.layer_weights.softmax(0)  # [81]
        # Keep the batched-matmul reduction order. Do not squeeze:
        # ``weights @ language_model_pair`` already has shape [B, L, pair_size], including when L=1.
        language_model_pair = weights @ language_model_pair  # [B, L, pair_size]
        return self.output_norm(self.single_to_pair(language_model_pair))  # [B, L, L, pair_size]


class EsmFold2SingleToPair(nn.Module):
    r"""Build pair features from projected single features."""

    def __init__(self, input_size: int, hidden_size: int, output_size: int) -> None:
        super().__init__()
        self.single_projection = nn.Linear(input_size, hidden_size)
        self.feed_forward = FeedForward(2 * hidden_size, output_size, output_size, activation="gelu")

    def forward(self, x: Tensor) -> Tensor:
        x = self.single_projection(x)
        x = torch.cat(
            [(x.unsqueeze(2) * x.unsqueeze(1)), (x.unsqueeze(2) - x.unsqueeze(1))],
            dim=3,
        )
        return self.feed_forward(x)


class EsmFold2FoldingStack(nn.Module):
    r"""Homogeneous stack of pair-only folding blocks."""

    _gradient_checkpointing_func: Callable[..., Tensor]

    def __init__(
        self,
        num_blocks: int = 24,
        pair_size: int = 256,
        expansion: int = 4,
        *,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = backend
        self.num_blocks = num_blocks
        self.gradient_checkpointing = False
        self.blocks = nn.ModuleList(
            [EsmFold2FoldingBlock(pair_size=pair_size, expansion=expansion, backend=backend) for _ in range(num_blocks)]
        )

    def forward(self, pair: Tensor, pair_attention_mask: Tensor | None = None) -> Tensor:
        for block in self.blocks:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                pair = self._gradient_checkpointing_func(
                    block.__call__,
                    pair,
                    pair_attention_mask=pair_attention_mask,
                )
            else:
                pair = block(pair, pair_attention_mask=pair_attention_mask)
        return pair


class EsmFold2FoldingBlock(nn.Module):
    r"""Outgoing and incoming triangle multiplication followed by a transition."""

    def __init__(self, pair_size: int = 256, expansion: int = 4, backend: str = "auto") -> None:
        super().__init__()
        self.triangle_multiplication_outgoing = TriangleMultiplication(
            pair_size,
            pair_size,
            direction="outgoing",
            backend=backend,
        )
        self.triangle_multiplication_incoming = TriangleMultiplication(
            pair_size,
            pair_size,
            direction="incoming",
            backend=backend,
        )
        self.transition = Transition(pair_size, expansion=expansion, backend=backend)

    def forward(self, pair: Tensor, pair_attention_mask: Tensor | None = None) -> Tensor:
        pair = pair + self.triangle_multiplication_outgoing(pair, pair_mask=pair_attention_mask)
        pair = pair + self.triangle_multiplication_incoming(pair, pair_mask=pair_attention_mask)
        return pair + self.transition(pair)


class EsmFold2MsaEncoder(nn.Module):
    r"""
    Homogeneous MSA blocks followed by one final OPM and pair update.

    ``num_stages`` counts both the joint MSA/pair blocks and the distinct final
    pair-only stage.
    """

    _gradient_checkpointing_func: Callable[..., tuple[Tensor, Tensor]]

    def __init__(
        self,
        msa_size: int,
        pair_size: int,
        input_size: int,
        hidden_size: int = 32,
        num_stages: int = 4,
        num_msa_attention_heads: int = 8,
        msa_attention_head_size: int = 16,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = backend
        self.num_stages = num_stages
        self.gradient_checkpointing = False
        self.msa_projection = nn.Linear(len(TOKENS) + 2, msa_size, bias=False)
        self.input_projection = nn.Linear(input_size, msa_size, bias=False)
        self.blocks = nn.ModuleList(
            [
                EsmFold2MsaEncoderBlock(
                    msa_size=msa_size,
                    pair_size=pair_size,
                    hidden_size=hidden_size,
                    num_msa_attention_heads=num_msa_attention_heads,
                    msa_attention_head_size=msa_attention_head_size,
                    backend=backend,
                )
                for _ in range(num_stages - 1)
            ]
        )
        self.final_outer_product_mean = (
            EsmFold2OuterProductMean(
                msa_size,
                hidden_size,
                pair_size,
                backend,
            )
            if num_stages
            else None
        )
        self.final_pair_update = (
            EsmFold2FoldingBlock(
                pair_size=pair_size,
                expansion=4,
                backend=backend,
            )
            if num_stages
            else None
        )

    def forward(
        self,
        pair: Tensor,
        single_inputs: Tensor,
        msa_residue_features: Tensor | None,
        has_deletion: Tensor,
        deletion_value: Tensor,
        msa_mask: Tensor,
        *,
        msa_tokens: Tensor | None = None,
    ) -> Tensor:
        # All inputs are pre-transposed to [B, L, M, ...] before calling.
        available = msa_mask.bool()
        weight = (
            self.msa_projection.weight.to(dtype=pair.dtype)
            if torch.is_autocast_enabled(pair.device.type)
            else self.msa_projection.weight
        )
        has_deletion = project_model_features(
            _lower_feature_carrier(has_deletion, available, dtype=weight.dtype),
            available,
            dtype=weight.dtype,
            feature="ESMFold2 deletion presence",
        )
        deletion_value = project_model_features(
            deletion_value, available, dtype=weight.dtype, feature="ESMFold2 deletion feature"
        )
        if msa_tokens is not None:
            msa_tokens = project_model_categories(
                msa_tokens, available, num_classes=len(TOKENS), feature="ESMFold2 MSA tokens"
            )
            continuous = torch.stack((has_deletion, deletion_value), dim=-1)
            m = torch.where(
                available.unsqueeze(-1),
                categorical_msa_projection(msa_tokens, continuous, weight, backend=self.backend),
                0,
            )
        else:
            if msa_residue_features is None:
                fail("value_invalid", RequestRef("msa_residue_features", "None"))
            msa_residue_features = project_model_features(
                msa_residue_features,
                available[..., None],
                dtype=weight.dtype,
                feature="ESMFold2 MSA residue features",
            )
            msa_features = torch.cat(
                [msa_residue_features, has_deletion.unsqueeze(-1), deletion_value.unsqueeze(-1)],
                dim=-1,
            )
            m = self.msa_projection(msa_features.to(dtype=self.msa_projection.weight.dtype))
        m = m + self.input_projection(single_inputs.to(dtype=self.input_projection.weight.dtype)).unsqueeze(2)
        query_mask = msa_mask[:, :, 0].bool()
        pair_attention_mask = query_mask.unsqueeze(2) & query_mask.unsqueeze(1)
        for block in self.blocks:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                m, pair = self._gradient_checkpointing_func(
                    block.__call__,
                    m,
                    pair,
                    msa_mask,
                    pair_attention_mask,
                )
            else:
                m, pair = block(m, pair, msa_mask, pair_attention_mask)
        if self.final_outer_product_mean is not None and self.final_pair_update is not None:
            pair = pair + self.final_outer_product_mean(m, msa_mask)
            pair = self.final_pair_update(pair, pair_attention_mask)
        return pair


# Experimental recurrent ESMFold2 architecture. It reinjects the previous pair
# representation through the recycling projection, adds the ESMC projection once,
# and predicts pLDDT and PAE from a 128-bin distogram. residue_type_probabilities keeps the
# distogram differentiable for binder design.


class EsmFold2ExperimentalMsaEncoder(nn.Module):
    r"""Homogeneous experimental MSA blocks that update the pair representation."""

    _gradient_checkpointing_func: Callable[..., tuple[Tensor, Tensor]]

    def __init__(
        self,
        msa_size: int,
        pair_size: int,
        input_size: int,
        hidden_size: int = 32,
        num_blocks: int = 4,
        num_msa_attention_heads: int = 8,
        msa_attention_head_size: int = 32,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = backend
        self.num_blocks = num_blocks
        self.gradient_checkpointing = False
        self.msa_projection = nn.Linear(len(TOKENS) + 2, msa_size, bias=False)
        self.input_projection = nn.Linear(input_size, msa_size, bias=False)
        self.blocks = nn.ModuleList(
            [
                EsmFold2ExperimentalMsaEncoderBlock(
                    msa_size=msa_size,
                    pair_size=pair_size,
                    hidden_size=hidden_size,
                    num_msa_attention_heads=num_msa_attention_heads,
                    msa_attention_head_size=msa_attention_head_size,
                    backend=backend,
                )
                for _ in range(num_blocks)
            ]
        )

    def forward(
        self,
        pair: Tensor,
        single_inputs: Tensor,
        msa_residue_features: Tensor | None,
        has_deletion: Tensor,
        deletion_value: Tensor,
        msa_mask: Tensor,
        *,
        msa_tokens: Tensor | None = None,
    ) -> Tensor:
        # All inputs are pre-transposed to [B, L, M, ...] before calling.
        if not self.blocks:
            return pair
        B, L, M = msa_mask.shape
        available = msa_mask.bool()
        weight = (
            self.msa_projection.weight.to(dtype=pair.dtype)
            if torch.is_autocast_enabled(pair.device.type)
            else self.msa_projection.weight
        )
        has_deletion = project_model_features(
            _lower_feature_carrier(has_deletion, available, dtype=weight.dtype),
            available,
            dtype=weight.dtype,
            feature="ESMFold2 deletion presence",
        )
        deletion_value = project_model_features(
            deletion_value, available, dtype=weight.dtype, feature="ESMFold2 deletion feature"
        )
        if msa_tokens is not None:
            msa_tokens = project_model_categories(
                msa_tokens, available, num_classes=len(TOKENS), feature="ESMFold2 MSA tokens"
            )
            continuous = torch.stack((has_deletion, deletion_value), dim=-1)
            m = torch.where(
                available.unsqueeze(-1),
                categorical_msa_projection(msa_tokens, continuous, weight, backend=self.backend),
                0,
            )
        else:
            if msa_residue_features is None:
                fail("value_invalid", RequestRef("msa_residue_features", "None"))
            msa_residue_features = project_model_features(
                msa_residue_features,
                available[..., None],
                dtype=weight.dtype,
                feature="ESMFold2 MSA residue features",
            )
            msa_features = torch.cat(
                [msa_residue_features, has_deletion.unsqueeze(-1), deletion_value.unsqueeze(-1)],
                dim=-1,
            )
            m = self.msa_projection(msa_features.to(dtype=self.msa_projection.weight.dtype))
        m = m + self.input_projection(single_inputs.to(dtype=self.input_projection.weight.dtype)).unsqueeze(2)

        if M > 1:
            msa_track_mask = msa_mask[:, :, 1:].any(dim=(1, 2))
        else:
            msa_track_mask = torch.zeros(B, dtype=torch.bool, device=pair.device)

        query_mask = msa_mask[:, :, 0]
        pair_attention_mask = query_mask.unsqueeze(2) * query_mask.unsqueeze(1)
        for block in self.blocks:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                m, pair = self._gradient_checkpointing_func(
                    block.__call__,
                    m,
                    pair,
                    msa_mask,
                    pair_attention_mask,
                    msa_track_mask,
                )
            else:
                m, pair = block(m, pair, msa_mask, pair_attention_mask, msa_track_mask)
        return pair * msa_track_mask[:, None, None, None].to(pair.dtype)


class EsmFold2MsaEncoderBlock(nn.Module):
    r"""One MSA encoder block: OPM into pair, MSA pair-weighted averaging, triangle update."""

    def __init__(
        self,
        msa_size: int,
        pair_size: int,
        hidden_size: int,
        num_msa_attention_heads: int,
        msa_attention_head_size: int,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.outer_product_mean = EsmFold2OuterProductMean(msa_size, hidden_size, pair_size, backend)
        self.msa_pair_weighted_averaging = MsaPairWeightedAveraging(
            mask_value=-1e5,
            mask_in_projection_dtype=True,
            msa_size=msa_size,
            pair_size=pair_size,
            num_attention_heads=num_msa_attention_heads,
            head_size=msa_attention_head_size,
            backend=backend,
        )
        self.msa_transition = Transition(msa_size, expansion=4, backend=backend)
        self.triangle_multiplication_outgoing = TriangleMultiplication(
            pair_size,
            pair_size,
            direction="outgoing",
            backend=backend,
        )
        self.triangle_multiplication_incoming = TriangleMultiplication(
            pair_size,
            pair_size,
            direction="incoming",
            backend=backend,
        )
        self.pair_transition = Transition(pair_size, expansion=4, backend=backend)

    def forward(
        self,
        m: Tensor,
        pair: Tensor,
        msa_mask: Tensor,
        pair_attention_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        pair = pair + self.outer_product_mean(m, msa_mask)
        m = m + self.msa_pair_weighted_averaging(
            m.transpose(1, 2),
            pair,
            pair_attention_mask,
        ).transpose(1, 2)
        m = m + self.msa_transition(m)
        pair = pair + self.triangle_multiplication_outgoing(pair, pair_mask=pair_attention_mask)
        pair = pair + self.triangle_multiplication_incoming(pair, pair_mask=pair_attention_mask)
        pair = pair + self.pair_transition(pair)
        return m, pair


class EsmFold2ExperimentalMsaEncoderBlock(nn.Module):
    r"""Run an MSA update followed by outer-product-mean and triangle updates."""

    def __init__(
        self,
        msa_size: int,
        pair_size: int,
        hidden_size: int,
        num_msa_attention_heads: int,
        msa_attention_head_size: int,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.msa_pair_weighted_averaging = MsaPairWeightedAveraging(
            mask_value=-1e5,
            mask_in_projection_dtype=True,
            msa_size=msa_size,
            pair_size=pair_size,
            num_attention_heads=num_msa_attention_heads,
            head_size=msa_attention_head_size,
            backend=backend,
        )
        self.msa_transition = Transition(msa_size, expansion=4, backend=backend)
        self.outer_product_mean = OuterProductMean(msa_size, hidden_size, pair_size, backend=backend)
        self.triangle_multiplication_outgoing = TriangleMultiplication(
            pair_size,
            pair_size,
            direction="outgoing",
            backend=backend,
        )
        self.triangle_multiplication_incoming = TriangleMultiplication(
            pair_size,
            pair_size,
            direction="incoming",
            backend=backend,
        )
        self.pair_transition = Transition(pair_size, expansion=4, backend=backend)

    def forward(
        self,
        m: Tensor,
        pair: Tensor,
        msa_mask: Tensor,
        pair_attention_mask: Tensor,
        msa_track_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        mask4d = msa_track_mask[:, None, None, None].to(m.dtype) if msa_track_mask is not None else None

        def masked(x: Tensor) -> Tensor:
            return x * mask4d if mask4d is not None else x

        m = m + masked(
            self.msa_pair_weighted_averaging(
                m.transpose(1, 2),
                pair,
                pair_attention_mask,
            ).transpose(1, 2)
        )
        m = m + masked(self.msa_transition(m))
        # The shared outer-product mean is sequence-major; this block's MSA is token-major.
        pair = pair + masked(self.outer_product_mean(m.transpose(1, 2), msa_mask.transpose(1, 2)))
        pair = pair + masked(self.triangle_multiplication_outgoing(pair, pair_mask=pair_attention_mask))
        pair = pair + masked(self.triangle_multiplication_incoming(pair, pair_mask=pair_attention_mask))
        pair = pair + masked(self.pair_transition(pair))
        return m, pair


class EsmFold2OuterProductMean(PostProjectionOuterProductMean):
    r"""
    Outer-product mean: maps a token-major MSA representation into a pair update.

    Adapts ESMFold2's token-major MSA layout (``[B, N_token, N_seq, msa_size]``) to the
    shared outer-product-mean operation. The mask-weighted mean is taken *after* the affine
    output projection, so the projection bias is divided by the clamped valid-row count.
    """

    def __init__(
        self,
        msa_size: int,
        hidden_size: int,
        pair_size: int,
        backend: str = "auto",
    ) -> None:
        super().__init__(msa_size, hidden_size, pair_size, eps=0.0, backend=backend, clamp_denominator=True)

    def forward(
        self,
        msa: Tensor,
        msa_mask: Tensor | None = None,
        *,
        chunk_size: int | None = None,
    ) -> Tensor:
        r"""
        Project the masked outer-product sum, then divide by the clamped valid-row count.

        Args:
            msa: MSA representation `[B, N_token, N_seq, msa_size]`.
            msa_mask: Optional MSA validity mask `[B, N_token, N_seq]`.
            chunk_size: Optional row/column token block size for low-memory evaluation.

        Returns:
            The pair contribution `[B, N_token, N_token, pair_size]`.
        """
        return super().forward(
            msa.transpose(-3, -2),
            None if msa_mask is None else msa_mask.transpose(-2, -1),
            chunk_size=chunk_size,
        )


class _EsmFold2AtomReferenceEncoder(nn.Module):
    r"""
    Prepare projected reference atoms, rotary geometry, and their sample-expanded token map.

    Owns the original atom projection, input normalization, and atom transformer
    fields directly, preserving their parameter/state prefixes. The concrete
    encoder owns its distinct token projection and noisy-coordinate operation.
    """

    def __init__(
        self,
        atom_hidden_size: int = 128,
        num_blocks: int = 3,
        num_attention_heads: int = 4,
        sliding_window_size: int = 128,
        expansion: int = 2,
        spatial_rope_base_frequency: float = 20.0,
        num_spatial_rope_pairs_per_axis: int = 2,
        num_reference_space_rope_pairs: int = 10,
        reference_space_rope_base_frequency: float = 10000.0,
        *,
        atom_feature_size: int,
        backend: str = "auto",
    ) -> None:
        super().__init__()

        self.atom_projection = nn.Linear(atom_feature_size, atom_hidden_size, bias=False)
        self.input_norm = LayerNorm(atom_hidden_size, backend=backend)

        self.encoder = EsmFold2AtomTransformerEncoder(
            atom_hidden_size=atom_hidden_size,
            num_blocks=num_blocks,
            num_attention_heads=num_attention_heads,
            sliding_window_size=sliding_window_size,
            expansion=expansion,
            spatial_rope_base_frequency=spatial_rope_base_frequency,
            num_spatial_rope_pairs_per_axis=num_spatial_rope_pairs_per_axis,
            num_reference_space_rope_pairs=num_reference_space_rope_pairs,
            reference_space_rope_base_frequency=reference_space_rope_base_frequency,
            backend=backend,
        )

    def encode_reference(
        self,
        reference_positions: Tensor | NestedTensor,
        reference_space_id: Tensor | NestedTensor,
        reference_charges: Tensor,
        reference_element_features: Tensor,
        reference_atom_name_character_features: Tensor,
        atom_to_token: Tensor | NestedTensor,
        num_samples: int = 1,
    ) -> tuple[
        Tensor | NestedTensor,
        Tensor | NestedTensor,
        Tensor | NestedTensor,
        Tensor | NestedTensor,
    ]:
        reference_positions = _esmfold2_coordinates(
            reference_positions, dtype=self.atom_projection.weight.dtype, feature="ESMFold2 encoded references"
        )
        reference_charges = project_model_features(
            _lower_feature_carrier(reference_charges, None, dtype=self.atom_projection.weight.dtype),
            torch.ones_like(reference_charges, dtype=torch.bool),
            dtype=self.atom_projection.weight.dtype,
            feature="ESMFold2 reference charges",
        )
        charges = reference_charges.unsqueeze(-1)
        atom_features = torch.cat(
            [
                reference_positions,
                charges,
                # Released atom-validity channel. The atom axis carries no padding, so it is constant.
                torch.ones_like(charges),
                reference_element_features,
                reference_atom_name_character_features.flatten(-2),
            ],
            dim=-1,
        )
        atom_features = project_model_features(
            atom_features,
            torch.ones_like(atom_features, dtype=torch.bool),
            dtype=self.atom_projection.weight.dtype,
            feature="ESMFold2 encoded atom features",
        )
        reference_atom_features = self.input_norm(self.atom_projection(atom_features))
        attention_cos, attention_sin = self.encoder.build_3d_rope(reference_positions, reference_space_id)
        attention_cos = attention_cos.to(dtype=reference_atom_features.dtype)
        attention_sin = attention_sin.to(dtype=reference_atom_features.dtype)
        reference_atom_features = repeat_batch(reference_atom_features, num_samples)
        attention_cos = repeat_batch(attention_cos, num_samples)
        attention_sin = repeat_batch(attention_sin, num_samples)
        expanded_atom_to_token = repeat_batch(atom_to_token, num_samples)
        return (
            reference_atom_features,
            attention_cos,
            attention_sin,
            expanded_atom_to_token,
        )


class EsmFold2AtomEncoder(_EsmFold2AtomReferenceEncoder):
    r"""Encode atom features with a sliding-window atom transformer."""

    def __init__(
        self,
        atom_hidden_size: int = 128,
        token_hidden_size: int = 768,
        num_blocks: int = 3,
        num_attention_heads: int = 4,
        sliding_window_size: int = 128,
        expansion: int = 2,
        spatial_rope_base_frequency: float = 20.0,
        num_spatial_rope_pairs_per_axis: int = 2,
        num_reference_space_rope_pairs: int = 10,
        reference_space_rope_base_frequency: float = 10000.0,
        *,
        atom_feature_size: int | None = None,
        backend: str = "auto",
    ) -> None:
        if atom_feature_size is None:
            atom_feature_size = EsmFold2AtomEncoderConfig().atom_feature_size
        super().__init__(
            atom_hidden_size=atom_hidden_size,
            num_blocks=num_blocks,
            num_attention_heads=num_attention_heads,
            sliding_window_size=sliding_window_size,
            expansion=expansion,
            spatial_rope_base_frequency=spatial_rope_base_frequency,
            num_spatial_rope_pairs_per_axis=num_spatial_rope_pairs_per_axis,
            num_reference_space_rope_pairs=num_reference_space_rope_pairs,
            reference_space_rope_base_frequency=reference_space_rope_base_frequency,
            atom_feature_size=atom_feature_size,
            backend=backend,
        )
        self.token_projection = nn.Linear(atom_hidden_size, token_hidden_size // 2, bias=False)
        self.atom_to_token_mean = AtomToTokenMean(backend=backend)

    def encode(
        self,
        reference_atom_features: Tensor | NestedTensor,
        attention_cos: Tensor | NestedTensor,
        attention_sin: Tensor | NestedTensor,
        expanded_atom_to_token: Tensor | NestedTensor,
        token_reference: Tensor | NestedTensor,
        return_intermediates: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, list[Tensor]]:
        result = self.encoder(
            atom_query=reference_atom_features,
            atom_conditioning=reference_atom_features,
            attention_cos=attention_cos,
            attention_sin=attention_sin,
            return_intermediates=return_intermediates,
        )
        if return_intermediates:
            atom_query, intermediates = result
        else:
            atom_query = result
            intermediates = []

        atom_to_token_update = F.relu(self.token_projection(atom_query))
        token_features = self.atom_to_token_mean(
            atom_to_token_update,
            expanded_atom_to_token,
            token_reference,
        )
        return token_features, atom_query, reference_atom_features, intermediates

    def forward(
        self,
        reference_positions: Tensor | NestedTensor,
        reference_space_id: Tensor | NestedTensor,
        reference_charges: Tensor,
        reference_element_features: Tensor,
        reference_atom_name_character_features: Tensor,
        atom_to_token: Tensor,
        token_reference: Tensor,
        num_samples: int = 1,
        return_intermediates: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, list[Tensor]]:
        (
            reference_atom_features,
            attention_cos,
            attention_sin,
            expanded_atom_to_token,
        ) = self.encode_reference(
            reference_positions,
            reference_space_id,
            reference_charges,
            reference_element_features,
            reference_atom_name_character_features,
            atom_to_token,
            num_samples,
        )
        return self.encode(
            reference_atom_features,
            attention_cos,
            attention_sin,
            expanded_atom_to_token,
            repeat_batch(token_reference, num_samples),
            return_intermediates,
        )


class EsmFold2DenoisingAtomEncoder(_EsmFold2AtomReferenceEncoder):
    r"""Encode noisy atom coordinates into full-width diffusion token states."""

    def __init__(
        self,
        atom_hidden_size: int = 128,
        token_hidden_size: int = 768,
        num_blocks: int = 3,
        num_attention_heads: int = 4,
        sliding_window_size: int = 128,
        expansion: int = 2,
        spatial_rope_base_frequency: float = 20.0,
        num_spatial_rope_pairs_per_axis: int = 2,
        num_reference_space_rope_pairs: int = 10,
        reference_space_rope_base_frequency: float = 10000.0,
        *,
        atom_feature_size: int,
        backend: str = "auto",
    ) -> None:
        super().__init__(
            atom_hidden_size=atom_hidden_size,
            num_blocks=num_blocks,
            num_attention_heads=num_attention_heads,
            sliding_window_size=sliding_window_size,
            expansion=expansion,
            spatial_rope_base_frequency=spatial_rope_base_frequency,
            num_spatial_rope_pairs_per_axis=num_spatial_rope_pairs_per_axis,
            num_reference_space_rope_pairs=num_reference_space_rope_pairs,
            reference_space_rope_base_frequency=reference_space_rope_base_frequency,
            atom_feature_size=atom_feature_size,
            backend=backend,
        )
        self.coordinate_projection = nn.Linear(6, atom_hidden_size, bias=False)
        self.token_projection = nn.Linear(atom_hidden_size, token_hidden_size, bias=False)
        self.atom_to_token_mean = AtomToTokenMean(backend=backend)

    def encode(
        self,
        reference_atom_features: Tensor | NestedTensor,
        attention_cos: Tensor | NestedTensor,
        attention_sin: Tensor | NestedTensor,
        expanded_atom_to_token: Tensor | NestedTensor,
        token_reference: Tensor | NestedTensor,
        noisy_coordinates: Tensor,
        return_intermediates: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, list[Tensor]]:
        noisy_coordinates = _esmfold2_coordinates(
            noisy_coordinates,
            dtype=self.coordinate_projection.weight.dtype,
            feature="ESMFold2 encoded noisy coordinates",
        )
        coordinate_features = torch.cat([noisy_coordinates, torch.zeros_like(noisy_coordinates)], dim=-1)
        coordinate_embedding = self.coordinate_projection(
            coordinate_features.to(dtype=self.coordinate_projection.weight.dtype)
        )
        atom_query = reference_atom_features + coordinate_embedding
        result = self.encoder(
            atom_query=atom_query,
            atom_conditioning=reference_atom_features,
            attention_cos=attention_cos,
            attention_sin=attention_sin,
            return_intermediates=return_intermediates,
        )
        if return_intermediates:
            atom_query, intermediates = result
        else:
            atom_query = result
            intermediates = []
        atom_to_token_update = F.relu(self.token_projection(atom_query))
        token_features = self.atom_to_token_mean(
            atom_to_token_update,
            expanded_atom_to_token,
            token_reference,
        )
        return token_features, atom_query, reference_atom_features, intermediates

    def forward(
        self,
        reference_positions: Tensor | NestedTensor,
        reference_space_id: Tensor | NestedTensor,
        reference_charges: Tensor,
        reference_element_features: Tensor,
        reference_atom_name_character_features: Tensor,
        atom_to_token: Tensor,
        token_reference: Tensor,
        noisy_coordinates: Tensor,
        num_samples: int = 1,
        return_intermediates: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, list[Tensor]]:
        encoded = self.encode_reference(
            reference_positions,
            reference_space_id,
            reference_charges,
            reference_element_features,
            reference_atom_name_character_features,
            atom_to_token,
            num_samples,
        )
        return self.encode(
            *encoded,
            repeat_batch(token_reference, num_samples),
            noisy_coordinates,
            return_intermediates,
        )


class EsmFold2AtomDecoder(nn.Module):
    r"""Decode token features into atom-coordinate updates."""

    def __init__(
        self,
        atom_hidden_size: int = 128,
        token_hidden_size: int = 768,
        num_blocks: int = 3,
        num_attention_heads: int = 4,
        sliding_window_size: int = 128,
        expansion: int = 2,
        spatial_rope_base_frequency: float = 20.0,
        num_spatial_rope_pairs_per_axis: int = 2,
        num_reference_space_rope_pairs: int = 10,
        reference_space_rope_base_frequency: float = 10000.0,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.token_projection = nn.Linear(token_hidden_size, atom_hidden_size, bias=False)
        self.token_to_atom_broadcast = TokenToAtomBroadcast(backend=backend)

        self.encoder = EsmFold2AtomTransformerEncoder(
            atom_hidden_size=atom_hidden_size,
            num_blocks=num_blocks,
            num_attention_heads=num_attention_heads,
            sliding_window_size=sliding_window_size,
            expansion=expansion,
            spatial_rope_base_frequency=spatial_rope_base_frequency,
            num_spatial_rope_pairs_per_axis=num_spatial_rope_pairs_per_axis,
            num_reference_space_rope_pairs=num_reference_space_rope_pairs,
            reference_space_rope_base_frequency=reference_space_rope_base_frequency,
            backend=backend,
        )

        self.output_norm = LayerNorm(atom_hidden_size, backend=backend)
        self.coordinate_projection = nn.Linear(atom_hidden_size, 3, bias=False)

    def forward(
        self,
        token: Tensor,
        atom_query: Tensor,
        atom_conditioning: Tensor,
        attention_cos: Tensor | NestedTensor,
        attention_sin: Tensor | NestedTensor,
        expanded_atom_to_token: Tensor | NestedTensor,
        return_intermediates: bool = False,
    ) -> tuple[Tensor | NestedTensor, list[Tensor | NestedTensor]]:
        token_to_atom_update = self.token_projection(token)
        token_to_atom_update = self.token_to_atom_broadcast(
            token_to_atom_update,
            expanded_atom_to_token,
        )
        atom_query = atom_query + token_to_atom_update

        result = self.encoder(
            atom_query=atom_query,
            atom_conditioning=atom_conditioning,
            attention_cos=attention_cos,
            attention_sin=attention_sin,
            return_intermediates=return_intermediates,
        )
        if return_intermediates:
            atom_query, intermediates = result
        else:
            atom_query = result
            intermediates = []

        coordinate_update = self.coordinate_projection(self.output_norm(atom_query))
        return coordinate_update, intermediates


class EsmFold2AtomTransformerEncoder(nn.Module):
    r"""Atom Transformer encoder composed of [`EsmFold2AtomBlock`] modules."""

    _gradient_checkpointing_func: Callable[..., Tensor]

    def __init__(
        self,
        atom_hidden_size: int = 128,
        num_blocks: int = 3,
        num_attention_heads: int = 4,
        sliding_window_size: int = 128,
        expansion: int = 2,
        spatial_rope_base_frequency: float = 20.0,
        num_spatial_rope_pairs_per_axis: int = 2,
        num_reference_space_rope_pairs: int = 10,
        reference_space_rope_base_frequency: float = 10000.0,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = backend
        self.num_blocks = num_blocks
        self.gradient_checkpointing = False
        self.head_size = atom_hidden_size // num_attention_heads
        self.spatial_rope_base_frequency = spatial_rope_base_frequency
        self.num_spatial_rope_pairs_per_axis = num_spatial_rope_pairs_per_axis
        self.num_reference_space_rope_pairs = num_reference_space_rope_pairs
        self.reference_space_rope_base_frequency = reference_space_rope_base_frequency

        self.blocks = nn.ModuleList(
            [
                EsmFold2AtomBlock(
                    atom_hidden_size=atom_hidden_size,
                    num_attention_heads=num_attention_heads,
                    half_window=sliding_window_size // 2,
                    expansion=expansion,
                    backend=backend,
                )
                for _ in range(num_blocks)
            ]
        )

    def build_3d_rope(self, reference_positions: Tensor, reference_space_id: Tensor) -> tuple[Tensor, Tensor]:
        reference_positions = _esmfold2_coordinates(reference_positions, feature="ESMFold2 spatial references")
        return _build_3d_rope(
            reference_positions=reference_positions,
            reference_space_id=reference_space_id,
            head_size=self.head_size,
            num_spatial_pairs_per_axis=self.num_spatial_rope_pairs_per_axis,
            num_reference_space_pairs=self.num_reference_space_rope_pairs,
            spatial_base_frequency=self.spatial_rope_base_frequency,
            reference_space_base_frequency=self.reference_space_rope_base_frequency,
        )

    def forward(
        self,
        atom_query: Tensor | NestedTensor,
        atom_conditioning: Tensor | NestedTensor,
        attention_cos: Tensor | NestedTensor,
        attention_sin: Tensor | NestedTensor,
        return_intermediates: bool = False,
    ) -> Tensor | NestedTensor | tuple[Tensor | NestedTensor, list[Tensor | NestedTensor]]:
        intermediates: list[Tensor | NestedTensor] = []
        for block in self.blocks:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                atom_query = self._gradient_checkpointing_func(
                    block.__call__,
                    atom_query,
                    atom_conditioning,
                    attention_cos,
                    attention_sin,
                )
            else:
                atom_query = block(atom_query, atom_conditioning, attention_cos, attention_sin)
            if return_intermediates:
                intermediates.append(atom_query)
        if return_intermediates:
            return atom_query, intermediates
        return atom_query


class EsmFold2AtomBlock(nn.Module):
    r"""Adaptive RMS normalization, sliding-window attention, and transition updates."""

    def __init__(
        self,
        atom_hidden_size: int,
        num_attention_heads: int,
        half_window: int = 64,
        expansion: int = 2,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.adaptive_norm_activation = nn.SiLU()
        self.adaptive_norm_projection = nn.Linear(atom_hidden_size, 6 * atom_hidden_size, bias=False)
        self.attention = EsmFold2SpatialAtomAttention(
            atom_hidden_size, num_attention_heads, half_window=half_window, backend=backend
        )
        hidden_size = ((expansion * (atom_hidden_size // 3) * 2) + 255) // 256 * 256
        self.transition = SwiGluFeedForward(atom_hidden_size, hidden_size, backend=backend)

    def forward(
        self,
        x: Tensor | NestedTensor,
        atom_conditioning: Tensor | NestedTensor,
        attention_cos: Tensor | NestedTensor,
        attention_sin: Tensor | NestedTensor,
    ) -> Tensor | NestedTensor:
        mod = self.adaptive_norm_projection(self.adaptive_norm_activation(atom_conditioning))
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = mod.chunk(6, dim=-1)

        attn_input = F.rms_norm(x, (x.shape[-1],)) * (1 + scale_a) + shift_a
        attention_update = self.attention(attn_input, attention_cos, attention_sin)
        x = x + gate_a * attention_update

        transition_input = F.rms_norm(x, (x.shape[-1],)) * (1 + scale_f) + shift_f
        transition_update = self.transition(transition_input)
        return x + gate_f * transition_update


class EsmFold2SpatialAtomAttention(nn.Module):
    r"""Sliding-window self-attention with three-dimensional RoPE."""

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        half_window: int = 64,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = backend
        self.num_attention_heads = num_attention_heads
        self.head_size = hidden_size // num_attention_heads
        self.scale = self.head_size**-0.5
        self.half_window = half_window

        self.query_projection = nn.Linear(hidden_size, hidden_size, bias=False)
        self.key_projection = nn.Linear(hidden_size, hidden_size, bias=False)
        self.value_projection = nn.Linear(hidden_size, hidden_size, bias=False)
        self.gate_projection = nn.Linear(hidden_size, hidden_size, bias=False)
        self.output_projection = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(
        self,
        x: Tensor | NestedTensor,
        attention_cos: Tensor | NestedTensor,
        attention_sin: Tensor | NestedTensor,
    ) -> Tensor | NestedTensor:
        r"""
        Attend each atom to the atoms within ``half_window`` positions of it.

        The atom axis carries no padding, so the window is a band over positions: a dense atom axis
        is entirely valid and a nested one is bounded by each batch element's own length.

        Args:
            x: Atom hidden states `[..., N_atom, hidden_size]`.
            attention_cos: Three-dimensional RoPE cosines `[..., N_atom, head_size / 2]`.
            attention_sin: Three-dimensional RoPE sines `[..., N_atom, head_size / 2]`.

        Returns:
            Gated attention update `[..., N_atom, hidden_size]`.
        """
        heads = (self.num_attention_heads, self.head_size)
        query = _qk_norm(self.query_projection(x).unflatten(-1, heads))
        key = _qk_norm(self.key_projection(x).unflatten(-1, heads))
        value = self.value_projection(x).unflatten(-1, heads)

        query = _apply_rotary_emb_3d(query, attention_cos, attention_sin)
        key = _apply_rotary_emb_3d(key, attention_cos, attention_sin)

        output = cast(
            Tensor,
            projected_attention(
                query.transpose(-2, -3),
                key.transpose(-2, -3),
                value.transpose(-2, -3),
                attention_mask=banded_pair_mask(x[..., 0], self.half_window),
                backend=self.backend,
                scale=self.scale,
            ),
        ).transpose(-2, -3)
        output = output.flatten(-2) * torch.sigmoid(self.gate_projection(x))
        return self.output_projection(output)


class EsmFold2RowAttentionPooling(nn.Module):
    r"""Pool each pair row into a single representation."""

    def __init__(self, single_size: int, pair_size: int) -> None:
        super().__init__()
        self.attention_projection = nn.Linear(pair_size, 1, bias=False)
        self.output_projection = nn.Linear(pair_size, single_size, bias=False)

    def forward(self, pair: Tensor) -> Tensor:
        scores = self.attention_projection(pair).squeeze(-1)
        weights = F.softmax(scores, dim=-1)
        pooled = (weights.unsqueeze(-1) * pair).sum(dim=-2)
        return self.output_projection(pooled)


class EsmFold2DiffusionStructureHead(nn.Module):
    r"""Diffusion score network and coordinate sampler."""

    def __init__(
        self,
        config: EsmFold2Config | EsmFold2ExperimentalConfig,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.config = config
        self.backend = backend
        denoiser_config = config.diffusion_structure_head.denoiser
        atom_encoder_config = config.input_embeddings.atom_encoder
        sampler_config = config.sampler

        self.denoiser = EsmFold2Denoiser(
            atom_hidden_size=denoiser_config.atom_hidden_size,
            token_hidden_size=denoiser_config.token_hidden_size,
            pair_size=denoiser_config.pair_size,
            input_size=config.input_embeddings.input_size,
            sigma_data=denoiser_config.sigma_data,
            fourier_embedding_size=denoiser_config.fourier_embedding_size,
            num_atom_blocks=denoiser_config.num_atom_blocks,
            num_atom_attention_heads=denoiser_config.num_atom_attention_heads,
            num_token_encoder_blocks=denoiser_config.num_token_encoder_blocks,
            num_token_encoder_attention_heads=denoiser_config.num_token_encoder_attention_heads,
            expansion=denoiser_config.expansion,
            sliding_window_size=atom_encoder_config.sliding_window_size,
            spatial_rope_base_frequency=atom_encoder_config.spatial_rope_base_frequency,
            num_spatial_rope_pairs_per_axis=atom_encoder_config.num_spatial_rope_pairs_per_axis,
            num_reference_space_rope_pairs=atom_encoder_config.num_reference_space_rope_pairs,
            reference_space_rope_base_frequency=atom_encoder_config.reference_space_rope_base_frequency,
            atom_feature_size=atom_encoder_config.atom_feature_size,
            layer_norm_eps=denoiser_config.layer_norm_eps,
            backend=backend,
        )

        self.sigma_data = denoiser_config.sigma_data
        self.sampler = EsmFold2EdmSampler(
            churn_rate=sampler_config.churn_rate,
            min_churn_noise_level=sampler_config.min_churn_noise_level,
            noise_scale=sampler_config.noise_scale,
            step_scale=sampler_config.step_scale,
            backend=backend,
        )

    def inference_noise_schedule(
        self,
        num_sampling_steps: int | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> Tensor:
        sampler = self.config.sampler
        num_sampling_steps = sampler.num_sampling_steps if num_sampling_steps is None else num_sampling_steps
        dtype = self.denoiser.atom_decoder.coordinate_projection.weight.dtype if dtype is None else dtype
        if num_sampling_steps == 1:
            # The released ESMFold2 schedule returns the endpoint directly for a single step rather
            # than evaluating the ramp, so the first noise level is exact here and carries the
            # ``(max_noise_level ** (1 / rho)) ** rho`` rounding step at every other step count.
            return torch.tensor(
                [sampler.max_noise_level * self.sigma_data, 0.0],
                device=device,
                dtype=dtype,
            )
        return karras_noise_schedule(
            num_sampling_steps,
            max_noise_level=sampler.max_noise_level,
            min_noise_level=sampler.min_noise_level,
            rho=sampler.rho,
            sigma_data=self.sigma_data,
            device=device,
            dtype=dtype,
        )

    def center_random_augmentation(
        self,
        coordinates: Tensor,
        second_coordinates: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        coordinates = _esmfold2_coordinates(coordinates, feature="ESMFold2 augmentation coordinates")
        if second_coordinates is not None:
            second_coordinates = _esmfold2_coordinates(
                second_coordinates, feature="ESMFold2 paired augmentation coordinates"
            )
        batch_size = coordinates.shape[0]
        center = coordinates.mean(dim=-2, keepdim=True)
        coordinates = coordinates - center
        if second_coordinates is not None:
            second_coordinates = second_coordinates - center

        rotation = self._random_rotations(batch_size, coordinates.dtype, coordinates.device, generator)
        coordinates = rotate_vectors(coordinates, rotation)
        if second_coordinates is not None:
            second_coordinates = rotate_vectors(second_coordinates, rotation)

        translation = torch.randn(
            coordinates.shape[0],
            1,
            coordinates.shape[-1],
            dtype=coordinates.dtype,
            device=coordinates.device,
            generator=generator,
        )
        coordinates = coordinates + translation
        if second_coordinates is not None:
            second_coordinates = second_coordinates + translation
        return coordinates, second_coordinates

    def sample(
        self,
        pair: Tensor,
        single_inputs: Tensor,
        relative_position_encoding: Tensor,
        reference_positions: Tensor,
        reference_charges: Tensor,
        reference_element_features: Tensor,
        reference_atom_name_character_features: Tensor,
        reference_space_id: Tensor,
        atom_to_token: Tensor,
        num_samples: int = 1,
        num_sampling_steps: int | None = None,
        sample_chunk_size: int | None = None,
        max_inference_sigma: float | None | EllipsisType = ...,
        noise_scale: float | None = None,
        step_scale: float | None = None,
        return_atom_representations: bool = False,
        denoising_early_exit_rmsd: float | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, Tensor | None]:
        num_samples = operator.index(num_samples)
        if num_samples <= 0:
            fail("value_invalid", RequestRef("num_samples", str(num_samples)))
        if sample_chunk_size is None:
            chunk_size = num_samples
        else:
            sample_chunk_size = operator.index(sample_chunk_size)
            if sample_chunk_size <= 0:
                fail("value_invalid", RequestRef("sample_chunk_size", str(sample_chunk_size)))
            chunk_size = min(sample_chunk_size, num_samples)
        batch_size = single_inputs.shape[0]
        device = single_inputs.device
        conditioned_pair = self.denoiser.conditioning.condition_pair(pair, relative_position_encoding)
        if chunk_size >= num_samples:
            prepared: _PreparedEsmFold2DenoisingContext | None = _PreparedEsmFold2DenoisingContext(
                conditioned_pair,
                self.denoiser.conditioning.project_single(single_inputs, num_samples),
                *self.denoiser.atom_encoder.encode_reference(
                    reference_positions,
                    reference_space_id,
                    reference_charges,
                    reference_element_features,
                    reference_atom_name_character_features,
                    atom_to_token,
                    num_samples,
                ),
            )
            base_projected_single: Tensor | None = None
            base_reference: tuple[Tensor | NestedTensor, ...] | None = None
        else:
            prepared = None
            base_projected_single = self.denoiser.conditioning.project_single(single_inputs, 1)
            base_reference = self.denoiser.atom_encoder.encode_reference(
                reference_positions,
                reference_space_id,
                reference_charges,
                reference_element_features,
                reference_atom_name_character_features,
                atom_to_token,
                1,
            )

        sampler_config = self.config.sampler
        coordinate_dtype = self.denoiser.atom_decoder.coordinate_projection.weight.dtype
        schedule = self.inference_noise_schedule(num_sampling_steps, device, coordinate_dtype)
        if max_inference_sigma is Ellipsis:
            max_inference_sigma = sampler_config.max_inference_sigma
        if max_inference_sigma is not None:
            schedule = schedule[schedule <= float(max_inference_sigma)]
            schedule = F.pad(schedule, (1, 0), value=float(max_inference_sigma))

        applied_noise_scale = sampler_config.noise_scale if noise_scale is None else float(noise_scale)
        applied_step_scale = sampler_config.step_scale if step_scale is None else float(step_scale)

        sampled_reference_positions = repeat_batch(reference_positions, num_samples).to(dtype=coordinate_dtype)
        coordinates = schedule[0] * torch.empty_like(sampled_reference_positions).normal_(generator=generator)
        previous_denoised_coordinates: Tensor | None = None
        token_representations: Tensor | None = None
        atom_representations: Tensor | None = None

        # Schedule entries stay as tensors and are indexed per step, so sampling never synchronizes
        # them to the host. The shared step derives its own churn gate from the next noise level.
        num_steps = schedule.numel() - 1
        # The schedule is truncated at max_inference_sigma, and sampling may stop when
        # denoised-coordinate RMSD stabilizes, so the loop has a data-dependent step count.
        for step_index in range(num_steps):
            coordinates, previous_denoised_coordinates = self.center_random_augmentation(
                coordinates,
                second_coordinates=previous_denoised_coordinates,
                generator=generator,
            )

            churn_noise = torch.empty_like(coordinates).normal_(generator=generator)

            is_last_step = step_index == num_steps - 1
            request_atom_representations = return_atom_representations and (
                is_last_step or denoising_early_exit_rmsd is not None
            )
            captured: dict[str, Tensor | None] = {}

            def step_denoise(
                noisy: Tensor,
                noise_level: Tensor,
                *,
                request: bool = request_atom_representations,
                into: dict[str, Tensor | None] = captured,
            ) -> Tensor:
                if prepared is not None:
                    output = self.denoiser(
                        noisy_coordinates=noisy,
                        noise_level=noise_level,
                        reference_positions=reference_positions,
                        reference_charges=reference_charges,
                        reference_element_features=reference_element_features,
                        reference_atom_name_character_features=reference_atom_name_character_features,
                        reference_space_id=reference_space_id,
                        atom_to_token=atom_to_token,
                        single_inputs=single_inputs,
                        pair=pair,
                        relative_position_encoding=relative_position_encoding,
                        num_samples=num_samples,
                        return_token_representations=True,
                        return_atom_representations=request,
                        prepared=prepared,
                    )
                    # CUDA Graph outputs share replay storage; retain sampler-owned predictions.
                    denoised = cast(Tensor, output["denoised_coordinates"]).clone()
                    into["denoised"] = denoised
                    into["token_representations"] = cast(Tensor, output["token_representations"]).clone()
                    if request:
                        into["atom_representations"] = cast(Tensor, output["atom_intermediates"]).clone()
                    return denoised

                assert base_projected_single is not None
                assert base_reference is not None
                full_noise_level = noise_level.to(device=noisy.device).reshape(-1)
                if full_noise_level.numel() == 1:
                    full_noise_level = full_noise_level.expand(batch_size * num_samples)
                denoised_chunks: list[Tensor] = []
                token_chunks: list[Tensor] = []
                atom_chunks: list[Tensor] = []
                for sample_start in range(0, num_samples, chunk_size):
                    sample_end = min(sample_start + chunk_size, num_samples)
                    chunk_count = sample_end - sample_start
                    chunk_prepared = _PreparedEsmFold2DenoisingContext(
                        conditioned_pair,
                        repeat_batch(base_projected_single, chunk_count),
                        *(repeat_batch(item, chunk_count) for item in base_reference),
                    )
                    chunk_output = self.denoiser(
                        noisy_coordinates=_slice_interleaved_samples(
                            noisy, batch_size, num_samples, sample_start, sample_end
                        ),
                        noise_level=_slice_interleaved_samples(
                            full_noise_level, batch_size, num_samples, sample_start, sample_end
                        ),
                        reference_positions=reference_positions,
                        reference_charges=reference_charges,
                        reference_element_features=reference_element_features,
                        reference_atom_name_character_features=reference_atom_name_character_features,
                        reference_space_id=reference_space_id,
                        atom_to_token=atom_to_token,
                        single_inputs=single_inputs,
                        pair=pair,
                        relative_position_encoding=relative_position_encoding,
                        num_samples=chunk_count,
                        return_token_representations=True,
                        return_atom_representations=request,
                        prepared=chunk_prepared,
                    )
                    denoised_chunks.append(cast(Tensor, chunk_output["denoised_coordinates"]).clone())
                    token_chunks.append(cast(Tensor, chunk_output["token_representations"]).clone())
                    if request:
                        atom_chunks.append(cast(Tensor, chunk_output["atom_intermediates"]).clone())
                denoised = _concat_interleaved_samples(denoised_chunks, batch_size)
                into["denoised"] = denoised
                into["token_representations"] = _concat_interleaved_samples(token_chunks, batch_size)
                if request:
                    into["atom_representations"] = _concat_interleaved_samples(atom_chunks, batch_size)
                return denoised

            coordinates = self.sampler.step(
                step_denoise,
                coordinates,
                schedule[step_index],
                schedule[step_index + 1],
                noise=churn_noise,
                noise_scale=applied_noise_scale,
                step_scale=applied_step_scale,
            )
            denoised_coordinates = cast(Tensor, captured["denoised"])
            token_representations = cast(Tensor, captured["token_representations"])
            if request_atom_representations:
                atom_representations = captured.get("atom_representations")

            # Denoising early-exit: stop when consecutive predictions converge
            if denoising_early_exit_rmsd is not None and previous_denoised_coordinates is not None and step_index >= 1:
                aligned = _rigidly_align_coordinates(
                    source=previous_denoised_coordinates,
                    target=denoised_coordinates,
                    backend=self.backend,
                )
                coordinate_difference = denoised_coordinates - aligned
                per_sample_rmsd = coordinate_difference.square().sum(dim=-1).mean(dim=-1).sqrt()
                if per_sample_rmsd.max().item() < denoising_early_exit_rmsd:
                    coordinates = denoised_coordinates
                    previous_denoised_coordinates = denoised_coordinates
                    break

            previous_denoised_coordinates = denoised_coordinates

        result: dict[str, Tensor | None] = {
            "coordinates": coordinates,
            "token_representations": token_representations,
        }
        if return_atom_representations:
            result["atom_representations"] = atom_representations
        return result

    @staticmethod
    def _random_rotations(
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> Tensor:
        r"""Sample uniform random rotation matrices from standard normal quaternions."""
        quaternion = torch.randn((batch_size, 4), dtype=dtype, device=device, generator=generator)
        return quaternion_to_rotation(quaternion)


class EsmFold2Denoiser(nn.Module):
    r"""Denoise atom coordinates from conditioned token and pair features."""

    def __init__(
        self,
        atom_hidden_size: int = 128,
        token_hidden_size: int = 768,
        pair_size: int = 256,
        input_size: int = EsmFold2Config.input_embeddings.input_size,
        sigma_data: float = 16.0,
        fourier_embedding_size: int = 256,
        num_atom_blocks: int = 3,
        num_atom_attention_heads: int = 4,
        num_token_encoder_blocks: int = 12,
        num_token_encoder_attention_heads: int = 16,
        expansion: int = 2,
        sliding_window_size: int = 128,
        spatial_rope_base_frequency: float = 20.0,
        num_spatial_rope_pairs_per_axis: int = 2,
        num_reference_space_rope_pairs: int = 10,
        reference_space_rope_base_frequency: float = 10000.0,
        *,
        atom_feature_size: int,
        layer_norm_eps: float = EsmFold2DenoiserConfig.layer_norm_eps,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.conditioning = EsmFold2DiffusionConditioning(
            single_size=token_hidden_size,  # conditioning s output is token_hidden_size
            pair_size=pair_size,
            input_size=input_size,
            sigma_data=sigma_data,
            fourier_embedding_size=fourier_embedding_size,
            expansion=expansion,
            layer_norm_eps=layer_norm_eps,
            backend=backend,
        )
        self.preconditioner = EdmPreconditioner(sigma_data)
        self.atom_encoder = EsmFold2DenoisingAtomEncoder(
            atom_hidden_size=atom_hidden_size,
            token_hidden_size=token_hidden_size,
            num_blocks=num_atom_blocks,
            num_attention_heads=num_atom_attention_heads,
            sliding_window_size=sliding_window_size,
            expansion=2,
            spatial_rope_base_frequency=spatial_rope_base_frequency,
            num_spatial_rope_pairs_per_axis=num_spatial_rope_pairs_per_axis,
            num_reference_space_rope_pairs=num_reference_space_rope_pairs,
            reference_space_rope_base_frequency=reference_space_rope_base_frequency,
            atom_feature_size=atom_feature_size,
            backend=backend,
        )

        self.single_norm = LayerNorm(token_hidden_size, backend=backend)
        self.single_projection = nn.Linear(token_hidden_size, token_hidden_size, bias=False)
        self.token_encoder = EsmFold2DiffusionTransformerEncoder(
            hidden_size=token_hidden_size,
            pair_size=pair_size,
            num_blocks=num_token_encoder_blocks,
            num_attention_heads=num_token_encoder_attention_heads,
            conditioning_size=token_hidden_size,
            expansion=expansion,
            backend=backend,
        )
        self.token_norm = LayerNorm(token_hidden_size, backend=backend)
        self.atom_decoder = EsmFold2AtomDecoder(
            atom_hidden_size=atom_hidden_size,
            token_hidden_size=token_hidden_size,
            num_blocks=num_atom_blocks,
            num_attention_heads=num_atom_attention_heads,
            sliding_window_size=sliding_window_size,
            expansion=2,
            spatial_rope_base_frequency=spatial_rope_base_frequency,
            num_spatial_rope_pairs_per_axis=num_spatial_rope_pairs_per_axis,
            num_reference_space_rope_pairs=num_reference_space_rope_pairs,
            reference_space_rope_base_frequency=reference_space_rope_base_frequency,
            backend=backend,
        )

    def denoise(
        self,
        *,
        noisy_coordinates: Tensor,
        noise_level: Tensor,
        single_inputs: Tensor,
        conditioned_pair: Tensor,
        reference_atom_features: Tensor,
        attention_cos: Tensor,
        attention_sin: Tensor,
        expanded_atom_to_token: Tensor,
        num_samples: int = 1,
        return_token_representations: bool = False,
        return_atom_representations: bool = False,
        projected_single: Tensor | None = None,
    ) -> dict[str, Tensor | None]:
        noisy_coordinates = _esmfold2_coordinates(
            noisy_coordinates,
            dtype=self.atom_encoder.coordinate_projection.weight.dtype,
            feature="ESMFold2 denoising coordinates",
        )
        noise_level = noise_level.to(device=noisy_coordinates.device).reshape(-1)
        if projected_single is None:
            projected_single = self.conditioning.project_single(single_inputs, num_samples)
        conditioning = self.conditioning.condition_projected_single(noise_level, projected_single)

        scaled_noisy_coordinates = self.preconditioner.c_in(noise_level)[:, None, None] * noisy_coordinates

        token, atom_query_skip, atom_conditioning_skip, encoder_intermediates = self.atom_encoder.encode(
            reference_atom_features=reference_atom_features,
            attention_cos=attention_cos,
            attention_sin=attention_sin,
            expanded_atom_to_token=expanded_atom_to_token,
            token_reference=repeat_batch(single_inputs, num_samples),
            noisy_coordinates=scaled_noisy_coordinates,
            return_intermediates=return_atom_representations,
        )

        token = token + self.single_projection(self.single_norm(conditioning))
        token, _ = self.token_encoder(
            token,
            conditioning,
            conditioned_pair,
            num_samples=num_samples,
        )
        token = self.token_norm(token)

        coordinate_update, decoder_intermediates = self.atom_decoder(
            token=token,
            atom_query=atom_query_skip,
            atom_conditioning=atom_conditioning_skip,
            attention_cos=attention_cos,
            attention_sin=attention_sin,
            expanded_atom_to_token=expanded_atom_to_token,
            return_intermediates=return_atom_representations,
        )

        denoised_coordinates = (
            self.preconditioner.c_skip(noise_level)[:, None, None] * noisy_coordinates
            + self.preconditioner.c_out(noise_level)[:, None, None] * coordinate_update
        )

        atom_intermediates = (
            torch.stack(encoder_intermediates + decoder_intermediates, dim=2) if return_atom_representations else None
        )
        return {
            "denoised_coordinates": denoised_coordinates,
            "token_representations": token if return_token_representations else None,
            "atom_intermediates": atom_intermediates,
        }

    def forward(
        self,
        noisy_coordinates: Tensor,
        noise_level: Tensor,
        reference_positions: Tensor,
        reference_charges: Tensor,
        reference_element_features: Tensor,
        reference_atom_name_character_features: Tensor,
        reference_space_id: Tensor,
        atom_to_token: Tensor,
        single_inputs: Tensor,
        pair: Tensor,
        relative_position_encoding: Tensor,
        num_samples: int = 1,
        return_token_representations: bool = False,
        return_atom_representations: bool = False,
        *,
        prepared: _PreparedEsmFold2DenoisingContext | None = None,
    ) -> dict[str, Tensor | None]:
        if prepared is None:
            prepared = _PreparedEsmFold2DenoisingContext(
                self.conditioning.condition_pair(pair, relative_position_encoding),
                self.conditioning.project_single(single_inputs, num_samples),
                *self.atom_encoder.encode_reference(
                    reference_positions,
                    reference_space_id,
                    reference_charges,
                    reference_element_features,
                    reference_atom_name_character_features,
                    atom_to_token,
                    num_samples,
                ),
            )
        return self.denoise(
            noisy_coordinates=noisy_coordinates,
            noise_level=noise_level,
            single_inputs=single_inputs,
            conditioned_pair=prepared.conditioned_pair,
            reference_atom_features=prepared.reference_atom_features,
            attention_cos=prepared.attention_cos,
            attention_sin=prepared.attention_sin,
            expanded_atom_to_token=prepared.expanded_atom_to_token,
            num_samples=num_samples,
            return_token_representations=return_token_representations,
            return_atom_representations=return_atom_representations,
            projected_single=prepared.projected_single,
        )


class EsmFold2DiffusionConditioning(nn.Module):
    r"""Conditions pair and single representations on noise timestep."""

    def __init__(
        self,
        single_size: int = 768,
        pair_size: int = 256,
        input_size: int = EsmFold2Config.input_embeddings.input_size,
        sigma_data: float = 16.0,
        fourier_embedding_size: int = 256,
        expansion: int = 2,
        *,
        layer_norm_eps: float = EsmFold2DenoiserConfig.layer_norm_eps,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.sigma_data = float(sigma_data)

        self.pair_input_norm = LayerNorm(2 * pair_size, eps=layer_norm_eps, backend=backend)
        self.pair_projection = nn.Linear(2 * pair_size, pair_size, bias=False)
        self.pair_transitions = nn.ModuleList(
            Transition(
                pair_size,
                expansion=expansion,
                backend=backend,
            )
            for _ in range(2)
        )

        self.single_projection = NormalizedFeatureProjection(
            input_size, single_size, feature_size=2 * len(TOKENS) + 1, eps=layer_norm_eps
        )
        self.noise_embedding = FrozenFourierEmbedding(fourier_embedding_size)
        self.noise_norm = LayerNorm(fourier_embedding_size, eps=layer_norm_eps, backend=backend)
        self.noise_projection = nn.Linear(fourier_embedding_size, single_size, bias=False)
        self.single_transitions = nn.ModuleList(
            Transition(
                single_size,
                expansion=expansion,
                backend=backend,
            )
            for _ in range(2)
        )

    def condition_pair(
        self,
        pair: Tensor,
        relative_position_encoding: Tensor,
    ) -> Tensor:
        dtype = self.pair_projection.weight.dtype
        relative_position_encoding = relative_position_encoding.to(dtype=dtype)
        return condition_pair(
            pair.to(dtype=dtype),
            relative_position_encoding,
            norm=self.pair_input_norm,
            projection=self.pair_projection,
            transitions=self.pair_transitions,
        )

    def project_single(self, single_inputs: Tensor, num_samples: int = 1) -> Tensor:
        r"""Project the step-independent single features for each sample."""
        dtype = self.single_projection.weight.dtype
        return self.single_projection(repeat_batch(single_inputs.to(dtype=dtype), num_samples))

    def condition_single(self, noise_level: Tensor, single_inputs: Tensor, num_samples: int = 1) -> Tensor:
        r"""Condition the single features on the current noise level."""
        return self.condition_projected_single(noise_level, self.project_single(single_inputs, num_samples))

    def condition_projected_single(self, noise_level: Tensor, conditioned_single: Tensor) -> Tensor:
        r"""Add noise-level conditioning and refine the projected single features."""
        noise_level = noise_level.to(device=conditioned_single.device).reshape(-1)
        embedded_noise_level = 0.25 * torch.log((noise_level / self.sigma_data).clamp(min=1e-20))
        fourier_weight = self.noise_embedding.projection.weight
        noise_embedding = self.noise_embedding(embedded_noise_level.to(fourier_weight).reshape(-1))
        noise_embedding = self.noise_projection(self.noise_norm(noise_embedding))
        conditioned_single = conditioned_single + noise_embedding.unsqueeze(1)

        for transition in self.single_transitions:
            conditioned_single = conditioned_single + transition(conditioned_single)
        return conditioned_single

    def forward(
        self,
        noise_level: Tensor,
        single_inputs: Tensor,
        pair: Tensor,
        relative_position_encoding: Tensor,
        num_samples: int = 1,
    ) -> tuple[Tensor, Tensor]:
        conditioned_pair = self.condition_pair(pair, relative_position_encoding)
        conditioned_single = self.condition_single(
            noise_level,
            single_inputs,
            num_samples,
        )
        return conditioned_single, conditioned_pair


class EsmFold2DiffusionTransformerEncoder(nn.Module):
    r"""Diffusion denoising Transformer encoder with attention pair bias."""

    _gradient_checkpointing_func: Callable[..., Tensor]

    def __init__(
        self,
        hidden_size: int,
        pair_size: int,
        num_blocks: int,
        num_attention_heads: int,
        conditioning_size: int,
        expansion: int = 2,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = backend
        self.num_blocks = num_blocks
        self.gradient_checkpointing = False
        self.blocks = nn.ModuleList(
            EsmFold2DiffusionTransformerEncoderBlock(
                hidden_size=hidden_size,
                pair_size=pair_size,
                num_attention_heads=num_attention_heads,
                conditioning_size=conditioning_size,
                expansion=expansion,
                backend=backend,
            )
            for _ in range(num_blocks)
        )

    def forward(
        self,
        hidden: Tensor,
        conditioning: Tensor,
        pair: Tensor,
        num_samples: int = 1,
        return_intermediates: bool = False,
    ) -> tuple[Tensor, list[Tensor]]:
        intermediates: list[Tensor] = []
        for block in self.blocks:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                hidden = self._gradient_checkpointing_func(
                    block.__call__,
                    hidden,
                    conditioning,
                    pair,
                    num_samples=num_samples,
                )
            else:
                hidden = block(
                    hidden,
                    conditioning,
                    pair,
                    num_samples=num_samples,
                )
            if return_intermediates:
                intermediates.append(hidden)
        return hidden, intermediates


class EsmFold2DiffusionTransformerEncoderBlock(nn.Module):
    r"""One attention and transition residual unit in the diffusion Transformer encoder."""

    def __init__(
        self,
        hidden_size: int,
        pair_size: int,
        num_attention_heads: int,
        conditioning_size: int,
        expansion: int,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.conditioned_norm = AdaptiveLayerNorm(hidden_size, conditioning_size, backend=backend)
        self.pair_norm = LayerNorm(pair_size, eps=1e-5, backend=backend)
        self.pair_bias_projection = nn.Linear(pair_size, num_attention_heads, bias=False)
        self.attention = MultiheadAttention(
            GatedMultiheadAttentionProjection(hidden_size, num_attention_heads=num_attention_heads, query_bias=True),
            backend=backend,
        )
        self.output_gate_projection = nn.Linear(conditioning_size, hidden_size)
        self.transition = ConditionedTransition(
            hidden_size,
            conditioning_size,
            expansion,
            backend=backend,
        )

    def forward(
        self,
        hidden: Tensor,
        conditioning: Tensor,
        pair: Tensor,
        num_samples: int = 1,
    ) -> Tensor:
        pair = repeat_batch(pair, num_samples)
        bias = self.pair_bias_projection(self.pair_norm(pair))
        return conditioned_transformer_block(
            hidden,
            conditioning,
            bias,
            norm=self.conditioned_norm,
            attention=self.attention,
            output_gate_projection=self.output_gate_projection,
            transition=self.transition,
        )


class EsmFold2EdmSampler(CoordinateEdmSampler):
    r"""
    ESMFold2 EDM sampler: the noisy coordinates are rigidly realigned onto the denoiser output
    before each solver step.

    The released ESMFold2 sampler owns a truncated schedule, a convergence early exit, and a
    quaternion rigid augmentation that co-transforms the previous denoised coordinates, so
    [`EsmFold2DiffusionStructureHead`][ofoldx.models.esmfold2.model.EsmFold2DiffusionStructureHead]
    keeps the noise schedule, drives the loop, and calls
    [`step`][ofoldx.models.esmfold2.model.EsmFold2EdmSampler.step] for the shared churn,
    noise-injection, alignment, and Euler arithmetic.
    """

    def step(
        self,
        denoise: StepDenoiseFn,
        coordinates: Tensor,
        sigma_prev: Tensor,
        sigma_next: Tensor,
        *,
        noise: Tensor,
        noise_scale: float,
        step_scale: float,
    ) -> Tensor:
        r"""
        Advance one reverse-diffusion step for a caller that owns the loop.

        Args:
            denoise: Denoiser called with the noisy coordinates and their noise levels.
            coordinates: Current coordinates with the sample axis folded into the batch axis.
            sigma_prev: Noise level at the start of the step.
            sigma_next: Noise level at the end of the step.
            noise: Pre-drawn churn noise shaped like ``coordinates``.
            noise_scale: Churn-noise multiplier for this call.
            step_scale: Solver-step multiplier for this call.

        Returns:
            The advanced coordinates.
        """
        coordinates = _esmfold2_coordinates(coordinates, feature="ESMFold2 sampler coordinates")
        return self._step(
            denoise,
            coordinates,
            sigma_prev,
            sigma_next,
            coordinate_noise=noise,
            churn_rate=self.churn_rate,
            noise_scale=noise_scale,
            step_scale=step_scale,
        )

    def _align(
        self,
        noisy_coordinates: Tensor,
        denoised_coordinates: Tensor,
        *,
        atom_mask: Tensor | None = None,
    ) -> Tensor:
        r"""Rigidly align churn-noised coordinates onto the denoiser output."""
        del atom_mask
        return _rigidly_align_coordinates(
            source=noisy_coordinates,
            target=denoised_coordinates,
            backend=self.backend,
        )


class _EsmFold2ConfidenceHead(nn.Module):
    r"""Compute the pair representation and confidence scores shared by both ESMFold2 heads."""

    distance_boundaries: Tensor

    def __init__(self, config: EsmFold2Config | EsmFold2ExperimentalConfig, backend: str = "auto") -> None:
        super().__init__()
        self.backend = backend
        confidence_config = config.confidence
        single_size = config.single_size
        pair_size = config.pair_size
        input_size = config.input_embeddings.input_size

        self.input_projection = NormalizedFeatureProjection(input_size, 4 * pair_size, feature_size=2 * len(TOKENS) + 1)
        self.pair_norm = LayerNorm(pair_size, backend=backend)
        self.product_output_projection = nn.Linear(pair_size, pair_size, bias=False)
        self.distance_embedding = nn.Embedding(confidence_config.num_distogram_bins, pair_size)
        # The boundaries follow from the configuration, so they are computed rather than stored.
        # A model built on the meta device still needs real boundaries, since loading never fills them.
        buffer_device = self.distance_embedding.weight.device
        if buffer_device.type == "meta":
            buffer_device = torch.device("cpu")
        self.register_buffer(
            "distance_boundaries",
            torch.linspace(
                confidence_config.min_distance,
                confidence_config.max_distance,
                confidence_config.num_distogram_bins - 1,
                device=buffer_device,
            ),
            persistent=False,
        )

        folding_stack_config = confidence_config.folding_stack
        self.folding_stack = EsmFold2FoldingStack(
            folding_stack_config.num_blocks,
            pair_size,
            expansion=folding_stack_config.expansion,
            backend=backend,
        )
        self.row_attention_pooling = EsmFold2RowAttentionPooling(single_size, pair_size)
        self.token_to_atom_broadcast = TokenToAtomBroadcast(backend=backend)
        self.atom_to_token_mean = AtomToTokenMean(backend=backend)

        self.plddt_norm = LayerNorm(single_size, backend=backend)
        self.plddt_projection_weight = nn.Parameter(
            torch.zeros(confidence_config.max_atoms_per_token, single_size, confidence_config.num_plddt_bins)
        )

    def _atom_confidence(
        self,
        single_inputs: Tensor,
        pair: Tensor,
        coordinates: Tensor,
        token_representative_atom_index: Tensor,
        atom_to_token: Tensor,
        chain_index: Tensor,
        molecule_type: Tensor,
        relative_position_encoding: Tensor,
        token_bonds_encoding: Tensor,
        num_samples: int,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, dict[str, Tensor]]:
        r"""Compute confidence pair states and per-atom pLDDT metrics."""
        pair_left, pair_right, product_left, product_right = self.input_projection(single_inputs).chunk(4, dim=-1)

        base_pair = self.pair_norm(pair)
        base_pair = base_pair + relative_position_encoding + token_bonds_encoding
        base_pair = base_pair + pair_left.unsqueeze(2)
        base_pair = base_pair + pair_right.unsqueeze(1)
        base_pair = base_pair + self.product_output_projection(product_left.unsqueeze(2) * product_right.unsqueeze(1))

        pair = repeat_batch(base_pair, num_samples)
        expanded_atom_to_token = repeat_batch(atom_to_token, num_samples)
        expanded_representative_atom_index = repeat_batch(token_representative_atom_index, num_samples).long()

        representative_coordinates = _gather_representative_atom_coordinates(
            coordinates,
            expanded_representative_atom_index,
        )
        representative_distances = torch.linalg.vector_norm(
            representative_coordinates.unsqueeze(-2) - representative_coordinates.unsqueeze(-3),
            dim=-1,
        )
        distogram_bins = (representative_distances.unsqueeze(-1) > self.distance_boundaries).sum(dim=-1).long()
        pair = pair + self.distance_embedding(distogram_bins)

        pair = pair + self.folding_stack(pair)
        single = self.row_attention_pooling(pair)

        atom_single = self.token_to_atom_broadcast(
            single,
            expanded_atom_to_token,
        )
        intra_token_index = _compute_intra_token_index(expanded_atom_to_token)
        intra_token_index = intra_token_index.clamp(max=self.plddt_projection_weight.shape[0] - 1)
        plddt_logits = self._project_atom_scores(
            self.plddt_norm(atom_single), intra_token_index, self.plddt_projection_weight
        )
        plddt_per_atom = plddt_from_logits(plddt_logits)

        plddt = self.atom_to_token_mean(
            plddt_per_atom.unsqueeze(-1),
            expanded_atom_to_token,
            single,
        ).squeeze(-1)
        mean_plddt = plddt_per_atom.mean(dim=-1)

        expanded_type = repeat_batch(molecule_type, num_samples)
        expanded_chain_index = repeat_batch(chain_index, num_samples)
        is_ligand = (expanded_type == _NONPOLYMER_ID).to(plddt_per_atom.dtype)
        iplddt_weight = interface_confidence_weights(
            representative_distances, expanded_chain_index, is_ligand, torch.ones_like(expanded_type, dtype=torch.bool)
        )
        iplddt_weight_atoms = self.token_to_atom_broadcast(
            iplddt_weight.unsqueeze(-1),
            expanded_atom_to_token,
        ).squeeze(-1)
        complex_iplddt = weighted_mean(plddt_per_atom, iplddt_weight_atoms, backend=self.backend)

        plddt_ca = _gather_representative_atom_coordinates(
            plddt_per_atom.unsqueeze(-1), expanded_representative_atom_index
        ).squeeze(-1)
        return (
            pair,
            atom_single,
            intra_token_index,
            expanded_chain_index,
            {
                "plddt_logits": plddt_logits,
                "plddt": plddt,
                "plddt_per_atom": plddt_per_atom,
                "plddt_ca": plddt_ca,
                "mean_plddt": mean_plddt,
                "complex_iplddt": complex_iplddt,
            },
        )

    @staticmethod
    def _project_atom_scores(atom_single: Tensor, intra_token_index: Tensor, weight: Tensor) -> Tensor:
        r"""Project atom representations with intra-token-indexed weights."""
        if isinstance(intra_token_index, NestedTensor):
            weight = intra_token_index.packed_with_static_tail(weight[intra_token_index.values()])
        else:
            weight = weight[intra_token_index]
        return torch.einsum("...c,...cb->...b", atom_single, weight)

    def _tm_scores(self, pae_logits: Tensor, chain_index: Tensor, num_chains: int) -> dict[str, Tensor]:
        r"""Compute pTM, ipTM, and chain-pair TM scores from PAE logits."""
        num_pae_bins = pae_logits.shape[-1]
        bin_width = 32.0 / num_pae_bins
        bin_centers = torch.arange(0.5 * bin_width, 32.0, bin_width, device=pae_logits.device, dtype=pae_logits.dtype)
        num_residues = torch.ones_like(chain_index, dtype=pae_logits.dtype).sum(-1, keepdim=True)
        tm_expected = tm_weight_from_pae(pae_logits, num_residues.unsqueeze(-1), bin_centers=bin_centers)

        ptm = predicted_tm_score(tm_expected, backend=self.backend)

        interchain_mask = (chain_index.unsqueeze(-1) != chain_index.unsqueeze(-2)).to(tm_expected.dtype)
        iptm = predicted_tm_score(tm_expected, pair_weights=interchain_mask, backend=self.backend)

        chain_pair_iptm = chain_pair_tm_scores(tm_expected, chain_index, range(num_chains), backend=self.backend)
        chain_pair_mean_tm = chain_pair_mean_tm_scores(
            tm_expected, chain_index, range(num_chains), backend=self.backend
        )
        return {
            "ptm": ptm,
            "iptm": iptm,
            "chain_pair_iptm": chain_pair_iptm,
            "chain_pair_mean_tm": chain_pair_mean_tm,
        }


class EsmFold2ConfidenceHead(_EsmFold2ConfidenceHead):
    r"""Predict pLDDT, PAE, PDE, and resolved-atom probability for flattened samples."""

    def __init__(self, config: EsmFold2Config, backend: str = "auto") -> None:
        super().__init__(config, backend=backend)
        confidence_config = config.confidence
        single_size = config.single_size
        pair_size = config.pair_size

        self.pae_norm = LayerNorm(pair_size, backend=backend)
        self.pae_projection = nn.Linear(pair_size, confidence_config.num_pae_bins, bias=False)

        self.pde_norm = LayerNorm(pair_size, backend=backend)
        self.pde_projection = nn.Linear(pair_size, confidence_config.num_pde_bins, bias=False)

        self.resolved_norm = LayerNorm(single_size, backend=backend)
        # 2 = resolved logits ([unresolved, resolved]).
        self.resolved_projection_weight = nn.Parameter(
            torch.zeros(confidence_config.max_atoms_per_token, single_size, 2)
        )

    def forward(
        self,
        single_inputs: Tensor,
        pair: Tensor,
        coordinates: Tensor,
        token_representative_atom_index: Tensor,
        atom_to_token: Tensor,
        chain_index: Tensor,
        molecule_type: Tensor,
        relative_position_encoding: Tensor,
        token_bonds_encoding: Tensor,
        num_samples: int = 1,
    ) -> dict[str, Tensor]:
        coordinates = _esmfold2_coordinates(coordinates, feature="ESMFold2 confidence coordinates")
        pair, atom_single, intra_token_index, expanded_chain_index, atom_scores = self._atom_confidence(
            single_inputs,
            pair,
            coordinates,
            token_representative_atom_index,
            atom_to_token,
            chain_index,
            molecule_type,
            relative_position_encoding,
            token_bonds_encoding,
            num_samples,
        )

        pae_logits = self.pae_projection(self.pae_norm(pair))
        pae = categorical_mean(pae_logits, start=0.0, end=32.0)
        pde_logits = self.pde_projection(self.pde_norm(pair))
        pde = categorical_mean(pde_logits, start=0.0, end=32.0)
        resolved_logits = self._project_atom_scores(
            self.resolved_norm(atom_single), intra_token_index, self.resolved_projection_weight
        )
        max_chain_index = int(expanded_chain_index.max().item()) if pair.shape[0] else 0
        return {
            **atom_scores,
            "pae_logits": pae_logits,
            "pae": pae,
            "pde_logits": pde_logits,
            "pde": pde,
            "resolved_logits": resolved_logits,
            **self._tm_scores(pae_logits, expanded_chain_index, max_chain_index + 1),
        }


class EsmFold2ExperimentalConfidenceHead(_EsmFold2ConfidenceHead):
    r"""Predict pLDDT and PAE for samples of the experimental recurrent ESMFold2 graph."""

    def __init__(self, config: EsmFold2ExperimentalConfig, backend: str = "auto") -> None:
        super().__init__(config, backend=backend)
        self.pae_projection = nn.Linear(config.pair_size, config.confidence.num_pae_bins, bias=False)

    def forward(
        self,
        single_inputs: Tensor,
        pair: Tensor,
        coordinates: Tensor,
        token_representative_atom_index: Tensor,
        atom_to_token: Tensor,
        chain_index: Tensor,
        molecule_type: Tensor,
        relative_position_encoding: Tensor,
        token_bonds_encoding: Tensor,
    ) -> dict[str, Tensor]:
        coordinates = _esmfold2_coordinates(coordinates, feature="ESMFold2 confidence coordinates")
        batch_size, num_samples = coordinates.shape[:2]
        coordinates = flatten_batch(coordinates)
        pair, _, _, expanded_chain_index, atom_scores = self._atom_confidence(
            single_inputs,
            pair,
            coordinates,
            token_representative_atom_index,
            atom_to_token,
            chain_index,
            molecule_type,
            relative_position_encoding,
            token_bonds_encoding,
            num_samples,
        )

        pae_logits = self.pae_projection(pair)
        pae = categorical_mean(pae_logits, start=0.0, end=32.0)
        num_chains = int(expanded_chain_index.max().item()) + 1
        scores = {
            **atom_scores,
            "pae_logits": pae_logits,
            "pae": pae,
            **self._tm_scores(pae_logits, expanded_chain_index, num_chains),
        }
        return {name: unflatten_batch(value, (batch_size, num_samples)) for name, value in scores.items()}


def _residue_type_features(
    residue_type_ids: Tensor,
    residue_type_probabilities: Tensor | None,
    dtype: torch.dtype,
) -> Tensor:
    r"""Return continuous residue probabilities when provided, otherwise one-hot encode residue IDs."""
    if residue_type_probabilities is not None:
        return residue_type_probabilities
    return F.one_hot(residue_type_ids.long(), num_classes=len(TOKENS)).to(dtype)


def _maybe_subsample_msa(
    msa_tokens: Tensor,
    msa_mask: Tensor | None,
    has_deletion: Tensor | None,
    deletion_value: Tensor | None,
    *,
    max_depth: int | None,
    enabled: bool,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor | None, Tensor | None, Tensor | None]:
    r"""Randomly subsample the MSA to at most ``max_depth`` rows while keeping query row 0."""
    if not enabled or max_depth is None:
        return msa_tokens, msa_mask, has_deletion, deletion_value
    if isinstance(msa_tokens, NestedTensor):
        sizes = msa_tokens.element_sizes(device="cpu", dtype=torch.long)
        if bool((sizes[:, 0] <= max(max_depth, 1)).all()):
            return msa_tokens, msa_mask, has_deletion, deletion_value
        selected_indices = []
        for depth in sizes[:, 0].tolist():
            if depth <= 1 or depth <= max_depth:
                selected_indices.append(torch.arange(depth, dtype=torch.long, device=msa_tokens.device))
            else:
                idx = torch.zeros(max_depth, dtype=torch.long, device=msa_tokens.device)
                perm = torch.randperm(depth - 1, device=msa_tokens.device, generator=generator)[: max_depth - 1]
                idx[1:] = perm + 1
                selected_indices.append(idx.sort().values)

        def _select_nested(value: Tensor | None) -> Tensor | None:
            if value is None:
                return None
            assert isinstance(value, NestedTensor)
            return NestedTensor(
                [item.index_select(0, idx) for item, idx in zip(value, selected_indices, strict=True)],
                ragged_dims=value.ragged_dims,
                batch_first=value.batch_first,
                padding_value=value.padding_value,
                mask_value=value.mask_value,
            )

        return (
            cast(Tensor, _select_nested(msa_tokens)),
            _select_nested(msa_mask),
            _select_nested(has_deletion),
            _select_nested(deletion_value),
        )
    depth = msa_tokens.size(1)
    if depth <= 1 or depth <= max_depth:
        return msa_tokens, msa_mask, has_deletion, deletion_value
    indices = torch.zeros(max_depth, dtype=torch.long, device=msa_tokens.device)
    perm = torch.randperm(depth - 1, device=msa_tokens.device, generator=generator)[: max_depth - 1]
    indices[1:] = perm + 1
    indices = indices.sort().values
    msa_tokens = msa_tokens[:, indices]
    if msa_mask is not None:
        msa_mask = msa_mask[:, indices]
    if has_deletion is not None:
        has_deletion = has_deletion[:, indices]
    if deletion_value is not None:
        deletion_value = deletion_value[:, indices]
    return msa_tokens, msa_mask, has_deletion, deletion_value


def _maybe_apply_msa_column_masking(
    msa_mask: Tensor | None,
    rate: float,
    generator: torch.Generator | None = None,
) -> Tensor | None:
    r"""Mask fraction ``rate`` of MSA columns in non-query rows while keeping query row 0."""
    if msa_mask is None or rate <= 0.0:
        return msa_mask
    if isinstance(msa_mask, NestedTensor):
        sizes = msa_mask.element_sizes(device=msa_mask.device, dtype=torch.long)
        if bool((sizes[:, 0] <= 1).all()):
            return msa_mask
        total_cols = int(sizes[:, 1].sum().item())
        col_keep = torch.rand(total_cols, device=msa_mask.device, generator=generator) >= rate
        cell_batch = msa_mask.packed_batch_indices(device=msa_mask.device, dtype=torch.long)
        cell_offsets = msa_mask.packed_offsets(device=msa_mask.device, dtype=torch.long)
        local = torch.arange(msa_mask.values().shape[0], device=msa_mask.device, dtype=torch.long) - (
            cell_offsets.index_select(0, cell_batch)
        )
        lengths = sizes[:, 1].index_select(0, cell_batch)
        row = local // lengths
        col = local % lengths
        col_offsets = F.pad(sizes[:, 1].cumsum(0), (1, 0))[:-1]
        keep = (row == 0) | col_keep.index_select(0, col_offsets.index_select(0, cell_batch) + col)
        return msa_mask.packed_with_static_tail(msa_mask.values().bool() & keep)
    if msa_mask.size(1) <= 1:
        return msa_mask
    B, _M, L = msa_mask.shape
    col_keep = torch.rand(B, L, device=msa_mask.device, generator=generator) >= rate
    masked = msa_mask.bool() & col_keep.unsqueeze(1)
    masked[:, 0, :] = msa_mask[:, 0, :].bool()
    return masked


def _gather_representative_atom_coordinates(
    coordinates: Tensor | NestedTensor, representative_atom_index: Tensor
) -> Tensor:
    r"""Gather representative atom values for each token across dense or nested atom axes."""
    if isinstance(coordinates, NestedTensor):
        atom_offsets = coordinates.packed_offsets(device=coordinates.device, dtype=torch.long)
        if isinstance(representative_atom_index, NestedTensor):
            token_batch = representative_atom_index.packed_batch_indices(device=coordinates.device, dtype=torch.long)
            packed_index = representative_atom_index.values() + atom_offsets.index_select(0, token_batch)
            return representative_atom_index.packed_with_static_tail(coordinates.values()[packed_index])
        packed_index = representative_atom_index + atom_offsets[:-1, None]
        return coordinates.values()[packed_index]
    coordinate_index = representative_atom_index.unsqueeze(-1).expand(-1, -1, coordinates.size(-1))
    return torch.gather(coordinates, 1, coordinate_index)


def _compute_intra_token_index(atom_to_token: Tensor) -> Tensor:
    r"""Compute the zero-based local atom index within each contiguous token group."""
    if isinstance(atom_to_token, NestedTensor):
        values = atom_to_token.values()
        if values.numel() == 0:
            return torch.zeros_like(atom_to_token)
        batch = atom_to_token.packed_batch_indices(device=values.device, dtype=torch.long)
        same_as_prev = F.pad((values[1:] == values[:-1]) & (batch[1:] == batch[:-1]), (1, 0), value=False)
        positions = torch.arange(1, values.numel() + 1, device=values.device, dtype=values.dtype)
        group_start = torch.cummax(positions.masked_fill(same_as_prev, 0), dim=0).values
        return atom_to_token.packed_with_static_tail(positions - group_start)
    same_as_prev = F.pad(atom_to_token[:, 1:] == atom_to_token[:, :-1], (1, 0), value=False)
    ones = torch.ones_like(atom_to_token)
    cumsum = torch.cumsum(ones, dim=-1)
    group_start = cumsum.masked_fill(same_as_prev, 0)
    group_start = torch.cummax(group_start, dim=-1).values
    return cumsum - group_start


def _compute_msa_profile(msa_tokens: Tensor, msa_mask: Tensor | None, *, dtype: torch.dtype) -> Tensor:
    r"""Compute per-column MSA token frequencies without materializing a full one-hot volume."""
    if isinstance(msa_tokens, NestedTensor):
        device = msa_tokens.device
        sizes = msa_tokens.element_sizes(device=device, dtype=torch.long)
        lengths = sizes[:, 1]
        total_cols = int(lengths.sum().item())
        counts = torch.zeros(total_cols, len(TOKENS), device=device, dtype=dtype)
        cell_batch = msa_tokens.packed_batch_indices(device=device, dtype=torch.long)
        cell_offsets = msa_tokens.packed_offsets(device=device, dtype=torch.long)
        cell_local = torch.arange(msa_tokens.values().shape[0], device=device, dtype=torch.long) - (
            cell_offsets.index_select(0, cell_batch)
        )
        col_offsets = F.pad(lengths.cumsum(0), (1, 0))[:-1]
        global_col = col_offsets.index_select(0, cell_batch) + (cell_local % lengths.index_select(0, cell_batch))
        flat_index = global_col * len(TOKENS) + msa_tokens.values().long()
        if msa_mask is not None:
            assert isinstance(msa_mask, NestedTensor)
            weights = msa_mask.values().to(dtype)
            counts.view(-1).scatter_add_(0, flat_index, weights)
            denom = (
                torch.zeros(total_cols, device=device, dtype=dtype)
                .scatter_add_(0, global_col, weights)
                .unsqueeze(-1)
                .clamp(min=1)
            )
            profile_values = counts / denom
        else:
            counts.view(-1).scatter_add_(0, flat_index, torch.ones_like(flat_index, dtype=dtype))
            denom = sizes[:, 0].to(dtype=dtype).repeat_interleave(lengths).unsqueeze(-1).clamp(min=1)
            profile_values = counts / denom
        shapes = tuple(torch.Size((int(length), len(TOKENS))) for length in lengths.cpu().tolist())
        return NestedTensor.from_concatenated(
            profile_values,
            shapes,
            ragged_dims=(0,),
            batch_first=msa_tokens.batch_first,
            padding_value=0.0,
            mask_value=msa_tokens.mask_value,
        )
    batch_size, msa_depth, num_tokens = msa_tokens.shape
    counts = torch.zeros(batch_size, num_tokens, len(TOKENS), device=msa_tokens.device, dtype=dtype)
    token_index = msa_tokens.long().transpose(1, 2)
    if msa_mask is not None:
        weights = msa_mask.to(dtype).transpose(1, 2)
        counts.scatter_add_(2, token_index, weights)
        return counts / weights.sum(dim=2, keepdim=True).clamp(min=1)
    counts.scatter_add_(2, token_index, torch.ones_like(token_index, dtype=dtype))
    return counts / msa_depth


def _slice_interleaved_samples(
    value: Tensor | NestedTensor,
    batch_size: int,
    num_samples: int,
    sample_start: int,
    sample_end: int,
) -> Tensor | NestedTensor:
    r"""Select ``[sample_start:sample_end]`` from a flattened ``(B*S, ...)`` batch."""
    if isinstance(value, NestedTensor):
        indices = torch.arange(batch_size, device=value.device).unsqueeze(1) * num_samples + torch.arange(
            sample_start, sample_end, device=value.device
        ).unsqueeze(0)
        return value[indices.reshape(-1)]
    return value.unflatten(0, (batch_size, num_samples))[:, sample_start:sample_end].flatten(0, 1)


def _concat_interleaved_samples(chunks: list[Tensor], batch_size: int) -> Tensor:
    r"""Concatenate flattened ``(B*S_chunk, ...)`` chunks back into ``(B*S, ...)`` order."""
    if len(chunks) == 1:
        return chunks[0]
    first = chunks[0]
    if isinstance(first, NestedTensor):
        counts = torch.tensor([len(chunk) // batch_size for chunk in chunks], device=first.device, dtype=torch.long)
        total = int(counts.sum())
        chunk_starts = (counts.cumsum(0) - counts) * batch_size
        chunk_id = torch.repeat_interleave(torch.arange(len(chunks), device=first.device), counts)
        chunk_offsets = counts.cumsum(0) - counts
        within = torch.arange(total, device=first.device) - chunk_offsets[chunk_id]
        batches = torch.arange(batch_size, device=first.device).unsqueeze(1)
        indices = chunk_starts[chunk_id].unsqueeze(0) + batches * counts[chunk_id].unsqueeze(0) + within.unsqueeze(0)
        return torch.cat(chunks, dim=0)[indices.reshape(-1)]
    return torch.cat([chunk.unflatten(0, (batch_size, -1)) for chunk in chunks], dim=1).flatten(0, 1)


def _apply_rotary_emb_3d(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    r"""Apply three-dimensional rotary position embeddings to query or key heads."""
    rotary_size = cos.shape[-1] * 2
    cos = torch.cat((cos, cos), dim=-1).unsqueeze(-2)
    sin = torch.cat((sin, sin), dim=-1).unsqueeze(-2)
    rotary = x[..., :rotary_size]
    rotary_left, rotary_right = rotary.chunk(2, dim=-1)
    rotated = torch.cat((-rotary_right, rotary_left), dim=-1)
    return torch.cat(
        [rotary * cos + rotated * sin, x[..., rotary_size:]],
        dim=-1,
    )


def _build_3d_rope(
    reference_positions: Tensor,
    reference_space_id: Tensor,
    head_size: int,
    num_spatial_pairs_per_axis: int = 4,
    num_reference_space_pairs: int = 2,
    spatial_base_frequency: float = 10000.0,
    reference_space_base_frequency: float = 10.0,
) -> tuple[Tensor, Tensor]:
    r"""Build cos/sin for 3D RoPE + reference-space RoPE in ``reference_positions.dtype``."""
    device = reference_positions.device
    output_dtype = reference_positions.dtype
    work_dtype = output_dtype
    half_head_size = head_size // 2
    num_spatial_pairs = 3 * num_spatial_pairs_per_axis

    spatial_inverse_frequency = 1.0 / (
        spatial_base_frequency
        ** (torch.arange(0, num_spatial_pairs_per_axis, dtype=work_dtype, device=device) / num_spatial_pairs_per_axis)
    )
    reference_space_inverse_frequency = 1.0 / (
        reference_space_base_frequency
        ** (torch.arange(0, num_reference_space_pairs, dtype=work_dtype, device=device) / num_reference_space_pairs)
    )

    spatial_frequencies = (reference_positions.to(dtype=work_dtype).unsqueeze(-1) * spatial_inverse_frequency).flatten(
        -2
    )
    reference_space_frequencies = reference_space_id.to(dtype=work_dtype).unsqueeze(-1) * (
        reference_space_inverse_frequency
    )

    num_active_pairs = num_spatial_pairs + num_reference_space_pairs
    frequencies = torch.cat([spatial_frequencies, reference_space_frequencies], dim=-1)

    if num_active_pairs < half_head_size:
        frequencies = F.pad(frequencies, (0, half_head_size - num_active_pairs))
    return frequencies.cos().to(dtype=output_dtype), frequencies.sin().to(dtype=output_dtype)


def _qk_norm(x: Tensor) -> Tensor:
    r"""Apply RMS normalization along the per-head feature dimension."""
    return F.rms_norm(x, (x.size(-1),)).to(x.dtype)


def _compute_esmc_hidden_states(
    esmc: EsmCModel,
    esm_tokens: Tensor,
    esm_mask: Tensor,
    token_to_esmc: Tensor,
    token_has_esmc: Tensor,
    *,
    language_model_mask_probability: float = 0.0,
    generator: torch.Generator | None = None,
) -> Tensor:
    r"""Run ESMC over canonical ``TOKENS`` ids and gather per-layer states in structure-token order."""
    if isinstance(esm_tokens, NestedTensor):
        assert isinstance(esm_mask, NestedTensor)
        assert isinstance(token_to_esmc, NestedTensor)
        assert isinstance(token_has_esmc, NestedTensor)
        flat_tokens = esm_tokens.values()
        flat_mask = esm_mask.values()
        if language_model_mask_probability > 0.0:
            special_tokens = (flat_tokens == TOKEN_INDEX["<cls>"]) | (flat_tokens == TOKEN_INDEX["<eos>"]) | ~flat_mask
            positions_to_mask = (
                torch.rand(flat_tokens.shape, device=flat_tokens.device, generator=generator)
                < language_model_mask_probability
            ) & ~special_tokens
            flat_tokens = flat_tokens.masked_fill(positions_to_mask, TOKEN_INDEX["<mask>"])
        chain_lengths = esm_mask.sum(dim=-1).values()
        chain_shapes = tuple(torch.Size((int(length),)) for length in chain_lengths.cpu().tolist())
        chain_tokens = NestedTensor.from_concatenated(flat_tokens[flat_mask], chain_shapes, ragged_dims=(0,))
        with torch.no_grad():
            output = esmc(
                input_ids=chain_tokens,
                output_hidden_states=True,
                return_dict=True,
            )
            recorded = output.hidden_states
            assert recorded is not None
            layers = (*recorded[:-1], output.last_hidden_state)
            hidden_values = torch.stack([layer.values() for layer in layers], dim=1)
            esm_offsets = esm_tokens.packed_offsets(device=flat_tokens.device, dtype=torch.long)
            token_batch = token_to_esmc.packed_batch_indices(device=flat_tokens.device, dtype=torch.long)
            global_grid_index = esm_offsets.index_select(0, token_batch) + token_to_esmc.values()
            valid_index = (flat_mask.cumsum(0) - 1).clamp_min(0).index_select(0, global_grid_index)
            gathered = hidden_values.index_select(0, valid_index)
            gathered = gathered * token_has_esmc.values()[:, None, None].to(gathered.dtype)
            return token_to_esmc.packed_with_static_tail(gathered)
    if language_model_mask_probability > 0.0:
        special_tokens = (esm_tokens == TOKEN_INDEX["<cls>"]) | (esm_tokens == TOKEN_INDEX["<eos>"]) | ~esm_mask
        positions_to_mask = (
            torch.rand(
                esm_tokens.shape,
                device=esm_tokens.device,
                generator=generator,
            )
            < language_model_mask_probability
        ) & ~special_tokens
        esm_tokens = esm_tokens.masked_fill(positions_to_mask, TOKEN_INDEX["<mask>"])

    language_model_sequence_index = torch.zeros_like(esm_tokens).masked_fill(
        ~esm_mask,
        -1,
    )
    with torch.no_grad():
        output = esmc(
            input_ids=esm_tokens,
            sequence_id=language_model_sequence_index,
            output_hidden_states=True,
            return_dict=True,
        )
        recorded = output.hidden_states
        assert recorded is not None
        layers = (*recorded[:-1], output.last_hidden_state)
        hidden_states = torch.stack(layers, dim=2)
        hidden_states = hidden_states.flatten(0, 1).unsqueeze(0)
        hidden_states = hidden_states.expand(token_to_esmc.shape[0], -1, -1, -1)
        index = token_to_esmc[:, :, None, None].expand(
            -1,
            -1,
            hidden_states.shape[2],
            hidden_states.shape[3],
        )
        gathered = torch.gather(hidden_states, 1, index)
        return gathered * token_has_esmc[:, :, None, None].to(gathered.dtype)


def _dropout(input: Tensor, p: float, generator: torch.Generator | None) -> Tensor:
    r"""Apply stateless or generator-seeded dropout in functional training mode."""
    # Forking the caller's own stream would undo dropout's random draws on exit.
    if (
        generator is None
        or (input.is_cpu and generator is torch.default_generator)
        or (input.is_cuda and generator is torch.cuda.default_generators[input.get_device()])
    ):
        return F.dropout(input, p=p, training=True)
    if p == 0.0:
        return input
    if p == 1.0:
        return torch.zeros_like(input)
    if input.is_cuda:
        with torch.random.fork_rng(devices=[input.device]):
            torch.cuda.set_rng_state(generator.get_state(), input.device)
            output = F.dropout(input, p=p, training=True)
            generator.set_state(torch.cuda.get_rng_state(input.device))
        return output
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(generator.get_state())
        output = F.dropout(input, p=p, training=True)
        generator.set_state(torch.get_rng_state())
    return output


def _rigidly_align_coordinates(
    *,
    source: Tensor,
    target: Tensor,
    backend: str = "auto",
) -> Tensor:
    r"""Rigidly align coordinates with SVD promoted for the alignment kernel and cast back to ``source.dtype``."""
    work_dtype = torch.promote_types(source.dtype, torch.float32)
    aligned = weighted_rigid_align(
        source=source.to(dtype=work_dtype),
        target=target.to(dtype=work_dtype),
        weight=torch.ones_like(source[..., 0], dtype=work_dtype),
        backend=backend,
    )
    return aligned.to(dtype=source.dtype)


def _esmfold2_coordinates(
    coordinates: Tensor, *, dtype: torch.dtype | None = None, feature: str = "ESMFold2 coordinates"
) -> Tensor:
    r"""Project ESM's unpadded, complete model coordinate fields."""
    if coordinates.dim() == 0 or coordinates.shape[-1] != 3:
        fail("value_invalid", RequestRef(feature, str(tuple(coordinates.shape))))
    return project_model_coordinates(
        coordinates, torch.ones_like(coordinates[..., 0], dtype=torch.bool), dtype=dtype, feature=feature
    )


def _lower_feature_carrier(values: Tensor, available: Tensor | None, *, dtype: torch.dtype) -> Tensor:
    r"""Mask unavailable entries and lower integer or Boolean feature carriers to ``dtype``."""
    if values.is_complex():
        return values
    masked = values if available is None else torch.where(available, values, 0)
    if masked.is_floating_point():
        return masked
    return masked.to(dtype=dtype)


def _initialize_esmfold2_modules(root: nn.Module) -> None:
    r"""Initialize zeroed projections and gate biases across shared ESMFold2 blocks."""
    for module in root.modules():
        if isinstance(module, EsmFold2AtomBlock):
            nn.init.zeros_(module.adaptive_norm_projection.weight)
        elif isinstance(module, EsmFold2Denoiser):
            nn.init.zeros_(module.single_projection.weight)
        elif isinstance(module, EsmFold2DiffusionTransformerEncoderBlock):
            nn.init.zeros_(module.output_gate_projection.weight)
            nn.init.constant_(module.output_gate_projection.bias, -2.0)
            nn.init.zeros_(module.transition.conditioning_gate_projection.weight)
            nn.init.constant_(module.transition.conditioning_gate_projection.bias, -2.0)
        elif isinstance(module, _EsmFold2ConfidenceHead):
            nn.init.zeros_(module.plddt_projection_weight)
            if isinstance(module, EsmFold2ConfidenceHead):
                nn.init.zeros_(module.resolved_projection_weight)
        elif isinstance(module, EsmFold2LanguageModelPairEncoder):
            nn.init.zeros_(module.layer_weights)


# MultiMolecule's 37-class protein vocabulary in checkpoint row order.
_ESMC_VOCABULARY = (
    "<pad>",
    "<cls>",
    "<eos>",
    "<unk>",
    "<mask>",
    "<null>",
    *"ACDEFGHIKLMNPQRSTVWYXZBJUO",
    *"|.*-?",
)
_ESMC_ALIASES = {token: "X" for token in TOKENS if token not in _ESMC_VOCABULARY}


def _esmc_vocabulary(vocab_size: int) -> tuple[tuple[str, ...], dict[str, str]]:
    r"""Return the checkpoint vocabulary and canonical aliases for one ESMC token-axis width."""
    if vocab_size == len(_ESMC_VOCABULARY):
        return _ESMC_VOCABULARY, _ESMC_ALIASES
    if vocab_size == len(TOKENS):
        return TOKENS, {}
    raise RuntimeError(
        f"Unsupported ESMC vocabulary size {vocab_size}; expected {len(_ESMC_VOCABULARY)} or {len(TOKENS)}"
    )


def _is_esmc_vocabulary_tensor(name: str) -> bool:
    r"""Whether one ESMC parameter is indexed by the token vocabulary on its first axis."""
    return name.endswith(
        (
            "embeddings.word_embeddings.weight",
            "lm_head.decoder.weight",
            "lm_head.decoder.bias",
            "lm_head.bias",
        )
    )


def canonicalize_esmc_state_dict(state: Mapping[str, Tensor], *, vocab_size: int) -> dict[str, Tensor]:
    r"""
    Expand ESMC token embeddings and masked-language-model head tensors onto the 72 canonical classes.

    MultiMolecule's 37-class protein vocabulary is regenerated with ``canonical_word_embeddings``:
    known rows are copied, upstream ambiguity codes average their member rows, and canonical classes
    absent upstream (RNA, DNA and ``OTHER``) alias the ``X`` row. Tensors already on ``TOKENS`` are
    validated and kept on that axis. Keys, dtypes, and non-vocabulary tensors are preserved.
    """
    vocabulary, aliases = _esmc_vocabulary(vocab_size)
    converted = dict(state)
    for name, tensor in state.items():
        if not _is_esmc_vocabulary_tensor(name):
            continue
        if tensor.ndim == 0 or tensor.shape[0] != len(vocabulary):
            raise RuntimeError(
                f"ESMC token tensor {name!r} has shape {tuple(tensor.shape)}; "
                f"expected first dimension {len(vocabulary)}"
            )
        (expanded,) = canonical_word_embeddings(tensor, vocabulary=vocabulary, aliases=aliases)
        converted[name] = expanded
    return converted


def canonicalize_esmc_masked_lm_state(
    state: Mapping[str, Tensor], *, vocab_size: int
) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    r"""
    Expand a MultiMolecule ESMC masked-language-model state and split it into trunk and head mappings.

    Trunk keys match ``EsmFold2ExperimentalModel.esmc`` and head keys match ``esmc_lm_head``. The head
    mapping keeps the canonical ``bias`` and drops the duplicate ``decoder.bias`` registration removed
    by the model.
    """
    converted = canonicalize_esmc_state_dict(state, vocab_size=vocab_size)
    trunk: dict[str, Tensor] = {}
    head: dict[str, Tensor] = {}
    for name, tensor in converted.items():
        if name.startswith("model."):
            trunk[name.removeprefix("model.")] = tensor
        elif name.startswith("lm_head."):
            suffix = name.removeprefix("lm_head.")
            if suffix != "decoder.bias":
                head[suffix] = tensor
        else:
            raise RuntimeError(f"Unexpected ESMC masked-language-model tensor {name!r}")
    return trunk, head


def _esmc_config_is_canonical(config: EsmCConfig) -> bool:
    r"""Whether an ESMC configuration already uses the canonical token vocabulary and special ids."""
    return (
        config.vocab_size == len(TOKENS)
        and config.pad_token_id == TOKEN_INDEX["<pad>"]
        and config.bos_token_id == TOKEN_INDEX["<cls>"]
        and config.eos_token_id == TOKEN_INDEX["<eos>"]
        and config.unk_token_id == TOKEN_INDEX["<unk>"]
        and config.mask_token_id == TOKEN_INDEX["<mask>"]
        and config.null_token_id == TOKEN_INDEX["<null>"]
    )


def _esmc_has_meta(module: torch.nn.Module) -> bool:
    r"""Whether a module carries meta parameters, as in the referenced-ESMC conversion path."""
    return any(parameter.is_meta for parameter in module.parameters())


def canonicalize_esmc_model(esmc: EsmCModel) -> EsmCModel:
    r"""
    Return an ESMC trunk whose token embedding is expanded onto the canonical 72-class axis.

    Already-canonical trunks are returned unchanged. MultiMolecule protein-vocabulary trunks are
    rebuilt with a canonical ``EsmCConfig`` and the converted state, preserving dtype and meta status.
    """
    if _esmc_config_is_canonical(esmc.config):
        return esmc
    target_config = canonical_esmc_config(esmc.config)
    state = canonicalize_esmc_state_dict(esmc.state_dict(), vocab_size=esmc.config.vocab_size)
    context = init_empty_weights(include_buffers=False) if _esmc_has_meta(esmc) else nullcontext()
    with context:
        model = EsmCModel(target_config, add_pooling_layer=getattr(esmc, "pooler", None) is not None)
    model.load_state_dict(state, strict=True, assign=True)
    model.eval()
    return model


def canonicalize_esmc_masked_language_model(esmc: EsmCForMaskedLM) -> EsmCForMaskedLM:
    r"""
    Return an ESMC masked-language model with canonical token embeddings and LM head rows.

    Already-canonical models are returned unchanged. MultiMolecule protein-vocabulary models are
    rebuilt on ``canonical_esmc_config`` with the converted state, preserving dtype and meta status.
    """
    if _esmc_config_is_canonical(esmc.config):
        return esmc
    target_config = canonical_esmc_config(esmc.config)
    state = canonicalize_esmc_state_dict(esmc.state_dict(), vocab_size=esmc.config.vocab_size)
    context = init_empty_weights(include_buffers=False) if _esmc_has_meta(esmc) else nullcontext()
    with context:
        model = EsmCForMaskedLM(target_config)
    model.load_state_dict(state, strict=True, assign=True)
    model.eval()
    return model


def canonical_esmc_config(config: EsmCConfig) -> EsmCConfig:
    r"""
    Build an ESMC configuration on the 72 canonical classes of ``TOKENS``.

    Architecture fields come from ``config``; the vocabulary width and special token ids always
    follow ``ofoldx.data.tokenization.TOKENS`` rather than an upstream protein vocabulary.
    """
    values = config.to_dict()
    values.update(
        vocab_size=len(TOKENS),
        pad_token_id=TOKEN_INDEX["<pad>"],
        bos_token_id=TOKEN_INDEX["<cls>"],
        eos_token_id=TOKEN_INDEX["<eos>"],
        unk_token_id=TOKEN_INDEX["<unk>"],
        mask_token_id=TOKEN_INDEX["<mask>"],
        null_token_id=TOKEN_INDEX["<null>"],
    )
    return EsmCConfig(**values)


@tensorclass
class EsmFold2Input:
    r"""
    Input tensors for ESMFold2.

    ``B`` is batch size, ``N`` token count, ``A`` atom count, ``M`` MSA depth,
    ``C`` protein-sequence count, and ``L`` padded ESM sequence length.

    Attributes:
        token_index: Token indices within each residue with shape ``(B, N)``.
        residue_index: Chain-local residue indices with shape ``(B, N)``.
        chain_index: Molecular-instance indices with shape ``(B, N)``.
        symmetry_index: Copy indices within each entity with shape ``(B, N)``.
        entity_index: Molecular-entity indices with shape ``(B, N)``.
        molecule_type: Molecular category IDs with shape ``(B, N)``.
        residue_type_ids: Residue-type IDs with shape ``(B, N)``.
        token_bonds: Symmetric positive-relation presence with shape ``(B, N, N, 1)``.
        reference_positions: Reference conformer coordinates with shape
            ``(B, A, 3)`` in angstroms.
        reference_elements: Atomic numbers with shape ``(B, A)``.
        reference_charges: Formal charges with shape ``(B, A)``.
        reference_atom_name_characters: Four encoded atom-name characters with shape
            ``(B, A, 4)``.
        reference_space_id: Reference conformer group IDs with shape ``(B, A)``.
        atom_to_token: Token index for each atom with shape ``(B, A)``.
        token_representative_atom_index: Representative atom index for each token with shape
            ``(B, N)``.
        token_has_esmc: Mask of tokens backed by language-model states with shape
            ``(B, N)``.
        deletion_mean: Optional per-token mean deletion values with shape ``(B, N)``.
        msa_tokens: Optional canonical 72-class MSA token IDs with shape ``(B, M, N)``.
        has_deletion: Optional MSA deletion flags with shape ``(B, M, N)``.
        deletion_value: Optional transformed MSA deletion values with shape
            ``(B, M, N)``.
        msa_mask: Optional MSA validity mask with shape ``(B, M, N)``.
        esm_tokens: Optional canonical ``TOKENS`` IDs for encoded protein sequences with shape ``(C, L)``.
        esm_mask: Optional validity mask with shape ``(C, L)``.
        token_to_esmc: Optional flattened ESMC sequence-position index for each structure token,
            with shape ``(B, N)``.
        esmc_hidden_states: Optional ESMC states aligned to structure tokens,
            with shape ``(B, N, H, C_lm)``.
    """

    token_index: Tensor
    residue_index: Tensor
    chain_index: Tensor
    symmetry_index: Tensor
    entity_index: Tensor
    molecule_type: Tensor
    residue_type_ids: Tensor
    reference_positions: Tensor
    reference_elements: Tensor
    reference_charges: Tensor
    reference_atom_name_characters: Tensor
    reference_space_id: Tensor
    atom_to_token: Tensor
    token_representative_atom_index: Tensor
    token_has_esmc: Tensor
    token_bonds: Tensor = field(metadata={"ragged_dims": (0, 1)})
    deletion_mean: Tensor | None = None
    msa_tokens: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    has_deletion: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    deletion_value: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    msa_mask: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    esm_tokens: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1), "batched": False})
    esm_mask: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1), "batched": False})
    token_to_esmc: Tensor | None = None
    esmc_hidden_states: Tensor | None = None


class EsmFold2Output(TensorCollection):
    r"""
    Predictions from one ESMFold2 denoising call.

    Attributes:
        coordinates: Denoised atom coordinates with shape ``(B, S, A, 3)`` in
            angstroms.
        distogram_logits: Token-pair distance logits with shape ``(B, N, N, D)``.
        plddt_logits: Per-atom pLDDT logits with shape ``(B, S, A, D_plddt)``.
        pae_logits: Token-pair PAE logits with shape ``(B, S, N, N, D_pae)``.
        pde_logits: Token-pair PDE logits with shape ``(B, S, N, N, D_pde)``.
        resolved_logits: Per-atom resolved logits with shape ``(B, S, A, 2)``.
    """

    coordinates: Tensor
    distogram_logits: Tensor
    plddt_logits: Tensor
    pae_logits: Tensor
    pde_logits: Tensor
    resolved_logits: Tensor


class EsmFold2ExperimentalOutput(TensorCollection):
    r"""
    Differentiable trunk distogram prediction from [`EsmFold2ExperimentalModel`][].

    Attributes:
        distogram_logits: Token-pair distance logits with shape ``(B, N, N, D)``.
    """

    distogram_logits: Tensor


class EsmFold2SamplingOutput(TensorCollection):
    r"""
    Raw predictions from ESMFold2 coordinate sampling and confidence evaluation.

    Sample-valued fields carry explicit ``(B, S, ...)`` axes. Distogram logits
    are shared by the ``S`` coordinate samples.

    Attributes:
        coordinates: Sampled atom coordinates with shape ``(B, S, A, 3)`` in
            angstroms.
        distogram_logits: Token-pair distance logits with shape ``(B, N, N, D)``.
        plddt_logits: Per-atom pLDDT logits with shape ``(B, S, A, D_plddt)``.
        plddt: Per-token pLDDT values with shape ``(B, S, N)`` on the
            ``0--100`` scale.
        plddt_per_atom: Per-atom pLDDT values with shape ``(B, S, A)`` on the
            ``0--100`` scale.
        plddt_ca: Representative-atom pLDDT values with shape ``(B, S, N)`` on
            the ``0--100`` scale.
        mean_plddt: Mean pLDDT values with shape ``(B, S)`` on the
            ``0--100`` scale.
        complex_iplddt: Interface-weighted complex pLDDT values on the
            ``0--100`` scale with shape ``(B, S)``.
        pae_logits: Token-pair predicted-aligned-error logits with shape
            ``(B, S, N, N, D_pae)``.
        pae: Token-pair predicted aligned errors in angstroms with shape
            ``(B, S, N, N)``.
        pde_logits: Token-pair PDE logits with shape ``(B, S, N, N, D_pde)``.
        pde: Token-pair predicted distance errors in angstroms with shape
            ``(B, S, N, N)``.
        resolved_logits: Per-atom resolved logits with shape ``(B, S, A, 2)``.
        ptm: Predicted TM scores with shape ``(B, S)``.
        iptm: Interface predicted TM scores with shape ``(B, S)``.
        chain_pair_iptm: Directed chain-pair interface predicted TM scores with
            shape ``(B, S, C, C)``. Each score selects the best eligible source frame.
        chain_pair_mean_tm: Mean calibrated TM expectations over both chain
            axes, including intra-chain entries, with shape ``(B, S, C, C)``.
    """

    coordinates: Tensor
    distogram_logits: Tensor
    plddt_logits: Tensor
    plddt: Tensor
    plddt_per_atom: Tensor
    plddt_ca: Tensor
    mean_plddt: Tensor
    complex_iplddt: Tensor
    pae_logits: Tensor
    pae: Tensor
    pde_logits: Tensor
    pde: Tensor
    resolved_logits: Tensor
    ptm: Tensor
    iptm: Tensor
    chain_pair_iptm: Tensor
    chain_pair_mean_tm: Tensor


class EsmFold2ExperimentalSamplingOutput(TensorCollection):
    r"""
    Distogram, coordinate samples, and optional confidence values from experimental ESMFold2.

    Attributes:
        coordinates: Sampled atom coordinates with shape ``(B, S, A, 3)`` in
            angstroms.
        distogram_logits: Token-pair distance logits with shape ``(B, N, N, D)``.
        plddt_logits: Optional per-atom pLDDT logits with shape ``(B, S, A, D_plddt)``.
        plddt: Optional per-token pLDDT values with shape ``(B, S, N)`` on the
            ``0--100`` scale.
        plddt_per_atom: Optional per-atom pLDDT values with shape ``(B, S, A)`` on the
            ``0--100`` scale.
        plddt_ca: Optional representative-atom pLDDT values with shape ``(B, S, N)`` on
            the ``0--100`` scale.
        mean_plddt: Optional mean pLDDT values with shape ``(B, S)`` on the
            ``0--100`` scale.
        complex_iplddt: Optional interface-weighted complex pLDDT values on the
            ``0--100`` scale with shape ``(B, S)``.
        pae_logits: Optional token-pair predicted-aligned-error logits with shape
            ``(B, S, N, N, D_pae)``.
        pae: Optional token-pair predicted aligned errors in angstroms with shape
            ``(B, S, N, N)``.
        ptm: Optional predicted TM scores with shape ``(B, S)``.
        iptm: Optional interface predicted TM scores with shape ``(B, S)``.
        chain_pair_iptm: Optional directed chain-pair interface predicted TM scores with
            shape ``(B, S, C, C)``.
        chain_pair_mean_tm: Optional mean calibrated TM expectations over both chain
            axes, including intra-chain entries, with shape ``(B, S, C, C)``.
    """

    coordinates: Tensor
    distogram_logits: Tensor
    plddt_logits: OptionalTensor
    plddt: OptionalTensor
    plddt_per_atom: OptionalTensor
    plddt_ca: OptionalTensor
    mean_plddt: OptionalTensor
    complex_iplddt: OptionalTensor
    pae_logits: OptionalTensor
    pae: OptionalTensor
    ptm: OptionalTensor
    iptm: OptionalTensor
    chain_pair_iptm: OptionalTensor
    chain_pair_mean_tm: OptionalTensor


class EsmFold2ExperimentalTrunkOutput(NamedTuple):
    r"""Experimental trunk representations consumed by coordinate and confidence heads."""

    single_inputs: Tensor
    pair: Tensor
    distogram_logits: Tensor
    relative_position_encoding: Tensor
    token_bonds_encoding: Tensor
    reference_element_features: Tensor
    reference_atom_name_character_features: Tensor
    atom_to_token: Tensor


class _PreparedEsmFold2DenoisingContext(NamedTuple):
    r"""Step-independent conditioning and reference features for one denoising rollout."""

    conditioned_pair: Tensor
    projected_single: Tensor
    reference_atom_features: Tensor
    attention_cos: Tensor
    attention_sin: Tensor
    expanded_atom_to_token: Tensor
