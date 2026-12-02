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

r"""Checkpoint conversion for OFAntibody."""

from __future__ import annotations

import argparse
import re
from collections.abc import Mapping
from os import PathLike
from pathlib import Path
from typing import TypeAlias

import torch
from accelerate import init_empty_weights
from torch import Tensor

from ...conversion import add_hub_arguments, save_repository
from ...errors import RequestRef, SourceRef, fail
from ...processor import validate_floating_dtype
from ..convert import (
    canonical_word_embeddings,
    canonicalize_feature_projections,
    cast_floating_state,
    source_vocabulary_projection,
    translate_target_state,
)
from ..protenix.convert import (
    atom_stack_reference_key,
    attention_projection_reference_key,
    attention_reference_key,
    conditioned_norm_reference_key,
    token_transformer_reference_key,
)
from .config import (
    OFAntibodyConfig,
    OFAntibodyDenoiserConfig,
    OFAntibodyProcessorConfig,
    OFAntibodyTemplateMode,
)
from .model import OFAntibodyModel
from .pipeline import OFAntibodyBackbonePipeline
from .processor import OFAntibodyProcessor

_ReferenceKey: TypeAlias = str | tuple[str, ...]
_ReferenceValue: TypeAlias = Tensor | tuple[Tensor, ...]


_DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}

_SOURCE_TOKENS = (
    *"ARNDCQEGHILKMFPSTWYVX",
    *(f"RNA_{base}" for base in "AGCUN"),
    *(f"DNA_{base}" for base in "AGCTN"),
    "-",
)
_SOURCE_TOKEN_INDEX = {token: index for index, token in enumerate(_SOURCE_TOKENS)}
_SOURCE_TOKEN_ALIASES = {"OTHER": "X", "RNA_X": "RNA_N", "DNA_X": "DNA_N"}
_CONDITIONER_PREFIX = "coordinate_denoiser.conditioner."

_INERT_TEMPLATE_KEYS = frozenset(
    {
        "template_embedder.linear_no_bias_z.weight",
        "template_embedder.layernorm_z.weight",
        "template_embedder.layernorm_z.bias",
        "template_embedder.linear_no_bias_a.weight",
        "template_embedder.layernorm_v.weight",
        "template_embedder.layernorm_v.bias",
        "template_embedder.linear_no_bias_u.weight",
    }
)
_INERT_CONSTRAINT_KEYS = frozenset({"constraint_embedder.contact_z_embedder.weight"})

_TOKEN_FEATURE_INPUT_KEYS = frozenset(
    {
        "single_init_projection.weight",
        "msa_trunk.token_projection.weight",
        "confidence_head.pair_embedder.pair_left_projection.weight",
        "confidence_head.pair_embedder.pair_right_projection.weight",
    }
)

_ATOM_MODULE_PREFIXES = (
    ("input_embeddings.atom_encoder.", "input_embedder.atom_attention_encoder."),
    ("input_embeddings.", "input_embedder.atom_attention_encoder."),
    ("coordinate_denoiser.atom_conditioner.", "diffusion_module.atom_attention_encoder.atom_conditioner."),
    ("coordinate_denoiser.trunk_conditioning.", "diffusion_module.atom_attention_encoder.trunk_conditioning."),
    ("coordinate_denoiser.atom_pair_encoder.", "diffusion_module.atom_attention_encoder.atom_pair_encoder."),
    (
        "coordinate_denoiser.atom_encoder_pair_bias_projection.",
        "diffusion_module.atom_attention_encoder.atom_pair_bias_projection.",
    ),
    ("coordinate_denoiser.atom_encoder.", "diffusion_module.atom_attention_encoder."),
)


def convert_ofantibody_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    template: OFAntibodyTemplateMode = OFAntibodyProcessorConfig.template,
    dtype: torch.dtype | None = None,
    repo_id: str | None = None,
    token: str | None = None,
    private: bool = False,
) -> None:
    r"""
    Convert an OFAntibody checkpoint and write an OFoldX repository.

    Args:
        checkpoint_path: Path to an OFAntibody checkpoint file.
        output_dir: Path to the local output repository.
        template: Intra-group framework distogram mode.
        dtype: Optional floating-point dtype for converted weights.
        repo_id: Optional Hub repository to upload after writing locally.
        token: Optional Hugging Face token.
        private: Whether a newly created Hub repository is private.

    Notes:
        OFAntibody checkpoint weights are not publicly released. Supply an authorized
        local PyTorch checkpoint. Saving is local by default (``repo_id=None``).
    """
    if template not in ("rigid", "flex"):
        fail("value_invalid", RequestRef("template", str(template)))
    model = convert_ofantibody_model(checkpoint_path, dtype=dtype)
    processor = OFAntibodyProcessor.from_model(model, template=template, dtype=dtype)
    save_repository(
        OFAntibodyBackbonePipeline(model=model, processor=processor),
        output_dir,
        sources={"checkpoint": checkpoint_path},
        converter="ofoldx.models.ofantibody.convert.convert_ofantibody_checkpoint",
        options={
            "template": template,
            "multi_class": model.config.multi_class,
            "dtype": None if dtype is None else str(dtype),
        },
        repo_id=repo_id,
        token=token,
        private=private,
    )


def convert_ofantibody_model(
    checkpoint_path: str | PathLike[str],
    *,
    dtype: torch.dtype | None = None,
) -> OFAntibodyModel:
    r"""
    Convert an OFAntibody checkpoint and return the loaded model.

    Args:
        checkpoint_path: Path to an OFAntibody checkpoint file.
        dtype: Optional floating-point dtype for converted weights.

    Returns:
        The model with strictly loaded weights.
    """
    validate_floating_dtype(dtype)
    reference_state = load_reference_state(checkpoint_path)
    config = infer_ofantibody_config(reference_state)
    with init_empty_weights(include_buffers=False):
        model = OFAntibodyModel(config)
    translated = translate_ofantibody_state(model, reference_state, dtype=dtype)
    model.load_state_dict(translated, strict=True, assign=True)
    if dtype is not None:
        model.to(dtype=dtype)
    model.eval()
    return model


def translate_ofantibody_state(
    model: OFAntibodyModel,
    reference_state: Mapping[str, Tensor],
    *,
    dtype: torch.dtype | None = None,
) -> dict[str, Tensor]:
    r"""Translate every live parameter of `OFAntibodyModel` and verify zero unconsumed live keys."""
    validate_floating_dtype(dtype)
    live_state = _consume_confidence_bin_edges(model, reference_state)
    live_state = {
        key: value
        for key, value in live_state.items()
        if key not in _INERT_TEMPLATE_KEYS
        and key not in _INERT_CONSTRAINT_KEYS
        and not key.startswith("transfer_pairformer_stack.")
    }
    msa_final_block = len(model.msa_trunk.blocks)
    expected_state = [
        key for key in model.state_dict() if not key.startswith(_CONDITIONER_PREFIX + "single_projection.")
    ]
    expected_state.extend(_CONDITIONER_PREFIX + key for key in ("single_norm.weight", "single_projection.weight"))

    def reference_key(model_key: str) -> _ReferenceKey:
        return ofantibody_reference_key(model_key, msa_final_block=msa_final_block)

    used_keys: set[str] = set()
    for model_key in expected_state:
        mapped = reference_key(model_key)
        if isinstance(mapped, tuple):
            used_keys.update(mapped)
        else:
            used_keys.add(mapped)

    unconsumed = sorted(set(live_state) - used_keys)
    if unconsumed:
        fail(
            "checkpoint_invalid",
            *(SourceRef("checkpoint", 0, item=key) for key in unconsumed[:20]),
            unconsumed=len(unconsumed),
        )

    def transform(model_key: str, reference_value: _ReferenceValue) -> Tensor:
        return _transform_reference_value(model_key, reference_value, multi_class=model.config.multi_class)

    translated = translate_target_state(
        model, live_state, reference_key, _lookup_reference_value, transform, expected_state=expected_state
    )
    _convert_conditioner(translated, multi_class=model.config.multi_class)
    return cast_floating_state(translated, dtype)


def load_reference_state(
    checkpoint_path: str | PathLike[str],
    *,
    map_location: str | torch.device = "cpu",
) -> dict[str, Tensor]:
    r"""Load tensor weights from a local OFAntibody checkpoint without executing arbitrary code."""
    checkpoint = torch.load(Path(checkpoint_path).expanduser(), map_location=map_location, weights_only=True)
    state = checkpoint["model"] if isinstance(checkpoint, Mapping) and "model" in checkpoint else checkpoint
    if not isinstance(state, Mapping):
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="model"))
    reference_state: dict[str, Tensor] = {}
    for source_key, value in state.items():
        if not torch.is_tensor(value):
            continue
        key = str(source_key).removeprefix("module.")
        if key in reference_state:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=key))
        reference_state[key] = value
    return reference_state


def infer_ofantibody_config(reference_state: Mapping[str, Tensor]) -> OFAntibodyConfig:
    r"""Infer `multi_class` and head branches directly from checkpoint tensor shapes."""
    sinit = reference_state.get("linear_no_bias_sinit.weight")
    if sinit is None:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="linear_no_bias_sinit.weight"))
    in_features = int(sinit.shape[1])
    if in_features == 451:
        multi_class = False
    elif in_features == 452:
        multi_class = True
    else:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="linear_no_bias_sinit.weight"), width=in_features)

    head_names = sorted(
        {
            key.split(".")[2]
            for key in reference_state
            if key.startswith("diffusion_module.atom_attention_decoder_blocks.")
        }
    )
    ordered_heads = tuple(h for h in ("crystal", "distill", "crystal_pdb") if h in head_names)
    if len(ordered_heads) != len(head_names) or not ordered_heads:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="diffusion_module.atom_attention_decoder_blocks"))
    return OFAntibodyConfig(
        multi_class=multi_class,
        denoiser=OFAntibodyDenoiserConfig(heads=ordered_heads, default_head="crystal"),
    )


def ofantibody_reference_key(model_key: str, *, msa_final_block: int) -> _ReferenceKey:
    r"""Map one native `OFAntibodyModel` state-dict key to its source checkpoint key(s)."""
    if model_key.startswith("msa_trunk.final_pair_update."):
        model_key = f"msa_trunk.blocks.{msa_final_block}." + model_key.removeprefix("msa_trunk.final_pair_update.")
    key = _replace_atom_module_key(model_key)
    key = _replace_top_level(key)
    key = _replace_constraint_embeddings_key(key)
    key = _replace_confidence_key(key)
    key = _replace_multihead_token_stack_key(key)
    key = _replace_denoiser_key(key)
    key = atom_stack_reference_key(key)
    key = _replace_atom_key(key)
    key = _replace_pairformer_key(key)
    key = attention_reference_key(key)
    key = attention_projection_reference_key(key)
    key = _replace_transition_key(key)
    return conditioned_norm_reference_key(key)


def _consume_confidence_bin_edges(model: OFAntibodyModel, reference_state: Mapping[str, Tensor]) -> dict[str, Tensor]:
    remaining = dict(reference_state)
    lower = remaining.pop("confidence_head.lower_bins", None)
    upper = remaining.pop("confidence_head.upper_bins", None)
    if lower is None or upper is None:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="confidence_head.lower_bins"))
    configured_lower = model.get_buffer("confidence_head.pair_embedder.lower_bins")
    configured_upper = model.get_buffer("confidence_head.pair_embedder.upper_bins")
    if not (
        torch.allclose(lower, configured_lower.to(lower))
        and torch.allclose(upper[:-1], configured_upper[:-1].to(upper))
    ):
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="confidence_head.upper_bins"))
    return remaining


def _lookup_reference_value(reference_state: Mapping[str, Tensor], reference_key: _ReferenceKey) -> _ReferenceValue:
    if isinstance(reference_key, tuple):
        return tuple(reference_state[key] for key in reference_key)
    return reference_state[reference_key]


def _transform_reference_value(
    model_key: str,
    reference_value: _ReferenceValue,
    *,
    multi_class: bool,
) -> Tensor:
    if isinstance(reference_value, tuple):
        if model_key.endswith(".conditioning_projection.weight"):
            return torch.cat(reference_value, dim=0)
        raise RuntimeError(f"unexpected multi-tensor reference mapping for {model_key}")
    if model_key == "msa_trunk.msa_projection.weight":
        residue, deletion = reference_value[:, :-2], reference_value[:, -2:]
        (canonical,) = _canonical_axis(residue, dim=1)
        return torch.cat([canonical, deletion], dim=1)
    if model_key in _TOKEN_FEATURE_INPUT_KEYS:
        return _convert_token_feature_axis(reference_value, dim=-1, multi_class=multi_class)
    if model_key.endswith(".noise_embedding.projection.weight") and reference_value.dim() == 1:
        return reference_value.unsqueeze(-1)
    return reference_value


def _convert_conditioner(state: dict[str, Tensor], *, multi_class: bool) -> None:
    r"""Convert the OFAntibody checkpoint conditioner onto canonical feature axes in place."""
    scalar_size = 3 if multi_class else 2
    vocabulary = source_vocabulary_projection(_SOURCE_TOKEN_INDEX, _SOURCE_TOKEN_ALIASES)
    source_size, canonical_size = vocabulary.shape
    source_profile_start = source_size + 1
    source_scalars_start = source_profile_start + source_size
    canonical_design_start = 2 * canonical_size + scalar_size
    transform = torch.zeros(source_scalars_start + scalar_size, canonical_design_start + 1)
    transform[:source_size, :canonical_size] = vocabulary
    transform[source_profile_start:source_scalars_start, canonical_size : 2 * canonical_size] = vocabulary
    transform[source_scalars_start:, 2 * canonical_size : canonical_design_start] = torch.eye(scalar_size)
    transform[source_size, canonical_design_start] = 1
    transform[_SOURCE_TOKEN_INDEX["X"], canonical_design_start] = -1
    canonicalize_feature_projections(
        state,
        normalization=_CONDITIONER_PREFIX + "single_norm.",
        projections=(_CONDITIONER_PREFIX + "single_projection.",),
        target=_CONDITIONER_PREFIX + "single_projection.",
        feature_transform=transform,
    )


def _canonical_axis(*tensors: Tensor, dim: int) -> tuple[Tensor, ...]:
    r"""Map checkpoint embeddings and aliases onto the canonical vocabulary."""
    return canonical_word_embeddings(*tensors, vocabulary=_SOURCE_TOKENS, aliases=_SOURCE_TOKEN_ALIASES, dim=dim)


def _convert_token_feature_axis(source: Tensor, *, dim: int, multi_class: bool) -> Tensor:
    r"""Convert ``[single (384) | restype (33) | profile (32) | scalars (2 or 3)]`` onto canonical axes."""
    size = len(_SOURCE_TOKEN_INDEX)
    scalar_width = 3 if multi_class else 2
    tail_width = (size + 1) + size + scalar_width
    source = source.movedim(dim, -1)
    prefix = source[..., :-tail_width]
    residue = source[..., -tail_width : -(size + scalar_width)]
    profile = source[..., -(size + scalar_width) : -scalar_width]
    scalars = source[..., -scalar_width:]
    canonical_residue, canonical_profile = _canonical_axis(residue[..., :size], profile, dim=-1)
    design = (residue[..., size] - residue[..., _SOURCE_TOKEN_INDEX["X"]]).unsqueeze(-1)
    converted = torch.cat([prefix, canonical_residue, canonical_profile, scalars, design], dim=-1)
    return converted.movedim(-1, dim).contiguous()


def _replace_top_level(key: str) -> str:
    replacements = {
        "relative_position_embedder": "relative_position_encoding",
        "single_init_projection": "linear_no_bias_sinit",
        "pair_left_projection": "linear_no_bias_zinit1",
        "pair_right_projection": "linear_no_bias_zinit2",
        "token_bond_projection": "linear_no_bias_token_bond",
        "pair_recycle_projection": "linear_no_bias_z_cycle",
        "single_recycle_projection": "linear_no_bias_s",
        "pair_recycle_norm": "layernorm_z_cycle",
        "single_recycle_norm": "layernorm_s",
        "distogram_head.projection": "distogram_head.linear",
        "confidence_pairformer_stack": "confidence_head.pairformer_stack",
        "msa_trunk": "msa_module",
        "coordinate_denoiser": "diffusion_module",
    }
    for source, target in replacements.items():
        if key == source or key.startswith(source + "."):
            return target + key[len(source) :]
    return key


def _replace_constraint_embeddings_key(key: str) -> str:
    if not key.startswith("constraint_embeddings."):
        return key
    key = "constraint_distogram_embedder." + key.removeprefix("constraint_embeddings.")
    if key.startswith("constraint_distogram_embedder.pair_update_stack."):
        return key.replace(
            "constraint_distogram_embedder.pair_update_stack.",
            "constraint_distogram_embedder.pairformer_stack.",
            1,
        ).replace(".transition.", ".pair_transition.")
    return _replace_many(
        key,
        {
            ".pair_norm.": ".layernorm_z.",
            ".pair_projection.": ".linear_no_bias_z.",
            ".distogram_projection.": ".linear_no_bias_a.",
            ".hidden_norm.": ".layernorm_v.",
            ".output_projection.": ".linear_no_bias_u.",
        },
    )


def _replace_confidence_key(key: str) -> str:
    if not key.startswith("confidence_head."):
        return key
    replacements = {
        "confidence_head.pair_embedder.pair_left_projection": "confidence_head.linear_no_bias_s2",
        "confidence_head.pair_embedder.pair_right_projection": "confidence_head.linear_no_bias_s1",
        "confidence_head.pair_embedder.distance_one_hot_projection": "confidence_head.linear_no_bias_d",
        "confidence_head.pair_embedder.distance_projection": "confidence_head.linear_no_bias_d_wo_onehot",
        "confidence_head.single_norm": "confidence_head.input_strunk_ln",
        "confidence_head.atom_projector.plddt_weight": "confidence_head.plddt_weight",
        "confidence_head.atom_projector.resolved_weight": "confidence_head.resolved_weight",
        "confidence_head.atom_projector.plddt_norm": "confidence_head.plddt_ln",
        "confidence_head.atom_projector.resolved_norm": "confidence_head.resolved_ln",
        "confidence_head.pair_projector.pae_norm": "confidence_head.pae_ln",
        "confidence_head.pair_projector.pde_norm": "confidence_head.pde_ln",
        "confidence_head.pair_projector.pae_projection": "confidence_head.linear_no_bias_pae",
        "confidence_head.pair_projector.pde_projection": "confidence_head.linear_no_bias_pde",
    }
    for source, target in replacements.items():
        if key == source or key.startswith(source + "."):
            return target + key[len(source) :]
    return key


def _replace_multihead_token_stack_key(key: str) -> str:
    if key.startswith("diffusion_module.common_token_encoder."):
        rest = key.removeprefix("diffusion_module.common_token_encoder.")
        return token_transformer_reference_key("diffusion_module.diffusion_transformer_blocks.common." + rest)
    match = re.fullmatch(r"diffusion_module\.head_token_encoders\.([^.]+)\.(.+)", key)
    if match is not None:
        head, rest = match.groups()
        return token_transformer_reference_key(f"diffusion_module.diffusion_transformer_blocks.{head}.{rest}")
    return key


def _replace_denoiser_key(key: str) -> str:
    if not key.startswith("diffusion_module."):
        return key
    return _replace_many(
        key,
        {
            ".conditioner.relative_position_embedder.": ".diffusion_conditioning.relpe.",
            ".diffusion_conditioning.relpe.output_projection.": ".diffusion_conditioning.relpe.linear_no_bias.",
            ".conditioner.pair_input_norm.": ".diffusion_conditioning.layernorm_z.",
            ".conditioner.pair_projection.": ".diffusion_conditioning.linear_no_bias_z.",
            ".conditioner.pair_transitions.0.": ".diffusion_conditioning.transition_z1.",
            ".conditioner.pair_transitions.1.": ".diffusion_conditioning.transition_z2.",
            ".conditioner.single_norm.": ".diffusion_conditioning.layernorm_s.",
            ".conditioner.single_projection.": ".diffusion_conditioning.linear_no_bias_s.",
            ".conditioner.noise_embedding.projection.weight": ".diffusion_conditioning.fourier_embedding.w",
            ".conditioner.noise_embedding.projection.bias": ".diffusion_conditioning.fourier_embedding.b",
            ".conditioner.noise_norm.": ".diffusion_conditioning.layernorm_n.",
            ".conditioner.noise_projection.": ".diffusion_conditioning.linear_no_bias_n.",
            ".conditioner.transitions.0.": ".diffusion_conditioning.transition_s1.",
            ".conditioner.transitions.1.": ".diffusion_conditioning.transition_s2.",
            "diffusion_module.single_norm.": "diffusion_module.layernorm_s.",
            "diffusion_module.single_to_token_projection.": "diffusion_module.linear_no_bias_s.",
            "diffusion_module.token_norm.": "diffusion_module.layernorm_a.",
        },
    )


def _replace_atom_module_key(key: str) -> str:
    match_bias = re.fullmatch(r"coordinate_denoiser\.atom_decoder_pair_bias_projections\.([^.]+)\.(.+)", key)
    if match_bias is not None:
        head, rest = match_bias.groups()
        return f"diffusion_module.atom_attention_decoder_blocks.{head}.atom_pair_bias_projection.{rest}"
    match_dec = re.fullmatch(r"coordinate_denoiser\.atom_decoders\.([^.]+)\.(.+)", key)
    if match_dec is not None:
        head, rest = match_dec.groups()
        rest = _replace_many(
            rest,
            {
                "token_projection.": "linear_no_bias_a.",
                "position_norm.": "layernorm_q.",
                "position_update_projection.": "linear_no_bias_out.",
            },
        )
        return f"diffusion_module.atom_attention_decoder_blocks.{head}.{rest}"
    for source, target in _ATOM_MODULE_PREFIXES:
        if key.startswith(source):
            return target + key.removeprefix(source)
    return key


def _replace_atom_key(key: str) -> str:
    return _replace_many(
        key,
        {
            ".atom_conditioner.reference_position_projection.": ".linear_no_bias_ref_pos.",
            ".atom_conditioner.reference_charge_projection.": ".linear_no_bias_ref_charge.",
            ".atom_conditioner.atom_feature_projection.": ".linear_no_bias_f.",
            ".atom_pair_encoder.distance_vector_projection.": ".linear_no_bias_d.",
            ".atom_pair_encoder.inverse_distance_projection.": ".linear_no_bias_invd.",
            ".atom_pair_encoder.distance_mask_projection.": ".linear_no_bias_v.",
            ".atom_pair_encoder.left_atom_projection.": ".linear_no_bias_cl.",
            ".atom_pair_encoder.right_atom_projection.": ".linear_no_bias_cm.",
            ".atom_pair_encoder.feed_forward.input_projection.": ".small_mlp.1.",
            ".atom_pair_encoder.feed_forward.intermediate_projections.0.": ".small_mlp.3.",
            ".atom_pair_encoder.feed_forward.output_projection.": ".small_mlp.5.",
            ".trunk_conditioning.single_norm.": ".layernorm_s.",
            ".trunk_conditioning.single_projection.": ".linear_no_bias_s.",
            ".trunk_conditioning.pair_norm.": ".layernorm_z.",
            ".trunk_conditioning.pair_projection.": ".linear_no_bias_z.",
            ".atom_attention_encoder.noisy_position_projection.": ".atom_attention_encoder.linear_no_bias_r.",
            ".atom_attention_encoder.token_projection.": ".atom_attention_encoder.linear_no_bias_q.",
        },
    )


def _replace_pairformer_key(key: str) -> str:
    return _replace_many(
        key,
        {
            ".pair_update.transition.": ".pair_transition.",
            ".pair_update.": ".",
            ".msa_update.": ".msa_stack.",
            ".triangle_pair_update.": ".pair_stack.",
            ".triangle_multiplication_outgoing.": ".tri_mul_out.",
            ".triangle_multiplication_incoming.": ".tri_mul_in.",
            ".triangle_attention_starting_node.": ".tri_att_start.",
            ".triangle_attention_ending_node.": ".tri_att_end.",
            ".pair_attention.": ".attention_pair_bias.",
            ".tri_mul_out.input_norm.": ".tri_mul_out.layer_norm_in.",
            ".tri_mul_in.input_norm.": ".tri_mul_in.layer_norm_in.",
            ".tri_mul_out.output_norm.": ".tri_mul_out.layer_norm_out.",
            ".tri_mul_in.output_norm.": ".tri_mul_in.layer_norm_out.",
            ".tri_mul_out.left_projection.": ".tri_mul_out.linear_a_p.",
            ".tri_mul_in.left_projection.": ".tri_mul_in.linear_a_p.",
            ".tri_mul_out.left_gate_projection.": ".tri_mul_out.linear_a_g.",
            ".tri_mul_in.left_gate_projection.": ".tri_mul_in.linear_a_g.",
            ".tri_mul_out.right_projection.": ".tri_mul_out.linear_b_p.",
            ".tri_mul_in.right_projection.": ".tri_mul_in.linear_b_p.",
            ".tri_mul_out.right_gate_projection.": ".tri_mul_out.linear_b_g.",
            ".tri_mul_in.right_gate_projection.": ".tri_mul_in.linear_b_g.",
            ".tri_mul_out.output_projection.": ".tri_mul_out.linear_z.",
            ".tri_mul_in.output_projection.": ".tri_mul_in.linear_z.",
            ".tri_mul_out.gate_projection.": ".tri_mul_out.linear_g.",
            ".tri_mul_in.gate_projection.": ".tri_mul_in.linear_g.",
            ".tri_att_start.pair_norm.": ".tri_att_start.layer_norm.",
            ".tri_att_end.pair_norm.": ".tri_att_end.layer_norm.",
            ".tri_att_start.bias_projection.": ".tri_att_start.linear.",
            ".tri_att_end.bias_projection.": ".tri_att_end.linear.",
            ".tri_att_start.attention.projection.": ".tri_att_start.mha.",
            ".tri_att_end.attention.projection.": ".tri_att_end.mha.",
        },
    )


def _replace_transition_key(key: str) -> str:
    return _replace_many(
        key,
        {
            ".input_norm.": ".layernorm1.",
            ".conditioned_norm.": ".adaln.",
            (
                ".conditioned_transition_block.feed_forward.gate_projection."
            ): ".conditioned_transition_block.linear_nobias_a1.",
            (
                ".conditioned_transition_block.feed_forward.value_projection."
            ): ".conditioned_transition_block.linear_nobias_a2.",
            (
                ".conditioned_transition_block.feed_forward.output_projection."
            ): ".conditioned_transition_block.linear_nobias_b.",
            ".conditioned_transition_block.conditioning_gate_projection.": ".conditioned_transition_block.linear_s.",
            ".pair_transition.feed_forward.gate_projection.": ".pair_transition.linear_no_bias_a.",
            ".pair_transition.feed_forward.value_projection.": ".pair_transition.linear_no_bias_b.",
            ".pair_transition.feed_forward.output_projection.": ".pair_transition.linear_no_bias.",
            ".single_transition.feed_forward.gate_projection.": ".single_transition.linear_no_bias_a.",
            ".single_transition.feed_forward.value_projection.": ".single_transition.linear_no_bias_b.",
            ".single_transition.feed_forward.output_projection.": ".single_transition.linear_no_bias.",
            ".transition_m.feed_forward.gate_projection.": ".transition_m.linear_no_bias_a.",
            ".transition_m.feed_forward.value_projection.": ".transition_m.linear_no_bias_b.",
            ".transition_m.feed_forward.output_projection.": ".transition_m.linear_no_bias.",
            ".transition_z1.feed_forward.gate_projection.": ".transition_z1.linear_no_bias_a.",
            ".transition_z1.feed_forward.value_projection.": ".transition_z1.linear_no_bias_b.",
            ".transition_z1.feed_forward.output_projection.": ".transition_z1.linear_no_bias.",
            ".transition_z2.feed_forward.gate_projection.": ".transition_z2.linear_no_bias_a.",
            ".transition_z2.feed_forward.value_projection.": ".transition_z2.linear_no_bias_b.",
            ".transition_z2.feed_forward.output_projection.": ".transition_z2.linear_no_bias.",
            ".transition_s1.feed_forward.gate_projection.": ".transition_s1.linear_no_bias_a.",
            ".transition_s1.feed_forward.value_projection.": ".transition_s1.linear_no_bias_b.",
            ".transition_s1.feed_forward.output_projection.": ".transition_s1.linear_no_bias.",
            ".transition_s2.feed_forward.gate_projection.": ".transition_s2.linear_no_bias_a.",
            ".transition_s2.feed_forward.value_projection.": ".transition_s2.linear_no_bias_b.",
            ".transition_s2.feed_forward.output_projection.": ".transition_s2.linear_no_bias.",
        },
    )


def _replace_many(key: str, replacements: Mapping[str, str]) -> str:
    for source, target in replacements.items():
        key = key.replace(source, target)
    return key


def main(argv: list[str] | None = None) -> None:
    r"""Run OFAntibody checkpoint conversion from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Path to the source PyTorch checkpoint (.pt).")
    parser.add_argument("output_dir", type=Path, help="Path to the local output repository.")
    parser.add_argument("--template", choices=("rigid", "flex"), default=OFAntibodyProcessorConfig.template)
    parser.add_argument(
        "--dtype", choices=("keep", *_DTYPES), default="keep", help="Floating-point dtype for converted weights."
    )
    add_hub_arguments(parser)
    args = parser.parse_args(argv)
    dtype = None if args.dtype == "keep" else _DTYPES[args.dtype]
    convert_ofantibody_checkpoint(
        args.checkpoint,
        args.output_dir,
        template=args.template,
        dtype=dtype,
        repo_id=args.repo_id,
        token=args.token,
        private=args.private,
    )


if __name__ == "__main__":
    main()
