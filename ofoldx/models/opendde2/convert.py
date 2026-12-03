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

r"""Convert an OpenDDE v2 checkpoint into an OFoldX repository."""

from __future__ import annotations

import argparse
import re
from collections.abc import Callable, Iterable, Mapping
from os import PathLike
from pathlib import Path
from typing import BinaryIO, TypeAlias

import torch
from accelerate import init_empty_weights
from torch import Tensor, nn

from ...conversion import add_hub_arguments, save_repository
from ...data.tokenization import TOKEN_INDEX, TOKENS
from ...errors import SourceRef, fail
from ...processor import validate_floating_dtype
from ..convert import (
    canonical_word_embeddings,
    canonicalize_feature_projections,
    cast_floating_state,
    source_vocabulary_projection,
)
from .model import OpenDDE2Model
from .pipeline import OpenDDE2Pipeline
from .processor import OpenDDE2Processor

_SOURCE_TOKENS = (*"ARNDCQEGHILKMFPSTWYVX", *(f"RNA_{x}" for x in "AGCUN"), *(f"DNA_{x}" for x in "AGCTN"), "-")
_SOURCE_ALIASES = {"OTHER": "X"}

_COORDINATE_CONDITIONER_PREFIX = "coordinate_denoiser.conditioner."
_SINGLE_PROJECTION_PREFIX = _COORDINATE_CONDITIONER_PREFIX + "single_projection."
_SOURCE_CONDITIONER_KEYS = (
    _COORDINATE_CONDITIONER_PREFIX + "single_norm.weight",
    _COORDINATE_CONDITIONER_PREFIX + "single_projection.weight",
)

_ReferenceKey: TypeAlias = str | tuple[str, ...]
_ReferenceValue: TypeAlias = Tensor | tuple[Tensor, ...]


def convert_opendde2_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    dtype: torch.dtype | None = None,
    repo_id: str | None = None,
    token: str | None = None,
    private: bool = False,
) -> None:
    r"""
    Convert an OpenDDE v2 checkpoint and write an OFoldX repository.

    Args:
        checkpoint_path: Path to the released OpenDDE v2 checkpoint.
        output_dir: Path to the local output repository.
        dtype: Optional floating-point dtype for converted weights.
        repo_id: Optional Hub repository to upload after writing locally.
        token: Optional Hugging Face token.
        private: Whether a newly created Hub repository is private.
    """
    model = convert_opendde2_model(checkpoint_path, dtype=dtype)
    processor = OpenDDE2Processor.from_model(model, dtype=next(model.parameters()).dtype)
    pipeline = OpenDDE2Pipeline(model=model, processor=processor)
    save_repository(
        pipeline,
        output_dir,
        sources={"checkpoint": checkpoint_path},
        converter="ofoldx.models.opendde2.convert.convert_opendde2_checkpoint",
        options={"dtype": None if dtype is None else str(dtype)},
        repo_id=repo_id,
        token=token,
        private=private,
    )


def convert_opendde2_model(
    checkpoint_path: str | PathLike[str],
    *,
    dtype: torch.dtype | None = None,
) -> OpenDDE2Model:
    r"""
    Convert an OpenDDE v2 checkpoint and return the loaded model.

    Args:
        checkpoint_path: Path to the released OpenDDE v2 checkpoint.
        dtype: Optional floating-point dtype for converted weights.

    Returns:
        The model with strictly loaded weights.
    """
    validate_floating_dtype(dtype)
    with init_empty_weights(include_buffers=False):
        model = OpenDDE2Model()
    reference_state = load_reference_state(checkpoint_path)
    translated = translate_opendde2_state(model, reference_state, dtype=dtype)
    model.load_state_dict(translated, strict=True, assign=True)
    if dtype is not None:
        model.to(dtype=dtype)
    model.eval()
    return model


def translate_opendde2_state(
    model: OpenDDE2Model,
    reference_state: Mapping[str, Tensor],
    *,
    dtype: torch.dtype | None = None,
) -> dict[str, Tensor]:
    r"""Translate the complete inference state and lift the trained canonical token axes."""
    validate_floating_dtype(dtype)
    reference = consume_opendde2_bin_edges(model, reference_state)
    final_stage = len(model.msa_trunk.blocks)
    _consume_inactive_final_msa_stack(reference, final_stage)

    def reference_key(key: str) -> str | tuple[str, ...]:
        return _checkpoint_key(key, final_stage)

    state = translate_reference_state(model, reference, reference_key)
    return cast_floating_state(state, dtype)


def load_reference_state(
    checkpoint_path: str | PathLike[str] | BinaryIO,
    *,
    map_location: str | torch.device = "cpu",
) -> dict[str, Tensor]:
    r"""
    Load a reference checkpoint's tensor state, unwrapping the ``model`` container and ``module.`` prefixes.

    Reads the checkpoint, unwraps a ``{"model": ...}`` wrapper when present, drops the distributed-training
    ``module.`` key prefix, and keeps only tensor-valued entries.

    Args:
        checkpoint_path: Path (or file-like object) accepted by `torch.load`.
        map_location: Device mapping forwarded to `torch.load`; defaults to CPU.

    Returns:
        Mapping from clean checkpoint key to tensor.
    """
    if isinstance(checkpoint_path, (str, PathLike)):
        checkpoint_path = Path(checkpoint_path).expanduser()
    checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=True)
    state = checkpoint.get("model", checkpoint) if isinstance(checkpoint, Mapping) else checkpoint
    reference_state: dict[str, Tensor] = {}
    for source_key, value in state.items():
        if not torch.is_tensor(value):
            continue
        key = source_key.removeprefix("module.")
        if key in reference_state:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=key))  # several source tensors normalize to it
        reference_state[key] = value
    return reference_state


def translate_reference_state(
    model: nn.Module,
    reference_state: Mapping[str, Tensor],
    key_fn: Callable[[str], _ReferenceKey],
    *,
    model_keys: Iterable[str] | None = None,
) -> dict[str, Tensor]:
    r"""Translate every target and require every source tensor to participate."""
    translated: dict[str, Tensor] = {}
    consumed: set[str] = set()
    target_keys = tuple(model.state_dict() if model_keys is None else model_keys)
    canonical_conditioner = _SINGLE_PROJECTION_PREFIX + "feature_sum" in target_keys
    if canonical_conditioner:
        target_keys = tuple(key for key in target_keys if not key.startswith(_SINGLE_PROJECTION_PREFIX))
        target_keys += _SOURCE_CONDITIONER_KEYS
    for model_key in target_keys:
        reference_key = key_fn(model_key)
        reference_value = _lookup_reference_value(reference_state, reference_key)
        translated[model_key] = _transform_reference_value(model_key, reference_value)
        if isinstance(reference_key, tuple):
            consumed.update(reference_key)
        else:
            consumed.add(reference_key)

    unconsumed = sorted(set(reference_state).difference(consumed))
    if unconsumed:
        fail(
            "checkpoint_invalid",
            *(SourceRef("checkpoint", 0, item=key) for key in unconsumed[:20]),
            unconsumed=len(unconsumed),
        )
    if canonical_conditioner:
        canonicalize_feature_projections(
            translated,
            normalization=_COORDINATE_CONDITIONER_PREFIX + "single_norm.",
            projections=(_SINGLE_PROJECTION_PREFIX,),
            target=_SINGLE_PROJECTION_PREFIX,
            feature_transform=_conditioner_transform(),
        )
    return translated


def consume_opendde2_bin_edges(model: nn.Module, reference_state: Mapping[str, Tensor]) -> dict[str, Tensor]:
    r"""Check the released confidence distance-bin edges against the graph."""
    remaining = dict(reference_state)
    lower = remaining.pop("confidence_head.lower_bins")
    upper = remaining.pop("confidence_head.upper_bins")
    configured_lower = model.get_buffer("confidence_head.pair_embedder.lower_bins")
    configured_upper = model.get_buffer("confidence_head.pair_embedder.upper_bins")
    if not torch.allclose(lower, configured_lower.to(lower)) or not torch.allclose(
        upper[:-1], configured_upper[:-1].to(upper)
    ):
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="confidence_head"))
    return remaining


def opendde2_reference_key(model_key: str, *, msa_final_block: int) -> _ReferenceKey:
    r"""Return the released checkpoint key for a OpenDDE2-family parameter."""
    if model_key == "constraint_projection.weight":
        return "constraint_embedder.distance_z_embedder.weight"
    if model_key.startswith("msa_trunk.final_pair_update."):
        model_key = f"msa_trunk.blocks.{msa_final_block}." + model_key.removeprefix("msa_trunk.final_pair_update.")
    return _reference_key(model_key)


def convert_opendde2_token_axis(*sources: Tensor, dim: int) -> tuple[Tensor, ...]:
    r"""
    Regenerate tensors indexed by the upstream alphabet along ``dim`` onto the canonical token axis with
    ``len(TOKENS)`` classes. MultiMolecule ``convert_word_embeddings`` converts the tensors, with ``OTHER`` copied
    from ``X`` (upstream gives ligand tokens UNK).
    """
    return canonical_word_embeddings(*sources, vocabulary=_SOURCE_TOKENS, aliases=_SOURCE_ALIASES, dim=dim)


def token_transformer_reference_key(key: str) -> str:
    r"""Map a pair-biased token encoder to its released block parameter names."""
    rules = (
        (r"\.pair_norms\.(\d+)\.", r".blocks.\1.attention_pair_bias.layernorm_z."),
        (r"\.bias_projections\.(\d+)\.", r".blocks.\1.attention_pair_bias.linear_nobias_z."),
        (r"\.blocks\.(\d+)\.transition\.", r".blocks.\1.conditioned_transition_block."),
        (r"\.blocks\.(\d+)\.conditioned_norm\.", r".blocks.\1.attention_pair_bias.layernorm_a."),
        (r"\.blocks\.(\d+)\.attention\.", r".blocks.\1.attention_pair_bias.attention."),
        (r"\.blocks\.(\d+)\.output_gate_projection\.", r".blocks.\1.attention_pair_bias.linear_a_last."),
    )
    for pattern, replacement in rules:
        key = re.sub(pattern, replacement, key)
    return key


def atom_stack_reference_key(key: str) -> str:
    block = r".atom_transformer.diffusion_transformer.blocks.\1"
    block_path = r"\.atom_transformer\.transformer\.blocks\.(\d+)\."
    rules = [
        (r"\.atom_pair_bias_projection\.pair_norms\.(\d+)\.", block + r".attention_pair_bias.layernorm_z."),
        (
            r"\.atom_pair_bias_projection\.bias_projections\.(\d+)\.",
            block + r".attention_pair_bias.linear_nobias_z.",
        ),
        (block_path + r"transition\.", block + r".conditioned_transition_block."),
        (block_path + r"conditioned_norm\.", block + r".attention_pair_bias.layernorm_a."),
        (block_path + r"key_value_norm\.", block + r".attention_pair_bias.layernorm_kv."),
        (block_path + r"attention\.", block + r".attention_pair_bias.attention."),
        (block_path + r"output_gate_projection\.", block + r".attention_pair_bias.linear_a_last."),
    ]
    for pattern, replacement in rules:
        key = re.sub(pattern, replacement, key)
    return key


def conditioned_norm_reference_key(key: str) -> str | tuple[str, ...]:
    if key.endswith(".conditioning_projection.weight"):
        base = key[: -len("conditioning_projection.weight")]
        return (base + "linear_s.weight", base + "linear_nobias_s.weight")
    if key.endswith(".conditioning_scale_bias"):
        base = key[: -len("conditioning_scale_bias")]
        return base + "linear_s.bias"
    for source, target in {
        ".hidden_norm.": ".layernorm_a.",
        ".conditioning_norm.": ".layernorm_s.",
        ".gate_projection.": ".linear_s.",
        ".shift_projection.": ".linear_nobias_s.",
    }.items():
        key = key.replace(source, target)
    return key


def attention_reference_key(key: str) -> str:
    for source, target in {
        ".pair_attention.": ".attention_pair_bias.",
        ".hidden_norm.": ".layernorm_a.",
        ".atom_norm.": ".layernorm_a.",
        ".key_value_norm.": ".layernorm_kv.",
        ".attention_pair_bias.pair_norm.": ".attention_pair_bias.layernorm_z.",
        ".attention_pair_bias.bias_projection.": ".attention_pair_bias.linear_nobias_z.",
        ".attention_pair_bias.conditioning_gate_projection.": ".attention_pair_bias.linear_a_last.",
    }.items():
        key = key.replace(source, target)
    return key


def attention_projection_reference_key(key: str) -> str:
    for source, target in {
        "relative_position_encoding.output_projection.": "relative_position_encoding.linear_no_bias.",
        ".diffusion_conditioning.relpe.output_projection.": ".diffusion_conditioning.relpe.linear_no_bias.",
        ".fourier_embedding.frequency": ".fourier_embedding.w",
        ".fourier_embedding.phase": ".fourier_embedding.b",
        "msa_module.msa_projection.": "msa_module.linear_no_bias_m.",
        "msa_module.token_projection.": "msa_module.linear_no_bias_s.",
        ".outer_product_mean.": ".outer_product_mean_msa.",
        ".outer_product_mean_msa.msa_norm.": ".outer_product_mean_msa.layer_norm.",
        ".outer_product_mean_msa.left_projection.": ".outer_product_mean_msa.linear_1.",
        ".outer_product_mean_msa.right_projection.": ".outer_product_mean_msa.linear_2.",
        ".outer_product_mean_msa.output_projection.": ".outer_product_mean_msa.linear_out.",
        ".msa_pair_weighted_averaging.msa_norm.": ".msa_pair_weighted_averaging.layernorm_m.",
        ".msa_pair_weighted_averaging.value_projection.": ".msa_pair_weighted_averaging.linear_no_bias_mv.",
        ".msa_pair_weighted_averaging.pair_norm.": ".msa_pair_weighted_averaging.layernorm_z.",
        ".msa_pair_weighted_averaging.pair_projection.": ".msa_pair_weighted_averaging.linear_no_bias_z.",
        ".msa_pair_weighted_averaging.gate_projection.": ".msa_pair_weighted_averaging.linear_no_bias_mg.",
        ".msa_pair_weighted_averaging.output_projection.": ".msa_pair_weighted_averaging.linear_no_bias_out.",
        ".msa_stack.transition.": ".msa_stack.transition_m.",
        ".pair_stack.transition.": ".pair_stack.pair_transition.",
        ".attention.projection.query_projection.": ".attention.linear_q.",
        ".attention.projection.key_projection.": ".attention.linear_k.",
        ".attention.projection.value_projection.": ".attention.linear_v.",
        ".attention.projection.output_projection.": ".attention.linear_o.",
        ".attention.projection.gate_projection.": ".attention.linear_g.",
        ".mha.query_projection.": ".mha.linear_q.",
        ".mha.key_projection.": ".mha.linear_k.",
        ".mha.value_projection.": ".mha.linear_v.",
        ".mha.output_projection.": ".mha.linear_o.",
        ".mha.gate_projection.": ".mha.linear_g.",
        ".relative_position_encoding.output_projection.": ".relative_position_encoding.linear_no_bias.",
    }.items():
        key = key.replace(source, target)
    return key


def _reference_key(model_key: str) -> _ReferenceKey:
    r"""Return the released OpenDDE2 checkpoint key for an OFoldX model key."""
    key = _replace_atom_module_key(model_key)
    key = _replace_top_level(key)
    key = _replace_confidence_key(key)
    key = _replace_token_stack_key(key)
    key = _replace_denoiser_key(key)
    key = atom_stack_reference_key(key)
    key = _replace_atom_key(key)
    key = _replace_pairformer_key(key)
    key = attention_reference_key(key)
    key = attention_projection_reference_key(key)
    key = _replace_transition_key(key)
    return conditioned_norm_reference_key(key)


def _lookup_reference_value(reference_state: Mapping[str, Tensor], reference_key: _ReferenceKey) -> _ReferenceValue:
    r"""Read the source tensor or tensors named by one target key."""
    if isinstance(reference_key, tuple):
        return tuple(reference_state[key] for key in reference_key)
    return reference_state[reference_key]


def _transform_reference_value(model_key: str, reference_value: _ReferenceValue) -> Tensor:
    r"""Apply tensor transforms required by the released OpenDDE2 format."""
    if isinstance(reference_value, tuple):
        if model_key.endswith(".conditioning_projection.weight"):
            return torch.cat(reference_value, dim=0)
        raise RuntimeError(f"unexpected multi-tensor reference mapping for {model_key}")

    if model_key == "msa_trunk.msa_projection.weight":
        (residue,) = convert_opendde2_token_axis(reference_value[:, :-2], dim=-1)
        return torch.cat([residue, reference_value[:, -2:]], dim=1)
    if model_key == "template_embedder.template_projection.weight":
        return _convert_template_pair_axis(reference_value)
    if model_key == "structural_token_expander.single_input_role_embedding.weight":
        return _convert_structural_role_embedding(reference_value)
    if model_key in _TOKEN_FEATURE_INPUT_KEYS:
        return _convert_trailing_token_feature_axis(reference_value, dim=-1)
    if model_key.endswith(".noise_embedding.projection.weight") and reference_value.dim() == 1:
        return reference_value.unsqueeze(-1)
    return reference_value


_TOKEN_FEATURE_INPUT_KEYS = {
    "single_init_projection.weight",
    "msa_trunk.token_projection.weight",
    "confidence_head.pair_embedder.pair_left_projection.weight",
    "confidence_head.pair_embedder.pair_right_projection.weight",
}
_SOURCE_SINGLE_FEATURE_SIZE = 384
_SOURCE_VOCAB_SIZE = len(_SOURCE_TOKENS)
_SOURCE_TOKEN_FEATURE_SIZE = _SOURCE_SINGLE_FEATURE_SIZE + 2 * _SOURCE_VOCAB_SIZE + 1
_SOURCE_TEMPLATE_PAIR_PREFIX_SIZE = 40


def _conditioner_transform() -> Tensor:
    r"""Map the two canonical token planes and deletion mean to the checkpoint's feature axes."""
    index = {token: row for row, token in enumerate(_SOURCE_TOKENS)}
    vocabulary = source_vocabulary_projection(index, _SOURCE_ALIASES)
    return torch.block_diag(vocabulary, vocabulary, vocabulary.new_ones((1, 1)))


def _convert_trailing_token_feature_axis(source: Tensor, *, dim: int) -> Tensor:
    source = source.movedim(dim, -1)
    prefix, token_feature = (
        source[..., :-_SOURCE_TOKEN_FEATURE_SIZE],
        source[..., -_SOURCE_TOKEN_FEATURE_SIZE:],
    )
    converted = torch.cat([prefix, _convert_token_feature_axis(token_feature, dim=-1)], dim=-1)
    return converted.movedim(-1, dim).contiguous()


def _convert_token_feature_axis(
    source: Tensor, *, dim: int, planes: Callable[..., tuple[Tensor, ...]] = convert_opendde2_token_axis
) -> Tensor:
    r"""``[single | class | profile | deletion]`` along ``dim``: both class planes onto the canonical classes."""
    source = source.movedim(dim, -1)
    structural_start = _SOURCE_SINGLE_FEATURE_SIZE
    profile_start = structural_start + _SOURCE_VOCAB_SIZE
    deletion_start = profile_start + _SOURCE_VOCAB_SIZE
    structural, profile = planes(
        source[..., structural_start:profile_start], source[..., profile_start:deletion_start], dim=-1
    )
    converted = torch.cat([source[..., :structural_start], structural, profile, source[..., deletion_start:]], dim=-1)
    return converted.movedim(-1, dim).contiguous()


def _convert_structural_role_embedding(source: Tensor) -> Tensor:
    r"""Place additive role activations on the canonical feature axes without duplicating aliases."""
    indices = [TOKEN_INDEX[token] for token in _SOURCE_TOKENS]
    start = _SOURCE_SINGLE_FEATURE_SIZE
    profile = start + _SOURCE_VOCAB_SIZE
    identity_plane = source.new_zeros((*source.shape[:-1], len(TOKENS)))
    profile_plane = torch.zeros_like(identity_plane)
    identity_plane[..., indices] = source[..., start:profile]
    profile_plane[..., indices] = source[..., profile:-1]
    return torch.cat((source[..., :start], identity_plane, profile_plane, source[..., -1:]), dim=-1)


def _convert_template_pair_axis(source: Tensor) -> Tensor:
    token_j_start = _SOURCE_TEMPLATE_PAIR_PREFIX_SIZE
    token_i_start = token_j_start + _SOURCE_VOCAB_SIZE
    suffix_start = token_i_start + _SOURCE_VOCAB_SIZE
    token_j, token_i = convert_opendde2_token_axis(
        source[..., token_j_start:token_i_start], source[..., token_i_start:suffix_start], dim=-1
    )
    return torch.cat([source[..., :token_j_start], token_i, token_j, source[..., suffix_start:]], dim=-1)


def _replace_top_level(key: str) -> str:
    replacements = {
        "esm_projection": "input_embedder.linear_esm",
        "template_embedder.pair_norm": "template_embedder.layernorm_z",
        "template_embedder.pair_projection": "template_embedder.linear_no_bias_z",
        "template_embedder.template_projection": "template_embedder.linear_no_bias_a",
        "template_embedder.pair_update_stack": "template_embedder.pairformer_stack",
        "template_embedder.hidden_norm": "template_embedder.layernorm_v",
        "template_embedder.output_projection": "template_embedder.linear_no_bias_u",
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


def _replace_token_stack_key(key: str) -> str:
    if ".token_encoder." not in key:
        return key
    key = key.replace(".token_refiner.token_encoder.", ".diffusion_transformer.")
    return token_transformer_reference_key(key)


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
            ".token_refiner.single_norm.": ".layernorm_s.",
            ".token_refiner.single_to_token_projection.": ".linear_no_bias_s.",
            ".token_refiner.token_encoder.": ".diffusion_transformer.",
            ".token_refiner.token_norm.": ".layernorm_a.",
        },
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
    (
        "coordinate_denoiser.atom_decoder_pair_bias_projection.",
        "diffusion_module.atom_attention_decoder.atom_pair_bias_projection.",
    ),
    ("coordinate_denoiser.atom_decoder.", "diffusion_module.atom_attention_decoder."),
)


def _replace_atom_module_key(key: str) -> str:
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
            ".atom_attention_decoder.token_projection.": ".atom_attention_decoder.linear_no_bias_a.",
            ".atom_attention_decoder.position_norm.": ".atom_attention_decoder.layernorm_q.",
            ".atom_attention_decoder.position_update_projection.": ".atom_attention_decoder.linear_no_bias_out.",
        },
    )


def _replace_pairformer_key(key: str) -> str:
    if key.startswith("template_embedder.pairformer_stack.blocks."):
        key = re.sub(
            r"(template_embedder\.pairformer_stack\.blocks\.\d+)\.transition\.",
            r"\1.pair_transition.",
            key,
        )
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


def _checkpoint_key(model_key: str, msa_final_block: int) -> str | tuple[str, ...]:
    if model_key == "diffusion_pair_norm.weight":
        return "diffusion_module.diffusion_conditioning.layernorm_z_trunk.weight"
    if model_key == "diffusion_pair_projection.weight":
        return "diffusion_module.diffusion_conditioning.linear_no_bias_z_trunk.weight"
    if model_key.startswith("structural_token_expander."):
        return model_key
    prefix = "structural_token_refiner."
    if model_key.startswith(prefix):
        key = "pairformer_stack." + model_key.removeprefix(prefix)
        result = opendde2_reference_key(key, msa_final_block=msa_final_block)
        if isinstance(result, tuple):
            return tuple(prefix + name.removeprefix("pairformer_stack.") for name in result)
        return prefix + result.removeprefix("pairformer_stack.")
    return opendde2_reference_key(model_key, msa_final_block=msa_final_block)


def _consume_inactive_final_msa_stack(reference: dict[str, Tensor], final_stage: int) -> None:
    # The released checkpoint serializes the final MSA stack even though the
    # final stage only computes the outer-product mean and pair update.
    preceding_stack = f"msa_module.blocks.{final_stage - 1}.msa_stack."
    final_stack = f"msa_module.blocks.{final_stage}.msa_stack."
    for key in tuple(reference):
        if key.startswith(preceding_stack):
            final_key = final_stack + key.removeprefix(preceding_stack)
            tensor = reference.pop(final_key)
            if tensor.shape != reference[key].shape or tensor.dtype != reference[key].dtype:
                fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=final_key))


def main(argv: list[str] | None = None) -> None:
    r"""Convert a released OpenDDE v2 checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_path")
    parser.add_argument("output_dir")
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"))
    add_hub_arguments(parser)
    args = parser.parse_args(argv)
    convert_opendde2_checkpoint(
        args.checkpoint_path,
        args.output_dir,
        dtype=None if args.dtype is None else getattr(torch, args.dtype),
        repo_id=args.repo_id,
        token=args.token,
        private=args.private,
    )


if __name__ == "__main__":
    main()
