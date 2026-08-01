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

r"""Checkpoint conversion for Boltz-1."""

from __future__ import annotations

import argparse
import re
from collections.abc import Callable, Iterable, Mapping
from os import PathLike
from pathlib import Path
from typing import Any, cast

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
)
from .config import Boltz1Config
from .model import Boltz1Model, Boltz1PocketClass
from .pipeline import Boltz1Pipeline
from .processor import Boltz1Processor

_SOURCE_TOKENS = (
    "<pad>",
    "-",
    *"ARNDCQEGHILKMFPSTWYVX",
    *(f"RNA_{token}" for token in "AGCUN"),
    *(f"DNA_{token}" for token in "AGCTN"),
)
_SOURCE_ALIASES = {"OTHER": "X"}


def convert_boltz1_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    config: Boltz1Config | None = None,
    dtype: torch.dtype | None = None,
    repo_id: str | None = None,
    token: str | None = None,
    private: bool = False,
) -> None:
    r"""
    Convert a Boltz-1 checkpoint and write an OFoldX repository.

    Args:
        checkpoint_path: Path to the released Boltz-1 structure checkpoint.
        output_dir: Path to the local output repository.
        config: Optional model configuration. ``None`` reads checkpoint hyperparameters.
        dtype: Optional floating-point dtype for converted weights.
        repo_id: Optional Hub repository to upload after writing locally.
        token: Optional Hugging Face token.
        private: Whether a newly created Hub repository is private.
    """
    model = convert_boltz1_model(checkpoint_path, config=config, dtype=dtype)
    save_repository(
        Boltz1Pipeline(model=model, processor=Boltz1Processor.from_model(model, dtype=dtype)),
        output_dir,
        sources={"checkpoint": checkpoint_path},
        converter="ofoldx.models.boltz1.convert.convert_boltz1_checkpoint",
        options={"dtype": None if dtype is None else str(dtype)},
        repo_id=repo_id,
        token=token,
        private=private,
    )


def convert_boltz1_model(
    checkpoint_path: str | PathLike[str],
    *,
    config: Boltz1Config | None = None,
    dtype: torch.dtype | None = None,
) -> Boltz1Model:
    r"""
    Convert a Boltz-1 checkpoint and return the loaded model.

    Args:
        checkpoint_path: Path to the released Boltz-1 structure checkpoint.
        config: Optional model configuration. ``None`` reads checkpoint hyperparameters.
        dtype: Optional floating-point dtype for converted weights.

    Returns:
        The model with strictly loaded weights.

    Notes:
        The loader verifies checkpoint copies of configuration-derived buffers.
    """
    validate_floating_dtype(dtype)
    checkpoint = torch.load(Path(checkpoint_path).expanduser(), map_location="cpu", weights_only=False)
    if config is None:
        config = boltz1_config_from_checkpoint(checkpoint)
    else:
        hyperparameters = checkpoint.get("hyper_parameters", {})
        _check_atom_feature_size(hyperparameters.get("atom_feature_dim", config.atom_feature_size), config)
    state = checkpoint["state_dict"]
    with init_empty_weights(include_buffers=False):
        model = Boltz1Model(config)
    _check_computed_buffers(model, state)
    converted = translate_boltz1_state(model, state, dtype=dtype)
    model.load_state_dict(converted, strict=True, assign=True)
    if dtype is not None:
        model.to(dtype=dtype)
    return model


def translate_boltz1_state(
    model: Boltz1Model,
    reference_state: Mapping[str, Tensor],
    *,
    dtype: torch.dtype | None = None,
) -> dict[str, Tensor]:
    r"""
    Translate a Boltz-1 reference ``state_dict`` to [`Boltz1Model`][ofoldx.models.boltz1.model.Boltz1Model] keys.

    Every source key is stripped of a leading ``module.`` and routed through
    [`convert_boltz1_key`][ofoldx.models.boltz1.convert.convert_boltz1_key]; unrecognized, non-ignorable
    keys fail immediately. Adaptive-layer-norm parameters are packed into the OFoldX layout, and normalized
    token-input projections are moved onto the canonical feature axis. A released copy of a tensor the model
    computes from its configuration is not returned;
    [`convert_boltz1_model`][ofoldx.models.boltz1.convert.convert_boltz1_model] checks it instead.

    The released score model stores invariant conditioning and learned denoising layers together.
    The converter routes them to ``denoiser_conditioning`` and ``coordinate_diffusion.denoiser``.

    Args:
        model: Target Boltz-1 model whose configuration determines architecture routing.
        reference_state: Source Boltz-1 parameter mapping (checkpoint ``state_dict``).
        dtype: Optional floating-point dtype for converted weights.

    Returns:
        Mapping from OFoldX parameter name to tensor (plus any packed/synthesized entries).
    """
    config = model.config
    converted: dict[str, Tensor] = {}
    for source_key, value in reference_state.items():
        key = source_key.removeprefix("module.")
        if key in _COMPUTED_BUFFERS:
            continue
        items = convert_boltz1_key(key, value, config=config)
        if not items and not is_tied_output_projection(key):
            fail("value_invalid", RequestRef("checkpoint", key))
        for packed_key, packed_value in items:
            for target_key, target_value in unpack_gate_value_projection(packed_key, packed_value):
                converted[target_key] = target_value
    pack_conditioned_adaptive_norms(converted)
    _convert_vocabulary_axes(converted, imitate_trunk=config.confidence.imitate_trunk)
    _convert_normalized_projections(converted, config=config)
    return cast_floating_state(converted, dtype)


Rule = tuple[re.Pattern[str], str | None]
Converter = list[Rule] | Callable[[str], str | None]


def compile_rules(pairs: Iterable[tuple[str, str | None]]) -> list[Rule]:
    r"""Compile ordered string regex pairs into conversion rules."""
    return [(re.compile(pattern), replacement) for pattern, replacement in pairs]


def convert_keys(key: str, rules: list[Rule]) -> str | None:
    r"""Apply the first matching rename/drop rule to ``key``."""
    for pattern, replacement in rules:
        if pattern.search(key):
            return None if replacement is None else pattern.sub(replacement, key)
    return key


def apply_converter(key: str, converter: Converter) -> str | None:
    if callable(converter):
        return converter(key)
    return convert_keys(key, converter)


def reprefix(key: str, old_prefix: str, new_prefix: str, converter: Converter) -> str | None:
    converted = apply_converter(key[len(old_prefix) :], converter)
    return None if converted is None else new_prefix + converted


def transition_index_rules() -> list[tuple[str, str | None]]:
    return [
        (r"^transitions\.(\d+)\.norm\.", r"transitions.\1.input_norm."),
        (r"^transitions\.(\d+)\.fc1\.", r"transitions.\1.feed_forward.gate_projection."),
        (r"^transitions\.(\d+)\.fc2\.", r"transitions.\1.feed_forward.value_projection."),
        (r"^transitions\.(\d+)\.fc3\.", r"transitions.\1.feed_forward.output_projection."),
    ]


def triangle_attention_rules(source_prefix: str, target_prefix: str) -> list[tuple[str, str | None]]:
    return [
        (rf"^{source_prefix}\.layer_norm\.", f"{target_prefix}.pair_norm."),
        (rf"^{source_prefix}\.linear\.", f"{target_prefix}.bias_projection."),
        (rf"^{source_prefix}\.mha\.linear_q\.", f"{target_prefix}.attention.projection.query_projection."),
        (rf"^{source_prefix}\.mha\.linear_k\.", f"{target_prefix}.attention.projection.key_projection."),
        (rf"^{source_prefix}\.mha\.linear_v\.", f"{target_prefix}.attention.projection.value_projection."),
        (rf"^{source_prefix}\.mha\.linear_o\.", f"{target_prefix}.attention.projection.output_projection."),
        (rf"^{source_prefix}\.mha\.linear_g\.", f"{target_prefix}.attention.projection.gate_projection."),
    ]


def transition_rules(source_prefix: str, target_prefix: str) -> list[tuple[str, str | None]]:
    return [
        (rf"^{source_prefix}\.norm\.", f"{target_prefix}.input_norm."),
        (rf"^{source_prefix}\.fc1\.", f"{target_prefix}.feed_forward.gate_projection."),
        (rf"^{source_prefix}\.fc2\.", f"{target_prefix}.feed_forward.value_projection."),
        (rf"^{source_prefix}\.fc3\.", f"{target_prefix}.feed_forward.output_projection."),
    ]


def triangle_multiplication_rules(source_prefix: str, target_prefix: str) -> list[tuple[str, str | None]]:
    return [
        (rf"^{source_prefix}\.norm_in\.", f"{target_prefix}.input_norm."),
        (rf"^{source_prefix}\.norm_out\.", f"{target_prefix}.output_norm."),
        (rf"^{source_prefix}\.p_out\.", f"{target_prefix}.output_projection."),
        (rf"^{source_prefix}\.g_out\.", f"{target_prefix}.gate_projection."),
    ]


FUSED_TRIANGLE_PROJECTIONS = {
    "tri_mul_out.p_in.weight": (
        "triangle_multiplication_outgoing",
        "left_projection",
        "right_projection",
    ),
    "tri_mul_out.g_in.weight": (
        "triangle_multiplication_outgoing",
        "left_gate_projection",
        "right_gate_projection",
    ),
    "tri_mul_in.p_in.weight": (
        "triangle_multiplication_incoming",
        "left_projection",
        "right_projection",
    ),
    "tri_mul_in.g_in.weight": (
        "triangle_multiplication_incoming",
        "left_gate_projection",
        "right_gate_projection",
    ),
}


def split_fused_triangle_projection(key: str, tensor: Tensor) -> list[tuple[str, Tensor]] | None:
    if key not in FUSED_TRIANGLE_PROJECTIONS:
        return None
    block, left, right = FUSED_TRIANGLE_PROJECTIONS[key]
    half = tensor.shape[0] // 2
    return [
        (f"{block}.{left}.weight", tensor[:half].clone()),
        (f"{block}.{right}.weight", tensor[half:].clone()),
    ]


def convert_rule_tensor(
    key: str, tensor: Tensor, rules: list[Rule], fused_prefix: str = ""
) -> list[tuple[str, Tensor]]:
    r"""Route fused triangle rows or apply the actual ordered rename/drop rules."""
    split = split_fused_triangle_projection(key, tensor)
    if split is not None:
        return [(fused_prefix + target, value) for target, value in split]
    target = convert_keys(key, rules)
    return [] if target is None else [(target, tensor)]


def unpack_gate_value_projection(
    key: str,
    tensor: Tensor,
    projection_names: tuple[str, str] = ("value_projection", "gate_projection"),
) -> list[tuple[str, Tensor]]:
    r"""Unpack the native dim-zero chunks into their actual ordered projections."""
    marker = ".gate_value_projection."
    if marker not in key:
        return [(key, tensor)]
    prefix, suffix = key.rsplit(marker, 1)
    first, second = tensor.chunk(2, dim=0)
    return [
        (f"{prefix}.{projection_names[0]}.{suffix}", first.clone()),
        (f"{prefix}.{projection_names[1]}.{suffix}", second.clone()),
    ]


def pack_conditioned_adaptive_norms(state_dict: dict[str, Tensor]) -> None:
    r"""
    Pack scale then shift weights into the conditioned-normalization state layout.
    Only the scale projection has a bias; it becomes ``conditioning_scale_bias``.
    Required source entries retain their ordinary dictionary lookup semantics.
    """
    scale_weight_suffix = ".conditioned_norm.gate_projection.weight"
    for scale_weight_key in tuple(key for key in state_dict if key.endswith(scale_weight_suffix)):
        prefix = scale_weight_key.removesuffix("gate_projection.weight")
        scale_weight = state_dict.pop(scale_weight_key)
        scale_bias = state_dict.pop(prefix + "gate_projection.bias")
        shift_weight = state_dict.pop(prefix + "shift_projection.weight")
        state_dict[prefix + "conditioning_projection.weight"] = torch.cat((scale_weight, shift_weight), dim=0)
        state_dict[prefix + "conditioning_scale_bias"] = scale_bias


PAIR_ONLY_LAYER_RULES: list[Rule] = compile_rules(
    [
        *triangle_multiplication_rules("tri_mul_out", "triangle_multiplication_outgoing"),
        *triangle_multiplication_rules("tri_mul_in", "triangle_multiplication_incoming"),
        *triangle_attention_rules("tri_att_start", "triangle_attention_starting_node"),
        *triangle_attention_rules("tri_att_end", "triangle_attention_ending_node"),
        *transition_rules("transition_z", "transition"),
    ]
)


MSA_DIRECT_TRIANGLE_RULES: list[Rule] = compile_rules(
    [
        *triangle_multiplication_rules("tri_mul_out", "triangle_multiplication_outgoing"),
        *triangle_multiplication_rules("tri_mul_in", "triangle_multiplication_incoming"),
        *triangle_attention_rules("tri_att_start", "triangle_attention_starting_node"),
        *triangle_attention_rules("tri_att_end", "triangle_attention_ending_node"),
        *transition_rules("z_transition", "transition"),
    ]
)


MSA_PAIR_WEIGHTED_AVERAGING_RULES = compile_rules(
    [
        (r"^norm_m\.", "msa_norm."),
        (r"^norm_z\.", "pair_norm."),
        (r"^proj_m\.", "value_projection."),
        (r"^proj_g\.", "gate_projection."),
        (r"^proj_z\.", "pair_projection."),
        (r"^proj_o\.", "output_projection."),
    ]
)


MSA_TRANSITION_RULES = compile_rules(
    [
        (r"^norm\.", "input_norm."),
        (r"^fc1\.", "feed_forward.gate_projection."),
        (r"^fc2\.", "feed_forward.value_projection."),
        (r"^fc3\.", "feed_forward.output_projection."),
    ]
)


OUTER_PRODUCT_MEAN_RULES = compile_rules(
    [
        (r"^norm\.", "msa_norm."),
        (r"^proj_a\.", "left_projection."),
        (r"^proj_b\.", "right_projection."),
        (r"^proj_o\.", "output_projection."),
    ]
)


def convert_standard_msa_layer(key: str, tensor: Tensor) -> list[tuple[str, Tensor]]:
    if key.startswith("pair_weighted_averaging."):
        converted = reprefix(
            key,
            "pair_weighted_averaging.",
            "pair_weighted_averaging.",
            MSA_PAIR_WEIGHTED_AVERAGING_RULES,
        )
        return [(cast(str, converted), tensor)]
    if key.startswith("msa_transition."):
        converted = reprefix(key, "msa_transition.", "msa_transition.", MSA_TRANSITION_RULES)
        return [(cast(str, converted), tensor)]
    if key.startswith("outer_product_mean."):
        converted = reprefix(key, "outer_product_mean.", "outer_product_mean.", OUTER_PRODUCT_MEAN_RULES)
        return [(cast(str, converted), tensor)]
    if key.startswith("pairformer_layer."):
        inner = convert_rule_tensor(key[len("pairformer_layer.") :], tensor, PAIR_ONLY_LAYER_RULES)
        return [(f"triangle_pair_update.{new_key}", value) for new_key, value in inner]
    if key.startswith(("tri_mul_out.", "tri_mul_in.", "tri_att_start.", "tri_att_end.", "z_transition.")):
        return [
            (f"triangle_pair_update.{new_key}", value)
            for new_key, value in convert_rule_tensor(key, tensor, MSA_DIRECT_TRIANGLE_RULES)
        ]
    fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=key))


def convert_msa_module(
    key: str,
    tensor: Tensor,
    layer_converter: Callable[[str, Tensor], list[tuple[str, Tensor]]] = convert_standard_msa_layer,
) -> list[tuple[str, Tensor]]:
    if key.startswith("s_proj."):
        return [(key.replace("s_proj.", "token_projection.", 1), tensor)]
    if key.startswith("msa_proj."):
        return [(key.replace("msa_proj.", "msa_projection.", 1), tensor)]
    if key.startswith("layers."):
        index, _, remainder = key[len("layers.") :].partition(".")
        return [(f"blocks.{index}.{new_key}", value) for new_key, value in layer_converter(remainder, tensor)]
    fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=key))


TIED_OUTPUT_PROJECTION = re.compile(
    r"(?:\.diffusion_transformer\.layers\.\d+|\.token_transformer(?:_layers\.0)?\.layers\.\d+)"
    r"\.(?:transition\.)?output_projection\.0\.(?:weight|bias)$"
)


def is_tied_output_projection(key: str) -> bool:
    r"""Return whether ``key`` is a released Boltz checkpoint's tied projection duplicate."""
    return TIED_OUTPUT_PROJECTION.search(key) is not None


_INPUT_SIZE_KEYS = {
    "single_init_projection.weight",
    "pair_left_projection.weight",
    "pair_right_projection.weight",
    "msa_trunk.token_projection.weight",
    "confidence_head.single_init_projection.weight",
    "confidence_head.pair_left_projection.weight",
    "confidence_head.pair_right_projection.weight",
    "confidence_head.msa_trunk.token_projection.weight",
}

_DENOISER_CONDITIONER_PREFIX = "coordinate_diffusion.denoiser.single_conditioner."
_CONFIDENCE_NORM_PREFIX = "confidence_head.input_single_norm."
_CONFIDENCE_CONDITIONING_PREFIX = "confidence_head.conditioning."
_CONFIDENCE_INPUT_WEIGHT_KEYS = {
    "confidence_head.conditioning.pair_left_projection.weight",
    "confidence_head.conditioning.pair_right_projection.weight",
    "confidence_head.conditioning.single_to_pair_product_left.weight",
    "confidence_head.conditioning.single_to_pair_product_right.weight",
}


def convert_boltz1_key(
    key: str,
    tensor: Tensor,
    *,
    config: Boltz1Config | None = None,
) -> list[tuple[str, Tensor]]:
    r"""
    Route one Boltz-1 checkpoint key to zero or more OFoldX keys.

    The key's top-level prefix selects a sub-converter (input embedder, MSA module, Pairformer, distogram,
    score model, out-token-feature update, or confidence module); flat trunk keys map through a lookup table.
    Keys that no rule recognizes yield an empty list, letting the caller decide whether that is an error.

    Args:
        key: A single Boltz-1 checkpoint key, already stripped of any ``module.`` prefix.
        tensor: The associated parameter value, passed through to the emitted target key(s).
        config: Source architecture used to route full versus pair-only stacks.

    Returns:
        List of ``(target_key, value)`` pairs; empty when no rule matches this key.
    """
    config = Boltz1Config() if config is None else config
    if key.startswith("input_embedder."):
        input_inner = convert_input_embedder_key(key[len("input_embedder.") :], tensor)
        return [] if input_inner is None else [(input_inner[0], input_inner[1])]
    if key.startswith("msa_module."):
        msa_items = convert_msa_module(key[len("msa_module.") :], tensor)
        return [(f"msa_trunk.{new_key}", value) for new_key, value in msa_items]
    if key.startswith("pairformer_module.layers."):
        index, _, remainder = key[len("pairformer_module.layers.") :].partition(".")
        update_single = config.trunk.update_single
        pairformer_items = (
            convert_rule_tensor(remainder, tensor, PAIRFORMER_LAYER_RULES, "pair_update.")
            if update_single
            else convert_rule_tensor(remainder, tensor, PAIR_ONLY_LAYER_RULES)
        )
        target = "pairformer_stack" if update_single else "pair_update_stack"
        return [(f"{target}.blocks.{new_key}", value) for new_key, value in _prefix_index(index, pairformer_items)]
    if key.startswith("distogram_module."):
        new_key = convert_keys(key[len("distogram_module.") :], DISTOGRAM_RULES)
        # The source projects a symmetrized pair; the head symmetrizes affine logits.
        return (
            []
            if new_key is None
            else [(f"distogram_head.{new_key}", tensor / 2 if new_key == "projection.bias" else tensor)]
        )
    if key.startswith("structure_module.score_model."):
        return convert_score_model_key(key[len("structure_module.score_model.") :], tensor)
    if key.startswith("structure_module.out_token_feat_update."):
        return convert_output_token_feature_update_key(key[len("structure_module.out_token_feat_update.") :], tensor)
    if key.startswith("confidence_module."):
        confidence_items = convert_confidence_module_key(
            key[len("confidence_module.") :],
            tensor,
            imitate_trunk=config.confidence.imitate_trunk,
            update_single=(
                config.trunk.update_single if config.confidence.imitate_trunk else config.confidence.update_single
            ),
        )
        return [(f"confidence_head.{new_key}", value) for new_key, value in confidence_items]
    if key in _TRUNK_FLAT:
        return [(_TRUNK_FLAT[key], tensor)]
    return []


def convert_input_embedder_key(key: str, tensor: Tensor) -> tuple[str, Tensor] | None:
    r"""
    Convert an input-embedder key and its tensor to OFoldX.

    Handles the atom-attention-encoder base parameters, the per-layer transformer/pair-bias routing, and the
    atom-to-token transition rename.

    Args:
        key: The ``input_embedder``-relative key (leading ``input_embedder.`` already removed).
        tensor: The associated parameter value.

    Returns:
        A single ``(target_key, value)`` pair, or ``None`` when the key is not an input-embedder parameter.
    """
    prefix = "input_embeddings."
    if key.startswith("atom_attention_encoder."):
        inner = key[len("atom_attention_encoder.") :]
        atom_entry = _convert_atom_encoder_base_key(inner, tensor)
        if atom_entry is not None:
            return (prefix + atom_entry[0], atom_entry[1])
        routed = _convert_transformer_block_key(
            inner,
            old_prefix="atom_encoder.diffusion_transformer.layers.",
            block_prefix="input_embeddings.atom_encoder.atom_transformer.transformer.blocks.",
            pair_norm_prefix="input_embeddings.atom_pair_bias_projection.pair_norms.",
            pair_bias_projection_prefix="input_embeddings.atom_pair_bias_projection.bias_projections.",
            tensor=tensor,
        )
        if routed is not None:
            return routed
        if inner.startswith("atom_to_token_trans.0."):
            return (
                prefix
                + inner.replace(
                    "atom_to_token_trans.0.",
                    "atom_encoder.token_projection.",
                    1,
                ),
                tensor,
            )
    return None


def convert_score_model_key(key: str, tensor: Tensor) -> list[tuple[str, Tensor]]:
    r"""
    Convert one ``structure_module.score_model.*`` key from the old Boltz-1 score model.

    This is where the OFoldX split happens: the invariant pairwise conditioner moves to
    ``denoiser_conditioning`` while the single conditioner, atom encoder/decoder, token encoder, and
    the single-to-token / token-norm layers stay under ``coordinate_diffusion.denoiser``.

    Args:
        key: The ``score_model``-relative key (leading ``structure_module.score_model.`` already removed).
        tensor: The associated parameter value.

    Returns:
        List of ``(target_key, value)`` pairs; empty when no rule matches this key.
    """
    score_prefix = "coordinate_diffusion.denoiser."
    if key.startswith("single_conditioner."):
        new = convert_keys(key[len("single_conditioner.") :], SINGLE_CONDITIONING_RULES)
        return [] if new is None else [(score_prefix + "single_conditioner." + new, tensor)]
    if key.startswith("pairwise_conditioner."):
        new = convert_keys(key[len("pairwise_conditioner.") :], PAIRWISE_CONDITIONING_RULES)
        return [] if new is None else [("denoiser_conditioning.pairwise_conditioner." + new, tensor)]
    if key.startswith("atom_attention_encoder."):
        return _convert_score_atom_encoder_key(key[len("atom_attention_encoder.") :], tensor)
    if key.startswith("token_transformer.layers."):
        routed = _convert_transformer_block_key(
            key,
            old_prefix="token_transformer.layers.",
            block_prefix=score_prefix + "token_encoder.blocks.",
            pair_norm_prefix="denoiser_conditioning.token_encoder_pair_bias_projection.pair_norms.",
            pair_bias_projection_prefix=("denoiser_conditioning.token_encoder_pair_bias_projection.bias_projections."),
            tensor=tensor,
        )
        return [] if routed is None else [routed]
    if key.startswith("atom_attention_decoder."):
        return _convert_score_atom_decoder_key(key[len("atom_attention_decoder.") :], tensor)
    if key.startswith("s_to_a_linear.0."):
        return [(score_prefix + key.replace("s_to_a_linear.0.", "single_to_token_norm.", 1), tensor)]
    if key.startswith("s_to_a_linear.1."):
        return [(score_prefix + key.replace("s_to_a_linear.1.", "single_to_token_projection.", 1), tensor)]
    if key.startswith("a_norm."):
        return [(score_prefix + key.replace("a_norm.", "token_norm.", 1), tensor)]
    return []


def convert_output_token_feature_update_key(key: str, tensor: Tensor) -> list[tuple[str, Tensor]]:
    r"""
    Convert one ``structure_module.out_token_feat_update.*`` key (the diffusion-token accumulator).

    Args:
        key: The ``out_token_feat_update``-relative key (its checkpoint prefix already removed).
        tensor: The associated parameter value.

    Returns:
        List of ``(target_key, value)`` pairs; empty when no rule matches this key.
    """
    prefix = "coordinate_diffusion.output_token_feature_update."
    if key.startswith("norm_next."):
        return [(prefix + key.replace("norm_next.", "next_norm.", 1), tensor)]
    if key.startswith("fourier_embed.proj."):
        return [(prefix + key.replace("fourier_embed.proj.", "noise_embedding.projection.", 1), tensor)]
    if key.startswith("norm_fourier."):
        return [(prefix + key.replace("norm_fourier.", "noise_norm.", 1), tensor)]
    if key.startswith("transition_block."):
        new = _convert_conditioned_transition_key(key[len("transition_block.") :])
        return [] if new is None else [(prefix + "transition." + new, tensor)]
    return []


def convert_confidence_module_key(
    key: str,
    tensor: Tensor,
    *,
    imitate_trunk: bool = True,
    update_single: bool = True,
) -> list[tuple[str, Tensor]]:
    r"""
    Convert one ``confidence_module.*`` key from the official Boltz-1 confidence module.

    The confidence module embeds its own copies of the input embedder, MSA module, and Pairformer stack;
    this routes each of those (plus the confidence projection heads, transition block, flat trunk keys, and
    single/pair conditioning prefixes) into the OFoldX ``confidence_head.*`` namespace.
    Resolved-class projection rows are exchanged from source ``[resolved,
    unresolved]`` to canonical ``[unresolved, resolved]`` order.

    Args:
        key: The ``confidence_module``-relative key (leading ``confidence_module.`` already removed).
        tensor: The associated parameter value.
        imitate_trunk: Whether the source confidence head contains a copied trunk.
        update_single: Whether its Pairformer contains single-update parameters.

    Returns:
        List of ``(target_key, value)`` pairs; empty when no rule matches this key.
    """
    if key.startswith("input_embedder."):
        input_inner = convert_input_embedder_key(key[len("input_embedder.") :], tensor)
        return [] if input_inner is None else [(input_inner[0], input_inner[1])]
    if key.startswith("msa_module."):
        msa_items = convert_msa_module(key[len("msa_module.") :], tensor)
        return [(f"msa_trunk.{new_key}", value) for new_key, value in msa_items]
    if key.startswith("pairformer_module.layers."):
        index, _, remainder = key[len("pairformer_module.layers.") :].partition(".")
        pairformer_items = (
            convert_rule_tensor(remainder, tensor, PAIRFORMER_LAYER_RULES, "pair_update.")
            if update_single
            else convert_rule_tensor(remainder, tensor, PAIR_ONLY_LAYER_RULES)
        )
        target = "pairformer_stack" if update_single else "pair_update_stack"
        return [(f"{target}.blocks.{new_key}", value) for new_key, value in _prefix_index(index, pairformer_items)]
    if key.startswith("pairformer_stack.layers."):
        index, _, remainder = key[len("pairformer_stack.layers.") :].partition(".")
        pairformer_items = (
            convert_rule_tensor(remainder, tensor, PAIRFORMER_LAYER_RULES, "pair_update.")
            if update_single
            else convert_rule_tensor(remainder, tensor, PAIR_ONLY_LAYER_RULES)
        )
        target = "pairformer_stack" if update_single else "pair_update_stack"
        return [(f"{target}.blocks.{new_key}", value) for new_key, value in _prefix_index(index, pairformer_items)]
    if key.startswith("confidence_heads."):
        confidence_key = _convert_boltz1_confidence_head_key(key[len("confidence_heads.") :])
        if confidence_key is not None and confidence_key.startswith("resolved_projection."):
            tensor = tensor.unflatten(0, (-1, 2)).flip(1).flatten(0, 1)
        return [] if confidence_key is None else [(f"output_head.{confidence_key}", tensor)]
    if key.startswith("transition_block."):
        transition_key = _convert_conditioned_transition_key(key[len("transition_block.") :])
        return [] if transition_key is None else [(f"transition_block.{transition_key}", tensor)]
    if not imitate_trunk:
        for old, new in (
            ("s_norm.", "single_norm."),
            ("z_norm.", "pair_norm."),
            ("rel_pos.linear_layer.", "relative_position_embedder.output_projection."),
            ("token_bonds.", "token_bond_projection."),
        ):
            if key.startswith(old):
                return [(key.replace(old, new, 1), tensor)]
    flat = _CONFIDENCE_FLAT.get(key)
    if flat is not None:
        return [(flat, tensor)]
    for old, new in _CONFIDENCE_PREFIXES:
        if key.startswith(old):
            return [(key.replace(old, new, 1), tensor)]
    return []


def boltz1_config_from_checkpoint(checkpoint: Mapping[str, Any]) -> Boltz1Config:
    r"""Reconstruct the Boltz-1 configuration from checkpoint hyperparameters."""
    hyperparameters: Mapping[str, Any] = checkpoint["hyper_parameters"]
    config = Boltz1Config()
    _check_atom_feature_size(hyperparameters["atom_feature_dim"], config)
    state: Mapping[str, Tensor] = checkpoint["state_dict"]
    training_args: Mapping[str, Any] = hyperparameters["training_args"]
    embedder_args: Mapping[str, Any] = hyperparameters["embedder_args"]
    msa_args: Mapping[str, Any] = hyperparameters["msa_args"]
    pairformer_args: Mapping[str, Any] = hyperparameters["pairformer_args"]
    score_model_args: Mapping[str, Any] = hyperparameters["score_model_args"]
    diffusion_process_args: Mapping[str, Any] = hyperparameters["diffusion_process_args"]
    confidence_model_args: Mapping[str, Any] = hyperparameters["confidence_model_args"]

    config.single_size = hyperparameters["token_s"]
    config.pair_size = hyperparameters["token_z"]
    config.atom_hidden_size = hyperparameters["atom_s"]
    config.atom_pair_hidden_size = hyperparameters["atom_z"]
    config.num_distogram_bins = hyperparameters["num_bins"]
    config.fourier_embedding_size = score_model_args["dim_fourier"]
    config.num_recycles = training_args["recycling_steps"] + 1
    config.use_msa = not hyperparameters.get("no_msa", False)

    config.input_embeddings.num_atom_encoder_blocks = embedder_args["atom_encoder_depth"]
    config.input_embeddings.num_atom_encoder_attention_heads = embedder_args["atom_encoder_heads"]
    config.input_embeddings.use_atom_encoder = not hyperparameters.get("no_atom_encoder", False)

    config.trunk.num_pairformer_blocks = pairformer_args["num_blocks"]
    config.trunk.num_pair_attention_heads = pairformer_args["num_heads"]
    config.trunk.num_msa_blocks = msa_args["msa_blocks"]
    config.trunk.msa_size = msa_args["msa_s"]
    config.trunk.msa_triangle_attention_head_size = msa_args.get("pairwise_head_width", 32)
    config.trunk.num_msa_triangle_attention_heads = msa_args.get("pairwise_num_heads", 4)
    config.trunk.trunk_triangle_attention_head_size = pairformer_args.get("pairwise_head_width", 32)
    config.trunk.num_trunk_triangle_attention_heads = pairformer_args.get("pairwise_num_heads", 4)
    config.trunk.use_paired_feature = msa_args.get("use_paired_feature", False)
    config.trunk.trunk_pair_dropout = pairformer_args["dropout"]
    config.trunk.msa_dropout = msa_args["msa_dropout"]
    config.trunk.msa_pair_dropout = msa_args["z_dropout"]
    config.trunk.update_single = not pairformer_args.get("no_update_s", False)

    config.denoiser.num_token_encoder_blocks = score_model_args["token_transformer_depth"]
    config.denoiser.num_token_encoder_attention_heads = score_model_args["token_transformer_heads"]
    config.denoiser.num_atom_encoder_blocks = score_model_args["atom_encoder_depth"]
    config.denoiser.num_atom_decoder_blocks = score_model_args["atom_decoder_depth"]
    config.denoiser.num_atom_attention_heads = score_model_args["atom_encoder_heads"]
    config.denoiser.atom_hidden_size = config.atom_hidden_size
    config.denoiser.atom_pair_hidden_size = config.atom_pair_hidden_size
    config.denoiser.num_query_atoms = hyperparameters["atoms_per_window_queries"]
    config.denoiser.num_key_atoms = hyperparameters["atoms_per_window_keys"]
    config.denoiser.num_conditioning_transitions = score_model_args["conditioning_transition_layers"]
    config.denoiser.sigma_data = score_model_args["sigma_data"]
    config.denoiser.align_reverse_diffusion = diffusion_process_args["alignment_reverse_diff"]

    confidence = config.confidence
    confidence.enabled = hyperparameters["confidence_prediction"]
    confidence.imitate_trunk = hyperparameters["confidence_imitate_trunk"]
    confidence.compute_pae = hyperparameters["alpha_pae"] > 0
    confidence.num_distogram_bins = confidence_model_args["num_dist_bins"]
    confidence.max_distance = confidence_model_args["max_dist"]
    confidence.add_single_to_pair_product = confidence_model_args["add_s_to_z_prod"]
    confidence.add_single_input_to_single = confidence_model_args["add_s_input_to_s"]
    confidence.add_pair_input_to_pair = confidence_model_args["add_z_input_to_z"]
    confidence.use_single_diffusion = confidence_model_args["use_s_diffusion"]
    confidence_args: Mapping[str, Any] = confidence_model_args["confidence_args"]
    confidence.num_plddt_bins = confidence_args["num_plddt_bins"]
    confidence.num_pde_bins = confidence_args["num_pde_bins"]
    confidence.num_pae_bins = confidence_args["num_pae_bins"]
    if confidence.imitate_trunk:
        confidence.num_pairformer_blocks = config.trunk.num_pairformer_blocks
        confidence.num_pair_attention_heads = config.trunk.num_pair_attention_heads
        confidence.triangle_attention_head_size = config.trunk.trunk_triangle_attention_head_size
        confidence.num_triangle_attention_heads = config.trunk.num_trunk_triangle_attention_heads
        confidence.pair_dropout = config.trunk.trunk_pair_dropout
        confidence.update_single = config.trunk.update_single
    else:
        confidence_pairformer: Mapping[str, Any] = confidence_model_args["pairformer_args"]
        confidence.num_pairformer_blocks = confidence_pairformer["num_blocks"]
        confidence.num_pair_attention_heads = confidence_pairformer["num_heads"]
        confidence.triangle_attention_head_size = confidence_pairformer.get("pairwise_head_width", 32)
        confidence.num_triangle_attention_heads = confidence_pairformer.get("pairwise_num_heads", 4)
        confidence.pair_dropout = confidence_pairformer["dropout"]
        confidence.update_single = not confidence_pairformer.get("no_update_s", False)

    # The presence of the accumulator, rather than a historical config default,
    # is the exact checkpoint evidence for diffusion-single confidence.
    confidence.use_single_diffusion = any(key.startswith("structure_module.out_token_feat_update.") for key in state)
    return config


def _convert_vocabulary_axes(state_dict: dict[str, Tensor], *, imitate_trunk: bool) -> None:
    r"""
    Regenerate the residue-type and MSA-profile input columns (and the MSA one-hot columns) from the 33-class upstream
    alphabet onto the canonical token axis with ``len(TOKENS)`` classes. Every other column keeps its place.
    """
    size = len(_SOURCE_TOKENS)
    suffix_size = 1 + len(Boltz1PocketClass)
    input_weight_keys = _INPUT_SIZE_KEYS | (_CONFIDENCE_INPUT_WEIGHT_KEYS if imitate_trunk else set())
    for key in input_weight_keys & state_dict.keys():
        tensor = state_dict[key]
        profile_start = tensor.shape[-1] - size - suffix_size
        residue_start = profile_start - size
        residue, profile = canonical_word_embeddings(
            tensor[..., residue_start:profile_start],
            tensor[..., profile_start : profile_start + size],
            vocabulary=_SOURCE_TOKENS,
            aliases=_SOURCE_ALIASES,
            dim=-1,
        )
        state_dict[key] = torch.cat(
            (tensor[..., :residue_start], residue, profile, tensor[..., profile_start + size :]), dim=-1
        )
    for key in ("msa_trunk.msa_projection.weight", "confidence_head.msa_trunk.msa_projection.weight"):
        if key in state_dict:
            tensor = state_dict[key]
            (tokens,) = canonical_word_embeddings(
                tensor[..., :size], vocabulary=_SOURCE_TOKENS, aliases=_SOURCE_ALIASES, dim=-1
            )
            state_dict[key] = torch.cat((tokens, tensor[..., size:]), dim=-1)


CONDITIONED_TRANSFORMER_ENCODER_BLOCK_RULES: list[Rule] = compile_rules(
    [
        (r"^transition\.adaln\.s_norm\.", "transition.conditioned_norm.conditioning_norm."),
        (r"^transition\.adaln\.s_scale\.", "transition.conditioned_norm.gate_projection."),
        (r"^transition\.adaln\.s_bias\.", "transition.conditioned_norm.shift_projection."),
        (r"^transition\.swish_gate\.0\.", "transition.gate_value_projection."),
        (r"^transition\.a_to_b\.", "transition.expand_projection."),
        (r"^transition\.b_to_a\.", "transition.output_projection."),
        (r"^transition\.output_projection\.0\.", "transition.conditioning_gate_projection."),
        (r"^adaln\.s_norm\.", "conditioned_norm.conditioning_norm."),
        (r"^adaln\.s_scale\.", "conditioned_norm.gate_projection."),
        (r"^adaln\.s_bias\.", "conditioned_norm.shift_projection."),
        (r"^pair_bias_attn\.proj_q\.", "attention.projection.query_projection."),
        (r"^pair_bias_attn\.proj_k\.", "attention.projection.key_projection."),
        (r"^pair_bias_attn\.proj_v\.", "attention.projection.value_projection."),
        (r"^pair_bias_attn\.proj_g\.", "attention.projection.gate_projection."),
        (r"^pair_bias_attn\.proj_o\.", "attention.projection.output_projection."),
        (r"^output_projection_linear\.", "output_gate_projection."),
        (r"^output_projection\.0\.", None),
    ]
)


DISTOGRAM_RULES: list[Rule] = compile_rules([(r"^distogram\.", "projection.")])


ATOM_ENCODER_RULES: list[Rule] = compile_rules(
    [
        (r"^embed_atom_features\.", "atom_feature_projection."),
        (r"^embed_atompair_ref_pos\.", "atom_pair_encoder.distance_vector_projection."),
        (r"^embed_atompair_ref_dist\.", "atom_pair_encoder.inverse_distance_projection."),
        (r"^embed_atompair_mask\.", "atom_pair_encoder.distance_mask_projection."),
        (r"^c_to_p_trans_q\.1\.", "atom_pair_encoder.left_atom_projection."),
        (r"^c_to_p_trans_k\.1\.", "atom_pair_encoder.right_atom_projection."),
        (r"^p_mlp\.1\.", "atom_pair_encoder.feed_forward.input_projection."),
        (r"^p_mlp\.3\.", "atom_pair_encoder.feed_forward.intermediate_projections.0."),
        (r"^p_mlp\.5\.", "atom_pair_encoder.feed_forward.output_projection."),
        (r"^s_to_c_trans\.0\.", "trunk_conditioning.single_norm."),
        (r"^s_to_c_trans\.1\.", "trunk_conditioning.single_projection."),
        (r"^z_to_p_trans\.0\.", "trunk_conditioning.pair_norm."),
        (r"^z_to_p_trans\.1\.", "trunk_conditioning.pair_projection."),
    ]
)

# Boltz embeds key-minus-query reference offsets, OFoldX query-minus-key ones; the weight changes sign.
_KEY_MINUS_QUERY_OFFSET_WEIGHT = "embed_atompair_ref_pos.weight"


SINGLE_CONDITIONING_RULES: list[Rule] = compile_rules(
    [
        (r"^norm_single\.", "single_norm."),
        (r"^single_embed\.", "single_projection."),
        (r"^fourier_embed\.proj\.", "noise_embedding.projection."),
        (r"^norm_fourier\.", "noise_norm."),
        (r"^fourier_to_single\.", "noise_projection."),
        *transition_index_rules(),
    ]
)


PAIRWISE_CONDITIONING_RULES: list[Rule] = compile_rules(
    [
        (r"^dim_pairwise_init_proj\.0\.", "input_norm."),
        (r"^dim_pairwise_init_proj\.1\.", "input_projection."),
        *transition_index_rules(),
    ]
)


PAIRFORMER_LAYER_RULES: list[Rule] = compile_rules(
    [
        (r"^pre_norm_s\.", "pair_attention.hidden_norm."),
        (r"^attention\.norm_s\.", "pair_attention.hidden_norm."),
        (r"^attention\.proj_q\.", "pair_attention.attention.projection.query_projection."),
        (r"^attention\.proj_k\.", "pair_attention.attention.projection.key_projection."),
        (r"^attention\.proj_v\.", "pair_attention.attention.projection.value_projection."),
        (r"^attention\.proj_g\.", "pair_attention.attention.projection.gate_projection."),
        (r"^attention\.proj_o\.", "pair_attention.attention.projection.output_projection."),
        (r"^attention\.proj_z\.0\.", "pair_attention.pair_norm."),
        (r"^attention\.proj_z\.1\.", "pair_attention.bias_projection."),
        *triangle_multiplication_rules("tri_mul_out", "pair_update.triangle_multiplication_outgoing"),
        *triangle_multiplication_rules("tri_mul_in", "pair_update.triangle_multiplication_incoming"),
        *triangle_attention_rules("tri_att_start", "pair_update.triangle_attention_starting_node"),
        *triangle_attention_rules("tri_att_end", "pair_update.triangle_attention_ending_node"),
        *transition_rules("transition_s", "single_transition"),
        *transition_rules("transition_z", "pair_update.transition"),
    ]
)


_DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def _convert_normalized_projections(state_dict: dict[str, Tensor], *, config: Boltz1Config) -> None:
    r"""Convert the source denoiser and confidence projections onto the canonical feature axis."""
    source_index = {token: index for index, token in enumerate(_SOURCE_TOKENS)}
    vocabulary = source_vocabulary_projection(source_index, _SOURCE_ALIASES)
    scalar_size = 1 + len(Boltz1PocketClass)
    feature_transform = torch.block_diag(vocabulary, vocabulary, torch.eye(scalar_size, dtype=vocabulary.dtype))
    if _DENOISER_CONDITIONER_PREFIX + "single_norm.weight" in state_dict:
        canonicalize_feature_projections(
            state_dict,
            normalization=_DENOISER_CONDITIONER_PREFIX + "single_norm.",
            projections=(_DENOISER_CONDITIONER_PREFIX + "single_projection.",),
            target=_DENOISER_CONDITIONER_PREFIX + "single_projection.",
            feature_transform=feature_transform,
        )
    if _CONFIDENCE_NORM_PREFIX + "weight" in state_dict:
        projections = [
            _CONFIDENCE_CONDITIONING_PREFIX + "pair_left_projection.",
            _CONFIDENCE_CONDITIONING_PREFIX + "pair_right_projection.",
        ]
        if config.confidence.add_single_to_pair_product:
            projections.extend(
                (
                    _CONFIDENCE_CONDITIONING_PREFIX + "single_to_pair_product_left.",
                    _CONFIDENCE_CONDITIONING_PREFIX + "single_to_pair_product_right.",
                )
            )
        if config.confidence.add_single_input_to_single:
            projections.append("confidence_head.input_single_projection.")
        canonicalize_feature_projections(
            state_dict,
            normalization=_CONFIDENCE_NORM_PREFIX,
            projections=tuple(projections),
            target=_CONFIDENCE_CONDITIONING_PREFIX + "input_projection.",
            feature_transform=feature_transform,
        )


def _check_atom_feature_size(atom_feature_dim: int, config: Boltz1Config) -> None:
    if atom_feature_dim != config.atom_feature_size:
        fail("value_invalid", RequestRef("atom_feature_dim", str(atom_feature_dim)), expected=config.atom_feature_size)


def _check_computed_buffers(model: Boltz1Model, state_dict: Mapping[str, Tensor]) -> None:
    r"""
    Check a release's copies of the tensors the model computes from its configuration.

    The release serialized these tensors although its configuration determines them, so they are evidence
    about that configuration rather than state to load: a disagreement means the configuration does not
    describe the checkpoint.
    """
    for source_key, released in state_dict.items():
        buffer_name = _COMPUTED_BUFFERS.get(source_key.removeprefix("module."))
        if buffer_name is not None and not torch.equal(released, model.get_buffer(buffer_name).to(released)):
            fail("value_invalid", RequestRef("checkpoint", source_key), disagrees_with=buffer_name)


_TRUNK_FLAT = {
    "s_init.weight": "single_init_projection.weight",
    "z_init_1.weight": "pair_left_projection.weight",
    "z_init_2.weight": "pair_right_projection.weight",
    "rel_pos.linear_layer.weight": "relative_position_embedder.output_projection.weight",
    "token_bonds.weight": "token_bond_projection.weight",
    "s_norm.weight": "single_recycle_norm.weight",
    "s_norm.bias": "single_recycle_norm.bias",
    "z_norm.weight": "pair_recycle_norm.weight",
    "z_norm.bias": "pair_recycle_norm.bias",
    "s_recycle.weight": "single_recycle_projection.weight",
    "z_recycle.weight": "pair_recycle_projection.weight",
}

# Released tensors the model computes from its configuration: source key -> model buffer.
_COMPUTED_BUFFERS = {"confidence_module.boundaries": "confidence_head.conditioning.boundaries"}

_CONFIDENCE_FLAT = {
    "s_init.weight": "single_init_projection.weight",
    "z_init_1.weight": "pair_left_projection.weight",
    "z_init_2.weight": "pair_right_projection.weight",
    "rel_pos.linear_layer.weight": "relative_position_embedder.output_projection.weight",
    "token_bonds.weight": "token_bond_projection.weight",
    "s_norm.weight": "single_recycle_norm.weight",
    "s_norm.bias": "single_recycle_norm.bias",
    "z_norm.weight": "pair_recycle_norm.weight",
    "z_norm.bias": "pair_recycle_norm.bias",
    "s_recycle.weight": "single_recycle_projection.weight",
    "z_recycle.weight": "pair_recycle_projection.weight",
    "final_s_norm.weight": "final_single_norm.weight",
    "final_s_norm.bias": "final_single_norm.bias",
    "final_z_norm.weight": "final_pair_norm.weight",
    "final_z_norm.bias": "final_pair_norm.bias",
}

_CONFIDENCE_PREFIXES = (
    ("dist_bin_pairwise_embed.", "conditioning.distance_embedding."),
    ("s_diffusion_norm.", "conditioning.diffusion_single_norm."),
    ("s_diffusion_to_s.", "conditioning.diffusion_single_projection."),
    ("s_inputs_norm.", "input_single_norm."),
    ("s_input_to_s.", "input_single_projection."),
    ("s_to_z_transpose.", "conditioning.pair_right_projection."),
    ("s_to_z_prod_in1.", "conditioning.single_to_pair_product_left."),
    ("s_to_z_prod_in2.", "conditioning.single_to_pair_product_right."),
    ("s_to_z_prod_out.", "conditioning.single_to_pair_product_out."),
    ("s_to_z.", "conditioning.pair_left_projection."),
)


def _convert_score_atom_encoder_key(key: str, tensor: Tensor) -> list[tuple[str, Tensor]]:
    atom_entry = _convert_atom_encoder_base_key(key, tensor)
    if atom_entry is not None:
        atom_key, atom_tensor = atom_entry
        if atom_key.startswith("atom_encoder.noisy_position_projection."):
            if key == "r_to_q_trans.weight":
                # Clone the 3-column slice so it owns its storage; a bare view would not cover the
                # source weight's storage and safetensors refuses to serialize it on save (persistence).
                atom_tensor = atom_tensor[:, :3].clone()
            return [("coordinate_diffusion.denoiser." + atom_key, atom_tensor)]
        return [("denoiser_conditioning." + atom_key, atom_tensor)]
    routed = _convert_transformer_block_key(
        key,
        old_prefix="atom_encoder.diffusion_transformer.layers.",
        block_prefix="coordinate_diffusion.denoiser.atom_encoder.atom_transformer.transformer.blocks.",
        pair_norm_prefix="denoiser_conditioning.atom_encoder_pair_bias_projection.pair_norms.",
        pair_bias_projection_prefix="denoiser_conditioning.atom_encoder_pair_bias_projection.bias_projections.",
        tensor=tensor,
    )
    if routed is not None:
        return [routed]
    if key.startswith("atom_to_token_trans.0."):
        return [
            (
                "coordinate_diffusion.denoiser."
                + key.replace(
                    "atom_to_token_trans.0.",
                    "atom_encoder.token_projection.",
                    1,
                ),
                tensor,
            )
        ]
    return []


def _convert_score_atom_decoder_key(key: str, tensor: Tensor) -> list[tuple[str, Tensor]]:
    routed = _convert_transformer_block_key(
        key,
        old_prefix="atom_decoder.diffusion_transformer.layers.",
        block_prefix="coordinate_diffusion.denoiser.atom_decoder.atom_transformer.transformer.blocks.",
        pair_norm_prefix="denoiser_conditioning.atom_decoder_pair_bias_projection.pair_norms.",
        pair_bias_projection_prefix="denoiser_conditioning.atom_decoder_pair_bias_projection.bias_projections.",
        tensor=tensor,
    )
    if routed is not None:
        return [routed]
    if key.startswith("a_to_q_trans."):
        return [
            (
                "coordinate_diffusion.denoiser." + key.replace("a_to_q_trans.", "atom_decoder.token_projection.", 1),
                tensor,
            )
        ]
    if key.startswith("atom_feat_to_atom_pos_update.0."):
        return [
            (
                "coordinate_diffusion.denoiser."
                + key.replace(
                    "atom_feat_to_atom_pos_update.0.",
                    "atom_decoder.position_norm.",
                    1,
                ),
                tensor,
            )
        ]
    if key.startswith("atom_feat_to_atom_pos_update.1."):
        return [
            (
                "coordinate_diffusion.denoiser."
                + key.replace(
                    "atom_feat_to_atom_pos_update.1.",
                    "atom_decoder.position_update_projection.",
                    1,
                ),
                tensor,
            )
        ]
    return []


def _convert_atom_encoder_base_key(key: str, tensor: Tensor) -> tuple[str, Tensor] | None:
    new = convert_keys(key, ATOM_ENCODER_RULES)
    if new is not None and new != key:
        return new, -tensor if key == _KEY_MINUS_QUERY_OFFSET_WEIGHT else tensor
    if key.startswith("r_to_q_trans."):
        return key.replace("r_to_q_trans.", "atom_encoder.noisy_position_projection.", 1), tensor
    return None


def _convert_transformer_block_key(
    key: str,
    *,
    old_prefix: str,
    block_prefix: str,
    pair_norm_prefix: str,
    pair_bias_projection_prefix: str,
    tensor: Tensor,
) -> tuple[str, Tensor] | None:
    if not key.startswith(old_prefix):
        return None
    index, _, remainder = key[len(old_prefix) :].partition(".")
    pair_bias = _convert_pair_bias_projection_suffix(remainder)
    if pair_bias is not None:
        kind, suffix = pair_bias
        prefix = pair_norm_prefix if kind == "norm" else pair_bias_projection_prefix
        return (f"{prefix}{index}.{suffix}", tensor)
    new = convert_keys(remainder, CONDITIONED_TRANSFORMER_ENCODER_BLOCK_RULES)
    return None if new is None else (f"{block_prefix}{index}.{new}", tensor)


def _convert_boltz1_confidence_head_key(key: str) -> str | None:
    replacements = {
        "to_pde_logits.": "pde_projection.",
        "to_plddt_logits.": "plddt_projection.",
        "to_resolved_logits.": "resolved_projection.",
        "to_pae_logits.": "pae_projection.",
    }
    for old, new in replacements.items():
        if key.startswith(old):
            return key.replace(old, new, 1)
    return None


def _convert_conditioned_transition_key(key: str) -> str | None:
    if key.startswith("adaln.a_norm."):
        return None
    replacements = (
        ("adaln.s_norm.", "conditioned_norm.conditioning_norm."),
        ("adaln.s_scale.", "conditioned_norm.gate_projection."),
        ("adaln.s_bias.", "conditioned_norm.shift_projection."),
        ("swish_gate.0.", "gate_value_projection."),
        ("a_to_b.", "expand_projection."),
        ("b_to_a.", "output_projection."),
        ("output_projection.0.", "conditioning_gate_projection."),
    )
    for old, new in replacements:
        if key.startswith(old):
            return key.replace(old, new, 1)
    return None


def _convert_pair_bias_projection_suffix(key: str) -> tuple[str, str] | None:
    if key.startswith("pair_bias_attn.proj_z.0."):
        return ("norm", key[len("pair_bias_attn.proj_z.0.") :])
    if key.startswith("pair_bias_attn.proj_z.1."):
        return ("projection", key[len("pair_bias_attn.proj_z.1.") :])
    return None


def _prefix_index(index: str, items: list[tuple[str, Tensor]]) -> list[tuple[str, Tensor]]:
    return [(f"{index}.{key}", value) for key, value in items]


def main(argv: list[str] | None = None) -> None:
    r"""Run Boltz-1 checkpoint conversion from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Path to the source structure checkpoint (.ckpt).")
    parser.add_argument("output_dir", type=Path, help="Path to the local output repository.")
    parser.add_argument(
        "--dtype", choices=("keep", *_DTYPES), default="keep", help="Floating-point dtype for converted weights."
    )
    add_hub_arguments(parser)
    args = parser.parse_args(argv)
    convert_boltz1_checkpoint(
        args.checkpoint,
        args.output_dir,
        dtype=None if args.dtype == "keep" else _DTYPES[args.dtype],
        repo_id=args.repo_id,
        token=args.token,
        private=args.private,
    )


if __name__ == "__main__":
    main()
