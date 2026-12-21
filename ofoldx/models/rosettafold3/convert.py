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

r"""Checkpoint conversion for RoseTTAFold3."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import Any, cast

import torch
from torch import Tensor

from ...data.tokenization import TOKENS
from ...errors import SourceRef, fail
from ..convert import (
    ConvertConfig,
    canonical_word_embeddings,
    canonicalize_feature_projections,
    save_repository,
    source_vocabulary_projection,
)
from .config import RosettaFold3Config
from .model import RosettaFold3Model
from .pipeline import RosettaFold3Pipeline
from .processor import RosettaFold3Processor

#: Released RoseTTAFold3 token order, written in canonical spelling.
_SOURCE_TOKENS: tuple[str, ...] = (
    *"ARNDCQEGHILKMFPSTWYVX",
    *(f"RNA_{x}" for x in "ACGUN"),
    *(f"DNA_{x}" for x in "ACGTN"),
    "-",
)
#: Aliases used for canonical classes absent from the released vocabulary.
_SOURCE_ALIASES: dict[str, str] = {"OTHER": "X"}
_SOURCE_TOKEN_FEATURE_SIZE = 2 * len(_SOURCE_TOKENS) + 1
_TOKEN_FEATURE_WEIGHT_KEYS = frozenset(
    {
        "feature_initializer.to_s_init.weight",
        "feature_initializer.to_z_init_i.weight",
        "feature_initializer.to_z_init_j.weight",
        "recycler.msa_module.msa_subsampler.emb_S_inputs.weight",
    }
)
_MSA_WEIGHT_KEY = "recycler.msa_module.msa_subsampler.emb_msa.weight"
_CONDITIONER_PREFIX = "coordinate_denoiser.conditioning.single_conditioning.single_projection."
_CONFIDENCE_PROJECTION_PREFIX = "confidence_head.single_input_projection."
_CONFIDENCE_RIGHT_PREFIX = "confidence_head.input_right_projection."
_CONFIDENCE_LEFT_PREFIX = "confidence_head.input_left_projection."
_CONFIDENCE_NORM_PREFIX = "confidence_head.input_feature_norm."


class RosettaFold3ConvertConfig(ConvertConfig):
    r"""CLI configuration for converting a RoseTTAFold3 checkpoint into an OFoldX repository."""


def convert_rosettafold3_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    repo_id: str | None = None,
    push_to_hub: bool | None = None,
    token: str | None = None,
    private: bool = False,
) -> None:
    r"""
    Convert a released RoseTTAFold3 checkpoint and write an OFoldX repository.

    Args:
        checkpoint_path: Path to a released RF3 Foundry ``.ckpt`` file.
        output_dir: Path to the local output repository.
        repo_id: Optional Hub repository to upload after writing locally.
        push_to_hub: Whether to upload to ``repo_id``. Defaults to uploading whenever ``repo_id`` is given.
        token: Optional Hugging Face token.
        private: Whether a newly created Hub repository is private.
    """
    model = convert_rosettafold3_model(checkpoint_path)
    pipeline = RosettaFold3Pipeline(
        model=model,
        processor=RosettaFold3Processor.from_model(model),
    )
    save_repository(
        pipeline,
        output_dir,
        repo_id=repo_id,
        push_to_hub=push_to_hub,
        token=token,
        private=private,
    )


def convert_rosettafold3_model(
    checkpoint_path: str | PathLike[str],
) -> RosettaFold3Model:
    r"""
    Convert a released RoseTTAFold3 checkpoint and return the loaded model.

    Foundry evaluation uses EMA parameters from ``shadow.*`` when the checkpoint
    enables EMA, and live parameters from ``model.*`` otherwise. Strict assignment
    loading preserves the selected tensors' precision and values.

    Args:
        checkpoint_path: Path to the released RF3 Foundry ``.ckpt`` file.

    Returns:
        The model with strictly loaded weights in evaluation mode.
    """
    from accelerate import init_empty_weights

    checkpoint = _load_reference_checkpoint(checkpoint_path)
    reference_state = _extract_inference_state(checkpoint)
    net = checkpoint["train_cfg"]["model"]["net"] if "train_cfg" in checkpoint else None
    config = _infer_rosettafold3_config(reference_state, net=net)
    with init_empty_weights(include_buffers=False):
        model = RosettaFold3Model(config)
    translated = translate_rosettafold3_state(model, reference_state)
    model.load_state_dict(translated, strict=True, assign=True)
    loaded_state = model.state_dict()
    for key, value in translated.items():
        if loaded_state[key].dtype != value.dtype:
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item=key),
                expected_dtype=str(value.dtype),
                actual_dtype=str(loaded_state[key].dtype),
            )
    model.eval()
    return model


def _infer_rosettafold3_config(
    reference_state: Mapping[str, Tensor], *, net: Mapping[str, Any] | None = None
) -> RosettaFold3Config:
    r"""
    Infer checkpoint architecture options from raw model parameters.

    Checkpoints with canonical confidence layer norms and bin counts are supported.
    Foundry specifies the distance feature independently for each atom encoder.
    Tensor-only checkpoints use the MSA width to infer the distance feature.

    Raises:
        InvalidRequestError: If the checkpoint uses an unsupported layout.
    """
    source = _normalize_reference_state(reference_state)
    config = RosettaFold3Config()
    msa_weight = next(
        (value for key, value in source.items() if key.endswith("msa_subsampler.emb_msa.weight")),
        None,
    )
    source_dim_raw_msa = (
        int(msa_weight.shape[1]) if msa_weight is not None and msa_weight.ndim == 2 else len(_SOURCE_TOKENS) + 3
    )
    if source_dim_raw_msa not in (len(_SOURCE_TOKENS) + 2, len(_SOURCE_TOKENS) + 3):
        fail(
            "checkpoint_invalid",
            SourceRef("checkpoint", 0, item="emb_msa.weight"),
            expected_shape_width=len(_SOURCE_TOKENS) + 3,
            actual_shape_width=source_dim_raw_msa,
        )
    config.trunk.msa_module.msa_embedder.raw_msa_size = len(TOKENS) + source_dim_raw_msa - len(_SOURCE_TOKENS)

    required_confidence_keys = (
        "confidence_head.layernorm_pde.weight",
        "confidence_head.layernorm_pae.weight",
        "confidence_head.layernorm_plddt.weight",
        "confidence_head.layernorm_exp_resolved.weight",
    )
    present_confidence = [key for key in required_confidence_keys if key in source]
    if present_confidence and len(present_confidence) != len(required_confidence_keys):
        missing_key = next(key for key in required_confidence_keys if key not in source)
        fail(
            "checkpoint_invalid", SourceRef("checkpoint", 0, item=missing_key), reason="partial confidence-head layout"
        )
    af3_style = len(present_confidence) == len(required_confidence_keys)
    config.confidence.use_af3_style_binning_and_final_layer_norms = af3_style
    if not af3_style:
        config.confidence.predicted_distance_bins.num_distance_bins = 10
        config.confidence.predicted_distance_bins.min_distance = 3.375
        config.confidence.predicted_distance_bins.max_distance = 20.875
    predicted_distance_key = "confidence_head.process_pred_distances.weight"
    predicted_distance_weight = source.get(predicted_distance_key)
    if (
        predicted_distance_weight is None
        or predicted_distance_weight.ndim != 2
        or int(predicted_distance_weight.shape[1]) != config.confidence.predicted_distance_bins.num_categories
    ):
        fail(
            "checkpoint_invalid",
            SourceRef("checkpoint", 0, item=predicted_distance_key),
            expected_input_size=config.confidence.predicted_distance_bins.num_categories,
            actual_input_size=(
                int(predicted_distance_weight.shape[1])
                if predicted_distance_weight is not None and predicted_distance_weight.ndim == 2
                else None
            ),
        )

    use_squared = source_dim_raw_msa == len(_SOURCE_TOKENS) + 3
    input_encoder = config.input_embeddings.input_feature_embedder.atom_attention_encoder
    diffusion_encoder = config.denoiser.atom_encoder
    if net is None:
        input_encoder.use_inverse_squared_distance = diffusion_encoder.use_inverse_squared_distance = use_squared
    else:
        source_input = net["feature_initializer"]["input_feature_embedder"]["atom_attention_encoder"]
        source_diffusion = net["diffusion_module"]["atom_attention_encoder"]
        input_encoder.use_inverse_squared_distance = source_input.get("use_inv_dist_squared", use_squared)
        diffusion_encoder.use_inverse_squared_distance = source_diffusion.get("use_inv_dist_squared", use_squared)
    cb_keys = (
        "confidence_head.process_cb_distances.weight",
        "confidence_head.process_Cb_distances.weight",
    )
    present_cb_keys = [key for key in cb_keys if key in source]
    if present_cb_keys:
        cb_weight = source[present_cb_keys[0]]
        expected_cb_categories = config.confidence.c_beta_distance_bins.num_categories
        if cb_weight.ndim != 2 or int(cb_weight.shape[1]) != expected_cb_categories:
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item=present_cb_keys[0]),
                expected_input_size=expected_cb_categories,
                actual_input_size=(int(cb_weight.shape[1]) if cb_weight is not None and cb_weight.ndim == 2 else None),
            )
        config.confidence.use_c_beta_distances = True
    return config


def translate_rosettafold3_state(
    model: torch.nn.Module,
    reference_state: Mapping[str, Tensor],
) -> dict[str, Tensor]:
    r"""
    Translate released RF3 parameters into OFoldX model state keys.

    Foundry builds bias-free attention queries and leaves unused query biases
    in some checkpoint files. All remaining parameters must map to the target
    with the required shape and compatible dtype.

    Floating tensors are returned with their original checkpoint dtype and values;
    loading uses ``assign=True`` so the model adopts those dtypes rather than silently
    casting to the meta model's default precision. Integral and boolean tensors must
    match the target dtype exactly.

    Raises:
        InvalidRequestError: ``checkpoint_invalid`` for missing, unexpected, or
            shape- or non-floating-dtype-mismatched tensors.
    """
    source = _normalize_reference_state(reference_state)
    target_state = model.state_dict()
    translated: dict[str, Tensor] = {}
    for source_key, value in source.items():
        converted_value = value
        if source_key in _TOKEN_FEATURE_WEIGHT_KEYS:
            converted_value = _convert_trailing_token_feature_axis(converted_value)
        elif source_key == _MSA_WEIGHT_KEY:
            converted_value = _convert_raw_msa_weight(converted_value)
        for target_key, tensor in _convert_source_entry(source_key, converted_value):
            if source_key.endswith(".attention_pair_bias.to_q.bias") and target_key not in target_state:
                continue
            if target_key in translated:
                fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=target_key))
            translated[target_key] = tensor

    _pack_conditioned_adaptive_norms(translated)
    if _CONDITIONER_PREFIX + "feature_sum" in target_state:
        canonicalize_feature_projections(
            translated,
            normalization=_CONDITIONER_PREFIX + "source_norm.",
            projections=(_CONDITIONER_PREFIX,),
            target=_CONDITIONER_PREFIX,
            feature_transform=_conditioner_transform(),
        )
    if _CONFIDENCE_PROJECTION_PREFIX + "feature_sum" in target_state:
        _canonicalize_confidence_input_projection(translated)
    _map_confidence_atom_slots(model, translated, target_state)

    # Check every target tensor is present with matching shape and dtype.
    missing = sorted(set(target_state) - set(translated))
    if missing:
        fail(
            "checkpoint_invalid",
            *(SourceRef("checkpoint", 0, item=key) for key in missing[:20]),
            missing=len(missing),
        )
    unexpected = sorted(set(translated) - set(target_state))
    if unexpected:
        fail(
            "checkpoint_invalid",
            *(SourceRef("checkpoint", 0, item=key) for key in unexpected[:20]),
            unexpected=len(unexpected),
        )
    checked: dict[str, Tensor] = {}
    for key, value in translated.items():
        target = target_state[key]
        if tuple(value.shape) != tuple(target.shape):
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item=key),
                expected_shape=tuple(target.shape),
                actual_shape=tuple(value.shape),
            )
        if value.is_floating_point() and target.is_floating_point():
            # Keep the checkpoint's floating precision; strict assign loading
            # replaces the meta target tensor with this exact dtype and values.
            pass
        elif value.dtype != target.dtype:
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item=key),
                expected_dtype=str(target.dtype),
                actual_dtype=str(value.dtype),
            )
        checked[key] = value.contiguous()
    return checked


def _conditioner_transform() -> Tensor:
    r"""Map canonical token planes and deletion mean to the checkpoint conditioning axes."""
    index = {token: row for row, token in enumerate(_SOURCE_TOKENS)}
    vocabulary = source_vocabulary_projection(index, _SOURCE_ALIASES)
    return torch.block_diag(vocabulary, vocabulary, vocabulary.new_ones((1, 1)))


def _convert_trailing_token_feature_axis(source: Tensor) -> Tensor:
    r"""Regenerate trailing token identity and MSA profile planes onto the canonical token axis."""
    if source.ndim < 1 or source.shape[-1] < _SOURCE_TOKEN_FEATURE_SIZE:
        fail(
            "checkpoint_invalid",
            SourceRef("checkpoint", 0, item="token feature weight"),
            expected_shape_width=_SOURCE_TOKEN_FEATURE_SIZE,
            actual_shape_width=int(source.shape[-1]) if source.ndim else 0,
        )
    prefix = source[..., :-_SOURCE_TOKEN_FEATURE_SIZE]
    token_features = source[..., -_SOURCE_TOKEN_FEATURE_SIZE:]
    size = len(_SOURCE_TOKENS)
    residue, profile = canonical_word_embeddings(
        token_features[..., :size],
        token_features[..., size : 2 * size],
        vocabulary=_SOURCE_TOKENS,
        aliases=_SOURCE_ALIASES,
        dim=-1,
    )
    return torch.cat((prefix, residue, profile, token_features[..., 2 * size :]), dim=-1).contiguous()


def _convert_raw_msa_weight(source: Tensor) -> Tensor:
    r"""Regenerate the one-hot MSA token columns onto the canonical token axis."""
    if source.ndim != 2 or source.shape[1] < len(_SOURCE_TOKENS):
        fail(
            "checkpoint_invalid",
            SourceRef("checkpoint", 0, item=_MSA_WEIGHT_KEY),
            expected_shape_width=len(_SOURCE_TOKENS) + 3,
            actual_shape_width=int(source.shape[1]) if source.ndim == 2 else 0,
        )
    size = len(_SOURCE_TOKENS)
    (tokens,) = canonical_word_embeddings(source[:, :size], vocabulary=_SOURCE_TOKENS, aliases=_SOURCE_ALIASES, dim=1)
    return torch.cat((tokens, source[:, size:]), dim=1).contiguous()


def _canonicalize_confidence_input_projection(translated: dict[str, Tensor]) -> None:
    r"""Fold confidence feature normalization and both input projections into canonical state."""
    right_key = _CONFIDENCE_RIGHT_PREFIX + "weight"
    left_key = _CONFIDENCE_LEFT_PREFIX + "weight"
    if right_key not in translated or left_key not in translated:
        missing = right_key if right_key not in translated else left_key
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=missing))
    right = translated[right_key]
    left = translated[left_key]
    if right.ndim != 2 or left.ndim != 2 or right.shape[-1] != left.shape[-1]:
        fail(
            "checkpoint_invalid",
            SourceRef("checkpoint", 0, item=right_key),
            expected_shape_width=tuple(left.shape) if left.ndim == 2 else None,
            actual_shape_width=tuple(right.shape) if right.ndim == 2 else None,
        )
    translated[_CONFIDENCE_NORM_PREFIX + "weight"] = right.new_ones(int(right.shape[-1]))
    canonicalize_feature_projections(
        translated,
        normalization=_CONFIDENCE_NORM_PREFIX,
        projections=(_CONFIDENCE_RIGHT_PREFIX, _CONFIDENCE_LEFT_PREFIX),
        target=_CONFIDENCE_PROJECTION_PREFIX,
        feature_transform=_conditioner_transform(),
    )


def _map_confidence_atom_slots(
    model: torch.nn.Module,
    translated: dict[str, Tensor],
    target_state: Mapping[str, Tensor],
) -> None:
    r"""Validate checkpoint per-slot atom logits against the configured RF3 23-slot layout."""
    config = cast(RosettaFold3Model, model).config
    bins_by_key = {
        "confidence_head.plddt_projection.weight": int(config.confidence.num_plddt_bins),
        "confidence_head.resolved_projection.weight": int(config.confidence.num_resolved_bins),
    }
    for key, num_logit_bins in bins_by_key.items():
        source = translated.get(key)
        target = target_state.get(key)
        if source is None or target is None:
            continue
        if source.ndim != 2 or target.ndim != 2 or int(source.shape[0]) % num_logit_bins:
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item=key),
                expected_shape=tuple(target.shape),
                actual_shape=tuple(source.shape),
            )
        source_slots = int(source.shape[0]) // num_logit_bins
        target_slots = int(target.shape[0]) // num_logit_bins
        if source.shape[1] != target.shape[1] or source_slots != target_slots:
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item=key),
                expected_shape=tuple(target.shape),
                actual_shape=tuple(source.shape),
                expected_atom_slots=target_slots,
                actual_atom_slots=source_slots,
            )


def _transition_entry(rest: str, target: str, tensor: Tensor) -> list[tuple[str, Tensor]]:
    rules = {
        "layer_norm_1.": "input_norm.",
        "linear_1.": "feed_forward.gate_projection.",
        "linear_2.": "feed_forward.value_projection.",
        "linear_3.": "feed_forward.output_projection.",
    }
    for source_prefix, target_prefix in rules.items():
        if rest.startswith(source_prefix):
            return [(target + "." + target_prefix + rest[len(source_prefix) :], tensor)]
    fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=rest))


def _triangle_multiplication_entry(rest: str, target: str, tensor: Tensor) -> list[tuple[str, Tensor]]:
    if rest in {"p_in.weight", "g_in.weight"}:
        half = tensor.shape[0] // 2
        if rest == "p_in.weight":
            return [
                (target + ".left_projection.weight", tensor[:half].clone()),
                (target + ".right_projection.weight", tensor[half:].clone()),
            ]
        return [
            (target + ".left_gate_projection.weight", tensor[:half].clone()),
            (target + ".right_gate_projection.weight", tensor[half:].clone()),
        ]
    rules = {
        "norm_in.": "input_norm.",
        "norm_out.": "output_norm.",
        "p_out.": "output_projection.",
        "g_out.": "gate_projection.",
    }
    for source_prefix, target_prefix in rules.items():
        if rest.startswith(source_prefix):
            return [(target + "." + target_prefix + rest[len(source_prefix) :], tensor)]
    fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=rest))


def _triangle_attention_entry(rest: str, target: str, tensor: Tensor) -> list[tuple[str, Tensor]]:
    rules = {
        "norm.": "pair_norm.",
        "to_b.": "bias_projection.",
        "to_q.": "attention.projection.query_projection.",
        "to_k.": "attention.projection.key_projection.",
        "to_v.": "attention.projection.value_projection.",
        "to_g.": "attention.projection.gate_projection.",
        "to_out.": "attention.projection.output_projection.",
    }
    for source_prefix, target_prefix in rules.items():
        if rest.startswith(source_prefix):
            return [(target + "." + target_prefix + rest[len(source_prefix) :], tensor)]
    fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=rest))


def _adaptive_norm_entry(rest: str, target: str, tensor: Tensor) -> list[tuple[str, Tensor]]:
    if rest == "ln_s.weight":
        return [(target + ".conditioning_norm.weight", tensor)]
    if rest == "to_gain.0.weight":
        return [(target + ".__scale_weight", tensor)]
    if rest == "to_bias.weight":
        return [(target + ".__shift_weight", tensor)]
    if rest == "to_gain.0.bias":
        return [(target + ".conditioning_scale_bias", tensor)]
    fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=rest))


def _pack_conditioned_adaptive_norms(state: dict[str, Tensor]) -> None:
    r"""Pack RF3 AdaLN gain and bias projections into the shared conditioned-norm layout."""
    for key in tuple(state):
        if not key.endswith(".__scale_weight"):
            continue
        prefix = key[: -len(".__scale_weight")]
        scale = state.pop(key)
        shift = state.pop(prefix + ".__shift_weight")
        state[prefix + ".conditioning_projection.weight"] = torch.cat((scale, shift), dim=0).contiguous()


def _diffusion_block_entry(
    rest: str,
    target: str,
    pair_bias_target: str,
    pair_bias_index: str,
    tensor: Tensor,
) -> list[tuple[str, Tensor]]:
    if rest.startswith("attention_pair_bias."):
        inner = rest[len("attention_pair_bias.") :]
        if inner.startswith("ada_ln_1."):
            return _adaptive_norm_entry(inner[len("ada_ln_1.") :], target + ".conditioned_norm", tensor)
        if inner.startswith("ln_0."):
            leaf = inner[len("ln_0.") :]
            return [(f"{pair_bias_target}.pair_norms.{pair_bias_index}.{leaf}", tensor)]
        if inner.startswith("to_b."):
            leaf = inner[len("to_b.") :]
            return [(f"{pair_bias_target}.bias_projections.{pair_bias_index}.{leaf}", tensor)]
        base = target + ".attention.projection"
        rules = {
            "to_q.": "query_projection.",
            "to_k.": "key_projection.",
            "to_v.": "value_projection.",
            "to_g.0.": "gate_projection.",
            "to_a.": "output_projection.",
            "linear_output_project.0.": "../../output_gate_projection.",
            "key_layer_norm.": "key_norm.",
            "query_layer_norm.": "query_norm.",
        }
        for source_prefix, mapped in rules.items():
            if inner.startswith(source_prefix):
                leaf = inner[len(source_prefix) :]
                if mapped.startswith("../../"):
                    return [(target + "." + mapped[6:] + leaf, tensor)]
                return [(base + "." + mapped + leaf, tensor)]
    if rest.startswith("conditioned_transition_block."):
        inner = rest[len("conditioned_transition_block.") :]
        base = target + ".transition"
        if inner.startswith("ada_ln."):
            return _adaptive_norm_entry(inner[len("ada_ln.") :], base + ".conditioned_norm", tensor)
        rules = {
            "linear_1.": "feed_forward.gate_projection.",
            "linear_2.": "feed_forward.value_projection.",
            "linear_3.": "feed_forward.output_projection.",
            "linear_output_project.0.": "conditioning_gate_projection.",
        }
        for source_prefix, mapped in rules.items():
            if inner.startswith(source_prefix):
                return [(base + "." + mapped + inner[len(source_prefix) :], tensor)]
    fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=rest))


def _pair_attention_entry(rest: str, target: str, tensor: Tensor) -> list[tuple[str, Tensor]]:
    rules = {
        "ln_1.": "hidden_norm.",
        "ln_0.": "pair_norm.",
        "to_b.": "bias_projection.",
        "to_q.": "attention.projection.query_projection.",
        "to_k.": "attention.projection.key_projection.",
        "to_v.": "attention.projection.value_projection.",
        "to_g.0.": "attention.projection.gate_projection.",
        "to_a.": "attention.projection.output_projection.",
    }
    for source_prefix, mapped in rules.items():
        if rest.startswith(source_prefix):
            return [(target + "." + mapped + rest[len(source_prefix) :], tensor)]
    fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=rest))


def _pair_update_entry(
    rest: str, target: str, tensor: Tensor, *, incoming_name: str, outgoing_name: str
) -> list[tuple[str, Tensor]]:
    if rest.startswith(outgoing_name + "."):
        return _triangle_multiplication_entry(
            rest[len(outgoing_name) + 1 :], target + ".triangle_multiplication_outgoing", tensor
        )
    if rest.startswith(incoming_name + "."):
        return _triangle_multiplication_entry(
            rest[len(incoming_name) + 1 :], target + ".triangle_multiplication_incoming", tensor
        )
    if rest.startswith("tri_attn_start."):
        return _triangle_attention_entry(
            rest[len("tri_attn_start.") :], target + ".triangle_attention_starting_node", tensor
        )
    if rest.startswith("tri_attn_end."):
        return _triangle_attention_entry(
            rest[len("tri_attn_end.") :], target + ".triangle_attention_ending_node", tensor
        )
    if rest.startswith("z_transition."):
        return _transition_entry(rest[len("z_transition.") :], target + ".transition", tensor)
    if rest.startswith("pair_transition."):
        return _transition_entry(rest[len("pair_transition.") :], target + ".transition", tensor)
    fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=rest))


def _pairformer_block_entry(rest: str, target: str, tensor: Tensor) -> list[tuple[str, Tensor]]:
    if rest.startswith("attention_pair_bias."):
        return _pair_attention_entry(rest[len("attention_pair_bias.") :], target + ".pair_attention", tensor)
    if rest.startswith("s_transition."):
        return _transition_entry(rest[len("s_transition.") :], target + ".single_transition", tensor)
    if rest.startswith(("tri_mul_outgoing.", "tri_mul_incoming.", "tri_attn_start.", "tri_attn_end.", "z_transition.")):
        return _pair_update_entry(
            rest,
            target + ".pair_update",
            tensor,
            incoming_name="tri_mul_incoming",
            outgoing_name="tri_mul_outgoing",
        )
    fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=rest))


def _pair_update_block_entry(rest: str, target: str, tensor: Tensor) -> list[tuple[str, Tensor]]:
    if rest.startswith("tri_mul_outgoing."):
        return _triangle_multiplication_entry(
            rest[len("tri_mul_outgoing.") :], target + ".triangle_multiplication_outgoing", tensor
        )
    if rest.startswith("tri_mul_incoming."):
        return _triangle_multiplication_entry(
            rest[len("tri_mul_incoming.") :], target + ".triangle_multiplication_incoming", tensor
        )
    if rest.startswith("tri_attn_start."):
        return _triangle_attention_entry(
            rest[len("tri_attn_start.") :], target + ".triangle_attention_starting_node", tensor
        )
    if rest.startswith("tri_attn_end."):
        return _triangle_attention_entry(
            rest[len("tri_attn_end.") :], target + ".triangle_attention_ending_node", tensor
        )
    if rest.startswith("z_transition."):
        return _transition_entry(rest[len("z_transition.") :], target + ".transition", tensor)
    fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=rest))


def _atom_encoder_entry(rest: str, target: str, tensor: Tensor, *, diffusion: bool) -> list[tuple[str, Tensor]]:
    if rest.startswith("atom_transformer.diffusion_transformer.blocks."):
        remainder = rest[len("atom_transformer.diffusion_transformer.blocks.") :]
        index, _, block_rest = remainder.partition(".")
        block_target = f"{target}.encoder.atom_transformer.transformer.blocks.{index}"
        pair_target = f"{target}.pair_bias_projection"
        return _diffusion_block_entry(block_rest, block_target, pair_target, index, tensor)
    if rest.startswith("process_atom_level_embedding."):
        inner = rest[len("process_atom_level_embedding.") :]
        if inner.startswith("process_atom_level_embedding."):
            remainder = inner[len("process_atom_level_embedding.") :]
            index, _, leaf = remainder.partition(".")
            mapping = {"0": "0", "3": "1", "6": "2", "9": "3"}
            if index not in mapping:
                fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=rest))
            return [
                (
                    f"{target}.atom_level_embedding_encoder.hidden_projections.{mapping[index]}.{leaf}",
                    tensor,
                )
            ]
        if inner.startswith("conformers_to_atom_single_embedding.0."):
            leaf = inner[len("conformers_to_atom_single_embedding.0.") :]
            return [(f"{target}.atom_level_embedding_encoder.output_projection.{leaf}", tensor)]
        if inner.startswith("conformers_to_atom_single_embedding.1."):
            leaf = inner[len("conformers_to_atom_single_embedding.1.") :]
            return [(f"{target}.atom_level_embedding_encoder.output_norm.{leaf}", tensor)]
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=rest))
    if rest == "process_input_features.weight":
        if tensor.ndim != 2 or int(tensor.shape[1]) < 4:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=rest))
        conditioner = f"{target}.atom_conditioner"
        return [
            (f"{conditioner}.reference_position_projection.weight", tensor[:, :3].clone()),
            (f"{conditioner}.reference_charge_projection.weight", tensor[:, 3:4].clone()),
            (f"{conditioner}.atom_feature_projection.weight", tensor[:, 4:].clone()),
        ]
    rules = {
        "process_d.": "atom_pair_encoder.distance_vector_projection.",
        "process_inverse_dist.": "atom_pair_encoder.inverse_distance_projection.",
        "process_valid_mask.": "atom_pair_encoder.distance_mask_projection.",
        "process_single_l.1.": "atom_pair_encoder.left_atom_projection.",
        "process_single_m.1.": "atom_pair_encoder.right_atom_projection.",
        "pair_mlp.1.": "atom_pair_encoder.feed_forward.input_projection.",
        "pair_mlp.3.": "atom_pair_encoder.feed_forward.intermediate_projections.0.",
        "pair_mlp.5.": "atom_pair_encoder.feed_forward.output_projection.",
        "process_q.0.": "encoder.token_projection.",
    }
    if diffusion:
        rules.update(
            {
                "process_s_trunk.0.": "trunk_conditioning.single_norm.",
                "process_s_trunk.1.": "trunk_conditioning.single_projection.",
                "process_z.0.": "trunk_conditioning.pair_norm.",
                "process_z.1.": "trunk_conditioning.pair_projection.",
                "process_r.": "encoder.noisy_position_projection.",
                "process_ch.": "chiral_projection.",
            }
        )
    for source_prefix, mapped in rules.items():
        if rest.startswith(source_prefix):
            return [(target + "." + mapped + rest[len(source_prefix) :], tensor)]
    fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=rest))


def _atom_decoder_entry(rest: str, target: str, tensor: Tensor) -> list[tuple[str, Tensor]]:
    if rest.startswith("atom_transformer.diffusion_transformer.blocks."):
        remainder = rest[len("atom_transformer.diffusion_transformer.blocks.") :]
        index, _, block_rest = remainder.partition(".")
        block_target = f"{target}.atom_transformer.transformer.blocks.{index}"
        pair_target = f"{target}.pair_bias_projection"
        return _diffusion_block_entry(block_rest, block_target, pair_target, index, tensor)
    rules = {
        "linear_1.": "token_projection.",
        "to_r_update.0.": "position_norm.",
        "to_r_update.1.": "position_update_projection.",
    }
    for source_prefix, mapped in rules.items():
        if rest.startswith(source_prefix):
            return [(target + "." + mapped + rest[len(source_prefix) :], tensor)]
    fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=rest))


def _diffusion_conditioning_entry(rest: str, tensor: Tensor) -> list[tuple[str, Tensor]]:
    target = "coordinate_denoiser.conditioning"
    if rest == "relative_position_encoding.linear.weight":
        return [(target + ".relative_position_embedder.output_projection.weight", tensor)]
    if rest.startswith("to_zii."):
        suffix = rest[len("to_zii.") :]
        if suffix.startswith("0."):
            return [(target + ".pairwise_conditioning.input_norm." + suffix[2:], tensor)]
        if suffix.startswith("1."):
            return [(target + ".pairwise_conditioning.input_projection." + suffix[2:], tensor)]
    if rest.startswith("transition_1."):
        remainder = rest[len("transition_1.") :]
        index, _, transition_rest = remainder.partition(".")
        return _transition_entry(transition_rest, f"{target}.pairwise_conditioning.transitions.{index}", tensor)
    if rest == "fourier_embedding.w":
        return [(target + ".single_conditioning.noise_embedding.projection.weight", tensor.unsqueeze(-1).clone())]
    if rest == "fourier_embedding.b":
        return [(target + ".single_conditioning.noise_embedding.projection.bias", tensor)]
    if rest.startswith("process_n."):
        suffix = rest[len("process_n.") :]
        if suffix.startswith("0."):
            return [(target + ".single_conditioning.noise_norm." + suffix[2:], tensor)]
        if suffix.startswith("1."):
            return [(target + ".single_conditioning.noise_projection." + suffix[2:], tensor)]
    if rest.startswith("transition_2."):
        remainder = rest[len("transition_2.") :]
        index, _, transition_rest = remainder.partition(".")
        return _transition_entry(transition_rest, f"{target}.single_conditioning.transitions.{index}", tensor)
    if rest.startswith("to_si."):
        suffix = rest[len("to_si.") :]
        if suffix == "0.weight":
            return [(_CONDITIONER_PREFIX + "source_norm.weight", tensor)]
        if suffix == "0.bias":
            return [(_CONDITIONER_PREFIX + "source_norm.bias", tensor)]
        if suffix == "1.weight":
            return [(_CONDITIONER_PREFIX + "weight", tensor)]
    fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=rest))


def _convert_source_entry(source_key: str, value: Tensor) -> list[tuple[str, Tensor]]:
    if source_key.startswith("feature_initializer."):
        rest = source_key[len("feature_initializer.") :]
        if rest.startswith("input_feature_embedder.atom_attention_encoder."):
            return _atom_encoder_entry(
                rest[len("input_feature_embedder.atom_attention_encoder.") :],
                "input_embeddings.atom_encoder",
                value,
                diffusion=False,
            )
        mapping = {
            "to_s_init.weight": "single_init_projection.weight",
            "to_z_init_i.weight": "pair_left_projection.weight",
            "to_z_init_j.weight": "pair_right_projection.weight",
            "relative_position_encoding.linear.weight": "relative_position_embedder.output_projection.weight",
            "process_token_bonds.weight": "token_bond_projection.weight",
        }
        if rest in mapping:
            return [(mapping[rest], value)]
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
    if source_key.startswith("recycler."):
        rest = source_key[len("recycler.") :]
        if rest.startswith("process_zh.0."):
            return [("pair_recycle_norm." + rest[len("process_zh.0.") :], value)]
        if rest.startswith("process_zh.1."):
            return [("pair_recycle_projection." + rest[len("process_zh.1.") :], value)]
        if rest.startswith("process_sh.0."):
            return [("single_recycle_norm." + rest[len("process_sh.0.") :], value)]
        if rest.startswith("process_sh.1."):
            return [("single_recycle_projection." + rest[len("process_sh.1.") :], value)]
        if rest.startswith("pairformer_stack."):
            remainder = rest[len("pairformer_stack.") :]
            index, _, block_rest = remainder.partition(".")
            if index == "blocks":
                index, _, block_rest = block_rest.partition(".")
            return _pairformer_block_entry(block_rest, f"pairformer_stack.blocks.{index}", value)
        if rest.startswith("template_embedder."):
            inner = rest[len("template_embedder.") :]
            mapping = {
                "emb_pair.weight": "template_embedder.pair_projection.weight",
                "norm_pair_before_pairformer.weight": "template_embedder.pair_norm.weight",
                "norm_pair_before_pairformer.bias": "template_embedder.pair_norm.bias",
                "norm_after_pairformer.weight": "template_embedder.output_norm.weight",
                "norm_after_pairformer.bias": "template_embedder.output_norm.bias",
                "emb_templ.weight": "template_embedder.template_projection.weight",
                "agg_emb.weight": "template_embedder.output_projection.weight",
            }
            if inner in mapping:
                return [(mapping[inner], value)]
            if inner.startswith("pairformer."):
                remainder = inner[len("pairformer.") :]
                index, _, block_rest = remainder.partition(".")
                return _pair_update_block_entry(block_rest, f"template_embedder.pair_update_blocks.{index}", value)
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
        if rest.startswith("msa_module."):
            inner = rest[len("msa_module.") :]
            if inner.startswith("msa_subsampler.emb_msa."):
                return [("msa_module.msa_embedder.msa_projection." + inner[len("msa_subsampler.emb_msa.") :], value)]
            if inner.startswith("msa_subsampler.emb_S_inputs."):
                return [
                    (
                        "msa_module.msa_embedder.token_projection." + inner[len("msa_subsampler.emb_S_inputs.") :],
                        value,
                    )
                ]
            if inner.startswith("outer_product."):
                suffix = inner[len("outer_product.") :]
                rules = {
                    "norm.": "msa_norm.",
                    "proj_left.": "left_projection.",
                    "proj_right.": "right_projection.",
                    "proj_out.": "output_projection.",
                }
                for source_prefix, mapped in rules.items():
                    if suffix.startswith(source_prefix):
                        return [("msa_module.outer_product." + mapped + suffix[len(source_prefix) :], value)]
                fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
            if inner.startswith("msa_pair_weighted_averaging."):
                suffix = inner[len("msa_pair_weighted_averaging.") :]
                rules = {
                    "norm_msa.": "msa_norm.",
                    "to_v.": "value_projection.",
                    "norm_pair.": "pair_norm.",
                    "to_bias.": "pair_projection.",
                    "to_gate.": "gate_projection.",
                    "to_out.": "output_projection.",
                }
                for source_prefix, mapped in rules.items():
                    if suffix.startswith(source_prefix):
                        return [("msa_module.pair_weighted_averaging." + mapped + suffix[len(source_prefix) :], value)]
                fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
            if inner.startswith("msa_transition."):
                return _transition_entry(inner[len("msa_transition.") :], "msa_module.msa_transition", value)
            if inner.startswith("tri_mult_outgoing."):
                return _triangle_multiplication_entry(
                    inner[len("tri_mult_outgoing.") :],
                    "msa_module.pair_update.triangle_multiplication_outgoing",
                    value,
                )
            if inner.startswith("tri_mult_incoming."):
                return _triangle_multiplication_entry(
                    inner[len("tri_mult_incoming.") :],
                    "msa_module.pair_update.triangle_multiplication_incoming",
                    value,
                )
            if inner.startswith("tri_attn_start."):
                return _triangle_attention_entry(
                    inner[len("tri_attn_start.") :],
                    "msa_module.pair_update.triangle_attention_starting_node",
                    value,
                )
            if inner.startswith("tri_attn_end."):
                return _triangle_attention_entry(
                    inner[len("tri_attn_end.") :],
                    "msa_module.pair_update.triangle_attention_ending_node",
                    value,
                )
            if inner.startswith("pair_transition."):
                return _transition_entry(inner[len("pair_transition.") :], "msa_module.pair_update.transition", value)
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
    if source_key.startswith("diffusion_module."):
        rest = source_key[len("diffusion_module.") :]
        if rest.startswith("diffusion_conditioning."):
            return _diffusion_conditioning_entry(rest[len("diffusion_conditioning.") :], value)
        if rest.startswith("process_s.0."):
            return [("coordinate_denoiser.single_to_token_norm." + rest[len("process_s.0.") :], value)]
        if rest.startswith("process_s.1."):
            return [("coordinate_denoiser.single_to_token_projection." + rest[len("process_s.1.") :], value)]
        if rest.startswith("layer_norm_1."):
            return [("coordinate_denoiser.output_norm." + rest[len("layer_norm_1.") :], value)]
        if rest.startswith("diffusion_transformer.blocks."):
            remainder = rest[len("diffusion_transformer.blocks.") :]
            index, _, block_rest = remainder.partition(".")
            return _diffusion_block_entry(
                block_rest,
                f"coordinate_denoiser.transformer.blocks.{index}",
                "coordinate_denoiser.transformer.pair_bias_projection",
                index,
                value,
            )
        if rest.startswith("atom_attention_encoder."):
            return _atom_encoder_entry(
                rest[len("atom_attention_encoder.") :],
                "coordinate_denoiser.atom_encoder",
                value,
                diffusion=True,
            )
        if rest.startswith("atom_attention_decoder."):
            return _atom_decoder_entry(
                rest[len("atom_attention_decoder.") :], "coordinate_denoiser.atom_decoder", value
            )
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
    if source_key.startswith("distogram_head."):
        if source_key == "distogram_head.predictor.weight":
            return [("distogram_head.projection.weight", value)]
        if source_key == "distogram_head.predictor.bias":
            return [("distogram_head.projection.bias", value / 2)]
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
    if source_key.startswith("confidence_head."):
        rest = source_key[len("confidence_head.") :]
        if rest.startswith("pairformer."):
            remainder = rest[len("pairformer.") :]
            index, _, block_rest = remainder.partition(".")
            return _pairformer_block_entry(block_rest, f"confidence_head.pairformer_stack.blocks.{index}", value)
        mapping = {
            "process_s_inputs_right.weight": _CONFIDENCE_RIGHT_PREFIX + "weight",
            "process_s_inputs_left.weight": _CONFIDENCE_LEFT_PREFIX + "weight",
            "process_pred_distances.weight": "confidence_head.distance_projection.weight",
            "process_cb_distances.weight": "confidence_head.cb_distance_projection.weight",
            "process_Cb_distances.weight": "confidence_head.cb_distance_projection.weight",
            "layernorm_pde.weight": "confidence_head.pde_norm.weight",
            "layernorm_pde.bias": "confidence_head.pde_norm.bias",
            "layernorm_pae.weight": "confidence_head.pae_norm.weight",
            "layernorm_pae.bias": "confidence_head.pae_norm.bias",
            "layernorm_plddt.weight": "confidence_head.plddt_norm.weight",
            "layernorm_plddt.bias": "confidence_head.plddt_norm.bias",
            "layernorm_exp_resolved.weight": "confidence_head.resolved_norm.weight",
            "layernorm_exp_resolved.bias": "confidence_head.resolved_norm.bias",
            "predict_pae.weight": "confidence_head.pae_projection.weight",
            "predict_pde.weight": "confidence_head.pde_projection.weight",
            "predict_plddt.weight": "confidence_head.plddt_projection.weight",
            "predict_exp_resolved.weight": "confidence_head.resolved_projection.weight",
        }
        if rest in mapping:
            return [(mapping[rest], value)]
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
    fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))


def load_reference_state(checkpoint_path: str | PathLike[str]) -> dict[str, Tensor]:
    r"""
    Load the model tensor state used by Foundry inference.

    Accepts Foundry training checkpoints (``model`` mapping with ``model.*`` and
    ``shadow.*`` entries), plain state dictionaries, and state dictionaries nested
    under ``model`` or ``state_dict``. Select ``shadow.*`` when the training
    configuration enables EMA and the live state otherwise.
    """
    return _extract_inference_state(_load_reference_checkpoint(checkpoint_path))


def _load_reference_checkpoint(checkpoint_path: str | PathLike[str]) -> Mapping[str, Any]:
    r"""Read the released checkpoint with its training configuration."""
    path = Path(checkpoint_path).expanduser()
    if not path.is_file():
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=str(path)))
    checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if not isinstance(checkpoint, Mapping):
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="checkpoint"))
    return checkpoint


def _extract_inference_state(checkpoint: Mapping[str, Any]) -> dict[str, Tensor]:
    r"""Extract inference tensors from a checkpoint mapping and strip container wrappers."""
    container: Mapping[str, Any] = checkpoint
    if isinstance(container.get("model"), Mapping):
        container = container["model"]
    elif isinstance(container.get("state_dict"), Mapping):
        container = container["state_dict"]
    string_keys = [key for key in container if isinstance(key, str)]
    live_keys = [key for key in string_keys if key.startswith("model.")]
    shadow_keys = [key for key in string_keys if key.startswith("shadow.")]
    train_cfg = checkpoint.get("train_cfg")
    if train_cfg is not None and train_cfg["model"].get("ema") is not None:
        if not shadow_keys:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="shadow"), reason="EMA state is missing")
        selected = {key[len("shadow.") :]: container[key] for key in shadow_keys}
    elif live_keys:
        selected = {key[len("model.") :]: container[key] for key in live_keys}
    elif shadow_keys:
        fail(
            "checkpoint_invalid",
            SourceRef("checkpoint", 0, item="shadow"),
            reason="checkpoint contains only EMA shadow parameters and no live model parameters",
        )
    else:
        selected = {key: container[key] for key in string_keys}
    result: dict[str, Tensor] = {}
    for raw_key, value in selected.items():
        if not isinstance(value, Tensor):
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=str(raw_key)))
        key = raw_key
        changed = True
        while changed:
            changed = False
            for prefix in ("module.", "model.", "net."):
                if key.startswith(prefix):
                    key = key[len(prefix) :]
                    changed = True
        if key in result:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=key))
        result[key] = value
    if not result:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="model"))
    return result


def _normalize_reference_state(reference_state: Mapping[str, Tensor]) -> dict[str, Tensor]:
    r"""Normalize a reference mapping by selecting inference tensors and stripping wrappers."""
    if not isinstance(reference_state, Mapping):
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="checkpoint"))
    if any(isinstance(value, Mapping) for value in reference_state.values()):
        return _extract_inference_state(reference_state)
    keys = list(reference_state)
    if keys and all(isinstance(key, str) and key.startswith(("model.", "shadow.")) for key in keys):
        return _extract_inference_state(reference_state)
    result: dict[str, Tensor] = {}
    for raw_key, value in reference_state.items():
        if not isinstance(raw_key, str) or not isinstance(value, Tensor):
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=str(raw_key)))
        key = raw_key
        changed = True
        while changed:
            changed = False
            for prefix in ("module.", "model.", "net."):
                if key.startswith(prefix):
                    key = key[len(prefix) :]
                    changed = True
        if key in result:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=key))
        result[key] = value
    return result


def main(argv: Sequence[str] | None = None) -> None:
    r"""Run RoseTTAFold3 checkpoint conversion from the command line."""
    config = RosettaFold3ConvertConfig()
    config.parse(args=argv)
    if not config.checkpoint_path or not config.output_dir:
        raise ValueError("Both --checkpoint_path and --output_dir are required")
    convert_rosettafold3_checkpoint(
        config.checkpoint_path,
        config.output_dir,
        repo_id=config.repo_id,
        push_to_hub=config.push_to_hub,
        token=config.token,
        private=config.private,
    )


if __name__ == "__main__":
    main()
