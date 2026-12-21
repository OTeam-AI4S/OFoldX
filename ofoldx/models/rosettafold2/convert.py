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

r"""Checkpoint conversion for RoseTTAFold2."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import cast

import torch
from torch import Tensor

from ...data.tokenization import TOKENS
from ...errors import SourceRef, fail
from ..convert import ConvertConfig, canonical_word_embeddings, save_repository
from .config import (
    TEMPLATE_TORSION_CHANNELS,
    RosettaFold2Config,
    template_1d_feature_size,
    template_2d_feature_size,
)
from .model import RosettaFold2Model
from .pipeline import RosettaFold2Pipeline
from .processor import RosettaFold2Processor

#: Checkpoint dictionary keys that may carry the trained network state, in priority order.
_STATE_KEYS = ("model_state_dict", "final_state_dict", "state_dict", "model", "net", "network")

#: Name prefixes added by distributed, compiled, or wrapped training containers.
_KEY_PREFIXES = (
    "module.",
    "_orig_mod.",
    "state_dict.",
    "model_state_dict.",
    "model.",
)

#: Released MSA vocabulary: twenty standard amino acids, unknown/gap, and mask.
_SOURCE_TOKENS: tuple[str, ...] = (*"ARNDCQEGHILKMFPSTWYV", "X", "<mask>")

#: Released template 1D token vocabulary: twenty standard amino acids and unknown/gap.
_TEMPLATE_SOURCE_TOKENS: tuple[str, ...] = _SOURCE_TOKENS[:21]

#: Released masked-token prediction vocabulary: twenty standard amino acids and unknown.
_OUTPUT_TOKENS: tuple[str, ...] = (*"ARNDCQEGHILKMFPSTWYV", "X")

#: Aliases used for canonical classes absent from the released vocabulary.
_SOURCE_ALIASES: dict[str, str] = {"OTHER": "X"}

#: Canonical top-level parameter namespaces, used to make key translation idempotent.
_CANONICAL_ROOTS = frozenset(
    {
        "input_embeddings",
        "template_embedding",
        "recycling",
        "trunk",
        "distogram_head",
        "masked_token_head",
        "lddt_head",
        "resolved_head",
        "pae_head",
        "binder_head",
    }
)

#: Released direct child names of the MSA update module.
_MSA_UPDATE_CHILDREN = {
    "norm_pair": "pair_norm",
    "emb_rbf": "pair_bias_projection",
    "norm_state": "state_norm",
    "proj_state": "state_projection",
    "drop_row": "row_dropout",
    "row_attn": "row_attention",
    "col_attn": "column_attention",
    "ff": "transition",
}

#: Released direct child names of the MSA-to-pair module.
_MSA_TO_PAIR_CHILDREN = {
    "norm": "msa_norm",
    "proj_left": "left_projection",
    "proj_right": "right_projection",
    "proj_out": "output_projection",
}

#: Released direct child names of the pair-update module.
_PAIR_UPDATE_CHILDREN = {
    "norm_state": "state_norm",
    "proj_left": "left_projection",
    "proj_right": "right_projection",
    "to_gate": "gate_projection",
    "emb_rbf": "radial_projection",
    "drop_row": "row_dropout",
    "drop_col": "column_dropout",
    "tri_mul_out": "triangle_multiplication_outgoing",
    "tri_mul_in": "triangle_multiplication_incoming",
    "triangle_outgoing": "triangle_multiplication_outgoing",
    "triangle_incoming": "triangle_multiplication_incoming",
    "distance_projection": "radial_projection",
    "row_attn": "row_attention",
    "col_attn": "column_attention",
    "ff": "transition",
}

#: Released direct child names of the structure-update module.
_STRUCTURE_UPDATE_CHILDREN = {
    "norm_msa": "msa_norm",
    "norm_pair": "pair_norm",
    "norm_state": "state_norm",
    "embed_node1": "node_projection",
    "embed_node2": "node_projection",
    "ff_node": "node_transition",
    "norm_node": "node_norm",
    "embed_edge1": "edge_projection",
    "embed_edge2": "edge_projection",
    "ff_edge": "edge_transition",
    "norm_edge": "edge_norm",
    "se3": "se3_transformer",
}

#: Released direct child names of the torsion predictor.
_TORSION_CHILDREN = {
    "sequence_norm": "norm_s0",
    "state_norm": "norm_si",
    "sequence_projection": "linear_s0",
    "state_projection": "linear_si",
    "hidden_projection_1": "linear_1",
    "hidden_projection_2": "linear_2",
    "hidden_projection_3": "linear_3",
    "hidden_projection_4": "linear_4",
    "output_projection": "linear_out",
}

#: Checkpoint tensors whose rows are the released 22-class residue vocabulary.
_VOCABULARY_ROW_KEYS = frozenset(
    {
        "input_embeddings.latent_msa_query_embedding.weight",
        "input_embeddings.pair_left_embedding.weight",
        "input_embeddings.pair_right_embedding.weight",
        "input_embeddings.state_embedding.weight",
        "input_embeddings.extra_msa_query_embedding.weight",
    }
)

#: Released linear input blocks that repeat token one-hot planes: key -> (blocks, tail width).
_FEATURE_BLOCK_KEYS: dict[str, tuple[int, int]] = {
    "input_embeddings.latent_msa_projection.weight": (2, 4),
    "input_embeddings.extra_msa_projection.weight": (1, 3),
}

#: Released template token blocks and their non-token tails.
_TEMPLATE_TOKEN_BLOCK_KEYS = (
    "template_embedding.template_pair_projection.weight",
    "template_embedding.template_pair_stack.single_projection.weight",
    "template_embedding.template_1d_projection.weight",
)

#: Checkpoint masked-token output head rows are the released 21-class amino-acid vocabulary.
_OUTPUT_HEAD_KEYS = frozenset({"masked_token_head.projection.weight", "masked_token_head.projection.bias"})


class RosettaFold2ConvertConfig(ConvertConfig):
    r"""CLI configuration for converting a RoseTTAFold2 checkpoint into an OFoldX repository."""


def convert_rosettafold2_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    config: RosettaFold2Config | None = None,
    repo_id: str | None = None,
    push_to_hub: bool | None = None,
    token: str | None = None,
    private: bool = False,
) -> None:
    r"""
    Convert a released RoseTTAFold2 checkpoint and write an OFoldX repository.

    Args:
        checkpoint_path: Path to the released RoseTTAFold2 checkpoint (``RF2_jan24.pt``).
        output_dir: Path to the local output repository.
        config: Optional architecture override; defaults to the released architecture defaults.
        repo_id: Optional Hub repository to upload after writing locally.
        push_to_hub: Whether to upload to ``repo_id``. Defaults to uploading whenever ``repo_id`` is given.
        token: Optional Hugging Face token.
        private: Whether a newly created Hub repository is private.
    """
    model = convert_rosettafold2_model(checkpoint_path, config=config)
    pipeline = RosettaFold2Pipeline(
        model=model,
        processor=RosettaFold2Processor.from_model(model),
    )
    save_repository(
        pipeline,
        output_dir,
        repo_id=repo_id,
        push_to_hub=push_to_hub,
        token=token,
        private=private,
    )


def convert_rosettafold2_model(
    checkpoint_path: str | PathLike[str],
    *,
    config: RosettaFold2Config | None = None,
) -> RosettaFold2Model:
    r"""
    Convert a released RoseTTAFold2 checkpoint and return the loaded model.

    Args:
        checkpoint_path: Path to the released RoseTTAFold2 checkpoint.
        config: Optional architecture override; defaults to the released architecture defaults.

    Returns:
        The model with strictly loaded weights in evaluation mode.
    """
    from accelerate import init_empty_weights

    resolved_config = RosettaFold2Config() if config is None else config
    reference_state = load_reference_state(checkpoint_path)
    with init_empty_weights(include_buffers=False):
        model = RosettaFold2Model(resolved_config)
    translated = translate_rosettafold2_state(model, reference_state)
    model.load_state_dict(translated, strict=True, assign=True)
    model.eval()
    return model


def translate_rosettafold2_state(
    model: torch.nn.Module,
    reference_state: Mapping[str, Tensor],
) -> dict[str, Tensor]:
    r"""
    Translate a released or legacy state and check that every source tensor participates.

    Released ``RF2_jan24.pt`` parameter names are mapped onto the canonical
    OFoldX module tree after unwrapping the checkpoint container and
    distributed ``module.`` prefix. Token-dependent tensors are regenerated
    from the released 22-class protein alphabet onto the 72 canonical classes,
    while already-canonical OFoldX tensors pass through unchanged. Every model
    key must be present with a matching shape and every source tensor must be
    consumed.

    Raises:
        InvalidRequestError: ``checkpoint_invalid`` for any missing, unexpected,
            duplicate, or shape-mismatched source key.
    """
    model_state = model.state_dict()
    translated: dict[str, Tensor] = {}
    for source_key, value in reference_state.items():
        if not isinstance(source_key, str) or not isinstance(value, Tensor):
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=str(source_key)))
        key = convert_rosettafold2_state_dict_key(source_key)
        if not key:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=key))
        if _config_excluded_key(key, model):
            continue
        if key in translated:
            if key.endswith(("node_projection.weight", "edge_projection.weight")):
                first_child = (
                    ("embed_node1", "msa_projection")
                    if "node_projection" in key
                    else ("embed_edge1", "pair_projection")
                )
                if any(name in source_key for name in first_child):
                    translated[key] = torch.cat((value, translated[key]), dim=1)
                else:
                    translated[key] = torch.cat((translated[key], value), dim=1)
            elif key.endswith(("node_projection.bias", "edge_projection.bias")):
                translated[key] = translated[key] + value
            else:
                fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=key))
        else:
            translated[key] = value
    target_keys = tuple(model_state)
    target = set(target_keys)
    missing = sorted(target.difference(translated))
    if missing:
        fail(
            "checkpoint_invalid",
            *(SourceRef("checkpoint", 0, item=key) for key in missing[:20]),
            missing=len(missing),
        )
    unconsumed = sorted(set(translated).difference(target))
    if unconsumed:
        fail(
            "checkpoint_invalid",
            *(SourceRef("checkpoint", 0, item=key) for key in unconsumed[:20]),
            unconsumed=len(unconsumed),
        )
    for key in target_keys:
        expected = model_state[key]
        value = _convert_rosettafold2_tensor(key, translated[key], expected=expected)
        if tuple(value.shape) != tuple(expected.shape):
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item=key),
                shape=tuple(value.shape),
                expected=tuple(expected.shape),
            )
        translated[key] = value
    return {key: translated[key] for key in target_keys}


def _config_excluded_key(key: str, model: torch.nn.Module) -> bool:
    r"""Whether a translated key belongs to a conditional block absent in ``model``."""
    config = getattr(model, "config", None)
    if config is None:
        return False
    parts = key.split(".")
    if len(parts) >= 3 and parts[0] == "trunk" and parts[1] in {"extra_blocks", "main_blocks"}:
        try:
            index = int(parts[2])
        except ValueError:
            return False
        limit = int(config.num_extra_blocks if parts[1] == "extra_blocks" else config.num_main_blocks)
        return index >= limit
    if len(parts) >= 4 and parts[:3] == ["template_embedding", "template_pair_stack", "blocks"]:
        try:
            index = int(parts[3])
        except ValueError:
            return False
        return index >= int(config.template_num_blocks)
    if parts[0] == "trunk" and len(parts) >= 2 and parts[1] in {"refiner", "structure_refiner"}:
        return int(config.num_refinement_blocks) == 0
    return False


def _convert_rosettafold2_tensor(
    key: str,
    value: Tensor,
    *,
    expected: Tensor | None = None,
) -> Tensor:
    r"""Regenerate a released token-dependent tensor onto the canonical token axis."""
    if key in _VOCABULARY_ROW_KEYS:
        if value.ndim < 1:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=key), actual_shape=tuple(value.shape))
        if value.shape[0] == len(TOKENS):
            return value
        if value.shape[0] != len(_SOURCE_TOKENS):
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item=key),
                expected_shape_first=len(_SOURCE_TOKENS),
                actual_shape=tuple(value.shape),
            )
        return canonical_word_embeddings(
            value,
            vocabulary=_SOURCE_TOKENS,
            aliases=_SOURCE_ALIASES,
            dim=0,
        )[0].contiguous()
    if key in _FEATURE_BLOCK_KEYS:
        blocks, tail = _FEATURE_BLOCK_KEYS[key]
        canonical_width = blocks * len(TOKENS) + tail
        if value.ndim == 2 and value.shape[1] == canonical_width:
            return value
        return _convert_feature_blocks(
            value,
            key=key,
            vocabulary=_SOURCE_TOKENS,
            blocks=blocks,
            tail=tail,
            aliases=_SOURCE_ALIASES,
        ).contiguous()
    if key == "template_embedding.template_pair_projection.weight":
        pair_width = template_2d_feature_size()
        target_width = template_1d_feature_size() * 2 + pair_width
        source_width = len(_TEMPLATE_SOURCE_TOKENS) * 2 + 2 + pair_width
        if value.ndim == 2 and value.shape[1] == target_width:
            return value
        if value.ndim != 2 or value.shape[1] != source_width:
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item=key),
                expected_shape_width=source_width,
                actual_shape=tuple(value.shape),
            )
        left = canonical_word_embeddings(
            value[:, pair_width : pair_width + len(_TEMPLATE_SOURCE_TOKENS)],
            vocabulary=_TEMPLATE_SOURCE_TOKENS,
            aliases=_SOURCE_ALIASES,
            dim=-1,
        )[0]
        right_start = pair_width + len(_TEMPLATE_SOURCE_TOKENS) + 1
        right = canonical_word_embeddings(
            value[:, right_start : right_start + len(_TEMPLATE_SOURCE_TOKENS)],
            vocabulary=_TEMPLATE_SOURCE_TOKENS,
            aliases=_SOURCE_ALIASES,
            dim=-1,
        )[0]
        left_width = template_1d_feature_size()
        out = value.new_zeros((value.shape[0], target_width))
        out[:, :pair_width] = value[:, :pair_width]
        out[:, pair_width : pair_width + len(TOKENS)] = left
        out[:, pair_width + len(TOKENS)] = value[:, pair_width + len(_TEMPLATE_SOURCE_TOKENS)]
        out[:, pair_width + left_width : pair_width + left_width + len(TOKENS)] = right
        out[:, pair_width + left_width + len(TOKENS)] = value[:, right_start + len(_TEMPLATE_SOURCE_TOKENS)]
        return out.contiguous()
    if key == "template_embedding.template_pair_stack.single_projection.weight":
        target_width = template_1d_feature_size()
        source_width = len(_TEMPLATE_SOURCE_TOKENS) + 1
        if value.ndim == 2 and value.shape[1] == target_width:
            return value
        if value.ndim != 2 or value.shape[1] != source_width:
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item=key),
                expected_shape_width=source_width,
                actual_shape=tuple(value.shape),
            )
        out = value.new_zeros((value.shape[0], target_width))
        out[:, : len(TOKENS)] = canonical_word_embeddings(
            value[:, : len(_TEMPLATE_SOURCE_TOKENS)],
            vocabulary=_TEMPLATE_SOURCE_TOKENS,
            aliases=_SOURCE_ALIASES,
            dim=-1,
        )[0]
        out[:, len(TOKENS)] = value[:, len(_TEMPLATE_SOURCE_TOKENS)]
        return out.contiguous()
    if key == "template_embedding.template_1d_projection.weight":
        target_width = template_1d_feature_size() + TEMPLATE_TORSION_CHANNELS
        source_width = len(_TEMPLATE_SOURCE_TOKENS) + 1 + TEMPLATE_TORSION_CHANNELS
        if value.ndim == 2 and value.shape[1] == target_width:
            return value
        if value.ndim != 2 or value.shape[1] != source_width:
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item=key),
                expected_shape_width=source_width,
                actual_shape=tuple(value.shape),
            )
        out = value.new_zeros((value.shape[0], target_width))
        out[:, : len(TOKENS)] = canonical_word_embeddings(
            value[:, : len(_TEMPLATE_SOURCE_TOKENS)],
            vocabulary=_TEMPLATE_SOURCE_TOKENS,
            aliases=_SOURCE_ALIASES,
            dim=-1,
        )[0]
        out[:, len(TOKENS)] = value[:, len(_TEMPLATE_SOURCE_TOKENS)]
        out[:, template_1d_feature_size() :] = value[:, source_width - TEMPLATE_TORSION_CHANNELS :]
        return out.contiguous()
    if key in _OUTPUT_HEAD_KEYS:
        if value.ndim < 1:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=key), actual_shape=tuple(value.shape))
        if value.shape[0] == len(TOKENS):
            return value
        if value.shape[0] != len(_OUTPUT_TOKENS):
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item=key),
                expected_shape_first=len(_OUTPUT_TOKENS),
                actual_shape=tuple(value.shape),
            )
        return canonical_word_embeddings(
            value,
            vocabulary=_OUTPUT_TOKENS,
            aliases=_SOURCE_ALIASES,
            dim=0,
        )[0].contiguous()
    return value


def _convert_feature_blocks(
    tensor: Tensor,
    *,
    key: str,
    vocabulary: Sequence[str],
    blocks: int,
    tail: int,
    aliases: Mapping[str, str] | None = None,
) -> Tensor:
    r"""Map the leading repeated token-vocabulary blocks of a linear input axis onto canonical classes."""
    plane = len(vocabulary)
    dim = tensor.ndim - 1
    expected_width = blocks * plane + tail
    if tensor.ndim != 2 or tensor.shape[dim] != expected_width:
        fail(
            "checkpoint_invalid",
            SourceRef("checkpoint", 0, item=key),
            expected_shape_width=expected_width,
            actual_shape=tuple(tensor.shape),
        )
    converted = [
        canonical_word_embeddings(
            tensor.narrow(dim, block * plane, plane),
            vocabulary=vocabulary,
            aliases=aliases,
            dim=dim,
        )[0]
        for block in range(blocks)
    ]
    if tail:
        converted.append(tensor.narrow(dim, blocks * plane, tail))
    return torch.cat(converted, dim=dim)


def load_reference_state(checkpoint_path: str | PathLike[str]) -> dict[str, Tensor]:
    r"""
    Load a released RoseTTAFold2 tensor state and unwrap its training containers.

    Returns the raw source state dictionary without key translation or prefix
    stripping; :func:`translate_rosettafold2_state` applies the canonical key and
    tensor translation. Nested ``model_state_dict``, ``final_state_dict``,
    ``state_dict``, ``model``, ``net``, and ``network`` containers are unwrapped.
    Missing, duplicate, non-string, or non-tensor entries are rejected as
    ``checkpoint_invalid``.
    """
    checkpoint = torch.load(
        Path(checkpoint_path).expanduser(),
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    if not isinstance(checkpoint, Mapping):
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="checkpoint"))
    state: object = checkpoint
    for _depth in range(4):
        if not isinstance(state, Mapping):
            break
        nested = None
        for wrapper_key in _STATE_KEYS:
            candidate = state.get(wrapper_key)
            if isinstance(candidate, Mapping):
                nested = candidate
                break
        if nested is None:
            break
        state = nested
    mapping = cast(Mapping[object, object], state)
    reference_state: dict[str, Tensor] = {}
    for source_key, value in mapping.items():
        if not isinstance(source_key, str) or not isinstance(value, Tensor):
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=str(source_key)))
        if source_key in reference_state:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
        reference_state[source_key] = value
    if not reference_state:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="state_dict"))
    return reference_state


def convert_rosettafold2_state_dict_key(key: str) -> str:
    r"""
    Translate one released checkpoint tensor name to the public model module tree.

    Args:
        key: Parameter or buffer key from an external RoseTTAFold2 checkpoint or a
            legacy OFoldX repository.

    Returns:
        Corresponding canonical OFoldX state-dictionary key with wrapper prefixes removed.
        Canonical keys are returned unchanged.
    """
    normalized = key
    stripped = True
    while stripped:
        stripped = False
        for prefix in _KEY_PREFIXES:
            if normalized.startswith(prefix):
                normalized = normalized[len(prefix) :]
                stripped = True
                break
    if not normalized:
        return normalized
    parts = normalized.split(".")
    if parts[0] in _CANONICAL_ROOTS:
        mapped = _translate_canonical_legacy_parts(parts)
        return _translate_leaf_names(".".join(mapped) if mapped else normalized)
    mapped = _translate_legacy_parts(parts)
    return _translate_leaf_names(".".join(mapped) if mapped else normalized)


_LEAF_NAME_RENAMES = {
    "norm_msa": "msa_norm",
    "norm_pair": "pair_norm",
    "norm_state": "state_norm",
    "norm_bias": "bias_norm",
    "norm_out": "output_norm",
    "to_q": "query_projection",
    "to_k": "key_projection",
    "to_v": "value_projection",
    "to_b": "bias_projection",
    "to_g": "gate_projection",
    "to_out": "output_projection",
    "to_query": "query_projection",
    "to_key": "key_projection",
    "seq_weight": "sequence_weighting",
    "left_proj": "left_projection",
    "right_proj": "right_projection",
    "out_proj": "output_projection",
    "left_gate": "left_gate_projection",
    "right_gate": "right_gate_projection",
    "conv_in": "input_convolutions",
    "conv_out": "output_convolutions",
    "radial_func": "radial_profile",
    "to_kernel_self": "self_interaction_weights",
}

_FEED_FORWARD_RENAMES = {
    "norm": "input_norm",
    "linear1": "input_projection",
    "linear2": "output_projection",
}

_SIDECHAIN_RENAMES = {
    "norm_s0": ("msa_norm",),
    "linear_s0": ("msa_projection",),
    "norm_si": ("state_norm",),
    "linear_si": ("state_projection",),
    "linear_1": ("blocks", "0", "feed_forward", "input_projection"),
    "linear_2": ("blocks", "0", "feed_forward", "output_projection"),
    "linear_3": ("blocks", "1", "feed_forward", "input_projection"),
    "linear_4": ("blocks", "1", "feed_forward", "output_projection"),
    "linear_out": ("output_projection",),
}

_HEAD_CHILD_RENAMES = {
    "distogram_head": {"proj_symm": "symmetric_projection", "proj_asymm": "asymmetric_projection"},
    "lddt_head": {
        "norm": "input_norm",
        "linear_1": "input_projection",
        "linear_2": "hidden_projection",
        "proj": "projection",
    },
    "masked_token_head": {"proj": "projection"},
    "resolved_head": {"proj": "projection"},
    "pae_head": {"proj": "projection"},
    "binder_head": {"classify": "output_projection"},
}

_RADIAL_PROFILE_RENAMES = {
    "0": "input_projection",
    "1": "input_norm",
    "3": "intermediate_projections.0",
    "4": "intermediate_norms.0",
    "6": "output_projection",
}


def _translate_se3_parts(parts: list[str]) -> list[str] | None:
    r"""Translate the interleaved SE(3) module list into named attention blocks and output projection."""
    marker_index = None
    for index in range(1, len(parts) - 1):
        if parts[index] == "graph_modules" and parts[index + 1].isdigit():
            marker_index = index
            break
    if marker_index is None:
        return None
    module_index = int(parts[marker_index + 1])
    remainder = parts[marker_index + 2 :]
    prefix = list(parts[:marker_index])
    while prefix and prefix[-1] in {"se3", "se3_transformer"}:
        prefix.pop()
    prefix.append("se3_transformer")
    if remainder[:1] == ["to_key_value"]:
        return prefix + ["blocks", str(module_index // 2), "key_value_projection", *remainder[1:]]
    if remainder[:1] == ["to_query"]:
        return prefix + ["blocks", str(module_index // 2), "query_projection", *remainder[1:]]
    if remainder[:1] == ["project"]:
        return prefix + ["blocks", str(module_index // 2), "output_projection", *remainder[1:]]
    if remainder[:1] == ["group_norm"]:
        return prefix + ["blocks", str(module_index // 2), "output_norm", *remainder]
    return prefix + ["output_projection", *remainder]


def _expand_radial_profile(parts: list[str]) -> list[str]:
    r"""Expand the legacy sequential radial MLP indices into named FeedForward projections."""
    if "radial_profile" not in parts:
        return parts
    index = parts.index("radial_profile")
    if index + 2 >= len(parts) or parts[index + 1] != "net" or parts[index + 2] not in _RADIAL_PROFILE_RENAMES:
        return parts
    replacement = _RADIAL_PROFILE_RENAMES[parts[index + 2]].split(".")
    return parts[: index + 1] + replacement + parts[index + 3 :]


def _translate_leaf_names(key: str) -> str:
    r"""Translate legacy projection, normalization, head, torsion, and SE(3) leaf names."""
    parts = key.split(".")
    se3_parts = _translate_se3_parts(parts)
    if se3_parts is not None:
        parts = se3_parts
    root = parts[0] if parts else ""
    head_map = _HEAD_CHILD_RENAMES.get(root)
    translated: list[str] = []
    index = 0
    while index < len(parts):
        part = parts[index]
        if index == 1 and head_map is not None:
            translated.append(head_map.get(part, _LEAF_NAME_RENAMES.get(part, part)))
            index += 1
            continue
        if index + 1 < len(parts) and parts[index] in {"torsion_predictor", "torsion_head", "sidechain_predictor"}:
            translated.append(part)
            child = parts[index + 1]
            replacement = _SIDECHAIN_RENAMES.get(child)
            if replacement is not None:
                translated.extend(replacement)
                index += 2
            else:
                translated.append(child)
                index += 2
            continue
        if part in _LEAF_NAME_RENAMES:
            translated.append(_LEAF_NAME_RENAMES[part])
            index += 1
            continue
        translated.append(part)
        if index + 1 < len(parts) and part in {"feed_forward", "transition", "node_transition", "edge_transition"}:
            child = parts[index + 1]
            translated.append(_FEED_FORWARD_RENAMES.get(child, child))
            index += 2
            continue
        if index + 1 < len(parts) and (
            part
            in {
                "triangle_outgoing",
                "triangle_incoming",
                "triangle_multiplication_outgoing",
                "triangle_multiplication_incoming",
            }
            or part.startswith("triangle_")
        ):
            child = parts[index + 1]
            triangle_names = {"norm": "input_norm", "gate": "gate_projection", "norm_out": "output_norm"}
            translated.append(triangle_names.get(child, _LEAF_NAME_RENAMES.get(child, child)))
            index += 2
            continue
        index += 1
    return ".".join(_expand_radial_profile(translated))


def _translate_canonical_legacy_parts(parts: list[str]) -> list[str] | None:
    root, rest = parts[0], parts[1:]
    if root == "input_embeddings":
        if not rest:
            return ["input_embeddings"]
        head, tail = rest[0], rest[1:]
        if head == "msa_embedding":
            if tail and tail[0] == "position_embedding":
                return ["input_embeddings", "relative_position_embedding", "residue_embedding", *tail[2:]]
            mapping = {
                "projection": "latent_msa_projection",
                "query_embedding": "latent_msa_query_embedding",
                "left_embedding": "pair_left_embedding",
                "right_embedding": "pair_right_embedding",
                "state_embedding": "state_embedding",
            }
            return ["input_embeddings", mapping.get(tail[0], tail[0]), *tail[1:]] if tail else None
        if head == "extra_msa_embedding":
            mapping = {
                "projection": "extra_msa_projection",
                "query_embedding": "extra_msa_query_embedding",
            }
            return ["input_embeddings", mapping.get(tail[0], tail[0]), *tail[1:]] if tail else None
        return None
    if root == "template_embedding":
        if not rest:
            return ["template_embedding"]
        head, tail = rest[0], rest[1:]
        if head == "pair_projection":
            return ["template_embedding", "template_pair_projection", *tail]
        if head == "torsion_projection":
            return ["template_embedding", "template_1d_projection", *tail]
        if head in {"pair_stack", "template_pair_stack"}:
            child = tail[0] if tail else None
            child_tail = tail[1:] if tail else []
            if child == "state_projection":
                return ["template_embedding", "template_pair_stack", "single_projection", *child_tail]
            if child == "norm":
                return ["template_embedding", "template_pair_stack", "output_norm", *child_tail]
            if child in {"blocks", "block"} and len(child_tail) >= 2:
                return [
                    "template_embedding",
                    "template_pair_stack",
                    "blocks",
                    child_tail[0],
                    *_replace_child(child_tail[1:], _PAIR_UPDATE_CHILDREN),
                ]
            return ["template_embedding", "template_pair_stack", *tail]
        return None
    if root == "trunk":
        mapped = list(rest)
        if mapped and mapped[0] == "structure_refiner":
            mapped[0] = "refiner"
        for index, part in enumerate(mapped):
            if part in {"torsion_predictor", "sc_predictor", "torsion_head"}:
                mapped[index] = "torsion_head"
                if index + 1 < len(mapped):
                    mapped[index + 1] = _TORSION_CHILDREN.get(mapped[index + 1], mapped[index + 1])
            if part == "pair_update" and index + 1 < len(mapped):
                mapped[index + 1] = _PAIR_UPDATE_CHILDREN.get(mapped[index + 1], mapped[index + 1])
                if mapped[index + 1] == "distance_projection":
                    mapped[index + 1] = "radial_projection"
            if part in {"structure_update", "refiner"} and index + 1 < len(mapped):
                child = mapped[index + 1]
                if child in {"msa_projection", "state_projection"}:
                    mapped[index + 1] = "node_projection"
                elif child in {"pair_projection", "distance_projection"}:
                    mapped[index + 1] = "edge_projection"
                elif child == "se3":
                    mapped[index + 1] = "se3_transformer"
        return ["trunk", *mapped] if mapped != rest else None
    return None


def _translate_legacy_parts(parts: list[str]) -> list[str] | None:
    root, rest = parts[0], parts[1:]
    if root == "latent_emb":
        return _map_latent_embedding(rest)
    if root == "full_emb":
        return _map_extra_embedding(rest)
    if root == "templ_emb":
        return ["template_embedding", *_map_template_embedding(rest)]
    if root == "recycle":
        children = {
            "proj_dist": "distance_projection",
            "norm_pair": "pair_norm",
            "norm_msa": "msa_norm",
            "norm_state": "state_norm",
        }
        return ["recycling", *_replace_child(rest, children)]
    if root == "simulator":
        return ["trunk", *_map_trunk(rest)]
    if root == "c6d_pred":
        return ["distogram_head", *rest]
    if root == "aa_pred":
        return ["masked_token_head", *rest]
    if root == "lddt_pred":
        return ["lddt_head", *rest]
    if root == "exp_pred":
        return ["resolved_head", *rest]
    if root == "pae_pred":
        return ["pae_head", *rest]
    if root == "bind_pred":
        return ["binder_head", *rest]
    return None


def _map_latent_embedding(rest: list[str]) -> list[str]:
    if not rest:
        return ["input_embeddings"]
    head, tail = rest[0], rest[1:]
    if head == "pos":
        if tail and tail[0] == "emb":
            tail = tail[1:]
        return ["input_embeddings", "relative_position_embedding", "residue_embedding", *tail]
    mapping = {
        "emb": "latent_msa_projection",
        "emb_q": "latent_msa_query_embedding",
        "emb_left": "pair_left_embedding",
        "emb_right": "pair_right_embedding",
        "emb_state": "state_embedding",
    }
    return ["input_embeddings", mapping.get(head, head), *tail]


def _map_extra_embedding(rest: list[str]) -> list[str]:
    if not rest:
        return ["input_embeddings"]
    head, tail = rest[0], rest[1:]
    mapping = {
        "emb": "extra_msa_projection",
        "emb_q": "extra_msa_query_embedding",
    }
    return ["input_embeddings", mapping.get(head, head), *tail]


def _map_msa_embedding(rest: list[str]) -> list[str]:
    if not rest:
        return rest
    head, tail = rest[0], rest[1:]
    mapping = {
        "emb": "latent_msa_projection",
        "emb_q": "latent_msa_query_embedding",
        "emb_left": "pair_left_embedding",
        "emb_right": "pair_right_embedding",
        "emb_state": "state_embedding",
    }
    return [mapping.get(head, head), *tail]


def _map_embedding_projection(rest: list[str]) -> list[str]:
    return _replace_child(rest, {"emb": "extra_msa_projection", "emb_q": "extra_msa_query_embedding"})


def _replace_child(rest: list[str], mapping: Mapping[str, str]) -> list[str]:
    if not rest:
        return rest
    return [mapping.get(rest[0], rest[0]), *rest[1:]]


def _map_pair_update(rest: list[str]) -> list[str]:
    if not rest:
        return rest
    return ["pair_update", *_replace_child(rest, _PAIR_UPDATE_CHILDREN)]


def _map_template_embedding(rest: list[str]) -> list[str]:
    if not rest:
        return rest
    head, tail = rest[0], rest[1:]
    if head == "templ_stack":
        if not tail:
            return ["template_pair_stack"]
        child, child_tail = tail[0], tail[1:]
        if child == "proj_t1d":
            return ["template_pair_stack", "single_projection", *child_tail]
        if child == "norm":
            return ["template_pair_stack", "output_norm", *child_tail]
        if child == "block":
            if len(child_tail) < 2:
                return ["template_pair_stack", "blocks", *child_tail]
            index, block_tail = child_tail[0], child_tail[1:]
            return [
                "template_pair_stack",
                "blocks",
                index,
                *_replace_child(block_tail, _PAIR_UPDATE_CHILDREN),
            ]
        return ["template_pair_stack", child, *child_tail]
    mapping = {
        "emb": "template_pair_projection",
        "attn": "pair_attention",
        "proj_t1d": "template_1d_projection",
        "attn_tor": "state_attention",
    }
    return [mapping.get(head, head), *tail]


def _map_msa_update(rest: list[str]) -> list[str]:
    if not rest:
        return rest
    return ["msa_update", *_replace_child(rest, _MSA_UPDATE_CHILDREN)]


def _map_msa_to_pair(rest: list[str]) -> list[str]:
    if not rest:
        return rest
    return ["msa_to_pair", *_replace_child(rest, _MSA_TO_PAIR_CHILDREN)]


def _map_structure_update(rest: list[str]) -> list[str]:
    if not rest:
        return rest
    head, tail = rest[0], rest[1:]
    if head == "sc_predictor":
        return ["torsion_head", *_replace_child(tail, _TORSION_CHILDREN)]
    return [_STRUCTURE_UPDATE_CHILDREN.get(head, head), *tail]


def _map_block(rest: list[str]) -> list[str]:
    if not rest:
        return rest
    head, tail = rest[0], rest[1:]
    if head == "pos":
        if tail and tail[0] == "emb":
            tail = ["embedding", *tail[1:]]
        return ["position_bias", *tail]
    if head == "msa2msa":
        return _map_msa_update(tail)
    if head == "msa2pair":
        return _map_msa_to_pair(tail)
    if head == "pair2pair":
        return _map_pair_update(tail)
    if head == "str2str":
        return ["structure_update", *_map_structure_update(tail)]
    return [head, *tail]


def _map_trunk(rest: list[str]) -> list[str]:
    if not rest:
        return rest
    head, tail = rest[0], rest[1:]
    if head == "proj_state":
        return ["state_projection", *tail]
    if head == "proj_state2":
        return ["refiner_state_projection", *tail]
    if head in ("extra_block", "main_block"):
        target = "extra_blocks" if head == "extra_block" else "main_blocks"
        if len(tail) < 2:
            return [target, *tail]
        index, block_tail = tail[0], tail[1:]
        return [target, index, *_map_block(block_tail)]
    if head == "str_refiner":
        return ["refiner", *_map_structure_update(tail)]
    return [head, *tail]


def main(argv: Sequence[str] | None = None) -> None:
    r"""Run RoseTTAFold2 checkpoint conversion from the command line."""
    config = RosettaFold2ConvertConfig()
    config.parse(args=argv)
    if not config.checkpoint_path or not config.output_dir:
        raise ValueError("Both --checkpoint_path and --output_dir are required")
    convert_rosettafold2_checkpoint(
        config.checkpoint_path,
        config.output_dir,
        repo_id=config.repo_id,
        push_to_hub=config.push_to_hub,
        token=config.token,
        private=config.private,
    )


if __name__ == "__main__":
    main()
