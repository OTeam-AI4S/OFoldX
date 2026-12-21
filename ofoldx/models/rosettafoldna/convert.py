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

r"""Checkpoint conversion for RoseTTAFold2NA."""

from __future__ import annotations

import _codecs
import collections
import pickle
import re
import types
from collections.abc import Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import cast

import numpy as np
import torch
from numpy._core.multiarray import _reconstruct as _numpy_reconstruct  # type: ignore[attr-defined]
from torch import Tensor

from ...data.tokenization import TOKENS
from ...errors import SourceRef, fail
from ..convert import ConvertConfig, canonical_word_embeddings, save_repository
from .config import (
    TEMPLATE_TORSION_CHANNELS,
    RosettaFoldNAConfig,
    clustered_msa_feature_size,
    extra_msa_feature_size,
    template_2d_feature_size,
)
from .model import RosettaFoldNAModel
from .pipeline import RosettaFoldNAPipeline
from .processor import RosettaFoldNAProcessor

#: Released RoseTTAFold2NA chemistry order used by MSA feature projections.
_SOURCE_TOKENS: tuple[str, ...] = (
    *"ARNDCQEGHILKMFPSTWYV",
    "X",
    "<mask>",
    *(f"DNA_{base}" for base in "ACGT"),
    "DNA_N",
    *(f"RNA_{base}" for base in "ACGU"),
    "RNA_N",
)

#: Released template 1D order: 31 token classes followed by one confidence channel.
_TEMPLATE_SOURCE_TOKENS: tuple[str, ...] = _SOURCE_TOKENS[:31]

#: Checkpoint dictionary keys that may carry the trained network state, in priority order.
_STATE_KEYS = ("model_state_dict", "final_state_dict", "state_dict", "model", "net", "network")

#: Name prefixes added by distributed, compiled, or wrapped training containers.
_KEY_PREFIXES = (
    "module.",
    "_orig_mod.",
    "state_dict.",
    "model_state_dict.",
    "model.",
    "network.",
    "net.",
)

#: Aliases used for canonical classes absent from the released vocabulary.
_SOURCE_ALIASES: dict[str, str] = {"-": "X", "OTHER": "X", "RNA_X": "RNA_N", "DNA_X": "DNA_N"}

#: Top-level released module names that changed in the canonical module tree.
_TOP_LEVEL_MODULES: dict[str, str] = {
    "latent_emb": "input_embeddings.clustered_msa_embedding",
    "full_emb": "input_embeddings.extra_msa_embedding",
    "templ_emb": "template_embedder",
    "recycle": "recycling",
    "simulator": "track",
    "c6d_pred": "distance_head",
    "aa_pred": "token_head",
    "lddt_pred": "lddt_head",
    "pae_pred": "pae_head",
    "bind_pred": "binder_head",
}

_LATENT_EMBEDDING_RULES: dict[str, str] = {
    "emb": "msa_projection",
    "emb_q": "query_embedding",
    "emb_left": "pair_left_embedding",
    "emb_right": "pair_right_embedding",
    "emb_state": "state_embedding",
    "pos.emb": "relative_position_embedding.position_embedding",
    "pos.emb_chain": "relative_position_embedding.same_chain_embedding",
}

_EXTRA_EMBEDDING_RULES: dict[str, str] = {
    "emb": "msa_projection",
    "emb_q": "query_embedding",
}

_TEMPLATE_EMBEDDER_RULES: dict[str, str] = {
    "emb": "template_pair_projection",
    "templ_stack.norm": "pair_norm",
    "attn": "pair_attention",
    "proj_t1d": "torsion_projection",
    "attn_tor": "torsion_attention",
}

_RECYCLING_RULES: dict[str, str] = {
    "proj_dist": "distance_projection",
    "norm_pair": "pair_norm",
    "proj_sctors": "torsion_projection",
    "norm_msa": "msa_norm",
    "norm_state": "state_norm",
    "proj_state": "state_projection",
}

_MSA_UPDATE_RULES: dict[str, str] = {
    "norm_pair": "pair_norm",
    "emb_rbf": "rbf_projection",
    "norm_state": "state_norm",
    "proj_state": "state_projection",
    "drop_row": "row_dropout",
    "row_attn": "row_attention",
    "col_attn": "column_attention",
    "ff": "transition",
}

_MSA_TO_PAIR_RULES: dict[str, str] = {
    "norm": "msa_norm",
    "proj_left": "left_projection",
    "proj_right": "right_projection",
    "proj_out": "output_projection",
}

_PAIR_UPDATE_RULES: dict[str, str] = {
    "drop_row": "row_dropout",
    "drop_col": "column_dropout",
    "row_attn": "row_attention",
    "col_attn": "column_attention",
    "ff": "transition",
}

_STRUCTURE_UPDATE_RULES: dict[str, str] = {
    "norm_msa": "msa_norm",
    "norm_pair": "pair_norm",
    "norm_state": "state_norm",
    "embed_x": "node_projection",
    "embed_e1": "pair_projection",
    "embed_e2": "edge_projection",
    "norm_node": "node_norm",
    "norm_edge1": "pair_edge_norm",
    "norm_edge2": "edge_norm",
    "se3": "se3_transformer",
    "sc_predictor": "torsion_head",
}

#: Checkpoint tensors whose rows are the released 32-class chemistry vocabulary.
_VOCABULARY_ROW_KEYS = frozenset(
    {
        "input_embeddings.clustered_msa_embedding.query_embedding.weight",
        "input_embeddings.clustered_msa_embedding.pair_left_embedding.weight",
        "input_embeddings.clustered_msa_embedding.pair_right_embedding.weight",
        "input_embeddings.clustered_msa_embedding.state_embedding.weight",
        "input_embeddings.extra_msa_embedding.query_embedding.weight",
    }
)

#: Released linear layers whose input axis repeats token one-hot blocks and their canonical widths.
_FEATURE_BLOCK_KEYS: dict[str, tuple[int, int, int]] = {
    "input_embeddings.clustered_msa_embedding.msa_projection.weight": (2, 0, clustered_msa_feature_size()),
    "input_embeddings.extra_msa_embedding.msa_projection.weight": (1, 0, extra_msa_feature_size()),
}

#: Released geometry-table buffers rebuilt as non-persistent buffers on the model.
_GEOMETRY_CONSTANT_PREFIX = "track.coordinate_converter."

#: Checkpoint masked-token output head rows are the released 32-class chemistry vocabulary.
_OUTPUT_HEAD_KEYS = frozenset({"token_head.projection.weight", "token_head.projection.bias"})


class RosettaFoldNAConvertConfig(ConvertConfig):
    r"""CLI configuration for converting a RoseTTAFold2NA checkpoint into an OFoldX repository."""


def convert_rosettafoldna_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    config: RosettaFoldNAConfig | None = None,
    repo_id: str | None = None,
    push_to_hub: bool | None = None,
    token: str | None = None,
    private: bool = False,
) -> None:
    r"""
    Convert a released RoseTTAFold2NA checkpoint and write an OFoldX repository.

    Args:
        checkpoint_path: Path to the released RoseTTAFold2NA checkpoint (``RF2NA_apr23.pt``).
        output_dir: Path to the local output repository.
        config: Optional architecture override; defaults to the released architecture defaults.
        repo_id: Optional Hub repository to upload after writing locally.
        push_to_hub: Whether to upload to ``repo_id``. Defaults to uploading whenever ``repo_id`` is given.
        token: Optional Hugging Face token.
        private: Whether a newly created Hub repository is private.
    """
    model = convert_rosettafoldna_model(checkpoint_path, config=config)
    pipeline = RosettaFoldNAPipeline(
        model=model,
        processor=RosettaFoldNAProcessor.from_model(model),
    )
    save_repository(
        pipeline,
        output_dir,
        repo_id=repo_id,
        push_to_hub=push_to_hub,
        token=token,
        private=private,
    )


def convert_rosettafoldna_model(
    checkpoint_path: str | PathLike[str],
    *,
    config: RosettaFoldNAConfig | None = None,
) -> RosettaFoldNAModel:
    r"""
    Convert a released RoseTTAFold2NA checkpoint and return the loaded model.

    Args:
        checkpoint_path: Path to the released RoseTTAFold2NA checkpoint.
        config: Optional architecture override; defaults to the released architecture defaults.

    Returns:
        The model with strictly loaded weights in evaluation mode. Source tensors
        keep their checkpoint dtype and values and are assigned directly to the model
        parameters by ``load_state_dict(..., assign=True)``; no implicit floating-point
        conversion is performed.
    """
    from accelerate import init_empty_weights

    resolved_config = RosettaFoldNAConfig() if config is None else config
    reference_state = load_reference_state(checkpoint_path)
    with init_empty_weights(include_buffers=False):
        model = RosettaFoldNAModel(resolved_config)
    translated = translate_rosettafoldna_state(model, reference_state)
    model.load_state_dict(translated, strict=True, assign=True)
    model.eval()
    return model


def translate_rosettafoldna_state(
    model: torch.nn.Module,
    reference_state: Mapping[str, Tensor],
) -> dict[str, Tensor]:
    r"""
    Translate the released RoseTTAFold2NA state and check that every source tensor participates.

    Released ``RF2NA_apr23.pt`` keys are mapped from the source module hierarchy onto the
    canonical OFoldX module tree. Token-dependent tensors are regenerated from the released
    chemistry alphabet onto the 72 canonical classes, with template confidence channels
    retained separately from the 31 template token classes, preserving each source tensor's
    dtype and values. Released geometry-table buffers are validated semantically against the
    model's non-persistent converter buffers: their leading vocabulary axis must be either the
    32-row released source chemistry or the 72-row canonical chemistry, while all trailing
    dimensions and floating dtype kind must match the corresponding converter table; validated
    buffers are then regenerated from canonical chemistry and the source copies are ignored. Every model
    key must be present with a matching shape and every remaining source tensor must be
    consumed.

    Raises:
        InvalidRequestError: ``checkpoint_invalid`` for any missing, unexpected,
            duplicate, or shape-mismatched source key.
    """
    model_state = model.state_dict()
    translated: dict[str, Tensor] = {}
    typed_model = cast(RosettaFoldNAModel, model)
    geometry_buffers = {
        _GEOMETRY_CONSTANT_PREFIX + name: buffer
        for name, buffer in typed_model.track.coordinate_converter.named_buffers()
    }
    for source_key, value in reference_state.items():
        if not isinstance(source_key, str) or not isinstance(value, Tensor):
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=str(source_key)))
        key = convert_rosettafoldna_state_dict_key(source_key)
        if not key or key in translated:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=key))
        if key.startswith(_GEOMETRY_CONSTANT_PREFIX):
            expected_buffer = geometry_buffers.get(key)
            if expected_buffer is None:
                fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=key))
            shape = tuple(value.shape)
            expected_shape = tuple(expected_buffer.shape)
            source_row_count = len(_SOURCE_TOKENS)
            target_row_count = len(TOKENS)
            vocabulary_sized = (
                len(expected_shape) > 0
                and len(shape) == len(expected_shape)
                and shape[0] in (source_row_count, target_row_count)
                and shape[1:] == expected_shape[1:]
            )
            exact_shape = shape == expected_shape
            if not (exact_shape or vocabulary_sized):
                fail(
                    "checkpoint_invalid",
                    SourceRef("checkpoint", 0, item=key),
                    expected=expected_shape,
                    actual=shape,
                )
            if value.is_floating_point() != expected_buffer.is_floating_point() or (
                not value.is_floating_point() and value.dtype != expected_buffer.dtype
            ):
                fail(
                    "checkpoint_invalid",
                    SourceRef("checkpoint", 0, item=key),
                    expected_dtype=str(expected_buffer.dtype),
                    actual_dtype=str(value.dtype),
                )
            continue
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
        value = _convert_rosettafoldna_tensor(key, translated[key])
        expected = model_state[key]
        if tuple(value.shape) != tuple(expected.shape):
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item=key),
                shape=tuple(value.shape),
                expected=tuple(expected.shape),
            )
        translated[key] = value
    return {key: translated[key] for key in target_keys}


def load_reference_state(checkpoint_path: str | PathLike[str]) -> dict[str, Tensor]:
    r"""
    Load a released RoseTTAFold2NA tensor state with a restricted allowlisted unpickler and unwrap its
    training containers.

    Released ``RF2NA_apr23.pt`` aggregate checkpoints contain NumPy training-history
    arrays alongside the tensor state, so standard ``weights_only=True`` loading
    rejects them. This loader instead uses a restricted unpickler that only resolves
    the tensor/storage and NumPy reconstruction globals required by the released
    checkpoint; any other global is refused as an unsafe checkpoint. Floating-point
    tensors are returned with their source dtype and values unchanged (no widening,
    narrowing, or casting). Unwraps nested ``model_state_dict``,
    ``final_state_dict``, ``state_dict``, ``model``, ``net``, and ``network``
    mappings and strips distributed ``module.`` and compiled ``_orig_mod.``
    prefixes from parameter names, returning source-keyed tensors before
    module-tree and vocabulary translation. Non-string or non-tensor entries,
    duplicate keys after prefix stripping, and empty states are rejected as
    ``checkpoint_invalid``; module-tree and vocabulary validation, including
    missing, unexpected, and shape-mismatched tensors, is performed during state
    translation.
    """
    checkpoint = torch.load(
        Path(checkpoint_path).expanduser(),
        map_location="cpu",
        weights_only=False,
        mmap=True,
        pickle_module=_restricted_pickle_module(),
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
        key = _strip_key_prefixes(source_key)
        if not key or key in reference_state:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=key))
        reference_state[key] = value
    if not reference_state:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="state_dict"))
    return reference_state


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
    "distance_head": {"proj_symm": "symmetric_projection", "proj_asymm": "asymmetric_projection"},
    "lddt_head": {
        "norm": "input_norm",
        "linear_1": "input_projection",
        "linear_2": "hidden_projection",
        "proj": "projection",
    },
    "token_head": {"proj": "projection"},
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
            translated.append(head_map.get(part, part))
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
            translated.append(triangle_names.get(child, child))
            index += 2
            continue
        index += 1
    return ".".join(_expand_radial_profile(translated))


def convert_rosettafoldna_state_dict_key(key: str) -> str:
    r"""
    Translate one released checkpoint tensor name to the public model module tree.

    Args:
        key: Parameter or buffer key from a released RoseTTAFold2NA checkpoint.

    Returns:
        Corresponding native OFoldX state-dictionary key with wrapper prefixes removed.
    """
    return _translate_leaf_names(_translate_legacy_key(_strip_key_prefixes(key)))


def _convert_rosettafoldna_tensor(key: str, value: Tensor) -> Tensor:
    r"""Regenerate a released token-dependent tensor onto the canonical token axis."""
    if key in _VOCABULARY_ROW_KEYS or key in _OUTPUT_HEAD_KEYS:
        if value.ndim >= 1 and value.shape[0] == len(TOKENS):
            return value
        if value.ndim < 1 or value.shape[0] != len(_SOURCE_TOKENS):
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item=key),
                expected_shape_first=len(_SOURCE_TOKENS),
                actual_shape=tuple(value.shape),
            )
        return canonical_word_embeddings(value, vocabulary=_SOURCE_TOKENS, aliases=_SOURCE_ALIASES, dim=0)[
            0
        ].contiguous()
    if key in _FEATURE_BLOCK_KEYS:
        blocks, offset, canonical_width = _FEATURE_BLOCK_KEYS[key]
        if value.ndim == 2 and value.shape[-1] == canonical_width:
            return value
        return _convert_feature_blocks(
            value,
            key=key,
            vocabulary=_SOURCE_TOKENS,
            blocks=blocks,
            offset=offset,
            aliases=_SOURCE_ALIASES,
        ).contiguous()
    if key == "template_embedder.template_pair_projection.weight":
        canonical_width = template_2d_feature_size() + 2 * len(TOKENS) + 2
        if value.ndim == 2 and value.shape[-1] == canonical_width:
            return value
        expected = template_2d_feature_size() + 2 * len(_TEMPLATE_SOURCE_TOKENS) + 2
        if value.ndim != 2 or value.shape[-1] != expected:
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item=key),
                expected_shape_width=expected,
                actual_shape=tuple(value.shape),
            )
        plane = template_2d_feature_size()
        left = value[:, plane : plane + len(_TEMPLATE_SOURCE_TOKENS)]
        left_conf = value[:, plane + len(_TEMPLATE_SOURCE_TOKENS) : plane + len(_TEMPLATE_SOURCE_TOKENS) + 1]
        right_start = plane + len(_TEMPLATE_SOURCE_TOKENS) + 1
        right = value[:, right_start : right_start + len(_TEMPLATE_SOURCE_TOKENS)]
        right_conf = value[
            :, right_start + len(_TEMPLATE_SOURCE_TOKENS) : right_start + len(_TEMPLATE_SOURCE_TOKENS) + 1
        ]
        converted_left = canonical_word_embeddings(
            left, vocabulary=_TEMPLATE_SOURCE_TOKENS, aliases=_SOURCE_ALIASES, dim=1
        )[0]
        converted_right = canonical_word_embeddings(
            right, vocabulary=_TEMPLATE_SOURCE_TOKENS, aliases=_SOURCE_ALIASES, dim=1
        )[0]
        return torch.cat(
            (value[:, :plane], converted_left, left_conf, converted_right, right_conf),
            dim=1,
        ).contiguous()
    if key == "template_embedder.torsion_projection.weight":
        canonical_width = len(TOKENS) + 1 + TEMPLATE_TORSION_CHANNELS
        if value.ndim == 2 and value.shape[-1] == canonical_width:
            return value
        expected = len(_TEMPLATE_SOURCE_TOKENS) + 1 + TEMPLATE_TORSION_CHANNELS
        if value.ndim != 2 or value.shape[-1] != expected:
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item=key),
                expected_shape_width=expected,
                actual_shape=tuple(value.shape),
            )
        tokens = value[:, : len(_TEMPLATE_SOURCE_TOKENS)]
        confidence = value[:, len(_TEMPLATE_SOURCE_TOKENS) : len(_TEMPLATE_SOURCE_TOKENS) + 1]
        torsions = value[:, len(_TEMPLATE_SOURCE_TOKENS) + 1 :]
        converted_tokens = canonical_word_embeddings(
            tokens, vocabulary=_TEMPLATE_SOURCE_TOKENS, aliases=_SOURCE_ALIASES, dim=1
        )[0]
        return torch.cat((converted_tokens, confidence, torsions), dim=1).contiguous()
    return value


def _convert_feature_blocks(
    tensor: Tensor,
    *,
    key: str,
    vocabulary: Sequence[str],
    blocks: int,
    offset: int,
    aliases: Mapping[str, str] | None = None,
) -> Tensor:
    r"""Map repeated token-vocabulary blocks in a linear input axis onto canonical classes."""
    plane = len(vocabulary)
    dim = tensor.ndim - 1
    end = offset + blocks * plane
    if tensor.ndim != 2 or offset < 0 or tensor.shape[dim] < end:
        fail(
            "checkpoint_invalid",
            SourceRef("checkpoint", 0, item=key),
            expected_shape_width=end,
            actual_shape=tuple(tensor.shape),
        )
    converted = [tensor.narrow(dim, 0, offset)]
    for block in range(blocks):
        start = offset + block * plane
        converted.append(
            canonical_word_embeddings(
                tensor.narrow(dim, start, plane),
                vocabulary=vocabulary,
                aliases=aliases,
                dim=dim,
            )[0]
        )
    converted.append(tensor.narrow(dim, end, tensor.shape[dim] - end))
    return torch.cat(converted, dim=dim)


def _restricted_pickle_module() -> types.SimpleNamespace:
    r"""Return a restricted pickle module allowing only tensor/storage and NumPy aggregate globals."""
    allowed = {
        ("_codecs", "encode"): _codecs.encode,
        ("collections", "OrderedDict"): collections.OrderedDict,
        ("numpy", "ndarray"): np.ndarray,
        ("numpy", "dtype"): np.dtype,
        ("numpy.core.multiarray", "_reconstruct"): _numpy_reconstruct,
        ("numpy._core.multiarray", "_reconstruct"): _numpy_reconstruct,
        ("torch._utils", "_rebuild_tensor_v2"): torch._utils._rebuild_tensor_v2,
    }
    for storage_name in (
        "ByteStorage",
        "BoolStorage",
        "ShortStorage",
        "IntStorage",
        "LongStorage",
        "HalfStorage",
        "BFloat16Storage",
        "FloatStorage",
        "DoubleStorage",
        "ComplexFloatStorage",
        "ComplexDoubleStorage",
    ):
        storage_class = getattr(torch, storage_name, None)
        if storage_class is not None:
            allowed[("torch", storage_name)] = storage_class

    class RestrictedUnpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str):
            key = (module, name)
            if key not in allowed:
                raise pickle.UnpicklingError(f"unsafe checkpoint global {module}.{name}")
            return allowed[key]

    return types.SimpleNamespace(
        __name__="rosettafoldna_restricted_pickle",
        Unpickler=RestrictedUnpickler,
        load=pickle.load,
        loads=pickle.loads,
    )


def _replace_module_prefix(path: str, replacements: Mapping[str, str]) -> str:
    r"""Replace the longest matching leading module path."""
    for old, new in sorted(replacements.items(), key=lambda item: len(item[0]), reverse=True):
        if path == old:
            return new
        if path.startswith(old + "."):
            return new + path[len(old) :]
    return path


def _translate_iteration_block(path: str) -> str:
    r"""Translate one extra or main block's child paths."""
    head, separator, remainder = path.partition(".")
    if not separator:
        return path
    if head == "msa2msa":
        return "msa_update." + _replace_module_prefix(remainder, _MSA_UPDATE_RULES)
    if head == "msa2pair":
        return "msa_to_pair." + _replace_module_prefix(remainder, _MSA_TO_PAIR_RULES)
    if head == "pair2pair":
        return "pair_update." + _replace_module_prefix(remainder, _PAIR_UPDATE_RULES)
    if head == "str2str":
        return "structure_update." + _replace_module_prefix(remainder, _STRUCTURE_UPDATE_RULES)
    return path


def _translate_legacy_key(key: str) -> str:
    r"""Translate one released RoseTTAFold2NA parameter path to the canonical model tree."""
    match = re.match(r"^simulator\.(extra_block|main_block)\.(\d+)\.(.+)$", key)
    if match:
        collection = "extra_blocks" if match.group(1) == "extra_block" else "main_blocks"
        return f"track.{collection}.{match.group(2)}.{_translate_iteration_block(match.group(3))}"
    match = re.match(r"^simulator\.str_refiner\.(.+)$", key)
    if match:
        return "track.refiner." + _replace_module_prefix(match.group(1), _STRUCTURE_UPDATE_RULES)
    if key.startswith("simulator.xyzconverter."):
        return "track.coordinate_converter." + key[len("simulator.xyzconverter.") :]
    match = re.match(r"^templ_emb\.templ_stack\.block\.(\d+)\.(.+)$", key)
    if match:
        return f"template_embedder.pair_blocks.{match.group(1)}." + _replace_module_prefix(
            match.group(2),
            _PAIR_UPDATE_RULES,
        )
    for old, new in _TOP_LEVEL_MODULES.items():
        if key == old:
            return new
        if not key.startswith(old + "."):
            continue
        remainder = key[len(old) + 1 :]
        if old == "latent_emb":
            return new + "." + _replace_module_prefix(remainder, _LATENT_EMBEDDING_RULES)
        if old == "full_emb":
            return new + "." + _replace_module_prefix(remainder, _EXTRA_EMBEDDING_RULES)
        if old == "templ_emb":
            return new + "." + _replace_module_prefix(remainder, _TEMPLATE_EMBEDDER_RULES)
        if old == "recycle":
            return new + "." + _replace_module_prefix(remainder, _RECYCLING_RULES)
        return new + "." + remainder
    return key


def _strip_key_prefixes(key: str) -> str:
    r"""Remove distributed, compiled, or container prefixes from a checkpoint key."""
    normalized = key
    stripped = True
    while stripped:
        stripped = False
        for prefix in _KEY_PREFIXES:
            if normalized.startswith(prefix):
                normalized = normalized[len(prefix) :]
                stripped = True
                break
    return normalized


def main(argv: Sequence[str] | None = None) -> None:
    r"""Run RoseTTAFold2NA checkpoint conversion from the command line."""
    config = RosettaFoldNAConvertConfig()
    config.parse(args=argv)
    if not config.checkpoint_path or not config.output_dir:
        raise ValueError("Both --checkpoint_path and --output_dir are required")
    convert_rosettafoldna_checkpoint(
        config.checkpoint_path,
        config.output_dir,
        repo_id=config.repo_id,
        push_to_hub=config.push_to_hub,
        token=config.token,
        private=config.private,
    )


if __name__ == "__main__":
    main()
