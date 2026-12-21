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

r"""Checkpoint conversion for RoseTTAFold All-Atom."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import cast

import torch
from torch import Tensor

from ...errors import SourceRef, fail
from ..convert import (
    ConvertConfig,
    canonical_word_embeddings,
    save_repository,
)
from .config import RosettaFoldAAConfig
from .model import RosettaFoldAAModel
from .pipeline import RosettaFoldAAPipeline
from .processor import RosettaFoldAAProcessor

#: Released RoseTTAFold All-Atom token order, written in canonical spelling. Rows without a canonical
#: residue class are element/ATM geometry rows and are left unmapped.
_SOURCE_TOKENS: tuple[str | None, ...] = (
    *"ARNDCQEGHILKMFPSTWYV",
    "X",
    "<mask>",
    "DNA_A",
    "DNA_C",
    "DNA_G",
    "DNA_T",
    "DNA_X",
    "RNA_A",
    "RNA_C",
    "RNA_G",
    "RNA_U",
    "RNA_X",
    None,
    *([None] * 47),
)
_SOURCE_ALIASES: dict[str, str] = {"OTHER": "X"}


def _non_none_vocabulary(vocabulary: Sequence[str | None]) -> Sequence[str]:
    r"""Return a string-only vocabulary for canonical embedding regeneration of mapped rows."""
    return tuple("" if token is None else token for token in vocabulary)


_SOURCE_T1D_TOKENS: tuple[str | None, ...] = _SOURCE_TOKENS[:79]
_SOURCE_T1D_TOKEN_WIDTH = 79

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

#: Direct child renames inside one repeated pair-update block.
_PAIR_UPDATE_CHILD_RENAMES = {
    "norm_state": "state_norm",
    "proj_left": "left_projection",
    "proj_right": "right_projection",
    "to_gate": "gate_projection",
    "emb_rbf": "radial_projection",
    "drop_row": "row_dropout",
    "drop_col": "column_dropout",
    "tri_mul_out": "triangle_multiplication_outgoing",
    "tri_mul_in": "triangle_multiplication_incoming",
    "row_attn": "row_attention",
    "col_attn": "column_attention",
    "ff": "transition",
}

#: Direct child renames inside one MSA update block.
_MSA_UPDATE_CHILD_RENAMES = {
    "norm_pair": "pair_norm",
    "emb_rbf": "radial_projection",
    "norm_state": "state_norm",
    "proj_state": "state_projection",
    "drop_row": "row_dropout",
    "row_attn": "row_attention",
    "col_attn": "column_attention",
    "ff": "transition",
}

#: Direct child renames inside one MSA-to-pair block.
_MSA_TO_PAIR_CHILD_RENAMES = {
    "norm": "msa_norm",
    "proj_left": "left_projection",
    "proj_right": "right_projection",
    "proj_out": "output_projection",
}

#: Direct child renames inside one structure-update block.
_STRUCTURE_UPDATE_CHILD_RENAMES = {
    "norm_msa": "msa_norm",
    "norm_pair": "pair_norm",
    "norm_state": "state_norm",
    "embed_node": "node_projection",
    "ff_node": "node_transition",
    "norm_node": "node_norm",
    "embed_edge": "edge_projection",
    "ff_edge": "edge_transition",
    "norm_edge": "edge_norm",
    "sc_predictor": "torsion_head",
    "se3": "se3_transformer",
}

#: Direct child renames inside the recycling block.
_RECYCLING_CHILD_RENAMES = {
    "proj_dist": "distance_projection",
    "proj_sctors": "torsion_projection",
    "norm_pair": "pair_norm",
    "norm_msa": "msa_norm",
    "norm_state": "state_norm",
}

#: Direct child renames inside the relative-position embedding.
_RELATIVE_POSITION_CHILD_RENAMES = {
    "emb_res": "residue_embedding",
    "emb_atom": "atom_embedding",
    "emb_chain": "chain_embedding",
}


class RosettaFoldAAConvertConfig(ConvertConfig):
    r"""CLI configuration for converting a RoseTTAFold All-Atom checkpoint into an OFoldX repository."""


def convert_rosettafoldaa_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    config: RosettaFoldAAConfig | None = None,
    repo_id: str | None = None,
    push_to_hub: bool | None = None,
    token: str | None = None,
    private: bool = False,
) -> None:
    r"""
    Convert a released RoseTTAFold All-Atom checkpoint and write an OFoldX repository.

    Args:
        checkpoint_path: Path to the released RoseTTAFold All-Atom checkpoint (``RFAA_paper_weights.pt``).
        output_dir: Path to the local output repository.
        config: Optional architecture override; defaults to the released architecture defaults.
        repo_id: Optional Hub repository to upload after writing locally.
        push_to_hub: Whether to upload to ``repo_id``. Defaults to uploading whenever ``repo_id`` is given.
        token: Optional Hugging Face token.
        private: Whether a newly created Hub repository is private.
    """
    model = convert_rosettafoldaa_model(checkpoint_path, config=config)
    pipeline = RosettaFoldAAPipeline(
        model=model,
        processor=RosettaFoldAAProcessor.from_model(model),
    )
    save_repository(
        pipeline,
        output_dir,
        repo_id=repo_id,
        push_to_hub=push_to_hub,
        token=token,
        private=private,
    )


def convert_rosettafoldaa_model(
    checkpoint_path: str | PathLike[str],
    *,
    config: RosettaFoldAAConfig | None = None,
) -> RosettaFoldAAModel:
    r"""
    Convert a released RoseTTAFold All-Atom checkpoint and return the loaded model.

    Args:
        checkpoint_path: Path to the released RoseTTAFold All-Atom checkpoint.
        config: Optional architecture override; defaults to the released architecture defaults.

    Returns:
        The model with strictly loaded weights in evaluation mode.
    """
    from accelerate import init_empty_weights

    resolved_config = RosettaFoldAAConfig() if config is None else config
    reference_state = load_reference_state(checkpoint_path)
    with init_empty_weights(include_buffers=False):
        model = RosettaFoldAAModel(resolved_config)
    translated = translate_rosettafoldaa_state(model, reference_state)
    model.load_state_dict(translated, strict=True, assign=True)
    model.eval()
    return model


def translate_rosettafoldaa_state(
    model: torch.nn.Module,
    reference_state: Mapping[str, Tensor],
) -> dict[str, Tensor]:
    r"""
    Translate the released RoseTTAFold All-Atom state and check that every source tensor participates.

    Released ``RFAA_paper_weights.pt`` keys are translated into the canonical
    OFoldX module tree after unwrapping the checkpoint container and distributed
    ``module.`` prefix. Token-dependent tensors are regenerated onto the 72
    canonical classes. Every model key must be present with a matching shape
    and every source tensor must be consumed.

    Raises:
        InvalidRequestError: ``checkpoint_invalid`` for any missing, unexpected,
            duplicate, or shape-mismatched source key.
    """
    model_state = model.state_dict()
    translated: dict[str, Tensor] = {}
    for source_key, value in reference_state.items():
        if not isinstance(source_key, str) or not isinstance(value, Tensor):
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=str(source_key)))
        for key, tensor in _translate_source_tensor(source_key, value):
            if not key or key in translated:
                fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=key))
            translated[key] = tensor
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
        value = translated[key]
        expected = model_state[key]
        if tuple(value.shape) != tuple(expected.shape):
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item=key),
                shape=tuple(value.shape),
                expected=tuple(expected.shape),
            )
    return {key: translated[key] for key in target_keys}


def load_reference_state(checkpoint_path: str | PathLike[str]) -> dict[str, Tensor]:
    r"""
    Load a released RoseTTAFold All-Atom tensor state and unwrap its training containers.

    Unwraps nested ``model_state_dict``, ``final_state_dict``, ``state_dict``,
    ``model``, ``net``, and ``network`` mappings. Source parameter names are
    preserved for translation by
    [`translate_rosettafoldaa_state`][ofoldx.models.rosettafoldaa.convert.translate_rosettafoldaa_state].
    Duplicate, non-string, or non-tensor entries are rejected as ``checkpoint_invalid``.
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
    "pae_head": {"proj": "projection"},
    "pde_head": {"proj": "projection"},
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
    r"""Translate the interleaved SE(3) module list into canonical transformer blocks and output."""
    marker_index = None
    for index in range(len(parts) - 2):
        if parts[index] == "se3" and parts[index + 1] == "graph_modules" and parts[index + 2].isdigit():
            marker_index = index
            break
    if marker_index is None:
        return None
    module_index = int(parts[marker_index + 2])
    remainder = parts[marker_index + 3 :]
    prefix = parts[:marker_index]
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


def _translate_rosettafoldaa_leaf_names(key: str) -> str:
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
        if index + 1 < len(parts) and parts[index] in {"torsion_head", "sidechain_predictor"}:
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
                "triangle_multiplication_outgoing",
                "triangle_multiplication_incoming",
                "triangle_outgoing",
                "triangle_incoming",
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


def convert_rosettafoldaa_state_dict_key(key: str) -> str:
    r"""
    Translate one released checkpoint tensor name to the public model module tree.

    Args:
        key: Parameter or buffer key from a source RoseTTAFold All-Atom checkpoint.

    Returns:
        Corresponding native OFoldX state-dictionary key with wrapper prefixes removed.
    """
    return _translate_rosettafoldaa_leaf_names(_map_old_rosettafoldaa_key(_strip_key_prefix(key)))


def _convert_rows(tensor: Tensor, vocabulary: Sequence[str | None]) -> Tensor:
    r"""Regenerate checkpoint rows indexed by ``vocabulary`` onto the canonical 72 classes."""
    (converted,) = canonical_word_embeddings(
        tensor, vocabulary=_non_none_vocabulary(vocabulary), aliases=_SOURCE_ALIASES, dim=0
    )
    return converted.contiguous()


def _convert_linear_blocks(weight: Tensor, blocks: Sequence[tuple[int, int, Sequence[str | None]]]) -> Tensor:
    r"""Regenerate token-vocabulary input columns of one linear layer onto canonical classes."""
    pieces: list[Tensor] = []
    cursor = 0
    for start, width, vocabulary in blocks:
        if start > cursor:
            pieces.append(weight[..., cursor:start])
        if width > 0:
            (block,) = canonical_word_embeddings(
                weight[..., start : start + width],
                vocabulary=_non_none_vocabulary(vocabulary),
                aliases=_SOURCE_ALIASES,
                dim=-1,
            )
            pieces.append(block)
        cursor = start + width
    pieces.append(weight[..., cursor:])
    return torch.cat(pieces, dim=-1).contiguous()


_TOKEN_ELEMENT_ROWS = slice(33, 80)


def _strip_key_prefix(key: str) -> str:
    r"""Remove distributed and wrapper prefixes before translating a source key."""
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


def _token_table_targets(source_key: str) -> tuple[str, str] | None:
    r"""Return token and element embedding targets for a split source token table."""
    if source_key == "latent_emb.emb_q.weight":
        return (
            "input_embeddings.latent_msa_query_embedding",
            "input_embeddings.latent_msa_query_element_embedding",
        )
    if source_key == "latent_emb.emb_left.weight":
        return (
            "input_embeddings.pair_left_embedding",
            "input_embeddings.pair_left_element_embedding",
        )
    if source_key == "latent_emb.emb_right.weight":
        return (
            "input_embeddings.pair_right_embedding",
            "input_embeddings.pair_right_element_embedding",
        )
    if source_key == "latent_emb.emb_state.weight":
        return (
            "input_embeddings.state_embedding",
            "input_embeddings.state_element_embedding",
        )
    if source_key == "full_emb.emb_q.weight":
        return (
            "input_embeddings.extra_msa_query_embedding",
            "input_embeddings.extra_msa_query_element_embedding",
        )
    return None


def _translate_source_tensor(source_key: str, value: Tensor) -> list[tuple[str, Tensor]]:
    r"""Translate one released checkpoint tensor into one or more canonical OFoldX tensors."""
    normalized = _strip_key_prefix(source_key)
    target = convert_rosettafoldaa_state_dict_key(source_key)
    if not target:
        return []
    token_targets = _token_table_targets(normalized)
    if token_targets is not None:
        token_target, element_target = token_targets
        if value.ndim < 1 or value.shape[0] != len(_SOURCE_TOKENS):
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item=normalized),
                expected_shape_first=len(_SOURCE_TOKENS),
                actual_shape=tuple(value.shape),
            )
        token_rows = _convert_rows(value, _SOURCE_TOKENS)
        element_rows = value[_TOKEN_ELEMENT_ROWS].contiguous()
        return [
            (token_target + ".weight", token_rows),
            (element_target + ".weight", element_rows),
        ]
    if normalized == "latent_emb.emb.weight":
        if value.ndim != 2 or value.shape[-1] < 2 * len(_SOURCE_TOKENS) + 4:
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item=normalized),
                expected_shape_width=2 * len(_SOURCE_TOKENS) + 4,
                actual_shape=tuple(value.shape),
            )
        token_weight = _convert_linear_blocks(
            value,
            (
                (0, len(_SOURCE_TOKENS), _SOURCE_TOKENS),
                (len(_SOURCE_TOKENS), len(_SOURCE_TOKENS), _SOURCE_TOKENS),
            ),
        )
        element_start = 33 + len(_SOURCE_TOKENS)
        element_weight = torch.cat(
            (value[:, 33 : 33 + 47], value[:, element_start : element_start + 47]), dim=-1
        ).contiguous()
        return [
            ("input_embeddings.latent_msa_projection.weight", token_weight),
            ("input_embeddings.latent_msa_element_projection.weight", element_weight),
        ]
    if normalized == "full_emb.emb.weight":
        if value.ndim != 2 or value.shape[-1] < len(_SOURCE_TOKENS) + 3:
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item=normalized),
                expected_shape_width=len(_SOURCE_TOKENS) + 3,
                actual_shape=tuple(value.shape),
            )
        token_weight = torch.cat(
            (
                canonical_word_embeddings(
                    value[:, : len(_SOURCE_TOKENS)],
                    vocabulary=_non_none_vocabulary(_SOURCE_TOKENS),
                    aliases=_SOURCE_ALIASES,
                    dim=-1,
                )[0],
                value[:, len(_SOURCE_TOKENS) :],
            ),
            dim=-1,
        ).contiguous()
        element_weight = value[:, 33 : 33 + 47].contiguous()
        return [
            ("input_embeddings.extra_msa_projection.weight", token_weight),
            ("input_embeddings.extra_msa_element_projection.weight", element_weight),
        ]
    if target in {
        "masked_token_head.projection.weight",
        "masked_token_head.projection.bias",
    }:
        return [(target, _convert_rows(value, _SOURCE_TOKENS))]
    if target == "template_embedding.template_pair_stack.single_projection.weight":
        if value.ndim != 2 or value.shape[-1] != 80:
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item=normalized),
                expected_shape_width=80,
                actual_shape=tuple(value.shape),
            )
        converted = _convert_linear_blocks(value, ((0, len(_SOURCE_T1D_TOKENS), _SOURCE_T1D_TOKENS),))
        return [(target, converted)]
    if target == "template_embedding.template_1d_projection.weight":
        if value.ndim != 2 or value.shape[-1] < 80:
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item=normalized),
                expected_shape_width=80,
                actual_shape=tuple(value.shape),
            )
        converted = torch.cat(
            (
                canonical_word_embeddings(
                    value[:, : len(_SOURCE_T1D_TOKENS)],
                    vocabulary=_non_none_vocabulary(_SOURCE_T1D_TOKENS),
                    aliases=_SOURCE_ALIASES,
                    dim=-1,
                )[0],
                value[:, len(_SOURCE_T1D_TOKENS) :],
            ),
            dim=-1,
        ).contiguous()
        return [(target, converted)]
    if target == "template_embedding.template_pair_projection.weight":
        if value.ndim != 2 or value.shape[-1] < 68 + 2 * 80:
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item=normalized),
                expected_shape_width=68 + 2 * 80,
                actual_shape=tuple(value.shape),
            )
        plane = 68
        left = value[:, plane : plane + 80]
        right = value[:, plane + 80 : plane + 160]
        converted_left = torch.cat(
            (
                canonical_word_embeddings(
                    left[:, : len(_SOURCE_T1D_TOKENS)],
                    vocabulary=_non_none_vocabulary(_SOURCE_T1D_TOKENS),
                    aliases=_SOURCE_ALIASES,
                    dim=-1,
                )[0],
                left[:, len(_SOURCE_T1D_TOKENS) :],
            ),
            dim=-1,
        )
        converted_right = torch.cat(
            (
                canonical_word_embeddings(
                    right[:, : len(_SOURCE_T1D_TOKENS)],
                    vocabulary=_non_none_vocabulary(_SOURCE_T1D_TOKENS),
                    aliases=_SOURCE_ALIASES,
                    dim=-1,
                )[0],
                right[:, len(_SOURCE_T1D_TOKENS) :],
            ),
            dim=-1,
        )
        converted = torch.cat((value[:, :plane], converted_left, converted_right), dim=-1).contiguous()
        return [(target, converted)]
    return [(target, value)]


def _map_prefixed_child(key: str, prefix: str, renames: Mapping[str, str]) -> str:
    r"""Rename the direct child following ``prefix`` when it is listed in ``renames``."""
    remainder = key[len(prefix) :]
    child, separator, rest = remainder.partition(".")
    renamed = renames.get(child)
    if renamed is None:
        return prefix + remainder
    return prefix + renamed + (separator + rest if separator else "")


def _convert_layer_key(key: str) -> str:
    r"""Translate one child key inside a repeated MSA/pair/structure layer."""
    if key.startswith("pos."):
        return _map_prefixed_child(
            "relative_position_embedding." + key[len("pos.") :],
            "relative_position_embedding.",
            _RELATIVE_POSITION_CHILD_RENAMES,
        )
    if key.startswith("msa2msa."):
        return _map_prefixed_child(
            "msa_update." + key[len("msa2msa.") :],
            "msa_update.",
            _MSA_UPDATE_CHILD_RENAMES,
        )
    if key.startswith("msa2pair."):
        return _map_prefixed_child(
            "msa_to_pair." + key[len("msa2pair.") :],
            "msa_to_pair.",
            _MSA_TO_PAIR_CHILD_RENAMES,
        )
    if key.startswith("pair2pair."):
        return _map_prefixed_child(
            "pair_update." + key[len("pair2pair.") :],
            "pair_update.",
            _PAIR_UPDATE_CHILD_RENAMES,
        )
    if key.startswith("str2str."):
        return _map_prefixed_child(
            "structure_update." + key[len("str2str.") :],
            "structure_update.",
            _STRUCTURE_UPDATE_CHILD_RENAMES,
        )
    return key


def _map_old_rosettafoldaa_key(key: str) -> str:
    r"""Translate one legacy checkpoint key into the canonical OFoldX module tree."""
    if key.startswith("latent_emb."):
        remainder = key[len("latent_emb.") :]
        for old, new in (
            ("emb_q.", "input_embeddings.latent_msa_query_embedding."),
            ("emb_left.", "input_embeddings.pair_left_embedding."),
            ("emb_right.", "input_embeddings.pair_right_embedding."),
            ("emb_state.", "input_embeddings.state_embedding."),
            ("emb.", "input_embeddings.latent_msa_projection."),
            ("pos.", "input_embeddings.relative_position_embedding."),
        ):
            if remainder.startswith(old):
                value = new + remainder[len(old) :]
                if old == "pos.":
                    return _map_prefixed_child(
                        value,
                        "input_embeddings.relative_position_embedding.",
                        _RELATIVE_POSITION_CHILD_RENAMES,
                    )
                return value
        return key
    if key.startswith("full_emb."):
        remainder = key[len("full_emb.") :]
        if remainder.startswith("emb_q."):
            return "input_embeddings.extra_msa_query_embedding." + remainder[len("emb_q.") :]
        if remainder.startswith("emb."):
            return "input_embeddings.extra_msa_projection." + remainder[len("emb.") :]
        return key
    if key.startswith("bond_emb.emb."):
        return "input_embeddings.bond_projection." + key[len("bond_emb.emb.") :]
    if key.startswith("templ_emb."):
        remainder = key[len("templ_emb.") :]
        if remainder.startswith("templ_stack.block."):
            index, _, child = remainder[len("templ_stack.block.") :].partition(".")
            if not index.isdigit():
                return key
            return _map_prefixed_child(
                f"template_embedding.template_pair_stack.blocks.{index}.{child}",
                f"template_embedding.template_pair_stack.blocks.{index}.",
                _PAIR_UPDATE_CHILD_RENAMES,
            )
        for old, new in (
            ("templ_stack.proj_t1d.", "template_embedding.template_pair_stack.single_projection."),
            ("templ_stack.norm.", "template_embedding.template_pair_stack.output_norm."),
            ("emb_t1d.", "template_embedding.template_1d_projection."),
            ("proj_t1d.", "template_embedding.single_projection."),
            ("attn_tor.", "template_embedding.state_attention."),
            ("attn.", "template_embedding.pair_attention."),
            ("emb.", "template_embedding.template_pair_projection."),
        ):
            if remainder.startswith(old):
                return new + remainder[len(old) :]
        return key
    if key.startswith("recycle."):
        return _map_prefixed_child(
            key.replace("recycle.", "recycling.", 1),
            "recycling.",
            _RECYCLING_CHILD_RENAMES,
        )
    if key.startswith("simulator."):
        remainder = key[len("simulator.") :]
        match = re.match(r"extra_block\.(\d+)\.(.*)", remainder)
        if match:
            index, child = match.groups()
            return f"trunk.extra_blocks.{index}." + _convert_layer_key(child)
        match = re.match(r"main_block\.(\d+)\.(.*)", remainder)
        if match:
            index, child = match.groups()
            return f"trunk.main_blocks.{index}." + _convert_layer_key(child)
        if remainder.startswith("str_refiner."):
            return _map_prefixed_child(
                "trunk.refiner." + remainder[len("str_refiner.") :],
                "trunk.refiner.",
                _STRUCTURE_UPDATE_CHILD_RENAMES,
            )
        return key
    if key.startswith("c6d_pred."):
        return "distogram_head." + key[len("c6d_pred.") :]
    if key.startswith("aa_pred."):
        return "masked_token_head." + key[len("aa_pred.") :]
    if key.startswith("lddt_pred."):
        return "lddt_head." + key[len("lddt_pred.") :]
    if key.startswith("pae_pred."):
        return "pae_head." + key[len("pae_pred.") :]
    if key.startswith("pde_pred."):
        return "pde_head." + key[len("pde_pred.") :]
    if key.startswith("bind_pred."):
        return "binder_head." + key[len("bind_pred.") :]
    return key


def main(argv: Sequence[str] | None = None) -> None:
    r"""Run RoseTTAFold All-Atom checkpoint conversion from the command line."""
    config = RosettaFoldAAConvertConfig()
    config.parse(args=argv)
    if not config.checkpoint_path or not config.output_dir:
        raise ValueError("Both --checkpoint_path and --output_dir are required")
    convert_rosettafoldaa_checkpoint(
        config.checkpoint_path,
        config.output_dir,
        repo_id=config.repo_id,
        push_to_hub=config.push_to_hub,
        token=config.token,
        private=config.private,
    )


if __name__ == "__main__":
    main()
