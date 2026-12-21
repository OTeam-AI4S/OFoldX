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

r"""Checkpoint conversion for RFdiffusion All-Atom."""

from __future__ import annotations

import pickle
import types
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
    save_repository,
)
from .config import (
    RFDIFFUSIONAA_EMBEDDING_TOKEN_CLASSES,
    RFDIFFUSIONAA_SEQUENCE_TOKEN_CLASSES,
    RfDiffusionAAConfig,
)
from .model import RfDiffusionAAModel
from .pipeline import RfDiffusionAAPipeline
from .processor import RfDiffusionAAProcessor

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

_SOURCE_SEQUENCE_WIDTH = 33

_SOURCE_ELEMENT_WIDTH = 47

_SOURCE_ALIASES: dict[str, str] = {"OTHER": "X"}

_SOURCE_T1D_TOKENS: tuple[str | None, ...] = (*_SOURCE_TOKENS[:21], *_SOURCE_TOKENS[22:])

_SOURCE_T1D_TOKEN_WIDTH = 79

_SOURCE_T1D_WIDTH = 80

_CANONICAL_T1D_WIDTH = len(TOKENS) + 1

_SOURCE_T1D_ELEMENT_START = 32

_SOURCE_T1D_ELEMENT_STOP = 79

_STATE_KEYS = ("model_state_dict", "final_state_dict", "state_dict", "model")

_MODEL_CONFIG_KEY_ALIASES = {
    "SE3_param": "se3",
    "se3_param": "se3",
    "SE3_param_full": "se3",
    "SE3_ref_param": "refiner_se3",
    "se3_ref_param": "refiner_se3",
    "SE3_param_topk": "refiner_se3",
    "n_extra_block": "num_extra_blocks",
    "n_main_block": "num_main_blocks",
    "n_ref_block": "num_refinement_blocks",
    "d_msa": "msa_size",
    "d_msa_full": "extra_msa_size",
    "d_pair": "pair_size",
    "d_templ": "template_size",
    "n_head_msa": "num_msa_attention_heads",
    "n_head_pair": "num_pair_attention_heads",
    "n_head_templ": "num_template_attention_heads",
    "d_hidden": "hidden_size",
    "d_hidden_templ": "template_hidden_size",
    "p_drop": "dropout",
    "lj_lin": "lennard_jones_linear",
    "use_chiral_l1": "use_chiral_gradients",
    "use_lj_l1": "use_lennard_jones_gradients",
    "refiner_topk": "refinement_top_k",
    "symmsub_k": "symmetry_subsample_k",
    "sym_method": "symmetry_method",
    "main_block": "main_repeat_block",
    "copy_main_block_template": "copy_main_repeat_template",
    "tscale": "translation_scale",
}

_SE3_CONFIG_KEY_ALIASES = {
    "num_layers": "num_blocks",
    "num_channels": "hidden_size",
    "n_heads": "num_attention_heads",
    "num_heads": "num_attention_heads",
    "div": "channel_reduction_factor",
    "channel_divisor": "channel_reduction_factor",
    "l0_in_features": "input_scalar_size",
    "l0_out_features": "output_scalar_size",
    "l1_in_features": "input_vector_size",
    "l1_out_features": "output_vector_size",
    "num_edge_features": "edge_size",
}

_PREPROCESS_CONFIG_KEY_ALIASES = {
    "additional_dt1d": "additional_template_single_channels",
}

_DIFFUSER_CONFIG_KEY_ALIASES = {
    "T": "num_timesteps",
    "b_0": "beta_initial",
    "b_T": "beta_final",
    "so3_schedule_type": "rotation_schedule_type",
    "aa_decode_steps": "amino_acid_decode_steps",
    "crd_scale": "coordinate_scale",
    "partial_T": "partial_t",
    "schedule_type": "translation_schedule_type",
    "min_b": "min_rotation_beta",
    "max_b": "max_rotation_beta",
    "min_sigma": "min_rotation_sigma",
    "max_sigma": "max_rotation_sigma",
}

_SEQDIFFUSER_CONFIG_KEY_ALIASES = {
    "T": "num_timesteps",
    "s_b0": "beta_initial",
    "s_bT": "beta_final",
    "schedule_type": "schedule_type",
    "loss_type": "loss_type",
    "seqdiff": "seqdiff",
}

_TOP_LEVEL_STATE_NAMES = {
    "latent_emb": "msa_embeddings",
    "full_emb": "extra_msa_embeddings",
    "bond_emb": "bond_embeddings",
    "templ_emb": "template_embeddings",
    "recycle": "recycling",
    "simulator": "trunk",
    "c6d_pred": "distogram_head",
    "aa_pred": "sequence_head",
    "lddt_pred": "plddt_head",
    "pae_pred": "pae_head",
    "pde_pred": "pde_head",
    "bind_pred": "binder_head",
}

_POSITIONAL_ATTRIBUTE_NAMES = {
    "emb_res": "residue_embedding",
    "emb_atom": "atom_embedding",
    "emb_chain": "chain_embedding",
}

_MSA_EMBEDDING_ATTRIBUTE_NAMES = {
    "emb": "msa_projection",
    "emb_q": "query_embedding",
    "emb_left": "pair_left_embedding",
    "emb_right": "pair_right_embedding",
    "emb_state": "state_embedding",
}

_EXTRA_MSA_EMBEDDING_ATTRIBUTE_NAMES = {"emb": "msa_projection", "emb_q": "query_embedding"}

_BOND_EMBEDDING_ATTRIBUTE_NAMES = {"emb": "projection"}

_TEMPLATE_EMBEDDING_ATTRIBUTE_NAMES = {
    "emb": "template_projection",
    "attn": "pair_attention",
    "emb_t1d": "single_input_projection",
    "proj_t1d": "single_output_projection",
    "attn_tor": "single_attention",
}

_TEMPLATE_PAIR_STACK_ATTRIBUTE_NAMES = {
    "proj_t1d": "single_projection",
    "block": "blocks",
    "norm": "output_norm",
}

_MSA_UPDATE_ATTRIBUTE_NAMES = {
    "norm_pair": "pair_norm",
    "emb_rbf": "radial_projection",
    "norm_state": "state_norm",
    "proj_state": "state_projection",
    "drop_row": "row_dropout",
    "row_attn": "row_attention",
    "col_attn": "column_attention",
    "ff": "transition",
}

_OUTER_PRODUCT_ATTRIBUTE_NAMES = {
    "norm": "input_norm",
    "proj_left": "left_projection",
    "proj_right": "right_projection",
    "proj_out": "output_projection",
}

_PAIR_UPDATE_ATTRIBUTE_NAMES = {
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

_STRUCTURE_UPDATE_ATTRIBUTE_NAMES = {
    "norm_msa": "msa_norm",
    "norm_pair": "pair_norm",
    "norm_state": "state_norm",
    "embed_node": "node_projection",
    "ff_node": "node_transition",
    "norm_node": "node_norm",
    "embed_edge": "edge_projection",
    "ff_edge": "edge_transition",
    "norm_edge": "edge_norm",
    "se3": "se3_transformer",
    "sc_predictor": "torsion_head",
}

_RECYCLING_ATTRIBUTE_NAMES = {
    "proj_dist": "distance_projection",
    "norm_pair": "pair_norm",
    "norm_msa": "msa_norm",
    "proj_sctors": "torsion_projection",
    "norm_state": "state_norm",
}


class RfDiffusionAAConvertConfig(ConvertConfig):
    r"""CLI configuration for converting an RFdiffusion All-Atom checkpoint into an OFoldX repository."""


def convert_rfdiffusionaa_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    config: RfDiffusionAAConfig | None = None,
    repo_id: str | None = None,
    push_to_hub: bool | None = None,
    token: str | None = None,
    private: bool = False,
) -> None:
    r"""
    Convert an RFdiffusion All-Atom checkpoint and write an OFoldX repository.

    Args:
        checkpoint_path: Path to the RFdiffusion All-Atom checkpoint (``RFD_AA`` weights).
        output_dir: Path to the local output repository.
        config: Optional architecture override; defaults to the configuration recovered from the checkpoint
            metadata or the RFdiffusion All-Atom defaults.
        repo_id: Optional Hub repository to upload after writing locally.
        push_to_hub: Whether to upload to ``repo_id``. Defaults to uploading whenever ``repo_id`` is given.
        token: Optional Hugging Face token.
        private: Whether a newly created Hub repository is private.
    """
    model = convert_rfdiffusionaa_model(checkpoint_path, config=config)
    pipeline = RfDiffusionAAPipeline(
        model=model,
        processor=RfDiffusionAAProcessor.from_model(model),
    )
    save_repository(
        pipeline,
        output_dir,
        repo_id=repo_id,
        push_to_hub=push_to_hub,
        token=token,
        private=private,
    )


def convert_rfdiffusionaa_model(
    checkpoint_path: str | PathLike[str],
    *,
    config: RfDiffusionAAConfig | None = None,
) -> RfDiffusionAAModel:
    r"""
    Convert an RFdiffusion All-Atom checkpoint and return the loaded model.

    Args:
        checkpoint_path: Path to the RFdiffusion All-Atom checkpoint.
        config: Optional architecture override; defaults to the architecture stored in the checkpoint
            metadata when available and the RFdiffusion All-Atom defaults otherwise.

    Returns:
        The model with strictly loaded weights in evaluation mode.
    """
    checkpoint = load_rfdiffusionaa_checkpoint(checkpoint_path)
    resolved_config = rfdiffusionaa_config_from_checkpoint(checkpoint) if config is None else config
    reference_state = _reference_state_from_checkpoint(checkpoint)
    with torch.device("meta"):
        model = RfDiffusionAAModel(resolved_config)
    translated = translate_rfdiffusionaa_state(model, reference_state)
    model.load_state_dict(translated, strict=True, assign=True)
    model.eval()
    return model


def translate_rfdiffusionaa_state(
    model: RfDiffusionAAModel,
    reference_state: Mapping[str, Tensor],
) -> dict[str, Tensor]:
    r"""
    Translate the source RFdiffusion All-Atom state and check that every source tensor participates.

    Source RFD_AA keys are translated from the source module hierarchy into the canonical OFoldX module tree,
    then token-dependent embedding axes are regenerated onto the 72 canonical classes with all 47 element
    token rows preserved in combined embeddings and companion element projections, while the sequence head is
    regenerated to the canonical 72 sequence classes. Every
    model key must be present and every source tensor must be consumed.

    Raises:
        InvalidRequestError: ``checkpoint_invalid`` for any missing or unexpected source key.
    """
    translated: dict[str, Tensor] = {}
    for source_key, value in reference_state.items():
        key = convert_rfdiffusionaa_state_dict_key(source_key)
        if key in translated:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=key))
        translated[key] = value
    _expand_token_axes(
        translated, target_t1d=model.template_embeddings.template_pair_stack.single_projection.in_features
    )
    target_keys = tuple(model.state_dict())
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
    return {key: translated[key] for key in target_keys}


def load_rfdiffusionaa_checkpoint(
    checkpoint_path: str | PathLike[str],
    *,
    map_location: str | torch.device = "cpu",
) -> dict[str, object]:
    r"""Load one RFdiffusion All-Atom checkpoint with PyTorch's restricted loader."""
    path = Path(checkpoint_path).expanduser()
    pickle_module = types.SimpleNamespace(
        __name__="pickle",
        Unpickler=_CheckpointUnpickler,
        load=pickle.load,
        UnpicklingError=pickle.UnpicklingError,
    )
    value = torch.load(
        path,
        map_location=map_location,
        weights_only=False,
        mmap=True,
        pickle_module=pickle_module,
    )
    if not isinstance(value, Mapping):
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="checkpoint"))
    return dict(value)


def load_reference_state(checkpoint_path: str | PathLike[str]) -> dict[str, Tensor]:
    r"""Load an RFdiffusion All-Atom tensor state and unwrap its training-wrapper container."""
    return _reference_state_from_checkpoint(load_rfdiffusionaa_checkpoint(checkpoint_path))


def rfdiffusionaa_config_from_checkpoint(checkpoint: Mapping[str, object]) -> RfDiffusionAAConfig:
    r"""
    Recover the released RFdiffusion All-Atom configuration from checkpoint metadata.

    ``model``, ``diffuser``, ``seq_diffuser`` and ``preprocess`` sections are routed to their
    canonical configuration graphs with source-key translation kept at the checkpoint boundary.
    Legacy preprocessing widths (``d_t1d=22``/``d_t2d=44``) are not model template widths and
    do not override the canonical 73/68 template widths; explicit source template widths
    80/68 recover to 73/68. Unknown metadata keys are ignored and the recovered graph is
    validated.
    """
    defaults = RfDiffusionAAConfig()
    metadata: Mapping[object, object] | None = None
    for metadata_key in ("conf", "config_dict", "config"):
        candidate = checkpoint.get(metadata_key)
        if isinstance(candidate, Mapping):
            metadata = candidate
            break
    if metadata is None:
        return defaults

    model_values = metadata.get("model")
    if not isinstance(model_values, Mapping):
        model_values = metadata.get("denoiser")
    diffuser_values = metadata.get("diffuser")
    seq_diffuser_values = metadata.get("seq_diffuser")
    preprocess_values = metadata.get("preprocess")

    model_update: dict[str, object] = {}
    if isinstance(model_values, Mapping):
        model_update = _normalize_section(model_values, defaults.model, _MODEL_CONFIG_KEY_ALIASES)
        for name, value in model_values.items():
            if str(name) == "additional_dt1d":
                model_update.setdefault("__additional_template_single_channels__", value)
        if "se3" in model_update and isinstance(model_update["se3"], Mapping):
            model_update["se3"] = _normalize_section(model_update["se3"], defaults.model.se3, _SE3_CONFIG_KEY_ALIASES)
        if "refiner_se3" in model_update and isinstance(model_update["refiner_se3"], Mapping):
            model_update["refiner_se3"] = _normalize_section(
                model_update["refiner_se3"], defaults.model.refiner_se3, _SE3_CONFIG_KEY_ALIASES
            )
    diffuser_update: dict[str, object] = {}
    if isinstance(diffuser_values, Mapping):
        diffuser_update = _normalize_section(diffuser_values, defaults.diffuser, _DIFFUSER_CONFIG_KEY_ALIASES)
    seq_update: dict[str, object] = {}
    if isinstance(seq_diffuser_values, Mapping):
        seq_update = _normalize_section(seq_diffuser_values, defaults.seq_diffuser, _SEQDIFFUSER_CONFIG_KEY_ALIASES)
    preprocess_update: dict[str, object] = {}
    if isinstance(preprocess_values, Mapping):
        preprocess_update = _normalize_section(preprocess_values, defaults.preprocess, _PREPROCESS_CONFIG_KEY_ALIASES)
        for name in ("d_t1d", "d_t2d"):
            if name not in preprocess_values:
                continue
            value = preprocess_values[name]
            if name == "d_t1d":
                allowed = {22, _CANONICAL_T1D_WIDTH, _SOURCE_T1D_WIDTH}
                try:
                    parsed = int(value)
                except (TypeError, ValueError):
                    parsed = -1
                if parsed not in allowed:
                    fail(
                        "checkpoint_invalid",
                        SourceRef("checkpoint", 0, item="preprocess.d_t1d"),
                        actual=value,
                    )
                recovered = _template_channel_value(parsed, canonical=_CANONICAL_T1D_WIDTH, source=_SOURCE_T1D_WIDTH)
                if recovered is not None:
                    preprocess_update["template_single_channels"] = recovered
            else:
                allowed = {44, 68}
                try:
                    parsed = int(value)
                except (TypeError, ValueError):
                    parsed = -1
                if parsed not in allowed:
                    fail(
                        "checkpoint_invalid",
                        SourceRef("checkpoint", 0, item="preprocess.d_t2d"),
                        actual=value,
                    )
                recovered = _template_channel_value(parsed, canonical=68, source=68)
                if recovered is not None:
                    preprocess_update["template_pair_channels"] = recovered
    if isinstance(model_values, Mapping):
        for name, canonical, source in (
            ("d_t1d", _CANONICAL_T1D_WIDTH, _SOURCE_T1D_WIDTH),
            ("d_t2d", 68, 68),
        ):
            if name not in model_values:
                continue
            value = model_values[name]
            try:
                parsed = int(value)
            except (TypeError, ValueError):
                parsed = -1
            if parsed not in {canonical, source}:
                fail(
                    "checkpoint_invalid",
                    SourceRef("checkpoint", 0, item=f"model.{name}"),
                    actual=value,
                )
            recovered = _template_channel_value(parsed, canonical=canonical, source=source)
            if recovered is not None:
                preprocess_update.setdefault(
                    "template_single_channels" if name == "d_t1d" else "template_pair_channels",
                    recovered,
                )
    additional = model_update.pop("__additional_template_single_channels__", None)
    if additional is not None:
        preprocess_update.setdefault("additional_template_single_channels", _coerce_metadata_value(0, additional))
    if not (model_update or diffuser_update or seq_update or preprocess_update):
        return defaults
    config = RfDiffusionAAConfig(
        {
            "model": {**dict(defaults.model), **model_update},
            "diffuser": {**dict(defaults.diffuser), **diffuser_update},
            "seq_diffuser": {**dict(defaults.seq_diffuser), **seq_update},
            "preprocess": {**dict(defaults.preprocess), **preprocess_update},
        }
    )
    config.validate()
    return config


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
    "plddt_head": {
        "norm": "input_norm",
        "linear_1": "input_projection",
        "linear_2": "hidden_projection",
        "proj": "projection",
    },
    "sequence_head": {"proj": "projection"},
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


def convert_rfdiffusionaa_state_dict_key(key: str) -> str:
    r"""
    Translate one source checkpoint tensor name to the public model module tree.

    Args:
        key: Parameter or buffer key from a source RFdiffusion All-Atom checkpoint.

    Returns:
        Corresponding native OFoldX state-dictionary key.
    """
    key = key.removeprefix("module.")
    for prefix in ("model_state_dict.", "state_dict.", "model."):
        if key.startswith(prefix):
            key = key[len(prefix) :]
            break
    return _translate_leaf_names(_translate_state_key(key))


def _replace_attribute_name(path: str, names: Mapping[str, str]) -> str:
    r"""Rename the first attribute path segment while preserving nested module names."""
    head, separator, rest = path.partition(".")
    mapped = names.get(head, head)
    return mapped + (separator + rest if separator else "")


def _replace_positional_attribute(path: str) -> str:
    r"""Rename a positional-embedding attribute path."""
    return _replace_attribute_name(path, _POSITIONAL_ATTRIBUTE_NAMES)


def _replace_indexed_attribute(path: str, names: Mapping[str, str]) -> str:
    r"""Rename the attribute following a numeric module-list index."""
    index, separator, rest = path.partition(".")
    if not separator:
        return path
    return index + separator + _replace_attribute_name(rest, names)


def _replace_block_attribute(path: str) -> str:
    r"""Rename a repeated encoder-block attribute path and recurse into its child modules."""
    head, separator, rest = path.partition(".")
    if head == "pos":
        return "relative_position_embedding" + (separator + _replace_positional_attribute(rest) if separator else "")
    if head == "msa2msa":
        return "msa_update" + (
            separator + _replace_attribute_name(rest, _MSA_UPDATE_ATTRIBUTE_NAMES) if separator else ""
        )
    if head == "msa2pair":
        return "msa_to_pair" + (
            separator + _replace_attribute_name(rest, _OUTER_PRODUCT_ATTRIBUTE_NAMES) if separator else ""
        )
    if head == "pair2pair":
        return "pair_update" + (
            separator + _replace_attribute_name(rest, _PAIR_UPDATE_ATTRIBUTE_NAMES) if separator else ""
        )
    if head == "str2str":
        return "structure_update" + (
            separator + _replace_attribute_name(rest, _STRUCTURE_UPDATE_ATTRIBUTE_NAMES) if separator else ""
        )
    return path


def _replace_template_pair_stack_attribute(path: str) -> str:
    r"""Rename a template pair-stack attribute path."""
    head, separator, rest = path.partition(".")
    if head == "block":
        return "blocks" + (
            separator + _replace_indexed_attribute(rest, _PAIR_UPDATE_ATTRIBUTE_NAMES) if separator else ""
        )
    if head == "norm":
        return "output_norm" + (separator + rest if separator else "")
    if head == "proj_t1d":
        return "single_projection" + (separator + rest if separator else "")
    return path


def _replace_trunk_attribute(path: str) -> str:
    r"""Rename an encoder/trunk attribute path."""
    head, separator, rest = path.partition(".")
    if head == "extra_block":
        return "extra_blocks" + (separator + _replace_block_index(rest) if separator else "")
    if head == "main_block":
        return "main_blocks" + (separator + _replace_block_index(rest) if separator else "")
    if head == "str_refiner":
        return "refiner" + (
            separator + _replace_attribute_name(rest, _STRUCTURE_UPDATE_ATTRIBUTE_NAMES) if separator else ""
        )
    return path


def _replace_block_index(path: str) -> str:
    r"""Rename the block attribute following a numeric extra/main block index."""
    index, separator, rest = path.partition(".")
    if not separator:
        return path
    return index + separator + _replace_block_attribute(rest)


def _replace_template_embedding_attribute(path: str) -> str:
    r"""Rename a template embedder attribute path."""
    head, separator, rest = path.partition(".")
    if head == "templ_stack":
        return "template_pair_stack" + (separator + _replace_template_pair_stack_attribute(rest) if separator else "")
    mapped = _TEMPLATE_EMBEDDING_ATTRIBUTE_NAMES.get(head, head)
    return mapped + (separator + rest if separator else "")


def _replace_msa_embedding_attribute(path: str) -> str:
    r"""Rename an MSA/pair/state input-embedding attribute path."""
    head, separator, rest = path.partition(".")
    if head == "pos":
        return "relative_position_embedding" + (separator + _replace_positional_attribute(rest) if separator else "")
    mapped = _MSA_EMBEDDING_ATTRIBUTE_NAMES.get(head, head)
    return mapped + (separator + rest if separator else "")


def _translate_state_key(key: str) -> str:
    r"""Translate one source checkpoint state key to the canonical OFoldX model module tree."""
    head, separator, rest = key.partition(".")
    top_level = _TOP_LEVEL_STATE_NAMES.get(head, head)
    if not separator:
        return top_level
    if head == "latent_emb":
        rest = _replace_msa_embedding_attribute(rest)
    elif head == "full_emb":
        rest = _replace_attribute_name(rest, _EXTRA_MSA_EMBEDDING_ATTRIBUTE_NAMES)
    elif head == "bond_emb":
        rest = _replace_attribute_name(rest, _BOND_EMBEDDING_ATTRIBUTE_NAMES)
    elif head == "templ_emb":
        rest = _replace_template_embedding_attribute(rest)
    elif head == "recycle":
        rest = _replace_attribute_name(rest, _RECYCLING_ATTRIBUTE_NAMES)
    elif head == "simulator":
        rest = _replace_trunk_attribute(rest)
    return f"{top_level}.{rest}"


def _convert_rows(
    tensor: Tensor,
    vocabulary: Sequence[str | None],
    *,
    target_rows: int | None = None,
) -> Tensor:
    r"""Regenerate checkpoint token rows onto canonical sequence plus element classes."""
    if tensor.shape[0] == (RFDIFFUSIONAA_EMBEDDING_TOKEN_CLASSES if target_rows is None else target_rows):
        return tensor.contiguous()
    if tensor.shape[0] == _SOURCE_TOKENS.__len__():
        sequence_rows = tensor[:_SOURCE_SEQUENCE_WIDTH]
        element_rows = tensor[_SOURCE_SEQUENCE_WIDTH:]
        (converted_sequence,) = canonical_word_embeddings(
            sequence_rows,
            vocabulary=cast(Sequence[str], vocabulary[:_SOURCE_SEQUENCE_WIDTH]),
            aliases=_SOURCE_ALIASES,
            dim=0,  # type: ignore
        )
        converted = torch.cat((converted_sequence, element_rows), dim=0)
        return converted.contiguous()
    (converted,) = canonical_word_embeddings(
        tensor,
        vocabulary=cast(Sequence[str], vocabulary),
        aliases=_SOURCE_ALIASES,
        dim=0,  # type: ignore
    )
    return converted.contiguous()


def _convert_sequence_rows(tensor: Tensor) -> Tensor:
    r"""Regenerate sequence-head rows onto the 72 canonical sequence classes only."""
    if tensor.shape[0] == RFDIFFUSIONAA_SEQUENCE_TOKEN_CLASSES:
        return tensor.contiguous()
    if tensor.shape[0] == len(_SOURCE_TOKENS):
        sequence_rows = tensor[:_SOURCE_SEQUENCE_WIDTH]
        vocabulary = _SOURCE_TOKENS[:_SOURCE_SEQUENCE_WIDTH]
    else:
        sequence_rows = tensor
        vocabulary = _SOURCE_TOKENS[: tensor.shape[0]]
    (converted,) = canonical_word_embeddings(
        sequence_rows,
        vocabulary=cast(Sequence[str], vocabulary),
        aliases=_SOURCE_ALIASES,
        dim=0,  # type: ignore
    )
    return converted.contiguous()


def _convert_linear_blocks(weight: Tensor, blocks: Sequence[tuple[int, int, Sequence[str | None]]]) -> Tensor:
    r"""Regenerate token-vocabulary input columns of one linear layer onto canonical sequence classes."""
    pieces: list[Tensor] = []
    cursor = 0
    for start, width, vocabulary in blocks:
        if start > cursor:
            pieces.append(weight[..., cursor:start])
        (block,) = canonical_word_embeddings(
            weight[..., start : start + width],
            vocabulary=cast(Sequence[str], vocabulary),
            aliases=_SOURCE_ALIASES,
            dim=-1,  # type: ignore
        )
        pieces.append(block)
        cursor = start + width
    pieces.append(weight[..., cursor:])
    return torch.cat(pieces, dim=-1).contiguous()


def _expand_token_axes(state: dict[str, Tensor], *, target_t1d: int) -> None:
    r"""
    Map source token-dependent tensors onto canonical sequence plus 47 element classes.

    Combined token/element embedding tables gain 47 preserved element rows after the 72
    canonical sequence classes, while the sequence head stays on the canonical 72 classes.
    Linear token inputs keep their canonical sequence widths and factor source element columns
    into companion ``element_projection`` parameters. Non-token
    columns (confidence, structural flags, torsions) keep their place.
    """
    for key in (
        "msa_embeddings.query_embedding.weight",
        "msa_embeddings.pair_left_embedding.weight",
        "msa_embeddings.pair_right_embedding.weight",
        "msa_embeddings.state_embedding.weight",
        "extra_msa_embeddings.query_embedding.weight",
    ):
        if key in state and state[key].shape[0] != RFDIFFUSIONAA_EMBEDDING_TOKEN_CLASSES:
            state[key] = _convert_rows(state[key], _SOURCE_TOKENS)
    for key in ("sequence_head.projection.weight", "sequence_head.projection.bias"):
        if key in state and state[key].shape[0] != RFDIFFUSIONAA_SEQUENCE_TOKEN_CLASSES:
            state[key] = _convert_sequence_rows(state[key])

    msa_projection_key = "msa_embeddings.msa_projection.weight"
    if msa_projection_key in state:
        weight = state[msa_projection_key]
        if weight.ndim == 2 and weight.shape[-1] >= 2 * len(_SOURCE_TOKENS) + 4:
            element_weight = (
                weight[:, _SOURCE_SEQUENCE_WIDTH : _SOURCE_SEQUENCE_WIDTH + _SOURCE_ELEMENT_WIDTH]
                + weight[
                    :,
                    len(_SOURCE_TOKENS)
                    + _SOURCE_SEQUENCE_WIDTH : len(_SOURCE_TOKENS)
                    + _SOURCE_SEQUENCE_WIDTH
                    + _SOURCE_ELEMENT_WIDTH,
                ]
            )
            state["msa_embeddings.element_projection.weight"] = element_weight.contiguous()
            state[msa_projection_key] = _convert_linear_blocks(
                weight,
                (
                    (0, len(_SOURCE_TOKENS), _SOURCE_TOKENS),
                    (len(_SOURCE_TOKENS), len(_SOURCE_TOKENS), _SOURCE_TOKENS),
                ),
            )
    extra_projection_key = "extra_msa_embeddings.msa_projection.weight"
    if extra_projection_key in state:
        weight = state[extra_projection_key]
        if weight.ndim == 2 and weight.shape[-1] >= len(_SOURCE_TOKENS) + 3:
            state["extra_msa_embeddings.element_projection.weight"] = weight[
                :, _SOURCE_SEQUENCE_WIDTH : _SOURCE_SEQUENCE_WIDTH + _SOURCE_ELEMENT_WIDTH
            ].contiguous()
            state[extra_projection_key] = _convert_linear_blocks(weight, ((0, len(_SOURCE_TOKENS), _SOURCE_TOKENS),))

    proj_key = "template_embeddings.template_pair_stack.single_projection.weight"
    source_t1d = int(state[proj_key].shape[-1]) if proj_key in state and state[proj_key].ndim == 2 else int(target_t1d)
    legacy_t1d = source_t1d - int(target_t1d) == _SOURCE_T1D_WIDTH - _CANONICAL_T1D_WIDTH
    if proj_key in state and legacy_t1d:
        weight = state[proj_key]
        state["template_embeddings.template_pair_stack.element_projection.weight"] = weight[
            :, _SOURCE_T1D_ELEMENT_START:_SOURCE_T1D_ELEMENT_STOP
        ].contiguous()
        state[proj_key] = _convert_linear_blocks(weight, ((0, _SOURCE_T1D_TOKEN_WIDTH, _SOURCE_T1D_TOKENS),))
    emb_t1d_key = "template_embeddings.single_input_projection.weight"
    if emb_t1d_key in state and legacy_t1d:
        weight = state[emb_t1d_key]
        state["template_embeddings.single_element_projection.weight"] = weight[
            :, _SOURCE_T1D_ELEMENT_START:_SOURCE_T1D_ELEMENT_STOP
        ].contiguous()
        state[emb_t1d_key] = _convert_linear_blocks(weight, ((0, _SOURCE_T1D_TOKEN_WIDTH, _SOURCE_T1D_TOKENS),))
    emb_key = "template_embeddings.template_projection.weight"
    if emb_key in state and state[emb_key].ndim == 2 and legacy_t1d:
        weight = state[emb_key]
        pair_channels = weight.shape[-1] - 2 * source_t1d
        if pair_channels >= 0:
            left_element_start = pair_channels + _SOURCE_T1D_ELEMENT_START
            right_element_start = pair_channels + source_t1d + _SOURCE_T1D_ELEMENT_START
            state["template_embeddings.element_left_projection.weight"] = weight[
                :, left_element_start : left_element_start + _SOURCE_ELEMENT_WIDTH
            ].contiguous()
            state["template_embeddings.element_right_projection.weight"] = weight[
                :, right_element_start : right_element_start + _SOURCE_ELEMENT_WIDTH
            ].contiguous()
            state[emb_key] = _convert_linear_blocks(
                weight,
                (
                    (pair_channels, _SOURCE_T1D_TOKEN_WIDTH, _SOURCE_T1D_TOKENS),
                    (pair_channels + source_t1d, _SOURCE_T1D_TOKEN_WIDTH, _SOURCE_T1D_TOKENS),
                ),
            )


class _IgnoredCheckpointObject:
    r"""Stub for unavailable metadata classes while loading an RFdiffusion All-Atom checkpoint."""

    def __new__(cls, *args: Any, **kwargs: Any) -> _IgnoredCheckpointObject:
        return cast("_IgnoredCheckpointObject", super().__new__(cls))

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def __setstate__(self, state: Any) -> None:
        self._state = state


class _CheckpointUnpickler(pickle.Unpickler):
    r"""Unpickler that stubs unavailable metadata objects."""

    def find_class(self, module: str, name: str) -> Any:
        try:
            return super().find_class(module, name)
        except (ModuleNotFoundError, AttributeError):
            if module.split(".", 1)[0] in frozenset({"metrics", "mask_generator", "omegaconf"}):
                return type(name, (_IgnoredCheckpointObject,), {})
            raise


def _reference_state_from_checkpoint(checkpoint: Mapping[str, object]) -> dict[str, Tensor]:
    r"""Unwrap and validate the tensor state mapping from a loaded checkpoint."""
    state: object = None
    for wrapper_key in _STATE_KEYS:
        candidate = checkpoint.get(wrapper_key)
        if isinstance(candidate, Mapping):
            state = candidate
            break
    if state is None:
        # Some releases store the raw module state mapping directly at the top level.
        state = checkpoint
    mapping = cast(Mapping[object, object], state)
    reference_state: dict[str, Tensor] = {}
    for source_key, value in mapping.items():
        if not isinstance(source_key, str) or not isinstance(value, Tensor):
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=str(source_key)))
        key = source_key.removeprefix("module.")
        if key in reference_state:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=key))
        reference_state[key] = value
    if not reference_state:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="model_state_dict"))
    return reference_state


def _coerce_metadata_value(default: object, value: object) -> object:
    r"""Coerce recovered metadata strings to the primitive type of the corresponding default."""
    if isinstance(default, bool) and isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes"}:
            return True
        if lowered in {"false", "0", "no"}:
            return False
    if isinstance(default, int) and not isinstance(default, bool) and isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return value
    if isinstance(default, float) and isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value
    return value


def _normalize_section(
    values: Mapping[object, object],
    defaults: object,
    aliases: Mapping[str, str],
) -> dict[str, object]:
    r"""Map one metadata section onto recognized configuration fields with type coercion."""
    normalized: dict[str, object] = {}
    known = set(cast(Any, defaults))
    for name, value in values.items():
        canonical = aliases.get(str(name), str(name))
        if canonical not in known or str(name) in {"d_t1d", "d_t2d"}:
            continue
        default = getattr(defaults, canonical)
        normalized[canonical] = _coerce_metadata_value(default, value)
    return normalized


def _template_channel_value(value: object, *, canonical: int, source: int) -> int | None:
    r"""Recover a canonical template width from canonical or source metadata values."""
    try:
        width = int(cast(Any, value))
    except (TypeError, ValueError):
        return None
    if width == canonical:
        return canonical
    if width >= source:
        return width - (source - canonical)
    return None


def main(argv: Sequence[str] | None = None) -> None:
    r"""Run RFdiffusion All-Atom checkpoint conversion from the command line."""
    config = RfDiffusionAAConvertConfig()
    config.parse(args=argv)
    if not config.checkpoint_path or not config.output_dir:
        raise ValueError("Both --checkpoint_path and --output_dir are required")
    convert_rfdiffusionaa_checkpoint(
        config.checkpoint_path,
        config.output_dir,
        repo_id=config.repo_id,
        push_to_hub=config.push_to_hub,
        token=config.token,
        private=config.private,
    )


if __name__ == "__main__":
    main()
