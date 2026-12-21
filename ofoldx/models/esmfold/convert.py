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

r"""Checkpoint conversion for ESMFold v1."""

from __future__ import annotations

import pickle
import re
import types
from collections.abc import Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import Any, cast

import torch
from torch import Tensor

from ...data.tokenization import TOKEN_INDEX, TOKENS
from ...errors import RequestRef, SourceRef, fail
from ...modules.attention import GatedMultiheadAttentionProjection
from ..convert import ConvertConfig, canonical_word_embeddings, save_repository
from .config import EsmFoldConfig
from .model import EsmFoldModel, EsmFoldTrunkBlock
from .pipeline import EsmFoldPipeline
from .processor import EsmFoldProcessor

#: Upstream ESM-2 tokenizer vocabulary used when converting the language-model stem onto ``TOKENS``.
_ESMFOLD_VOCAB_LIST: tuple[str, ...] = (
    "<cls>",
    "<pad>",
    "<eos>",
    "<unk>",
    "L",
    "A",
    "G",
    "V",
    "S",
    "E",
    "R",
    "T",
    "I",
    "D",
    "P",
    "K",
    "Q",
    "N",
    "F",
    "Y",
    "M",
    "H",
    "W",
    "C",
    "X",
    "B",
    "U",
    "Z",
    "O",
    ".",
    "-",
    "<null_1>",
    "<mask>",
)

#: Upstream ESM-2 vocabulary with ESM's ``<null_1>`` spelled canonically as ``<null>``.
_ESM2_VOCABULARY = tuple("<null>" if token == "<null_1>" else token for token in _ESMFOLD_VOCAB_LIST)
#: Canonical tokens the upstream ESM-2 stem does not distinguish; their rows copy the X row.
_ESM2_ALIASES = {token: "X" for token in TOKENS if token not in _ESM2_VOCABULARY}
#: Upstream 23-class residue token order of the amino-acid embedding and language-model head.
#: Upstream indexes these tensors with ``restype_order_with_x`` (A at row 0 through V at row
#: 19, X at row 20), followed by the unknown and mask classes.
_HEAD_VOCABULARY = (*"ARNDCQEGHILKMFPSTWYV", "X", "<unk>", "<mask>")
#: Token-indexed embeddings whose canonical padding row is explicitly zero.
_EMBEDDING_PAD_KEYS = (
    "esm.embeddings.word_embeddings.weight",
    "amino_acid_embedding.weight",
)
#: Token-indexed tensors whose canonical padding row is explicitly zero.
_PAD_ROW_ZERO_KEYS = (
    *_EMBEDDING_PAD_KEYS,
    "lm_head.weight",
    "lm_head.bias",
)

#: Checkpoint dictionary keys that may carry the trained network state, in priority order.
_STATE_KEYS = ("model", "state_dict", "model_state_dict")
#: Deterministic non-persistent buffers ignored in source checkpoints; the model supplies them.
_IGNORED_KEYS = frozenset(
    {
        "af2_to_esm",
        "positional_encoding._float_tensor",
        "trunk.structure_module.atom_mask",
        "trunk.structure_module.default_frames",
        "trunk.structure_module.group_idx",
        "trunk.structure_module.lit_positions",
    }
)


_ESM2_VARIANT_DIMENSIONS: dict[str, dict[str, int]] = {
    "esm2_t6_8M_UR50D": {
        "num_layers": 6,
        "hidden_size": 320,
        "num_attention_heads": 20,
        "intermediate_size": 1280,
    },
    "esm2_8M": {"num_layers": 6, "hidden_size": 320, "num_attention_heads": 20, "intermediate_size": 1280},
    "esm2_8M_270K": {"num_layers": 6, "hidden_size": 320, "num_attention_heads": 20, "intermediate_size": 1280},
    "esm2_35M_270K": {
        "num_layers": 12,
        "hidden_size": 480,
        "num_attention_heads": 20,
        "intermediate_size": 1920,
    },
    "esm2_150M_270K": {
        "num_layers": 30,
        "hidden_size": 640,
        "num_attention_heads": 20,
        "intermediate_size": 2560,
    },
    "esm2_650M_270K": {
        "num_layers": 33,
        "hidden_size": 1280,
        "num_attention_heads": 20,
        "intermediate_size": 5120,
    },
    "esm2_3B_270K": {
        "num_layers": 36,
        "hidden_size": 2560,
        "num_attention_heads": 40,
        "intermediate_size": 10240,
    },
    "esm2_t12_35M_UR50D": {
        "num_layers": 12,
        "hidden_size": 480,
        "num_attention_heads": 20,
        "intermediate_size": 1920,
    },
    "esm2_35M": {
        "num_layers": 12,
        "hidden_size": 480,
        "num_attention_heads": 20,
        "intermediate_size": 1920,
    },
    "esm2_t30_150M_UR50D": {
        "num_layers": 30,
        "hidden_size": 640,
        "num_attention_heads": 20,
        "intermediate_size": 2560,
    },
    "esm2_150M": {"num_layers": 30, "hidden_size": 640, "num_attention_heads": 20, "intermediate_size": 2560},
    "esm2_t33_650M_UR50D": {
        "num_layers": 33,
        "hidden_size": 1280,
        "num_attention_heads": 20,
        "intermediate_size": 5120,
    },
    "esm2_650M": {"num_layers": 33, "hidden_size": 1280, "num_attention_heads": 20, "intermediate_size": 5120},
    "esm2_t36_3B_UR50D": {
        "num_layers": 36,
        "hidden_size": 2560,
        "num_attention_heads": 40,
        "intermediate_size": 10240,
    },
    "esm2_3B": {"num_layers": 36, "hidden_size": 2560, "num_attention_heads": 40, "intermediate_size": 10240},
    "esm2_t48_15B_UR50D": {
        "num_layers": 48,
        "hidden_size": 5120,
        "num_attention_heads": 40,
        "intermediate_size": 20480,
    },
    "esm2_15B": {"num_layers": 48, "hidden_size": 5120, "num_attention_heads": 40, "intermediate_size": 20480},
}


def _translate_esmfold_config(values: Mapping[str, Any]) -> EsmFoldConfig:
    r"""Translate legacy or released ESMFold configuration values to the canonical config schema."""
    data = dict(values)
    nested = data.pop("esmfold_config", None)
    if nested is not None:
        if not isinstance(nested, Mapping):
            fail("value_invalid", RequestRef("esmfold_config", type(nested).__name__))
        merged = dict(nested)
        merged.update(data)
        data = merged
    for key in ("positional_embedding", "transformers_version"):
        data.pop(key, None)
    if (name := data.pop("_name", None)) is not None and str(name) != "ESMFoldConfig":
        fail("value_invalid", RequestRef("_name", repr(name)), expected="ESMFoldConfig")
    if (num_tokens := data.pop("num_tokens_embed", None)) is not None and int(num_tokens) != len(TOKENS):
        fail("value_invalid", RequestRef("num_tokens_embed", str(num_tokens)), expected=len(TOKENS))
    use_esm_attn_map = bool(data.pop("use_esm_attn_map", False))
    esm_ablate_pairwise = bool(data.pop("esm_ablate_pairwise", False))
    if bool(data.pop("masking_pattern", False)):
        fail(
            "value_invalid",
            RequestRef("masking_pattern", "True"),
            reason="masking-pattern gating is not part of the canonical ESMFold configuration",
        )
    if float(data.pop("esm_input_dropout", 0.0)) != 0.0:
        fail("value_invalid", RequestRef("esm_input_dropout", "nonzero"))

    trunk: dict[str, Any] = {}
    if isinstance(data.get("trunk"), Mapping):
        trunk = dict(data["trunk"])
    elif data.get("trunk") is not None:
        fail("value_invalid", RequestRef("trunk", type(data["trunk"]).__name__))
    data.pop("trunk", None)
    if (name := trunk.pop("_name", None)) is not None and str(name) != "FoldingTrunkConfig":
        fail("value_invalid", RequestRef("trunk._name", repr(name)), expected="FoldingTrunkConfig")
    for legacy, canonical in (
        ("c_s", "single_size"),
        ("sequence_state_dim", "single_size"),
        ("c_z", "pair_size"),
        ("pairwise_state_dim", "pair_size"),
        ("no_blocks", "num_blocks"),
        ("num_recycles", "num_passes"),
        ("sequence_head_width", "sequence_attention_head_size"),
        ("pairwise_head_width", "triangle_attention_head_size"),
        ("position_bins", "num_position_bins"),
        ("recycle_bins", "num_recycle_bins"),
    ):
        if legacy in trunk:
            trunk.setdefault(canonical, trunk.pop(legacy))
    for legacy, canonical in (
        ("c_s", "single_size"),
        ("sequence_state_dim", "single_size"),
        ("c_z", "pair_size"),
        ("pairwise_state_dim", "pair_size"),
        ("sequence_head_width", "sequence_attention_head_size"),
        ("pairwise_head_width", "triangle_attention_head_size"),
        ("position_bins", "num_position_bins"),
        ("recycle_bins", "num_recycle_bins"),
    ):
        if legacy in data:
            trunk.setdefault(canonical, data.pop(legacy))
    for key in (
        "num_blocks",
        "single_size",
        "pair_size",
        "sequence_attention_head_size",
        "triangle_attention_head_size",
        "num_position_bins",
        "dropout",
        "num_passes",
        "chunk_size",
        "num_recycle_bins",
        "recycle_min_distance",
        "recycle_max_distance",
        "structure_module",
    ):
        if key in data:
            trunk.setdefault(key, data.pop(key))
    layer_drop = trunk.pop("layer_drop", None)
    if layer_drop is not None and float(layer_drop) != 0.0:
        fail("value_invalid", RequestRef("trunk.layer_drop", str(layer_drop)))
    cpu_grad_checkpoint = trunk.pop("cpu_grad_checkpoint", None)
    if cpu_grad_checkpoint is not None and bool(cpu_grad_checkpoint):
        fail("value_invalid", RequestRef("trunk.cpu_grad_checkpoint", str(cpu_grad_checkpoint)))
    structure: dict[str, Any] = {}
    if isinstance(trunk.get("structure_module"), Mapping):
        structure = dict(trunk["structure_module"])
    elif trunk.get("structure_module") is not None:
        fail("value_invalid", RequestRef("trunk.structure_module", type(trunk["structure_module"]).__name__))
    trunk.pop("structure_module", None)
    if (name := structure.pop("_name", None)) is not None and str(name) != "StructureModuleConfig":
        fail(
            "value_invalid",
            RequestRef("trunk.structure_module._name", repr(name)),
            expected="StructureModuleConfig",
        )
    for legacy, canonical in (
        ("c_s", "single_size"),
        ("sequence_dim", "single_size"),
        ("c_z", "pair_size"),
        ("pairwise_dim", "pair_size"),
        ("c_ipa", "ipa_head_size"),
        ("ipa_dim", "ipa_head_size"),
        ("c_resnet", "torsion_angle_hidden_size"),
        ("resnet_dim", "torsion_angle_hidden_size"),
        ("no_heads_ipa", "num_attention_heads"),
        ("num_heads_ipa", "num_attention_heads"),
        ("no_qk_points", "num_qk_points"),
        ("no_v_points", "num_v_points"),
        ("no_blocks", "num_blocks"),
        ("no_transition_layers", "num_transition_blocks"),
        ("num_transition_layers", "num_transition_blocks"),
        ("no_resnet_blocks", "num_resnet_blocks"),
        ("no_angles", "num_angles"),
        ("dropout_rate", "dropout"),
    ):
        if legacy in structure:
            structure.setdefault(canonical, structure.pop(legacy))
    allowed_structure = {
        "single_size",
        "pair_size",
        "ipa_head_size",
        "torsion_angle_hidden_size",
        "num_attention_heads",
        "num_qk_points",
        "num_v_points",
        "dropout",
        "num_blocks",
        "num_transition_blocks",
        "num_resnet_blocks",
        "num_angles",
        "trans_scale_factor",
        "epsilon",
        "inf",
    }
    unknown = sorted(set(structure) - allowed_structure)
    if unknown:
        fail("value_invalid", RequestRef(f"trunk.structure_module.{unknown[0]}", repr(structure[unknown[0]])))
    trunk["structure_module"] = structure
    allowed_trunk = {
        "num_blocks",
        "single_size",
        "pair_size",
        "sequence_attention_head_size",
        "triangle_attention_head_size",
        "num_position_bins",
        "dropout",
        "num_passes",
        "chunk_size",
        "num_recycle_bins",
        "recycle_min_distance",
        "recycle_max_distance",
    }
    unknown = sorted(set(trunk) - allowed_trunk - {"structure_module"})
    if unknown:
        fail("value_invalid", RequestRef(f"trunk.{unknown[0]}", repr(trunk[unknown[0]])))

    esm: dict[str, Any] = {}
    if isinstance(data.get("esm"), Mapping):
        esm = dict(data["esm"])
    elif data.get("esm") is not None:
        fail("value_invalid", RequestRef("esm", type(data["esm"]).__name__))
    data.pop("esm", None)
    nested_esm_type = esm.pop("esm_type", None)
    nested_model_name = esm.pop("model_name", None)
    top_esm_type = data.pop("esm_type", None)
    top_model_name = data.pop("model_name", None)
    variants = [
        value for value in (nested_esm_type, nested_model_name, top_esm_type, top_model_name) if value is not None
    ]
    if variants and any(str(value) != str(variants[0]) for value in variants[1:]):
        fail("value_invalid", RequestRef("esm_type", str(variants)))
    variant = variants[0] if variants else None
    for legacy, canonical in (
        ("num_hidden_layers", "num_layers"),
        ("embed_dim", "hidden_size"),
        ("attention_heads", "num_attention_heads"),
        ("layer_norm_epsilon", "layer_norm_eps"),
    ):
        if legacy in esm:
            esm.setdefault(canonical, esm.pop(legacy))
        if legacy in data:
            esm.setdefault(canonical, data.pop(legacy))
    for key in (
        "num_layers",
        "hidden_size",
        "num_attention_heads",
        "intermediate_size",
        "token_dropout",
        "layer_norm_eps",
        "hidden_dropout",
        "attention_dropout",
        "max_position_embeddings",
        "rope_theta",
        "token_dropout_ratio",
    ):
        if key in data:
            esm.setdefault(key, data.pop(key))
    if variant is not None:
        if variant not in _ESM2_VARIANT_DIMENSIONS:
            fail("value_invalid", RequestRef("esm_type", str(variant)))
        for key, value in _ESM2_VARIANT_DIMENSIONS[variant].items():
            esm.setdefault(key, value)
    allowed_esm = {
        "num_layers",
        "hidden_size",
        "num_attention_heads",
        "intermediate_size",
        "token_dropout",
        "layer_norm_eps",
        "hidden_dropout",
        "attention_dropout",
        "max_position_embeddings",
        "rope_theta",
        "token_dropout_ratio",
    }
    unknown = sorted(set(esm) - allowed_esm)
    if unknown:
        fail("value_invalid", RequestRef(f"esm.{unknown[0]}", repr(esm[unknown[0]])))

    for legacy, canonical in (
        ("lddt_hid_dim", "plddt_head_hidden_size"),
        ("lddt_head_hid_dim", "plddt_head_hidden_size"),
        ("plddt_head_hid_dim", "plddt_head_hidden_size"),
        ("lddt_bins", "num_plddt_bins"),
        ("plddt_bins", "num_plddt_bins"),
        ("distogram_bins", "num_distogram_bins"),
    ):
        if legacy in data:
            data.setdefault(canonical, data.pop(legacy))
    top: dict[str, Any] = {}
    for name in (
        "plddt_head_hidden_size",
        "bypass_lm",
        "embed_aa",
        "esm_ablate_sequence",
        "num_distogram_bins",
        "num_plddt_bins",
        "max_bin",
    ):
        if name in data:
            top[name] = data.pop(name)
    top["use_esm_attn_map"] = use_esm_attn_map
    top["esm_ablate_pairwise"] = esm_ablate_pairwise
    if data:
        key = sorted(data)[0]
        fail("value_invalid", RequestRef(key, repr(data[key])))
    resolved = EsmFoldConfig({"trunk": trunk, "esm": esm, **top})
    resolved.validate()
    return resolved


class EsmFoldConvertConfig(ConvertConfig):
    r"""
    CLI configuration for converting an ESMFold v1 checkpoint into an OFoldX repository.

    Attributes:
        esm_checkpoint_path: Optional separately distributed fair-esm ESM-2 stem checkpoint.
    """

    esm_checkpoint_path: str | None = None


def convert_esmfold_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    config: EsmFoldConfig | Mapping[str, Any] | None = None,
    esm_checkpoint_path: str | PathLike[str] | None = None,
    repo_id: str | None = None,
    push_to_hub: bool | None = None,
    token: str | None = None,
    private: bool = False,
) -> None:
    r"""
    Convert a released ESMFold v1 checkpoint and write an OFoldX repository.

    Args:
        checkpoint_path: Path to the released ESMFold v1 checkpoint (``esmfold_3B_v1.pt``) or a
            Hugging Face-compatible state dictionary.
        output_dir: Path to the local output repository.
        config: Optional architecture override; defaults to the released architecture defaults.
        esm_checkpoint_path: Optional separate ESM-2 stem checkpoint used when the folding
            checkpoint omits the language-model weights.
        repo_id: Optional Hub repository to upload after writing locally.
        push_to_hub: Whether to upload to ``repo_id``. Defaults to uploading whenever ``repo_id`` is given.
        token: Optional Hugging Face token.
        private: Whether a newly created Hub repository is private.
    """
    model = convert_esmfold_model(
        checkpoint_path,
        config=config,
        esm_checkpoint_path=esm_checkpoint_path,
    )
    pipeline = EsmFoldPipeline(
        model=model,
        processor=EsmFoldProcessor.from_model(model),
    )
    save_repository(
        pipeline,
        output_dir,
        repo_id=repo_id,
        push_to_hub=push_to_hub,
        token=token,
        private=private,
    )


def convert_esmfold_model(
    checkpoint_path: str | PathLike[str],
    *,
    config: EsmFoldConfig | Mapping[str, Any] | None = None,
    esm_checkpoint_path: str | PathLike[str] | None = None,
) -> EsmFoldModel:
    r"""
    Convert a released ESMFold v1 checkpoint and return the loaded model.

    Args:
        checkpoint_path: Path to the released ESMFold v1 checkpoint.
        config: Optional architecture override; defaults to the released architecture defaults.
            A ``bypass_lm=True`` configuration builds the folding graph without an ESM-2 stem
            module or ESM parameter state, so folding-only and supplied-ESM checkpoints both load
            strictly without retaining dead random stem weights.
        esm_checkpoint_path: Optional separate ESM-2 stem checkpoint used when the folding
            checkpoint omits the language-model weights.

    Returns:
        The model with strictly validated weights in evaluation mode. Parameters are assigned
        directly from the translated checkpoint tensors, so their floating, integer, and Boolean
        dtypes match the source checkpoint exactly rather than being cast to model defaults.
    """
    reference_state, checkpoint_config = _load_reference_state(checkpoint_path, esm_checkpoint_path=esm_checkpoint_path)
    if config is None:
        resolved_config = (
            _translate_esmfold_config(checkpoint_config) if checkpoint_config is not None else EsmFoldConfig()
        )
    elif isinstance(config, EsmFoldConfig):
        resolved_config = config
    else:
        resolved_config = _translate_esmfold_config(config)
    with torch.device("meta"):
        model = EsmFoldModel(resolved_config)
    translated = translate_esmfold_state(model, reference_state)
    model.load_state_dict(translated, strict=True, assign=True)
    model.eval()
    return model


def _strip_state_prefix(key: str) -> str:
    r"""Remove distributed and public wrapper prefixes from a checkpoint tensor key."""
    key = key.removeprefix("module.")
    return key[len("esmfold.") :] if key.startswith("esmfold.") else key


_FUSED_SEQUENCE_ATTENTION_KEY = re.compile(r"trunk\.blocks\.\d+\.seq_attention\.proj\.weight")


def _is_fused_sequence_attention_key(key: str) -> bool:
    r"""Whether a checkpoint key names the fused per-head sequence-attention projection."""
    return _FUSED_SEQUENCE_ATTENTION_KEY.fullmatch(key) is not None


def translate_esmfold_state(
    model: torch.nn.Module,
    reference_state: Mapping[str, Tensor],
    *,
    allow_missing_esm: bool = False,
) -> dict[str, Tensor]:
    r"""
    Translate released ESMFold v1 tensors and check that every source tensor participates.

    Released folding checkpoints store tensors under the reference module names, optionally with
    a legacy wrapper prefix and sometimes without the separately distributed ESM-2 stem.
    Deterministic residue-geometry buffers, legacy encoding markers, unused contact heads, and
    rotary frequency buffers are skipped because the model supplies them from constants or config.
    Token-dependent weights
    are regenerated onto the canonical 72-class token axis: the ESM-2 word embeddings from the
    upstream ESM vocabulary and the amino-acid embedding and language-model head from the upstream
    residue order (A through V, X, unknown, and mask), with canonical ambiguity classes expanded by
    ``canonical_word_embeddings`` and canonical padding rows zeroed. Floating-point, integer, and
    Boolean dtypes are preserved exactly: translation never casts tensor precision to the model's
    default or configured dtype.

    Args:
        model: Model whose parameter names define the target state.
        reference_state: Flat tensor mapping from an upstream or Hugging Face checkpoint.
        allow_missing_esm: Whether language-model keys may be absent from the source checkpoint.
            Defaults to ``False`` so every model tensor must be supplied; a ``bypass_lm`` model
            has no language-model state keys at all, so folding-only checkpoints load strictly.

    Raises:
        InvalidRequestError: ``checkpoint_invalid`` for any missing, duplicate, or unexpected key.
    """
    target_state = model.state_dict()
    target_keys = tuple(target_state)
    target = set(target_keys)
    translated: dict[str, Tensor] = {}
    config = getattr(model, "config", None)
    bypass_lm = bool(getattr(config, "bypass_lm", False))
    for source_key, value in reference_state.items():
        key = _strip_state_prefix(source_key)
        if key in _IGNORED_KEYS:
            continue
        if key.startswith("esm.contact_head."):
            continue
        if key.endswith(".inv_freq"):
            if not _is_inv_freq_key(key):
                fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
            continue
        if _is_fused_sequence_attention_key(key):
            _store_split_sequence_attention(
                translated,
                target,
                target_state,
                model,
                key,
                value,
                source_key,
            )
            continue
        paths = _canonical_state_paths(key)
        for path in paths:
            target_key = path
            if target_key not in target:
                if bypass_lm and path.startswith("esm."):
                    continue
                fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
            if target_key in translated:
                fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=target_key))
            converted = _convert_token_tensor(key, path, value)
            expected_shape = tuple(target_state[target_key].shape)
            if tuple(converted.shape) != expected_shape:
                fail(
                    "checkpoint_invalid",
                    SourceRef("checkpoint", 0, item=source_key),
                    expected=expected_shape,
                    shape=tuple(converted.shape),
                )
            translated[target_key] = converted
    missing = sorted(target.difference(translated))
    essential = [key for key in missing if not (allow_missing_esm and key.startswith("esm."))]
    if essential:
        fail(
            "checkpoint_invalid",
            *(SourceRef("checkpoint", 0, item=key) for key in essential[:20]),
            missing=len(essential),
        )
    return {key: translated[key] for key in target_keys if key in translated}


def _is_inv_freq_key(key: str) -> bool:
    r"""Whether a source key names a recognized ESM rotary frequency table."""
    if key in {"esm.rotary_embeddings.inv_freq", "esm.rotary_emb.inv_freq"}:
        return True
    return (
        re.fullmatch(
            r"esm\.encoder\.(?:layers?\.\d+\.)?attention\.self\.(?:rotary_emb(?:eddings?)?|rot_emb)\.inv_freq",
            key,
        )
        is not None
    )


def _store_split_sequence_attention(
    translated: dict[str, Tensor],
    target: set[str],
    target_state: Mapping[str, Tensor],
    model: torch.nn.Module,
    key: str,
    value: Tensor,
    source_key: str,
) -> None:
    r"""Split a per-head interleaved fused ESMFold self-attention projection onto canonical projections."""
    if value.ndim != 2 or value.shape[0] % 3 != 0:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
    match = re.fullmatch(r"trunk\.blocks\.(\d+)\.seq_attention\.proj\.weight", key)
    if match is None:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
    block = int(match.group(1))
    try:
        trunk = cast(EsmFoldModel, model)
        block_module = cast(EsmFoldTrunkBlock, trunk.trunk.blocks[block])
        projection = cast(GatedMultiheadAttentionProjection, block_module.sequence_attention.attention.projection)
    except (AttributeError, IndexError):
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
    num_heads = projection.num_attention_heads
    head_size = projection.head_size
    input_size = value.shape[1]
    if value.shape[0] != num_heads * 3 * head_size:
        fail(
            "checkpoint_invalid",
            SourceRef("checkpoint", 0, item=source_key),
            expected=num_heads * 3 * head_size,
            shape=tuple(value.shape),
        )
    grouped = value.view(num_heads, 3, head_size, input_size)
    chunks = (
        grouped[:, 0].reshape(num_heads * head_size, input_size),
        grouped[:, 1].reshape(num_heads * head_size, input_size),
        grouped[:, 2].reshape(num_heads * head_size, input_size),
    )
    block_name = str(block)
    paths = [
        f"trunk.blocks.{block_name}.sequence_attention.attention.projection.query_projection.weight",
        f"trunk.blocks.{block_name}.sequence_attention.attention.projection.key_projection.weight",
        f"trunk.blocks.{block_name}.sequence_attention.attention.projection.value_projection.weight",
    ]
    for path, chunk in zip(paths, chunks, strict=True):
        target_key = path
        if target_key not in target:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
        if target_key in translated:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=target_key))
        expected_shape = tuple(target_state[target_key].shape)
        if tuple(chunk.shape) != expected_shape:
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item=source_key),
                expected=expected_shape,
                shape=tuple(chunk.shape),
            )
        translated[target_key] = chunk


def _canonical_state_paths(key: str) -> tuple[str, ...]:
    r"""Map one released checkpoint tensor name to its canonical OFoldX module path."""
    if _is_fused_sequence_attention_key(key):
        fail(
            "checkpoint_invalid",
            SourceRef("checkpoint", 0, item=key),
            reason="fused sequence-attention key requires tensor values",
        )
    if key.startswith("esm.embeddings.word_embeddings."):
        return (key,)
    if key.startswith("esm.encoder.emb_layer_norm_after."):
        return (key.replace("esm.encoder.emb_layer_norm_after.", "esm.encoder.final_norm.", 1),)
    match = re.fullmatch(r"esm\.encoder\.layer\.(\d+)\.(.+)", key)
    if match is not None:
        layer, suffix = match.groups()
        replacements = {
            "attention.self.query.": "attention.query_projection.",
            "attention.self.key.": "attention.key_projection.",
            "attention.self.value.": "attention.value_projection.",
            "attention.output.dense.": "attention.output_projection.",
            "attention.LayerNorm.": "attention.norm.",
            "intermediate.dense.": "intermediate.dense.",
            "output.dense.": "output.dense.",
            "LayerNorm.": "norm.",
        }
        for prefix, replacement in replacements.items():
            if suffix.startswith(prefix):
                return (f"esm.encoder.layers.{layer}.{replacement}{suffix[len(prefix) :]}",)
    if key == "esm_s_combine":
        return ("layer_weights",)
    if key.startswith("esm_s_mlp."):
        replacements = {
            "0.": "stem_projection.norm.",
            "1.": "stem_projection.input_projection.",
            "3.": "stem_projection.output_projection.",
        }
        for prefix, replacement in replacements.items():
            if key.startswith("esm_s_mlp." + prefix):
                return (replacement + key[len("esm_s_mlp." + prefix) :],)
    if key.startswith("esm_z_mlp."):
        replacements = {
            "0.": "esm_z_projection.norm.",
            "1.": "esm_z_projection.input_projection.",
            "3.": "esm_z_projection.output_projection.",
        }
        for prefix, replacement in replacements.items():
            if key.startswith("esm_z_mlp." + prefix):
                return (replacement + key[len("esm_z_mlp." + prefix) :],)
    if key.startswith("embedding."):
        return ("amino_acid_embedding." + key[len("embedding.") :],)
    if key.startswith("lddt_head."):
        replacements = {
            "0.": "plddt_head.norm.",
            "1.": "plddt_head.input_projection.",
            "2.": "plddt_head.intermediate_projection.",
            "3.": "plddt_head.output_projection.",
        }
        for prefix, replacement in replacements.items():
            if key.startswith("lddt_head." + prefix):
                return (replacement + key[len("lddt_head." + prefix) :],)
    if key.startswith("trunk.pairwise_positional_embedding.embedding."):
        return ("trunk.positional_embedding.embedding." + key[len("trunk.pairwise_positional_embedding.embedding.") :],)
    if key.startswith("trunk.recycle_s_norm."):
        return ("trunk.recycle_sequence_norm." + key[len("trunk.recycle_s_norm.") :],)
    if key.startswith("trunk.recycle_z_norm."):
        return ("trunk.recycle_pair_norm." + key[len("trunk.recycle_z_norm.") :],)
    if key.startswith("trunk.recycle_disto."):
        return ("trunk.recycle_distogram_embedding." + key[len("trunk.recycle_disto.") :],)
    if key.startswith("trunk.trunk2sm_s."):
        return ("single_to_structure_projection." + key[len("trunk.trunk2sm_s.") :],)
    if key.startswith("trunk.trunk2sm_z."):
        return ("pair_to_structure_projection." + key[len("trunk.trunk2sm_z.") :],)
    match = re.fullmatch(r"trunk\.blocks\.(\d+)\.(.+)", key)
    if match is not None:
        block, suffix = match.groups()
        prefix = f"trunk.blocks.{block}."
        block_replacements = {
            "layernorm_1.": "sequence_norm.",
            "sequence_to_pair.layernorm.": "sequence_to_pair.norm.",
            "sequence_to_pair.proj.": "sequence_to_pair.input_projection.",
            "sequence_to_pair.o_proj.": "sequence_to_pair.output_projection.",
            "pair_to_sequence.layernorm.": "pair_to_sequence.norm.",
            "pair_to_sequence.linear.": "pair_to_sequence.projection.",
            "seq_attention.o_proj.": "sequence_attention.attention.projection.output_projection.",
            "seq_attention.g_proj.": "sequence_attention.attention.projection.gate_projection.",
            "mlp_seq.mlp.0.": "sequence_transition.norm.",
            "mlp_seq.mlp.1.": "sequence_transition.input_projection.",
            "mlp_seq.mlp.3.": "sequence_transition.output_projection.",
            "mlp_pair.mlp.0.": "pair_transition.norm.",
            "mlp_pair.mlp.1.": "pair_transition.input_projection.",
            "mlp_pair.mlp.3.": "pair_transition.output_projection.",
        }
        for old_prefix, new_prefix in block_replacements.items():
            if suffix.startswith(old_prefix):
                return (prefix + new_prefix + suffix[len(old_prefix) :],)
        for old_name, new_name in (
            ("tri_mul_out", "triangle_multiplication_outgoing"),
            ("tri_mul_in", "triangle_multiplication_incoming"),
        ):
            if suffix.startswith(old_name + "."):
                inner = suffix[len(old_name) + 1 :]
                inner = _map_triangle_multiplication_suffix(inner)
                return (prefix + new_name + "." + inner,)
        for old_name, new_name in (
            ("tri_att_start", "triangle_attention_starting_node"),
            ("tri_att_end", "triangle_attention_ending_node"),
        ):
            if suffix.startswith(old_name + "."):
                inner = suffix[len(old_name) + 1 :]
                inner = _map_triangle_attention_suffix(inner)
                return (prefix + new_name + "." + inner,)
    if key.startswith("trunk.structure_module."):
        inner = key[len("trunk.structure_module.") :]
        inner = _map_structure_module_suffix(inner)
        return ("structure_module." + inner,)
    return (key,)


def _map_triangle_multiplication_suffix(suffix: str) -> str:
    replacements = {
        "linear_a_p.": "left_projection.",
        "linear_a_g.": "left_gate_projection.",
        "linear_b_p.": "right_projection.",
        "linear_b_g.": "right_gate_projection.",
        "linear_g.": "gate_projection.",
        "linear_z.": "output_projection.",
        "layer_norm_in.": "input_norm.",
        "layer_norm_out.": "output_norm.",
    }
    for prefix, replacement in replacements.items():
        if suffix.startswith(prefix):
            return replacement + suffix[len(prefix) :]
    return suffix


def _map_triangle_attention_suffix(suffix: str) -> str:
    replacements = {
        "layer_norm.": "pair_norm.",
        "linear.": "bias_projection.",
        "mha.linear_q.": "attention.projection.query_projection.",
        "mha.linear_k.": "attention.projection.key_projection.",
        "mha.linear_v.": "attention.projection.value_projection.",
        "mha.linear_o.": "attention.projection.output_projection.",
        "mha.linear_g.": "attention.projection.gate_projection.",
    }
    for prefix, replacement in replacements.items():
        if suffix.startswith(prefix):
            return replacement + suffix[len(prefix) :]
    return suffix


def _map_structure_module_suffix(suffix: str) -> str:
    replacements = {
        "layer_norm_s.": "sequence_norm.",
        "layer_norm_z.": "pair_norm.",
        "linear_in.": "input_projection.",
        "ipa.head_weights": "ipa.head_weights",
        "ipa.linear_q.": "ipa.query_projection.",
        "ipa.linear_kv.": "ipa.key_value_projection.",
        "ipa.linear_q_points.": "ipa.query_point_projection.",
        "ipa.linear_kv_points.": "ipa.key_value_point_projection.",
        "ipa.linear_b.": "ipa.pair_bias_projection.",
        "ipa.linear_out.": "ipa.output_projection.",
        "layer_norm_ipa.": "ipa_norm.",
        "transition.layer_norm.": "transition.norm.",
        "bb_update.linear.": "backbone_update.",
        "angle_resnet.linear_in.": "torsion_angle_resnet.input_projection.",
        "angle_resnet.linear_initial.": "torsion_angle_resnet.initial_projection.",
        "angle_resnet.linear_out.": "torsion_angle_resnet.output_projection.",
    }
    for prefix, replacement in replacements.items():
        if suffix.startswith(prefix):
            return replacement + suffix[len(prefix) :]
    match = re.fullmatch(r"transition\.layers\.(\d+)\.(linear_[123])\.(.+)", suffix)
    if match is not None:
        layer, linear, tail = match.groups()
        names = {
            "linear_1": "input_projection",
            "linear_2": "hidden_projection",
            "linear_3": "output_projection",
        }
        name = names[linear]
        return f"transition.blocks.{layer}.{name}.{tail}"
    match = re.fullmatch(r"angle_resnet\.layers\.(\d+)\.(linear_[12])\.(.+)", suffix)
    if match is not None:
        layer, linear, tail = match.groups()
        name = {"linear_1": "input_projection", "linear_2": "output_projection"}[linear]
        return f"torsion_angle_resnet.blocks.{layer}.{name}.{tail}"
    return suffix


def _convert_token_tensor(source_key: str, target_path: str, value: Tensor) -> Tensor:
    r"""Expand one upstream token-indexed checkpoint tensor onto the canonical 72-class axis."""
    if source_key == "esm.embeddings.word_embeddings.weight" or target_path == "esm.embeddings.word_embeddings.weight":
        converted = _expand_token_tensor(source_key, value, _ESM2_VOCABULARY, aliases=_ESM2_ALIASES)
    else:
        token_head_keys = ("embedding.weight", "lm_head.weight", "lm_head.bias", "amino_acid_embedding.weight")
        target_head_keys = ("amino_acid_embedding.weight", "lm_head.weight", "lm_head.bias")
        if source_key in token_head_keys or target_path in target_head_keys:
            converted = _expand_token_tensor(source_key, value, _HEAD_VOCABULARY)
        else:
            converted = value
    if target_path in _PAD_ROW_ZERO_KEYS and converted.ndim >= 1:
        converted = converted.clone()
        converted[TOKEN_INDEX["<pad>"]] = 0
    return converted


def _expand_token_tensor(
    key: str,
    value: Tensor,
    vocabulary: tuple[str, ...],
    *,
    aliases: dict[str, str] | None = None,
) -> Tensor:
    r"""Convert a tensor whose first axis follows ``vocabulary`` to the canonical token classes."""
    if value.ndim == 0 or value.shape[0] != len(vocabulary):
        fail(
            "checkpoint_invalid",
            SourceRef("checkpoint", 0, item=key),
            expected=len(vocabulary),
            shape=tuple(value.shape),
        )
    (converted,) = canonical_word_embeddings(value, vocabulary=vocabulary, aliases=aliases)
    return converted


def convert_esmfold_state_dict_key(key: str) -> str:
    r"""
    Translate one released checkpoint tensor name to the public model module tree.

    Args:
        key: Parameter or buffer key from an upstream ESMFold v1 checkpoint.

    Returns:
        Corresponding native OFoldX state-dictionary key.
    """
    key = _strip_state_prefix(key)
    if _is_fused_sequence_attention_key(key):
        fail("value_invalid", RequestRef("key", key), reason="fused checkpoint key expands to multiple native tensors")
    paths = _canonical_state_paths(key)
    if len(paths) != 1:
        fail("value_invalid", RequestRef("key", key), reason="fused checkpoint key expands to multiple native tensors")
    return paths[0]


def load_reference_state(
    checkpoint_path: str | PathLike[str],
    *,
    esm_checkpoint_path: str | PathLike[str] | None = None,
) -> dict[str, Tensor]:
    r"""Load a released ESMFold v1 tensor state and unwrap its checkpoint container."""
    reference_state, _ = _load_reference_state(checkpoint_path, esm_checkpoint_path=esm_checkpoint_path)
    return reference_state


def _load_reference_state(
    checkpoint_path: str | PathLike[str],
    *,
    esm_checkpoint_path: str | PathLike[str] | None = None,
) -> tuple[dict[str, Tensor], Mapping[str, Any] | None]:
    r"""Load a checkpoint tensor state together with its optional released model configuration."""
    reference_state, checkpoint_config = _load_checkpoint(checkpoint_path, read_config=True)
    if esm_checkpoint_path is not None:
        esm_state = _translate_esm2_state(_load_state_file(esm_checkpoint_path))
        for source_key, value in esm_state.items():
            key = _strip_state_prefix(source_key)
            if not key.startswith("esm."):
                key = "esm." + key
            if key in reference_state:
                fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=key))
            reference_state[key] = value
    if not reference_state:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="state_dict"))
    return reference_state, checkpoint_config


_FAIR_ESM2_LAYER_KEYS: dict[str, str] = {
    "self_attn.q_proj.weight": "attention.self.query.weight",
    "self_attn.q_proj.bias": "attention.self.query.bias",
    "self_attn.k_proj.weight": "attention.self.key.weight",
    "self_attn.k_proj.bias": "attention.self.key.bias",
    "self_attn.v_proj.weight": "attention.self.value.weight",
    "self_attn.v_proj.bias": "attention.self.value.bias",
    "self_attn.out_proj.weight": "attention.output.dense.weight",
    "self_attn.out_proj.bias": "attention.output.dense.bias",
    "self_attn_layer_norm.weight": "attention.LayerNorm.weight",
    "self_attn_layer_norm.bias": "attention.LayerNorm.bias",
    "fc1.weight": "intermediate.dense.weight",
    "fc1.bias": "intermediate.dense.bias",
    "fc2.weight": "output.dense.weight",
    "fc2.bias": "output.dense.bias",
    "final_layer_norm.weight": "LayerNorm.weight",
    "final_layer_norm.bias": "LayerNorm.bias",
}


def _translate_esm2_state(state: Mapping[str, Tensor]) -> dict[str, Tensor]:
    r"""Map a released fair-esm ESM-2 state mapping onto the canonical graph source layout."""
    normalized: dict[str, Tensor] = {}
    for source_key, value in state.items():
        key = source_key.removeprefix("module.")
        if key in normalized:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
        normalized[key] = value
    if not any(key.startswith(("encoder.sentence_encoder.", "encoder.lm_head.")) for key in normalized):
        return normalized
    mapped: dict[str, Tensor] = {}
    layer_pattern = re.compile(r"^encoder\.sentence_encoder\.layers\.(\d+)\.(.+)$")
    for source_key, value in normalized.items():
        key = source_key
        if key.startswith("encoder.lm_head.") or key.startswith("contact_head."):
            continue
        if key.startswith("encoder.sentence_encoder.contact_head."):
            continue
        if key == "encoder.sentence_encoder.embed_tokens.weight":
            mapped["esm.embeddings.word_embeddings.weight"] = value
            continue
        if key.startswith("encoder.sentence_encoder.emb_layer_norm_after."):
            suffix = key.removeprefix("encoder.sentence_encoder.")
            mapped[f"esm.encoder.{suffix}"] = value
            continue
        match = layer_pattern.match(key)
        if match is None:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
        layer, suffix = match.groups()
        if suffix == "self_attn.rot_emb.inv_freq":
            continue
        target_suffix = _FAIR_ESM2_LAYER_KEYS.get(suffix)
        if target_suffix is None:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
        mapped[f"esm.encoder.layer.{layer}.{target_suffix}"] = value
    return mapped


class _IgnoredCheckpointObject:
    r"""Stub for unavailable upstream metadata classes while loading a released ESMFold checkpoint."""

    def __new__(cls, *args: Any, **kwargs: Any) -> _IgnoredCheckpointObject:
        return cast("_IgnoredCheckpointObject", super().__new__(cls))

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def __setstate__(self, state: Any) -> None:
        self._state = state


class _CheckpointUnpickler(pickle.Unpickler):
    r"""Unpickler that stubs unavailable upstream metadata objects."""

    def find_class(self, module: str, name: str) -> Any:
        try:
            return super().find_class(module, name)
        except (ModuleNotFoundError, AttributeError):
            if module.split(".", 1)[0] in frozenset({"omegaconf", "hydra"}):
                return type(name, (_IgnoredCheckpointObject,), {})
            raise


def _plain_config(value: Any) -> Any:
    r"""Convert an OmegaConf or mapping configuration object into plain Python containers."""
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(value):
            return OmegaConf.to_container(value, resolve=True)
    except Exception:
        pass
    if isinstance(value, Mapping):
        return {str(key): _plain_config(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_config(item) for item in value]
    if isinstance(value, _IgnoredCheckpointObject):
        return None
    return value


def _load_checkpoint(
    checkpoint_path: str | PathLike[str],
    *,
    read_config: bool = False,
) -> tuple[dict[str, Tensor], Mapping[str, Any] | None]:
    r"""Read one trusted local checkpoint, its flat tensor state, and its optional model config."""
    pickle_module = types.SimpleNamespace(
        __name__="pickle",
        Unpickler=_CheckpointUnpickler,
        load=pickle.load,
        UnpicklingError=pickle.UnpicklingError,
    )
    checkpoint = torch.load(
        Path(checkpoint_path).expanduser(),
        map_location="cpu",
        weights_only=False,
        pickle_module=pickle_module,
    )
    if not isinstance(checkpoint, Mapping):
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="checkpoint"))
    state: object = None
    wrapped = False
    for wrapper_key in _STATE_KEYS:
        if wrapper_key not in checkpoint:
            continue
        candidate = checkpoint[wrapper_key]
        if not isinstance(candidate, Mapping):
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=wrapper_key))
        state = candidate
        wrapped = True
        break
    if state is None:
        state = checkpoint
    mapping = cast(Mapping[object, object], state)
    reference_state: dict[str, Tensor] = {}
    for source_key, value in mapping.items():
        if not isinstance(source_key, str):
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=repr(source_key)))
        if not isinstance(value, Tensor):
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
        key = source_key.removeprefix("module.")
        if key in reference_state:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=key))
        reference_state[key] = value
    model_config: Mapping[str, Any] | None = None
    if read_config and wrapped and "cfg" in checkpoint:
        cfg = checkpoint["cfg"]
        model_candidate: Any = cfg
        if isinstance(cfg, Mapping) and "model" in cfg:
            model_candidate = cfg["model"]
        elif cfg is not None and not isinstance(cfg, Mapping) and hasattr(cfg, "model"):
            model_candidate = cfg.model
        plain = _plain_config(model_candidate)
        if isinstance(plain, Mapping):
            model_config = plain
        elif plain is not None:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="cfg.model"))
    return reference_state, model_config


def _load_state_file(checkpoint_path: str | PathLike[str]) -> dict[str, Tensor]:
    r"""Read one trusted local checkpoint and return its flat tensor mapping."""
    state, _ = _load_checkpoint(checkpoint_path)
    return state


def main(argv: Sequence[str] | None = None) -> None:
    r"""Run ESMFold v1 checkpoint conversion from the command line."""
    config = EsmFoldConvertConfig()
    config.parse(args=argv)
    if not config.checkpoint_path or not config.output_dir:
        fail("value_invalid", RequestRef("checkpoint_path", config.checkpoint_path))
    convert_esmfold_checkpoint(
        config.checkpoint_path,
        config.output_dir,
        esm_checkpoint_path=config.esm_checkpoint_path or None,
        repo_id=config.repo_id,
        push_to_hub=config.push_to_hub,
        token=config.token,
        private=config.private,
    )


if __name__ == "__main__":
    main()
