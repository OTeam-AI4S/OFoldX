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

r"""Checkpoint conversion for BioEmu."""

from __future__ import annotations

import copy
import re
import tempfile
from collections.abc import Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import Any, TypeVar, cast

import torch
import yaml
from chanfig import Config
from torch import Tensor

from ...data.tokenization import TOKENS
from ...errors import RequestRef, SourceRef, fail
from ..convert import ConvertConfig, canonical_word_embeddings, save_repository
from .config import (
    BioEmuConfig,
    BioEmuDenoiserConfig,
    BioEmuDpmConfig,
    BioEmuEmbeddingConfig,
    BioEmuHeunConfig,
    BioEmuPositionSdeConfig,
    BioEmuSamplingConfig,
    BioEmuScoreModelConfig,
    BioEmuSdeConfig,
    BioEmuSo3SdeConfig,
)
from .model import BioEmuModel
from .pipeline import BioEmuPipeline
from .processor import BioEmuProcessor

_ConfigT = TypeVar("_ConfigT", bound=Config)

#: Upstream BioEmu v1.2 residue-type labels 0..25 in canonical token spelling. Labels 0..23 and 25
#: match the released ``sample.py`` mapping; label 24 is ``J`` (rejected by upstream and OFoldX), and
#: labels 26..29 are unused padding in the upstream 30-row embedding tables.
_UPSTREAM_RESIDUE_TOKENS: tuple[str, ...] = (
    "X",
    *"ACDEFGHIKLMNPQRSTVWY",
    "U",
    "O",
    "B",
    "J",
    "Z",
)
_UPSTREAM_NODE_EMBED_ROWS = 30
_UPSTREAM_PAIR_EMBED_ROWS = 1000
_UPSTREAM_PAIR_BASE = 30

#: Source checkpoint/config keys mapped to canonical OFoldX configuration names.
_CONFIG_KEY_ALIASES: dict[str, str] = {
    "dim_model": "hidden_size",
    "dim_pair": "pair_size",
    "num_heads": "num_attention_heads",
    "dim_hidden": "intermediate_size",
    "num_buckets": "num_relative_position_buckets",
    "max_distance_relative": "max_relative_position_distance",
    "eps_t": "min_time",
    "min_t": "min_time",
    "max_t": "max_time",
    "N": "num_steps",
    "num_layers": "num_blocks",
    "noise": "noise_scale",
    "num_sigma": "num_noise_levels",
    "num_omega": "num_angle_bins",
    "omega_exponent": "angle_grid_exponent",
    "l_max": "max_fourier_degree",
    "sigma_min": "min_noise_std",
    "sigma_max": "max_noise_std",
    "tol": "tolerance",
    "s": "cosine_offset",
    "batch_size_100": "reference_batch_size",
}
_IGNORED_CONFIG_KEYS: frozenset[str] = frozenset({"dim_single_rep"})
_ALLOWED_TOP_LEVEL_KEYS: frozenset[str] = frozenset({"score_model", "sdes", "denoiser", "embedding", "sampling"})
_ALLOWED_SDES_KEYS: frozenset[str] = frozenset({"node_orientations", "pos"})
_ALLOWED_NESTED_DENOISER_KEYS: frozenset[str] = frozenset({"sampler", "kind", "dpm", "heun"})
_STEERING_CONFIG_KEYS: frozenset[str] = frozenset({"steering", "steering_config", "fk_potentials", "potentials"})

#: Upstream score-module parameter names mapped to canonical OFoldX names.
_STATIC_STATE_KEY_MAP: dict[str, str | None] = {
    "model_nn.step_emb.dummy": None,
    "model_nn.x1d_proj.0.weight": "score_module.single_norm.weight",
    "model_nn.x1d_proj.0.bias": "score_module.single_norm.bias",
    "model_nn.x1d_proj.1.weight": "score_module.single_projection.weight",
    "model_nn.x2d_proj.0.weight": "score_module.pair_norm.weight",
    "model_nn.x2d_proj.0.bias": "score_module.pair_norm.bias",
    "model_nn.x2d_proj.1.weight": "score_module.pair_projection.weight",
    "model_nn.rp_proj.relative_attention_bias.weight": "score_module.relative_position_bias.embedding.weight",
    "model_nn.st_module.diff_head.fc_t.0.weight": (
        "score_module.structure_module.diffusion_head.translation_head.input_norm.weight"
    ),
    "model_nn.st_module.diff_head.fc_t.0.bias": (
        "score_module.structure_module.diffusion_head.translation_head.input_norm.bias"
    ),
    "model_nn.st_module.diff_head.fc_t.1.weight": (
        "score_module.structure_module.diffusion_head.translation_head.hidden_projection.weight"
    ),
    "model_nn.st_module.diff_head.fc_t.1.bias": (
        "score_module.structure_module.diffusion_head.translation_head.hidden_projection.bias"
    ),
    "model_nn.st_module.diff_head.fc_t.3.weight": (
        "score_module.structure_module.diffusion_head.translation_head.output_projection.weight"
    ),
    "model_nn.st_module.diff_head.fc_t.3.bias": (
        "score_module.structure_module.diffusion_head.translation_head.output_projection.bias"
    ),
    "model_nn.st_module.diff_head.fc_eps.0.weight": (
        "score_module.structure_module.diffusion_head.rotation_head.input_norm.weight"
    ),
    "model_nn.st_module.diff_head.fc_eps.0.bias": (
        "score_module.structure_module.diffusion_head.rotation_head.input_norm.bias"
    ),
    "model_nn.st_module.diff_head.fc_eps.1.weight": (
        "score_module.structure_module.diffusion_head.rotation_head.hidden_projection.weight"
    ),
    "model_nn.st_module.diff_head.fc_eps.1.bias": (
        "score_module.structure_module.diffusion_head.rotation_head.hidden_projection.bias"
    ),
    "model_nn.st_module.diff_head.fc_eps.3.weight": (
        "score_module.structure_module.diffusion_head.rotation_head.output_projection.weight"
    ),
    "model_nn.st_module.diff_head.fc_eps.3.bias": (
        "score_module.structure_module.diffusion_head.rotation_head.output_projection.bias"
    ),
}

_LAYER_PATTERN = re.compile(r"^model_nn\.st_module\.encoder\.layers\.(\d+)\.(.+)$")
_LAYER_SUFFIX_MAP: dict[str, tuple[str, str | None]] = {
    "norm1.weight": ("attention_norm.weight", None),
    "norm1.bias": ("attention_norm.bias", None),
    "attn.scalar_query.weight": ("attention.scalar_query_projection.weight", None),
    "attn.scalar_key.weight": ("attention.scalar_key_projection.weight", None),
    "attn.scalar_value.weight": ("attention.scalar_value_projection.weight", None),
    "attn.pair_bias.weight": ("attention.pair_bias_projection.weight", None),
    "attn.point_query.weight": ("attention.point_query_projection.weight", None),
    "attn.point_key.weight": ("attention.point_key_projection.weight", None),
    "attn.point_value.weight": ("attention.point_value_projection.weight", None),
    "attn.trained_point_weight": ("attention.learned_point_weight", None),
    "attn.pair_value.weight": ("attention.pair_value_projection.weight", None),
    "attn.fc_out.weight": ("attention.output_projection.weight", None),
    "attn.fc_out.bias": ("attention.output_projection.bias", None),
    "norm2.weight": ("transition.input_norm.weight", None),
    "norm2.bias": ("transition.input_norm.bias", None),
    "ffn.ff.0.weight": ("transition.feed_forward.input_projection.weight", None),
    "ffn.ff.0.bias": ("transition.feed_forward.input_projection.bias", None),
    "ffn.ff.3.weight": ("transition.feed_forward.output_projection.weight", None),
    "ffn.ff.3.bias": ("transition.feed_forward.output_projection.bias", None),
    "x1d_mul.weight": ("single_residue_multiplier.weight", "residue"),
    "x1d_add.weight": ("single_residue_bias.weight", "residue"),
    "x2d_mul.weight": ("pair_residue_multiplier.weight", "pair"),
    "x2d_add.weight": ("pair_residue_bias.weight", "pair"),
    "alpha_1d": ("single_residue_scale", None),
    "alpha_2d": ("pair_residue_scale", None),
}

_UPSTREAM_LICENSE = """    MIT License

    Copyright (c) Microsoft Corporation.

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE
"""


class BioEmuConvertConfig(ConvertConfig):
    r"""
    CLI configuration for converting a BioEmu checkpoint into an OFoldX repository.

    Attributes:
        config_path: Path to the upstream ``config.yaml`` accompanying the checkpoint.
    """

    config_path: str = ""


def convert_bioemu_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    config: BioEmuConfig | None = None,
    config_path: str | PathLike[str] | None = None,
    repo_id: str | None = None,
    push_to_hub: bool | None = None,
    token: str | None = None,
    private: bool = False,
) -> None:
    r"""
    Convert a released BioEmu checkpoint and write an OFoldX repository.

    Args:
        checkpoint_path: Path to the released BioEmu ``checkpoint.ckpt``.
        output_dir: Path to the local output repository.
        config: Optional explicit model configuration overriding YAML parsing.
        config_path: Optional path to the accompanying upstream ``config.yaml``.
        repo_id: Optional Hub repository to upload after writing locally.
        push_to_hub: Whether to upload to ``repo_id``. Defaults to uploading when ``repo_id`` is given.
        token: Optional Hugging Face token.
        private: Whether a newly created Hub repository is private.
    """
    model = convert_bioemu_model(
        checkpoint_path,
        config=config,
        config_path=config_path,
    )
    pipeline = BioEmuPipeline(
        model=model,
        processor=BioEmuProcessor.from_model(model),
    )
    with tempfile.TemporaryDirectory(prefix="ofoldx-bioemu-license-") as temporary:
        license_path = Path(temporary) / "LICENSE"
        license_path.write_text(_UPSTREAM_LICENSE, encoding="utf-8")
        save_repository(
            pipeline,
            output_dir,
            family="bioemu",
            license_files=(license_path,),
            repo_id=repo_id,
            push_to_hub=push_to_hub,
            token=token,
            private=private,
        )


def convert_bioemu_model(
    checkpoint_path: str | PathLike[str],
    *,
    config: BioEmuConfig | None = None,
    config_path: str | PathLike[str] | None = None,
) -> BioEmuModel:
    r"""
    Convert a released BioEmu checkpoint and return the loaded model.

    Args:
        checkpoint_path: Path to the released BioEmu ``checkpoint.ckpt``.
        config: Optional explicit model configuration overriding YAML parsing.
        config_path: Optional path to the upstream ``config.yaml``, mutually exclusive with
            ``config``.

    Returns:
        The BioEmu model with strictly loaded weights in evaluation mode.
    """
    explicit_disable = config is not None and not config.score_model.extra_residue_embeds
    if config is None:
        selected_path = config_path
        if selected_path is None:
            config = BioEmuConfig()
        else:
            raw_config = _read_config_mapping(selected_path)
            config = _parse_bioemu_config(raw_config)
            score_raw = raw_config.get("score_model")
            explicit_disable = (
                isinstance(score_raw, Mapping)
                and "extra_residue_embeds" in score_raw
                and not bool(score_raw["extra_residue_embeds"])
            )
    elif config_path is not None:
        fail(
            "value_invalid",
            RequestRef("config", "explicit and path both supplied"),
            expected="exactly one configuration source",
        )
    reference_state = _load_reference_state(checkpoint_path)
    has_residue_embeddings = _reference_has_residue_embeddings(reference_state)
    if has_residue_embeddings and not config.score_model.extra_residue_embeds:
        if explicit_disable:
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item="extra_residue_embeds"),
                reason="checkpoint contains residue embeddings but config disables them",
            )
        config = copy.deepcopy(config)
        config.score_model.extra_residue_embeds = True
    with torch.device("meta"):
        model = BioEmuModel(config)
    translated = translate_bioemu_state(model, reference_state)
    model.load_state_dict(translated, strict=True, assign=True)
    model.eval()
    return model


def translate_bioemu_state(
    model: BioEmuModel,
    reference_state: Mapping[str, Tensor],
) -> dict[str, Tensor]:
    r"""
    Validate and translate a released BioEmu state dictionary to canonical OFoldX keys.

    Args:
        model: Target model whose architecture determines the accepted parameter names.
        reference_state: Released parameter mapping returned by :func:`_load_reference_state`.

    Returns:
        Mapping from canonical OFoldX parameter names to checkpoint tensors with every source key
        consumed. Token-indexed residue embeddings are expanded from the source 30-label tables
        onto the canonical 72-class token and 72 x 72 ordered-pair axes with
        ``canonical_word_embeddings``.

    Raises:
        InvalidRequestError: ``checkpoint_invalid`` for missing, unexpected, or shape-incompatible
            keys or tensors.
    """
    target_state = model.state_dict()
    target_keys = tuple(target_state)
    target = set(target_keys)
    converted: dict[str, Tensor] = {}
    for source_key, value in reference_state.items():
        translation = _translate_source_key(source_key)
        if translation is None:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
        target_key, transform = translation
        if target_key is None:
            continue
        if target_key not in target:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key), target=target_key)
        if target_key in converted:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key), target=target_key)
        tensor = _convert_embedding_tensor(source_key, target_key, value, transform)
        expected = tuple(target_state[target_key].shape)
        if tuple(tensor.shape) != expected:
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item=source_key),
                expected=expected,
                shape=tuple(tensor.shape),
            )
        converted[target_key] = tensor
    missing = sorted(target.difference(converted))
    if missing:
        fail(
            "checkpoint_invalid",
            *(SourceRef("checkpoint", 0, item=key) for key in missing[:20]),
            missing=len(missing),
        )
    return {key: converted[key] for key in target_keys}


def _load_reference_state(checkpoint_path: str | PathLike[str]) -> dict[str, Tensor]:
    r"""
    Load a released BioEmu checkpoint state on CPU with safe tensor-only decoding.

    Args:
        checkpoint_path: Path to the released ``checkpoint.ckpt`` file.

    Returns:
        The tensor state keyed by source parameter names after wrapper-prefix removal.

    Raises:
        InvalidRequestError: ``checkpoint_invalid`` when the file is missing, is not a tensor
            mapping, contains duplicate keys after prefix removal, or has non-tensor entries.
    """
    path = Path(checkpoint_path).expanduser()
    if not path.is_file():
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=str(path)), reason="file not found")
    try:
        loaded = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except Exception as error:
        fail(
            "checkpoint_invalid",
            SourceRef("checkpoint", 0, item=str(path)),
            reason=type(error).__name__,
        )
    selected = _select_state_mapping(loaded)
    reference_state: dict[str, Tensor] = {}
    for source_key, value in selected.items():
        if not isinstance(source_key, str) or not isinstance(value, Tensor):
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=str(source_key)))
        key = _strip_wrapper_prefixes(source_key)
        if key in reference_state:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=key))
        reference_state[key] = value
    return reference_state


def _parse_bioemu_config(raw: Mapping[str, Any] | None) -> BioEmuConfig:
    r"""
    Parse an upstream BioEmu or OFoldX configuration mapping.

    Args:
        raw: Decoded YAML mapping containing at least the upstream ``score_model`` and optional
            ``sdes``, ``denoiser``, ``embedding``, and ``sampling`` sections.

    Returns:
        Complete BioEmu configuration with omitted sections filled from OFoldX defaults.
    """
    values = {} if raw is None else dict(raw)
    _reject_steering(values, location="config")
    for key, value in values.items():
        if not isinstance(key, str):
            fail("value_invalid", RequestRef("config", str(key)))
        if key == "_target_":
            fail(
                "value_invalid",
                RequestRef("config._target_", str(value)),
                expected="model configuration sections",
            )
        if key.startswith("_"):
            continue
        if key not in _ALLOWED_TOP_LEVEL_KEYS:
            fail(
                "value_invalid",
                RequestRef(f"config.{key}", str(value)),
                expected="known config key",
            )
    config = BioEmuConfig()
    if values.get("score_model") is not None:
        config.score_model = _parse_section(values.get("score_model"), BioEmuScoreModelConfig, "score_model")
    if values.get("sdes") is not None:
        config.sdes = _parse_sdes(values.get("sdes"))
    denoiser = _parse_denoiser(values.get("denoiser"))
    if denoiser is not None:
        config.denoiser = denoiser
    if values.get("embedding") is not None:
        config.embedding = _parse_section(values.get("embedding"), BioEmuEmbeddingConfig, "embedding")
    if values.get("sampling") is not None:
        config.sampling = _parse_section(values.get("sampling"), BioEmuSamplingConfig, "sampling")
    return config


def _load_bioemu_config(config_path: str | PathLike[str]) -> BioEmuConfig:
    r"""Read and parse an upstream BioEmu ``config.yaml`` file."""
    return _parse_bioemu_config(_read_config_mapping(config_path))


def _read_config_mapping(config_path: str | PathLike[str]) -> Mapping[str, Any]:
    r"""Read and validate an upstream BioEmu ``config.yaml`` mapping."""
    path = Path(config_path).expanduser()
    if not path.is_file():
        fail("value_invalid", RequestRef("config_path", str(path)), reason="file not found")
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, Mapping):
        fail("value_invalid", RequestRef("config_path", str(path)), expected="mapping")
    return cast(Mapping[str, Any], loaded)


def _select_state_mapping(loaded: object) -> Mapping[object, object]:
    r"""Unwrap common training checkpoint containers until a tensor state mapping is reached."""
    candidate: object = loaded
    for _ in range(4):
        if not isinstance(candidate, Mapping):
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="state_dict"))
        mapping = cast(Mapping[object, object], candidate)
        if mapping and all(isinstance(value, Tensor) for value in mapping.values()):
            return mapping
        nested = None
        for key in ("state_dict", "model_state_dict", "model", "weights", "state"):
            value = mapping.get(key)
            if isinstance(value, Mapping):
                nested = value
                break
        if nested is None:
            return mapping
        candidate = nested
    if not isinstance(candidate, Mapping):
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="state_dict"))
    return cast(Mapping[object, object], candidate)


def _strip_wrapper_prefixes(key: str) -> str:
    r"""Remove distributed, compiled, and wrapper module prefixes from a checkpoint key."""
    cleaned = key
    changed = True
    prefixes = ("module.", "_orig_mod.", "model.")
    while changed:
        changed = False
        for prefix in prefixes:
            if cleaned.startswith(prefix):
                cleaned = cleaned[len(prefix) :]
                changed = True
    return cleaned


def _normalized_source_key(key: str) -> str:
    r"""Normalize source wrapper prefixes to the released ``model_nn`` layout."""
    cleaned = _strip_wrapper_prefixes(key)
    if cleaned.startswith("score_model."):
        cleaned = cleaned[len("score_model.") :]
    if cleaned.startswith("model_nn.model_nn."):
        cleaned = cleaned[len("model_nn.") :]
    if not cleaned.startswith("model_nn."):
        cleaned = f"model_nn.{cleaned}"
    return cleaned


def _translate_source_key(source_key: str) -> tuple[str | None, str | None] | None:
    r"""Translate one released checkpoint key to a canonical target key and tensor transform."""
    key = _normalized_source_key(source_key)
    if key in _STATIC_STATE_KEY_MAP:
        return _STATIC_STATE_KEY_MAP[key], None
    match = _LAYER_PATTERN.match(key)
    if match is not None:
        index, suffix = match.groups()
        mapped = _LAYER_SUFFIX_MAP.get(suffix)
        if mapped is not None:
            target_suffix, transform = mapped
            return f"score_module.structure_module.encoder.blocks.{index}.{target_suffix}", transform
    return None


def _reference_has_residue_embeddings(reference_state: Mapping[str, Tensor]) -> bool:
    r"""Return whether the source state contains learned residue or residue-pair embeddings."""
    for source_key in reference_state:
        key = _normalized_source_key(source_key)
        match = _LAYER_PATTERN.match(key)
        if match is not None and match.group(2) in {
            "x1d_mul.weight",
            "x1d_add.weight",
            "x2d_mul.weight",
            "x2d_add.weight",
        }:
            return True
    return False


def _convert_embedding_tensor(
    source_key: str,
    target_key: str,
    value: Tensor,
    transform: str | None,
) -> Tensor:
    r"""Apply a token-axis transform declared by the source-key translation."""
    if transform == "residue":
        return _expand_residue_embedding(source_key, value)
    if transform == "pair":
        return _expand_pair_embedding(source_key, value)
    if transform is not None:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key), target=target_key)
    return value


def _expand_residue_embedding(key: str, value: Tensor) -> Tensor:
    r"""Expand one upstream 30-slot residue embedding table to ``len(TOKENS)`` canonical classes."""
    if value.ndim != 2 or value.shape[0] != _UPSTREAM_NODE_EMBED_ROWS:
        fail(
            "checkpoint_invalid",
            SourceRef("checkpoint", 0, item=key),
            expected=_UPSTREAM_NODE_EMBED_ROWS,
            shape=tuple(value.shape),
        )
    source = value[: len(_UPSTREAM_RESIDUE_TOKENS)]
    (converted,) = canonical_word_embeddings(source, vocabulary=_UPSTREAM_RESIDUE_TOKENS)
    return converted.contiguous()


def _expand_pair_embedding(key: str, value: Tensor) -> Tensor:
    r"""Expand one upstream 1000-row pair table (30 x 30 + padding) to the canonical 72 x 72 pair axis."""
    if value.ndim != 2 or value.shape[0] != _UPSTREAM_PAIR_EMBED_ROWS:
        fail(
            "checkpoint_invalid",
            SourceRef("checkpoint", 0, item=key),
            expected=_UPSTREAM_PAIR_EMBED_ROWS,
            shape=tuple(value.shape),
        )
    width = value.shape[1]
    table = value[: _UPSTREAM_PAIR_BASE * _UPSTREAM_PAIR_BASE].reshape(
        _UPSTREAM_PAIR_BASE,
        _UPSTREAM_PAIR_BASE,
        width,
    )
    labels = len(_UPSTREAM_RESIDUE_TOKENS)
    block = table[:labels, :labels]
    (right,) = canonical_word_embeddings(block, vocabulary=_UPSTREAM_RESIDUE_TOKENS, dim=1)
    (converted,) = canonical_word_embeddings(right, vocabulary=_UPSTREAM_RESIDUE_TOKENS, dim=0)
    return converted.reshape(len(TOKENS) * len(TOKENS), width).contiguous()


def _canonical_config_key(key: str, allowed: set[str]) -> str:
    r"""Map a source checkpoint configuration key to its canonical OFoldX name."""
    if key in allowed:
        return key
    if key == "kind" and "sampler" in allowed:
        return "sampler"
    alias = _CONFIG_KEY_ALIASES.get(key)
    if alias is not None and alias in allowed:
        return alias
    return key


def _parse_section(raw: object, config_type: type[_ConfigT], location: str) -> _ConfigT:
    r"""Instantiate a config section from a mapping, ignoring Hydra metadata keys."""
    if raw is None:
        return config_type()
    if not isinstance(raw, Mapping):
        fail("value_invalid", RequestRef(location, type(raw).__name__), expected="mapping")
    defaults = config_type()
    allowed = set(dict(defaults))
    filtered: dict[str, Any] = {}
    for key, value in raw.items():
        if not isinstance(key, str):
            fail("value_invalid", RequestRef(location, str(key)))
        if key.startswith("_"):
            continue
        if key in _IGNORED_CONFIG_KEYS:
            continue
        key = _canonical_config_key(key, allowed)
        if key not in allowed:
            fail(
                "value_invalid",
                RequestRef(f"{location}.{key}", str(value)),
                expected="known config key",
            )
        filtered[key] = value
    return config_type(filtered)


def _reject_steering(raw: Mapping[str, Any], *, location: str) -> None:
    r"""Reject explicit steering sections and upstream Feynman--Kac/SMC steering markers."""
    for key in raw:
        if isinstance(key, str) and key in _STEERING_CONFIG_KEYS:
            fail(
                "value_invalid",
                RequestRef(f"{location}.{key}", str(raw[key])),
                expected="unsteered BioEmu configuration",
            )
    target = raw.get("_target_")
    if target is not None and any(token in str(target).lower() for token in ("fkc", "smc", "steering")):
        fail(
            "value_invalid",
            RequestRef(f"{location}._target_", str(target)),
            expected="unsteered dpm or heun denoiser",
        )


def _parse_sdes(raw: object) -> BioEmuSdeConfig:
    r"""Parse the SO(3) and position corruption-process sections."""
    if raw is None:
        return BioEmuSdeConfig()
    if not isinstance(raw, Mapping):
        fail("value_invalid", RequestRef("sdes", type(raw).__name__), expected="mapping")
    _reject_steering(raw, location="sdes")
    for key in raw:
        if not isinstance(key, str):
            fail("value_invalid", RequestRef("sdes", str(key)))
        if key.startswith("_"):
            continue
        if key not in _ALLOWED_SDES_KEYS:
            fail(
                "value_invalid",
                RequestRef(f"sdes.{key}", str(raw[key])),
                expected="known sdes key",
            )
    node_raw = raw.get("node_orientations", {})
    position_raw = raw.get("pos", {})
    sdes = BioEmuSdeConfig()
    sdes.node_orientations = _parse_section(node_raw, BioEmuSo3SdeConfig, "sdes.node_orientations")
    sdes.pos = _parse_section(position_raw, BioEmuPositionSdeConfig, "sdes.pos")
    return sdes


def _parse_denoiser(raw: object) -> BioEmuDenoiserConfig | None:
    r"""Parse an OFoldX-style nested or upstream Hydra denoiser configuration."""
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        fail("value_invalid", RequestRef("denoiser", type(raw).__name__), expected="mapping")
    _reject_steering(raw, location="denoiser")
    target = str(raw.get("_target_", ""))
    if "sampler" in raw or "kind" in raw or "dpm" in raw or "heun" in raw:
        for key, value in raw.items():
            if not isinstance(key, str):
                fail("value_invalid", RequestRef("denoiser", str(key)))
            if key.startswith("_"):
                continue
            if key not in _ALLOWED_NESTED_DENOISER_KEYS:
                fail(
                    "value_invalid",
                    RequestRef(f"denoiser.{key}", str(value)),
                    expected="known denoiser key",
                )
        denoiser = BioEmuDenoiserConfig()
        if "sampler" in raw:
            denoiser.sampler = str(raw["sampler"])
        elif "kind" in raw:
            denoiser.sampler = str(raw["kind"])
        if not denoiser.sampler:
            denoiser.sampler = "dpm"
        if "dpm" in raw and raw["dpm"] is not None:
            denoiser.dpm = _parse_section(raw["dpm"], BioEmuDpmConfig, "denoiser.dpm")
        if "heun" in raw and raw["heun"] is not None:
            denoiser.heun = _parse_section(raw["heun"], BioEmuHeunConfig, "denoiser.heun")
        return denoiser
    sampler = "heun" if "heun" in target.lower() else "dpm"
    denoiser = BioEmuDenoiserConfig(sampler=sampler)
    parameters = {key: value for key, value in raw.items() if not str(key).startswith("_")}
    if sampler == "heun":
        denoiser.heun = _parse_section(parameters, BioEmuHeunConfig, "denoiser.heun")
    else:
        denoiser.dpm = _parse_section(parameters, BioEmuDpmConfig, "denoiser.dpm")
    return denoiser


def main(argv: Sequence[str] | None = None) -> None:
    r"""Run BioEmu checkpoint conversion from the command line."""
    config = BioEmuConvertConfig()
    config.parse(args=argv)
    if not config.checkpoint_path:
        fail(
            "checkpoint_invalid",
            SourceRef("checkpoint", 0, item="checkpoint_path"),
            reason="required",
        )
    if not config.output_dir:
        fail(
            "checkpoint_invalid",
            SourceRef("checkpoint", 0, item="output_dir"),
            reason="required",
        )
    convert_bioemu_checkpoint(
        config.checkpoint_path,
        config.output_dir,
        config_path=config.config_path or None,
        repo_id=config.repo_id,
        push_to_hub=config.push_to_hub,
        token=config.token,
        private=config.private,
    )


if __name__ == "__main__":
    main()
