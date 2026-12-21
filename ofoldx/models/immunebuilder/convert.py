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

r"""Checkpoint conversion for ImmuneBuilder."""

from __future__ import annotations

import re
import tempfile
from collections.abc import Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import cast

import torch
from torch import Tensor

from ...data.tokenization import TOKENS
from ...errors import RequestRef, SourceRef, fail
from ..convert import ConvertConfig, canonical_word_embeddings, save_repository
from .config import (
    IMMUNEBUILDER_EMBEDDING_SIZES,
    IMMUNEBUILDER_VARIANTS,
    ABodyBuilder2Config,
    ImmuneBuilderConfig,
    NanoBodyBuilder2Config,
    TCRBuilder2Config,
    TCRBuilder2PlusConfig,
)
from .model import (
    ABodyBuilder2Model,
    ImmuneBuilderModel,
    NanoBodyBuilder2Model,
    TCRBuilder2Model,
    TCRBuilder2PlusModel,
)
from .pipeline import (
    ABodyBuilder2Pipeline,
    ImmuneBuilderPipeline,
    NanoBodyBuilder2Pipeline,
    TCRBuilder2Pipeline,
    TCRBuilder2PlusPipeline,
)
from .processor import (
    ABodyBuilder2Processor,
    ImmuneBuilderProcessor,
    NanoBodyBuilder2Processor,
    TCRBuilder2PlusProcessor,
    TCRBuilder2Processor,
)

_CHECKPOINT_PATTERN = re.compile(r"^(antibody_model|nanobody_model|tcr2_model|tcr_model)_(\d+)$")
_VARIANT_CHECKPOINT_STEMS: dict[str, str] = {
    "antibody": "antibody_model",
    "nanobody": "nanobody_model",
    "tcr": "tcr2_model",
    "tcr_plus": "tcr_model",
}
_STEM_VARIANTS: dict[str, str] = {stem: variant for variant, stem in _VARIANT_CHECKPOINT_STEMS.items()}
_VARIANT_CONFIGS: dict[str, type[ImmuneBuilderConfig]] = {
    "antibody": ABodyBuilder2Config,
    "nanobody": NanoBodyBuilder2Config,
    "tcr": TCRBuilder2Config,
    "tcr_plus": TCRBuilder2PlusConfig,
}
_VARIANT_MODELS: dict[type[ImmuneBuilderConfig], type[ImmuneBuilderModel]] = {
    ABodyBuilder2Config: ABodyBuilder2Model,
    NanoBodyBuilder2Config: NanoBodyBuilder2Model,
    TCRBuilder2Config: TCRBuilder2Model,
    TCRBuilder2PlusConfig: TCRBuilder2PlusModel,
}

#: Released ImmuneBuilder node-feature vocabulary: 20 amino acids in ``ARNDCQEGHILKMFPSTWYV`` order followed by an
#: unknown-residue channel, then two chain-region channels.
_SOURCE_TOKENS = tuple("ARNDCQEGHILKMFPSTWYVX")
_SOURCE_ALIASES = {"OTHER": "X"}
_SOURCE_AMINO_ACID_CHANNELS = len(_SOURCE_TOKENS)
_SOURCE_REGION_CHANNELS = 2
_SOURCE_NODE_DIM = _SOURCE_AMINO_ACID_CHANNELS + _SOURCE_REGION_CHANNELS
_CANONICAL_NODE_DIM = len(TOKENS) + _SOURCE_REGION_CHANNELS


_UPSTREAM_LICENSE = """BSD 3-Clause License

Copyright (c) 2022, Brennan Abanades Kenyon
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""

_MEMBER_KEY_MAP: dict[str, str] = {
    "node_embed.weight": "node_projection.weight",
    "node_embed.bias": "node_projection.bias",
    "edge_embed.weight": "edge_projection.weight",
    "edge_embed.bias": "edge_projection.bias",
}
_BLOCK_KEY_MAP: dict[str, str] = {
    "IPA.point_weight": "attention.trainable_point_weights",
    "IPA.to_scalar_qkv.weight": "attention.scalar_qkv_projection.weight",
    "IPA.to_vector_qk.weight": "attention.point_qk_projection.weight",
    "IPA.to_vector_v.weight": "attention.point_value_projection.weight",
    "IPA.to_scalar_edge_attention_bias.weight": "attention.edge_bias_projection.weight",
    "IPA.final_linear.weight": "attention.output_projection.weight",
    "IPA.final_linear.bias": "attention.output_projection.bias",
    "norm1.1.weight": "attention_norm.weight",
    "norm1.1.bias": "attention_norm.bias",
    "norm2.1.weight": "transition_norm.weight",
    "norm2.1.bias": "transition_norm.bias",
    "residual.0.weight": "transition.input_projection.weight",
    "residual.0.bias": "transition.input_projection.bias",
    "residual.2.weight": "transition.intermediate_projections.0.weight",
    "residual.2.bias": "transition.intermediate_projections.0.bias",
    "residual.4.weight": "transition.output_projection.weight",
    "residual.4.bias": "transition.output_projection.bias",
    "torsion_angles.residual1.0.weight": "torsion_head.first_residual.input_projection.weight",
    "torsion_angles.residual1.0.bias": "torsion_head.first_residual.input_projection.bias",
    "torsion_angles.residual1.2.weight": "torsion_head.first_residual.intermediate_projections.0.weight",
    "torsion_angles.residual1.2.bias": "torsion_head.first_residual.intermediate_projections.0.bias",
    "torsion_angles.residual1.4.weight": "torsion_head.first_residual.output_projection.weight",
    "torsion_angles.residual1.4.bias": "torsion_head.first_residual.output_projection.bias",
    "torsion_angles.residual2.0.weight": "torsion_head.second_residual.input_projection.weight",
    "torsion_angles.residual2.0.bias": "torsion_head.second_residual.input_projection.bias",
    "torsion_angles.residual2.2.weight": "torsion_head.second_residual.intermediate_projections.0.weight",
    "torsion_angles.residual2.2.bias": "torsion_head.second_residual.intermediate_projections.0.bias",
    "torsion_angles.residual2.4.weight": "torsion_head.second_residual.output_projection.weight",
    "torsion_angles.residual2.4.bias": "torsion_head.second_residual.output_projection.bias",
    "torsion_angles.final_pred.1.weight": "torsion_head.output_projection.weight",
    "torsion_angles.final_pred.1.bias": "torsion_head.output_projection.bias",
    "backbone_update.to_correction.weight": "backbone_update.update_projection.weight",
    "backbone_update.to_correction.bias": "backbone_update.update_projection.bias",
}
_SOURCE_LAYER_PATTERN = re.compile(r"^layers\.(\d+)\.(.+)$")


class ImmuneBuilderConvertConfig(ConvertConfig):
    r"""
    Configuration for converting released ImmuneBuilder checkpoints into OFoldX repositories.

    Attributes:
        variant: Optional variant override. ``None`` infers the variant from checkpoint file names.
        model_ids: Optional ordered one-based checkpoint member identifiers to convert from a directory.
    """

    variant: str | None = None
    model_ids: list[int] | None = None


def convert_immunebuilder_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    config: ImmuneBuilderConfig | None = None,
    variant: str | None = None,
    model_ids: Sequence[int] | None = None,
    repo_id: str | None = None,
    push_to_hub: bool | None = None,
    token: str | None = None,
    private: bool = False,
) -> None:
    r"""
    Convert released ImmuneBuilder checkpoints and write an OFoldX repository.

    Args:
        checkpoint_path: One per-model checkpoint file or a directory holding all configured ensemble members.
        output_dir: Local destination repository directory.
        config: Optional architecture override.
        variant: Optional variant override.
        model_ids: Optional ordered one-based member identifiers to select from a checkpoint directory.
        repo_id: Optional Hub repository receiving the saved repository.
        push_to_hub: Whether to upload after saving.
        token: Optional Hugging Face token.
        private: Whether a newly created Hub repository is private.
    """
    model = convert_immunebuilder_model(checkpoint_path, config=config, variant=variant, model_ids=model_ids)
    pipeline = _pipeline_for_model(model)
    with tempfile.TemporaryDirectory() as temporary:
        license_path = Path(temporary) / "LICENSE"
        license_path.write_text(_UPSTREAM_LICENSE, encoding="utf-8")
        save_repository(
            pipeline,
            output_dir,
            family="immunebuilder",
            license_files=(license_path,),
            repo_id=repo_id,
            push_to_hub=push_to_hub,
            token=token,
            private=private,
        )


def convert_immunebuilder_model(
    checkpoint_path: str | PathLike[str],
    *,
    config: ImmuneBuilderConfig | None = None,
    variant: str | None = None,
    model_ids: Sequence[int] | None = None,
) -> ImmuneBuilderModel:
    r"""
    Convert one released checkpoint file or a directory of ensemble files into a strict-loaded model.

    Args:
        checkpoint_path: One per-model checkpoint file or a directory holding all configured members.
        config: Optional architecture override. When omitted, the variant and member widths are inferred from the
            checkpoint names.
        variant: Optional canonical variant override.
        model_ids: Optional ordered one-based member identifiers to select from a checkpoint directory.

    Returns:
        An evaluation-mode ImmuneBuilder model with all ensemble weights strictly restored.

    Notes:
        Raw per-member parameter names are translated to the native ``members.{i}.*`` hierarchy here. The released
        23-channel node projection is expanded onto the canonical 74-channel token axis with the two chain-region
        channels preserved. Missing, zero-byte, and ``EMPTY`` placeholder files are rejected.
    """
    path = Path(checkpoint_path).expanduser()
    resolved_config, entries = _resolve_config(path, config=config, variant=variant, model_ids=model_ids)
    resolved_config.validate()
    model_class = _model_class(resolved_config)
    with torch.device("meta"):
        model = model_class(resolved_config)
    assert resolved_config.embedding_sizes is not None
    configured_members = len(resolved_config.embedding_sizes)
    if len(entries) != configured_members:
        _checkpoint_error(
            str(path),
            reason="checkpoint count does not match configured ensemble size",
            expected=configured_members,
            actual=len(entries),
        )
    combined: dict[str, Tensor] = {}
    for (_model_id, member_path), member_index in zip(entries, range(configured_members), strict=True):
        state = load_checkpoint(member_path)
        if any(key.startswith("members.") for key in state):
            translated = _translate_ensemble(model, state)
            prefix = f"members.{member_index}."
            if not translated or not all(key.startswith(prefix) for key in translated):
                _checkpoint_error(
                    str(member_path),
                    reason="prefixed checkpoint does not match its ensemble member index",
                    model_index=member_index,
                )
            combined.update(translated)
            continue
        combined.update(_translate_raw_module(model, state, model_index=member_index))
    expected_full = model.state_dict()
    missing = sorted(set(expected_full) - set(combined))
    unexpected = sorted(set(combined) - set(expected_full))
    if missing:
        _checkpoint_error(missing[0], reason="missing ensemble parameter")
    if unexpected:
        _checkpoint_error(unexpected[0], reason="unexpected ensemble parameter")
    for key, expected_tensor in expected_full.items():
        tensor = combined[key]
        if tuple(tensor.shape) != tuple(expected_tensor.shape):
            _checkpoint_error(key, expected=tuple(expected_tensor.shape), actual=tuple(tensor.shape))
    model.load_state_dict(combined, strict=True, assign=True)
    model.eval()
    return model


def translate_immunebuilder_state(
    model: ImmuneBuilderModel,
    reference_state: Mapping[str, Tensor],
) -> dict[str, Tensor]:
    r"""
    Translate one raw upstream per-member state mapping to canonical member-0 keys.

    Args:
        model: Target ImmuneBuilder ensemble model whose configuration sizes and names member 0.
        reference_state: Raw upstream per-model state mapping loaded from one checkpoint file.

    Returns:
        State dict keyed by native ``members.0.*`` names.

    Notes:
        The released 23-channel node projection is translated to ``node_projection.weight`` and expanded onto the
        74-channel canonical token axis with the two chain-region channels preserved; an already canonical
        74-column weight is accepted unchanged.

    Raises:
        ContradictionError: ``checkpoint_invalid`` for missing, unexpected, malformed, or wrongly shaped keys.
    """
    if not isinstance(model, ImmuneBuilderModel):
        fail("value_invalid", RequestRef("model", type(model).__name__), expected="ImmuneBuilderModel")
    if not isinstance(reference_state, Mapping):
        fail("value_invalid", RequestRef("reference_state", type(reference_state).__name__), expected="Mapping")
    return _translate_raw_module(model, reference_state, model_index=0)


def load_checkpoint(
    checkpoint_path: str | PathLike[str],
    *,
    map_location: str | torch.device = "cpu",
) -> dict[str, Tensor]:
    r"""
    Strictly load one released ImmuneBuilder model checkpoint.

    Args:
        checkpoint_path: Path to one upstream per-model checkpoint file.
        map_location: Device or location spec passed to ``torch.load``.

    Returns:
        Mapping of upstream parameter names to tensors.

    Raises:
        ContradictionError: ``checkpoint_invalid`` for a missing file, zero-byte file, an ``EMPTY`` placeholder,
            a malformed container, or an empty tensor mapping.
    """
    path = Path(checkpoint_path).expanduser()
    _reject_empty_path(path)
    try:
        loaded = torch.load(path, map_location=map_location, weights_only=True)
    except Exception as error:
        _checkpoint_error(str(path), reason=str(error))
    return _select_state_dict(loaded)


def _convert_original_state_dict_key(key: str, member_index: int = 0) -> str:
    r"""
    Translate one raw per-member parameter key to its canonical ensemble-prefixed key.

    Args:
        key: Raw upstream per-member parameter name, or an already canonical ``members.{i}.*`` key.
        member_index: Zero-based ensemble member index used for an untranslated parameter name.

    Returns:
        Canonical model state-dictionary key prefixed with ``members.{member_index}.``.
    """
    if not isinstance(key, str) or not key:
        fail("value_invalid", RequestRef("key", str(key)))
    if not isinstance(member_index, int) or isinstance(member_index, bool) or member_index < 0:
        fail("value_invalid", RequestRef("member_index", str(member_index)), minimum=0)
    if key.startswith("members."):
        parts = key.split(".", 2)
        if len(parts) < 3 or not parts[1].isdigit():
            _checkpoint_error(key, reason="malformed ensemble key")
        return f"members.{int(parts[1])}.{_convert_member_key(parts[2])}"
    return f"members.{member_index}.{_convert_member_key(key)}"


def _convert_member_key(key: str) -> str:
    r"""Translate one per-member upstream or canonical parameter name to its canonical name."""
    if key in _MEMBER_KEY_MAP:
        return _MEMBER_KEY_MAP[key]
    match = _SOURCE_LAYER_PATTERN.match(key)
    if match is not None:
        block_index, suffix = match.groups()
        mapped = _BLOCK_KEY_MAP.get(suffix)
        if mapped is not None:
            return f"blocks.{block_index}.{mapped}"
    return key


def _checkpoint_error(item: str, **detail: object) -> None:
    r"""Raise a structured ``checkpoint_invalid`` error for ``item``."""
    fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=item), **detail)


def _reject_empty_path(path: Path) -> None:
    r"""Reject missing, zero-byte, and ``EMPTY`` placeholder checkpoint files."""
    if not path.is_file():
        _checkpoint_error(str(path), reason="checkpoint file is missing")
    if path.stat().st_size == 0:
        _checkpoint_error(str(path), reason="checkpoint file is empty")
    with path.open("rb") as handle:
        first_line = handle.readline().strip()
    if not first_line or first_line == b"EMPTY" or first_line.startswith(b"EMPTY"):
        _checkpoint_error(str(path), reason="checkpoint is an empty upstream placeholder")


def _select_state_dict(loaded: object) -> dict[str, Tensor]:
    r"""Extract and validate the tensor state mapping from a loaded checkpoint payload."""
    if not isinstance(loaded, Mapping):
        _checkpoint_error("state_dict", reason="checkpoint did not decode to a mapping")
    mapping = cast(Mapping[object, object], loaded)
    candidate: Mapping[object, object] = mapping
    if not (mapping and all(isinstance(key, str) and isinstance(value, Tensor) for key, value in mapping.items())):
        for wrapper in ("state_dict", "model_state_dict", "model", "params"):
            nested = mapping.get(wrapper)
            if (
                isinstance(nested, Mapping)
                and nested
                and all(isinstance(key, str) and isinstance(value, Tensor) for key, value in nested.items())
            ):
                candidate = nested
                break
    state = cast(Mapping[str, Tensor], candidate)
    if not state:
        _checkpoint_error("state_dict", reason="checkpoint state dict is empty")
    if not all(isinstance(key, str) and isinstance(value, Tensor) for key, value in state.items()):
        _checkpoint_error("state_dict", reason="checkpoint entries must map string keys to tensors")
    return {str(key): value for key, value in state.items()}


def _expected_module_state(model: ImmuneBuilderModel, model_index: int) -> dict[str, Tensor]:
    r"""Return the expected canonical state dictionary of ensemble member ``model_index``."""
    if model_index < 0 or model_index >= len(model.members):
        _checkpoint_error(f"members.{model_index}", ensemble_size=len(model.members))
    return model.members[model_index].state_dict()


def _validate_module_state(
    state: Mapping[str, Tensor],
    expected: Mapping[str, Tensor],
    *,
    model_index: int,
) -> None:
    r"""Validate one member's keys and shapes against the expected module state."""
    keys = set(state)
    expected_keys = set(expected)
    missing = sorted(expected_keys - keys)
    unexpected = sorted(keys - expected_keys)
    if missing:
        _checkpoint_error(missing[0], model_index=model_index, reason="missing parameter")
    if unexpected:
        _checkpoint_error(unexpected[0], model_index=model_index, reason="unexpected parameter")
    for key, expected_tensor in expected.items():
        actual = state[key]
        if not isinstance(actual, Tensor):
            _checkpoint_error(key, model_index=model_index, reason="checkpoint value is not a tensor")
        if tuple(actual.shape) != tuple(expected_tensor.shape):
            _checkpoint_error(
                key,
                model_index=model_index,
                expected=tuple(expected_tensor.shape),
                actual=tuple(actual.shape),
            )


def _canonicalize_node_projection_weight(weight: Tensor, *, model_index: int | None = None) -> Tensor:
    r"""
    Expand the released 23-channel node projection onto the 74-channel canonical token axis.

    The released projection consumes 21 residue one-hot channels (20 standard amino acids in
    ``ARNDCQEGHILKMFPSTWYV`` order plus an unknown-residue channel) and two chain-region channels. Its amino-acid
    columns are regenerated onto the 72 canonical ``TOKENS`` classes with ``canonical_word_embeddings`` (known classes
    copied, new classes drawn from N(0, 0.02), ambiguity codes averaged); the two chain-region columns are preserved
    at the end. An already canonical 74-column weight is returned as-is.
    """
    detail: dict[str, object] = {} if model_index is None else {"model_index": model_index}
    item = "node_projection.weight"
    if not isinstance(weight, Tensor):
        _checkpoint_error(item, reason="checkpoint value is not a tensor", **detail)
    if weight.ndim != 2:
        _checkpoint_error(
            item,
            reason="node projection weight must be two-dimensional",
            shape=tuple(weight.shape),
            **detail,
        )
    if weight.shape[1] == _CANONICAL_NODE_DIM:
        return weight
    if weight.shape[1] != _SOURCE_NODE_DIM:
        _checkpoint_error(
            item,
            reason="node projection width does not match the released or canonical input encoding",
            expected=_SOURCE_NODE_DIM,
            canonical=_CANONICAL_NODE_DIM,
            actual=int(weight.shape[1]),
            **detail,
        )
    amino_acid = weight[:, :_SOURCE_AMINO_ACID_CHANNELS]
    region = weight[:, _SOURCE_AMINO_ACID_CHANNELS:]
    (canonical_amino_acid,) = canonical_word_embeddings(
        amino_acid, vocabulary=_SOURCE_TOKENS, aliases=_SOURCE_ALIASES, dim=1
    )
    return torch.cat((canonical_amino_acid, region), dim=1).contiguous()


def _canonicalize_module_token_state(
    state: Mapping[str, Tensor], *, model_index: int | None = None
) -> dict[str, Tensor]:
    r"""Expand a per-model state's input token projection onto the canonical token axis, when present."""
    converted = dict(state)
    if "node_projection.weight" in converted:
        converted["node_projection.weight"] = _canonicalize_node_projection_weight(
            converted["node_projection.weight"], model_index=model_index
        )
    return converted


def _translate_raw_module(
    model: ImmuneBuilderModel,
    reference_state: Mapping[str, Tensor],
    *,
    model_index: int,
) -> dict[str, Tensor]:
    r"""Translate, canonicalize, validate, and prefix one raw per-model state mapping."""
    if not reference_state:
        _checkpoint_error("state_dict", reason="empty per-model state")
    if any(key.startswith("members.") for key in reference_state):
        _checkpoint_error(next(iter(reference_state)), reason="mixed raw and ensemble keys")
    translated: dict[str, Tensor] = {}
    for key, value in reference_state.items():
        if not isinstance(key, str):
            _checkpoint_error(str(key), model_index=model_index, reason="checkpoint key is not a string")
        target = _convert_member_key(key)
        if target in translated:
            _checkpoint_error(key, model_index=model_index, reason="duplicate translated parameter", target=target)
        translated[target] = value
    converted = _canonicalize_module_token_state(translated, model_index=model_index)
    expected = _expected_module_state(model, model_index)
    _validate_module_state(converted, expected, model_index=model_index)
    return {_convert_original_state_dict_key(key, member_index=model_index): converted[key] for key in expected}


def _translate_ensemble(
    model: ImmuneBuilderModel,
    reference_state: Mapping[str, Tensor],
) -> dict[str, Tensor]:
    r"""Canonicalize, validate, and re-key an already ensemble-prefixed state mapping."""
    groups: dict[int, dict[str, Tensor]] = {}
    for key, value in reference_state.items():
        if not isinstance(key, str) or not isinstance(value, Tensor):
            _checkpoint_error(str(key), reason="ensemble state must map strings to tensors")
        if not key.startswith("members."):
            _checkpoint_error(key, reason="mixed raw and ensemble keys")
        parts = key.split(".", 2)
        if len(parts) < 3 or not parts[1].isdigit():
            _checkpoint_error(key, reason="malformed ensemble key")
        model_index = int(parts[1])
        if model_index < 0 or model_index >= len(model.members):
            _checkpoint_error(key, ensemble_size=len(model.members))
        target = _convert_member_key(parts[2])
        member_state = groups.setdefault(model_index, {})
        if target in member_state:
            _checkpoint_error(key, model_index=model_index, reason="duplicate translated parameter", target=target)
        member_state[target] = value
    translated: dict[str, Tensor] = {}
    for model_index in sorted(groups):
        converted = _canonicalize_module_token_state(groups[model_index], model_index=model_index)
        expected = _expected_module_state(model, model_index)
        _validate_module_state(converted, expected, model_index=model_index)
        for key in expected:
            translated[f"members.{model_index}.{key}"] = converted[key]
    return translated


def _infer_checkpoint(path: Path) -> tuple[str, int] | None:
    r"""Infer ``(variant, model_id)`` from a released per-model checkpoint filename."""
    match = _CHECKPOINT_PATTERN.match(path.name)
    if match is None:
        return None
    stem, index_text = match.groups()
    return _STEM_VARIANTS[stem], int(index_text)


def _stem_for(variant: str, model_id: int) -> str:
    r"""Return the released filename stem for ``variant`` and ``model_id``."""
    return f"{_VARIANT_CHECKPOINT_STEMS[variant]}_{model_id}"


def _embedding_sizes_for(variant: str, model_ids: Sequence[int]) -> list[int]:
    r"""Return member embedding widths for the selected one-based model identifiers from the variant defaults."""
    defaults = IMMUNEBUILDER_EMBEDDING_SIZES[variant]
    sizes: list[int] = []
    for position, model_id in enumerate(model_ids):
        if 1 <= model_id <= len(defaults):
            sizes.append(int(defaults[model_id - 1]))
        else:
            sizes.append(int(defaults[min(position, len(defaults) - 1)]))
    return sizes


def _model_class(config: ImmuneBuilderConfig) -> type[ImmuneBuilderModel]:
    r"""Return the model subclass matching ``config``'s concrete type."""
    return _VARIANT_MODELS.get(type(config), ImmuneBuilderModel)


def _resolve_model_ids(model_ids: Sequence[int] | None) -> list[int] | None:
    r"""Validate an optional ordered member selection."""
    if model_ids is None:
        return None
    if not isinstance(model_ids, Sequence) or isinstance(model_ids, (str, bytes)):
        fail("value_invalid", RequestRef("model_ids", str(model_ids)))
    selected: list[int] = []
    for model_id in model_ids:
        if not isinstance(model_id, int) or isinstance(model_id, bool) or model_id < 1:
            fail("value_invalid", RequestRef("model_ids", str(model_id)), minimum=1)
        if model_id in selected:
            fail("value_invalid", RequestRef("model_ids", str(model_id)), invariant="unique")
        selected.append(model_id)
    if not selected:
        fail("value_invalid", RequestRef("model_ids", str(model_ids)), reason="at least one member is required")
    return selected


def _resolve_config(
    checkpoint_path: Path,
    *,
    config: ImmuneBuilderConfig | None,
    variant: str | None,
    model_ids: Sequence[int] | None = None,
) -> tuple[ImmuneBuilderConfig, list[tuple[int, Path]]]:
    r"""Resolve the variant configuration and ordered member checkpoint paths."""
    if config is not None and not isinstance(config, ImmuneBuilderConfig):
        fail("value_invalid", RequestRef("config", type(config).__name__), expected="ImmuneBuilderConfig")
    if variant is not None and variant not in IMMUNEBUILDER_VARIANTS:
        fail("value_invalid", RequestRef("variant", str(variant)), supported=IMMUNEBUILDER_VARIANTS)
    requested_model_ids = _resolve_model_ids(model_ids)
    requested_variant = variant
    if config is not None:
        config_variant = config.variant
        if requested_variant is not None and requested_variant != config_variant:
            fail(
                "value_invalid",
                RequestRef("variant", requested_variant),
                model_variant=config_variant,
            )
        requested_variant = config_variant

    if not checkpoint_path.exists():
        _checkpoint_error(str(checkpoint_path), reason="checkpoint path does not exist")

    if checkpoint_path.is_dir():
        detected: dict[int, tuple[str, Path]] = {}
        variants: set[str] = set()
        for child in sorted(checkpoint_path.iterdir()):
            if not child.is_file():
                continue
            inferred = _infer_checkpoint(child)
            if inferred is None:
                continue
            child_variant, model_id = inferred
            if requested_variant is not None and child_variant != requested_variant:
                continue
            if model_id in detected:
                _checkpoint_error(str(child), reason=f"duplicate model id {model_id}")
            detected[model_id] = (child_variant, child)
            variants.add(child_variant)
        if len(variants) > 1:
            _checkpoint_error(str(checkpoint_path), variants=tuple(sorted(variants)))
        if not variants:
            _checkpoint_error(str(checkpoint_path), reason="no recognized ImmuneBuilder checkpoint files")
        inferred_variant = next(iter(variants))
        if requested_variant is None:
            requested_variant = inferred_variant
        selected_ids = sorted(detected) if requested_model_ids is None else requested_model_ids
        paths: list[tuple[int, Path]] = []
        for selected_id in selected_ids:
            entry = detected.get(selected_id)
            if entry is None:
                _checkpoint_error(
                    _stem_for(requested_variant, selected_id),
                    reason="missing ensemble member checkpoint",
                    model_id=selected_id,
                )
            assert entry is not None
            paths.append((selected_id, entry[1]))
        if config is None:
            assert requested_variant is not None
            config = _VARIANT_CONFIGS[requested_variant](
                embedding_sizes=_embedding_sizes_for(requested_variant, selected_ids)
            )
        return config, paths

    inferred = _infer_checkpoint(checkpoint_path)
    if inferred is None:
        if requested_variant is None:
            _checkpoint_error(
                checkpoint_path.name,
                reason="unrecognized ImmuneBuilder checkpoint name; supply variant or a per-model filename",
            )
        file_model_id = 1 if requested_model_ids is None else requested_model_ids[0]
        if requested_model_ids is not None and len(requested_model_ids) != 1:
            _checkpoint_error(
                checkpoint_path.name,
                reason="single checkpoint file cannot provide every requested ensemble member",
            )
        if config is None:
            assert requested_variant is not None
            config = _VARIANT_CONFIGS[requested_variant](
                embedding_sizes=_embedding_sizes_for(requested_variant, [file_model_id])
            )
        return config, [(file_model_id, checkpoint_path)]

    file_variant, file_model_id = inferred
    assert file_variant is not None
    assert file_model_id is not None
    if requested_variant is not None and file_variant != requested_variant:
        fail(
            "value_invalid",
            RequestRef("variant", requested_variant),
            checkpoint_variant=file_variant,
        )
    if requested_model_ids is not None and requested_model_ids != [file_model_id]:
        _checkpoint_error(
            checkpoint_path.name,
            reason="single checkpoint file does not match requested model_ids",
            model_id=file_model_id,
        )
    if config is None:
        config = _VARIANT_CONFIGS[file_variant](embedding_sizes=_embedding_sizes_for(file_variant, [file_model_id]))
        return config, [(file_model_id, checkpoint_path)]
    assert config.embedding_sizes is not None
    if len(config.embedding_sizes) != 1:
        _checkpoint_error(
            checkpoint_path.name,
            reason="single checkpoint file cannot provide every configured ensemble member",
        )
    return config, [(file_model_id, checkpoint_path)]


def _pipeline_for_model(model: ImmuneBuilderModel) -> ImmuneBuilderPipeline:
    r"""Return the variant pipeline matching ``model``'s concrete type."""
    if type(model) is ABodyBuilder2Model:
        return ABodyBuilder2Pipeline(model=model, processor=ABodyBuilder2Processor.from_model(model))
    if type(model) is NanoBodyBuilder2Model:
        return NanoBodyBuilder2Pipeline(model=model, processor=NanoBodyBuilder2Processor.from_model(model))
    if type(model) is TCRBuilder2Model:
        return TCRBuilder2Pipeline(model=model, processor=TCRBuilder2Processor.from_model(model))
    if type(model) is TCRBuilder2PlusModel:
        return TCRBuilder2PlusPipeline(model=model, processor=TCRBuilder2PlusProcessor.from_model(model))
    return ImmuneBuilderPipeline(model=model, processor=ImmuneBuilderProcessor.from_model(model))


def main(argv: Sequence[str] | None = None) -> None:
    r"""Run ImmuneBuilder repository conversion from the command line."""
    config = ImmuneBuilderConvertConfig()
    config.parse(args=argv)
    if not config.checkpoint_path:
        fail("value_invalid", RequestRef("checkpoint_path", str(config.checkpoint_path)))
    if not config.output_dir:
        fail("value_invalid", RequestRef("output_dir", str(config.output_dir)))
    convert_immunebuilder_checkpoint(
        config.checkpoint_path,
        config.output_dir,
        variant=config.variant,
        model_ids=config.model_ids,
        repo_id=config.repo_id,
        push_to_hub=config.push_to_hub,
        token=config.token,
        private=config.private,
    )


if __name__ == "__main__":
    main()
