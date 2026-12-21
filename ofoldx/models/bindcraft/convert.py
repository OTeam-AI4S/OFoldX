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

r"""Checkpoint conversion for BindCraft."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import Any, Literal, TypeAlias, cast

import numpy as np
import torch
from torch import Tensor

from ...data.tokenization import AMINO_ACID_ONE_TO_THREE, TOKENS
from ...errors import RequestRef, SourceRef, fail
from ..convert import ConvertConfig, canonical_word_embeddings, save_repository
from .config import BindCraftConfig
from .model import BindCraftModel
from .pipeline import BindCraftPipeline
from .processor import BindCraftProcessor

BindCraftCheckpointFormat: TypeAlias = Literal[
    "ofoldx",
    "bindcraft",
    "alphafold2",
    "proteinmpnn",
    "unknown",
]

_NATIVE_PREFIXES = (
    "input_embeddings.",
    "trunk_blocks.",
    "pairformer_blocks.",
    "recycle_single.",
    "recycle_pair.",
    "sequence_head.",
    "coordinate_head.",
    "plddt_head.",
    "ptm_head.",
    "interface_ptm_head.",
    "pae_head.",
    "distogram_head.",
    "contact_head.",
    "interface_head.",
    "helix_head.",
)
_ALPHAFOLD2_PREFIXES = (
    "evoformer.",
    "template_embedder.",
    "msa_module.",
    "extra_msa_",
    "target_embedding.",
    "prev_pos",
    "prev_msa_first_row",
    "prev_pair",
    "model.",
    "params.",
)
_PROTEINMPNN_KEYS = frozenset(
    {
        "W_s.weight",
        "W_out.weight",
        "W_e.weight",
        "W_p.weight",
        "W_v.weight",
        "features.edge_embedding.weight",
    }
)
_PROTEINMPNN_PREFIXES = ("encoder_layers.", "decoder_layers.", "features.")
_STATE_KEYS = (
    "state_dict",
    "model_state_dict",
    "model",
    "af2",
    "alphafold2",
    "bindcraft",
    "params",
    "weights",
    "ema",
    "mpnn",
    "proteinmpnn",
)
_CONFIG_KEYS = ("config", "bindcraft_config", "model_config", "architecture_config")
_SETTINGS_KEYS = ("advanced_settings", "settings", "filters", "default_filters", "target")
#: Amino-acid column order of the former reduced sequence projection and sequence-head axes.
_LEGACY_SEQUENCE_VOCABULARY: tuple[str, ...] = tuple(AMINO_ACID_ONE_TO_THREE)


@dataclass(eq=False)
class BindCraftCheckpointMetadata:
    r"""
    Summary of a BindCraft, AlphaFold2, or ProteinMPNN checkpoint.

    Attributes:
        source_format: Detected checkpoint family.
        num_tensors: Number of tensor entries in the selected state mapping.
        num_parameters: Total element count of those tensor entries.
        keys: Sorted tensor keys.
        shapes: Tensor key to shape mapping.
        token_embedding_rows: Number of token rows detected on the main sequence embedding, if any.
        config: Configuration mapping stored alongside the weights, if any.
        settings: Named settings or filter tables stored alongside the weights.
    """

    source_format: BindCraftCheckpointFormat
    num_tensors: int
    num_parameters: int
    keys: tuple[str, ...] = ()
    shapes: dict[str, tuple[int, ...]] = field(default_factory=dict)
    token_embedding_rows: int | None = None
    config: dict[str, Any] = field(default_factory=dict)
    settings: dict[str, Any] = field(default_factory=dict)


class BindCraftConvertConfig(ConvertConfig):
    r"""CLI configuration for converting BindCraft checkpoints into OFoldX repositories."""

    source_format: str = "auto"


def _load_bindcraft_checkpoint(checkpoint_path: str | PathLike[str]) -> dict[str, Any]:
    r"""
    Safely load a BindCraft, AlphaFold2, or ProteinMPNN checkpoint on CPU.

    Args:
        checkpoint_path: PyTorch checkpoint, NumPy ``.npz`` archive, JSON metadata, or a saved OFoldX
            repository directory. A leading ``~`` is expanded.

    Returns:
        The checkpoint mapping.

    Raises:
        InvalidRequestError: ``source_not_found`` for a missing path or ``value_invalid`` for an
            unsupported container.
    """
    path = Path(checkpoint_path).expanduser()
    if not path.exists():
        fail("value_invalid", RequestRef("checkpoint_path", str(path)), reason="path_missing")
    if path.is_dir():
        model_json = path / "model.json"
        if not model_json.is_file():
            fail(
                "value_invalid",
                SourceRef("checkpoint", 0, item="model.json"),
                reason="repository_without_model_json",
            )
        values = json.loads(model_json.read_text(encoding="utf-8"))
        weights = _load_repository_weights(path)
        return {"config": values, "state_dict": weights}
    if path.suffix.lower() in (".json", ".yaml", ".yml"):
        if path.suffix.lower() != ".json":
            fail("value_invalid", SourceRef("checkpoint", 0, item=path.name), reason="unsupported_metadata_format")
        loaded = json.loads(path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {"state_dict": loaded}
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            return {"state_dict": {name: torch.from_numpy(np.asarray(archive[name])) for name in archive.files}}
    loaded = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if isinstance(loaded, Mapping):
        return dict(loaded)
    fail("value_invalid", SourceRef("checkpoint", 0, item=path.name), reason="checkpoint_must_be_mapping")


def _load_repository_weights(directory: Path) -> dict[str, Tensor]:
    r"""Read local repository weights from safetensors shards."""
    try:
        from safetensors.torch import load_file
    except ImportError:  # pragma: no cover - safetensors is a runtime dependency
        fail("value_invalid", SourceRef("checkpoint", 0, item="safetensors"), reason="safetensors_unavailable")
    index = directory / "model.safetensors.index.json"
    weights: dict[str, Tensor] = {}
    if index.is_file():
        index_values = json.loads(index.read_text(encoding="utf-8"))
        weight_map = cast(Mapping[str, str], index_values.get("weight_map", {}))
        for shard in sorted(set(weight_map.values())):
            weights.update(load_file(str(directory / shard), device="cpu"))
        return weights
    single = directory / "model.safetensors"
    if single.is_file():
        return dict(load_file(str(single), device="cpu"))
    fail("value_invalid", SourceRef("checkpoint", 0, item="model.safetensors"), reason="weights_missing")


def _detect_bindcraft_checkpoint_format(
    checkpoint: Mapping[str, Any] | str | PathLike[str],
) -> BindCraftCheckpointFormat:
    r"""
    Detect whether a checkpoint is native BindCraft, upstream BindCraft, AlphaFold2, or ProteinMPNN.

    Args:
        checkpoint: Loaded checkpoint mapping or path to a checkpoint.

    Returns:
        The detected checkpoint family, or ``"unknown"``.
    """
    loaded = _load_bindcraft_checkpoint(checkpoint) if isinstance(checkpoint, (str, PathLike)) else dict(checkpoint)
    if _contains_combined_sections(loaded):
        return "bindcraft"
    state = _select_state_mapping(loaded)
    keys = tuple(str(key) for key in state)
    if not keys:
        return "unknown"
    if any(key.startswith(_NATIVE_PREFIXES) for key in keys):
        return "ofoldx"
    if any("//" in key for key in keys) or any(key.startswith(_ALPHAFOLD2_PREFIXES) for key in keys):
        return "alphafold2"
    if any(key in _PROTEINMPNN_KEYS or key.startswith(_PROTEINMPNN_PREFIXES) for key in keys):
        return "proteinmpnn"
    return "unknown"


def _bindcraft_checkpoint_metadata(
    checkpoint: Mapping[str, Any] | str | PathLike[str],
    *,
    source_format: str = "auto",
) -> BindCraftCheckpointMetadata:
    r"""
    Summarize a native BindCraft, upstream BindCraft, AlphaFold2, or ProteinMPNN checkpoint.

    Args:
        checkpoint: Loaded checkpoint mapping or path to a checkpoint.
        source_format: Expected format or ``"auto"`` to detect it.

    Returns:
        Tensor counts, shapes, vocabulary rows, and any stored configuration or settings.
    """
    loaded = _load_bindcraft_checkpoint(checkpoint) if isinstance(checkpoint, (str, PathLike)) else dict(checkpoint)
    detected = _detect_bindcraft_checkpoint_format(loaded)
    if source_format not in ("", "auto", None):
        requested = str(source_format).lower()
        if requested not in ("ofoldx", "bindcraft", "alphafold2", "proteinmpnn"):
            fail("value_invalid", RequestRef("source_format", str(source_format)))
        if detected != "unknown" and requested != detected:
            fail(
                "value_invalid",
                RequestRef("source_format", requested),
                detected=detected,
            )
        detected = cast(BindCraftCheckpointFormat, requested)
    state = _select_state_mapping(loaded)
    shapes = {
        str(key): tuple(int(dim) for dim in value.shape) for key, value in state.items() if isinstance(value, Tensor)
    }
    keys = tuple(sorted(shapes))
    num_parameters = sum(int(value.numel()) for value in state.values() if isinstance(value, Tensor))
    token_rows: int | None = None
    for candidate, axis in (
        ("input_embeddings.residue_projection.weight", 1),
        ("W_s.weight", 0),
        ("target_embedding.weight", 0),
        ("token_embedding.weight", 0),
    ):
        if candidate in shapes and len(shapes[candidate]) > axis:
            token_rows = shapes[candidate][axis]
            break
    config = _first_mapping(loaded, _CONFIG_KEYS)
    settings = {key: _json_value(loaded[key]) for key in _SETTINGS_KEYS if key in loaded}
    return BindCraftCheckpointMetadata(
        source_format=detected,
        num_tensors=len(keys),
        num_parameters=num_parameters,
        keys=keys,
        shapes=shapes,
        token_embedding_rows=token_rows,
        config=config,
        settings=settings,
    )


def translate_bindcraft_state(
    model: BindCraftModel,
    reference_state: Mapping[str, Tensor],
    *,
    source_format: str = "auto",
) -> dict[str, Tensor]:
    r"""
    Translate a native OFoldX BindCraft state mapping into strict-loadable model tensors.

    Native OFoldX states use the canonical 72-class ``TOKENS`` axis, including the sequence
    projection and sequence head. Legacy native states whose sequence projection and sequence
    head still use the former reduced amino-acid layout are expanded onto the canonical axis with
    ``canonical_word_embeddings`` before strict loading. Upstream BindCraft hallucination uses
    AlphaFold2 and ProteinMPNN weights with a different topology from the compact
    [`BindCraftModel`][ofoldx.models.bindcraft.BindCraftModel] network. Such checkpoints are
    recognized by ``_bindcraft_checkpoint_metadata`` and rejected here with a typed
    incompatibility rather than silently mismatched loads. Convert those upstream models with the
    AlphaFold2 and ProteinMPNN families respectively.

    Args:
        model: Target BindCraft model.
        reference_state: Source parameter mapping.
        source_format: Expected checkpoint family, or ``"auto"``.

    Returns:
        State dict keyed by OFoldX tensor names.

    Raises:
        InvalidRequestError: For incompatible families or missing/unexpected tensors.
        ContradictionError: ``checkpoint_invalid`` when translated keys do not match the model.
    """
    state = _select_state_mapping(reference_state)
    if not state:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="reference_state"))
    detected = _detect_bindcraft_checkpoint_format(state)
    if source_format not in ("", "auto", None) and str(source_format).lower() != detected:
        fail(
            "value_invalid",
            RequestRef("source_format", str(source_format)),
            detected=detected,
        )
    if detected in ("alphafold2", "proteinmpnn", "bindcraft"):
        fail(
            "value_invalid",
            RequestRef("checkpoint", detected),
            invariant="native_ofoldx_bindcraft_state",
            source_format=detected,
        )
    if detected == "unknown":
        fail("value_invalid", RequestRef("checkpoint", "unknown_format"))

    converted: dict[str, Tensor] = {}
    for source_key, value in state.items():
        key = str(source_key)
        for prefix in ("module.", "bindcraft."):
            if key.startswith(prefix):
                key = key.removeprefix(prefix)
        if not isinstance(value, Tensor):
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=str(source_key)))
        converted[key] = value
    _expand_legacy_sequence_axes(converted)
    target = model.state_dict()
    unexpected = set(converted) - set(target)
    missing = set(target) - set(converted)
    if unexpected:
        fail(
            "checkpoint_invalid",
            SourceRef("checkpoint", 0, item="unexpected_tensors"),
            keys=sorted(unexpected),
        )
    if missing:
        fail(
            "checkpoint_invalid",
            SourceRef("checkpoint", 0, item="missing_tensors"),
            keys=sorted(missing),
        )
    for key, reference in target.items():
        value = converted[key]
        if tuple(value.shape) != tuple(reference.shape):
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item=key),
                shape=tuple(value.shape),
                expected=tuple(reference.shape),
            )
    return {key: converted[key] for key in target}


def convert_bindcraft_model(
    checkpoint_path: str | PathLike[str],
    *,
    config: BindCraftConfig | Mapping[str, Any] | None = None,
    source_format: str = "auto",
) -> BindCraftModel:
    r"""
    Load a native OFoldX BindCraft checkpoint as a model.

    Args:
        checkpoint_path: Path to a checkpoint or saved OFoldX repository directory.
        config: Optional architecture configuration; otherwise read from the checkpoint or defaulted.
        source_format: Expected checkpoint family, or ``"auto"``.

    Returns:
        The strict-loaded BindCraft model in evaluation mode.
    """
    checkpoint = _load_bindcraft_checkpoint(checkpoint_path)
    metadata = _bindcraft_checkpoint_metadata(checkpoint, source_format=source_format)
    if metadata.source_format != "ofoldx":
        fail(
            "value_invalid",
            RequestRef("checkpoint_path", str(checkpoint_path)),
            invariant="native_ofoldx_bindcraft_checkpoint",
            source_format=metadata.source_format,
        )
    if config is None:
        stored = metadata.config or checkpoint.get("config")
        stored_config = dict(stored) if isinstance(stored, Mapping) else {}
        stored_config.pop("architecture", None)
        legacy_amino_acids = stored_config.pop("num_amino_acids", None)
        if legacy_amino_acids not in (None, len(_LEGACY_SEQUENCE_VOCABULARY), len(TOKENS)):
            fail(
                "value_invalid",
                RequestRef("num_amino_acids", str(legacy_amino_acids)),
                supported=(len(_LEGACY_SEQUENCE_VOCABULARY), len(TOKENS)),
            )
        resolved_config = BindCraftConfig(stored_config) if stored_config else BindCraftConfig()
    elif isinstance(config, Mapping):
        resolved_config = BindCraftConfig(dict(config))
    else:
        resolved_config = config
    if hasattr(resolved_config, "validate"):
        resolved_config.validate()
    model = BindCraftModel(resolved_config)
    state = _select_state_mapping(checkpoint)
    converted = translate_bindcraft_state(model, state, source_format="ofoldx")
    model.load_state_dict(converted, strict=True, assign=True)
    model.eval()
    return model


def convert_bindcraft_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    config: BindCraftConfig | Mapping[str, Any] | None = None,
    source_format: str = "auto",
    repo_id: str | None = None,
    push_to_hub: bool | None = None,
    token: str | None = None,
    private: bool = False,
) -> None:
    r"""
    Convert a native BindCraft checkpoint and save its OFoldX pipeline repository.

    Args:
        checkpoint_path: Path to the native checkpoint or saved repository directory.
        output_dir: Local destination repository directory.
        config: Optional architecture override.
        source_format: Expected checkpoint family, or ``"auto"``.
        repo_id: Optional Hub destination repository.
        push_to_hub: Whether to upload to ``repo_id``; defaults to uploading when ``repo_id`` is given.
        token: Optional Hub token used only for an explicit upload.
        private: Whether a newly created Hub repository is private.

    Notes:
        Native BindCraft states use canonical token widths; legacy native states with a reduced
        amino-acid sequence axis are expanded with ``canonical_word_embeddings`` during translation.
        Upstream BindCraft starts from AlphaFold2 and ProteinMPNN checkpoints. Those files are
        inspected by ``_bindcraft_checkpoint_metadata`` and converted by their dedicated OFoldX model
        families; this converter writes the compact native
        [`BindCraftModel`][ofoldx.models.bindcraft.BindCraftModel] repository.
    """
    model = convert_bindcraft_model(
        checkpoint_path,
        config=config,
        source_format=source_format,
    )
    pipeline = BindCraftPipeline(
        model=model,
        processor=BindCraftProcessor.from_model(model),
    )
    save_repository(
        pipeline,
        output_dir,
        repo_id=repo_id,
        push_to_hub=push_to_hub,
        token=token,
        private=private,
    )


def _expand_legacy_sequence_axes(state: dict[str, Tensor]) -> None:
    r"""Expand legacy reduced amino-acid sequence axes onto the canonical token axis."""
    vocabulary = _LEGACY_SEQUENCE_VOCABULARY
    legacy_width = len(vocabulary)
    projection_key = "input_embeddings.sequence_projection.weight"
    projection = state.get(projection_key)
    if projection is not None and projection.ndim == 2 and projection.shape[1] == legacy_width:
        (state[projection_key],) = canonical_word_embeddings(projection, vocabulary=vocabulary, dim=1)
    head_weight_key = "sequence_head.linear_out.weight"
    head_bias_key = "sequence_head.linear_out.bias"
    head_weight = state.get(head_weight_key)
    if head_weight is not None and head_weight.ndim == 2 and head_weight.shape[0] == legacy_width:
        head_bias = state.get(head_bias_key)
        if head_bias is None:
            (state[head_weight_key],) = canonical_word_embeddings(head_weight, vocabulary=vocabulary, dim=0)
        elif head_bias.ndim == 1 and head_bias.shape[0] == legacy_width:
            state[head_weight_key], state[head_bias_key] = canonical_word_embeddings(
                head_weight,
                head_bias,
                vocabulary=vocabulary,
                dim=0,
            )
        else:
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item=head_bias_key),
                shape=tuple(head_bias.shape),
                expected=(legacy_width,),
            )


def _contains_combined_sections(checkpoint: Mapping[str, Any]) -> bool:
    r"""Whether a checkpoint carries separate BindCraft/AF2 and ProteinMPNN weight sections."""
    tensor_sections = 0
    for key in (
        "model",
        "af2",
        "alphafold2",
        "bindcraft",
        "mpnn",
        "proteinmpnn",
        "state_dict",
        "model_state_dict",
    ):
        value = checkpoint.get(key)
        if isinstance(value, Mapping) and value and all(isinstance(v, Tensor) for v in value.values()):
            tensor_sections += 1
    if tensor_sections >= 2 and any(key in checkpoint for key in ("mpnn", "proteinmpnn")):
        return True
    model_section = checkpoint.get("model")
    return (
        isinstance(model_section, Mapping)
        and any(isinstance(value, Tensor) for value in model_section.values())
        and any(key in checkpoint for key in ("mpnn", "proteinmpnn"))
    )


def _select_state_mapping(checkpoint: Mapping[str, Any]) -> Mapping[str, Tensor]:
    r"""Select one tensor state mapping from a checkpoint container."""
    if checkpoint and all(isinstance(key, str) and isinstance(value, Tensor) for key, value in checkpoint.items()):
        return cast(Mapping[str, Tensor], checkpoint)
    for key in _STATE_KEYS:
        section = checkpoint.get(key)
        if isinstance(section, Mapping):
            tensors = {str(name): value for name, value in section.items() if isinstance(value, Tensor)}
            if tensors and len(tensors) == len(section):
                return tensors
            if key == "ema":
                for nested in ("params", "state_dict"):
                    inner = section.get(nested)
                    if isinstance(inner, Mapping) and inner and all(isinstance(v, Tensor) for v in inner.values()):
                        return cast(Mapping[str, Tensor], inner)
    tensors = {str(name): value for name, value in checkpoint.items() if isinstance(value, Tensor)}
    if tensors:
        return tensors
    fail("value_invalid", SourceRef("checkpoint", 0, item="state_dict"), reason="no_tensor_state")


def _first_mapping(checkpoint: Mapping[str, Any], keys: Sequence[str]) -> dict[str, Any]:
    r"""Return a JSON-normalized copy of the first mapping-valued entry among ``keys``."""
    for key in keys:
        value = checkpoint.get(key)
        if isinstance(value, Mapping):
            normalized = _json_value(value)
            return dict(normalized) if isinstance(normalized, Mapping) else {}
    return {}


def _json_value(value: Any) -> Any:
    r"""Convert nested configuration values into JSON-compatible Python objects."""
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def main(argv: Sequence[str] | None = None) -> None:
    r"""Run BindCraft checkpoint conversion from the command line."""
    config = BindCraftConvertConfig()
    config.parse(args=argv)
    if not config.checkpoint_path or not config.output_dir:
        raise ValueError("checkpoint_path and output_dir are required")
    convert_bindcraft_checkpoint(
        config.checkpoint_path,
        config.output_dir,
        source_format=config.source_format,
        repo_id=config.repo_id,
        push_to_hub=config.push_to_hub,
        token=config.token,
        private=config.private,
    )


if __name__ == "__main__":
    main()
