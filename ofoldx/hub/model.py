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

r"""Load and publish OFoldX Model–Processor repositories."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from os import PathLike
from pathlib import Path, PurePosixPath, PureWindowsPath
from types import UnionType
from typing import TYPE_CHECKING, Any, Union, cast, get_args, get_origin

import huggingface_hub
import torch
from accelerate import init_empty_weights
from chanfig import Config
from chanfig.utils.annotation import get_cached_annotations, honor_annotation
from safetensors.torch import load_file

from ..base import Model, Processor, validate_floating_dtype
from ..registry import MODELS, ModelRegistration
from . import (
    MIRROR_REPOSITORY,
    MODEL_METADATA,
    MODEL_WEIGHT_METADATA,
    PROCESSOR_FILES,
    PROCESSOR_METADATA,
    ResolvedRepository,
    load_json_object,
    resolve_repository,
    upload_folder,
    validate_subdirectory,
)
from .artifacts import REPOSITORY_TEMP_PREFIX

if TYPE_CHECKING:
    from huggingface_hub import CommitInfo


def upload_repository(
    directory: str | PathLike[str],
    repo_id: str,
    *,
    token: str | None = None,
    private: bool = False,
    revision: str | None = None,
    commit_message: str | None = None,
) -> CommitInfo:
    r"""
    Upload a complete local model repository to the Hugging Face Hub.

    Args:
        directory: Local model repository to upload.
        repo_id: Destination Hub repository ID.
        token: Hugging Face access token used for publication.
        private: Whether a newly created repository is private.
        revision: Destination branch or revision.
        commit_message: Optional commit message.

    Returns:
        Information about the created Hub commit.
    """
    return upload_folder(
        directory,
        repo_id,
        repo_type="model",
        token=token,
        private=private,
        revision=revision,
        commit_message=commit_message,
        ignore_patterns=(f"{REPOSITORY_TEMP_PREFIX}*", f"*/{REPOSITORY_TEMP_PREFIX}*"),
        delete_patterns=MIRROR_REPOSITORY,
    )


def hydrate_weights(
    repository: ResolvedRepository,
    *,
    subdirectory: str = "",
    token: str | None = None,
) -> ResolvedRepository:
    r"""
    Download all weight files from the commit that supplied repository metadata.

    Args:
        repository: Resolved local repository or Hub metadata snapshot root.
        subdirectory: Fixed repository-relative directory containing the pair.
        token: Hugging Face access token used for private repositories.

    Returns:
        A repository containing one complete safetensors state dictionary.

    Raises:
        ValueError: If a Hub commit is missing or weight metadata is missing or ambiguous.
    """
    base_subdirectory = validate_subdirectory(repository.subdirectory)
    extra_subdirectory = validate_subdirectory(subdirectory)
    component_subdirectory = "/".join(part for part in (base_subdirectory, extra_subdirectory) if part)
    hydrated = resolve_repository(
        repository._replace(path=repository.path / extra_subdirectory, subdirectory=component_subdirectory),
        allow_patterns=MODEL_WEIGHT_METADATA,
        token=token,
    )
    _download_shards(hydrated, token=token)
    return hydrated


def resolve_model_repository(
    reference: str | PathLike[str] | ResolvedRepository,
    *,
    revision: str | None = None,
    token: str | None = None,
) -> ResolvedRepository:
    r"""Resolve model metadata only when the requested snapshot still needs it."""
    if isinstance(reference, ResolvedRepository) and revision is None and (reference.path / "model.json").is_file():
        return reference
    return resolve_repository(reference, revision=revision, allow_patterns=MODEL_METADATA, token=token)


def model_values(path: Path) -> tuple[ModelRegistration, dict[str, object]]:
    r"""
    Read model metadata and resolve its registered architecture.

    Args:
        path: Local model repository.

    Returns:
        The architecture registration and architecture-specific config values.
    """
    architecture, values = read_model_config(path)
    return MODELS.lookup(architecture), values


def load_model(
    repository: ResolvedRepository,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    token: str | None = None,
) -> Model:
    r"""
    Load the model declared by a resolved repository.

    Args:
        repository: Resolved model repository containing metadata and weights.
        device: Destination device. ``None`` selects CPU.
        dtype: Floating-point dtype override. ``None`` preserves the restored tensor dtypes.
        token: Hugging Face access token used to hydrate private Hub weights.

    Returns:
        The registered model in evaluation mode.
    """
    validate_floating_dtype(dtype)
    destination = torch.device("cpu" if device is None else device)
    registration, values = model_values(repository.path)
    return _load_model(
        hydrate_weights(repository, token=token), registration, values, device=destination, dtype=dtype, token=token
    )


def load_registered_model(
    repository: ResolvedRepository,
    model: Model,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    token: str | None = None,
) -> Model:
    r"""
    Load a registered architecture's state dictionary.

    When ``model.json`` is present, the supplied model must have the registered architecture's exact class.
    Hub weights are fetched from the commit that supplied the repository metadata.

    Args:
        repository: Resolved model repository, safetensors file, or shard index.
        model: Exact architecture instance receiving the saved state.
        device: Destination device for the model and its buffers. ``None`` selects CPU.
        dtype: Floating-point dtype override. ``None`` preserves the restored tensor dtypes.
        token: Access token for explicitly referenced model repositories.

    Returns:
        The model with strictly loaded weights in evaluation mode.
    """
    validate_floating_dtype(dtype)
    destination = torch.device("cpu" if device is None else device)
    if (repository.path / "model.json").is_file():
        registration, _ = model_values(repository.path)
        if type(model) is not registration.model:
            raise TypeError(
                f"repository architecture {registration.id!r} requires {registration.model.__name__}, "
                f"got {type(model).__name__}"
            )
    if repository.repository is not None:
        repository = hydrate_weights(repository, token=token)
    return _restore_model(repository, model, device=destination, dtype=dtype, token=token)


def load_model_state_dict(path: str | PathLike[str]) -> dict[str, torch.Tensor]:
    r"""
    Read one complete safetensors state from a file, directory or shard index.

    A directory must contain exactly one of ``model.safetensors`` or its shard index.
    """
    path = Path(path).expanduser()
    if path.is_dir():
        path = _weight_file(path)
    if not path.name.endswith(".safetensors.index.json"):
        return load_file(path, device="cpu")

    weight_map = load_safetensors_weight_map(path)
    state_dict = {}
    for filename in sorted(set(weight_map.values())):
        for key, value in load_file(path.parent / filename, device="cpu").items():
            if key in state_dict:
                raise ValueError(f"model weight {key!r} occurs in multiple shards")
            expected_filename = weight_map.get(key)
            if expected_filename is None:
                raise ValueError(f"model weight {key!r} is absent from the index")
            if expected_filename != filename:
                raise ValueError(f"model weight {key!r} is stored in a different shard than its index entry")
            state_dict[key] = value
    if set(state_dict) != set(weight_map):
        raise ValueError("model shard keys do not match index weight_map keys")
    return state_dict


def load_processor(
    repository: ResolvedRepository,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> Processor:
    r"""
    Load the processor declared by a resolved repository.

    Args:
        repository: Resolved model repository containing ``model.json`` and ``processor.json``.
        device: Destination device for prepared tensors. ``None`` selects CPU.
        dtype: Floating-point dtype override. ``None`` uses the dtype in ``processor.json``.

    Returns:
        The registered processor.
    """
    registration, _ = model_values(repository.path)
    return _load_processor(
        repository,
        registration.processor,
        device=device,
        dtype=dtype,
    )


def load_registered_processor(
    repository: ResolvedRepository,
    registration: ModelRegistration,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> Processor:
    r"""
    Instantiate a processor from a registration and repository metadata.

    When ``model.json`` is present, the supplied registration must name its exact processor class.

    Args:
        repository: Resolved model repository containing processor metadata.
        registration: Model registration that owns the processor type.
        device: Destination device for prepared tensors. ``None`` selects CPU.
        dtype: Floating-point dtype override. ``None`` uses the dtype in ``processor.json``.

    Returns:
        The configured processor.
    """
    if (repository.path / "model.json").is_file():
        declared, _ = model_values(repository.path)
        if registration.processor is not declared.processor:
            raise TypeError(
                f"repository architecture {declared.id!r} requires {declared.processor.__name__}, "
                f"got {registration.processor.__name__}"
            )
    return _load_processor(repository, registration.processor, device=device, dtype=dtype)


def load_safetensors_weight_map(path: Path) -> dict[str, str]:
    r"""
    Read weight names and their shard filenames from a safetensors index.

    Args:
        path: Safetensors index file.

    Returns:
        The weight map with shard filenames as recorded in the index.

    Raises:
        TypeError: The index or its weight map is not a JSON object, or a shard filename is not a string.
        ValueError: A shard filename is empty, denotes the repository directory, or escapes the repository.

    Notes:
        Shard filenames are validated lexically. Callers locate or retrieve the shard files.
    """
    raw_weight_map = load_json_object(path).get("weight_map")
    if not isinstance(raw_weight_map, dict):
        raise TypeError("model.safetensors.index.json weight_map must be a JSON object")

    weight_map = cast(dict[str, object], raw_weight_map)
    for filename in weight_map.values():
        if not isinstance(filename, str):
            raise TypeError("model.safetensors.index.json weight_map values must be strings")
        posix = PurePosixPath(filename)
        windows = PureWindowsPath(filename)
        if not Path(filename).parts or posix.anchor or windows.anchor or ".." in posix.parts or ".." in windows.parts:
            raise ValueError(f"model shard path must stay within the repository: {filename!r}")
    return cast(dict[str, str], weight_map)


def read_model_config(path: Path) -> tuple[str, dict[str, object]]:
    r"""Read the architecture ID and config before selecting a registered or custom loader."""
    values = load_json_object(path / "model.json")
    architecture = values.pop("architecture", None)
    if not isinstance(architecture, str):
        raise TypeError("model.json architecture must be a string")
    return architecture, values


def load_model_pair(
    repository: ResolvedRepository,
    registration: ModelRegistration,
    values: dict[str, object],
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    token: str | None = None,
) -> tuple[Model, Processor]:
    r"""Restore both objects from the same model declaration."""
    repository = resolve_repository(
        repository, allow_patterns=(*PROCESSOR_METADATA, *MODEL_WEIGHT_METADATA), token=token
    )
    processor = _load_processor(repository, registration.processor, device=device, dtype=dtype)
    _download_shards(repository, token=token)
    destination = torch.device("cpu" if device is None else device)
    model = _load_model(repository, registration, values, device=destination, dtype=dtype, token=token)
    return model, processor


def _download_shards(repository: ResolvedRepository, *, token: str | None) -> None:
    r"""Fetch only shards named by the index of this exact repository revision."""
    weights = _weight_file(repository.path)
    if repository.repository is None or weights.suffix == ".safetensors":
        return

    prefix = PurePosixPath(repository.subdirectory)
    for filename in sorted(set(load_safetensors_weight_map(weights).values())):
        huggingface_hub.hf_hub_download(
            repo_id=repository.repository,
            filename=str(prefix / filename),
            revision=repository.commit,
            cache_dir=repository.cache_dir,
            token=token,
            repo_type=repository.repo_type,
            local_files_only=repository.local_files_only,
        )


def _weight_file(directory: Path) -> Path:
    candidates = [directory / name for name in MODEL_WEIGHT_METADATA if (directory / name).is_file()]
    if len(candidates) != 1:
        raise ValueError("model repository must contain exactly one of model.safetensors or its index")
    return candidates[0]


def _config_annotations(config_class: type[Config]) -> dict[str, Any]:
    annotations: dict[str, Any] = {}
    for cls in reversed(config_class.__mro__):
        if issubclass(cls, Config):
            annotations.update(get_cached_annotations(cls, copy=False))
    return annotations


def _restore_config_value(value: object, annotation: Any) -> object:
    if value is None or annotation is Any:
        return value
    if isinstance(value, Mapping):
        if isinstance(annotation, type) and issubclass(annotation, Config):
            return _restore_config(annotation, value)
        origin = get_origin(annotation)
        if origin in (Union, UnionType):
            for arg in get_args(annotation):
                if isinstance(arg, type) and issubclass(arg, Config):
                    return _restore_config(arg, value)
            return value
        if origin is not None and issubclass(origin, Mapping):
            args = get_args(annotation)
            if len(args) >= 2:
                return origin(
                    {honor_annotation(k, args[0]): _restore_config_value(v, args[1]) for k, v in value.items()}
                )
        return value
    return honor_annotation(value, annotation)


def _restore_config(config_class: type[Config], values: Mapping[str, object]) -> Config:
    annotations = _config_annotations(config_class)
    restored = {key: _restore_config_value(value, annotations.get(key, Any)) for key, value in values.items()}
    return config_class(restored)


def _load_model(
    repository: ResolvedRepository,
    registration: ModelRegistration,
    values: dict[str, object],
    *,
    device: torch.device,
    dtype: torch.dtype | None,
    token: str | None,
) -> Model:
    config = _restore_config(registration.model.config_class, values)
    with init_empty_weights(include_buffers=False):
        model = registration.model(config)
    return _restore_model(repository, model, device=device, dtype=dtype, token=token)


def _restore_model(
    repository: ResolvedRepository,
    model: Model,
    *,
    device: torch.device,
    dtype: torch.dtype | None,
    token: str | None,
) -> Model:
    state_dict = load_model_state_dict(repository.path)

    model.load_repository_state_dict(
        state_dict, token=token, cache_dir=repository.cache_dir, local_files_only=repository.local_files_only
    )
    del state_dict
    model.to(device=device, dtype=dtype)
    model.eval()
    return model


def _load_processor(
    repository: ResolvedRepository,
    processor_class: type[Processor],
    *,
    device: torch.device | str | None,
    dtype: torch.dtype | None,
) -> Processor:
    validate_floating_dtype(dtype)
    values = load_json_object(repository.path / "processor.json")
    if "architecture" in values:
        raise ValueError("processor.json must not repeat the model architecture")
    saved_dtype_name = values.pop("dtype", None)
    if not isinstance(saved_dtype_name, str):
        raise TypeError("processor.json dtype must be a torch dtype name")
    saved_dtype = getattr(torch, saved_dtype_name, None)
    if not isinstance(saved_dtype, torch.dtype) or not saved_dtype.is_floating_point:
        raise ValueError(f"unsupported processor dtype {saved_dtype_name!r}")
    resolved_dtype = saved_dtype if dtype is None else dtype

    processor_config = processor_class.config_class
    if processor_config is None:
        if values:
            raise ValueError("a config-less Processor may persist only its dtype")
        processor = processor_class(device=device, dtype=resolved_dtype)
    else:
        constructor = cast(Callable[..., Processor], processor_class)
        processor = constructor(_restore_config(processor_config, values), device=device, dtype=resolved_dtype)
    processor.load_files(repository.path / PROCESSOR_FILES)
    return processor
