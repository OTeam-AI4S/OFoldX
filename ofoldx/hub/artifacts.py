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

r"""Write standard OFoldX model repositories."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from errno import EEXIST, ENOTEMPTY
from os import PathLike
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from filelock import FileLock

from .._version import __version__
from ..base import Model, Processor
from ..files import publish
from ..registry import MODELS
from . import PROCESSOR_FILES, REPOSITORY_META, validate_subdirectory

REPOSITORY_TEMP_PREFIX = ".ofoldx-repository-"
_REPOSITORY_LOCK_NAME = f"{REPOSITORY_TEMP_PREFIX}lock"
_MODEL_METADATA = {"model.json", "processor.json"}
_WEIGHT_INDEX = "model.safetensors.index.json"
_WEIGHT_NAME = re.compile(r"model(?:-\d{5}-of-\d{5})?\.safetensors")


def save_model(
    directory: str | PathLike[str],
    *,
    model: Model,
    processor: Processor,
    max_shard_size: int | str = "5GB",
) -> None:
    r"""
    Save a registered model and processor as a local OFoldX repository.

    Existing repository files are replaced after the new files have been written and validated.
    Concurrent OFoldX saves to the same directory publish one at a time on a local filesystem.

    Args:
        directory: Local model repository to create or update.
        model: Registered model whose config and owned repository parameters are saved.
        processor: Processor registered with ``model``.
        max_shard_size: Target model-weight shard size in bytes or as a size string.
            An individual tensor larger than the target is stored in its own shard.

    Raises:
        ValueError: If Model or Processor configuration contains reserved repository metadata.
        RuntimeError: If safetensors serialization does not preserve the complete
            repository state dictionary.
    """
    registration = MODELS.for_pair(model, processor)
    save_registered_model(Path(directory).expanduser(), registration.id, model, processor, max_shard_size)


def write_repository_meta(
    directory: Path,
    *,
    architecture: str | None = None,
    pipeline: str | None = None,
) -> None:
    r"""Write Hugging Face Hub ``meta.yaml`` metadata for server-side download tracking."""
    values: dict[str, str] = {"library": "ofoldx", "version": __version__}
    if architecture is not None:
        values["architecture"] = architecture
    if pipeline is not None:
        values["pipeline"] = pipeline
    publish(directory / REPOSITORY_META, yaml.safe_dump(values, sort_keys=False).encode("utf-8"))


@contextmanager
def repository_staging(destination: Path) -> Iterator[Path]:
    r"""Publish a completed repository and restore replaced files if publication fails."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    parent = destination if destination.is_dir() else destination.parent
    temporary = TemporaryDirectory(prefix=REPOSITORY_TEMP_PREFIX, dir=parent, delete=False)
    workspace = Path(temporary.name)
    previous = workspace / "previous"
    preserve_workspace = False
    try:
        staging = workspace / "staged"
        staging.mkdir()
        yield staging

        # Nested saves finish in the private snapshot. Publish its files without their local locks.
        for lock_path in staging.rglob(_REPOSITORY_LOCK_NAME):
            lock_path.unlink()

        if not destination.exists() and not destination.is_symlink():
            try:
                staging.rename(destination)
            except OSError as error:
                if error.errno not in {EEXIST, ENOTEMPTY} or not destination.is_dir():
                    raise
            else:
                return

        with FileLock(destination / _REPOSITORY_LOCK_NAME, fallback_to_soft=False, preserve_lock_file=True):
            rollback = ExitStack()
            try:
                for path in sorted(set(_component_files(destination))):
                    relative = path.relative_to(destination)
                    replacement = staging / relative
                    if not (replacement.exists() or replacement.is_symlink()):
                        _publish_file(None, path, previous / relative, rollback)
                _publish_directory(staging, destination, previous, rollback)
            except BaseException:
                try:
                    rollback.close()
                except BaseException as error:
                    preserve_workspace = True
                    error.add_note(f"Repository recovery files retained at {workspace}")
                    raise
                raise
            else:
                rollback.pop_all()
    finally:
        if not preserve_workspace:
            temporary.cleanup()


def save_registered_model(
    destination: Path,
    architecture: str,
    model: Model,
    processor: Processor,
    max_shard_size: int | str,
    *,
    pipeline: str | None = None,
) -> None:
    r"""Commit a model, processor and optional workflow marker together."""
    processor.validate_model_input_layout(model)
    model_values = dict(model.repository_config())
    if "architecture" in model_values:
        raise ValueError("Model config must not contain repository architecture metadata")
    model_values["architecture"] = architecture

    processor_values = {} if processor.config is None else dict(processor.config)
    if "architecture" in processor_values:
        raise ValueError("Processor config must not contain repository architecture metadata")
    if "dtype" in processor_values:
        raise ValueError("Processor config must not contain repository dtype metadata")
    processor_values["dtype"] = str(processor.dtype).removeprefix("torch.")

    model_metadata = json.dumps(model_values, indent=2, sort_keys=True, allow_nan=False) + "\n"
    processor_metadata = json.dumps(processor_values, indent=2, sort_keys=True, allow_nan=False) + "\n"

    with repository_staging(destination) as staging:
        (staging / "model.json").write_text(model_metadata, encoding="utf-8")
        (staging / "processor.json").write_text(processor_metadata, encoding="utf-8")
        processor.save_files(staging / PROCESSOR_FILES)
        _save_weights(staging, model, max_shard_size)
        write_repository_meta(staging, architecture=architecture, pipeline=pipeline)
        if pipeline is not None:
            (staging / "pipeline.json").write_text(
                json.dumps({"pipeline": pipeline}, indent=2) + "\n", encoding="utf-8"
            )


def _component_files(directory: Path) -> Iterator[Path]:
    r"""Find processor assets and generated files of the declared child repositories."""
    assets = directory / PROCESSOR_FILES
    if (directory / "processor.json").is_file() and assets.is_dir() and not assets.is_symlink():
        yield from (path for path in assets.rglob("*") if path.is_file() or path.is_symlink())
    marker = directory / "pipeline.json"
    if not marker.is_file() or marker.is_symlink():
        return
    try:
        values = json.loads(marker.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return
    components = values.get("components") if isinstance(values, dict) else None
    if not isinstance(components, dict):
        return

    metadata = _MODEL_METADATA | {_WEIGHT_INDEX, REPOSITORY_META, "pipeline.json"}
    for component in components.values():
        name = component.get("directory") if isinstance(component, dict) else None
        if not isinstance(name, str) or not name:
            continue
        try:
            relative = Path(validate_subdirectory(name))
        except ValueError:
            continue
        child = directory
        for part in relative.parts:
            child /= part
            if child.is_symlink() or not child.is_dir():
                break
        else:
            for path in child.iterdir():
                if (path.name in metadata or _WEIGHT_NAME.fullmatch(path.name)) and (
                    path.is_file() or path.is_symlink()
                ):
                    yield path
            yield from _component_files(child)


def _publish_directory(staging: Path, destination: Path, previous: Path, rollback: ExitStack) -> None:
    if not destination.is_dir():
        destination.mkdir()
        rollback.callback(destination.rmdir)

    entries = {entry.name: entry for entry in staging.iterdir()}
    marker = entries.pop("pipeline.json", None)
    for name, entry in entries.items():
        if entry.is_dir() and not entry.is_symlink():
            child = destination / name
            if child.is_symlink():
                raise NotADirectoryError(f"repository component directory is a symbolic link: {child}")
            _publish_directory(entry, child, previous / name, rollback)
        else:
            _publish_file(entry, destination / name, previous / name, rollback)

    has_model = _MODEL_METADATA <= entries.keys() and ("model.safetensors" in entries or _WEIGHT_INDEX in entries)
    marker_values = json.loads(marker.read_text(encoding="utf-8")) if marker is not None and not has_model else {}
    has_components = isinstance(marker_values, dict) and isinstance(marker_values.get("components"), dict)
    if has_model or has_components:
        obsolete_metadata = {_WEIGHT_INDEX}
        if has_components:
            obsolete_metadata.update(_MODEL_METADATA)
            obsolete_metadata.add(REPOSITORY_META)
        for path in destination.iterdir():
            if path.name in entries or not (path.is_file() or path.is_symlink()):
                continue
            if path.name in obsolete_metadata or _WEIGHT_NAME.fullmatch(path.name):
                _publish_file(None, path, previous / path.name, rollback)
        if marker is None:
            _publish_file(None, destination / "pipeline.json", previous / "pipeline.json", rollback)

    if marker is not None:
        _publish_file(marker, destination / marker.name, previous / marker.name, rollback)


def _publish_file(source: Path | None, target: Path, previous: Path, rollback: ExitStack) -> None:
    if target.is_dir() and not target.is_symlink():
        raise IsADirectoryError(target)
    if target.exists() or target.is_symlink():
        previous.parent.mkdir(parents=True, exist_ok=True)
        target.replace(previous)
        rollback.callback(previous.replace, target)
    elif source is not None:
        rollback.callback(target.unlink, missing_ok=True)
    if source is not None:
        source.replace(target)


def _save_weights(directory: Path, model: Model, max_shard_size: int | str) -> None:
    from huggingface_hub import save_torch_state_dict

    state_dict = {
        key: (
            value.contiguous().clone()
            if not value.is_contiguous()
            or value.storage_offset() != 0
            or value.nbytes != value.untyped_storage().nbytes()
            else value
        )
        for key, value in model.repository_state_dict().items()
    }
    expected_keys = set(state_dict)
    save_torch_state_dict(
        state_dict,
        directory,
        filename_pattern="model{suffix}.safetensors",
        max_shard_size=max_shard_size,
        safe_serialization=True,
    )

    single_path = directory / "model.safetensors"
    index_path = directory / "model.safetensors.index.json"
    if not expected_keys and not single_path.exists() and not index_path.exists():
        from safetensors.torch import save_file

        save_file({}, single_path, metadata={"format": "pt"})

    single = single_path.exists()
    sharded = index_path.exists()
    if single == sharded:
        raise RuntimeError(
            "saving model weights must produce exactly one of model.safetensors or model.safetensors.index.json"
        )

    if single:
        from safetensors import safe_open

        with safe_open(single_path, framework="pt", device="cpu") as weights:
            stored_keys = set(weights.keys())
    else:
        index = json.loads(index_path.read_text(encoding="utf-8"))
        stored_keys = set(index["weight_map"])
    if stored_keys != expected_keys:
        raise RuntimeError("safetensors elided repository state-dict keys; the repository cannot be round-tripped")
