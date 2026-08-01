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

r"""
Write standard OFoldX model repositories.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from errno import EEXIST, ENOTEMPTY, EXDEV
from os import PathLike
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

from filelock import FileLock

from .model import Model
from .models.registry import MODELS
from .processor import Processor

REPOSITORY_TEMP_PREFIX = ".ofoldx-repository-"
_REPOSITORY_LOCK_NAME = f"{REPOSITORY_TEMP_PREFIX}lock"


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
    processor.validate_model_input_layout(model)
    model_values = dict(model.repository_config())
    if "architecture" in model_values:
        raise ValueError("Model config must not contain repository architecture metadata")
    model_values["architecture"] = registration.id

    processor_values = {} if processor.config is None else dict(processor.config)
    if "architecture" in processor_values:
        raise ValueError("Processor config must not contain repository architecture metadata")
    if "dtype" in processor_values:
        raise ValueError("Processor config must not contain repository dtype metadata")
    processor_values["dtype"] = str(processor.dtype).removeprefix("torch.")

    model_metadata = json.dumps(model_values, indent=2, sort_keys=True, allow_nan=False) + "\n"
    processor_metadata = json.dumps(processor_values, indent=2, sort_keys=True, allow_nan=False) + "\n"

    destination = Path(directory).expanduser()
    with repository_staging(destination) as staging:
        (staging / "model.json").write_text(model_metadata, encoding="utf-8")
        (staging / "processor.json").write_text(processor_metadata, encoding="utf-8")
        _save_weights(staging, model, max_shard_size)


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


def _publish_directory(staging: Path, destination: Path, previous: Path, rollback: ExitStack) -> None:
    if not destination.is_dir():
        destination.mkdir()
        rollback.callback(destination.rmdir)

    entries = {entry.name: entry for entry in staging.iterdir()}
    marker = entries.pop("pipeline.json", None)
    for name, entry in entries.items():
        if entry.is_dir() and not entry.is_symlink():
            _publish_directory(entry, destination / name, previous / name, rollback)
        else:
            _publish_file(entry, destination / name, previous / name, rollback)

    model_metadata = {"model.json", "processor.json"}
    has_model = model_metadata <= entries.keys() and (
        "model.safetensors" in entries or "model.safetensors.index.json" in entries
    )
    marker_values = json.loads(marker.read_text(encoding="utf-8")) if marker is not None and not has_model else {}
    has_components = isinstance(marker_values, dict) and isinstance(marker_values.get("components"), dict)
    if has_model or has_components:
        obsolete_metadata = {"model.safetensors.index.json"}
        if has_components:
            obsolete_metadata.update(model_metadata)
        for path in destination.iterdir():
            if path.name in entries or not (path.is_file() or path.is_symlink()):
                continue
            if path.name in obsolete_metadata or re.fullmatch(r"model(?:-\d{5}-of-\d{5})?\.safetensors", path.name):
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
        _move_file(target, previous)
        rollback.callback(_move_file, previous, target)
    elif source is not None:
        rollback.callback(target.unlink, missing_ok=True)
    if source is not None:
        _move_file(source, target)


def _move_file(source: Path, target: Path) -> None:
    try:
        source.replace(target)
    except OSError as error:
        if error.errno != EXDEV:
            raise
        with TemporaryDirectory(prefix=REPOSITORY_TEMP_PREFIX, dir=target.parent) as temporary:
            staged = Path(temporary) / target.name
            copy2(source, staged, follow_symlinks=False)
            staged.replace(target)
        source.unlink()


def _save_weights(directory: Path, model: Model, max_shard_size: int | str) -> None:
    from huggingface_hub import save_torch_state_dict

    state_dict = model.repository_state_dict()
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
