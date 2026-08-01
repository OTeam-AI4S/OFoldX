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

r"""Resolve local and Hugging Face Hub repositories and transfer their files."""

from __future__ import annotations

import json
from collections.abc import Sequence
from importlib import import_module
from os import PathLike
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import TYPE_CHECKING, NamedTuple

import huggingface_hub
from huggingface_hub.constants import HF_HUB_OFFLINE
from huggingface_hub.file_download import repo_folder_name

from .references import classify_reference

if TYPE_CHECKING:
    from huggingface_hub import CommitInfo

    from .artifacts import REPOSITORY_TEMP_PREFIX, repository_staging, save_model, write_repository_meta
    from .model import (
        hydrate_weights,
        load_model,
        load_model_state_dict,
        load_processor,
        load_registered_model,
        load_registered_processor,
        model_values,
        upload_repository,
    )


class ResolvedRepository(NamedTuple):
    r"""
    A local repository with optional Hub provenance.

    Attributes:
        path: Local repository or downloaded snapshot path.
        repository: Hugging Face Hub repository ID, when downloaded from the Hub.
        commit: Immutable Hub commit that produced ``path``.
        subdirectory: Repository-relative component directory represented by
            ``path``; the empty string selects the repository root.
        repo_type: Hub repository type retained when resolving this reference again.
        local_files_only: Restrict further loads from this snapshot to the Hub cache.
    """

    path: Path
    repository: str | None = None
    commit: str | None = None
    subdirectory: str = ""
    repo_type: str = "model"
    local_files_only: bool = False

    @property
    def cache_dir(self) -> Path | None:
        r"""Return the cache root for a snapshot stored in the Hub cache layout."""
        subdirectory = validate_subdirectory(self.subdirectory)
        if self.repository is None or self.commit is None:
            return None
        folder = repo_folder_name(repo_id=self.repository, repo_type=self.repo_type)
        relative = Path(folder) / "snapshots" / self.commit / subdirectory
        if relative.is_absolute() or self.path.parts[-len(relative.parts) :] != relative.parts:
            return None
        return self.path.parents[len(relative.parts) - 1]


def validate_subdirectory(subdirectory: str) -> str:
    r"""Validate a normalized repository-relative subdirectory, or ``""`` for the repository root."""
    if not isinstance(subdirectory, str):
        raise TypeError("repository subdirectory must be a string")
    if not subdirectory:
        return ""
    posix = PurePosixPath(subdirectory)
    windows = PureWindowsPath(subdirectory)
    if (
        "\\" in subdirectory
        or posix.anchor
        or windows.anchor
        or not posix.parts
        or any(part in ("", ".", "..") for part in posix.parts)
    ):
        raise ValueError(f"repository subdirectory must stay within the repository: {subdirectory!r}")
    return "/".join(posix.parts)


def load_json_object(path: Path) -> dict[str, object]:
    r"""
    Load a JSON object.

    Args:
        path: JSON file to read.

    Returns:
        The decoded object.

    Raises:
        TypeError: If the document root is not an object.
    """
    values = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise TypeError(f"{path.name} must contain a JSON object")
    return values


def resolve_repository(
    reference: str | PathLike[str] | ResolvedRepository,
    *,
    revision: str | None = None,
    allow_patterns: Sequence[str] | None = None,
    token: str | None = None,
    repo_type: str = "model",
    local_files_only: bool = False,
) -> ResolvedRepository:
    r"""
    Resolve a local repository or Hugging Face Hub repository ID.

    Relative local and cache paths are anchored to the current working directory.

    Args:
        reference: Existing or explicitly written local path, or a Hub repository ID.
        revision: Hub revision to download.
        allow_patterns: Optional repository file patterns to download.
        token: Hugging Face access token used for private repositories.
        repo_type: Hub repository type, for example ``"model"`` or ``"dataset"``.
        local_files_only: Resolve only files already present in the Hub cache.

    Returns:
        The local repository path and, for Hub snapshots, its repository ID and commit.
    """
    if isinstance(reference, ResolvedRepository):
        if revision is not None and revision != reference.commit:
            raise ValueError("revision cannot change an already resolved repository snapshot")
        subdirectory = validate_subdirectory(reference.subdirectory)
        reference = reference._replace(
            path=reference.path.expanduser().absolute(),
            subdirectory=subdirectory,
            local_files_only=reference.local_files_only or local_files_only,
        )
        if reference.repository is None:
            return reference
        if reference.commit is None:
            raise ValueError("a resolved Hub repository requires its immutable commit")
        prefix = PurePosixPath(subdirectory)
        patterns = None if allow_patterns is None else tuple(str(prefix / pattern) for pattern in allow_patterns)
        resolved = resolve_hub_repository(
            reference.repository,
            revision=reference.commit,
            cache_dir=reference.cache_dir,
            allow_patterns=patterns,
            token=token,
            repo_type=reference.repo_type,
            local_files_only=reference.local_files_only,
        )
        return resolved._replace(path=resolved.path / subdirectory, subdirectory=subdirectory)
    classified = classify_reference(reference)
    if isinstance(classified, Path):
        if revision is not None:
            raise ValueError("revision is valid only for a Hub repository")
        return ResolvedRepository(classified.absolute(), repo_type=repo_type, local_files_only=local_files_only)
    return resolve_hub_repository(
        classified,
        revision=revision,
        allow_patterns=allow_patterns,
        token=token,
        repo_type=repo_type,
        local_files_only=local_files_only,
    )


def resolve_hub_repository(
    repo_id: str,
    *,
    revision: str | None = None,
    cache_dir: str | PathLike[str] | None = None,
    allow_patterns: Sequence[str] | None = None,
    token: str | None = None,
    repo_type: str = "model",
    local_files_only: bool = False,
) -> ResolvedRepository:
    r"""
    Download files from one resolved Hugging Face Hub snapshot.

    Args:
        repo_id: Hugging Face Hub repository ID.
        revision: Revision to download.
        cache_dir: Optional Hugging Face cache directory.
        allow_patterns: Optional repository file patterns to download.
        token: Hugging Face access token used for private repositories.
        repo_type: Hub repository type, for example ``"model"`` or ``"dataset"``.
        local_files_only: Resolve only files already present in the Hub cache.

    Returns:
        The absolute snapshot path, repository ID, and resolved commit.
    """
    local_files_only = local_files_only or HF_HUB_OFFLINE
    snapshot = Path(
        huggingface_hub.snapshot_download(
            repo_id=repo_id,
            revision=revision,
            cache_dir=cache_dir,
            allow_patterns=None if allow_patterns is None else list(allow_patterns),
            token=token,
            repo_type=repo_type,
            local_files_only=local_files_only,
        )
    ).absolute()
    return ResolvedRepository(snapshot, repo_id, snapshot.name, repo_type=repo_type, local_files_only=local_files_only)


def upload_folder(
    directory: str | PathLike[str],
    repo_id: str,
    *,
    repo_type: str = "model",
    token: str | None = None,
    private: bool = False,
    revision: str | None = None,
    commit_message: str | None = None,
    allow_patterns: Sequence[str] | None = None,
    ignore_patterns: Sequence[str] | None = None,
    delete_patterns: Sequence[str] | None = None,
) -> CommitInfo:
    r"""
    Explicitly upload files from a local directory to a Hub repository.

    ``allow_patterns`` and ``ignore_patterns`` select which local files are included.
    Remote files are removed only when ``delete_patterns`` explicitly names them.

    Args:
        directory: Local directory containing the files to upload.
        repo_id: Destination Hub repository ID.
        repo_type: Hub repository type, such as ``model`` or ``dataset``.
        token: Optional Hub authentication token.
        private: Whether to create a new repository as private.
        revision: Destination branch or revision.
        commit_message: Optional message for the uploaded commit.
        allow_patterns: Optional filters selecting local repository-relative file paths.
        ignore_patterns: Optional filters excluding local repository-relative file paths.
        delete_patterns: Optional patterns selecting remote files to remove.

    Returns:
        The Hub commit information for the completed upload.
    """
    api = huggingface_hub.HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type=repo_type, private=private, exist_ok=True)
    return api.upload_folder(
        repo_id=repo_id,
        repo_type=repo_type,
        folder_path=str(Path(directory).expanduser()),
        revision=revision,
        commit_message=commit_message,
        allow_patterns=None if allow_patterns is None else list(allow_patterns),
        ignore_patterns=None if ignore_patterns is None else list(ignore_patterns),
        delete_patterns=None if delete_patterns is None else list(delete_patterns),
    )


REPOSITORY_META = "meta.yaml"
MODEL_METADATA = ("model.json", REPOSITORY_META)
PROCESSOR_FILES = "processor_files"
PROCESSOR_METADATA = ("model.json", "processor.json", f"{PROCESSOR_FILES}/*", REPOSITORY_META)
PIPELINE_METADATA = ("pipeline.json", REPOSITORY_META)
MODEL_WEIGHT_METADATA = (
    "model.safetensors",
    "model.safetensors.index.json",
)
MIRROR_REPOSITORY: tuple[str, ...] = (
    "model.safetensors",
    "model-*-of-*.safetensors",
    "model.safetensors.index.json",
    "*/model.safetensors",
    "*/model-*-of-*.safetensors",
    "*/model.safetensors.index.json",
    "model.json",
    "*/model.json",
    "processor.json",
    "*/processor.json",
    f"{PROCESSOR_FILES}/*",
    f"*/{PROCESSOR_FILES}/*",
    "pipeline.json",
    "*/pipeline.json",
    REPOSITORY_META,
    f"*/{REPOSITORY_META}",
)

_LAZY_EXPORTS = {
    "REPOSITORY_TEMP_PREFIX": (".artifacts", "REPOSITORY_TEMP_PREFIX"),
    "repository_staging": (".artifacts", "repository_staging"),
    "save_model": (".artifacts", "save_model"),
    "write_repository_meta": (".artifacts", "write_repository_meta"),
    "upload_repository": (".model", "upload_repository"),
    "hydrate_weights": (".model", "hydrate_weights"),
    "model_values": (".model", "model_values"),
    "load_model": (".model", "load_model"),
    "load_registered_model": (".model", "load_registered_model"),
    "load_model_state_dict": (".model", "load_model_state_dict"),
    "load_processor": (".model", "load_processor"),
    "load_registered_processor": (".model", "load_registered_processor"),
}

__all__ = (
    "MIRROR_REPOSITORY",
    "MODEL_METADATA",
    "MODEL_WEIGHT_METADATA",
    "PIPELINE_METADATA",
    "PROCESSOR_METADATA",
    "REPOSITORY_META",
    "REPOSITORY_TEMP_PREFIX",
    "ResolvedRepository",
    "classify_reference",
    "hydrate_weights",
    "load_json_object",
    "load_model",
    "load_model_state_dict",
    "load_processor",
    "load_registered_model",
    "load_registered_processor",
    "model_values",
    "repository_staging",
    "resolve_hub_repository",
    "resolve_repository",
    "save_model",
    "upload_folder",
    "upload_repository",
    "validate_subdirectory",
    "write_repository_meta",
)


def __getattr__(name: str):
    try:
        module_name, attribute = _LAZY_EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = getattr(import_module(module_name, __name__), attribute)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | _LAZY_EXPORTS.keys())
