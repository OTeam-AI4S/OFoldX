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

r"""Download and explicitly publish versioned CCD datasets on the Hugging Face Hub."""

from __future__ import annotations

from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING

from ...chemistry.ccd import (
    ARTIFACT_FILENAME,
    DEFAULT_REPOSITORY,
    DEFAULT_REVISION,
    PROVENANCE_FILENAME,
    resolve_snapshot,
)
from ...chemistry.definitions import validate_library
from ...hub import upload_folder

if TYPE_CHECKING:
    from huggingface_hub import CommitInfo


def download(
    repo_id: str = DEFAULT_REPOSITORY,
    *,
    revision: str = DEFAULT_REVISION,
    token: str | None = None,
    local_files_only: bool = False,
) -> Path:
    r"""
    Download a CCD artifact and provenance sidecar from one dataset snapshot.

    Args:
        repo_id: Dataset repository. Defaults to `oteam/ccd`.
        revision: Dataset tag, branch, or full commit. Defaults to main. Select a full
            commit when a run needs a fixed snapshot.
        token: Optional Hub authentication token.
        local_files_only: Whether to resolve files only from the existing Hub cache.

    Returns:
        The cached `components.safetensors` path after schema, payload, and sidecar checks.
            Both files are resolved at the same dataset commit.

    Raises:
        InvalidRequestError: The requested revision is empty (`ccd_revision_invalid`).
        UnsupportedError: The artifact schema is unsupported.
        ContradictionError: The artifact or its provenance sidecar is inconsistent.
    """
    directory = resolve_snapshot(repo_id, revision=revision, token=token, local_files_only=local_files_only)
    return validate_library(directory)


def upload(
    directory: str | PathLike[str],
    repo_id: str,
    *,
    token: str | None = None,
    private: bool = False,
) -> CommitInfo:
    r"""
    Validate and publish a built CCD dataset with its card and provenance.

    Args:
        directory: Dataset directory produced by `build_artifact`.
        repo_id: Destination Hub dataset repository.
        token: Optional Hub authentication token.
        private: Whether to create the repository as private.

    Returns:
        Hub commit information for the completed upload.

    Raises:
        FileNotFoundError: The dataset card or a required artifact file is missing.
        UnsupportedError: The artifact schema is unsupported.
        ContradictionError: The artifact or sidecar fails validation.

    Notes:
        Publication includes the artifact, provenance sidecar, and README only.
        Other local files and unrelated remote files are retained.
    """
    directory = Path(directory).expanduser()
    if not (directory / "README.md").is_file():
        raise FileNotFoundError(f"CCD dataset README.md is required before upload: {directory / 'README.md'}")
    validate_library(directory)

    return upload_folder(
        directory,
        repo_id,
        repo_type="dataset",
        token=token,
        private=private,
        allow_patterns=[ARTIFACT_FILENAME, PROVENANCE_FILENAME, "README.md"],
    )
