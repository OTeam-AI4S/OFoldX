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

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from ofoldx.hub import (
    MIRROR_REPOSITORY,
    MODEL_METADATA,
    PIPELINE_METADATA,
    PROCESSOR_METADATA,
    REPOSITORY_META,
    ResolvedRepository,
    resolve_hub_repository,
    resolve_repository,
)


@pytest.fixture
def dataset_snapshot(tmp_path: Path) -> Path:
    cache = tmp_path / "cache" / "datasets--example--ccd"
    commit = "0123456789abcdef0123456789abcdef01234567"
    snapshot = cache / "snapshots" / commit
    snapshot.mkdir(parents=True)
    (cache / "refs").mkdir()
    (cache / "refs" / "release").write_text(commit, encoding="utf-8")
    (snapshot / "README.md").write_text("Example dataset\n", encoding="utf-8")
    return snapshot


class TestResolveRepository:
    def test_relative_repository(self, tmp_path: Path) -> None:
        original = tmp_path / "original"
        (original / "target").mkdir(parents=True)
        (original / "repository").symlink_to("target", target_is_directory=True)
        elsewhere = tmp_path / "elsewhere"
        (elsewhere / "repository").mkdir(parents=True)

        script = """
import os
import sys
from pathlib import Path

from ofoldx.hub import ResolvedRepository, resolve_repository

original, elsewhere = map(Path, sys.argv[1:])
relative = Path("repository")
explicit = ResolvedRepository(relative, subdirectory="component", repo_type="dataset")
for reference in (relative, explicit):
    os.chdir(original)
    source = resolve_repository(reference)
    os.chdir(elsewhere)
    assert resolve_repository(source).path == original / relative, source
    if reference is explicit:
        assert source.subdirectory == "component"
        assert source.repo_type == "dataset"
"""
        subprocess.run(
            [sys.executable, "-c", script, str(original), str(elsewhere)],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
        )

    def test_local_offline_policy(self, tmp_path: Path) -> None:
        for source in (tmp_path, ResolvedRepository(tmp_path)):
            resolved = resolve_repository(source, local_files_only=True)
            assert resolve_repository(resolved).local_files_only

    def test_home_repository(self) -> None:
        home = Path("~")
        assert resolve_repository(ResolvedRepository(home)) == resolve_repository(home)

    def test_cached_dataset(self, tmp_path, dataset_snapshot):
        repository = resolve_hub_repository(
            "example/ccd", revision="release", cache_dir=tmp_path / "cache", repo_type="dataset", local_files_only=True
        )

        assert repository.path == dataset_snapshot
        assert repository.repository == "example/ccd"
        assert repository.commit == dataset_snapshot.name
        assert repository.repo_type == "dataset"

    def test_relative_cache(self, tmp_path: Path, dataset_snapshot: Path) -> None:
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        script = """
import os
from pathlib import Path
from sys import argv

from ofoldx.hub import resolve_hub_repository, resolve_repository

root, snapshot, elsewhere = map(Path, argv[1:])
os.chdir(root)
source = resolve_hub_repository(
    "example/ccd", revision="release", cache_dir="cache", repo_type="dataset", local_files_only=True
)
assert source.path == snapshot
os.chdir(elsewhere)
restored = resolve_repository(source, allow_patterns=("README.md",), local_files_only=True)
assert restored == source
assert restored.commit == snapshot.name
assert restored.repo_type == "dataset"
"""
        subprocess.run(
            [sys.executable, "-c", script, str(tmp_path), str(dataset_snapshot), str(elsewhere)],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
        )

    @pytest.mark.parametrize(
        ("repo_id", "commit", "revision"),
        [
            ("example/model", "immutable-commit", "other-commit"),
            (None, None, "main"),
            ("example/model", None, None),
        ],
        ids=("changed-revision", "local-revision", "missing-commit"),
    )
    def test_invalid_revision(self, tmp_path, repo_id, commit, revision):
        repository = ResolvedRepository(tmp_path, repo_id, commit)

        with pytest.raises(ValueError):
            resolve_repository(repository, revision=revision, local_files_only=True)

    @pytest.mark.parametrize("subdirectory", ["..", "../outside", "/abs", "a/../b", "a\\b"])
    def test_invalid_subdirectory(self, tmp_path: Path, subdirectory: str) -> None:
        repository = ResolvedRepository(tmp_path, "example/model", "immutable-commit", subdirectory)
        with pytest.raises(ValueError, match="subdirectory"):
            _ = repository.cache_dir
        with pytest.raises(ValueError, match="subdirectory"):
            resolve_repository(repository, local_files_only=True)

    def test_metadata_patterns(self) -> None:
        assert REPOSITORY_META == "meta.yaml"
        for patterns in (MODEL_METADATA, PROCESSOR_METADATA, PIPELINE_METADATA):
            assert REPOSITORY_META in patterns
        assert {"meta.yaml", "*/meta.yaml"} <= set(MIRROR_REPOSITORY)
