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

import os
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest
import torch

from ofoldx import pipeline
from ofoldx.api.tasks import read_input
from ofoldx.io import save_structure
from tests.conftest import RepositoryPairedPipeline


class TestReadInput:
    def test_structure(self, peptide) -> None:
        structure = peptide("ALA")

        assert read_input(structure) is structure

    def test_native_artifact(self, tmp_path: Path, peptide) -> None:
        structure = peptide("ALA", "GLY")
        save_structure(structure, tmp_path / "sample.safetensors")

        assert read_input(tmp_path / "sample.safetensors").digest() == structure.digest()


class TestPipeline:
    def test_local_repository(self, tmp_path: Path, repository_model: Any, repository_processor: Any) -> None:
        RepositoryPairedPipeline(model=repository_model, processor=repository_processor).save(tmp_path)
        loaded = pipeline(
            "fold",
            model=tmp_path,
            token="token",
            device="cpu",
            dtype=torch.float64,
            backend="eager",
        )

        input = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
        expected = input * 2 * torch.arange(3, dtype=torch.float64) + torch.arange(3, dtype=torch.float64) + 3
        torch.testing.assert_close(loaded(input), expected)
        assert loaded.source is not None
        assert loaded.source.path == tmp_path

    def test_hub_revision(
        self,
        tmp_path: Path,
        repository_model: Any,
        repository_processor: Any,
    ) -> None:
        cache = tmp_path / "models--owner--model"
        first = cache / "snapshots" / ("a" * 40)
        second = cache / "snapshots" / ("b" * 40)
        RepositoryPairedPipeline(model=repository_model, processor=repository_processor).save(first)
        changed_model = type(repository_model)(type(repository_model.config)(dict(repository_model.config)))
        changed_processor = type(repository_processor)(type(repository_processor.config)(scale=3))
        with torch.no_grad():
            changed_model.bias.add_(100)
        RepositoryPairedPipeline(model=changed_model, processor=changed_processor).save(second)
        refs = cache / "refs"
        refs.mkdir()
        (refs / "main").write_text(first.name, encoding="utf-8")
        (refs / "release").write_text(second.name, encoding="utf-8")

        script = """
import sys

import torch

from ofoldx import pipeline
from tests.conftest import RepositoryModel, RepositoryPairedPipeline

loaded = pipeline("fold", model="owner/model", revision="release")
assert isinstance(loaded, RepositoryPairedPipeline)
assert isinstance(loaded.model, RepositoryModel)
assert loaded.source.commit == sys.argv[1]
torch.testing.assert_close(loaded(torch.tensor([1., 2., 3.])), torch.tensor([103., 110., 123.]))
assert pipeline("fold", model=loaded.source).source == loaded.source
"""
        subprocess.run(
            [sys.executable, "-c", script, second.name],
            cwd=Path(__file__).resolve().parents[2],
            env={**os.environ, "HF_HUB_OFFLINE": "1", "HF_HUB_CACHE": str(tmp_path)},
            check=True,
        )

    def test_capability(self, tmp_path: Path, repository_model: Any, repository_processor: Any) -> None:
        RepositoryPairedPipeline(model=repository_model, processor=repository_processor).save(tmp_path)

        with pytest.raises(ValueError, match="does not support"):
            pipeline("design", model=tmp_path)

    def test_task(self, tmp_path: Path, repository_model: Any, repository_processor: Any) -> None:
        RepositoryPairedPipeline(model=repository_model, processor=repository_processor).save(tmp_path)

        with pytest.raises(ValueError, match="does not support"):
            pipeline(cast(Any, "not_a_task"), model=tmp_path)
