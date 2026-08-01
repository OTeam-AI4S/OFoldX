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

from ofoldx import AutoPipeline, AutoPipelineForFold, pipeline
from ofoldx.hub import save_model
from tests.pipelines.repository import RepositoryCompositePipeline, RepositoryModelPipeline, ShiftedChildPipeline


class TestAutoPipeline:
    def test_local_repository(self, tmp_path: Path, repository_model: Any, repository_processor: Any) -> None:
        RepositoryModelPipeline(model=repository_model, processor=repository_processor).save(tmp_path)
        loaded = pipeline(
            "fold",
            model=tmp_path,
            token="token",
            device="cpu",
            dtype=torch.float64,
            backend="eager",
        )
        auto_loaded = AutoPipeline(tmp_path, dtype=torch.float64, backend="eager")

        input = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
        expected = input * 2 * torch.arange(3, dtype=torch.float64) + torch.arange(3, dtype=torch.float64) + 3
        torch.testing.assert_close(loaded(input), expected)
        torch.testing.assert_close(auto_loaded(input), expected)
        assert loaded.source is not None
        assert loaded.source.path == tmp_path

    def test_custom_architecture(self, tmp_path: Path, register_pipeline, repository_pipeline) -> None:
        class CustomLoader(RepositoryModelPipeline):
            @classmethod
            def from_pretrained(
                cls, pretrained_model_name_or_path, *, revision=None, token=None, device=None, dtype=None, backend=None
            ):
                return cls(
                    model=repository_pipeline.model,
                    processor=repository_pipeline.processor,
                    source=pretrained_model_name_or_path,
                )

        register_pipeline("test_custom_loader", pipeline=CustomLoader, model_architecture="test_external")
        (tmp_path / "model.json").write_text('{"architecture": "test_external"}', encoding="utf-8")

        loaded = AutoPipelineForFold(tmp_path)

        assert isinstance(loaded, CustomLoader)
        assert loaded.source is not None
        assert loaded.source.path == tmp_path
        torch.testing.assert_close(loaded(torch.ones(3)), repository_pipeline(torch.ones(3)))

    def test_model_only_requires_task(self, tmp_path: Path, repository_model: Any, repository_processor: Any) -> None:
        save_model(tmp_path, model=repository_model, processor=repository_processor)

        with pytest.raises(ValueError, match="requires an explicit task"):
            AutoPipeline(tmp_path)

    @pytest.mark.usefixtures("composite_pipelines")
    def test_task_is_case_insensitive(self, tmp_path: Path, repository_model: Any, repository_processor: Any) -> None:
        workflow = ShiftedChildPipeline(model=repository_model, processor=repository_processor)
        workflow.save(tmp_path)
        values = torch.tensor([1.0, 2.0, 3.0])

        torch.testing.assert_close(pipeline("FOLD", model=tmp_path)(values), workflow(values))

    def test_hub_revision(
        self,
        tmp_path: Path,
        repository_model: Any,
        repository_processor: Any,
    ) -> None:
        cache = tmp_path / "models--owner--model"
        first = cache / "snapshots" / ("a" * 40)
        second = cache / "snapshots" / ("b" * 40)
        RepositoryModelPipeline(model=repository_model, processor=repository_processor).save(first)
        changed_model = type(repository_model)(type(repository_model.config)(dict(repository_model.config)))
        changed_processor = type(repository_processor)(type(repository_processor.config)(scale=3))
        with torch.no_grad():
            changed_model.bias.add_(100)
        RepositoryModelPipeline(model=changed_model, processor=changed_processor).save(second)
        refs = cache / "refs"
        refs.mkdir()
        (refs / "main").write_text(first.name, encoding="utf-8")
        (refs / "release").write_text(second.name, encoding="utf-8")

        script = """
import sys

import torch

from ofoldx import pipeline
from ofoldx.models.registry import MODELS
from ofoldx.pipelines import PIPELINES
from tests.pipelines.repository import RepositoryModel, RepositoryModelPipeline, RepositoryProcessor

MODELS.register("test_repository", model=RepositoryModel, processor=RepositoryProcessor)
PIPELINES.register("test_model_pipeline", pipeline=RepositoryModelPipeline, model_architecture="test_repository")

loaded = pipeline("fold", model="owner/model", revision="release")
assert isinstance(loaded, RepositoryModelPipeline)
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
        RepositoryModelPipeline(model=repository_model, processor=repository_processor).save(tmp_path)

        with pytest.raises(ValueError, match="does not support"):
            pipeline("design", model=tmp_path)

    def test_task(self, tmp_path: Path, repository_model: Any, repository_processor: Any) -> None:
        RepositoryModelPipeline(model=repository_model, processor=repository_processor).save(tmp_path)

        with pytest.raises(ValueError, match="does not support"):
            pipeline(cast(Any, "not_a_task"), model=tmp_path)

    @pytest.mark.parametrize(("filename", "field"), [("model.json", "architecture"), ("pipeline.json", "pipeline")])
    def test_missing_workflow_field(self, tmp_path: Path, filename: str, field: str) -> None:
        (tmp_path / filename).write_text("{}", encoding="utf-8")

        with pytest.raises(TypeError) as error:
            AutoPipelineForFold(tmp_path)

        assert str(error.value) == f"{filename} {field} must be a string"

    @pytest.mark.usefixtures("composite_pipelines")
    def test_offline_snapshot(self, tmp_path: Path, repository_model, repository_processor) -> None:
        commit = "0123456789abcdef0123456789abcdef01234567"
        cache_dir = tmp_path / "selected"
        snapshot = cache_dir / "datasets--example--workflow" / "snapshots" / commit
        child = ShiftedChildPipeline(model=repository_model, processor=repository_processor)
        nested = RepositoryCompositePipeline(root=child, child=child)
        RepositoryCompositePipeline(root=nested, child=child).save(snapshot, max_shard_size=16)

        script = """
import sys

import torch

from ofoldx import AutoModel, AutoPipeline, AutoPipelineForFold, AutoProcessor, hub
from ofoldx.hub import resolve_hub_repository
from ofoldx.models.registry import MODELS
from ofoldx.pipelines import PIPELINES
from tests.pipelines.repository import (
    RepositoryCompositePipeline,
    RepositoryModel,
    RepositoryProcessor,
    ShiftedChildPipeline,
)

MODELS.register("test_repository", model=RepositoryModel, processor=RepositoryProcessor)
PIPELINES.register("test_shifted_child", pipeline=ShiftedChildPipeline)
PIPELINES.register("test_composite_pipeline", pipeline=RepositoryCompositePipeline)

# Keep the Hub client offline while exercising the explicit per-snapshot setting.
hub.HF_HUB_OFFLINE = False
snapshot = resolve_hub_repository(
    "example/workflow", revision=sys.argv[1], cache_dir=sys.argv[2], repo_type="dataset", local_files_only=True
)
cached = AutoPipelineForFold.from_pretrained(snapshot)
auto_cached = AutoPipeline.from_pretrained(snapshot)
local = AutoPipelineForFold(snapshot.path)
assert isinstance(cached, RepositoryCompositePipeline)
assert isinstance(auto_cached, RepositoryCompositePipeline)
input = torch.tensor([1., 2., 3.])
torch.testing.assert_close(cached(input), local(input))
torch.testing.assert_close(auto_cached(input), local(input))

assert isinstance(cached.root, RepositoryCompositePipeline)
child = RepositoryCompositePipeline.load_component(snapshot, role="root")
torch.testing.assert_close(child(input), local.root(input))
source = child.root.source
assert source.local_files_only
assert source.repo_type == "dataset"
assert source.commit == sys.argv[1]
assert source.subdirectory == "root/root"
model = AutoModel.from_pretrained(source)
assert isinstance(model, RepositoryModel)
torch.testing.assert_close(model.weight, AutoModel(source.path).weight)
assert AutoProcessor.from_pretrained(source).config == AutoProcessor(source.path).config
"""
        subprocess.run(
            [sys.executable, "-c", script, commit, str(cache_dir)],
            cwd=Path(__file__).resolve().parents[2],
            env={**os.environ, "HF_HUB_OFFLINE": "1", "HF_HUB_CACHE": str(tmp_path)},
            check=True,
        )
