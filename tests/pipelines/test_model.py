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

r"""Behavior of ofoldx.pipelines.model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

import pytest
import torch
import yaml

import ofoldx
from ofoldx.models.base import Model, Processor
from ofoldx.pipelines import ModelPipeline, ScorePipeline
from tests.pipelines.repository import RepositoryModelPipeline


class RepositoryScorePipeline(ModelPipeline[Model, Processor], ScorePipeline):
    model_architecture = "test_repository"

    def prepare(self, input: torch.Tensor) -> torch.Tensor:
        return input * self.processor.config.scale

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return input * self.model.weight + self.model.bias

    def postprocess(self, input: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        return output.mean()

    def score(self, input: torch.Tensor) -> torch.Tensor:
        prepared = self.prepare(input)
        return self.postprocess(prepared, self.forward(prepared))


class RepositoryCustomPipeline(RepositoryScorePipeline):
    task: ClassVar[str] = "custom"

    def postprocess(self, input: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        return output.sum()


@pytest.fixture
def repository_tasks(register_pipeline) -> None:
    register_pipeline("test_repository_score", pipeline=RepositoryScorePipeline, model_architecture="test_repository")
    register_pipeline("test_repository_custom", pipeline=RepositoryCustomPipeline, model_architecture="test_repository")


class TestModelPipeline:
    def test_invalid_dtype(self, repository_model, repository_processor) -> None:
        pipeline = RepositoryModelPipeline(model=repository_model, processor=repository_processor)
        model_dtype = repository_model.weight.dtype
        processor_dtype = repository_processor.dtype

        with pytest.raises(TypeError, match="floating-point torch dtype"):
            pipeline.to(dtype=torch.complex64)

        assert pipeline.model.weight.dtype == model_dtype
        assert pipeline.processor.dtype == processor_dtype

    def test_registered_subclass(
        self, tmp_path: Path, repository_model: Any, repository_processor: Any, register_model, register_pipeline
    ) -> None:
        class CustomModel(type(repository_model)):
            pass

        class CustomProcessor(type(repository_processor)):
            pass

        workflow = RepositoryModelPipeline(model=CustomModel(), processor=CustomProcessor())
        assert isinstance(workflow.model, CustomModel)
        assert isinstance(workflow.processor, CustomProcessor)
        assert workflow(torch.ones(3)).shape == (3,)
        destination = tmp_path / "unregistered"
        with pytest.raises(TypeError, match="register the exact classes"):
            workflow.save(destination)
        assert not destination.exists()
        with pytest.raises(TypeError, match="test_repository"):
            RepositoryModelPipeline(model=repository_model, processor=Processor())

        register_model("test_custom_pair_identity", model=CustomModel, processor=CustomProcessor)
        with pytest.raises(TypeError, match="test_repository"):
            workflow.save(destination)
        assert not destination.exists()

        class CustomPipeline(RepositoryModelPipeline):
            model_architecture = "test_custom_pair_identity"

        register_pipeline(
            "test_custom_pair_pipeline", pipeline=CustomPipeline, model_architecture="test_custom_pair_identity"
        )
        workflow = CustomPipeline(model=CustomModel(), processor=CustomProcessor())
        workflow.save(tmp_path / "registered")
        loaded = CustomPipeline.from_pretrained(tmp_path / "registered")
        assert type(loaded.model) is CustomModel
        assert type(loaded.processor) is CustomProcessor
        torch.testing.assert_close(loaded(torch.ones(3)), workflow(torch.ones(3)))

    def test_invalid_registered_layout(
        self, tmp_path, repository_model, repository_processor, register_model, register_pipeline
    ) -> None:
        class LayoutProcessor(type(repository_processor)):
            def validate_model_input_layout(self, model: Model) -> None:
                supported_layouts = {2: model.config.width}
                supported_layouts[self.config.scale]

        class LayoutPipeline(RepositoryModelPipeline):
            model_architecture = "test_layout_pair"

        register_model("test_layout_pair", model=type(repository_model), processor=LayoutProcessor)
        register_pipeline("test_layout_pipeline", pipeline=LayoutPipeline)
        workflow = LayoutPipeline(model=repository_model, processor=LayoutProcessor(repository_processor.config))
        workflow.processor.config.scale = 4
        destination = tmp_path / "repository"

        with pytest.raises(KeyError, match="4"):
            workflow.save(destination)
        assert not destination.exists()

    def test_eval_gradients(self, repository_model: Any, repository_processor: Any) -> None:
        assert repository_model.training
        pipeline = RepositoryModelPipeline(model=repository_model, processor=repository_processor)
        assert not pipeline.model.training
        output = pipeline(torch.ones(3)).sum()
        output.backward()
        assert pipeline.model.weight.grad is not None
        pipeline.model.train()
        assert pipeline.model.training

    def test_roundtrip(
        self,
        tmp_path: Path,
        repository_model: Any,
        repository_processor: Any,
    ) -> None:
        pipeline = RepositoryModelPipeline(model=repository_model, processor=repository_processor)
        assert pipeline.source is None

        pipeline.save(tmp_path)
        loaded = RepositoryModelPipeline.from_pretrained(tmp_path, backend="eager")

        assert json.loads((tmp_path / "pipeline.json").read_text(encoding="utf-8")) == {
            "pipeline": "test_model_pipeline"
        }
        assert yaml.safe_load((tmp_path / "meta.yaml").read_text(encoding="utf-8")) == {
            "library": "ofoldx",
            "version": ofoldx.__version__,
            "architecture": "test_repository",
            "pipeline": "test_model_pipeline",
        }
        assert type(loaded.model) is type(repository_model)
        assert type(loaded.processor) is type(repository_processor)
        assert loaded.source is not None
        assert loaded.source.path == tmp_path
        assert loaded.source.subdirectory == ""
        assert loaded.processor.config is not None
        assert repository_processor.config is not None
        assert dict(loaded.processor.config) == dict(repository_processor.config)
        assert loaded.processor.dtype is torch.float16
        assert loaded.model.backend == "eager"
        input = torch.tensor([1.0, 2.0, 3.0])
        torch.testing.assert_close(loaded(input), pipeline(input))

    def test_model_repository_stages(self, tmp_path: Path, repository_model: Any, repository_processor: Any) -> None:
        from ofoldx import AutoPipelineForFold, save_model

        save_model(tmp_path, model=repository_model, processor=repository_processor)
        loaded = AutoPipelineForFold.from_pretrained(pretrained_model_name_or_path=tmp_path)
        assert isinstance(loaded, RepositoryModelPipeline)
        assert loaded.id == "test_model_pipeline"
        assert loaded.task == "fold"

        input = torch.tensor([1.0, 2.0, 3.0])
        prepared = loaded.prepare(input)
        staged = loaded.postprocess(prepared, loaded.forward(prepared))
        torch.testing.assert_close(staged, torch.tensor([3.0, 8.0, 17.0]))
        torch.testing.assert_close(loaded(input), staged)

    @pytest.mark.usefixtures("repository_tasks")
    def test_task_counterparts(self, tmp_path: Path, repository_model: Any, repository_processor: Any) -> None:
        from ofoldx import AutoPipelineForFold, AutoPipelineForScore

        designer = RepositoryModelPipeline(model=repository_model, processor=repository_processor)
        designer.save(tmp_path)
        scorer = AutoPipelineForScore(tmp_path)
        input = torch.tensor([1.0, 2.0, 3.0])
        expected = (input * 2 * torch.arange(3) + torch.arange(3) + 3).mean()
        torch.testing.assert_close(scorer(input), expected)
        assert scorer.task == "score"
        assert scorer.source.path == tmp_path
        scorer.save(tmp_path / "score")
        folded = AutoPipelineForFold(tmp_path / "score")
        torch.testing.assert_close(folded(input).mean(), expected)

    @pytest.mark.usefixtures("repository_tasks")
    def test_custom_task(self, tmp_path: Path, repository_model: Any, repository_processor: Any) -> None:
        from ofoldx import pipeline, save_model

        save_model(tmp_path, model=repository_model, processor=repository_processor)
        loaded = pipeline("custom", model=tmp_path)
        input = torch.tensor([1.0, 2.0, 3.0])
        expected = (input * 2 * torch.arange(3) + torch.arange(3) + 3).sum()
        torch.testing.assert_close(loaded(input), expected)
        assert loaded.task == "custom"

    @pytest.mark.usefixtures("repository_tasks")
    def test_unregistered_task(self, tmp_path: Path, repository_model: Any, repository_processor: Any) -> None:
        class SumPipeline(RepositoryScorePipeline):
            def postprocess(self, input: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
                return output.sum()

        workflow = SumPipeline(model=repository_model, processor=repository_processor)
        input = torch.tensor([1.0, 2.0, 3.0])
        expected = (input * 2 * torch.arange(3) + torch.arange(3) + 3).sum()
        assert workflow.task == "score"
        torch.testing.assert_close(workflow(input), expected)
        with pytest.raises(KeyError):
            workflow.save(tmp_path)
