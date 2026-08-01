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

import json
from pathlib import Path
from typing import Any, ClassVar

import pytest
import torch

from ofoldx.model import Model
from ofoldx.models.registry import MODELS
from ofoldx.pipelines import PIPELINES, PairedComponent, PairedPipeline
from ofoldx.processor import Processor
from tests.conftest import RepositoryPairedPipeline


class RepositoryScorePipeline(PairedPipeline[Model, Processor]):
    task: ClassVar[str] = "score"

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

    __call__ = score


PIPELINES.register("test_repository_score", pipeline=RepositoryScorePipeline, model_architecture="test_repository")


class RepositoryCustomPipeline(RepositoryScorePipeline):
    task: ClassVar[str] = "custom"

    def postprocess(self, input: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        return output.sum()


PIPELINES.register("test_repository_custom", pipeline=RepositoryCustomPipeline, model_architecture="test_repository")


class RepositoryPairedComponent(PairedComponent[Model, Processor]):
    model_architecture = "test_repository"


class TestPairedComponent:
    def test_invalid_dtype(self, repository_model, repository_processor) -> None:
        component = RepositoryPairedComponent(model=repository_model, processor=repository_processor)
        model_dtype = repository_model.weight.dtype
        processor_dtype = repository_processor.dtype

        with pytest.raises(TypeError, match="floating-point torch dtype"):
            component.to(dtype=torch.complex64)

        assert component.model.weight.dtype == model_dtype
        assert component.processor.dtype == processor_dtype

    def test_round_trip(
        self,
        tmp_path: Path,
        repository_model: Any,
        repository_processor: Any,
    ) -> None:
        component = RepositoryPairedComponent(model=repository_model, processor=repository_processor)
        assert component.source is None
        (tmp_path / "pipeline.json").write_text("{}", encoding="utf-8")

        component.save(tmp_path)
        loaded = RepositoryPairedComponent.from_pretrained(tmp_path, backend="eager")

        assert (tmp_path / "model.json").is_file()
        assert (tmp_path / "processor.json").is_file()
        assert not (tmp_path / "pipeline.json").exists()
        assert type(loaded.model) is type(repository_model)
        assert type(loaded.processor) is type(repository_processor)
        assert loaded.source is not None
        assert loaded.source.path == tmp_path
        assert loaded.source.subdirectory == ""
        assert loaded.model.backend == "eager"


class TestPairedPipeline:
    def test_registered_subclass(self, tmp_path: Path, repository_model: Any, repository_processor: Any) -> None:
        class CustomModel(type(repository_model)):
            pass

        class CustomProcessor(type(repository_processor)):
            pass

        workflow = RepositoryPairedPipeline(model=CustomModel(), processor=CustomProcessor())
        assert isinstance(workflow.model, CustomModel)
        assert isinstance(workflow.processor, CustomProcessor)
        assert workflow(torch.ones(3)).shape == (3,)
        destination = tmp_path / "unregistered"
        with pytest.raises(TypeError, match="register the exact classes"):
            workflow.save(destination)
        assert not destination.exists()
        with pytest.raises(TypeError, match="test_repository"):
            RepositoryPairedPipeline(model=repository_model, processor=Processor())

        MODELS.register("test_custom_pair_identity", model=CustomModel, processor=CustomProcessor)

        class CustomPipeline(RepositoryPairedPipeline):
            model_architecture = "test_custom_pair_identity"

        PIPELINES.register(
            "test_custom_pair_pipeline", pipeline=CustomPipeline, model_architecture="test_custom_pair_identity"
        )
        workflow = CustomPipeline(model=CustomModel(), processor=CustomProcessor())
        workflow.save(tmp_path / "registered")
        loaded = CustomPipeline.from_pretrained(tmp_path / "registered")
        assert type(loaded.model) is CustomModel
        assert type(loaded.processor) is CustomProcessor
        torch.testing.assert_close(loaded(torch.ones(3)), workflow(torch.ones(3)))

    def test_invalid_registered_layout(self, tmp_path, repository_model, repository_processor) -> None:
        class LayoutProcessor(type(repository_processor)):
            def validate_model_input_layout(self, model: Model) -> None:
                supported_layouts = {2: model.config.width}
                supported_layouts[self.config.scale]

        class LayoutPipeline(RepositoryPairedPipeline):
            model_architecture = "test_layout_pair"

        MODELS.register("test_layout_pair", model=type(repository_model), processor=LayoutProcessor)
        PIPELINES.register("test_layout_pipeline", pipeline=LayoutPipeline)
        workflow = LayoutPipeline(model=repository_model, processor=LayoutProcessor(repository_processor.config))
        workflow.processor.config.scale = 4
        destination = tmp_path / "repository"

        with pytest.raises(KeyError, match="4"):
            workflow.save(destination)
        assert not destination.exists()

    def test_eval_gradients(self, repository_model: Any, repository_processor: Any) -> None:
        assert repository_model.training
        pipeline = RepositoryPairedPipeline(model=repository_model, processor=repository_processor)
        assert not pipeline.model.training
        output = pipeline(torch.ones(3)).sum()
        output.backward()
        assert pipeline.model.weight.grad is not None
        pipeline.model.train()
        assert pipeline.model.training

    def test_round_trip(
        self,
        tmp_path: Path,
        repository_model: Any,
        repository_processor: Any,
    ) -> None:
        pipeline = RepositoryPairedPipeline(model=repository_model, processor=repository_processor)
        assert pipeline.source is None

        pipeline.save(tmp_path)
        loaded = RepositoryPairedPipeline.from_pretrained(tmp_path, backend="eager")

        assert json.loads((tmp_path / "pipeline.json").read_text(encoding="utf-8")) == {
            "pipeline": "test_paired_pipeline"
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
        assert isinstance(loaded, RepositoryPairedPipeline)
        assert loaded.id == "test_paired_pipeline"
        assert loaded.task == "fold"

        input = torch.tensor([1.0, 2.0, 3.0])
        prepared = loaded.prepare(input)
        staged = loaded.postprocess(prepared, loaded.forward(prepared))
        torch.testing.assert_close(staged, torch.tensor([3.0, 8.0, 17.0]))
        torch.testing.assert_close(loaded(input), staged)

    def test_task_counterparts(self, tmp_path: Path, repository_model: Any, repository_processor: Any) -> None:
        from ofoldx import AutoPipelineForFold, AutoPipelineForScore

        designer = RepositoryPairedPipeline(model=repository_model, processor=repository_processor)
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

    def test_custom_task(self, tmp_path: Path, repository_model: Any, repository_processor: Any) -> None:
        from ofoldx import pipeline, save_model

        save_model(tmp_path, model=repository_model, processor=repository_processor)
        loaded = pipeline("custom", model=tmp_path)
        input = torch.tensor([1.0, 2.0, 3.0])
        expected = (input * 2 * torch.arange(3) + torch.arange(3) + 3).sum()
        torch.testing.assert_close(loaded(input), expected)
        assert loaded.task == "custom"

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
