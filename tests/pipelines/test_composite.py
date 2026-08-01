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
from typing import Any, ClassVar, cast

import pytest
import torch

from ofoldx import AutoModel, AutoPipelineForFold, AutoProcessor
from ofoldx.model import Model
from ofoldx.pipelines import PIPELINES, ComponentSpec, CompositePipeline, PairedComponent, PairedPipeline, Pipeline
from ofoldx.processor import Processor
from tests.conftest import RepositoryConfig, RepositoryModel, RepositoryProcessor, RepositoryProcessorConfig


class CompositeChildComponent(PairedPipeline[Model, Processor]):
    task: ClassVar[str] = "fold"

    model_architecture = "test_repository"

    def prepare(self, input: torch.Tensor) -> torch.Tensor:
        return input * self.processor.config.scale

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return input * self.model.weight + self.model.bias

    def postprocess(self, input: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        return output

    def fold(self, input: torch.Tensor) -> torch.Tensor:
        prepared = self.prepare(input)
        return self.postprocess(prepared, self.forward(prepared))

    __call__ = fold


PIPELINES.register("test_composite_child", pipeline=CompositeChildComponent)


class ShiftedChildPipeline(CompositeChildComponent):
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return super().forward(input) + 2.0


PIPELINES.register("test_shifted_child", pipeline=ShiftedChildPipeline)


class RepositoryCompositePipeline(CompositePipeline):
    task: ClassVar[str] = "fold"

    component_layout = (
        ComponentSpec("root", "root", CompositeChildComponent),
        ComponentSpec("child", "child", CompositeChildComponent),
    )

    def __init__(
        self,
        *,
        root: Pipeline,
        child: Pipeline,
    ) -> None:
        super().__init__({"root": root, "child": child})

    @property
    def root(self) -> CompositeChildComponent:
        return cast(CompositeChildComponent, self.components["root"])

    @property
    def child(self) -> CompositeChildComponent:
        return cast(CompositeChildComponent, self.components["child"])

    def prepare(self, input: torch.Tensor) -> torch.Tensor:
        return self.root.prepare(input)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        output = self.root.postprocess(input, self.root.forward(input))
        return self.child(output)

    def postprocess(self, input: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        return output

    def fold(self, input: torch.Tensor) -> torch.Tensor:
        prepared = self.prepare(input)
        return self.postprocess(prepared, self.forward(prepared))

    __call__ = fold


PIPELINES.register(
    "test_composite_pipeline",
    pipeline=RepositoryCompositePipeline,
)


class RepositoryPairComponent(PairedComponent[Model, Processor]):
    model_architecture = "test_repository"


class PairConditionedPipeline(CompositePipeline):
    task: ClassVar[str] = "calibrate"

    component_layout = (ComponentSpec("pair", "pair", RepositoryPairComponent),)

    def __init__(self, *, pair: RepositoryPairComponent) -> None:
        super().__init__({"pair": pair})

    @property
    def pair(self) -> RepositoryPairComponent:
        return cast(RepositoryPairComponent, self.components["pair"])

    def prepare(self, input: torch.Tensor) -> torch.Tensor:
        return input * self.pair.processor.config.scale

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return input * self.pair.model.weight + self.pair.model.bias

    def postprocess(self, input: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        return output

    def calibrate(self, input: torch.Tensor) -> torch.Tensor:
        prepared = self.prepare(input)
        return self.postprocess(prepared, self.forward(prepared))

    __call__ = calibrate


PIPELINES.register("test_pair_conditioned_pipeline", pipeline=PairConditionedPipeline)


class TestCompositePipeline:
    @pytest.fixture
    def saved_workflow(
        self, tmp_path: Path, repository_model: RepositoryModel, repository_processor: RepositoryProcessor
    ) -> RepositoryCompositePipeline:
        workflow = RepositoryCompositePipeline(
            root=CompositeChildComponent(model=repository_model, processor=repository_processor),
            child=CompositeChildComponent(
                model=RepositoryModel(RepositoryConfig({"width": 2})),
                processor=RepositoryProcessor(RepositoryProcessorConfig({"scale": 7}), dtype=torch.float64),
            ),
        )
        workflow.save(tmp_path)
        return workflow

    def test_eval_gradients(self, repository_model: Any, repository_processor: Any) -> None:
        pair = RepositoryPairComponent(model=repository_model, processor=repository_processor)
        assert pair.model.training
        workflow = PairConditionedPipeline(pair=pair)
        assert not pair.model.training
        workflow(torch.ones(3)).sum().backward()
        assert pair.model.weight.grad is not None
        pair.model.train()
        assert pair.model.training

    def test_nested_eval(self, repository_model: Any, repository_processor: Any) -> None:
        pair = RepositoryPairComponent(model=repository_model, processor=repository_processor)
        inner = PairConditionedPipeline(pair=pair)
        pair.model.train()
        assert pair.model.training
        RepositoryCompositePipeline(root=inner, child=inner)
        assert not pair.model.training

    def test_custom_pipeline_child_remains_usable(self, repository_model: Any, repository_processor: Any) -> None:
        class CustomPipeline(Pipeline):
            task: ClassVar[str] = "fold"

            def prepare(self, input: torch.Tensor) -> torch.Tensor:
                return input

            def forward(self, input: torch.Tensor) -> torch.Tensor:
                return input + 1

            def postprocess(self, input: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
                return output

            def __call__(self, input: torch.Tensor) -> torch.Tensor:
                return self.postprocess(input, self.forward(self.prepare(input)))

            @classmethod
            def from_pretrained(cls, *args: Any, **kwargs: Any):
                raise NotImplementedError

            def save(self, *args: Any, **kwargs: Any) -> None:
                raise NotImplementedError

            def to(self, *args: Any, **kwargs: Any):
                return self

            def set_backend(self, *args: Any, **kwargs: Any):
                return self

        child = CustomPipeline()
        root = CompositeChildComponent(model=repository_model, processor=repository_processor)
        workflow = RepositoryCompositePipeline(root=root, child=child)
        assert workflow.components["child"] is child
        torch.testing.assert_close(workflow(torch.ones(3)), root(torch.ones(3)) + 1)

    @pytest.mark.parametrize(
        ("case", "layout", "message"),
        [
            pytest.param("empty", (("root", ""),), "nonempty directory", id="empty-directory"),
            pytest.param(
                "directory",
                (("root", "root"), ("child", "root")),
                "share repository directory 'root'",
                id="duplicate-directory",
            ),
            pytest.param("role", (("root", "root"), ("root", "child")), "share role 'root'", id="duplicate-role"),
        ],
    )
    def test_invalid_layout(self, tmp_path, repository_model, repository_processor, case, layout, message) -> None:
        specs = tuple(ComponentSpec(role, directory, CompositeChildComponent) for role, directory in layout)

        class InvalidLayoutPipeline(RepositoryCompositePipeline):
            component_layout = specs

        PIPELINES.register(f"test_invalid_layout_{case}", pipeline=InvalidLayoutPipeline)
        child = CompositeChildComponent(model=repository_model, processor=repository_processor)
        workflow = InvalidLayoutPipeline(root=child, child=child)
        destination = tmp_path / "repository"

        with pytest.raises(ValueError, match=message):
            workflow.save(destination)
        assert not destination.exists()

    @pytest.mark.parametrize("case", ["pipeline", "non_executable", "pair", "nested_pair"])
    def test_invalid_child(self, tmp_path, repository_model, repository_processor, case) -> None:
        root = CompositeChildComponent(model=repository_model, processor=repository_processor)
        child: Pipeline | PairedComponent
        if case == "pipeline":

            class UnregisteredChildPipeline(CompositeChildComponent):
                pass

            child = UnregisteredChildPipeline(model=repository_model, processor=repository_processor)
            error = pytest.raises(KeyError)
        elif case == "non_executable":
            child = RepositoryPairComponent(model=repository_model, processor=repository_processor)
            error = pytest.raises(TypeError, match="role 'child' requires an executable Pipeline")
        else:

            class UnregisteredModel(RepositoryModel):
                pass

            model = UnregisteredModel(repository_model.config)
            child = CompositeChildComponent(model=model, processor=repository_processor)
            if case == "nested_pair":
                child = RepositoryCompositePipeline(root=root, child=child)
            error = pytest.raises(TypeError, match="register the exact classes")

        destination = tmp_path / "repository"
        with error:
            RepositoryCompositePipeline(root=root, child=child).save(destination)
        assert not destination.exists()

    @pytest.mark.parametrize("case", ["child_workflow", "metadata"])
    def test_failed_save_preserves_repository(self, tmp_path, repository_model, repository_processor, case) -> None:
        component = CompositeChildComponent(model=repository_model, processor=repository_processor)
        workflow = RepositoryCompositePipeline(root=component, child=component)
        input = torch.ones(3)
        expected = workflow(input)
        workflow.save(tmp_path)

        changed_processor = RepositoryProcessor(RepositoryProcessorConfig({"scale": 7}))
        root = CompositeChildComponent(model=repository_model, processor=changed_processor)
        if case == "child_workflow":

            class MismatchedChildPipeline(CompositeChildComponent):
                def save(self, directory, **kwargs: Any) -> None:
                    super().save(directory, **kwargs)
                    marker = Path(directory) / "pipeline.json"
                    marker.write_text('{"pipeline": "test_composite_child"}', encoding="utf-8")

            PIPELINES.register("test_mismatched_child", pipeline=MismatchedChildPipeline)
            child = MismatchedChildPipeline(model=repository_model, processor=repository_processor)
            error = pytest.raises(ValueError, match="child.*test_mismatched_child.*test_composite_child")
        else:
            invalid_processor = RepositoryProcessor()
            invalid_processor.config.invalid_value = float("nan")
            child = CompositeChildComponent(model=repository_model, processor=invalid_processor)
            error = pytest.raises(ValueError, match="Out of range float values")

        with error:
            RepositoryCompositePipeline(root=root, child=child).save(tmp_path)

        loaded = RepositoryCompositePipeline.from_pretrained(tmp_path)
        assert loaded.root.processor.config == repository_processor.config
        torch.testing.assert_close(loaded(input), expected)
        marker = tmp_path / "child" / "pipeline.json"
        assert json.loads(marker.read_text(encoding="utf-8"))["pipeline"] == workflow.child.id

    def test_non_executable_pair_round_trip(
        self,
        tmp_path: Path,
        repository_model: Any,
        repository_processor: Any,
    ) -> None:
        workflow = PairConditionedPipeline(
            pair=RepositoryPairComponent(model=repository_model, processor=repository_processor)
        )
        input = torch.tensor([1.0, 2.0, 3.0])
        expected = torch.tensor([3.0, 8.0, 17.0])
        torch.testing.assert_close(workflow(input), expected)
        workflow.save(tmp_path)
        assert not (tmp_path / "pair" / "pipeline.json").exists()

        loaded = PairConditionedPipeline.from_pretrained(tmp_path)
        torch.testing.assert_close(loaded(input), expected)
        assert loaded.pair.source is not None
        assert loaded.pair.source.path == tmp_path / "pair"
        assert loaded.pair.source.subdirectory == "pair"
        assert loaded.pair.processor.dtype == repository_processor.dtype
        assert loaded.pair.processor.device == repository_processor.device
        assert dict(loaded.pair.processor.config) == dict(repository_processor.config)

        pair = PairConditionedPipeline.load_component(tmp_path, role="pair")
        assert isinstance(pair, RepositoryPairComponent)
        assert pair.source is not None
        assert pair.source.path == loaded.pair.source.path
        assert pair.source.subdirectory == loaded.pair.source.subdirectory
        isolated = PairConditionedPipeline(pair=pair)
        torch.testing.assert_close(isolated(input), expected)

    def test_component_directory(self, tmp_path, repository_model, repository_processor) -> None:
        child = CompositeChildComponent(model=repository_model, processor=repository_processor)
        RepositoryCompositePipeline(root=child, child=child).save(tmp_path)
        marker = tmp_path / "pipeline.json"
        values = json.loads(marker.read_text(encoding="utf-8"))
        values["components"]["root"]["directory"] = "root/"
        marker.write_text(json.dumps(values), encoding="utf-8")

        loaded = RepositoryCompositePipeline.load_component(tmp_path, role="root")
        assert loaded.source is not None and loaded.source.path == tmp_path / "root"

        values["components"]["root"]["directory"] = "child"
        marker.write_text(json.dumps(values), encoding="utf-8")

        with pytest.raises(ValueError, match="component role 'root' requires repository directory 'root'"):
            RepositoryCompositePipeline.from_pretrained(tmp_path)
        with pytest.raises(ValueError, match="component role 'root' requires repository directory 'root'"):
            RepositoryCompositePipeline.load_component(tmp_path, role="root")

    def test_component_workflow(self, tmp_path, repository_model, repository_processor) -> None:
        child = ShiftedChildPipeline(model=repository_model, processor=repository_processor)
        RepositoryCompositePipeline(root=child, child=child).save(tmp_path)
        marker = tmp_path / "root" / "pipeline.json"
        marker.write_text('{"pipeline": "test_composite_child"}', encoding="utf-8")

        message = "root.*test_shifted_child.*test_composite_child"
        with pytest.raises(ValueError, match=message):
            RepositoryCompositePipeline.from_pretrained(tmp_path)
        with pytest.raises(ValueError, match=message):
            RepositoryCompositePipeline.load_component(tmp_path, role="root")

        marker.unlink()
        assert type(RepositoryCompositePipeline.load_component(tmp_path, role="root")) is ShiftedChildPipeline

    def test_round_trip(self, tmp_path: Path, saved_workflow: RepositoryCompositePipeline) -> None:
        assert saved_workflow.source is None
        loaded = RepositoryCompositePipeline.from_pretrained(pretrained_model_name_or_path=tmp_path, backend="eager")

        assert json.loads((tmp_path / "pipeline.json").read_text(encoding="utf-8")) == {
            "pipeline": "test_composite_pipeline",
            "components": {
                "root": {"directory": "root", "pipeline": "test_composite_child"},
                "child": {"directory": "child", "pipeline": "test_composite_child"},
            },
        }
        assert (tmp_path / "child" / "pipeline.json").is_file()
        assert loaded.source is not None
        assert loaded.source.path == tmp_path
        input = torch.tensor(1.0)
        for role, component, original in (
            ("root", loaded.root, saved_workflow.root),
            ("child", loaded.child, saved_workflow.child),
        ):
            assert component.source is not None
            assert component.source.path == tmp_path / role
            assert component.source.subdirectory == role
            assert component.processor.config == original.processor.config
            assert component.processor.dtype == original.processor.dtype
            assert component.model.backend == "eager"
            torch.testing.assert_close(component(input), original(input))

    def test_replaces_root_pair(self, tmp_path, repository_model, repository_processor) -> None:
        component = CompositeChildComponent(model=repository_model, processor=repository_processor)
        component.save(tmp_path, max_shard_size=16)
        notes = tmp_path / "notes.txt"
        notes.write_text("Local notes\n", encoding="utf-8")

        workflow = RepositoryCompositePipeline(root=component, child=component)
        workflow.save(tmp_path)

        loaded = AutoPipelineForFold(tmp_path)
        input = torch.ones(3)
        torch.testing.assert_close(loaded(input), workflow(input))
        for load in (AutoModel, AutoProcessor):
            with pytest.raises(FileNotFoundError, match=r"model\.json"):
                load(tmp_path)
        assert not list(tmp_path.glob("model*.safetensors*"))
        assert notes.read_text(encoding="utf-8") == "Local notes\n"

    def test_component(self, tmp_path: Path, saved_workflow: RepositoryCompositePipeline) -> None:
        input = torch.tensor(1.0)
        for role, original in (("root", saved_workflow.root), ("child", saved_workflow.child)):
            component = RepositoryCompositePipeline.load_component(tmp_path, role=role, backend="eager")

            assert isinstance(component, CompositeChildComponent)
            assert component.source is not None
            assert component.source.path == tmp_path / role
            assert component.source.subdirectory == role
            torch.testing.assert_close(component(input), original(input))

    def test_component_role_errors(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="has no unique component role 'missing'"):
            RepositoryCompositePipeline.load_component(tmp_path, role="missing")

    def test_wrong_workflow(self, tmp_path: Path, repository_model: Any, repository_processor: Any) -> None:
        class OtherCompositePipeline(RepositoryCompositePipeline):
            pass

        PIPELINES.register("test_other_composite", pipeline=OtherCompositePipeline)
        child = CompositeChildComponent(model=repository_model, processor=repository_processor)
        RepositoryCompositePipeline(root=child, child=child).save(tmp_path)

        with pytest.raises(RuntimeError, match="invalid OtherCompositePipeline repository"):
            OtherCompositePipeline.from_pretrained(tmp_path)
        with pytest.raises(RuntimeError, match="invalid OtherCompositePipeline repository"):
            OtherCompositePipeline.load_component(tmp_path, role="child")

    def test_nested_substitution_round_trip(
        self,
        tmp_path: Path,
        repository_model: Any,
        repository_processor: Any,
    ) -> None:
        from ofoldx import AutoPipelineForFold

        leaf = ShiftedChildPipeline(model=repository_model, processor=repository_processor)
        nested = RepositoryCompositePipeline(root=leaf, child=leaf)
        parent = RepositoryCompositePipeline(root=nested, child=leaf)
        input = torch.tensor([1.0, 2.0, 3.0])
        expected = parent(input)
        expected_child = nested(input)
        parent.save(tmp_path)
        loaded = AutoPipelineForFold(tmp_path)
        torch.testing.assert_close(loaded(input), expected)
        prepared = loaded.prepare(input)
        torch.testing.assert_close(loaded.postprocess(prepared, loaded.forward(prepared)), expected)
        assert isinstance(loaded.components["root"], RepositoryCompositePipeline)
        child = RepositoryCompositePipeline.load_component(tmp_path, role="root")
        torch.testing.assert_close(child(input), expected_child)
        assert child.source.subdirectory == "root"
        assert child.root.source.subdirectory == "root/root"
