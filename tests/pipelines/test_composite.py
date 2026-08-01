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
import yaml

import ofoldx
from ofoldx import AutoModel, AutoPipelineForFold, AutoProcessor
from ofoldx.pipelines import ComponentSpec, Pipeline
from ofoldx.pipelines.composite import iter_models
from tests.pipelines.repository import (
    CompositeChildPipeline,
    RepositoryCompositePipeline,
    RepositoryConfig,
    RepositoryModel,
    RepositoryProcessor,
    RepositoryProcessorConfig,
    ShiftedChildPipeline,
)


@pytest.mark.usefixtures("composite_pipelines")
class TestCompositePipeline:
    @pytest.fixture
    def saved_workflow(
        self, tmp_path: Path, repository_model: RepositoryModel, repository_processor: RepositoryProcessor
    ) -> RepositoryCompositePipeline:
        workflow = RepositoryCompositePipeline(
            root=CompositeChildPipeline(model=repository_model, processor=repository_processor),
            child=CompositeChildPipeline(
                model=RepositoryModel(RepositoryConfig({"width": 2})),
                processor=RepositoryProcessor(RepositoryProcessorConfig({"scale": 7}), dtype=torch.float64),
            ),
        )
        workflow.save(tmp_path)
        return workflow

    def test_eval_gradients(self, repository_model: Any, repository_processor: Any) -> None:
        child = CompositeChildPipeline(model=repository_model, processor=repository_processor)
        child.model.train()
        assert child.model.training
        workflow = RepositoryCompositePipeline(root=child, child=child)
        assert not child.model.training
        workflow(torch.ones(3)).sum().backward()
        assert child.model.weight.grad is not None
        child.model.train()
        assert child.model.training

    def test_nested_eval(self, repository_model: Any, repository_processor: Any) -> None:
        leaf = CompositeChildPipeline(model=repository_model, processor=repository_processor)
        inner = RepositoryCompositePipeline(root=leaf, child=leaf)
        leaf.model.train()
        assert leaf.model.training
        workflow = RepositoryCompositePipeline(root=inner, child=inner)
        assert list(iter_models(workflow)) == [leaf.model]
        assert not leaf.model.training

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
        root = CompositeChildPipeline(model=repository_model, processor=repository_processor)
        workflow = RepositoryCompositePipeline(root=root, child=child)
        assert workflow.components["child"] is child
        torch.testing.assert_close(workflow(torch.ones(3)), root(torch.ones(3)) + 1)

    @pytest.mark.parametrize(
        ("case", "layout", "message"),
        [
            pytest.param("empty", (("root", ""),), "nonempty directory", id="empty-directory"),
            pytest.param("separator", (("root", r"nested\root"), ("child", "child")), "subdirectory", id="backslash"),
            pytest.param(
                "directory",
                (("root", "root"), ("child", "root")),
                "share repository directory 'root'",
                id="duplicate-directory",
            ),
            pytest.param("role", (("root", "root"), ("root", "child")), "share role 'root'", id="duplicate-role"),
        ],
    )
    def test_invalid_layout(
        self, tmp_path, repository_model, repository_processor, case, layout, message, register_pipeline
    ) -> None:
        specs = tuple(ComponentSpec(role, directory) for role, directory in layout)

        class InvalidLayoutPipeline(RepositoryCompositePipeline):
            component_layout = specs

        register_pipeline(f"test_invalid_layout_{case}", pipeline=InvalidLayoutPipeline)
        child = CompositeChildPipeline(model=repository_model, processor=repository_processor)
        workflow = InvalidLayoutPipeline(root=child, child=child)
        destination = tmp_path / "repository"

        with pytest.raises(ValueError, match=message):
            workflow.save(destination)
        assert not destination.exists()

    @pytest.mark.parametrize("directory", ["a/child", "a/other"])
    def test_nested_directory(self, tmp_path, repository_model, repository_processor, register_pipeline, directory):
        class OuterPipeline(RepositoryCompositePipeline):
            component_layout = (ComponentSpec("root", "a"), ComponentSpec("child", directory))

        register_pipeline("test_outer_pipeline", pipeline=OuterPipeline)
        leaf = CompositeChildPipeline(model=repository_model, processor=repository_processor)
        sibling = CompositeChildPipeline(model=repository_model, processor=RepositoryProcessor())
        outer = OuterPipeline(root=RepositoryCompositePipeline(root=leaf, child=leaf), child=sibling)
        destination = tmp_path / "repository"
        if directory == "a/child":
            with pytest.raises(ValueError, match="share repository directory 'a/child'"):
                outer.save(destination)
            assert not destination.exists()
        else:
            outer.save(destination)
            loaded = OuterPipeline.from_pretrained(destination)
            nested = loaded.components["root"]
            assert isinstance(nested, RepositoryCompositePipeline)
            assert nested.child.processor.config == leaf.processor.config
            assert loaded.child.processor.config == sibling.processor.config

    @pytest.mark.parametrize("case", ["pipeline", "nonexecutable", "pair", "nested_pair"])
    def test_invalid_child(self, tmp_path, repository_model, repository_processor, case) -> None:
        root = CompositeChildPipeline(model=repository_model, processor=repository_processor)
        child: Any
        if case == "pipeline":

            class UnregisteredChildPipeline(CompositeChildPipeline):
                pass

            child = UnregisteredChildPipeline(model=repository_model, processor=repository_processor)
            error = pytest.raises(KeyError)
        elif case == "nonexecutable":
            child = object()
            error = pytest.raises(TypeError, match="role 'child' requires an executable Pipeline")
        else:

            class UnregisteredModel(RepositoryModel):
                pass

            model = UnregisteredModel(repository_model.config)
            child = CompositeChildPipeline(model=model, processor=repository_processor)
            if case == "nested_pair":
                child = RepositoryCompositePipeline(root=root, child=child)
            error = pytest.raises(TypeError, match="register the exact classes")

        destination = tmp_path / "repository"
        with error:
            RepositoryCompositePipeline(root=root, child=child).save(destination)
        assert not destination.exists()

    @pytest.mark.parametrize("case", ["child_workflow", "metadata"])
    def test_failed_save_preserves_repository(
        self, tmp_path, repository_model, repository_processor, case, register_pipeline
    ) -> None:
        component = CompositeChildPipeline(model=repository_model, processor=repository_processor)
        workflow = RepositoryCompositePipeline(root=component, child=component)
        input = torch.ones(3)
        expected = workflow(input)
        workflow.save(tmp_path)

        changed_processor = RepositoryProcessor(RepositoryProcessorConfig({"scale": 7}))
        root = CompositeChildPipeline(model=repository_model, processor=changed_processor)
        if case == "child_workflow":

            class MismatchedChildPipeline(CompositeChildPipeline):
                def save(self, directory, **kwargs: Any) -> None:
                    super().save(directory, **kwargs)
                    marker = Path(directory) / "pipeline.json"
                    marker.write_text('{"pipeline": "test_composite_child"}', encoding="utf-8")

            register_pipeline("test_mismatched_child", pipeline=MismatchedChildPipeline)
            child = MismatchedChildPipeline(model=repository_model, processor=repository_processor)
            error = pytest.raises(ValueError, match="child.*test_mismatched_child.*test_composite_child")
        else:
            invalid_processor = RepositoryProcessor()
            invalid_processor.config.invalid_value = float("nan")
            child = CompositeChildPipeline(model=repository_model, processor=invalid_processor)
            error = pytest.raises(ValueError, match="Out of range float values")

        with error:
            RepositoryCompositePipeline(root=root, child=child).save(tmp_path)

        loaded = RepositoryCompositePipeline.from_pretrained(tmp_path)
        assert loaded.root.processor.config == repository_processor.config
        torch.testing.assert_close(loaded(input), expected)
        marker = tmp_path / "child" / "pipeline.json"
        assert json.loads(marker.read_text(encoding="utf-8"))["pipeline"] == workflow.child.id

    def test_linked_component_directory(self, tmp_path, repository_model, repository_processor) -> None:
        child = CompositeChildPipeline(model=repository_model, processor=repository_processor)
        workflow = RepositoryCompositePipeline(root=child, child=child)
        destination = tmp_path / "workflow"
        destination.mkdir()
        shared = tmp_path / "shared"
        shared.mkdir()
        (destination / "root").symlink_to(shared, target_is_directory=True)

        with pytest.raises(NotADirectoryError):
            workflow.save(destination)

        assert (destination / "root").resolve() == shared
        assert not list(shared.iterdir())
        assert not (destination / "pipeline.json").exists()

    def test_component_directory(self, tmp_path, repository_model, repository_processor) -> None:
        child = CompositeChildPipeline(model=repository_model, processor=repository_processor)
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

    def test_roundtrip(self, tmp_path: Path, saved_workflow: RepositoryCompositePipeline) -> None:
        assert saved_workflow.source is None
        loaded = RepositoryCompositePipeline.from_pretrained(pretrained_model_name_or_path=tmp_path, backend="eager")

        assert json.loads((tmp_path / "pipeline.json").read_text(encoding="utf-8")) == {
            "pipeline": "test_composite_pipeline",
            "components": {
                "root": {"directory": "root", "pipeline": "test_composite_child"},
                "child": {"directory": "child", "pipeline": "test_composite_child"},
            },
        }
        assert yaml.safe_load((tmp_path / "meta.yaml").read_text(encoding="utf-8")) == {
            "library": "ofoldx",
            "version": ofoldx.__version__,
            "pipeline": "test_composite_pipeline",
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
        component = CompositeChildPipeline(model=repository_model, processor=repository_processor)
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
        assert yaml.safe_load((tmp_path / "meta.yaml").read_text(encoding="utf-8")) == {
            "library": "ofoldx",
            "version": ofoldx.__version__,
            "pipeline": "test_composite_pipeline",
        }
        assert notes.read_text(encoding="utf-8") == "Local notes\n"

    def test_component(self, tmp_path: Path, saved_workflow: RepositoryCompositePipeline) -> None:
        input = torch.tensor(1.0)
        for role, original in (("root", saved_workflow.root), ("child", saved_workflow.child)):
            component = RepositoryCompositePipeline.load_component(tmp_path, role=role, backend="eager")

            assert isinstance(component, CompositeChildPipeline)
            assert component.source is not None
            assert component.source.path == tmp_path / role
            assert component.source.subdirectory == role
            torch.testing.assert_close(component(input), original(input))

    def test_component_role_errors(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="has no unique component role 'missing'"):
            RepositoryCompositePipeline.load_component(tmp_path, role="missing")

    def test_wrong_workflow(
        self, tmp_path: Path, repository_model: Any, repository_processor: Any, register_pipeline
    ) -> None:
        class OtherCompositePipeline(RepositoryCompositePipeline):
            pass

        register_pipeline("test_other_composite", pipeline=OtherCompositePipeline)
        child = CompositeChildPipeline(model=repository_model, processor=repository_processor)
        RepositoryCompositePipeline(root=child, child=child).save(tmp_path)

        with pytest.raises(RuntimeError, match="invalid OtherCompositePipeline repository"):
            OtherCompositePipeline.from_pretrained(tmp_path)
        with pytest.raises(RuntimeError, match="invalid OtherCompositePipeline repository"):
            OtherCompositePipeline.load_component(tmp_path, role="child")

    def test_nested_substitution_roundtrip(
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
        assert isinstance(child, RepositoryCompositePipeline)
        torch.testing.assert_close(child(input), expected_child)
        assert child.source is not None
        assert child.source.subdirectory == "root"
        assert child.root.source is not None
        assert child.root.source.subdirectory == "root/root"
