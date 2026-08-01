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
from typing import Any, ClassVar, Self

import pytest

from ofoldx.pipelines import FoldPipeline
from ofoldx.pipelines.registry import PipelineRegistry


class RegisteredFoldPipeline(FoldPipeline):
    pass


class OtherFoldPipeline(FoldPipeline):
    pass


def _registry() -> PipelineRegistry:
    registry = PipelineRegistry()
    registry.register("pipeline", pipeline=RegisteredFoldPipeline)
    return registry


class TestPipelineRegistry:
    def test_lookup(self) -> None:
        registration = _registry().lookup("pipeline")

        assert registration.id == "pipeline"
        assert registration.pipeline is RegisteredFoldPipeline
        assert registration.task == "fold"

    def test_reverse_lookup(self) -> None:
        assert _registry().id_for(RegisteredFoldPipeline) == "pipeline"

    def test_builtin_default_conflict(self) -> None:
        # In this process collection may already have loaded the built-in family.
        subprocess.run(
            [
                sys.executable,
                "-c",
                """
from ofoldx.pipelines import PIPELINES, DesignPipeline
import pytest

class Plugin(DesignPipeline):
    pass

with pytest.raises(ValueError, match="default Pipeline already registered"):
    PIPELINES.register("plugin", pipeline=Plugin, model_architecture="proteinmpnn")
assert PIPELINES.for_model("proteinmpnn", "design").id == "proteinmpnn"
""",
            ],
            check=True,
        )

    def test_remove_task_default(self) -> None:
        registry = PipelineRegistry()
        registry.register("first", pipeline=RegisteredFoldPipeline, model_architecture="custom")
        del registry["FIRST"]
        with pytest.raises(KeyError):
            registry.id_for(RegisteredFoldPipeline)
        with pytest.raises(ValueError, match="does not support"):
            registry.for_model("custom", "fold")

        registry.register("second", pipeline=RegisteredFoldPipeline, model_architecture="custom")
        assert registry.id_for(RegisteredFoldPipeline) == "second"
        assert registry.for_model("CUSTOM", "FOLD").id == "second"

    def test_case_insensitive_id(self) -> None:
        assert _registry().lookup("PIPELINE") == _registry().lookup("pipeline")
        with pytest.raises(ValueError, match="not registered"):
            _registry().lookup("missing")

    def test_exact_class(self) -> None:
        with pytest.raises(KeyError):
            _registry().id_for(OtherFoldPipeline)

    def test_task_base_required(self) -> None:
        class UntypedFold:
            task: ClassVar[str] = "fold"

        with pytest.raises(TypeError, match="FoldPipeline"):
            PipelineRegistry().register("untyped", pipeline=UntypedFold)  # type: ignore[arg-type]

    def test_paired_default_architecture(self, repository_pipeline) -> None:
        standard = type(repository_pipeline)

        class CustomLoader(standard):
            @classmethod
            def from_pretrained(cls, *_args: Any, **_kwargs: Any) -> Self:
                return cls(model=repository_pipeline.model, processor=repository_pipeline.processor)

        registry = PipelineRegistry()
        other_architecture = "test_other_architecture"
        with pytest.raises(ValueError, match="default architecture .* must match"):
            registry.register("paired", pipeline=standard, model_architecture=other_architecture)
        with pytest.raises(ValueError, match="does not support"):
            registry.for_model(other_architecture, standard.task)

        registry.register("paired", pipeline=standard, model_architecture=standard.model_architecture)
        registry.register("custom", pipeline=CustomLoader, model_architecture=other_architecture)
        assert registry.for_model(standard.model_architecture, standard.task).pipeline is standard
        assert registry.for_model(other_architecture, standard.task).pipeline is CustomLoader

    @pytest.mark.parametrize(
        ("id", "pipeline"),
        [
            pytest.param("pipeline", OtherFoldPipeline, id="id"),
            pytest.param("other", RegisteredFoldPipeline, id="class"),
            pytest.param("", OtherFoldPipeline, id="empty-id"),
        ],
    )
    def test_conflicts(self, id: str, pipeline: type) -> None:
        with pytest.raises(ValueError):
            _registry().register(id, pipeline=pipeline)
