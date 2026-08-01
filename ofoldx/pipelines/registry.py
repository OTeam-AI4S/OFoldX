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

r"""Concrete Pipeline and canonical task registration."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple, cast

import chanfig

from ..models.registry import import_builtin

if TYPE_CHECKING:
    from .base import Pipeline

PipelineTask = str

#: Case-insensitive registry of canonical task names and their required Pipeline base classes.
TASKS = chanfig.Registry()


class PipelineRegistration(NamedTuple):
    r"""One concrete executable Pipeline and its biological task."""

    id: str
    pipeline: type[Pipeline]
    task: PipelineTask
    model_architecture: str | None


class PipelineRegistry(chanfig.Registry):
    r"""Case-insensitive registry of Pipeline IDs and classes."""

    def __init__(self) -> None:
        super().__init__()
        self.setattr("_pipelines", {})
        self.setattr("_models", {})

    def register(  # type: ignore[override]
        self,
        id: str,
        *,
        pipeline: type[Pipeline],
        model_architecture: str | None = None,
    ) -> PipelineRegistration:
        r"""
        Register one concrete Pipeline class with its declared biological task.

        Args:
            id: Stable Pipeline identifier (canonicalized to lowercase).
            pipeline: Concrete Pipeline class.
            model_architecture: Architecture for which this is the default task workflow.
                The standard model loader requires the class's declared model architecture.
        """
        if id == "":
            raise ValueError("pipeline id must be nonempty")

        canonical = id.lower()
        canonical_architecture = None if model_architecture is None else model_architecture.lower()
        if canonical_architecture is not None:
            validate_default_architecture = getattr(pipeline, "_validate_default_architecture", None)
            if validate_default_architecture is not None:
                validate_default_architecture(canonical_architecture)

        self._import_builtin(canonical)
        if super().__contains__(canonical):
            raise ValueError(f"pipeline id is already registered: {id!r}")
        pipelines: dict[type[object], PipelineRegistration] = self.getattr("_pipelines")
        if pipeline in pipelines:
            raise ValueError(f"pipeline class is already registered as {pipelines[pipeline].id!r}")

        task = pipeline.task.lower()
        expected_base = TASKS.get(task)
        if expected_base is not None and not issubclass(pipeline, expected_base):
            raise TypeError(f"task {task!r} requires a {expected_base.__name__} subclass, got {pipeline.__name__}")

        models: dict[tuple[str, PipelineTask], PipelineRegistration] = self.getattr("_models")
        if canonical_architecture is not None and (canonical_architecture, task) in models:
            raise ValueError(f"default Pipeline already registered for {(canonical_architecture, task)!r}")
        registration = PipelineRegistration(canonical, pipeline, task, canonical_architecture)
        self.set(canonical, registration)
        pipelines[pipeline] = registration
        if canonical_architecture is not None:
            models[canonical_architecture, task] = registration
        return registration

    def get(self, key: Any, default: Any = None) -> Any:
        if isinstance(key, str):
            canonical = key.lower()
            self._import_builtin(canonical)
            return super().get(canonical, default)
        return super().get(key, default)

    def __getitem__(self, key: Any) -> PipelineRegistration:
        if isinstance(key, str):
            canonical = key.lower()
            self._import_builtin(canonical)
            return cast(PipelineRegistration, super().__getitem__(canonical))
        return cast(PipelineRegistration, super().__getitem__(key))

    def __contains__(self, key: object) -> bool:
        if isinstance(key, str):
            canonical = key.lower()
            self._import_builtin(canonical)
            return super().__contains__(canonical)
        return super().__contains__(key)

    def lookup(self, name: str, default: Any = chanfig.registry.Null) -> PipelineRegistration:
        r"""Return the Pipeline registration for an ID (case-insensitive)."""
        return cast(PipelineRegistration, super().lookup(name, default=default))

    def id_for(self, pipeline: type[object]) -> str:
        r"""Return the canonical lowercase ID registered for a Pipeline class."""
        pipelines: dict[type[object], PipelineRegistration] = self.getattr("_pipelines")
        return pipelines[pipeline].id

    def for_model(self, architecture: str, task: PipelineTask) -> PipelineRegistration:
        r"""Return the explicitly registered default for a model and task."""
        canonical_arch = architecture.lower()
        canonical_task = task.lower()
        self._import_builtin(canonical_arch)
        models: dict[tuple[str, PipelineTask], PipelineRegistration] = self.getattr("_models")
        try:
            return models[canonical_arch, canonical_task]
        except KeyError:
            raise ValueError(f"model {architecture!r} does not support {task}") from None

    def _import_builtin(self, canonical_id: str) -> None:
        if not super().__contains__(canonical_id):
            import_builtin(canonical_id)


#: Global registry of OFoldX task Pipelines.
PIPELINES = PipelineRegistry()
