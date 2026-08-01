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

from typing import TYPE_CHECKING, NamedTuple

import chanfig

from ..models.registry import Registry, import_builtin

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


class PipelineRegistry(Registry[PipelineRegistration]):
    r"""Case-insensitive registry of Pipeline IDs and classes."""

    def register(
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
            if self is PIPELINES:
                import_builtin(canonical_architecture)

        if canonical in self:
            raise ValueError(f"pipeline id is already registered: {id!r}")

        task = pipeline.task.lower()
        expected_base = TASKS.get(task)
        if expected_base is not None and not issubclass(pipeline, expected_base):
            raise TypeError(f"task {task!r} requires a {expected_base.__name__} subclass, got {pipeline.__name__}")

        for item in self.values():
            if item.pipeline is pipeline:
                raise ValueError(f"pipeline class is already registered as {item.id!r}")
            if (
                canonical_architecture is not None
                and item.model_architecture == canonical_architecture
                and item.task == task
            ):
                raise ValueError(f"default Pipeline already registered for {(canonical_architecture, task)!r}")
        registration = PipelineRegistration(canonical, pipeline, task, canonical_architecture)
        self[canonical] = registration
        return registration

    def id_for(self, pipeline: type[object]) -> str:
        r"""Return the canonical lowercase ID registered for a Pipeline class."""
        for item in self.values():
            if item.pipeline is pipeline:
                return item.id
        raise KeyError(pipeline)

    def for_model(self, architecture: str, task: PipelineTask) -> PipelineRegistration:
        r"""Return the explicitly registered default for a model and task."""
        canonical_arch = architecture.lower()
        canonical_task = task.lower()
        import_builtin(canonical_arch)
        for item in self.values():
            if item.model_architecture == canonical_arch and item.task == canonical_task:
                return item
        raise ValueError(f"model {architecture!r} does not support {task}")


#: Global registry of OFoldX task Pipelines.
PIPELINES = PipelineRegistry()
