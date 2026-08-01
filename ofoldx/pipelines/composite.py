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

r"""Recursive persistence and placement of named child Pipelines."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Mapping
from os import PathLike
from pathlib import Path
from typing import NamedTuple, Self, cast

import torch

from ..functions.backend import Backend
from ..hub import (
    PIPELINE_METADATA,
    ResolvedRepository,
    load_json_object,
    repository_staging,
    resolve_repository,
    validate_subdirectory,
    write_repository_meta,
)
from ..models.base import Model, validate_floating_dtype
from .base import Pipeline
from .loading import validate_pipeline_identity
from .model import ModelPipeline
from .registry import PIPELINES


class ComponentSpec(NamedTuple):
    r"""
    A child Pipeline role and its repository directory.

    Attributes:
        role: Semantic constructor argument identifying the child.
        subdirectory: Nonempty repository-relative directory used to save and load the child.
    """

    role: str
    subdirectory: str

    def parse_metadata(self, values: object) -> tuple[Path, str]:
        r"""Validate a saved component record and return its declared directory and Pipeline ID."""
        if not isinstance(values, dict):
            raise ValueError(f"component role {self.role!r} requires an object in pipeline.json")
        directory = _component_directory(self.subdirectory)
        recorded_directory = values.get("directory")
        if not isinstance(recorded_directory, str) or _component_directory(recorded_directory) != directory:
            raise ValueError(f"component role {self.role!r} requires repository directory {self.subdirectory!r}")
        if "pipeline" not in values:
            raise ValueError(f"component role {self.role!r} requires a pipeline ID")
        pipeline_id = values["pipeline"]
        if not isinstance(pipeline_id, str):
            raise TypeError(f"component role {self.role!r} requires a string pipeline ID")
        return directory, pipeline_id


class CompositePipeline(Pipeline):
    r"""
    A workflow owning named, independently loadable child Pipelines.

    Concrete constructors receive children by semantic role. Saved children keep
    their own workflow identity, including when a child is itself a composition.
    Construction places Models in child ``ModelPipeline``s, including nested
    children, in evaluation mode. This does not disable gradients; callers may
    change the mode explicitly after construction.
    """

    component_layout: tuple[ComponentSpec, ...]

    _source: ResolvedRepository | None

    def __init__(self, components: Mapping[str, Pipeline]) -> None:
        self._components = dict(components)
        self._source = None
        for model in iter_models(self, resident=True):
            model.eval()

    @property
    def components(self) -> Mapping[str, Pipeline]:
        r"""Return children keyed by their semantic role."""
        return self._components

    def repository_components(self) -> Iterator[tuple[str, Pipeline]]:
        r"""Yield the children in repository layout order."""
        for slot in self.component_layout:
            yield slot.role, self._components[slot.role]

    @property
    def source(self) -> ResolvedRepository | None:
        r"""Return the repository snapshot that supplied this workflow."""
        return self._source

    def to(
        self,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> Self:
        r"""
        Move every child to the requested device and floating-point dtype.

        Args:
            device: Destination device. ``None`` preserves the current device.
            dtype: Destination floating-point dtype. ``None`` preserves the current dtype.

        Returns:
            This workflow after in-place placement.
        """
        validate_floating_dtype(dtype)
        for component in self._components.values():
            component.to(device=device, dtype=dtype)
        return self

    def set_backend(self, backend: Backend) -> Self:
        r"""Select the operator backend for every child."""
        for component in self._components.values():
            component.set_backend(backend)
        return self

    def save(
        self,
        directory: str | PathLike[str],
        *,
        max_shard_size: int | str = "5GB",
        repo_id: str | None = None,
        token: str | None = None,
        private: bool = False,
        commit_message: str | None = None,
    ) -> None:
        r"""
        Save the workflow and its complete children, then upload when requested.

        Args:
            directory: Local repository directory.
            max_shard_size: Target model-weight shard size in bytes or as a size string.
                An individual tensor larger than the target is stored in its own shard.
            repo_id: Optional Hub repository receiving the complete saved directory.
            token: Optional Hub authentication token.
            private: Whether a newly created Hub repository is private.
            commit_message: Optional Hub commit message.

        Raises:
            NotADirectoryError: If a component directory in the destination is a symbolic link.
        """
        pipeline_id, components = self._repository_metadata(Path(), set())
        destination = Path(directory).expanduser()
        with repository_staging(destination) as staging:
            for role, child in self.repository_components():
                child_directory = staging / components[role]["directory"]
                child.save(child_directory, max_shard_size=max_shard_size)
                validate_pipeline_identity(child_directory, components[role]["pipeline"], role=role)
            write_repository_meta(staging, pipeline=pipeline_id)
            (staging / "pipeline.json").write_text(
                json.dumps({"pipeline": pipeline_id, "components": components}, indent=2) + "\n",
                encoding="utf-8",
            )
        if repo_id is not None:
            from ..hub import upload_repository

            upload_repository(
                destination,
                repo_id,
                token=token,
                private=private,
                commit_message=commit_message,
            )

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | PathLike[str] | ResolvedRepository,
        *,
        revision: str | None = None,
        token: str | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        backend: Backend | None = None,
    ) -> Self:
        r"""
        Load every named child from one repository snapshot.

        Args:
            pretrained_model_name_or_path: Local directory, Hugging Face Hub repository ID, or ``ResolvedRepository``.
            revision: Optional Hub revision. If supplied for a resolved repository, it must match its commit.
            token: Optional Hub authentication token.
            device: Device to load onto. Defaults to CPU.
            dtype: Floating-point dtype override. ``None`` preserves the restored model dtypes and
                the saved processor output dtypes.
            backend: Optional model operator backend.

        Returns:
            A workflow bound to the loaded child Pipelines.
        """
        resolved = resolve_repository(
            pretrained_model_name_or_path, revision=revision, allow_patterns=PIPELINE_METADATA, token=token
        )
        values = cls._load_component_metadata(resolved)
        components = {
            slot.role: cls._load_component(
                resolved,
                slot,
                values.get(slot.role),
                token=token,
                device=device,
                dtype=dtype,
                backend=backend,
            )
            for slot in cls.component_layout
        }
        pipeline = cast(Callable[..., Self], cls)(**components)
        pipeline._source = resolved
        return pipeline

    @classmethod
    def load_component(
        cls,
        repository: str | PathLike[str] | ResolvedRepository,
        *,
        role: str,
        revision: str | None = None,
        token: str | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        backend: Backend | None = None,
    ) -> Pipeline:
        r"""
        Load one named child without loading the remaining workflow.

        Args:
            repository: Local directory, Hugging Face Hub repository ID, or ``ResolvedRepository``.
            role: Name of the child role declared in the workflow's component layout.
            revision: Optional Hub revision. If supplied for a resolved repository, it must match its commit.
            token: Optional Hub authentication token.
            device: Device to load onto. Defaults to CPU.
            dtype: Floating-point dtype override. ``None`` preserves the restored model dtypes and
                the saved processor output dtypes.
            backend: Optional model operator backend.

        Returns:
            The loaded child Pipeline.
        """
        slots = tuple(slot for slot in cls.component_layout if slot.role == role)
        if len(slots) != 1:
            raise ValueError(f"{cls.__name__} has no unique component role {role!r}")
        resolved = resolve_repository(repository, revision=revision, allow_patterns=PIPELINE_METADATA, token=token)
        values = cls._load_component_metadata(resolved)
        return cls._load_component(
            resolved,
            slots[0],
            values.get(role),
            token=token,
            device=device,
            dtype=dtype,
            backend=backend,
        )

    def _component_id(self, role: str) -> str:
        child = self._components[role]
        if not isinstance(child, Pipeline):
            raise TypeError(f"component role {role!r} requires an executable Pipeline")
        return child.id

    def _repository_metadata(self, parent: Path, directories: set[Path]) -> tuple[str, dict[str, dict[str, str]]]:
        r"""Describe the children and validate their standard repository layout."""
        pipeline_id = self.id
        components: dict[str, dict[str, str]] = {}
        for slot in self.component_layout:
            if slot.role in components:
                raise ValueError(f"multiple child components share role {slot.role!r}")
            subdirectory = _component_directory(slot.subdirectory)
            directory = parent / subdirectory
            if directory in directories:
                raise ValueError(f"multiple child components share repository directory {str(directory)!r}")
            directories.add(directory)
            child_id = self._component_id(slot.role)
            child = self._components.get(slot.role)
            if isinstance(child, CompositePipeline):
                child._repository_metadata(directory, directories)
            components[slot.role] = {"directory": subdirectory.as_posix(), "pipeline": child_id}
        return pipeline_id, components

    @classmethod
    def _load_component_metadata(cls, repository: ResolvedRepository) -> dict[str, object]:
        marker = load_json_object(repository.path / "pipeline.json")
        components = marker.get("components")
        saved_id = marker.get("pipeline")
        if (
            not isinstance(saved_id, str)
            or saved_id.lower() != PIPELINES.id_for(cls)
            or not isinstance(components, dict)
        ):
            raise RuntimeError(f"invalid {cls.__name__} repository")
        return cast(dict[str, object], components)

    @classmethod
    def _component_class(cls, role: str, pipeline_id: str) -> type[Pipeline]:
        return PIPELINES.lookup(pipeline_id).pipeline

    @classmethod
    def _load_component(
        cls,
        resolved: ResolvedRepository,
        slot: ComponentSpec,
        values: object,
        *,
        token: str | None,
        device: torch.device | str | None,
        dtype: torch.dtype | None,
        backend: Backend | None,
    ) -> Pipeline:
        directory, pipeline_id = slot.parse_metadata(values)
        source = resolved._replace(
            path=resolved.path / directory,
            subdirectory="/".join(part for part in (resolved.subdirectory, directory.as_posix()) if part),
        )
        component_class = cls._component_class(slot.role, pipeline_id)
        if source.repository is not None and not (source.path / "pipeline.json").exists():
            source = resolve_repository(source, allow_patterns=("pipeline.json",), token=token)
        validate_pipeline_identity(source.path, pipeline_id, role=slot.role)
        return cast(
            Pipeline,
            component_class.from_pretrained(
                source,
                token=token,
                device=device,
                dtype=dtype,
                backend=backend,
            ),
        )


def iter_models(pipeline: Pipeline, *, resident: bool = False) -> Iterator[Model]:
    r"""Yield distinct models in component order. Set ``resident`` to skip unloaded children."""
    pending = [pipeline]
    visited: set[int] = set()
    while pending:
        child = pending.pop()
        if id(child) in visited:
            continue
        visited.add(id(child))
        if isinstance(child, ModelPipeline):
            if id(child.model) not in visited:
                visited.add(id(child.model))
                yield child.model
        elif isinstance(child, CompositePipeline):
            children = child._components if resident else child.components
            pending.extend(reversed(tuple(children.values())))


def _component_directory(subdirectory: str) -> Path:
    if subdirectory == "":
        raise ValueError("a child component requires its own nonempty directory")
    return Path(validate_subdirectory(subdirectory))
