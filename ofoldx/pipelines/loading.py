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

r"""Load the concrete workflow declared by a Pipeline repository."""

from __future__ import annotations

from os import PathLike
from pathlib import Path
from typing import cast

import torch

from ..base import validate_floating_dtype
from ..functions.backend import Backend
from ..hub import MODEL_METADATA, ResolvedRepository, load_json_object, resolve_repository
from ..hub.model import read_model_config
from .base import Pipeline
from .registry import PIPELINES, PipelineTask


def validate_pipeline_identity(directory: Path, expected: str, *, role: str) -> None:
    r"""
    Check a child's saved pipeline ID against its composition entry when a marker exists.

    Args:
        directory: Local directory of the child repository.
        expected: Pipeline ID recorded in the composition.
        role: Child role in the composition.

    Raises:
        TypeError: The saved pipeline ID is absent or has an invalid type.
        ValueError: The saved pipeline ID differs from the composition entry.
    """
    marker = directory / "pipeline.json"
    if marker.exists():
        actual = _pipeline_id(marker)
        if actual.lower() != expected.lower():
            raise ValueError(
                f"component role {role!r} pipeline ID {expected!r} conflicts with child pipeline ID {actual!r}"
            )


def load_pipeline(
    repository: str | PathLike[str] | ResolvedRepository,
    *,
    task: PipelineTask | None = None,
    revision: str | None = None,
    token: str | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    backend: Backend | None = None,
) -> Pipeline:
    r"""Load a declared workflow, optionally requiring a particular task."""
    validate_floating_dtype(dtype)
    resolved = resolve_repository(
        repository,
        revision=revision,
        token=token,
        allow_patterns=(*MODEL_METADATA, "pipeline.json"),
    )
    return load_resolved_pipeline(resolved, task=task, token=token, device=device, dtype=dtype, backend=backend)


def load_resolved_pipeline(
    resolved: ResolvedRepository,
    *,
    task: PipelineTask | None,
    token: str | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    backend: Backend | None = None,
) -> Pipeline:
    r"""Select a workflow from a snapshot that already has its metadata."""
    marker = resolved.path / "pipeline.json"
    if marker.exists():
        pipeline_id = _pipeline_id(marker)
        registration = PIPELINES.lookup(pipeline_id)
        if task is not None and task.lower() != registration.task:
            if registration.model_architecture is None:
                raise ValueError(f"pipeline {pipeline_id!r} does not support {task}")
            registration = PIPELINES.for_model(registration.model_architecture, task)
    else:
        if task is None:
            raise ValueError("a model-only repository requires an explicit task")
        architecture, _ = read_model_config(resolved.path)
        registration = PIPELINES.for_model(architecture, task)

    return cast(
        Pipeline,
        registration.pipeline.from_pretrained(resolved, token=token, device=device, dtype=dtype, backend=backend),
    )


def _pipeline_id(marker: Path) -> str:
    pipeline_id = load_json_object(marker).get("pipeline")
    if not isinstance(pipeline_id, str):
        raise TypeError("pipeline.json pipeline must be a string")
    return pipeline_id
