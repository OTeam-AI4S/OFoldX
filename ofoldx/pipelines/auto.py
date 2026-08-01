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

r"""Automatic Pipeline factories."""

from __future__ import annotations

from os import PathLike
from typing import ClassVar, Generic, TypeVar, cast

import torch

from ..functions.backend import Backend
from ..hub import ResolvedRepository
from .base import DesignPipeline, FoldPipeline, PackPipeline, Pipeline, ScorePipeline
from .loading import load_pipeline
from .registry import PipelineTask

_PipelineT = TypeVar("_PipelineT", bound=Pipeline)


def pipeline(
    task: PipelineTask,
    *,
    model: str | PathLike[str] | ResolvedRepository,
    revision: str | None = None,
    token: str | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    backend: Backend | None = None,
) -> Pipeline:
    r"""
    Load the requested task Pipeline from a model or pipeline repository.

    Args:
        task: Registered biological operation, such as ``fold``, ``design``, ``score``, or ``pack``.
        model: Local repository, Hugging Face Hub repository ID, or ``ResolvedRepository``.
        revision: Hub branch, tag, or commit for this load. A resolved snapshot keeps its commit.
        token: Optional Hub authentication token.
        device: Device to load onto. Defaults to CPU.
        dtype: Floating-point dtype override. ``None`` preserves the restored model dtypes and
            the saved processor output dtypes.
        backend: Model-wide operator backend request.

    Returns:
        The concrete Pipeline selected for the repository and task. Its public signature defines the scientific
            inputs, execution controls, and result type.
    """
    return load_pipeline(
        model,
        task=task,
        revision=revision,
        token=token,
        device=device,
        dtype=dtype,
        backend=backend,
    )


class _AutoPipeline(Generic[_PipelineT]):
    task: ClassVar[PipelineTask | None] = None

    def __new__(  # type: ignore[misc]
        cls,
        repository: str | PathLike[str] | ResolvedRepository,
        *,
        revision: str | None = None,
        token: str | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        backend: Backend | None = None,
    ) -> _PipelineT:
        r"""Load the registered Pipeline from a local or Hub repository."""
        return cast(
            _PipelineT,
            load_pipeline(
                repository,
                task=cls.task,
                revision=revision,
                token=token,
                device=device,
                dtype=dtype,
                backend=backend,
            ),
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
    ) -> _PipelineT:
        r"""
        Load the concrete workflow declared by a local or Hugging Face repository.

        Repository loads default to CPU. Omitting ``dtype`` preserves the restored model dtypes
        and saved processor output dtypes.
        """
        return cast(
            _PipelineT,
            cls(
                pretrained_model_name_or_path,
                revision=revision,
                token=token,
                device=device,
                dtype=dtype,
                backend=backend,
            ),
        )


class AutoPipeline(_AutoPipeline[Pipeline]):
    r"""Load the Pipeline declared by a repository's ``pipeline.json``."""


class AutoPipelineForFold(_AutoPipeline[FoldPipeline]):
    r"""Load a structure-prediction Pipeline."""

    task = "fold"


class AutoPipelineForDesign(_AutoPipeline[DesignPipeline]):
    r"""Load a molecular-design Pipeline."""

    task = "design"


class AutoPipelineForScore(_AutoPipeline[ScorePipeline]):
    r"""Load a scientific-scoring Pipeline."""

    task = "score"


class AutoPipelineForPack(_AutoPipeline[PackPipeline]):
    r"""Load a sidechain-packing Pipeline."""

    task = "pack"
