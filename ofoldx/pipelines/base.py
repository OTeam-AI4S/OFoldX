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

r"""Common interface for executable biological Pipelines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from typing import Any, Callable, ClassVar, Self

from ..hub import ResolvedRepository
from .registry import PIPELINES, TASKS, PipelineTask


class _TaskCall:
    r"""Bind a complete call to the current task method, including subclass overrides."""

    def __init__(self, name: str) -> None:
        self.name = name

    def __get__(self, instance: Any, owner: type[Any]) -> Any:
        return getattr(owner if instance is None else instance, self.name)


def task_call(method: Callable[..., Any]) -> _TaskCall:
    return _TaskCall(method.__name__)


class Pipeline(ABC):
    r"""
    An executable workflow with one task and concrete scientific interfaces.

    Concrete Pipelines publish typed ``prepare``, ``forward``, ``postprocess`` and
    complete-call signatures. Prepared inputs retain the correspondence needed by
    postprocessing. Execution may involve sampling, optimization or child Pipelines.

    Attributes:
        task: Biological operation declared by the concrete workflow class.
        model_architecture: Model identity for paired pipelines and registered task defaults.
    """

    task: ClassVar[PipelineTask]
    model_architecture: ClassVar[str]

    @abstractmethod
    def prepare(self, *args: Any, **kwargs: Any) -> Any:
        r"""Prepare the concrete scientific input and its required correspondence."""
        raise NotImplementedError

    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        r"""Execute the concrete scientific workflow on prepared input."""
        raise NotImplementedError

    @abstractmethod
    def postprocess(self, *args: Any, **kwargs: Any) -> Any:
        r"""Produce scientific results using prepared input and execution output."""
        raise NotImplementedError

    @abstractmethod
    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        r"""Run the complete preparation, execution and postprocessing operation."""
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def from_pretrained(cls, *args: Any, **kwargs: Any) -> Self:
        r"""Load this workflow from a native repository."""
        raise NotImplementedError

    @abstractmethod
    def save(self, *args: Any, **kwargs: Any) -> None:
        r"""Save this workflow and its scientific components."""
        raise NotImplementedError

    @abstractmethod
    def to(self, *args: Any, **kwargs: Any) -> Self:
        r"""Place this workflow's scientific components on the requested device and dtype."""
        raise NotImplementedError

    @abstractmethod
    def set_backend(self, *args: Any, **kwargs: Any) -> Self:
        r"""Select the operator backend used by this workflow."""
        raise NotImplementedError

    @property
    def id(self) -> str:
        r"""Return the registered identifier of this concrete workflow."""
        return PIPELINES.id_for(type(self))

    @property
    def components(self) -> Mapping[str, object]:
        r"""Return named child components; a paired leaf has no children."""
        return {}

    def repository_components(self) -> Iterable[tuple[str, object]]:
        r"""Iterate children while collecting repository provenance."""
        return self.components.items()

    @property
    def source(self) -> ResolvedRepository | None:
        r"""Return the repository snapshot, or ``None`` for an in-memory workflow."""
        return None


@TASKS.register("fold")
class FoldPipeline(Pipeline):
    r"""
    Executable structure-prediction workflow.

    Concrete subclasses retain their exact ``fold`` signatures and declare which
    optional benchmark controls and evidence their architecture and loaded
    checkpoint configuration accept.
    """

    task: ClassVar[PipelineTask] = "fold"

    @property
    def supports_msa(self) -> bool:
        r"""Whether this workflow and its loaded configuration accept MSA evidence."""
        return False

    @property
    def supports_templates(self) -> bool:
        r"""Whether this workflow and its loaded configuration accept template evidence."""
        return False

    @property
    def supports_sampling_steps(self) -> bool:
        r"""Whether ``fold`` accepts per-call ``num_sampling_steps``."""
        return False

    def prediction_count(self, num_samples: int) -> int:
        r"""Return the number of predictions produced for ``num_samples``."""
        return num_samples

    @abstractmethod
    def fold(self, *args: Any, **kwargs: Any) -> Any:
        r"""Run the complete structure-prediction operation."""
        raise NotImplementedError

    __call__ = task_call(fold)


@TASKS.register("design")
class DesignPipeline(Pipeline):
    r"""Executable molecular-design workflow."""

    task: ClassVar[PipelineTask] = "design"

    @abstractmethod
    def design(self, *args: Any, **kwargs: Any) -> Any:
        r"""Run the complete molecular-design operation."""
        raise NotImplementedError

    __call__ = task_call(design)


@TASKS.register("score")
class ScorePipeline(Pipeline):
    r"""Executable scientific-scoring workflow."""

    task: ClassVar[PipelineTask] = "score"

    @abstractmethod
    def score(self, *args: Any, **kwargs: Any) -> Any:
        r"""Run the complete scientific-scoring operation."""
        raise NotImplementedError

    __call__ = task_call(score)


@TASKS.register("pack")
class PackPipeline(Pipeline):
    r"""Executable sidechain-packing workflow."""

    task: ClassVar[PipelineTask] = "pack"

    @abstractmethod
    def pack(self, *args: Any, **kwargs: Any) -> Any:
        r"""Run the complete sidechain-packing operation."""
        raise NotImplementedError

    __call__ = task_call(pack)
