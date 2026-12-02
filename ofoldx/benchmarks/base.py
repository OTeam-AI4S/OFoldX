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

r"""Common interface and execution settings for OFoldX benchmarks."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:
    from ..modules.backend import Backend

DEFAULT_SEEDS = (1, 2, 3, 4, 5)
DEFAULT_SAMPLES = 5
CaseCallback = Callable[[str, tuple[dict, ...]], None]


class InvalidCandidateError(ValueError):
    r"""A prediction lacks the ranking score required by the benchmark."""


@dataclass(frozen=True, slots=True)
class BenchmarkCase:
    r"""Prepared input structure and optional alignment or template evidence for one case."""

    name: str
    structure: Path
    msa: Path | None = None
    templates: Path | None = None


@dataclass(frozen=True, slots=True)
class InferenceSettings:
    r"""Sampling budget and model configuration shared across a benchmark run."""

    model: str
    revision: str | None = None
    device: str = "cuda"
    samples: int = DEFAULT_SAMPLES
    recycles: int = 10
    diffusion_steps: int = 200
    backend: Backend | None = None
    precision: str | None = None
    seeds: tuple[int, ...] = DEFAULT_SEEDS

    def __post_init__(self) -> None:
        if not self.seeds or min(self.seeds) < 0 or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Supply distinct nonnegative seeds")
        if min(self.samples, self.recycles, self.diffusion_steps) < 1:
            raise ValueError("Samples, recycles, and diffusion steps must be positive")


class Benchmark(ABC):
    r"""
    Abstract base class for reproducible biomolecular structure and design benchmarks.

    Concrete benchmarks bind a versioned dataset and scoring protocol while delegating
    single- and multi-GPU Pipeline execution to [`Runner`][ofoldx.runners.Runner].

    Attributes:
        name: Canonical lowercase benchmark identifier recorded in run manifests.
    """

    name: ClassVar[str]

    @property
    @abstractmethod
    def version(self) -> str:
        r"""Protocol and dataset version string for this benchmark instance."""
        raise NotImplementedError

    @abstractmethod
    def predict(
        self,
        *,
        model: str | os.PathLike[str],
        output_dir: str | os.PathLike[str],
        device: str = "cuda",
        revision: str | None = None,
        allow_incomplete: bool = False,
        precision: str | None = None,
        backend: Backend | None = None,
    ) -> Path:
        r"""Generate candidate predictions and return the merged prediction manifest path."""
        raise NotImplementedError

    @abstractmethod
    def evaluate(
        self,
        predictions: str | os.PathLike[str],
        *,
        output_dir: str | os.PathLike[str] | None = None,
        allow_incomplete: bool = False,
        device: str = "cuda",
        workers: int = 1,
    ) -> Path:
        r"""Score saved candidate predictions and return the evaluation output directory."""
        raise NotImplementedError

    @abstractmethod
    def run(
        self,
        *,
        model: str | os.PathLike[str],
        output_dir: str | os.PathLike[str],
        device: str = "cuda",
        revision: str | None = None,
        allow_incomplete: bool = False,
        workers: int = 1,
        score_device: str | None = None,
        precision: str | None = None,
        backend: Backend | None = None,
    ) -> Path:
        r"""Run inference and evaluation together, returning the evaluation directory."""
        raise NotImplementedError


__all__ = [
    "Benchmark",
    "BenchmarkCase",
    "CaseCallback",
    "DEFAULT_SAMPLES",
    "DEFAULT_SEEDS",
    "InferenceSettings",
    "InvalidCandidateError",
]
