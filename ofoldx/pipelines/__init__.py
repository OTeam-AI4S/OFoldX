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

r"""Task pipeline utilities."""

from __future__ import annotations

from .auto import (
    AutoPipeline,
    AutoPipelineForDesign,
    AutoPipelineForFold,
    AutoPipelineForPack,
    AutoPipelineForScore,
    pipeline,
)
from .base import DesignPipeline, FoldPipeline, PackPipeline, Pipeline, ScorePipeline
from .composite import ComponentSpec, CompositePipeline
from .generator import resolve_generator
from .model import ModelPipeline
from .registry import (
    PIPELINES,
    TASKS,
    PipelineRegistration,
    PipelineTask,
)

__all__ = [
    "AutoPipeline",
    "AutoPipelineForDesign",
    "AutoPipelineForFold",
    "AutoPipelineForPack",
    "AutoPipelineForScore",
    "ComponentSpec",
    "CompositePipeline",
    "DesignPipeline",
    "FoldPipeline",
    "ModelPipeline",
    "PIPELINES",
    "PackPipeline",
    "Pipeline",
    "PipelineRegistration",
    "PipelineTask",
    "ScorePipeline",
    "TASKS",
    "pipeline",
    "resolve_generator",
]
