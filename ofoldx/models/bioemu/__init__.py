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

r"""BioEmu model package."""

from __future__ import annotations

from ...pipelines import PIPELINES
from ..registry import MODELS
from .config import (
    BioEmuConfig,
    BioEmuDenoiserConfig,
    BioEmuDpmConfig,
    BioEmuEmbeddingConfig,
    BioEmuHeunConfig,
    BioEmuPositionSdeConfig,
    BioEmuProcessorConfig,
    BioEmuSamplingConfig,
    BioEmuScoreModelConfig,
    BioEmuSdeConfig,
    BioEmuSo3SdeConfig,
)
from .model import (
    BioEmuInput,
    BioEmuModel,
    BioEmuSamplingOutput,
    BioEmuScoreOutput,
    BioEmuStructureTarget,
    BioEmuTrajectory,
)
from .objective import BioEmuLoss, bioemu_loss, ppft_foldedness_loss
from .pipeline import BioEmuFoldResult, BioEmuPipeline, BioEmuPipelineOutput
from .processor import BIOEMU_GATING, BIOEMU_LAYOUT, BioEmuProcessor
from .training import TRAINING

__all__ = [
    "BIOEMU_GATING",
    "BIOEMU_LAYOUT",
    "BioEmuConfig",
    "BioEmuDenoiserConfig",
    "BioEmuDpmConfig",
    "BioEmuEmbeddingConfig",
    "BioEmuFoldResult",
    "BioEmuHeunConfig",
    "BioEmuInput",
    "BioEmuLoss",
    "BioEmuModel",
    "BioEmuPipeline",
    "BioEmuPipelineOutput",
    "BioEmuPositionSdeConfig",
    "BioEmuProcessor",
    "BioEmuProcessorConfig",
    "BioEmuSamplingConfig",
    "BioEmuSamplingOutput",
    "BioEmuScoreModelConfig",
    "BioEmuScoreOutput",
    "BioEmuSdeConfig",
    "BioEmuSo3SdeConfig",
    "BioEmuStructureTarget",
    "BioEmuTrajectory",
    "bioemu_loss",
    "ppft_foldedness_loss",
]

MODELS.register(
    "bioemu",
    model=BioEmuModel,
    processor=BioEmuProcessor,
    training=TRAINING,
)
PIPELINES.register("bioemu", pipeline=BioEmuPipeline, default=True)
