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

r"""RhoFold+ model package."""

from __future__ import annotations

from ...pipelines import PIPELINES
from ..registry import MODELS
from .config import (
    RhoFoldConfig,
    RhoFoldDistanceHeadConfig,
    RhoFoldEncoderConfig,
    RhoFoldHeadsConfig,
    RhoFoldMsaEmbedderConfig,
    RhoFoldPlddtHeadConfig,
    RhoFoldProcessorConfig,
    RhoFoldRecyclingEmbedderConfig,
    RhoFoldRefinerConfig,
    RhoFoldRnaFmConfig,
    RhoFoldSecondaryStructureHeadConfig,
    RhoFoldStructureModuleConfig,
)
from .model import RhoFoldInput, RhoFoldModel, RhoFoldOutput, RhoFoldStructureOutput, RhoFoldStructureTarget
from .objective import RhoFoldLoss, rhofold_loss
from .pipeline import RhoFoldPipeline
from .processor import RHO_FOLD_GATING, RHO_FOLD_LAYOUT, RhoFoldProcessor
from .training import TRAINING

__all__ = [
    "RHO_FOLD_GATING",
    "RHO_FOLD_LAYOUT",
    "RhoFoldConfig",
    "RhoFoldDistanceHeadConfig",
    "RhoFoldEncoderConfig",
    "RhoFoldHeadsConfig",
    "RhoFoldInput",
    "RhoFoldLoss",
    "RhoFoldModel",
    "RhoFoldMsaEmbedderConfig",
    "RhoFoldOutput",
    "RhoFoldPipeline",
    "RhoFoldPlddtHeadConfig",
    "RhoFoldProcessor",
    "RhoFoldProcessorConfig",
    "RhoFoldRecyclingEmbedderConfig",
    "RhoFoldRefinerConfig",
    "RhoFoldRnaFmConfig",
    "RhoFoldSecondaryStructureHeadConfig",
    "RhoFoldStructureModuleConfig",
    "RhoFoldStructureOutput",
    "RhoFoldStructureTarget",
    "rhofold_loss",
]

MODELS.register(
    "rhofold",
    model=RhoFoldModel,
    processor=RhoFoldProcessor,
    training=TRAINING,
)
PIPELINES.register("rhofold", pipeline=RhoFoldPipeline, default=True)
