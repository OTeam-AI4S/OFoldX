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

r"""RFdiffusion model package."""

from __future__ import annotations

from ...pipelines import PIPELINES
from ..registry import MODELS
from .config import (
    RfDiffusionConfig,
    RfDiffusionDenoiserConfig,
    RfDiffusionDiffuserConfig,
    RfDiffusionPairwiseGeometryConfig,
    RfDiffusionPreprocessConfig,
    RfDiffusionProcessorConfig,
    RfDiffusionSe3Config,
)
from .model import (
    RfDiffusionDenoiserOutput,
    RfDiffusionEncoderOutput,
    RfDiffusionInput,
    RfDiffusionModel,
    RfDiffusionOutput,
    RfDiffusionPotentialInput,
    RfDiffusionSamplingOutput,
    RfDiffusionStructureTarget,
    RfDiffusionStructureUpdateOutput,
    RfDiffusionTrajectory,
    RfDiffusionTrunkBlockOutput,
)
from .objective import RfDiffusionLoss, rfdiffusion_loss
from .pipeline import (
    RfDiffusionDesignCandidate,
    RfDiffusionDesignResult,
    RfDiffusionPipeline,
    RfDiffusionPipelineInput,
)
from .processor import (
    RfDiffusionCoordination,
    RfDiffusionFlatBottomRadialPotential,
    RfDiffusionPlacements,
    RfDiffusionPointGroupSymmetry,
    RfDiffusionProcessor,
    RfDiffusionSecondaryStructure,
    RfDiffusionSubstrateInteraction,
)
from .training import TRAINING

__all__ = [
    "RfDiffusionConfig",
    "RfDiffusionCoordination",
    "RfDiffusionDenoiserConfig",
    "RfDiffusionDenoiserOutput",
    "RfDiffusionDesignCandidate",
    "RfDiffusionDesignResult",
    "RfDiffusionDiffuserConfig",
    "RfDiffusionEncoderOutput",
    "RfDiffusionFlatBottomRadialPotential",
    "RfDiffusionInput",
    "RfDiffusionLoss",
    "RfDiffusionModel",
    "RfDiffusionOutput",
    "RfDiffusionPairwiseGeometryConfig",
    "RfDiffusionPipeline",
    "RfDiffusionPipelineInput",
    "RfDiffusionPlacements",
    "RfDiffusionPointGroupSymmetry",
    "RfDiffusionPotentialInput",
    "RfDiffusionPreprocessConfig",
    "RfDiffusionProcessor",
    "RfDiffusionProcessorConfig",
    "RfDiffusionSamplingOutput",
    "RfDiffusionSe3Config",
    "RfDiffusionSecondaryStructure",
    "RfDiffusionStructureTarget",
    "RfDiffusionStructureUpdateOutput",
    "RfDiffusionSubstrateInteraction",
    "RfDiffusionTrajectory",
    "RfDiffusionTrunkBlockOutput",
    "TRAINING",
    "rfdiffusion_loss",
]

MODELS.register(
    "rfdiffusion",
    model=RfDiffusionModel,
    processor=RfDiffusionProcessor,
    training=TRAINING,
)
PIPELINES.register("rfdiffusion", pipeline=RfDiffusionPipeline, default=True)
