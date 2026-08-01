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

r"""PXDesign model package."""

from __future__ import annotations

from ...pipelines import PIPELINES
from ..registry import MODELS
from .config import (
    PxDesignAtomFeaturesConfig,
    PxDesignConditionEmbeddingsConfig,
    PxDesignConfig,
    PxDesignDenoiserConfig,
    PxDesignProcessorConfig,
    PxDesignSamplerConfig,
    PxDesignTemplateDistogramConfig,
)
from .model import (
    PxDesignConditionOutput,
    PxDesignInput,
    PxDesignModel,
    PxDesignOutput,
    PxDesignSamplingOutput,
    PxDesignStructureTarget,
)
from .objective import PxDesignLoss, pxdesign_loss
from .pipeline import (
    PxDesignBackbonePipeline,
    PxDesignBackboneResult,
    PxDesignCandidate,
    PxDesignFilterResult,
    PxDesignPipeline,
    PxDesignPipelineInput,
    PxDesignPipelineOutput,
    PxDesignResult,
    generated_components,
)
from .processor import PxDesignProcessor, TargetChain, from_binder, to_binder
from .training import TRAINING

__all__ = [
    "PxDesignAtomFeaturesConfig",
    "PxDesignBackbonePipeline",
    "PxDesignBackboneResult",
    "PxDesignCandidate",
    "PxDesignConditionEmbeddingsConfig",
    "PxDesignConditionOutput",
    "PxDesignConfig",
    "PxDesignDenoiserConfig",
    "PxDesignFilterResult",
    "PxDesignInput",
    "PxDesignLoss",
    "PxDesignModel",
    "PxDesignOutput",
    "PxDesignPipeline",
    "PxDesignPipelineInput",
    "PxDesignPipelineOutput",
    "PxDesignProcessor",
    "PxDesignProcessorConfig",
    "PxDesignResult",
    "PxDesignSamplerConfig",
    "PxDesignSamplingOutput",
    "PxDesignStructureTarget",
    "PxDesignTemplateDistogramConfig",
    "TargetChain",
    "from_binder",
    "generated_components",
    "pxdesign_loss",
    "to_binder",
]

MODELS.register(
    "pxdesign",
    model=PxDesignModel,
    processor=PxDesignProcessor,
    training=TRAINING,
)
PIPELINES.register("pxdesign_backbone", pipeline=PxDesignBackbonePipeline, default=True)
PIPELINES.register(
    "pxdesign",
    pipeline=PxDesignPipeline,
)
