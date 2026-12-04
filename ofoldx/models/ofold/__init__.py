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

r"""OFold model package."""

from __future__ import annotations

from ...pipelines import PIPELINES
from ..registry import MODELS
from .config import (
    OFoldAtomFeaturesConfig,
    OFoldConfidenceConfig,
    OFoldConfig,
    OFoldDiffusionLoopConfig,
    OFoldMoeConfig,
    OFoldMsaRowGateConfig,
    OFoldProcessorConfig,
    OFoldTemplateConfig,
    OFoldTemplateDistogramConfig,
    OFoldTrunkConfig,
)
from .model import (
    OFoldChiralAtomPotential,
    OFoldChiralAtomTerm,
    OFoldExperimentalTorsionPotential,
    OFoldExperimentalTorsionTerm,
    OFoldExponentialInterpolation,
    OFoldInput,
    OFoldInterchainBondPotential,
    OFoldInterchainBondTerm,
    OFoldLinearBondPotential,
    OFoldLinearBondTerm,
    OFoldModel,
    OFoldOutput,
    OFoldPairwiseDistancePotential,
    OFoldPairwiseDistanceTerm,
    OFoldPlanarImproperPotential,
    OFoldPlanarImproperTerm,
    OFoldSamplingOutput,
    OFoldStereobondPotential,
    OFoldStereobondTerm,
    OFoldStructureTarget,
    OFoldTemplateFeatures,
    OFoldTfgFeatures,
    OFoldTfgGuidance,
    OFoldTfgPotential,
    OFoldTrunkOutput,
    OFoldVinaStericPotential,
    OFoldVinaStericTerm,
    ofold_confidence_summary,
    ofold_contact_probability,
)
from .objective import OFoldLoss, ofold_loss
from .pipeline import OFoldPipeline, OFoldPipelineInput
from .processor import OFoldProcessor
from .training import TRAINING

__all__ = [
    "OFoldAtomFeaturesConfig",
    "OFoldChiralAtomPotential",
    "OFoldChiralAtomTerm",
    "OFoldConfidenceConfig",
    "OFoldConfig",
    "OFoldDiffusionLoopConfig",
    "OFoldExperimentalTorsionPotential",
    "OFoldExperimentalTorsionTerm",
    "OFoldExponentialInterpolation",
    "OFoldInput",
    "OFoldInterchainBondPotential",
    "OFoldInterchainBondTerm",
    "OFoldLinearBondPotential",
    "OFoldLinearBondTerm",
    "OFoldLoss",
    "OFoldModel",
    "OFoldMoeConfig",
    "OFoldMsaRowGateConfig",
    "OFoldOutput",
    "OFoldPairwiseDistancePotential",
    "OFoldPairwiseDistanceTerm",
    "OFoldPipeline",
    "OFoldPipelineInput",
    "OFoldPlanarImproperPotential",
    "OFoldPlanarImproperTerm",
    "OFoldProcessor",
    "OFoldProcessorConfig",
    "OFoldSamplingOutput",
    "OFoldStereobondPotential",
    "OFoldStereobondTerm",
    "OFoldStructureTarget",
    "OFoldTemplateConfig",
    "OFoldTemplateDistogramConfig",
    "OFoldTemplateFeatures",
    "OFoldTfgFeatures",
    "OFoldTfgGuidance",
    "OFoldTfgPotential",
    "OFoldTrunkConfig",
    "OFoldTrunkOutput",
    "OFoldVinaStericPotential",
    "OFoldVinaStericTerm",
    "ofold_confidence_summary",
    "ofold_contact_probability",
    "ofold_loss",
]

MODELS.register(
    "ofold",
    model=OFoldModel,
    processor=OFoldProcessor,
    training=TRAINING,
)
PIPELINES.register("ofold", pipeline=OFoldPipeline, default=True)
