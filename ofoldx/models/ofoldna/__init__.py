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

r"""OFoldNA model package."""

from __future__ import annotations

from ...pipelines import PIPELINES
from ..registry import MODELS
from .config import (
    OFoldNAAtomFeaturesConfig,
    OFoldNAConfidenceConfig,
    OFoldNAConfig,
    OFoldNAEsmConfig,
    OFoldNAProcessorConfig,
    OFoldNASecondaryStructureConfig,
    OFoldNATemplateConfig,
    OFoldNATemplateDistogramConfig,
    OFoldNATrunkConfig,
)
from .model import (
    OFoldNAAtomContact,
    OFoldNABaseSamplingOutput,
    OFoldNAChiralAtomPotential,
    OFoldNAChiralAtomTerm,
    OFoldNAExperimentalTorsionPotential,
    OFoldNAExperimentalTorsionTerm,
    OFoldNAExponentialInterpolation,
    OFoldNAInput,
    OFoldNAInterchainBondPotential,
    OFoldNAInterchainBondTerm,
    OFoldNALinearBondPotential,
    OFoldNALinearBondTerm,
    OFoldNAModel,
    OFoldNANoisyStructureEmbedder,
    OFoldNAOutput,
    OFoldNAPairwiseDistancePotential,
    OFoldNAPairwiseDistanceTerm,
    OFoldNAPlanarImproperPotential,
    OFoldNAPlanarImproperTerm,
    OFoldNAPocket,
    OFoldNASamplingOutput,
    OFoldNAStereobondPotential,
    OFoldNAStereobondTerm,
    OFoldNAStructureTarget,
    OFoldNATemplateFeatures,
    OFoldNATfgFeatures,
    OFoldNATfgGuidance,
    OFoldNATfgPotential,
    OFoldNATokenContact,
    OFoldNATrunkOutput,
    OFoldNAVinaStericPotential,
    OFoldNAVinaStericTerm,
    ofoldna_confidence_summary,
    ofoldna_contact_probability,
)
from .objective import OFoldNALoss, ofoldna_loss
from .pipeline import OFoldNAPipeline, OFoldNAPipelineInput
from .processor import OFoldNAProcessor
from .training import TRAINING

__all__ = [
    "OFoldNAAtomContact",
    "OFoldNAAtomFeaturesConfig",
    "OFoldNABaseSamplingOutput",
    "OFoldNAChiralAtomPotential",
    "OFoldNAChiralAtomTerm",
    "OFoldNAConfidenceConfig",
    "OFoldNAConfig",
    "OFoldNAEsmConfig",
    "OFoldNAExperimentalTorsionPotential",
    "OFoldNAExperimentalTorsionTerm",
    "OFoldNAExponentialInterpolation",
    "OFoldNAInput",
    "OFoldNAInterchainBondPotential",
    "OFoldNAInterchainBondTerm",
    "OFoldNALinearBondPotential",
    "OFoldNALinearBondTerm",
    "OFoldNALoss",
    "OFoldNAModel",
    "OFoldNANoisyStructureEmbedder",
    "OFoldNAOutput",
    "OFoldNAPairwiseDistancePotential",
    "OFoldNAPairwiseDistanceTerm",
    "OFoldNAPipeline",
    "OFoldNAPipelineInput",
    "OFoldNAPlanarImproperPotential",
    "OFoldNAPlanarImproperTerm",
    "OFoldNAPocket",
    "OFoldNAProcessor",
    "OFoldNAProcessorConfig",
    "OFoldNASamplingOutput",
    "OFoldNASecondaryStructureConfig",
    "OFoldNAStereobondPotential",
    "OFoldNAStereobondTerm",
    "OFoldNAStructureTarget",
    "OFoldNATemplateConfig",
    "OFoldNATemplateDistogramConfig",
    "OFoldNATemplateFeatures",
    "OFoldNATfgFeatures",
    "OFoldNATfgGuidance",
    "OFoldNATfgPotential",
    "OFoldNATokenContact",
    "OFoldNATrunkConfig",
    "OFoldNATrunkOutput",
    "OFoldNAVinaStericPotential",
    "OFoldNAVinaStericTerm",
    "ofoldna_confidence_summary",
    "ofoldna_contact_probability",
    "ofoldna_loss",
]

MODELS.register(
    "ofoldna",
    model=OFoldNAModel,
    processor=OFoldNAProcessor,
    training=TRAINING,
)
PIPELINES.register("ofoldna", pipeline=OFoldNAPipeline, default=True)
