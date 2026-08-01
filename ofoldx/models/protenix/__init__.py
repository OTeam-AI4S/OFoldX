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

r"""Protenix model package."""

from __future__ import annotations

from ...pipelines import PIPELINES
from ..registry import MODELS
from .config import (
    ProtenixAtomFeaturesConfig,
    ProtenixConfidenceConfig,
    ProtenixConfig,
    ProtenixConstraintConfig,
    ProtenixEsmConfig,
    ProtenixProcessorConfig,
    ProtenixStructureConditionConfig,
    ProtenixTemplateConfig,
    ProtenixTemplateDistogramConfig,
    ProtenixTrunkConfig,
)
from .convert import convert_protenix_model
from .model import (
    ProtenixAtomContact,
    ProtenixChiralAtomPotential,
    ProtenixChiralAtomTerm,
    ProtenixConstraintModel,
    ProtenixExperimentalTorsionPotential,
    ProtenixExperimentalTorsionTerm,
    ProtenixExponentialInterpolation,
    ProtenixInput,
    ProtenixInterchainBondPotential,
    ProtenixInterchainBondTerm,
    ProtenixLinearBondPotential,
    ProtenixLinearBondTerm,
    ProtenixModel,
    ProtenixNoisyStructureEmbedder,
    ProtenixOutput,
    ProtenixPairwiseDistancePotential,
    ProtenixPairwiseDistanceTerm,
    ProtenixPlanarImproperPotential,
    ProtenixPlanarImproperTerm,
    ProtenixPocket,
    ProtenixSamplingOutput,
    ProtenixStereobondPotential,
    ProtenixStereobondTerm,
    ProtenixStructureConditionModel,
    ProtenixStructureTarget,
    ProtenixTemplateFeatures,
    ProtenixTfgFeatures,
    ProtenixTfgGuidance,
    ProtenixTfgPotential,
    ProtenixTokenContact,
    ProtenixTrunkOutput,
    ProtenixVinaStericPotential,
    ProtenixVinaStericTerm,
    protenix_confidence_summary,
    protenix_contact_probability,
    protenix_ranking_score,
)
from .pipeline import (
    ProtenixConstraintPipeline,
    ProtenixPipeline,
    ProtenixPipelineInput,
    ProtenixStructureConditionPipeline,
)
from .processor import (
    ProtenixConstraintProcessor,
    ProtenixProcessor,
    ProtenixStructureConditionProcessor,
)
from .training import TRAINING

__all__ = [
    "ProtenixAtomContact",
    "ProtenixAtomFeaturesConfig",
    "ProtenixChiralAtomPotential",
    "ProtenixChiralAtomTerm",
    "ProtenixConfidenceConfig",
    "ProtenixConfig",
    "ProtenixConstraintConfig",
    "ProtenixConstraintModel",
    "ProtenixConstraintPipeline",
    "ProtenixConstraintProcessor",
    "ProtenixEsmConfig",
    "ProtenixExperimentalTorsionPotential",
    "ProtenixExperimentalTorsionTerm",
    "ProtenixExponentialInterpolation",
    "ProtenixInput",
    "ProtenixInterchainBondPotential",
    "ProtenixInterchainBondTerm",
    "ProtenixLinearBondPotential",
    "ProtenixLinearBondTerm",
    "ProtenixModel",
    "ProtenixNoisyStructureEmbedder",
    "ProtenixOutput",
    "ProtenixPairwiseDistancePotential",
    "ProtenixPairwiseDistanceTerm",
    "ProtenixPipeline",
    "ProtenixPipelineInput",
    "ProtenixPlanarImproperPotential",
    "ProtenixPlanarImproperTerm",
    "ProtenixPocket",
    "ProtenixProcessor",
    "ProtenixProcessorConfig",
    "ProtenixSamplingOutput",
    "ProtenixStereobondPotential",
    "ProtenixStereobondTerm",
    "ProtenixStructureConditionConfig",
    "ProtenixStructureConditionModel",
    "ProtenixStructureConditionPipeline",
    "ProtenixStructureConditionProcessor",
    "ProtenixStructureTarget",
    "ProtenixTemplateConfig",
    "ProtenixTemplateDistogramConfig",
    "ProtenixTemplateFeatures",
    "ProtenixTfgFeatures",
    "ProtenixTfgGuidance",
    "ProtenixTfgPotential",
    "ProtenixTokenContact",
    "ProtenixTrunkConfig",
    "ProtenixTrunkOutput",
    "ProtenixVinaStericPotential",
    "ProtenixVinaStericTerm",
    "protenix_confidence_summary",
    "protenix_contact_probability",
    "protenix_ranking_score",
]

MODELS.register(
    "protenix",
    model=ProtenixModel,
    processor=ProtenixProcessor,
    training=TRAINING,
)
MODELS.register(
    "protenix_structure_condition",
    model=ProtenixStructureConditionModel,
    processor=ProtenixStructureConditionProcessor,
    training=TRAINING,
)
MODELS.register(
    "protenix_constraint",
    model=ProtenixConstraintModel,
    processor=ProtenixConstraintProcessor,
    training=TRAINING,
)
PIPELINES.register(
    "protenix",
    pipeline=ProtenixPipeline,
    model_architecture=ProtenixPipeline.model_architecture,
)
PIPELINES.register(
    "protenix_structure_condition",
    pipeline=ProtenixStructureConditionPipeline,
    model_architecture=ProtenixStructureConditionPipeline.model_architecture,
)
PIPELINES.register(
    "protenix_constraint",
    pipeline=ProtenixConstraintPipeline,
    model_architecture=ProtenixConstraintPipeline.model_architecture,
)
