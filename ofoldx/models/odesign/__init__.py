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

r"""ODesign model package."""

from __future__ import annotations

from ...pipelines import PIPELINES
from ..registry import MODELS
from .config import (
    ODesignAtomFeaturesConfig,
    ODesignConfig,
    ODesignConstraintEmbeddingsConfig,
    ODesignDenoiserConfig,
    ODesignLigandProcessorConfig,
    ODesignPairwiseConfig,
    ODesignProcessorConfig,
    ODesignTrunkConfig,
)
from .model import (
    ODesignDenoiseOutput,
    ODesignInput,
    ODesignLigandInput,
    ODesignModel,
    ODesignOutput,
    ODesignSamplingOutput,
    ODesignStructureTarget,
    ODesignTrunkOutput,
)
from .objective import (
    ODesignLoss,
    covalent_bond_distance_loss,
    distogram_loss,
    odesign_loss,
    smooth_lddt_loss,
    token_bond_loss,
    weighted_denoising_loss,
)
from .pipeline import (
    ODesignBackbonePipeline,
    ODesignBackboneSample,
    ODesignDnaPipeline,
    ODesignLigandCandidate,
    ODesignLigandCoordinatePipeline,
    ODesignLigandCoordinateSample,
    ODesignLigandPipeline,
    ODesignLigandPipelineInput,
    ODesignLigandResult,
    ODesignOInvFoldProteinPipeline,
    ODesignOInvFoldRnaPipeline,
    ODesignPolymerCandidate,
    ODesignPolymerPipelineInput,
    ODesignPolymerResult,
    ODesignProteinPipeline,
    ODesignRnaPipeline,
    ODesignUnboundLinker,
    designed_chains,
)
from .processor import (
    ODESIGN_GATING,
    ODESIGN_LAYOUT,
    ODESIGN_SYMMETRY,
    ODesignLigandProcessor,
    ODesignLigandTarget,
    ODesignProcessor,
    designable_components,
)
from .training import TRAINING

__all__ = [
    "ODESIGN_GATING",
    "ODESIGN_LAYOUT",
    "ODESIGN_SYMMETRY",
    "ODesignAtomFeaturesConfig",
    "ODesignBackbonePipeline",
    "ODesignBackboneSample",
    "ODesignConfig",
    "ODesignConstraintEmbeddingsConfig",
    "ODesignDenoiseOutput",
    "ODesignDenoiserConfig",
    "ODesignDnaPipeline",
    "ODesignInput",
    "ODesignLigandCandidate",
    "ODesignLigandCoordinatePipeline",
    "ODesignLigandCoordinateSample",
    "ODesignLigandInput",
    "ODesignLigandPipeline",
    "ODesignLigandPipelineInput",
    "ODesignLigandProcessor",
    "ODesignLigandProcessorConfig",
    "ODesignLigandResult",
    "ODesignLigandTarget",
    "ODesignLoss",
    "ODesignModel",
    "ODesignOInvFoldProteinPipeline",
    "ODesignOInvFoldRnaPipeline",
    "ODesignOutput",
    "ODesignPairwiseConfig",
    "ODesignPolymerCandidate",
    "ODesignPolymerPipelineInput",
    "ODesignPolymerResult",
    "ODesignProcessor",
    "ODesignProcessorConfig",
    "ODesignProteinPipeline",
    "ODesignRnaPipeline",
    "ODesignSamplingOutput",
    "ODesignStructureTarget",
    "ODesignTrunkConfig",
    "ODesignTrunkOutput",
    "ODesignUnboundLinker",
    "covalent_bond_distance_loss",
    "designable_components",
    "designed_chains",
    "distogram_loss",
    "odesign_loss",
    "smooth_lddt_loss",
    "token_bond_loss",
    "weighted_denoising_loss",
]

MODELS.register(
    "odesign",
    model=ODesignModel,
    processor=ODesignProcessor,
    training=TRAINING,
)
MODELS.register(
    "odesign_ligand",
    model=ODesignModel,
    processor=ODesignLigandProcessor,
    training=TRAINING,
)
PIPELINES.register(
    "odesign_backbone",
    pipeline=ODesignBackbonePipeline,
    model_architecture="odesign",
)
PIPELINES.register(
    "odesign_ligand_coordinates",
    pipeline=ODesignLigandCoordinatePipeline,
    model_architecture="odesign_ligand",
)
PIPELINES.register(
    "odesign_protein",
    pipeline=ODesignProteinPipeline,
)
PIPELINES.register(
    "odesign_dna",
    pipeline=ODesignDnaPipeline,
)
PIPELINES.register(
    "odesign_rna",
    pipeline=ODesignRnaPipeline,
)
PIPELINES.register(
    "odesign_ligand",
    pipeline=ODesignLigandPipeline,
)
PIPELINES.register(
    "odesign_oinvfold_protein",
    pipeline=ODesignOInvFoldProteinPipeline,
)
PIPELINES.register(
    "odesign_oinvfold_rna",
    pipeline=ODesignOInvFoldRnaPipeline,
)
