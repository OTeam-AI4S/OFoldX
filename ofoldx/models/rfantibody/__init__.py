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

r"""RFantibody model package."""

from __future__ import annotations

from ...pipelines import PIPELINES
from ..registry import MODELS
from .config import (
    RfAntibodyAntibodyConfig,
    RfAntibodyConfig,
    RfAntibodyDenoiserConfig,
    RfAntibodyDesignConfig,
    RfAntibodyDiffuserConfig,
    RfAntibodyMpnnConfig,
    RfAntibodyPairwiseGeometryConfig,
    RfAntibodyPreprocessConfig,
    RfAntibodyRf2Config,
    RfAntibodyRf2Se3Config,
    RfAntibodySe3Config,
)
from .model import (
    RFANTIBODY_ATOM14_NAMES,
    RFANTIBODY_MASK_TOKEN_ID,
    RFANTIBODY_RESIDUE_TYPE_INDEX,
    RFANTIBODY_RESIDUE_TYPES,
    RFANTIBODY_UNKNOWN_TOKEN_ID,
    RfAntibodyDenoiserOutput,
    RfAntibodyInput,
    RfAntibodyModel,
    RfAntibodyOutput,
    RfAntibodyPotentialInput,
    RfAntibodyRf2Input,
    RfAntibodyRf2Output,
    RfAntibodySamplingOutput,
    RfAntibodyStructureTarget,
    RfAntibodyStructureUpdateOutput,
    RfAntibodyTrajectory,
    RfAntibodyTrunkBlockOutput,
    RfAntibodyTrunkOutput,
    rfantibody_residue_token_id,
)
from .objective import RfAntibodyLoss, rfantibody_loss
from .pipeline import (
    RfAntibodyAntibodyCandidate,
    RfAntibodyAntibodyDesignResult,
    RfAntibodyComplexPrediction,
    RfAntibodyDesignCandidate,
    RfAntibodyDesignResult,
    RfAntibodyPipeline,
    RfAntibodyPipelineInput,
    RfAntibodySequenceCandidate,
)
from .processor import (
    RfAntibodyCdrMasks,
    RfAntibodyCoordination,
    RfAntibodyFlatBottomRadialPotential,
    RfAntibodyPlacements,
    RfAntibodyPointGroupSymmetry,
    RfAntibodyPose,
    RfAntibodyProcessor,
    RfAntibodySecondaryStructure,
    RfAntibodySubstrateInteraction,
    from_contig_string,
    to_contig_string,
)
from .training import TRAINING

__all__ = [
    "RFANTIBODY_ATOM14_NAMES",
    "RFANTIBODY_MASK_TOKEN_ID",
    "RFANTIBODY_RESIDUE_TYPES",
    "RFANTIBODY_RESIDUE_TYPE_INDEX",
    "RFANTIBODY_UNKNOWN_TOKEN_ID",
    "RfAntibodyAntibodyCandidate",
    "RfAntibodyAntibodyConfig",
    "RfAntibodyAntibodyDesignResult",
    "RfAntibodyCdrMasks",
    "RfAntibodyComplexPrediction",
    "RfAntibodyConfig",
    "RfAntibodyCoordination",
    "RfAntibodyDenoiserConfig",
    "RfAntibodyDenoiserOutput",
    "RfAntibodyDesignCandidate",
    "RfAntibodyDesignConfig",
    "RfAntibodyDesignResult",
    "RfAntibodyDiffuserConfig",
    "RfAntibodyFlatBottomRadialPotential",
    "RfAntibodyInput",
    "RfAntibodyLoss",
    "RfAntibodyModel",
    "RfAntibodyMpnnConfig",
    "RfAntibodyOutput",
    "RfAntibodyPairwiseGeometryConfig",
    "RfAntibodyPipeline",
    "RfAntibodyPipelineInput",
    "RfAntibodyPlacements",
    "RfAntibodyPointGroupSymmetry",
    "RfAntibodyPose",
    "RfAntibodyPotentialInput",
    "RfAntibodyPreprocessConfig",
    "RfAntibodyProcessor",
    "RfAntibodyRf2Config",
    "RfAntibodyRf2Input",
    "RfAntibodyRf2Output",
    "RfAntibodyRf2Se3Config",
    "RfAntibodySamplingOutput",
    "RfAntibodySe3Config",
    "RfAntibodySecondaryStructure",
    "RfAntibodySequenceCandidate",
    "RfAntibodyStructureTarget",
    "RfAntibodySubstrateInteraction",
    "RfAntibodyTrajectory",
    "RfAntibodyTrunkBlockOutput",
    "RfAntibodyTrunkOutput",
    "TRAINING",
    "from_contig_string",
    "rfantibody_loss",
    "rfantibody_residue_token_id",
    "to_contig_string",
]

MODELS.register(
    "rfantibody",
    model=RfAntibodyModel,
    processor=RfAntibodyProcessor,
    training=TRAINING,
)
PIPELINES.register("rfantibody", pipeline=RfAntibodyPipeline, default=True)
