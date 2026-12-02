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

r"""OFAntibody model package."""

from __future__ import annotations

from ...pipelines import PIPELINES
from ..registry import MODELS
from .config import (
    OFAntibodyAtomFeaturesConfig,
    OFAntibodyConfidenceConfig,
    OFAntibodyConfig,
    OFAntibodyConstraintEmbeddingsConfig,
    OFAntibodyDenoiserConfig,
    OFAntibodyHeadName,
    OFAntibodyProcessorConfig,
    OFAntibodySamplerConfig,
    OFAntibodyTemplateMode,
    OFAntibodyTrunkConfig,
)
from .model import (
    OFAntibodyDenoiseOutput,
    OFAntibodyInput,
    OFAntibodyModel,
    OFAntibodyOutput,
    OFAntibodySamplingOutput,
    OFAntibodyStructureTarget,
    OFAntibodyTrunkOutput,
    ofantibody_confidence_summary,
    ofantibody_contact_probability,
)
from .objective import OFAntibodyLoss, ofantibody_loss
from .pipeline import (
    OFAntibodyBackbonePipeline,
    OFAntibodyBackboneResult,
    generated_components,
)
from .processor import (
    OFANTIBODY_GATING,
    OFANTIBODY_LAYOUT,
    OFAntibodyProcessor,
    designable_components,
)
from .training import TRAINING

__all__ = [
    "OFANTIBODY_GATING",
    "OFANTIBODY_LAYOUT",
    "OFAntibodyAtomFeaturesConfig",
    "OFAntibodyBackbonePipeline",
    "OFAntibodyBackboneResult",
    "OFAntibodyConfidenceConfig",
    "OFAntibodyConfig",
    "OFAntibodyConstraintEmbeddingsConfig",
    "OFAntibodyDenoiseOutput",
    "OFAntibodyDenoiserConfig",
    "OFAntibodyHeadName",
    "OFAntibodyInput",
    "OFAntibodyLoss",
    "OFAntibodyModel",
    "OFAntibodyOutput",
    "OFAntibodyProcessor",
    "OFAntibodyProcessorConfig",
    "OFAntibodySamplerConfig",
    "OFAntibodySamplingOutput",
    "OFAntibodyStructureTarget",
    "OFAntibodyTemplateMode",
    "OFAntibodyTrunkConfig",
    "OFAntibodyTrunkOutput",
    "designable_components",
    "generated_components",
    "ofantibody_confidence_summary",
    "ofantibody_contact_probability",
    "ofantibody_loss",
]

MODELS.register(
    "ofantibody",
    model=OFAntibodyModel,
    processor=OFAntibodyProcessor,
    training=TRAINING,
)
PIPELINES.register("ofantibody", pipeline=OFAntibodyBackbonePipeline, default=True)
