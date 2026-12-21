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

r"""RFdiffusion2 model package."""

from __future__ import annotations

from ...pipelines import PIPELINES
from ..registry import MODELS
from .config import (
    RfDiffusion2ConditionsConfig,
    RfDiffusion2Config,
    RfDiffusion2DiffuserConfig,
    RfDiffusion2ExtraFeatureParamsConfig,
    RfDiffusion2InferenceConfig,
    RfDiffusion2ModelConfig,
    RfDiffusion2PreprocessConfig,
    RfDiffusion2ProcessorConfig,
    RfDiffusion2RadiusOfGyrationConditionConfig,
    RfDiffusion2RelativeSasaConditionConfig,
    RfDiffusion2SamplingConfig,
    RfDiffusion2ScheduleConfig,
    RfDiffusion2Se3Config,
)
from .model import (
    RfDiffusion2Input,
    RfDiffusion2Model,
    RfDiffusion2Output,
    RfDiffusion2SamplingOutput,
    RfDiffusion2StructureTarget,
    RfDiffusion2Trajectory,
    RfDiffusion2TrunkOutput,
)
from .objective import RfDiffusion2Loss, rfdiffusion2_loss
from .pipeline import (
    RfDiffusion2DesignCandidate,
    RfDiffusion2DesignResult,
    RfDiffusion2Pipeline,
    RfDiffusion2PipelineInput,
)
from .processor import (
    RFDIFFUSION2_GATING,
    RFDIFFUSION2_LAYOUT,
    RFDIFFUSION2_RESIDUE_SLOTS,
    RfDiffusion2Processor,
    decode_sequence_indices,
)
from .training import TRAINING

__all__ = [
    "RFDIFFUSION2_GATING",
    "RFDIFFUSION2_LAYOUT",
    "RFDIFFUSION2_RESIDUE_SLOTS",
    "RfDiffusion2ConditionsConfig",
    "RfDiffusion2Config",
    "RfDiffusion2DesignCandidate",
    "RfDiffusion2DesignResult",
    "RfDiffusion2DiffuserConfig",
    "RfDiffusion2ExtraFeatureParamsConfig",
    "RfDiffusion2InferenceConfig",
    "RfDiffusion2Input",
    "RfDiffusion2Loss",
    "RfDiffusion2Model",
    "RfDiffusion2ModelConfig",
    "RfDiffusion2Output",
    "RfDiffusion2Pipeline",
    "RfDiffusion2PipelineInput",
    "RfDiffusion2PreprocessConfig",
    "RfDiffusion2Processor",
    "RfDiffusion2ProcessorConfig",
    "RfDiffusion2RadiusOfGyrationConditionConfig",
    "RfDiffusion2RelativeSasaConditionConfig",
    "RfDiffusion2SamplingConfig",
    "RfDiffusion2SamplingOutput",
    "RfDiffusion2ScheduleConfig",
    "RfDiffusion2Se3Config",
    "RfDiffusion2StructureTarget",
    "RfDiffusion2Trajectory",
    "RfDiffusion2TrunkOutput",
    "TRAINING",
    "decode_sequence_indices",
    "rfdiffusion2_loss",
]

MODELS.register(
    "rfdiffusion2",
    model=RfDiffusion2Model,
    processor=RfDiffusion2Processor,
    training=TRAINING,
)
PIPELINES.register("rfdiffusion2", pipeline=RfDiffusion2Pipeline, default=True)
