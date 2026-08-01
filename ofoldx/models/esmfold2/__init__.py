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

r"""ESMFold2 model package."""

from __future__ import annotations

from ...pipelines import PIPELINES
from ..registry import MODELS
from .config import (
    EsmFold2AtomEncoderConfig,
    EsmFold2ConfidenceHeadConfig,
    EsmFold2Config,
    EsmFold2DenoiserConfig,
    EsmFold2DiffusionStructureHeadConfig,
    EsmFold2ExperimentalConfidenceHeadConfig,
    EsmFold2ExperimentalConfig,
    EsmFold2ExperimentalProcessorConfig,
    EsmFold2FoldingStackConfig,
    EsmFold2InputEmbeddingsConfig,
    EsmFold2LanguageModelEncoderConfig,
    EsmFold2MsaEncoderConfig,
    EsmFold2ParcaeConfig,
    EsmFold2ProcessorConfig,
    EsmFold2SamplerConfig,
)
from .model import (
    EsmFold2ExperimentalModel,
    EsmFold2ExperimentalOutput,
    EsmFold2ExperimentalSamplingOutput,
    EsmFold2ExperimentalTrunkOutput,
    EsmFold2Input,
    EsmFold2Model,
    EsmFold2Output,
    EsmFold2SamplingOutput,
    EsmFold2StructureTarget,
)
from .objective import (
    EsmFold2ExperimentalLoss,
    EsmFold2Loss,
    esmfold2_experimental_loss,
    esmfold2_loss,
)
from .pipeline import (
    EsmFold2DesignCandidate,
    EsmFold2DesignPipeline,
    EsmFold2DesignPipelineInput,
    EsmFold2DesignPipelineOutput,
    EsmFold2DesignResult,
    EsmFold2DesignStep,
    EsmFold2ExperimentalPipeline,
    EsmFold2HeroCriticEvaluation,
    EsmFold2Pipeline,
    EsmFold2ScalingCriticEvaluation,
    cdr_distogram_iptm_proxy,
)
from .processor import (
    EsmFold2ExperimentalProcessor,
    EsmFold2Processor,
    antibody_cdr_indices,
    antibody_cdr_prompt,
    is_antibody_sequence,
)
from .training import EXPERIMENTAL_TRAINING, TRAINING

__all__ = [
    "EsmFold2AtomEncoderConfig",
    "EsmFold2ConfidenceHeadConfig",
    "EsmFold2Config",
    "EsmFold2DenoiserConfig",
    "EsmFold2DesignCandidate",
    "EsmFold2DesignPipeline",
    "EsmFold2DesignPipelineInput",
    "EsmFold2DesignPipelineOutput",
    "EsmFold2DesignResult",
    "EsmFold2DesignStep",
    "EsmFold2DiffusionStructureHeadConfig",
    "EsmFold2ExperimentalConfidenceHeadConfig",
    "EsmFold2ExperimentalConfig",
    "EsmFold2ExperimentalLoss",
    "EsmFold2ExperimentalModel",
    "EsmFold2ExperimentalOutput",
    "EsmFold2ExperimentalPipeline",
    "EsmFold2ExperimentalProcessor",
    "EsmFold2ExperimentalProcessorConfig",
    "EsmFold2ExperimentalSamplingOutput",
    "EsmFold2ExperimentalTrunkOutput",
    "EsmFold2FoldingStackConfig",
    "EsmFold2HeroCriticEvaluation",
    "EsmFold2Input",
    "EsmFold2InputEmbeddingsConfig",
    "EsmFold2LanguageModelEncoderConfig",
    "EsmFold2Loss",
    "EsmFold2Model",
    "EsmFold2MsaEncoderConfig",
    "EsmFold2Output",
    "EsmFold2ParcaeConfig",
    "EsmFold2Pipeline",
    "EsmFold2Processor",
    "EsmFold2ProcessorConfig",
    "EsmFold2SamplerConfig",
    "EsmFold2SamplingOutput",
    "EsmFold2ScalingCriticEvaluation",
    "EsmFold2StructureTarget",
    "antibody_cdr_indices",
    "antibody_cdr_prompt",
    "cdr_distogram_iptm_proxy",
    "esmfold2_experimental_loss",
    "esmfold2_loss",
    "is_antibody_sequence",
]

MODELS.register(
    "esmfold2",
    model=EsmFold2Model,
    processor=EsmFold2Processor,
    training=TRAINING,
)
MODELS.register(
    "esmfold2_experimental",
    model=EsmFold2ExperimentalModel,
    processor=EsmFold2ExperimentalProcessor,
    training=EXPERIMENTAL_TRAINING,
)
PIPELINES.register("esmfold2", pipeline=EsmFold2Pipeline, default=True)
PIPELINES.register("esmfold2_experimental", pipeline=EsmFold2ExperimentalPipeline, default=True)
PIPELINES.register(
    "esmfold2_design",
    pipeline=EsmFold2DesignPipeline,
)
