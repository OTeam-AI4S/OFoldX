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

r"""RFdiffusion All-Atom model package."""

from __future__ import annotations

from ...pipelines import PIPELINES
from ..registry import MODELS
from .config import (
    RFDIFFUSIONAA_ELEMENT_TOKEN_COUNT,
    RFDIFFUSIONAA_ELEMENT_TOKEN_OFFSET,
    RFDIFFUSIONAA_ELEMENT_TOKENS,
    RFDIFFUSIONAA_EMBEDDING_TOKEN_CLASSES,
    RFDIFFUSIONAA_EMBEDDING_TOKENS,
    RFDIFFUSIONAA_NO_ELEMENT_TOKEN,
    RFDIFFUSIONAA_SEQUENCE_TOKEN_CLASSES,
    RfDiffusionAAConfig,
    RfDiffusionAADiffuserConfig,
    RfDiffusionAAInferenceConfig,
    RfDiffusionAAModelConfig,
    RfDiffusionAAPreprocessConfig,
    RfDiffusionAAProcessorConfig,
    RfDiffusionAASe3Config,
    RfDiffusionAASeqDiffuserConfig,
)
from .model import (
    RfDiffusionAAInput,
    RfDiffusionAAModel,
    RfDiffusionAAOutput,
    RfDiffusionAASamplingOutput,
    RfDiffusionAAStructureTarget,
    RfDiffusionAATrajectory,
)
from .objective import RfDiffusionAALoss, rfdiffusionaa_loss
from .pipeline import (
    RfDiffusionAADesignCandidate,
    RfDiffusionAADesignResult,
    RfDiffusionAAPipeline,
    RfDiffusionAAPipelineInput,
)
from .processor import (
    RFDIFFUSIONAA_GATING,
    RFDIFFUSIONAA_LAYOUT,
    RFDIFFUSIONAA_RESIDUE_SLOTS,
    RfDiffusionAAProcessor,
    decode_sequence_indices,
)
from .training import TRAINING

__all__ = [
    "RFDIFFUSIONAA_ELEMENT_TOKENS",
    "RFDIFFUSIONAA_ELEMENT_TOKEN_COUNT",
    "RFDIFFUSIONAA_ELEMENT_TOKEN_OFFSET",
    "RFDIFFUSIONAA_EMBEDDING_TOKENS",
    "RFDIFFUSIONAA_EMBEDDING_TOKEN_CLASSES",
    "RFDIFFUSIONAA_GATING",
    "RFDIFFUSIONAA_LAYOUT",
    "RFDIFFUSIONAA_NO_ELEMENT_TOKEN",
    "RFDIFFUSIONAA_RESIDUE_SLOTS",
    "RFDIFFUSIONAA_SEQUENCE_TOKEN_CLASSES",
    "RfDiffusionAAConfig",
    "RfDiffusionAADesignCandidate",
    "RfDiffusionAADesignResult",
    "RfDiffusionAADiffuserConfig",
    "RfDiffusionAAInferenceConfig",
    "RfDiffusionAAInput",
    "RfDiffusionAALoss",
    "RfDiffusionAAModel",
    "RfDiffusionAAModelConfig",
    "RfDiffusionAAOutput",
    "RfDiffusionAAPipeline",
    "RfDiffusionAAPipelineInput",
    "RfDiffusionAAPreprocessConfig",
    "RfDiffusionAAProcessor",
    "RfDiffusionAAProcessorConfig",
    "RfDiffusionAASamplingOutput",
    "RfDiffusionAASe3Config",
    "RfDiffusionAASeqDiffuserConfig",
    "RfDiffusionAAStructureTarget",
    "RfDiffusionAATrajectory",
    "TRAINING",
    "decode_sequence_indices",
    "rfdiffusionaa_loss",
]

MODELS.register(
    "rfdiffusionaa",
    model=RfDiffusionAAModel,
    processor=RfDiffusionAAProcessor,
    training=TRAINING,
)
PIPELINES.register("rfdiffusionaa", pipeline=RfDiffusionAAPipeline, default=True)
