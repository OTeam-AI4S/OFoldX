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

r"""BioEmu2 model package."""

from __future__ import annotations

from ...pipelines import PIPELINES
from ..registry import MODELS
from .config import (
    BioEmu2Config,
    BioEmu2EdmConfig,
    BioEmu2ProcessorConfig,
    BioEmu2SamplerConfig,
    BioEmu2SamplingConfig,
    BioEmu2SequenceEmbedderConfig,
)
from .model import (
    BioEmu2DenoiseOutput,
    BioEmu2Input,
    BioEmu2Model,
    BioEmu2Output,
    BioEmu2SamplingOutput,
    BioEmu2StaticContext,
    BioEmu2StructureTarget,
    BioEmu2TrunkEmbeddings,
)
from .objective import BioEmu2Loss, bioemu2_loss
from .pipeline import BioEmu2FoldResult, BioEmu2Pipeline
from .processor import BIOEMU2_GATING, BIOEMU2_LAYOUT, BioEmu2Contact, BioEmu2Processor
from .training import TRAINING

__all__ = [
    "BIOEMU2_GATING",
    "BIOEMU2_LAYOUT",
    "BioEmu2Config",
    "BioEmu2Contact",
    "BioEmu2DenoiseOutput",
    "BioEmu2EdmConfig",
    "BioEmu2FoldResult",
    "BioEmu2Input",
    "BioEmu2Loss",
    "BioEmu2Model",
    "BioEmu2Output",
    "BioEmu2Pipeline",
    "BioEmu2Processor",
    "BioEmu2ProcessorConfig",
    "BioEmu2SamplerConfig",
    "BioEmu2SamplingConfig",
    "BioEmu2SamplingOutput",
    "BioEmu2SequenceEmbedderConfig",
    "BioEmu2StaticContext",
    "BioEmu2StructureTarget",
    "BioEmu2TrunkEmbeddings",
    "bioemu2_loss",
]

MODELS.register(
    "bioemu2",
    model=BioEmu2Model,
    processor=BioEmu2Processor,
    training=TRAINING,
)
PIPELINES.register("bioemu2", pipeline=BioEmu2Pipeline, default=True)
