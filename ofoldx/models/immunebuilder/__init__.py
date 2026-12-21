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

r"""ImmuneBuilder model package."""

from __future__ import annotations

from ...pipelines import PIPELINES
from ..registry import MODELS
from .config import (
    ABodyBuilder2Config,
    ImmuneBuilderConfig,
    ImmuneBuilderProcessorConfig,
    ImmuneBuilderRefinementConfig,
    ImmuneBuilderStructureModuleConfig,
    NanoBodyBuilder2Config,
    TCRBuilder2Config,
    TCRBuilder2PlusConfig,
)
from .model import (
    ABodyBuilder2Model,
    ImmuneBuilderInput,
    ImmuneBuilderModel,
    ImmuneBuilderOutput,
    ImmuneBuilderStructureTarget,
    NanoBodyBuilder2Model,
    TCRBuilder2Model,
    TCRBuilder2PlusModel,
)
from .objective import ImmuneBuilderLoss, immunebuilder_loss
from .pipeline import (
    ABodyBuilder2Pipeline,
    ImmuneBuilderPipeline,
    NanoBodyBuilder2Pipeline,
    TCRBuilder2Pipeline,
    TCRBuilder2PlusPipeline,
)
from .processor import (
    IMMUNEBUILDER_GATING,
    IMMUNEBUILDER_LAYOUT,
    ABodyBuilder2Processor,
    ImmuneBuilderProcessor,
    NanoBodyBuilder2Processor,
    TCRBuilder2PlusProcessor,
    TCRBuilder2Processor,
)
from .training import TRAINING

__all__ = [
    "ABodyBuilder2Config",
    "ABodyBuilder2Model",
    "ABodyBuilder2Pipeline",
    "ABodyBuilder2Processor",
    "IMMUNEBUILDER_GATING",
    "IMMUNEBUILDER_LAYOUT",
    "ImmuneBuilderConfig",
    "ImmuneBuilderInput",
    "ImmuneBuilderLoss",
    "ImmuneBuilderModel",
    "ImmuneBuilderOutput",
    "ImmuneBuilderPipeline",
    "ImmuneBuilderProcessor",
    "ImmuneBuilderProcessorConfig",
    "ImmuneBuilderRefinementConfig",
    "ImmuneBuilderStructureModuleConfig",
    "ImmuneBuilderStructureTarget",
    "NanoBodyBuilder2Config",
    "NanoBodyBuilder2Model",
    "NanoBodyBuilder2Pipeline",
    "NanoBodyBuilder2Processor",
    "TCRBuilder2Config",
    "TCRBuilder2Model",
    "TCRBuilder2Pipeline",
    "TCRBuilder2PlusConfig",
    "TCRBuilder2PlusModel",
    "TCRBuilder2PlusPipeline",
    "TCRBuilder2PlusProcessor",
    "TCRBuilder2Processor",
    "immunebuilder_loss",
]

MODELS.register(
    "immunebuilder",
    model=ImmuneBuilderModel,
    processor=ImmuneBuilderProcessor,
    training=TRAINING,
)
MODELS.register(
    "abodybuilder2",
    model=ABodyBuilder2Model,
    processor=ABodyBuilder2Processor,
    training=TRAINING,
)
MODELS.register(
    "nanobodybuilder2",
    model=NanoBodyBuilder2Model,
    processor=NanoBodyBuilder2Processor,
    training=TRAINING,
)
MODELS.register(
    "tcrbuilder2",
    model=TCRBuilder2Model,
    processor=TCRBuilder2Processor,
    training=TRAINING,
)
MODELS.register(
    "tcrbuilder2_plus",
    model=TCRBuilder2PlusModel,
    processor=TCRBuilder2PlusProcessor,
    training=TRAINING,
)
PIPELINES.register("immunebuilder", pipeline=ImmuneBuilderPipeline, default=True)
PIPELINES.register("abodybuilder2", pipeline=ABodyBuilder2Pipeline, default=True)
PIPELINES.register("nanobodybuilder2", pipeline=NanoBodyBuilder2Pipeline, default=True)
PIPELINES.register("tcrbuilder2", pipeline=TCRBuilder2Pipeline, default=True)
PIPELINES.register("tcrbuilder2_plus", pipeline=TCRBuilder2PlusPipeline, default=True)
