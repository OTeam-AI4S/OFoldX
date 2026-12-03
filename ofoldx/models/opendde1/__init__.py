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

r"""OpenDDE v1 model package."""

from __future__ import annotations

from ...pipelines import PIPELINES
from ..registry import MODELS
from .config import (
    OpenDDE1AtomFeaturesConfig,
    OpenDDE1ConfidenceConfig,
    OpenDDE1Config,
    OpenDDE1ProcessorConfig,
    OpenDDE1StructuralTokenConfig,
    OpenDDE1TemplateConfig,
    OpenDDE1TemplateDistogramConfig,
    OpenDDE1TrunkConfig,
)
from .model import (
    OpenDDE1Input,
    OpenDDE1Model,
    OpenDDE1Output,
    OpenDDE1SamplingOutput,
    OpenDDE1StructuralTokenInput,
    OpenDDE1StructureTarget,
    OpenDDE1TemplateFeatures,
    OpenDDE1TrunkOutput,
    opendde1_confidence_summary,
    opendde1_contact_probability,
)
from .objective import OpenDDE1Loss, opendde1_loss
from .pipeline import OpenDDE1Pipeline
from .processor import OpenDDE1Processor
from .training import TRAINING

__all__ = [
    "OpenDDE1AtomFeaturesConfig",
    "OpenDDE1ConfidenceConfig",
    "OpenDDE1Config",
    "OpenDDE1Input",
    "OpenDDE1Loss",
    "OpenDDE1Model",
    "OpenDDE1Output",
    "OpenDDE1Pipeline",
    "OpenDDE1Processor",
    "OpenDDE1ProcessorConfig",
    "OpenDDE1SamplingOutput",
    "OpenDDE1StructuralTokenConfig",
    "OpenDDE1StructuralTokenInput",
    "OpenDDE1StructureTarget",
    "OpenDDE1TemplateConfig",
    "OpenDDE1TemplateDistogramConfig",
    "OpenDDE1TemplateFeatures",
    "OpenDDE1TrunkConfig",
    "OpenDDE1TrunkOutput",
    "opendde1_confidence_summary",
    "opendde1_contact_probability",
    "opendde1_loss",
]

MODELS.register(
    "opendde1",
    model=OpenDDE1Model,
    processor=OpenDDE1Processor,
    training=TRAINING,
)
PIPELINES.register("opendde1", pipeline=OpenDDE1Pipeline, default=True)
