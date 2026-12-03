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

r"""OpenDDE v2 model package."""

from __future__ import annotations

from ...pipelines import PIPELINES
from ..registry import MODELS
from .config import (
    OpenDDE2AtomFeaturesConfig,
    OpenDDE2ConfidenceConfig,
    OpenDDE2Config,
    OpenDDE2ProcessorConfig,
    OpenDDE2StructuralTokenConfig,
    OpenDDE2TemplateConfig,
    OpenDDE2TemplateDistogramConfig,
    OpenDDE2TrunkConfig,
)
from .model import (
    OpenDDE2Input,
    OpenDDE2Model,
    OpenDDE2Output,
    OpenDDE2SamplingOutput,
    OpenDDE2StructuralTokenInput,
    OpenDDE2StructureTarget,
    OpenDDE2TemplateFeatures,
    OpenDDE2TrunkOutput,
    opendde2_confidence_summary,
    opendde2_contact_probability,
)
from .objective import OpenDDE2Loss, opendde2_loss
from .pipeline import OpenDDE2Pipeline
from .processor import OpenDDE2PairDistanceConstraint, OpenDDE2Processor, OpenDDE2SiteDistanceConstraint
from .training import TRAINING

__all__ = [
    "OpenDDE2AtomFeaturesConfig",
    "OpenDDE2ConfidenceConfig",
    "OpenDDE2Config",
    "OpenDDE2Input",
    "OpenDDE2Loss",
    "OpenDDE2Model",
    "OpenDDE2Output",
    "OpenDDE2PairDistanceConstraint",
    "OpenDDE2Pipeline",
    "OpenDDE2Processor",
    "OpenDDE2ProcessorConfig",
    "OpenDDE2SamplingOutput",
    "OpenDDE2SiteDistanceConstraint",
    "OpenDDE2StructuralTokenConfig",
    "OpenDDE2StructuralTokenInput",
    "OpenDDE2StructureTarget",
    "OpenDDE2TemplateConfig",
    "OpenDDE2TemplateDistogramConfig",
    "OpenDDE2TemplateFeatures",
    "OpenDDE2TrunkConfig",
    "OpenDDE2TrunkOutput",
    "opendde2_confidence_summary",
    "opendde2_contact_probability",
    "opendde2_loss",
]

MODELS.register(
    "opendde2",
    model=OpenDDE2Model,
    processor=OpenDDE2Processor,
    training=TRAINING,
)
PIPELINES.register("opendde2", pipeline=OpenDDE2Pipeline, default=True)
