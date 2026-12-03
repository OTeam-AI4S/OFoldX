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

r"""Mol-1 model package."""

from __future__ import annotations

from ...pipelines import PIPELINES
from ..registry import MODELS
from .config import (
    Mol1AtomFeaturesConfig,
    Mol1ConfidenceConfig,
    Mol1Config,
    Mol1ProcessorConfig,
    Mol1TemplateConfig,
    Mol1TemplateDistogramConfig,
    Mol1TrunkConfig,
)
from .model import (
    Mol1Input,
    Mol1Model,
    Mol1Output,
    Mol1SamplingOutput,
    Mol1StructureTarget,
    Mol1TemplateFeatures,
    Mol1TrunkOutput,
    mol1_confidence_summary,
    mol1_contact_probability,
)
from .objective import Mol1Loss, mol1_loss
from .pipeline import Mol1Pipeline
from .processor import Mol1Processor
from .training import TRAINING

__all__ = [
    "Mol1AtomFeaturesConfig",
    "Mol1ConfidenceConfig",
    "Mol1Config",
    "Mol1Input",
    "Mol1Loss",
    "Mol1Model",
    "Mol1Output",
    "Mol1Pipeline",
    "Mol1Processor",
    "Mol1ProcessorConfig",
    "Mol1SamplingOutput",
    "Mol1StructureTarget",
    "Mol1TemplateConfig",
    "Mol1TemplateDistogramConfig",
    "Mol1TemplateFeatures",
    "Mol1TrunkConfig",
    "Mol1TrunkOutput",
    "mol1_confidence_summary",
    "mol1_contact_probability",
    "mol1_loss",
]

MODELS.register(
    "mol1",
    model=Mol1Model,
    processor=Mol1Processor,
    training=TRAINING,
)
PIPELINES.register("mol1", pipeline=Mol1Pipeline, default=True)
