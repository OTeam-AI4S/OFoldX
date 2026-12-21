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

r"""Chai-1 model package."""

from __future__ import annotations

from ...pipelines import PIPELINES
from ..registry import MODELS
from .config import (
    Chai1AtomFeaturesConfig,
    Chai1ConfidenceConfig,
    Chai1Config,
    Chai1EsmConfig,
    Chai1ProcessorConfig,
    Chai1TemplateConfig,
    Chai1TemplateDistogramConfig,
    Chai1TrunkConfig,
)
from .model import (
    CHAI1_PLDDT_ATOM_NAMES,
    CHAI1_PLDDT_ATOM_ROWS,
    CHAI1_PLDDT_DEFAULT_ATOM_ROW,
    Chai1EmbeddedFeatures,
    Chai1Input,
    Chai1Model,
    Chai1Output,
    Chai1SamplingOutput,
    Chai1StructureTarget,
    chai1_confidence_summary,
    chai1_contact_probability,
    chai1_plddt_atom_rows,
    chai1_predicted_tm_score,
    chai1_ranking_score,
)
from .objective import Chai1Loss, chai1_loss
from .pipeline import Chai1Pipeline
from .processor import Chai1Processor
from .training import TRAINING

__all__ = [
    "CHAI1_PLDDT_ATOM_NAMES",
    "CHAI1_PLDDT_ATOM_ROWS",
    "CHAI1_PLDDT_DEFAULT_ATOM_ROW",
    "Chai1AtomFeaturesConfig",
    "Chai1ConfidenceConfig",
    "Chai1Config",
    "Chai1EmbeddedFeatures",
    "Chai1EsmConfig",
    "Chai1Input",
    "Chai1Loss",
    "Chai1Model",
    "Chai1Output",
    "Chai1Pipeline",
    "Chai1Processor",
    "Chai1ProcessorConfig",
    "Chai1SamplingOutput",
    "Chai1StructureTarget",
    "Chai1TemplateConfig",
    "Chai1TemplateDistogramConfig",
    "Chai1TrunkConfig",
    "chai1_confidence_summary",
    "chai1_contact_probability",
    "chai1_loss",
    "chai1_plddt_atom_rows",
    "chai1_predicted_tm_score",
    "chai1_ranking_score",
]

MODELS.register(
    "chai1",
    model=Chai1Model,
    processor=Chai1Processor,
    training=TRAINING,
)
PIPELINES.register("chai1", pipeline=Chai1Pipeline, default=True)
