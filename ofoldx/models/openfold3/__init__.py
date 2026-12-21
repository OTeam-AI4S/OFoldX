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

r"""OpenFold3 model package."""

from __future__ import annotations

from ...pipelines import PIPELINES
from ..registry import MODELS
from .config import (
    OpenFold3AtomFeaturesConfig,
    OpenFold3ConfidenceConfig,
    OpenFold3Config,
    OpenFold3DistogramConfig,
    OpenFold3ProcessorConfig,
    OpenFold3TemplateConfig,
    OpenFold3TemplateDistogramConfig,
    OpenFold3TrunkConfig,
)
from .model import (
    OpenFold3Input,
    OpenFold3Model,
    OpenFold3Output,
    OpenFold3SamplingOutput,
    OpenFold3StructureTarget,
    OpenFold3TemplateFeatures,
    OpenFold3TrunkOutput,
    openfold3_confidence_summary,
    openfold3_fraction_disordered,
    openfold3_has_clash,
    openfold3_pae_bin_centers,
    openfold3_predicted_tm_score,
    openfold3_ranking_score,
    openfold3_tm_adjusted_pae,
)
from .objective import OpenFold3Loss, openfold3_loss
from .pipeline import OpenFold3Pipeline
from .processor import OpenFold3Processor
from .training import TRAINING

__all__ = [
    "OpenFold3AtomFeaturesConfig",
    "OpenFold3ConfidenceConfig",
    "OpenFold3Config",
    "OpenFold3DistogramConfig",
    "OpenFold3Input",
    "OpenFold3Loss",
    "OpenFold3Model",
    "OpenFold3Output",
    "OpenFold3Pipeline",
    "OpenFold3Processor",
    "OpenFold3ProcessorConfig",
    "OpenFold3SamplingOutput",
    "OpenFold3StructureTarget",
    "OpenFold3TemplateConfig",
    "OpenFold3TemplateDistogramConfig",
    "OpenFold3TemplateFeatures",
    "OpenFold3TrunkConfig",
    "OpenFold3TrunkOutput",
    "openfold3_confidence_summary",
    "openfold3_fraction_disordered",
    "openfold3_has_clash",
    "openfold3_loss",
    "openfold3_pae_bin_centers",
    "openfold3_predicted_tm_score",
    "openfold3_ranking_score",
    "openfold3_tm_adjusted_pae",
]

MODELS.register(
    "openfold3",
    model=OpenFold3Model,
    processor=OpenFold3Processor,
    training=TRAINING,
)
PIPELINES.register("openfold3", pipeline=OpenFold3Pipeline, default=True)
