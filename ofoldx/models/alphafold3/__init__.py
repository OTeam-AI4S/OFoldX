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

r"""AlphaFold 3 model package."""

from __future__ import annotations

from ...pipelines import PIPELINES
from ..registry import MODELS
from .config import (
    AlphaFold3AtomFeaturesConfig,
    AlphaFold3ConfidenceConfig,
    AlphaFold3Config,
    AlphaFold3DistogramConfig,
    AlphaFold3ProcessorConfig,
    AlphaFold3TemplateConfig,
    AlphaFold3TemplateDistogramConfig,
    AlphaFold3TrunkConfig,
)
from .model import (
    AlphaFold3Input,
    AlphaFold3Model,
    AlphaFold3Output,
    AlphaFold3SamplingOutput,
    AlphaFold3StructureTarget,
    AlphaFold3TemplateFeatures,
    AlphaFold3TrunkOutput,
    alphafold3_confidence_summary,
    alphafold3_fraction_disordered,
    alphafold3_has_clash,
    alphafold3_pae_bin_centers,
    alphafold3_predicted_tm_score,
    alphafold3_ranking_score,
    alphafold3_tm_adjusted_pae,
)
from .objective import AlphaFold3Loss, alphafold3_loss
from .pipeline import AlphaFold3Pipeline
from .processor import AlphaFold3Processor
from .training import TRAINING

__all__ = [
    "AlphaFold3AtomFeaturesConfig",
    "AlphaFold3ConfidenceConfig",
    "AlphaFold3Config",
    "AlphaFold3DistogramConfig",
    "AlphaFold3Input",
    "AlphaFold3Loss",
    "AlphaFold3Model",
    "AlphaFold3Output",
    "AlphaFold3Pipeline",
    "AlphaFold3Processor",
    "AlphaFold3ProcessorConfig",
    "AlphaFold3SamplingOutput",
    "AlphaFold3StructureTarget",
    "AlphaFold3TemplateConfig",
    "AlphaFold3TemplateDistogramConfig",
    "AlphaFold3TemplateFeatures",
    "AlphaFold3TrunkConfig",
    "AlphaFold3TrunkOutput",
    "alphafold3_confidence_summary",
    "alphafold3_fraction_disordered",
    "alphafold3_has_clash",
    "alphafold3_loss",
    "alphafold3_pae_bin_centers",
    "alphafold3_predicted_tm_score",
    "alphafold3_ranking_score",
    "alphafold3_tm_adjusted_pae",
]

MODELS.register(
    "alphafold3",
    model=AlphaFold3Model,
    processor=AlphaFold3Processor,
    training=TRAINING,
)
PIPELINES.register("alphafold3", pipeline=AlphaFold3Pipeline, default=True)
