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

r"""RoseTTAFold2NA model package."""

from __future__ import annotations

from ...pipelines import PIPELINES
from ..registry import MODELS
from .config import (
    TEMPLATE_TORSION_CHANNELS,
    RosettaFoldNAConfig,
    RosettaFoldNALoaderConfig,
    RosettaFoldNAProcessorConfig,
    RosettaFoldNASe3Config,
    clustered_msa_feature_size,
    extra_msa_feature_size,
    template_1d_feature_size,
    template_2d_feature_size,
    template_torsion_feature_size,
)
from .model import (
    RosettaFoldNAInput,
    RosettaFoldNAModel,
    RosettaFoldNAOutput,
    RosettaFoldNAStructureTarget,
)
from .pipeline import RosettaFoldNAPipeline
from .processor import (
    ROSETTAFOLD_NA_GATING,
    ROSETTAFOLD_NA_LAYOUT,
    ROSETTAFOLD_NA_RESIDUE_SLOTS,
    RosettaFoldNAProcessor,
)
from .training import TRAINING

__all__ = [
    "ROSETTAFOLD_NA_GATING",
    "ROSETTAFOLD_NA_LAYOUT",
    "ROSETTAFOLD_NA_RESIDUE_SLOTS",
    "RosettaFoldNAConfig",
    "RosettaFoldNAInput",
    "RosettaFoldNALoaderConfig",
    "RosettaFoldNAModel",
    "RosettaFoldNAOutput",
    "RosettaFoldNAPipeline",
    "RosettaFoldNAProcessor",
    "RosettaFoldNAProcessorConfig",
    "RosettaFoldNASe3Config",
    "RosettaFoldNAStructureTarget",
    "TEMPLATE_TORSION_CHANNELS",
    "TRAINING",
    "clustered_msa_feature_size",
    "extra_msa_feature_size",
    "template_1d_feature_size",
    "template_2d_feature_size",
    "template_torsion_feature_size",
]

MODELS.register(
    "rosettafoldna",
    model=RosettaFoldNAModel,
    processor=RosettaFoldNAProcessor,
    training=TRAINING,
)
PIPELINES.register(
    "rosettafoldna",
    pipeline=RosettaFoldNAPipeline,
    model_architecture=RosettaFoldNAPipeline.model_architecture,
)
