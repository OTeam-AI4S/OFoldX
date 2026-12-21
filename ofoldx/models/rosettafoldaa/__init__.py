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

r"""RoseTTAFold All-Atom model package."""

from __future__ import annotations

from ...pipelines import PIPELINES
from ..registry import MODELS
from .config import (
    TEMPLATE_TORSION_CHANNELS,
    RosettaFoldAAConfig,
    RosettaFoldAALoaderConfig,
    RosettaFoldAAProcessorConfig,
    RosettaFoldAASe3Config,
    clustered_msa_feature_size,
    extra_msa_feature_size,
    template_1d_feature_size,
    template_2d_feature_size,
    template_torsion_feature_size,
)
from .model import (
    RosettaFoldAAInput,
    RosettaFoldAAModel,
    RosettaFoldAAOutput,
    RosettaFoldAAStructureTarget,
)
from .objective import RosettaFoldAALoss, rosettafoldaa_loss
from .pipeline import RosettaFoldAAPipeline
from .processor import (
    ROSETTAFOLD_AA_GATING,
    ROSETTAFOLD_AA_LAYOUT,
    ROSETTAFOLD_AA_RESIDUE_SLOTS,
    RosettaFoldAAProcessor,
)
from .training import TRAINING

__all__ = [
    "ROSETTAFOLD_AA_GATING",
    "ROSETTAFOLD_AA_LAYOUT",
    "ROSETTAFOLD_AA_RESIDUE_SLOTS",
    "RosettaFoldAAConfig",
    "RosettaFoldAAInput",
    "RosettaFoldAALoaderConfig",
    "RosettaFoldAALoss",
    "RosettaFoldAAModel",
    "RosettaFoldAAOutput",
    "RosettaFoldAAPipeline",
    "RosettaFoldAAProcessor",
    "RosettaFoldAAProcessorConfig",
    "RosettaFoldAASe3Config",
    "RosettaFoldAAStructureTarget",
    "TEMPLATE_TORSION_CHANNELS",
    "TRAINING",
    "clustered_msa_feature_size",
    "extra_msa_feature_size",
    "rosettafoldaa_loss",
    "template_1d_feature_size",
    "template_2d_feature_size",
    "template_torsion_feature_size",
]

MODELS.register(
    "rosettafoldaa",
    model=RosettaFoldAAModel,
    processor=RosettaFoldAAProcessor,
    training=TRAINING,
)
PIPELINES.register("rosettafoldaa", pipeline=RosettaFoldAAPipeline, default=True)
