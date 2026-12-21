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

r"""RoseTTAFold2 model package."""

from __future__ import annotations

from ...pipelines import PIPELINES
from ..registry import MODELS
from .config import (
    TEMPLATE_TORSION_CHANNELS,
    RosettaFold2Config,
    RosettaFold2LoaderConfig,
    RosettaFold2ProcessorConfig,
    RosettaFold2Se3Config,
    clustered_msa_feature_size,
    extra_msa_feature_size,
    template_1d_feature_size,
    template_2d_feature_size,
    template_torsion_feature_size,
)
from .model import (
    RosettaFold2Input,
    RosettaFold2Model,
    RosettaFold2Output,
    RosettaFold2StructureTarget,
)
from .objective import RosettaFold2Loss, rosettafold2_loss
from .pipeline import RosettaFold2Pipeline
from .processor import (
    ROSETTAFOLD2_GATING,
    ROSETTAFOLD2_LAYOUT,
    ROSETTAFOLD2_RESIDUE_SLOTS,
    RosettaFold2Processor,
)
from .training import TRAINING

__all__ = [
    "ROSETTAFOLD2_GATING",
    "ROSETTAFOLD2_LAYOUT",
    "ROSETTAFOLD2_RESIDUE_SLOTS",
    "RosettaFold2Config",
    "RosettaFold2Input",
    "RosettaFold2LoaderConfig",
    "RosettaFold2Loss",
    "RosettaFold2Model",
    "RosettaFold2Output",
    "RosettaFold2Pipeline",
    "RosettaFold2Processor",
    "RosettaFold2ProcessorConfig",
    "RosettaFold2Se3Config",
    "RosettaFold2StructureTarget",
    "TEMPLATE_TORSION_CHANNELS",
    "TRAINING",
    "clustered_msa_feature_size",
    "extra_msa_feature_size",
    "rosettafold2_loss",
    "template_1d_feature_size",
    "template_2d_feature_size",
    "template_torsion_feature_size",
]

MODELS.register(
    "rosettafold2",
    model=RosettaFold2Model,
    processor=RosettaFold2Processor,
    training=TRAINING,
)
PIPELINES.register("rosettafold2", pipeline=RosettaFold2Pipeline, default=True)
