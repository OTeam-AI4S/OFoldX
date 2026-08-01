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

r"""MPNN Packer model package."""

from __future__ import annotations

from ...pipelines import PIPELINES
from ..registry import MODELS
from .config import MpnnPackerConfig, MpnnPackerProcessorConfig
from .model import (
    MpnnPackerFeatureEncoder,
    MpnnPackerInput,
    MpnnPackerModel,
    MpnnPackerOutput,
    MpnnPackerSamplingOutput,
    MpnnPackerStructureTarget,
)
from .objective import MpnnPackerLoss, mpnn_packer_loss
from .pipeline import MpnnPackerPipeline
from .processor import MpnnPackerProcessor
from .training import TRAINING

__all__ = [
    "MpnnPackerConfig",
    "MpnnPackerFeatureEncoder",
    "MpnnPackerInput",
    "MpnnPackerLoss",
    "MpnnPackerModel",
    "MpnnPackerOutput",
    "MpnnPackerPipeline",
    "MpnnPackerProcessor",
    "MpnnPackerProcessorConfig",
    "MpnnPackerSamplingOutput",
    "MpnnPackerStructureTarget",
    "mpnn_packer_loss",
]

MODELS.register(
    "mpnn_packer",
    model=MpnnPackerModel,
    processor=MpnnPackerProcessor,
    training=TRAINING,
)
PIPELINES.register("mpnn_packer", pipeline=MpnnPackerPipeline, default=True)
