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

r"""DiffDock-L model package."""

from __future__ import annotations

from ...pipelines import PIPELINES
from ..registry import MODELS
from .config import (
    DiffDockAtomFeaturesConfig,
    DiffDockConfidenceConfig,
    DiffDockConfig,
    DiffDockInferenceConfig,
    DiffDockProcessorConfig,
    DiffDockScoreConfig,
)
from .model import (
    DiffDockConfidenceOutput,
    DiffDockInput,
    DiffDockModel,
    DiffDockOutput,
    DiffDockSamplingOutput,
    DiffDockStructureTarget,
    DiffDockTrainingOutput,
)
from .pipeline import DiffDockPipeline
from .processor import DIFFDOCK_LAYOUT, DiffDockProcessor
from .training import TRAINING

__all__ = [
    "DIFFDOCK_LAYOUT",
    "TRAINING",
    "DiffDockAtomFeaturesConfig",
    "DiffDockConfidenceConfig",
    "DiffDockConfidenceOutput",
    "DiffDockConfig",
    "DiffDockInferenceConfig",
    "DiffDockInput",
    "DiffDockModel",
    "DiffDockOutput",
    "DiffDockPipeline",
    "DiffDockProcessor",
    "DiffDockProcessorConfig",
    "DiffDockSamplingOutput",
    "DiffDockScoreConfig",
    "DiffDockStructureTarget",
    "DiffDockTrainingOutput",
]

MODELS.register(
    "diffdock",
    model=DiffDockModel,
    processor=DiffDockProcessor,
    training=TRAINING,
)
PIPELINES.register(
    "diffdock",
    pipeline=DiffDockPipeline,
    model_architecture=DiffDockPipeline.model_architecture,
)
