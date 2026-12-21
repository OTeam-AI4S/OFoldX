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

r"""ESMFold v1 model package."""

from __future__ import annotations

from ...pipelines import PIPELINES
from ..registry import MODELS
from .config import (
    EsmFoldConfig,
    EsmFoldEsm2Config,
    EsmFoldFoldingTrunkConfig,
    EsmFoldProcessorConfig,
    EsmFoldStructureModuleConfig,
)
from .model import (
    EsmFoldInput,
    EsmFoldModel,
    EsmFoldOutput,
    EsmFoldStructureModuleOutput,
    EsmFoldStructureTarget,
    EsmFoldTrunkOutput,
)
from .objective import EsmFoldLoss, esmfold_loss
from .pipeline import EsmFoldPipeline
from .processor import (
    ESMFOLD_ATOM_NAMES,
    ESMFOLD_GATING,
    ESMFOLD_LAYOUT,
    EsmFoldProcessor,
)
from .training import TRAINING

__all__ = [
    "ESMFOLD_ATOM_NAMES",
    "ESMFOLD_GATING",
    "ESMFOLD_LAYOUT",
    "EsmFoldConfig",
    "EsmFoldEsm2Config",
    "EsmFoldFoldingTrunkConfig",
    "EsmFoldInput",
    "EsmFoldLoss",
    "EsmFoldModel",
    "EsmFoldOutput",
    "EsmFoldPipeline",
    "EsmFoldProcessor",
    "EsmFoldProcessorConfig",
    "EsmFoldStructureModuleConfig",
    "EsmFoldStructureModuleOutput",
    "EsmFoldStructureTarget",
    "EsmFoldTrunkOutput",
    "esmfold_loss",
]

MODELS.register(
    "esmfold",
    model=EsmFoldModel,
    processor=EsmFoldProcessor,
    training=TRAINING,
)
PIPELINES.register("esmfold", pipeline=EsmFoldPipeline, default=True)
