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

r"""BindCraft model package."""

from __future__ import annotations

from ...pipelines import PIPELINES
from ..registry import MODELS
from .config import (
    BindCraftAdvancedConfig,
    BindCraftAf2Config,
    BindCraftConfig,
    BindCraftFilterConfig,
    BindCraftFilterThresholdConfig,
    BindCraftInterfaceAaFilterConfig,
    BindCraftMpnnConfig,
    BindCraftProcessorConfig,
    BindCraftStageConfig,
    BindCraftTargetConfig,
)
from .model import (
    BindCraftInput,
    BindCraftModel,
    BindCraftObjective,
    BindCraftOutput,
)
from .pipeline import (
    BindCraftDesignCandidate,
    BindCraftDesignResult,
    BindCraftForwardOutput,
    BindCraftPipeline,
    BindCraftSequenceCandidate,
    BindCraftTrajectory,
    BindCraftTrajectoryStep,
    check_filters,
    validate_design_sequence,
)
from .processor import (
    BINDCRAFT_GATING,
    BINDCRAFT_LAYOUT,
    BindCraftProcessor,
    TargetChain,
    from_binder,
    to_binder,
)

__all__ = [
    "BINDCRAFT_GATING",
    "BINDCRAFT_LAYOUT",
    "BindCraftAdvancedConfig",
    "BindCraftAf2Config",
    "BindCraftConfig",
    "BindCraftDesignCandidate",
    "BindCraftDesignResult",
    "BindCraftFilterConfig",
    "BindCraftFilterThresholdConfig",
    "BindCraftForwardOutput",
    "BindCraftInput",
    "BindCraftInterfaceAaFilterConfig",
    "BindCraftModel",
    "BindCraftMpnnConfig",
    "BindCraftObjective",
    "BindCraftOutput",
    "BindCraftPipeline",
    "BindCraftProcessor",
    "BindCraftProcessorConfig",
    "BindCraftSequenceCandidate",
    "BindCraftStageConfig",
    "BindCraftTargetConfig",
    "BindCraftTrajectory",
    "BindCraftTrajectoryStep",
    "TargetChain",
    "check_filters",
    "from_binder",
    "to_binder",
    "validate_design_sequence",
]

MODELS.register(
    "bindcraft",
    model=BindCraftModel,
    processor=BindCraftProcessor,
)
PIPELINES.register(
    "bindcraft",
    pipeline=BindCraftPipeline,
    model_architecture=BindCraftPipeline.model_architecture,
)
