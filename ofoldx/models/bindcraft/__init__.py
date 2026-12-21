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

r"""BindCraft composite binder-design workflow package."""

from __future__ import annotations

from ...pipelines import PIPELINES
from .config import (
    BindCraftAdvancedConfig,
    BindCraftAf2Config,
    BindCraftConfig,
    BindCraftFilterConfig,
    BindCraftFilterThresholdConfig,
    BindCraftInterfaceAaFilterConfig,
    BindCraftMpnnConfig,
    BindCraftStageConfig,
    BindCraftTargetConfig,
)
from .pipeline import (
    BindCraftDesignCandidate,
    BindCraftDesignResult,
    BindCraftForwardOutput,
    BindCraftObjective,
    BindCraftPipeline,
    BindCraftPipelineInput,
    BindCraftSequenceCandidate,
    BindCraftTrajectory,
    BindCraftTrajectoryStep,
    TargetChain,
    check_filters,
    from_binder,
    to_binder,
    validate_design_sequence,
)

__all__ = [
    "BindCraftAdvancedConfig",
    "BindCraftAf2Config",
    "BindCraftConfig",
    "BindCraftDesignCandidate",
    "BindCraftDesignResult",
    "BindCraftFilterConfig",
    "BindCraftFilterThresholdConfig",
    "BindCraftForwardOutput",
    "BindCraftInterfaceAaFilterConfig",
    "BindCraftMpnnConfig",
    "BindCraftObjective",
    "BindCraftPipeline",
    "BindCraftPipelineInput",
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

PIPELINES.register("bindcraft", pipeline=BindCraftPipeline)
