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

r"""Diffusion components, denoising contracts and sampling loops."""

from __future__ import annotations

from .conditioning import PairwiseConditioning, SingleConditioning, condition_pair
from .edm import EdmPreconditioner
from .embedding import GaussianFourierProjection, get_timestep_embedding
from .sampling import (
    CoordinateDenoiseContext,
    CoordinateEdmSampler,
    HeunCoordinateEdmSampler,
    UnaugmentedCoordinateEdmSampler,
    denoise_coordinates,
)
from .schedule import EdmScheduler, inference_time_schedule, noise_level_from_time, sigmoid, sigmoid_schedule
from .types import CoordinateDenoiseFn, CoordinateDenoisingInput, CoordinateDenoisingOutput, StepDenoiseFn

__all__ = [
    "CoordinateDenoiseContext",
    "CoordinateDenoiseFn",
    "CoordinateDenoisingInput",
    "CoordinateDenoisingOutput",
    "CoordinateEdmSampler",
    "EdmPreconditioner",
    "EdmScheduler",
    "GaussianFourierProjection",
    "HeunCoordinateEdmSampler",
    "PairwiseConditioning",
    "SingleConditioning",
    "StepDenoiseFn",
    "UnaugmentedCoordinateEdmSampler",
    "condition_pair",
    "denoise_coordinates",
    "get_timestep_embedding",
    "inference_time_schedule",
    "noise_level_from_time",
    "sigmoid",
    "sigmoid_schedule",
]
