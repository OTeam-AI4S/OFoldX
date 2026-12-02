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

r"""Shared geometric and molecular fixtures for metrics tests."""

from __future__ import annotations

import math

import pytest
import torch
from torch import Tensor


@pytest.fixture
def rigid_transform() -> tuple[Tensor, Tensor]:
    angle = math.radians(37.0)
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    rotation = torch.tensor(
        [[cos_a, -sin_a, 0.0], [sin_a, cos_a, 0.0], [0.0, 0.0, 1.0]],
        dtype=torch.float64,
    )
    translation = torch.tensor([4.5, -2.0, 7.25], dtype=torch.float64)
    return rotation, translation


@pytest.fixture
def helix_trace() -> Tensor:
    steps = torch.arange(24, dtype=torch.float64)
    theta = steps * (2.0 * math.pi / 3.6)
    return torch.stack((2.3 * torch.cos(theta), 2.3 * torch.sin(theta), 1.5 * steps), dim=-1)
