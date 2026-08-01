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

r"""Protein distance and orientation class boundaries."""

from __future__ import annotations

import math

import torch

from ofoldx.functions.kinematics.protein import pair_geometry_bins


class TestPairGeometry:
    def test_inclusive_boundaries(self) -> None:
        geometry = torch.tensor(
            [[3.0, -math.pi, math.pi, math.pi], [20.0, math.pi, -math.pi, 0.0], [20.1, 0.0, 0.0, 0.0]],
            dtype=torch.float64,
        )
        expected = torch.tensor([[1, 0, 35, 17], [35, 35, 0, 0], [36, 36, 36, 18]], dtype=torch.uint8)
        torch.testing.assert_close(pair_geometry_bins(geometry), expected)
