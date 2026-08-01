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


r"""Radial basis expansion."""

from __future__ import annotations

import math

import pytest
import torch

from ofoldx.functions.radial import uniform_radial_basis


class TestRadialBasis:
    @pytest.mark.parametrize("dtype", [torch.float64, torch.int64], ids=["float", "integer"])
    def test_fractional_centers(self, dtype: torch.dtype) -> None:
        distances = torch.tensor(1, dtype=dtype)
        features = uniform_radial_basis(distances, min_distance=0.5, num_basis=3, width=0.5)
        expected_dtype = torch.float64 if dtype == torch.float64 else torch.get_default_dtype()
        expected = torch.tensor([math.exp(-1), 1.0, math.exp(-1)], dtype=expected_dtype)
        torch.testing.assert_close(features, expected)
