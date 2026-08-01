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

r"""All-atom template distance and orientation encoding."""

from __future__ import annotations

import math

import pytest
import torch

from ofoldx.functions.kinematics.allatom import (
    distogram_bins,
    pair_geometry,
    pair_geometry_bins,
    template_pair_features,
)


class TestPairGeometry:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_distance_boundaries(self, dtype: torch.dtype) -> None:
        edges = torch.tensor([1.1, 4.0, 20.0], dtype=dtype)
        above = torch.nextafter(edges, torch.full_like(edges, math.inf))
        values = torch.cat((edges, above, edges.new_tensor([math.nan])))
        torch.testing.assert_close(distogram_bins(values), torch.tensor([0, 29, 59, 1, 30, 60, 60]))

    def test_masked_labels(self) -> None:
        angles = torch.deg2rad(torch.tensor([-175.0, 5.0, 85.0], dtype=torch.float64))
        geometry = torch.cat((angles.new_tensor([4.0]), angles)).expand(2, 4)
        labels = pair_geometry_bins(geometry, pair_mask=torch.tensor([True, False]))
        torch.testing.assert_close(labels, torch.tensor([[29, 0, 18, 8], [60, 36, 36, 18]]))

    def test_template_cutoff(self) -> None:
        coordinates = torch.eye(3, dtype=torch.float64).expand(1, 2, 3, 3).clone()
        coordinates[:, 1, :, 0] += 20
        geometry = pair_geometry(coordinates)
        torch.testing.assert_close(geometry[..., 0], torch.full_like(geometry[..., 0], 999.9))
        mask = torch.tensor([[[[False, True], [True, False]]]])
        features = template_pair_features(coordinates.unsqueeze(1), mask)
        expected = coordinates.new_zeros(68)
        expected[60] = 1
        expected[64:] = 1
        torch.testing.assert_close(features, mask[..., None] * expected)
