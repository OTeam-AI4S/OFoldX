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

r"""Template and training labels in the 44-channel nucleic convention."""

from __future__ import annotations

import torch

from ofoldx.functions.kinematics.nucleic import pair_geometry_bins, template_pair_features


class TestPairGeometry:
    def test_label_rounding(self) -> None:
        angles = torch.deg2rad(torch.tensor([-175.0, 5.0, 85.0], dtype=torch.float64))
        geometry = torch.cat((angles.new_tensor([3.0]), angles)).expand(2, 4)
        labels = pair_geometry_bins(geometry, pair_mask=torch.tensor([True, False]))
        torch.testing.assert_close(labels, torch.tensor([[2, 0, 18, 8], [36, 36, 36, 18]]))

    def test_template_channels(self) -> None:
        coordinates = torch.eye(3, dtype=torch.float64).expand(1, 1, 2, 3, 3).clone()
        coordinates[:, :, 1] += torch.tensor([2.75, 0.0, 0.0])
        mask = torch.tensor([[[[True, True], [False, True]]]])
        features = template_pair_features(coordinates, mask)
        expected = torch.tensor([[[[36, 1], [0, 36]]]])
        torch.testing.assert_close(features[..., :37].argmax(-1), expected)
        torch.testing.assert_close(features[..., 43], mask.double())
        torch.testing.assert_close(features[~mask], coordinates.new_zeros((1, 44)))
