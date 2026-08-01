# OFoldX
# Copyright (C) 2026-Present  Valhalla Technology

# This file is part of OFoldX.

# OFoldX is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

# OFoldX is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.

# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

# For additional terms and clarifications, please refer to our License FAQ at:
# <https://ofoldx.valtech.ai/about/license-faq/>.

from __future__ import annotations

import torch

from ofoldx.modules.diffusion.types import CoordinateDenoisingOutput


class TestCoordinateDenoisingOutput:
    def test_tensor_fields_round_trip(self) -> None:
        coordinates = torch.zeros(1, 2, 3, 3)
        augmented = torch.ones(1, 2, 3, 3)
        noise = torch.zeros(1, 2)
        output = CoordinateDenoisingOutput(
            coordinates=coordinates,
            augmented_target_coordinates=augmented,
            noise_level=noise,
        )
        torch.testing.assert_close(output["coordinates"], coordinates)
        torch.testing.assert_close(output["augmented_target_coordinates"], augmented)
        torch.testing.assert_close(output["noise_level"], noise)
