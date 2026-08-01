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

from ofoldx.modules.embedding.radial import GaussianRadialBasis, GaussianSmearing


class TestGaussianSmearing:
    def test_shape_range_and_nonpersistent_buffer(self) -> None:
        module = GaussianSmearing(start=0.0, stop=5.0, num_gaussians=6)
        assert "offset" not in module.state_dict()
        distances = torch.tensor([0.0, 1.0, 5.0])
        output = module(distances)
        assert output.shape == (3, 6)
        assert torch.isfinite(output).all()


class TestGaussianRadialBasis:
    def test_shape_dtype_and_meta_construction(self) -> None:
        module = GaussianRadialBasis(num_bins=5, lower_bound=2.0, upper_bound=22.0)
        assert "centers" not in module.state_dict()
        distances = torch.tensor([2.0, 12.0, 22.0], dtype=torch.float64)
        output = module(distances)
        assert output.shape == (3, 5) and output.dtype == torch.float64
        with torch.device("meta"):
            meta = GaussianRadialBasis(num_bins=5, lower_bound=2.0, upper_bound=22.0)
        assert meta.centers.device.type == "cpu"
