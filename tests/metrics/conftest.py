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

from collections.abc import Callable

import pytest
import torch
from torch import Tensor


@pytest.fixture(params=[False, True], ids=["fp32", "bf16-autocast"])
def autocast_cpu(request: pytest.FixtureRequest) -> bool:
    return request.param


@pytest.fixture
def rigid_motion() -> Callable[[Tensor], Tensor]:
    def move(coordinates: Tensor) -> Tensor:
        rotation = coordinates.new_tensor([[0.36, -0.8, 0.48], [0.48, 0.6, 0.64], [-0.8, 0.0, 0.6]])
        return coordinates @ rotation + coordinates.new_tensor([320.0, -180.0, 94.0])

    return move


@pytest.fixture
def reference_rmsd() -> Callable[[Tensor, Tensor, Tensor, Tensor], Tensor]:
    def measure(ref_fit: Tensor, pred_fit: Tensor, ref_measure: Tensor, pred_measure: Tensor) -> Tensor:
        target, source = ref_fit.double(), pred_fit.double()
        source_mean, target_mean = source.mean(dim=0), target.mean(dim=0)
        covariance = (source - source_mean).T @ (target - target_mean)
        left, _, right = torch.linalg.svd(covariance)
        orientation = torch.linalg.det(left @ right)
        rotation = (
            left
            @ torch.diag(torch.stack((torch.ones_like(orientation), torch.ones_like(orientation), orientation)))
            @ right
        )
        fitted = (pred_measure.double() - source_mean) @ rotation + target_mean
        return ((fitted - ref_measure.double()).square().sum(dim=-1).mean()).sqrt()

    return measure


@pytest.fixture
def paired_coordinates() -> Tensor:
    return torch.tensor([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 2], [1, 0, 2], [0, 1, 2]])
