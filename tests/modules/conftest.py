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
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

# For additional terms and clarifications, please refer to our License FAQ at:
# <https://ofoldx.valtech.ai/about/license-faq/>.

from __future__ import annotations

from collections.abc import Callable

import chanfig
import pytest
import torch
from torch import nn

from ofoldx.models.base import Model


@pytest.fixture
def enable_checkpointing() -> Callable[[nn.Module], None]:
    def enable(module: nn.Module) -> None:
        model = Model(chanfig.Config())
        model.add_module("layer", module)
        model.gradient_checkpointing_enable()

    return enable


@pytest.fixture
def guidance_coordinates() -> torch.Tensor:
    return torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [2.0, 1.4, 0.0],
            [3.5, 1.4, 0.2],
            [0.0, 0.0, 4.0],
            [1.5, 0.0, 4.0],
            [2.0, 1.4, 4.0],
            [3.5, 1.4, 4.2],
        ],
        dtype=torch.float64,
    )
