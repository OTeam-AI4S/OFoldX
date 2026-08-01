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


r"""Module weight initialization."""

from __future__ import annotations

import torch
from torch import nn

from ofoldx.modules.init import lecun_normal_


class TestInitialization:
    def test_frozen_weight(self, device: str) -> None:
        layer = nn.Linear(3, 2, bias=False, device=device, dtype=torch.float64).requires_grad_(False)
        weight = layer.weight
        lecun_normal_(layer.weight, scale=0.0)
        assert not layer.weight.requires_grad
        torch.testing.assert_close(weight, torch.zeros_like(layer.weight))
