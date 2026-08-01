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

import pytest
from torch import nn

from ofoldx.modules.compilation import CompilationRegionOwner, HomogeneousBlockRegions


class TestCompilationRegions:
    def test_homogeneous_regions(self) -> None:
        class Owner(HomogeneousBlockRegions):
            def __init__(self, blocks: list[nn.Module]) -> None:
                self.blocks = nn.ModuleList(blocks)

        first, second = nn.Linear(2, 2), nn.Linear(2, 2)
        assert Owner([first, second]).local_compilation_region_groups() == ((first, second),)
        assert Owner([]).local_compilation_region_groups() == ()

    def test_base_owner_requires_override(self) -> None:
        with pytest.raises(NotImplementedError):
            CompilationRegionOwner().local_compilation_region_groups()
