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

from ofoldx.modules.se3.fiber import Fiber


class TestFiber:
    def test_degrees_channels_and_missing_degree(self) -> None:
        fiber = Fiber({1: 3, 0: 2, 2: 1})
        assert list(fiber) == [2, 0, 1]
        assert fiber.degrees == [0, 1, 2]
        assert fiber.channels == [2, 3, 1]
        assert fiber.num_features == 2 + 3 * 3 + 1 * 5
        assert fiber[3] == 0

    def test_factories_and_addition(self) -> None:
        assert Fiber.create(3, 4) == Fiber({0: 4, 1: 4, 2: 4})
        assert Fiber.scalar_vector(5, 2) == Fiber({0: 5, 1: 2})
        assert Fiber.scalar_vector(5, 0) == Fiber({0: 5})
        total = Fiber({0: 2, 1: 3}) + Fiber({0: 4, 1: 1})
        assert total[0] == 6 and total[1] == 4
