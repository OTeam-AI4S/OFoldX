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

from __future__ import annotations

import pytest
import torch

from ofoldx.functions.mpnn import validate_decoding_ranks


class TestDecodingRanks:
    @pytest.mark.parametrize(
        ("ranks", "groups"),
        [
            ([[-5, 12, -5, 3]], [[2, 0, 2, 1]]),
            ([[8, 8, -2], [-3, 14, 14]], [[0, 0, 1], [2, 1, 1]]),
            ([[]], [[]]),
        ],
    )
    def test_valid_tied_groups(self, ranks: list[list[int]], groups: list[list[int]]) -> None:
        rank_tensor = torch.tensor(ranks, dtype=torch.long)
        validate_decoding_ranks(rank_tensor, torch.tensor(groups, dtype=torch.long))

    @pytest.mark.parametrize(
        ("ranks", "groups", "error", "message"),
        [
            ([[0, 1]], [[0]], ValueError, "wrong exact shape"),
            ([[0.0, 1.0]], [[0, 1]], TypeError, "dtype torch.long"),
            ([[0, 1]], [[0, 0]], AssertionError, "equal decoding ranks"),
            ([[4, 4]], [[0, 1]], AssertionError, "distinct decoding ranks"),
        ],
    )
    def test_invalid_ranks_rejected(self, ranks: list, groups: list, error: type[Exception], message: str) -> None:
        with pytest.raises(error, match=message):
            validate_decoding_ranks(torch.tensor(ranks), torch.tensor(groups))
