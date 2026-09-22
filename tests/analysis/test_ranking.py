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

r"""Behavior of filtering and ranking candidate scores."""

import pytest

from ofoldx.analysis import CandidateFilter, candidate_filter_results, rank_candidates


class TestRanking:
    def test_interval_filters(self):
        filters = (CandidateFilter("value", 2, False), CandidateFilter("value", 4, True))
        rows = [{"value": value} for value in (1, 2, 5)]
        named = [candidate_filter_results(row, filters)["pass_value_filter"] for row in rows]
        ranking = rank_candidates(rows, filters=filters, metric_weights={"value": 1}, tie_breaker="value")

        assert named == [False, True, False]
        assert ranking.filters_passed.tolist() == [1, 2, 1]
        assert ranking.passes_all_filters.tolist() == named
        assert ranking.order == (1, 2, 0)

    def test_empty_candidates(self):
        ranking = rank_candidates([], filters=(), metric_weights={"value": 1}, tie_breaker="value")

        assert ranking.order == ()
        assert ranking.rank.tolist() == []

    def test_weights_and_nan(self):
        with pytest.raises(ValueError):
            rank_candidates([{"v": 1.0}], filters=(), metric_weights={}, tie_breaker="v")
        with pytest.raises(ValueError):
            rank_candidates([{"v": 1.0}], filters=(), metric_weights={"v": 0.0}, tie_breaker="v")
        rows = [{"v": float("nan")}, {"v": 2.0}, {"v": float("nan")}]
        ranking = rank_candidates(rows, filters=(), metric_weights={"v": 1.0}, tie_breaker="v")
        assert ranking.order == (1, 0, 2)
