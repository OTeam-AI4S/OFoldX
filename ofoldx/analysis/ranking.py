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

r"""
Generic candidate filtering and ranking primitives.

This module contains named-metric filter and worst-rank operations shared by
real model families. It does not own metric computation, diversity reduction,
or protocol selection.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

AnalysisValue: TypeAlias = float | int | bool | str


@dataclass(frozen=True)
class CandidateFilter:
    r"""
    One explicit candidate filter.

    Attributes:
        feature: Named scalar candidate score.
        threshold: Inclusive threshold.
        lower_is_better: Whether values at or below the threshold pass.
    """

    feature: str
    threshold: float
    lower_is_better: bool

    def passes(self, value: AnalysisValue) -> bool:
        r"""Return whether the measured value meets the inclusive threshold."""
        return float(value) <= self.threshold if self.lower_is_better else float(value) >= self.threshold


@dataclass(frozen=True)
class CandidateRanking:
    r"""
    Stable ranking values aligned to input candidates.

    Attributes:
        order: Zero-based input indices in best-first order.
        rank: One-based final rank for every input row.
        quality: Shared rank-derived quality for every input row.
        filters_passed: Number of individual filters passed by every row.
        passes_all_filters: Whether every filter passed for every row.
    """

    order: tuple[int, ...]
    rank: NDArray[np.int64]
    quality: NDArray[np.float64]
    filters_passed: NDArray[np.int64]
    passes_all_filters: NDArray[np.bool_]


def candidate_filter_results(
    row: Mapping[str, AnalysisValue],
    filters: Sequence[CandidateFilter],
) -> dict[str, bool]:
    r"""Return whether all filters on each named feature pass for one candidate."""
    results: dict[str, bool] = {}
    for candidate_filter in filters:
        name = f"pass_{candidate_filter.feature}_filter"
        results[name] = candidate_filter.passes(row[candidate_filter.feature]) and results.get(name, True)
    return results


def rank_candidates(
    rows: Sequence[Mapping[str, AnalysisValue]],
    *,
    filters: Sequence[CandidateFilter],
    metric_weights: Mapping[str, float],
    tie_breaker: str,
) -> CandidateRanking:
    r"""
    Filter and rank candidates with the shared worst-rank rule.

    Every metric is min-ranked descending on
    ``(number of individual filters passed, metric value)`` and divided by its
    inverse-importance weight.  The worst scaled metric rank determines a dense
    rank group; ``tie_breaker`` then produces the stable final order.
    """
    if not metric_weights or any(not np.isfinite(w) or w <= 0 for w in metric_weights.values()):
        raise ValueError("metric_weights must be non-empty with positive finite weights")
    if not rows:
        empty_int = np.zeros(0, dtype=np.int64)
        return CandidateRanking((), empty_int, np.zeros(0, dtype=np.float64), empty_int, np.zeros(0, dtype=bool))
    filters_passed = np.array(
        [sum(candidate_filter.passes(row[candidate_filter.feature]) for candidate_filter in filters) for row in rows],
        dtype=np.int64,
    )
    passes_all_filters = filters_passed == len(filters)

    scaled_ranks: list[NDArray] = []
    for metric, inverse_importance in metric_weights.items():
        values = np.array([float(row[metric]) for row in rows], dtype=np.float64)
        metric_rank = _minimum_descending_rank(filters_passed, values)
        scaled_ranks.append(metric_rank / inverse_importance)
    worst_rank = np.max(np.stack(scaled_ranks), axis=0)
    dense_rank = np.searchsorted(np.unique(np.sort(worst_rank)), worst_rank) + 1
    raw_tie = np.array([float(row[tie_breaker]) for row in rows], dtype=np.float64)
    tie_key = np.where(np.isnan(raw_tie), -np.inf, raw_tie)
    order = tuple(
        sorted(
            range(len(rows)), key=lambda index: (dense_rank[index], np.isnan(raw_tie[index]), -tie_key[index], index)
        )
    )

    final_rank = np.empty(len(rows), dtype=np.int64)
    for index, row_index in enumerate(order, start=1):
        final_rank[row_index] = index
    if len(rows) == 1:
        quality = np.ones(1, dtype=np.float64)
    else:
        quality = 1.0 - (final_rank - 1) / (len(rows) - 1)
    return CandidateRanking(order, final_rank, quality, filters_passed, passes_all_filters)


def _minimum_descending_rank(primary: NDArray, secondary: NDArray) -> NDArray[np.int64]:
    missing = np.isnan(secondary)
    clean = np.where(missing, -np.inf, secondary)
    order = sorted(range(len(primary)), key=lambda index: (-primary[index], bool(missing[index]), -clean[index], index))
    rank = np.empty(len(primary), dtype=np.int64)
    previous: tuple[object, object, object] | None = None
    current_rank = 0
    for position, index in enumerate(order, start=1):
        key = (primary[index], bool(missing[index]), clean[index])
        if key != previous:
            current_rank = position
            previous = key
        rank[index] = current_rank
    return rank
