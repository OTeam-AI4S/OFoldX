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

r"""Behavior of ofoldx.analysis.diversity."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from ofoldx.analysis.diversity import (
    DiversityMetrics,
    DiversitySample,
    analyze_diversity,
    greedy_diversity_selection,
    structure_vendi_scores,
)
from ofoldx.metrics import structure_tm_scores


def _helix(length: int) -> np.ndarray:
    positions = np.arange(length)
    angle = positions * (2 * np.pi / 3.6)
    return np.column_stack((2.3 * np.cos(angle), 2.3 * np.sin(angle), 1.5 * positions))


@pytest.fixture
def perfect_metrics() -> DiversityMetrics:
    return DiversityMetrics(
        rmsd=0.0,
        design_rmsd=0.0,
        target_aligned_design_rmsd=0.0,
        lddt_intra_design=1.0,
        bb_rmsd=0.0,
        bb_design_rmsd=0.0,
        bb_target_aligned_design_rmsd=0.0,
        bb_lddt_intra_design=1.0,
        design_iptm=1.0,
        min_interaction_pae=0.0,
    )


class TestStructureVendi:
    def test_fixed_vs_homology(self) -> None:
        long = _helix(23)
        scores = structure_vendi_scores((long[:17], long))
        assert scores.vendi_tm_fixed == pytest.approx(2.0)
        assert scores.vendi_tm_align == pytest.approx(1.0)

    @pytest.mark.parametrize(("size", "seed", "missing"), [(30, 96, False), (16, 20, True)], ids=["both", "one"])
    def test_pair_order(self, size, seed, missing) -> None:
        rng = np.random.default_rng(seed)
        first = rng.integers(-3, 4, size=(size, 3)).cumsum(axis=0)
        second = np.roll(first, size // 2, axis=0)
        second[: size // 2] += rng.integers(-1, 2, size=(size // 2, 3))
        if missing:
            first, second = (np.vstack((trace, [np.nan] * 3)) for trace in (first, second))

        pairs = ((first, second), (second, first))
        scores = [structure_tm_scores(*pair, normalize_observations=True).homology_aligned for pair in pairs]
        similarity = max(score for score in scores if np.isfinite(score))
        eigenvalues = (1 + np.array([-similarity, similarity])) / 2
        expected = np.exp(-np.sum(eigenvalues * np.log(eigenvalues)))
        for pair in pairs:
            assert structure_vendi_scores(pair).vendi_tm_align == pytest.approx(expected)

    @pytest.mark.parametrize("copies", [2, 4])
    def test_shared_missing_positions(self, copies: int) -> None:
        trace = _helix(40)
        trace[20:] = np.nan
        equivalent = trace @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]) + [5, 7, -2]

        scores = structure_vendi_scores((trace, *(equivalent.copy() for _ in range(copies - 1))))
        assert scores.vendi_tm_fixed == pytest.approx(1.0)
        assert scores.vendi_tm_align == pytest.approx(1.0)

    def test_unavailable_pairs(self, perfect_metrics: DiversityMetrics) -> None:
        trace = _helix(17)
        unobserved = np.full_like(trace, np.nan)
        excluded = replace(perfect_metrics, rmsd=3.0)

        scores = structure_vendi_scores((trace, trace, unobserved), (perfect_metrics, perfect_metrics, excluded))
        assert np.isnan(scores.vendi_tm_fixed)
        assert np.isnan(scores.vendi_tm_align)
        assert scores.all_atom is not None
        assert scores.all_atom.rmsd_below_2_5 == pytest.approx(1.0)

        first, second = trace.copy(), trace.copy()
        first[:8] = np.nan
        second[8:] = np.nan
        assert np.isnan(structure_vendi_scores((first, second)).vendi_tm_fixed)

    def test_conditioned_filtering(self, perfect_metrics: DiversityMetrics) -> None:
        positions = np.arange(17)
        helix = _helix(17)
        extended = np.column_stack((2.3 * np.cos(3 * positions), 2.3 * np.sin(3 * positions), 3.5 * positions))
        combined = np.concatenate((helix, extended + [0, 0, 80]))
        excluded = replace(perfect_metrics, rmsd=3.0)
        expected = structure_vendi_scores((helix, extended)).vendi_tm_align

        scores = structure_vendi_scores((helix, extended, combined), (perfect_metrics, perfect_metrics, excluded))
        assert scores.all_atom is not None
        assert scores.all_atom.rmsd_below_2_5 == pytest.approx(expected)


class TestAnalyzeDiversity:
    def test_sparse_refolded_exclusion(self, perfect_metrics: DiversityMetrics) -> None:
        trace = _helix(17)
        sparse = np.full_like(trace, np.nan)
        sparse[:2] = trace[:2]

        aggregate = analyze_diversity(
            (
                DiversitySample("first", "A" * 17, trace, trace, perfect_metrics),
                DiversitySample("second", "A" * 17, trace, sparse, perfect_metrics),
            )
        )
        assert aggregate.original.num_structures == 2
        assert aggregate.refolded.num_structures == 1
        assert aggregate.refolded.structure.vendi_tm_align == pytest.approx(1.0)


class TestGreedySelection:
    @pytest.mark.parametrize(
        ("sequences", "quality", "budget", "buckets", "expected"),
        [
            (("A", "AA", "AAA", "AAAA", "AAAAA"), (1.0, 0.9, 0.8, 0.7, 0.6), 2, ((1, 3, 1), (3, 5, 1)), (0, 2)),
            (("A", "AA", "AAA", "AAAA", "AAAAA"), (1.0, 0.9, 0.8, 0.7, 0.6), 9, ((1, 3, 1), (3, 5, 1)), (0, 2, 4)),
            (("AA", "AAA", "AAAAAA"), (1.0, 0.9, 0.8), 1, ((2, 3, 0), (3, 4, 1)), (1,)),
            (("AA", "AAA", "AAAAAA"), (1.0, 0.9, 0.8), 5, ((2, 3, 0), (3, 4, 1)), (1, 2)),
            (("AA", "AAA"), (1.0, 0.5), 0, (), ()),
            (("AA", "AAA"), (1.0, 0.5), 5, ((1, 8, 0),), ()),
            (("A", "AA", "AAA", "AAAA", "AAAAA"), (0.6, 1.0, 0.9, 0.8, 0.7), 5, ((2, 4, 0),), (0, 3, 4)),
            (("AAA", "AAAA", "AAAAAA"), (1.0, 0.9, 0.8), 3, ((1, 4, 0), (3, 6, 1)), (1, 2)),
        ],
        ids=[
            "quota-below",
            "quota-above",
            "skip-ineligible-one",
            "skip-ineligible-all",
            "zero-budget",
            "excluded-all",
            "half-open-bounds",
            "first-matching-bucket",
        ],
    )
    def test_bucket_quotas(self, sequences, quality, budget, buckets, expected) -> None:
        selected = greedy_diversity_selection(sequences, quality, budget=budget, alpha=0.0, size_buckets=buckets)
        assert selected == expected

    def test_tie_breaking_order(self) -> None:
        tied = greedy_diversity_selection(
            ("AA", "AA", "AA", "AAAA"), (1.0, 1.0, 1.0, 0.5), budget=3, size_buckets=((2, 3, 2),)
        )
        assert tied == (0, 1, 3)
        assert greedy_diversity_selection(("AA", "AAA", "AAAA"), (0.3, 0.9, 0.6), budget=5) == (0, 1, 2)

    def test_alignment_diversity_gain(self) -> None:
        assert greedy_diversity_selection(("AAAA", "AAAC", "CCCC"), (1.0, 0.9, 0.8), budget=2, alpha=0.8) == (0, 2)
        with pytest.raises(ValueError):
            greedy_diversity_selection(("AAAA", "CCCC"), (1.0,), budget=2)
        with pytest.raises(ValueError):
            greedy_diversity_selection(("AAAA",), (1.0,), budget=-1)
