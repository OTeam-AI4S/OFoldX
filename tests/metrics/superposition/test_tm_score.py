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

r"""Behavior of ofoldx.metrics.superposition.tm_score."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import Tensor

from ofoldx.metrics import structure_tm_scores, tm_score, tm_score_realigned


class TestTmScore:
    def test_rigid_invariance(self, helix_trace: Tensor, rigid_transform: tuple[Tensor, Tensor]) -> None:
        rotation, translation = rigid_transform
        transformed = helix_trace @ rotation.T + translation
        assert tm_score(transformed, helix_trace).item() == pytest.approx(1.0)
        assert tm_score(transformed, helix_trace, nucleic_acid=True).item() == pytest.approx(1.0)

    def test_integer_translation(self) -> None:
        ref = torch.randint(32, (8, 3), generator=torch.Generator().manual_seed(1)) + 10**8
        assert tm_score(ref + 3, ref).item() == pytest.approx(1.0)
        score = tm_score_realigned(ref + 3, ref, initial_mapping=torch.arange(len(ref)))
        assert score.item() == pytest.approx(1.0)

    def test_realigned_subsequence(self, helix_trace: Tensor, rigid_transform: tuple[Tensor, Tensor]) -> None:
        rotation, translation = rigid_transform
        prefix = helix_trace[:18]
        shifted = (helix_trace @ rotation.T + translation)[6:]
        unmapped = torch.full((len(prefix),), -1, dtype=torch.long)
        assert tm_score_realigned(helix_trace, prefix, initial_mapping=unmapped).item() == pytest.approx(1.0)
        full_unmapped = torch.full((len(helix_trace),), -1, dtype=torch.long)
        assert tm_score_realigned(shifted, helix_trace, initial_mapping=full_unmapped).item() > 0.7
        for bad_entry in (-5, len(helix_trace)):
            bad_mapping = full_unmapped.clone()
            bad_mapping[0] = bad_entry
            with pytest.raises(ValueError, match="Initial mapping indices must be -1 or within"):
                tm_score_realigned(helix_trace, helix_trace, initial_mapping=bad_mapping)

    def test_structure_tm_scores(self, helix_trace: Tensor) -> None:
        full = helix_trace.numpy()
        short = full[:18]
        scores = structure_tm_scores(short, full)
        assert scores.homology_aligned == pytest.approx(1.0)

        masked_a = full.copy()
        masked_b = full.copy()
        masked_a[18:] = float("nan")
        masked_b[18:] = float("nan")
        normalized = structure_tm_scores(masked_a, masked_b, normalize_observations=True)
        assert normalized.least_squares == pytest.approx(1.0)

    def test_ambiguous_reflection(self) -> None:
        # Orthogonal rows of length 114 and negative determinant. Flipping
        # any axis gives an equally good fit but different point distances.
        basis = np.array([[56, 16, -98], [-56, 98, -16], [-82, -56, -56]])
        first = 114 * np.vstack((np.eye(3), -np.eye(3))) / 32
        second = np.vstack((basis, -basis)) / 32
        for left, right in ((first, second), (second, first)):
            assert np.isnan(structure_tm_scores(left, right).least_squares)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
    def test_low_precision_output_dtype(self, helix_trace: Tensor, dtype: torch.dtype) -> None:
        coords = helix_trace.to(dtype)
        mapping = torch.arange(len(coords), dtype=torch.long)
        score = tm_score(coords + 2.0, coords)
        realigned = tm_score_realigned(coords + 2.0, coords, initial_mapping=mapping)
        assert score.dtype == dtype
        assert realigned.dtype == dtype
        assert score.item() == pytest.approx(1.0, abs=1e-2)
        assert realigned.item() == pytest.approx(1.0, abs=1e-2)
