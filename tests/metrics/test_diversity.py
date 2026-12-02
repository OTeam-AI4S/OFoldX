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

r"""Behavior of ofoldx.metrics.diversity."""

from __future__ import annotations

import numpy as np
import pytest

from ofoldx.metrics import normalized_psd_projection, sequence_vendi_score, vendi_score


class TestVendiScore:
    @pytest.mark.parametrize(
        ("kernel", "expected"),
        [
            (np.empty((0, 0)), 0.0),
            (np.ones((4, 4)), 1.0),
            (np.eye(4), 4.0),
        ],
    )
    def test_extremes(self, kernel: np.ndarray, expected: float) -> None:
        assert vendi_score(kernel) == pytest.approx(expected)

    def test_indefinite_rejected(self) -> None:
        indefinite = np.array([[1.0, 0.9, -0.9], [0.9, 1.0, 0.9], [-0.9, 0.9, 1.0]])
        with pytest.raises(ValueError, match="positive semidefinite"):
            vendi_score(indefinite)

    def test_psd_projection(self) -> None:
        indefinite = np.array([[1.0, 0.9, -0.8], [0.9, 1.0, 0.9], [-0.8, 0.9, 1.0]])
        projected = normalized_psd_projection(indefinite)
        assert np.allclose(np.diag(projected), 1.0)
        assert vendi_score(projected) >= 1.0


class TestSequenceVendiScore:
    def test_duplicate_invariance(self) -> None:
        assert sequence_vendi_score(["ACDE", "ACDE", "ACDE"]) == pytest.approx(1.0)
        assert sequence_vendi_score(["AAAA", "WWWW"]) > 1.9
