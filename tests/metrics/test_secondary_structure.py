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

r"""Behavior of ofoldx.metrics.secondary_structure."""

from __future__ import annotations

import numpy as np
import pytest

from ofoldx.metrics import (
    backbone_secondary_structure,
    secondary_structure_agreement,
    secondary_structure_fractions,
)


class TestBackboneSecondaryStructure:
    def test_helix_and_sheet(self, secondary_backbones: dict[str, np.ndarray]) -> None:
        helix = secondary_backbones["helix"]
        bonds = np.stack((np.arange(len(helix) - 1), np.arange(1, len(helix))))
        labels = backbone_secondary_structure(helix, bonds, np.ones(len(helix), dtype=bool))
        assert "".join(labels[1:5]) == "HHHH"

        beta = secondary_backbones["beta"]
        beta_bonds = np.array([[0, 2], [1, 3]])
        beta_labels = backbone_secondary_structure(beta, beta_bonds, np.ones(len(beta), dtype=bool))
        assert beta_labels[1] == "E" and beta_labels[3] == "E"

    def test_unsigned_coordinates(self) -> None:
        helix = np.full((7, 4, 3), 5, dtype=np.uint8)
        helix[..., 0] = 10 * np.arange(7)[:, None] + np.array([0, 1, 11, 12])
        helix[:2, 2:] = [[[39, 2, 4], [38, 3, 4]], [[49, 2, 4], [48, 3, 4]]]
        bonds = np.stack((np.arange(6), np.arange(1, 7)))

        labels = backbone_secondary_structure(helix, bonds, np.ones(len(helix), dtype=bool))

        assert "".join(labels) == "LHHHHLL"

    def test_fractions_and_agreement(self) -> None:
        assert secondary_structure_fractions("HHEE") == {"loop": 0.0, "helix": 0.5, "sheet": 0.5}
        agreement = secondary_structure_agreement("HHEL", "HHEE")
        assert agreement["accuracy_overall"] == pytest.approx(0.75)
