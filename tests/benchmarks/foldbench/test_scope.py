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

r"""Behavior of ofoldx.benchmarks.foldbench.scope."""

from __future__ import annotations

import numpy as np
import pytest

from ofoldx.benchmarks.foldbench import CandidateIdentityError, FoldBenchTarget, GeometryScope


class TestGeometryScope:
    def test_monomer_scope_match(self, peptide) -> None:
        structure = peptide("ALA", "GLY", "SER")
        scope = GeometryScope.prepare(structure, FoldBenchTarget("monomer_protein", ("A",), ("protein",)))
        matched = scope.match(structure, {"A": "A"})
        assert int(scope.anchors.sum()) == 3
        assert matched.coordinates.shape == scope.coordinates.shape

    def test_missing_chain_rejected(self, peptide) -> None:
        structure = peptide("ALA", "GLY")
        scope = GeometryScope.prepare(structure, FoldBenchTarget("monomer_protein", ("A",), ("protein",)))
        with pytest.raises(CandidateIdentityError, match="Missing structure label chain"):
            scope.match(structure, {"A": "Z"})

    def test_unnumbered_anchor_trace(self, peptide) -> None:
        structure = peptide(*(("ALA", "GLY") * 10))
        scope = GeometryScope.prepare(structure, FoldBenchTarget("monomer_protein", ("A",), ("protein",)))
        trace, mapping = scope.model_anchor_trace(scope.match(structure, {"A": "A"}))
        assert mapping.tolist() == list(range(20))
        np.testing.assert_allclose(trace, scope.coordinates[scope.anchors])
