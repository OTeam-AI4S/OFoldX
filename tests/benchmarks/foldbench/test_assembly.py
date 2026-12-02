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

r"""Behavior of ofoldx.benchmarks.foldbench.assembly."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ofoldx.benchmarks.foldbench.assembly import evaluate_assembly_geometry
from ofoldx.data.structure import CoordinateEvidence, replace_coordinates


class TestEvaluateAssemblyGeometry:
    def test_homodimer_chain_swap(self, peptide) -> None:
        reference = peptide("ALA", "LYS", "SER", copies=2)
        system = reference.system
        half = len(system.atom_symbol) // 2
        swapped_coords = reference.coordinates.copy()
        swapped_coords[:half] = reference.coordinates[half:]
        swapped_coords[half:] = reference.coordinates[:half]
        candidate, _ = replace_coordinates(
            reference,
            np.arange(len(swapped_coords)),
            swapped_coords,
            scope=np.ones(len(swapped_coords), dtype=bool),
            evidence=CoordinateEvidence.OBSERVED,
        )

        geometry = evaluate_assembly_geometry(
            reference,
            [candidate],
            torch.device("cpu"),
            None,
            interfaces=[("A", "B")],
        )
        assert geometry.scores[0]["lddt"] == pytest.approx(1.0)
        assert geometry.mappings[0] == {"A": "B", "B": "A"}
