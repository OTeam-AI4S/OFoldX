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

r"""Behavior of ofoldx.metrics.correspondence.symmetry."""

from __future__ import annotations

import numpy as np

from ofoldx.chemistry.construction import PolymerSequence, Recipe, build_system
from ofoldx.data.structure import Structure
from ofoldx.metrics.correspondence import allowed_atom_swaps, polymer_atoms, symmetric_atom_pairs


class TestSymmetricAtomPairs:
    def test_phosphate_oxygen_swaps(self, library) -> None:
        seq = PolymerSequence("polydeoxyribonucleotide", ("DA", "DA"))
        system, _, _ = build_system(Recipe({"D": seq}, {"A": "D"}), library)
        structure = Structure.unobserved(system)
        atoms, residue, names, _, _ = polymer_atoms(structure)
        pairs = symmetric_atom_pairs(structure, atoms, residue)
        assert len(pairs) >= 1
        assert {str(names[pairs[0, 0]]), str(names[pairs[0, 1]])} == {"OP1", "OP2"}
        allowed = allowed_atom_swaps(structure, atoms[pairs], residue[pairs[:, 0]])
        assert np.all(allowed)
