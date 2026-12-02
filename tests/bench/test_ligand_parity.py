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

import numpy as np

from ofoldx.bench.ligand_parity import ligand_atom_permutations


def test_ligand_graph_permutations_ignore_bond_order(peptide):
    value = peptide("GLY", ligands=("ACT",)).system
    start, stop = value.instance_component_ptr[1:3]
    atoms = np.arange(value.component_atom_ptr[start], value.component_atom_ptr[stop])
    atoms = atoms[value.atomic_number[atoms] > 1]
    oxygen = np.flatnonzero(value.atomic_number[atoms] == 8)
    assert len(oxygen) == 2

    perms = ligand_atom_permutations(value, atoms)

    assert perms.shape == (2, len(atoms))
    assert any(np.array_equal(perm[oxygen], oxygen[::-1]) for perm in perms)
