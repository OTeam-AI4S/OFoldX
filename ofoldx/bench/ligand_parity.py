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

r"""Ligand graph correspondences for the FoldBench geometry protocol."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from rdkit import Chem

from ..data.molecular import MolecularSystem
from .geometry_targets import TargetGeometryError


def ligand_atom_permutations(system: MolecularSystem, atoms: NDArray[np.integer]) -> NDArray[np.int64]:
    r"""Enumerate element-preserving automorphisms on the selected ligand graph.

    Pass the complete heavy atom topology, including slots without measured
    coordinates. The graph matches elements and connectivity independently of
    bond order, charge and stereochemical annotations. The tensor scorer applies
    the resulting correspondences to the observed coordinate pairs.
    """
    graph = Chem.RWMol()
    for element in system.atomic_number[atoms]:
        atom = Chem.Atom(int(element))
        atom.SetNoImplicit(True)
        graph.AddAtom(atom)
    positions = {int(atom): index for index, atom in enumerate(atoms)}
    bonds = {
        tuple(sorted((positions[first], positions[second])))
        for first, second in system.edge_index.T.tolist()
        if first in positions and second in positions
    }
    for first, second in sorted(bonds):
        graph.AddBond(first, second, Chem.BondType.SINGLE)
    if len(Chem.GetMolFrags(graph)) != 1:
        raise TargetGeometryError("The ligand atom graph must be connected")
    graph.UpdatePropertyCache(strict=False)
    max_permutations = 100_000
    matches = graph.GetSubstructMatches(graph, uniquify=False, useChirality=False, maxMatches=max_permutations + 1)
    if len(matches) > max_permutations:
        raise TargetGeometryError(f"Ligand graph has more than {max_permutations} atom correspondences")
    return np.asarray(matches, dtype=np.int64)
