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

r"""Behavior of ofoldx.metrics.correspondence.polymer."""

from __future__ import annotations

import numpy as np

from ofoldx.data.molecular import AtomSite
from ofoldx.io import read_structure
from ofoldx.metrics.correspondence import (
    chain_rows,
    mapped_polymer_sites,
    polymer_atom_indices,
    polymer_atoms,
    polymer_component_pairs,
)
from ofoldx.metrics.correspondence.polymer import polymer_backbone_mask


class TestPolymerCorrespondence:
    def test_renamed_phosphate(self, linked_phosphate, library) -> None:
        source, _ = linked_phosphate()
        structure, _ = read_structure(source, library=library)
        atoms, _, names, _, _ = polymer_atoms(structure)
        original = structure.system.atom_index([AtomSite("A", 1, name) for name in ("O2P", "O1P")])
        assert names[atoms == original[1]].item() == "OP2"
        sites = [AtomSite("A", 1, name) for name in ("OP1", "OP2")]
        matched = polymer_atom_indices(structure, sites, np.array([True, True]), np.array([8, 8]))
        np.testing.assert_array_equal(matched, original)

    def test_modified_residue_parent(self, peptide) -> None:
        canonical = peptide("ALA")
        modified = peptide("0NC")
        pairs = polymer_component_pairs(canonical, chain_rows(canonical, "A"), modified, chain_rows(modified, "A"))
        assert pairs is not None and len(pairs[0]) == 1

    def test_mapped_polymer_sites(self, peptide) -> None:
        dimer = peptide("ALA", "GLY", copies=2)
        sites = [AtomSite("A", 0, "CA"), AtomSite("A", 1, "CA")]
        mapped = mapped_polymer_sites(dimer, dimer, sites, {"A": "B"})
        assert mapped == [AtomSite("B", 0, "CA"), AtomSite("B", 1, "CA")]

    def test_phosphate_backbone_names(self) -> None:
        names = np.array(["OP1", "O1P", "O2P", "O3P", "C3'", "O1P", "CA", "CB"])
        nucleic = np.arange(len(names)) < 5
        np.testing.assert_array_equal(polymer_backbone_mask(names, nucleic), [1, 1, 1, 1, 1, 0, 1, 0])

    def test_selected_component_pairs(self, peptide) -> None:
        dimer = peptide("ALA", "GLY", copies=2)
        sites = [AtomSite("A", 0, "CA"), AtomSite("A", 1, "CA")]
        pairs = {"A": (np.array([3]), np.array([0]))}
        mapped = mapped_polymer_sites(dimer, dimer, sites, {"A": "B"}, component_pairs=pairs)
        assert mapped == [AtomSite("B", 1, "CA"), AtomSite("B", -1, "CA")]
