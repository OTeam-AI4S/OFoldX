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

r"""Behavior of ofoldx.benchmarks.foldbench.stereochemistry."""

from __future__ import annotations

import numpy as np
import torch

from ofoldx.benchmarks.foldbench.stereochemistry import can_score_reference, evaluate_ensemble_stereochemistry
from ofoldx.io import parse_source, read_structure
from ofoldx.metrics.correspondence import coordinates_on_axis, polymer_atoms


class TestFoldBenchStereochemistry:
    def test_reference_eligibility(self, library) -> None:
        cif = """data_ref
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
ATOM 1 N N . ALA A 1 1 0.0 0.0 0.0
ATOM 2 C CA . ALA A 1 1 1.46 0.0 0.0
"""
        structure, report = read_structure(parse_source(cif, format="mmcif"), library=library)
        assert can_score_reference(structure, report) is True

    def test_ensemble_filtering_nonmutating(self, peptide) -> None:
        structure = peptide("ALA", "GLY")
        atoms, residue, names, nucleic, chains = polymer_atoms(structure)
        xyz = coordinates_on_axis(structure, atoms)
        observations = np.stack((xyz, xyz))
        coordinates = torch.tensor(observations, dtype=torch.float64)
        original = coordinates.clone()
        stereo = {"bond_data": {"ALA": {"N_CA": (0.1, 0.001)}}, "angle_data": {}}

        filtered, evidence = evaluate_ensemble_stereochemistry(
            structure,
            [structure],
            [{}],
            coordinates,
            observations,
            atoms,
            residue,
            names,
            nucleic,
            chains,
            structure.system.atomic_number[atoms],
            [atoms],
            stereo,
        )
        torch.testing.assert_close(coordinates, original)
        assert evidence["bad_bonds"] == [2, 2]
        assert torch.isnan(filtered[0, 0]).all()
