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

r"""Behavior of ofoldx.metrics.correspondence.ligand."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ofoldx.chemistry.construction import Molecule, Recipe, build_system
from ofoldx.chemistry.definitions import define_component
from ofoldx.chemistry.smiles import read_smiles
from ofoldx.data.molecular import AtomSite, DefinitionScope
from ofoldx.io import parse_source, read_structure
from ofoldx.metrics import ligand_rmsd
from ofoldx.metrics.correspondence import (
    ligand_atom_mappings,
    ligand_atom_permutations,
    ligand_stereo,
    ligand_topology,
    observed_atom_mask,
    placed_atom_mask,
)
from ofoldx.metrics.correspondence.ligand import ligand_component_map
from tests.chemistry.builders import make_items


def _gly_ligand_cif(*, charge_mode: str = "declared", place_hxt: bool = False) -> str:
    has_column = charge_mode != "absent"
    charge_tag = "_atom_site.pdbx_formal_charge\n" if has_column else ""
    q0 = {"absent": "", "unknown": " ?", "declared": " 0", "neutral": " 0"}[charge_mode]
    qm = {"absent": "", "unknown": " ?", "declared": " -1", "neutral": " 0"}[charge_mode]
    hxt = f"HETATM 6 H HXT . GLY A 1 . 2.1 4.1 2.5{q0}\n" if place_hxt else ""
    return (
        "data_gly\n"
        "loop_\n_entity.id\n_entity.type\n1 non-polymer\n"
        "loop_\n"
        "_atom_site.group_PDB\n"
        "_atom_site.id\n"
        "_atom_site.type_symbol\n"
        "_atom_site.label_atom_id\n"
        "_atom_site.label_alt_id\n"
        "_atom_site.label_comp_id\n"
        "_atom_site.label_asym_id\n"
        "_atom_site.label_entity_id\n"
        "_atom_site.label_seq_id\n"
        "_atom_site.Cartn_x\n"
        "_atom_site.Cartn_y\n"
        "_atom_site.Cartn_z\n"
        + charge_tag
        + f"HETATM 1 N N   . GLY A 1 . 0.5 0.8 2.5{q0}\n"
        + f"HETATM 2 C CA  . GLY A 1 . 1.5 1.6 2.5{q0}\n"
        + f"HETATM 3 C C   . GLY A 1 . 1.5 3.0 2.5{q0}\n"
        + f"HETATM 4 O O   . GLY A 1 . 0.5 3.7 2.5{q0}\n"
        + f"HETATM 5 O OXT . GLY A 1 . 2.6 3.6 2.5{qm}\n"
        + hxt
    )


class TestLigandCorrespondence:
    def test_repeated_component_order(self) -> None:
        predicted = ("B", "A", "A")
        reference = ("A", "A", "B")
        assert ligand_component_map(predicted, reference) == [1, 2, 0]

    def test_carboxylate_symmetry(self, peptide) -> None:
        system = peptide("GLY", ligands=("ACT",)).system
        start, stop = system.instance_component_ptr[1:3]
        atoms = np.arange(system.component_atom_ptr[start], system.component_atom_ptr[stop])
        atoms = atoms[system.atomic_number[atoms] > 1]
        first, second = np.searchsorted(atoms, system.atom_index([AtomSite("B", 0, "O"), AtomSite("B", 0, "OXT")]))

        coordinates, _ = system.reference_coordinates()
        reference = torch.as_tensor(coordinates[atoms], dtype=torch.float64)
        swapped = reference.clone()
        swapped[[first, second]] = reference[[second, first]]
        pocket = torch.tensor([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 3.0, 0.0]], dtype=torch.float64)
        permutations = torch.as_tensor(ligand_atom_permutations(system, atoms))

        assert ligand_rmsd(pocket, swapped, pocket, reference, permutations=permutations).item() == pytest.approx(
            0.0, abs=1e-8
        )

    @pytest.mark.parametrize(
        ("smiles", "pair", "symmetric"),
        [
            ("[O-][N+](=O)[O-]", (2, 3), True),
            ("[18O-][N+](=O)[O-]", (0, 2), False),
        ],
    )
    def test_isotopic_symmetry(self, library, smiles: str, pair: tuple[int, int], symmetric: bool) -> None:
        component = read_smiles(smiles, component_id="LIG").component
        system, _, _ = build_system(Recipe({"L": Molecule(("LIG",))}, {"L": "L"}), library, {"LIG": component})
        atoms = np.flatnonzero(system.atomic_number > 1)
        permutations = ligand_atom_permutations(system, atoms)
        swapped = list(range(len(atoms)))
        swapped[pair[0]], swapped[pair[1]] = swapped[pair[1]], swapped[pair[0]]
        assert (swapped in permutations.tolist()) is symmetric

    @pytest.mark.parametrize("charge_mode", ["absent", "unknown"])
    def test_unplaced_template_hydrogen(self, library, charge_mode: str) -> None:
        ref, _ = read_structure(parse_source(_gly_ligand_cif(charge_mode="declared"), format="mmcif"), library=library)
        unplaced, _ = read_structure(
            parse_source(_gly_ligand_cif(charge_mode=charge_mode), format="mmcif"), library=library
        )
        protonated, _ = read_structure(
            parse_source(_gly_ligand_cif(charge_mode=charge_mode, place_hxt=True), format="mmcif"), library=library
        )
        declared_neutral, _ = read_structure(
            parse_source(_gly_ligand_cif(charge_mode="neutral"), format="mmcif"), library=library
        )

        rows = np.array([0], dtype=np.int64)
        ref_top = ligand_topology(ref.system, rows, placed_atoms=observed_atom_mask(ref))
        unplaced_top = ligand_topology(unplaced.system, rows, placed_atoms=placed_atom_mask(unplaced))
        protonated_top = ligand_topology(protonated.system, rows, placed_atoms=placed_atom_mask(protonated))
        neutral_top = ligand_topology(declared_neutral.system, rows, placed_atoms=placed_atom_mask(declared_neutral))
        assert len(list(ligand_atom_mappings(unplaced_top, ref_top, [0]))) == 1
        assert list(ligand_atom_mappings(protonated_top, ref_top, [0])) == []
        assert list(ligand_atom_mappings(neutral_top, ref_top, [0])) == []

    def test_hydrogen_floor_isomer(self, library) -> None:
        pentene_1 = read_smiles("C=CCCC", component_id="LIG").component
        untyped_pentene_2 = define_component(
            make_items(
                {"id": "LIG", "type": "NON-POLYMER"},
                {
                    "atom_id": [
                        "C1",
                        "C2",
                        "C3",
                        "C4",
                        "C5",
                        "H11",
                        "H12",
                        "H13",
                        "H2",
                        "H3",
                        "H41",
                        "H42",
                        "H51",
                        "H52",
                        "H53",
                    ],
                    "type_symbol": ["C"] * 5 + ["H"] * 10,
                    "charge": [("default", 0)] * 15,
                },
                {
                    "atom_id_1": [
                        "C1",
                        "C2",
                        "C3",
                        "C4",
                        "C1",
                        "C1",
                        "C1",
                        "C2",
                        "C3",
                        "C4",
                        "C4",
                        "C5",
                        "C5",
                        "C5",
                    ],
                    "atom_id_2": [
                        "C2",
                        "C3",
                        "C4",
                        "C5",
                        "H11",
                        "H12",
                        "H13",
                        "H2",
                        "H3",
                        "H41",
                        "H42",
                        "H51",
                        "H52",
                        "H53",
                    ],
                    "value_order": ["?"] * 4 + ["SING"] * 10,
                },
            ),
            scope=DefinitionScope.CALLER,
        )
        recipe = Recipe({"L": Molecule(("LIG",))}, {"L": "L"})
        ref_sys, _, _ = build_system(recipe, library, {"LIG": pentene_1})
        cand_sys, _, _ = build_system(recipe, library, {"LIG": untyped_pentene_2})

        rows = np.array([0], dtype=np.int64)
        ref_top = ligand_topology(ref_sys, rows)
        placed_all = np.ones(len(cand_sys.atomic_number), dtype=bool)
        cand_top = ligand_topology(cand_sys, rows, placed_atoms=placed_all)
        assert list(ligand_atom_mappings(cand_top, ref_top, [0])) == []

    def test_chiral_sulfoxide_lone_pair(self, library) -> None:
        sme_cif = (
            "data_sme\n"
            "loop_\n_entity.id\n_entity.type\n1 non-polymer\n"
            "loop_\n"
            "_atom_site.group_PDB\n"
            "_atom_site.id\n"
            "_atom_site.type_symbol\n"
            "_atom_site.label_atom_id\n"
            "_atom_site.label_alt_id\n"
            "_atom_site.label_comp_id\n"
            "_atom_site.label_asym_id\n"
            "_atom_site.label_entity_id\n"
            "_atom_site.label_seq_id\n"
            "_atom_site.Cartn_x\n"
            "_atom_site.Cartn_y\n"
            "_atom_site.Cartn_z\n"
            "_atom_site.pdbx_formal_charge\n"
            "HETATM 1 N N . SME A 1 . -1.797 -0.400 -1.472 ?\n"
            "HETATM 2 C CA . SME A 1 . -0.566 0.400 -1.524 ?\n"
            "HETATM 3 C CB . SME A 1 . 0.285 0.107 -0.288 ?\n"
            "HETATM 4 C CG . SME A 1 . -0.504 0.467 0.972 ?\n"
            "HETATM 5 S S . SME A 1 . 0.506 0.120 2.438 ?\n"
            "HETATM 6 O OE . SME A 1 . 0.742 -1.277 2.530 ?\n"
            "HETATM 7 C CE . SME A 1 . -0.648 0.626 3.743 ?\n"
            "HETATM 8 C C . SME A 1 . 0.210 0.046 -2.765 ?\n"
            "HETATM 9 O O . SME A 1 . 0.137 -1.067 -3.227 ?\n"
            "HETATM 10 O OXT . SME A 1 . 0.985 0.968 -3.358 ?\n"
        )
        archive_struct, _ = read_structure(parse_source(sme_cif, format="mmcif"), library=library)
        recipe = Recipe({"L": Molecule(("LIG",))}, {"L": "L"})
        epimer_a, _, _ = build_system(
            recipe, library, {"LIG": read_smiles("N[C@@H](CC[S@](=O)C)C(=O)O", component_id="LIG").component}
        )
        epimer_b, _, _ = build_system(
            recipe, library, {"LIG": read_smiles("N[C@@H](CC[S@@](=O)C)C(=O)O", component_id="LIG").component}
        )

        rows = np.array([0], dtype=np.int64)
        archive_top = ligand_topology(archive_struct.system, rows, placed_atoms=placed_atom_mask(archive_struct))
        archive_stereo = ligand_stereo(archive_struct.system, rows)

        conflicts = []
        for caller_sys in (epimer_a, epimer_b):
            caller_top = ligand_topology(caller_sys, rows)
            mapping = next(ligand_atom_mappings(archive_top, caller_top, [0]))
            caller_stereo = ligand_stereo(caller_sys, rows, atom_map=mapping.atoms)
            conflicts.append(archive_stereo.conflicts_with(caller_stereo))
        assert sorted(conflicts) == [False, True]
