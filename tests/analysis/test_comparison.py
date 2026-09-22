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

r"""Behavior of ofoldx.analysis.comparison."""

from __future__ import annotations

import numpy as np
import pytest

from ofoldx.analysis import compare_structures
from ofoldx.chemistry.construction import PolymerSequence, Recipe, RecipeBond, build_system
from ofoldx.data.molecular import AtomSite, BondKind, MolecularSystem
from ofoldx.data.structure import CoordinateEvidence, Structure, replace_coordinates


class TestCompareStructures:
    @pytest.mark.parametrize(
        ("first", "second"),
        [
            ("C[C@H](O)F", "C[C@@H](O)F"),
            ("C[C@H](O)F", "CC(O)F"),
            ("F/C=C/F", r"F/C=C\F"),
            ("CC(=O)[O-]", "CC(=O)O"),
        ],
    )
    def test_incompatible_ligands(self, ligand_complex, first: str, second: str) -> None:
        reference = ligand_complex("ONE", first)
        predicted = ligand_complex("TWO", second)
        scores, _ = compare_structures(predicted, reference, ("ligand_rmsd", "lddt_pli"))
        assert all(np.isnan(value) for value in scores.values())

    def test_renamed_ligand_requires_topology(self, ligand_complex) -> None:
        reference = ligand_complex("ONE", "C[C@H](O)F")
        predicted = ligand_complex("TWO", "C[C@H](O)F")
        scores, _ = compare_structures(predicted, reference, ("lddt_pli",))
        assert scores["lddt_pli"] == pytest.approx(1.0)
        arrays = predicted.system.build()
        arrays.columns["component_topology_complete"][-1] = False
        partial = Structure.from_arrays(MolecularSystem.from_arrays(arrays), predicted.build())
        incomplete, _ = compare_structures(partial, reference, ("lddt_pli",))
        assert np.isnan(incomplete["lddt_pli"])

    def test_complex_and_ligand(self, peptide) -> None:
        base = peptide("ALA", "GLY", "SER", "LYS", copies=2, ligands=("ACT",))
        sys = base.system
        coords = base.coordinates.copy()
        a_start, a_stop = sys.component_atom_ptr[sys.instance_component_ptr[:2]]
        b_start, b_stop = sys.component_atom_ptr[sys.instance_component_ptr[1:3]]
        c_start, c_stop = sys.component_atom_ptr[sys.instance_component_ptr[2:4]]
        coords[b_start:b_stop] = coords[a_start:a_stop] + np.array([0.0, 3.8, 0.0])
        coords[c_start:c_stop] = coords[c_start:c_stop] - coords[c_start] + coords[a_start] + np.array([2.0, 0.0, 2.2])
        reference, _ = replace_coordinates(
            base,
            np.arange(len(coords)),
            coords,
            scope=base.coordinate_mask,
            evidence=CoordinateEvidence.OBSERVED,
        )

        metrics = (
            "lddt",
            "lddt_anchor",
            "lddt_ca",
            "rmsd",
            "rmsd_anchor",
            "rmsd_ca",
            "tm_score",
            "gdt_ts",
            "interchain_lddt",
            "dockq",
            "fnat",
            "clash_count",
            "ligand_rmsd",
            "lddt_pli",
            "lddt_lp",
            "sequence_recovery",
        )
        identical, _ = compare_structures(reference, reference, metrics)
        for zero_metric in ("rmsd", "rmsd_anchor", "rmsd_ca", "clash_count", "ligand_rmsd"):
            assert identical[zero_metric] == pytest.approx(0.0, abs=1e-6)
        for unit_metric in set(metrics) - {"rmsd", "rmsd_anchor", "rmsd_ca", "clash_count", "ligand_rmsd"}:
            assert identical[unit_metric] == pytest.approx(1.0)

        noise = np.random.default_rng(42).normal(scale=0.6, size=reference.coordinates.shape)
        shifted, _ = replace_coordinates(
            reference,
            np.arange(len(coords)),
            reference.coordinates + noise,
            scope=reference.coordinate_mask,
            evidence=CoordinateEvidence.PREDICTED,
        )
        degraded, _ = compare_structures(shifted, reference, metrics)
        assert 0.0 < degraded["rmsd"] < 2.0
        assert degraded["lddt"] < 1.0
        assert degraded["ligand_rmsd"] > 0.0

    def test_rmsd_resolves_symmetry(self, library) -> None:
        sequence = PolymerSequence("polydeoxyribonucleotide", ("DA", "DA"))
        system, _, _ = build_system(Recipe({"D": sequence}, {"A": "D"}), library)
        sites = [AtomSite("A", 0, name) for name in ("C3'", "C4'", "C5'")]
        sites.extend((AtomSite("A", 1, "OP1"), AtomSite("A", 1, "OP2")))
        atoms = system.atom_index(sites)
        coords = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 1], [2, 0, 0], [5, 0, 0]], dtype=np.float64)
        scope = np.ones(len(system.atom_symbol), dtype=bool)
        reference, _ = replace_coordinates(
            Structure.unobserved(system), atoms, coords, scope=scope, evidence=CoordinateEvidence.OBSERVED
        )
        coords[[3, 4]] = coords[[4, 3]]
        prediction, _ = replace_coordinates(
            reference, atoms, coords, scope=scope, evidence=CoordinateEvidence.PREDICTED
        )
        scores, _ = compare_structures(prediction, reference, ("rmsd",))
        assert scores["rmsd"] == pytest.approx(0.0, abs=1e-6)

    def test_clashes_exclude_bonds(self, library) -> None:
        sequence = PolymerSequence("polypeptide(L)", ("CYS",))
        sulfurs = (AtomSite("A", 0, "SG"), AtomSite("B", 0, "SG"))
        bond = RecipeBond(*sulfurs, order=1, kind=BondKind.COVALENT, leaving=(("HG",), ("HG",)))
        system, _, _ = build_system(Recipe({"P": sequence}, {"A": "P", "B": "P"}, (bond,)), library)
        atoms = system.atom_index([*sulfurs, AtomSite("A", 0, "CB"), AtomSite("B", 0, "CB")])
        coords = np.array([[0, 0, 0], [1, 0, 0], [0, 5, 0], [1, 5, 0]], dtype=np.float64)
        structure, _ = replace_coordinates(
            Structure.unobserved(system),
            atoms,
            coords,
            scope=np.ones(len(system.atom_symbol), dtype=bool),
            evidence=CoordinateEvidence.OBSERVED,
        )
        scores, _ = compare_structures(structure, structure, ("clash_count",))
        assert scores == {"clash_count": 1.0}
