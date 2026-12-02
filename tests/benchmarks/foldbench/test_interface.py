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

r"""Behavior of ofoldx.benchmarks.foldbench.interface."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ofoldx.benchmarks.foldbench import FoldBenchTarget, GeometryScope
from ofoldx.benchmarks.foldbench.interface import interface_clashes, score_interface_coordinates
from ofoldx.chemistry.construction import PolymerSequence, Recipe, RecipeBond, build_system
from ofoldx.chemistry.definitions import ChemicalComponent, define_component
from ofoldx.data.molecular import AtomSite, BondKind, DefinitionScope
from ofoldx.data.structure import CoordinateEvidence, Structure, replace_coordinates
from tests.chemistry.builders import ATOM_ITEMS, make_items


def _component(comp_id: str, comp_type: str, code: str, atom_block: str, bond_spec: str) -> ChemicalComponent:
    rows = [line.split() for line in atom_block.strip().splitlines()]
    atoms = {item: [row[k] for row in rows] for k, item in enumerate(ATOM_ITEMS)}
    for item in ATOM_ITEMS[8:] + ("charge",):
        atoms[item] = [float(token) for token in atoms[item]]
    pairs = [bond.split() for bond in bond_spec.split(", ")]
    bonds = {item: [bond[k] for bond in pairs] for k, item in enumerate(("atom_id_1", "atom_id_2", "value_order"))}
    bonds |= {"pdbx_aromatic_flag": ["N"] * len(pairs), "pdbx_stereo_config": ["N"] * len(pairs)}
    header = {"id": comp_id, "type": comp_type, "one_letter_code": code, "mon_nstd_parent_comp_id": "?"}
    return define_component(make_items(header, atoms, bonds), scope=DefinitionScope.ARCHIVE)


class TestFoldBenchInterface:
    def test_interface_scope_scoring(self, peptide) -> None:
        dimer = peptide("ALA", "GLY", "SER", copies=2)
        target = FoldBenchTarget("interface_protein_protein", ("A", "B"), ("protein", "protein"))
        scope = GeometryScope.prepare(dimer, target)
        matched = scope.match(dimer, {"A": "A", "B": "B"})
        scores = score_interface_coordinates(scope, torch.as_tensor(scope.coordinates), [matched])
        assert "dockq" in scores and "dockq_success" in scores

    def test_interchain_overlap_detection(self, library) -> None:
        seq = PolymerSequence("polypeptide(L)", ("ALA", "ALA", "ALA"))
        system, _, _ = build_system(Recipe({"P": seq}, {"A": "P", "B": "P"}), library)
        sites = [AtomSite(chain, idx, "CA") for chain in "AB" for idx in range(3)]
        clashing = np.array(
            [[0.0, 0.0, 0.0], [3.8, 0.0, 0.0], [7.6, 0.0, 0.0], [1.0, 0.0, 0.0], [4.8, 0.0, 0.0], [8.6, 0.0, 0.0]]
        )
        placed, _ = replace_coordinates(
            Structure.unobserved(system),
            system.atom_index(sites),
            clashing,
            scope=np.ones(len(system.atom_symbol), dtype=bool),
            evidence=CoordinateEvidence.OBSERVED,
        )
        scope = GeometryScope.prepare(
            placed, FoldBenchTarget("interface_protein_protein", ("A", "B"), ("protein", "protein"))
        )
        assert interface_clashes(scope, scope.match(placed, {}), torch.device("cpu")) == (3, True)

    def test_missing_terminal_oxygen(self, library) -> None:
        seq = PolymerSequence("polypeptide(L)", ("ALA", "ALA", "ALA"))
        system, _, _ = build_system(Recipe({"P": seq}, {"A": "P", "B": "P"}), library)
        sites = [AtomSite(chain, idx, "CA") for chain in "AB" for idx in range(3)]
        sites.append(AtomSite("A", 2, "OXT"))
        atoms = system.atom_index(sites)
        coordinates = np.asarray(
            [
                [0.0, 0.0, 0.0],
                [4.0, 0.0, 1.0],
                [8.0, 0.0, 0.0],
                [0.0, 3.0, 0.0],
                [4.0, 3.0, 1.0],
                [8.0, 3.0, 0.0],
                [8.0, 2.9, 0.0],
            ]
        )
        unobserved = Structure.unobserved(system)
        atom_scope = np.ones(len(system.atom_symbol), dtype=bool)
        reference, _ = replace_coordinates(
            unobserved, atoms, coordinates, scope=atom_scope, evidence=CoordinateEvidence.OBSERVED
        )
        partial, _ = replace_coordinates(
            unobserved, atoms[:-1], coordinates[:-1], scope=atom_scope, evidence=CoordinateEvidence.PREDICTED
        )
        target = FoldBenchTarget("interface_protein_protein", ("A", "B"), ("protein", "protein"))
        scope = GeometryScope.prepare(reference, target)
        assert interface_clashes(scope, scope.match(reference, {}), torch.device("cpu")) == (1, True)
        assert interface_clashes(scope, scope.match(partial, {}), torch.device("cpu")) == (0, False)

    def test_selenium_outside_clash_scope(self, peptide) -> None:
        dimer = peptide("MSE", copies=2)
        system = dimer.system
        coords = dimer.coordinates.copy()
        coords[len(coords) // 2 :, 2] += 20.0
        coords[system.atomic_number == 34] = [(0.0, 0.0, 9.0), (0.0, 0.0, 11.0)]
        dimer, _ = replace_coordinates(
            dimer,
            np.arange(len(coords)),
            coords,
            scope=np.ones(len(coords), dtype=bool),
            evidence=CoordinateEvidence.OBSERVED,
        )
        target = FoldBenchTarget("interface_protein_protein", ("A", "B"), ("protein", "protein"))
        scope = GeometryScope.prepare(dimer, target)
        assert interface_clashes(scope, scope.match(dimer, {}), torch.device("cpu")) == (0, True)

    def test_canonical_parent_substitution_clash_completeness(self, peptide, library) -> None:
        ref = peptide("ALA", "MSE", "SER", copies=2)
        ref_coords = ref.coordinates.copy()
        half = len(ref.system.atom_symbol) // 2
        ref_coords[half:] += np.array([0.0, 20.0, 0.0])
        ref, _ = replace_coordinates(
            ref,
            np.arange(len(ref_coords)),
            ref_coords,
            scope=np.ones(len(ref_coords), dtype=bool),
            evidence=CoordinateEvidence.OBSERVED,
        )

        met = _component(
            "MET",
            "L-PEPTIDE LINKING",
            "M",
            """
            N   N 0 N N N Y N  0.0 0.0 0.0
            CA  C 0 N N S Y N  1.4 0.0 0.0
            C   C 0 N N N Y Y  2.0 1.4 0.0
            O   O 0 N N N Y Y  1.4 2.4 0.0
            OXT O 0 N Y N Y Y  3.3 1.5 0.0
            CB  C 0 N N N N N  2.1 -1.1 0.8
            CG  C 0 N N N N N  1.6 -2.5 0.5
            SD  S 0 N N N N N  2.5 -3.8 1.4
            CE  C 0 N N N N N  1.7 -5.3 0.9
            H   H 0 N N N Y N -0.5 0.8 0.0
            H2  H 0 N Y N Y N -0.5 -0.8 0.0
            HXT H 0 N Y N N Y  3.8 2.3 0.0
            """,
            (
                "N CA SING, N H SING, N H2 SING, CA C SING, C O DOUB, C OXT SING, "
                "OXT HXT SING, CA CB SING, CB CG SING, CG SD SING, SD CE SING"
            ),
        )
        seq = PolymerSequence("polypeptide(L)", ("ALA", "MET", "SER"))
        pred_sys, _, _ = build_system(Recipe({"P": seq}, {"A": "P", "B": "P"}), library, {"MET": met})
        owner = np.repeat(np.arange(len(pred_sys.component_symbol)), np.diff(pred_sys.component_atom_ptr))
        chain_idx = np.repeat(np.arange(2), np.diff(pred_sys.instance_component_ptr))[owner]
        base, _ = pred_sys.reference_coordinates()
        pred_coords = (
            base
            + 6.0 * owner[:, None] * np.array([1.0, 0.0, 0.0])
            + 25.0 * chain_idx[:, None] * np.array([0.0, 1.0, 0.0])
        )
        # MET sulfurs at 2 Å clash, unlike a candidate disulfide or the original selenium pair.
        sd_atoms = pred_sys.atom_index([AtomSite("A", 1, "SD"), AtomSite("B", 1, "SD")])
        pred_coords[sd_atoms] = [(0.0, 10.0, 0.0), (0.0, 12.0, 0.0)]
        heavy = np.flatnonzero(pred_sys.atomic_number > 1)
        pred_full, _ = replace_coordinates(
            Structure.unobserved(pred_sys),
            heavy,
            pred_coords[heavy],
            scope=np.ones(len(pred_sys.atom_symbol), dtype=bool),
            evidence=CoordinateEvidence.PREDICTED,
        )

        scope = GeometryScope.prepare(
            ref, FoldBenchTarget("interface_protein_protein", ("A", "B"), ("protein", "protein"))
        )
        assert interface_clashes(scope, scope.match(pred_full, {}), torch.device("cpu")) == (1, True)

        without_sd = heavy[~np.isin(heavy, sd_atoms)]
        pred_missing_sd, _ = replace_coordinates(
            Structure.unobserved(pred_sys),
            without_sd,
            pred_coords[without_sd],
            scope=np.ones(len(pred_sys.atom_symbol), dtype=bool),
            evidence=CoordinateEvidence.PREDICTED,
        )
        assert interface_clashes(scope, scope.match(pred_missing_sd, {}), torch.device("cpu")) == (0, False)

    def test_nucleotide_phosphate_oxygen_clash_completeness(self, library) -> None:
        nuc = _component(
            "8OG",
            "DNA LINKING",
            "G",
            """
            P   P 0 N N N Y N  0.0 0.0 0.0
            OP1 O 0 N N N Y N  0.0 1.5 0.0
            OP2 O 0 N Y N Y N  1.4 -0.5 0.0
            OP3 O 0 N N N Y N -1.2 -0.8 0.0
            O5' O 0 N N N Y N  0.0 -0.5 1.5
            C5' C 0 N N N Y N  0.0 -1.9 1.7
            C4' C 0 N N N Y N  0.0 -2.3 3.2
            O4' O 0 N N N Y N  1.2 -1.9 3.8
            C3' C 0 N N N Y Y -1.1 -1.7 4.0
            O3' O 0 N N N Y Y -1.1 -2.2 5.3
            C2' C 0 N N N Y N -0.6 -0.3 3.9
            C1' C 0 N N N Y N  0.9 -0.5 3.9
            N9  N 0 N N N N N  1.7  0.4 3.1
            """,
            (
                "P OP1 DOUB, P OP2 SING, P OP3 SING, P O5' SING, O5' C5' SING, "
                "C5' C4' SING, C4' O4' SING, C4' C3' SING, C3' O3' SING, "
                "C3' C2' SING, C2' C1' SING, C1' O4' SING, C1' N9 SING"
            ),
        )
        prot_seq = PolymerSequence("polypeptide(L)", ("ALA", "GLY"))
        dna_seq = PolymerSequence("polydeoxyribonucleotide", ("8OG",))
        sys_pair, _, _ = build_system(
            Recipe({"P": prot_seq, "D": dna_seq}, {"A": "P", "B": "D"}), library, {"8OG": nuc}
        )
        names = sys_pair.text("atom", sys_pair.atom_symbol)
        owner = np.repeat(np.arange(len(sys_pair.component_symbol)), np.diff(sys_pair.component_atom_ptr))
        base, _ = sys_pair.reference_coordinates()
        coords = base + np.where(owner >= 2, 20.0, 4.0 * owner)[:, None] * np.array([1.0, 0.0, 0.0])

        ref_atoms = np.flatnonzero((sys_pair.atomic_number > 1) & ~((owner == 2) & (names == "OP3")))
        pred_atoms = np.flatnonzero((sys_pair.atomic_number > 1) & ~((owner == 2) & (names == "OP2")))
        incomplete_atoms = np.flatnonzero(
            (sys_pair.atomic_number > 1) & ~((owner == 2) & np.isin(names, ("OP2", "OP3")))
        )

        ref, _ = replace_coordinates(
            Structure.unobserved(sys_pair),
            ref_atoms,
            coords[ref_atoms],
            scope=np.ones(len(names), dtype=bool),
            evidence=CoordinateEvidence.OBSERVED,
        )
        pred, _ = replace_coordinates(
            Structure.unobserved(sys_pair),
            pred_atoms,
            coords[pred_atoms],
            scope=np.ones(len(names), dtype=bool),
            evidence=CoordinateEvidence.PREDICTED,
        )
        pred_incomplete, _ = replace_coordinates(
            Structure.unobserved(sys_pair),
            incomplete_atoms,
            coords[incomplete_atoms],
            scope=np.ones(len(names), dtype=bool),
            evidence=CoordinateEvidence.PREDICTED,
        )

        scope = GeometryScope.prepare(ref, FoldBenchTarget("interface_protein_dna", ("A", "B"), ("protein", "dna")))
        assert interface_clashes(scope, scope.match(pred, {}), torch.device("cpu")) == (0, True)
        assert interface_clashes(scope, scope.match(pred_incomplete, {}), torch.device("cpu")) == (0, False)

    @pytest.mark.parametrize(
        ("bonded", "distance", "clashes"),
        [(True, 2.03, 0), (False, 2.03, 0), (False, 1.03, 0), (False, 1.02, 1)],
        ids=("declared", "candidate", "boundary", "overlap"),
    )
    def test_interchain_sulfur_clashes(self, library, bonded: bool, distance: float, clashes: int) -> None:
        seq = PolymerSequence("polypeptide(L)", ("CYS",))
        sulfur_sites = (AtomSite("A", 0, "SG"), AtomSite("B", 0, "SG"))
        bonds = (
            (RecipeBond(*sulfur_sites, order=1, kind=BondKind.COVALENT, leaving=(("HG",), ("HG",))),) if bonded else ()
        )
        system, _, _ = build_system(Recipe({"P": seq}, {"A": "P", "B": "P"}, bonds=bonds), library)
        heavy = np.flatnonzero(system.atomic_number > 1)
        sg_a, sg_b = system.atom_index(sulfur_sites).tolist()
        base, _ = system.reference_coordinates()
        coords = base.copy()
        half = len(system.atom_symbol) // 2
        coords[:half, 2] = -np.abs(coords[:half, 2]) - 3.0
        coords[half:, 2] = np.abs(coords[half:, 2]) + distance + 3.0
        coords[sg_a] = (0.0, 0.0, 0.0)
        coords[sg_b] = (0.0, 0.0, distance)
        dimer, _ = replace_coordinates(
            Structure.unobserved(system),
            heavy,
            coords[heavy],
            scope=np.ones(len(system.atom_symbol), dtype=bool),
            evidence=CoordinateEvidence.OBSERVED,
        )
        scope = GeometryScope.prepare(
            dimer, FoldBenchTarget("interface_protein_protein", ("A", "B"), ("protein", "protein"))
        )
        assert interface_clashes(scope, scope.match(dimer, {}), torch.device("cpu")) == (clashes, True)
