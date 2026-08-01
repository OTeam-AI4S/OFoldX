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

r"""Behavior of ofoldx.models.targets."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from danling.data import to_device

from ofoldx.chemistry.construction import PolymerSequence, Recipe, build_system
from ofoldx.data.molecular import AtomSite, MolecularSystem, MonomerType
from ofoldx.data.projection import project_atoms
from ofoldx.data.structure import CoordinateEvidence, ResolutionKind, Structure, replace_coordinates
from ofoldx.data.tokenization import select_tokens
from ofoldx.io import read_structure
from ofoldx.models.layout import LayoutTable, slot_map, token_layout
from ofoldx.models.preparation import PreparationContext, PreparationRecord, PreparedInput, RegenerationScope
from ofoldx.models.targets import SequenceTarget, SymmetryPolicy, TruthState, align_target_components, prepare_target
from ofoldx.provenance import Basis, Records, Resolution, state

PROTEIN = MonomerType.PROTEIN
TABLE = LayoutTable(
    family="test",
    monomer_types={PROTEIN: 0},
    residue_slots=None,
    monomer_slots=None,
    hydrogens="exclude",
    per_atom_components="nonstandard",
    exclude_designated_leaving=True,
    centre_atom={PROTEIN: "CA"},
    frame_atoms={},
    representative={},
    representative_default={},
)
POLICY = SymmetryPolicy(components="ligands", resonance=False, pin_unobserved=True)


@pytest.fixture
def task():
    def prepare(structure, *, cropped=False):
        layout = token_layout(structure.system, TABLE)
        if cropped:
            layout = select_tokens(layout, np.arange(len(layout.token_component)) == 0)
        return PreparedInput(
            None,
            PreparationContext(
                structure,
                slot_map(structure.system, layout, TABLE),
                RegenerationScope.all(structure.system),
                PreparationRecord(Records.empty(), np.zeros(len(structure.system.component_symbol), dtype=np.uint8)),
            ),
        )

    return prepare


class TestPrepareTarget:
    def test_renamed_phosphate(self, task, linked_phosphate, library):
        source, _ = linked_phosphate()
        truth, _ = read_structure(source, library=library)
        dna = PolymerSequence("polydeoxyribonucleotide", ("DC", "DA"))
        system, _, _ = build_system(Recipe({"D": dna}, {"A": "D"}), library)
        target = prepare_target(task(Structure.unobserved(system)), truth, symmetry=POLICY)
        first, second = system.atom_index([AtomSite("A", 1, name) for name in ("OP1", "OP2")])
        assert target.truth[first] == TruthState.UNOBSERVED
        np.testing.assert_array_equal(target.coordinates[second], [1.5, 0, 0])

    def test_truth_states(self, peptide, task):
        structure = peptide("ALA", ligands=("ACT",))
        hidden = np.zeros(len(structure.coordinates), dtype=bool)
        hidden[1] = True
        unobserved, _ = replace_coordinates(
            structure, np.zeros(0, dtype=np.int64), np.zeros((0, 3)), scope=hidden, evidence=CoordinateEvidence.OBSERVED
        )
        prepared = task(unobserved)
        target = prepare_target(prepared, unobserved, symmetry=POLICY)
        assert target.truth[1] == TruthState.UNOBSERVED
        assert (target.truth[prepared.context.slots.unaddressed] == TruthState.EXCLUDED_BY_LAYOUT).all()
        assert (target.coordinates[target.truth != TruthState.OBSERVED] == 0).all()

    @pytest.mark.parametrize("case", ["reordered", "missing", "cropped", "unoccupied"])
    def test_independent_truth(self, polymers, task, case):
        source = Structure.unobserved(polymers(("A", "P", ("ALA",)), ("B", "P", ("ALA",))))
        arrays = polymers(("B", "P", ("ALA",)), ("A", "P", ("ALA",))).build()
        arrays.columns["atom_symbol"][:] = [1, 0, 1, 0]
        truth = Structure.unobserved(MolecularSystem.from_arrays(arrays))
        truth, _ = replace_coordinates(
            truth,
            np.arange(4),
            np.array([[40, 0, 0], [30, 0, 0], [20, 0, 0], [10, 0, 0]]),
            scope=np.ones(4, dtype=bool),
            evidence=CoordinateEvidence.OBSERVED,
        )
        expected = np.array([[10, 0, 0], [20, 0, 0], [30, 0, 0], [40, 0, 0]], dtype=float)
        states = np.full(4, TruthState.OBSERVED)
        if case == "missing":
            truth, _ = project_atoms(truth, np.array([True, True, False, True]))
            states[1] = TruthState.UNOBSERVED
        elif case == "cropped":
            states[2:] = TruthState.EXCLUDED_BY_LAYOUT
        elif case == "unoccupied":
            observation = truth.build()
            observation.columns["occupancy_state"][3] = state(Resolution.KNOWN, Basis.DECLARED)
            observation.columns["system_resolution_ptr"] = np.array([0, 1])
            observation.columns["resolution"] = np.array([2.5])
            observation.columns["resolution_kind"] = np.array([ResolutionKind.REFINEMENT], dtype=np.uint8)
            observation.columns["resolution_state"] = np.array(
                [state(Resolution.KNOWN, Basis.DECLARED)], dtype=np.uint8
            )
            truth = Structure.from_arrays(truth.system, observation)
            states[0] = TruthState.OBSERVED_UNOCCUPIED
        expected[states != TruthState.OBSERVED] = 0

        prepared = task(source, cropped=case == "cropped")
        target = prepare_target(prepared, truth, symmetry=POLICY)

        np.testing.assert_array_equal(target.truth, states)
        np.testing.assert_array_equal(target.coordinates, expected)
        assert target.resolution == (2.5 if case == "unoccupied" else None)
        assert not prepared.context.structure.coordinate_mask.any()


class TestComponentAlignment:
    def test_partial_reordered_and_repeated(self, polymers):
        source = Structure.unobserved(polymers(("A", "P", ("ALA", "GLY")), ("B", "Q", ("LYS",))))
        truth = Structure.unobserved(polymers(("B", "Q", ("LYS",)), ("A", "P", ("GLY",))))
        np.testing.assert_array_equal(align_target_components(source, truth, np.array([0, 1, 2, 0])), [1, -1, 0, 1])


class TestSequenceTarget:
    def test_move_device(self):
        tokens = torch.tensor([[1, 2]])
        mask = torch.tensor([[True, False]])
        target = SequenceTarget(tokens.clone(), mask.clone())

        moved = to_device({"target": target}, torch.device("meta"))["target"]

        assert moved.tokens.device.type == moved.mask.device.type == "meta"
        assert moved.tokens.dtype == torch.int64 and moved.mask.dtype == torch.bool
        assert moved.tokens.shape == tokens.shape and moved.mask.shape == mask.shape
        torch.testing.assert_close(target.tokens, tokens)
        torch.testing.assert_close(target.mask, mask)
