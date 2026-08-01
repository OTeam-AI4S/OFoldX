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

r"""Behavior of ofoldx.models.odesign.processor."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ofoldx.chemistry.construction import PolymerSequence, Recipe, build_system
from ofoldx.data import Structure
from ofoldx.data.molecular import AtomFate, AtomSite, ComponentRef, MolecularSystem
from ofoldx.data.projection import project_arrays, project_instances
from ofoldx.data.structure import CoordinateEvidence
from ofoldx.errors import InvalidRequestError, UnsupportedError
from ofoldx.models.design import PositionSelection
from ofoldx.models.odesign import ODesignLigandProcessor, ODesignProcessor, ODesignProcessorConfig
from ofoldx.msa import MSA
from ofoldx.provenance import Basis, Resolution, state

FIRST = PositionSelection(components=(ComponentRef("A", 0),))


def slot_names(structure, prepared) -> list[str]:
    system = structure.system
    return system.text("atom", system.atom_symbol[prepared.context.slots.atom]).tolist()


@pytest.fixture
def ligand_truth(peptide):
    target = peptide("ALA", "GLY", ligands=("ACT", "ACT"))
    context, _ = project_instances(target, np.array([True, False, False]))
    return context, target


class TestODesignProcessor:
    @pytest.mark.parametrize(
        ("polymer", "first", "second", "linker"),
        [
            ("polyribonucleotide", "A", "G", "N9"),
            ("polyribonucleotide", "C", "U", "N1"),
            ("polydeoxyribonucleotide", "DA", "DG", "N9"),
            ("polydeoxyribonucleotide", "DC", "DT", "N1"),
        ],
    )
    def test_hides_base_identity(self, library, placed, polymer, first, second, linker):
        processor = ODesignProcessor(ODesignProcessorConfig(artifact="nucleic_acid_rigid"))
        outputs = []
        names = []
        linker_positions = []
        for component in (first, second):
            system, _, _ = build_system(Recipe({"R": PolymerSequence(polymer, (component,))}, {"A": "R"}), library)
            structure = placed(system)
            prepared = processor.prepare_input(structure)
            outputs.append(prepared.features)
            atoms = slot_names(structure, prepared)
            names.append(set(atoms))
            linker_positions.append(prepared.features.reference_positions[0, atoms.index(linker)])
        assert names[0] == names[1]
        assert {"C1'", linker} <= names[0]
        assert {"C2", "C4", "C5", "C6", "C8", "N4", "N6", "N7"}.isdisjoint(names[0])
        assert torch.equal(outputs[0].token_features, outputs[1].token_features)
        assert torch.equal(linker_positions[0], linker_positions[1])

    def test_preserves_fixed_nucleic_atoms(self, library, placed):
        system, _, _ = build_system(
            Recipe({"R": PolymerSequence("polyribonucleotide", ("A", "C"))}, {"A": "R", "B": "R"}), library
        )
        structure = placed(system)
        processor = ODesignProcessor(ODesignProcessorConfig(artifact="nucleic_acid_rigid"))
        fixed, constraint = AtomSite("A", 0, "N6"), AtomSite("A", 0, "C1'")
        prepared = processor.prepare_input(
            structure, design=FIRST, fixed_atoms=(fixed,), constraint_atoms=(constraint,)
        )
        atoms = prepared.context.slots.atom
        indices = system.atom_index([fixed, constraint, AtomSite("A", 1, "N4"), AtomSite("B", 0, "N6")])
        assert all(index in atoms for index in indices)
        fixed_slot = int(np.flatnonzero(atoms == indices[0])[0])
        assert bool(prepared.features.fixed_coordinate_mask[0, fixed_slot])
        assert not prepared.context.scope.atoms[indices[0]]
        assert not prepared.context.scope.atoms[indices[2]]
        assert not prepared.context.scope.atoms[indices[3]]
        with pytest.raises(UnsupportedError, match="model_capacity"):
            processor.prepare_input(structure, design=FIRST, fixed_atoms=(AtomSite("A", 0, "H8"),))

    def test_computes_constraint_centres(self, peptide):
        structure = peptide("ALA", "GLY")
        centres = (AtomSite("A", 0, "CA"), AtomSite("A", 1, "CA"))
        processor = ODesignProcessor(ODesignProcessorConfig(artifact="protein_rigid"))
        prepared = processor.prepare_input(structure, design=FIRST, constraint_atoms=centres)
        indices = structure.system.atom_index(centres)
        distance = np.linalg.norm(structure.coordinates[indices[0]] - structure.coordinates[indices[1]])
        assert float(prepared.features.constraint_distogram[0, 0, 1, 0]) == pytest.approx(distance)
        with pytest.raises(UnsupportedError, match="model_capacity"):
            processor.prepare_input(structure, design=FIRST, constraint_atoms=(AtomSite("A", 0, "CB"),))
        with pytest.raises(UnsupportedError, match="model_capacity"):
            ODesignLigandProcessor().prepare_input(
                structure, generated_atoms=2, constraint_atoms=(AtomSite("A", 1, "N"),)
            )

    @pytest.mark.parametrize("unavailable", ["coordinates", "zero_occupancy"])
    def test_requires_constraint_coordinates(self, peptide, unavailable):
        structure = peptide("ALA", "GLY")
        atom = AtomSite("A", 0, "CA")
        index = int(structure.system.atom_index([atom])[0])
        arrays = structure.build()
        if unavailable == "coordinates":
            arrays.columns["coordinate_evidence"][index] = CoordinateEvidence.NONE
            arrays.columns["coordinates"][index] = 0
        else:
            arrays.columns["occupancy"][index] = 0
            arrays.columns["occupancy_state"][index] = state(Resolution.KNOWN, Basis.DECLARED)
        structure = Structure.from_arrays(structure.system, arrays)
        with pytest.raises(InvalidRequestError, match="request_invalid_positions"):
            ODesignProcessor().prepare_input(structure, design=FIRST, constraint_atoms=(atom,))
        if unavailable == "zero_occupancy":
            ODesignProcessor().prepare_input(
                structure, design=FIRST, constraint_atoms=(atom,), filter_by_occupancy=False
            )

    def test_hides_generated_identity(self, peptide):
        processor = ODesignProcessor()
        features = [
            processor.prepare_input(peptide(residue, "ALA"), design=FIRST).features for residue in ("ALA", "GLY")
        ]
        assert torch.equal(features[0].token_features, features[1].token_features)

    def test_scopes_flexible_receptor(self, peptide):
        structure = peptide("ALA", "GLY")
        atoms = structure.system.component_atom_ptr
        rigid = ODesignProcessor(ODesignProcessorConfig(artifact="protein_rigid"))
        designed = slice(int(atoms[0]), int(atoms[1]))
        context = slice(int(atoms[1]), int(atoms[2]))
        assert ODesignProcessor().prepare_input(structure, design=FIRST).context.scope.atoms[context].all()
        assert not rigid.prepare_input(structure, design=FIRST).context.scope.atoms[context].any()
        assert rigid.prepare_input(structure, design=FIRST).context.scope.atoms[designed].all()

    def test_conditions_context_with_msa(self, peptide):
        pool = MSA(
            entity_id="P",
            unpaired_sequences=("AG", "AA"),
            unpaired_deletion_counts=np.zeros((2, 2), dtype=np.uint32),
            paired_sequences=("AG",),
            paired_deletion_counts=np.zeros((1, 2), dtype=np.uint32),
        )
        structure = peptide("ALA", "GLY", ligands=("ACT",))
        processor = ODesignProcessor()
        original = processor.prepare_input(structure, design=FIRST).features.token_features
        conditioned = processor.prepare_input(structure, design=FIRST, msa={"A": pool}).features.token_features
        assert torch.equal(conditioned[:, 0], original[:, 0])
        assert not torch.equal(conditioned[:, 1], original[:, 1])

    def test_validates_artifact_capacity(self, peptide):
        processor = ODesignProcessor(ODesignProcessorConfig(artifact="nucleic_acid_rigid"))
        with pytest.raises(UnsupportedError, match="model_capacity"):
            processor.prepare_input(peptide("ALA", "GLY"))

    def test_crop_requires_generator(self, peptide):
        with pytest.raises(InvalidRequestError, match="request_invalid_generator"):
            ODesignProcessor().prepare_input(peptide("ALA"), cropper=lambda *args, **kwargs: None)

    def test_prepares_training_target(self, peptide):
        processor = ODesignProcessor()
        structure = peptide("ALA", "GLY")
        prepared, target = processor.prepare(structure, target=structure, design=FIRST)
        assert target.coordinates.shape == (1, len(prepared.context.slots.atom), 3)
        assert target.coordinate_mask.all()
        assert bool(target.covalent_pair_mask.all())

    @pytest.mark.parametrize("dtype", [torch.float16, torch.float64])
    def test_preserves_truth_precision(self, peptide, dtype):
        structure = peptide("ALA", "GLY")
        source = structure.build()
        source.columns["coordinates"] += [0.123456789123, -0.987654321987, 0.314159265359]
        structure = Structure.from_arrays(structure.system, source)
        arrays = structure.build()
        arrays.columns["coordinates"] += [15, -4, 8]
        target = Structure.from_arrays(structure.system, arrays)
        processor = ODesignProcessor(ODesignProcessorConfig(artifact="protein_rigid"), dtype=dtype)
        prepared, truth = processor.prepare(structure, target=target, design=FIRST)
        assert truth.coordinates.dtype == torch.float64
        for residue, expected in ((0, target), (1, structure)):
            atom = int(structure.system.atom_index([AtomSite("A", residue, "CA")])[0])
            slot = int(np.flatnonzero(prepared.context.slots.atom == atom)[0])
            np.testing.assert_array_equal(truth.coordinates[0, slot].numpy(), expected.coordinates[atom])

    @pytest.mark.parametrize("filter_by_occupancy", [True, False])
    def test_filters_target_occupancy(self, peptide, filter_by_occupancy):
        structure = peptide("ALA", "GLY")
        atom = int(structure.system.atom_index([AtomSite("A", 0, "N")])[0])
        arrays = structure.build()
        arrays.columns["occupancy"][atom] = 0
        arrays.columns["occupancy_state"][atom] = state(Resolution.KNOWN, Basis.DECLARED)
        target = Structure.from_arrays(structure.system, arrays)
        processor = ODesignProcessor()
        prepared = processor.prepare_input(structure, design=FIRST, filter_by_occupancy=filter_by_occupancy)
        truth = processor.prepare_target(target, prepared=prepared)
        slot = int(np.flatnonzero(prepared.context.slots.atom == atom)[0])
        assert bool(truth.coordinate_mask[0, slot]) is not filter_by_occupancy

    @pytest.mark.parametrize(
        ("polymer", "source_seq", "target_seq"),
        [
            ("polyribonucleotide", ("N", "N"), ("A", "C")),
            ("polydeoxyribonucleotide", ("DA", "DC"), ("DC", "DA")),
        ],
    )
    def test_resolves_linker_truth(self, library, placed, polymer, source_seq, target_seq):
        source_system, _, _ = build_system(Recipe({"R": PolymerSequence(polymer, source_seq)}, {"A": "R"}), library)
        target_system, _, _ = build_system(Recipe({"R": PolymerSequence(polymer, target_seq)}, {"A": "R"}), library)
        source = placed(source_system) if source_seq[0] not in ("N", "DN") else Structure.unobserved(source_system)
        target = placed(target_system)
        processor = ODesignProcessor(ODesignProcessorConfig(artifact="nucleic_acid_rigid"))
        fixed = (AtomSite("A", 0, "N9"),) if source_seq[0] == "DA" else ()
        prepared, truth = processor.prepare(source, target=target, fixed_atoms=fixed)
        slots = prepared.context.slots
        for component, identity in enumerate(target_seq):
            token_rows = np.flatnonzero(slots.token == component)
            if source_seq[component] in ("N", "DN"):
                linker_row = int(token_rows[slots.atom[token_rows] < 0][0])
            else:
                source_name = "N9" if source_seq[component] in ("A", "G", "DA", "DG") else "N1"
                source_atom = int(source_system.atom_index([AtomSite("A", component, source_name)])[0])
                linker_row = int(np.flatnonzero(slots.atom == source_atom)[0])
            assert bool(truth.coordinate_mask[0, linker_row])
            if fixed and component == 0:
                expected_pos = source.coordinates[source_system.atom_index([fixed[0]])[0]]
            else:
                truth_name = "N9" if identity in ("A", "G", "DA", "DG") else "N1"
                expected_pos = target.coordinates[target_system.atom_index([AtomSite("A", component, truth_name)])[0]]
            np.testing.assert_array_equal(truth.coordinates[0, linker_row].cpu().numpy(), expected_pos)

    @pytest.mark.parametrize("reason", ["missing_component", "unknown_identity", "undetermined_fate"])
    def test_masks_unverified_linker_truth(self, library, placed, reason):
        source_system, _, _ = build_system(
            Recipe({"R": PolymerSequence("polyribonucleotide", ("N", "N"))}, {"A": "R"}), library
        )
        target_seq = (
            ("A",) if reason == "missing_component" else (("N", "A") if reason == "unknown_identity" else ("A", "C"))
        )
        target_system, _, _ = build_system(
            Recipe({"R": PolymerSequence("polyribonucleotide", target_seq)}, {"A": "R"}), library
        )
        target = placed(target_system)
        component = 1 if reason == "missing_component" else 0
        if reason == "undetermined_fate":
            linker = int(target_system.atom_index([AtomSite("A", 0, "N9")])[0])
            arrays = target_system.build()
            arrays.columns["atom_fate"][linker] = AtomFate.UNDETERMINED
            arrays.columns["component_heavy_atoms_complete"][0] = False
            arrays.columns["component_topology_complete"][0] = False
            target_system = MolecularSystem.from_arrays(arrays)
            target = Structure.from_arrays(target_system, target.build())
        processor = ODesignProcessor(ODesignProcessorConfig(artifact="nucleic_acid_rigid"))
        prepared, truth = processor.prepare(Structure.unobserved(source_system), target=target)
        row = int(np.flatnonzero((prepared.context.slots.token == component) & (prepared.context.slots.atom < 0))[0])
        assert not bool(truth.coordinate_mask[0, row])
        assert not bool(truth.covalent_pair_mask[0, row].any())

    @pytest.mark.parametrize(
        ("polymer", "modified", "standard"),
        [("polyribonucleotide", "I", "A"), ("polydeoxyribonucleotide", "DI", "DA")],
    )
    def test_rejects_modified_nucleic_design(self, library, inosine_components, polymer, modified, standard):
        recipe = Recipe(
            {"M": PolymerSequence(polymer, (modified,)), "S": PolymerSequence(polymer, (standard,))},
            {"A": "M", "B": "S"},
        )
        system, _, _ = build_system(recipe, library, inosine_components)
        source = Structure.unobserved(system)
        processor = ODesignProcessor(ODesignProcessorConfig(artifact="nucleic_acid_rigid"))
        with pytest.raises(UnsupportedError, match="model_capacity"):
            processor.prepare_input(source, design=PositionSelection(instances=("A",)))
        processor.prepare_input(source, design=PositionSelection(instances=("B",)))


class TestODesignLigandProcessor:
    def test_leaves_generated_slots_unbound(self, peptide):
        prepared = ODesignLigandProcessor().prepare_input(peptide("ALA", "GLY"), generated_atoms=3)
        assert prepared.context.slots.atom[-3:].tolist() == [-1, -1, -1]
        assert int(prepared.features.generated_atom_mask.sum()) == 3

    def test_generates_without_context(self, polymers):
        prepared = ODesignLigandProcessor().prepare_input(Structure.unobserved(polymers()), generated_atoms=3)
        assert prepared.context.slots.atom.tolist() == [-1, -1, -1]

    def test_sampled_count_requires_generator(self, peptide):
        with pytest.raises(InvalidRequestError, match="request_invalid_generator"):
            ODesignLigandProcessor().prepare_input(peptide("ALA"), generated_atoms=range(2, 4))

    @pytest.mark.parametrize("filter_by_occupancy", [True, False])
    def test_prepares_ligand_target(self, ligand_truth, filter_by_occupancy):
        context, original = ligand_truth
        system, arrays, mapping = project_arrays(
            original.system.build(), original.build(), np.array([2, 0, 1]), np.ones(len(original.coordinates), bool)
        )
        assert arrays is not None
        generated = mapping.atom[context.system.component_atom_ptr[-1] :]
        rows = np.concatenate((generated[len(generated) // 2 :], generated[: len(generated) // 2]))
        arrays.columns["coordinates"] += [20, -7, 5]
        arrays.columns["occupancy"][rows[0]] = 0
        arrays.columns["occupancy_state"][rows[0]] = state(Resolution.KNOWN, Basis.DECLARED)
        arrays.columns["coordinate_evidence"][rows[-1]] = CoordinateEvidence.NONE
        arrays.columns["coordinates"][rows[-1]] = 0
        target = Structure.from_arrays(MolecularSystem.from_arrays(system), arrays)
        processor = ODesignLigandProcessor(dtype=torch.float16)
        prepared, truth = processor.prepare(
            context,
            target=target,
            generated_target_instance_ids=("C", "B"),
            generated_atoms=range(len(rows), len(rows) + 1),
            filter_by_occupancy=filter_by_occupancy,
        )
        count = len(prepared.context.slots.atom) - len(rows)
        assert truth.coordinates.dtype == torch.float64
        assert (prepared.context.slots.atom[-len(rows) :] == -1).all()
        assert bool(truth.coordinate_mask[0, count]) is not filter_by_occupancy
        assert not truth.coordinate_mask[0, -1]
        np.testing.assert_array_equal(truth.coordinates[0, count + 1].numpy(), target.coordinates[rows[1]])
        assert truth.covalent_pair_mask[0, count:, count:].all()

    def test_validates_target_atom_count(self, ligand_truth):
        context, truth = ligand_truth
        processor = ODesignLigandProcessor()
        count = int(truth.system.component_atom_ptr[3] - truth.system.component_atom_ptr[2])
        prepared = processor.prepare_input(context, generated_atoms=count)
        target = processor.prepare_target(truth, prepared=prepared, generated_target_instance_ids=("B",))
        assert target.coordinate_mask[0, -count:].all()
        _, no_target = processor.prepare(context, generated_atoms=count)
        assert no_target is None
        for wrong_count in (1, range(1, 3)):
            with pytest.raises(InvalidRequestError, match="value_invalid"):
                processor.prepare(
                    context, target=truth, generated_target_instance_ids=("B",), generated_atoms=wrong_count
                )
        wrong = processor.prepare_input(context, generated_atoms=count + 1)
        with pytest.raises(InvalidRequestError, match="value_invalid"):
            processor.prepare_target(truth, prepared=wrong, generated_target_instance_ids=("B",))
