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

r"""Behavior of ofoldx.models.preparation."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ofoldx.chemistry.construction import Molecule, PolymerSequence, Recipe, build_system
from ofoldx.chemistry.definitions import ChemicalComponent, ComponentLibrary, artifact_columns, define_component
from ofoldx.chemistry.rdkit import arbitrate_stereo
from ofoldx.data.molecular import AtomSite, DefinitionScope, EndpointState, MolecularSystem, MonomerType
from ofoldx.data.structure import CoordinateEvidence, Structure, replace_coordinates
from ofoldx.errors import (
    ContradictionError,
    InsufficientInformationError,
    InvalidRequestError,
    RecordKind,
    StructureRef,
)
from ofoldx.functions.symmetry import symmetry_radial_axis, symmetry_rotation_tensor
from ofoldx.models.alphafold3 import AlphaFold3Processor
from ofoldx.models.bioemu2 import BioEmu2Processor
from ofoldx.models.boltz1 import Boltz1Processor
from ofoldx.models.boltz2 import Boltz2Processor
from ofoldx.models.boltzgen import BoltzGenProcessor
from ofoldx.models.chai1 import Chai1Processor
from ofoldx.models.esmfold2 import EsmFold2Processor
from ofoldx.models.layout import LayoutTable, slot_map, token_layout
from ofoldx.models.mol1 import Mol1Processor
from ofoldx.models.odesign import ODesignProcessor
from ofoldx.models.ofantibody import OFAntibodyProcessor
from ofoldx.models.ofold import OFoldProcessor
from ofoldx.models.ofoldna import OFoldNAProcessor
from ofoldx.models.opendde1 import OpenDDE1Processor
from ofoldx.models.opendde2 import OpenDDE2Processor
from ofoldx.models.openfold3 import OpenFold3Processor
from ofoldx.models.preparation import (
    ConformerSource,
    GatingPolicy,
    PreparationContext,
    PreparationRecord,
    PreparedInput,
    RegenerationScope,
    decode_coordinates,
    gate,
    missing_reference,
    reference_conformers,
    symmetry_rotations,
    tfg_features,
)
from ofoldx.models.protenix import ProtenixProcessor
from ofoldx.models.pxdesign import PxDesignProcessor, from_binder
from ofoldx.models.rosettafold3 import RosettaFold3Processor
from ofoldx.models.rosettafoldaa import RosettaFoldAAProcessor
from ofoldx.provenance import Basis, Resolution, SubjectKind, state
from tests.chemistry.builders import make_items

PROTEIN = MonomerType.PROTEIN
TABLE = LayoutTable(
    family="test",
    monomer_types={PROTEIN: 0},
    residue_slots=None,
    monomer_slots={PROTEIN: ("N", "CA", "C", "O")},
    hydrogens="exclude",
    per_atom_components="none",
    exclude_designated_leaving=False,
    centre_atom={PROTEIN: "CA"},
    frame_atoms={},
    representative={},
    representative_default={},
)
ALL_ATOM_TABLE = LayoutTable(
    family="test_all_atom",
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


def prepared(structure: Structure, scope: RegenerationScope) -> PreparedInput[None]:
    slots = slot_map(structure.system, token_layout(structure.system, TABLE), TABLE)
    record = PreparationRecord(gate(structure, slots, GatingPolicy()), np.zeros(0, dtype=np.uint8))
    return PreparedInput(None, PreparationContext(structure, slots, scope, record))


def rebuilt(structure: Structure, **cells) -> Structure:
    arrays = structure.system.build()
    for column, (index, value) in cells.items():
        arrays.columns[column][index] = value
    return Structure.from_arrays(MolecularSystem.from_arrays(arrays), structure.build())


def placed(system: MolecularSystem) -> Structure:
    reference, _ = system.reference_coordinates()
    owner = np.repeat(np.arange(len(system.component_symbol)), np.diff(system.component_atom_ptr))
    coordinates = reference + 4.0 * owner[:, None] * np.array([1.0, 0.0, 0.0])
    every = np.ones(len(owner), dtype=bool)
    structure, _ = replace_coordinates(
        Structure.unobserved(system),
        np.arange(len(owner)),
        coordinates,
        scope=every,
        evidence=CoordinateEvidence.OBSERVED,
    )
    return structure


def mos_component(charges: tuple[object, ...] = ("?", -1, -2, -2, 0)) -> ChemicalComponent:
    r"""wwPDB CCD ``MOS`` (dioxidosulfanylidenemolybdenum), whose transition-metal ``MO`` charge is ``?``."""
    return define_component(
        make_items(
            {"id": "MOS", "type": "NON-POLYMER"},
            atoms={
                "atom_id": ("MO", "S", "O1", "O2", "H1"),
                "type_symbol": ("MO", "S", "O", "O", "H"),
                "charge": charges,
                "pdbx_aromatic_flag": ("N",) * 5,
                "pdbx_leaving_atom_flag": ("N",) * 5,
                "pdbx_stereo_config": ("N",) * 5,
                "pdbx_model_Cartn_x_ideal": (0.202, -0.758, -1.175, 0.840, -1.979),
                "pdbx_model_Cartn_y_ideal": (0.135, 0.633, 0.674, 1.666, 0.612),
                "pdbx_model_Cartn_z_ideal": (-0.296, 1.813, -1.050, -0.367, 1.721),
            },
            bonds={
                "atom_id_1": ("MO", "MO", "MO", "S"),
                "atom_id_2": ("S", "O1", "O2", "H1"),
                "value_order": ("SING", "DOUB", "DOUB", "SING"),
                "pdbx_aromatic_flag": ("N",) * 4,
                "pdbx_stereo_config": ("N",) * 4,
            },
        ),
        scope=DefinitionScope.ARCHIVE,
    )


class TestRegenerationScope:
    @pytest.mark.parametrize(
        "make,count,frame",
        [(RegenerationScope.none, 0, "source"), (RegenerationScope.all, None, "new")],
    )
    def test_whole_rules(self, peptide, make, count, frame):
        system = peptide("ALA").system
        scope = make(system)
        assert int(scope.atoms.sum()) == (len(system.atom_symbol) if count is None else count)
        assert scope.frame == frame

    def test_components_keep_atoms(self, peptide):
        system = peptide("ALA", "GLY").system
        keep = np.zeros(len(system.atom_symbol), dtype=bool)
        keep[system.component_atom_ptr[1]] = True
        scope = RegenerationScope.components(system, np.array([1]), keep_atoms=keep)
        assert int(scope.atoms.sum()) == int(np.diff(system.component_atom_ptr)[1]) - 1


class TestDecode:
    def test_unpredicted_atoms_invalid(self, peptide):
        structure = peptide("ALA")
        task = prepared(structure, RegenerationScope.all(structure.system))
        decoded, report = decode_coordinates(task, np.ones((len(task.context.slots.atom), 3)))
        assert (decoded.coordinate_evidence[task.context.slots.atom] == CoordinateEvidence.PREDICTED).all()
        assert len(report.invalidated_unwritten) == len(structure.coordinates) - len(task.context.slots.atom)
        assert report.frame_withdrawn

    def test_input_coordinates_ignored(self, peptide):
        structure = peptide("ALA", "GLY")
        moved = structure.build()
        moved.columns["coordinates"] += 10.0
        output = np.arange(8 * 3, dtype=np.float64).reshape(8, 3)
        first = decode_coordinates(prepared(structure, RegenerationScope.all(structure.system)), output)[0]
        other = Structure.from_arrays(structure.system, moved)
        second = decode_coordinates(prepared(other, RegenerationScope.all(other.system)), output)[0]
        assert first.digest() == second.digest()

    def test_outside_scope_refused(self, peptide):
        structure = peptide("ALA")
        task = prepared(structure, RegenerationScope.none(structure.system))
        with pytest.raises(InvalidRequestError, match="scope_violation"):
            decode_coordinates(task, np.zeros((len(task.context.slots.atom), 3)))


class TestGate:
    def test_single_slot_topology(self, peptide):
        target = rebuilt(peptide("ALA"), component_topology_complete=(0, False))
        system = target.system
        names = system.text("atom", system.atom_symbol)

        def slots(name):
            layout = token_layout(system, ALL_ATOM_TABLE, atom_mask=names == name)
            return slot_map(system, layout, ALL_ATOM_TABLE)

        assert gate(target, slots("CA"), GatingPolicy()).counts() == {"prepare_accepted_incomplete": 1}
        with pytest.raises(InsufficientInformationError, match="prepare_incomplete_topology"):
            gate(target, slots("N"), GatingPolicy())

    def test_conflict_outside_slots(self, peptide):
        structure = peptide("ALA", ligands=("ACT",))
        ligand_atom = int(structure.system.component_atom_ptr[1])
        conflicted = rebuilt(
            structure, atom_endpoint_state=(ligand_atom, EndpointState.CONFLICT), component_topology_complete=(1, False)
        )
        task = prepared(conflicted, RegenerationScope.none(conflicted.system))
        assert task.context.record.records.counts() == {"prepare_accepted_incomplete": 1}

    def test_conflict_bonded_to_slot(self, peptide):
        structure = peptide("ALA")
        beta = int(np.flatnonzero(structure.system.text("atom", structure.system.atom_symbol) == "CB")[0])
        conflicted = rebuilt(
            structure, atom_endpoint_state=(beta, EndpointState.CONFLICT), component_topology_complete=(0, False)
        )
        with pytest.raises(ContradictionError, match="prepare_source_conflict"):
            prepared(conflicted, RegenerationScope.none(conflicted.system))

    def test_incomplete_outside_slots(self, peptide):
        structure = peptide("ALA", ligands=("ACT",))
        open_ligand = rebuilt(structure, component_topology_complete=(1, False))
        task = prepared(open_ligand, RegenerationScope.none(open_ligand.system))
        assert task.context.record.records.counts() == {"prepare_accepted_incomplete": 1}

    def test_incomplete_ligand_evidence(self, peptide):
        structure = peptide("ALA", ligands=("ACT",))
        hydrogen = int(structure.system.atom_index([AtomSite("B", 0, "H1")])[0])
        assert hydrogen >= 0
        target = rebuilt(structure, component_topology_complete=(1, False), atom_reference_row=(hydrogen, -1))
        slots = slot_map(target.system, token_layout(target.system, ALL_ATOM_TABLE), ALL_ATOM_TABLE)
        with pytest.raises(InsufficientInformationError, match="prepare_incomplete_topology") as error:
            gate(target, slots, GatingPolicy())
        assert error.value.refs == (
            StructureRef(component=1, item="component_topology_complete"),
            StructureRef(component=1, atom=hydrogen, item="atom_reference_row"),
        )

    def test_unknown_required_state(self, peptide):
        structure = peptide("ALA")
        unknown = rebuilt(structure, formal_charge_state=(1, 8), formal_charge=(1, 0))
        slots = slot_map(unknown.system, token_layout(unknown.system, TABLE), TABLE)
        with pytest.raises(InsufficientInformationError, match="prepare_unknown_feature"):
            gate(unknown, slots, GatingPolicy(required_states=frozenset({"formal_charge"})))

    def test_unknown_metal_charge_admission(self, library):
        mos = mos_component()
        recipe = Recipe(
            {"P": PolymerSequence("polypeptide(L)", ("ALA", "GLY")), "L": Molecule(("MOS",))},
            {"A": "P", "B": "L"},
        )
        system, _, _ = build_system(recipe, library, components={"MOS": mos})
        structure = placed(system)
        slots = slot_map(system, token_layout(system, ALL_ATOM_TABLE), ALL_ATOM_TABLE)
        required = frozenset({"atomic_number", "formal_charge"})
        with pytest.raises(InsufficientInformationError, match="prepare_unknown_feature") as refused:
            gate(structure, slots, GatingPolicy(required_states=required))
        assert refused.value.detail["column"] == "formal_charge"

        metal_policy = GatingPolicy(required_states=required, allow_unknown_metal_charge=True)
        records = gate(structure, slots, metal_policy)
        mo = int(system.atom_index([AtomSite("B", 0, "MO")])[0])
        findings = records.where(code="prepare_unknown_metal_charge")
        assert len(findings) == 1
        assert findings[0].kind is RecordKind.FINDING
        assert findings[0].subject == (SubjectKind.ATOM, mo)

        nonmetal_unknown = mos_component(charges=(0, "?", -2, -2, 0))
        bad_system, _, _ = build_system(recipe, library, components={"MOS": nonmetal_unknown})
        bad_slots = slot_map(bad_system, token_layout(bad_system, ALL_ATOM_TABLE), ALL_ATOM_TABLE)
        with pytest.raises(InsufficientInformationError, match="prepare_unknown_feature") as nonmetal_refused:
            gate(placed(bad_system), bad_slots, metal_policy)
        assert nonmetal_refused.value.detail["column"] == "formal_charge"


class TestReferenceInputs:
    @pytest.mark.parametrize(
        ("processor", "retained"),
        [
            pytest.param(AlphaFold3Processor, True, id="alphafold3"),
            pytest.param(BioEmu2Processor, True, id="bioemu2"),
            pytest.param(Boltz1Processor, True, id="boltz1"),
            pytest.param(Boltz2Processor, True, id="boltz2"),
            pytest.param(BoltzGenProcessor, True, id="boltzgen"),
            pytest.param(Chai1Processor, True, id="chai1"),
            pytest.param(EsmFold2Processor, True, id="esmfold2"),
            pytest.param(OpenFold3Processor, True, id="openfold3"),
            pytest.param(RosettaFold3Processor, False, id="rosettafold3"),
            pytest.param(RosettaFoldAAProcessor, True, id="rosettafoldaa"),
            pytest.param(Mol1Processor, False, id="mol1"),
            pytest.param(ODesignProcessor, False, id="odesign"),
            pytest.param(OFAntibodyProcessor, False, id="ofantibody"),
            pytest.param(OFoldNAProcessor, False, id="ofoldna"),
            pytest.param(OFoldProcessor, False, id="ofold"),
            pytest.param(OpenDDE1Processor, False, id="opendde1"),
            pytest.param(OpenDDE2Processor, False, id="opendde2"),
            pytest.param(ProtenixProcessor, False, id="protenix"),
            pytest.param(PxDesignProcessor, False, id="pxdesign"),
        ],
    )
    def test_unknown_ligand_element(self, peptide, processor, retained):
        structure = peptide("ALA", ligands=("ACT",))
        start = int(structure.system.component_atom_ptr[1])
        target = rebuilt(
            structure, atomic_number=(start, 0), atomic_number_state=(start, state(Resolution.UNKNOWN, Basis.REFERENCE))
        )
        if processor is PxDesignProcessor:
            task = processor().prepare_input(target, placement=from_binder(2, [("A", [(0, 1)]), ("B", [(0, 1)])]))
            symbols = task.context.structure.system.text("component", task.context.structure.system.component_symbol)
            assert ("ACT" in symbols[task.context.slots.layout.token_component]) == retained
            return
        task = processor().prepare_input(target)
        assert task.context.structure is target
        assert (task.context.slots.atom >= start).any() == retained
        if retained:
            assert task.context.record.records.counts()["prepare_unknown_element"] == 1

    def test_attachment_order(self, peptide):
        structure = peptide("ALA", "GLY")
        carbon = int(structure.system.atom_index([AtomSite("A", 0, "C")])[0])
        target = rebuilt(
            structure, atom_endpoint_state=(carbon, EndpointState.UNKNOWN), component_topology_complete=(0, False)
        )
        task = OFoldProcessor().prepare_input(target)
        assert task.context.record.records.counts()["prepare_accepted_incomplete"] == 1
        assert target.system.atom_endpoint_state[carbon] == EndpointState.UNKNOWN


class TestReferenceConformers:
    def test_contradicted_residue(self, ccd, archive):
        stereo = arbitrate_stereo(archive("C49"), ccd["C49"].descriptors)
        residue = define_component(ccd["C49"], scope=DefinitionScope.ARCHIVE, stereo=stereo)
        library = ComponentLibrary(artifact_columns([archive("DA"), residue]), None)
        dna = PolymerSequence("polydeoxyribonucleotide", ("DA", "C49"))
        system, _, _ = build_system(Recipe({"D": dna}, {"A": "D"}), library)
        slots = slot_map(system, token_layout(system, ALL_ATOM_TABLE), ALL_ATOM_TABLE)
        coordinates, source, _ = reference_conformers(
            Structure.unobserved(system), slots, embed=missing_reference(system), seed=1016
        )
        original, _ = system.reference_coordinates()
        adenine = slots.atom < system.component_atom_ptr[1]
        np.testing.assert_array_equal(coordinates[adenine], original[slots.atom[adenine]])
        assert (source[~adenine] == ConformerSource.EMBEDDED).all()

        # The label and InChI agree on C1' and contradict the deposited reference.
        atoms = system.atom_index([AtomSite("A", 1, name) for name in ("C1'", "C2'", "O4'", "N1")])
        old = original[atoms]
        new = coordinates[np.searchsorted(slots.atom, atoms)]
        assert np.linalg.det(new[1:] - new[0]) * np.linalg.det(old[1:] - old[0]) < 0

    def test_pool_coordinates(self, peptide):
        structure = peptide("ALA")
        slots = prepared(structure, RegenerationScope.none(structure.system)).context.slots
        coordinates, source, _ = reference_conformers(structure, slots, embed=np.zeros(1, dtype=bool), seed=1016)
        pool, _ = structure.system.reference_coordinates()
        np.testing.assert_array_equal(coordinates, pool[slots.atom])
        assert (source == ConformerSource.REFERENCE).all()

    def test_unconsumed_atom_ignored(self, peptide):
        structure = peptide("ALA")
        beta = int(np.flatnonzero(structure.system.text("atom", structure.system.atom_symbol) == "CB")[0])
        extra = rebuilt(structure, atom_reference_row=(beta, -1))
        slots = prepared(extra, RegenerationScope.none(extra.system)).context.slots
        _, source, _ = reference_conformers(extra, slots, embed=np.zeros(1, dtype=bool), seed=1016)
        assert (source == ConformerSource.REFERENCE).all()

    def test_missing_not_embedded(self, peptide):
        structure = peptide("ALA")
        missing = rebuilt(structure, atom_reference_row=(slice(None), -1))
        assert missing_reference(missing.system).tolist() == [True]
        slots = prepared(missing, RegenerationScope.none(missing.system)).context.slots
        with pytest.raises(InsufficientInformationError, match="prepare_reference_missing"):
            reference_conformers(missing, slots, embed=np.zeros(1, dtype=bool), seed=1016)


class TestGuidance:
    def test_unbound_slots(self, peptide):
        system = peptide("ALA", "GLY").system
        table = replace(TABLE, monomer_slots={PROTEIN: ("N", "CA", "CB")})
        slots = slot_map(system, token_layout(system, table), table)
        features = tfg_features(
            system, slots, device=torch.device("cpu"), dtype=torch.float64, feature_class=SimpleNamespace
        )
        assert features.atom_chain.tolist() == [0, 0, 0, 0, 0, -1]
        assert features.atom_vdw_radius[-1] == 0


class TestSymmetry:
    def test_configured_precision(self) -> None:
        rotations = symmetry_rotations(SimpleNamespace(kind="cyclic", order=3))
        device = torch.device("cpu")
        matrices = symmetry_rotation_tensor(rotations, dtype=torch.float64, device=device)
        axes = symmetry_radial_axis(rotations, dtype=torch.float64, device=device)
        expected = torch.tensor([-0.5, 3**0.5 / 2, 0.0], dtype=torch.float64)
        torch.testing.assert_close(matrices[1, :, 0], expected, rtol=0, atol=1e-12)
        torch.testing.assert_close(axes[1], expected, rtol=0, atol=1e-12)
