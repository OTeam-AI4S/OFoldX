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

from __future__ import annotations

import numpy as np
import pytest
import torch

from ofoldx.bench.geometry_targets import GeometryScope, Target
from ofoldx.bench.lddt_parity import case_lddt
from ofoldx.chemistry.construction import Molecule, PolymerSequence, Recipe, build_system
from ofoldx.chemistry.definitions import define_component, load_library, write_artifact
from ofoldx.data.molecular import AtomSite, DefinitionScope, MolecularSystem
from ofoldx.data.structure import CoordinateEvidence, Structure, replace_coordinates
from ofoldx.metrics import residue_lddt_from_coordinates
from tests.chemistry.builders import make_items, provenance


@pytest.fixture
def peptide_with_parent(archive, tmp_path):
    names = ["N", "CA", "C", "O", "CB", "CG", "CE", "SD"]
    methionine = define_component(
        make_items(
            {"id": "MET", "type": "L-PEPTIDE LINKING", "one_letter_code": "M"},
            atoms={"atom_id": names, "type_symbol": ["N", "C", "C", "O", "C", "C", "C", "S"]},
            bonds={
                "atom_id_1": ["CA", "N", "CA"],
                "atom_id_2": ["CB", "CA", "C"],
                "value_order": ["SING"] * 3,
            },
        ),
        scope=DefinitionScope.ARCHIVE,
    )
    path = tmp_path / "components.safetensors"
    definitions = [archive(name) for name in ("ALA", "MSE", "SME")] + [methionine]
    write_artifact(definitions, path, provenance("bench-polymer-parent"))
    library = load_library(path)

    def build(component, ligand=None, *, linked=(False,) * 3):
        entities = {"P": PolymerSequence("polypeptide(L)", ("ALA", component, "ALA", "ALA"), linked=linked)}
        instances = {"A": "P"}
        if ligand is not None:
            entities["L"] = Molecule((ligand,))
            instances["B"] = "L"
        system, _, _ = build_system(Recipe(entities, instances), library)
        residue = np.repeat(np.arange(len(system.component_symbol)), np.diff(system.component_atom_ptr))
        atom_names = system.text("atom", system.atom_symbol)
        offsets = {name: i for i, name in enumerate((*names, "SE", "S"))}
        placed = np.flatnonzero(np.isin(atom_names, list(offsets)) & (system.atomic_number > 1))
        shift = np.array([offsets[name] for name in atom_names[placed]], dtype=float)
        xyz = np.stack((3.8 * residue[placed], shift, residue[placed] % 2 + shift * 0.1), axis=-1)
        structure, _ = replace_coordinates(
            Structure.unobserved(system),
            placed,
            xyz,
            scope=np.ones(len(atom_names), dtype=bool),
            evidence=CoordinateEvidence.OBSERVED,
        )
        return structure

    return build


def _monomer_scope(reference):
    return GeometryScope.prepare(reference, Target("monomer_protein", ("A",), ("protein",)))


@pytest.mark.parametrize(("reference_name", "model_name", "unmatched"), [("MSE", "MET", "SE"), ("MET", "MSE", "SD")])
def test_monomer_matches_ccd_parent_without_pairing_selenium_and_sulfur(
    peptide_with_parent, reference_name, model_name, unmatched
):
    reference = peptide_with_parent(reference_name)
    model = peptide_with_parent(model_name)
    scope = _monomer_scope(reference)
    aligned = scope.coordinates_for(model, {})
    replaced = scope.sites.index(AtomSite("A", 1, unmatched))
    assert np.isnan(aligned[replaced]).all()
    keep = np.arange(len(aligned)) != replaced
    np.testing.assert_array_equal(aligned[keep], scope.coordinates[keep])


def test_parent_atom_correspondence_requires_known_matching_elements(peptide_with_parent):
    reference = peptide_with_parent("MSE")
    model = peptide_with_parent("MET")
    atom = AtomSite("A", 1, "CG")
    idx = model.system.atom_index([atom])[0]
    system = model.system.build()
    system.columns["atomic_number"][idx] = 8
    modified = Structure.from_arrays(MolecularSystem.from_arrays(system), model.build())

    scope = _monomer_scope(reference)
    aligned = scope.coordinates_for(modified, {})
    assert np.isnan(aligned[scope.sites.index(atom)]).all()
    assert np.isfinite(aligned[scope.sites.index(AtomSite("A", 1, "CA"))]).all()

    reference_xyz = torch.from_numpy(scope.coordinates.copy())
    expected_model = reference_xyz.clone()
    expected_model[scope.sites.index(AtomSite("A", 1, "SE"))] = torch.nan
    residue = torch.from_numpy(scope.residue.copy())
    without_selenium = residue_lddt_from_coordinates(reference_xyz, expected_model, residue).item()
    expected_model[scope.sites.index(atom)] = torch.nan
    expected = residue_lddt_from_coordinates(reference_xyz, expected_model, residue).item()
    scores, _, _ = case_lddt(reference, [modified], torch.device("cpu"), None)
    assert scores == pytest.approx([expected])
    assert expected < without_selenium < 1.0


def test_parent_comparison_checks_stereochemistry_with_each_component_definition(peptide_with_parent):
    reference = peptide_with_parent("MSE")
    model = peptide_with_parent("MET")
    sites = [AtomSite("A", 1, "CA"), AtomSite("A", 1, "CB")]
    ref_ca, ref_cb = reference.system.atom_index(sites)
    model_ca, model_cb = model.system.atom_index(sites)
    new_cb = model.coordinates[model_cb] + [0.0, 0.7, 0.0]
    model, _ = replace_coordinates(
        model,
        [model_cb],
        new_cb[None, :],
        scope=np.arange(len(model.coordinates)) == model_cb,
        evidence=CoordinateEvidence.OBSERVED,
    )
    lengths = {
        "MSE": np.linalg.norm(reference.coordinates[ref_ca] - reference.coordinates[ref_cb]),
        "MET": np.linalg.norm(model.coordinates[model_ca] - model.coordinates[model_cb]),
    }
    stereo = {
        "bond_data": {name: {"CA_CB": (length, 0.01)} for name, length in lengths.items()},
        "angle_data": {},
    }
    _, evidence, _ = case_lddt(reference, [model], torch.device("cpu"), stereo)
    assert evidence["bad_bonds"] == [0, 0]
    stereo["bond_data"]["MET"]["CA_CB"] = (lengths["MSE"], 0.01)
    _, evidence, _ = case_lddt(reference, [model], torch.device("cpu"), stereo)
    assert evidence["bad_bonds"] == [0, 1]


def test_parent_comparison_uses_verified_reference_junctions_for_model_clashes(peptide_with_parent):
    carbon = AtomSite("A", 0, "C")
    nitrogen = AtomSite("A", 1, "N")
    sites = [AtomSite("A", i, "CA") for i in range(4)] + [carbon, nitrogen]
    # The junction atoms are 1.33 Å apart. Other nonbonded contacts clear the clash thresholds.
    xyz = np.array([[-0.73, 1.25, 0], [2.07, -1.22, 0], [6, 4, 1], [12, 4, 1], [0, 0, 0], [1.33, 0, 0]])

    def build(component, coordinates, *, junction=False):
        template = peptide_with_parent(component, linked=(junction, False, False))
        system = template.system
        structure, _ = replace_coordinates(
            Structure.unobserved(system),
            system.atom_index(sites),
            coordinates,
            scope=np.ones(len(system.atom_symbol), dtype=bool),
            evidence=CoordinateEvidence.OBSERVED,
        )
        endpoints = np.sort(system.atom_index([carbon, nitrogen]))
        assert np.any(np.all(np.sort(system.edge_index.T, axis=-1) == endpoints, axis=-1)) == junction
        return structure

    reference = build("MSE", xyz, junction=True)
    model = build("MET", xyz)
    clashing_xyz = xyz.copy()
    clashing_xyz[3] = clashing_xyz[2] + [1.4, 0, 0]
    clashing_model = build("MET", clashing_xyz)
    stereo = {"bond_data": {}, "angle_data": {}}

    _, evidence, _ = case_lddt(reference, [model, clashing_model], torch.device("cpu"), stereo)
    assert evidence["clashes"] == [0, 0, 1]

    disconnected = build("MSE", xyz)
    _, evidence, _ = case_lddt(disconnected, [model], torch.device("cpu"), stereo)
    assert evidence["clashes"] == [1, 1]

    shifted = model.build()
    shifted.columns["component_sequence_number"][:] += 1
    wrong_positions = Structure.from_arrays(model.system, shifted)
    _, evidence, _ = case_lddt(reference, [wrong_positions], torch.device("cpu"), stereo)
    assert evidence["clashes"] == [0, 1]


@pytest.mark.parametrize("component", ["ALA", "SME"])
def test_parent_correspondence_rejects_substitutions_and_modified_siblings(peptide_with_parent, component):
    scope = _monomer_scope(peptide_with_parent("MSE"))
    with pytest.raises(ValueError, match="matching residue or ligand identities"):
        scope.coordinates_for(peptide_with_parent(component), {})


def test_parent_correspondence_does_not_relax_declared_positions(peptide_with_parent):
    scope = _monomer_scope(peptide_with_parent("MSE"))
    model = peptide_with_parent("MET")
    shifted = model.build()
    shifted.columns["component_sequence_number"][:] += 1
    with pytest.raises(ValueError, match="matching residue or ligand identities"):
        scope.coordinates_for(Structure.from_arrays(model.system, shifted), {})


def test_ligand_component_identity_remains_exact(peptide_with_parent):
    target = Target("interface_protein_ligand", ("A", "B"), ("protein", "ligand"))
    scope = GeometryScope.prepare(peptide_with_parent("MSE", ligand="MSE"), target)
    model = scope.coordinates_for(peptide_with_parent("MET", ligand="MSE"), {})
    ligand = scope.chains == 1
    np.testing.assert_array_equal(np.isfinite(model[ligand]), np.isfinite(scope.coordinates[ligand]))
    with pytest.raises(ValueError, match="label chain 'B'"):
        scope.coordinates_for(peptide_with_parent("MET", ligand="MET"), {})
