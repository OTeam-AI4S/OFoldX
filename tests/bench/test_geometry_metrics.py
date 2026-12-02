# OFoldX
# Copyright (C) 2026-Present  Valhalla Technology
#
# This file is part of OFoldX.
#
# OFoldX is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# OFoldX is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.
#
# For additional terms and clarifications, please refer to our License FAQ at:
# <https://ofoldx.valtech.ai/about/license-faq/>.

from __future__ import annotations

import numpy as np
import pytest
import torch

from ofoldx.bench.geometry_metrics import score_coordinates
from ofoldx.bench.geometry_targets import LIGAND_TYPE, GeometryScope, Target
from ofoldx.chemistry.construction import Molecule, PolymerSequence, Recipe, build_system
from ofoldx.data.molecular import AtomSite
from ofoldx.data.structure import CoordinateEvidence, Structure, replace_coordinates


@pytest.fixture
def ligand_assembly(library):
    entities = {"P": PolymerSequence("polypeptide(L)", ("ALA", "GLY")), "L": Molecule(("ACT",))}
    instances = {"A": "P", "B": "P", "C": "L", "D": "L"}
    system, _, _ = build_system(Recipe(entities, instances), library)
    start, end = system.instance_component_ptr[2:4]
    heavy = np.arange(system.component_atom_ptr[start], system.component_atom_ptr[end])
    heavy = heavy[system.atomic_number[heavy] > 1]
    names = system.text("atom", system.atom_symbol[heavy])
    ligand_positions = dict(zip(names, [[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, -1, 0]], strict=True))
    oxygen_names = names[system.atomic_number[heavy] == 8]

    def build(
        *, neighbor_height=2.0, missing_neighbor=False, ligand_offset=0.0, unobserved_oxygen=False, exchange=False
    ):
        h = neighbor_height
        placed = {
            AtomSite("A", 0, "CA"): [12.0, 0, 0],
            AtomSite("A", 1, "CA"): [14.0, 0, 0],
            AtomSite("B", 0, "CA"): [1, 0.5, h],
            AtomSite("B", 0, "N"): [0, 1, h],
            AtomSite("B", 1, "CA"): [2, 1, h + 0.4],
        }
        z_shift = np.array([0, 0, ligand_offset])
        for atom_name, xyz in ligand_positions.items():
            placed[AtomSite("D", 0, str(atom_name))] = xyz
            if unobserved_oxygen and atom_name == oxygen_names[1]:
                continue
            if exchange and atom_name in oxygen_names:
                xyz = ligand_positions[oxygen_names[1] if atom_name == oxygen_names[0] else oxygen_names[0]]
            placed[AtomSite("C", 0, str(atom_name))] = np.asarray(xyz) + z_shift
        candidate_system = system
        if missing_neighbor:
            candidate_system, _, _ = build_system(Recipe(entities, {"A": "P", "C": "L", "D": "L"}), library)
            placed = {site: xyz for site, xyz in placed.items() if site.instance != "B"}
        atoms = candidate_system.atom_index(list(placed))
        structure, _ = replace_coordinates(
            Structure.unobserved(candidate_system),
            atoms,
            np.asarray(list(placed.values())),
            scope=np.ones(len(candidate_system.atom_symbol), dtype=bool),
            evidence=CoordinateEvidence.OBSERVED,
        )
        return structure

    return build


def _ligand_scores(reference, *models):
    target = Target(LIGAND_TYPE, ("A", "C"), ("protein", "ligand"))
    scope = GeometryScope.prepare(reference, target)
    coordinates = torch.as_tensor(np.stack([scope.coordinates_for(model, {}) for model in models]))
    _, scores = score_coordinates(scope, torch.as_tensor(scope.coordinates), coordinates)
    return scope, scores


def test_ligand_scores_neighboring_polymer_chains_and_keeps_the_named_instance(ligand_assembly):
    reference = ligand_assembly()
    missing_neighbor = ligand_assembly(missing_neighbor=True)
    moved_ligand = ligand_assembly(ligand_offset=20)
    scope, scores = _ligand_scores(reference, reference, missing_neighbor, moved_ligand)

    assert {site.instance for site in scope.sites} == {"B", "C"}
    assert scores["ligand_rmsd"][0].item() == pytest.approx(0.0, abs=1e-8)
    assert scores["lddt_lp"].tolist() == [1.0, 0.0, 1.0]
    assert scores["lddt_pli"].tolist() == [1.0, 0.0, 0.0]
    assert scores["ligand_rmsd"][1].isnan()
    assert scores["ligand_rmsd"][2].item() == pytest.approx(20.0)


@pytest.mark.parametrize("height, expected_pli", [(5.0, 1.0), (10.0, float("nan"))])
def test_ligand_keeps_metrics_undefined_when_their_contact_domain_is_empty(ligand_assembly, height, expected_pli):
    reference = ligand_assembly(neighbor_height=height)
    _, scores = _ligand_scores(reference, reference)

    assert scores["ligand_rmsd"].isnan().all()
    assert scores["lddt_lp"].isnan().all()
    torch.testing.assert_close(scores["lddt_pli"], torch.tensor([expected_pli], dtype=torch.float64), equal_nan=True)


def test_partially_observed_ligand_uses_complete_symmetry_and_observed_scoring_atoms(ligand_assembly):
    reference = ligand_assembly(unobserved_oxygen=True)
    scope, scores = _ligand_scores(reference, ligand_assembly(exchange=True))

    assert scope.ligand_topology_complete
    assert np.isnan(scope.coordinates[scope.chains == 1]).all(axis=-1).sum() == 1
    assert scores["lddt_pli"].item() == 1.0
    assert scores["ligand_rmsd"].item() == pytest.approx(0.0, abs=1e-8)
