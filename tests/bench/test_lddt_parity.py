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

r"""Behavior of ofoldx.bench.lddt_parity."""

import numpy as np
import pytest
import torch

from ofoldx.bench.lddt_parity import case_lddt
from ofoldx.chemistry.construction import Molecule, PolymerSequence, Recipe, build_system
from ofoldx.data.molecular import AtomSite
from ofoldx.data.structure import CoordinateEvidence, Structure, replace_coordinates
from ofoldx.provenance import Basis, Resolution, state


def test_short_declared_chain_contributes_observed_pairs_to_full_complex_lddt(library):
    entities = {
        "protein": PolymerSequence("polypeptide(L)", ("ALA",) * 4, linked=(False,) * 3),
        "dna": PolymerSequence("polydeoxyribonucleotide", ("DA", "DC"), linked=(False,)),
        "ligand": Molecule(("DA",)),
    }
    system, _, _ = build_system(Recipe(entities, {"A": "protein", "B": "dna", "C": "ligand"}), library)
    sites = [AtomSite("A", i, "CA") for i in range(4)]
    sites += [AtomSite("B", i, "C3'") for i in range(2)]
    sites.append(AtomSite("C", 0, "C3'"))
    indices = system.atom_index(sites)
    positions = np.array([[2.0 * i, 0.0, 0.0] for i in range(len(sites))])
    scope = np.ones(len(system.atom_symbol), dtype=bool)

    def place(xyz: np.ndarray, keep: list[int]) -> Structure:
        structure, _ = replace_coordinates(
            Structure.unobserved(system), indices[keep], xyz[keep], scope=scope, evidence=CoordinateEvidence.OBSERVED
        )
        return structure

    reference = place(positions, list(range(len(sites))))
    displacement = positions.copy()
    displacement[-1] += [40.0, 0.0, 0.0]
    exact = place(displacement, list(range(len(sites))))
    missing = place(positions, [0, 1, 2, 3, 4, 6])
    shifted = exact.build()
    shifted.columns["component_sequence_number"][4:6] += 1
    wrong_register = Structure.from_arrays(system, shifted)

    score, _, _ = case_lddt(reference, [exact, missing, wrong_register], torch.device("cpu"), None)

    # Six reference polymer atoms all contact one another. The nonpolymer is omitted;
    # missing or untrusted polymer coordinates preserve the reference denominator.
    assert score == pytest.approx([1.0, 10 / 15, 6 / 15])


def test_chain_eligibility_does_not_shift_residue_positions_after_filtering(peptide):
    template = peptide("ALA", "ALA", "ALA", "ALA", "ALA")
    system = template.system
    ca = np.flatnonzero(system.text("atom", system.atom_symbol) == "CA")
    scope = np.ones(len(system.atom_symbol), dtype=bool)
    xyz = np.array([[0.0, 0, 0], [1, 0, 0], [4, 0, 0], [9, 0, 0], [16, 0, 0]])

    def place(keep):
        structure, _ = replace_coordinates(
            template, ca[keep], xyz[keep], scope=scope, evidence=CoordinateEvidence.OBSERVED
        )
        return structure

    reference = place([0, 1, 2, 3, 4])
    model = place([0, 2, 3, 4])
    scores, _, _ = case_lddt(reference, [model], torch.device("cpu"), None)
    assert scores == pytest.approx([5 / 8])


def test_chain_labels(library):
    first = ("ALA", "GLY", "ALA", "GLY")
    second = ("SER", "ALA", "SER", "ALA")
    entities = {
        "first": PolymerSequence("polypeptide(L)", first, linked=(False,) * 3),
        "second": PolymerSequence("polypeptide(L)", second, linked=(False,) * 3),
    }
    reference_system, _, _ = build_system(Recipe(entities, {"A": "first", "B": "second"}), library)
    model_system, _, _ = build_system(Recipe(entities, {"A": "second", "B": "first"}), library)
    owner = np.repeat(np.arange(len(reference_system.component_symbol)), np.diff(reference_system.component_atom_ptr))
    refs = reference_system.component_refs(owner)
    names = reference_system.text("atom", reference_system.atom_symbol)
    sites = [AtomSite(ref.instance, ref.component, str(name)) for ref, name in zip(refs, names, strict=True)]
    swapped = [AtomSite("B" if site.instance == "A" else "A", site.component, site.atom) for site in sites]
    positions = np.arange(3 * len(sites), dtype=np.float64).reshape(-1, 3) * 0.1

    def place(system, atom_sites):
        return replace_coordinates(
            Structure.unobserved(system),
            system.atom_index(atom_sites),
            positions,
            scope=np.ones(len(system.atom_symbol), dtype=bool),
            evidence=CoordinateEvidence.OBSERVED,
        )[0]

    reference = place(reference_system, sites)
    model = place(model_system, swapped)
    scores, _, _ = case_lddt(reference, [model], torch.device("cpu"), None)
    assert scores == pytest.approx([1.0])


def test_extra_model_chain(library):
    entity = {"protein": PolymerSequence("polypeptide(L)", ("ALA", "GLY", "ALA", "GLY"), linked=(False,) * 3)}
    reference_system, _, _ = build_system(Recipe(entity, {"A": "protein"}), library)
    model_system, _, _ = build_system(Recipe(entity, {"A": "protein", "B": "protein"}), library)
    owner = np.repeat(np.arange(len(reference_system.component_symbol)), np.diff(reference_system.component_atom_ptr))
    refs = reference_system.component_refs(owner)
    names = reference_system.text("atom", reference_system.atom_symbol)
    sites = [AtomSite(ref.instance, ref.component, str(name)) for ref, name in zip(refs, names, strict=True)]
    positions = np.arange(3 * len(sites), dtype=np.float64).reshape(-1, 3) * 0.1

    def place(system, atom_sites, xyz):
        return replace_coordinates(
            Structure.unobserved(system),
            system.atom_index(atom_sites),
            xyz,
            scope=np.ones(len(system.atom_symbol), dtype=bool),
            evidence=CoordinateEvidence.OBSERVED,
        )[0]

    model_sites = [AtomSite(chain, site.component, site.atom) for chain in ("A", "B") for site in sites]
    reference = place(reference_system, sites, positions)
    model = place(model_system, model_sites, np.concatenate((positions * 2, positions)))
    scores, _, _ = case_lddt(reference, [model], torch.device("cpu"), None)
    assert scores == pytest.approx([1.0])


def test_chain_swap_preserves_eligibility(library):
    entities = {"protein": PolymerSequence("polypeptide(L)", ("GLY",) * 4, linked=(False,) * 3)}
    system, _, _ = build_system(Recipe(entities, {"A": "protein", "B": "protein"}), library)
    arrays = Structure.unobserved(system).build()
    arrays.columns["component_sequence_number"][:] = 0
    arrays.columns["component_sequence_number_state"][:] = state(Resolution.UNKNOWN, Basis.NONE)
    template = Structure.from_arrays(system, arrays)
    sites = [AtomSite(chain, i, "CA") for chain in ("A", "B") for i in range(4)]
    x = np.array([0.0, 1.0, 4.0, 6.0, 7.0, 8.0, 10.0, 12.0])
    coordinates = np.stack((x, np.zeros_like(x), np.zeros_like(x)), axis=-1)
    scope = np.ones(len(system.atom_symbol), dtype=bool)

    def place(atom_sites, xyz):
        return replace_coordinates(
            template, system.atom_index(atom_sites), xyz, scope=scope, evidence=CoordinateEvidence.OBSERVED
        )[0]

    reference = place(sites, coordinates)
    swapped = [AtomSite("B" if site.instance == "A" else "A", site.component, site.atom) for site in sites[:6]]
    model = place(swapped, coordinates[:6])
    scores, _, mappings = case_lddt(reference, [model], torch.device("cpu"), None)

    assert mappings == [{"A": "B", "B": "A"}]
    # Only the four anchors in the complete, mapped chain can score against the full reference.
    assert scores == pytest.approx([6 / 28])


@pytest.mark.parametrize("missing", [0, 2, 5])
def test_partial_declared_chain(library, missing):
    def build(length):
        entities = {"protein": PolymerSequence("polypeptide(L)", ("ALA",) * length, linked=(False,) * (length - 1))}
        return build_system(Recipe(entities, {"A": "protein"}), library)[0]

    reference_system, model_system = build(6), build(5)
    owner = np.repeat(np.arange(6), np.diff(reference_system.component_atom_ptr))
    reference_positions, _ = reference_system.reference_coordinates()
    reference_positions += owner[:, None] * np.array([3.0, 0.0, 0.0])
    reference_atoms = np.arange(len(owner))
    observed = reference_atoms[owner != missing]
    refs = reference_system.component_refs(owner[observed])
    names = reference_system.text("atom", reference_system.atom_symbol[observed])
    model_sites = [
        AtomSite(ref.instance, ref.component - (ref.component > missing), str(name))
        for ref, name in zip(refs, names, strict=True)
    ]

    def place(system, atoms, positions):
        return replace_coordinates(
            Structure.unobserved(system),
            atoms,
            positions,
            scope=np.ones(len(system.atom_symbol), dtype=bool),
            evidence=CoordinateEvidence.OBSERVED,
        )[0]

    reference = place(reference_system, reference_atoms, reference_positions)
    without_coordinates = place(reference_system, observed, reference_positions[observed])
    partial = place(model_system, model_system.atom_index(model_sites), reference_positions[observed])
    arrays = partial.build()
    arrays.columns["component_sequence_number"][:] = np.delete(np.arange(1, 7), missing)
    partial = Structure.from_arrays(model_system, arrays)
    scores, _, _ = case_lddt(reference, [without_coordinates, partial], torch.device("cpu"), None)
    assert scores[0] > 0
    assert scores[1] == pytest.approx(scores[0])
