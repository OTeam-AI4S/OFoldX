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

r"""Chemically supported intra-residue side-chain and phosphate atom symmetries."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from ...data.molecular import BondKind, BondOrigin, MolecularSystem
from ...data.structure import CoordinateEvidence, Structure
from ...provenance import Basis, basis, known
from .polymer import PHOSPHATE_ALIASES, observed_atom_mask, placed_atom_mask

_SYMMETRY = {
    "ASP": (("OD1", "OD2"),),
    "GLU": (("OE1", "OE2"),),
    "LEU": (("CD1", "CD2"),),
    "VAL": (("CG1", "CG2"),),
    "ARG": (("NH1", "NH2"),),
    "PHE": (("CD1", "CD2"), ("CE1", "CE2")),
    "TYR": (("CD1", "CD2"), ("CE1", "CE2")),
    **{name: (("OP1", "OP2"),) for name in ("A", "C", "G", "U", "DA", "DC", "DG", "DT")},
}


def symmetric_atom_pairs(structure: Structure, atoms: np.ndarray, residue: np.ndarray) -> np.ndarray:
    r"""Find named residue swaps consistent with the reference's chemical evidence."""
    system = structure.system
    names = system.text("atom", system.atom_symbol[atoms]).tolist()
    components = system.text("component", system.component_symbol[residue]).tolist()
    observed = observed_atom_mask(structure, atoms)
    sites: dict[tuple[int, str], list[int]] = defaultdict(list)
    kinds = {}
    for i, (name, component, row) in enumerate(zip(names, components, residue.tolist(), strict=True)):
        if component in _SYMMETRY:
            sites[row, PHOSPHATE_ALIASES.get(name, name)].append(i)
            kinds[row] = component
    swaps = []
    for row, component in kinds.items():
        selected = []
        for first, second in _SYMMETRY[component]:
            left = sites.get((row, first), [])
            right = sites.get((row, second), [])
            if not left and not right:
                continue
            pair = []
            for alternatives in (left, right):
                placed = [i for i in alternatives if observed[i]]
                if len(placed) == 1:
                    pair.append(placed[0])
                elif len(alternatives) == 1:
                    pair.append(alternatives[0])
            if len(pair) != 2:
                break
            selected.append(pair)
        else:
            swaps.extend(selected)
    pairs = np.asarray(swaps, dtype=np.int64).reshape(-1, 2)
    return pairs[allowed_atom_swaps(structure, atoms[pairs], residue[pairs[:, 0]], observed_only=True)]


def allowed_atom_swaps(
    structure: Structure, atom_pairs: np.ndarray, residue: np.ndarray, *, observed_only: bool = False
) -> np.ndarray:
    r"""Require every swap in a residue to preserve its known species and attachments."""
    system = structure.system
    complete = (atom_pairs >= 0).all(axis=-1)
    if not complete.any():
        return np.ones(len(atom_pairs), dtype=bool)
    first, second = atom_pairs[complete].T
    elements_match = (system.atomic_number[first] == system.atomic_number[second]) | ~(
        known(system.atomic_number_state[first]) & known(system.atomic_number_state[second])
    )
    isotopes_match = system.isotope[first] == system.isotope[second]
    covalent = known(system.bond_kind_state) & (system.bond_kind == BondKind.COVALENT)
    topology_matches = _heavy_topology_matches(system, atom_pairs[complete], covalent)
    hydrogens_match = _hydrogen_matches(structure, covalent, first, second, observed_only)
    incompatible = np.flatnonzero(complete)[~(elements_match & isotopes_match & topology_matches & hydrogens_match)]
    return ~np.isin(residue, residue[incompatible])


def _heavy_topology_matches(system: MolecularSystem, pairs: np.ndarray, covalent: np.ndarray) -> np.ndarray:
    r"""Check the coupled permutation on heavy edges and leave external partners fixed."""
    owner = np.repeat(np.arange(len(system.component_symbol)), np.diff(system.component_atom_ptr))
    instances = np.repeat(np.arange(len(system.instance_symbol)), np.diff(system.instance_component_ptr))
    closed_residue = system.component_topology_complete[owner[pairs]].all(axis=-1)
    closed_connections = system.instance_connections_complete[instances[owner[pairs]]].all(axis=-1)
    if not closed_residue.any() and not system.instance_connections_complete.any():
        return np.ones(len(pairs), dtype=bool)
    partners = dict(zip(pairs.flatten().tolist(), pairs[:, ::-1].flatten().tolist(), strict=True))
    active = np.zeros(len(owner), dtype=bool)
    active[pairs] = True
    heavy = known(system.atomic_number_state) & (system.atomic_number > 1)
    edges = system.edge_index
    internal = owner[edges[0]] == owner[edges[1]]
    bond_basis = basis(system.bond_kind_state)
    # Template bonds define the residue graph. Cross-residue edges need occurrence evidence.
    occurrence = (bond_basis != Basis.REFERENCE) | (system.bond_origin != BondOrigin.REFERENCE)
    occurrence |= system.bond_connection_type >= 0
    selected = (
        covalent
        & heavy[edges].all(axis=0)
        & active[edges].any(axis=0)
        & (bond_basis != Basis.ASSUMED)
        & (internal | occurrence)
    )
    local: dict[int, set[int]] = defaultdict(set)
    attachments: dict[int, set[tuple[int, int, int, int]]] = defaultdict(set)
    required: dict[int, set[tuple[int, int, int, int]]] = defaultdict(set)
    for first, second in edges[:, selected].T.tolist():
        for atom, other in ((first, second), (second, first)):
            if not active[atom]:
                continue
            component = owner[other]
            if owner[atom] == component:
                # Orders within the residue can differ between resonance forms.
                local[atom].add(other)
                continue
            instance = instances[component]
            attachment = (
                int(system.instance_symbol[instance]),
                int(component - system.instance_component_ptr[instance]),
                int(system.atom_symbol[other]),
                0,
            )
            attachments[atom].add(attachment)
            if system.instance_connections_complete[instance]:
                required[atom].add(attachment)

    external_basis = basis(system.external_kind_state)
    external = known(system.external_kind_state) & (system.external_kind == BondKind.COVALENT)
    external &= (external_basis != Basis.ASSUMED) & active[system.external_atom]
    external &= (
        (external_basis != Basis.REFERENCE)
        | (system.external_origin != BondOrigin.REFERENCE)
        | (system.external_connection_type >= 0)
    )
    for row in np.flatnonzero(external):
        attachments[int(system.external_atom[row])].add(
            (
                int(system.external_partner_instance[row]),
                int(system.external_partner_component[row]),
                int(system.external_partner_atom[row]),
                int(system.external_transform[row]),
            )
        )
    return np.asarray(
        [
            (not closed or {partners.get(atom, atom) for atom in local[first]} == local[second])
            and (not connected or attachments[first] == attachments[second])
            and required[first] <= attachments[second]
            and required[second] <= attachments[first]
            for (first, second), closed, connected in zip(
                pairs.tolist(), closed_residue, closed_connections, strict=True
            )
        ]
    )


def _hydrogen_matches(
    structure: Structure, covalent: np.ndarray, first: np.ndarray, second: np.ndarray, observed_only: bool
) -> np.ndarray:
    r"""Check whether nominal hydrogen inventories can accommodate the occurrence evidence."""
    system = structure.system
    hydrogen = known(system.atomic_number_state) & (system.atomic_number == 1)
    edges = covalent & (hydrogen[system.edge_index[0]] ^ hydrogen[system.edge_index[1]])
    left, right = system.edge_index[:, edges]
    protons, parents = np.where(hydrogen[left], left, right), np.where(hydrogen[left], right, left)
    count = len(hydrogen)

    placed = observed_atom_mask(structure, protons)
    if not observed_only:
        placed |= (structure.coordinate_evidence[protons] == CoordinateEvidence.PREDICTED) & placed_atom_mask(
            structure, protons
        )
    bond_basis = basis(system.bond_kind_state[edges])
    declared = (
        (bond_basis == Basis.DECLARED)
        | (system.bond_connection_type[edges] >= 0)
        | np.isin(system.bond_origin[edges], (BondOrigin.CONNECTION, BondOrigin.RECIPE))
    )
    supported = (placed | declared) & (bond_basis != Basis.ASSUMED)
    implicit_basis = basis(system.implicit_hydrogens_state)
    implicit = np.where(known(system.implicit_hydrogens_state), system.implicit_hydrogens, 0)
    # An occurrence charge can entail a positive implicit H count during realization.
    occurrence_charge = known(system.formal_charge_state) & (basis(system.formal_charge_state) == Basis.DECLARED)
    stated_implicit = np.where(
        (implicit_basis == Basis.DECLARED) | ((implicit_basis == Basis.DERIVED) & occurrence_charge), implicit, 0
    )
    nominal = np.bincount(parents, minlength=count) + implicit
    supported_count = np.bincount(parents[supported], minlength=count) + stated_implicit
    implicit_known = known(system.implicit_hydrogens_state)
    matches = ((supported_count[first] <= nominal[second]) | ~implicit_known[second]) & (
        (supported_count[second] <= nominal[first]) | ~implicit_known[first]
    )
    masses = system.isotope[protons]
    labelled = supported & (masses > 0) & np.isin(parents, np.concatenate((first, second)))
    if not labelled.any():
        return matches

    # Each stated mass needs a matching mass or an unstated hydrogen on the other side.
    available = nominal - np.bincount(parents[labelled], minlength=count)
    first_excess = np.zeros(len(first), dtype=np.int64)
    second_excess = np.zeros(len(second), dtype=np.int64)
    for mass in np.unique(masses[labelled]):
        inventory = np.bincount(parents[labelled & (masses == mass)], minlength=count)
        difference = inventory[first] - inventory[second]
        first_excess += np.maximum(difference, 0)
        second_excess += np.maximum(-difference, 0)
    return (
        matches
        & ((first_excess <= available[second]) | ~implicit_known[second])
        & ((second_excess <= available[first]) | ~implicit_known[first])
    )
