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

r"""Ligand chemical graph isomorphism, stereochemistry, attachments, and automorphisms."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence, Set
from types import MappingProxyType
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components

from ...chemistry import to_rdkit_subgraph, valence_excess
from ...chemistry.rdkit import atom_symmetry_permutations, symmetry_candidates
from ...data.molecular import BondKind, BondOrigin, DefinitionScope, EntityType, MolecularSystem
from ...data.stereo import StereogroupKind, permutation_parity
from ...data.structure import Structure
from ...data.validation import pointer_to_index
from ...errors import InsufficientInformationError, ResourceLimitError, UnsupportedError
from ...provenance import Basis, basis, known
from .polymer import PHOSPHATE_ALIASES, chain_rows, component_chain_signature, polymer_component_pairs

if TYPE_CHECKING:
    from rdkit.Chem.rdchem import Mol

_AtomSlot = tuple[int, str]
_BondSlots = tuple[_AtomSlot, _AtomSlot]
_AtomMap = dict[_AtomSlot, _AtomSlot]
_StereoSite = tuple[_AtomSlot, ...]
type _AttachmentGroup = dict[tuple[_AtomSlot | None, int, str], tuple[int, int, _AttachmentStereo | None]]


class LigandGraphError(ValueError):
    r"""A ligand graph is disconnected or exceeds correspondence search bounds."""


class AttachmentMapping(NamedTuple):
    r"""Required receptor chains and their allowed reference-to-predicted matches."""

    reference: frozenset[str] = frozenset()
    predicted: frozenset[str] = frozenset()
    pairs: frozenset[tuple[str, str]] = frozenset()


class LigandAtomMapping(NamedTuple):
    r"""Ligand slots and determined boundary partners in reference-to-predicted order."""

    atoms: _AtomMap
    partners: dict[int, int]


class LigandStereo(NamedTuple):
    r"""Absolute and group-relative parity constraints on corresponding sites."""

    absolute: dict[_StereoSite, int]
    relative: list[tuple[_StereoSite, _StereoSite, bool]]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, LigandStereo):
            return NotImplemented

        def canonical(relative: list[tuple[_StereoSite, _StereoSite, bool]]):
            return sorted(
                (first, second, flipped) if first <= second else (second, first, flipped)
                for first, second, flipped in relative
            )

        return self.absolute == other.absolute and canonical(self.relative) == canonical(other.relative)

    def conflicts_with(self, other: LigandStereo) -> bool:
        r"""Check whether the combined known parities admit one configuration."""
        edges: dict[_StereoSite, list[tuple[_StereoSite, bool]]] = {}

        def connect(first: _StereoSite, second: _StereoSite, flipped: bool) -> None:
            edges.setdefault(first, []).append((second, flipped))
            edges.setdefault(second, []).append((first, flipped))

        for stereo in (self, other):
            for site, parity in stereo.absolute.items():
                connect((), site, parity == 2)
            for first, second, flipped in stereo.relative:
                connect(first, second, flipped)

        orientations: dict[_StereoSite, bool] = {}
        for site in edges:
            if site in orientations:
                continue
            frontier = [(site, False)]
            while frontier:
                current, orientation = frontier.pop()
                if current in orientations:
                    if orientations[current] != orientation:
                        return True
                    continue
                orientations[current] = orientation
                frontier.extend((neighbor, orientation ^ flipped) for neighbor, flipped in edges[current])
        return False


def ligand_instances(structure: Structure, *, include_untyped: bool = False) -> dict[str, tuple[str, ...]]:
    r"""List non-polymer, branched, and macrolide instance labels and component signatures."""
    system = structure.system
    entity = system.instance_entity
    ligand_types = (EntityType.NONPOLYMER, EntityType.BRANCHED, EntityType.MACROLIDE)
    typed = known(system.entity_type_state[entity])
    eligible = np.where(typed, np.isin(system.entity_type[entity], ligand_types), include_untyped)
    labels = system.text("instance", system.instance_symbol[eligible]).tolist()
    return {label: component_chain_signature(structure, label, "ligand") for label in labels}


def ligand_component_map(predicted: tuple[str, ...], reference: tuple[str, ...]) -> list[int]:
    r"""Map reference component positions to predicted positions in stable component-name order."""
    source = sorted(range(len(reference)), key=reference.__getitem__)
    target = sorted(range(len(predicted)), key=predicted.__getitem__)
    mapping = [0] * len(reference)
    for i, j in zip(source, target, strict=True):
        mapping[i] = j
    return mapping


def ligand_assignment_costs(scores: np.ndarray, *, maximize: bool) -> np.ndarray:
    r"""Allow exactly as many unmatched targets as the available pairs require."""
    finite = np.isfinite(scores)
    rows, columns = linear_sum_assignment(finite, maximize=True)
    unmatched = len(scores) - np.count_nonzero(finite[rows, columns])
    costs = np.where(finite, -scores if maximize else scores, np.inf)
    return np.pad(costs, ((0, 0), (0, unmatched)))


def ligand_topology(
    system: MolecularSystem, components: NDArray[np.int64], *, placed_atoms: NDArray[np.bool_] | None = None
) -> LigandTopology:
    r"""Read the named atom slots and the evidence for connections within a ligand instance."""
    start, stop, sites = _named_slots(system, components)
    atoms = slice(start, stop)
    elements = np.where(known(system.atomic_number_state[atoms]), system.atomic_number[atoms], 0)
    identities = dict(zip(sites, zip(elements.tolist(), system.isotope[atoms].tolist(), strict=True), strict=True))
    default_charge = basis(system.formal_charge_state[atoms]) == Basis.DEFAULT
    scopes = system.component_definition_scope[components]
    atom_scope = scopes[np.asarray([slot[0] for slot in sites], dtype=np.int64)]
    archive_reference_charge = (
        (atom_scope == DefinitionScope.ARCHIVE) & (basis(system.formal_charge_state[atoms]) == Basis.REFERENCE)
        if placed_atoms is not None
        else np.zeros(len(sites), dtype=bool)
    )
    unverified_reference_sites = frozenset(
        site
        for site, element, unverified in zip(sites, elements.tolist(), archive_reference_charge.tolist(), strict=True)
        if element > 1 and unverified
    )
    hydrogen_state = system.implicit_hydrogens_state[atoms]
    # Realization can add or remove template hydrogens based on the format's default charge.
    implicit_known = known(hydrogen_state) & (~default_charge | (basis(hydrogen_state) == Basis.DECLARED))
    unverified_materialized = known(hydrogen_state) & ~implicit_known

    first, second = system.edge_index
    inside = (first >= start) & (second < stop)
    kinds = np.where(known(system.bond_kind_state), system.bond_kind, 0)
    orders = np.where(known(system.bond_order_state), system.bond_order, 0)
    aromatic_known = known(system.bond_aromatic_state)
    bonds = {}
    covalent_orders = {}
    aromatic_bonds = {}
    hydrogen_sites: dict[_AtomSlot, list[tuple[_AtomSlot, int]]] = {}
    supported_hydrogens: dict[_AtomSlot, list[tuple[_AtomSlot, int]]] = {}
    verified_hydrogens: dict[_AtomSlot, list[tuple[_AtomSlot, int]]] = {}
    for row in np.flatnonzero(inside):
        i, j = first[row], second[row]
        kind, order = kinds[row], orders[row]
        left, right = int(i) - start, int(j) - start
        if elements[left] != 1 and elements[right] != 1:
            a, b = sites[left], sites[right]
            edge = min(a, b), max(a, b)
            bonds[edge] = int(kind)
            if kind == BondKind.COVALENT and order:
                covalent_orders[edge] = int(order)
            if aromatic_known[row]:
                aromatic_bonds[edge] = bool(system.bond_aromatic[row])
        elif kind == BondKind.COVALENT and (elements[left] == 1) != (elements[right] == 1):
            h, heavy = (left, right) if elements[left] == 1 else (right, left)
            entry = (sites[h], int(system.isotope[start + h]))
            hydrogen_sites.setdefault(sites[heavy], []).append(entry)
            bond_basis = basis(system.bond_kind_state[row])
            declared = (
                bond_basis == Basis.DECLARED
                or system.bond_connection_type[row] >= 0
                or system.bond_origin[row] in (BondOrigin.CONNECTION, BondOrigin.RECIPE)
            )
            placed = (
                bool(placed_atoms[start + h])
                if placed_atoms is not None
                else basis(system.atomic_number_state[start + h]) != Basis.REFERENCE
            )
            if (placed or declared or not unverified_materialized[heavy]) and bond_basis != Basis.ASSUMED:
                supported_hydrogens.setdefault(sites[heavy], []).append(entry)
            if (
                placed or declared or not (unverified_materialized[heavy] or archive_reference_charge[heavy])
            ) and bond_basis != Basis.ASSUMED:
                verified_hydrogens.setdefault(sites[heavy], []).append(entry)

    first_inside = (start <= first) & (first < stop)
    second_inside = (start <= second) & (second < stop)
    cross = (first_inside ^ second_inside) & (kinds == BondKind.COVALENT)
    ends = np.where(first_inside[cross], first[cross], second[cross])
    partners = np.where(first_inside[cross], second[cross], first[cross])
    attachments = {
        (sites[end - start], int(partner)): int(order)
        for end, partner, order in zip(ends, partners, orders[cross], strict=True)
    }

    instance = np.searchsorted(system.instance_component_ptr, components[0], side="right") - 1
    exterior = (start <= system.external_atom) & (system.external_atom < stop)
    return LigandTopology(
        system,
        start,
        identities,
        bonds,
        covalent_orders,
        aromatic_bonds,
        hydrogen_sites,
        supported_hydrogens,
        {
            slot: int(count) if state else None
            for slot, count, state in zip(sites, system.implicit_hydrogens[atoms], implicit_known, strict=True)
        },
        attachments,
        _attachment_stereo(system, cross, start, sites),
        system.component_heavy_atoms_complete[components],
        system.component_hydrogens_complete[components],
        system.component_topology_complete[components],
        bool(system.instance_connections_complete[instance]),
        bool(system.instance_connections_complete[instance])
        and not (exterior & (system.external_kind != BondKind.COORDINATION)).any()
        and not ((first_inside ^ second_inside) & (kinds == 0)).any(),
        _ligand_molecule(system, np.arange(start, stop, dtype=np.int64)),
        unverified_reference_sites,
        verified_hydrogens,
    )


def ligand_atom_mappings(
    predicted: LigandTopology, reference: LigandTopology, component_map: Sequence[int]
) -> Iterator[LigandAtomMapping]:
    r"""Certify each determined reference-to-predicted atom correspondence or keep compatible partial sites."""
    first, second = reference.molecule, predicted.molecule
    named = {slot: (component_map[slot[0]], slot[1]) for slot in reference.atoms}
    has_unverified_reference = bool(reference.unverified_reference_sites or predicted.unverified_reference_sites)
    if first is None or second is None or len(reference.attachments) != len(predicted.attachments):
        yielded = False
        for mapping in _partial_mappings(reference, predicted, component_map, named):
            yielded = True
            yield mapping
        if not yielded and has_unverified_reference:
            yield from _partial_mappings(reference, predicted, component_map, named, relax_archive_reference=True)
        return
    if first.GetNumAtoms() != second.GetNumAtoms():
        return
    if _valence_conflict(first, second):
        if has_unverified_reference:
            yield from _partial_mappings(reference, predicted, component_map, named, relax_archive_reference=True)
        return

    reference_slots, predicted_slots = tuple(reference.atoms), tuple(predicted.atoms)
    left = [(atom.GetAtomicNum() > 0, atom.GetIntProp("source_index")) for atom in first.GetAtoms()]
    right = [(atom.GetAtomicNum() > 0, atom.GetIntProp("source_index")) for atom in second.GetAtoms()]
    if not reference.attachments and not reference.conflicts_with(predicted, component_map):
        predicted_indices = {predicted_slots[b - predicted.start]: i for i, (_, b) in enumerate(right)}
        match = tuple(predicted_indices.get(named[reference_slots[a - reference.start]], -1) for _, a in left)
        if -1 not in match and _mapped_valence_equal(first, second, match):
            parents = {a: b for a, b in named.items() if reference.atoms[a][0] > 1}
            pairs = _hydrogen_pairs(reference, predicted, parents)
            if pairs is not None:
                yield LigandAtomMapping(named | pairs, {})

    for matches in _valence_match_groups(first, second):
        accepted = False
        for match in matches:
            mapped = [(real, a, right[index][1]) for (real, a), index in zip(left, match, strict=True)]
            atom_map = {
                reference_slots[a - reference.start]: predicted_slots[b - predicted.start]
                for real, a, b in mapped
                if real
            }
            if not _isotopes_match(reference, predicted, atom_map):
                continue
            pairs = _hydrogen_pairs(reference, predicted, atom_map)
            if pairs is not None:
                partners = {a: b for real, a, b in mapped if not real}
                accepted = True
                yield LigandAtomMapping(atom_map | pairs, partners)
        if accepted:
            return


def ligand_attachment_mapping(
    predicted: Structure,
    predicted_ligand: LigandTopology,
    reference: Structure,
    reference_ligand: LigandTopology,
    mapping: LigandAtomMapping,
) -> AttachmentMapping | None:
    r"""Find receptor correspondence options that preserve declared covalent attachments."""
    ref_count, pred_count = len(reference_ligand.attachments), len(predicted_ligand.attachments)
    if (reference_ligand.attachments_complete and pred_count > ref_count) or (
        predicted_ligand.attachments_complete and ref_count > pred_count
    ):
        return None
    if not ref_count or not pred_count:
        return AttachmentMapping()

    ref_groups = _attachment_groups(reference, reference_ligand, mapping.atoms)
    pred_groups = _attachment_groups(predicted, predicted_ligand)
    required_ref: dict[str, _AttachmentGroup] = {}
    required_pred: dict[str, _AttachmentGroup] = {}
    if not mapping.partners and not reference_ligand.attachments_complete and not predicted_ligand.attachments_complete:
        closed_ref = {mapping.atoms.get(site) for site in _saturated_attachment_sites(reference_ligand)}
        closed_pred = _saturated_attachment_sites(predicted_ligand)
        stereo_sites = _attachment_stereo_sites(ref_groups) & _attachment_stereo_sites(pred_groups)
        required_ref = _filter_attachments(ref_groups, closed_pred, stereo_sites)
        required_pred = _filter_attachments(pred_groups, closed_ref, stereo_sites)
    elif predicted_ligand.attachments_complete:
        required_ref = ref_groups
    else:
        required_pred = pred_groups

    reverse_partners = {b: a for a, b in mapping.partners.items()}
    pairs = frozenset(
        (label, candidate)
        for label, ref_links in ref_groups.items()
        for candidate, pred_links in pred_groups.items()
        if (label in required_ref or candidate in required_pred)
        and (
            label not in required_ref
            or _attachment_chain_matches(
                reference, label, required_ref[label], predicted, candidate, pred_links, mapping.partners
            )
        )
        and (
            candidate not in required_pred
            or _attachment_chain_matches(
                predicted, candidate, required_pred[candidate], reference, label, ref_links, reverse_partners
            )
        )
    )
    return AttachmentMapping(frozenset(required_ref), frozenset(required_pred), pairs)


def ligand_stereo_partners(
    predicted: LigandTopology, reference: LigandTopology, mapping: LigandAtomMapping
) -> dict[int, int]:
    r"""Map known external stereo neighbors even when only local valence is available."""
    if mapping.partners or not reference.attachments or not predicted.attachments:
        return mapping.partners

    def single_links(topology: LigandTopology) -> dict[_AtomSlot, int]:
        saturated = set() if topology.attachments_complete else _saturated_attachment_sites(topology)
        links: dict[_AtomSlot, list[int]] = defaultdict(list)
        for site, partner in topology.attachments:
            if topology.attachments_complete or site in saturated:
                links[site].append(partner)
        return {site: partners[0] for site, partners in links.items() if len(partners) == 1}

    left, right = single_links(reference), single_links(predicted)
    candidates = {(left[a], right[b]) for a, b in mapping.atoms.items() if a in left and b in right}
    first, second = Counter(p for p, _ in candidates), Counter(q for _, q in candidates)
    return {p: q for p, q in candidates if first[p] == second[q] == 1}


def ligand_stereo(
    system: MolecularSystem,
    components: NDArray[np.int64],
    *,
    atom_map: _AtomMap | None = None,
    partners: Mapping[int, int] | None = None,
) -> LigandStereo:
    r"""Read every known absolute or relative configuration on comparable sites."""
    start, stop, sites = _named_slots(system, components)
    if atom_map is not None:
        sites = [atom_map.get(slot, slot) for slot in sites]
    partners = {} if partners is None else partners

    def site(atom: int) -> _AtomSlot:
        if atom in partners:
            return (-2 - partners[atom], "attachment")
        return (-1, "") if atom == -1 else sites[atom - start]

    def in_scope(atom: int) -> bool:
        return start <= atom < stop or atom in partners

    def explicit_hydrogen(atom: int) -> bool:
        return atom >= 0 and bool(system.atomic_number[atom] == 1 and known(system.atomic_number_state[atom]))

    def tetrahedral_site(atom: int, implicit_hydrogens: int, unique_hydrogen: bool) -> _AtomSlot:
        r"""Compare explicit and implicit hydrogen without treating a lone pair as hydrogen."""
        if atom == -1:
            return (-1, {0: "lone pair", 1: "H"}.get(implicit_hydrogens, ""))
        if explicit_hydrogen(atom) and (unique_hydrogen or system.isotope[atom] == 0):
            return (-1, "H")
        return site(atom)

    centres = system.stereocentre_atom
    specified = known(system.stereocentre_state) & (start <= centres) & (centres < stop)
    tetrahedral: dict[int, tuple[_StereoSite, int]] = {}
    for row in np.flatnonzero(specified):
        centre = int(centres[row])
        slots = system.stereocentre_neighbors[row].tolist()
        if all(atom == -1 or in_scope(atom) for atom in slots):
            charge_state = system.formal_charge_state[centre]
            hydrogen_state = system.implicit_hydrogens_state[centre]
            implicit_known = known(hydrogen_state) & (
                (basis(charge_state) != Basis.DEFAULT) | (basis(hydrogen_state) == Basis.DECLARED)
            )
            implicit = int(system.implicit_hydrogens[centre]) if implicit_known else -1
            unique_hydrogen = sum(explicit_hydrogen(atom) for atom in slots) + (-1 in slots and implicit == 1) == 1
            neighbors = [tetrahedral_site(atom, implicit, unique_hydrogen) for atom in slots]
            order = np.array(sorted(range(len(neighbors)), key=neighbors.__getitem__))
            key = (site(centre), *(neighbors[i] for i in order))
            value = int(system.stereocentre_parity[row])
            tetrahedral[row] = (key, 3 - value if permutation_parity(order) else value)

    relative: list[tuple[_StereoSite, _StereoSite, bool]] = []
    for index in np.flatnonzero(system.stereogroup_kind != StereogroupKind.ABS):
        start_group, stop_group = system.stereogroup_ptr[index : index + 2]
        rows = system.stereogroup_member[start_group:stop_group]
        members = [tetrahedral.pop(row) for row in rows if row in tetrahedral]
        if members:
            anchor, parity = members[0]
            relative.extend((anchor, site, parity != value) for site, value in members[1:])
    absolute = dict(tetrahedral.values())

    ends = system.edge_index[:, system.stereobond_edge].T
    bonds = known(system.stereobond_state) & ((start <= ends) & (ends < stop)).all(axis=1)
    rows = np.flatnonzero(bonds)
    bond_neighbors: dict[int, list[int]] = {atom: [] for atom in ends[rows].ravel().tolist()}
    if bond_neighbors:
        covalent = known(system.bond_kind_state) & (system.bond_kind == BondKind.COVALENT)
        for a, b in system.edge_index[:, covalent].T.tolist():
            if a in bond_neighbors and in_scope(b):
                bond_neighbors[a].append(b)
            if b in bond_neighbors and in_scope(a):
                bond_neighbors[b].append(a)

    def selector(end: int, other: int, selected: int) -> int:
        r"""Prefer named heavy neighbors so explicit hydrogens do not change the comparison."""
        candidates = [selected, *(atom for atom in bond_neighbors[end] if atom != other)]
        return min(candidates, key=lambda atom: (system.atomic_number[atom] == 1, site(atom)))

    for row in rows:
        refs = system.stereobond_reference[row].tolist()
        if all(in_scope(atom) for atom in refs):
            a, b = ends[row].tolist()
            selected_a, selected_b = selector(a, b, refs[0]), selector(b, a, refs[1])
            left, right = site(a), site(b)
            first, second = site(selected_a), site(selected_b)
            key = (left, right, first, second) if left < right else (right, left, second, first)
            value = int(system.stereobond_value[row])
            absolute[key] = _change_bond_references(value, selected_a != refs[0], selected_b != refs[1])
    return LigandStereo(absolute, relative)


def ligand_atom_permutations(
    system: MolecularSystem, atoms: NDArray[np.integer], *, observed_atoms: NDArray[np.bool_] | None = None
) -> NDArray[np.int64]:
    r"""
    Enumerate chemically supported permutations of the ligand's heavy atom slots.

    Include unmeasured heavy atom slots when the topology is complete. Search the
    whole connected graph of a complete ligand without fixing its component cuts. The graph
    preserves bond order, hydrogen count, isotope, charge and known stereochemistry.
    Incomplete ligands can retain local symmetries supported by their known graph.
    Unresolved neighborhoods and external connections stay fixed.
    """
    width = len(atoms)
    positions = np.full(len(system.atom_symbol), -1, dtype=np.int64)
    positions[atoms] = np.arange(width)
    owner = pointer_to_index(system.component_atom_ptr)
    components = np.unique(owner[atoms])
    complete = (
        system.component_topology_complete[components] & system.component_heavy_atoms_complete[components]
    ).all()
    if complete:
        edges = positions[system.edge_index]
        edges = edges[:, (edges >= 0).all(axis=0)]
        graph = coo_array((np.ones(edges.shape[1], dtype=bool), (edges[0], edges[1])), shape=(width, width))
        if connected_components(graph, directed=False, return_labels=False) != 1:
            raise LigandGraphError("The ligand atom graph must be connected")

    max_permutations = 100_000
    try:
        if complete and len(components) > 1 and system.component_hydrogens_complete[components].all():
            instances = pointer_to_index(system.instance_component_ptr)[components]
            if system.instance_connections_complete[instances].all():
                domain = np.flatnonzero(np.isin(owner, components))
                rows = atom_symmetry_permutations(system, domain, resonance=True, max_mappings=max_permutations)
                mappings = positions[rows[:, np.searchsorted(domain, atoms)]]
                return np.unique(mappings[(mappings >= 0).all(axis=1)], axis=0)
        symmetry, _ = symmetry_candidates(
            system,
            components,
            resonance=True,
            pinned=np.zeros(len(positions), dtype=bool),
            max_mappings=max_permutations,
            allow_partial=True,
            observed_atoms=observed_atoms,
        )
    except ResourceLimitError as error:
        raise LigandGraphError(f"Ligand graph has more than {max_permutations} atom correspondences") from error

    permutations = np.arange(width, dtype=np.int64)[None, :]
    for group in range(len(symmetry.component)):
        start, stop = symmetry.atoms_ptr[group : group + 2]
        first, last = symmetry.permutation_ptr[group : group + 2]
        columns = positions[symmetry.atoms[start:stop]]
        heavy = columns >= 0
        mappings = positions[symmetry.permutation[first:last].reshape(-1, stop - start)[:, heavy]]
        mappings = np.unique(mappings[(mappings >= 0).all(axis=1)], axis=0)
        if len(permutations) * len(mappings) > max_permutations:
            raise LigandGraphError(f"Ligand graph has more than {max_permutations} atom correspondences")
        count = len(permutations)
        permutations = np.repeat(permutations, len(mappings), axis=0)
        permutations[:, columns[heavy]] = np.tile(mappings, (count, 1))
    return permutations


class LigandTopology(NamedTuple):
    r"""Named ligand graph with separate completeness claims for atoms and connections."""

    system: MolecularSystem
    start: int
    atoms: dict[_AtomSlot, tuple[int, int]]
    bonds: dict[_BondSlots, int]
    covalent_orders: dict[_BondSlots, int]
    aromatic_bonds: dict[_BondSlots, bool]
    hydrogen_sites: dict[_AtomSlot, list[tuple[_AtomSlot, int]]]
    supported_hydrogens: dict[_AtomSlot, list[tuple[_AtomSlot, int]]]
    implicit_hydrogens: dict[_AtomSlot, int | None]
    attachments: dict[tuple[_AtomSlot, int], int]
    attachment_stereo: dict[tuple[_AtomSlot, int], _AttachmentStereo]
    heavy_complete: NDArray[np.bool_]
    hydrogens_complete: NDArray[np.bool_]
    topology_complete: NDArray[np.bool_]
    connections_complete: bool
    attachments_complete: bool
    molecule: Mol | None
    unverified_reference_sites: frozenset[_AtomSlot] = frozenset()
    verified_hydrogens: Mapping[_AtomSlot, list[tuple[_AtomSlot, int]]] = MappingProxyType({})

    def conflicts_with(
        self, other: LigandTopology, component_map: Sequence[int], mapping: _AtomMap | None = None
    ) -> bool:
        r"""Check both directions because one occurrence may have incomplete evidence."""
        inverse = {ordinal: index for index, ordinal in enumerate(component_map)}
        mapping = {} if mapping is None else mapping
        reverse = {b: a for a, b in mapping.items()}
        for source, target, rows, slots in (
            (self, other, dict(enumerate(component_map)), mapping),
            (other, self, inverse, reverse),
        ):

            def mapped(site: _AtomSlot, rows=rows, slots=slots) -> _AtomSlot:
                return slots.get(site, (rows[site[0]], site[1]))

            for site, (element, isotope) in source.atoms.items():
                slot = mapped(site)
                if slot in target.atoms:
                    atomic_number, mass = target.atoms[slot]
                    if (element and atomic_number and element != atomic_number) or (
                        isotope and mass and isotope != mass
                    ):
                        return True
                elif element > 1 and target.heavy_complete[slot[0]]:
                    return True
            for (a, b), kind in source.bonds.items():
                left, right = mapped(a), mapped(b)
                other_kind = target.bonds.get((min(left, right), max(left, right)))
                if other_kind is not None:
                    if kind and other_kind and kind != other_kind:
                        return True
                elif left in target.atoms and right in target.atoms:
                    same_component = left[0] == right[0]
                    complete = target.topology_complete[left[0]] if same_component else target.connections_complete
                    if complete:
                        return True
        return False


def _partial_mappings(
    reference: LigandTopology,
    predicted: LigandTopology,
    component_map: Sequence[int],
    named: _AtomMap,
    *,
    relax_archive_reference: bool = False,
) -> Iterator[LigandAtomMapping]:
    r"""Enumerate compatible partial-valence mappings with optional archive-CCD protonation relaxation."""
    parents = {a: b for a, b in named.items() if reference.atoms[a][0] > 1 and b in predicted.atoms}
    conflict = reference.conflicts_with(predicted, component_map)
    for local in _partial_valence_mappings(
        reference,
        predicted,
        component_map,
        parents,
        require_remap=conflict,
        relax_archive_reference=relax_archive_reference,
    ):
        if not _isotopes_match(reference, predicted, local):
            continue
        pairs = _hydrogen_pairs(reference, predicted, local, relax_archive_reference=relax_archive_reference)
        if pairs is not None and not reference.conflicts_with(predicted, component_map, local | pairs):
            yield LigandAtomMapping(named | local | pairs, {})


def _named_slots(system: MolecularSystem, components: NDArray[np.int64]) -> tuple[int, int, list[_AtomSlot]]:
    r"""Index a contiguous ligand instance by local component ordinal and atom name."""
    offsets = system.component_atom_ptr[components[0] : components[-1] + 2]
    start, stop = int(offsets[0]), int(offsets[-1])
    owners = pointer_to_index(offsets - start)
    names = system.text("atom", system.atom_symbol[start:stop])
    return start, stop, list(zip(owners.tolist(), names.tolist(), strict=True))


def _attachment_stereo(
    system: MolecularSystem, cross: NDArray[np.bool_], start: int, slots: Sequence[_AtomSlot]
) -> dict[tuple[_AtomSlot, int], _AttachmentStereo]:
    r"""Read known cross-bond stereo in ligand-to-receptor order."""
    rows = np.flatnonzero(known(system.stereobond_state) & cross[system.stereobond_edge])
    if not rows.size:
        return {}
    stop = start + len(slots)
    ends = system.edge_index[:, system.stereobond_edge[rows]].T.tolist()
    neighbors: dict[int, list[int]] = {atom: [] for edge in ends for atom in edge}
    covalent = known(system.bond_kind_state) & (system.bond_kind == BondKind.COVALENT)
    adjacent = np.isin(system.edge_index, list(neighbors)).any(axis=0)
    for first, second in system.edge_index[:, covalent & adjacent].T.tolist():
        if first in neighbors:
            neighbors[first].append(second)
        if second in neighbors:
            neighbors[second].append(first)

    stereo = {}
    for row, (first, second) in zip(rows, ends, strict=True):
        ligand_ref, receptor_ref = system.stereobond_reference[row].tolist()
        if not start <= first < stop:
            first, second = second, first
            ligand_ref, receptor_ref = receptor_ref, ligand_ref
        ligand = {
            slots[atom - start]: atom != ligand_ref for atom in {*neighbors[first], ligand_ref} if start <= atom < stop
        }
        receptor_atoms = np.asarray(
            sorted(atom for atom in {*neighbors[second], receptor_ref} if atom >= 0 and not start <= atom < stop),
            dtype=np.int64,
        )
        components = np.searchsorted(system.component_atom_ptr, receptor_atoms, side="right") - 1
        names = system.reference_atom_names()[receptor_atoms].tolist()
        receptor = {
            (int(component), PHOSPHATE_ALIASES.get(name, name), int(system.atomic_number[atom])): atom != receptor_ref
            for atom, component, name in zip(receptor_atoms, components, names, strict=True)
            if known(system.atomic_number_state[atom])
        }
        stereo[slots[first - start], second] = _AttachmentStereo(int(system.stereobond_value[row]), ligand, receptor)
    return stereo


def _change_bond_references(value: int, first_changed: bool, second_changed: bool) -> int:
    r"""Cis/trans parity reverses when exactly one endpoint changes reference."""
    return 3 - value if first_changed != second_changed else value


def _attachment_groups(
    structure: Structure, ligand: LigandTopology, atom_map: _AtomMap | None = None
) -> dict[str, _AttachmentGroup]:
    r"""Index recorded attachments by their partner chain, component row, and atom name."""
    system = structure.system
    atoms = np.asarray([partner for _, partner in ligand.attachments], dtype=np.int64)
    component = np.searchsorted(system.component_atom_ptr, atoms, side="right") - 1
    refs = system.component_refs(component)
    names = system.reference_atom_names()[atoms]
    groups: dict[str, _AttachmentGroup] = {}
    for ((slot, partner), order), row, part, name in zip(
        ligand.attachments.items(), component, refs, names.tolist(), strict=True
    ):
        mapped = slot if atom_map is None else atom_map.get(slot)
        stereo = ligand.attachment_stereo.get((slot, partner))
        if stereo is not None and atom_map is not None:
            stereo = stereo._replace(
                ligand_neighbors={
                    atom_map[atom]: flip for atom, flip in stereo.ligand_neighbors.items() if atom in atom_map
                }
            )
        groups.setdefault(part.instance, {})[mapped, row, PHOSPHATE_ALIASES.get(name, name)] = (order, partner, stereo)
    return groups


def _saturated_attachment_sites(topology: LigandTopology) -> set[_AtomSlot]:
    r"""Find recorded attachment sites with no remaining known covalent valence."""
    valence = valence_excess(topology.system)
    saturated = set(valence.atom[known(valence.state) & (valence.excess >= 0)].tolist())
    attached = {site for site, _ in topology.attachments}
    return {site for i, site in enumerate(topology.atoms) if site in attached and topology.start + i in saturated}


def _filter_attachments(
    groups: dict[str, _AttachmentGroup], sites: Set[_AtomSlot | None], stereo_sites: Set[_AtomSlot | None]
) -> dict[str, _AttachmentGroup]:
    r"""Keep requirements backed by saturated valence or paired stereo declarations."""
    return {
        chain: required
        for chain, links in groups.items()
        if (
            required := {
                key: bond
                for key, bond in links.items()
                if key[0] in sites or (key[0] in stereo_sites and bond[2] is not None)
            }
        )
    }


def _attachment_stereo_sites(groups: Mapping[str, _AttachmentGroup]) -> set[_AtomSlot | None]:
    r"""Find ligand attachment slots with declared stereo evidence."""
    return {slot for links in groups.values() for (slot, _, _), (_, _, stereo) in links.items() if stereo is not None}


def _attachment_chain_matches(
    reference: Structure,
    label: str,
    expected: _AttachmentGroup,
    model: Structure,
    candidate: str,
    actual: _AttachmentGroup,
    partners: dict[int, int],
) -> bool:
    r"""Compare attachment positions on the same polymer correspondence used for scoring."""
    paired = polymer_component_pairs(reference, chain_rows(reference, label), model, chain_rows(model, candidate))
    if paired is None:
        return False
    rows = dict(zip(*paired, strict=True))
    for (ligand_slot, row, name), (order, partner, stereo) in expected.items():
        counterpart = actual.get((ligand_slot, rows.get(row, -1), name))
        if counterpart is None:
            return False
        other_order, other_partner, other_stereo = counterpart
        if (order and other_order and order != other_order) or partners.get(partner, other_partner) != other_partner:
            return False
        if stereo is not None and other_stereo is not None and _attachment_stereo_conflicts(stereo, other_stereo, rows):
            return False
    return True


def _attachment_stereo_conflicts(
    reference: _AttachmentStereo, model: _AttachmentStereo, receptor_rows: Mapping[int, int]
) -> bool:
    r"""Compare a cross bond using a shared reference neighbor at each mapped endpoint."""
    ligand_flip = _shared_reference_flip(reference.ligand_neighbors, model.ligand_neighbors)
    receptor = {
        (receptor_rows[row], name, element): flip
        for (row, name, element), flip in reference.receptor_neighbors.items()
        if row in receptor_rows
    }
    receptor_flip = _shared_reference_flip(receptor, model.receptor_neighbors)
    return (
        ligand_flip is not None
        and receptor_flip is not None
        and _change_bond_references(reference.value, ligand_flip, receptor_flip) != model.value
    )


def _shared_reference_flip[Site](reference: Mapping[Site, bool], model: Mapping[Site, bool]) -> bool | None:
    r"""Return the reference change shared by the mapped neighbors, if determined."""
    changes = {flip != model[site] for site, flip in reference.items() if site in model}
    return changes.pop() if len(changes) == 1 else None


def _hydrogen_pairs(
    reference: LigandTopology,
    model: LigandTopology,
    mapping: _AtomMap,
    *,
    relax_archive_reference: bool = False,
) -> _AtomMap | None:
    r"""Check known hydrogen isotopes under mapped parents, allowing unstated isotopes on either side."""
    pairs: _AtomMap = {}
    for a, b in mapping.items():
        relax_left = (
            relax_archive_reference
            and a in reference.unverified_reference_sites
            and b not in model.unverified_reference_sites
        )
        relax_right = (
            relax_archive_reference
            and b in model.unverified_reference_sites
            and a not in reference.unverified_reference_sites
        )
        first = (reference.verified_hydrogens if relax_left else reference.supported_hydrogens).get(a, [])
        second = (model.verified_hydrogens if relax_right else model.supported_hydrogens).get(b, [])
        left = Counter(mass for _, mass in first if mass)
        right = Counter(mass for _, mass in second if mass)
        left_total = len(reference.hydrogen_sites.get(a, ()))
        right_total = len(model.hydrogen_sites.get(b, ()))
        left_count = None if relax_left else reference.implicit_hydrogens[a]
        right_count = None if relax_right else model.implicit_hydrogens[b]
        if (
            reference.topology_complete[a[0]]
            and reference.hydrogens_complete[a[0]]
            and left_count is not None
            and (right - left).total() > left_total - left.total() + left_count
        ):
            return None
        if (
            model.topology_complete[b[0]]
            and model.hydrogens_complete[b[0]]
            and right_count is not None
            and (left - right).total() > right_total - right.total() + right_count
        ):
            return None
        for mass in left.keys() & right.keys():
            pairs.update(zip((slot for slot, i in first if i == mass), (slot for slot, j in second if j == mass)))
    return pairs


def _isotopes_match(reference: LigandTopology, model: LigandTopology, mapping: _AtomMap) -> bool:
    r"""Preserve isotopes when both mapped heavy atoms declare them."""
    return all(
        not (reference.atoms[a][1] and model.atoms[b][1]) or reference.atoms[a][1] == model.atoms[b][1]
        for a, b in mapping.items()
    )


def _partial_valence_mappings(
    reference: LigandTopology,
    model: LigandTopology,
    component_map: Sequence[int],
    parents: _AtomMap,
    *,
    require_remap: bool,
    relax_archive_reference: bool = False,
) -> Iterator[_AtomMap]:
    r"""Check literal evidence and allow resonance only for a projected fragment."""

    def port_orders(topology: LigandTopology) -> dict[_AtomSlot, Counter[int]]:
        orders: dict[_AtomSlot, Counter[int]] = defaultdict(Counter)
        for (site, _), order in topology.attachments.items():
            orders[site][order] += 1
        return orders

    def unresolved_sites(topology: LigandTopology) -> set[_AtomSlot]:
        sites = {
            site
            for edge, kind in topology.bonds.items()
            if not kind or (kind == BondKind.COVALENT and edge not in topology.covalent_orders)
            for site in edge
        }
        return sites | {site for (site, _), order in topology.attachments.items() if not order}

    left_ports, right_ports = port_orders(reference), port_orders(model)
    # An unmatched boundary bond can change the hydrogen count at its endpoint.
    common = {site: other for site, other in parents.items() if left_ports.get(site) == right_ports.get(other)}
    left_unresolved, right_unresolved = unresolved_sites(reference), unresolved_sites(model)
    left_sites, right_sites = tuple(reference.atoms), tuple(model.atoms)
    left_rows = {site: reference.start + i for i, site in enumerate(left_sites)}
    right_rows = {site: model.start + i for i, site in enumerate(right_sites)}

    def atom_valences(
        topology: LigandTopology, rows: Mapping[_AtomSlot, int]
    ) -> dict[_AtomSlot, tuple[int | None, int | None]]:
        charges = _charge_evidence(topology.system, slice(topology.start, topology.start + len(rows)))
        return {
            site: (
                int(topology.system.formal_charge[row]) if charges[row - topology.start] else None,
                (
                    len(topology.hydrogen_sites.get(site, ())) + hydrogens
                    if (hydrogens := topology.implicit_hydrogens[site]) is not None
                    and topology.hydrogens_complete[site[0]]
                    else None
                ),
            )
            for site, row in rows.items()
        }

    left_valences, right_valences = atom_valences(reference, left_rows), atom_valences(model, right_rows)

    stated_left = _ValenceFacts(left_valences, reference.covalent_orders, reference.aromatic_bonds)
    stated_right = _ValenceFacts(right_valences, model.covalent_orders, model.aromatic_bonds)

    def compatible(
        mapping: _AtomMap,
        projected: Set[_AtomSlot] = frozenset(),
        *,
        first: _ValenceFacts = stated_left,
        second: _ValenceFacts = stated_right,
    ) -> bool:
        for site, partner in mapping.items():
            if site in projected or left_ports.get(site) != right_ports.get(partner):
                continue
            relax_left = (
                relax_archive_reference
                and site in reference.unverified_reference_sites
                and partner not in model.unverified_reference_sites
            )
            relax_right = (
                relax_archive_reference
                and partner in model.unverified_reference_sites
                and site not in reference.unverified_reference_sites
            )
            a = (None, None) if relax_left else first.atoms.get(site, (None, None))
            b = (None, None) if relax_right else second.atoms.get(partner, (None, None))
            if any(left is not None and right is not None and left != right for left, right in zip(a, b, strict=True)):
                return False
            # Known bonded hydrogens remain a lower bound when the total is unknown.
            left_hydrogens = reference.verified_hydrogens if relax_left else reference.supported_hydrogens
            right_hydrogens = model.verified_hydrogens if relax_right else model.supported_hydrogens
            if (b[1] is not None and len(left_hydrogens.get(site, ())) > b[1]) or (
                a[1] is not None and len(right_hydrogens.get(partner, ())) > a[1]
            ):
                return False
        for u, v in first.bonds.keys() | first.aromatic_bonds.keys():
            # Projected atoms also carry all their known boundary bonds as explicit caps.
            if u in projected or v in projected or u not in mapping or v not in mapping:
                continue
            mapped_u, mapped_v = sorted((mapping[u], mapping[v]))
            mapped_bond = (mapped_u, mapped_v)
            aromatic, other_aromatic = first.aromatic_bonds.get((u, v)), second.aromatic_bonds.get(mapped_bond)
            if aromatic is not None and other_aromatic is not None and aromatic != other_aromatic:
                return False
            order, other_order = first.bonds.get((u, v)), second.bonds.get(mapped_bond)
            if (
                not (aromatic and other_aromatic)
                and order is not None
                and other_order is not None
                and order != other_order
            ):
                return False
        return True

    if not require_remap and compatible(parents):
        yield parents
        return

    # Cap known connections to excluded sites without projecting their unknown bonds.
    shared = [
        site
        for site, other in common.items()
        if site not in left_unresolved
        and other not in right_unresolved
        and left_valences[site][0] is not None
        and right_valences[other][0] is not None
        and reference.implicit_hydrogens[site] is not None
        and model.implicit_hydrogens[other] is not None
    ]

    def project(topology: LigandTopology, sites: Sequence[_AtomSlot], rows: dict[_AtomSlot, int]) -> Mol | None:
        selected = [*sites, *(h for site in sites for h, _ in topology.hydrogen_sites.get(site, ()))]
        return _ligand_molecule(topology.system, np.asarray([rows[site] for site in selected], dtype=np.int64))

    first_mol = project(reference, shared, left_rows)
    second_mol = project(model, [common[site] for site in shared], right_rows)

    def fragment_sites(mol: Mol, topology: LigandTopology, sites: tuple[_AtomSlot, ...]) -> list[_AtomSlot | None]:
        indices = [atom.GetIntProp("source_index") - topology.start for atom in mol.GetAtoms()]
        return [sites[index] if 0 <= index < len(sites) else None for index in indices]

    if first_mol is not None and second_mol is not None and first_mol.GetNumAtoms() == second_mol.GetNumAtoms():
        selected_left = fragment_sites(first_mol, reference, left_sites)
        selected_right = fragment_sites(second_mol, model, right_sites)
        allowed = set(shared)
        for group in _valence_match_groups(first_mol, second_mol):
            for match in group:
                remap = {
                    site: other
                    for site, index in zip(selected_left, match, strict=True)
                    if site is not None and (other := selected_right[index]) is not None
                }
                if any(
                    (site is None) != (selected_right[index] is None)
                    or (site is not None and site not in allowed and parents.get(site) != selected_right[index])
                    for site, index in zip(selected_left, match, strict=True)
                ):
                    continue
                candidate = parents | {site: remap[site] for site in shared}
                if compatible(candidate, allowed):
                    yield candidate

    left_forms, right_forms = None, None
    for candidate in _heavy_connectivity_mappings(reference, model, component_map):
        if compatible(candidate):
            yield candidate
            continue
        # A single complete molecule can also witness a resonance form matching
        # the other side's known facts when its incomplete graph cannot project.
        if left_forms is None:
            left_forms = tuple(_resonance_valences(reference))
            right_forms = tuple(_resonance_valences(model))
        assert right_forms is not None
        if any(compatible(candidate, first=form) for form in left_forms) or any(
            compatible(candidate, second=form) for form in right_forms
        ):
            yield candidate


def _resonance_valences(topology: LigandTopology) -> Iterator[_ValenceFacts]:
    r"""Read atom and bond claims from resonance forms of a determined ligand."""
    from rdkit.Chem import BondType

    if topology.molecule is None:
        return
    slots = tuple(topology.atoms)
    for form in _resonance_forms(topology.molecule):
        sites = {
            atom.GetIdx(): slots[atom.GetIntProp("source_index") - topology.start]
            for atom in form.GetAtoms()
            if atom.GetAtomicNum() > 1
        }
        atoms = {
            sites[atom.GetIdx()]: (atom.GetFormalCharge(), atom.GetTotalNumHs())
            for atom in form.GetAtoms()
            if atom.GetIdx() in sites
        }
        bonds = {}
        aromatic = {}
        for bond in form.GetBonds():
            start, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if start not in sites or end not in sites or bond.GetBondType() == BondType.DATIVE:
                continue
            a, b = sorted((sites[start], sites[end]))
            aromatic[a, b] = bond.GetIsAromatic()
            if not aromatic[a, b]:
                bonds[a, b] = int(bond.GetBondTypeAsDouble())
        yield _ValenceFacts(atoms, bonds, aromatic)


def _heavy_connectivity_mappings(
    reference: LigandTopology, model: LigandTopology, component_map: Sequence[int]
) -> Iterator[_AtomMap]:
    r"""Find atom renamings witnessed by the shared stated heavy-atom connectivity."""
    import torch
    from multimolecule.graph import ResourceLimitError as GraphSearchLimit
    from multimolecule.graph import UndirectedGraph, isomorphisms

    def graph(topology: LigandTopology) -> tuple[list[_AtomSlot], UndirectedGraph]:
        atoms = [site for site, (element, _) in topology.atoms.items() if element > 1]
        indices = {site: i for i, site in enumerate(atoms)}
        edges = [(indices[a], indices[b]) for a, b in topology.bonds if a in indices and b in indices]
        return atoms, UndirectedGraph(torch.tensor(edges, dtype=torch.long).reshape(-1, 2), num_nodes=len(atoms))

    if any(element == 0 for ligand in (reference, model) for element, _ in ligand.atoms.values()):
        return
    left_sites, left = graph(reference)
    right_sites, right = graph(model)
    labels = [(component_map[site[0]], reference.atoms[site][0]) for site in left_sites]
    other_labels = [(site[0], model.atoms[site][0]) for site in right_sites]
    try:
        matches = isomorphisms(left, right, node_labels=labels, other_node_labels=other_labels)
    except GraphSearchLimit as error:
        raise LigandGraphError(str(error)) from error
    for match in matches.tolist():
        yield {site: right_sites[index] for site, index in zip(left_sites, match, strict=True)}


def _charge_evidence(system: MolecularSystem, atoms: slice | NDArray[np.int64]) -> NDArray[np.bool_]:
    r"""Identify charges backed by more than a format default."""
    evidence = system.formal_charge_state[atoms]
    return known(evidence) & (basis(evidence) != Basis.DEFAULT)


def _ligand_molecule(system: MolecularSystem, atoms: NDArray[np.int64]) -> Mol | None:
    r"""Project determined local chemistry, preserving known covalent cuts as ports."""
    from rdkit import Chem

    if not _charge_evidence(system, atoms).all():
        return None
    try:
        molecule, atoms = to_rdkit_subgraph(system, atoms, cap_boundary=True)
    except (InsufficientInformationError, UnsupportedError):
        return None
    Chem.RemoveStereochemistry(molecule)
    # Isotopes and stereochemistry are checked separately, where unstated values can remain unknown.
    for index, atom in zip(atoms.tolist(), molecule.GetAtoms(), strict=True):
        atom.SetIsotope(0)
        atom.SetIntProp("source_index", index)
    return Chem.RemoveHs(molecule)


def _mapped_valence_equal(first: Mol, second: Mol, match: Sequence[int]) -> bool:
    r"""Require the selected mapping to preserve projected atom and bond valence."""
    from rdkit.Chem import BondType

    for atom, index in zip(first.GetAtoms(), match, strict=True):
        partner = second.GetAtomWithIdx(index)
        if (
            atom.GetAtomicNum() != partner.GetAtomicNum()
            or atom.GetFormalCharge() != partner.GetFormalCharge()
            or atom.GetTotalNumHs() != partner.GetTotalNumHs()
            or atom.GetIsAromatic() != partner.GetIsAromatic()
        ):
            return False
    if first.GetNumBonds() != second.GetNumBonds():
        return False
    for bond in first.GetBonds():
        begin, end = match[bond.GetBeginAtomIdx()], match[bond.GetEndAtomIdx()]
        counterpart = second.GetBondBetweenAtoms(begin, end)
        if counterpart is None or bond.GetIsAromatic() != counterpart.GetIsAromatic():
            return False
        if not bond.GetIsAromatic() and bond.GetBondType() != counterpart.GetBondType():
            return False
        if bond.GetBondType() == BondType.DATIVE and counterpart.GetBeginAtomIdx() != begin:
            return False
    return True


def _valence_match_groups(first: Mol, second: Mol) -> Iterator[tuple[tuple[int, ...], ...]]:
    r"""Find isomorphisms of the projected graphs and their resonance forms."""
    limit = 100_000

    def matches(query: Mol, targets: Sequence[Mol]) -> tuple[tuple[int, ...], ...]:
        certified: dict[tuple[int, ...], None] = {}
        for target in targets:
            candidates = target.GetSubstructMatches(query, uniquify=False, maxMatches=limit + 1)
            if len(candidates) > limit:
                raise LigandGraphError(f"Ligand graph has more than {limit} atom correspondences")
            for match in candidates:
                if match not in certified and _mapped_valence_equal(query, target, match):
                    certified[match] = None
            if len(certified) > limit:
                raise LigandGraphError(f"Ligand graph has more than {limit} atom correspondences")
        return tuple(certified)

    yield matches(first, (second,))
    yield matches(first, _resonance_forms(second))
    reverse = matches(second, _resonance_forms(first))
    yield tuple(tuple(np.argsort(match).tolist()) for match in reverse)


def _valence_conflict(first: Mol, second: Mol) -> bool:
    r"""Distinguish bonded chemical states while accepting alternative resonance forms."""
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    a, b = Chem.MolToSmiles(first), Chem.MolToSmiles(second)
    if a == b:
        return False
    if CalcMolFormula(first) != CalcMolFormula(second):
        return True
    limit = 1_000
    left, right = _resonance_forms(first), _resonance_forms(second)
    forms = {a, *(Chem.MolToSmiles(form) for form in left)}
    if b in forms or any(Chem.MolToSmiles(form) in forms for form in right):
        return False
    if len(left) > limit or len(right) > limit:
        raise LigandGraphError(f"Ligand identification exceeds {limit} resonance forms")
    return True


def _resonance_forms(molecule: Mol):
    r"""Use the same bounded resonance convention for identity and atom matching."""
    from rdkit import Chem

    return Chem.ResonanceMolSupplier(molecule, Chem.ResonanceFlags.ALLOW_CHARGE_SEPARATION, 1_001)


class _AttachmentStereo(NamedTuple):
    r"""Cis/trans evidence and alternate references on each side of an attachment."""

    value: int
    ligand_neighbors: dict[_AtomSlot, bool]
    receptor_neighbors: dict[tuple[int, str, int], bool]


class _ValenceFacts(NamedTuple):
    r"""Known charge, hydrogen count, and local bond order by atom slot."""

    atoms: Mapping[_AtomSlot, tuple[int | None, int | None]]
    bonds: Mapping[_BondSlots, int]
    aromatic_bonds: Mapping[_BondSlots, bool]
