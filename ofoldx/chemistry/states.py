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

r"""Local valence changes in one occurrence. Indices always refer to the unchanged component definition."""

from __future__ import annotations

from itertools import combinations
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from ..provenance import known
from .definitions import ChemicalComponent
from .fragments import neighbours, sigma_lone_pair, valence_target


class StateChange(NamedTuple):
    r"""Reference atoms lost, sites with ambiguous hydrogen counts and changes to reference bond orders."""

    lost: set[int]
    mobile: set[int]
    orders: dict[int, int]
    reduced_atom: int | None = None
    witnesses: tuple[int, ...] = ()


def deprotonate(
    component: ChemicalComponent, atom: int, charge: int, occupied: set[int], protected: set[int]
) -> StateChange | None:
    r"""Reconcile one declared loss of charge with the neighbouring bond orders and proton positions."""
    if int(component.charge[atom]) != charge + 1:
        return None
    if charge == -1:
        return _oxoacid_state(component, atom, occupied, protected)
    if charge == 0:
        return _aromatic_states(component, atom, occupied, protected)
    return None


def tetravalent_nitrogen(
    component: ChemicalComponent, atom: int, charges: NDArray[np.int8], bonded: NDArray[np.bool_]
) -> tuple[int, ...]:
    r"""Return the neighbours that would establish N⁺, leaving competing charge localisations to resonance."""
    if component.element[atom] != 7 or not known(component.charge_state[atom]) or component.charge[atom] != 1:
        return ()
    graph = neighbours(component)
    bonds = graph[atom]
    if not any(component.element[i] == 1 for i, _ in bonds):
        return ()
    valence = 0
    for other, row in bonds:
        order = int(component.bond_order[row])
        if order not in (1, 2) or not _plain_bond(component, row, order):
            return ()
        if order == 2 and (bonded[other] or any(charges[j] > 0 for j, _ in graph[other] if j != atom)):
            return ()
        valence += order
    return tuple(i for i, _ in bonds) if valence == valence_target(7, 1) else ()


def guanidinium_shift(
    component: ChemicalComponent, atom: int, charges: dict[int, int], protected: NDArray[np.bool_]
) -> tuple[int, StateChange] | None:
    r"""Match a declared N⁺=C–N → N–C=N⁺ shift at one guanidinium carbon."""
    graph, element = neighbours(component), component.element
    if element[atom] != 7 or component.charge[atom] != 1 or charges[atom] != 0:
        return None
    for carbon, double in graph[atom]:
        if element[carbon] != 6 or len(graph[carbon]) != 3 or not _plain_bond(component, double, 2):
            continue
        if protected[carbon] or not known(component.charge_state[carbon]) or component.charge[carbon]:
            continue
        others = [(i, row) for i, row in graph[carbon] if i != atom]
        if any(element[i] != 7 or not _plain_bond(component, row, 1) for i, row in others):
            continue
        shifted = [(i, row) for i, row in others if i in charges]
        if len(shifted) != 1:
            continue
        ((other, single),) = shifted
        if component.charge[other] or charges[other] != 1:
            continue
        if all(
            len(graph[i]) == 3 and all(_plain_bond(component, r, 1) for j, r in graph[i] if j != carbon)
            for i in (atom, other)
        ):
            return other, StateChange(set(), set(), {double: 1, single: 2})
    return None


def carbon_addition(
    component: ChemicalComponent, atom: int, retained: set[int], leaving: set[int], partners: int
) -> tuple[int, int] | None:
    r"""Find a C=O or C=N⁺ bond forced to single by four retained neighbours at carbon."""
    graph, element = neighbours(component), component.element
    if element[atom] != 6 or len(graph[atom]) != 3 or atom not in retained:
        return None
    if not known(component.charge_state[atom]) or component.charge[atom] or atom in component.stereo_centre:
        return None
    body = [(j, row) for j, row in graph[atom] if j not in leaving]
    if len(body) + partners != 4 or any(j not in retained or not element[j] for j, _ in body):
        return None
    multiple = [(j, row) for j, row in body if component.bond_order[row] == 2]
    if len(multiple) != 1:
        return None
    ((other, double),) = multiple
    if not known(component.charge_state[other]):
        return None
    if element[other] == 8 and not component.charge[other] and len(graph[other]) == 1:
        if any(element[j] == 1 for j, _ in body):
            return None
    elif element[other] == 7 and component.charge[other] == 1 and len(graph[other]) == 3:
        if any(
            (element[j] != 1 and j not in retained) or not _plain_bond(component, row, 1)
            for j, row in graph[other]
            if j != atom
        ):
            return None
    else:
        return None
    if not all(_plain_bond(component, row, 2 if row == double else 1) for _, row in graph[atom]):
        return None
    return other, double


def charge_alternatives(component: ChemicalComponent, host: int, fixed: set[int]) -> tuple[set[int], set[int]]:
    r"""Find the other lone-pair donors in an undetermined X⁺=C–Y ↔ X–C=Y⁺ assignment."""
    atoms: set[int] = set()
    bonds: set[int] = set()
    if host in fixed or component.charge[host]:
        return atoms, bonds
    graph = neighbours(component)
    for carbon, double in graph[host]:
        if component.element[carbon] != 6 or component.charge[carbon] or component.bond_order[double] != 2:
            continue
        for other, single in graph[carbon]:
            if other in fixed or other == host or component.element[other] not in (7, 8):
                continue
            if component.charge[other] or component.bond_order[single] != 1 or not sigma_lone_pair(component)[other]:
                continue
            atoms.update((host, other))
            bonds.update((double, single))
    return atoms, bonds


def _oxoacid_state(
    component: ChemicalComponent, atom: int, occupied: set[int], protected: set[int]
) -> StateChange | None:
    r"""Localise a terminal anion by transferring a double bond to the only available hydroxyl oxygen."""
    graph, element = neighbours(component), component.element
    if element[atom] != 8 or len(graph[atom]) != 1:
        return None
    ((centre, double),) = graph[atom]
    if (int(element[centre]), len(graph[centre])) not in ((6, 3), (15, 4)):
        return None
    if centre in protected or not _plain_bond(component, double, 2):
        return None
    candidates = []
    for other, row in graph[centre]:
        if other == atom:
            continue
        if not _plain_bond(component, row, 1) or element[other] not in (1, 6, 8):
            return None
        if element[other] == 8 and len(graph[other]) == 2 and other not in protected:
            partner, proton = next((i, r) for i, r in graph[other] if i != centre)
            if element[partner] == 1 and partner not in occupied:
                candidates.append((other, row, partner, proton))
    if len(candidates) != 1:
        return None
    ((oxygen, single, hydrogen, proton),) = candidates
    if len(graph[hydrogen]) != 1 or component.isotope[hydrogen]:
        return None
    if hydrogen in protected:
        return None
    atoms = [atom, centre, oxygen, hydrogen]
    if not known(component.charge_state[atoms]).all() or component.charge[atoms].any():
        return None
    if not _plain_bond(component, proton, 1):
        return None
    return StateChange({hydrogen}, set(), {double: 1, single: 2})


def _aromatic_states(
    component: ChemicalComponent, atom: int, occupied: set[int], protected: set[int]
) -> StateChange | None:
    r"""Neutralise one aromatic N⁺ in a single five- or six-membered C/N ring with six π electrons.

    Return only losses and bond orders common to every feasible proton placement and Kekulé form. A varying
    hydrogen count is reported on its nitrogen, a varying bond order as zero.
    """
    graph, element = neighbours(component), component.element
    if element[atom] != 7:
        return None
    ring, bonds, pending = set(), set(), [atom]
    carbons, substituted, hydrogen = set(), set(), {}
    while pending:
        i = pending.pop()
        if i in ring:
            continue
        ring.add(i)
        if len(ring) > 6 or i in protected or element[i] not in (6, 7):
            return None
        if not known(component.aromatic_state[i]) or not component.aromatic[i]:
            return None
        if not known(component.charge_state[i]) or component.charge[i] != int(i == atom):
            return None
        aromatic, valence = 0, 0
        for j, row in graph[i]:
            if not known(component.bond_order_state[row]) or not known(component.bond_aromatic_state[row]):
                return None
            order = int(component.bond_order[row])
            valence += order
            if component.bond_aromatic[row]:
                if order not in (1, 2) or row in component.bond_stereo_bond:
                    return None
                aromatic += 1
                bonds.add(row)
                pending.append(j)
            elif order != 1 or not element[j]:
                return None
            elif element[j] == 1 and element[i] == 7:
                if len(graph[j]) != 1 or not known(component.charge_state[j]) or component.charge[j]:
                    return None
                hydrogen[i] = j
        if aromatic != 2 or valence != valence_target(int(element[i]), int(component.charge[i])):
            return None
        if len(graph[i]) != 3 and (element[i] == 6 or i == atom):
            return None
        if element[i] == 6:
            carbons.add(i)
        elif len(graph[i]) == 3 and i not in hydrogen:
            substituted.add(i)

    # A matching of k double bonds leaves n - 2k lone-pair donors, hence 2(n - k) π electrons.
    if len(ring) not in (5, 6) or not hydrogen:
        return None
    if any(j in ring and row not in bonds for i in ring for j, row in graph[i]):
        return None
    sites, forms = set(), []
    for doubles in combinations(bonds, len(ring) - 3):
        paired = {i for row in doubles for i in component.bond_atoms[row].tolist()}
        if len(paired) != 2 * len(doubles) or not carbons <= paired or substituted & paired:
            continue
        retained = ring - paired - substituted
        lost = hydrogen.keys() - retained
        if any(hydrogen[i] in occupied or hydrogen[i] in protected or component.isotope[hydrogen[i]] for i in lost):
            continue
        if not retained <= hydrogen.keys() or len(lost) != 1:
            return None  # A possible tautomer needs a hydrogen absent from the reference.
        sites.update(lost)
        forms.append(doubles)
    if not forms:
        return None
    edits = {}
    for row in bonds:
        orders = {1 + int(row in form) for form in forms}
        if orders != {int(component.bond_order[row])}:
            edits[row] = orders.pop() if len(orders) == 1 else 0
    witnesses = tuple(sorted(ring | set(hydrogen.values())))
    if len(sites) == 1:
        return StateChange({hydrogen[sites.pop()]}, set(), edits, witnesses=witnesses)
    return StateChange(set(), sites, edits, witnesses=witnesses)


def _plain_bond(component: ChemicalComponent, row: int, order: int) -> bool:
    r"""A determined non-aromatic bond free of a stereochemical assignment."""
    return bool(
        known(component.bond_order_state[row])
        and component.bond_order[row] == order
        and known(component.bond_aromatic_state[row])
        and not component.bond_aromatic[row]
        and row not in component.bond_stereo_bond
    )
