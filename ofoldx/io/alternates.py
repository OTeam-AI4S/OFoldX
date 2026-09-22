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

r"""Select compatible observed alternatives using source ensembles and occupancies."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from itertools import product
from math import fsum, inf
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from ..chemistry.fragments import FAMILY_TABLE, POLYMER_FAMILIES, PortStatus, ports
from ..data.molecular import EntityType, NstdLinkage
from ..errors import SourceRef, fail
from ..provenance import Resolution, known, resolution
from .tables import COVALENT_CONNECTION_NAMES, MAX_JUNCTION_DISTANCE

if TYPE_CHECKING:
    from ..chemistry.definitions import Definitions
    from .binding import SiteBindings
    from .cif import CifCategory
    from .tables import AtomTable, SourceTables

_OVERLAP_DISTANCE = 1.0  # Å, shorter than a normal bond between heavy atoms


_SEVERED_JUNCTION = 4.0  # Å


_SEARCH_LIMIT = 100_000
_SAMPLE_ATTEMPTS = 32


_LinkEndpoint = tuple[str, int, int]  # atom name, optional component and alternate codes


_Port = tuple[int, str, NDArray]  # candidate, atom name, coordinates


def declared_ensembles(category: CifCategory | None, labels: tuple[str, ...]) -> tuple[frozenset[int], ...]:
    r"""Read ensemble membership from the mmCIF category, ignoring unobserved labels."""
    if category is None:
        return ()
    ensemble, _, _ = category.codes("ens_id")
    altloc, _, names = category.codes("alt_id")
    codes = {label: code for code, label in enumerate(labels)}
    members: dict[int, set[int]] = defaultdict(set)
    for group, label in zip(ensemble.tolist(), altloc.tolist(), strict=True):
        if group >= 0 and label >= 0 and names[label] in codes:
            members[group].add(codes[names[label]])
    return tuple(
        sorted(
            {frozenset(group) for group in members.values()}, key=lambda group: tuple(sorted(labels[i] for i in group))
        )
    )


def junction_exclusions(
    bindings: SiteBindings,
    tables: SourceTables,
    definitions: Definitions,
    rows: NDArray[np.int64],
    owner: NDArray,
    ordinals: NDArray[np.int64],
    labels: NDArray[np.int64],
) -> list[tuple[int, int]]:
    r"""Reject alternatives that sever an otherwise observed standard polymer junction."""
    polymer = tables.polymers
    stated = known(polymer.nstd_linkage_state) & (polymer.nstd_linkage == NstdLinkage.NO) & known(polymer.type_state)
    types = tables.atoms.symbols.get("polymer_type", ())
    families = {
        int(entity): POLYMER_FAMILIES.get(types[type_])
        for entity, type_ in zip(polymer.entity[stated], polymer.type[stated], strict=True)
    }
    if not families:
        return []
    coords: dict[tuple[int, int], dict[str, NDArray]] = defaultdict(dict)
    atoms = tables.atoms
    names = atoms.symbols["atom"]
    sequence = bindings.position[ordinals]
    variable = np.bincount(sequence)[sequence] > 1
    locations = list(zip(bindings.instance[ordinals].tolist(), bindings.number[ordinals].tolist(), strict=True))
    nearby = {
        (instance, number + step)
        for candidate, (instance, number) in enumerate(locations)
        if variable[candidate]
        for step in (-1, 0, 1)
    }
    candidates = [candidate for candidate, location in enumerate(locations) if location in nearby]
    relevant = np.zeros(len(bindings.position), dtype=bool)
    relevant[ordinals[candidates]] = True
    observed = _observed_heavy(atoms, rows) & relevant[owner]
    # Unlettered observations are shared by every realization of the occurrence.
    for row, ordinal in zip(rows[observed].tolist(), owner[observed].tolist(), strict=True):
        name = bindings.name_of_row[row]
        if name >= 0:
            coords[ordinal, int(atoms.label_alt[row])][names[name]] = atoms.coordinates[row]

    explicit = _adjacent_covalent_links(tables)
    previous: dict[tuple[int, int], list[_Port]] = defaultdict(list)
    following: dict[tuple[int, int], list[_Port]] = defaultdict(list)
    available: dict[int, set[str]] = {}
    components = atoms.symbols["comp"]
    for candidate in candidates:
        ordinal, label = int(ordinals[candidate]), int(labels[candidate])
        family = families.get(int(bindings.entity[ordinal]))
        if (
            family is None
            or not bindings.declared[ordinal]
            or not known(np.asarray(bindings.number_state[ordinal], dtype=np.uint8))
        ):
            continue
        definition = definitions.by_id.get(components[bindings.component[ordinal]])
        if (
            definition is None
            or not known(np.asarray(definition.chem_comp_type_state, dtype=np.uint8))
            or definition.chem_comp_type is None
        ):
            continue
        rule = FAMILY_TABLE.get(definition.chem_comp_type.strip().upper())
        if rule is None or rule[0] != family:
            continue
        location = locations[candidate]
        port = ports(definition)
        values = coords.get((ordinal, -1), {}) | coords.get((ordinal, label), {})
        if explicit:
            available[candidate] = set(definition.atom_names) | values.keys()
        if port.status[0] == PortStatus.VERIFIED and port.previous_name is not None and port.previous_name in values:
            previous[location].append((candidate, port.previous_name, values[port.previous_name]))
        if port.status[1] == PortStatus.VERIFIED and port.next_name is not None and port.next_name in values:
            following[location].append((candidate, port.next_name, values[port.next_name]))

    def replaces(first: _Port, second: _Port, number: int) -> bool:
        a, b = first[0], second[0]
        left = ordinals[a]
        for endpoints in explicit.get((int(bindings.asym[left]), number), ()):
            if not all(
                name in available[candidate]
                and (component < 0 or component == bindings.component[ordinals[candidate]])
                and (altloc < 0 or altloc == labels[candidate])
                for candidate, (name, component, altloc) in zip((a, b), endpoints, strict=True)
            ):
                continue
            # A facing port connected to a non-facing atom replaces the standard link.
            if (first[1] == endpoints[0][0]) != (second[1] == endpoints[1][0]):
                return True
        return False

    excluded: list[tuple[int, int]] = []
    for (instance, number), first in following.items():
        second = previous.get((instance, number + 1), ())
        if not any(variable[candidate] for candidate, _, _ in (*first, *second)):
            continue
        distances = [
            (left[0], right[0], float(np.linalg.norm(left[2] - right[2])))
            for left, right in product(first, second)
            if not replaces(left, right, number)
        ]
        if any(_OVERLAP_DISTANCE < distance <= MAX_JUNCTION_DISTANCE for _, _, distance in distances):
            excluded.extend((a, b) for a, b, distance in distances if distance > _SEVERED_JUNCTION)
    return excluded


def overlap_exclusions(
    bindings: SiteBindings,
    atoms: AtomTable,
    rows: NDArray[np.int64],
    owner: NDArray,
    ordinals: NDArray[np.int64],
    labels: NDArray[np.int64],
) -> set[tuple[int, int]]:
    r"""Find severe heavy-atom overlaps involving an atom whose presence depends on the selected alternative."""
    observed = _observed_heavy(atoms, rows)
    rows = rows[observed]
    row_labels = atoms.label_alt[rows]
    owner = owner[observed]
    positions = bindings.position[owner]
    position_counts = np.bincount(bindings.position[ordinals], minlength=len(bindings.position))[positions]
    occurrence_counts = np.bincount(ordinals, minlength=len(bindings.position))[owner]
    sensitive = np.flatnonzero((position_counts > 1) & ((row_labels >= 0) | (occurrence_counts < position_counts)))
    if not len(sensitive):
        return set()

    realizations: dict[int, list[int]] = defaultdict(list)
    named = {}
    for candidate, (ordinal, label) in enumerate(zip(ordinals.tolist(), labels.tolist(), strict=True)):
        realizations[ordinal].append(candidate)
        named[ordinal, label] = candidate

    def choices(row: int) -> tuple[int, ...]:
        ordinal, label = int(owner[row]), int(row_labels[row])
        return (named[ordinal, label],) if label >= 0 else tuple(realizations[ordinal])

    xyz = atoms.coordinates[rows]
    neighbors = cKDTree(xyz).query_ball_point(xyz[sensitive], _OVERLAP_DISTANCE)
    excluded: set[tuple[int, int]] = set()
    for i, others in zip(sensitive.tolist(), neighbors, strict=True):
        first = choices(i)
        for j in others:
            if positions[i] != positions[j]:
                excluded.update((min(a, b), max(a, b)) for a, b in product(first, choices(j)))
    return excluded


def conditional_sites(
    bindings: SiteBindings,
    tables: SourceTables,
    definitions: Definitions,
    ordinals: NDArray[np.int64],
    sites: list[tuple[int, ...]],
    exclusions: set[tuple[int, int]],
) -> dict[int, tuple[EntityType, float]]:
    r"""Return entity type and vacancy sampling weight for partially occupied, clashing sites."""
    if not exclusions:
        return {}
    affected = {choice for pair in exclusions for choice in pair}
    atoms = tables.atoms
    labels, authors, serials = _covalent_addresses(tables)
    components = atoms.symbols["comp"]
    optional: dict[int, tuple[EntityType, float]] = {}
    for site, choices in enumerate(sites):
        if affected.isdisjoint(choices):
            continue
        ordinal = int(ordinals[choices[0]])
        if any(ordinals[choice] != ordinal for choice in choices[1:]):
            continue
        kind = bindings.kind[ordinal]
        if kind not in (EntityType.WATER, EntityType.NONPOLYMER):
            continue
        if kind == EntityType.NONPOLYMER and components[bindings.component[ordinal]] not in definitions.by_id:
            continue
        rows = bindings.rows[bindings.row_ptr[ordinal] : bindings.row_ptr[ordinal + 1]]
        if (
            labels.intersection(atoms.label_asym[rows])
            or authors.intersection(atoms.auth_asym[rows])
            or serials.intersection(atoms.serial[rows])
        ):
            continue
        heavy = rows[atoms.element[rows] > 1]
        if (
            not len(heavy)
            or (atoms.element[rows] == 0).any()
            or (resolution(atoms.label_alt_state[heavy]) == Resolution.UNKNOWN).any()
            or not _observed_heavy(atoms, heavy).all()
        ):
            continue
        # Shared and alternate atoms must describe the same whole-molecule states.
        by_atom: dict[int, dict[int, float]] = defaultdict(dict)
        for row in heavy:
            by_atom[bindings.name_of_row[row]][atoms.label_alt[row]] = atoms.occupancy[row]
        if len({frozenset(group) for group in by_atom.values()}) != 1:
            continue
        totals = [fsum(group.values()) for group in by_atom.values()]
        if max(totals) < 1.0:
            weight = fsum(1.0 - total for total in totals) / len(totals)
            optional[site] = (EntityType(kind), weight)
    return optional


def select_alternates(
    atoms: AtomTable,
    rows: NDArray[np.int64],
    labels: NDArray[np.int32],
    occupancy: NDArray[np.float64],
    sites: list[tuple[int, ...]],
    ensembles: tuple[frozenset[int], ...],
    *,
    block: str | None,
    exclusions: set[tuple[int, int]],
    optional: dict[int, tuple[EntityType, float]],
    generator: np.random.Generator | None = None,
) -> tuple[list[int], list[int]]:
    r"""Select candidates (-1 for absence) given one representative atom row per observed choice."""
    site_of_choice = {candidate: site for site, options in enumerate(sites) for candidate in options}
    forbidden: dict[int, set[int]] = defaultdict(set)
    linked: dict[int, set[int]] = defaultdict(set)

    def exclude(first: int, second: int) -> None:
        left, right = site_of_choice[first], site_of_choice[second]
        forbidden[first].add(second)
        forbidden[second].add(first)
        linked[left].add(right)
        linked[right].add(left)

    for first, second in exclusions:
        exclude(first, second)

    scores = occupancy.tolist()
    scope = frozenset(label for ensemble in ensembles for label in ensemble)
    vacant = {site for site in optional if scope.isdisjoint(labels[choice] for choice in sites[site])}
    weights = scores
    if vacant:
        sites = sites.copy()
        vacancies = sorted(vacant)
        if generator is not None:
            weights = scores + [optional[site][1] for site in vacancies]
        for site in vacancies:
            # Keep the coherent upper bound valid even for slightly negative measured scores.
            absence = len(scores)
            scores.append(0.0)
            sites[site] = tuple(sorted((*sites[site], absence), key=scores.__getitem__, reverse=True))

    # A declared ensemble is itself one choice. Only explicitly listed labels
    # constrain it, so unrelated alternatives stay independent.
    if ensembles:
        options = tuple(range(len(scores), len(scores) + len(ensembles)))
        site_of_choice.update(dict.fromkeys(options, len(sites)))
        sites = [*sites, options]
        scores.extend([0.0] * len(options))
        for candidate, label in enumerate(labels.tolist()):
            if label in scope:
                for option, members in zip(options, ensembles, strict=True):
                    if label not in members:
                        exclude(candidate, option)

    selected = [options[0] for options in sites]

    # Fix each tier before the next. A lower-priority site can always stay vacant.
    required = linked.keys() - vacant
    waters = {site for site in vacant if optional[site][0] == EntityType.WATER}
    blocked: set[int] = set()
    for tier in (required, vacant - waters, waters):
        for component in _linked_components(tier, linked):
            domains = tuple(tuple(c for c in sites[site] if c not in blocked) for site in component)
            winners = None
            if generator is not None:
                winners = _sample_compatible(domains, weights, forbidden, len(occupancy), generator)
            if winners is None:
                candidate = next(choice for choice in sites[component[0]] if choice < len(occupancy))
                row = int(rows[candidate])
                category = "atom_site" if block is not None else ("HETATM" if atoms.group[row] == 2 else "ATOM")
                source_ref = SourceRef(category, int(atoms.row[row]), None, block, int(atoms.model[row]))
                winners = _highest_occupancy(domains, scores, forbidden, source_ref)
            for site, winner in zip(component, winners, strict=True):
                selected[site] = winner
                blocked.update(forbidden.get(winner, ()))

    correlated = [selected[site] for site in sorted(linked) if selected[site] < len(occupancy)]
    if generator is not None:
        for site, domain in enumerate(sites):
            if site in linked or len(domain) == 1:
                continue
            sampled = _sample_compatible((domain,), scores, forbidden, len(occupancy), generator)
            if sampled is not None:
                selected[site] = sampled[0]
            if selected[site] < len(occupancy):
                correlated.append(selected[site])

    if ensembles:
        selected.pop()
    return [winner if winner < len(occupancy) else -1 for winner in selected], correlated


def _adjacent_covalent_links(tables: SourceTables) -> dict[tuple[int, int], list[tuple[_LinkEndpoint, _LinkEndpoint]]]:
    r"""Collect native-copy covalent declarations by adjacent label positions and endpoint identity."""
    links = tables.connections
    types = tables.atoms.symbols.get("conn_type", ())
    covalent = np.asarray([kind.lower() in COVALENT_CONNECTION_NAMES for kind in types] + [False])
    located = known(links.field_state[..., (0, 1, 3)]).all(axis=(1, 2))
    native = known(links.symmetry_state).all(axis=1) & (links.symmetry[:, 0] == links.symmetry[:, 1])
    adjacent = (links.label_asym[:, 0] == links.label_asym[:, 1]) & (
        np.abs(links.label_seq[:, 0] - links.label_seq[:, 1]) == 1
    )
    eligible = known(links.conn_type_state) & covalent[links.conn_type] & located & native & adjacent
    names = tables.atoms.symbols["atom"]
    result: dict[tuple[int, int], list[tuple[_LinkEndpoint, _LinkEndpoint]]] = defaultdict(list)
    for row in np.flatnonzero(eligible).tolist():
        left, right = (0, 1) if links.label_seq[row, 0] < links.label_seq[row, 1] else (1, 0)

        def endpoint(side: int, row: int = row) -> _LinkEndpoint:
            return (
                names[links.label_atom[row, side]],
                (
                    int(links.label_comp[row, side])
                    if known(np.asarray(links.field_state[row, side, 2], dtype=np.uint8))
                    else -1
                ),
                (
                    int(links.label_alt[row, side])
                    if known(np.asarray(links.field_state[row, side, 4], dtype=np.uint8))
                    else -1
                ),
            )

        result[int(links.label_asym[row, left]), int(links.label_seq[row, left])].append(
            (endpoint(left), endpoint(right))
        )
    return result


def _covalent_addresses(tables: SourceTables) -> tuple[set[int], set[int], set[int]]:
    r"""Conservatively protect occurrence chains named by covalent or undetermined links."""
    links = tables.connections
    types = tables.atoms.symbols.get("conn_type", ())
    covalent = np.asarray([kind.lower() in COVALENT_CONNECTION_NAMES | {"disulf", "link"} for kind in types] + [False])
    eligible = ~known(links.conn_type_state) | covalent[links.conn_type]
    label = known(links.field_state[..., 0])
    author_state = links.field_state[..., 5]
    author = ~label & (known(author_state) | (resolution(author_state) == Resolution.INAPPLICABLE))
    return (
        set(links.label_asym[eligible[:, None] & label].tolist()),
        set(links.auth_asym[eligible[:, None] & author].tolist()),
        set(tables.conect.serial[~tables.conect.contact].ravel().tolist()),
    )


def _linked_components(sites: set[int], linked: dict[int, set[int]]) -> Iterator[list[int]]:
    r"""Yield connected components within the supplied sites in source position order."""
    remaining = sites.copy()
    for root in sorted(sites):
        if root not in remaining:
            continue
        component, frontier = [], [root]
        while frontier:
            site = frontier.pop()
            if site in remaining:
                remaining.remove(site)
                component.append(site)
                frontier.extend(linked[site])
        yield sorted(component)


def _highest_occupancy(
    domains: tuple[tuple[int, ...], ...],
    scores: list[float],
    forbidden: dict[int, set[int]],
    source: SourceRef,
) -> tuple[int, ...]:
    r"""Maximize source occupancies in one connected set of alternative positions."""
    stack = [domains]
    best: tuple[int, ...] = ()
    best_score = -inf
    explored = 0
    while stack:
        explored += 1
        if explored > _SEARCH_LIMIT:
            fail("altloc_search_limit", source)
        domains = stack.pop()
        winners = tuple(domain[0] for domain in domains)
        score = fsum(scores[winner] for winner in winners)
        if score <= best_score:
            continue
        indices = {winner: site for site, winner in enumerate(winners)}
        for first in winners:
            conflicts = indices.keys() & forbidden.get(first, ())
            if conflicts:
                # At least one of the incompatible choices must be replaced.
                for site in sorted((indices[first], indices[min(conflicts)])):
                    if len(domains[site]) > 1:
                        stack.append(domains[:site] + (domains[site][1:],) + domains[site + 1 :])
                break
        else:
            best, best_score = winners, score
    if not best:
        fail("altloc_no_coherent_state", source)
    return best


def _sample_compatible(
    domains: tuple[tuple[int, ...], ...],
    scores: list[float],
    forbidden: dict[int, set[int]],
    observed_choices: int,
    generator: np.random.Generator,
) -> tuple[int, ...] | None:
    r"""Draw a site once, then propagate any choices it forces before sampling another site."""
    # A declared ensemble constrains physical sites but has no occupancy of its own.
    # Remove zero-weight candidates before a linked site can force one of them.
    site_of = {choice: i for i, domain in enumerate(domains) for choice in domain}
    eligible = list(domains)
    variable = []
    fixed = []
    for i, domain in enumerate(domains):
        if len(domain) > 1 and min(domain) < observed_choices:
            eligible[i] = tuple(c for c in domain if scores[c] > 0)
            if not eligible[i]:
                return None
            if len(eligible[i]) > 1:
                variable.append(i)
        if len(eligible[i]) == 1:
            fixed.append(i)

    for _ in range(_SAMPLE_ATTEMPTS):
        remaining = eligible.copy()
        generator.shuffle(variable)
        order = variable + fixed
        winners = [-1] * len(domains)
        while order:
            site = order.pop()
            if winners[site] >= 0:
                continue
            domain = remaining[site]
            if not domain:
                break
            if len(domain) == 1:
                winner = domain[0]
            else:
                weights = np.minimum([scores[choice] for choice in domain], 1.0)
                winner = int(generator.choice(domain, p=weights / weights.sum()))
            winners[site] = winner
            for excluded in forbidden.get(winner, ()):
                other = site_of.get(excluded)
                if other is not None and excluded in remaining[other]:
                    remaining[other] = tuple(c for c in remaining[other] if c != excluded)
                    if len(remaining[other]) <= 1:
                        order.append(other)
        else:
            # Several ensemble IDs may still describe the exact same realization.
            return tuple(w if w >= 0 else remaining[i][0] for i, w in enumerate(winners))
    return None


def _observed_heavy(atoms: AtomTable, rows: NDArray[np.int64]) -> NDArray[np.bool_]:
    r"""Identify source observations suitable for the geometric constraints."""
    return (
        (atoms.element[rows] > 1)
        & known(atoms.coordinate_state[rows])
        & known(atoms.occupancy_state[rows])
        & (atoms.occupancy[rows] > 0)
    )
