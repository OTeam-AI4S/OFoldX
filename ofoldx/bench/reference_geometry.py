# OFoldX
# Copyright (C) 2026-Present  Valhalla Technology
#
# This file is part of OFoldX.
#
# OFoldX is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# any later version.
#
# OFoldX is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
#
# For additional terms and clarifications, please refer to our License FAQ at:
# <https://ofoldx.valtech.ai/about/license-faq/>.

r"""Read diagnostics compatible with scoring observed reference coordinates."""

from __future__ import annotations

import numpy as np

from ..data.molecular import BondKind, BondOrigin, MonomerType
from ..data.structure import Structure
from ..io.report import ReadReport
from ..provenance import Record, SubjectKind, known


def _observed_phosphodiester(reference: Structure, conflict: Record, leaving: int) -> bool:
    """Check the observed heavy-atom subgraph while leaving its CCD chemistry unresolved."""
    system = reference.system
    subject, phosphorus = conflict.subject
    if (
        subject != SubjectKind.ATOM
        or not 0 <= phosphorus < len(system.atomic_number)
        or system.atomic_number[phosphorus] != 15
        or not known(system.atomic_number_state[phosphorus])
        or not reference.coordinate_mask[phosphorus]
        or system.atomic_number[leaving] != 8
        or not reference.coordinate_mask[leaving]
        or not conflict.sources
        or any(source.category != "atom_site" for source in conflict.sources)
    ):
        return False
    edges = system.edge_index
    incident = np.flatnonzero((edges == phosphorus).any(axis=0))
    adjacent = edges[:, incident].sum(axis=0) - phosphorus
    elements = system.atomic_number[adjacent]
    kind = system.bond_kind[incident]
    if not known(system.bond_kind_state[incident]).all() or not known(system.atomic_number_state[adjacent]).all():
        return False
    heavy = (elements != 1) & (kind == BondKind.COVALENT)
    neighbours, bonds = adjacent[heavy], incident[heavy]
    occupied = reference.coordinate_mask[neighbours]
    observed, unplaced = neighbours[occupied], neighbours[~occupied]
    if len(observed) != 4 or len(set(observed.tolist())) != 4 or len(unplaced) != 1 or leaving not in observed:
        return False
    missing = int(unplaced[0])
    if system.atomic_number[missing] != 8:
        return False
    # Each candidate terminal oxygen has phosphorus as its sole covalent heavy neighbour.
    for oxygen in (leaving, missing):
        oxy_edges = np.flatnonzero((edges == oxygen).any(axis=0))
        peers = edges[:, oxy_edges].sum(axis=0) - oxygen
        if not known(system.bond_kind_state[oxy_edges]).all() or not known(system.atomic_number_state[peers]).all():
            return False
        heavy_peers = peers[(system.bond_kind[oxy_edges] == BondKind.COVALENT) & (system.atomic_number[peers] != 1)]
        if heavy_peers.tolist() != [phosphorus]:
            return False

    junction = system.bond_origin[bonds[occupied]] == BondOrigin.JUNCTION
    if junction.sum() != 1:
        return False
    previous = int(observed[junction][0])
    atom_component = system.component_atom_ptr
    components = np.searchsorted(atom_component[1:], [previous, phosphorus, *observed, missing], side="right")
    first, current = components[:2]
    if first + 1 != current or current in system.instance_component_ptr:
        return False
    if (
        not (known(system.component_monomer_type_state[components[:2]])).all()
        or not np.isin(system.component_monomer_type[components[:2]], (MonomerType.RNA, MonomerType.DNA)).all()
    ):
        return False
    if not (components[2:-1][~junction] == current).all() or components[-1] != current:
        return False
    previous_name, phosphorus_name, leaving_name, missing_name = system.text(
        "atom", system.atom_symbol[[previous, phosphorus, leaving, missing]]
    )
    internal_names = system.text("atom", system.atom_symbol[observed[~junction]])
    if (
        previous_name != "O3'"
        or phosphorus_name != "P"
        or leaving_name in {"O3'", "O5'"}
        or missing_name in {"O3'", "O5'"}
        or "O5'" not in internal_names
    ):
        return False
    elements = system.atomic_number[observed]
    if not np.isin(elements, (8, 16)).all() or np.count_nonzero(elements == 16) > 1:
        return False
    distance = np.linalg.norm(reference.coordinates[observed] - reference.coordinates[phosphorus], axis=-1)
    return bool(
        ((distance >= np.where(elements == 8, 1.25, 1.65)) & (distance <= np.where(elements == 8, 1.90, 2.15))).all()
    )


def can_score_reference(reference: Structure, report: ReadReport) -> bool:
    """Accept conflicts confined to hydrogen or CCD oxygen naming on an observed phosphodiester."""
    ambiguous = report.records.where(code="ambiguous_connection")
    if any(ambiguous[i].detail["covalent"] for i in range(len(ambiguous))):
        return False
    conflicts = report.conflicts()
    system = reference.system
    for i in range(len(conflicts)):
        conflict = conflicts[i]
        if conflict.code not in {"observed_leaving_atom", "placed_leaving_atom"}:
            return False
        atom = conflict.detail["atom"]
        if not isinstance(atom, int) or atom < 0 or atom >= len(system.atomic_number):
            return False
        if not known(system.atomic_number_state[atom]):
            return False
        if system.atomic_number[atom] == 1:
            continue
        if conflict.code != "observed_leaving_atom" or not _observed_phosphodiester(reference, conflict, atom):
            return False
    return True
