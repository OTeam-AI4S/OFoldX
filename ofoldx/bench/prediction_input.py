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

r"""Verified adapters for predictor-specific structure declarations."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import gemmi

from ..data.molecular import EntityType
from ..data.structure import Structure
from ..io import parse_source
from ..io.cif import decompress
from ..io.source import Source
from ..provenance import known


def restore_protenix_branches(path: Path, reference: Structure, scored_chains: set[str]) -> Source | None:
    """Restore unscored branch declarations when the prediction inventories match the reference."""
    # This runs only after the ordinary reader reported an ambiguous non-polymer address.
    try:
        document = gemmi.cif.read_string(decompress(path.read_bytes()).removeprefix(b"\xef\xbb\xbf"))
        block = document.sole_block()
    except (RuntimeError, ValueError):
        return None
    if not block.name.endswith("_predicted_by_protenix"):
        return None
    entities = block.find("_entity.", ["id", "type"])
    types = {row[0]: row[1] for row in entities}
    if len(types) != len(entities):
        return None

    columns = [
        "label_asym_id",
        "label_entity_id",
        "label_comp_id",
        "label_seq_id",
        "auth_asym_id",
        "auth_comp_id",
        "auth_seq_id",
        "pdbx_PDB_ins_code",
    ]
    addresses: dict[tuple[str, str], set[tuple[str, ...]]] = defaultdict(set)
    for chain, entity, component, position, author, author_component, author_position, ins in block.find(
        "_atom_site.", columns
    ):
        if types.get(entity) == "non-polymer":
            addresses[chain, entity].add((component, position, author, author_component, author_position, ins))
    branches = {entity for (_, entity), residues in addresses.items() if len(residues) > 1}
    if not branches:
        return None

    system = reference.system
    reference_chains = system.text("instance", system.instance_symbol)
    names = system.text("component", system.component_symbol)
    index = {name: i for i, name in enumerate(reference_chains)}
    changed = set()
    for (chain, entity), residues in addresses.items():
        if entity not in branches:
            continue
        if chain in scored_chains or chain not in index:
            return None
        instance = index[chain]
        ref_entity = system.instance_entity[instance]
        if not known(system.entity_type_state[ref_entity]) or system.entity_type[ref_entity] != EntityType.BRANCHED:
            return None
        start, stop = system.instance_component_ptr[instance : instance + 2]
        expected = {
            (name, str(position), chain, name, str(position), ".")
            for position, name in enumerate(names[start:stop], start=1)
        }
        if len(expected) < 2 or residues != expected:
            return None
        changed.add(chain)
    declared = block.find("_struct_asym.", ["id", "entity_id"])
    if len(declared) and {(chain, entity) for chain, entity in declared if entity in branches} != {
        (chain, entity) for chain, entity in addresses if entity in branches
    }:
        return None
    for item in (
        "_pdbx_nonpoly_scheme.asym_id",
        "_pdbx_branch_scheme.asym_id",
        "_struct_conn.ptnr1_label_asym_id",
        "_struct_conn.ptnr2_label_asym_id",
        "_struct_conn.ptnr1_auth_asym_id",
        "_struct_conn.ptnr2_auth_asym_id",
        "_struct_conn.pdbx_ptnr3_label_asym_id",
        "_struct_conn.pdbx_ptnr3_auth_asym_id",
    ):
        if changed.intersection(block.find_values(item)):
            return None
    if branches.intersection(block.find_values("_pdbx_entity_branch_list.entity_id")):
        return None
    for row in entities:
        if row[0] in branches:
            row[1] = "branched"
    normalized = document.as_string()
    before = block.find_mmcif_category("_atom_site.").loop
    after = gemmi.cif.read_string(normalized).sole_block().find_mmcif_category("_atom_site.").loop
    if before.tags != after.tags or before.values != after.values:
        return None
    return parse_source(normalized, format="mmcif")
