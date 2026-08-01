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

r"""
Declarative per-family layouts and their one evaluation.

A family states its layout as data — which atoms it addresses, which components it tokenizes per residue, its centre,
frame and representative atom names — and these functions evaluate it over a ``MolecularSystem`` in one pass. The
model input token of every family is the canonical class (72 classes, specials included); a family never re-derives a
token, a centre, a frame or a slot.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from ..data.molecular import EntityType, MolecularSystem, MonomerType
from ..data.tokenization import (
    AMINO_ACID_ONE_TO_THREE,
    CLASS_MONOMER,
    TOKEN_INDEX,
    Encoding,
    TokenClasses,
    TokenLayout,
    token_classes,
    tokenize,
)
from ..data.validation import pointer_to_index
from ..provenance import Basis, Resolution, known, state
from .preparation import SlotMap

#: Terminal leaving/port fragment names designated by canonical CCD chemistry.
LEAVING_ATOM_NAMES: frozenset[str] = frozenset(("OXT", "HXT", "OP3", "HOP3"))

#: Standard 20 amino acids + UNK + 4 RNA + N + 4 DNA + DN (excluding ASX, GLX, XLE, SEC, PYL, I, DI).
UPSTREAM_STANDARD_COMPONENTS: frozenset[str] = frozenset(
    (*AMINO_ACID_ONE_TO_THREE.values(), "UNK", "A", "C", "G", "U", "N", "DA", "DC", "DG", "DT", "DN")
)

#: Upstream standard components plus MSE (single-residue MET substitution).
UPSTREAM_STANDARD_WITH_MSE: frozenset[str] = UPSTREAM_STANDARD_COMPONENTS | frozenset({"MSE"})

#: Upstream Protenix-family standard components (single-residue MSE->MET, ASX->ASP, GLX->GLU).
UPSTREAM_STANDARD_PROTENIX: frozenset[str] = UPSTREAM_STANDARD_WITH_MSE | frozenset({"ASX", "GLX"})

_COMPONENT_SLOT_ALIAS: Mapping[str, str] = {"MSE": "MET", "ASX": "ASP", "GLX": "GLU"}
_ATOM_NAME_ALIAS: Mapping[tuple[str, str], str] = {
    ("MSE", "SE"): "SD",
    ("ASX", "XD1"): "OD1",
    ("ASX", "XD2"): "OD2",
    ("GLX", "XE1"): "OE1",
    ("GLX", "XE2"): "OE2",
}


@dataclass(frozen=True)
class LayoutTable:
    r"""
    One family's layout as data.

    ``residue_slots`` (per component id) and ``monomer_slots`` (per canonical monomer type of the component's class)
    name the atoms a component is addressed by, in slot order; a component named by neither table is not addressed
    when either table is given, and every atom is addressed when both are ``None``. ``hydrogens="exclude"`` leaves
    atoms with atomic number 1 unaddressed; ``exclude_designated_leaving`` leaves the designated port fragments
    (OXT/HXT, OP3/HOP3) unaddressed even when retained. ``per_atom_components`` says which polymer components are one
    token per atom (``"nonstandard"``: those whose class encoding is not ``EXACT``); components of no polymer class
    always are. ``exclude_unknown_ligands`` omits non-polymer components with an unknown element in the reference.
    ``representative`` maps a canonical class to its representative (distogram) atom, ``representative_default`` a
    monomer type to the fallback name.
    """

    family: str
    monomer_types: Mapping[MonomerType, int]
    residue_slots: Mapping[str, tuple[str | None, ...]] | None
    monomer_slots: Mapping[MonomerType, tuple[str | None, ...]] | None
    hydrogens: Literal["exclude", "include"]
    per_atom_components: Literal["nonstandard", "none", "all"]
    exclude_designated_leaving: bool
    centre_atom: Mapping[MonomerType, str]
    frame_atoms: Mapping[MonomerType, tuple[str, str, str]]
    representative: Mapping[int, str]
    representative_default: Mapping[MonomerType, str]
    exclude_water: bool = False
    exclude_unknown_ligands: bool = False
    standard_components: frozenset[str] | None = None


@dataclass(frozen=True)
class EncodingLoss:
    r"""The positions (components) whose canonical class does not encode their identity exactly."""

    component: NDArray[np.int64]
    canonical: NDArray[np.uint8]
    encoding: NDArray[np.uint8]


def token_layout(
    system: MolecularSystem, table: LayoutTable, *, atom_mask: NDArray[np.bool_] | None = None
) -> TokenLayout:
    r"""
    The family's token axis over the atoms it addresses (and ``atom_mask``, default every atom).

    A polymer component the table tokenizes per residue is one token centred on its ``centre_atom`` (per atom when
    that atom is not addressed); every other addressed atom is its own token. Components with no addressed atom have
    no token.
    """
    s = system.arrays()
    count = len(s["component_symbol"])
    atom_component = pointer_to_index(s["component_atom_ptr"])
    classes = token_classes(system)
    monomer = CLASS_MONOMER[classes.token]
    names = system.reference_atom_names()
    visible = np.ones(len(names), dtype=bool) if atom_mask is None else np.array(atom_mask, dtype=bool)
    if table.hydrogens == "exclude":
        visible &= s["atomic_number"] != 1
    if table.exclude_designated_leaving:
        visible &= s["atom_designation"] == 0
    if table.exclude_water or table.exclude_unknown_ligands:
        entity = s["instance_entity"][pointer_to_index(s["instance_component_ptr"])]
        kind = s["entity_type"][entity]
        excluded = (kind == EntityType.WATER) & table.exclude_water
        if table.exclude_unknown_ligands:
            unknown = s["atomic_number_state"] == state(Resolution.UNKNOWN, Basis.REFERENCE)
            affected = atom_component[unknown]
            excluded[affected] |= kind[affected] == EntityType.NONPOLYMER
        visible &= ~(known(s["entity_type_state"][entity]) & excluded)[atom_component]
    slot_names = _slot_names(system, table)
    if any(entry is not None for entry in slot_names):
        allowed = [frozenset(entry) if entry is not None else None for entry in slot_names]
        named = np.array(
            [allowed[c] is None or name in allowed[c] for c, name in zip(atom_component.tolist(), names.tolist())],
            dtype=bool,
        )
        visible &= named
    standard = _is_standard_component(system, classes, table)
    per_atom = {
        "nonstandard": ~standard,
        "none": np.zeros(count, dtype=bool),
        "all": np.ones(count, dtype=bool),
    }[table.per_atom_components]
    wanted = np.array([table.centre_atom.get(MonomerType(kind), "") for kind in monomer.tolist()] + [""])
    hit = visible & (names == wanted[np.where(monomer[atom_component] > 0, atom_component, count)])
    centre = np.full(count, -1, dtype=np.int64)
    first = np.flatnonzero(hit)[::-1]
    centre[atom_component[first]] = first
    residue = (monomer > 0) & ~per_atom & (centre >= 0)
    return tokenize(system, residue_token=residue, centre_atom=centre, atom_mask=visible)


def slot_map(system: MolecularSystem, layout: TokenLayout, table: LayoutTable) -> SlotMap:
    r"""
    The slot axis the family's tensors are indexed by.

    A residue token of a component the table names gets the table's names in order, each bound to its atom (``-1``
    when the token does not hold it); every other token gets its atoms in canonical order. Target atoms with no slot
    are ``unaddressed``.
    """
    slot_names = _slot_names(system, table)
    owner = pointer_to_index(layout.token_atom_ptr)
    if all(entry is None for entry in slot_names):
        atom, token = layout.token_atoms.copy(), owner
    else:
        names = system.reference_atom_names()
        atoms, tokens = [], []
        for t, component in enumerate(layout.token_component.tolist()):
            held = layout.token_atoms[layout.token_atom_ptr[t] : layout.token_atom_ptr[t + 1]].tolist()
            entry = slot_names[component]
            if entry is not None and layout.token_is_residue[t]:
                by_name = {str(names[a]): a for a in held}
                held = [by_name.get(name, -1) for name in entry]
            atoms += held
            tokens += [t] * len(held)
        atom, token = np.array(atoms, dtype=np.int64), np.array(tokens, dtype=np.int64)
    addressed = np.zeros(len(system.atom_symbol), dtype=bool)
    addressed[atom[atom >= 0]] = True
    return SlotMap(atom=atom, token=token, layout=layout, unaddressed=np.flatnonzero(~addressed).astype(np.int64))


def residue_tokens(system: MolecularSystem, layout: TokenLayout) -> NDArray[np.int64]:
    r"""Per component, its residue token or ``-1`` if absent or tokenized per atom."""
    tokens = np.full(len(system.component_symbol), -1, dtype=np.int64)
    residue = np.flatnonzero(layout.token_is_residue)
    tokens[layout.token_component[residue]] = residue
    return tokens


def model_tokens(system: MolecularSystem, layout: TokenLayout) -> tuple[NDArray[np.int64], EncodingLoss]:
    r"""The model input token of every token (its canonical class) and the positions with encoding loss."""
    classes = token_classes(system)
    components = np.unique(layout.token_component)
    lossy = components[classes.encoding[components] != Encoding.EXACT]
    return layout.token_class.astype(np.int64), EncodingLoss(lossy, classes.token[lossy], classes.encoding[lossy])


def token_representatives(system: MolecularSystem, layout: TokenLayout, table: LayoutTable) -> NDArray[np.int64]:
    r"""Per token, its representative (distogram) atom by the table's class and monomer rules, else its centre."""
    monomer = CLASS_MONOMER[layout.token_class]
    wanted = [
        table.representative.get(int(k), table.representative_default.get(MonomerType(m), ""))
        for k, m in zip(layout.token_class.tolist(), monomer.tolist())
    ]
    return _named(system, layout, np.array(wanted + [""])[: len(wanted)])


def token_frames(system: MolecularSystem, layout: TokenLayout, table: LayoutTable) -> NDArray[np.int64]:
    r"""Per token, its three frame atoms by the table's monomer rule (``[tokens, 3]``), each else its centre."""
    monomer = CLASS_MONOMER[layout.token_class].tolist()
    triples = [table.frame_atoms.get(MonomerType(m), ("", "", "")) for m in monomer]
    columns = [_named(system, layout, np.array([t[k] for t in triples] + [""])[: len(triples)]) for k in range(3)]
    return np.stack(columns, axis=1) if columns[0].size else np.zeros((0, 3), dtype=np.int64)


#: Fixed 24-slot CCD heavy-atom order for standard L-amino acids, RNA nucleotides, and DNA nucleotides.
#: Confidence-head per-atom readouts (``plddt_weight``, ``resolved_weight``) index this table; absent terminal
#: or missing atoms leave empty slots (notably ``OP3`` at slot 0 of non-5'-terminal RNA and DNA residues).
DENSE_ATOM_SLOTS: dict[str, dict[str, int]] = {
    name: {atom_name: slot for slot, atom_name in enumerate(atoms)}
    for name, atoms in {
        "ALA": ("N", "CA", "C", "O", "CB", "OXT"),
        "ARG": ("N", "CA", "C", "O", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2", "OXT"),
        "ASN": ("N", "CA", "C", "O", "CB", "CG", "OD1", "ND2", "OXT"),
        "ASP": ("N", "CA", "C", "O", "CB", "CG", "OD1", "OD2", "OXT"),
        "CYS": ("N", "CA", "C", "O", "CB", "SG", "OXT"),
        "GLN": ("N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "NE2", "OXT"),
        "GLU": ("N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "OE2", "OXT"),
        "GLY": ("N", "CA", "C", "O", "OXT"),
        "HIS": ("N", "CA", "C", "O", "CB", "CG", "ND1", "CD2", "CE1", "NE2", "OXT"),
        "ILE": ("N", "CA", "C", "O", "CB", "CG1", "CG2", "CD1", "OXT"),
        "LEU": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "OXT"),
        "LYS": ("N", "CA", "C", "O", "CB", "CG", "CD", "CE", "NZ", "OXT"),
        "MET": ("N", "CA", "C", "O", "CB", "CG", "SD", "CE", "OXT"),
        "PHE": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OXT"),
        "PRO": ("N", "CA", "C", "O", "CB", "CG", "CD", "OXT"),
        "SER": ("N", "CA", "C", "O", "CB", "OG", "OXT"),
        "THR": ("N", "CA", "C", "O", "CB", "OG1", "CG2", "OXT"),
        "TRP": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2", "OXT"),
        "TYR": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH", "OXT"),
        "VAL": ("N", "CA", "C", "O", "CB", "CG1", "CG2", "OXT"),
        "A": (
            "OP3",
            "P",
            "OP1",
            "OP2",
            "O5'",
            "C5'",
            "C4'",
            "O4'",
            "C3'",
            "O3'",
            "C2'",
            "O2'",
            "C1'",
            "N9",
            "C8",
            "N7",
            "C5",
            "C6",
            "N6",
            "N1",
            "C2",
            "N3",
            "C4",
        ),
        "C": (
            "OP3",
            "P",
            "OP1",
            "OP2",
            "O5'",
            "C5'",
            "C4'",
            "O4'",
            "C3'",
            "O3'",
            "C2'",
            "O2'",
            "C1'",
            "N1",
            "C2",
            "O2",
            "N3",
            "C4",
            "N4",
            "C5",
            "C6",
        ),
        "G": (
            "OP3",
            "P",
            "OP1",
            "OP2",
            "O5'",
            "C5'",
            "C4'",
            "O4'",
            "C3'",
            "O3'",
            "C2'",
            "O2'",
            "C1'",
            "N9",
            "C8",
            "N7",
            "C5",
            "C6",
            "O6",
            "N1",
            "C2",
            "N2",
            "N3",
            "C4",
        ),
        "U": (
            "OP3",
            "P",
            "OP1",
            "OP2",
            "O5'",
            "C5'",
            "C4'",
            "O4'",
            "C3'",
            "O3'",
            "C2'",
            "O2'",
            "C1'",
            "N1",
            "C2",
            "O2",
            "N3",
            "C4",
            "O4",
            "C5",
            "C6",
        ),
        "DA": (
            "OP3",
            "P",
            "OP1",
            "OP2",
            "O5'",
            "C5'",
            "C4'",
            "O4'",
            "C3'",
            "O3'",
            "C2'",
            "C1'",
            "N9",
            "C8",
            "N7",
            "C5",
            "C6",
            "N6",
            "N1",
            "C2",
            "N3",
            "C4",
        ),
        "DC": (
            "OP3",
            "P",
            "OP1",
            "OP2",
            "O5'",
            "C5'",
            "C4'",
            "O4'",
            "C3'",
            "O3'",
            "C2'",
            "C1'",
            "N1",
            "C2",
            "O2",
            "N3",
            "C4",
            "N4",
            "C5",
            "C6",
        ),
        "DG": (
            "OP3",
            "P",
            "OP1",
            "OP2",
            "O5'",
            "C5'",
            "C4'",
            "O4'",
            "C3'",
            "O3'",
            "C2'",
            "C1'",
            "N9",
            "C8",
            "N7",
            "C5",
            "C6",
            "O6",
            "N1",
            "C2",
            "N2",
            "N3",
            "C4",
        ),
        "DT": (
            "OP3",
            "P",
            "OP1",
            "OP2",
            "O5'",
            "C5'",
            "C4'",
            "O4'",
            "C3'",
            "O3'",
            "C2'",
            "C1'",
            "N1",
            "C2",
            "O2",
            "N3",
            "C4",
            "O4",
            "C5",
            "C7",
            "C6",
        ),
    }.items()
}

_DENSE_ATOM_SLOTS_WITH_UNKNOWN: dict[str, dict[str, int]] = {
    **DENSE_ATOM_SLOTS,
    **{
        name: {atom_name: slot for slot, atom_name in enumerate(atoms)}
        for name, atoms in {
            "UNK": ("N", "CA", "C", "O", "CB", "CG", "OXT"),
            "N": ("OP3", "P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "O2'", "C1'"),
            "DN": ("OP3", "P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "C1'"),
        }.items()
    },
}


def atom_token_index(
    system: MolecularSystem,
    slots: SlotMap,
    table: LayoutTable,
    *,
    component_mask: NDArray[np.bool_] | None = None,
    include_unknown: bool = True,
) -> NDArray[np.int64]:
    r"""
    Per-slot dense atom index within its token.

    Standard polymer residue tokens map each heavy atom to its fixed 24-slot CCD heavy-atom index so absent
    terminal or missing atoms (notably ``OP3`` at slot 0 of non-5'-terminal RNA and DNA nucleotides) stay
    aligned with the released confidence-head weight tables. Per-atom tokens occupy slot 0.
    """
    layout = slots.layout
    num_atoms = len(slots.atom)
    offsets = np.arange(num_atoms, dtype=np.int64) - layout.token_atom_ptr[slots.token]
    offsets[~layout.token_is_residue[slots.token]] = 0
    if num_atoms == 0:
        return offsets
    s = system.arrays()
    atom_names = system.reference_atom_names()
    component_names = system.text("component", s["component_symbol"]).tolist()
    classes = token_classes(system)
    monomer = CLASS_MONOMER[classes.token]
    standard_component = (monomer > 0) & _is_standard_component(system, classes, table)
    if component_mask is not None:
        standard_component &= np.asarray(component_mask, dtype=bool)
    slot_tables = _DENSE_ATOM_SLOTS_WITH_UNKNOWN if include_unknown else DENSE_ATOM_SLOTS
    token_tables: list[dict[str, int] | None] = [None] * len(layout.token_component)
    token_comp_names: list[str] = [""] * len(layout.token_component)
    for token_idx, comp in enumerate(layout.token_component.tolist()):
        if not layout.token_is_residue[token_idx] or not standard_component[comp]:
            continue
        wanted_centre = table.centre_atom.get(MonomerType(int(monomer[comp])), "")
        if wanted_centre and str(atom_names[layout.token_centre_atom[token_idx]]) != wanted_centre:
            continue
        comp_name = component_names[comp]
        token_comp_names[token_idx] = comp_name
        alias = _COMPONENT_SLOT_ALIAS.get(comp_name, comp_name) if table.standard_components is not None else comp_name
        token_tables[token_idx] = slot_tables.get(alias)
    for pos in range(num_atoms):
        token_idx = int(slots.token[pos])
        atom_table = token_tables[token_idx]
        if atom_table is None:
            continue
        atom_idx = int(slots.atom[pos])
        if atom_idx < 0:
            continue
        atom_name = str(atom_names[atom_idx])
        if table.standard_components is not None:
            atom_name = _ATOM_NAME_ALIAS.get((token_comp_names[token_idx], atom_name), atom_name)
        mapped = atom_table.get(atom_name)
        if mapped is not None:
            offsets[pos] = mapped
    return offsets


def normalized_atom_identities(
    system: MolecularSystem,
    atoms: NDArray[np.int64],
    *,
    mse_to_met: bool = False,
    asx_glx: bool = False,
) -> tuple[NDArray[np.str_], NDArray[np.int64]]:
    r"""Return atom names and atomic numbers with upstream ``MSE->MET`` and/or ``ASX/GLX->ASP/GLU`` substitutions."""
    names = system.reference_atom_names()[atoms].astype("U8", copy=True)
    numbers = system.atomic_number[atoms].astype(np.int64, copy=True)
    if not (mse_to_met or asx_glx) or len(atoms) == 0:
        return names, numbers
    comp = system.text("component", system.component_symbol)[pointer_to_index(system.component_atom_ptr)[atoms]]
    if mse_to_met:
        se = (comp == "MSE") & (names == "SE")
        names[se] = "SD"
        numbers[se] = 16
    if asx_glx:
        asx = comp == "ASX"
        if asx.any():
            names[asx & (names == "XD1")] = "OD1"
            names[asx & (names == "XD2")] = "OD2"
            numbers[asx & (numbers == 0)] = 8
        glx = comp == "GLX"
        if glx.any():
            names[glx & (names == "XE1")] = "OE1"
            names[glx & (names == "XE2")] = "OE2"
            numbers[glx & (numbers == 0)] = 8
    return names, numbers


def remap_asx_glx_tokens(system: MolecularSystem, layout: TokenLayout, tokens: NDArray[np.int64]) -> NDArray[np.int64]:
    r"""Map ``ASX`` residue tokens to ``D`` (ASP) and ``GLX`` residue tokens to ``E`` (GLU)."""
    comp = system.text("component", system.component_symbol)[layout.token_component]
    asx = comp == "ASX"
    glx = comp == "GLX"
    if not (asx.any() or glx.any()):
        return tokens
    out = tokens.astype(np.int64, copy=True)
    out[asx] = TOKEN_INDEX["D"]
    out[glx] = TOKEN_INDEX["E"]
    return out


def nonstandard_unknown_tokens(
    system: MolecularSystem,
    layout: TokenLayout,
    tokens: NDArray[np.int64],
    table: LayoutTable,
    *,
    rna_unknown: str = "RNA_N",
    dna_unknown: str = "DNA_N",
    atomized_unknown: str | None = None,
) -> NDArray[np.int64]:
    r"""Replace non-standard polymer residue classes with upstream unknown classes instead of CCD parent."""
    classes = token_classes(system)
    standard = _is_standard_component(system, classes, table)
    comp_std = standard[layout.token_component]
    monomer = CLASS_MONOMER[tokens]
    nonstd = (monomer > 0) & ~comp_std
    if not nonstd.any():
        return tokens
    out = tokens.astype(np.int64, copy=True)
    if atomized_unknown is not None:
        atomized = nonstd & ~layout.token_is_residue
        out[atomized] = TOKEN_INDEX[atomized_unknown]
        nonstd = nonstd & layout.token_is_residue
    out[nonstd & (monomer == int(MonomerType.PROTEIN))] = TOKEN_INDEX["X"]
    out[nonstd & (monomer == int(MonomerType.RNA))] = TOKEN_INDEX[rna_unknown]
    out[nonstd & (monomer == int(MonomerType.DNA))] = TOKEN_INDEX[dna_unknown]
    return out


def _is_standard_component(system: MolecularSystem, classes: TokenClasses, table: LayoutTable) -> NDArray[np.bool_]:
    r"""Per component, whether it belongs to the family's standard single-residue vocabulary."""
    if table.standard_components is None:
        return classes.encoding == Encoding.EXACT
    names = system.text("component", system.component_symbol)
    return np.isin(names, tuple(table.standard_components))


def _slot_names(system: MolecularSystem, table: LayoutTable) -> list[tuple[str | None, ...] | None]:
    r"""Per component, the names it is addressed by in slot order, or ``None`` for every atom."""
    if table.residue_slots is None and table.monomer_slots is None:
        return [None] * len(system.component_symbol)
    classes = token_classes(system)
    monomer = CLASS_MONOMER[classes.token]
    ids = system.text("component", system.component_symbol).tolist()
    residue_slots, monomer_slots = table.residue_slots or {}, table.monomer_slots or {}
    standard = _is_standard_component(system, classes, table)
    per_atom = {
        "nonstandard": ~standard,
        "none": np.zeros(len(ids), dtype=bool),
        "all": np.ones(len(ids), dtype=bool),
    }[table.per_atom_components]
    return [
        (
            None
            if kind > 0 and is_atom
            else (residue_slots[name] if name in residue_slots else monomer_slots.get(MonomerType(kind), ()))
        )
        for name, kind, is_atom in zip(ids, monomer.tolist(), per_atom.tolist())
    ]


def _named(system: MolecularSystem, layout: TokenLayout, wanted: NDArray[np.str_]) -> NDArray[np.int64]:
    r"""Per token, its atom named ``wanted[token]``, else its centre atom."""
    owner = pointer_to_index(layout.token_atom_ptr)
    names = system.reference_atom_names()[layout.token_atoms]
    hit = names == wanted[owner]
    found = layout.token_centre_atom.copy()
    first = np.flatnonzero(hit)[::-1]
    found[owner[first]] = layout.token_atoms[first]
    return found
