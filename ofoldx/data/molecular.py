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
The ``MolecularSystem`` value: a coordinate-free molecular graph with external connections carrying
exact transforms, the reference-conformer pool, its single constructor and sorted-key lookups in both directions.

Axes: system → entity → instance → component → atom; edge; external; transform; stereocentre, stereobond, stereogroup;
reference pool. Every fact that can be unknown carries a ``<column>_state`` byte (``ofoldx.provenance``); symbol codes
index per-vocabulary families that projections never renumber. ``MolecularSystem`` itself is the bond graph: no second
graph object is stored.
"""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from ..errors import RequestRef, fail
from ..provenance import Resolution, known, resolution
from .validation import SYSTEM_COLUMNS, check_rows, pointer_to_index, publish_columns, validate_system

if TYPE_CHECKING:
    from ..chemistry.definitions import ChemicalComponent

#: Element symbols indexed by atomic number; ``X`` (0) is a source atom whose element is explicitly unknown.
ELEMENTS: list[str] = (
    "X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr "
    "Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt "
    "Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc "
    "Lv Ts Og"
).split()
#: The groups of each period in atomic-number order (the lanthanides and actinides are group 3).
_PERIOD_GROUPS = (
    (1, 18),
    (1, 2, *range(13, 19)),
    (1, 2, *range(13, 19)),
    tuple(range(1, 19)),
    tuple(range(1, 19)),
    (1, 2, *(3,) * 15, *range(4, 19)),
    (1, 2, *(3,) * 15, *range(4, 19)),
)
#: Periodic-table group and period of each element, indexed by atomic number like ``ELEMENTS`` (0 for ``X``).
GROUP_BY_ATOMIC_NUMBER: tuple[int, ...] = (0, *(group for groups in _PERIOD_GROUPS for group in groups))
PERIOD_BY_ATOMIC_NUMBER: tuple[int, ...] = (0, *(k for k, groups in enumerate(_PERIOD_GROUPS, 1) for _ in groups))


class BondKind(IntEnum):
    r"""The kind of a connection; 0 is the canonical zero of an undetermined kind."""

    COVALENT = 1
    COORDINATION = 2


class BondOrigin(IntEnum):
    r"""What produced an edge or external connection."""

    REFERENCE = 0
    JUNCTION = 1
    BRANCH_LINK = 2
    CONNECTION = 3
    CAP = 4
    RECIPE = 5
    DERIVED = 6


class AtomFate(IntEnum):
    r"""Atom fates; ``LEFT`` exists only in an ``AttachmentResult`` (left atoms do not exist in a value)."""

    RETAINED = 0
    UNDETERMINED = 1
    UNOBSERVED_ENDPOINT = 2
    LEFT = 3


class EndpointState(IntEnum):
    r"""The attachment outcome of a native endpoint (not a fact state byte); 0 in a column means "not an endpoint"."""

    DECLARED_BY_SOURCE = 1
    DERIVED_FROM_REFERENCE = 2
    DERIVED_FROM_VALENCE = 3
    INAPPLICABLE = 4
    UNKNOWN = 5
    CONFLICT = 6


class MonomerType(IntEnum):
    NONE = 0
    PROTEIN = 1
    RNA = 2
    DNA = 3


class ReferenceSource(IntEnum):
    r"""The conformer a definition supplies: ideal if complete, else model; never mixed per atom."""

    NONE = 0
    IDEAL = 1
    MODEL = 2
    CONTRADICTED = 3


class DefinitionScope(IntEnum):
    r"""The scope of the definition used for a component; ``NONE`` is a component without a definition."""

    NONE = 0
    ARCHIVE = 1
    CALLER = 2
    FILE = 3
    SMILES = 4
    RECIPE = 5


class EntityType(IntEnum):
    r"""``_entity.type`` (stated with ``entity_type_state``); 0 is the canonical zero of an undetermined type."""

    POLYMER = 1
    NONPOLYMER = 2
    BRANCHED = 3
    MACROLIDE = 4
    WATER = 5


class NstdLinkage(IntEnum):
    r"""``_entity_poly.nstd_linkage`` as stated (``entity_nstd_linkage_state``; no dictionary default)."""

    NO = 1
    YES = 2


class Designation(IntEnum):
    r"""Whether an atom lies in the designated leaving fragment of a port (a definition fact)."""

    NONE = 0
    PREVIOUS = 1
    NEXT = 2


_ENDPOINT_RESOLUTION = np.array(
    [Resolution.INAPPLICABLE, Resolution.KNOWN, Resolution.KNOWN, Resolution.KNOWN]
    + [Resolution.INAPPLICABLE, Resolution.UNKNOWN, Resolution.CONFLICT],
    dtype=np.uint8,
)


def endpoint_resolution(states: NDArray[np.uint8]) -> NDArray[np.uint8]:
    r"""
    The one projection of ``EndpointState`` onto ``Resolution``.

    Declared and derived outcomes are KNOWN, ``INAPPLICABLE`` and "not an endpoint" (0) are INAPPLICABLE, ``UNKNOWN``
    and ``CONFLICT`` keep their resolution.

    Examples:
        >>> endpoint_resolution(np.array([0, 2, 5, 6], dtype=np.uint8)).tolist()
        [2, 0, 1, 3]
    """
    return _ENDPOINT_RESOLUTION[check_rows("states", states, len(_ENDPOINT_RESOLUTION))]


@dataclass(frozen=True)
class Transforms:
    r"""
    Exact operations in the source's fractional basis.

    ``translation`` holds numerators over 24 with the lattice shift included. ``code`` is the stated or derived
    operation code packed as ``n·1000 + 100k + 10l + m`` (``n_klm``; ``-1`` none); it is independent of whether
    the matrix resolved. In the ``MolecularSystem`` table, row 0 is the identity (KNOWN×DEFINED) and the states are
    KNOWN×{DEFINED, DERIVED}, UNKNOWN×{NONE, DECLARED} or CONFLICT×NONE; an operation table of a ``Structure`` keeps
    file order and may hold KNOWN×DECLARED rows.
    """

    rotation: NDArray[np.int8]
    translation: NDArray[np.int16]
    code: NDArray[np.int32]
    state: NDArray[np.uint8]
    IDENTITY: ClassVar[int] = 0

    def is_identity(self) -> NDArray[np.bool_]:
        r"""Identify every resolved identity operation, including explicitly coded copies."""
        return (
            known(self.state)
            & (self.rotation == np.eye(3, dtype=np.int8)).all(axis=(1, 2))
            & (self.translation == 0).all(axis=1)
        )


@dataclass(frozen=True, slots=True)
class SystemArrays:
    r"""The molecular columns, symbol families and free definitions needed for reference features."""

    symbols: Mapping[str, tuple[str, ...]]
    columns: MutableMapping[str, NDArray]
    reference_components: tuple[ChemicalComponent, ...] = ()


@dataclass(frozen=True, slots=True)
class AtomSite:
    r"""An atom named by instance symbol, component ordinal within the instance and atom name."""

    instance: str
    component: int
    atom: str


@dataclass(frozen=True, slots=True)
class ComponentRef:
    r"""A component named by instance symbol and its ordinal within the instance."""

    instance: str
    component: int


@dataclass(frozen=True, eq=False, slots=True, init=False)
class MolecularSystem:
    r"""
    A frozen, validated molecular graph.

    ``from_arrays`` is the only construction; ``build`` returns a writable copy for the operations of ``ofoldx.data``.
    Lookups return ``-1`` for a key that names nothing in the value; each caller raises its own condition.

    ``reference_charge`` records the atom's charge in the component definition. ``formal_charge`` describes the
    realised atom. Each has its own state. ``component_protonation_only`` marks topologies incomplete only
    because of unresolved protonation or unassigned extra hydrogens. ``reference_components`` retains the free
    definitions needed to resolve renamed atoms or regenerate contradicted conformers.
    """

    system_entity_ptr: NDArray[np.int64]
    system_instance_ptr: NDArray[np.int64]
    entity_symbol: NDArray[np.int32]
    entity_type: NDArray[np.uint8]
    entity_type_state: NDArray[np.uint8]
    entity_polymer_type: NDArray[np.int32]
    entity_polymer_type_state: NDArray[np.uint8]
    entity_nstd_linkage: NDArray[np.uint8]
    entity_nstd_linkage_state: NDArray[np.uint8]
    instance_symbol: NDArray[np.int32]
    instance_entity: NDArray[np.int32]
    instance_connections_complete: NDArray[np.bool_]
    instance_component_ptr: NDArray[np.int64]
    component_symbol: NDArray[np.int32]
    component_definition_scope: NDArray[np.uint8]
    component_definition_digest: NDArray[np.int64]
    component_monomer_type: NDArray[np.uint8]
    component_monomer_type_state: NDArray[np.uint8]
    component_port: NDArray[np.int32]
    component_topology_complete: NDArray[np.bool_]
    component_protonation_only: NDArray[np.bool_]
    component_heavy_atoms_complete: NDArray[np.bool_]
    component_atom_ptr: NDArray[np.int64]
    component_parent_ptr: NDArray[np.int64]
    component_parent: NDArray[np.int32]
    component_definition_parent_ptr: NDArray[np.int64]
    component_definition_parent: NDArray[np.int32]
    atom_symbol: NDArray[np.int32]
    atomic_number: NDArray[np.uint8]
    atomic_number_state: NDArray[np.uint8]
    isotope: NDArray[np.uint16]
    formal_charge: NDArray[np.int8]
    formal_charge_state: NDArray[np.uint8]
    reference_charge: NDArray[np.int8]
    reference_charge_state: NDArray[np.uint8]
    implicit_hydrogens: NDArray[np.int8]
    implicit_hydrogens_state: NDArray[np.uint8]
    atom_valence: NDArray[np.int8]
    atom_valence_state: NDArray[np.uint8]
    atom_aromatic: NDArray[np.bool_]
    atom_aromatic_state: NDArray[np.uint8]
    atom_fate: NDArray[np.uint8]
    atom_endpoint_state: NDArray[np.uint8]
    atom_designation: NDArray[np.uint8]
    atom_reference_row: NDArray[np.int32]
    reference_pool_coordinates: NDArray[np.float32]
    reference_pool_source: NDArray[np.uint8]
    edge_index: NDArray[np.int32]
    bond_order: NDArray[np.uint8]
    bond_order_state: NDArray[np.uint8]
    bond_aromatic: NDArray[np.bool_]
    bond_aromatic_state: NDArray[np.uint8]
    bond_kind: NDArray[np.uint8]
    bond_kind_state: NDArray[np.uint8]
    bond_direction: NDArray[np.int8]
    bond_direction_state: NDArray[np.uint8]
    bond_origin: NDArray[np.uint8]
    bond_connection_type: NDArray[np.int32]
    bond_declared_leaving_ptr: NDArray[np.int64]
    bond_declared_leaving: NDArray[np.int32]
    bond_declared_leaving_side: NDArray[np.uint8]
    external_atom: NDArray[np.int32]
    external_partner_instance: NDArray[np.int32]
    external_partner_component: NDArray[np.int32]
    external_partner_atom: NDArray[np.int32]
    external_transform: NDArray[np.int32]
    external_order: NDArray[np.uint8]
    external_order_state: NDArray[np.uint8]
    external_aromatic: NDArray[np.bool_]
    external_aromatic_state: NDArray[np.uint8]
    external_kind: NDArray[np.uint8]
    external_kind_state: NDArray[np.uint8]
    external_direction: NDArray[np.int8]
    external_direction_state: NDArray[np.uint8]
    external_origin: NDArray[np.uint8]
    external_connection_type: NDArray[np.int32]
    external_declared_leaving_ptr: NDArray[np.int64]
    external_declared_leaving: NDArray[np.int32]
    external_declared_leaving_side: NDArray[np.uint8]
    transform_rotation: NDArray[np.int8]
    transform_translation: NDArray[np.int16]
    transform_code: NDArray[np.int32]
    transform_state: NDArray[np.uint8]
    stereocentre_atom: NDArray[np.int32]
    stereocentre_parity: NDArray[np.int8]
    stereocentre_neighbors: NDArray[np.int32]
    stereocentre_state: NDArray[np.uint8]
    stereobond_edge: NDArray[np.int32]
    stereobond_value: NDArray[np.int8]
    stereobond_reference: NDArray[np.int32]
    stereobond_state: NDArray[np.uint8]
    stereogroup_kind: NDArray[np.uint8]
    stereogroup_ptr: NDArray[np.int64]
    stereogroup_member: NDArray[np.int32]
    reference_components: tuple[ChemicalComponent, ...] = field(repr=False)
    _symbols: Mapping[str, tuple[str, ...]] = field(repr=False)
    _columns: Mapping[str, NDArray[Any]] = field(repr=False)
    _cache: dict[Any, Any] = field(init=False, repr=False)

    def __new__(cls) -> MolecularSystem:
        raise TypeError("Construct a molecular system with MolecularSystem.from_arrays()")

    @classmethod
    def from_arrays(cls, arrays: SystemArrays) -> MolecularSystem:
        r"""Publish read-only copies of ``arrays``, validate them once and wrap them."""
        columns = publish_columns(arrays.columns, arrays.symbols, SYSTEM_COLUMNS)
        validate_system(columns, arrays.symbols)
        return cls._from_published(columns, arrays.symbols, arrays.reference_components)

    def __reduce__(self):
        return type(self)._from_published, (dict(self._columns), dict(self._symbols), self.reference_components)

    def arrays(self) -> Mapping[str, NDArray[Any]]:
        r"""The read-only columns by name."""
        return self._columns

    def symbols(self) -> Mapping[str, tuple[str, ...]]:
        r"""The symbol families by name."""
        return self._symbols

    def build(self) -> SystemArrays:
        r"""Writable, independent copies of every column and family."""
        return SystemArrays(
            dict(self.symbols()),
            {name: array.copy() for name, array in self.arrays().items()},
            self.reference_components,
        )

    @property
    def instance_entity_ordinal(self) -> NDArray[np.int64]:
        r"""The zero-based position of each instance among the instances of its entity, in instance order."""
        entity = self.instance_entity
        order = np.argsort(entity, kind="stable")
        ordered = entity[order]
        ordinal = np.empty(len(entity), dtype=np.int64)
        ordinal[order] = np.arange(len(entity)) - np.searchsorted(ordered, ordered)
        return ordinal

    @property
    def instance_cyclic_period(self) -> NDArray[np.int64]:
        r"""
        The component count of each head-to-tail cyclic instance, zero for other instances.

        An instance must contain at least two components. A known covalent edge must join the first component's
        previous port to the last component's next port.
        """
        pointer = self.instance_component_ptr
        periods = np.zeros(len(pointer) - 1, dtype=np.int64)
        covalent = known(self.bond_kind_state) & (self.bond_kind == BondKind.COVALENT)
        pairs = {tuple(edge) for edge in self.edge_index[:, covalent].T.tolist()}
        for instance, (start, stop) in enumerate(zip(pointer[:-1].tolist(), pointer[1:].tolist())):
            if stop - start < 2:
                continue
            head, tail = int(self.component_port[start, 0]), int(self.component_port[stop - 1, 1])
            if head >= 0 and tail >= 0 and (min(head, tail), max(head, tail)) in pairs:
                periods[instance] = stop - start
        return periods

    @property
    def component_hydrogens_complete(self) -> NDArray[np.bool_]:
        r"""
        Per component, whether every hydrogen-counting atom (any but a hydrogen) has a decided hydrogen count now: its
        ``implicit_hydrogens_state`` is KNOWN, or INAPPLICABLE (no count applies to decide); an UNKNOWN or
        CONFLICT count is not decided.
        """
        if "hydrogens" not in self._cache:
            count = len(self.component_symbol)
            owner = pointer_to_index(self.component_atom_ptr)
            decided = np.isin(resolution(self.implicit_hydrogens_state), (Resolution.KNOWN, Resolution.INAPPLICABLE))
            undecided = (self.atomic_number != 1) & ~decided
            complete = np.bincount(owner[undecided], minlength=count) == 0
            complete.flags.writeable = False
            self._cache["hydrogens"] = complete
        return self._cache["hydrogens"]

    def instance_index(self, symbols: Sequence[str]) -> NDArray[np.int64]:
        r"""
        The instance carrying each symbol, ``-1`` for a symbol of no instance.

        A symbol carried by instances of several systems (a batch) is ambiguous: ``value_invalid``.
        """
        if "instance" not in self._cache:
            codes = self.instance_symbol.astype(np.int64)
            table = np.full(len(self.symbols()["instance"]) + 1, -1, dtype=np.int64)
            counts = np.bincount(codes, minlength=len(table))
            table[codes] = np.arange(len(codes))
            table[counts > 1] = -2
            self._cache["instance"] = table
        family = self._codes("instance")
        query = np.array([family.get(symbol, -1) for symbol in symbols], dtype=np.int64)
        found = self._cache["instance"][query]
        if (found == -2).any():
            ambiguous = symbols[int(np.flatnonzero(found == -2)[0])]
            fail("value_invalid", RequestRef("instance", ambiguous), invariant="instance_symbol_ambiguous")
        return found

    def component_index(self, refs: Sequence[ComponentRef]) -> NDArray[np.int64]:
        r"""The component of each reference, ``-1`` when the instance is unknown or the ordinal is past it."""
        instance = self.instance_index([ref.instance for ref in refs])
        ordinal = np.array([ref.component for ref in refs], dtype=np.int64)
        pointer = self.instance_component_ptr
        start = np.append(pointer[:-1], 0)[instance]
        count = np.append(np.diff(pointer), 0)[instance]
        valid = (instance >= 0) & (ordinal >= 0) & (ordinal < count)
        return np.where(valid, start + ordinal, -1)

    def component_refs(self, components: NDArray[np.int64]) -> tuple[ComponentRef, ...]:
        r"""The ``ComponentRef`` of each component: the exact inverse of ``component_index``."""
        components = check_rows("components", components, len(self.component_symbol), shape=(None,))
        pointer = self.instance_component_ptr
        instance = np.searchsorted(pointer, components, side="right") - 1
        texts = self.text("instance", self.instance_symbol[instance])
        return tuple(ComponentRef(str(t), int(o)) for t, o in zip(texts, components - pointer[instance]))

    def atom_index(self, sites: Sequence[AtomSite], *, reference: bool = False) -> NDArray[np.int64]:
        r"""Resolve sites by file name or, with ``reference=True``, by aligned reference name. Missing sites give -1."""
        key = (
            "reference_atoms" if reference and any(d.archive_atom_names for d in self.reference_components) else "atoms"
        )
        if key not in self._cache:
            if key == "reference_atoms":
                names, codes = np.unique(self.reference_atom_names(), return_inverse=True)
                family = dict(zip(names.tolist(), range(len(names))))
            else:
                family, codes = self._codes("atom"), self.atom_symbol
            owner = pointer_to_index(self.component_atom_ptr)
            keys = owner * (len(family) + 1) + codes
            order = np.argsort(keys, kind="stable")
            self._cache[key] = keys[order], order, family
        keys, order, family = self._cache[key]
        component = self.component_index([ComponentRef(site.instance, site.component) for site in sites])
        code = np.array([family.get(site.atom, -1) for site in sites], dtype=np.int64)
        query = component * (len(family) + 1) + code
        position = np.clip(np.searchsorted(keys, query), 0, max(len(keys) - 1, 0))
        hit = (component >= 0) & (code >= 0) & (len(keys) > 0)
        hit &= keys[position] == query if len(keys) else False
        return np.where(hit, order[position] if len(keys) else -1, -1)

    def reference_atom_names(self) -> NDArray[np.str_]:
        r"""Atom names for reference lookups, retaining the source names for atoms without a proven correspondence."""
        if "reference_names" not in self._cache:
            names = self.text("atom", self.atom_symbol)
            for definition in self.reference_components:
                if not definition.archive_atom_names:
                    continue
                mapping = dict(zip(definition.atom_names, definition.archive_atom_names, strict=True))
                names = names.astype(np.result_type(names, np.asarray(definition.archive_atom_names)), copy=False)
                for c in np.flatnonzero(self.component_definition_digest == definition.digest):
                    start, stop = self.component_atom_ptr[c : c + 2]
                    names[start:stop] = [mapping.get(n, n) for n in names[start:stop]]
            names.flags.writeable = False
            self._cache["reference_names"] = names
        return self._cache["reference_names"]

    def reference_coordinates(self) -> tuple[NDArray[np.float64], NDArray[np.uint8]]:
        r"""Per atom, its reference-conformer coordinates and source (zeros, ``ReferenceSource.NONE`` without one)."""
        row = self.atom_reference_row.astype(np.int64)
        present = row >= 0
        coordinates = np.zeros((len(row), 3), dtype=np.float64)
        source = np.zeros(len(row), dtype=np.uint8)
        coordinates[present] = self.reference_pool_coordinates[row[present]]
        source[present] = self.reference_pool_source[row[present]]
        return coordinates, source

    def text(self, family: str, codes: NDArray[np.int32]) -> NDArray[np.str_]:
        r"""The symbols of ``codes`` in ``family``, ``""`` for ``-1`` (diagnostics and writers only)."""
        table = self.symbols()[family]
        return np.asarray((*table, ""), dtype=np.str_)[check_rows("codes", codes, len(table), low=-1)]

    @classmethod
    def _from_published(
        cls,
        columns: Mapping[str, NDArray[Any]],
        symbols: Mapping[str, tuple[str, ...]],
        reference_components: tuple[ChemicalComponent, ...],
    ) -> MolecularSystem:
        r"""Wrap one published column set for attribute and mapping access."""
        system = object.__new__(cls)
        readonly = dict(columns)
        for name, array in readonly.items():
            array.flags.writeable = False
            object.__setattr__(system, name, array)
        object.__setattr__(system, "_symbols", MappingProxyType({k: tuple(v) for k, v in symbols.items()}))
        object.__setattr__(system, "_columns", MappingProxyType(readonly))
        if reference_components:
            used = set(columns["component_definition_digest"].tolist())
            reference_components = tuple({d.digest: d for d in reference_components if d.digest in used}.values())
        object.__setattr__(system, "reference_components", reference_components)
        object.__setattr__(system, "_cache", {})
        return system

    def _codes(self, family: str) -> dict[str, int]:
        key = ("codes", family)
        if key not in self._cache:
            self._cache[key] = {text: code for code, text in enumerate(self.symbols()[family])}
        return self._cache[key]


def target_instances(system: MolecularSystem, entity: str, instance: str | None) -> NDArray[np.int64]:
    r"""Resolve one named instance or all copies of a single entity, returning no rows for an unknown target."""
    code = system._codes("entity").get(entity, -1)
    if instance is not None:
        rows = system.instance_index([instance])
        if rows[0] < 0 or system.entity_symbol[system.instance_entity[rows[0]]] != code:
            return rows[:0]
        return rows
    rows = np.flatnonzero(system.entity_symbol[system.instance_entity] == code)
    if np.unique(system.instance_entity[rows]).size > 1:
        fail("value_invalid", RequestRef("entity", entity), invariant="entity_symbol_ambiguous")
    return rows
