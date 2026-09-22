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
The ``ReadReport`` of one read and the records it holds.

What was read (source, the selection that took effect, the definitions the value was built from and the CCD artifact
they were resolved against), every Conflict, Unknown, unrealised declaration and finding as ``Records``, the
counted-only standard derivations and the document metadata. Identity facts, states and masks live in the
``Structure``; valence excess and exclusion policy belong to the consumer.

Subjects index the ``Structure`` whose digest ``structure_digest`` names.
"""

from __future__ import annotations

import os
import warnings
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, cast

from ..chemistry.declarations import AssumptionSet
from ..chemistry.definitions import Definitions
from ..errors import RecordKind, StructureRef, fail
from ..provenance import Record, Records, SourceRefs
from .tables import DocumentMetadata

ReadErrors = Literal["raise", "record", "recover"]

_READINGS = (StructureRef(item="one physical edge, restated"), StructureRef(item="distinct physical edges"))


@dataclass(frozen=True)
class SourceInfo:
    r"""Source path, digest of the decompressed content, format and selected block."""

    path: str | None
    sha256: str
    format: Literal["mmcif", "pdb", "unknown"]
    block: str | None


@dataclass(frozen=True)
class AppliedSelection:
    r"""
    The selection that took effect: the model read, the assembly, the altloc policy and the consumer assumption
    rules enabled (the facts they decided carry the KNOWN×ASSUMED state). ``coherent_alternates`` records a
    representative zero-based source atom row and selected label per site in a connected conformer group.
    ``coherent_absences`` records a representative source row per site selected without coordinates.
    ``errors`` records the requested policy. The report lists any recovery actions.
    """

    model_number: int | None
    assembly: str | None
    altloc: str
    assumptions: AssumptionSet
    coherent_alternates: tuple[tuple[int, str], ...] = ()
    coherent_absences: tuple[int, ...] = ()
    errors: ReadErrors = "raise"


@dataclass(frozen=True, eq=False)
class ReadReport:
    r"""
    The report of one read. ``records`` hold every Conflict, Unknown, unrealised declaration and finding (kind
    from the code); ``bulk`` the counted-only standard derivations (``standard_junction_endpoint``: endpoints);
    ``refs`` the read's references; the CCD artifact consulted is ``definitions.library``.
    """

    source: SourceInfo
    selection: AppliedSelection
    metadata: DocumentMetadata
    definitions: Definitions
    structure_digest: str
    records: Records
    bulk: Mapping[str, int]
    refs: SourceRefs

    def conflicts(self) -> Records:
        return self.records.where(kind=RecordKind.CONFLICT)

    def unknowns(self) -> Records:
        return self.records.where(kind=RecordKind.UNKNOWN)

    def unrealised(self) -> Records:
        return self.records.where(kind=RecordKind.UNREALISED)

    def findings(self) -> Records:
        return self.records.where(kind=RecordKind.FINDING)

    def summary(self) -> Mapping[str, int]:
        r"""Records per code name and ``bulk.<key>``."""
        return dict(self.records.counts()) | {f"bulk.{key}": int(value) for key, value in self.bulk.items()}

    def raise_for_conflicts(self) -> None:
        r"""Raise the strict read error for conflicts or ambiguous covalent connections."""
        conflicts = self.conflicts()
        if len(conflicts):
            fail("read_conflicts", conflicts=tuple(conflicts), report=self)
        found = self._ambiguous_connections()
        if found:
            atoms = sorted(
                {atom for record in found for atom in cast(tuple[int, ...], record.detail["atoms"]) if atom >= 0}
            )
            sources = dict.fromkeys(source for record in found for source in record.sources)
            refs = [StructureRef(atom=atom) for atom in atoms] + list(sources)
            fail("read_ambiguous_connections", *refs, candidates=_READINGS, connections=found, report=self)

    def warn_for_conflicts(self) -> None:
        r"""Warn once per conflict code or unresolved covalent connection kind for this read."""
        groups: dict[str, list[Record]] = defaultdict(list)
        for record in (*self.conflicts(), *self._ambiguous_connections()):
            groups[record.code].append(record)
        source = self.source.path or self.source.block or self.source.format
        for code, records in groups.items():
            first = records[0]
            location = first.sources[0] if first.sources else first.subject
            detail = f" {dict(first.detail)}" if first.detail else ""
            warnings.warn(
                f"{source} model {self.selection.model_number}: {code} ({len(records)}), first at {location}{detail}",
                skip_file_prefixes=(os.path.dirname(__file__),),
            )

    def _ambiguous_connections(self) -> tuple[Record, ...]:
        r"""Return the ambiguous connections that can change the covalent graph."""
        return tuple(r for r in self.records.where(code="ambiguous_connection") if r.detail["covalent"])

    def __reduce__(self):  # a MappingProxyType does not pickle (e.g. across processes)
        return _report, ({**vars(self), "bulk": dict(self.bulk)},)


def _report(values: dict) -> ReadReport:
    return ReadReport(**(values | {"bulk": MappingProxyType(values["bulk"])}))
