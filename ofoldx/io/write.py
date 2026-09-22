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
The one writer entry: a ``Structure`` to mmCIF or PDB. Every fact the format can carry is
written and every other one is reported, never stated as something else; an identifier the format requires and the
value does not know is assigned only when the caller asks. The file is published atomically. The reader round trip
(our reader; gemmi and biotite as third-party readers) is a test and corpus property, never control flow; a frame
stated only by ``_atom_sites.Cartn_transf_*`` is outside it, and the writer reports the loss (``frame``).
"""

from __future__ import annotations

import warnings
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from ..chemistry.definitions import ComponentLibrary, Definitions
from ..data.structure import Structure, StructureArrays
from ..errors import RequestRef, StructureRef, fail
from ..provenance import Basis, Records, Resolution, state
from .mmcif.encode import block_code, encode_mmcif
from .pdb.encode import encode_pdb
from .writing import publish

_SUFFIXES: dict[str, Literal["mmcif", "pdb"]] = {".cif": "mmcif", ".mmcif": "mmcif", ".pdb": "pdb", ".ent": "pdb"}


@dataclass(frozen=True)
class WriteReport:
    r"""
    What one write did: ``records`` holds an ``unencodable`` record (family, item) per fact the format did not
    carry, one per instance for those of its atoms or components (count: how many), and an ``identity_assigned``
    record (item, value) per assigned identifier.
    """

    path: str
    format: Literal["mmcif", "pdb"]
    records: Records


def write_structure(
    structure: Structure,
    path: str | PathLike,
    *,
    format: Literal["mmcif", "pdb"] | None = None,
    identity: Literal["source", "assign"] = "source",
    chains: Mapping[str, str] | None = None,
    block: str | None = None,
    definitions: Definitions | None = None,
    library: ComponentLibrary | None = None,
    require_definitions: bool = False,
    b_factors: NDArray[np.floating] | None = None,
    unsafe: bool = False,
) -> WriteReport:
    r"""
    Write ``structure`` to ``path``: every fact the format can carry, ``WriteReport.records`` naming each other one.

    A structure the reader built, written in its source's format, reads back as itself under the same CCD artifact,
    rules and configuration (chemical graph, atom identities, coordinate validity, knowledge states),
    except a frame stated only by ``_atom_sites.Cartn_transf_*``, whose loss is reported (``frame``), and a
    branch link's ``arom``/``delo``/``pi``/``poly`` order, which the value holds as ``?``: every unknown declared
    branch-link order is written ``?`` and reported (``order``), and an atom whose leaving state is undetermined, which
    no item of either format states per atom: written as the value holds it and reported per instance with its
    atoms (``atom_fate``), so a re-read is not guaranteed to restore that state; a
    transformed one (a projection, an edit, a model's output) is written best effort, and the reader may rebuild from
    the CCD what it no longer holds (an atom a projection removed is neither written nor stated as leaving).

    Args:
        structure: Structure to serialize.
        path: Destination file path.
        format: ``mmcif`` or ``pdb``; by default from the suffix (``.cif``, ``.mmcif``, ``.pdb``, ``.ent``).
        identity: ``source`` writes the identifiers the value carries; ``assign`` also assigns those the format
            requires and the value does not know (author number := sequence number, PDB chain from ``chains`` or a
            one-character instance symbol), each one reported.
        chains: PDB chain per instance symbol.
        block: The mmCIF data block code (default: the file name up to its first ``.``, each character a code cannot
            hold replaced by ``_``, cut to 75 characters).
        definitions: The definitions of the value's components whose definition is not the archive's (mmCIF
            writes them as ``chem_comp*`` and names the CCD artifact they were resolved against; their digests must be
            the components').
        library: The CCD artifact a re-read resolves definitions and PDB polymer types from: a definition equal to
            its entry is the archive's whatever its scope (no ``chem_comp*`` rows, no ``component_definition`` record;
            a re-read gives it archive scope), any other is not; ``configured_library()`` when None. With none given
            or configured, or (mmCIF) one other than the artifact ``definitions`` were resolved against, every
            definition not of archive scope is written (mmCIF with ``definitions``) or reported as not the archive's;
            with none given or configured, a PDB polymer type is checked by its state alone: a write never requires
            an artifact.
        require_definitions: Refuse to omit a component definition that the library cannot supply. A definition
            included in mmCIF whose standard rows cannot restate every detail is still written and reported.
        b_factors: mmCIF only: one B per atom (NaN for none) for the predicted atoms, such as a prediction's per-atom
            pLDDT. Predicted atoms are written with occupancy 1.0 either way; observed atoms keep their own values.
        unsafe: Assign missing required identifiers and write supported assumed values as explicit statements.
            Warn once about assumptions, conflicts, assignments and losses. Keep the report with the file since
            other readers may treat an assumption as a source declaration.

    Raises:
        UnsupportedError: ``write_identity_unknown`` for an identifier the format requires that the value does not
            know (under ``identity="source"`` without ``unsafe``), or ``write_identifier_unfit`` for an identifier or
            number the format cannot hold. With ``require_definitions=True``, ``write_definition_missing`` also refuses
            publication if a required definition would be omitted.
        InvalidRequestError: ``format_unknown`` for an unrecognised suffix or a ``format`` other than ``mmcif`` and
            ``pdb``; ``definition_set_mismatch``; ``value_invalid`` for a ``block`` that is no data block code or an
            ``identity`` other than ``source`` and ``assign``, or ``b_factors`` for PDB or not one value per atom.
    """
    path = Path(path)
    if format is None:
        format = _SUFFIXES.get(path.suffix.lower())
        if format is None:
            fail("format_unknown", RequestRef("path", str(path)))
    if format not in ("mmcif", "pdb"):
        fail("format_unknown", RequestRef("format", str(format)))
    if identity not in ("source", "assign"):
        fail("value_invalid", RequestRef("identity", str(identity)))
    if format == "mmcif":
        name = block_code(path.name.split(".")[0]) if block is None else block
        data, records = encode_mmcif(
            structure,
            block=name,
            identity=identity,
            definitions=definitions,
            library=library,
            b_factors=b_factors,
            unsafe=unsafe,
        )
    else:
        if b_factors is not None:
            fail("value_invalid", RequestRef("b_factors", "mmCIF only"))
        data, records = encode_pdb(structure, identity=identity, chains=chains, library=library, unsafe=unsafe)
    if require_definitions:
        for record in records:
            if record.code != "unencodable" or record.detail["family"] != "component_definition":
                continue
            item = str(record.detail["item"])
            if item in {"_chem_comp", "HETATM"}:
                ref = StructureRef(instance=record.subject[1], item=item)
                fail("write_definition_missing", ref, count=record.detail["count"], records=records)
    if unsafe and records:
        issues = sorted({str(r.detail.get("family", r.code)) for r in records})
        warnings.warn(f"{path}: unsafe write ({', '.join(issues)}). See WriteReport.records.", stacklevel=2)
    publish(path, data)
    return WriteReport(str(path), format, records)


def assign_author_identifiers(structure: Structure) -> Structure:
    r"""
    Populate missing author chain and residue numbers with derived identifiers.

    Args:
        structure: Structure whose instances or components may lack author-facing identifiers.

    Returns:
        ``structure`` unchanged when all author identifiers are present, or a derived copy with
        missing author chain codes populated from instance labels and missing author residue numbers
        populated sequentially without intra-chain collisions.
    """
    if (structure.instance_author_chain >= 0).all() and (structure.component_author_text >= 0).all():
        return structure

    system = structure.system
    arrays = structure.build()
    columns = arrays.columns
    symbols = dict(arrays.symbols)
    derived = state(Resolution.KNOWN, Basis.DERIVED)
    chains = {name: index for index, name in enumerate(symbols["chain"])}
    numbers = {name: index for index, name in enumerate(symbols["author_number"])}
    chain_ids = columns["instance_author_chain"]
    component_ids = columns["component_author_text"]
    labels = system.text("instance", system.instance_symbol)
    for index, label in enumerate(labels.tolist()):
        if chain_ids[index] < 0:
            chain_ids[index] = chains.setdefault(label, len(chains))
            columns["instance_author_chain_state"][index] = derived

    spans = list(zip(system.instance_component_ptr[:-1].tolist(), system.instance_component_ptr[1:].tolist()))
    occupied: dict[int, set[int]] = defaultdict(set)
    for chain, (start, end) in zip(chain_ids.tolist(), spans, strict=True):
        occupied[chain].update(
            int(columns["component_author_number"][index]) for index in range(start, end) if component_ids[index] >= 0
        )

    for chain, (start, end) in zip(chain_ids.tolist(), spans, strict=True):
        used = occupied[chain]
        for index in range(start, end):
            if component_ids[index] >= 0:
                continue
            number = int(columns["component_sequence_number"][index]) or index - start + 1
            while number in used:
                number += 1
            used.add(number)
            component_ids[index] = numbers.setdefault(str(number), len(numbers))
            columns["component_author_number"][index] = number
            columns["component_author_number_state"][index] = derived

    symbols["chain"] = tuple(chains)
    symbols["author_number"] = tuple(numbers)
    return Structure.from_arrays(system, StructureArrays(symbols, columns))
