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
Format dispatch and the ``Source`` value: the raw content of one mmCIF block or one PDB file, decoded into the shared
tables on request.

A ``Source`` holds every category of the block as typed columns (mmCIF) or every record line (PDB), uninterpreted.
``Source.tables(model)`` decodes once per source and recovery policy. The tables are shared by all
models' views, which differ only in the selected model's cross-category checks (``io.tables.model_view``).
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace
from typing import Literal, cast

import gemmi
import numpy as np

from ..errors import OFoldXError, RequestRef, SourceRef, fail
from .cif import CifCategory, TokenState, decompress, parse_cif
from .mmcif.decode import decode_mmcif, mmcif_metadata
from .pdb.decode import decode_pdb, pdb_metadata, pdb_models, split_lines
from .pdb.records import RECORD_NAMES, RECORDS, PdbLines
from .tables import DocumentMetadata, SourceTables, model_view

_BOM = b"\xef\xbb\xbf"  # a UTF-8 byte order mark: no content (CIF 2.0 permits one; editors add one)


@dataclass(frozen=True, eq=False)
class Source:
    r"""
    One source document. ``sha256`` is the digest of the decompressed content (a leading UTF-8 byte order mark
    included; the decoders never see one); ``models`` the ``pdbx_PDB_model_num`` / ``MODEL`` serials in file order
    (``(1,)`` when the format states none).
    """

    path: str | None
    sha256: str
    format: Literal["mmcif", "pdb"]
    block: str | None
    categories: Mapping[str, CifCategory]
    lines: PdbLines | None
    models: tuple[int, ...]
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def metadata(self) -> DocumentMetadata:
        if "metadata" not in self._cache:
            if self.format == "mmcif":
                self._cache["metadata"] = mmcif_metadata(self.categories)
            else:
                self._cache["metadata"] = pdb_metadata(cast(PdbLines, self.lines))
        return self._cache["metadata"]

    def tables(self, model: int, *, recover: bool = False) -> SourceTables:
        r"""Decode model tables and reuse cached columns for reads with the same recovery policy."""
        key = ("tables", recover)
        base = self._cache.get(key)
        if base is not None:
            return model_view(base, model, recover=recover)
        if self.format == "mmcif":
            view = decode_mmcif(self.categories, model, block=self.block, recover=recover)
        else:
            view = decode_pdb(cast(PdbLines, self.lines), model, recover=recover)
        self._cache[key] = view
        return view


def read_source(
    path: str | os.PathLike[str], *, format: Literal["mmcif", "pdb"] | None = None, block: str | None = None
) -> Source:
    r"""
    Read one source file, gzip-compressed or not (by content); the format is detected by content when not
    given (``format_unknown`` for a ``format`` other than ``mmcif`` and ``pdb``).
    """
    with open(path, "rb") as stream:
        data = stream.read()
    return _source(data, os.fspath(path), format, block)


def parse_source(data: str | bytes, *, format: Literal["mmcif", "pdb"], block: str | None = None) -> Source:
    return _source(data.encode() if isinstance(data, str) else data, None, format, block)


def recover_coordinates(
    source: Source | str | os.PathLike[str], *, model: int | None = None
) -> tuple[Source, Literal["mmcif", "pdb", "unknown"]]:
    r"""Project recoverable coordinates into a minimal mmCIF source carrying the original path and digest."""
    format: Literal["mmcif", "pdb", "unknown"]
    if isinstance(source, Source):
        path, digest, block = source.path, source.sha256, source.block
        format = source.format
        if format == "pdb":
            lines = (row.tobytes().rstrip(b"\0") for row in cast(PdbLines, source.lines).text)
            observations = _pdb_observations(lines)
        else:
            observations = _cif_observations(source.categories.get("atom_site"))
    else:
        path = os.fspath(source)
        with open(path, "rb") as stream:
            raw = stream.read()
        block = None
        data = raw
        observations = iter(())
        try:
            data = decompress(raw)
        except OFoldXError:
            format = "unknown"
        else:
            content = data.removeprefix(_BOM)
            try:
                format = _detect(content)
            except OFoldXError:
                format = "pdb" if re.search(rb"^(ATOM  |HETATM)", content, re.MULTILINE) else "unknown"
            if format == "pdb":
                observations = _pdb_observations(iter(content.splitlines()))
            elif format == "mmcif":
                try:
                    chosen = parse_cif(content).block(0)
                except OFoldXError:
                    pass
                else:
                    block = chosen.name
                    observations = _cif_observations(chosen.categories.get("atom_site"))
        digest = hashlib.sha256(data).hexdigest()

    models: dict[int, list[tuple]] = {}
    for serial, *observation in observations:
        rows = models.setdefault(serial, [])
        if np.isfinite(observation[-1]).all():
            rows.append(tuple(observation))
    selected = model if model is not None and model in models else next(iter(models), 1)
    rows = models.get(selected, [])
    document = gemmi.cif.Document()
    recovered = document.add_new_block(block or "recovery")
    if rows:
        loop = recovered.init_mmcif_loop(
            "_atom_site.",
            (
                "id",
                "type_symbol",
                "label_asym_id",
                "label_comp_id",
                "label_atom_id",
                "auth_seq_id",
                "Cartn_x",
                "Cartn_y",
                "Cartn_z",
                "pdbx_formal_charge",
                "pdbx_PDB_model_num",
            ),
        )
        reserved = {label_chain for label_chain, *_ in rows if label_chain}
        chains: dict[str, str] = {}
        sites: dict[tuple, tuple[str, set[str]]] = {}
        for ordinal, (
            label_chain,
            author_chain,
            label_seq,
            author_seq,
            insertion,
            comp,
            atom,
            element,
            xyz,
        ) in enumerate(rows, 1):
            chain = label_chain
            if not chain:
                if author_chain not in chains:
                    name = author_chain or "observed"
                    while name in reserved:
                        name += "'"
                    chains[author_chain] = name
                    reserved.add(name)
                chain = chains[author_chain]
            position = label_seq or author_seq
            comp = comp or "UNK"
            key = (chain, bool(label_seq), position, insertion, comp, None if position else ordinal)
            site, used = sites.setdefault(key, (str(ordinal), set()))
            atom = atom or element
            while atom in used:
                atom += "'"
            used.add(atom)
            loop.add_row(
                [
                    str(ordinal),
                    element,
                    gemmi.cif.quote(chain),
                    gemmi.cif.quote(comp),
                    gemmi.cif.quote(atom),
                    site,
                    *(repr(float(value)) for value in xyz),
                    "?",
                    str(selected),
                ]
            )
    projection = parse_source(recovered.as_string(), format="mmcif")
    return replace(projection, path=path, sha256=digest), format


def _cif_observations(category: CifCategory | None) -> Iterator[tuple]:
    r"""Read the atom observations without decoding their chemical declarations."""
    if category is None:
        return
    items = (
        "pdbx_PDB_model_num",
        "label_asym_id",
        "auth_asym_id",
        "label_seq_id",
        "auth_seq_id",
        "pdbx_PDB_ins_code",
        "label_comp_id",
        "auth_comp_id",
        "label_atom_id",
        "auth_atom_id",
        "type_symbol",
        "Cartn_x",
        "Cartn_y",
        "Cartn_z",
    )
    for row in zip(*(category.text(item)[0] for item in items)):
        serial, label, author, seq, number, ins, comp, auth_comp, atom, auth_atom, element, *xyz = (
            value.decode() for value in row
        )
        try:
            model = int(serial)
        except ValueError:
            model = 1
        if not -(2**31) <= model < 2**31:
            model = 1
        symbol = element.upper() if element.upper() in ("D", "T") else gemmi.Element(element).name
        yield model, label, author, seq, number, ins, comp or auth_comp, atom or auth_atom, symbol, tuple(
            gemmi.cif.as_number(value) for value in xyz
        )


def _pdb_observations(lines: Iterator[bytes]) -> Iterator[tuple]:
    r"""Read the PDB coordinate records through Gemmi, excluding invalid Cartesian positions."""
    axes = [field for field in RECORDS["ATOM"] if field.column in ("x", "y", "z")]
    records = []
    for line in lines:
        record = line[:6].rstrip()
        if record in (b"MODEL", b"ENDMDL", b"TER") or (
            record in (b"ATOM", b"HETATM")
            and all(
                np.isfinite(gemmi.cif.as_number(line[field.start : field.stop].decode("ascii", "replace").strip()))
                for field in axes
            )
        ):
            records.append(line[:80])
    try:
        structure = gemmi.read_pdb_string(b"\n".join(records), split_chain_on_ter=True)
    except (RuntimeError, ValueError):
        return
    for model in structure:
        reserved = {chain.name for chain in model}
        used: set[str] = set()
        for chain in model:
            label = chain.name
            if label in used:
                while label in reserved:
                    label += "'"
                reserved.add(label)
            used.add(label)
            for residue in chain:
                for atom in residue:
                    yield (
                        model.num,
                        label,
                        "",
                        "",
                        str(residue.seqid.num),
                        residue.seqid.icode.strip(),
                        residue.name,
                        atom.name,
                        atom.element.name,
                        (atom.pos.x, atom.pos.y, atom.pos.z),
                    )


def _source(data: bytes, path: str | None, format: str | None, block: str | None) -> Source:
    if format not in (None, "mmcif", "pdb"):
        fail("format_unknown", RequestRef("format", str(format)))
    data = decompress(data)
    sha256 = hashlib.sha256(data).hexdigest()
    data = data.removeprefix(_BOM)
    format = format or _detect(data)
    if format == "pdb":
        lines = split_lines(data)
        return Source(path, sha256, "pdb", None, {}, lines, pdb_models(lines))
    cif = parse_cif(data)
    if block is None and len(cif.blocks) > 1:
        candidates = [SourceRef("data", i, None, b.name) for i, b in enumerate(cif.blocks)]
        fail("multiple_data_blocks", candidates=candidates)
    if not cif.blocks:
        fail("cif_syntax", detail="no data block")
    chosen = cif.block(block if block is not None else 0)
    models = _cif_models(chosen.categories, chosen.name)
    return Source(path, sha256, "mmcif", chosen.name, chosen.categories, None, models)


def _detect(data: bytes) -> Literal["mmcif", "pdb"]:
    r"""
    ``mmcif`` when the first statement is a ``data_`` block header, ``pdb`` when the first non-blank line names a
    PDB record in columns 1–6.
    """
    if data and (0x80 <= data[0] <= 0x8F or data[0] in (0xDE, 0xDF)):  # a MessagePack map
        fail("format_unsupported", detail="BinaryCIF (MessagePack)")
    for match in re.finditer(rb"[^\r\n]+", data):
        line = match[0]
        text = line.strip()
        if not text or text.startswith(b"#"):
            continue
        if text[:5].lower() == b"data_":
            return "mmcif"
        if line[:6].split(b" ")[0] in RECORD_NAMES:
            return "pdb"
        break
    fail("format_unknown", RequestRef("format", "None"))


def _cif_models(categories: Mapping[str, CifCategory], block: str) -> tuple[int, ...]:
    category = categories.get("atom_site")
    if category is None or not category.nrows:
        return (1,)
    numbers, states = category.ints("pdbx_PDB_model_num")
    if (states == TokenState.ABSENT).all():
        return (1,)
    null = np.flatnonzero(states != TokenState.VALUE)
    if len(null):
        fail("model_number_null", SourceRef("atom_site", int(null[0]), "pdbx_PDB_model_num", block))
    unique, first = np.unique(numbers, return_index=True)
    return tuple(int(number) for number in unique[np.argsort(first)])
