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
Native artifacts: a ``Structure`` with its ``MolecularSystem`` (and optionally the definitions it
restates, including caller supplements to the CCD artifact they were resolved against), stored as one
``safetensors`` file written atomically with a content digest.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from itertools import pairwise
from os import PathLike
from types import MappingProxyType

import numpy as np
from numpy.typing import NDArray
from safetensors import SafetensorError, safe_open
from safetensors.numpy import save

from ..chemistry.definitions import (
    ArtifactProvenance,
    ChemicalComponent,
    ComponentLibrary,
    Definitions,
    artifact_columns,
)
from ..data.molecular import DefinitionScope, MolecularSystem, SystemArrays
from ..data.structure import Structure, StructureArrays
from ..data.validation import STRUCTURE_COLUMNS, SYSTEM_COLUMNS, ColumnSpec
from ..errors import SourceRef, fail
from ..provenance import Records
from .writing import publish


def save_structure(structure: Structure, path: str | PathLike, *, definitions: Definitions | None = None) -> None:
    r"""
    Save ``structure`` and its retained reference components as one native ``safetensors`` artifact.
    With ``definitions`` (a read's ``report.definitions``), save
    also the ones it restates (including caller supplements) and the CCD artifact they were resolved against, as columns
    under ``definitions.``, so the value can be written as mmCIF again (``write_structure(..., definitions=)``).
    """
    columns: dict[str, NDArray] = {}
    for prefix, record in (("system", structure.system), ("structure", structure)):
        for name, array in record.arrays().items():
            columns[f"{prefix}.{name}"] = np.ascontiguousarray(array)
        for family, table in record.symbols().items():
            _pack(columns, f"{prefix}.symbols.{family}", table)
    for component in structure.system.reference_components:
        prefix = f"reference.{component.digest}"
        for name, array in artifact_columns([component]).items():
            columns[f"{prefix}.artifact.{name}"] = np.ascontiguousarray(array)
        _pack(columns, f"{prefix}.names", component.archive_atom_names)
        columns[f"{prefix}.scope"] = np.array([component.scope], dtype=np.uint8)
        if component.supplemented:
            columns[f"{prefix}.supplemented"] = np.array([True], dtype=np.bool_)
    if definitions is not None:
        _put_definitions(columns, "definitions", definitions)
    publish(path, save(dict(sorted(columns.items())), metadata={"sha256": _digest(columns)}))


def load_structure(path: str | PathLike) -> Structure:
    r"""
    The structure of a native artifact, constructed through ``from_arrays`` (validated as any value).

    Raises:
        InvalidRequestError: ``value_invalid`` for a value that violates an invariant.
        ContradictionError: ``native_corrupt`` when the container cannot be decoded, the content digest does not match,
            or its tensors are not the declared columns in their dtypes.
    """
    return _structure(_read(path), SourceRef(str(path), 0))


def load_structure_with_definitions(path: str | PathLike) -> tuple[Structure, Definitions | None]:
    r"""Load the structure and any saved component definitions from the same native artifact."""
    columns = _read(path)
    where = SourceRef(str(path), 0)
    return _structure(columns, where), _definitions(columns, where)


def load_definitions(path: str | PathLike) -> Definitions | None:
    r"""
    The definitions the saved structure restates and the CCD artifact they were resolved against, ``None`` when none
    were saved.
    """
    return _definitions(_read(path), SourceRef(str(path), 0))


def _structure(columns: Mapping[str, NDArray], where: SourceRef) -> Structure:
    r"""Reconstruct a structure from the verified native columns."""

    def part(prefix: str, specs: Mapping[str, ColumnSpec]) -> tuple[dict[str, tuple[str, ...]], dict[str, NDArray]]:
        start = f"{prefix}.symbols."
        families = {k[len(start) :].removesuffix(".offset") for k in columns if k.startswith(start)}
        symbols = {family: _unpack(columns, start + family, where) for family in families}
        stored = {k[len(prefix) + 1 :] for k in columns if k.startswith(f"{prefix}.") and not k.startswith(start)}
        declared = set(specs)
        if stored != declared:
            missing, extra = sorted(declared - stored), sorted(stored - declared)
            fail("native_corrupt", where, item=prefix, missing=missing, extra=extra)
        for name, (dtype_name, *_) in specs.items():
            if columns[f"{prefix}.{name}"].dtype != np.dtype(dtype_name):
                fail("native_corrupt", where, item=f"{prefix}.{name}")
        return symbols, {name: columns[f"{prefix}.{name}"] for name in declared}

    references = []
    for prefix in sorted({".".join(key.split(".")[:2]) for key in columns if key.startswith("reference.")}):
        components = _get_components(columns, prefix, where, None)
        names = _unpack(columns, f"{prefix}.names", where)
        if len(components) != 1:
            fail("native_corrupt", where, item=prefix)
        (component,) = components.values()
        if prefix != f"reference.{component.digest}" or (names and len(names) != len(component.atom_names)):
            fail("native_corrupt", where, item=prefix)
        flag = columns.get(f"{prefix}.supplemented")
        if flag is not None and (flag.dtype != np.bool_ or flag.shape != (1,)):
            fail("native_corrupt", where, item=f"{prefix}.supplemented")
        references.append(replace(component, archive_atom_names=names, supplemented=flag is not None and flag.item()))
    system = MolecularSystem.from_arrays(SystemArrays(*part("system", SYSTEM_COLUMNS), tuple(references)))
    return Structure.from_arrays(system, StructureArrays(*part("structure", STRUCTURE_COLUMNS)))


def _definitions(columns: Mapping[str, NDArray], where: SourceRef) -> Definitions | None:
    r"""Recover the optional definition set from the verified native columns."""
    if not any(name.startswith("definitions.") for name in columns):
        return None
    return _get_definitions(columns, "definitions", where)


def _read(path: str | PathLike) -> dict[str, NDArray]:
    where = SourceRef(str(path), 0)
    try:
        with safe_open(os.fspath(path), framework="np") as artifact:
            metadata = artifact.metadata() or {}
            columns = {}
            for key in artifact.keys():
                try:
                    columns[key] = artifact.get_tensor(key)
                except (SafetensorError, TypeError, ValueError) as error:
                    fail("native_corrupt", where, item=key, reason=str(error))
    except (SafetensorError, ValueError) as error:
        fail("native_corrupt", where, item="header", reason=str(error))
    if metadata.get("sha256") != _digest(columns):
        fail("native_corrupt", where, item="sha256")
    return columns


def _digest(columns: Mapping[str, NDArray]) -> str:
    r"""Hash each named tensor's dtype, shape, and little-endian payload in name order."""
    hasher = hashlib.sha256()
    for name, array in sorted(columns.items()):
        array = array.astype(array.dtype.newbyteorder("<"), copy=False)
        hasher.update(json.dumps((name, array.dtype.str, array.shape), separators=(",", ":")).encode())
        hasher.update(array.ravel().view(np.uint8))
    return hasher.hexdigest()


def _pack(columns: dict[str, NDArray], name: str, texts: Sequence[str]) -> None:
    encoded = [text.encode() for text in texts]
    columns[name] = np.frombuffer(b"".join(encoded), np.uint8).copy()
    columns[f"{name}.offset"] = np.cumsum([0, *map(len, encoded)], dtype=np.int64)


def _unpack(columns: Mapping[str, NDArray], name: str, where: SourceRef) -> tuple[str, ...]:
    r"""Decode a packed UTF-8 table whose offsets partition the entire byte column."""
    data, offsets = columns.get(name), columns.get(f"{name}.offset")
    if (
        data is None
        or data.dtype != np.uint8
        or data.ndim != 1
        or offsets is None
        or offsets.dtype != np.int64
        or offsets.ndim != 1
        or not offsets.size
        or offsets[0] != 0
        or offsets[-1] != data.size
        or (offsets[1:] < offsets[:-1]).any()
    ):
        fail("native_corrupt", where, item=name)
    blob = data.tobytes()
    try:
        return tuple(blob[a:b].decode() for a, b in pairwise(offsets.tolist()))
    except UnicodeDecodeError as error:
        fail("native_corrupt", where, item=name, reason=str(error))


def _unpack_json(columns: Mapping[str, NDArray], name: str, where: SourceRef) -> object:
    try:
        (text,) = _unpack(columns, name, where)
        return json.loads(text)
    except ValueError:
        fail("native_corrupt", where, item=name)


def _put_definitions(columns: dict[str, NDArray], prefix: str, definitions: Definitions) -> None:
    local = [c for c in definitions.by_id.values() if c.scope != DefinitionScope.ARCHIVE or c.supplemented]
    components = sorted(local, key=lambda c: c.component_id)
    for name, array in artifact_columns(components).items():
        columns[f"{prefix}.artifact.{name}"] = np.ascontiguousarray(array)
    columns[f"{prefix}.scope"] = np.array([c.scope for c in components], dtype=np.uint8)
    library = None if definitions.library is None else asdict(definitions.library)
    _pack(columns, f"{prefix}.library", [json.dumps(library, sort_keys=True)])


def _get_definitions(columns: Mapping[str, NDArray], prefix: str, where: SourceRef) -> Definitions:
    library = _unpack_json(columns, f"{prefix}.library", where)
    if library is None:
        provenance = None
    elif isinstance(library, dict) and isinstance(library.get("content_version"), str):
        provenance = ArtifactProvenance(
            content_version=library["content_version"],
            sha256=str(library.get("sha256", "")),
        )
    else:
        fail("native_corrupt", where, item=prefix)
    by_id = _get_components(columns, prefix, where, provenance)
    return Definitions(MappingProxyType(by_id), Records.empty(), provenance)


def _get_components(
    columns: Mapping[str, NDArray], prefix: str, where: SourceRef, provenance: ArtifactProvenance | None
) -> dict[str, ChemicalComponent]:
    r"""Read component definitions with their original scopes."""
    start = f"{prefix}.artifact."
    artifact = ComponentLibrary({k[len(start) :]: v for k, v in columns.items() if k.startswith(start)}, provenance)
    scope, ids = columns.get(f"{prefix}.scope"), _unpack(columns, f"{start}component_id", where)
    if scope is None or scope.dtype != np.uint8 or scope.shape != (len(ids),):
        fail("native_corrupt", where, item=f"{prefix}.scope")
    by_id = {}
    for cid, value in zip(ids, scope.tolist(), strict=True):
        component = artifact.definition(cid)
        if component is None or value not in DefinitionScope:
            fail("native_corrupt", where, item=f"{prefix}.scope")
        # Only the definitions saved for restatement exclude unsupplemented archive entries.
        supplemented = prefix == "definitions" and value == DefinitionScope.ARCHIVE
        by_id[cid] = replace(component, scope=DefinitionScope(value), supplemented=supplemented)
    return by_id
