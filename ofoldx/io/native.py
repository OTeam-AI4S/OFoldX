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
from os import PathLike
from types import MappingProxyType
from typing import cast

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
    Save ``structure`` as one native ``safetensors`` artifact; with ``definitions`` (a read's ``report.definitions``),
    also the ones it restates (including caller supplements) and the CCD artifact they were resolved against, as columns
    under ``definitions.``, so the value can be written as mmCIF again (``write_structure(..., definitions=)``).
    """
    columns: dict[str, NDArray] = {}
    for prefix, record in (("system", structure.system), ("structure", structure)):
        for name, array in record.arrays().items():
            columns[f"{prefix}.{name}"] = np.ascontiguousarray(array)
        for family, table in record.symbols().items():
            _pack(columns, f"{prefix}.symbols.{family}", table)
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
    columns = _read(path)
    where = SourceRef(str(path), 0)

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

    system = MolecularSystem.from_arrays(SystemArrays(*part("system", SYSTEM_COLUMNS)))
    return Structure.from_arrays(system, StructureArrays(*part("structure", STRUCTURE_COLUMNS)))


def load_definitions(path: str | PathLike) -> Definitions | None:
    r"""
    The definitions the saved structure restates and the CCD artifact they were resolved against, ``None`` when none
    were saved.
    """
    columns = _read(path)
    if not any(name.startswith("definitions.") for name in columns):
        return None
    return _get_definitions(columns, "definitions", SourceRef(str(path), 0))


def _read(path: str | PathLike) -> dict[str, NDArray]:
    where = SourceRef(str(path), 0)
    try:
        with safe_open(os.fspath(path), framework="np") as artifact:
            metadata = artifact.metadata() or {}
            columns = {key: artifact.get_tensor(key) for key in artifact.keys()}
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
        hasher.update(memoryview(array.ravel()))
    return hasher.hexdigest()


def _pack(columns: dict[str, NDArray], name: str, texts: Sequence[str]) -> None:
    encoded = [text.encode() for text in texts]
    columns[name] = np.frombuffer(b"".join(encoded), np.uint8).copy()
    columns[f"{name}.offset"] = np.cumsum([0, *map(len, encoded)], dtype=np.int64)


def _utf8(data: bytes, where: SourceRef, item: str) -> str:
    try:
        return data.decode()
    except UnicodeDecodeError as error:
        fail("native_corrupt", where, item=item, reason=str(error))


def _unpack(columns: Mapping[str, NDArray], name: str, where: SourceRef) -> tuple[str, ...]:
    r"""The texts of the packed table ``name``; ``native_corrupt`` unless its two tensors are exactly their packing."""
    try:
        blob, offsets = columns[name].tobytes(), columns[f"{name}.offset"].tolist()
        texts = tuple(_utf8(blob[a:b], where, name) for a, b in zip(offsets[:-1], offsets[1:]))
    except (KeyError, TypeError):
        fail("native_corrupt", where, item=name)
    packed: dict[str, NDArray] = {}
    _pack(packed, name, texts)
    if any(columns[k].dtype != v.dtype or not np.array_equal(columns[k], v) for k, v in packed.items()):
        fail("native_corrupt", where, item=name)
    return texts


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
    start = f"{prefix}.artifact."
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
    artifact = ComponentLibrary({k[len(start) :]: v for k, v in columns.items() if k.startswith(start)}, provenance)
    scope, ids = columns.get(f"{prefix}.scope"), _unpack(columns, f"{start}component_id", where)
    if (
        scope is None
        or scope.dtype != np.uint8
        or scope.shape != (len(ids),)
        or not set(scope.tolist()) <= set(DefinitionScope)
        or not all(cid in artifact for cid in ids)
    ):
        fail("native_corrupt", where, item=f"{prefix}.scope")
    by_id = {
        cid: replace(
            cast(ChemicalComponent, artifact.definition(cid)),
            scope=DefinitionScope(s),
            supplemented=s == DefinitionScope.ARCHIVE,
        )
        for cid, s in zip(ids, scope.tolist())
    }
    return Definitions(MappingProxyType(by_id), Records.empty(), provenance)
