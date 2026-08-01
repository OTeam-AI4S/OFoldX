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

r"""Lazy structure datasets backed by Processor preparation or Pipeline inference."""

from __future__ import annotations

import glob
import json
import operator
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch.utils.data import Dataset

from ..data.crop import Cropper, instance_anchored_crop, interface_anchored_crop
from ..data.molecular import MonomerType
from ..data.structure import Structure
from ..errors import ContradictionError, InsufficientInformationError, InvalidRequestError, RequestRef, fail
from ..io import load_structure, read_input, read_source, read_structure
from ..msa import MSA, IndexedMsaLoader, MsaCollection, load_msa_collection, read_msa
from ..pipelines.input import entity_pools, resolve_msa_input
from ..templates import Template, load_templates
from .sampling import SampleKey, SamplingEntry, validate_sampling_view

_GLOB_MAGIC = ("*", "?", "[")
_NATIVE_SUFFIX = ".safetensors"
_MMCIF_SUFFIXES = (".cif", ".cif.gz", ".mmcif", ".mmcif.gz")
_STRUCTURE_SUFFIXES = (_NATIVE_SUFFIX, *_MMCIF_SUFFIXES)
_PDB_SUFFIXES = (".pdb", ".pdb.gz")
_INFERENCE_STRUCTURE_SUFFIXES = (*_STRUCTURE_SUFFIXES, *_PDB_SUFFIXES)
_RECORD_KEYS = frozenset({"structure", "target", "msa"})
_INFERENCE_RECORD_KEYS = frozenset({"name", "structure", "msa", "templates"})
_DatasetItem = tuple[Any, int, str]


@dataclass(frozen=True, slots=True)
class InferenceCase:
    r"""One lazy inference case loaded from a file, directory, glob, or JSON/JSONL manifest."""

    index: int
    name: str
    structure_path: str
    structure: Structure | None = None
    msa: Mapping[str, MSA] | MsaCollection | None = None
    templates: tuple[Template, ...] | None = None
    error: str | None = None


def collate_with_context(
    batch: list[_DatasetItem],
    *,
    collate_fn: Callable[[list[Any]], Any],
    forward: Mapping[str, Any] | None = None,
) -> Any:
    r"""Collate values, add static model arguments, and retain the source of every failed sample."""
    try:
        collated = collate_fn([value for value, _index, _path in batch])
        if forward:
            input = collated["input"]
            if isinstance(input, Mapping):
                collated["input"] = {**input, **forward}
            else:
                collated["input"] = {"input": input, **forward}
        return collated
    except Exception as error:
        error.add_note(
            "dataset samples: " + "; ".join(f"index={index}, structure={path}" for _value, index, path in batch)
        )
        raise


class StructureDataset(Dataset):
    r"""
    Read and process structures lazily from one explicit source.

    A file, directory, glob, or manifest can supply native structure artifacts (``.safetensors``) and mmCIF files
    (``.cif`` or ``.mmcif``, optionally gzip-compressed). A directory or glob selects native artifacts when any
    match and mmCIF files otherwise. An explicit manifest can mix formats. Its targets accept the same formats.
    mmCIF uses the default conflict handling and structure selection of ``read_structure``, with an optional
    ``assembly`` override for the assembly ID. Native artifacts retain the instances already stored in them.

    A sample's MSA pools come from its manifest record (``msa``: ``path`` and ``entity_id``, bound to every instance
    of that entity) or else from the indexed layout under ``msa_root`` (``IndexedMsaLoader``).
    """

    def __init__(
        self,
        source: str | os.PathLike[str],
        processor: Callable[..., Any],
        *,
        assembly: str | None = None,
        processor_kwargs: Mapping[str, Any] | None = None,
        msa_index: Mapping[str, str | Sequence[str]] | str | os.PathLike[str] | None = None,
        msa_root: str | os.PathLike[str] | None = None,
        seed: int | None = None,
    ) -> None:
        self.records = _resolve_records(source)
        self.processor = processor
        self.assembly = assembly
        self.processor_kwargs = dict(processor_kwargs or {})
        if (msa_index is None) != (msa_root is None):
            raise ValueError("msa_index and msa_root must be configured together")
        self._msa_loader = (
            None if msa_index is None else IndexedMsaLoader(msa_index, cast(str | os.PathLike[str], msa_root))
        )
        self.seed = seed
        self._epoch = torch.zeros((), dtype=torch.int64).share_memory_()

    def __len__(self) -> int:
        return len(self.records)

    def set_epoch(self, epoch: int) -> None:
        r"""Select the deterministic per-sample random view for one epoch."""
        self._epoch.fill_(epoch)

    def state_dict(self) -> dict[str, int]:
        r"""Return the random-view epoch for dataloader checkpointing."""
        return {"epoch": int(self._epoch)}

    def load_state_dict(self, state_dict: Mapping[str, int]) -> None:
        r"""Restore the random-view epoch."""
        self.set_epoch(state_dict["epoch"])

    def __getitem__(self, index: int) -> _DatasetItem:
        random_index = int(self._epoch) * max(len(self), 1) + index
        return self._process_record(index, random_index=random_index)

    def _process_record(
        self,
        record_index: int,
        *,
        random_index: int,
        processor_kwargs: Mapping[str, Any] | None = None,
        context: str | None = None,
    ) -> _DatasetItem:
        record = self.records[record_index]
        structure_path = record if isinstance(record, str) else record["structure"]
        target_path = None
        try:
            structure = _load_structure(structure_path, assembly=self.assembly)
            msa: Mapping[str, MSA] | None = None
            if not isinstance(record, str) and "msa" in record:
                msa_spec = record["msa"]
                msa = entity_pools(read_msa(msa_spec["path"], entity_id=msa_spec["entity_id"]), structure.system)
            elif self._msa_loader is not None:
                msa = self._msa_loader(structure)
            target = None
            if not isinstance(record, str) and "target" in record:
                target_spec = record["target"]
                target_path = target_spec["path"]
                target = _load_structure(target_path, assembly=self.assembly)
            call_kwargs = self.processor_kwargs
            if processor_kwargs is not None:
                call_kwargs = {**call_kwargs, **processor_kwargs}
            if self.seed is not None:
                call_kwargs = {**call_kwargs, "generator": np.random.default_rng(self.seed + random_index)}
            if target is not None:
                call_kwargs = {**call_kwargs, "target": target}
                if "instance_ids" in target_spec:
                    call_kwargs = {**call_kwargs, "generated_target_instance_ids": target_spec["instance_ids"]}
            if msa is not None:
                call_kwargs = {**call_kwargs, "msa": msa}
            value = self.processor(structure, **call_kwargs)
        except Exception as error:
            note = f"{context or f'dataset index={record_index}'}, structure={structure_path}"
            if target_path is not None:
                note += f", target={target_path}"
            error.add_note(note)
            raise
        return value, record_index, structure_path


class SampledStructureDataset(StructureDataset):
    r"""Expose explicit weighted structural views on an entry axis."""

    def __init__(
        self,
        source: str | os.PathLike[str],
        processor: Callable[..., Any],
        entries: Sequence[SamplingEntry],
        *,
        num_epoch_samples: int | None = None,
        replacement: bool = True,
        assembly: str | None = None,
        processor_kwargs: Mapping[str, Any] | None = None,
        msa_index: Mapping[str, str | Sequence[str]] | str | os.PathLike[str] | None = None,
        msa_root: str | os.PathLike[str] | None = None,
        sampling_seed: int = 1016,
        seed: int | None = None,
    ) -> None:
        super().__init__(
            source,
            processor,
            assembly=assembly,
            processor_kwargs=processor_kwargs,
            msa_index=msa_index,
            msa_root=msa_root,
            seed=seed,
        )
        self.entries = tuple(entries)
        if not self.entries:
            raise ValueError("sampling entries must not be empty")
        for index, entry in enumerate(self.entries):
            validate_sampling_view(entry.sample_type, entry.instance_ids, f"sampling entry {index}")
        if (
            any(entry.sample_type != "structure" for entry in self.entries)
            and self.processor_kwargs.get("cropper") is None
        ):
            raise ValueError("chain and interface sampling entries require a cropper")
        records_by_path: dict[Path, list[int]] = {}
        for index, record in enumerate(self.records):
            structure_path = record if isinstance(record, str) else record["structure"]
            records_by_path.setdefault(Path(structure_path).resolve(), []).append(index)
        record_indices = []
        for entry in self.entries:
            matches = records_by_path.get(Path(entry.structure).resolve(), [])
            if not matches:
                raise ValueError(f"sampling entry structure is absent from the dataset: {entry.structure}")
            if len(matches) != 1:
                raise ValueError(f"sampling entry structure is ambiguous in the dataset: {entry.structure}")
            record_indices.append(matches[0])
        self.record_indices = tuple(record_indices)
        self.weights: Sequence[float] | torch.Tensor = tuple(entry.weight for entry in self.entries)
        self.num_epoch_samples = len(self.entries) if num_epoch_samples is None else operator.index(num_epoch_samples)
        self.replacement = replacement
        self.sampling_seed = sampling_seed

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, key: int | SampleKey) -> _DatasetItem:
        if isinstance(key, SampleKey):
            entry_index = key.entry_index
            random_index = key.draw_index
        else:
            entry_index = operator.index(key)
            if entry_index < 0:
                entry_index += len(self)
            random_index = int(self._epoch) * max(len(self), 1) + entry_index
        if not 0 <= entry_index < len(self):
            raise IndexError("sampling entry index out of range")

        entry = self.entries[entry_index]
        record_index = self.record_indices[entry_index]
        processor_kwargs: dict[str, Any] = {}
        if entry.sample_type != "structure":
            cropper = cast(Cropper, self.processor_kwargs["cropper"])
            if entry.sample_type == "chain":
                processor_kwargs["cropper"] = partial(
                    instance_anchored_crop,
                    cropper=cropper,
                    instances=entry.instance_ids,
                )
            else:
                processor_kwargs["cropper"] = partial(
                    interface_anchored_crop,
                    cropper=cropper,
                    instances=entry.instance_ids,
                )
        return self._process_record(
            record_index,
            random_index=random_index,
            processor_kwargs=processor_kwargs,
            context=f"sampling entry={entry_index}, draw={random_index}, record={record_index}",
        )


class InferenceDataset(Dataset):
    r"""
    Read canonical structures and auxiliary MSA/template evidence lazily for Pipeline inference.

    Accepts a single structure file (``.safetensors``, ``.cif``, ``.mmcif``, ``.pdb``, optionally ``.gz``), a
    directory, a glob, a JSON-lines manifest, or a JSON array of case objects (``name``, ``structure``, optional
    ``msa`` and ``templates``).
    """

    def __init__(
        self,
        source: str | os.PathLike[str],
        *,
        assembly: str | None = None,
        msa_index: Mapping[str, str | Sequence[str]] | str | os.PathLike[str] | None = None,
        msa_root: str | os.PathLike[str] | None = None,
        include_msa: bool = True,
        allow_incomplete: bool = False,
    ) -> None:
        self.records = _resolve_inference_records(source)
        self.assembly = assembly
        if (msa_index is None) != (msa_root is None):
            raise ValueError("msa_index and msa_root must be configured together")
        self._msa_loader = (
            None if msa_index is None else IndexedMsaLoader(msa_index, cast(str | os.PathLike[str], msa_root))
        )
        self.include_msa = include_msa
        self.allow_incomplete = allow_incomplete

    def __len__(self) -> int:
        return len(self.records)

    def set_epoch(self, epoch: int) -> None:
        r"""No-op epoch hook for StatefulDataLoader compatibility."""
        del epoch

    def __getitem__(self, index: int) -> InferenceCase:
        record = self.records[index]
        structure_path = record["structure"]
        name = record["name"]
        try:
            structure = _load_inference_structure(structure_path, assembly=self.assembly)
            msa: Mapping[str, MSA] | MsaCollection | None = None
            if self.include_msa:
                if "msa" in record:
                    msa_spec = record["msa"]
                    if isinstance(msa_spec, Mapping):
                        msa = entity_pools(
                            read_msa(msa_spec["path"], entity_id=msa_spec["entity_id"]), structure.system
                        )
                    elif str(msa_spec).lower().endswith(_NATIVE_SUFFIX):
                        msa = load_msa_collection(msa_spec)
                    else:
                        msa = resolve_msa_input(
                            msa_spec,
                            structure.system,
                            monomer_types=(MonomerType.PROTEIN, MonomerType.RNA, MonomerType.DNA),
                        )
                elif self._msa_loader is not None:
                    msa = self._msa_loader(structure)
            templates = load_templates(record["templates"]) if "templates" in record else None
            return InferenceCase(
                index=index,
                name=name,
                structure_path=structure_path,
                structure=structure,
                msa=msa,
                templates=templates,
            )
        except (ContradictionError, InsufficientInformationError, InvalidRequestError) as error:
            if self.allow_incomplete:
                return InferenceCase(
                    index=index,
                    name=name,
                    structure_path=structure_path,
                    error=f"{type(error).__name__}: {error}",
                )
            error.add_note(f"dataset index={index}, case={name}, structure={structure_path}")
            raise
        except Exception as error:
            error.add_note(f"dataset index={index}, case={name}, structure={structure_path}")
            raise


def _load_structure(path: str, *, assembly: str | None) -> Structure:
    if path.lower().endswith(_NATIVE_SUFFIX):
        return load_structure(path)
    return read_structure(read_source(path, format="mmcif"), assembly=assembly)[0]


def _load_inference_structure(path: str, *, assembly: str | None) -> Structure:
    if path.lower().endswith(_NATIVE_SUFFIX):
        return load_structure(path)
    if assembly is not None:
        return read_structure(path, assembly=assembly)[0]
    return read_input(path)


def _structure_path(path: str, argument: str) -> str:
    if not path.lower().endswith(_STRUCTURE_SUFFIXES):
        fail("dataset_format", RequestRef(argument, path))
    return path


def _inference_structure_path(path: str, argument: str) -> str:
    if not path.lower().endswith(_INFERENCE_STRUCTURE_SUFFIXES):
        fail("dataset_format", RequestRef(argument, path))
    return path


def _structure_files(paths: Sequence[str], source: str) -> list[str]:
    r"""Preserve native artifact discovery and fall back to mmCIF when none match."""
    native = [path for path in paths if path.lower().endswith(_NATIVE_SUFFIX)]
    if native:
        return native
    mmcif = [path for path in paths if path.lower().endswith(_MMCIF_SUFFIXES)]
    if not mmcif and any(path.lower().endswith(_PDB_SUFFIXES) for path in paths):
        fail("dataset_format", RequestRef("source", source))
    return mmcif


def _inference_structure_files(paths: Sequence[str]) -> list[str]:
    r"""Prefer native artifacts when present and otherwise accept mmCIF or PDB structure files."""
    native = [path for path in paths if path.lower().endswith(_NATIVE_SUFFIX)]
    if native:
        return native
    return [path for path in paths if path.lower().endswith((*_MMCIF_SUFFIXES, *_PDB_SUFFIXES))]


def _resolve_records(
    source: str | os.PathLike[str],
) -> Sequence[str | dict[str, Any]]:
    text = os.fspath(source)
    if any(character in text for character in _GLOB_MAGIC):
        matches = sorted(glob.glob(os.path.expanduser(text), recursive=True))
        return _structure_files([path for path in matches if os.path.isfile(path)], text)

    path = Path(text).expanduser()
    if path.is_dir():
        return _structure_files([str(entry) for entry in sorted(path.rglob("*")) if entry.is_file()], text)
    if not path.exists():
        raise FileNotFoundError(f"structure source does not exist: {path}")
    if str(path).lower().endswith(_PDB_SUFFIXES):
        fail("dataset_format", RequestRef("source", str(path)))
    if str(path).lower().endswith(_STRUCTURE_SUFFIXES):
        return [str(path)]
    return _read_manifest(path)


def _resolve_inference_records(source: str | os.PathLike[str]) -> list[dict[str, Any]]:
    text = os.fspath(source)
    if any(character in text for character in _GLOB_MAGIC):
        matches = sorted(glob.glob(os.path.expanduser(text), recursive=True))
        files = _inference_structure_files([path for path in matches if os.path.isfile(path)])
        return _records_from_paths(files)

    path = Path(text).expanduser()
    if path.is_dir():
        files = _inference_structure_files([str(entry) for entry in sorted(path.rglob("*")) if entry.is_file()])
        return _records_from_paths(files)
    if not path.exists():
        raise FileNotFoundError(f"structure source does not exist: {path}")
    if str(path).lower().endswith(_INFERENCE_STRUCTURE_SUFFIXES):
        return _records_from_paths([str(path)])
    return _read_inference_manifest(path)


def _case_stem(path: str) -> str:
    name = Path(path).name
    if name.lower().endswith(".gz"):
        name = name[:-3]
    return Path(name).stem


def _case_name(path: str, index: int, used: set[str]) -> str:
    """Derive a unique case name, keeping the source index as the first suffix."""
    stem = _case_stem(path)
    name = stem
    while name in used:
        name = f"{stem}_{index}"
        index += 1
    return name


def _records_from_paths(paths: Sequence[str]) -> list[dict[str, Any]]:
    names: set[str] = set()
    records: list[dict[str, Any]] = []
    for index, structure_path in enumerate(paths):
        name = _case_name(structure_path, index, names)
        names.add(name)
        records.append({"name": name, "structure": structure_path})
    return records


def _read_inference_manifest(path: Path) -> list[dict[str, Any]]:
    content = path.read_text(encoding="utf-8").strip()
    if not content:
        return []
    if content.startswith("["):
        rows = json.loads(content)
        if not isinstance(rows, list) or not rows:
            raise ValueError("Inference JSON manifest must be a nonempty JSON array of cases")
        return _normalize_inference_rows(rows, parent=path.parent, require_explicit_name=True)

    raw_rows: list[Any] = []
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("{"):
            raw_rows.append(json.loads(line))
        else:
            raw_rows.append({"structure": line})
    return _normalize_inference_rows(raw_rows, parent=path.parent, require_explicit_name=False)


def _normalize_inference_rows(
    rows: Sequence[Any], *, parent: Path, require_explicit_name: bool
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    names: set[str] = set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError("Every inference manifest entry must be a JSON object")
        unknown = sorted(set(row) - _INFERENCE_RECORD_KEYS)
        if unknown:
            raise ValueError(
                f"unknown inference record key(s) {', '.join(unknown)}; "
                f"an inference record accepts {', '.join(sorted(_INFERENCE_RECORD_KEYS))}"
            )
        raw_structure = row.get("structure")
        if not isinstance(raw_structure, str) or not raw_structure:
            raise ValueError("Every inference case requires a nonempty structure path")
        structure = _inference_structure_path(str(_relative_path(raw_structure, parent)), "structure")

        if "name" in row or require_explicit_name:
            name = row.get("name")
            if not isinstance(name, str) or not name or name in names:
                raise ValueError("Every inference case must have a unique nonempty name")
        else:
            name = _case_name(structure, index, names)
        names.add(name)

        normalized: dict[str, Any] = {"name": name, "structure": structure}
        if "msa" in row:
            msa = row["msa"]
            if isinstance(msa, str) and msa:
                normalized["msa"] = str(_relative_path(msa, parent))
            elif isinstance(msa, dict) and isinstance(msa.get("path"), str) and isinstance(msa.get("entity_id"), str):
                normalized["msa"] = {
                    "path": str(_relative_path(msa["path"], parent)),
                    "entity_id": msa["entity_id"],
                }
            else:
                raise ValueError(f"Case {name!r} requires a path or {{path, entity_id}} object for msa")
        if "templates" in row:
            templates = row["templates"]
            if not isinstance(templates, str) or not templates:
                raise ValueError(f"Case {name!r} requires a path for templates")
            normalized["templates"] = str(_relative_path(templates, parent))
        records.append(normalized)
    return records


def _read_manifest(path: Path) -> list[str | dict[str, Any]]:
    records: list[str | dict[str, Any]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if not line.startswith("{"):
            records.append(_structure_path(str(_relative_path(line, path.parent)), "structure"))
            continue

        record = json.loads(line)
        unknown = sorted(set(record) - _RECORD_KEYS)
        if unknown:
            raise ValueError(
                f"unknown dataset record key(s) {', '.join(unknown)}; "
                f"a dataset record accepts {', '.join(sorted(_RECORD_KEYS))}"
            )
        record["structure"] = _structure_path(
            str(_relative_path(os.fspath(record["structure"]), path.parent)), "structure"
        )
        if "target" in record:
            target = record["target"]
            if not isinstance(target, dict) or "path" not in target or set(target) - {"path", "instance_ids"}:
                raise ValueError("a dataset record `target` requires `path` and accepts optional `instance_ids`")
            if "instance_ids" in target:
                instance_ids = target["instance_ids"]
                if not isinstance(instance_ids, list) or not all(
                    isinstance(instance_id, str) for instance_id in instance_ids
                ):
                    raise ValueError("a dataset record `target.instance_ids` must be a list of strings")
            target["path"] = _structure_path(str(_relative_path(os.fspath(target["path"]), path.parent)), "target.path")
        if "msa" in record:
            if not isinstance(record["msa"], dict):
                raise ValueError("a dataset record `msa` must be a JSON object with `path` and `entity_id`")
            record["msa"]["path"] = str(_relative_path(os.fspath(record["msa"]["path"]), path.parent))
        records.append(record)
    return records


def _relative_path(value: str, parent: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else parent / path
