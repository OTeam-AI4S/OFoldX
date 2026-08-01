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
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
import torch
from torch.utils.data import Dataset

from ..chemistry.definitions import Definitions
from ..data.crop import Cropper, instance_anchored_crop, interface_anchored_crop
from ..data.molecular import MonomerType
from ..data.structure import Structure
from ..errors import ContradictionError, InsufficientInformationError, InvalidRequestError, RequestRef, fail
from ..io import load_structure_with_definitions, read_source, read_structure
from ..msa import MSA, IndexedMsaLoader, MsaCollection, read_msa
from ..msa.alignment import entity_pools
from ..pipelines.input import PROTEIN_FASTA_SUFFIXES, resolve_msa_input, resolve_structure_input
from ..templates import Template, load_templates
from .sampling import SampleKey, SamplingEntry, validate_sampling_view

_GLOB_MAGIC = ("*", "?", "[")
_NATIVE_SUFFIX = ".safetensors"
_MMCIF_SUFFIXES = (".cif", ".cif.gz", ".mmcif", ".mmcif.gz")
_PDB_SUFFIXES = (".pdb", ".pdb.gz")
STRUCTURE_SUFFIXES = (_NATIVE_SUFFIX, *_MMCIF_SUFFIXES, *_PDB_SUFFIXES)
_INPUT_SUFFIXES = (*STRUCTURE_SUFFIXES, *PROTEIN_FASTA_SUFFIXES)
_RECORD_KEYS = frozenset({"name", "structure", "entities", "bonds", "target", "msa", "templates", "metadata"})
_DatasetItem = tuple[Any, int, str]


class StructureLoader(Protocol):
    r"""Load the structural view for one dataset draw."""

    def __call__(self, path: str, /, *, assembly: str | None, draw_index: int) -> Structure: ...


@dataclass(frozen=True, slots=True)
class InferenceCase:
    r"""Loaded model inputs and case identity, without supervision."""

    index: int
    name: str
    structure_path: str
    structure: Structure | None = None
    msa: Mapping[str, MSA] | MsaCollection | None = None
    templates: tuple[Template, ...] | None = None
    error: str | None = None
    definitions: Definitions | None = None


@dataclass(frozen=True, slots=True)
class StructureRecord:
    r"""One resolved manifest entry. Input evidence and supervision are loaded independently."""

    index: int
    name: str
    structure_path: str
    target_path: str | None = None
    target_instance_ids: tuple[str, ...] | None = None
    msa: str | dict[str, str] | None = None
    templates: str | None = None
    metadata: dict[str, Any] | None = None
    recipe: dict[str, Any] | None = None

    @property
    def reference_path(self) -> str:
        r"""Path used for scoring, including the implicit input-as-truth case."""
        if self.target_path is None and (
            self.recipe is not None or self.structure_path.lower().endswith(PROTEIN_FASTA_SUFFIXES)
        ):
            raise ValueError(f"Case {self.name!r} requires a structure target for evaluation")
        return self.target_path or self.structure_path

    def load_input(
        self,
        *,
        assembly: str | None = None,
        msa_loader: IndexedMsaLoader | None = None,
        include_msa: bool = True,
        allow_incomplete: bool = False,
        structure_loader: StructureLoader | None = None,
        draw_index: int = 0,
    ) -> InferenceCase:
        r"""Read input evidence without opening the target, retaining any valid implicit reference."""
        structure = None
        definitions = None
        try:
            if self.recipe is not None:
                structure, definitions = resolve_structure_input(self.recipe)
            elif self.structure_path.lower().endswith(PROTEIN_FASTA_SUFFIXES):
                structure, definitions = resolve_structure_input(Path(self.structure_path))
            elif structure_loader is None:
                structure, definitions = _load_structure(self.structure_path, assembly=assembly)
            else:
                structure = structure_loader(self.structure_path, assembly=assembly, draw_index=draw_index)
            msa = _load_msa(structure, self.msa, msa_loader) if include_msa else None
            templates = load_templates(self.templates) if self.templates is not None else None
        except (ContradictionError, InsufficientInformationError, InvalidRequestError) as error:
            if not allow_incomplete:
                raise
            return InferenceCase(
                index=self.index,
                name=self.name,
                structure_path=self.structure_path,
                structure=structure,
                error=f"{type(error).__name__}: {error}",
            )
        return InferenceCase(
            index=self.index,
            name=self.name,
            structure_path=self.structure_path,
            structure=structure,
            msa=msa,
            templates=templates,
            definitions=definitions,
        )

    def load_reference(
        self,
        *,
        assembly: str | None = None,
        structure: Structure | None = None,
        structure_loader: StructureLoader | None = None,
        draw_index: int = 0,
    ) -> Structure:
        r"""Read the scoring reference, reusing the loaded input when it supplies the truth."""
        if structure is not None and self.reference_path == self.structure_path:
            return structure
        if structure_loader is None:
            return load_structure(self.reference_path, assembly=assembly)
        return structure_loader(self.reference_path, assembly=assembly, draw_index=draw_index)


def resolve_records(source: str | os.PathLike[str]) -> list[StructureRecord]:
    r"""Resolve structures, protein FASTA files or JSON manifest records in input order."""
    text = os.fspath(source)
    path = Path(text).expanduser()
    if any(character in text for character in _GLOB_MAGIC):
        matches = sorted(glob.glob(os.path.expanduser(text), recursive=True))
        paths = structure_files([item for item in matches if os.path.isfile(item)], suffixes=_INPUT_SUFFIXES)
    elif path.is_dir():
        paths = structure_files(
            [str(entry) for entry in sorted(path.rglob("*")) if entry.is_file()], suffixes=_INPUT_SUFFIXES
        )
    elif not path.exists():
        raise FileNotFoundError(f"structure source does not exist: {path}")
    elif str(path).lower().endswith(_INPUT_SUFFIXES):
        paths = [str(path)]
    else:
        return _read_manifest(path)

    names: set[str] = set()
    return [StructureRecord(index, _case_name(item, index, names), item) for index, item in enumerate(paths)]


def build_msa_loader(
    msa_index: Mapping[str, str | Sequence[str]] | str | os.PathLike[str] | None,
    msa_root: str | os.PathLike[str] | None,
) -> IndexedMsaLoader | None:
    r"""Create the optional indexed MSA source shared by all splits."""
    if msa_index is None and msa_root is None:
        return None
    if msa_index is None or msa_root is None:
        raise ValueError("msa_index and msa_root must be configured together")
    return IndexedMsaLoader(msa_index, msa_root)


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
    Prepare training or validation samples from the shared structure manifest.

    Records accept native structures, mmCIF and PDB. Only explicit targets are passed to the Processor.
    Each record's MSA takes precedence over the sequence index. Set ``assembly`` to select a biological
    assembly for raw inputs and targets. Native artifacts retain their stored instances.
    An explicit processor generator takes precedence over the per-sample stream derived from ``seed``.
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
        structure_loader: StructureLoader | None = None,
    ) -> None:
        self.records = resolve_records(source)
        self.processor = processor
        self.assembly = assembly
        self.structure_loader = structure_loader
        self.processor_kwargs = dict(processor_kwargs or {})
        self.msa_loader = build_msa_loader(msa_index, msa_root)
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
        options = self.processor_kwargs.copy()
        if processor_kwargs is not None:
            options.update(processor_kwargs)
        try:
            case = record.load_input(
                assembly=self.assembly,
                msa_loader=self.msa_loader,
                structure_loader=self.structure_loader,
                draw_index=random_index,
            )
            if self.seed is not None and options.get("generator") is None:
                options["generator"] = np.random.default_rng(self.seed + random_index)
            if record.target_path is not None:
                options["target"] = record.load_reference(
                    assembly=self.assembly,
                    structure=case.structure,
                    structure_loader=self.structure_loader,
                    draw_index=random_index,
                )
            if record.target_instance_ids is not None:
                options["generated_target_instance_ids"] = record.target_instance_ids
            if case.msa is not None:
                options["msa"] = case.msa
            if case.templates is not None:
                options["templates"] = case.templates
            value = self.processor(case.structure, **options)
        except Exception as error:
            note = context or f"dataset index={record_index}"
            note += f", case={record.name}, structure={record.structure_path}"
            if record.target_path is not None:
                note += f", target={record.target_path}"
            error.add_note(note)
            raise
        return value, record_index, record.structure_path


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
        structure_loader: StructureLoader | None = None,
    ) -> None:
        super().__init__(
            source,
            processor,
            assembly=assembly,
            processor_kwargs=processor_kwargs,
            msa_index=msa_index,
            msa_root=msa_root,
            seed=seed,
            structure_loader=structure_loader,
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
        for record in self.records:
            records_by_path.setdefault(Path(record.structure_path).resolve(), []).append(record.index)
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
    Load input evidence for Pipeline inference from the same records as training and evaluation.

    A manifest can include targets. Inference never reads them.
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
        self.records = resolve_records(source)
        self.assembly = assembly
        self.msa_loader = build_msa_loader(msa_index, msa_root)
        self.include_msa = include_msa
        self.allow_incomplete = allow_incomplete

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> InferenceCase:
        record = self.records[index]
        try:
            return record.load_input(
                assembly=self.assembly,
                msa_loader=self.msa_loader,
                include_msa=self.include_msa,
                allow_incomplete=self.allow_incomplete,
            )
        except Exception as error:
            error.add_note(f"dataset index={record.index}, case={record.name}, structure={record.structure_path}")
            raise


def load_structure(path: str, *, assembly: str | None = None) -> Structure:
    r"""Read a reference or prediction from a structure file."""
    return _load_structure(path, assembly=assembly)[0]


def structure_files(paths: Sequence[str], *, suffixes: tuple[str, ...] = STRUCTURE_SUFFIXES) -> list[str]:
    r"""Prefer native artifacts when present and otherwise select files by suffix."""
    native = [path for path in paths if path.lower().endswith(_NATIVE_SUFFIX)]
    return native or [path for path in paths if path.lower().endswith(suffixes)]


def case_stem(path: str) -> str:
    name = Path(path).name
    if name.lower().endswith(".gz"):
        name = name[:-3]
    return Path(name).stem


def _load_structure(path: str, *, assembly: str | None) -> tuple[Structure, Definitions | None]:
    r"""Keep the component definitions needed to export the prediction."""
    if path.lower().endswith(_NATIVE_SUFFIX):
        return load_structure_with_definitions(path)
    source = read_source(path, format="pdb" if path.lower().endswith(_PDB_SUFFIXES) else "mmcif")
    structure, report = read_structure(source, assembly=assembly)
    return structure, report.definitions


def _load_msa(
    structure: Structure, msa: str | Mapping[str, str] | None, loader: IndexedMsaLoader | None
) -> Mapping[str, MSA] | MsaCollection | None:
    r"""Load explicit MSA evidence or use the configured index."""
    if msa is None:
        return loader(structure) if loader is not None else None
    if isinstance(msa, Mapping):
        return entity_pools(read_msa(msa["path"], entity_id=msa["entity_id"]), structure.system)
    return resolve_msa_input(
        msa, structure.system, monomer_types=(MonomerType.PROTEIN, MonomerType.RNA, MonomerType.DNA)
    )


def _case_name(path: str, index: int, used: set[str]) -> str:
    """Derive a unique case name, keeping the source index as the first suffix."""
    stem = case_stem(path)
    name = stem
    while name in used:
        name = f"{stem}_{index}"
        index += 1
    used.add(name)
    return name


def _manifest_rows(path: Path) -> Iterator[dict[str, Any]]:
    r"""Yield cases from a JSON object, array or line-oriented manifest."""
    with path.open(encoding="utf-8") as stream:
        first = True
        for raw in stream:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if first and line.startswith("{") and path.suffix.lower() == ".json":
                yield json.loads(raw + stream.read())
                return
            if first and line.startswith("["):
                rows = json.loads(raw + stream.read())
                if not rows:
                    raise ValueError("A JSON manifest must be a nonempty array of cases")
                yield from rows
                return
            first = False
            yield json.loads(line) if line.startswith("{") else {"structure": line}


def _read_manifest(path: Path) -> list[StructureRecord]:
    r"""Resolve case names and evidence paths without loading structures."""
    records = []
    names: set[str] = set()
    for index, row in enumerate(_manifest_rows(path)):
        if not isinstance(row, dict):
            raise ValueError("Every dataset record must be a JSON object")
        unknown = sorted(set(row) - _RECORD_KEYS)
        if unknown:
            raise ValueError(
                f"unknown dataset record key(s) {', '.join(unknown)}; "
                f"a dataset record accepts {', '.join(sorted(_RECORD_KEYS))}"
            )
        recipe = None
        if "entities" in row:
            if "structure" in row:
                raise ValueError("A dataset record cannot specify both structure and entities")
            recipe = {key: row[key] for key in ("entities", "bonds") if key in row}
            structure = str(path)
        else:
            if "bonds" in row:
                raise ValueError("A dataset record with bonds requires entities")
            structure = _structure_path(row.get("structure"), path.parent, "structure")
        if "name" in row:
            name = row["name"]
            if not isinstance(name, str) or not name or name in names:
                raise ValueError("Every dataset case must have a unique nonempty name")
            names.add(name)
        else:
            name = _case_name(structure, index, names)

        target_path = None
        instance_ids = None
        if "target" in row:
            target = row["target"]
            if isinstance(target, str):
                target = {"path": target}
            if not isinstance(target, dict) or "path" not in target or set(target) - {"path", "instance_ids"}:
                raise ValueError("a dataset record `target` requires `path` and accepts optional `instance_ids`")
            target_path = _structure_path(target["path"], path.parent, "target.path")
            if "instance_ids" in target:
                ids = target["instance_ids"]
                if not isinstance(ids, list) or not all(isinstance(item, str) for item in ids):
                    raise ValueError("a dataset record `target.instance_ids` must be a list of strings")
                instance_ids = tuple(ids)

        msa = row.get("msa")
        if "msa" in row:
            if isinstance(msa, str) and msa:
                msa = _relative_path(msa, path.parent)
            elif isinstance(msa, dict):
                unknown_msa = sorted(set(msa) - {"path", "entity_id"})
                if unknown_msa:
                    raise ValueError(
                        f"Case {name!r} has unknown msa key(s) {', '.join(map(str, unknown_msa))}; "
                        "an msa object accepts path and entity_id"
                    )
                if not all(isinstance(msa.get(key), str) and msa[key] for key in ("path", "entity_id")):
                    raise ValueError(f"Case {name!r} requires nonempty string path and entity_id for an msa object")
                msa = {"path": _relative_path(msa["path"], path.parent), "entity_id": msa["entity_id"]}
            else:
                raise ValueError(f"Case {name!r} requires a path or {{path, entity_id}} object for msa")
        templates = row.get("templates")
        if "templates" in row:
            if not isinstance(templates, str) or not templates:
                raise ValueError(f"Case {name!r} requires a path for templates")
            templates = _relative_path(templates, path.parent)
        metadata = row.get("metadata")
        if "metadata" in row and not isinstance(metadata, dict):
            raise ValueError(f"Case {name!r} requires a JSON object for metadata")
        records.append(
            StructureRecord(
                index=index,
                name=name,
                structure_path=structure,
                recipe=recipe,
                target_path=target_path,
                target_instance_ids=instance_ids,
                msa=msa,
                templates=templates,
                metadata=metadata,
            )
        )
    return records


def _structure_path(value: Any, parent: Path, argument: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"Every dataset record requires a nonempty {argument} path")
    path = _relative_path(value, parent)
    if not path.lower().endswith(_INPUT_SUFFIXES if argument == "structure" else STRUCTURE_SUFFIXES):
        fail("dataset_format", RequestRef(argument, path))
    return path


def _relative_path(value: str, parent: Path) -> str:
    path = Path(value).expanduser()
    return str(path if path.is_absolute() else parent / path)
