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

r"""Per-seed progress for inference from saved model repositories."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, fields, is_dataclass
from math import isfinite
from pathlib import Path
from typing import Any

import numpy as np

from .._version import __version__
from ..data.molecular import AtomSite, ComponentRef
from ..results import Score
from .dataset import InferenceCase
from .infer import SavedPrediction, SeedCandidates, publish_json


def repository_signature(
    root: Path, *, pipeline: str, backend: str | None, precision: str | None, dtype: str | None
) -> str:
    r"""Identify one model snapshot once per run, including its component repositories."""
    files = []
    for path in sorted(root.rglob("*")):
        if path.name in {"model.json", "processor.json", "pipeline.json"} or path.suffix == ".safetensors":
            stat = path.stat()
            files.append((str(path.relative_to(root)), stat.st_size, stat.st_mtime_ns))
    return _signature((__version__, pipeline, str(root.resolve()), files, backend, precision, dtype))


class CaseProgress:
    r"""Persist ranking evidence and check completed outputs independently for each seed."""

    def __init__(self, output: Path, case: InferenceCase, model: str, options: Mapping[str, Any]) -> None:
        assert case.structure is not None
        self.output = output
        self.directory = output / "progress" / f"{case.index:06d}"
        self.signature = _signature((model, case.index, case.name, case.structure.digest(), options))

    def load(self, seed: int) -> SeedCandidates[SavedPrediction | None] | None:
        path = self.directory / f"{seed}.json"
        if not path.is_file():
            return None
        data = json.loads(path.read_text())
        if data["signature"] != self.signature:
            return None
        rows: list[tuple[SavedPrediction | None, Mapping[str, Score]]] = []
        for item in data["predictions"]:
            saved = item["row"]
            row = None
            if saved is not None:
                saved["write_losses"] = tuple(map(tuple, saved["write_losses"]))
                row = SavedPrediction(**saved)
                for name in row.files:
                    target = self.output / name
                    if not target.is_file() or _digest(target) != item["files"][name]:
                        return None
            scores = {}
            for key, score in item["scores"].items():
                if score["scope"] is not None:
                    score["scope"] = frozenset(_reference(ref) for ref in score["scope"])
                scores[key] = Score(**score)
            rows.append((row, scores))
        names = data["names"]
        return SeedCandidates(rows, None if names is None else tuple(names), data["order"])

    def save(self, seed: int, candidates: SeedCandidates[SavedPrediction | None]) -> None:
        if not candidates.rows:
            return
        entries = []
        for row, metrics in candidates.rows:
            scores = {
                key: {
                    "value": float(score.value),
                    "unit": score.unit,
                    "preferred": score.preferred,
                    "scope": (
                        None
                        if score.scope is None
                        else [ref if isinstance(ref, str) else asdict(ref) for ref in score.scope]
                    ),
                }
                for key, score in metrics.items()
                if score.preferred is not None and isfinite(score.value)
            }
            files = {} if row is None else {name: _digest(self.output / name) for name in row.files}
            entries.append({"row": None if row is None else asdict(row), "scores": scores, "files": files})
        publish_json(
            self.directory / f"{seed}.json",
            {"signature": self.signature, "names": candidates.names, "order": candidates.order, "predictions": entries},
        )


def _signature(value: Any) -> str:
    def encode(item):
        if isinstance(item, Mapping):
            return dict(item)
        if isinstance(item, np.ndarray):
            return [str(item.dtype), item.shape, hashlib.sha256(np.ascontiguousarray(item)).hexdigest()]
        if isinstance(item, np.generic):
            return item.item()
        if is_dataclass(item):
            return {field.name: getattr(item, field.name) for field in fields(item)}
        if isinstance(item, Path):
            return str(item)
        raise TypeError(type(item).__name__)

    encoded = json.dumps(value, default=encode, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _reference(value: str | dict) -> str | AtomSite | ComponentRef:
    if isinstance(value, str):
        return value
    return AtomSite(**value) if "atom" in value else ComponentRef(**value)
