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

r"""Pipeline inference outputs, distributed case sharding, and atomic manifest serialization."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Sampler

from ..data.structure import Structure
from ..errors import UnsupportedError
from ..io import assign_author_identifiers, publish, write_structure
from ..metrics import protenix_ranking_score
from ..results import DesignAndPackResult, DesignResult, FoldResult, PackResult, Score

_DTYPES: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "float16": torch.float16,
    "fp16": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float64": torch.float64,
    "fp64": torch.float64,
}


@dataclass(frozen=True, slots=True)
class InferenceFailure:
    r"""Recorded input, execution, or serialization failure during ``allow_incomplete`` inference."""

    case_id: str
    error: str
    seed: int | None = None
    sample: int | None = None

    def to_dict(self) -> dict[str, str | int]:
        r"""Return a JSON-serializable failure dictionary."""
        payload: dict[str, str | int] = {"case_id": self.case_id, "error": self.error}
        if self.seed is not None:
            payload["seed"] = self.seed
        if self.sample is not None:
            payload["sample"] = self.sample
        return payload


@dataclass(frozen=True, slots=True)
class SavedPrediction:
    r"""Serialized structure candidate written under ``infer.output``."""

    case_id: str
    seed: str
    sample: str
    prediction_path: str
    ranking_score: float | None = None

    def to_dict(self) -> dict[str, str | float]:
        r"""Return a JSON-serializable manifest row."""
        payload: dict[str, str | float] = {
            "case_id": self.case_id,
            "seed": self.seed,
            "sample": self.sample,
            "prediction_path": self.prediction_path,
        }
        if self.ranking_score is not None:
            payload["ranking_score"] = self.ranking_score
        return payload


@dataclass(frozen=True, slots=True)
class InferenceRecord:
    r"""Inference results and optional serialized candidate metadata for one dataset case."""

    index: int
    case_id: str
    structure_path: str
    results: Mapping[int | None, Any]
    predictions: tuple[SavedPrediction, ...] = ()
    failures: tuple[InferenceFailure, ...] = ()


class InferenceShardSampler(Sampler[int]):
    r"""Shard dataset indices round-robin across ranks without duplicate tail padding."""

    def __init__(self, size: int, *, num_replicas: int = 1, rank: int = 0) -> None:
        self._indices = tuple(range(rank, size, num_replicas))

    def __iter__(self) -> Iterator[int]:
        return iter(self._indices)

    def __len__(self) -> int:
        return len(self._indices)


def resolve_infer_dtype(dtype: str | None) -> torch.dtype | None:
    r"""Translate a configured floating-point dtype name into a ``torch.dtype``."""
    if dtype is None:
        return None
    resolved = _DTYPES.get(dtype)
    if resolved is None:
        raise ValueError(f"Unsupported inference dtype: {dtype!r}")
    return resolved


def prediction_candidates(
    results: Mapping[int | None, Any],
) -> list[tuple[str, str, float | None, Structure]] | None:
    r"""Collect structures in generation order and rank the entire case on one comparable score."""
    rows: list[tuple[str, str, Structure, Mapping[str, Score]]] = []
    for seed, result in results.items():
        label = "default" if seed is None else str(seed)
        if isinstance(result, FoldResult):
            rows.extend((label, str(i), item.structure, item.scores) for i, item in enumerate(result.predictions))
        elif isinstance(result, PackResult):
            rows.extend((label, str(i), item.structure, {}) for i, item in enumerate(result.predictions))
        elif isinstance(result, DesignAndPackResult):
            packed = (
                (item.structure, design.scores)
                for design, pack in zip(result.candidates, result.packs, strict=True)
                for item in pack.predictions
            )
            rows.extend((label, str(i), structure, scores) for i, (structure, scores) in enumerate(packed))
        elif isinstance(result, DesignResult):
            rows.extend((label, str(i), design.target, design.scores) for i, design in enumerate(result.candidates))
        elif isinstance(result, tuple):
            from ..models.odesign import ODesignBackboneSample

            for i, item in enumerate(result):
                if not isinstance(item, ODesignBackboneSample):
                    return None
                rows.append((label, str(i), item.structure, {}))
        else:
            return None

    if not rows:
        return []
    scores = [row[3] for row in rows]
    ranks = _common_scores(scores, ("ranking_score",))
    if ranks is None and isinstance(next(iter(results.values())), FoldResult):
        if all(len(row[2].system.instance_symbol) == 1 for row in rows):
            ranks = _monomer_scores(scores)
        if ranks is None:
            ranks = _common_scores(scores, ("confidence_score", "ptm", "plddt", "mean_plddt"))
    elif ranks is None:
        ranks = _common_scores(scores, scores[0])

    return [
        (seed_label, sample, None if ranks is None else ranks[i], structure)
        for i, (seed_label, sample, structure, _) in enumerate(rows)
    ]


def write_case_predictions(
    results: Mapping[int | None, Any],
    *,
    case_id: str,
    case_index: int,
    output_dir: Path,
    failures: list[InferenceFailure] | None = None,
) -> list[SavedPrediction]:
    r"""Export structures, optionally recording individual candidates the format cannot represent."""
    candidates = prediction_candidates(results)
    if not candidates:
        return []
    saved = []
    candidate_dir = output_dir / "structures" / f"{case_index:06d}"
    candidate_dir.mkdir(parents=True, exist_ok=True)
    for seed_label, sample, score, structure in candidates:
        path = candidate_dir / f"{seed_label}-{sample}.cif"
        try:
            write_structure(assign_author_identifiers(structure), path, format="mmcif", identity="assign")
        except UnsupportedError as error:
            if failures is None or error.code not in {"write_identifier_unfit", "write_identity_unknown"}:
                raise
            failures.append(
                InferenceFailure(
                    case_id=case_id,
                    seed=None if seed_label == "default" else int(seed_label),
                    sample=int(sample),
                    error=f"{type(error).__name__}: {error}",
                )
            )
            continue
        saved.append(
            SavedPrediction(
                case_id=case_id,
                seed=seed_label,
                sample=sample,
                prediction_path=str(path.relative_to(output_dir)),
                ranking_score=score,
            )
        )
    return saved


def publish_json(path: Path, value: object) -> None:
    r"""Serialize one formatted JSON document as UTF-8 and publish ``path`` atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    publish(path, payload)


def publish_jsonl(path: Path, values: Iterable[object]) -> None:
    r"""Serialize JSON records as newline-delimited UTF-8 and publish ``path`` atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(value, allow_nan=False) + "\n" for value in values).encode("utf-8")
    publish(path, payload)


def publish_inference_manifests(output_dir: Path, records: Sequence[InferenceRecord]) -> Path:
    r"""Atomically publish ``predictions.jsonl`` and ``inference-failures.jsonl`` in dataset order."""
    predictions_path = output_dir / "predictions.jsonl"
    rows = [prediction.to_dict() for record in records for prediction in record.predictions]
    failures = [failure.to_dict() for record in records for failure in record.failures]
    publish_jsonl(output_dir / "inference-failures.jsonl", failures)
    publish_jsonl(predictions_path, rows)
    return predictions_path


def _common_scores(rows: Sequence[Mapping[str, Score]], names: Iterable[str]) -> list[float] | None:
    r"""Orient one finite score column for descending order without mixing units, scopes or directions."""
    for name in names:
        first = rows[0].get(name)
        if first is None or first.preferred is None:
            continue
        values = []
        for row in rows:
            score = row.get(name)
            if (
                score is None
                or score.preferred != first.preferred
                or score.unit != first.unit
                or score.scope != first.scope
                or not isfinite(score.value)
            ):
                break
            values.append(-float(score.value) if score.preferred == "lower" else float(score.value))
        else:
            return values
    return None


def _monomer_scores(rows: Sequence[Mapping[str, Score]]) -> list[float] | None:
    values = []
    for row in rows:
        ptm, clash = row.get("ptm"), row.get("has_clash")
        if ptm is None or clash is None or ptm.preferred != "higher" or clash.preferred != "lower":
            return None
        if any(score.unit is not None or score.scope is not None for score in (ptm, clash)):
            return None
        value = protenix_ranking_score(ptm.value, None, clash.value)
        if not isfinite(value):
            return None
        values.append(value)
    return values
