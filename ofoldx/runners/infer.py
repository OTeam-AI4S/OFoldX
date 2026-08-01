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
from ..io import assign_author_identifiers, publish, write_structure
from ..metrics import protenix_ranking_score
from ..results import DesignAndPackResult, DesignResult, FoldPrediction, FoldResult, PackResult, Score

RANKING_POLICY: dict[str, str | float] = {"source": "confidence", "missing_monomer_iptm": 0.0}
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


class InvalidCandidateError(ValueError):
    r"""A returned model prediction cannot be serialized as a ranked candidate."""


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


def ranking_score(prediction: FoldPrediction) -> float:
    r"""Orient a finite folding score for descending order, using confidence fallbacks when needed."""
    score = prediction.scores.get("ranking_score")
    if score is not None and isfinite(score.value):
        return _descending_score(score)
    if len(prediction.structure.system.instance_symbol) == 1:
        ptm = prediction.scores.get("ptm")
        clash = prediction.scores.get("has_clash")
        if ptm is not None and clash is not None and isfinite(ptm.value) and isfinite(clash.value):
            value = protenix_ranking_score(ptm.value, None, clash.value)
            if isfinite(value):
                return float(value)
    for key in ("confidence_score", "ptm", "plddt", "mean_plddt"):
        fallback = prediction.scores.get(key)
        if fallback is not None and isfinite(fallback.value):
            return _descending_score(fallback)
    raise InvalidCandidateError("Prediction must contain a finite ranking_score or confidence score")


def design_ranking_score(scores: Mapping[str, Score]) -> float | None:
    r"""Orient the declared design ranking score so that higher values rank first.

    In the absence of a named ranking score, use the first score with a declared
    preference. An undefined value for that score leaves the candidate unranked.
    """
    score = scores.get("ranking_score")
    if score is None:
        score = next((item for item in scores.values() if item.preferred is not None), None)
    if score is None or score.preferred is None or not isfinite(score.value):
        return None
    return _descending_score(score)


def write_prediction(prediction: FoldPrediction, path: Path) -> float:
    r"""Write a candidate mmCIF with complete author identifiers and return its ranking score."""
    score = ranking_score(prediction)
    _write_candidate_structure(prediction.structure, path)
    return score


def write_case_predictions(
    result: Any,
    *,
    case_id: str,
    case_index: int,
    output_dir: Path,
    allow_incomplete: bool,
    seed: int | None,
) -> tuple[list[SavedPrediction], list[InferenceFailure]]:
    r"""Write predicted structures from a Pipeline result under ``output_dir / 'structures'``."""
    seed_label = "default" if seed is None else str(seed)
    candidate_dir = output_dir / "structures" / f"{case_index:06d}"
    saved: list[SavedPrediction] = []
    failures: list[InferenceFailure] = []

    if isinstance(result, FoldResult):
        candidate_dir.mkdir(parents=True, exist_ok=True)
        for sample, prediction in enumerate(result.predictions):
            path = candidate_dir / f"{seed_label}-{sample}.cif"
            try:
                score = write_prediction(prediction, path)
            except InvalidCandidateError as error:
                if not allow_incomplete:
                    raise
                failures.append(
                    InferenceFailure(
                        case_id=case_id,
                        seed=seed,
                        sample=sample,
                        error=f"{type(error).__name__}: {error}",
                    )
                )
                continue
            saved.append(
                SavedPrediction(
                    case_id=case_id,
                    seed=seed_label,
                    sample=str(sample),
                    prediction_path=str(path.relative_to(output_dir)),
                    ranking_score=score,
                )
            )
        return saved, failures

    candidates: Sequence[tuple[Structure, Mapping[str, Score]]] = ()
    if isinstance(result, PackResult):
        candidates = tuple((item.structure, {}) for item in result.predictions)
    elif isinstance(result, DesignAndPackResult):
        candidates = tuple(
            (packed.structure, candidate.scores)
            for candidate, pack_result in zip(result.candidates, result.packs, strict=True)
            for packed in pack_result.predictions
        )
    elif isinstance(result, DesignResult):
        candidates = tuple((item.target, item.scores) for item in result.candidates)

    if candidates:
        candidate_dir.mkdir(parents=True, exist_ok=True)
        for sample, (structure, scores) in enumerate(candidates):
            path = candidate_dir / f"{seed_label}-{sample}.cif"
            _write_candidate_structure(structure, path)
            saved.append(
                SavedPrediction(
                    case_id=case_id,
                    seed=seed_label,
                    sample=str(sample),
                    prediction_path=str(path.relative_to(output_dir)),
                    ranking_score=design_ranking_score(scores),
                )
            )
    return saved, failures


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


def read_json(path: Path) -> dict[str, Any]:
    r"""Parse a UTF-8 JSON file and require a top-level JSON object."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def publish_inference_manifests(output_dir: Path, records: Sequence[InferenceRecord]) -> Path:
    r"""Atomically publish ``predictions.jsonl`` and ``inference-failures.jsonl`` in dataset order."""
    predictions_path = output_dir / "predictions.jsonl"
    rows = [prediction.to_dict() for record in records for prediction in record.predictions]
    failures = [failure.to_dict() for record in records for failure in record.failures]
    publish_jsonl(output_dir / "inference-failures.jsonl", failures)
    publish_jsonl(predictions_path, rows)
    return predictions_path


def _descending_score(score: Score) -> float:
    return -float(score.value) if score.preferred == "lower" else float(score.value)


def _write_candidate_structure(structure: Structure, path: Path) -> None:
    write_structure(assign_author_identifiers(structure), path, format="mmcif", identity="assign")
