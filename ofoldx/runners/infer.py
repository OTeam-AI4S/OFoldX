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
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from math import isfinite
from pathlib import Path
from typing import Any, Generic, NamedTuple, TypeVar, cast

import numpy as np
import torch
from torch.utils.data import Sampler

from ..chemistry.definitions import Definitions
from ..data.molecular import AtomSite
from ..data.structure import Structure
from ..errors import UnsupportedError
from ..io import WriteReport, assign_author_identifiers, publish, write_structure
from ..results import DesignAndPackResult, DesignResult, FoldPrediction, FoldResult, PackResult, Score, ranking_scores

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
    r"""Serialized candidate with its Top-1 eligibility and any write losses."""

    case_id: str
    seed: str
    sample: str
    prediction_path: str
    ranking_score: float | None = None
    write_losses: tuple[tuple[str, str, int], ...] = ()
    eligible: bool = True

    @property
    def files(self) -> tuple[str, ...]:
        r"""Files required to reuse this prediction."""
        return (self.prediction_path,)

    def to_dict(self) -> dict[str, object]:
        r"""Return a JSON-serializable manifest row."""
        payload: dict[str, object] = {
            "case_id": self.case_id,
            "seed": self.seed,
            "sample": self.sample,
            "prediction_path": self.prediction_path,
        }
        if self.ranking_score is not None:
            payload["ranking_score"] = self.ranking_score
        if not self.eligible:
            payload["eligible"] = False
        if self.write_losses:
            payload["write_losses"] = [
                {"family": family, "item": item, "count": count} for family, item, count in self.write_losses
            ]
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


_T = TypeVar("_T", covariant=True)


class PredictionCandidate(NamedTuple, Generic[_T]):
    r"""A structure or its path, with the score and eligibility used to select Top-1."""

    seed: str
    sample: str
    ranking_score: float | None
    structure: _T
    eligible: bool = True


_CandidateRow = tuple[Structure, Mapping[str, Score]]


def _candidate_structure(candidate: Any) -> Structure | None:
    r"""Resolve a candidate's structure without importing model result families."""
    if isinstance(candidate, Structure):
        return candidate
    for name in ("structure", "target", "chosen_structure"):
        value = getattr(candidate, name, None)
        if isinstance(value, Structure):
            return value
    return None


def _result_rows(result: Any) -> list[_CandidateRow] | None:
    r"""Extract one seed's candidate rows, or ``None`` when its result family is unsupported."""
    if isinstance(result, FoldResult):
        return [(item.structure, item.scores) for item in result.predictions]
    if isinstance(result, PackResult):
        return [(item.structure, {}) for item in result.predictions]
    if isinstance(result, DesignAndPackResult):
        return [
            (item.structure, design.scores)
            for design, pack in zip(result.candidates, result.packs, strict=True)
            for item in pack.predictions
        ]
    if isinstance(result, DesignResult):
        return [(design.target, design.scores) for design in result.candidates]
    if isinstance(result, tuple):
        rows: list[_CandidateRow] = []
        for item in result:
            structure = getattr(item, "structure", None)
            if not isinstance(structure, Structure):
                return None
            rows.append((structure, {}))
        return rows
    candidates = getattr(result, "candidates", None)
    if candidates is None or callable(candidates):
        return None
    try:
        iterator = iter(candidates)
    except TypeError:
        return None
    rows = []
    for candidate in iterator:
        structure = _candidate_structure(candidate)
        if structure is None:
            return None
        scores = getattr(candidate, "scores", None)
        rows.append((structure, scores if isinstance(scores, Mapping) else {}))
    return rows


class SeedCandidates[T](NamedTuple):
    r"""One seed's proposals and ranking evidence, before comparison across seeds."""

    rows: list[tuple[T, Mapping[str, Score]]]
    names: tuple[str, ...] | None
    order: tuple[int, ...] | None


def seed_candidates(result: Any) -> SeedCandidates[Structure] | None:
    rows = _result_rows(result)
    if rows is None:
        return None
    return SeedCandidates(rows, getattr(result, "ranking_score_names", None), getattr(result, "ranked_indices", None))


def rank_candidates[T](proposals: Mapping[int | None, SeedCandidates[T]]) -> list[PredictionCandidate[T]]:
    r"""Use the same case-wide score for in-memory results and resumed seed exports."""
    entries: list[tuple[PredictionCandidate[T], Mapping[str, Score]]] = []
    preferences: set[tuple[str, ...] | None] = set()
    has_selection = False
    for seed, (rows, names, order) in proposals.items():
        if not rows:
            continue
        label = "default" if seed is None else str(seed)
        positions = None if order is None else {index: -float(rank) for rank, index in enumerate(order, start=1)}
        if positions is None or positions:
            preferences.add(names)
            has_selection |= order is not None
        for i, (structure, metrics) in enumerate(rows):
            eligible = positions is None or i in positions
            # Ordinal positions from independent runs cannot be compared.
            rank = positions.get(i) if positions is not None and len(proposals) == 1 else None
            candidate = PredictionCandidate(label, str(i), rank, structure, eligible)
            entries.append((candidate, metrics))

    ranks = None
    if len(preferences) == 1:
        names = preferences.pop()
        scores = [metrics for row, metrics in entries if row.eligible]
        ranks = ranking_scores(scores, ("ranking_score",) if names is None else names)
        if ranks is None and names is None and not has_selection:
            ranks = ranking_scores(scores)
    if ranks is None:
        return [row for row, _ in entries]
    values = iter(ranks)
    return [row._replace(ranking_score=next(values)) if row.eligible else row for row, _ in entries]


def prediction_candidates(
    results: Mapping[int | None, Any],
) -> list[PredictionCandidate[Structure]] | None:
    r"""Collect structures in generation order and rank the case on one comparable score.

    Tuples of samples with a ``structure`` field supply unranked structures. Candidate-bearing
    result families expose ``candidates`` whose items carry a ``structure``, ``target``, or
    ``chosen_structure`` structure and optional ``scores``.
    """
    proposals = {}
    for seed, result in results.items():
        candidates = seed_candidates(result)
        if candidates is None:
            return None
        proposals[seed] = candidates
    return rank_candidates(proposals)


def top_candidate[T](candidates: Sequence[PredictionCandidate[T]]) -> PredictionCandidate[T] | None:
    r"""Select among eligible candidates, retaining generation order for ties."""
    eligible = [row for row in candidates if row.eligible]
    if len(eligible) == 1:
        return eligible[0]
    if any(row.ranking_score is None or not isfinite(row.ranking_score) for row in eligible):
        return None
    return max(eligible, key=lambda row: cast(float, row.ranking_score), default=None)


def atom_plddt(prediction: FoldPrediction) -> np.ndarray | None:
    r"""
    The per-atom pLDDT of ``prediction`` in its structure's atom order (NaN for an atom it does not score), or None
    without a per-atom ``plddt`` metric; written as each predicted atom's B factor.
    """
    metric = prediction.metrics.get("plddt")
    if metric is None or not metric.axis or not all(isinstance(site, AtomSite) for site in metric.axis):
        return None
    values = np.asarray(metric.values, dtype=np.float64).reshape(len(metric.axis), -1)[:, 0]
    atoms = prediction.structure.system.atom_index(cast(Sequence[AtomSite], metric.axis))
    plddt = np.full(len(prediction.structure.coordinate_evidence), np.nan)
    plddt[atoms[atoms >= 0]] = values[atoms >= 0]
    return plddt


def write_case_predictions(
    results: Mapping[int | None, Any],
    *,
    case_id: str,
    case_index: int,
    output_dir: Path,
    definitions: Definitions | None = None,
    failures: list[InferenceFailure] | None = None,
) -> list[SavedPrediction]:
    r"""Export structures, optionally recording individual candidates the format cannot represent."""
    proposals = {}
    for seed, result in results.items():
        saved = write_seed_predictions(
            result,
            seed=seed,
            case_id=case_id,
            case_index=case_index,
            output_dir=output_dir,
            definitions=definitions,
            failures=failures,
        )
        if saved is not None:
            proposals[seed] = saved
    return rank_saved_predictions(proposals)


def write_seed_predictions(
    result: Any,
    *,
    seed: int | None,
    case_id: str,
    case_index: int,
    output_dir: Path,
    definitions: Definitions | None = None,
    failures: list[InferenceFailure] | None = None,
) -> SeedCandidates[SavedPrediction | None] | None:
    r"""Write a seed immediately. Retain failed slots for the final case-wide ranking."""
    candidates = seed_candidates(result)
    label = "default" if seed is None else str(seed)
    if candidates is None:
        message = (
            f"Unsupported inference result type {type(result).__name__} for case {case_id!r}, seed {label}. "
            "Expected a FoldResult, PackResult, DesignAndPackResult, DesignResult, "
            "a result exposing candidates with structures, or a tuple of structures."
        )
        if failures is None:
            raise ValueError(message)
        failures.append(InferenceFailure(case_id=case_id, seed=seed, error=f"ValueError: {message}"))
        return None
    if not candidates.rows:
        return None
    directory = output_dir / "structures" / f"{case_index:06d}"
    directory.mkdir(parents=True, exist_ok=True)
    rows: list[tuple[SavedPrediction | None, Mapping[str, Score]]] = []
    for i, (structure, scores) in enumerate(candidates.rows):
        path = directory / f"{label}-{i}.cif"
        try:
            report = write_structure(
                assign_author_identifiers(structure),
                path,
                format="mmcif",
                identity="assign",
                definitions=definitions,
                require_definitions=True,
                b_factors=atom_plddt(result.predictions[i]) if isinstance(result, FoldResult) else None,
            )
        except UnsupportedError as error:
            if failures is None or error.code not in {
                "write_identifier_unfit",
                "write_identity_unknown",
                "write_definition_missing",
            }:
                raise
            failures.append(
                InferenceFailure(
                    case_id=case_id,
                    seed=seed,
                    sample=i,
                    error=f"{type(error).__name__}: {error}",
                )
            )
            rows.append((None, scores))
            continue
        saved = SavedPrediction(
            case_id=case_id,
            seed=label,
            sample=str(i),
            prediction_path=str(path.relative_to(output_dir)),
            write_losses=_write_losses(report),
        )
        rows.append((saved, scores))
    return SeedCandidates(rows, candidates.names, candidates.order)


def rank_saved_predictions(
    proposals: Mapping[int | None, SeedCandidates[SavedPrediction | None]],
) -> list[SavedPrediction]:
    r"""Never promote a lower-ranked candidate when the winning structure failed to serialize."""
    candidates = rank_candidates(proposals)
    winner = top_candidate(candidates)
    complete = all(candidate.structure is not None for candidate in candidates)
    eligible = complete or (winner is not None and winner.structure is not None)
    return [
        replace(candidate.structure, ranking_score=candidate.ranking_score, eligible=eligible and candidate.eligible)
        for candidate in candidates
        if candidate.structure is not None
    ]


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


def _write_losses(report: WriteReport) -> tuple[tuple[str, str, int], ...]:
    r"""Count each instance's affected atoms or components, and each individual fact once."""
    counts: Counter[tuple[str, str]] = Counter()
    for record in report.records:
        if record.code == "unencodable":
            detail = record.detail
            counts[str(detail["family"]), str(detail["item"])] += cast(int, detail["count"]) or 1
    return tuple((family, item, count) for (family, item), count in counts.items())
