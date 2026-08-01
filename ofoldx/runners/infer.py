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
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch.utils.data import Sampler

from ..chemistry.definitions import Definitions
from ..data.molecular import AtomSite
from ..data.structure import Structure
from ..errors import UnsupportedError
from ..io import WriteReport, assign_author_identifiers, publish, write_structure
from ..metrics import protenix_ranking_score
from ..results import DesignAndPackResult, DesignResult, FoldPrediction, FoldResult, PackResult, Score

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
    r"""Serialized candidate and its unencodable facts as ``(family, item, count)`` entries."""

    case_id: str
    seed: str
    sample: str
    prediction_path: str
    ranking_score: float | None = None
    write_losses: tuple[tuple[str, str, int], ...] = ()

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


_CandidateRow = tuple[str, str, Structure, Mapping[str, Score]]


def _candidate_structure(candidate: Any) -> Structure | None:
    r"""Resolve a candidate's structure without importing model result families."""
    if isinstance(candidate, Structure):
        return candidate
    for name in ("structure", "target", "chosen_structure"):
        try:
            value = getattr(candidate, name, None)
        except AttributeError:
            continue
        if isinstance(value, Structure):
            return value
    return None


def _result_rows(label: str, result: Any) -> list[_CandidateRow] | None:
    r"""Extract one seed's candidate rows, or ``None`` when its result family is unsupported."""
    if isinstance(result, FoldResult):
        return [(label, str(i), item.structure, item.scores) for i, item in enumerate(result.predictions)]
    if isinstance(result, PackResult):
        return [(label, str(i), item.structure, {}) for i, item in enumerate(result.predictions)]
    if isinstance(result, DesignAndPackResult):
        packed = (
            (item.structure, design.scores)
            for design, pack in zip(result.candidates, result.packs, strict=True)
            for item in pack.predictions
        )
        return [(label, str(i), structure, scores) for i, (structure, scores) in enumerate(packed)]
    if isinstance(result, DesignResult):
        return [(label, str(i), design.target, design.scores) for i, design in enumerate(result.candidates)]
    if isinstance(result, tuple):
        rows: list[_CandidateRow] = []
        for i, item in enumerate(result):
            structure = getattr(item, "structure", None)
            if not isinstance(structure, Structure):
                return None
            rows.append((label, str(i), structure, {}))
        return rows
    candidates = getattr(result, "candidates", None)
    if candidates is None or callable(candidates):
        return None
    try:
        iterator = iter(candidates)
    except TypeError:
        return None
    rows = []
    for i, candidate in enumerate(iterator):
        structure = _candidate_structure(candidate)
        if structure is None:
            return None
        scores = getattr(candidate, "scores", None)
        rows.append((label, str(i), structure, scores if isinstance(scores, Mapping) else {}))
    return rows


def _collect_rows(
    results: Mapping[int | None, Any],
) -> tuple[list[_CandidateRow], list[tuple[int | None, str]], Any | None]:
    r"""Collect supported rows, unsupported seed/type entries, and the first supported result."""
    rows: list[_CandidateRow] = []
    unsupported: list[tuple[int | None, str]] = []
    first_supported: Any | None = None
    for seed, result in results.items():
        label = "default" if seed is None else str(seed)
        extracted = _result_rows(label, result)
        if extracted is None:
            unsupported.append((seed, type(result).__name__))
            continue
        if first_supported is None:
            first_supported = result
        rows.extend(extracted)
    return rows, unsupported, first_supported


def _rank_rows(
    rows: Sequence[_CandidateRow], first_result: Any | None
) -> list[tuple[str, str, float | None, Structure]]:
    r"""Attach case-wide comparable scores to generation-ordered candidate rows."""
    if not rows:
        return []
    scores = [row[3] for row in rows]
    ranks = _common_scores(scores, ("ranking_score",))
    if ranks is None and isinstance(first_result, FoldResult):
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


def prediction_candidates(
    results: Mapping[int | None, Any],
) -> list[tuple[str, str, float | None, Structure]] | None:
    r"""Collect structures in generation order and rank the case on one comparable score.

    Tuples of samples with a ``structure`` field supply unranked structures. Candidate-bearing
    result families expose ``candidates`` whose items carry a ``structure``, ``target``, or
    ``chosen_structure`` structure and optional ``scores``.
    """
    rows, unsupported, first_supported = _collect_rows(results)
    if unsupported:
        return None
    return _rank_rows(rows, first_supported)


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
    rows, unsupported, first_supported = _collect_rows(results)
    if unsupported:
        details = "; ".join(f"{'default' if seed is None else f'seed {seed}'} ({name})" for seed, name in unsupported)
        message = (
            f"Unsupported inference result for case {case_id!r}: {details}. "
            "Expected a FoldResult, PackResult, DesignAndPackResult, DesignResult, "
            "a result exposing candidates with structures, or a tuple of structures."
        )
        if failures is None:
            raise ValueError(message)
        for seed, name in unsupported:
            failures.append(
                InferenceFailure(
                    case_id=case_id,
                    seed=seed,
                    error=f"ValueError: Unsupported inference result type {name} for case {case_id!r}",
                )
            )
    candidates = _rank_rows(rows, first_supported)
    if not candidates:
        return []
    b_factors = {
        id(item.structure): atom_plddt(item)
        for result in results.values()
        if isinstance(result, FoldResult)
        for item in result.predictions
    }
    saved = []
    candidate_dir = output_dir / "structures" / f"{case_index:06d}"
    candidate_dir.mkdir(parents=True, exist_ok=True)
    for seed_label, sample, score, structure in candidates:
        path = candidate_dir / f"{seed_label}-{sample}.cif"
        try:
            report = write_structure(
                assign_author_identifiers(structure),
                path,
                format="mmcif",
                identity="assign",
                definitions=definitions,
                require_definitions=True,
                b_factors=b_factors.get(id(structure)),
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
                write_losses=_write_losses(report),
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


def _write_losses(report: WriteReport) -> tuple[tuple[str, str, int], ...]:
    r"""Count each instance's affected atoms or components, and each individual fact once."""
    counts: Counter[tuple[str, str]] = Counter()
    for record in report.records:
        if record.code == "unencodable":
            detail = record.detail
            counts[str(detail["family"]), str(detail["item"])] += cast(int, detail["count"]) or 1
    return tuple((family, item, count) for (family, item), count in counts.items())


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
