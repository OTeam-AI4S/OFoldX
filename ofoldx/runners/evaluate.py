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

r"""Structure and sequence metric evaluation for ``Runner.evaluate`` and ``ofeval``."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from ..analysis.comparison import LigandEvaluation, compare_structures
from ..data.structure import Structure
from .dataset import STRUCTURE_SUFFIXES, StructureRecord, case_stem, structure_files
from .infer import InferenceRecord, PredictionCandidate, prediction_candidates, top_candidate

LOWER_IS_BETTER_METRICS: frozenset[str] = frozenset(
    {
        "rmsd",
        "rmsd_anchor",
        "rmsd_ca",
        "irmsd",
        "lrmsd",
        "clash_count",
        "ligand_rmsd",
    }
)


@dataclass(frozen=True, slots=True)
class CandidateEvaluation:
    r"""Metric values computed for one predicted candidate of a case."""

    seed: str
    sample: str
    ranking_score: float | None
    metrics: dict[str, float]
    ligands: tuple[LigandEvaluation, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "seed": self.seed,
            "sample": self.sample,
            "metrics": {key: _json_metric(value) for key, value in self.metrics.items()},
        }
        if self.ligands:
            payload["ligands"] = [ligand.to_dict() for ligand in self.ligands]
        if self.ranking_score is not None and math.isfinite(self.ranking_score):
            payload["ranking_score"] = self.ranking_score
        return payload


@dataclass(frozen=True, slots=True)
class CaseEvaluation:
    r"""Aggregated ``top1``, ``best``, and per-candidate metric values for one case."""

    index: int
    case_id: str
    reference_path: str
    top1: dict[str, float | None]
    best: dict[str, float | None]
    candidates: tuple[CandidateEvaluation, ...] = ()
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "case_id": self.case_id,
            "reference_path": self.reference_path,
            "top1": self.top1,
            "best": self.best,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
        }
        if self.error is not None:
            payload["error"] = self.error
        return payload


def extract_record_candidates(record: InferenceRecord) -> list[PredictionCandidate[Structure]]:
    r"""Extract all structure predictions, using the same case-wide ranking as export."""
    candidates = prediction_candidates(record.results)
    if candidates is None:
        result = next(iter(record.results.values()))
        raise ValueError(f"eval.metrics requires a fold, design, or pack Pipeline result, got {type(result).__name__}")
    return candidates


def index_saved_predictions(
    predictions_source: str | os.PathLike[str],
    records: Sequence[StructureRecord],
    *,
    allow_incomplete: bool = False,
) -> dict[str, list[PredictionCandidate[Path]]]:
    r"""Index offline predicted structure files by ``case_id`` from ``predictions.jsonl`` or a directory."""
    source = Path(predictions_source).expanduser().resolve(strict=True)
    by_case: dict[str, list[PredictionCandidate[Path]]] = {}

    manifest_path: Path | None = None
    base_dir = source
    if source.is_dir() and (source / "predictions.jsonl").is_file():
        manifest_path = source / "predictions.jsonl"
    elif source.is_file() and source.name.lower().endswith(".jsonl"):
        manifest_path = source
        base_dir = source.parent

    selected = {record.name for record in records}
    if manifest_path is not None:
        with manifest_path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                case_id = str(row["case_id"])
                if case_id not in selected:
                    continue
                pred_path = (base_dir / str(row["prediction_path"])).resolve(strict=not allow_incomplete)
                raw_score = row.get("ranking_score")
                score = float(raw_score) if isinstance(raw_score, (int, float)) and math.isfinite(raw_score) else None
                by_case.setdefault(case_id, []).append(
                    PredictionCandidate(
                        str(row.get("seed", "default")),
                        str(row.get("sample", "0")),
                        score,
                        pred_path,
                        row.get("eligible", True),
                    )
                )
        return by_case

    if source.is_file() and str(source).lower().endswith(STRUCTURE_SUFFIXES):
        if len(records) != 1:
            raise ValueError(f"Single prediction file {source} can only score a 1-case split, got {len(records)} cases")
        return {records[0].name: [PredictionCandidate("default", "0", None, source)]}

    if source.is_dir():
        by_stem: dict[str, list[str]] = {}
        for entry in sorted(source.rglob("*")):
            case_id = case_stem(str(entry))
            if case_id in selected and entry.is_file():
                by_stem.setdefault(case_id, []).append(str(entry))
        for case_id, paths in by_stem.items():
            matched = structure_files(paths)
            if matched:
                by_case[case_id] = [
                    PredictionCandidate("default", str(idx), None, Path(path).resolve(strict=True))
                    for idx, path in enumerate(matched)
                ]
        return by_case

    raise ValueError(f"Unsupported eval.predictions source: {source}")


def evaluate_case_candidates(
    *,
    case_index: int,
    case_id: str,
    reference_path: str,
    reference: Structure,
    candidates: Sequence[PredictionCandidate[Structure | None]],
    metrics: Sequence[str],
    device: torch.device,
) -> CaseEvaluation:
    r"""Score all candidate structures for one case and select ``top1`` and ``best`` values."""
    if not candidates:
        empty = dict.fromkeys(metrics, None)
        return CaseEvaluation(
            index=case_index,
            case_id=case_id,
            reference_path=reference_path,
            top1=empty,
            best=dict(empty),
            candidates=(),
            error="No candidate predictions available",
        )

    winner = top_candidate(candidates)
    ordered = candidates
    if winner is not None:
        ordered = sorted(
            candidates,
            key=lambda row: row.ranking_score if row.eligible and row.ranking_score is not None else -math.inf,
            reverse=True,
        )
    top1: dict[str, float | None] = dict.fromkeys(metrics, None)
    scored_candidates: list[CandidateEvaluation] = []
    for candidate in ordered:
        if candidate.structure is None:
            continue
        values, ligands = compare_structures(candidate.structure, reference, metrics, device=device)
        if candidate is winner:
            top1 = {metric: _json_metric(values[metric]) for metric in metrics}
        scored_candidates.append(
            CandidateEvaluation(
                seed=candidate.seed,
                sample=candidate.sample,
                ranking_score=candidate.ranking_score,
                metrics=values,
                ligands=ligands,
            )
        )

    best: dict[str, float | None] = {}
    for metric in metrics:
        finite_vals = [cand.metrics[metric] for cand in scored_candidates if math.isfinite(cand.metrics[metric])]
        if not finite_vals:
            best[metric] = None
        elif metric in LOWER_IS_BETTER_METRICS:
            best[metric] = min(finite_vals)
        else:
            best[metric] = max(finite_vals)

    return CaseEvaluation(
        index=case_index,
        case_id=case_id,
        reference_path=reference_path,
        top1=top1,
        best=best,
        candidates=tuple(scored_candidates),
    )


def summarize_case_evaluations(
    cases: Sequence[CaseEvaluation],
    metrics: Sequence[str],
) -> tuple[dict[str, float], dict[str, Any]]:
    r"""Aggregate per-case ``CaseEvaluation`` items into flat scalar means and a structured report."""
    ordered = sorted(cases, key=lambda item: item.index)
    multi_candidate = any(len(case.candidates) > 1 or case.top1 != case.best for case in ordered)

    flat: dict[str, float] = {}
    top1_summary: dict[str, dict[str, float | int | None]] = {}
    best_summary: dict[str, dict[str, float | int | None]] = {}

    for metric in metrics:
        top1_vals = [
            float(val) for case in ordered if (val := case.top1.get(metric)) is not None and math.isfinite(val)
        ]
        best_vals = [
            float(val) for case in ordered if (val := case.best.get(metric)) is not None and math.isfinite(val)
        ]
        top1_mean = math.fsum(top1_vals) / len(top1_vals) if top1_vals else float("nan")
        best_mean = math.fsum(best_vals) / len(best_vals) if best_vals else float("nan")
        if math.isfinite(top1_mean):
            flat[metric] = top1_mean
        else:
            flat[metric] = float("nan")
        if multi_candidate:
            flat[f"best_{metric}"] = best_mean if math.isfinite(best_mean) else float("nan")

        top1_summary[metric] = {
            "mean": top1_mean if top1_vals else None,
            "n_scored": len(top1_vals),
            "n_cases": len(ordered),
        }
        best_summary[metric] = {
            "mean": best_mean if best_vals else None,
            "n_scored": len(best_vals),
            "n_cases": len(ordered),
        }

    report: dict[str, Any] = {
        "n_cases": len(ordered),
        "metrics": list(metrics),
        "summary": {
            "top1": top1_summary,
            "best": best_summary,
        },
        "cases": [case.to_dict() for case in ordered],
    }
    return flat, report


def score_structure_pair(
    predicted: Structure,
    reference: Structure,
    metrics: Sequence[str],
    *,
    device: torch.device | str = "cpu",
) -> dict[str, float]:
    r"""Compute requested ``ofoldx.metrics`` comparing ``predicted`` against ``reference``."""
    return compare_structures(predicted, reference, metrics, device=device)[0]


def _json_metric(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None
