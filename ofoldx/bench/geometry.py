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

r"""FoldBench geometry using OFoldX structures and tensor metrics."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, as_completed, wait
from concurrent.futures.process import BrokenProcessPool
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import batched
from multiprocessing import get_context
from multiprocessing.queues import Queue
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..chemistry.definitions import configured_library
from ..data.structure import Structure
from ..errors import InsufficientInformationError, OFoldXError, SourceRef
from ..io import Source, load_structure, read_source, read_structure
from .geometry_metrics import score_coordinates
from .geometry_targets import (
    INTERFACE_TYPES,
    LIGAND_TYPE,
    MONOMER_TYPES,
    TARGET_TYPES,
    CandidateIdentityError,
    GeometryScope,
    Target,
    TargetGeometryError,
    load_targets,
)
from .lddt_parity import case_geometry, stereo_input
from .prediction_input import restore_protenix_branches
from .reference_geometry import can_score_reference
from .workflow import _lock, _publish, _read_json

PROTOCOL = "ofoldx-fixed-mapping-v1"
_MINIMIZE = {"rmsd", "rmsd_ca", "irmsd", "lrmsd", "ligand_rmsd"}
_DOCKING = {"dockq", "dockq_success", "irmsd", "lrmsd"}


def _load(path: Path, *, prediction: bool = False) -> tuple[Structure, int]:
    if path.suffix == ".safetensors":
        return load_structure(path), 0
    return _load_source(read_source(path), prediction=prediction)


def _load_source(source: Source, *, prediction: bool) -> tuple[Structure, int]:
    # Preserve the reader's conflict diagnostics when the observed reference geometry is usable.
    labels = source.tables(source.models[0]).atoms.symbols["alt"]
    altloc = "A" if "A" in labels else "highest_occupancy"
    structure, report = read_structure(source, altloc=altloc, on_conflict="record")
    conflicts = report.conflicts()
    if not prediction and not can_score_reference(structure, report):
        read_structure(source, altloc=altloc, on_conflict="raise")
    return structure, len(conflicts)


def _load_prediction(path: Path, reference: Structure, scored_chains: set[str]) -> tuple[Structure, int, bool]:
    try:
        model, conflicts = _load(path, prediction=True)
    except InsufficientInformationError as error:
        if error.code != "nonpolymer_address_ambiguous" or not any(
            isinstance(ref, SourceRef) and (ref.block or "").endswith("_predicted_by_protenix")
            for ref in error.candidates
        ):
            raise
        source = restore_protenix_branches(path, reference, scored_chains)
        if source is None:
            raise
        model, conflicts = _load_source(source, prediction=True)
        return model, conflicts, True
    return model, conflicts, False


def _target(
    reference: Structure,
    target: Target,
    rows: list[tuple[dict, Structure]],
    device: torch.device,
    case_scores: list[dict[str, float]] | None,
    chain_mappings: list[dict[str, str]],
    *,
    allow_incomplete: bool,
) -> tuple[int, list[dict], list[dict]]:
    scope = GeometryScope.prepare(reference, target, device=device)
    reference_tensor = torch.as_tensor(scope.coordinates, device=device)
    monomer = target.kind in MONOMER_TYPES
    if monomer:
        count = int(scope.anchors.sum())
        _, _, (_, declared_positions) = scope.signatures[0]
        # TM realignment compares observed reference anchors to the complete model trace.
        pairs = count * len(declared_positions)
    else:
        count = len(scope.sites)
        pairs = count**2
    batch_size = max(1, 8_000_000 // max(1, pairs))
    result = []
    failures = []
    shared_scores = case_scores if case_scores is not None else [{} for _ in rows]
    matched = chain_mappings if target.kind != LIGAND_TYPE else [{} for _ in rows]
    for batch in batched(zip(rows, matched, shared_scores, strict=True), batch_size):
        coordinates = []
        eligible = []
        for (row, model), mapping, case_values in batch:
            try:
                coordinates.append(scope.coordinates_for(model, mapping))
            except CandidateIdentityError as error:
                if not allow_incomplete:
                    raise
                failures.append(_input_error(row, error))
                continue
            eligible.append((row, model, mapping, case_values))
        if not eligible:
            continue
        predicted = torch.as_tensor(np.stack(coordinates), device=device)
        traces = None
        if monomer:
            traces = torch.as_tensor(
                np.stack([scope.model_anchor_trace(model, mapping) for _, model, mapping, _ in eligible]), device=device
            )
        count, values = score_coordinates(scope, reference_tensor, predicted, model_anchor_traces=traces)
        metrics = {key: value.tolist() for key, value in values.items()}
        for index, (row, _, mapping, case_values) in enumerate(eligible):
            record = {
                **row,
                **{key: value[index] if math.isfinite(value[index]) else None for key, value in metrics.items()},
            }
            if mapping:
                record["chain_mapping"] = mapping
            for key, shared_value in case_values.items():
                # Monomer rows retain their target-chain rigid scores.
                if key not in record:
                    record[key] = shared_value if math.isfinite(shared_value) else None
            result.append(record)
    return count, result, failures


def _input_error(row: dict, error: Exception) -> dict:
    result = {**row, "error": type(error).__name__, "message": str(error)}
    if isinstance(error, OFoldXError):
        result["code"] = error.code
    return result


def _best(scored: list[dict], metrics: set[str]) -> dict:
    best = {}
    for metric in sorted(metrics):
        eligible = [row for row in scored if row.get(metric) is not None]
        direction = 1 if metric in _MINIMIZE else -1
        best[metric] = min(eligible, key=lambda row: direction * row[metric], default=None)
    if "ligand_success" in metrics:
        paired = [row for row in scored if row.get("ligand_success") is not None]
        best["ligand_success"] = min(paired, key=lambda row: row["ligand_rmsd"], default=None)
    return best


def _target_summary(
    case_id: str,
    target: Target,
    n_reference: int,
    scored: list[dict],
    *,
    top1_slot: tuple[str, str] | None = None,
) -> dict:
    metrics = {
        key
        for key in (scored[0] if scored else {})
        if key
        not in {
            "case_id",
            "seed",
            "sample",
            "ranking_score",
            "prediction_path",
            "clash_count",
            "chain_mapping",
            "clash_complete",
            "structure_read_conflicts",
        }
        and not key.startswith("n_matched_")
    }
    best = _best(scored, metrics)
    top1 = scored[0] if scored else None
    if top1 is not None and top1_slot is not None and (top1["seed"], top1["sample"]) != top1_slot:
        top1 = None
    result: dict = {
        "case_id": case_id,
        "target_type": target.kind,
        "chains": target.chains,
        "top1": top1,
        "best": best,
        "candidates": scored,
    }
    if target.kind in MONOMER_TYPES:
        result["chain_id"] = target.chains[0]
        result["n_reference_anchors"] = n_reference
        if target.kind == "monomer_protein":
            result["n_reference_ca"] = n_reference
    else:
        result["n_reference_heavy_atoms"] = n_reference
    if target.kind in INTERFACE_TYPES:
        clear = [row for row in scored if row["clash_count"] == 0 and row["clash_complete"]]
        gated = dict(top1) if top1 is not None else None
        if gated is not None and (gated["clash_count"] > 0 or not gated["clash_complete"]):
            known_clash = gated["clash_count"] > 0
            for metric in _DOCKING:
                gated[metric] = 0.0 if metric == "dockq_success" and known_clash else None
        result["top1_plus_clash"] = gated
        result["best_plus_clash"] = {**best, **_best(clear, metrics & _DOCKING)}
    return result


_MONOMER_METRICS = ("rmsd", "gdt_ts", "tm_score", "lddt")
_INTERFACE_METRICS = ("dockq_success", "irmsd", "lrmsd", "lddt")
_LIGAND_METRICS = ("ligand_success", "lddt_lp", "lddt_pli")


def _summary(targets: list[dict]) -> dict:
    by_kind = defaultdict(list)
    for target in targets:
        by_kind[target["target_type"]].append(target)
    result = {}
    for kind, cohort in by_kind.items():
        by_protocol = {}
        metrics = (
            _LIGAND_METRICS
            if kind == LIGAND_TYPE
            else _INTERFACE_METRICS if kind in INTERFACE_TYPES else _MONOMER_METRICS
        )
        for protocol in ("top1", "top1_plus_clash", "best_plus_clash", "best"):
            values = {}
            for metric in metrics:
                observed = []
                fallback = "top1" if protocol.startswith("top1") else "best"
                for target in cohort:
                    selection = target.get(protocol, target.get(fallback))
                    row = selection if fallback == "top1" or selection is None else selection.get(metric)
                    if row is not None and row.get(metric) is not None:
                        observed.append(row[metric])
                denominator = len(cohort) if metric.endswith("_success") else len(observed)
                values[metric] = {
                    "value": math.fsum(observed) / denominator if denominator else None,
                    "n_scored": len(observed),
                    "n_expected": len(cohort),
                }
            by_protocol[protocol] = values
        result[kind] = by_protocol
    return result


@dataclass(frozen=True)
class _CaseJob:
    case_id: str
    reference_path: Path
    targets: list[Target]
    ranked: list[dict]
    prediction_root: Path | None = None


@dataclass
class _CaseResult:
    targets: list[dict] = field(default_factory=list)
    reference_error: dict | None = None
    reference_conflicts: int = 0
    candidate_read_errors: list[dict] = field(default_factory=list)
    prediction_input_adjustments: list[dict] = field(default_factory=list)
    stereo_evidence: dict = field(default_factory=dict)
    reading_seconds: float = 0.0

    @property
    def scored_targets(self) -> int:
        return sum(any(target["best"].values()) for target in self.targets)

    @property
    def status(self) -> str:
        targets = self.targets
        counts = targets[0]["candidate_counts"]
        if not counts["manifest"]:
            return "no_predictions"
        scored = self.scored_targets
        complete = all(target["candidate_counts"]["evaluated"] == counts["expected"] for target in targets)
        if scored:
            return "ok" if complete and scored == len(targets) else "partial"
        return "unavailable" if complete else "failed"


def _score_case(
    job: _CaseJob,
    *,
    device: torch.device,
    stereo: dict | None,
    expected_candidates: int,
    allow_incomplete: bool,
) -> _CaseResult:
    outcome = _CaseResult()
    ranked = job.ranked
    top1_slot = (ranked[0]["seed"], ranked[0]["sample"]) if ranked else None
    reading = perf_counter()
    reference = None
    if ranked:
        try:
            reference, outcome.reference_conflicts = _load(job.reference_path)
        except (OSError, OFoldXError) as error:
            if not allow_incomplete:
                raise
            outcome.reference_error = _input_error(
                {"case_id": job.case_id, "reference_path": str(job.reference_path)}, error
            )

    models = []
    if reference is not None:
        scored_chains = {chain for target in job.targets for chain in target.chains}
        for row in ranked:
            try:
                prediction_path = Path(row["prediction_path"]).resolve()
                if job.prediction_root is not None and not prediction_path.is_relative_to(job.prediction_root):
                    raise ValueError(f"Prediction path outside the run's structures: {prediction_path}")
                row = {**row, "prediction_path": str(prediction_path)}
                model, conflicts, restored = _load_prediction(prediction_path, reference, scored_chains)
            except (OSError, OFoldXError) as error:
                if not allow_incomplete:
                    raise
                outcome.candidate_read_errors.append(_input_error(row, error))
                continue
            if restored:
                outcome.prediction_input_adjustments.append({**row, "adjustment": "protenix_branch_declaration"})
            models.append(({**row, "structure_read_conflicts": conflicts}, model))
    outcome.reading_seconds = perf_counter() - reading

    case_scores: list[dict[str, float]] | None = None
    mappings: list[dict[str, str]] = [{} for _ in models]
    if reference is not None and models and any(target.kind != LIGAND_TYPE for target in job.targets):
        case_scores, evidence, mappings = case_geometry(
            reference,
            [model for _, model in models],
            device,
            stereo,
            rigid=any(target.kind in INTERFACE_TYPES for target in job.targets),
        )
        if evidence:
            outcome.stereo_evidence = {
                "reference": {name: values[0] for name, values in evidence.items()},
                "models": [
                    {
                        "seed": row["seed"],
                        "sample": row["sample"],
                        **{name: values[i + 1] for name, values in evidence.items()},
                    }
                    for i, (row, _) in enumerate(models)
                ],
            }

    for target in job.targets:
        n_reference = 0
        scored: list[dict] = []
        failures: list[dict] = []
        target_error = None
        if reference is not None and models:
            try:
                n_reference, scored, failures = _target(
                    reference,
                    target,
                    models,
                    device,
                    case_scores if target.kind != LIGAND_TYPE else None,
                    mappings,
                    allow_incomplete=allow_incomplete,
                )
            except TargetGeometryError as error:
                if not allow_incomplete:
                    raise
                target_error = _input_error({}, error)
        result = _target_summary(job.case_id, target, n_reference, scored, top1_slot=top1_slot)
        result["candidate_counts"] = {
            "expected": expected_candidates,
            "manifest": len(ranked),
            "readable": len(models),
            "evaluated": len(scored),
        }
        if failures:
            result["candidate_errors"] = failures
        if target_error is not None:
            result["target_error"] = target_error
        outcome.targets.append(result)
    return outcome


def _scoring_devices(device: str, workers: int) -> tuple[torch.device, ...]:
    try:
        devices = tuple(torch.device(item.strip()) for item in device.split(","))
    except RuntimeError as error:
        raise ValueError(f"Invalid scoring device: {device!r}") from error
    if type(workers) is not int or workers < len(devices):
        raise ValueError("FoldBench scoring requires at least one worker for each device")
    if len(devices) > 1 and (
        any(item.type != "cuda" or item.index is None for item in devices) or len(set(devices)) != len(devices)
    ):
        raise ValueError("Multiple scoring devices require distinct CUDA indices")
    if any(item.type == "cuda" for item in devices):
        if not torch.cuda.is_available():
            raise ValueError("FoldBench scoring needs CUDA for device='cuda'; use device='cpu' for a CPU comparison")
        if any(item.index is not None and item.index >= torch.cuda.device_count() for item in devices):
            raise ValueError(f"Scoring device outside the visible CUDA devices: {device!r}")
    return devices


_worker_score: Callable[[_CaseJob], _CaseResult] | None = None


def _init_worker(bindings: Queue, threads: int, score: Callable[..., _CaseResult]) -> None:
    global _worker_score
    device = torch.device(bindings.get())
    torch.set_num_threads(threads)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    _worker_score = partial(score, device=device)


def _score_worker(job: _CaseJob) -> _CaseResult:
    assert _worker_score is not None
    return _worker_score(job)


def _worker_ready() -> None:
    """Spawn scoring processes before the first inference case completes."""


def _case_size(job: _CaseJob) -> int:
    if not job.ranked:
        return 0
    try:
        return job.reference_path.stat().st_size
    except OSError:
        return 0


@contextmanager
def _scoring_pool(
    devices: tuple[torch.device, ...], workers: int, score: Callable[..., _CaseResult]
) -> Iterator[ProcessPoolExecutor]:
    context = get_context("spawn")
    bindings = context.Queue()
    for index in range(workers):
        device = devices[index % len(devices)]
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        bindings.put(str(device))
    threads = max(1, torch.get_num_threads() // workers)
    if devices[0].type == "cuda":
        threads = min(2, threads)
    pool = ProcessPoolExecutor(
        max_workers=workers, mp_context=context, initializer=_init_worker, initargs=(bindings, threads, score)
    )
    try:
        yield pool
    finally:
        pool.shutdown(cancel_futures=True)
        bindings.close()


def _score_cases(
    jobs: list[_CaseJob], devices: tuple[torch.device, ...], workers: int, score: Callable[..., _CaseResult]
) -> list[_CaseResult]:
    if workers == 1:
        device = devices[0]
        with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
            return [score(job, device=device) for job in jobs]
    with _scoring_pool(devices, workers, score) as pool:
        ordered = sorted(enumerate(jobs), key=lambda pair: -_case_size(pair[1]))
        pending = {pool.submit(_score_worker, job): index for index, job in ordered}
        results = {pending[future]: future.result() for future in as_completed(pending)}
        return [results[index] for index in range(len(jobs))]


class _Evaluation:
    """Share case normalization and reporting between online and manifest scoring."""

    def __init__(
        self,
        *,
        suite: Path,
        output: Path,
        prediction_base: Path,
        device: str,
        samples: int,
        allow_incomplete: bool,
        workers: int,
        seeds: Sequence[int],
    ) -> None:
        config = _read_json(suite)
        if config.get("reference_layout", "expanded_assembly_cif") != "expanded_assembly_cif":
            raise ValueError("FoldBench scoring requires expanded assembly CIF references")
        base = suite.parent / (config.get("base_dir") or ".")
        self._targets_directory = base / config["targets_dir"]
        references = (base / config["reference_root"]).resolve()
        self._kinds = tuple(
            config.get("target_types")
            or (kind for kind in TARGET_TYPES if (self._targets_directory / f"{kind}.csv").is_file())
        )
        targets = load_targets(self._targets_directory, self._kinds)
        if not targets:
            raise ValueError(f"FoldBench scoring requires nonempty target tables in {self._targets_directory}")

        self._seed_order = {str(seed): order for order, seed in enumerate(seeds)}
        if not self._seed_order or len(self._seed_order) != len(seeds) or samples < 1:
            raise ValueError("FoldBench scoring requires distinct seeds and at least one sample per seed")
        self._expected = {(seed, str(sample)) for seed in self._seed_order for sample in range(samples)}
        self._cases = {}
        for case_id, case_targets in targets.items():
            reference = (references / f"{case_id}.cif").resolve()
            if not reference.is_relative_to(references):
                raise ValueError(f"Invalid reference path for {case_id!r}")
            self._cases[case_id] = _CaseJob(case_id, reference, case_targets, [])

        self._output = output
        self._prediction_base = prediction_base.absolute()
        self._allow_incomplete = allow_incomplete
        self._devices = _scoring_devices(device, workers)
        self._workers = min(workers, max(len(self._devices), len(targets)))
        self._parameter_path = stereo_input(suite, config)
        stereo = _read_json(self._parameter_path) if self._parameter_path is not None else None
        self._score = partial(
            _score_case, stereo=stereo, expected_candidates=len(self._expected), allow_incomplete=allow_incomplete
        )
        self._stack = ExitStack()
        self._pool: ProcessPoolExecutor | None = None
        self._started = 0.0
        self._ready: list[Future[None]] = []
        self._pending: set[Future[_CaseResult]] = set()
        self._submitted: dict[str, tuple[list[dict], Future[_CaseResult]]] = {}
        self._score_failure: Exception | None = None
        self._library_ready = False

    def __enter__(self) -> _Evaluation:
        self._started = perf_counter()
        with ExitStack() as stack:
            pool = stack.enter_context(_scoring_pool(self._devices, self._workers, self._score))
            self._ready = [pool.submit(_worker_ready) for _ in range(self._workers)]
            self._pool = pool
            self._stack = stack.pop_all()
        return self

    def __exit__(self, *_: object) -> None:
        self._stack.close()

    def _job(self, case_id: str, rows: Iterable[dict]) -> _CaseJob:
        manifest: dict[tuple[str, str], dict] = {}
        for row in rows:
            key = (str(row["seed"]), str(row["sample"]))
            ranking = float(row["ranking_score"])
            if row["case_id"] != case_id or key not in self._expected or key in manifest or not math.isfinite(ranking):
                raise ValueError(f"Invalid or duplicate candidate {case_id!r}, {key}")
            manifest[key] = {
                "case_id": case_id,
                "seed": key[0],
                "sample": key[1],
                "ranking_score": ranking,
                # Resolve symlinks in the scoring worker alongside structure loading.
                "prediction_path": str(self._prediction_base / row["prediction_path"]),
            }
        ranked = sorted(
            manifest.values(),
            key=lambda row: (-row["ranking_score"], self._seed_order[row["seed"]], int(row["sample"])),
        )
        prediction_root = self._prediction_base / "structures" if self._pool is not None else None
        return replace(self._cases[case_id], ranked=ranked, prediction_root=prediction_root)

    def _submit(self, job: _CaseJob) -> None:
        assert self._pool is not None
        if self._score_failure is not None:
            return
        if len(self._pending) >= 2 * self._workers:
            completed, self._pending = wait(self._pending, return_when=FIRST_COMPLETED)
        else:
            completed = {future for future in self._pending if future.done()}
            self._pending.difference_update(completed)
        for finished in completed:
            if failure := finished.exception():
                if not isinstance(failure, Exception):
                    raise failure
                # Finish writing inference receipts before reporting a scoring failure.
                self._score_failure = failure
                return
        if job.ranked and not self._library_ready:
            try:
                configured_library()
            except Exception as failure:
                self._score_failure = failure
                return
            self._library_ready = True
        try:
            future = self._pool.submit(_score_worker, job)
        except BrokenProcessPool as failure:
            self._score_failure = failure
            return
        self._pending.add(future)
        self._submitted[job.case_id] = (job.ranked, future)

    def submit(self, case_id: str, rows: Sequence[dict]) -> None:
        """Queue the complete or terminally incomplete candidate set for an inferred case."""
        if case_id not in self._cases:
            return
        if case_id in self._submitted:
            raise ValueError(f"Duplicate online FoldBench case {case_id!r}")
        job = self._job(case_id, rows)
        if self._allow_incomplete or len(job.ranked) == len(self._expected):
            self._submit(job)

    def _write_report(self, predictions: Path, jobs: list[_CaseJob], scored: list[_CaseResult], started: float) -> Path:
        results = [target for outcome in scored for target in outcome.targets]
        candidate_read_errors = [error for outcome in scored for error in outcome.candidate_read_errors]
        case_status = {job.case_id: outcome.status for job, outcome in zip(jobs, scored, strict=True)}

        expected_candidates = len(self._expected)
        report = {
            "protocol": PROTOCOL,
            "prediction_manifest": str(predictions),
            "target_tables": str(self._targets_directory.resolve()),
            "target_types": list(self._kinds),
            "device": ",".join(map(str, self._devices)),
            "workers": self._workers,
            "expected_cases": len(jobs),
            "expected_targets": len(results),
            "expected_candidates_per_case": expected_candidates,
            "input_candidates": sum(len(job.ranked) for job in jobs),
            "missing_candidates": sum(expected_candidates - len(job.ranked) for job in jobs),
            "unreadable_candidates": len(candidate_read_errors),
            "candidate_read_errors": candidate_read_errors,
            "prediction_input_adjustments": [row for outcome in scored for row in outcome.prediction_input_adjustments],
            "case_status": dict(Counter(case_status.values())),
            "case_status_by_id": case_status,
            "scored_targets": sum(outcome.scored_targets for outcome in scored),
            "targets": results,
            "summary": _summary(results),
            "stereo_data": str(self._parameter_path) if self._parameter_path is not None else None,
            "stereo_evidence": {
                job.case_id: outcome.stereo_evidence
                for job, outcome in zip(jobs, scored, strict=True)
                if outcome.stereo_evidence
            },
            "reference_read_conflicts": {
                job.case_id: outcome.reference_conflicts
                for job, outcome in zip(jobs, scored, strict=True)
                if outcome.reference_conflicts
            },
            "reference_read_errors": [
                outcome.reference_error for outcome in scored if outcome.reference_error is not None
            ],
            "structure_read_seconds": math.fsum(outcome.reading_seconds for outcome in scored),
            "elapsed_seconds": perf_counter() - started,
        }
        if self._pool is not None:
            report["evaluation_mode"] = "online"
        if len(self._kinds) == 1:
            report["target_type"] = self._kinds[0]
        self._output.mkdir(parents=True, exist_ok=True)
        with _lock(self._output / ".evaluation.lock"):
            _publish(self._output / "report.json", (report,))
        return self._output

    def finish(self, predictions: Path) -> Path:
        """Use the published manifest to validate coverage and write the ordered report."""
        manifest: dict[str, list[dict]] = defaultdict(list)
        with predictions.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    row = json.loads(line)
                    if row["case_id"] in self._cases:
                        manifest[row["case_id"]].append(row)
        jobs = [self._job(case_id, manifest[case_id]) for case_id in self._cases]
        if not self._allow_incomplete:
            for job in jobs:
                if missing := len(self._expected) - len(job.ranked):
                    raise ValueError(f"Missing {missing} predictions for FoldBench case {job.case_id!r}")

        online = self._pool is not None
        started = self._started if online else perf_counter()
        if online:
            for job in jobs:
                if job.case_id not in self._submitted:
                    self._submit(job)
                elif self._submitted[job.case_id][0] != job.ranked:
                    raise ValueError(f"Online predictions differ from the published manifest for {job.case_id!r}")
            if self._score_failure is not None:
                raise self._score_failure
            for ready in self._ready:
                ready.result()
            scored = [self._submitted[job.case_id][1].result() for job in jobs]
        else:
            if any(job.ranked for job in jobs):
                configured_library()
            scored = _score_cases(jobs, self._devices, self._workers, self._score)
        return self._write_report(predictions, jobs, scored, started)


def score_foldbench(
    *,
    predictions: Path,
    suite: Path,
    output: Path,
    device: str,
    samples: int,
    allow_incomplete: bool = False,
    workers: int = 1,
    seeds: Sequence[int],
) -> Path:
    """Evaluate FoldBench metric families, optionally distributing whole cases across local workers."""
    return _Evaluation(
        suite=suite,
        output=output,
        prediction_base=predictions.parent,
        device=device,
        samples=samples,
        allow_incomplete=allow_incomplete,
        workers=workers,
        seeds=seeds,
    ).finish(predictions)
