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

r"""FoldBench v1.0 dataset, monomer/interface/ligand evaluation, and report aggregation."""

from __future__ import annotations

import csv
import json
import math
import os
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, as_completed, wait
from concurrent.futures.process import BrokenProcessPool
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from itertools import batched
from multiprocessing import get_context
from multiprocessing.queues import Queue
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import torch

from ..._version import __version__
from ...chemistry.definitions import ArtifactProvenance
from ...data.molecular import EntityType
from ...data.projection import project_instances
from ...data.structure import Structure
from ...errors import OFoldXError
from ...io import ReadReport, load_structure, publish, read_structure
from ...metrics.correspondence import chain_rows, polymer_component_pairs
from ...pipelines import FoldPipeline
from ...provenance import known
from ...runners import InferenceRecord, Runner
from ...runners.environment import runtime_info
from ...runners.evaluate import extract_record_candidates
from ..base import DEFAULT_SAMPLES, DEFAULT_SEEDS, Benchmark, CaseCallback, InferenceSettings, InvalidCandidateError
from .assembly import evaluate_assembly_geometry, score_monomer_coordinates
from .interface import has_native_contacts, interface_clashes, score_interface_coordinates
from .ligand import LigandReference, prepare_ligand_reference, score_ligand_case
from .scope import CandidateIdentityError, FoldBenchTarget, GeometryScope, TargetGeometryError
from .stereochemistry import can_score_reference

if TYPE_CHECKING:
    from ...functions.backend import Backend


FOLDBENCH_VERSION = "v1.0"
MONOMER_TYPES = ("monomer_protein", "monomer_dna", "monomer_rna")
INTERFACE_TYPES = (
    "interface_antibody_antigen",
    "interface_protein_protein",
    "interface_protein_peptide",
    "interface_protein_dna",
    "interface_protein_rna",
)
LIGAND_TYPE = "interface_protein_ligand"
TARGET_TYPES = (*MONOMER_TYPES, *INTERFACE_TYPES, LIGAND_TYPE)

type _SummaryRule = Literal["scored", "expected", "assembly"] | None
type _MetricSpec = tuple[str, bool, _SummaryRule, bool]

_MONOMER_METRICS: tuple[_MetricSpec, ...] = (
    ("rmsd", True, "scored", False),
    ("gdt_ts", False, "scored", False),
    ("tm_score", False, "scored", False),
    ("lddt", False, "scored", False),
    ("lddt_anchor", False, None, False),
)
_INTERFACE_METRICS: tuple[_MetricSpec, ...] = (
    ("dockq", False, None, True),
    ("dockq_success", False, "expected", True),
    ("fnat", False, None, True),
    ("irmsd", True, "scored", True),
    ("lrmsd", True, "scored", True),
    ("interface_lddt", False, "scored", False),
    ("assembly_lddt", False, "assembly", False),
    ("rmsd", True, None, False),
    ("gdt_ts", False, None, False),
    ("tm_score", False, None, False),
)
_PROTEIN_MONOMER_METRICS: tuple[_MetricSpec, ...] = (
    *_MONOMER_METRICS,
    ("rmsd_ca", True, None, False),
    ("lddt_ca", False, None, False),
)
_LIGAND_METRICS: tuple[_MetricSpec, ...] = (
    ("ligand_rmsd", True, None, False),
    ("ligand_success", False, "expected", False),
    ("lddt_lp", False, "scored", False),
    ("lddt_pli", False, "scored", False),
)
_DOCKING = tuple(name for name, _, _, clash_gated in _INTERFACE_METRICS if clash_gated)
_worker_score: Callable[[_CaseJob], _CaseResult] | None = None


class FoldBench(Benchmark):
    r"""
    Versioned FoldBench dataset, inference runner, and evaluation suite.

    The versioned data installation supplies the input and reference artifacts.
    See the benchmarks guide for the installation layout and scoring environment.
    """

    name = "foldbench"

    def __init__(self, version: str = FOLDBENCH_VERSION) -> None:
        if version != FOLDBENCH_VERSION:
            raise ValueError(f"Unknown FoldBench version {version!r}. Available version: {FOLDBENCH_VERSION}")
        self._version = version
        if root := os.environ.get("OFOLDX_FOLDBENCH_ROOT"):
            data_root = Path(root).expanduser()
        else:
            xdg = os.environ.get("XDG_DATA_HOME")
            data_root = (Path(xdg).expanduser() if xdg else Path.home() / ".local" / "share") / "ofoldx" / "foldbench"
        self._release = data_root.resolve() / version

    @property
    def version(self) -> str:
        r"""The protocol and dataset version for this benchmark."""
        return self._version

    def predict(
        self,
        *,
        model: str | os.PathLike[str],
        output_dir: str | os.PathLike[str],
        device: str = "cuda",
        revision: str | None = None,
        allow_incomplete: bool = False,
        precision: str | None = None,
        backend: Backend | None = None,
    ) -> Path:
        r"""Load an OFoldX folding model, run the standard sampling budget, and return ``predictions.jsonl``."""
        return self._predict_with_runner(
            model=model,
            output_dir=output_dir,
            device=device,
            revision=revision,
            allow_incomplete=allow_incomplete,
            precision=precision,
            backend=backend,
        )

    def evaluate(
        self,
        predictions: str | os.PathLike[str],
        *,
        output_dir: str | os.PathLike[str] | None = None,
        allow_incomplete: bool = False,
        device: str = "cuda",
        workers: int = 1,
    ) -> Path:
        r"""Score saved FoldBench predictions and return the evaluation directory."""
        suite = self._asset("suite.json")
        source = Path(predictions).expanduser().resolve(strict=True)
        materialize = source.is_dir()
        run = source if materialize else source.parent
        metadata = run / "manifest.json"
        settings: dict[str, Any] | None = None
        if materialize or (source.name == "predictions.jsonl" and metadata.is_file()):
            candidate = json.loads(metadata.read_text(encoding="utf-8"))
            if materialize or candidate.get("benchmark") == self.name:
                settings = candidate
        if settings is not None:
            if settings.get("benchmark") != self.name or settings.get("benchmark_version") != self.version:
                raise ValueError(f"Inference in {run} does not match FoldBench {self.version}")
            if materialize:
                source = (run / "predictions.jsonl").resolve(strict=True)
            seeds, samples = settings["seeds"], settings["samples"]
        else:
            seeds, samples = DEFAULT_SEEDS, DEFAULT_SAMPLES

        output = Path(output_dir).expanduser().resolve() if output_dir is not None else run / "evaluation"
        return score_foldbench(
            predictions=source,
            prediction_root=run / "structures" if settings is not None else None,
            suite=suite,
            output=output,
            device=device,
            samples=samples,
            allow_incomplete=allow_incomplete,
            workers=workers,
            seeds=seeds,
        )

    def run(
        self,
        *,
        model: str | os.PathLike[str],
        output_dir: str | os.PathLike[str],
        device: str = "cuda",
        revision: str | None = None,
        allow_incomplete: bool = False,
        workers: int = 1,
        score_device: str | None = None,
        precision: str | None = None,
        backend: Backend | None = None,
    ) -> Path:
        r"""
        Predict FoldBench cases through [`Runner`][ofoldx.runners.Runner] and evaluate them.

        Single-process runs stream completed cases into ``FoldBenchEvaluation`` during inference.
        Distributed ``torchrun`` runs shard inference across ranks, release distributed workers,
        and score the merged manifest on rank 0.
        """
        if type(workers) is not int or workers < 1:
            raise ValueError("FoldBench scoring requires a positive worker count")
        if "," in device:
            raise ValueError("FoldBench run uses one inference device. Use score_device for multiple scoring devices")

        suite = self._asset("suite.json")
        self._asset("cases.json")

        run = Path(output_dir).expanduser().resolve()
        scoring_device = score_device if score_device is not None else ("cuda:0" if device == "cuda" else device)
        if int(os.environ.get("WORLD_SIZE", "1")) > 1:
            predictions = self._predict_with_runner(
                model=model,
                output_dir=run,
                device=device,
                revision=revision,
                allow_incomplete=allow_incomplete,
                precision=precision,
                backend=backend,
            )
            if int(os.environ.get("RANK", "0")) != 0:
                return run / "evaluation"
            return score_foldbench(
                predictions=predictions,
                prediction_root=run / "structures",
                suite=suite,
                output=run / "evaluation",
                device=scoring_device,
                samples=DEFAULT_SAMPLES,
                allow_incomplete=allow_incomplete,
                workers=workers,
                seeds=DEFAULT_SEEDS,
            )

        with FoldBenchEvaluation(
            suite=suite,
            output=run / "evaluation",
            prediction_base=run,
            prediction_root=run / "structures",
            device=scoring_device,
            samples=DEFAULT_SAMPLES,
            allow_incomplete=allow_incomplete,
            workers=workers,
            seeds=DEFAULT_SEEDS,
        ) as evaluation:
            predictions = self._predict_with_runner(
                model=model,
                output_dir=run,
                device=device,
                revision=revision,
                allow_incomplete=allow_incomplete,
                on_case=evaluation.submit,
                precision=precision,
                backend=backend,
            )
            return evaluation.finish(predictions)

    def _asset(self, name: str) -> Path:
        r"""Require a named file in the installed FoldBench release directory."""
        path = self._release / name
        if not path.is_file():
            raise FileNotFoundError(
                f"FoldBench {self.version} requires {path}. Install the release under OFOLDX_FOLDBENCH_ROOT."
            )
        return path

    def _predict_with_runner(
        self,
        *,
        model: str | os.PathLike[str],
        output_dir: str | os.PathLike[str],
        device: str,
        revision: str | None,
        allow_incomplete: bool,
        on_case: CaseCallback | None = None,
        precision: str | None = None,
        backend: Backend | None,
    ) -> Path:
        r"""Execute FoldBench inference through ``ofoldx.runners.Runner`` and publish ``manifest.json``."""
        output = Path(output_dir).expanduser().resolve()
        settings = InferenceSettings(
            model=os.fspath(model),
            revision=revision,
            device=device,
            backend=backend,
            precision=precision,
        )
        cases_path = self._asset("cases.json").resolve(strict=True)
        local_model = Path(settings.model).expanduser()
        canonical_model = str(local_model.resolve()) if local_model.is_dir() else settings.model

        runner = Runner(
            {
                "stack": "torch",
                "device": settings.device,
                "backend": "auto" if settings.backend is None else settings.backend,
                "precision": settings.precision,
                "data": {"infer": str(cases_path)},
                "infer": {
                    "pipeline": canonical_model,
                    "revision": settings.revision,
                    "task": "fold",
                    "seeds": list(settings.seeds),
                    "options": {
                        "num_samples": settings.samples,
                        "num_recycles": settings.recycles,
                        "num_sampling_steps": settings.diffusion_steps,
                    },
                    "output": str(output),
                    "allow_incomplete": allow_incomplete,
                },
                "dataloader": {"batch_size": 1, "num_workers": 0},
                "logging": {"enabled": False},
                "tensorboard": {"enabled": False},
                "ckpt": {"enabled": False},
                "workspace": {"dir": str(output / ".runner")},
            }
        )
        try:
            if not isinstance(runner.pipeline, FoldPipeline):
                raise ValueError(f"Expected an OFoldX folding pipeline, got {type(runner.pipeline).__name__}")
            prediction_count = runner.pipeline.prediction_count(settings.samples)
            if prediction_count != settings.samples:
                raise ValueError(
                    f"FoldBench requires {settings.samples} predictions per seed. "
                    f"{type(runner.pipeline).__name__} returns {prediction_count} for that request."
                )
            manifest = {
                "benchmark": self.name,
                "benchmark_version": self.version,
                "model": canonical_model,
                "revision": settings.revision,
                "precision": settings.precision,
                "backend": settings.backend,
                "seeds": list(settings.seeds),
                "samples": settings.samples,
            }
            stream = cast(Iterator[list[InferenceRecord]], runner.infer(stream=True, manifest=manifest))
            for batch in stream:
                for record in batch:
                    if not allow_incomplete and any(item.ranking_score is None for item in record.predictions):
                        raise InvalidCandidateError(
                            f"FoldBench case {record.case_id!r} requires a finite ranking_score for each prediction"
                        )
                    if on_case is not None and not runner.distributed:
                        on_case(record.case_id, tuple(item.to_dict() for item in record.predictions))
        finally:
            runner.close()
        return output / "predictions.jsonl"


class FoldBenchEvaluation:
    r"""Share case normalization and reporting between online and manifest scoring."""

    def __init__(
        self,
        *,
        suite: Path,
        output: Path,
        prediction_base: Path,
        prediction_root: Path | None = None,
        device: str,
        samples: int,
        allow_incomplete: bool,
        workers: int,
        seeds: Sequence[int],
    ) -> None:
        config: dict[str, Any] = json.loads(suite.read_text(encoding="utf-8"))
        if config.get("reference_layout", "expanded_assembly_cif") != "expanded_assembly_cif":
            raise ValueError("FoldBench scoring requires expanded assembly CIF references")
        base = suite.parent / (config.get("base_dir") or ".")
        self._targets_directory = base / config["targets_dir"]
        self._reference_root = (base / config["reference_root"]).resolve()
        kinds = config.get("target_types")
        self._kinds = tuple(kinds or TARGET_TYPES)
        targets = load_targets(self._targets_directory, self._kinds, require_nonempty=not kinds)
        if not targets:
            raise ValueError(f"FoldBench scoring requires nonempty target tables in {self._targets_directory}")

        self._seed_order = {str(seed): order for order, seed in enumerate(seeds)}
        if not self._seed_order or len(self._seed_order) != len(seeds) or samples < 1:
            raise ValueError("FoldBench scoring requires distinct seeds and at least one sample per seed")
        self._expected = {(seed, str(sample)) for seed in self._seed_order for sample in range(samples)}
        self._cases = {}
        for case_id, case_targets in targets.items():
            reference = (self._reference_root / f"{case_id}.cif").resolve()
            if not reference.is_relative_to(self._reference_root):
                raise ValueError(f"Invalid reference path for {case_id!r}")
            self._cases[case_id] = _CaseJob(case_id, reference, case_targets, [])

        self._output = output
        self._prediction_base = prediction_base.absolute()
        self._prediction_root = prediction_root.resolve() if prediction_root is not None else None
        self._allow_incomplete = allow_incomplete
        self._devices = _scoring_devices(device, workers)
        self._workers = min(workers, max(len(self._devices), len(targets)))
        self._parameter_path = resolve_stereo_data(suite, config)
        stereo = (
            json.loads(self._parameter_path.read_text(encoding="utf-8")) if self._parameter_path is not None else None
        )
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

    def __enter__(self) -> FoldBenchEvaluation:
        self._started = perf_counter()
        with ExitStack() as stack:
            pool = stack.enter_context(_scoring_pool(self._devices, self._workers, self._score))
            self._ready = [pool.submit(_worker_ready) for _ in range(self._workers)]
            self._pool = pool
            self._stack = stack.pop_all()
        return self

    def __exit__(self, *_: object) -> None:
        self._stack.close()

    def score_case(self, record: InferenceRecord) -> dict:
        r"""Score one in-memory inference result against the suite without writing prediction files."""
        rows = (dict(candidate._asdict(), case_id=record.case_id) for candidate in extract_record_candidates(record))
        job = self._job(record.case_id, rows)
        if not self._allow_incomplete and len(job.ranked) != len(self._expected):
            raise ValueError(f"Missing predictions for FoldBench case {record.case_id!r}")
        device = self._devices[0]
        with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
            outcome = self._score(job, device=device)
        return {
            "case_id": record.case_id,
            "status": outcome.status,
            "targets": outcome.targets,
            "assembly_lddt": outcome.assembly_lddt,
            "reference_error": outcome.reference_error,
            "failures": [failure.to_dict() for failure in record.failures],
        }

    def submit(self, case_id: str, rows: Sequence[dict]) -> None:
        r"""Queue the complete or terminally incomplete candidate set for an inferred case."""
        if case_id not in self._cases:
            return
        if case_id in self._submitted:
            raise ValueError(f"Duplicate online FoldBench case {case_id!r}")
        job = self._job(case_id, rows)
        if self._allow_incomplete or len(job.ranked) == len(self._expected):
            self._submit(job)

    def finish(self, predictions: Path) -> Path:
        r"""Use the published manifest to validate coverage and write the ordered report."""
        online = self._pool is not None
        started = self._started if online else perf_counter()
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
            scored = _score_cases(jobs, self._devices, self._workers, self._score)
        return self._write_report(predictions, jobs, scored, started)

    def _job(self, case_id: str, rows: Iterable[dict]) -> _CaseJob:
        r"""Validate and confidence-sort candidate prediction rows for one case."""
        if case_id not in self._cases:
            raise ValueError(f"Unknown FoldBench case {case_id!r}")
        manifest: dict[tuple[str, str], dict | None] = {}
        for row in rows:
            key = (str(row["seed"]), str(row["sample"]))
            if row["case_id"] != case_id or key not in self._expected or key in manifest:
                raise ValueError(f"Invalid or duplicate candidate {case_id!r}, {key}")
            value = row.get("ranking_score")
            ranking = float(value) if value is not None else math.nan
            if not math.isfinite(ranking):
                if not self._allow_incomplete:
                    raise InvalidCandidateError(f"FoldBench {case_id!r}, {key} requires a finite ranking_score")
                manifest[key] = None
                continue
            candidate: dict[str, Any] = {
                "case_id": case_id,
                "seed": key[0],
                "sample": key[1],
                "ranking_score": ranking,
            }
            if isinstance(row.get("structure"), Structure):
                candidate["structure"] = row["structure"]
            else:
                candidate["prediction_path"] = str(self._prediction_base / row["prediction_path"])
            if row.get("eligible") is False:
                candidate["eligible"] = False
            manifest[key] = candidate
        ranked = sorted(
            (row for row in manifest.values() if row is not None),
            key=lambda row: (-row["ranking_score"], self._seed_order[row["seed"]], int(row["sample"])),
        )
        return replace(self._cases[case_id], ranked=ranked, prediction_root=self._prediction_root)

    def _submit(self, job: _CaseJob) -> None:
        r"""Dispatch one case to the scoring pool with bounded in-flight queue depth."""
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
                self._score_failure = failure
                return
        try:
            future = self._pool.submit(_score_worker, job)
        except BrokenProcessPool as failure:
            self._score_failure = failure
            return
        self._pending.add(future)
        self._submitted[job.case_id] = (job.ranked, future)

    def _write_report(self, predictions: Path, jobs: list[_CaseJob], scored: list[_CaseResult], started: float) -> Path:
        r"""Aggregate target scores, diagnostics, and provenance into ``report.json``."""
        results = [target for outcome in scored for target in outcome.targets]
        candidate_read_errors = [error for outcome in scored for error in outcome.candidate_read_errors]
        case_status = {job.case_id: outcome.status for job, outcome in zip(jobs, scored, strict=True)}
        ccd_artifacts = {artifact for outcome in scored for artifact in outcome.ccd_artifacts}
        assembly_lddt = {
            job.case_id: outcome.assembly_lddt
            for job, outcome in zip(jobs, scored, strict=True)
            if outcome.assembly_lddt
        }

        expected_candidates = len(self._expected)
        report = {
            "protocol": "ofoldx",
            "ofoldx_version": __version__,
            "evaluation_mode": "online" if self._pool is not None else "offline",
            "prediction_manifest": str(predictions),
            "target_tables": str(self._targets_directory.resolve()),
            "target_types": list(self._kinds),
            "reference_root": str(self._reference_root),
            "reference_inputs": {
                job.case_id: outcome.reference_input
                for job, outcome in zip(jobs, scored, strict=True)
                if outcome.reference_input is not None
            },
            "ccd_artifacts": [
                asdict(artifact)
                for artifact in sorted(ccd_artifacts, key=lambda artifact: (artifact.content_version, artifact.sha256))
            ],
            "device": ",".join(map(str, self._devices)),
            "workers": self._workers,
            "score_backend": runtime_info(self._devices),
            "expected_cases": len(jobs),
            "expected_targets": len(results),
            "reference_unavailable_targets": sum(not target["reference_available"] for target in results),
            "expected_candidates_per_case": expected_candidates,
            "input_candidates": sum(len(job.ranked) for job in jobs),
            "missing_candidates": sum(expected_candidates - len(job.ranked) for job in jobs),
            "unreadable_candidates": len(candidate_read_errors),
            "candidate_read_errors": candidate_read_errors,
            "case_status": dict(Counter(case_status.values())),
            "case_status_by_id": case_status,
            "scored_targets": sum(outcome.scored_targets for outcome in scored),
            "targets": results,
            "assembly_lddt_by_case": assembly_lddt,
            "summary": summarize_cohort(results, assembly_lddt),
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
        if len(self._kinds) == 1:
            report["target_type"] = self._kinds[0]
        payload = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        self._output.mkdir(parents=True, exist_ok=True)
        publish(self._output / "report.json", payload.encode("utf-8"))
        return self._output


def load_targets(
    directory: Path, kinds: tuple[str, ...], *, require_nonempty: bool = False
) -> dict[str, list[FoldBenchTarget]]:
    r"""Read requested FoldBench target rows in their declared order."""
    targets: dict[str, list[FoldBenchTarget]] = {}
    for kind in kinds:
        if kind not in TARGET_TYPES:
            raise ValueError(f"Unknown FoldBench target type: {kind!r}")
        table = directory / f"{kind}.csv"
        empty = True
        with table.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                empty = False
                chains: tuple[str, ...]
                chain_types: tuple[str, ...]
                if kind in MONOMER_TYPES:
                    chains, chain_types = (row["chain_id"],), (kind.removeprefix("monomer_"),)
                else:
                    prefix = "native" if kind == LIGAND_TYPE else "interface"
                    chains = tuple(row[f"{prefix}_chain_id_{i}"] for i in (1, 2))
                    chain_types = tuple(row[f"{prefix}_chain_type_{i}"].lower() for i in (1, 2))
                case_id = row["pdb_id"]
                target = FoldBenchTarget(kind, chains, chain_types)
                case_targets = targets.setdefault(case_id, [])
                if not case_id or not all(chains) or len(set(chains)) != len(chains) or target in case_targets:
                    raise ValueError(f"Invalid or duplicate FoldBench target {case_id!r}, {target}")
                if kind == LIGAND_TYPE and chain_types.count("ligand") != 1:
                    raise ValueError(f"Expected one ligand chain in FoldBench target {case_id!r}, {target}")
                case_targets.append(target)
        if empty and require_nonempty:
            raise ValueError(f"FoldBench target table contains no targets: {table}")
    return targets


def resolve_stereo_data(suite: Path, config: dict) -> Path | None:
    r"""Resolve the optional stereochemistry parameter table."""
    base = suite.parent / (config.get("base_dir") or ".")
    if config.get("stereo_data"):
        return (base / config["stereo_data"]).resolve(strict=True)
    local = suite.parent / "stereo_data.json"
    if local.is_file():
        return local
    return None


def summarize_target(
    case_id: str,
    target: FoldBenchTarget,
    n_reference: int,
    scored: list[dict],
    *,
    expected_candidates: int,
    top1_slot: tuple[str, str] | None = None,
    reference_available: bool = True,
    native_contacts: bool | None = None,
) -> dict:
    r"""Summarize Top1, Best, and clash-gated candidate selections for one FoldBench target."""
    metrics = [metric for metric in _target_metrics(target.kind) if any(metric[0] in row for row in scored)]
    best = _best(scored, metrics)
    top1 = next((row for row in scored if row.get("eligible", True)), None)
    if top1 is not None and top1_slot is not None and (top1["seed"], top1["sample"]) != top1_slot:
        top1 = None
    result: dict = {
        "case_id": case_id,
        "target_type": target.kind,
        "chains": target.chains,
        "reference_available": reference_available,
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
        result["has_native_contacts"] = native_contacts
        clear = [row for row in scored if row["clash_count"] == 0 and row["clash_complete"]]
        best_gated = _best(clear, [metric for metric in metrics if metric[3]])
        complete = 0 < len(scored) == expected_candidates
        if native_contacts and complete and all(row["clash_count"] > 0 for row in scored):
            best_gated["dockq_success"] = _clash_gated(scored[0], native_contacts)
        result["top1_plus_clash"] = _clash_gated(top1, native_contacts) if top1 is not None else None
        result["best_plus_clash"] = best_gated
    return result


def summarize_cohort(targets: list[dict], assembly_scores: Mapping[str, dict[str, float | None]] | None = None) -> dict:
    r"""Aggregate target summaries into cohort means across Top1, Best, and clash-filtered protocols."""
    assembly_scores = assembly_scores or {}
    by_kind = defaultdict(list)
    for target in targets:
        by_kind[target["target_type"]].append(target)

    result = {}
    for kind, cohort in by_kind.items():
        eligible = [target for target in cohort if target["reference_available"]]
        with_contacts = [target for target in eligible if target.get("has_native_contacts")]
        by_protocol = {}
        cases = tuple(dict.fromkeys(target["case_id"] for target in eligible))
        metrics = [metric for metric in _target_metrics(kind) if metric[2] is not None]
        protocols = [("top1", True, metrics), ("best", False, metrics)]
        if kind in INTERFACE_TYPES:
            docking = [metric for metric in metrics if metric[3]]
            protocols.extend((("top1_plus_clash", True, docking), ("best_plus_clash", False, docking)))
        for protocol, top1, protocol_metrics in protocols:
            values = {}
            for metric in protocol_metrics:
                expected = with_contacts if metric[0] == "dockq_success" else eligible
                observed = []
                for target in expected:
                    selection = target[protocol]
                    row = selection if top1 or selection is None else selection.get(metric[0])
                    if row is not None and row.get(metric[0]) is not None:
                        observed.append(row[metric[0]])
                denominator = len(expected) if metric[2] == "expected" else len(observed)
                values[metric[0]] = {
                    "value": math.fsum(observed) / denominator if denominator else None,
                    "n_scored": len(observed),
                    "n_expected": len(expected),
                }
                if metric[0] == "dockq_success":
                    values[metric[0]]["n_no_native_contacts"] = len(eligible) - len(expected)
                if metric[2] == "assembly":
                    values["assembly_lddt_interface_weighted"] = values[metric[0]]
                    assembly = [
                        score for case in cases if (score := assembly_scores.get(case, {}).get(protocol)) is not None
                    ]
                    values[metric[0]] = {
                        "value": math.fsum(assembly) / len(assembly) if assembly else None,
                        "n_scored": len(assembly),
                        "n_expected": len(cases),
                    }
            by_protocol[protocol] = values
        result[kind] = by_protocol
    return result


def score_foldbench(
    *,
    predictions: Path,
    prediction_root: Path | None = None,
    suite: Path,
    output: Path,
    device: str,
    samples: int,
    allow_incomplete: bool = False,
    workers: int = 1,
    seeds: Sequence[int],
) -> Path:
    r"""Evaluate FoldBench metric families, optionally distributing whole cases across local workers."""
    return FoldBenchEvaluation(
        suite=suite,
        output=output,
        prediction_base=predictions.parent,
        prediction_root=prediction_root,
        device=device,
        samples=samples,
        allow_incomplete=allow_incomplete,
        workers=workers,
        seeds=seeds,
    ).finish(predictions)


def _load(path: Path, *, prediction: bool = False) -> tuple[Structure, ReadReport | None]:
    r"""Read a ``.safetensors`` structure artifact or parse a structure file."""
    if path.suffix.lower() == ".safetensors":
        return load_structure(path), None
    altloc = "highest_occupancy" if prediction else "coherent"
    structure, report = read_structure(path, altloc=altloc, errors="record")
    if not prediction and not can_score_reference(structure, report):
        report.raise_for_conflicts()
    return structure, report


def _target(
    reference: Structure,
    target: FoldBenchTarget,
    rows: list[tuple[dict, Structure]],
    device: torch.device,
    case_scores: Sequence[Mapping[str, float | int]] | None,
    chain_mappings: list[dict[str, str]],
    *,
    allow_incomplete: bool,
) -> tuple[int, bool | None, list[dict], list[dict]]:
    r"""Score all candidates for one monomer or polymer-interface target."""
    scope = GeometryScope.prepare(reference, target, device=device)
    monomer = target.kind in MONOMER_TYPES
    count = int(scope.anchors.sum()) if monomer else len(scope.sites)
    reference_tensor = torch.as_tensor(scope.coordinates, device=device)
    native_contacts = None if monomer else has_native_contacts(scope, reference_tensor)
    if not rows:
        return count, native_contacts, [], []

    if monomer:
        (chain,) = target.chains
        max_model_length = 0
        for (_, model), mapping in zip(rows, chain_mappings, strict=True):
            instance = model.system.instance_index([mapping.get(chain, chain)])[0]
            if instance >= 0:
                start, stop = model.system.instance_component_ptr[instance : instance + 2]
                max_model_length = max(max_model_length, int(stop - start))
        pairs = count * max_model_length
    else:
        pairs = count**2
    batch_size = max(1, 8_000_000 // max(1, pairs))

    result: list[dict | None] = [None] * len(rows)
    failures = []
    shared_scores = case_scores if case_scores is not None else [{} for _ in rows]
    for batch in batched(enumerate(zip(rows, chain_mappings, shared_scores, strict=True)), batch_size):
        eligible = []
        for row_index, ((row, model), mapping, case_values) in batch:
            try:
                match = scope.match(model, mapping)
            except CandidateIdentityError as error:
                if not allow_incomplete:
                    raise
                failure = _input_error(row, error)
                failures.append(failure)
                if target.kind in INTERFACE_TYPES and "interface_lddt" in case_values:
                    omitted = _omitted_interface_chains(scope, model, mapping)
                    if omitted:
                        failure["omitted_chains"] = omitted
                        value = case_values["interface_lddt"]
                        result[row_index] = {
                            **row,
                            **dict.fromkeys(_DOCKING),
                            "chain_mapping": mapping,
                            "clash_count": 0,
                            "clash_complete": False,
                            "interface_lddt": value if math.isfinite(value) else None,
                            "n_reference_interface_pairs": case_values["n_reference_interface_pairs"],
                            "n_matched_interface_pairs": case_values["n_matched_interface_pairs"],
                        }
                continue
            eligible.append((row_index, row, match, mapping, case_values))
        if not eligible:
            continue

        if monomer:
            traces, mappings = zip(*(scope.model_anchor_trace(match) for _, _, match, _, _ in eligible), strict=True)
            padded = np.full((len(traces), max(map(len, traces)), 3), np.nan, dtype=np.float64)
            for i, trace in enumerate(traces):
                padded[i, : len(trace)] = trace
            alignment = (torch.as_tensor(padded, device=device), torch.as_tensor(np.stack(mappings), device=device))
            predicted = torch.as_tensor(np.stack([match.coordinates for _, _, match, _, _ in eligible]), device=device)
            count, values = score_monomer_coordinates(scope, predicted, reference_tensor, monomer_alignment=alignment)
        else:
            values = score_interface_coordinates(scope, reference_tensor, [match for _, _, match, _, _ in eligible])

        metrics = {key: value.tolist() for key, value in values.items()}
        for index, (row_index, row, match, mapping, case_values) in enumerate(eligible):
            record = {
                **row,
                **{key: value[index] if math.isfinite(value[index]) else None for key, value in metrics.items()},
            }
            if target.kind in INTERFACE_TYPES:
                clashes, complete = interface_clashes(scope, match, device)
                record.update(clash_count=clashes, clash_complete=complete)
            if mapping:
                record["chain_mapping"] = mapping
            for key, shared_value in case_values.items():
                if target.kind in INTERFACE_TYPES and key == "lddt":
                    key = "assembly_lddt"
                if key not in record:
                    record[key] = shared_value if math.isfinite(shared_value) else None
            result[row_index] = record
    return count, native_contacts, [record for record in result if record is not None], failures


def _omitted_interface_chains(scope: GeometryScope, model: Structure, mapping: Mapping[str, str]) -> list[str]:
    r"""Identify missing partners when every supplied polymer has a confirmed correspondence."""
    omitted = [chain for chain in scope.target.chains if mapping.get(chain) == ""]
    if not omitted:
        return []

    system = model.system
    entities = system.instance_entity
    if not known(system.entity_type_state[entities]).all():
        return []
    polymers = system.entity_type[entities] == EntityType.POLYMER
    supplied = set(system.text("instance", system.instance_symbol[polymers]).tolist())
    if not supplied:
        return omitted

    reference = scope.reference.system
    entities = reference.instance_entity
    polymers = known(reference.entity_type_state[entities]) & (reference.entity_type[entities] == EntityType.POLYMER)
    for name in reference.text("instance", reference.instance_symbol[polymers]).tolist():
        label = mapping.get(name, name)
        if (
            label in supplied
            and polymer_component_pairs(
                model, chain_rows(model, label), scope.reference, chain_rows(scope.reference, name)
            )
            is not None
        ):
            supplied.remove(label)
            if not supplied:
                return omitted
    return []


def _input_error(row: dict, error: Exception) -> dict:
    r"""Format an input or candidate error record with optional OFoldX error code."""
    result = {**row, "error": type(error).__name__, "message": str(error)}
    if isinstance(error, OFoldXError):
        result["code"] = error.code
    return result


def _ligand_targets(
    reference: Structure,
    targets: Sequence[FoldBenchTarget],
    rows: list[tuple[dict, Structure]],
    device: torch.device,
    *,
    allow_incomplete: bool,
) -> dict[FoldBenchTarget, tuple[int, list[dict], list[dict], dict | None]]:
    r"""Prepare reference ligand pockets and score all ligand targets of one case."""
    references: list[LigandReference] = []
    target_indices: dict[FoldBenchTarget, int] = {}
    ligand_indices: dict[str, int] = {}
    outcomes: dict[FoldBenchTarget, tuple[int, list[dict], list[dict], dict | None]] = {}
    for target in targets:
        if target.kind != LIGAND_TYPE:
            continue
        ligand = target.chains[target.chain_types.index("ligand")]
        try:
            scope = GeometryScope.prepare(reference, target, device=device)
            if ligand not in ligand_indices:
                prepared = prepare_ligand_reference(scope, device)
                ligand_indices[ligand] = len(references)
                references.append(prepared)
        except TargetGeometryError as error:
            if not allow_incomplete:
                raise
            outcomes[target] = (0, [], [], _input_error({}, error))
            continue
        target_indices[target] = ligand_indices[ligand]

    if not references:
        return outcomes
    models = [model for _, model in rows]
    model_scores = score_ligand_case(references, models, device, allow_incomplete=allow_incomplete)
    for target, index in target_indices.items():
        prepared = references[index]
        count = int(np.isfinite(prepared.scope.coordinates).all(axis=-1).sum())
        scored, failures = [], []
        for (row, _), scores in zip(rows, model_scores, strict=True):
            score = scores[index]
            failure = score.error
            if failure is not None:
                if not allow_incomplete:
                    raise failure
                record = _input_error(row, failure)
                if score.omitted:
                    record["omitted_chains"] = [prepared.name]
                failures.append(record)
            elif score.omitted and allow_incomplete:
                record = _input_error(row, CandidateIdentityError(f"Reference ligand {prepared.name!r} is omitted"))
                record["omitted_chains"] = [prepared.name]
                failures.append(record)
            if score.metrics is not None:
                scored.append({**row, **score.metrics, "n_reference_ligand_pairs": prepared.n_contacts})
        outcomes[target] = count, scored, failures, None
    return outcomes


def _target_metrics(kind: str) -> tuple[_MetricSpec, ...]:
    r"""Return the score fields and aggregation rules for this target kind."""
    if kind == LIGAND_TYPE:
        return _LIGAND_METRICS
    if kind in INTERFACE_TYPES:
        return _INTERFACE_METRICS
    return _PROTEIN_MONOMER_METRICS if kind == "monomer_protein" else _MONOMER_METRICS


def _best(scored: list[dict], metrics: Sequence[_MetricSpec]) -> dict:
    r"""Select the best candidate row independently for each metric."""
    best = {}
    for name, minimize, _, _ in sorted(metrics, key=lambda item: item[0]):
        eligible = [row for row in scored if row.get(name) is not None]
        choose = min if minimize else max
        best[name] = choose(eligible, key=lambda row: row[name], default=None)
    return best


def _clash_gated(row: dict, native_contacts: bool | None) -> dict:
    r"""Clear docking metrics when an interface candidate has clashes or incomplete clash coverage."""
    if row["clash_count"] == 0 and row["clash_complete"]:
        return row
    result: dict[str, float | None] = dict.fromkeys(_DOCKING)
    if native_contacts and row["clash_count"] > 0:
        result["dockq_success"] = 0.0
    return {**row, **result}


@dataclass(frozen=True)
class _CaseJob:
    r"""Reference structure path, FoldBench targets, and ranked candidate rows for one PDB case."""

    case_id: str
    reference_path: Path
    targets: list[FoldBenchTarget]
    ranked: list[dict]
    prediction_root: Path | None = None


@dataclass
class _CaseResult:
    r"""Scored targets, diagnostic counts, and provenance collected while evaluating one case."""

    targets: list[dict] = field(default_factory=list)
    reference_error: dict | None = None
    reference_input: dict[str, str | dict[str, str] | list[int]] | None = None
    reference_conflicts: int = 0
    ccd_artifacts: set[ArtifactProvenance] = field(default_factory=set)
    candidate_read_errors: list[dict] = field(default_factory=list)
    assembly_lddt: dict[str, float | None] = field(default_factory=dict)
    stereo_evidence: dict = field(default_factory=dict)
    reading_seconds: float = 0.0

    @property
    def scored_targets(self) -> int:
        return sum(any(target["best"].values()) for target in self.targets)

    @property
    def status(self) -> str:
        targets = self.targets
        if not any(target["reference_available"] for target in targets):
            return "reference_unavailable"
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
    r"""Load reference and candidate structures and evaluate all FoldBench targets of one case."""
    outcome = _CaseResult()
    ranked = job.ranked
    top1_slot = next(((row["seed"], row["sample"]) for row in ranked if row.get("eligible", True)), None)
    reading = perf_counter()
    try:
        reference, report = _load(job.reference_path)
        if report is None:
            outcome.reference_input = {"structure_digest": reference.digest()}
        else:
            outcome.reference_input = {
                "sha256": report.source.sha256,
                "structure_digest": report.structure_digest,
                "altloc": report.selection.altloc,
            }
            if report.selection.coherent_alternates:
                outcome.reference_input["coherent_alternates"] = {
                    str(row): label for row, label in report.selection.coherent_alternates
                }
            if report.selection.coherent_absences:
                outcome.reference_input["coherent_absences"] = list(report.selection.coherent_absences)
            outcome.reference_conflicts = len(report.conflicts())
            if report.definitions.library is not None:
                outcome.ccd_artifacts.add(report.definitions.library)
    except (OSError, OFoldXError) as error:
        if not allow_incomplete:
            raise
        reference = None
        outcome.reference_error = _input_error(
            {"case_id": job.case_id, "reference_path": str(job.reference_path)}, error
        )

    models = []
    if reference is not None:
        for row in ranked:
            if "structure" in row:
                metadata = row.copy()
                structure = metadata.pop("structure")
                models.append((metadata, structure))
                continue
            try:
                prediction_path = Path(row["prediction_path"]).resolve()
                if job.prediction_root is not None and not prediction_path.is_relative_to(job.prediction_root):
                    outside_error = ValueError(f"Prediction path outside the run's structures: {prediction_path}")
                    if not allow_incomplete:
                        raise outside_error
                    outcome.candidate_read_errors.append(_input_error(row, outside_error))
                    continue
                row = {**row, "prediction_path": str(prediction_path)}
                model, report = _load(prediction_path, prediction=True)
            except (OSError, OFoldXError) as error:
                if not allow_incomplete:
                    raise
                outcome.candidate_read_errors.append(_input_error(row, error))
                continue
            conflicts = len(report.conflicts()) if report is not None else 0
            if report is not None and report.definitions.library is not None:
                outcome.ccd_artifacts.add(report.definitions.library)
            models.append(({**row, "structure_read_conflicts": conflicts}, model))
    outcome.reading_seconds = perf_counter() - reading

    case_scores: list[dict[str, float]] | None = None
    monomer_scores: dict[str, list[dict[str, float]]] = {}
    interface_scores: dict[tuple[str, ...], list[dict[str, float | int]]] = {}
    mappings: list[dict[str, str]] = [{} for _ in models]
    if reference is not None and models and any(target.kind != LIGAND_TYPE for target in job.targets):
        interfaces = tuple(dict.fromkeys(target.chains for target in job.targets if target.kind in INTERFACE_TYPES))
        system = reference.system
        entities = system.instance_entity
        polymers = known(system.entity_type_state[entities]) & (system.entity_type[entities] == EntityType.POLYMER)
        multichain = np.count_nonzero(polymers) > 1
        geometry = evaluate_assembly_geometry(
            reference,
            [model for _, model in models],
            device,
            stereo,
            rigid=bool(interfaces),
            interfaces=interfaces,
            score_lddt=bool(interfaces) or not multichain,
        )
        case_scores, evidence, mappings = geometry.scores, geometry.stereo, geometry.mappings
        interface_scores = geometry.interface_scores
        if interfaces:
            assembly_scores = {
                (row["seed"], row["sample"]): score["lddt"]
                for (row, _), score in zip(models, case_scores, strict=True)
                if math.isfinite(score["lddt"])
            }
            outcome.assembly_lddt = {
                "top1": assembly_scores.get(top1_slot) if top1_slot is not None else None,
                "best": max(assembly_scores.values(), default=None),
            }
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
        if multichain:
            for chain in dict.fromkeys(target.chains[0] for target in job.targets if target.kind in MONOMER_TYPES):
                instance = system.instance_index([chain])[0]
                if instance < 0:
                    continue
                reference_chain, _ = project_instances(reference, np.arange(len(entities)) == instance)
                selected = []
                for i, ((_, model), mapping) in enumerate(zip(models, mappings, strict=True)):
                    model_instance = model.system.instance_index([mapping.get(chain, chain)])[0]
                    if model_instance >= 0:
                        projected, _ = project_instances(
                            model, np.arange(len(model.system.instance_symbol)) == model_instance
                        )
                        selected.append((i, projected))
                monomer_scores[chain] = [{"lddt": float("nan")} for _ in models]
                if selected:
                    scoped = evaluate_assembly_geometry(
                        reference_chain, [model for _, model in selected], device, stereo, rigid=False
                    )
                    for (i, _), score in zip(selected, scoped.scores, strict=True):
                        monomer_scores[chain][i] = score

    ligands = (
        _ligand_targets(reference, job.targets, models, device, allow_incomplete=allow_incomplete)
        if reference is not None
        else {}
    )
    for target in job.targets:
        n_reference = 0
        native_contacts = None
        scored: list[dict] = []
        failures: list[dict] = []
        target_error = None
        if target in ligands:
            n_reference, scored, failures, target_error = ligands[target]
        elif reference is not None:
            target_scores: Sequence[Mapping[str, float | int]] | None = case_scores
            if target.kind in MONOMER_TYPES:
                target_scores = monomer_scores.get(target.chains[0], case_scores)
            elif case_scores is not None and target.chains in interface_scores:
                target_scores = [
                    {**assembly, **interface}
                    for assembly, interface in zip(case_scores, interface_scores[target.chains], strict=True)
                ]
            try:
                n_reference, native_contacts, scored, failures = _target(
                    reference,
                    target,
                    models,
                    device,
                    target_scores,
                    mappings,
                    allow_incomplete=allow_incomplete,
                )
            except TargetGeometryError as error:
                if not allow_incomplete:
                    raise
                target_error = _input_error({}, error)

        result = summarize_target(
            job.case_id,
            target,
            n_reference,
            scored,
            expected_candidates=expected_candidates,
            top1_slot=top1_slot,
            reference_available=reference is not None and target_error is None,
            native_contacts=native_contacts,
        )
        contact_only = sum("omitted_chains" in failure for failure in failures)
        result["candidate_counts"] = {
            "expected": expected_candidates,
            "manifest": len(ranked),
            "readable": len(models),
            "evaluated": len(scored) - contact_only,
        }
        if contact_only:
            result["candidate_counts"]["contact_only"] = contact_only
        if failures:
            result["candidate_errors"] = failures
        if target_error is not None:
            result["target_error"] = target_error
        outcome.targets.append(result)
    return outcome


def _scoring_devices(device: str, workers: int) -> tuple[torch.device, ...]:
    r"""Parse and validate CPU or comma-separated CUDA devices for scoring workers."""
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


def _init_worker(bindings: Queue, threads: int, score: Callable[..., _CaseResult]) -> None:
    r"""Bind one spawned scoring worker process to its assigned device and thread count."""
    global _worker_score
    device = torch.device(bindings.get())
    torch.set_num_threads(threads)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    _worker_score = partial(score, device=device)


def _score_worker(job: _CaseJob) -> _CaseResult:
    r"""Execute the worker-bound scoring callable for ``job``."""
    assert _worker_score is not None
    return _worker_score(job)


def _worker_ready() -> None:
    r"""Spawn scoring processes before the first inference case completes."""


def _case_size(job: _CaseJob) -> int:
    r"""Estimate case evaluation weight from its reference CIF file size."""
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
    r"""Manage a spawned ``ProcessPoolExecutor`` with per-worker device bindings."""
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
    r"""Score all cases in-process when ``workers == 1`` or largest-first across a worker pool."""
    if workers == 1:
        device = devices[0]
        with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
            return [score(job, device=device) for job in jobs]
    with _scoring_pool(devices, workers, score) as pool:
        ordered = sorted(enumerate(jobs), key=lambda pair: -_case_size(pair[1]))
        pending = {pool.submit(_score_worker, job): index for index, job in ordered}
        results = {pending[future]: future.result() for future in as_completed(pending)}
        return [results[index] for index in range(len(jobs))]
