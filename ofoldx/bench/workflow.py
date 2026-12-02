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

r"""Run folding across independent ranks and collect their FoldBench predictions."""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
from collections.abc import Callable, Iterable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import TYPE_CHECKING
from uuid import uuid4

if TYPE_CHECKING:
    from ..modules.backend import Backend

FOLDBENCH_VERSION = "v1.0"
DEFAULT_SEEDS = (42, 66, 101, 2024, 8888)
DEFAULT_SAMPLES = 5

CaseCallback = Callable[[str, tuple[dict, ...]], None]


@dataclass(frozen=True)
class InferenceSettings:
    """Sampling and model settings shared by every rank of a run."""

    model: str
    revision: str | None = None
    device: str = "cuda"
    dtype: str = "bfloat16"
    backend: Backend | None = None
    seeds: tuple[int, ...] = DEFAULT_SEEDS
    samples: int = DEFAULT_SAMPLES
    recycles: int = 10
    diffusion_steps: int = 200

    def __post_init__(self) -> None:
        if not self.seeds or min(self.seeds) < 0 or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Supply distinct nonnegative seeds")
        if min(self.samples, self.recycles, self.diffusion_steps) < 1:
            raise ValueError("Samples, recycles and diffusion steps must be positive")


@dataclass(frozen=True)
class Case:
    name: str
    structure: Path
    msa: Path | None
    templates: Path | None


def _read_cases(path: Path) -> tuple[list[Case], str]:
    data = path.read_bytes()
    rows = json.loads(data)
    if not isinstance(rows, list) or not rows:
        raise ValueError("FoldBench input must be a nonempty JSON array of prepared cases")
    cases = []
    names = set()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(name := row.get("name"), str) or not name or name in names:
            raise ValueError("Every FoldBench case must have a unique nonempty name")
        if not (isinstance(row.get("structure"), str) and row["structure"]):
            raise ValueError(f"Case {name!r} requires a prepared OFoldX structure path")
        for field in ("msa", "templates"):
            if field in row and not (isinstance(row[field], str) and row[field]):
                raise ValueError(f"Case {name!r} requires a path for {field}")
        names.add(name)
        cases.append(
            Case(
                name,
                path.parent / row["structure"],
                path.parent / row["msa"] if "msa" in row else None,
                path.parent / row["templates"] if "templates" in row else None,
            )
        )
    return cases, hashlib.sha256(data).hexdigest()


def _assign_ranks(
    cases: Sequence[Case], input_sha256: str, world_size: int, plan: Path | None, settings: InferenceSettings
) -> list[list[int]]:
    if plan is None:
        return [list(range(rank, len(cases), world_size)) for rank in range(world_size)]
    data = _read_json(plan)
    if (
        data.get("schema_version") != 1
        or data.get("input_json_sha256") != input_sha256
        or data.get("world_size") != world_size
        or data.get("case_names") != [case.name for case in cases]
        or data.get("seeds", list(settings.seeds)) != list(settings.seeds)
        or data.get("samples_per_seed", settings.samples) != settings.samples
    ):
        raise ValueError("Rank plan does not match the input, world size or sampling budget")
    ranks = data.get("rank_indices")
    if not isinstance(ranks, list) or len(ranks) != world_size or any(not isinstance(rank, list) for rank in ranks):
        raise ValueError("Rank plan must define one index list per rank")
    indices = [index for rank in ranks for index in rank]
    if any(type(index) is not int for index in indices) or sorted(indices) != list(range(len(cases))):
        raise ValueError("Rank plan must assign every input case exactly once")
    return ranks


@contextmanager
def _lock(path: Path):
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def _publish(path: Path, values: Iterable[object]) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            for value in values:
                stream.write(json.dumps(value, allow_nan=False) + "\n")
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _read_json(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def _checkpoint(model: str, revision: str | None, previous: dict) -> tuple[str, str | None, dict]:
    local = Path(model).expanduser()
    if local.is_dir():
        if revision is not None:
            raise ValueError("Use --revision only with a Hub model")
        files = sorted(p for p in local.iterdir() if p.is_file() and p.suffix in {".json", ".safetensors"})
        if not any(p.suffix == ".safetensors" for p in files):
            raise ValueError(f"Expected an OFoldX model repository with safetensors weights: {local}")
        fingerprints = {}
        for path in files:
            stat = path.stat()
            fingerprints[path.name] = [stat.st_size, stat.st_mtime_ns]
        if fingerprints == previous.get("model_files"):
            return previous["checkpoint_id"], None, fingerprints
        digests = {}
        for path in files:
            with path.open("rb") as stream:
                digests[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
        return hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest(), None, fingerprints
    if previous:
        if previous["model_files"]:
            raise ValueError(f"Local model directory is unavailable: {local}")
        return previous["checkpoint_id"], previous["resolved_revision"], {}

    from ..hub import resolve_repository

    snapshot = resolve_repository(model, revision=revision, allow_patterns=("model.json", "pipeline.json"))
    if snapshot.commit is None:
        raise ValueError(f"Expected an OFoldX model directory or Hub repository: {model}")
    return f"{model}@{snapshot.commit}", snapshot.commit, {}


def _bind_run(
    output: Path,
    settings: InferenceSettings,
    input_path: Path,
    digest: str,
    ranks: list[list[str]],
    benchmark_version: str,
) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    path = output / "manifest.json"
    local = Path(settings.model).expanduser()
    model = str(local.resolve()) if local.is_dir() else settings.model
    identity = {
        "schema_version": 1,
        "benchmark": "foldbench",
        "benchmark_version": benchmark_version,
        "input": str(input_path),
        "input_sha256": digest,
        "model": model,
        "revision": settings.revision,
        "device": settings.device,
        "dtype": settings.dtype,
        "backend": settings.backend,
        "ranking_score": {"source": "Protenix", "missing_monomer_iptm": 0.0},
        "seeds": list(settings.seeds),
        "samples": settings.samples,
        "recycles": settings.recycles,
        "diffusion_steps": settings.diffusion_steps,
        "ranks": ranks,
    }
    with _lock(output / ".run.lock"):
        previous = _read_json(path) if path.is_file() else {}
        if previous and any(previous.get(key) != value for key, value in identity.items()):
            raise ValueError(f"Run directory is bound to different inference settings: {output}")
        checkpoint, revision, model_files = _checkpoint(model, settings.revision, previous)
        if previous:
            if previous["checkpoint_id"] != checkpoint:
                raise ValueError(f"Model changed since this run was prepared: {output}")
            return previous
        manifest = {
            **identity,
            "run_id": uuid4().hex,
            "checkpoint_id": checkpoint,
            "resolved_revision": revision,
            "model_files": model_files,
        }
        _publish(path, (manifest,))
        return manifest


def _read_rank_receipt(path: Path, *, run_id: str, rank: int) -> dict:
    receipt = _read_json(path)
    if receipt["run_id"] != run_id or receipt["rank"] != rank:
        raise ValueError(f"Rank receipt belongs to a different run or rank: {path}")
    return receipt


def run_inference(
    *,
    input_path: Path,
    output: Path,
    settings: InferenceSettings,
    benchmark_version: str = FOLDBENCH_VERSION,
    rank: int = 0,
    world_size: int = 1,
    local_rank: int = 0,
    rank_plan: Path | None = None,
    on_case: CaseCallback | None = None,
) -> None:
    """Predict one rank and optionally publish each case to a consumer when its candidate files are ready.

    The callback receives the case name and completed rows with paths relative to ``output``. It also receives
    cases with no successful predictions. A terminal rank replays its cases from the existing rank receipt.
    """
    from . import predictor

    if not 0 <= rank < world_size or local_rank < 0:
        raise ValueError(f"Invalid distributed ranks: {rank=}, {world_size=}, {local_rank=}")
    cases, digest = _read_cases(input_path := input_path.resolve(strict=True))
    ranks = _assign_ranks(cases, digest, world_size, rank_plan, settings)
    manifest = _bind_run(
        output,
        settings,
        input_path,
        digest,
        [[cases[index].name for index in group] for group in ranks],
        benchmark_version,
    )
    receipt = output / f"rank-{rank:05d}.json"
    indices = ranks[rank]
    with _lock(receipt.with_suffix(".lock")):
        if receipt.exists():
            if on_case is not None:
                terminal = _read_rank_receipt(receipt, run_id=manifest["run_id"], rank=rank)
                by_case: dict[str, list[dict]] = {cases[index].name: [] for index in indices}
                for row in terminal["predictions"]:
                    case_id = row["case_id"]
                    if case_id not in by_case:
                        raise ValueError(f"Invalid prediction case {case_id!r} in {receipt}")
                    by_case[case_id].append(row)
                for name, rows in by_case.items():
                    on_case(name, tuple(rows))
            return
        predictions = []
        failures: list[dict[str, str | int]] = []
        if indices:
            device = f"cuda:{local_rank}" if settings.device == "cuda" else settings.device
            pipeline = predictor.load_predictor(
                manifest["model"],
                revision=manifest["resolved_revision"],
                device=device,
                dtype=settings.dtype,
                backend=settings.backend,
            )
        started = perf_counter()
        for index in indices:
            case = cases[index]
            try:
                prepared = predictor.prepare_case(
                    pipeline, structure=case.structure, msa=case.msa, templates=case.templates
                )
            except Exception as error:
                failures.append({"case_id": case.name, "error": f"{type(error).__name__}: {error}"})
                if on_case is not None:
                    on_case(case.name, ())
                continue
            candidate_dir = output / "structures" / f"{index:06d}"
            candidate_dir.mkdir(parents=True, exist_ok=True)
            case_rows = []
            for seed in settings.seeds:
                try:
                    samples = predictor.predict(
                        pipeline,
                        prepared,
                        samples=settings.samples,
                        recycles=settings.recycles,
                        diffusion_steps=settings.diffusion_steps,
                        seed=seed,
                    )
                    if len(samples) != settings.samples:
                        raise ValueError(f"Expected {settings.samples} predictions, got {len(samples)}")
                    rows = []
                    for sample, prediction in enumerate(samples):
                        path = candidate_dir / f"{seed}-{sample}.cif"
                        score = predictor.write_prediction(prediction, path)
                        rows.append(
                            {
                                "case_id": case.name,
                                "seed": str(seed),
                                "sample": str(sample),
                                "prediction_path": str(path.relative_to(output)),
                                "ranking_score": score,
                            }
                        )
                except Exception as error:
                    failures.append({"case_id": case.name, "seed": seed, "error": f"{type(error).__name__}: {error}"})
                    continue
                case_rows.extend(rows)
            predictions.extend(case_rows)
            if on_case is not None:
                on_case(case.name, tuple(row.copy() for row in case_rows))
        _publish(
            receipt,
            (
                {
                    "run_id": manifest["run_id"],
                    "rank": rank,
                    "inference_seconds": perf_counter() - started,
                    "predictions": predictions,
                    "failures": failures,
                },
            ),
        )
        print(f"Rank {rank}: {len(predictions)} predictions, {len(failures)} failures in {receipt}", flush=True)


def collect_predictions(output: Path, *, allow_incomplete: bool = False, check_files: bool = True) -> tuple[Path, dict]:
    """Require all rank receipts and publish the candidate manifest. Scoring can check files at read time."""
    manifest = _read_json(output / "manifest.json")
    with _lock(output / ".run.lock"):
        rows = []
        failures = []
        seeds = [str(seed) for seed in manifest["seeds"]]
        samples = [str(sample) for sample in range(manifest["samples"])]
        for rank, names in enumerate(manifest["ranks"]):
            path = output / f"rank-{rank:05d}.json"
            if not path.is_file():
                raise ValueError(f"Inference is awaiting the rank {rank} receipt: {path}")
            receipt = _read_rank_receipt(path, run_id=manifest["run_id"], rank=rank)
            expected = {(name, seed, sample) for name in names for seed in seeds for sample in samples}
            for row in receipt["predictions"]:
                key = (row["case_id"], row["seed"], row["sample"])
                structure = (output / row["prediction_path"]).resolve()
                if (
                    key not in expected
                    or not math.isfinite(row["ranking_score"])
                    or not structure.is_relative_to(output.resolve() / "structures")
                    or (check_files and not structure.is_file())
                ):
                    raise ValueError(f"Invalid or duplicate prediction {key} in {path}")
                expected.remove(key)
                rows.append(row)
            if expected:
                failed = {(row["case_id"], str(row["seed"]) if "seed" in row else None) for row in receipt["failures"]}
                if not allow_incomplete or any(
                    (name, seed) not in failed and (name, None) not in failed for name, seed, _ in expected
                ):
                    raise ValueError(
                        f"Missing {len(expected)} predictions in {path}. Check the rank receipt for failures."
                    )
            failures.extend(receipt["failures"])

        predictions = output / "predictions.jsonl"
        _publish(output / "inference-failures.jsonl", failures)
        _publish(predictions, rows)
        return predictions, manifest
