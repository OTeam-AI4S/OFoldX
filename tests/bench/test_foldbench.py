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

r"""Behavior of ofoldx.bench.foldbench."""

from __future__ import annotations

import hashlib
import json
from shutil import copyfile
from types import SimpleNamespace

import numpy as np
import pytest

import ofoldx.bench as bench
from ofoldx.bench import FoldBench
from ofoldx.bench.workflow import InferenceSettings, collect_predictions, run_inference
from ofoldx.data.structure import CoordinateEvidence, replace_coordinates
from ofoldx.io import write_structure

_SCORE = 0.7825123456789012


def _write_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def _read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def benchmark(tmp_path, monkeypatch):
    model = tmp_path / "model"
    model.mkdir()
    (model / "model.safetensors").write_bytes(b"test weights")
    input_path = tmp_path / "cases.json"
    _write_json(
        input_path,
        [
            {"name": "case-a", "structure": "a.cif", "msa": "msa.safetensors"},
            {"name": "case-b", "structure": "b.cif", "templates": "templates.safetensors"},
            {"name": "case-c", "structure": "c.cif"},
        ],
    )
    actions = []

    def fake_load(model_path, *, revision, device, dtype, backend):
        assert model_path == str(model)
        assert revision is None
        assert dtype == "bfloat16"
        assert backend is None
        return device

    def fake_prepare(device, *, structure, msa, templates):
        actions.append((device, structure.name, msa, templates))
        return structure

    def fake_predict(device, case, *, seed, samples, recycles, diffusion_steps):
        assert (recycles, diffusion_steps) == (10, 200)
        assert device.startswith("cuda:")
        return [(case.name, seed, index) for index in range(samples)]

    def fake_write(prediction, path):
        _write_json(path, prediction)
        return _SCORE

    adapter = SimpleNamespace(
        load_predictor=fake_load,
        prepare_case=fake_prepare,
        predict=fake_predict,
        write_prediction=fake_write,
    )
    monkeypatch.setattr(bench, "predictor", adapter, raising=False)
    settings = InferenceSettings(model=str(model), seeds=(1016, 1013), samples=2)
    return SimpleNamespace(
        input_path=input_path,
        output=tmp_path / "run",
        settings=settings,
        adapter=adapter,
        actions=actions,
    )


def _rank_plan(input_path):
    return {
        "schema_version": 1,
        "world_size": 2,
        "input_json_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "case_names": ["case-a", "case-b", "case-c"],
        "rank_indices": [[1], [2, 0]],
        "seeds": [1016, 1013],
        "samples_per_seed": 2,
    }


def test_two_ranks_export_each_case_seed_and_sample_once(benchmark, tmp_path):
    input_path, output, settings = benchmark.input_path, benchmark.output, benchmark.settings
    plan = tmp_path / "plan.json"
    _write_json(plan, _rank_plan(input_path))

    for rank in (1, 0, 1):
        run_inference(
            input_path=input_path,
            output=output,
            settings=settings,
            rank=rank,
            local_rank=rank,
            world_size=2,
            rank_plan=plan,
        )

    assert benchmark.actions == [
        ("cuda:1", "c.cif", None, None),
        ("cuda:1", "a.cif", tmp_path / "msa.safetensors", None),
        ("cuda:0", "b.cif", None, tmp_path / "templates.safetensors"),
    ]
    predictions, manifest = collect_predictions(output)
    assert manifest["ranks"] == [["case-b"], ["case-c", "case-a"]]
    rows = _read_rows(predictions)
    assert [(row["case_id"], row["seed"], row["sample"]) for row in rows] == [
        (case, str(seed), str(sample))
        for case in ("case-b", "case-c", "case-a")
        for seed in settings.seeds
        for sample in range(settings.samples)
    ]
    assert len({row["prediction_path"] for row in rows}) == len(rows)
    for row in rows:
        assert row["ranking_score"] == _SCORE
        assert (output / row["prediction_path"]).is_file()


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"input_json_sha256": "stale"}, "does not match the input"),
        ({"rank_indices": [[0], [0, 2]]}, "every input case exactly once"),
    ],
)
def test_invalid_rank_plan_stops_before_loading(benchmark, tmp_path, changes, message):
    plan = tmp_path / "plan.json"
    _write_json(plan, _rank_plan(benchmark.input_path) | changes)
    with pytest.raises(ValueError, match=message):
        run_inference(
            input_path=benchmark.input_path,
            output=benchmark.output,
            settings=benchmark.settings,
            world_size=2,
            rank_plan=plan,
        )
    assert not benchmark.actions


def test_rejects_duplicate_case_names(benchmark):
    rows = json.loads(benchmark.input_path.read_text(encoding="utf-8"))
    rows[1]["name"] = rows[0]["name"]
    _write_json(benchmark.input_path, rows)
    with pytest.raises(ValueError, match="unique nonempty name"):
        run_inference(input_path=benchmark.input_path, output=benchmark.output, settings=benchmark.settings)
    assert not benchmark.actions


def test_only_terminal_failures_can_be_scored_as_incomplete(benchmark, monkeypatch):
    input_path, output, settings = benchmark.input_path, benchmark.output, benchmark.settings
    predict = benchmark.adapter.predict

    def fail_one_seed(device, case, *, seed, **options):
        if case.name == "b.cif" and seed == 1016:
            raise RuntimeError("inference failed")
        return predict(device, case, seed=seed, **options)

    monkeypatch.setattr(benchmark.adapter, "predict", fail_one_seed)
    run_inference(input_path=input_path, output=output, settings=settings, rank=0, world_size=2)
    with pytest.raises(ValueError, match="rank 1"):
        collect_predictions(output, allow_incomplete=True)

    run_inference(input_path=input_path, output=output, settings=settings, rank=1, world_size=2)
    with pytest.raises(ValueError, match="Missing 2 predictions"):
        collect_predictions(output)
    path, _ = collect_predictions(output, allow_incomplete=True)
    assert len(_read_rows(path)) == 10
    assert _read_rows(output / "inference-failures.jsonl") == [
        {"case_id": "case-b", "seed": 1016, "error": "RuntimeError: inference failed"},
    ]


def test_case_callback_publishes_before_terminal_receipt_and_replays(benchmark, monkeypatch):
    output = benchmark.output
    options = {"input_path": benchmark.input_path, "output": output, "settings": benchmark.settings}
    prepare, predict = benchmark.adapter.prepare_case, benchmark.adapter.predict

    def fail_one_case(device, **inputs):
        structure = prepare(device, **inputs)
        if structure.name == "c.cif":
            raise RuntimeError("case failed")
        return structure

    def fail_one_seed(device, case, *, seed, **options):
        if case.name == "b.cif" and seed == 1016:
            raise RuntimeError("seed failed")
        return predict(device, case, seed=seed, **options)

    monkeypatch.setattr(benchmark.adapter, "prepare_case", fail_one_case)
    monkeypatch.setattr(benchmark.adapter, "predict", fail_one_seed)
    received = []

    def on_case(case, rows):
        assert not (output / "rank-00000.json").exists()
        assert len(benchmark.actions) == len(received) + 1
        assert all((output / row["prediction_path"]).is_file() for row in rows)
        received.append((case, tuple(row.copy() for row in rows)))
        if rows:
            rows[0]["ranking_score"] = -1

    run_inference(**options, on_case=on_case)
    assert [(name, len(rows)) for name, rows in received] == [("case-a", 4), ("case-b", 2), ("case-c", 0)]

    replayed = []
    run_inference(**options, on_case=lambda case, rows: replayed.append((case, rows)))
    assert replayed == received
    assert len(benchmark.actions) == 3
    predictions, _ = collect_predictions(output, allow_incomplete=True)
    assert _read_rows(predictions) == [row for _, rows in received for row in rows]


def test_deferred_candidate_check(benchmark):
    run_inference(input_path=benchmark.input_path, output=benchmark.output, settings=benchmark.settings)
    predictions, _ = collect_predictions(benchmark.output)
    rows = _read_rows(predictions)
    (benchmark.output / rows[0]["prediction_path"]).unlink()

    with pytest.raises(ValueError, match="Invalid or duplicate prediction"):
        collect_predictions(benchmark.output, allow_incomplete=True)
    deferred, _ = collect_predictions(benchmark.output, allow_incomplete=True, check_files=False)
    assert _read_rows(deferred) == rows


@pytest.fixture
def release(tmp_path, monkeypatch):
    root = tmp_path / "foldbench"
    assets = root / "v1.0"
    assets.mkdir(parents=True)
    monkeypatch.setenv("OFOLDX_FOLDBENCH_ROOT", str(root))
    return assets


@pytest.fixture
def scoring_release(release, monkeypatch, peptide, library, ccd_artifact, tmp_path):
    monkeypatch.setenv("OFOLDX_CCD_ARTIFACT", str(ccd_artifact))
    references = release / "references"
    references.mkdir()
    targets = release / "targets"
    targets.mkdir()
    (targets / "monomer_protein.csv").write_text("pdb_id,chain_id\ncase-b,A\ncase-a,A\n", encoding="utf-8")
    (release / "suite.json").write_text(
        json.dumps({"targets_dir": "targets", "reference_root": "references", "target_types": ["monomer_protein"]}),
        encoding="utf-8",
    )
    cases = ["case-a", "case-b"]
    (release / "cases.json").write_text(
        json.dumps([{"name": case_id, "structure": f"references/{case_id}.cif"} for case_id in cases]),
        encoding="utf-8",
    )

    template = peptide("ALA", "GLY", "ALA", "GLY")
    system = template.system
    ca = np.flatnonzero(system.text("atom", system.atom_symbol) == "CA")
    coordinates = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [1.0, 4.0, 0.0], [0.0, 1.0, 5.0]])
    structure, _ = replace_coordinates(
        template,
        ca,
        coordinates,
        scope=np.ones(len(system.atom_symbol), dtype=bool),
        evidence=CoordinateEvidence.OBSERVED,
    )
    for case_id in cases:
        write_structure(structure, references / f"{case_id}.cif", identity="assign", library=library)

    model = tmp_path / "model"
    model.mkdir()
    (model / "model.safetensors").write_bytes(b"test weights")
    loads = []

    def load(model_path, **options):
        loads.append((model_path, options))
        return object()

    def prepare(predictor, *, structure, msa, templates):
        return structure

    def predict(predictor, case, *, seed, samples, recycles, diffusion_steps):
        return [(case, seed, sample) for sample in range(samples)]

    def write_prediction(prediction, path):
        case, seed, sample = prediction
        copyfile(case, path)
        return 0.2 + 0.1 * sample + seed / 100_000

    adapter = SimpleNamespace(
        load_predictor=load, prepare_case=prepare, predict=predict, write_prediction=write_prediction
    )
    monkeypatch.setattr(bench, "predictor", adapter, raising=False)
    return SimpleNamespace(workflow=FoldBench(), model=model, adapter=adapter, loads=loads, run=tmp_path / "run")


def test_run_matches_separate_evaluation(scoring_release):
    fixture = scoring_release
    settings = {"model": fixture.model, "output_dir": fixture.run, "device": "cuda"}
    output = fixture.workflow.run(**settings, score_device="cpu")
    assert output == fixture.run / "evaluation"
    online = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert online["protocol"] == "ofoldx-fixed-mapping-v1"
    assert online.pop("evaluation_mode") == "online"
    assert online["device"] == "cpu"
    assert [target["case_id"] for target in online["targets"]] == ["case-b", "case-a"]
    assert online["input_candidates"] == 50
    assert online["scored_targets"] == 2

    predictions = fixture.workflow.predict(**settings)
    assert predictions == fixture.run / "predictions.jsonl"
    assert len(_read_rows(predictions)) == 50
    assert fixture.loads == [
        (str(fixture.model), {"revision": None, "device": "cuda:0", "dtype": "bfloat16", "backend": None})
    ]
    output = fixture.workflow.evaluate(predictions, device="cpu")
    assert output == fixture.run / "evaluation"
    offline = json.loads((output / "report.json").read_text(encoding="utf-8"))
    for report in (online, offline):
        del report["elapsed_seconds"], report["structure_read_seconds"]
    assert online == offline


def test_run_with_unreadable_candidate(scoring_release):
    fixture = scoring_release
    settings = {"model": fixture.model, "output_dir": fixture.run, "device": "cpu"}
    predictions = fixture.workflow.predict(**settings)
    rows = [json.loads(line) for line in predictions.read_text(encoding="utf-8").splitlines()]
    top1 = max((row for row in rows if row["case_id"] == "case-a"), key=lambda row: row["ranking_score"])
    (fixture.run / top1["prediction_path"]).unlink()
    with pytest.raises(ValueError, match="Invalid or duplicate prediction"):
        fixture.workflow.run(**settings)
    assert not (fixture.run / "evaluation" / "report.json").exists()

    output = fixture.workflow.run(**settings, allow_incomplete=True)
    assert output == fixture.run / "evaluation"
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert report["unreadable_candidates"] == 1
    assert report["missing_candidates"] == 0
    assert report["case_status"] == {"ok": 1, "partial": 1}
    target = next(row for row in report["targets"] if row["case_id"] == "case-a")
    assert target["top1"] is None
    assert target["best"]["lddt"] is not None
    assert len(fixture.loads) == 1


def test_run_reports_inference_failures(scoring_release, monkeypatch):
    fixture = scoring_release
    prepare = fixture.adapter.prepare_case
    predict = fixture.adapter.predict

    def fail_case(predictor, *, structure, msa, templates):
        if structure.stem == "case-b":
            raise RuntimeError("cannot prepare case")
        return prepare(predictor, structure=structure, msa=msa, templates=templates)

    def fail_seed(predictor, case, *, seed, **options):
        if seed == 42:
            raise RuntimeError("cannot predict seed")
        return predict(predictor, case, seed=seed, **options)

    monkeypatch.setattr(fixture.adapter, "prepare_case", fail_case)
    monkeypatch.setattr(fixture.adapter, "predict", fail_seed)
    output = fixture.workflow.run(model=fixture.model, output_dir=fixture.run, device="cpu", allow_incomplete=True)
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert report["input_candidates"] == 20
    assert report["missing_candidates"] == 30
    assert report["unreadable_candidates"] == 0
    assert report["case_status_by_id"] == {"case-b": "no_predictions", "case-a": "partial"}
    assert report["scored_targets"] == 1
    failures = (fixture.run / "inference-failures.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in failures] == [
        {"case_id": "case-a", "seed": 42, "error": "RuntimeError: cannot predict seed"},
        {"case_id": "case-b", "error": "RuntimeError: cannot prepare case"},
    ]


def test_run_requires_ccd(scoring_release, monkeypatch, tmp_path):
    fixture = scoring_release
    monkeypatch.setenv("OFOLDX_CCD_ARTIFACT", str(tmp_path / "missing-components.safetensors"))
    with pytest.raises(FileNotFoundError, match="missing-components.safetensors"):
        fixture.workflow.run(model=fixture.model, output_dir=fixture.run, device="cpu", allow_incomplete=True)

    assert (fixture.run / "predictions.jsonl").is_file()
    assert not (fixture.run / "evaluation" / "report.json").exists()


def test_foldbench_rejects_unknown_version(release):
    with pytest.raises(ValueError, match="v9.9"):
        FoldBench(version="v9.9")
