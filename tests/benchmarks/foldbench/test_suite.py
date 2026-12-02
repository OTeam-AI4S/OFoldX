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

r"""Behavior of ofoldx.benchmarks.foldbench.suite."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ofoldx.benchmarks import FoldBench
from ofoldx.benchmarks.foldbench import load_targets, score_foldbench
from ofoldx.data.structure import CoordinateEvidence, Structure, replace_coordinates
from ofoldx.io import write_structure
from ofoldx.pipelines import PIPELINES
from ofoldx.results import FoldPrediction, FoldResult, Score
from tests.conftest import RepositoryModel, RepositoryModelPipeline, RepositoryProcessor


class IdentityFoldPipeline(RepositoryModelPipeline):
    r"""Lightweight folding pipeline saved as a real OFoldX repository for FoldBench workflow tests."""

    @property
    def supports_msa(self) -> bool:
        return True

    @property
    def supports_sampling_steps(self) -> bool:
        return True

    def fold(
        self,
        structure: Structure,
        *,
        msa=None,
        num_samples: int = 1,
        num_recycles: int = 1,
        num_sampling_steps: int = 1,
        seed: int = 0,
    ) -> FoldResult:
        del msa, num_recycles, num_sampling_steps
        predictions = tuple(
            FoldPrediction(
                structure=structure,
                scores={"ranking_score": Score(0.2 + 0.1 * sample + seed / 100_000, preferred="higher")},
            )
            for sample in range(num_samples)
        )
        return FoldResult(predictions=predictions)


@pytest.fixture
def foldbench_release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, peptide, library, ccd_artifact: Path):
    if "test_identity_fold" not in PIPELINES:
        PIPELINES.register("test_identity_fold", pipeline=IdentityFoldPipeline)

    root = tmp_path / "foldbench"
    assets = root / "v1.0"
    references = assets / "references"
    targets = assets / "targets"
    references.mkdir(parents=True)
    targets.mkdir()
    monkeypatch.setenv("OFOLDX_FOLDBENCH_ROOT", str(root))
    monkeypatch.setenv("OFOLDX_CCD_ARTIFACT", str(ccd_artifact))

    (targets / "monomer_protein.csv").write_text("pdb_id,chain_id\ncase-b,A\ncase-a,A\n", encoding="utf-8")
    (assets / "suite.json").write_text(
        json.dumps({"targets_dir": "targets", "reference_root": "references", "target_types": ["monomer_protein"]}),
        encoding="utf-8",
    )
    cases = ("case-a", "case-b")
    (assets / "cases.json").write_text(
        json.dumps([{"name": case_id, "structure": f"references/{case_id}.cif"} for case_id in cases]),
        encoding="utf-8",
    )

    template = peptide("ALA", "GLY", "ALA", "GLY")
    system = template.system
    ca = np.flatnonzero(system.text("atom", system.atom_symbol) == "CA")
    coordinates = np.array([[0.0, 0.0, 0.0], [3.8, 0.0, 0.0], [1.5, 4.2, 0.0], [0.0, 1.5, 5.0]])
    structure, _ = replace_coordinates(
        template,
        ca,
        coordinates,
        scope=np.ones(len(system.atom_symbol), dtype=bool),
        evidence=CoordinateEvidence.OBSERVED,
    )
    for case_id in cases:
        write_structure(structure, references / f"{case_id}.cif", identity="assign", library=library)

    model_dir = tmp_path / "model"
    IdentityFoldPipeline(model=RepositoryModel(), processor=RepositoryProcessor()).save(model_dir)
    return SimpleNamespace(benchmark=FoldBench(), model=model_dir, assets=assets, run_dir=tmp_path / "run")


class TestFoldBenchWorkflow:
    def test_online_matches_offline(self, foldbench_release) -> None:
        settings = {"model": foldbench_release.model, "output_dir": foldbench_release.run_dir, "device": "cpu"}
        online_dir = foldbench_release.benchmark.run(**settings, score_device="cpu")
        online = json.loads((online_dir / "report.json").read_text(encoding="utf-8"))
        assert online["protocol"] == "ofoldx"
        assert online.pop("evaluation_mode") == "online"
        assert online["scored_targets"] == 2

        predictions = foldbench_release.benchmark.predict(**settings)
        assert predictions == foldbench_release.run_dir / "predictions.jsonl"
        offline_dir = foldbench_release.benchmark.evaluate(foldbench_release.run_dir, device="cpu")
        offline = json.loads((offline_dir / "report.json").read_text(encoding="utf-8"))
        assert offline.pop("evaluation_mode") == "offline"

        for report in (online, offline):
            del report["elapsed_seconds"], report["structure_read_seconds"]
        assert online == offline

    def test_incompatible_sample_budget(self, foldbench_release, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(IdentityFoldPipeline, "prediction_count", lambda self, num_samples: 2 * num_samples)
        with pytest.raises(ValueError, match=r"FoldBench requires \d+ predictions per seed"):
            foldbench_release.benchmark.predict(
                model=foldbench_release.model, output_dir=foldbench_release.run_dir, device="cpu"
            )
        assert not (foldbench_release.run_dir / "predictions.jsonl").exists()

    def test_inference_settings(self, foldbench_release) -> None:
        predictions = foldbench_release.benchmark.predict(
            model=foldbench_release.model,
            output_dir=foldbench_release.run_dir,
            device="cpu",
            precision="bf16",
            backend="eager",
        )
        settings = json.loads((predictions.parent / "manifest.json").read_text(encoding="utf-8"))
        assert settings["revision"] is None
        assert settings["precision"] == "bf16" and settings["backend"] == "eager"

    def test_manifest_ranking(self, foldbench_release) -> None:
        predictions = foldbench_release.benchmark.predict(
            model=foldbench_release.model,
            output_dir=foldbench_release.run_dir,
            device="cpu",
        )
        rows = [json.loads(line) for line in predictions.read_text(encoding="utf-8").splitlines()]
        promoted = min(rows, key=lambda row: row["ranking_score"])
        rows.remove(promoted)
        rows.append(promoted)
        promoted["ranking_score"] = max(row["ranking_score"] for row in rows) + 1.0
        predictions.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

        output = foldbench_release.benchmark.evaluate(predictions, device="cpu")
        report = json.loads((output / "report.json").read_text(encoding="utf-8"))
        targets = {row["case_id"]: row for row in report["targets"]}
        top1 = targets[promoted["case_id"]]["top1"]
        assert (top1["seed"], top1["sample"]) == (str(promoted["seed"]), str(promoted["sample"]))


class TestScoreFoldBench:
    def test_target_table_loading(self, foldbench_release) -> None:
        loaded = load_targets(foldbench_release.assets / "targets", ("monomer_protein",))
        assert list(loaded) == ["case-b", "case-a"]

    def test_incomplete_candidates(self, foldbench_release, tmp_path: Path) -> None:
        manifest = tmp_path / "partial.jsonl"
        ref = foldbench_release.assets / "references" / "case-a.cif"
        manifest.write_text(
            json.dumps(
                {
                    "case_id": "case-a",
                    "seed": 42,
                    "sample": 0,
                    "prediction_path": str(ref),
                    "ranking_score": 0.9,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        report = score_foldbench(
            predictions=manifest,
            suite=foldbench_release.assets / "suite.json",
            output=tmp_path / "eval",
            device="cpu",
            samples=1,
            seeds=(42,),
            allow_incomplete=True,
        )
        summary = json.loads((report / "report.json").read_text(encoding="utf-8"))
        assert summary["scored_targets"] == 1
        assert len(summary["targets"]) == 2
