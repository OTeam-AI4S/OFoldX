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

r"""Behavior of ofoldx.runners.evaluate."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ofoldx.io import save_structure
from ofoldx.models.odesign import ODesignBackboneSample
from ofoldx.results import DesignCandidate, DesignResult, FoldPrediction, FoldResult, Score
from ofoldx.runners.dataset import resolve_records
from ofoldx.runners.evaluate import (
    evaluate_case_candidates,
    extract_record_candidates,
    index_saved_predictions,
    summarize_case_evaluations,
)
from ofoldx.runners.infer import InferenceRecord, PredictionCandidate, write_case_predictions
from tests.runners.pipelines import shift_structure


class TestEvaluate:
    def test_per_ligand_scores(self, ligand_complex) -> None:
        reference = ligand_complex("ACT", zinc_shift=0.0)
        predicted = ligand_complex("SMIL1", "C(=O)([O-])C", zinc_shift=2.0)
        metrics = ("ligand_rmsd", "lddt_pli", "lddt_lp")
        case = evaluate_case_candidates(
            case_index=0,
            case_id="complex",
            reference_path="reference.cif",
            reference=reference,
            candidates=[PredictionCandidate("0", "0", None, predicted)],
            metrics=metrics,
            device=torch.device("cpu"),
        )
        rows = case.to_dict()["candidates"][0]["ligands"]
        assert [(row["reference"], row["components"]) for row in rows] == [("B", ["ACT"]), ("Z", ["ZN"])]
        assert rows[0]["predicted"] == {"ligand_rmsd": "B", "lddt_pli": "B"}
        assert rows[0]["metrics"] == pytest.approx({"ligand_rmsd": 0.0, "lddt_pli": 1.0, "lddt_lp": 1.0}, abs=1e-6)
        assert rows[1]["metrics"]["ligand_rmsd"] == pytest.approx(2.0)
        for key in metrics:
            assert case.top1[key] == pytest.approx(np.mean([row["metrics"][key] for row in rows]))

    def test_candidate_ranking_and_summary(self, peptide) -> None:
        reference = peptide("ALA", "GLY", "SER", "LYS")
        record = InferenceRecord(
            index=0,
            case_id="case-1",
            structure_path="case-1.safetensors",
            results={
                7: FoldResult(
                    predictions=(
                        FoldPrediction(
                            structure=shift_structure(reference, 0.75),
                            scores={"ranking_score": Score(0.9, preferred="higher")},
                        ),
                        FoldPrediction(
                            structure=reference,
                            scores={"ranking_score": Score(0.7, preferred="higher")},
                        ),
                    )
                )
            },
        )
        candidates = extract_record_candidates(record)
        evaluated = evaluate_case_candidates(
            case_index=0,
            case_id="case-1",
            reference_path="case-1.safetensors",
            reference=reference,
            candidates=candidates,
            metrics=("lddt", "rmsd", "tm_score"),
            device=torch.device("cpu"),
        )
        flat, report = summarize_case_evaluations([evaluated], ("lddt", "rmsd", "tm_score"))
        assert flat["rmsd"] > 0.1
        assert flat["best_rmsd"] == pytest.approx(0.0, abs=1e-6)
        assert report["summary"]["best"]["lddt"]["mean"] == pytest.approx(1.0)
        assert report["summary"]["best"]["tm_score"]["mean"] == pytest.approx(1.0)

    @pytest.mark.parametrize("name", ["ranking_score", "confidence_score"])
    def test_lower_fold_score(self, peptide, tmp_path: Path, name: str) -> None:
        reference = peptide("ALA", "GLY")
        result = FoldResult(
            tuple(FoldPrediction(reference, {name: Score(v, preferred="lower")}) for v in (0.875, 0.125))
        )
        record = InferenceRecord(0, "case", "reference.cif", {7: result})
        online = extract_record_candidates(record)
        saved = write_case_predictions(record.results, case_id="case", case_index=0, output_dir=tmp_path)
        assert [item[2] for item in online] == [item.ranking_score for item in saved] == [-0.875, -0.125]
        assert result.best_by(name) is result.predictions[1]

    @pytest.mark.parametrize(
        "other",
        [
            Score(0.1),
            Score(0.1, preferred="lower"),
            Score(0.1, preferred="higher", unit="percent"),
            Score(0.1, preferred="higher", scope=frozenset({"A"})),
            Score(float("nan"), preferred="higher"),
        ],
        ids=["unspecified", "direction", "unit", "scope", "undefined"],
    )
    def test_common_score_across_seeds(self, peptide, tmp_path: Path, other: Score) -> None:
        structure = peptide("ALA", "GLY")
        record = InferenceRecord(
            0,
            "case",
            "reference.cif",
            {
                seed: FoldResult(
                    (
                        FoldPrediction(
                            structure, {"ranking_score": score, "mean_plddt": Score(plddt, preferred="higher")}
                        ),
                    )
                )
                for seed, score, plddt in ((7, Score(0.9, preferred="higher"), 95.0), (9, other, 70.0))
            },
        )
        online = extract_record_candidates(record)
        saved = write_case_predictions(record.results, case_id="case", case_index=0, output_dir=tmp_path)
        assert [row[2] for row in online] == [p.ranking_score for p in saved] == [95.0, 70.0]

    @pytest.mark.parametrize("count", [1, 2], ids=["single", "multiple"])
    def test_unranked_candidates(self, peptide, count: int) -> None:
        structure = peptide("ALA", "GLY")
        result = FoldResult(
            (
                FoldPrediction(structure),
                FoldPrediction(shift_structure(structure, 0.7), {"ranking_score": Score(0.5, preferred="higher")}),
            )[:count]
        )
        candidates = extract_record_candidates(InferenceRecord(0, "case", "reference.cif", {7: result}))
        assert [row[2] for row in candidates] == [None] * count
        report = evaluate_case_candidates(
            case_index=0,
            case_id="case",
            reference_path="reference.cif",
            reference=structure,
            candidates=candidates,
            metrics=("lddt",),
            device=torch.device("cpu"),
        )
        assert len(report.candidates) == count
        assert report.best["lddt"] == 1.0
        assert report.top1["lddt"] == (1.0 if count == 1 else None)

    def test_backbone_samples(self, peptide, tmp_path: Path) -> None:
        samples = tuple(ODesignBackboneSample(peptide(residue), {}) for residue in ("ALA", "GLY"))
        record = InferenceRecord(0, "case", "reference.cif", {7: samples})
        online = extract_record_candidates(record)
        saved = write_case_predictions(record.results, case_id="case", case_index=0, output_dir=tmp_path)
        assert [row[:3] for row in online] == [("7", "0", None), ("7", "1", None)]
        assert [(p.seed, p.sample, p.ranking_score) for p in saved] == [row[:3] for row in online]
        assert all((tmp_path / p.prediction_path).is_file() for p in saved)

    def test_design_candidate_ranking(self, peptide, tmp_path: Path) -> None:
        reference = peptide("ALA", "GLY")
        candidates = tuple(
            DesignCandidate(reference, {"count": Score(20), "designed_sequence_nll": Score(nll, preferred="lower")})
            for nll in (2.0, 0.5)
        )
        candidates[0].scores["bonus"] = Score(0.4, preferred="higher")
        result = DesignResult(candidates)
        record = InferenceRecord(0, "case", "reference.cif", {None: result})
        online = extract_record_candidates(record)
        saved = write_case_predictions(record.results, case_id="case", case_index=0, output_dir=tmp_path)
        assert [item[2] for item in online] == [item.ranking_score for item in saved] == [-2.0, -0.5]

    @pytest.mark.parametrize(
        ("order", "seeds", "expected"),
        [
            ((1, 0), (7,), [-2.0, -1.0]),
            ((1,), (7,), [None, -1.0]),
            ((1, 0), (7, 9), [None] * 4),
            (None, (7,), [None, None]),
        ],
        ids=["model-order", "selection", "seed-local", "ambiguous"],
    )
    def test_design_order(
        self,
        peptide,
        tmp_path: Path,
        order: tuple[int, ...] | None,
        seeds: tuple[int, ...],
        expected: list[float | None],
    ) -> None:
        structure = peptide("ALA", "GLY")
        candidates = tuple(
            DesignCandidate(
                structure, {"plddt": Score(plddt, preferred="higher"), "pae": Score(pae, preferred="lower")}
            )
            for plddt, pae in ((96.0, 6.0), (94.0, 4.0))
        )
        result = SimpleNamespace(candidates=candidates, ranked_indices=order)
        record = InferenceRecord(0, "case", "reference.cif", {seed: result for seed in seeds})
        online = extract_record_candidates(record)
        saved = write_case_predictions(record.results, case_id="case", case_index=0, output_dir=tmp_path)
        assert [row.ranking_score for row in online] == [item.ranking_score for item in saved] == expected
        assert [row.eligible for row in online] == [item.eligible for item in saved]

    @pytest.mark.parametrize("seeds", [(7, 9), (9, 7)], ids=["filtered-first", "selected-first"])
    def test_selection_across_seeds(self, peptide, tmp_path: Path, seeds: tuple[int, int]) -> None:
        structure = peptide("ALA", "GLY")
        results = {
            seed: SimpleNamespace(candidates=(DesignCandidate(structure),), ranked_indices=(0,) if seed == 9 else ())
            for seed in seeds
        }
        online = extract_record_candidates(InferenceRecord(0, "case", "ref.cif", results))
        saved = write_case_predictions(results, case_id="case", case_index=0, output_dir=tmp_path)
        assert [row.seed for row in online if row.eligible] == [row.seed for row in saved if row.eligible] == ["9"]
        assert all(row.ranking_score is None for row in saved)

    @pytest.mark.parametrize("order", [(), (0,)], ids=["filtered", "selected"])
    def test_single_design_selection(self, peptide, order) -> None:
        structure = peptide("ALA", "GLY")
        result = SimpleNamespace(candidates=(DesignCandidate(structure),), ranked_indices=order)
        candidates = extract_record_candidates(InferenceRecord(0, "case", "ref.cif", {7: result}))
        report = evaluate_case_candidates(
            case_index=0,
            case_id="case",
            reference_path="ref.cif",
            reference=structure,
            candidates=candidates,
            metrics=("lddt",),
            device=torch.device("cpu"),
        )
        assert report.top1["lddt"] == (1.0 if order else None)
        assert report.best["lddt"] == 1.0

    def test_saved_predictions_index(self, tmp_path: Path, peptide) -> None:
        case_path = tmp_path / "case.safetensors"
        save_structure(peptide("ALA", "GLY"), case_path)
        cases_json = tmp_path / "cases.json"
        cases_json.write_text(json.dumps([{"name": "case-1", "structure": case_path.name}]), encoding="utf-8")

        records = resolve_records(cases_json)
        manifest_path = tmp_path / "predictions.jsonl"
        manifest_path.write_text(
            json.dumps({"case_id": "unused", "prediction_path": "missing.cif"})
            + "\n"
            + json.dumps({"case_id": "case-1", "seed": "7", "sample": "0", "prediction_path": case_path.name})
            + "\n",
            encoding="utf-8",
        )
        indexed = index_saved_predictions(tmp_path, records)
        assert indexed["case-1"] == [PredictionCandidate("7", "0", None, case_path.resolve())]

    def test_prediction_directory_ids(self, tmp_path: Path) -> None:
        cases = tmp_path / "cases.json"
        cases.write_text(json.dumps([{"name": name, "structure": "shared.cif"} for name in ("a", "b", "c")]))
        for name in ("a.pdb", "b.safetensors", "shared.cif"):
            (tmp_path / name).touch()
        indexed = index_saved_predictions(tmp_path, resolve_records(cases))
        assert {name: rows[0][3].name for name, rows in indexed.items()} == {"a": "a.pdb", "b": "b.safetensors"}
