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

import numpy as np
import pytest
import torch

from ofoldx.data.structure import CoordinateEvidence, replace_coordinates
from ofoldx.io import save_structure
from ofoldx.results import DesignCandidate, DesignResult, FoldPrediction, FoldResult, Score
from ofoldx.runners.dataset import InferenceDataset
from ofoldx.runners.evaluate import (
    evaluate_case_candidates,
    extract_record_candidates,
    index_saved_predictions,
    load_evaluation_case,
    resolve_evaluation_specs,
    score_structure_pair,
    summarize_case_evaluations,
)
from ofoldx.runners.infer import InferenceRecord, write_case_predictions
from tests.runners.conftest import shift_structure


class TestScoreStructurePair:
    def test_complex_and_ligand(self, peptide) -> None:
        base = peptide("ALA", "GLY", "SER", "LYS", copies=2, ligands=("ACT",))
        sys = base.system
        coords = base.coordinates.copy()
        a_start, a_stop = sys.component_atom_ptr[sys.instance_component_ptr[:2]]
        b_start, b_stop = sys.component_atom_ptr[sys.instance_component_ptr[1:3]]
        c_start, c_stop = sys.component_atom_ptr[sys.instance_component_ptr[2:4]]
        coords[b_start:b_stop] = coords[a_start:a_stop] + np.array([0.0, 3.8, 0.0])
        coords[c_start:c_stop] = coords[c_start:c_stop] - coords[c_start] + coords[a_start] + np.array([2.0, 0.0, 2.2])
        reference, _ = replace_coordinates(
            base,
            np.arange(len(coords)),
            coords,
            scope=base.coordinate_mask,
            evidence=CoordinateEvidence.OBSERVED,
        )

        metrics = (
            "lddt",
            "lddt_anchor",
            "lddt_ca",
            "rmsd",
            "rmsd_anchor",
            "rmsd_ca",
            "tm_score",
            "gdt_ts",
            "interchain_lddt",
            "dockq",
            "fnat",
            "clash_count",
            "ligand_rmsd",
            "lddt_pli",
            "lddt_lp",
            "sequence_recovery",
        )
        identical = score_structure_pair(reference, reference, metrics)
        for zero_metric in ("rmsd", "rmsd_anchor", "rmsd_ca", "clash_count", "ligand_rmsd"):
            assert identical[zero_metric] == pytest.approx(0.0, abs=1e-6)
        for unit_metric in set(metrics) - {"rmsd", "rmsd_anchor", "rmsd_ca", "clash_count", "ligand_rmsd"}:
            assert identical[unit_metric] == pytest.approx(1.0)

        degraded = score_structure_pair(shift_structure(reference, 0.6), reference, metrics)
        assert 0.0 < degraded["rmsd"] < 2.0
        assert degraded["lddt"] < 1.0
        assert degraded["ligand_rmsd"] > 0.0


class TestEvaluate:
    @pytest.mark.parametrize("manifest", [False, True], ids=["directory", "jsonl"])
    def test_unique_case_names(self, tmp_path: Path, peptide, manifest: bool) -> None:
        paths = []
        structure = peptide("ALA", "GLY")
        for index, stem in enumerate(("sample_2", "sample", "sample")):
            path = tmp_path / str(index) / f"{stem}.safetensors"
            path.parent.mkdir()
            save_structure(structure, path)
            paths.append(path)
        source = tmp_path
        if manifest:
            source = tmp_path / "cases.jsonl"
            source.write_text("".join(f"{path}\n" for path in paths), encoding="utf-8")

        case_names = [case.name for case in InferenceDataset(source)]
        assert len(set(case_names)) == len(paths)
        assert [spec.name for spec in resolve_evaluation_specs(source)] == case_names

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
        saved, _ = write_case_predictions(
            result, case_id="case", case_index=0, output_dir=tmp_path, allow_incomplete=False, seed=7
        )
        assert [item[2] for item in online] == [item.ranking_score for item in saved] == [-0.875, -0.125]
        assert result.best_by(name) is result.predictions[1]

    def test_design_candidate_ranking(self, peptide, tmp_path: Path) -> None:
        reference = peptide("ALA", "GLY")
        candidates = tuple(
            DesignCandidate(reference, {"count": Score(20), "designed_sequence_nll": Score(nll, preferred="lower")})
            for nll in (2.0, 0.5)
        )
        result = DesignResult(candidates)
        record = InferenceRecord(0, "case", "reference.cif", {None: result})
        online = extract_record_candidates(record)
        saved, _ = write_case_predictions(
            result, case_id="case", case_index=0, output_dir=tmp_path, allow_incomplete=False, seed=None
        )
        assert [item[2] for item in online] == [item.ranking_score for item in saved] == [-2.0, -0.5]

    def test_saved_predictions_index(self, tmp_path: Path, peptide) -> None:
        case_path = tmp_path / "case.safetensors"
        save_structure(peptide("ALA", "GLY"), case_path)
        cases_json = tmp_path / "cases.json"
        cases_json.write_text(json.dumps([{"name": "case-1", "structure": case_path.name}]), encoding="utf-8")

        specs = resolve_evaluation_specs(cases_json)
        case, reference = load_evaluation_case(specs[0])
        assert case is not None and case.name == "case-1"
        assert reference.digest() == case.structure.digest()

        manifest_path = tmp_path / "predictions.jsonl"
        manifest_path.write_text(
            json.dumps({"case_id": "case-1", "seed": "7", "sample": "0", "prediction_path": case_path.name}) + "\n",
            encoding="utf-8",
        )
        indexed = index_saved_predictions(tmp_path, specs)
        assert indexed["case-1"] == [("7", "0", None, case_path.resolve())]
