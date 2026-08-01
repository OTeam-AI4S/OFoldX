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

r"""Behavior of ofoldx.runners.infer."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ofoldx.data.molecular import AtomSite
from ofoldx.data.structure import CoordinateEvidence, replace_coordinates
from ofoldx.errors import UnsupportedError
from ofoldx.io import read_structure, save_structure, write_structure
from ofoldx.io.cif import read_cif
from ofoldx.results import FoldPrediction, FoldResult, Metric, Score
from ofoldx.runners.dataset import InferenceDataset
from ofoldx.runners.evaluate import index_saved_predictions
from ofoldx.runners.infer import (
    InferenceRecord,
    InferenceShardSampler,
    publish_inference_manifests,
    publish_json,
    resolve_infer_dtype,
    write_case_predictions,
)


class TestInfer:
    def test_shard_sampler(self) -> None:
        shards = [list(InferenceShardSampler(5, num_replicas=2, rank=rank)) for rank in range(2)]
        assert shards == [[0, 2, 4], [1, 3]]
        assert [len(InferenceShardSampler(5, num_replicas=2, rank=rank)) for rank in range(2)] == [3, 2]

    def test_resolve_dtype(self) -> None:
        assert resolve_infer_dtype(None) is None
        assert resolve_infer_dtype("bf16") is torch.bfloat16
        with pytest.raises(ValueError, match="Unsupported inference dtype"):
            resolve_infer_dtype("int8")

    def test_monomer_confidence(self, peptide, tmp_path: Path) -> None:
        monomer = FoldPrediction(
            structure=peptide("ALA"),
            scores={
                "ptm": Score(0.8, preferred="higher"),
                "has_clash": Score(1.0, preferred="lower"),
                "confidence_score": Score(0.75, preferred="higher"),
            },
        )
        saved = write_case_predictions({7: FoldResult((monomer,))}, case_id="case", case_index=0, output_dir=tmp_path)
        assert saved[0].ranking_score == 0.75

    def test_writes_plddt_b_factors(self, peptide, tmp_path: Path) -> None:
        observed = peptide("ALA", "GLY")
        n = len(observed.coordinates)
        structure = replace_coordinates(
            observed,
            np.arange(n),
            observed.coordinates,
            scope=np.ones(n, dtype=bool),
            evidence=CoordinateEvidence.PREDICTED,
        )[0]
        system = structure.system
        owner = np.repeat(np.arange(len(system.component_symbol)), np.diff(system.component_atom_ptr))
        names = system.text("atom", system.atom_symbol).tolist()
        sites = tuple(
            AtomSite(ref.instance, ref.component, name) for ref, name in zip(system.component_refs(owner), names)
        )
        plddt = np.linspace(30.0, 95.0, n, dtype=np.float32)
        prediction = FoldPrediction(
            structure=structure,
            scores={"ranking_score": Score(0.9, preferred="higher")},
            metrics={"plddt": Metric(plddt[::-1], sites[::-1])},  # the axis order is the metric's, not the structure's
        )
        saved = write_case_predictions(
            {7: FoldResult((prediction,))}, case_id="case-1", case_index=0, output_dir=tmp_path
        )
        atom_site = read_cif(tmp_path / saved[0].prediction_path).block(0).categories["atom_site"]
        assert (atom_site.floats("occupancy")[0] == 1.0).all()
        np.testing.assert_allclose(atom_site.floats("B_iso_or_equiv")[0], plddt, atol=0.005)

    @pytest.mark.usefixtures("local_ccd")
    @pytest.mark.parametrize("suffix", [".json", ".safetensors", ".cif"])
    def test_ligand_export(self, tmp_path, suffix):
        path = tmp_path / "complex.json"
        recipe = {"entities": [{"id": "A", "protein": "GA"}, {"id": "L", "smiles": "C[C@H](O)F"}]}
        path.write_text(json.dumps(recipe, indent=2))
        original = InferenceDataset(path)[0]
        if suffix == ".safetensors":
            save_structure(original.structure, path.with_suffix(suffix), definitions=original.definitions)
        elif suffix == ".cif":
            write_structure(
                original.structure, path.with_suffix(suffix), identity="assign", definitions=original.definitions
            )

        case = InferenceDataset(path.with_suffix(suffix))[0]
        result = FoldResult((FoldPrediction(case.structure),))
        saved = write_case_predictions(
            {7: result}, case_id=case.name, case_index=case.index, output_dir=tmp_path, definitions=case.definitions
        )
        restored, _ = read_structure(tmp_path / saved[0].prediction_path)

        expected = original.structure.system
        assert restored.system.stereocentre_parity.tolist() == expected.stereocentre_parity.tolist()
        assert len(restored.system.bond_order) == len(expected.bond_order)

    @pytest.mark.usefixtures("local_ccd")
    def test_missing_ligand_definition(self, tmp_path, manifest):
        recipe = manifest({"name": "ligand", "entities": [{"id": "L", "smiles": "C[C@H](O)F"}]})
        native = tmp_path / "ligand.safetensors"
        save_structure(InferenceDataset(recipe)[0].structure, native)
        case = InferenceDataset(native)[0]
        results = {7: FoldResult((FoldPrediction(case.structure),))}
        options = {
            "case_id": case.name,
            "case_index": case.index,
            "output_dir": tmp_path,
            "definitions": case.definitions,
        }
        with pytest.raises(UnsupportedError, match="write_definition_missing"):
            write_case_predictions(results, **options)

        failures = []
        assert not write_case_predictions(results, **options, failures=failures)
        assert not list(tmp_path.rglob("*.cif"))
        record = InferenceRecord(case.index, case.name, case.structure_path, {}, failures=tuple(failures))
        assert not publish_inference_manifests(tmp_path, [record]).read_text()
        failure = json.loads((tmp_path / "inference-failures.jsonl").read_text())
        assert (failure["case_id"], failure["seed"], failure["sample"]) == (case.name, 7, 0)
        assert "write_definition_missing" in failure["error"]

    @pytest.mark.usefixtures("local_ccd")
    def test_isotope_loss_manifest(self, tmp_path, manifest):
        recipe = manifest({"name": "ligand", "entities": [{"id": ["L", "M"], "smiles": "[13CH3][13CH2]O"}]})
        dataset = InferenceDataset(recipe)
        case = dataset[0]
        heavy = case.structure.system.atomic_number > 1
        atoms = np.flatnonzero(heavy)
        predicted, _ = replace_coordinates(
            case.structure, atoms, np.zeros((len(atoms), 3)), scope=heavy, evidence=CoordinateEvidence.PREDICTED
        )
        saved = write_case_predictions(
            {7: FoldResult((FoldPrediction(predicted),))},
            case_id=case.name,
            case_index=case.index,
            output_dir=tmp_path,
            definitions=case.definitions,
        )
        record = InferenceRecord(case.index, case.name, case.structure_path, {}, predictions=tuple(saved))
        path = publish_inference_manifests(tmp_path, [record])
        losses = json.loads(path.read_text())["write_losses"]
        assert {"family": "isotope", "item": "_atom_site.type_symbol", "count": 4} in losses
        assert {"family": "component_definition", "item": "_chem_comp_atom", "count": 2} in losses
        candidate = index_saved_predictions(path, dataset.records)[case.name][0]
        restored, _ = read_structure(candidate[3])
        assert len(restored.system.bond_order) == len(predicted.system.bond_order)

    def test_write_and_publish_manifests(self, peptide, tmp_path: Path) -> None:
        result = FoldResult(
            predictions=(
                FoldPrediction(peptide("ALA"), scores={"ranking_score": Score(0.9, preferred="higher")}),
                FoldPrediction(peptide("ALA"), scores={"ptm": Score(float("nan"), preferred="higher")}),
            )
        )
        saved = write_case_predictions({7: result}, case_id="case-1", case_index=0, output_dir=tmp_path)
        record = InferenceRecord(
            index=0,
            case_id="case-1",
            structure_path="case.safetensors",
            results={},
            predictions=tuple(saved),
        )
        predictions_path = publish_inference_manifests(tmp_path, [record])
        rows = [json.loads(line) for line in predictions_path.read_text(encoding="utf-8").splitlines()]
        failure_rows = [json.loads(line) for line in (tmp_path / "inference-failures.jsonl").read_text().splitlines()]
        assert [row["sample"] for row in rows] == ["0", "1"]
        assert all("ranking_score" not in row and (tmp_path / row["prediction_path"]).is_file() for row in rows)
        assert not failure_rows

    def test_publish_json(self, tmp_path: Path) -> None:
        path = tmp_path / "report.json"
        publish_json(path, {"ok": True})
        assert json.loads(path.read_text(encoding="utf-8")) == {"ok": True}

    def test_custom_design_result(self, peptide, tmp_path: Path) -> None:
        class ChosenCandidate:
            def __init__(self, structure, scores) -> None:
                self._structure = structure
                self.scores = scores

            @property
            def chosen_structure(self):
                return self._structure

        class CustomDesignResult:
            ranking_score_names = ("quality",)

            def __init__(self, candidates) -> None:
                self.candidates = candidates

        candidates = (
            SimpleNamespace(structure=peptide("ALA"), scores={"quality": Score(0.25, preferred="higher")}),
            SimpleNamespace(target=peptide("GLY"), scores={"quality": Score(0.75, preferred="higher")}),
            ChosenCandidate(peptide("SER"), {"quality": Score(0.5, preferred="higher")}),
        )
        for candidate in candidates:
            candidate.scores["bonus"] = Score(1.0, preferred="higher")
        saved = write_case_predictions(
            {7: CustomDesignResult(candidates)}, case_id="case", case_index=0, output_dir=tmp_path
        )
        assert [(item.seed, item.sample, item.ranking_score) for item in saved] == [
            ("7", "0", 0.25),
            ("7", "1", 0.75),
            ("7", "2", 0.5),
        ]
        assert all((tmp_path / item.prediction_path).is_file() for item in saved)

    def test_unsupported_result(self, peptide, tmp_path: Path) -> None:
        assert write_case_predictions({}, case_id="case", case_index=0, output_dir=tmp_path) == []
        assert write_case_predictions({7: FoldResult(())}, case_id="case", case_index=0, output_dir=tmp_path) == []

        options = {"case_id": "case", "case_index": 0, "output_dir": tmp_path}
        with pytest.raises(ValueError, match="Unsupported inference result.*object"):
            write_case_predictions({7: object()}, **options)
        with pytest.raises(ValueError, match="Unsupported inference result"):
            write_case_predictions(
                {7: SimpleNamespace(candidates=(SimpleNamespace(context=peptide("ALA")),))}, **options
            )

        failures = []
        assert write_case_predictions({7: object()}, failures=failures, **options) == []
        assert len(failures) == 1
        assert (failures[0].case_id, failures[0].seed) == ("case", 7)
        assert "Unsupported inference result type object" in failures[0].error
        assert not list(tmp_path.rglob("*.cif"))

        failures = []
        saved = write_case_predictions(
            {7: FoldResult((FoldPrediction(peptide("ALA")),)), 9: object()}, failures=failures, **options
        )
        assert [(item.seed, item.sample) for item in saved] == [("7", "0")]
        assert len(failures) == 1 and failures[0].seed == 9
