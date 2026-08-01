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

import pytest
import torch

from ofoldx.results import FoldPrediction, FoldResult, Score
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

    def test_monomer_ranking(self, peptide, tmp_path: Path) -> None:
        monomer = FoldPrediction(
            structure=peptide("ALA"),
            scores={"ptm": Score(0.8, preferred="higher"), "has_clash": Score(1.0, preferred="lower")},
        )
        saved = write_case_predictions({7: FoldResult((monomer,))}, case_id="case", case_index=0, output_dir=tmp_path)
        assert saved[0].ranking_score == pytest.approx(0.16 - 100.0)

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
