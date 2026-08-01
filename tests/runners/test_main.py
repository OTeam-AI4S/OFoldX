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

r"""Behavior of ofoldx.runners.__main__."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from ofoldx import pipeline
from ofoldx.runners import __main__ as cli


class TestRunnerCli:
    @pytest.mark.usefixtures("local_ccd")
    def test_eval_skips_train_split(self, tmp_path: Path, artifact: Path, omit_tokens: list[str]) -> None:
        train_yaml = tmp_path / "train.yaml"
        train_yaml.write_text(
            "\n".join(
                [
                    "stack: torch",
                    "device: cpu",
                    "seed: 1016",
                    "model:",
                    "  architecture: proteinmpnn",
                    "  hidden_size: 8",
                    "  num_encoder_blocks: 1",
                    "  num_decoder_blocks: 1",
                    "  num_neighbors: 2",
                    "  dropout: 0.0",
                    "infer:",
                    "  options:",
                    f"    global_omit_tokens: {json.dumps(omit_tokens)}",
                    "optim:",
                    "  type: adamw",
                    "  lr: 1.0e-3",
                    "data:",
                    "  train:",
                    f"    source: {tmp_path / 'missing_train.safetensors'}",
                    "    sampling:",
                    f"      index: {tmp_path / 'missing_sampling.jsonl'}",
                    f"  val: {artifact}",
                    "logging:",
                    "  enabled: false",
                    "tensorboard:",
                    "  enabled: false",
                    "workspace:",
                    f"  dir: {tmp_path / 'ws'}",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        report_path = tmp_path / "eval_report.json"
        code = cli.main(
            ["eval", "-c", str(train_yaml), "--eval.metrics", "sequence_recovery", "--eval.output", str(report_path)]
        )
        assert code == 0
        val_report = json.loads(report_path.read_text(encoding="utf-8"))["splits"]["val"]
        assert val_report["n_cases"] == 1
        assert any(math.isfinite(v) for v in val_report["summary"]["objective"].values())
        assert 0.0 <= val_report["summary"]["top1"]["sequence_recovery"]["mean"] <= 1.0

    def test_offline_unranked_predictions(self, tmp_path: Path, artifact: Path, manifest, capsys) -> None:
        predictions = manifest(
            *({"case_id": artifact.stem, "sample": sample, "prediction_path": artifact.name} for sample in (0, 1))
        )
        config = tmp_path / "eval.yaml"
        config.write_text(
            json.dumps(
                {
                    "stack": "torch",
                    "device": "cpu",
                    "data": {"val": str(artifact), "infer": str(tmp_path / "unused.safetensors")},
                    "eval": {"predictions": str(predictions), "metrics": ["lddt"]},
                    "logging": {"enabled": False},
                    "workspace": {"root": str(tmp_path / "ws")},
                }
            ),
            encoding="utf-8",
        )

        assert cli.evaluate(["-c", str(config)]) == 0
        output = capsys.readouterr().out
        assert json.loads(output[output.index("{") :]) == {"val": {"lddt": None, "best_lddt": 1.0}}

    def test_metrics_require_names(self) -> None:
        with pytest.raises(ValueError, match="unsupported metric"):
            cli.evaluate(["--model.architecture", "proteinmpnn", "--eval.metrics", "l", "d", "d", "t"])

    def test_eval_requires_split(self, tmp_path: Path, artifact: Path) -> None:
        with pytest.raises(ValueError, match="requires at least one evaluation split"):
            cli.evaluate(
                [
                    "--stack",
                    "torch",
                    "--device",
                    "cpu",
                    "--model.architecture",
                    "proteinmpnn",
                    "--data.train",
                    str(artifact),
                    "--logging.enabled",
                    "false",
                    "--workspace.dir",
                    str(tmp_path / "ws"),
                ]
            )

    @pytest.mark.usefixtures("local_ccd")
    def test_composite_infer_and_eval(self, tmp_path: Path, artifact: Path, composite_repo: Path) -> None:
        cases_json = tmp_path / "cases.json"
        cases_json.write_text(
            json.dumps([{"name": "case-1", "structure": artifact.name, "msa": "unused.safetensors"}]),
            encoding="utf-8",
        )

        infer_dir = tmp_path / "infer_out"
        assert (
            cli.infer(
                [
                    "--stack",
                    "torch",
                    "--device",
                    "cpu",
                    "--infer.pipeline",
                    str(composite_repo),
                    "--infer.seeds",
                    "7,11",
                    "--infer.options.num_samples",
                    "2",
                    "--infer.options.num_sampling_steps",
                    "200",
                    "--infer.output",
                    str(infer_dir),
                    "--data.infer",
                    str(cases_json),
                    "--logging.enabled",
                    "false",
                    "--workspace.dir",
                    str(tmp_path / "ws_infer"),
                ]
            )
            == 0
        )
        rows = [json.loads(line) for line in (infer_dir / "predictions.jsonl").read_text().splitlines()]
        assert [row["seed"] for row in rows] == ["7", "7", "11", "11"]
        assert all((infer_dir / row["prediction_path"]).is_file() for row in rows)

        online_path = tmp_path / "online_eval.json"
        offline_path = tmp_path / "offline_eval.json"
        common = [
            "--stack",
            "torch",
            "--device",
            "cpu",
            "--data.val",
            str(cases_json),
            "--eval.metrics",
            "lddt,rmsd,tm_score",
            "--logging.enabled",
            "false",
        ]
        assert (
            cli.evaluate(
                [
                    *common,
                    "--infer.pipeline",
                    str(composite_repo),
                    "--infer.seeds",
                    "11",
                    "--infer.options.num_samples",
                    "2",
                    "--eval.output",
                    str(online_path),
                    "--workspace.dir",
                    str(tmp_path / "ws_online"),
                ]
            )
            == 0
        )
        assert (
            cli.evaluate(
                [
                    *common,
                    "--eval.predictions",
                    str(infer_dir),
                    "--eval.output",
                    str(offline_path),
                    "--workspace.dir",
                    str(tmp_path / "ws_offline"),
                ]
            )
            == 0
        )
        online_report = json.loads(online_path.read_text(encoding="utf-8"))
        offline_report = json.loads(offline_path.read_text(encoding="utf-8"))
        assert online_report["inference_backend"]["device"] == "cpu"
        assert "inference_backend" not in offline_report
        assert online_report["score_backend"] == offline_report["score_backend"]
        online = online_report["splits"]["val"]
        offline = offline_report["splits"]["val"]
        assert online["summary"]["top1"]["rmsd"]["mean"] > 0.1
        assert online["summary"]["best"]["rmsd"]["mean"] == pytest.approx(0.0, abs=1e-6)
        assert offline["summary"]["best"]["rmsd"]["mean"] == pytest.approx(0.0, abs=1e-3)
        assert offline["summary"]["top1"]["rmsd"]["mean"] == pytest.approx(
            online["summary"]["top1"]["rmsd"]["mean"], abs=1e-2
        )

    def test_multiple_inference_splits(self, tmp_path: Path, artifact: Path, trunk_repo: Path, manifest) -> None:
        splits = ("first", "second")
        paths = {
            split: str(manifest({"name": split, "structure": artifact.name}, name=f"{split}.jsonl")) for split in splits
        }
        destination = tmp_path / "predictions"
        config = tmp_path / "infer.yaml"
        config.write_text(
            json.dumps(
                {
                    "stack": "torch",
                    "device": "cpu",
                    "data": paths,
                    "infer_splits": splits,
                    "infer": {"pipeline": str(trunk_repo), "output": str(destination)},
                    "logging": {"enabled": False},
                    "workspace": {"root": str(tmp_path / "ws")},
                }
            ),
            encoding="utf-8",
        )

        assert cli.infer(["--config", str(config)]) == 0
        for split in splits:
            directory = destination / f"split-{split}"
            rows = [json.loads(line) for line in (directory / "predictions.jsonl").read_text().splitlines()]
            assert [row["case_id"] for row in rows] == [split]
            assert (directory / rows[0]["prediction_path"]).is_file()

    def test_train_entrypoint(self, tmp_path: Path, artifact: Path) -> None:
        assert (
            cli.main(
                [
                    "train",
                    "--stack",
                    "torch",
                    "--device",
                    "cpu",
                    "--steps",
                    "1",
                    "--model.architecture",
                    "proteinmpnn",
                    "--model.hidden_size",
                    "8",
                    "--model.num_encoder_blocks",
                    "1",
                    "--model.num_decoder_blocks",
                    "1",
                    "--model.num_neighbors",
                    "2",
                    "--optim.type",
                    "adamw",
                    "--data.train",
                    str(artifact),
                    "--ckpt.enabled",
                    "false",
                    "--logging.enabled",
                    "false",
                    "--tensorboard.enabled",
                    "false",
                    "--workspace.dir",
                    str(tmp_path / "ws_train"),
                    "--model_output",
                    str(tmp_path / "export"),
                ]
            )
            == 0
        )
        restored = pipeline("score", model=tmp_path / "export", device="cpu")
        assert restored.model.config.hidden_size == 8
