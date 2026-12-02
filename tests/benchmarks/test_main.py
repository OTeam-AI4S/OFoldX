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

r"""Behavior of ofoldx.benchmarks.__main__."""

from __future__ import annotations

from pathlib import Path

import pytest

from ofoldx.benchmarks import FoldBench
from ofoldx.benchmarks import __main__ as cli


class TestBenchmarkCli:
    def test_score_device(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        calls: list[dict] = []

        def run(workflow, **settings):
            del workflow
            calls.append(settings)
            return settings["output_dir"] / "evaluation"

        monkeypatch.setattr(FoldBench, "run", run)
        monkeypatch.delenv("WORLD_SIZE", raising=False)
        code = cli.main(["run", "foldbench", "--model", "mock", "--output", str(tmp_path), "--score-device", "cpu"])
        assert code == 0
        assert calls[0]["device"] == "cuda"
        assert calls[0]["score_device"] == "cpu"

    def test_predict_phase(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        calls: list[dict] = []

        def predict(workflow, **settings):
            del workflow
            calls.append(settings)
            return settings["output_dir"] / "predictions.jsonl"

        monkeypatch.setattr(FoldBench, "predict", predict)
        code = cli.main(
            [
                "predict",
                "foldbench",
                "--model",
                "mock",
                "--output",
                str(tmp_path),
                "--device",
                "cpu",
                "--precision",
                "bf16",
            ]
        )
        assert code == 0
        assert calls[0]["device"] == "cpu"
        assert calls[0]["precision"] == "bf16"

    @pytest.mark.parametrize("command", ["run", "score"])
    def test_help_flags(self, command: str, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as error:
            cli.main([command, "foldbench", "--help"])
        assert error.value.code == 0
        assert "--workers" in capsys.readouterr().out
