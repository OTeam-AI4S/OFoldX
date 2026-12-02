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

r"""Behavior of ofoldx.bench.__main__."""

import pytest

from ofoldx.bench import FoldBench


def test_cli_scoring_device(monkeypatch, tmp_path):
    from ofoldx.bench import __main__ as cli

    calls = []

    def run(workflow, **settings):
        calls.append(settings)
        return settings["output_dir"] / "evaluation"

    monkeypatch.setattr(FoldBench, "run", run)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    code = cli.main(["run", "foldbench", "--model", "mock", "--output", str(tmp_path), "--score-device", "cpu"])
    assert code == 0
    (settings,) = calls
    assert settings["device"] == "cuda"
    assert settings["score_device"] == "cpu"


@pytest.mark.parametrize("command", ["run", "score"])
def test_cli_help(command, capsys):
    from ofoldx.bench import __main__ as cli

    with pytest.raises(SystemExit) as error:
        cli.main([command, "foldbench", "--help"])
    assert error.value.code == 0
    help_text = capsys.readouterr().out
    assert "--workers" in help_text
    assert "--scorer" not in help_text
