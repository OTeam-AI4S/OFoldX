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

r"""Behavior of the ofinfer command."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from safetensors.torch import save_file


def test_inference_writes_empty_rank(tmp_path: Path) -> None:
    root = tmp_path / "assets"
    release = root / "v1.0"
    release.mkdir(parents=True)
    (release / "cases.json").write_text('[{"name": "example", "structure": "example.cif"}]', encoding="utf-8")
    model = tmp_path / "model"
    model.mkdir()
    save_file({}, model / "model.safetensors")
    output = tmp_path / "run"

    subprocess.run(
        [
            sys.executable,
            "-m",
            "ofoldx.infer",
            "foldbench",
            "--model",
            str(model),
            "--output",
            str(output),
            "--device",
            "cpu",
        ],
        env={**os.environ, "OFOLDX_FOLDBENCH_ROOT": str(root), "WORLD_SIZE": "2", "RANK": "1", "LOCAL_RANK": "1"},
        check=True,
    )

    receipt = json.loads((output / "rank-00001.json").read_text(encoding="utf-8"))
    assert receipt["predictions"] == []
