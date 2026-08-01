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

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def run_example(ccd_artifact):
    root = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = os.pathsep.join((str(root), pythonpath)) if pythonpath else str(root)
    env["OFOLDX_CCD_ARTIFACT"] = str(ccd_artifact)
    env["CUDA_VISIBLE_DEVICES"] = ""

    def run(script: str, cwd: Path, *args: str | Path) -> None:
        subprocess.run([sys.executable, root / "examples" / script, *args], cwd=cwd, env=env, check=True)

    return run


@pytest.fixture(scope="session")
def proteinmpnn_repository(tmp_path_factory, run_example) -> Path:
    workspace = tmp_path_factory.mktemp("proteinmpnn")
    run_example("runners/proteinmpnn.py", workspace)
    return workspace / "runs/proteinmpnn/native"
