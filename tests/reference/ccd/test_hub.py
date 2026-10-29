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

import json
import os
import shutil
import subprocess
import sys

import pytest

from ofoldx.errors import ContradictionError, InvalidRequestError
from ofoldx.reference.ccd import build_artifact, download, upload
from ofoldx.reference.ccd.hub import validate
from tests.chemistry.builders import SUBSET


@pytest.fixture
def dataset(tmp_path):
    artifact = build_artifact(SUBSET, tmp_path / "dataset", content_version="subset")
    return artifact.parent


class TestDownload:
    def test_empty_revision(self):
        with pytest.raises(InvalidRequestError) as raised:
            download(revision=" ")
        assert raised.value.code == "ccd_revision_invalid"

    def test_cached_dataset(self, tmp_path, dataset):
        cache = tmp_path / "hub"
        cache_repo = cache / "datasets--oteam--ccd"
        commit = "0123456789abcdef0123456789abcdef01234567"
        refs = cache_repo / "refs"
        refs.mkdir(parents=True)
        (refs / "main").write_text(commit, encoding="utf-8")
        artifact = cache_repo / "snapshots" / commit / "components.safetensors"
        shutil.copytree(dataset, artifact.parent)
        script = """
from pathlib import Path
from sys import argv

from ofoldx.chemistry.definitions import configured_library
from ofoldx.reference.ccd import download

assert download(local_files_only=True) == Path(argv[1])
assert configured_library().definition("ALA") is not None
"""

        result = subprocess.run(
            [sys.executable, "-c", script, str(artifact)],
            env={**os.environ, "HF_HUB_CACHE": str(cache), "OFOLDX_CCD_ARTIFACT": str(artifact)},
            capture_output=True,
            text=True,
            check=False,
        )

        assert result.returncode == 0, result.stderr


class TestValidate:
    @pytest.mark.parametrize("field", ["sha256", "content_version"])
    def test_invalid_provenance(self, dataset, field):
        sidecar = dataset / "components.safetensors.provenance.json"
        record = json.loads(sidecar.read_text())
        record[field] = "wrong"
        sidecar.write_text(json.dumps(record))

        with pytest.raises(ContradictionError, match=field):
            validate(dataset)


class TestUpload:
    def test_upload_requires_card(self, dataset):
        (dataset / "README.md").unlink()

        with pytest.raises(FileNotFoundError, match="README.md"):
            upload(dataset, "invalid repository name")
