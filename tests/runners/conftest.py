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

r"""Shared fixtures for ofoldx.runners tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ofoldx.io import save_structure
from tests.runners.pipelines import MockCompositeFoldPipeline, MockFoldPipeline


@pytest.fixture
def artifact(tmp_path: Path, peptide) -> Path:
    path = tmp_path / "tripeptide.safetensors"
    save_structure(peptide("ALA", "GLY", "LYS"), path)
    return path


@pytest.fixture
def assembly_categories() -> bytes:
    r"""Two placements of chain A in assembly 1."""
    return b"""
loop_
_pdbx_struct_oper_list.id
_pdbx_struct_oper_list.type
_pdbx_struct_oper_list.matrix[1][1]
_pdbx_struct_oper_list.matrix[1][2]
_pdbx_struct_oper_list.matrix[1][3]
_pdbx_struct_oper_list.vector[1]
_pdbx_struct_oper_list.matrix[2][1]
_pdbx_struct_oper_list.matrix[2][2]
_pdbx_struct_oper_list.matrix[2][3]
_pdbx_struct_oper_list.vector[2]
_pdbx_struct_oper_list.matrix[3][1]
_pdbx_struct_oper_list.matrix[3][2]
_pdbx_struct_oper_list.matrix[3][3]
_pdbx_struct_oper_list.vector[3]
1 'identity operation' 1 0 0 0 0 1 0 0 0 0 1 0
2 'point symmetry operation' 1 0 0 40 0 1 0 0 0 0 1 0
_pdbx_struct_assembly.id 1
_pdbx_struct_assembly_gen.assembly_id 1
_pdbx_struct_assembly_gen.oper_expression 1,2
_pdbx_struct_assembly_gen.asym_id_list A
"""


@pytest.fixture
def local_ccd(monkeypatch, ccd_artifact: Path) -> None:
    r"""Use the bundled component definitions for structure round trips."""
    monkeypatch.setenv("OFOLDX_CCD_ARTIFACT", str(ccd_artifact))


@pytest.fixture
def omit_tokens() -> list[str]:
    r"""Restrict the test sampler to component definitions in the local fixture."""
    return sorted(set("ACDEFGHIKLMNPQRSTVWXY") - {"A", "G", "K", "S"})


@pytest.fixture
def manifest(tmp_path: Path):
    def write(*records: dict[str, Any], name: str = "records.jsonl") -> Path:
        path = tmp_path / name
        path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
        return path

    return write


@pytest.fixture
def mock_fold_pipeline(register_pipeline, repository_model, repository_processor) -> MockFoldPipeline:
    register_pipeline("test_mock_fold", pipeline=MockFoldPipeline)
    return MockFoldPipeline(model=repository_model, processor=repository_processor)


@pytest.fixture
def trunk_repo(tmp_path: Path, mock_fold_pipeline: MockFoldPipeline) -> Path:
    directory = tmp_path / "trunk_repo"
    mock_fold_pipeline.save(directory)
    return directory


@pytest.fixture
def composite_repo(tmp_path: Path, mock_fold_pipeline: MockFoldPipeline, register_pipeline) -> Path:
    register_pipeline("test_mock_composite_fold", pipeline=MockCompositeFoldPipeline)
    directory = tmp_path / "composite_repo"
    MockCompositeFoldPipeline(primary=mock_fold_pipeline).save(directory)
    return directory
