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

r"""Shared fixtures and lightweight pipelines for ofoldx.runners tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ofoldx.data.structure import CoordinateEvidence, Structure, replace_coordinates
from ofoldx.io import save_structure
from ofoldx.pipelines import PIPELINES, ComponentSpec, CompositePipeline, FoldPipeline
from ofoldx.results import FoldPrediction, FoldResult, Score
from tests.conftest import RepositoryModelPipeline


def shift_structure(structure: Structure, delta: float) -> Structure:
    r"""Perturb coordinates with deterministic Gaussian noise when ``delta > 0``."""
    if delta == 0.0:
        return structure
    noise = np.random.default_rng(42).normal(loc=0.0, scale=delta, size=structure.coordinates.shape)
    shifted, _ = replace_coordinates(
        structure,
        np.arange(len(structure.coordinates)),
        structure.coordinates + noise,
        scope=structure.coordinate_mask,
        evidence=CoordinateEvidence.PREDICTED,
    )
    return shifted


class MockFoldPipeline(RepositoryModelPipeline):
    r"""Trunk-only mock fold pipeline where sample 0 is noisy (higher rank) and sample 1 is exact."""

    def fold(self, structure: Structure, *, num_samples: int = 1, num_recycles: int = 1, seed: int = 0) -> FoldResult:
        del num_recycles
        predictions = []
        for sample in range(num_samples):
            delta = 0.75 if (num_samples > 1 and sample == 0) else 0.0
            rank = 0.9 - 0.2 * sample + 0.001 * seed
            predictions.append(
                FoldPrediction(
                    structure=shift_structure(structure, delta),
                    scores={"ranking_score": Score(rank, preferred="higher")},
                )
            )
        return FoldResult(predictions=tuple(predictions))


class MockCompositeFoldPipeline(CompositePipeline, FoldPipeline):
    component_layout = (ComponentSpec("primary", "primary", MockFoldPipeline),)

    def __init__(self, *, primary: MockFoldPipeline) -> None:
        super().__init__({"primary": primary})

    def prepare(self, structure: Structure) -> Structure:
        return structure

    def forward(self, prepared: Structure, *, num_samples: int = 1, seed: int = 0) -> FoldResult:
        return self.components["primary"](prepared, num_samples=num_samples, seed=seed)

    def postprocess(self, prepared: Structure, output: FoldResult) -> FoldResult:
        del prepared
        return output

    def fold(self, structure: Structure, *, num_samples: int = 1, seed: int = 0) -> FoldResult:
        return self.postprocess(structure, self.forward(self.prepare(structure), num_samples=num_samples, seed=seed))


if "test_mock_fold" not in PIPELINES:
    PIPELINES.register("test_mock_fold", pipeline=MockFoldPipeline)
if "test_mock_composite_fold" not in PIPELINES:
    PIPELINES.register("test_mock_composite_fold", pipeline=MockCompositeFoldPipeline)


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
def trunk_repo(tmp_path: Path, repository_model, repository_processor) -> Path:
    directory = tmp_path / "trunk_repo"
    MockFoldPipeline(model=repository_model, processor=repository_processor).save(directory)
    return directory


@pytest.fixture
def composite_repo(tmp_path: Path, repository_model, repository_processor) -> Path:
    directory = tmp_path / "composite_repo"
    child = MockFoldPipeline(model=repository_model, processor=repository_processor)
    MockCompositeFoldPipeline(primary=child).save(directory)
    return directory
