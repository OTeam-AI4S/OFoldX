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

r"""Lightweight pipelines for runner tests and spawned inference workers."""

from __future__ import annotations

import numpy as np

from ofoldx.data.structure import CoordinateEvidence, Structure, replace_coordinates
from ofoldx.pipelines import ComponentSpec, CompositePipeline, FoldPipeline
from ofoldx.results import FoldPrediction, FoldResult, Score
from tests.pipelines.repository import RepositoryModelPipeline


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
    component_layout = (ComponentSpec("primary", "primary"),)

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
