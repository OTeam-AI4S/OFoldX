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

r"""Behavior of ofoldx.metrics.superposition.rmsd."""

from __future__ import annotations

import pytest
import torch
from torch import Tensor

from ofoldx.metrics import aligned_rmsd


class TestAlignedRmsd:
    def test_rigid_invariance(self, helix_trace: Tensor, rigid_transform: tuple[Tensor, Tensor]) -> None:
        rotation, translation = rigid_transform
        transformed = helix_trace @ rotation.T + translation
        assert aligned_rmsd(transformed, helix_trace).item() == pytest.approx(0.0, abs=1e-12)

    def test_reflection_sensitivity(self, helix_trace: Tensor) -> None:
        mirrored = helix_trace * torch.tensor([-1.0, 1.0, 1.0], dtype=helix_trace.dtype)
        assert aligned_rmsd(mirrored, helix_trace).item() > 0.5

    def test_masked_selection(self, helix_trace: Tensor, rigid_transform: tuple[Tensor, Tensor]) -> None:
        rotation, translation = rigid_transform
        predicted = helix_trace @ rotation.T + translation
        predicted[-1] = float("nan")
        mask = torch.ones(len(helix_trace), dtype=torch.bool)
        mask[-1] = False
        assert aligned_rmsd(predicted, helix_trace, align_mask=mask, measure_mask=mask).item() == pytest.approx(
            0.0, abs=1e-12
        )

    def test_weighted_fit(self) -> None:
        reference = torch.tensor([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [3.0, 3.0, 3.0]])
        predicted = reference.clone()
        predicted[-1] = float("nan")
        weights = torch.tensor([1.0, 1.0, 1.0, 0.0])
        assert aligned_rmsd(predicted, reference, weights=weights).item() == pytest.approx(0.0, abs=1e-6)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
    def test_low_precision_output_dtype(self, helix_trace: Tensor, dtype: torch.dtype) -> None:
        coords = helix_trace.to(dtype)
        score = aligned_rmsd(coords + 2.0, coords)
        assert score.dtype == dtype
        assert score.item() == pytest.approx(0.0, abs=1e-2)
