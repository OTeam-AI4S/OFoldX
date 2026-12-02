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

r"""Behavior of ofoldx.metrics.superposition.rigid."""

from __future__ import annotations

import pytest
import torch
from torch import Tensor

from ofoldx.metrics.superposition.rigid import fit_is_resolved, fitted_coordinates, measured_rmsd, paired_observations


class TestRigidSuperposition:
    def test_resolved_vs_collinear(self) -> None:
        planar = torch.tensor([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 4.0, 0.0]], dtype=torch.float64)
        collinear = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=torch.float64)
        mask = torch.ones(3, dtype=torch.bool)
        assert fit_is_resolved(planar, planar, mask).item() is True
        assert fit_is_resolved(collinear, collinear, mask).item() is False

    def test_fitted_rmsd(self, helix_trace: Tensor, rigid_transform: tuple[Tensor, Tensor]) -> None:
        rotation, translation = rigid_transform
        predicted = helix_trace @ rotation.T + translation
        paired = paired_observations(predicted, helix_trace)
        weights = paired.to(helix_trace.dtype)
        aligned, target = fitted_coordinates(predicted, helix_trace, weights)
        assert measured_rmsd(aligned, target, weights, paired).item() == pytest.approx(0.0, abs=1e-12)
