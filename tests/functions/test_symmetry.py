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

r"""Behavior of ofoldx.functions.symmetry."""

from __future__ import annotations

from typing import Literal

import pytest
import torch

from ofoldx.functions.symmetry import apply_coordinate_symmetry, point_group_rotations


class TestPointGroupRotations:
    @pytest.mark.parametrize(
        ("kind", "order", "size"),
        (
            ("cyclic", 3, 3),
            ("dihedral", 3, 6),
            ("t3", None, 4),
            ("tetrahedral", None, 12),
            ("octahedral", None, 24),
            ("icosahedral", None, 60),
        ),
    )
    def test_group_properties(
        self,
        kind: Literal["cyclic", "dihedral", "t3", "tetrahedral", "octahedral", "icosahedral"],
        order: int | None,
        size: int,
    ) -> None:
        rotations = torch.stack(point_group_rotations(kind, order, dtype=torch.float64, device="cpu"))
        assert rotations.shape == (size, 3, 3) and rotations.dtype == torch.float64
        eye = torch.eye(3, dtype=torch.float64)
        torch.testing.assert_close(rotations[0], eye)
        torch.testing.assert_close(rotations @ rotations.transpose(-1, -2), eye.expand(size, -1, -1))
        torch.testing.assert_close(torch.linalg.det(rotations), torch.ones(size, dtype=torch.float64))

    @pytest.mark.parametrize("kind", ["cyclic", "dihedral"])
    def test_missing_order(self, kind: Literal["cyclic", "dihedral"]) -> None:
        with pytest.raises(ValueError, match="requires order"):
            point_group_rotations(kind)


class TestCoordinateSymmetry:
    def test_local_fit_gradients(self) -> None:
        source = torch.randn(1, 6, 3, 3, dtype=torch.float64, requires_grad=True)
        coordinates = source.sin()
        operators = torch.stack(point_group_rotations("cyclic", 2, dtype=source.dtype)).requires_grad_()
        result = apply_coordinate_symmetry(coordinates, 3, torch.arange(2), operators, fit=True)[0]
        centered = result[:3] - result[:3].mean(dim=0)
        raw = coordinates[0, :3] - coordinates[0, :3].mean(dim=0)
        expected = torch.autograd.grad(raw.square().sum(), source, retain_graph=True)[0]
        grad, operator_grad = torch.autograd.grad(centered.square().sum(), (source, operators))
        torch.testing.assert_close(grad, expected)
        assert torch.isfinite(operator_grad).all() and operator_grad.abs().sum() > 0
