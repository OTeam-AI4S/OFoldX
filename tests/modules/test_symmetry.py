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

r"""Behavior of ofoldx.modules.symmetry."""

from __future__ import annotations

from typing import Literal

import pytest
import torch

from ofoldx.modules.symmetry import point_group_rotations

TOLERANCES = {
    torch.float16: 5e-3,
    torch.bfloat16: 3e-2,
    torch.float32: 1e-6,
    torch.float64: 1e-12,
}


class TestPointGroupRotations:
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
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
        dtype: torch.dtype,
    ) -> None:
        atol = TOLERANCES[dtype]
        rotations = torch.stack(point_group_rotations(kind, order, dtype=dtype, device="cpu"))
        assert rotations.shape == (size, 3, 3)
        assert rotations.dtype == dtype
        assert rotations.device.type == "cpu"
        eye = torch.eye(3, dtype=dtype)
        torch.testing.assert_close(rotations[0], eye, atol=atol, rtol=0)
        torch.testing.assert_close(rotations @ rotations.transpose(-1, -2), eye.expand(size, -1, -1), atol=atol, rtol=0)
        torch.testing.assert_close(
            torch.linalg.det(rotations.float()),
            torch.ones(size, dtype=torch.float32),
            atol=max(atol, 1e-6),
            rtol=0,
        )

    @pytest.mark.parametrize("kind", ["cyclic", "dihedral"])
    def test_missing_order(self, kind: Literal["cyclic", "dihedral"]) -> None:
        with pytest.raises(ValueError, match="requires order"):
            point_group_rotations(kind)
