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

r"""Behaviour of ofoldx.functions.diffusion.igso3: SO(3) maps, rotation projection, and IGSO(3) densities."""

from __future__ import annotations

import pytest
import torch

from ofoldx.functions.diffusion.igso3 import (
    igso3_expansion,
    so3_exp_map,
    so3_log_map,
    so3_project_to_rotation,
)


@pytest.fixture(params=("identity", "near_rotation", "reflection", "rank_two"))
def projection_case(request: pytest.FixtureRequest) -> tuple[torch.Tensor, torch.Tensor]:
    identity = torch.eye(3, dtype=torch.float64)
    left = so3_exp_map(torch.tensor([0.2, -0.3, 0.4], dtype=torch.float64))
    right = so3_exp_map(torch.tensor([-0.4, 0.1, 0.2], dtype=torch.float64))
    if request.param == "identity":
        return identity, identity
    if request.param == "near_rotation":
        symmetric = torch.tensor([[1.03, 0.02, 0.01], [0.02, 0.97, -0.01], [0.01, -0.01, 1.01]], dtype=torch.float64)
        return left @ symmetric, left
    spectrum = {"reflection": (2.0, 1.0, -0.5), "rank_two": (2.0, 1.0, 0.0)}
    matrix = left @ torch.diag(torch.tensor(spectrum[request.param], dtype=torch.float64)) @ right.T
    return matrix, left @ right.T


class TestSo3Maps:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_exp_log_roundtrip(self, dtype: torch.dtype) -> None:
        tol = 1e-10 if dtype == torch.float64 else 1e-5
        vectors = torch.tensor([[0.0, 0.0, 0.0], [0.2, -0.3, 0.4]], dtype=dtype, requires_grad=True)
        rotations = so3_exp_map(vectors)
        recovered = so3_log_map(rotations)

        assert rotations.dtype == recovered.dtype == dtype
        torch.testing.assert_close(recovered, vectors, atol=tol, rtol=tol)
        recovered.sum().backward()
        assert vectors.grad is not None and torch.isfinite(vectors.grad).all()

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_projects_proper_rotation(
        self, dtype: torch.dtype, projection_case: tuple[torch.Tensor, torch.Tensor]
    ) -> None:
        matrix, expected = (t.to(dtype) for t in projection_case)
        tol = 1e-10 if dtype == torch.float64 else 1e-5
        inp = matrix.clone().requires_grad_()
        rotation = so3_project_to_rotation(inp)

        assert rotation.dtype == dtype
        torch.testing.assert_close(rotation, expected, atol=tol, rtol=tol)
        torch.testing.assert_close(rotation @ rotation.T, torch.eye(3, dtype=dtype), atol=tol, rtol=tol)
        torch.testing.assert_close(torch.linalg.det(rotation), rotation.new_tensor(1.0), atol=tol, rtol=tol)
        if dtype == torch.float64:
            assert torch.autograd.gradcheck(so3_project_to_rotation, (inp,))
        else:
            rotation.sum().backward()
            assert inp.grad is not None and torch.isfinite(inp.grad).all()
        torch.testing.assert_close(
            torch.vmap(so3_project_to_rotation)(torch.stack((matrix, matrix.T)))[0],
            rotation.detach(),
            atol=tol,
            rtol=tol,
        )

    def test_autocast(self, projection_case: tuple[torch.Tensor, torch.Tensor]) -> None:
        matrix, expected = (t.to(torch.float32) for t in projection_case)
        inp = matrix.clone().requires_grad_()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            rotation = so3_project_to_rotation(inp)
            rotation.sum().backward()
        assert rotation.dtype == torch.float32
        torch.testing.assert_close(rotation, expected, atol=1e-5, rtol=1e-5)
        assert inp.grad is not None and inp.grad.dtype == torch.float32 and torch.isfinite(inp.grad).all()


class TestIgso3Density:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_expansion_and_zero_limit(self, dtype: torch.dtype) -> None:
        omega = torch.tensor([0.0, 0.4, 0.9], dtype=dtype, requires_grad=True)
        density = igso3_expansion(omega, 0.5, num_terms=64)
        assert density.dtype == dtype and bool((density > 0).all())

        density.sum().backward()
        assert omega.grad is not None and torch.isfinite(omega.grad).all()
        torch.testing.assert_close(omega.grad[0], omega.new_tensor(0.0), atol=1e-6, rtol=0)
