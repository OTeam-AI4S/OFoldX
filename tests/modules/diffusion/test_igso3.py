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

r"""Behaviour of ofoldx.modules.diffusion.igso3: SO(3) maps, rotation projection, and IGSO(3) densities."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ofoldx.modules.diffusion.igso3 import (
    calculate_igso3,
    igso3_angle_density,
    igso3_expansion,
    igso3_log_derivative,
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


class TestIgso3Density:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_expansion_and_zero_limit(self, dtype: torch.dtype) -> None:
        omega = torch.tensor([0.0, 0.4, 0.9], dtype=dtype, requires_grad=True)
        density = igso3_expansion(omega, 0.5, num_terms=64)
        assert density.dtype == dtype and bool((density > 0).all())

        density.sum().backward()
        assert omega.grad is not None and torch.isfinite(omega.grad).all()
        torch.testing.assert_close(omega.grad[0], omega.new_tensor(0.0), atol=1e-6, rtol=0)

    def test_precomputed_igso3_tables(self) -> None:
        angles = np.array([0.2, 0.8], dtype=np.float64)
        assert np.all(igso3_angle_density(angles, 0.5, num_terms=64) > 0)
        assert np.isfinite(igso3_log_derivative(angles, 0.5, num_terms=64)).all()

        table = calculate_igso3(num_sigma=2, num_omega=8, min_sigma=0.1, max_sigma=1.0, num_terms=64)
        assert set(table) == {"cdf", "score_norm", "exp_score_norms", "discrete_omega", "discrete_sigma"}
        assert table["cdf"].shape == table["score_norm"].shape == (2, 8)
        assert table["exp_score_norms"].shape == table["discrete_sigma"].shape == (2,)
        assert all(v.dtype == np.float64 and np.isfinite(v).all() for v in table.values())
