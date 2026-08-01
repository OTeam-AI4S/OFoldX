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

r"""EDM preconditioning and its relationship to loss weights."""

from __future__ import annotations

import pytest
import torch

from ofoldx.functions.diffusion.edm import edm_loss_weight
from ofoldx.modules.diffusion.edm import EdmPreconditioner

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


class TestEdmPreconditioner:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_coefficients_and_identities(self, dtype: torch.dtype) -> None:
        tol = {torch.float64: 1e-12, torch.float32: 1e-5, torch.float16: 5e-3, torch.bfloat16: 3e-2}[dtype]
        preconditioner = EdmPreconditioner(sigma_data=16.0)
        sigma = torch.tensor([0.5, 16.0, 2560.0], dtype=dtype, requires_grad=True)

        c_skip = preconditioner.c_skip(sigma)
        c_out = preconditioner.c_out(sigma)
        c_in = preconditioner.c_in(sigma)
        c_noise = preconditioner.c_noise(sigma)
        weight = edm_loss_weight(sigma, sigma_data=16.0)

        assert c_skip.dtype == c_out.dtype == c_in.dtype == c_noise.dtype == weight.dtype == dtype
        assert bool((c_in > 0).all()) and bool((c_out > 0).all()) and torch.isfinite(c_out).all()
        torch.testing.assert_close(c_skip[1], sigma.new_tensor(0.5), rtol=tol, atol=tol)
        torch.testing.assert_close(c_noise[1], sigma.new_tensor(0.0), rtol=tol, atol=tol)
        work_dtype = torch.promote_types(dtype, torch.float32)
        torch.testing.assert_close(
            (c_out.to(work_dtype).square() * weight.to(work_dtype)).to(dtype),
            torch.ones_like(sigma),
            rtol=tol,
            atol=tol,
        )

        grad = torch.autograd.grad((c_skip + c_out + c_in + c_noise + weight).float().sum(), sigma)[0]
        assert torch.isfinite(grad).all()

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_scales_and_combines_coordinates(self, dtype: torch.dtype) -> None:
        preconditioner = EdmPreconditioner(sigma_data=4.0)
        coords = torch.ones(1, 2, 5, 3, dtype=dtype, requires_grad=True)
        update = torch.full_like(coords, 2.0, requires_grad=True)
        noise_level = torch.tensor([[0.0, 4.0]], dtype=dtype)

        scaled = preconditioner.scale_noisy_coordinates(coords, noise_level)
        combined = preconditioner.combine_update(coords, noise_level, update)
        assert scaled.shape == combined.shape == coords.shape
        assert scaled.dtype == combined.dtype == dtype
        torch.testing.assert_close(combined[:, 0], coords[:, 0])

        grads = torch.autograd.grad((scaled.float().sum() + combined.float().sum()), (coords, update))
        assert all(torch.isfinite(g).all() for g in grads)
