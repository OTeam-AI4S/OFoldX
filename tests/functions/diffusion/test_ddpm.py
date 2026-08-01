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

r"""Behaviour of ofoldx.functions.diffusion.ddpm: discrete DDPM forward steps and reverse posteriors."""

from __future__ import annotations

import pytest
import torch

from ofoldx.functions.diffusion.ddpm import ddpm_forward_step, ddpm_posterior

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


class TestDdpmForwardStep:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_zero_noise_preserves_input(self, dtype: torch.dtype) -> None:
        values = torch.tensor([[1.0, -1.0, 2.0]], dtype=dtype, requires_grad=True)
        sampled, displacement = ddpm_forward_step(
            values,
            torch.tensor(0.0, dtype=dtype),
            generator=torch.Generator().manual_seed(1016),
        )
        assert sampled.dtype == dtype and displacement.dtype == dtype
        torch.testing.assert_close(sampled, values)
        torch.testing.assert_close(displacement, torch.zeros_like(values))
        sampled.float().sum().backward()
        torch.testing.assert_close(values.grad, torch.ones_like(values))

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_seeded_noisy_displacement(self, dtype: torch.dtype) -> None:
        values = torch.ones(2, 4, dtype=dtype)
        beta = torch.tensor(0.25, dtype=dtype)
        first, disp = ddpm_forward_step(values, beta, generator=torch.Generator().manual_seed(1016))
        second, _ = ddpm_forward_step(values, beta, generator=torch.Generator().manual_seed(1016))
        assert torch.equal(first, second)
        torch.testing.assert_close(disp, first - values)


class TestDdpmPosterior:
    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("timestep", [2, 3])
    def test_posterior_moments_and_gradients(self, dtype: torch.dtype, timestep: int) -> None:
        noisy = torch.tensor([[1.0, -1.0, 0.5]], dtype=dtype, requires_grad=True)
        clean = torch.tensor([[0.25, 0.5, -0.5]], dtype=dtype, requires_grad=True)
        beta = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32, requires_grad=True)
        alpha_bar = torch.cumprod(1 - beta, dim=0)

        mean, variance = ddpm_posterior(noisy, clean, timestep, beta, alpha_bar)
        assert mean.shape == noisy.shape and mean.dtype == dtype
        assert variance.dtype == dtype and variance > 0

        grads = torch.autograd.grad(mean.float().sum() + variance.float(), (noisy, clean, beta))
        assert all(torch.isfinite(g).all() for g in grads)
