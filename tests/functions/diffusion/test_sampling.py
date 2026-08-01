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

r"""Tensor timesteps and deterministic reverse updates."""

from __future__ import annotations

import math

import pytest
import torch

from ofoldx.functions.diffusion.sampling import reverse_ve_step


class TestReverseVeStep:
    @pytest.mark.parametrize("temperature", [1.0, 2.0], ids=["unit", "tempered"])
    def test_tensor_timestep(self, device: str, temperature: float) -> None:
        score = torch.zeros(3, dtype=torch.float64, device=device)
        timestep = score.new_tensor(0.25, requires_grad=True)
        step = reverse_ve_step(
            score,
            sigma=1.0,
            sigma_min=1.0,
            sigma_max=math.e,
            dt=timestep,
            noise=torch.ones_like(score),
            temperature=temperature,
        )
        torch.testing.assert_close(step, torch.full_like(score, math.sqrt(0.5)))
        (gradient,) = torch.autograd.grad(step.sum(), timestep)
        torch.testing.assert_close(gradient, score.new_tensor(3 * math.sqrt(2.0)))

    def test_tempered_ode(self) -> None:
        score = torch.ones(3, dtype=torch.float64)
        step = reverse_ve_step(
            score,
            sigma=1.0,
            sigma_min=1.0,
            sigma_max=math.e,
            dt=0.25,
            noise=torch.ones_like(score),
            ode=True,
            temperature=2.0,
            temp_sigma_data=0.0,
        )
        torch.testing.assert_close(step, torch.full_like(score, 2.0 / 3.0))
