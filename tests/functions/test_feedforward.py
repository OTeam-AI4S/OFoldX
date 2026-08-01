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

r"""Behaviour of ofoldx.functions.feedforward: pre-norm SwiGLU transition."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from ofoldx.functions.feedforward import transition


class TestTransition:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_values_and_gradients(self, dtype: torch.dtype, device: str) -> None:
        torch.manual_seed(1016)
        tol = 1e-10 if dtype == torch.float64 else 2e-3
        hidden = torch.randn(2, 3, 8, device=device, dtype=dtype, requires_grad=True)
        norm_weight = torch.randn(8, device=device, dtype=dtype, requires_grad=True)
        norm_bias = torch.randn(8, device=device, dtype=dtype, requires_grad=True)
        gate_weight = (0.2 * torch.randn(16, 8, device=device, dtype=dtype)).requires_grad_()
        up_weight = (0.2 * torch.randn(16, 8, device=device, dtype=dtype)).requires_grad_()
        down_weight = (0.2 * torch.randn(8, 16, device=device, dtype=dtype)).requires_grad_()

        actual = transition(
            hidden,
            input_norm_weight=norm_weight,
            input_norm_bias=norm_bias,
            gate_weight=gate_weight,
            up_weight=up_weight,
            down_weight=down_weight,
            input_norm_eps=1e-5,
            backend="auto",
        )
        normed = F.layer_norm(hidden.double(), (8,), norm_weight.double(), norm_bias.double(), 1e-5)
        expected = F.linear(
            F.silu(F.linear(normed, gate_weight.double())) * F.linear(normed, up_weight.double()),
            down_weight.double(),
        ).to(dtype)

        assert actual.shape == hidden.shape and actual.dtype == dtype
        torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)

        operands = (hidden, norm_weight, norm_bias, gate_weight, up_weight, down_weight)
        grads = torch.autograd.grad(actual.square().sum(), operands)
        assert all(torch.isfinite(g).all() for g in grads)
