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

r"""Behaviour of ofoldx.modules.backend.transition: pre-norm SwiGLU transition dispatch."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from ofoldx.modules.backend.transition import transition
from ofoldx.modules.transition import Transition

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


class TestTransition:
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_auto_forward_ad(self, dtype: torch.dtype) -> None:
        module = Transition(4, expansion=2).to(device="cuda", dtype=dtype)
        values = torch.randn(1, 3, 2, 4, device="cuda", dtype=dtype)
        # Native CUDA LayerNorm can return an FP32 tangent for a half primal outside autocast.
        amp = dtype in (torch.float16, torch.bfloat16)
        with torch.autocast("cuda", dtype=dtype, enabled=amp), torch.autograd.forward_ad.dual_level():
            dual = torch.autograd.forward_ad.make_dual(values, torch.randn_like(values))
            actual = torch.autograd.forward_ad.unpack_dual(module(dual))
            module.backend = "eager"
            expected = torch.autograd.forward_ad.unpack_dual(module(dual))
            assert actual.tangent is not None
            torch.testing.assert_close(actual, expected)

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_backend_parity_and_gradients(self, dtype: torch.dtype) -> None:
        torch.manual_seed(1016)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tol = {torch.float64: 1e-10, torch.float32: 2e-3, torch.float16: 5e-3, torch.bfloat16: 3e-2}[dtype]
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
        grads = torch.autograd.grad(actual.float().square().sum(), operands)
        assert all(torch.isfinite(g).all() for g in grads)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_mixed_float32_norm_weights(self, dtype: torch.dtype) -> None:
        torch.manual_seed(1016)
        hidden = torch.randn(2, 4, 8, dtype=dtype, requires_grad=True)
        norm_weight = torch.randn(8, dtype=torch.float32, requires_grad=True)
        norm_bias = torch.randn(8, dtype=torch.float32, requires_grad=True)
        gate_weight = (0.2 * torch.randn(16, 8, dtype=dtype)).requires_grad_()
        up_weight = (0.2 * torch.randn(16, 8, dtype=dtype)).requires_grad_()
        down_weight = (0.2 * torch.randn(8, 16, dtype=dtype)).requires_grad_()

        actual = transition(
            hidden,
            input_norm_weight=norm_weight,
            input_norm_bias=norm_bias,
            gate_weight=gate_weight,
            up_weight=up_weight,
            down_weight=down_weight,
            input_norm_eps=1e-5,
            backend="eager",
        )
        assert actual.dtype == dtype and torch.isfinite(actual).all()
        grads = torch.autograd.grad(
            actual.float().sum(),
            (hidden, norm_weight, norm_bias, gate_weight, up_weight, down_weight),
        )
        assert all(torch.isfinite(g).all() for g in grads)
