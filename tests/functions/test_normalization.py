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

r"""Layer and adaptive layer normalization values and gradients."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from ofoldx.functions.normalization import adaptive_layer_norm, layer_norm


class TestNormalization:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_layer_norm(self, dtype: torch.dtype, device: str) -> None:
        torch.manual_seed(1016)
        hidden = torch.randn(2, 4, 8, device=device, dtype=dtype, requires_grad=True)
        weight = torch.randn(8, device=device, dtype=dtype, requires_grad=True)
        bias = torch.randn(8, device=device, dtype=dtype, requires_grad=True)

        actual = layer_norm(hidden, (8,), weight, bias, 1e-5, backend="auto")
        expected = F.layer_norm(hidden, (8,), weight, bias, 1e-5)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual.square().sum(), (hidden, weight, bias)),
            torch.autograd.grad(expected.square().sum(), (hidden, weight, bias)),
        )

    @pytest.mark.parametrize("backend", ["auto", "eager"])
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_fp32_affine(self, device: str, dtype: torch.dtype, backend: str) -> None:
        torch.manual_seed(1016)
        hidden = torch.randn(2, 4, 8, device=device, dtype=dtype, requires_grad=True)
        weight = torch.randn(8, device=device, dtype=torch.float32, requires_grad=True)
        bias = torch.randn(8, device=device, dtype=torch.float32, requires_grad=True)

        actual = layer_norm(hidden, (8,), weight, bias, 1e-5, backend=backend)
        expected = F.layer_norm(hidden.to(dtype=torch.float32), (8,), weight, bias, 1e-5).to(dtype=dtype)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual.square().sum(), (hidden, weight, bias)),
            torch.autograd.grad(expected.square().sum(), (hidden, weight, bias)),
        )

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_adaptive_layer_norm(self, dtype: torch.dtype, device: str) -> None:
        torch.manual_seed(1016)
        hidden = torch.randn(2, 3, 4, 8, device=device, dtype=dtype, requires_grad=True)
        cond = torch.randn(2, 1, 4, 6, device=device, dtype=dtype, requires_grad=True)
        cond_weight = torch.randn(6, device=device, dtype=dtype, requires_grad=True)
        proj_weight = (0.2 * torch.randn(16, 6, device=device, dtype=dtype)).requires_grad_()
        scale_bias = torch.randn(8, device=device, dtype=dtype, requires_grad=True)

        actual = adaptive_layer_norm(
            hidden,
            cond,
            conditioning_norm_weight=cond_weight,
            projection_weight=proj_weight,
            scale_bias=scale_bias,
            input_norm_eps=1e-5,
            conditioning_norm_eps=1e-5,
            backend="auto",
        )
        scale, shift = F.linear(F.layer_norm(cond, (6,), cond_weight, None, 1e-5), proj_weight).chunk(2, dim=-1)
        expected = torch.sigmoid(scale + scale_bias) * F.layer_norm(hidden, (8,), None, None, 1e-5) + shift
        tol = 1e-10 if dtype == torch.float64 else 2e-3
        grad_tol = 1e-10 if dtype == torch.float64 else 5e-3
        torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)
        operands = (hidden, cond, cond_weight, proj_weight, scale_bias)
        for got, want in zip(
            torch.autograd.grad(actual.square().sum(), operands),
            torch.autograd.grad(expected.square().sum(), operands),
            strict=True,
        ):
            torch.testing.assert_close(got, want, rtol=grad_tol, atol=grad_tol)
