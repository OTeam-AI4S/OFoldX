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
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

# For additional terms and clarifications, please refer to our License FAQ at:
# <https://ofoldx.valtech.ai/about/license-faq/>.

r"""Behaviour of ofoldx.modules.normalization: LayerNorm dispatch and gradients."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from ofoldx.modules.normalization import LayerNorm

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


class TestLayerNorm:
    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("elementwise_affine", [False, True])
    @pytest.mark.parametrize("bias", [False, True])
    def test_matches_pytorch_layernorm(self, dtype: torch.dtype, elementwise_affine: bool, bias: bool) -> None:
        torch.manual_seed(1016)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tol = {torch.float64: 1e-10, torch.float32: 1e-5, torch.float16: 5e-3, torch.bfloat16: 3e-2}[dtype]
        reference = nn.LayerNorm(8, elementwise_affine=elementwise_affine, bias=bias, device=device, dtype=dtype)
        actual = LayerNorm(8, elementwise_affine=elementwise_affine, bias=bias, device=device, dtype=dtype)
        with torch.no_grad():
            for parameter in reference.parameters():
                parameter.normal_()
        actual.load_state_dict(reference.state_dict())

        hidden = torch.randn(2, 3, 8, device=device, dtype=dtype, requires_grad=True)
        ref_hidden = hidden.detach().clone().requires_grad_()
        out = actual(hidden)
        expected = reference(ref_hidden)
        torch.testing.assert_close(out, expected, rtol=tol, atol=tol)

        cotangent = torch.randn_like(out)
        torch.testing.assert_close(
            torch.autograd.grad(out, (hidden, *actual.parameters()), cotangent),
            torch.autograd.grad(expected, (ref_hidden, *reference.parameters()), cotangent),
            rtol=tol,
            atol=tol,
        )
