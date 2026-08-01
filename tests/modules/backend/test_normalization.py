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

r"""Behaviour of ofoldx.modules.backend.normalization: LayerNorm dispatch and norm-projection helpers."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from torch import nn

from ofoldx.modules.backend.normalization import (
    LayerNorm,
    layer_norm,
    layer_norm_projection,
)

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
        actual = LayerNorm(
            8, elementwise_affine=elementwise_affine, bias=bias, device=device, dtype=dtype, backend="auto"
        )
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

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_layer_norm_projection(self, dtype: torch.dtype) -> None:
        torch.manual_seed(1016)
        norm = LayerNorm(8, dtype=dtype, backend="eager")
        projection = nn.Linear(8, 4, dtype=dtype)
        hidden = torch.randn(2, 3, 8, dtype=dtype, requires_grad=True)

        actual = layer_norm_projection(hidden, norm=norm, projection=projection)
        expected = projection(norm(hidden.detach()))
        tol = {torch.float64: 1e-10, torch.float32: 1e-5, torch.float16: 5e-3, torch.bfloat16: 3e-2}[dtype]
        torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)
        actual.float().sum().backward()
        assert hidden.grad is not None and torch.isfinite(hidden.grad).all()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    @pytest.mark.parametrize("amp_dtype", [torch.float16, torch.bfloat16])
    def test_cuda_autocast_and_nested(self, amp_dtype: torch.dtype) -> None:
        if amp_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            pytest.skip("CUDA device does not support BF16")
        torch.manual_seed(1016)
        weight = torch.randn(8, device="cuda", requires_grad=True)
        bias = torch.randn(8, device="cuda", requires_grad=True)
        parts = [torch.randn(n, 8, device="cuda", dtype=amp_dtype, requires_grad=True) for n in (3, 5)]
        nested = NestedTensor(parts, ragged_dims=(0,))

        with torch.autocast("cuda", dtype=amp_dtype):
            actual = layer_norm(nested, (8,), weight, bias, 1e-5, backend="auto").values()
            eager = layer_norm(nested, (8,), weight, bias, 1e-5, backend="eager").values()
            expected = torch.cat([F.layer_norm(p, (8,), weight, bias, 1e-5).to(amp_dtype) for p in parts])
        assert actual.dtype == eager.dtype == amp_dtype
        torch.testing.assert_close(actual, expected, rtol=3e-2, atol=2e-2)
        torch.testing.assert_close(actual, eager, rtol=3e-2, atol=2e-2)
        grads = torch.autograd.grad(actual.float().sum(), (*parts, weight, bias))
        assert all(torch.isfinite(g).all() for g in grads)

        norm = LayerNorm(8, device="cuda", backend="auto")
        projection = nn.Linear(8, 4, device="cuda")
        dense = torch.randn(2, 3, 8, device="cuda", dtype=amp_dtype, requires_grad=True)
        with torch.autocast("cuda", dtype=amp_dtype):
            projected = layer_norm_projection(dense, norm=norm, projection=projection)
            norm.backend = "eager"
            projected_eager = layer_norm_projection(dense, norm=norm, projection=projection)
        assert projected.dtype == projected_eager.dtype == amp_dtype
        torch.testing.assert_close(projected, projected_eager, rtol=3e-2, atol=2e-2)

    @pytest.mark.parametrize("backend", ["sdpa", "cueq", "apex", "deepspeed"])
    def test_provider_fallback_parity(self, backend: str) -> None:
        norm = LayerNorm(8, backend="eager")
        hidden = torch.randn(2, 3, 8)
        expected = norm(hidden)
        norm.backend = backend
        torch.testing.assert_close(norm(hidden), expected)
