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

r"""Behaviour of ofoldx.modules.backend.pair_norm_projection: fused pair LayerNorm and head projection."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from ofoldx.modules.backend.pair_norm_projection import pair_norm_projection
from tests.modules import require_oops

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


class TestPairNormProjection:
    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_explicit_provider(self, device: str) -> None:
        require_oops("norm_projection")
        import oops

        pair = torch.randn(2, 3, 8, device=device)
        scale = torch.ones(8, device=device)
        weight = torch.randn(64, 8, device=device)
        try:
            expected = oops.norm_projection(pair, pair_norm_weight=scale, pair_norm_bias=None, projection_weight=weight)
        except oops.OOpsUnsupportedError:
            with pytest.raises(oops.OOpsUnsupportedError):
                pair_norm_projection(pair, scale, None, weight, backend="oops")
        else:
            actual = pair_norm_projection(pair, scale, None, weight, backend="oops")
            torch.testing.assert_close(actual, expected)

    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("output_layout", ["head_last", "head_major"])
    @pytest.mark.parametrize("has_bias", [False, True])
    def test_layouts_and_backend_parity(self, dtype: torch.dtype, output_layout: str, has_bias: bool) -> None:
        torch.manual_seed(1016)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tol = {torch.float64: 1e-10, torch.float32: 2e-3, torch.float16: 5e-3, torch.bfloat16: 3e-2}[dtype]
        pair = torch.randn(2, 3, 5, 8, device=device, dtype=dtype, requires_grad=True)
        norm_weight = torch.randn(8, device=device, dtype=dtype, requires_grad=True)
        norm_bias = torch.randn(8, device=device, dtype=dtype, requires_grad=True) if has_bias else None
        proj_weight = (0.1 * torch.randn(64, 8, device=device, dtype=dtype)).requires_grad_()

        actual = pair_norm_projection(
            pair, norm_weight, norm_bias, proj_weight, output_layout=output_layout, backend="auto"
        )
        normalized = F.layer_norm(
            pair.double(), (8,), norm_weight.double(), None if norm_bias is None else norm_bias.double()
        )
        # The projection consumes a normalized activation in the compute dtype.
        expected = F.linear(normalized.to(dtype).double(), proj_weight.double()).to(dtype)
        if output_layout == "head_major":
            expected = expected.movedim(-1, -3).contiguous()

        assert actual.dtype == dtype and actual.is_contiguous()
        torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)

        operands = (
            (pair, norm_weight, proj_weight) if norm_bias is None else (pair, norm_weight, norm_bias, proj_weight)
        )
        cotangent = torch.randn_like(actual)
        grads = torch.autograd.grad(actual, operands, cotangent)
        expected_grads = torch.autograd.grad(expected, operands, cotangent)
        for grad, expected_grad in zip(grads, expected_grads, strict=True):
            torch.testing.assert_close(grad, expected_grad, rtol=tol, atol=tol)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA autocast requires CUDA")
    @pytest.mark.parametrize("amp_dtype", [torch.float16, torch.bfloat16])
    def test_cuda_autocast_parity(self, amp_dtype: torch.dtype) -> None:
        if amp_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            pytest.skip("CUDA device does not support BF16")
        torch.manual_seed(1016)
        pair = torch.randn(2, 3, 4, 8, device="cuda", requires_grad=True)
        norm_weight = torch.randn(8, device="cuda", requires_grad=True)
        norm_bias = torch.randn(8, device="cuda", requires_grad=True)
        proj_weight = torch.randn(4, 8, device="cuda", requires_grad=True)

        with torch.autocast("cuda", dtype=amp_dtype):
            actual = pair_norm_projection(
                pair, norm_weight, norm_bias, proj_weight, output_layout="head_major", backend="auto"
            )
            expected = pair_norm_projection(
                pair.detach(),
                norm_weight.detach(),
                norm_bias.detach(),
                proj_weight.detach(),
                output_layout="head_major",
                backend="eager",
            )
        tol = 3e-2 if amp_dtype == torch.bfloat16 else 5e-3
        assert actual.dtype == amp_dtype
        torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)
        grads = torch.autograd.grad(actual.float().square().sum(), (pair, norm_weight, norm_bias, proj_weight))
        assert all(torch.isfinite(g).all() for g in grads)

    def test_invalid_shapes_and_layout(self) -> None:
        pair = torch.randn(3, 8)
        norm_weight = torch.randn(8)
        with pytest.raises(ValueError, match="pair must have shape"):
            pair_norm_projection(pair, norm_weight, None, torch.randn(2, 8), backend="eager")
        with pytest.raises(ValueError, match="H > 0"):
            pair_norm_projection(pair[None], norm_weight, None, torch.empty(0, 8), backend="eager")
        with pytest.raises(ValueError, match="output_layout"):
            pair_norm_projection(
                pair[None],
                norm_weight,
                None,
                torch.randn(2, 8),
                output_layout="invalid",  # type: ignore[arg-type]
                backend="eager",
            )
