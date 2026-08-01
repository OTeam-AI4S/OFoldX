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

r"""Behaviour of ofoldx.modules.backend.outer_product_mean: masked MSA outer-product mean."""

from __future__ import annotations

import pytest
import torch

from ofoldx.modules.backend.outer_product_mean import outer_product_mean
from ofoldx.modules.msa import OuterProductMean

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


class TestOuterProductMean:
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_auto_forward_ad(self, dtype: torch.dtype) -> None:
        module = OuterProductMean(msa_size=4, hidden_size=2, pair_size=3).to(device="cuda", dtype=dtype)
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
    @pytest.mark.parametrize("mask_shape", [(2,), (1, 2)], ids=["tokens", "singleton-row"])
    def test_counts_broadcast_rows(self, dtype: torch.dtype, mask_shape: tuple[int, ...]) -> None:
        msa = torch.tensor([[[1.0, -1.0], [1.0, -1.0]], [[1.0, -1.0], [1.0, -1.0]]], dtype=dtype)
        mask = torch.tensor([True, False]).reshape(mask_shape)
        projection = torch.tensor([[1.0, 0.0]], dtype=dtype)
        actual = outer_product_mean(
            msa,
            mask,
            msa_norm_weight=torch.ones(2, dtype=dtype),
            msa_norm_bias=torch.zeros(2, dtype=dtype),
            left_weight=projection,
            right_weight=projection,
            output_weight=torch.ones(1, 1, dtype=dtype),
            output_bias=torch.zeros(1, dtype=dtype),
            msa_norm_eps=3.0,
            denominator_eps=0.0,
            divide_before_projection=True,
            clamp_denominator=False,
            backend="eager",
        )
        torch.testing.assert_close(actual, torch.tensor([[[0.25], [0.0]], [[0.0], [0.0]]], dtype=dtype))

    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("divide_before", [False, True])
    def test_ignores_masked_nonfinite_rows(self, dtype: torch.dtype, divide_before: bool) -> None:
        torch.manual_seed(1016)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tol = {torch.float64: 1e-12, torch.float32: 1e-4, torch.float16: 5e-3, torch.bfloat16: 3e-2}[dtype]
        msa = torch.tensor(
            [[[[1.0, 2.0], [torch.nan, torch.inf]], [[0.5, -1.0], [2.0, 1.5]]]],
            device=device,
            dtype=dtype,
            requires_grad=True,
        )
        mask = torch.tensor([[[True, False], [True, True]]], device=device)
        options = {
            "msa_norm_weight": torch.ones(2, device=device, dtype=dtype),
            "msa_norm_bias": torch.zeros(2, device=device, dtype=dtype),
            "left_weight": torch.eye(2, device=device, dtype=dtype),
            "right_weight": torch.eye(2, device=device, dtype=dtype),
            "output_weight": torch.tensor([[1.0, 2.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0]], device=device, dtype=dtype),
            "output_bias": torch.zeros(2, device=device, dtype=dtype),
            "msa_norm_eps": 1e-5,
            "denominator_eps": 1e-3,
            "divide_before_projection": divide_before,
            "clamp_denominator": not divide_before,
        }

        actual = outer_product_mean(msa, mask, backend="auto", **options)
        cleaned = torch.where(mask[..., None], msa.detach(), 0.0)
        expected = outer_product_mean(cleaned, mask, backend="eager", **options)
        assert actual.shape == (1, 2, 2, 2) and actual.dtype == dtype
        torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)

        grad = torch.autograd.grad(actual.float().square().sum(), msa)[0]
        assert torch.isfinite(grad).all()
        assert torch.equal(grad[~mask], torch.zeros_like(grad[~mask]))
