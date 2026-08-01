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

r"""Categorical projection and masked outer-product mean."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor

from ofoldx.functions.msa import categorical_msa_projection, outer_product_mean, select_msa_row_indices


class TestMsaRowSelection:
    @pytest.mark.parametrize("nested", [False, True], ids=["shared", "per-item"])
    def test_prioritizes_observed_rows(self, nested: bool) -> None:
        tokens = torch.tensor([[[0, 0], [1, 1], [0, 0]], [[2, 0], [0, 1], [1, 0]]])
        mask = torch.tensor([[[1, 1], [1, 1], [1, 1]], [[0, 0], [1, 1], [0, 1]]], dtype=torch.bool)
        if nested:
            tokens = NestedTensor([tokens[0, :2], tokens[1]], ragged_dims=(0,))
            mask = NestedTensor([mask[0, :2], mask[1]], ragged_dims=(0,))
        indices = select_msa_row_indices(
            tokens, mask, num_rows=1, gap_token_id=0, generator=torch.Generator().manual_seed(1)
        )
        assert indices.tolist() == ([[1], [1]] if nested else [1])


class TestCategoricalMsaProjection:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_projection_and_gradients(self, dtype: torch.dtype, device: str) -> None:
        torch.manual_seed(1016)
        tol = 1e-12 if dtype == torch.float64 else 1e-4
        tokens = torch.tensor([[[0, 2, 4], [3, 1, 0], [4, 3, 2]]], device=device)
        continuous = torch.randn(1, 3, 3, 2, device=device, dtype=dtype, requires_grad=True)
        weight = torch.randn(4, 7, device=device, dtype=dtype, requires_grad=True)

        ref_cont = continuous.detach().clone().requires_grad_()
        ref_weight = weight.detach().clone().requires_grad_()
        features = torch.cat((F.one_hot(tokens, num_classes=5).to(dtype), ref_cont), dim=-1)

        actual = categorical_msa_projection(tokens, continuous, weight, backend="auto")
        expected = F.linear(features, ref_weight)
        assert actual.dtype == dtype
        torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)

        actual.square().sum().backward()
        expected.square().sum().backward()
        # The fused backward can use TF32 even when this small reference linear uses FP32.
        if continuous.is_cuda and dtype == torch.float32 and torch.get_float32_matmul_precision() != "highest":
            tol = 5e-3
        torch.testing.assert_close(continuous.grad, ref_cont.grad, rtol=tol, atol=tol)
        torch.testing.assert_close(weight.grad, ref_weight.grad, rtol=tol, atol=tol)


class TestOuterProductMean:
    @pytest.mark.parametrize("divide_before", [False, True])
    def test_ignores_masked_nonfinite_rows(self, divide_before: bool, device: str) -> None:
        msa = torch.tensor(
            [[[[1.0, 2.0], [torch.nan, torch.inf]], [[0.5, -1.0], [2.0, 1.5]]]],
            device=device,
            dtype=torch.float32,
            requires_grad=True,
        )
        mask = torch.tensor([[[True, False], [True, True]]], device=device)
        options = {
            "msa_norm_weight": torch.ones(2, device=device),
            "msa_norm_bias": torch.zeros(2, device=device),
            "left_weight": torch.eye(2, device=device),
            "right_weight": torch.eye(2, device=device),
            "output_weight": torch.tensor([[1.0, 2.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0]], device=device),
            "output_bias": torch.zeros(2, device=device),
            "msa_norm_eps": 1e-5,
            "denominator_eps": 1e-3,
            "divide_before_projection": divide_before,
            "clamp_denominator": not divide_before,
        }

        actual = outer_product_mean(msa, mask, **options)
        cleaned = torch.where(mask[..., None], msa.detach(), 0.0)
        expected = outer_product_mean(cleaned, mask, **options)
        assert actual.shape == (1, 2, 2, 2)
        torch.testing.assert_close(actual, expected)

        grad = torch.autograd.grad(actual.square().sum(), msa)[0]
        assert torch.isfinite(grad).all()
        assert torch.equal(grad[~mask], torch.zeros_like(grad[~mask]))
