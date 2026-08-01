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

r"""Pair masks and normalized pair projections."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from ofoldx.functions.pair import (
    banded_pair_mask,
    pair_mask_from_msa_mask,
    pair_mask_from_token_mask,
    pair_norm_projection,
    triangle_multiplication,
)


class TestPairMasks:
    def test_token_and_msa_masks(self) -> None:
        expected = torch.tensor([[[False, False, False], [False, True, True], [False, True, True]]])
        assert torch.equal(pair_mask_from_token_mask(torch.tensor([[False, True, True]])), expected)
        assert torch.equal(
            pair_mask_from_msa_mask(torch.tensor([[[False, True, False], [False, False, True]]])), expected
        )

    def test_banded_mask(self) -> None:
        expected = torch.ones(2, 5, 5, dtype=torch.bool).tril(1).triu(-1)
        assert torch.equal(banded_pair_mask(torch.empty(2, 5), 1), expected)
        with pytest.raises(ValueError, match="half_window"):
            banded_pair_mask(torch.zeros(1, 3), -1)


class TestPairNormProjection:
    @pytest.mark.parametrize("output_layout", ["head_last", "head_major"])
    @pytest.mark.parametrize("has_bias", [False, True])
    def test_projection_layouts_and_gradients(self, output_layout: str, has_bias: bool, device: str) -> None:
        torch.manual_seed(1016)
        pair = torch.randn(2, 3, 5, 8, device=device, dtype=torch.float64, requires_grad=True)
        scale = torch.randn(8, device=device, dtype=torch.float64, requires_grad=True)
        bias = torch.randn_like(scale, requires_grad=True) if has_bias else None
        weight = (0.1 * torch.randn(64, 8, device=device, dtype=torch.float64)).requires_grad_()

        actual = pair_norm_projection(pair, scale, bias, weight, output_layout=output_layout, backend="auto")
        expected = F.linear(F.layer_norm(pair, (8,), scale, bias), weight)
        if output_layout == "head_major":
            expected = expected.movedim(-1, -3)
            assert actual.is_contiguous()
        torch.testing.assert_close(actual, expected)

        inputs = (pair, scale, weight) if bias is None else (pair, scale, bias, weight)
        grad = torch.randn_like(actual)
        torch.testing.assert_close(
            torch.autograd.grad(actual, inputs, grad),
            torch.autograd.grad(expected, inputs, grad),
        )


class TestTriangleMultiplication:
    def test_non_affine_output(self, device: str) -> None:
        rows = torch.tensor([[1.0, -1, 1, -1], [1.0, 1, -1, -1], [-1.0, 1, -1, 1]], device=device)
        pair = rows[None, :, None, :].expand(1, 3, 3, 4).contiguous()
        identity = torch.eye(4, device=device)
        gate = torch.zeros_like(identity)
        output = triangle_multiplication(
            pair,
            None,
            direction="outgoing",
            input_norm_weight=torch.ones(4, device=device),
            input_norm_bias=torch.zeros(4, device=device),
            left_value_weight=identity,
            left_gate_weight=gate,
            right_value_weight=identity,
            right_gate_weight=gate,
            output_norm_weight=None,
            output_norm_bias=None,
            output_weight=identity,
            output_gate_weight=gate,
            input_norm_eps=1e-5,
            output_norm_eps=1e-5,
        )
        value = F.layer_norm(pair, (4,)) * 0.5
        expected = F.layer_norm(torch.einsum("bikh,bjkh->bijh", value, value), (4,)) * 0.5
        torch.testing.assert_close(output, expected)
