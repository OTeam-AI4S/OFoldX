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

r"""Projected attention values, masks, biases, and gradients."""

from __future__ import annotations

import pytest
import torch

from ofoldx.functions.attention.core import projected_attention


class TestProjectedAttention:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_attention_and_jvp(self, dtype: torch.dtype, device: str) -> None:
        query, key, value, tangent = torch.randn(4, 1, 2, 3, 4, dtype=dtype, device=device).unbind()

        def attend(x: torch.Tensor) -> torch.Tensor:
            return projected_attention(x, key, value)

        def reference(x: torch.Tensor) -> torch.Tensor:
            return (x @ key.mT * 0.5).softmax(-1) @ value

        torch.testing.assert_close(
            torch.func.jvp(attend, (query,), (tangent,)),
            torch.func.jvp(reference, (query,), (tangent,)),
        )

    def test_fully_masked_rows(self, device: str) -> None:
        query, key, value = torch.randn(3, 1, 2, 2, 4, device=device, dtype=torch.float64, requires_grad=True).unbind()
        mask = torch.tensor([[False, False], [True, True]], device=device)
        output, weights = projected_attention(query, key, value, attention_mask=mask, return_weights=True)

        valid = (query[..., 1:, :] @ key.mT * 0.5).softmax(-1)
        expected_weights = torch.cat((torch.zeros_like(valid), valid), dim=-2)
        expected = (expected_weights @ value, expected_weights)
        torch.testing.assert_close((output, weights), expected)

        grads = torch.autograd.grad(output[..., 0, :].sum(), (query, key, value), retain_graph=True)
        assert all(torch.count_nonzero(grad) == 0 for grad in grads)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_preserves_float32_bias(self, dtype: torch.dtype, device: str) -> None:
        query = torch.zeros(2, 1, 2, 16, dtype=dtype, device=device)
        value = torch.zeros_like(query)
        value[..., 1, :] = 1
        bias = torch.tensor([10000.0, 10001.0], dtype=torch.float32, device=device).expand(2, 1, 2, 2)

        actual = projected_attention(query, query, value, biases=(bias,))
        torch.testing.assert_close(actual, torch.full_like(query, 0.73105858))
