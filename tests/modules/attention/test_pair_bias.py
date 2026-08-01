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

r"""Behaviour of ofoldx.modules.attention.pair_bias: per-block bias projection and pair-biased self-attention."""

from __future__ import annotations

import pytest
import torch

from ofoldx.modules.attention.pair_bias import (
    PairBiasedSelfAttention,
    PerBlockPairBiasProjection,
)

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


class TestPerBlockPairBiasProjection:
    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("num_blocks", [0, 2])
    def test_projection_and_gradients(self, dtype: torch.dtype, num_blocks: int) -> None:
        torch.manual_seed(1016)
        pair = (
            torch.full((2, 4, 5, 8), torch.nan, dtype=dtype, requires_grad=True)
            if num_blocks == 0
            else torch.randn(2, 4, 5, 8, dtype=dtype, requires_grad=True)
        )
        projection = PerBlockPairBiasProjection(pair_size=8, num_blocks=num_blocks, num_attention_heads=2).to(
            dtype=dtype
        )

        with torch.no_grad():
            for norm in projection.pair_norms:
                norm.weight.normal_(std=0.3)
                norm.bias.normal_(std=0.3)

        output = projection(pair)
        if num_blocks == 0:
            assert output.shape == (2, 4, 5, 0) and output.dtype == dtype
            gradient = torch.autograd.grad(output.sum(), pair)[0]
            torch.testing.assert_close(gradient, torch.zeros_like(pair), rtol=0, atol=0)
            return

        expected = torch.cat(
            [proj(norm(pair)) for norm, proj in zip(projection.pair_norms, projection.bias_projections, strict=True)],
            dim=-1,
        )
        tol = {torch.float64: 1e-10, torch.float32: 1e-5, torch.float16: 5e-3, torch.bfloat16: 3e-2}[dtype]
        torch.testing.assert_close(output, expected, rtol=tol, atol=tol)
        inputs = (pair, *projection.parameters())
        cotangent = torch.randn_like(output)
        torch.testing.assert_close(
            torch.autograd.grad(output, inputs, cotangent),
            torch.autograd.grad(expected, inputs, cotangent),
            rtol=tol,
            atol=tol,
        )


class TestPairBiasedSelfAttention:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_forward_and_gradients(self, dtype: torch.dtype) -> None:
        torch.manual_seed(1016)
        attention = PairBiasedSelfAttention(hidden_size=8, pair_size=4, num_attention_heads=2).to(dtype=dtype)
        hidden = torch.randn(1, 5, 8, dtype=dtype, requires_grad=True)
        pair = torch.randn(1, 5, 5, 4, dtype=dtype, requires_grad=True)
        mask = torch.tensor([[True, True, True, False, True]]).expand(1, 5, 5)

        output = attention(hidden, pair, mask)
        assert output.shape == hidden.shape and output.dtype == dtype
        assert torch.isfinite(output).all()

        output.float().square().sum().backward()
        assert hidden.grad is not None and torch.isfinite(hidden.grad).all()
        assert pair.grad is not None and torch.isfinite(pair.grad).all()

    def test_pair_bias_couples_row(self) -> None:
        torch.manual_seed(1016)
        attention = PairBiasedSelfAttention(hidden_size=8, pair_size=4, num_attention_heads=2).eval()
        hidden = torch.randn(1, 5, 8)
        pair = torch.randn(1, 5, 5, 4)

        with torch.no_grad():
            baseline = attention(hidden, pair)
            perturbed = pair.clone()
            perturbed[0, 2, 3] = torch.randn(4)
            updated = attention(hidden, perturbed)

        assert not torch.allclose(baseline[0, 2], updated[0, 2], atol=1e-6)
        for query in (0, 1, 3, 4):
            assert torch.allclose(baseline[0, query], updated[0, query], atol=1e-6)
