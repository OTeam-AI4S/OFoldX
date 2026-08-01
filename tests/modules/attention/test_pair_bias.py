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
from danling.tensors import NestedTensor

from ofoldx.modules.attention.pair_bias import (
    PairBiasedSelfAttention,
    PerBlockPairBiasProjection,
)

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


class TestPerBlockPairBiasProjection:
    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("num_blocks", [0, 2])
    def test_dense_projection_gradients(self, dtype: torch.dtype, num_blocks: int) -> None:
        fill = torch.nan if num_blocks == 0 else 0.5
        pair = (
            torch.full((2, 4, 5, 8), fill, dtype=dtype, requires_grad=True)
            if num_blocks == 0
            else torch.randn(2, 4, 5, 8, dtype=dtype, requires_grad=True)
        )
        projection = PerBlockPairBiasProjection(
            pair_size=8, num_blocks=num_blocks, num_attention_heads=2, backend="eager"
        ).to(dtype=dtype)

        output = projection(pair)
        assert output.shape == (2, 4, 5, num_blocks * 2) and output.dtype == dtype
        gradient = torch.autograd.grad(output.float().sum(), pair)[0]
        assert torch.isfinite(gradient).all()
        if num_blocks == 0:
            torch.testing.assert_close(gradient, torch.zeros_like(pair), rtol=0, atol=0)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("num_blocks", [0, 2])
    def test_ragged_projection_gradients(self, dtype: torch.dtype, num_blocks: int) -> None:
        parts = [
            (
                torch.full((r, c, 8), torch.nan, dtype=dtype, requires_grad=True)
                if num_blocks == 0
                else torch.randn(r, c, 8, dtype=dtype, requires_grad=True)
            )
            for r, c in ((3, 4), (5, 6))
        ]
        pair = NestedTensor(parts, ragged_dims=(0, 1))
        projection = PerBlockPairBiasProjection(
            pair_size=8, num_blocks=num_blocks, num_attention_heads=2, backend="eager"
        ).to(dtype)

        output = projection(pair)
        for actual, original in zip(output.unbind(0), parts, strict=True):
            assert actual.shape == (*original.shape[:-1], num_blocks * 2)
        gradients = torch.autograd.grad(output.values().sum(), parts)
        assert all(torch.isfinite(g).all() for g in gradients)


class TestPairBiasedSelfAttention:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_forward_and_gradients(self, dtype: torch.dtype) -> None:
        torch.manual_seed(1016)
        attention = PairBiasedSelfAttention(hidden_size=8, pair_size=4, num_attention_heads=2, backend="eager").to(
            dtype=dtype
        )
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
        attention = PairBiasedSelfAttention(hidden_size=8, pair_size=4, num_attention_heads=2, backend="sdpa").eval()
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

    def test_nested_parity(self) -> None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        module = PairBiasedSelfAttention(hidden_size=8, pair_size=8, num_attention_heads=2, backend="auto").to(device)
        lengths = (2, 3)
        hidden_parts = [torch.randn(n, 8, device=device, requires_grad=True) for n in lengths]
        pair_parts = [torch.randn(n, n, 8, device=device, requires_grad=True) for n in lengths]
        mask_parts = [torch.ones(n, n, device=device, dtype=torch.bool) for n in lengths]

        actual = module(
            NestedTensor(hidden_parts, ragged_dims=(0,)),
            NestedTensor(pair_parts, ragged_dims=(0, 1)),
            NestedTensor(mask_parts, ragged_dims=(0, 1)),
        )
        with torch.no_grad():
            expected = [module(eh, ep, em) for eh, ep, em in zip(hidden_parts, pair_parts, mask_parts, strict=True)]
        for out_part, ref_part in zip(torch.unbind(actual), expected, strict=True):
            torch.testing.assert_close(out_part, ref_part, rtol=1e-4, atol=1e-4)
        grads = torch.autograd.grad(actual.values().sum(), (*hidden_parts, *pair_parts))
        assert all(torch.isfinite(g).all() for g in grads)
