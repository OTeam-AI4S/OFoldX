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

r"""Behaviour of ofoldx.modules.attention.triangle: triangle self-attention over pair representations."""

from __future__ import annotations

import pytest
import torch
from danling.tensors import NestedTensor

from ofoldx.modules.attention.triangle import TriangleAttention

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


class TestTriangleAttention:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_forward_and_gradients(self, dtype: torch.dtype) -> None:
        torch.manual_seed(1016)
        module = TriangleAttention(pair_size=8, head_size=4, num_attention_heads=2, backend="eager").to(dtype=dtype)
        pair = torch.randn(2, 4, 4, 8, dtype=dtype, requires_grad=True)
        mask = torch.ones(2, 4, 4, dtype=torch.bool)
        mask[:, 0, :] = False
        mask[:, 1, 2] = False

        output = module(pair, mask)
        assert output.shape == pair.shape and output.dtype == dtype
        assert torch.isfinite(output).all()

        output.float().square().sum().backward()
        assert pair.grad is not None and torch.isfinite(pair.grad).all()

    def test_shared_bias_couples_rows(self) -> None:
        torch.manual_seed(1016)
        module = TriangleAttention(pair_size=8, head_size=4, num_attention_heads=2, backend="sdpa").eval()
        pair = torch.randn(1, 5, 5, 8)

        with torch.no_grad():
            baseline = module(pair)
            perturbed = pair.clone()
            perturbed[0, 0] = torch.randn(5, 8)
            updated = module(perturbed)

        assert not torch.allclose(baseline[0, 2], updated[0, 2], atol=1e-6)
        torch.testing.assert_close(baseline[0, 2, 1:], updated[0, 2, 1:], atol=1e-6, rtol=0)

    def test_transposed_bias_pair_dims(self) -> None:
        torch.manual_seed(1016)
        ordinary = TriangleAttention(pair_size=4, head_size=2, num_attention_heads=2, backend="eager").eval()
        transposed = TriangleAttention(
            pair_size=4, head_size=2, num_attention_heads=2, bias_pair_dims=(-2, -3), backend="eager"
        ).eval()
        transposed.load_state_dict(ordinary.state_dict())

        pair = torch.randn(1, 4, 4, 4)
        symmetric = 0.5 * (pair + pair.transpose(-3, -2))
        torch.testing.assert_close(ordinary(symmetric), transposed(symmetric))
        assert not torch.allclose(ordinary(pair), transposed(pair))

    def test_nested_parity(self) -> None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        module = TriangleAttention(pair_size=8, head_size=4, num_attention_heads=2, backend="auto").to(device)
        lengths = (2, 3)
        pair_parts = [torch.randn(n, n, 8, device=device, requires_grad=True) for n in lengths]
        mask_parts = [torch.ones(n, n, device=device, dtype=torch.bool) for n in lengths]

        actual = module(
            NestedTensor(pair_parts, ragged_dims=(0, 1)),
            NestedTensor(mask_parts, ragged_dims=(0, 1)),
        )
        with torch.no_grad():
            expected = [module(el, em) for el, em in zip(pair_parts, mask_parts, strict=True)]
        for out_part, ref_part in zip(torch.unbind(actual), expected, strict=True):
            torch.testing.assert_close(out_part, ref_part, rtol=1e-4, atol=1e-4)
        grads = torch.autograd.grad(actual.values().sum(), pair_parts)
        assert all(torch.isfinite(g).all() for g in grads)
