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

r"""Behaviour of ofoldx.modules.embedding.factorized: factorized pair-and-token linear projection."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from ofoldx.modules.embedding.factorized import FactorizedPairLinear

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


class TestFactorizedPairLinear:
    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("bias", [False, True])
    def test_matches_packed_linear(self, dtype: torch.dtype, bias: bool) -> None:
        torch.manual_seed(1016)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tol = {torch.float64: 1e-12, torch.float32: 2e-3, torch.float16: 5e-3, torch.bfloat16: 3e-2}[dtype]
        pair_prefix_size = 3
        pair = torch.randn(2, 4, 4, 5, device=device, dtype=dtype, requires_grad=True)
        token = torch.randn(2, 4, 3, device=device, dtype=dtype, requires_grad=True)
        projection = FactorizedPairLinear(
            pair_size=5,
            token_size=3,
            output_size=7,
            pair_prefix_size=pair_prefix_size,
            bias=bias,
            backend="auto",
        ).to(device=device, dtype=dtype)

        left = token.detach().unsqueeze(-2).expand(-1, -1, 4, -1)
        right = token.detach().unsqueeze(-3).expand(-1, 4, -1, -1)
        packed = torch.cat(
            (pair.detach()[..., :pair_prefix_size], left, right, pair.detach()[..., pair_prefix_size:]), dim=-1
        )

        actual = projection(pair, token)
        expected = F.linear(packed, projection.weight, projection.bias)
        assert actual.dtype == dtype and projection.weight.shape == (7, 11)
        torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)

        grads = torch.autograd.grad(actual.float().square().sum(), (pair, token, projection.weight))
        assert all(torch.isfinite(g).all() for g in grads)
