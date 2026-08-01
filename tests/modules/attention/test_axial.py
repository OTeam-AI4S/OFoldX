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

r"""Axial attention, independent batches and evaluation chunks."""

from __future__ import annotations

import pytest
import torch

from ofoldx.modules.attention.axial import (
    Attention,
    AxialMsaColumnAttention,
    AxialMsaColumnGlobalAttention,
    AxialMsaRowAttentionWithBias,
    AxialTransition,
    BiasedAxialAttention,
    BiasedUntiedAxialAttention,
)
from ofoldx.modules.pair import LengthNormalizedTriangleMultiplication


class TestAxialAttention:
    @pytest.mark.parametrize("size", [2, 3], ids=["silent-broadcast", "incompatible-shapes"])
    def test_independent_biases(self, size: int) -> None:
        torch.manual_seed(1016)
        module = BiasedUntiedAxialAttention(4, 3, 2, 2).double()
        torch.nn.init.eye_(module.output_projection.weight)
        pair = torch.randn(2, size, size, 4, dtype=torch.float64)
        bias = torch.randn(2, size, size, 3, dtype=torch.float64)
        expected = torch.cat([module(x, b) for x, b in zip(pair.split(1), bias.split(1))])
        torch.testing.assert_close(module(pair, bias), expected)


class TestAxialBackend:
    def test_backend_propagation(self) -> None:
        module = AxialMsaRowAttentionWithBias(4, 3, 2, 2, backend="eager")
        assert module.backend == "eager"
        assert module.msa_norm.backend == "eager"
        assert module.pair_norm.backend == "eager"
        transition = AxialTransition(4, 2, backend="eager")
        assert transition.input_norm.backend == "eager"


class TestAxialChunks:
    @pytest.mark.parametrize(
        "layer",
        [
            AxialTransition,
            Attention,
            AxialMsaColumnAttention,
            AxialMsaColumnGlobalAttention,
            LengthNormalizedTriangleMultiplication,
            BiasedAxialAttention,
        ],
    )
    def test_autocast(self, layer: type[torch.nn.Module]) -> None:
        torch.manual_seed(1016)
        pair = torch.randn(3, 5, 5, 4)
        if layer is Attention:
            module = layer(4, 4, 2, 2, 4)
            inputs = (pair[:, 0], pair[:, 1], pair[:, 2])
        elif layer is BiasedAxialAttention:
            module = layer(4, 4, 2, 2)
            inputs = (pair, pair)
        elif layer is LengthNormalizedTriangleMultiplication:
            module = layer(4, 2, direction="outgoing")
            inputs = (pair,)
        else:
            module = layer(4, 2)
            inputs = (pair,)
        torch.nn.init.eye_(module.output_projection.weight)
        module.eval()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            expected = module(*inputs)
            actual = module(*inputs, chunk_size=2)
        assert actual.dtype == torch.bfloat16
        torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.03)

    def test_unnormalized_bias_chunks(self) -> None:
        module = BiasedAxialAttention(4, 3, 2, 2, use_norm_bias=False).double().eval()
        torch.nn.init.eye_(module.output_projection.weight)
        pair = torch.randn(2, 5, 5, 4, dtype=torch.float64)
        bias = torch.randn(2, 5, 5, 3, dtype=torch.float64)
        torch.testing.assert_close(module(pair, bias, chunk_size=2), module(pair, bias, chunk_size=5))

    def test_row_and_token_chunks(self) -> None:
        torch.manual_seed(1016)
        module = AxialMsaRowAttentionWithBias(4, 3, 2, 2, normalize_by_msa_depth=True).double().eval()
        torch.nn.init.eye_(module.output_projection.weight)
        msa = torch.randn(2, 5, 7, 4, dtype=torch.float64, requires_grad=True)
        pair = torch.randn(2, 7, 7, 3, dtype=torch.float64, requires_grad=True)
        expected = module(msa, pair)
        actual = module(msa, pair, msa_row_chunk_size=2, token_chunk_size=3)
        torch.testing.assert_close(actual, expected)
        grad = torch.randn_like(expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual, (msa, pair), grad),
            torch.autograd.grad(expected, (msa, pair), grad),
        )
