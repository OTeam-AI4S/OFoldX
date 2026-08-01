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

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from ofoldx.errors import InvalidRequestError
from ofoldx.modules.backend.oops import OOpsUnsupportedError
from ofoldx.modules.feed_forward import FeedForward, SwiGluFeedForward


class TestFeedForward:
    @pytest.mark.parametrize("depth", [0, -1])
    def test_invalid_hidden_depth(self, depth: int) -> None:
        with pytest.raises(ValueError, match="num_hidden_layers must be positive"):
            FeedForward(3, 5, 2, num_hidden_layers=depth)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("activation", ["relu", "gelu"])
    @pytest.mark.parametrize("depth", [1, 2])
    @pytest.mark.parametrize("training", [False, True])
    def test_depth_activation_and_dropout(
        self, dtype: torch.dtype, activation: str, depth: int, training: bool
    ) -> None:
        module = (
            FeedForward(3, 5, 2, num_hidden_layers=depth, dropout=0.4, activation=activation).to(dtype).train(training)
        )
        hidden = torch.randn(2, 4, 3, dtype=dtype, requires_grad=True)

        torch.manual_seed(1016)
        actual = module(hidden)
        torch.manual_seed(1016)
        expected = hidden
        stages = [module.input_projection, *module.intermediate_projections]
        for layer in stages:
            expected = F.dropout(F.linear(expected, layer.weight, layer.bias), p=0.4, training=training)
            expected = module.activation(expected)
        expected = F.linear(expected, module.output_projection.weight, module.output_projection.bias)

        torch.testing.assert_close(actual, expected)
        grads = torch.autograd.grad(actual.sum(), (hidden, *module.parameters()))
        assert all(torch.isfinite(g).all() for g in grads)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("norm_type", [nn.Identity, nn.LayerNorm, nn.BatchNorm1d])
    @pytest.mark.parametrize(("hidden_bias", "output_bias"), [(False, True), (True, False)])
    def test_norm_and_output_bias(
        self, dtype: torch.dtype, norm_type: type[nn.Module], hidden_bias: bool, output_bias: bool
    ) -> None:
        module = (
            FeedForward(
                3,
                5,
                2,
                num_hidden_layers=2,
                bias=hidden_bias,
                output_bias=output_bias,
                norm=norm_type,
            )
            .to(dtype)
            .train()
        )
        assert (module.input_projection.bias is not None) is hidden_bias
        assert (module.output_projection.bias is not None) is output_bias

        hidden = torch.randn(6, 3, dtype=dtype, requires_grad=True)
        output = module(hidden)
        assert output.shape == (6, 2)
        if norm_type is nn.BatchNorm1d:
            assert int(module.input_norm.num_batches_tracked.item()) == 1
        grads = torch.autograd.grad(output.sum(), (hidden, *module.parameters()))
        assert all(torch.isfinite(g).all() for g in grads)


class TestSwiGluFeedForward:
    @pytest.mark.parametrize(
        ("bias", "output_size"), [(False, None), (True, None), (False, 2)], ids=["plain", "bias", "resized"]
    )
    def test_invalid_backend(self, bias: bool, output_size: int | None) -> None:
        with pytest.raises(ValueError, match="unsupported backend"):
            SwiGluFeedForward(3, 5, output_size, bias=bias, backend="unknown")

    def test_explicit_oops_float64(self) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        module = SwiGluFeedForward(3, 5, backend="oops").to(device=device, dtype=torch.float64)
        hidden = torch.ones(2, 3, device=device, dtype=torch.float64)
        with pytest.raises((OOpsUnsupportedError, InvalidRequestError)):
            module(hidden)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
    @pytest.mark.parametrize("output_size", [None, 2])
    @pytest.mark.parametrize("bias", [False, True])
    def test_forward_and_gradients(self, dtype: torch.dtype, output_size: int | None, bias: bool) -> None:
        module = SwiGluFeedForward(3, 5, output_size, bias=bias, backend="eager").to(dtype)
        hidden = torch.randn(4, 3, dtype=dtype, requires_grad=True)

        actual = module(hidden)
        expected = F.linear(
            F.silu(F.linear(hidden, module.gate_projection.weight, module.gate_projection.bias))
            * F.linear(hidden, module.value_projection.weight, module.value_projection.bias),
            module.output_projection.weight,
            module.output_projection.bias,
        )
        torch.testing.assert_close(actual, expected)
        operands = (hidden, *module.parameters())
        grad = torch.randn_like(expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual, operands, grad), torch.autograd.grad(expected, operands, grad)
        )
