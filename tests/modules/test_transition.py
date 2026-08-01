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

from ofoldx.modules.transition import (
    ConditionedTransition,
    FeedForwardTransition,
    Transition,
    TripleProductConditionedTransition,
)

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


class TestTransition:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_swiglu_and_feed_forward(self, dtype: torch.dtype) -> None:
        hidden = torch.randn(2, 3, 8, dtype=dtype, requires_grad=True)
        swiglu = Transition(hidden_size=8, expansion=2, backend="eager").to(dtype)
        output = swiglu(hidden)
        torch.testing.assert_close(output, swiglu.feed_forward(swiglu.input_norm(hidden)))

        mask = torch.tensor([[True, True, False], [True, False, True]])
        ff = FeedForwardTransition(hidden_size=8, expansion=2, backend="eager").to(dtype)
        masked_out = ff(hidden, mask=mask)
        assert torch.count_nonzero(masked_out[~mask]) == 0

        (output.sum() + masked_out.sum()).backward()
        assert hidden.grad is not None and torch.isfinite(hidden.grad).all()


class TestConditionedTransition:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_triple_product(self, dtype: torch.dtype) -> None:
        hidden = torch.randn(2, 3, 8, dtype=dtype, requires_grad=True)
        conditioning = torch.randn(2, 3, 4, dtype=dtype, requires_grad=True)
        triple = TripleProductConditionedTransition(8, 4, expansion=2, backend="eager").to(dtype)
        triple_out = triple(hidden, conditioning)
        assert triple_out.shape == hidden.shape and torch.isfinite(triple_out).all()
        grads = torch.autograd.grad(triple_out.sum(), (hidden, conditioning))
        assert all(torch.isfinite(g).all() for g in grads)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_eager_second_derivatives(self, dtype: torch.dtype) -> None:
        torch.manual_seed(1016)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        hidden = torch.randn(2, 3, 8, device=device, dtype=dtype, requires_grad=True)
        conditioning = torch.randn(2, 3, 4, device=device, dtype=dtype, requires_grad=True)
        module = ConditionedTransition(8, 4, backend="eager").to(device=device, dtype=dtype)
        actual = module(hidden, conditioning)

        norm = module.conditioned_norm
        context = F.layer_norm(conditioning, (4,), norm.conditioning_norm.weight)
        scale, shift = F.linear(context, norm.conditioning_projection.weight).chunk(2, dim=-1)
        normalized = F.layer_norm(hidden, (8,)) * torch.sigmoid(scale + norm.conditioning_scale_bias) + shift
        ff = module.feed_forward
        gate = F.silu(F.linear(normalized, ff.gate_projection.weight))
        value = F.linear(normalized, ff.value_projection.weight)
        projection = module.conditioning_gate_projection
        expected = F.linear(gate * value, ff.output_projection.weight) * torch.sigmoid(
            F.linear(conditioning, projection.weight, projection.bias)
        )
        torch.testing.assert_close(actual, expected)
        inputs = (hidden, conditioning)
        seed = torch.randn_like(actual)
        grads = torch.autograd.grad(actual, inputs, seed, create_graph=True)
        reference = torch.autograd.grad(expected, inputs, seed, create_graph=True)
        torch.testing.assert_close(grads, reference)
        vector = torch.randn_like(hidden)
        torch.testing.assert_close(
            torch.autograd.grad(grads[0], inputs, vector), torch.autograd.grad(reference[0], inputs, vector)
        )
