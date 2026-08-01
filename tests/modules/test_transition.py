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

import torch

from ofoldx.modules.transition import (
    ConditionedTransition,
    FeedForwardTransition,
    Transition,
    TripleProductConditionedTransition,
)


class TestTransition:
    def test_swiglu_and_feed_forward(self) -> None:
        hidden = torch.randn(2, 3, 8, requires_grad=True)
        swiglu = Transition(hidden_size=8, expansion=2, backend="eager")
        output = swiglu(hidden)
        torch.testing.assert_close(output, swiglu.feed_forward(swiglu.input_norm(hidden)))

        mask = torch.tensor([[True, True, False], [True, False, True]])
        ff = FeedForwardTransition(hidden_size=8, expansion=2, backend="eager")
        masked_out = ff(hidden, mask=mask)
        assert torch.count_nonzero(masked_out[~mask]) == 0

        (output.sum() + masked_out.sum()).backward()
        assert hidden.grad is not None and torch.isfinite(hidden.grad).all()


class TestConditionedTransition:
    def test_double_and_triple_product(self) -> None:
        hidden = torch.randn(2, 3, 8, requires_grad=True)
        conditioning = torch.randn(2, 3, 4, requires_grad=True)

        double = ConditionedTransition(hidden_size=8, conditioning_size=4, expansion=2, backend="eager")
        double_out = double(hidden, conditioning)
        expected_double = double.feed_forward(double.conditioned_norm(hidden, conditioning)) * torch.sigmoid(
            double.conditioning_gate_projection(conditioning)
        )
        torch.testing.assert_close(double_out, expected_double)

        triple = TripleProductConditionedTransition(hidden_size=8, conditioning_size=4, expansion=2, backend="eager")
        triple_out = triple(hidden, conditioning)
        assert triple_out.shape == hidden.shape and torch.isfinite(triple_out).all()

        grads = torch.autograd.grad(double_out.sum() + triple_out.sum(), (hidden, conditioning))
        assert all(torch.isfinite(g).all() for g in grads)
