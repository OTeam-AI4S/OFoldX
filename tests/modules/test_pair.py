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
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

# For additional terms and clarifications, please refer to our License FAQ at:
# <https://ofoldx.valtech.ai/about/license-faq/>.

from __future__ import annotations

from copy import deepcopy
from typing import Literal

import pytest
import torch
import torch.nn.functional as F

from ofoldx.modules.pair import (
    LengthNormalizedTriangleMultiplication,
    LineDropoutTrianglePairUpdateBlock,
    TriangleMultiplication,
    TrianglePairUpdateBlock,
    TrianglePairUpdateStack,
)


def make_stack(block: type[TrianglePairUpdateBlock] = TrianglePairUpdateBlock) -> TrianglePairUpdateStack:
    return TrianglePairUpdateStack(
        num_blocks=2,
        pair_size=4,
        triangle_multiplication_hidden_size=4,
        triangle_attention_head_size=2,
        num_triangle_attention_heads=2,
        dropout=0.0,
        block=block,
    )


class TestTriangleMultiplication:
    @pytest.mark.parametrize(
        ("direction", "equation"),
        [("outgoing", "...ikh,...jkh->...ijh"), ("incoming", "...kih,...kjh->...ijh")],
    )
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_directions_mask_and_gradients(
        self, direction: Literal["incoming", "outgoing"], equation: str, dtype: torch.dtype
    ) -> None:
        torch.manual_seed(1016)
        module = TriangleMultiplication(pair_size=4, hidden_size=3, direction=direction, projection_bias=True).to(
            dtype=dtype
        )
        pair = torch.randn(1, 3, 3, 4, dtype=dtype, requires_grad=True)
        pair_mask = torch.tensor([[[True, True, False], [True, False, True], [False, True, True]]])

        output = module(pair, pair_mask)
        normed = F.layer_norm(pair, (4,), module.input_norm.weight, module.input_norm.bias, module.input_norm.eps)
        left = module.left_projection(normed) * torch.sigmoid(module.left_gate_projection(normed))
        right = module.right_projection(normed) * torch.sigmoid(module.right_gate_projection(normed))
        keep = pair_mask.unsqueeze(-1)
        contracted = torch.einsum(equation, left * keep, right * keep)
        contracted = F.layer_norm(
            contracted, (3,), module.output_norm.weight, module.output_norm.bias, module.output_norm.eps
        )
        expected = module.output_projection(contracted) * torch.sigmoid(module.gate_projection(normed))

        torch.testing.assert_close(output, expected)
        operands = (pair, *module.parameters())
        for got, want in zip(
            torch.autograd.grad(output.sum(), operands, retain_graph=True),
            torch.autograd.grad(expected.sum(), operands),
            strict=True,
        ):
            torch.testing.assert_close(got, want)


class TestLengthNormalizedTriangleMultiplication:
    @pytest.mark.parametrize("direction", ["outgoing", "incoming"])
    def test_matches_length_scaled_base(self, direction: Literal["incoming", "outgoing"]) -> None:
        torch.manual_seed(1016)
        variant = LengthNormalizedTriangleMultiplication(
            pair_size=4, hidden_size=3, direction=direction, projection_bias=True
        ).eval()
        base = TriangleMultiplication(pair_size=4, hidden_size=3, direction=direction, projection_bias=True).eval()
        base.load_state_dict(variant.state_dict())
        length = 5.0
        with torch.no_grad():
            base.right_projection.weight.div_(length)
            base.right_projection.bias.div_(length)
        pair = torch.randn(2, 5, 5, 4)
        torch.testing.assert_close(variant(pair), base(pair))


class TestTrianglePairUpdateStack:
    @pytest.mark.parametrize("block_type", [TrianglePairUpdateBlock, LineDropoutTrianglePairUpdateBlock])
    def test_block_variants_and_gradients(self, block_type: type[TrianglePairUpdateBlock]) -> None:
        pair = torch.randn(1, 3, 3, 4, requires_grad=True)
        mask = torch.tensor([[[True, True, False], [True, True, False], [False, False, False]]])
        output = make_stack(block_type).train()(pair, pair_mask=mask)
        assert output.shape == pair.shape and torch.isfinite(output).all()
        output.sum().backward()
        assert pair.grad is not None and torch.isfinite(pair.grad).all()

    def test_block_hooks(self) -> None:
        stack = make_stack().eval()
        pair = torch.randn(1, 3, 3, 4)
        with stack.blocks[-1].register_forward_hook(lambda module, args, output: torch.zeros_like(output)):
            torch.testing.assert_close(stack(pair), torch.zeros_like(pair))

    def test_gradient_checkpointing(self, enable_checkpointing) -> None:
        reference = make_stack()
        checkpointed = deepcopy(reference)
        enable_checkpointing(checkpointed)
        ref_pair = torch.randn(1, 3, 3, 4, requires_grad=True)
        ckpt_pair = ref_pair.detach().clone().requires_grad_()

        ref_out = reference(ref_pair)
        ckpt_out = checkpointed(ckpt_pair)
        ref_out.sum().backward()
        ckpt_out.sum().backward()

        torch.testing.assert_close(ckpt_out, ref_out)
        torch.testing.assert_close(ckpt_pair.grad, ref_pair.grad)
