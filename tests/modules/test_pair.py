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

from copy import deepcopy
from typing import Literal

import pytest
import torch
import torch.nn.functional as F

from ofoldx.modules.pair import (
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
        backend="eager",
    )


class TestTriangleMultiplication:
    @pytest.mark.parametrize(
        ("direction", "equation"),
        [("outgoing", "...ikh,...jkh->...ijh"), ("incoming", "...kih,...kjh->...ijh")],
    )
    @pytest.mark.parametrize(
        ("device", "backend", "dtype"),
        [
            ("cpu", "eager", torch.float32),
            pytest.param(
                "cuda",
                "auto",
                torch.float64,
                marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
            ),
        ],
    )
    def test_directions_mask_and_gradients(
        self, direction: Literal["incoming", "outgoing"], equation: str, device: str, backend: str, dtype: torch.dtype
    ) -> None:
        torch.manual_seed(1016)
        module = TriangleMultiplication(
            pair_size=4, hidden_size=3, direction=direction, projection_bias=True, backend=backend
        ).to(device=device, dtype=dtype)
        pair = torch.randn(1, 3, 3, 4, device=device, dtype=dtype, requires_grad=True)
        pair_mask = torch.tensor([[[True, True, False], [True, False, True], [False, True, True]]], device=device)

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


class TestTrianglePairUpdateStack:
    @pytest.mark.parametrize("block_type", [TrianglePairUpdateBlock, LineDropoutTrianglePairUpdateBlock])
    def test_block_variants_and_gradients(self, block_type: type[TrianglePairUpdateBlock]) -> None:
        pair = torch.randn(1, 3, 3, 4, requires_grad=True)
        mask = torch.tensor([[[True, True, False], [True, True, False], [False, False, False]]])
        output = make_stack(block_type).train()(pair, pair_mask=mask)
        assert output.shape == pair.shape and torch.isfinite(output).all()
        output.sum().backward()
        assert pair.grad is not None and torch.isfinite(pair.grad).all()

    def test_gradient_checkpointing(self, enable_checkpointing) -> None:
        eager = make_stack()
        checkpointed = deepcopy(eager)
        enable_checkpointing(checkpointed)
        eager_pair = torch.randn(1, 3, 3, 4, requires_grad=True)
        ckpt_pair = eager_pair.detach().clone().requires_grad_()

        eager_out = eager(eager_pair)
        ckpt_out = checkpointed(ckpt_pair)
        eager_out.sum().backward()
        ckpt_out.sum().backward()

        torch.testing.assert_close(ckpt_out, eager_out)
        torch.testing.assert_close(ckpt_pair.grad, eager_pair.grad)
