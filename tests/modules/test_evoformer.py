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

import pytest
import torch
from torch import nn

from ofoldx.modules.evoformer import (
    EvoformerBlock,
    EvoformerMsaBlock,
    EvoformerStack,
    ExtraMsaTrackBlock,
    OuterProductFirstEvoformerBlock,
)


def stack_kwargs(*, num_blocks: int = 1) -> dict:
    return {
        "num_blocks": num_blocks,
        "msa_size": 8,
        "pair_size": 4,
        "outer_product_hidden_size": 4,
        "num_msa_row_attention_heads": 2,
        "num_msa_column_attention_heads": 4,
        "triangle_multiplication_outgoing_hidden_size": 3,
        "triangle_multiplication_incoming_hidden_size": 5,
        "triangle_attention_head_size": 2,
        "num_triangle_attention_starting_node_heads": 2,
        "num_triangle_attention_ending_node_heads": 3,
        "msa_transition_expansion": 2,
        "pair_transition_expansion": 2,
        "msa_dropout": 0.0,
        "pair_dropout": 0.0,
    }


class TestEvoformerBlock:
    @pytest.mark.parametrize(
        ("block_type", "expected_msa", "expected_pair", "expected_grads"),
        [(EvoformerBlock, 5.0, 56.0, (21.0, 23.0)), (OuterProductFirstEvoformerBlock, 9.0, 14.0, (13.0, 3.0))],
    )
    def test_update_schedule_order(
        self,
        block_type: type[EvoformerBlock],
        expected_msa: float,
        expected_pair: float,
        expected_grads: tuple[float, float],
    ) -> None:
        class MsaStep(nn.Module):
            def __init__(self, **kwargs) -> None:
                super().__init__()

            def forward(self, msa, pair, *, msa_mask, pair_mask):
                return msa + pair

        class OuterStep(nn.Module):
            def forward(self, msa, msa_mask):
                return msa.square()

        class PairStep(nn.Module):
            def forward(self, pair, *, pair_mask):
                return 2 * pair

        kwargs = stack_kwargs()
        kwargs.pop("num_blocks")
        block = block_type(msa_block=MsaStep, **kwargs)
        block.outer_product_mean = OuterStep()  # type: ignore[assignment]
        block.pair_block = PairStep()  # type: ignore[assignment]

        msa = torch.full((1, 1, 1, 1), 2.0, requires_grad=True)
        pair = torch.full((1, 1, 1, 1), 3.0, requires_grad=True)
        out_msa, out_pair = block(
            msa, pair, msa_mask=torch.ones(1, 1, 1), pair_mask=torch.ones(1, 1, 1, dtype=torch.bool)
        )
        torch.testing.assert_close(out_msa, torch.full_like(msa, expected_msa))
        torch.testing.assert_close(out_pair, torch.full_like(pair, expected_pair))
        grads = torch.autograd.grad(out_msa.sum() + out_pair.sum(), (msa, pair))
        for got, want in zip(grads, expected_grads, strict=True):
            torch.testing.assert_close(got, torch.full_like(got, want))


class TestEvoformerStack:
    def test_compilation_regions(self) -> None:
        stack = EvoformerStack(**stack_kwargs(num_blocks=2))
        assert stack.local_compilation_region_groups() == (tuple(stack.blocks),)

    @pytest.mark.parametrize("block_type", [EvoformerBlock, OuterProductFirstEvoformerBlock])
    @pytest.mark.parametrize("msa_block_type", [EvoformerMsaBlock, ExtraMsaTrackBlock])
    def test_variants_shapes_and_gradients(
        self, block_type: type[EvoformerBlock], msa_block_type: type[nn.Module]
    ) -> None:
        stack = EvoformerStack(block=block_type, msa_block=msa_block_type, **stack_kwargs())
        msa = torch.randn(1, 2, 3, 8, requires_grad=True)
        pair = torch.randn(1, 3, 3, 4, requires_grad=True)
        out_msa, out_pair = stack(
            msa,
            pair,
            msa_mask=torch.ones(1, 2, 3),
            pair_mask=torch.ones(1, 3, 3, dtype=torch.bool),
        )
        assert out_msa.shape == (1, 2, 3, 8) and out_pair.shape == (1, 3, 3, 4)
        grads = torch.autograd.grad(out_msa.sum() + out_pair.sum(), (msa, pair))
        assert all(torch.isfinite(g).all() for g in grads)

    def test_zero_blocks_and_checkpointing(self, enable_checkpointing) -> None:
        msa = torch.randn(1, 2, 3, 8, requires_grad=True)
        pair = torch.randn(1, 3, 3, 4, requires_grad=True)
        empty = EvoformerStack(**stack_kwargs(num_blocks=0))
        torch.testing.assert_close(empty(msa, pair), (msa, pair))

        reference = EvoformerStack(**stack_kwargs(num_blocks=2))
        checkpointed = deepcopy(reference)
        enable_checkpointing(checkpointed)
        ckpt_msa, ckpt_pair = msa.detach().clone().requires_grad_(), pair.detach().clone().requires_grad_()

        ref_out = reference(msa, pair)
        ckpt_out = checkpointed(ckpt_msa, ckpt_pair)
        (ref_out[0].sum() + ref_out[1].sum()).backward()
        (ckpt_out[0].sum() + ckpt_out[1].sum()).backward()

        torch.testing.assert_close(ckpt_out, ref_out)
        torch.testing.assert_close(ckpt_msa.grad, msa.grad)
        torch.testing.assert_close(ckpt_pair.grad, pair.grad)
