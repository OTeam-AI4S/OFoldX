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

import pytest
import torch

from ofoldx.modules.transformer import (
    AtomCrossAttentionTransformerEncoderBlock,
    ConditionedTransformerEncoder,
    ConditionedTransformerEncoderBlock,
    NormalizedKeyAtomCrossAttentionTransformerEncoderBlock,
    PairBiasedConditionedTransformerEncoder,
    PostNormConditionedTransformerEncoderBlock,
    PostNormQueryKeyNormConditionedTransformerEncoderBlock,
    QueryKeyNormConditionedTransformerEncoderBlock,
)

BLOCK_TYPES = [
    ConditionedTransformerEncoderBlock,
    PostNormConditionedTransformerEncoderBlock,
    QueryKeyNormConditionedTransformerEncoderBlock,
    PostNormQueryKeyNormConditionedTransformerEncoderBlock,
    AtomCrossAttentionTransformerEncoderBlock,
    NormalizedKeyAtomCrossAttentionTransformerEncoderBlock,
]


class TestConditionedTransformerEncoderBlock:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("block_type", BLOCK_TYPES)
    def test_variants_shapes_and_gradients(self, dtype: torch.dtype, block_type: type[torch.nn.Module]) -> None:
        torch.manual_seed(1016)
        block = block_type(8, 6, 2, backend="eager").to(dtype)
        hidden = torch.randn(2, 4, 8, dtype=dtype, requires_grad=True)
        conditioning = torch.randn(2, 4, 6, dtype=dtype, requires_grad=True)
        bias = torch.randn(2, 4, 4, 2, dtype=dtype, requires_grad=True)
        pair_mask = torch.tensor(
            [[True, True, False, True], [True, False, True, True], [False, True, True, True], [True, True, True, False]]
        ).expand(2, -1, -1)

        output = block(hidden, conditioning, bias, attention_mask=pair_mask)
        assert output.shape == (2, 4, 8) and output.dtype == dtype and torch.isfinite(output).all()
        grads = torch.autograd.grad(output.square().sum(), (hidden, conditioning, bias, *block.parameters()))
        assert all(torch.isfinite(g).all() for g in grads)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize(
        "block_type",
        [
            ConditionedTransformerEncoderBlock,
            AtomCrossAttentionTransformerEncoderBlock,
            NormalizedKeyAtomCrossAttentionTransformerEncoderBlock,
        ],
    )
    def test_masked_keys_excluded(self, dtype: torch.dtype, block_type: type[torch.nn.Module]) -> None:
        torch.manual_seed(1016)
        block = block_type(8, 6, 2, backend="eager").to(dtype).eval()
        hidden = torch.randn(2, 4, 8, dtype=dtype)
        conditioning = torch.randn(2, 4, 6, dtype=dtype)
        bias = torch.randn(2, 4, 4, 2, dtype=dtype)
        key_valid = torch.tensor([[True, False, True, True], [True, True, False, True]])
        mask = key_valid.unsqueeze(-2)

        baseline = block(hidden, conditioning, bias, attention_mask=mask)
        perturbed_hidden = hidden.clone()
        perturbed_hidden[~key_valid] = 50.0
        perturbed_bias = bias.clone()
        perturbed_bias.masked_fill_(~mask.expand(2, 4, 4).unsqueeze(-1), -99.0)
        altered = block(perturbed_hidden, conditioning, perturbed_bias, attention_mask=mask)

        tol = 1e-12 if dtype == torch.float64 else 1e-5
        torch.testing.assert_close(altered[key_valid], baseline[key_valid], rtol=tol, atol=tol)


class TestConditionedTransformerEncoder:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize(
        "block_type",
        [
            ConditionedTransformerEncoderBlock,
            PostNormQueryKeyNormConditionedTransformerEncoderBlock,
            AtomCrossAttentionTransformerEncoderBlock,
        ],
    )
    @pytest.mark.parametrize("sampled", [False, True])
    def test_sampled_gather_and_masking(
        self, dtype: torch.dtype, block_type: type[torch.nn.Module], sampled: bool
    ) -> None:
        torch.manual_seed(1016)
        encoder = ConditionedTransformerEncoder(2, 2, 8, 6, backend="eager", block=block_type).to(dtype).eval()
        prefix = (2, 3) if sampled else (2,)
        indices = torch.tensor([3, 1, 0])
        gather = lambda value: value.index_select(-2, indices)  # noqa: E731

        hidden = torch.randn(*prefix, 4, 8, dtype=dtype, requires_grad=True)
        conditioning = torch.randn(*prefix, 4, 6, dtype=dtype, requires_grad=True)
        bias = torch.randn(2, 4, 3, 4, dtype=dtype, requires_grad=True)
        validity = torch.tensor([[True, False, True, True], [True, True, False, True]])

        output = encoder(hidden, conditioning, bias, mask=validity, to_keys=gather)
        assert output.shape == (*prefix, 4, 8) and output.dtype == dtype and torch.isfinite(output).all()
        grads = torch.autograd.grad(output.sum(), (hidden, conditioning, bias))
        assert all(torch.isfinite(g).all() for g in grads)

        # Position 2 is never gathered into keys (3, 1, 0), and masked positions in validity are ignored by attention
        altered = hidden.detach().clone()
        altered[..., 1, :] = 25.0
        altered_out = encoder(altered, conditioning, bias, mask=validity, to_keys=gather)
        torch.testing.assert_close(altered_out[0, ..., [0, 2, 3], :], output[0, ..., [0, 2, 3], :])

    def test_gradient_checkpointing(self, enable_checkpointing) -> None:
        torch.manual_seed(1016)
        eager = ConditionedTransformerEncoder(2, 1, 4, 3, backend="eager", block=ConditionedTransformerEncoderBlock)
        checkpointed = deepcopy(eager)
        enable_checkpointing(checkpointed)

        eager_hidden = torch.randn(2, 4, 4, requires_grad=True)
        ckpt_hidden = eager_hidden.detach().clone().requires_grad_()
        conditioning = torch.randn(2, 4, 3)
        bias = torch.zeros(2, 4, 4, 2)
        validity = torch.tensor([[True, True, False, True], [True, False, True, True]])
        indices = torch.tensor([2, 0, 3, 1])
        gather = lambda value: value.index_select(-2, indices)  # noqa: E731

        eager_out = eager(eager_hidden, conditioning, bias, validity, gather)
        ckpt_out = checkpointed(ckpt_hidden, conditioning, bias, validity, gather)
        eager_out.sum().backward()
        ckpt_out.sum().backward()

        torch.testing.assert_close(ckpt_out, eager_out)
        torch.testing.assert_close(ckpt_hidden.grad, eager_hidden.grad)
        for ckpt_param, eager_param in zip(checkpointed.parameters(), eager.parameters(), strict=True):
            torch.testing.assert_close(ckpt_param.grad, eager_param.grad)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_dynamic_fullgraph_compile(self, dtype: torch.dtype) -> None:
        encoder = (
            ConditionedTransformerEncoder(1, 2, 8, 6, backend="eager", block=ConditionedTransformerEncoderBlock)
            .to(dtype)
            .eval()
        )
        compiled = torch.compile(encoder, backend="eager", fullgraph=True, dynamic=True)
        for length in (4, 7):
            hidden = torch.randn(2, length, 8, dtype=dtype, requires_grad=True)
            conditioning = torch.randn(2, length, 6, dtype=dtype)
            bias = torch.randn(2, length, length, 2, dtype=dtype)
            validity = torch.arange(length)[None] != torch.arange(2)[:, None]
            actual = compiled(hidden, conditioning, bias, mask=validity)
            torch.testing.assert_close(actual, encoder(hidden, conditioning, bias, mask=validity))
            assert torch.isfinite(torch.autograd.grad(actual.sum(), hidden)[0]).all()


class TestPairBiasedConditionedTransformerEncoder:
    def test_zero_blocks_identity(self) -> None:
        encoder = PairBiasedConditionedTransformerEncoder(
            0, 1, token_hidden_size=4, conditioning_size=3, pair_size=2, backend="eager"
        )
        hidden = torch.randn(2, 5, 4)
        output = encoder(hidden, conditioning=torch.randn(2, 5, 3), pair=torch.randn(2, 5, 5, 2))
        torch.testing.assert_close(output, hidden)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize(
        "mask",
        [
            torch.tensor([[True, True, False, True, True], [True, False, True, True, True]]).unsqueeze(-2),
            torch.tensor(
                [
                    [[True, False, False, True, True]] + [[True, True, False, True, True]] * 4,
                    [[True, False, True, True, True]] * 4 + [[False, False, True, True, True]],
                ]
            ),
        ],
        ids=("key", "pair"),
    )
    def test_masks_and_attention_bias(self, dtype: torch.dtype, mask: torch.Tensor) -> None:
        torch.manual_seed(1016)
        encoder = (
            PairBiasedConditionedTransformerEncoder(
                num_blocks=1,
                token_hidden_size=8,
                conditioning_size=6,
                pair_size=4,
                num_attention_heads=2,
                backend="eager",
            )
            .to(dtype)
            .eval()
        )
        hidden = torch.randn(2, 5, 8, dtype=dtype, requires_grad=True)
        conditioning = torch.randn(2, 5, 6, dtype=dtype, requires_grad=True)
        pair = torch.randn(2, 5, 5, 4, dtype=dtype, requires_grad=True)
        extra_bias = torch.randn(2, 5, 5, dtype=dtype, requires_grad=True)

        output = encoder(hidden, conditioning, pair, pair_mask=mask, attention_bias=extra_bias)
        assert output.shape == (2, 5, 8) and output.dtype == dtype and torch.isfinite(output).all()
        grads = torch.autograd.grad(output.sum(), (hidden, conditioning, pair, extra_bias))
        assert all(torch.isfinite(g).all() for g in grads)

        pair_keep = mask.expand(2, 5, 5)
        excluded_keys = ~pair_keep.any(dim=-2)
        altered_hidden, altered_cond, altered_pair = (
            hidden.detach().clone(),
            conditioning.detach().clone(),
            pair.detach().clone(),
        )
        altered_hidden[excluded_keys] = 20.0
        altered_cond[excluded_keys] = -20.0
        altered_pair[~pair_keep] = 50.0
        altered_out = encoder(altered_hidden, altered_cond, altered_pair, pair_mask=mask, attention_bias=extra_bias)
        tol = 1e-12 if dtype == torch.float64 else 1e-5
        torch.testing.assert_close(altered_out[~excluded_keys], output[~excluded_keys], rtol=tol, atol=tol)

    def test_gradient_checkpointing(self, enable_checkpointing) -> None:
        torch.manual_seed(1016)
        eager = PairBiasedConditionedTransformerEncoder(
            num_blocks=2, token_hidden_size=4, conditioning_size=3, pair_size=2, num_attention_heads=1, backend="eager"
        )
        checkpointed = deepcopy(eager)
        enable_checkpointing(checkpointed)

        eager_inputs = (
            torch.randn(2, 5, 4, requires_grad=True),
            torch.randn(2, 5, 3, requires_grad=True),
            torch.randn(2, 5, 5, 2, requires_grad=True),
        )
        ckpt_inputs = tuple(v.detach().clone().requires_grad_() for v in eager_inputs)
        pair_mask = torch.ones(2, 5, 5, dtype=torch.bool)
        pair_mask[:, :, -1] = False

        eager_out = eager(*eager_inputs, pair_mask)
        ckpt_out = checkpointed(*ckpt_inputs, pair_mask)
        eager_out.square().sum().backward()
        ckpt_out.square().sum().backward()

        torch.testing.assert_close(ckpt_out, eager_out)
        for got, want in zip(ckpt_inputs, eager_inputs, strict=True):
            torch.testing.assert_close(got.grad, want.grad)
