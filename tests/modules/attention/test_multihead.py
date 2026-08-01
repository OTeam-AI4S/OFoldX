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

r"""Behaviour of ofoldx.modules.attention.multihead: projected, multi-head, and global attention."""

from __future__ import annotations

import pytest
import torch

from ofoldx.modules.attention.multihead import (
    GatedMultiheadAttentionProjection,
    GlobalAttention,
    MultiheadAttention,
    MultiheadAttentionProjection,
    ProjectedAttention,
    QueryKeyNormGatedMultiheadAttentionProjection,
)

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


class TestProjectedAttention:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_attention_masks(self, dtype: torch.dtype) -> None:
        attention = ProjectedAttention()
        query = torch.zeros(2, 1, 2, 1, dtype=dtype)
        key = torch.zeros(2, 1, 3, 1, dtype=dtype)
        value = torch.tensor([[[[-1.0], [2.0], [3.0]]], [[[-10.0], [20.0], [30.0]]]], dtype=dtype)

        pair_out = attention(
            query, key, value, attention_mask=torch.tensor([[True, False, False], [False, True, False]])
        )
        torch.testing.assert_close(pair_out, torch.tensor([[[[-1.0], [2.0]]], [[[-10.0], [20.0]]]], dtype=dtype))

        key_out = attention(
            query, key, value, attention_mask=torch.tensor([[[True, False, False]], [[False, False, True]]])
        )
        torch.testing.assert_close(key_out, torch.tensor([[[[-1.0], [-1.0]]], [[[30.0], [30.0]]]], dtype=dtype))

        empty_out = attention(
            query[:1],
            key[:1],
            torch.tensor([[[[1.0], [2.0], [3.0]]]], dtype=dtype),
            attention_mask=torch.tensor([[False, False, False], [True, False, False]]),
        )
        torch.testing.assert_close(empty_out[..., 0, :], torch.zeros_like(empty_out[..., 0, :]))
        torch.testing.assert_close(empty_out[..., 1, :], torch.ones_like(empty_out[..., 1, :]))

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_mask_precedes_bias(self, dtype: torch.dtype) -> None:
        attention = ProjectedAttention()
        value = torch.tensor([[[[1.0], [9.0]]]], dtype=dtype, requires_grad=True)
        query = torch.zeros(1, 1, 2, 1, dtype=dtype, requires_grad=True)
        key = torch.zeros(1, 1, 2, 1, dtype=dtype, requires_grad=True)
        bias = torch.tensor([[[[0.0, 1e4]]]], dtype=dtype, requires_grad=True)

        output = attention(
            query, key, value, biases=(bias,), attention_mask=torch.tensor([[True, False], [False, False]])
        )
        torch.testing.assert_close(output, torch.tensor([[[[1.0], [0.0]]]], dtype=dtype))
        output.sum().backward()
        torch.testing.assert_close(value.grad, torch.tensor([[[[1.0], [0.0]]]], dtype=dtype))
        for operand in (query, key, bias):
            torch.testing.assert_close(operand.grad, torch.zeros_like(operand), atol=0, rtol=0)


class TestMultiheadAttentionProjection:
    def test_invalid_head_divisibility(self) -> None:
        with pytest.raises(ValueError, match="divisible"):
            MultiheadAttentionProjection(hidden_size=8, num_attention_heads=3)

    @pytest.mark.parametrize(
        "projection_cls",
        [
            MultiheadAttentionProjection,
            GatedMultiheadAttentionProjection,
            QueryKeyNormGatedMultiheadAttentionProjection,
        ],
    )
    def test_project_and_merge_shapes(self, projection_cls: type[MultiheadAttentionProjection]) -> None:
        projection = projection_cls(hidden_size=8, num_attention_heads=3, head_size=4)
        hidden = torch.randn(2, 5, 8, requires_grad=True)
        query, key, value = projection.project(hidden, hidden, hidden)
        assert query.shape == key.shape == value.shape == (2, 3, 5, 4)

        merged = projection.merge((query + key + value).transpose(-2, -3), hidden)
        assert merged.shape == hidden.shape
        merged.square().sum().backward()
        assert hidden.grad is not None and torch.isfinite(hidden.grad).all()


class TestMultiheadAttention:
    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("gated", [False, True])
    def test_forward_and_gradients(self, dtype: torch.dtype, gated: bool) -> None:
        torch.manual_seed(1016)
        proj_cls = GatedMultiheadAttentionProjection if gated else MultiheadAttentionProjection
        projection = proj_cls(hidden_size=16, num_attention_heads=2, head_size=8, output_bias=True).to(dtype=dtype)
        attention = MultiheadAttention(projection).eval()

        query = torch.randn(2, 5, 16, dtype=dtype, requires_grad=True)
        bias = torch.randn(2, 2, 5, 5, dtype=dtype, requires_grad=True)
        mask = torch.tensor([[True, True, False, True, True], [False] * 5])

        output = attention(query, biases=(bias,), attention_mask=mask)
        assert output.shape == query.shape and output.dtype == dtype and torch.isfinite(output).all()
        torch.testing.assert_close(output[1], projection.output_projection.bias.expand_as(output[1]))

        output.float().square().sum().backward()
        assert query.grad is not None and torch.isfinite(query.grad).all()
        assert torch.count_nonzero(query.grad[1]) == 0
        assert bias.grad is not None and torch.isfinite(bias.grad).all()

    def test_training_dropout_toggles(self) -> None:
        torch.manual_seed(1016)
        attention = MultiheadAttention(
            MultiheadAttentionProjection(hidden_size=8, num_attention_heads=2),
            dropout=0.5,
        )
        hidden = torch.randn(2, 6, 8)
        train_out = attention(hidden)
        attention.eval()
        eval_out = attention(hidden)
        assert not torch.allclose(train_out, eval_out)
        torch.testing.assert_close(eval_out, attention(hidden))


class TestGlobalAttention:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_excludes_masked_keys(self, dtype: torch.dtype) -> None:
        torch.manual_seed(1016)
        module = GlobalAttention(hidden_size=8, num_attention_heads=2, head_size=4).to(dtype=dtype)
        mask = torch.tensor([[[True], [False], [True]]])
        values = torch.randn(1, 3, 8, dtype=dtype)
        values[:, 1] = torch.nan
        values.requires_grad_()

        output = module(values, mask)
        assert output.shape == values.shape and output.dtype == dtype
        assert torch.isfinite(output).all()

        grad = torch.autograd.grad(output[:, (0, 2)].float().square().sum(), values)[0]
        assert torch.isfinite(grad).all()
        assert torch.equal(grad[:, 1], torch.zeros_like(grad[:, 1]))

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_broadcast_and_coefficient_mask(self, dtype: torch.dtype) -> None:
        torch.manual_seed(1016)
        module = GlobalAttention(hidden_size=6, num_attention_heads=2, head_size=3).to(dtype)
        query = torch.randn(2, 5, 6, dtype=dtype)
        torch.testing.assert_close(module(query, torch.ones(2, 1, 1, dtype=torch.bool)), module(query))

        weights = torch.tensor([[[1.0], [0.0], [1.0], [1.0], [1.0]]], dtype=dtype).expand(2, -1, -1)
        weights = weights.clone().requires_grad_()
        result = module(query, weights)
        grad = torch.autograd.grad(result.square().sum(), weights)[0]
        assert torch.isfinite(grad).all()
