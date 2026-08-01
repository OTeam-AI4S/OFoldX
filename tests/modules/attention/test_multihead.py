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

from copy import deepcopy

import pytest
import torch
from danling.tensors import NestedTensor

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
    @pytest.mark.parametrize("backend", ["eager", "sdpa"])
    def test_mask_layouts_and_empty_row(self, dtype: torch.dtype, backend: str) -> None:
        attention = ProjectedAttention(backend=backend)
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

    @pytest.mark.parametrize("backend", ["eager", "sdpa"])
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_mask_precedes_bias(self, backend: str, dtype: torch.dtype) -> None:
        attention = ProjectedAttention(backend=backend)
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

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_nested_cross_attention(self, dtype: torch.dtype) -> None:
        torch.manual_seed(1016)
        q_parts = [torch.randn(2, n, 4, dtype=dtype, requires_grad=True) for n in (2, 4)]
        k_parts = [torch.randn(2, n, 4, dtype=dtype, requires_grad=True) for n in (3, 5)]
        v_parts = [torch.randn(2, n, 4, dtype=dtype, requires_grad=True) for n in (3, 5)]
        b_parts = [torch.randn(2, q, k, dtype=dtype, requires_grad=True) for q, k in ((2, 3), (4, 5))]
        m_parts = [torch.tensor([[False, False, False], [True, False, True]]), torch.ones(4, 5, dtype=torch.bool)]

        actual = ProjectedAttention(backend="eager")(
            NestedTensor(q_parts, ragged_dims=(1,)),
            NestedTensor(k_parts, ragged_dims=(1,)),
            NestedTensor(v_parts, ragged_dims=(1,)),
            biases=(NestedTensor(b_parts, ragged_dims=(1, 2)),),
            attention_mask=NestedTensor(m_parts, ragged_dims=(0, 1)),
        )
        expected = [
            ProjectedAttention(backend="eager")(
                q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), biases=(b.unsqueeze(0),), attention_mask=m
            ).squeeze(0)
            for q, k, v, b, m in zip(q_parts, k_parts, v_parts, b_parts, m_parts, strict=True)
        ]
        for part, ref in zip(actual, expected, strict=True):
            torch.testing.assert_close(part, ref)
        grads = torch.autograd.grad(actual.values().square().sum(), (*q_parts, *k_parts, *v_parts, *b_parts))
        assert all(torch.isfinite(g).all() for g in grads)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_cuda_backend_parity(self, dtype: torch.dtype) -> None:
        torch.manual_seed(1016)
        tol = {torch.float64: 1e-12, torch.float32: 3e-3, torch.float16: 5e-3, torch.bfloat16: 3e-2}[dtype]
        operands = [torch.randn(2, 2, 5, 16, device="cuda", dtype=dtype, requires_grad=True) for _ in range(3)]
        refs = [x.detach().clone().requires_grad_() for x in operands]
        bias = torch.randn(2, 2, 5, 5, device="cuda", dtype=dtype, requires_grad=True)
        ref_bias = bias.detach().clone().requires_grad_()
        mask = torch.tensor([[True, True, False, True, True]], device="cuda").expand(2, 5)

        actual = ProjectedAttention(backend="auto")(*operands, biases=(bias,), attention_mask=mask)
        expected = ProjectedAttention(backend="eager")(*refs, biases=(ref_bias,), attention_mask=mask)
        torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)
        for ag, eg in zip(
            torch.autograd.grad(actual.float().square().sum(), (*operands, bias)),
            torch.autograd.grad(expected.float().square().sum(), (*refs, ref_bias)),
            strict=True,
        ):
            torch.testing.assert_close(ag, eg, rtol=tol, atol=tol)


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
    def test_invalid_backend(self) -> None:
        with pytest.raises(ValueError):
            MultiheadAttention(MultiheadAttentionProjection(hidden_size=8, num_attention_heads=2), backend="bogus")

    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("gated", [False, True])
    def test_dense_forward_and_gradients(self, dtype: torch.dtype, gated: bool) -> None:
        torch.manual_seed(1016)
        proj_cls = GatedMultiheadAttentionProjection if gated else MultiheadAttentionProjection
        projection = proj_cls(hidden_size=16, num_attention_heads=2, head_size=8).to(dtype=dtype)
        eager = MultiheadAttention(projection, backend="eager").eval()
        sdpa = MultiheadAttention(deepcopy(projection), backend="sdpa").eval()
        tol = {torch.float64: 1e-12, torch.float32: 1e-4, torch.float16: 5e-3, torch.bfloat16: 3e-2}[dtype]

        query = torch.randn(2, 5, 16, dtype=dtype, requires_grad=True)
        ref_query = query.detach().clone().requires_grad_()
        bias = torch.randn(2, 2, 5, 5, dtype=dtype, requires_grad=True)
        ref_bias = bias.detach().clone().requires_grad_()
        mask = torch.tensor([[True, True, False, True, True], [True] * 5])

        actual = sdpa(query, biases=(bias,), attention_mask=mask)
        expected = eager(ref_query, biases=(ref_bias,), attention_mask=mask)
        torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)
        actual.float().square().sum().backward()
        assert query.grad is not None and torch.isfinite(query.grad).all()
        assert bias.grad is not None and torch.isfinite(bias.grad).all()

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_nested_matches_dense_rows(self, dtype: torch.dtype) -> None:
        torch.manual_seed(1016)
        attention = (
            MultiheadAttention(
                GatedMultiheadAttentionProjection(hidden_size=8, num_attention_heads=2, output_bias=True),
                backend="eager",
            )
            .to(dtype)
            .eval()
        )
        parts = [torch.randn(n, 8, dtype=dtype, requires_grad=True) for n in (3, 5)]
        hidden = NestedTensor(parts, ragged_dims=(0,))

        actual = attention(hidden)
        expected = [attention(p.unsqueeze(0)).squeeze(0) for p in parts]
        assert actual.ragged_dims == (0,)
        torch.testing.assert_close(actual.values(), torch.cat(expected))

        actual.values().square().sum().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in parts)

    def test_training_dropout_toggles(self) -> None:
        torch.manual_seed(1016)
        attention = MultiheadAttention(
            MultiheadAttentionProjection(hidden_size=8, num_attention_heads=2),
            dropout=0.5,
            backend="eager",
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
        module = GlobalAttention(hidden_size=8, num_attention_heads=2, head_size=4, backend="eager").to(dtype=dtype)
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
        module = GlobalAttention(hidden_size=6, num_attention_heads=2, head_size=3, backend="eager").to(dtype)
        query = torch.randn(2, 5, 6, dtype=dtype)
        torch.testing.assert_close(module(query, torch.ones(2, 1, 1, dtype=torch.bool)), module(query))

        weights = torch.tensor([[[1.0], [0.0], [1.0], [1.0], [1.0]]], dtype=dtype).expand(2, -1, -1)
        weights = weights.clone().requires_grad_()
        result = module(query, weights)
        grad = torch.autograd.grad(result.square().sum(), weights)[0]
        assert torch.isfinite(grad).all()

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("masked", [False, True])
    def test_ragged_matches_dense_rows(self, dtype: torch.dtype, masked: bool) -> None:
        torch.manual_seed(1016)
        attention = GlobalAttention(hidden_size=6, num_attention_heads=2, head_size=3, backend="eager").to(dtype)
        parts = [
            torch.randn(3, 2, 6, dtype=dtype, requires_grad=True),
            torch.randn(5, 4, 6, dtype=dtype, requires_grad=True),
        ]
        query = NestedTensor(parts, ragged_dims=(0, 1))
        mask_parts = [torch.tensor([[[True], [False]]]).expand(3, -1, -1), torch.ones(5, 4, 1, dtype=torch.bool)]
        mask = NestedTensor(mask_parts, ragged_dims=(0, 1)) if masked else None

        actual = attention(query, mask)
        expected = [
            attention(part, validity if masked else None) for part, validity in zip(parts, mask_parts, strict=True)
        ]
        for part, ref in zip(torch.unbind(actual), expected, strict=True):
            torch.testing.assert_close(part, ref)
        grads = torch.autograd.grad(sum(p.square().sum() for p in torch.unbind(actual)), parts)
        assert all(torch.isfinite(g).all() for g in grads)
