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

r"""Behaviour of ofoldx.modules.backend.attention: projected, multihead, and triangle dispatch."""

from __future__ import annotations

import pytest
import torch
from danling.tensors import NestedTensor

from ofoldx.modules.attention.multihead import GatedMultiheadAttentionProjection, MultiheadAttentionProjection
from ofoldx.modules.backend.attention import (
    multihead_attention,
    projected_attention,
    triangle_attention,
)
from tests.modules import require_oops

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


@pytest.fixture(
    params=[
        pytest.param("cpu", id="cpu"),
        pytest.param(
            "cuda", id="cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
        ),
    ]
)
def device(request: pytest.FixtureRequest) -> str:
    return request.param


class TestProjectedAttentionBackend:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_auto_jvp(self, dtype: torch.dtype, device: str) -> None:
        query, key, value, tangent = torch.randn(4, 1, 2, 3, 4, dtype=dtype, device=device).unbind()

        def attend(x):
            return projected_attention(x, key, value, attention_mask=None, backend="auto")

        def reference(x):
            return (x @ key.mT * 0.5).softmax(-1) @ value

        torch.testing.assert_close(
            torch.func.jvp(attend, (query,), (tangent,)), torch.func.jvp(reference, (query,), (tangent,))
        )

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("with_mask", [False, True], ids=["bias", "bias-and-mask"])
    def test_fully_masked_bias_row(self, dtype: torch.dtype, device: str, with_mask: bool) -> None:
        query = torch.randn(1, 2, 2, 8, device=device, dtype=dtype, requires_grad=True)
        key = torch.randn_like(query, requires_grad=True)
        value = torch.randn_like(query, requires_grad=True)
        bias = torch.tensor(
            [[0.0 if with_mask else -torch.inf, -torch.inf], [0.0, 0.5]],
            device=device,
            dtype=query.dtype,
            requires_grad=True,
        )
        mask = torch.tensor([[False, True], [True, True]], device=device) if with_mask else None

        actual = projected_attention(query, key, value, biases=(bias,), attention_mask=mask, backend="eager")
        expected = projected_attention(query, key, value, biases=(bias,), attention_mask=mask, backend="sdpa")
        torch.testing.assert_close(actual, expected)
        inputs = (query, key, value, bias)
        cotangent = torch.randn_like(actual)
        torch.testing.assert_close(
            torch.autograd.grad(actual, inputs, cotangent), torch.autograd.grad(expected, inputs, cotangent)
        )

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("prefix", [(2,), (2, 3)], ids=["batch", "batch-sample"])
    def test_preserves_float32_bias(self, dtype: torch.dtype, device: str, prefix: tuple[int, ...]) -> None:
        query = torch.zeros(*prefix, 1, 2, 16, dtype=dtype, device=device)
        value = torch.zeros_like(query)
        value[..., 1, :] = 1
        bias = torch.tensor([10000.0, 10001.0], dtype=torch.float32, device=device).expand(*prefix, 1, 2, 2)

        actual = projected_attention(query, query, value, biases=(bias,), attention_mask=None, backend="auto")
        expected = torch.full_like(query, 0.73105858)
        torch.testing.assert_close(actual, expected)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
    def test_compiled_sdpa_with_bias(self, dtype: torch.dtype, device: str) -> None:
        if device == "cuda" and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            pytest.skip("CUDA BF16 required")
        torch.manual_seed(1016)
        query = torch.randn(2, 2, 4, 16, dtype=dtype, device=device, requires_grad=True)
        key = torch.randn_like(query, requires_grad=True)
        value = torch.randn_like(query, requires_grad=True)
        bias = torch.randn(2, 2, 4, 4, dtype=dtype, device=device, requires_grad=True)

        compiled = torch.compile(
            lambda q, k, v, b: projected_attention(q, k, v, biases=(b,), attention_mask=None, backend="sdpa"),
            fullgraph=True,
        )
        actual = compiled(query, key, value, bias)
        expected = projected_attention(
            query.detach(), key.detach(), value.detach(), biases=(bias.detach(),), attention_mask=None, backend="sdpa"
        )
        tol = {torch.float32: 1e-3, torch.float16: 5e-3, torch.bfloat16: 3e-2}[dtype]
        assert actual.dtype == dtype
        torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)
        grads = torch.autograd.grad(actual.float().square().sum(), (query, key, value, bias))
        assert all(g.dtype == dtype and torch.isfinite(g).all() for g in grads)

    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("query_specific", [False, True], ids=["key-mask", "pair-mask"])
    def test_dense_backend_parity(self, device: str, dtype: torch.dtype, query_specific: bool) -> None:
        torch.manual_seed(1016)
        tol = {torch.float64: 1e-12, torch.float32: 3e-3, torch.float16: 5e-3, torch.bfloat16: 3e-2}[dtype]
        query = torch.randn(2, 3, 2, 3, 16, dtype=dtype, device=device, requires_grad=True)
        key = torch.randn(2, 3, 2, 5, 16, dtype=dtype, device=device, requires_grad=True)
        value = torch.randn_like(key, requires_grad=True)
        mask = torch.ones(2, 3, 3 if query_specific else 1, 5, dtype=torch.bool, device=device)
        mask[0, 0, 0, -1] = False
        mask[1, 2, -1, 0] = False

        actual = projected_attention(query, key, value, attention_mask=mask, backend="auto")
        expected = projected_attention(
            query.detach(), key.detach(), value.detach(), attention_mask=mask, backend="eager"
        )
        assert actual.shape == query.shape and actual.dtype == dtype
        torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)

        grads = torch.autograd.grad(actual.float().square().sum(), (query, key, value))
        assert all(torch.isfinite(g).all() for g in grads)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("backend", ["eager", "sdpa"])
    def test_nested_key_mask(self, dtype: torch.dtype, backend: str) -> None:
        queries = [torch.randn(2, count, 4, dtype=dtype, requires_grad=True) for count in (2, 3)]
        keys = [torch.randn(2, count, 4, dtype=dtype, requires_grad=True) for count in (4, 2)]
        values = [torch.randn_like(k, requires_grad=True) for k in keys]
        masks = [torch.tensor([True, False, True, False]), torch.tensor([False, False])]

        output = projected_attention(
            NestedTensor(queries, ragged_dims=(1,)),
            NestedTensor(keys, ragged_dims=(1,)),
            NestedTensor(values, ragged_dims=(1,)),
            attention_mask=NestedTensor(masks, ragged_dims=(0,)),
            backend=backend,
        )
        expected = [
            projected_attention(q, k, v, attention_mask=m, backend=backend)
            for q, k, v, m in zip(queries, keys, values, masks, strict=True)
        ]
        for actual, ref in zip(output.unbind(0), expected, strict=True):
            torch.testing.assert_close(actual, ref)

        inputs = (*queries, *keys, *values)
        actual_grads = torch.autograd.grad(output.values().square().sum(), inputs, retain_graph=True)
        expected_grads = torch.autograd.grad(sum(p.square().sum() for p in expected), inputs)
        for ag, eg in zip(actual_grads, expected_grads, strict=True):
            torch.testing.assert_close(ag, eg)


class TestMultiheadAndTriangleBackend:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    @pytest.mark.parametrize("gated", [False, True], ids=["plain", "gated"])
    @pytest.mark.parametrize(("queries", "keys"), [(0, 3), (3, 0)], ids=["empty-queries", "empty-keys"])
    def test_empty_cross_attention(self, dtype: torch.dtype, gated: bool, queries: int, keys: int) -> None:
        require_oops("gated_pair_bias_attention" if gated else "pair_bias_attention")
        projection_cls = GatedMultiheadAttentionProjection if gated else MultiheadAttentionProjection
        projection = projection_cls(hidden_size=32, num_attention_heads=2).to(device="cuda", dtype=dtype)
        query = torch.randn(2, queries, 32, device="cuda", dtype=dtype, requires_grad=True)
        source = torch.randn(2, keys, 32, device="cuda", dtype=dtype, requires_grad=True)
        bias = torch.zeros(2, queries, keys, device="cuda", dtype=dtype, requires_grad=True)
        mask = torch.ones(2, 1, keys, dtype=torch.bool, device="cuda")

        output = multihead_attention(
            query, source, source, biases=(bias,), attention_mask=mask, projection=projection, backend="oops"
        )
        torch.testing.assert_close(output, torch.zeros_like(query))
        inputs = (query, source, bias, *projection.parameters())
        grads = torch.autograd.grad(output.sum(), inputs)
        torch.testing.assert_close(grads, tuple(torch.zeros_like(t) for t in inputs))

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    @pytest.mark.parametrize(("rows", "columns"), [(0, 4), (4, 0)], ids=["empty-rows", "empty-columns"])
    def test_empty_triangle(self, dtype: torch.dtype, rows: int, columns: int) -> None:
        require_oops("triangle_attention")
        projection = MultiheadAttentionProjection(hidden_size=8, num_attention_heads=2).to(device="cuda", dtype=dtype)
        pair = torch.empty(2, 3, rows, columns, 8, device="cuda", dtype=dtype, requires_grad=True)
        bias = torch.zeros(2, 1, 2, columns, columns, device="cuda", dtype=dtype, requires_grad=True)
        mask = torch.ones(2, rows, columns, dtype=torch.bool, device="cuda")

        output = triangle_attention(pair, bias, mask, projection=projection, backend="oops")
        torch.testing.assert_close(output, torch.empty_like(pair))
        inputs = (pair, bias, *projection.parameters())
        grads = torch.autograd.grad(output.sum(), inputs)
        torch.testing.assert_close(grads, tuple(torch.zeros_like(tensor) for tensor in inputs))

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_multihead_backend_parity(self, device: str, dtype: torch.dtype) -> None:
        torch.manual_seed(1016)
        tol = {torch.float64: 1e-12, torch.float32: 3e-3, torch.float16: 5e-3, torch.bfloat16: 3e-2}[dtype]
        projection = MultiheadAttentionProjection(hidden_size=16, num_attention_heads=2, head_size=8).to(
            device=device, dtype=dtype
        )
        query = torch.randn(2, 4, 16, device=device, dtype=dtype, requires_grad=True)
        mask = torch.tensor([[True, True, False, True], [True] * 4], device=device)

        actual = multihead_attention(
            query, None, None, biases=None, attention_mask=mask, projection=projection, backend="auto"
        )
        expected = multihead_attention(
            query.detach(), None, None, biases=None, attention_mask=mask, projection=projection, backend="eager"
        )
        torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)
        grad = torch.autograd.grad(actual.float().square().sum(), query)[0]
        assert torch.isfinite(grad).all()

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_triangle_sample_axes(self, device: str, dtype: torch.dtype) -> None:
        torch.manual_seed(1016)
        tol = {torch.float64: 1e-12, torch.float32: 3e-3, torch.float16: 5e-3, torch.bfloat16: 3e-2}[dtype]
        projection = MultiheadAttentionProjection(hidden_size=32, num_attention_heads=2, head_size=16).to(
            device=device, dtype=dtype
        )
        pair = torch.randn(2, 3, 4, 5, 32, dtype=dtype, device=device, requires_grad=True)
        bias = torch.randn(2, 1, 2, 5, 5, dtype=dtype, device=device, requires_grad=True)
        mask = torch.ones(2, 4, 5, dtype=torch.bool, device=device)
        mask[0, 0, -1] = False
        mask[1, -1, 0] = False

        actual = triangle_attention(pair, bias, mask, projection=projection, backend="auto")
        query, key, value = (x.transpose(-3, -2).double() for x in projection.project_heads(pair, pair, pair))
        logits = (query @ key.mT) * projection.head_size**-0.5 + bias[:, None]
        weights = logits.masked_fill(~mask[:, None, :, None, None, :], -torch.inf).softmax(dim=-1)
        expected = projection.merge((weights @ value).transpose(-3, -2).to(dtype), pair)
        torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)
        cotangent = torch.randn_like(actual)
        operands = (pair, bias, *projection.parameters())
        grads = torch.autograd.grad(actual, operands, cotangent)
        reference_grads = torch.autograd.grad(expected, operands, cotangent)
        torch.testing.assert_close(grads, reference_grads, rtol=tol, atol=tol)
