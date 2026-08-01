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
from danling.tensors import NestedTensor

from ofoldx.modules.functional import (
    banded_pair_mask,
    grouped_softmax,
    indexed_sum,
    indexed_weighted_mean,
    pair_mask_from_msa_mask,
    pair_mask_from_token_mask,
    pairwise_distance,
    project_categories,
    project_counts,
    weighted_mean,
)

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]
TOLS = {torch.float64: 1e-12, torch.float32: 2e-5, torch.float16: 5e-3, torch.bfloat16: 4e-2}


class TestPairwiseDistance:
    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize(("nq", "nk"), [(4, 3), (30, 32), (0, 3)])
    def test_values_and_gradients(self, dtype: torch.dtype, nq: int, nk: int) -> None:
        query = (torch.arange(6 * nq, dtype=torch.float64).reshape(2, nq, 3) / 4).to(dtype).requires_grad_()
        key = (torch.arange(3 * nk, dtype=torch.float64).reshape(1, nk, 3) / 2 + 1).to(dtype).requires_grad_()
        rq, rk = query.detach().double().requires_grad_(), key.detach().double().requires_grad_()

        actual = pairwise_distance(query, key)
        expected = torch.linalg.vector_norm(rq.unsqueeze(-2) - rk.unsqueeze(-3), dim=-1)
        tol = TOLS[dtype]
        assert actual.shape == (2, nq, nk) and actual.dtype == dtype
        torch.testing.assert_close(actual.double(), expected, rtol=tol, atol=tol)

        cot = torch.linspace(-0.7, 0.9, actual.numel(), dtype=dtype).reshape(actual.shape)
        for got, want in zip(
            torch.autograd.grad(actual, (query, key), cot),
            torch.autograd.grad(expected, (rq, rk), cot.double()),
            strict=True,
        ):
            torch.testing.assert_close(got.double(), want, rtol=tol, atol=tol)

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_coincident_zero_subgradient(self, dtype: torch.dtype) -> None:
        coords = torch.zeros(2, 8, 3, dtype=dtype, requires_grad=True)
        dists = pairwise_distance(coords)
        assert torch.count_nonzero(dists) == 0 and torch.count_nonzero(torch.autograd.grad(dists.sum(), coords)[0]) == 0

    @pytest.mark.parametrize(("dtype", "delta"), [(torch.float32, 0.25), (torch.float64, 1e-8)])
    def test_translation_invariance(self, dtype: torch.dtype, delta: float) -> None:
        left = torch.stack(
            (torch.arange(8, dtype=dtype) * 1000, torch.zeros(8, dtype=dtype), torch.zeros(8, dtype=dtype)), -1
        )
        right = left + torch.tensor([15.0 - delta, 0.0, 0.0], dtype=dtype)
        shift = torch.full((3,), 1e6, dtype=dtype)
        assert (pairwise_distance(left + shift, right + shift).diagonal() <= 15.0).all()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_cuda_autocast_precision(self, dtype: torch.dtype) -> None:
        q = (torch.arange(12, device="cuda", dtype=dtype).reshape(4, 3) / 4).requires_grad_()
        k = (torch.arange(9, device="cuda", dtype=dtype).reshape(3, 3) / 2 + 1).requires_grad_()
        with torch.autocast("cuda", dtype=torch.float16):
            actual = pairwise_distance(q, k)
        expected = torch.linalg.vector_norm(q.double()[:, None] - k.double()[None, :], dim=-1)
        torch.testing.assert_close(actual.double(), expected, rtol=TOLS[dtype], atol=TOLS[dtype])


class TestIndexedReductions:
    @pytest.mark.parametrize(
        ("shape", "dim", "groups"),
        [((4, 2, 3), 0, [2, 0, 2, 1]), ((2, 4, 3), 1, [2, 0, 2, 1]), ((2, 2, 3), 1, [1, 0])],
    )
    def test_sum_axes_and_gradients(self, shape: tuple[int, ...], dim: int, groups: list[int]) -> None:
        index = torch.tensor(groups)
        values = torch.randn(shape, dtype=torch.float64, requires_grad=True)
        actual = indexed_sum(values, index, num_groups=4, dim=dim)
        leading = values.movedim(dim, 0)
        expected = torch.stack([leading[index == g].sum(dim=0) for g in range(4)]).movedim(0, dim)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual.square().sum(), values, retain_graph=True)[0],
            torch.autograd.grad(expected.square().sum(), values)[0],
        )

    def test_integer_and_empty_groups(self) -> None:
        counts = indexed_sum(torch.tensor([[1, 0], [0, 1], [1, 1]]), torch.tensor([1, 0, 1]), num_groups=3)
        assert counts.dtype == torch.int64 and counts.tolist() == [[0, 1], [2, 1], [0, 0]]
        sums = indexed_sum(torch.empty(2, 0, 3, dtype=torch.float64), torch.empty(0, dtype=torch.long), 4, dim=1)
        assert sums.shape == (2, 4, 3) and torch.count_nonzero(sums) == 0

    def test_weighted_mean_groups(self) -> None:
        values = torch.tensor([[2.0, 1.0], [6.0, 5.0], [9.0, torch.nan]], dtype=torch.float64, requires_grad=True)
        weights = values.new_tensor([[1.0], [3.0], [0.0]], requires_grad=True)
        means = indexed_weighted_mean(values, weights, torch.tensor([0, 0, 1]), 3)
        torch.testing.assert_close(means[0], values.new_tensor([5.0, 4.0]))
        assert means[1:].isnan().all()
        vg, wg = torch.autograd.grad(means.nansum(), (values, weights))
        torch.testing.assert_close(vg, values.new_tensor([[0.25, 0.25], [0.75, 0.75], [0.0, 0.0]]))
        torch.testing.assert_close(wg, weights.new_tensor([[-1.5], [0.5], [0.0]]))


class TestGroupedSoftmax:
    def test_large_group(self) -> None:
        logits = torch.zeros(65536, dtype=torch.float16)
        groups = torch.zeros_like(logits, dtype=torch.long)
        actual = grouped_softmax(logits, groups, num_groups=1)
        torch.testing.assert_close(actual, torch.full_like(logits, 1 / logits.numel()), rtol=0, atol=0)

    @pytest.mark.parametrize("dim", [0, 1, -1])
    def test_axes_and_gradients(self, dim: int) -> None:
        shape = [2, 3, 2]
        shape[dim] = 4
        values = torch.randn(shape, dtype=torch.float64, requires_grad=True)
        index = torch.tensor([2, 0, 2, 1])
        actual = grouped_softmax(values, index, num_groups=4, dim=dim)
        leading = values.movedim(dim, 0)
        by_g = {g: leading[index == g].softmax(dim=0) for g in (0, 1, 2)}
        expected = torch.stack([by_g[2][0], by_g[0][0], by_g[2][1], by_g[1][0]]).movedim(0, dim)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual.square().sum(), values, retain_graph=True)[0],
            torch.autograd.grad(expected.square().sum(), values)[0],
        )

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_extreme_logits_and_masking(self, dtype: torch.dtype) -> None:
        index = torch.tensor([2, 0, 2, 0, 3])
        logits = torch.tensor([[1000, -1000], [-900, 900], [1001, -999], [-899, 899], [7, -4]], dtype=dtype)
        dropped = torch.tensor([[True, False], [False, True], [False, False], [False, False], [False, False]])
        actual = grouped_softmax(logits.masked_fill(dropped, -torch.inf), index, num_groups=5)
        assert torch.isfinite(actual).all() and torch.count_nonzero(actual[dropped]) == 0
        sums = indexed_sum(actual, index, num_groups=5)
        torch.testing.assert_close(sums[[0, 2, 3]], torch.ones(3, 2, dtype=dtype), rtol=1e-2, atol=1e-2)
        assert torch.count_nonzero(sums[[1, 4]]) == 0


class TestPairMasks:
    def test_dense_token_and_msa(self) -> None:
        expected = torch.tensor([[[False, False, False], [False, True, True], [False, True, True]]])
        assert torch.equal(pair_mask_from_token_mask(torch.tensor([[False, True, True]])), expected)
        assert torch.equal(
            pair_mask_from_msa_mask(torch.tensor([[[False, True, False], [False, False, True]]])), expected
        )

    @pytest.mark.parametrize(
        ("prefix", "half_window"), [((), 0), ((2, 3), 1), ((0,), 1)], ids=["diagonal", "batched", "empty-batch"]
    )
    def test_dense_band(self, prefix: tuple[int, ...], half_window: int) -> None:
        expected = torch.ones(*prefix, 5, 5, dtype=torch.bool).tril(half_window).triu(-half_window)
        assert torch.equal(banded_pair_mask(torch.empty(*prefix, 5), half_window), expected)

    def test_nested_band(self) -> None:
        band = banded_pair_mask(NestedTensor((torch.zeros(2), torch.zeros(4)), ragged_dims=(0,)), 1)
        for sample, length in zip(band, (2, 4), strict=True):
            assert torch.equal(sample, torch.ones(length, length, dtype=torch.bool).tril(1).triu(-1))

    def test_negative_window(self) -> None:
        with pytest.raises(ValueError, match="half_window"):
            banded_pair_mask(torch.zeros(1, 3), -1)

    def test_nested_packing_and_compile(self) -> None:
        empty_first = NestedTensor([torch.empty(0, dtype=torch.bool), torch.tensor([True, False])], ragged_dims=(0,))
        assert pair_mask_from_token_mask(empty_first).packed_offsets().tolist() == [0, 0, 4]
        with pytest.raises(ValueError, match="explicit canonical"):
            pair_mask_from_token_mask(NestedTensor([torch.ones(2, 3, dtype=torch.bool)], ragged_dims=(1,)))
        compiled = torch.compile(
            lambda m: pair_mask_from_token_mask(m).values(), backend="aot_eager", fullgraph=True, dynamic=True
        )
        for lengths in ((2, 3), (3, 5)):
            parts = tuple(torch.arange(n) % 2 == 0 for n in lengths)
            expected = torch.cat(tuple((p[:, None] & p[None, :]).reshape(-1) for p in parts))
            assert torch.equal(compiled(NestedTensor(parts, ragged_dims=(0,))), expected)


class TestWeightedMean:
    @pytest.fixture(params=["eager", "oops"])
    def backend(self, request: pytest.FixtureRequest) -> str:
        if request.param == "oops" and not callable(getattr(pytest.importorskip("oops"), "weighted_mean", None)):
            pytest.skip("OOps weighted_mean is unavailable")
        return request.param

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_overflow_and_integer_masks(self, dtype: torch.dtype) -> None:
        scores = torch.full((100,), 80.0, dtype=dtype, requires_grad=True)
        result = weighted_mean(scores, torch.full((100,), 1000.0, dtype=dtype))
        assert result.dtype == dtype
        torch.testing.assert_close(result, scores.new_tensor(80.0))
        masked = torch.tensor([20.0, 80.0, float("nan")], dtype=dtype, requires_grad=True)
        mean = weighted_mean(masked, torch.tensor([True, True, False]))
        torch.testing.assert_close(mean, masked.new_tensor(50.0))
        torch.testing.assert_close(torch.autograd.grad(mean, masked)[0], masked.new_tensor([0.5, 0.5, 0.0]))

    def test_zero_weight_and_mixed(self, backend: str) -> None:
        parts = [torch.tensor([2.0, 5.0], requires_grad=True), torch.tensor([7.0, 11.0, 13.0], requires_grad=True)]
        weights = torch.tensor([[1.0, 0.0, 42.0], [0.0, 1.0, 1.0]], requires_grad=True)
        result = weighted_mean(NestedTensor(parts, ragged_dims=(0,)), weights, backend=backend)
        g1, g2, gw = torch.autograd.grad(result.sum(), (*parts, weights))
        torch.testing.assert_close(result, torch.tensor([2.0, 12.0]))
        torch.testing.assert_close(g1, torch.tensor([1.0, 0.0]))
        torch.testing.assert_close(g2, torch.tensor([0.0, 0.5, 0.5]))
        torch.testing.assert_close(gw, torch.tensor([[0.0, 3.0, 0.0], [-2.5, -0.5, 0.5]]))

    @pytest.mark.parametrize("batch_first", [True, False])
    def test_mixed_batch_broadcast(self, backend: str, batch_first: bool) -> None:
        batch = 0 if batch_first else 1
        values = torch.arange(6.0).reshape(3, 2, 1).movedim(1, batch).requires_grad_()
        parts = tuple(torch.arange(1.0, n + 1).requires_grad_() for n in (2, 4))
        weights = NestedTensor(parts, ragged_dims=(0,), batch_first=batch_first)
        operation = weighted_mean
        if not batch_first:
            operation = torch.compile(operation, backend="aot_eager", fullgraph=True, dynamic=True)
        result = operation(values, weights, backend=backend)
        expected = torch.stack(
            [(x * w).sum(-1) / w.sum() for x, w in zip(values.unbind(batch), parts, strict=True)], dim=batch
        )
        torch.testing.assert_close(result, expected)
        seed = torch.arange(1.0, 7.0).reshape_as(expected)
        leaves = (values, *parts)
        torch.testing.assert_close(
            torch.autograd.grad(result, leaves, seed), torch.autograd.grad(expected, leaves, seed)
        )

    @pytest.mark.parametrize("axis", [0, 1])
    def test_retained_ragged_axis(self, backend: str, axis: int) -> None:
        parts = tuple(torch.randn(2, 3, 4, requires_grad=True) for _ in range(2))
        values = NestedTensor(parts, ragged_dims=(axis,), batch_first=False)
        result = weighted_mean(values, torch.ones(4), backend=backend)
        assert isinstance(result, NestedTensor) and result.ragged_dims == (axis,) and not result.batch_first
        for sample, part in zip(result.unbind(1), parts, strict=True):
            torch.testing.assert_close(sample, part.mean(-1))

    @pytest.mark.parametrize(
        ("shapes", "ragged"),
        [(((2, 3, 2), (2, 3, 4)), (2,)), (((2, 2), (4, 4)), (0, 1)), (((3,), (0,)), (0,))],
    )
    def test_ragged_empty_and_compile(self, shapes: tuple[tuple[int, ...], ...], ragged: tuple[int, ...]) -> None:
        values = [torch.full(s, 4.0, dtype=torch.float64, requires_grad=True) for s in shapes]
        weights = [torch.ones(s, dtype=torch.float64, requires_grad=True) for s in shapes]
        vl, wl = NestedTensor(values, ragged_dims=ragged), NestedTensor(weights, ragged_dims=ragged)
        fn = lambda v, w: weighted_mean(vl.packed_like(v), wl.packed_like(w))  # noqa: E731
        out = torch.compile(fn, backend="aot_eager", fullgraph=True, dynamic=True)(vl.values(), wl.values())
        flat = out.values() if isinstance(out, NestedTensor) else out
        assert flat[1].isnan() if shapes[-1] == (0,) else torch.allclose(flat, torch.full_like(flat, 4.0))
        assert all(torch.isfinite(g).all() for g in torch.autograd.grad(flat.nansum(), values))


class TestProjections:
    @pytest.mark.parametrize("payload", [-1.0, 0.5, 10000.0, float("nan"), float("inf")])
    def test_categories_mask_and_validation(self, payload: float) -> None:
        values = torch.tensor([[2.0, payload]], dtype=torch.float64)
        result = project_categories(values, torch.tensor([[True, False]]), num_classes=3)
        assert result.dtype == torch.int64 and result.tolist() == [[2, 0]]
        with pytest.raises(ValueError):
            project_categories(values, torch.ones_like(values, dtype=torch.bool), num_classes=3)

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_counts_validation_and_compile(self, dtype: torch.dtype) -> None:
        counts = torch.tensor([[100000.0, float("nan")]], dtype=torch.float64, requires_grad=True)
        selected = project_counts(counts, torch.tensor([[True, False]]))
        grad = torch.autograd.grad(torch.atan(selected / 3).to(dtype).sum(), counts)[0]
        assert selected.dtype == torch.float64 and torch.isfinite(grad).all() and grad[0, 1] == 0
        for bad in (-1.0, 0.5, float("inf")):
            with pytest.raises(ValueError):
                project_counts(torch.tensor([bad]), torch.tensor([True]))
