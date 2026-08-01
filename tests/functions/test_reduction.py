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

from ofoldx.functions.reduction import grouped_softmax, indexed_sum, indexed_weighted_mean, weighted_mean


class TestIndexedReductions:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize(("shape", "dim"), [((4, 2, 3), 0), ((2, 4, 3), 1)])
    def test_sum_axes_and_gradients(self, dtype: torch.dtype, shape: tuple[int, ...], dim: int) -> None:
        index = torch.tensor([2, 0, 2, 1])
        values = torch.randn(shape, dtype=dtype, requires_grad=True)
        actual = indexed_sum(values, index, num_groups=4, dim=dim)
        leading = values.movedim(dim, 0)
        expected = torch.stack([leading[index == g].sum(dim=0) for g in range(4)]).movedim(0, dim)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual.square().sum(), values, retain_graph=True)[0],
            torch.autograd.grad(expected.square().sum(), values)[0],
        )

    def test_weighted_mean_groups(self) -> None:
        values = torch.tensor([[2.0, 1.0], [6.0, 5.0], [9.0, torch.nan]], dtype=torch.float32, requires_grad=True)
        weights = values.new_tensor([[1.0], [3.0], [0.0]], requires_grad=True)
        means = indexed_weighted_mean(values, weights, torch.tensor([0, 0, 1]), 3)
        torch.testing.assert_close(means[0], values.new_tensor([5.0, 4.0]))
        assert means[1:].isnan().all()
        vg, wg = torch.autograd.grad(means.nansum(), (values, weights))
        torch.testing.assert_close(vg, values.new_tensor([[0.25, 0.25], [0.75, 0.75], [0.0, 0.0]]))
        torch.testing.assert_close(wg, weights.new_tensor([[-1.5], [0.5], [0.0]]))


class TestGroupedSoftmax:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("dim", [0, -1])
    def test_axes_and_gradients(self, dtype: torch.dtype, dim: int) -> None:
        shape = [2, 3, 2]
        shape[dim] = 4
        values = torch.randn(shape, dtype=dtype, requires_grad=True)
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


class TestWeightedMean:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_masked_mean_and_gradients(self, dtype: torch.dtype, device: str) -> None:
        masked = torch.tensor([20.0, 80.0, float("nan")], device=device, dtype=dtype, requires_grad=True)
        mean = weighted_mean(masked, torch.tensor([True, True, False], device=device))
        torch.testing.assert_close(mean, masked.new_tensor(50.0))
        torch.testing.assert_close(torch.autograd.grad(mean, masked)[0], masked.new_tensor([0.5, 0.5, 0.0]))

        values = torch.tensor([[0.0, 1.0], [1.0, 3.0]], device=device, dtype=dtype, requires_grad=True)
        weights = torch.tensor([0.5], device=device, dtype=dtype, requires_grad=True)
        result = weighted_mean(values, weights)
        gx, gw = torch.autograd.grad(result.sum(), (values, weights))
        torch.testing.assert_close(result, values.new_tensor([0.5, 2.0]))
        torch.testing.assert_close(gx, torch.full_like(values, 0.5))
        torch.testing.assert_close(gw, torch.zeros_like(weights))
