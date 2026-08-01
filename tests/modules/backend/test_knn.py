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

r"""Behaviour of ofoldx.modules.backend.knn: masked k-nearest neighbours and node gathers."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from danling.tensors import NestedTensor

from ofoldx.modules.backend.knn import gather_nodes, masked_knn

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


class TestMaskedKnn:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_excludes_masked_neighbors(self, dtype: torch.dtype) -> None:
        coordinates = torch.tensor(
            [[[0.0, 0.0, 0.0], [float("nan"), 0.0, 0.0], [5.0, 0.0, 0.0], [1.0, 0.0, 0.0]]],
            dtype=dtype,
            requires_grad=True,
        )
        mask = torch.tensor([[True, False, True, True]])

        distances, indices, valid = masked_knn(coordinates, mask, 4, eps=1e-6)
        assert distances.dtype == dtype
        assert indices[0, 0].tolist() == [0, 3, 2, 0]
        assert valid[0, 0].tolist() == [True, True, True, False]
        assert not valid[0, 1].any()

        grad = torch.autograd.grad(distances.float().sum(), coordinates)[0]
        assert torch.isfinite(grad).all() and torch.count_nonzero(grad[:, 1]) == 0

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_empty_and_padded_widths(self, dtype: torch.dtype) -> None:
        empty_coords = torch.empty(2, 0, 3, dtype=dtype, requires_grad=True)
        distances, indices, valid = masked_knn(empty_coords, torch.empty(2, 0, dtype=torch.bool), 3, eps=0)
        assert distances.shape == indices.shape == valid.shape == (2, 0, 3)
        torch.testing.assert_close(
            torch.autograd.grad(distances.sum(), empty_coords)[0], torch.zeros_like(empty_coords)
        )

        coords = torch.zeros(1, 2, 3, dtype=dtype, requires_grad=True)
        mask = torch.ones(1, 2, dtype=torch.bool)
        zero_k, _, _ = masked_knn(coords, mask, 0, eps=0)
        assert zero_k.shape == (1, 2, 0)
        wide, _, wide_valid = masked_knn(coords, mask, np.int64(5), eps=0)
        assert wide.shape == (1, 2, 5) and wide_valid[..., :2].all() and not wide_valid[..., 2:].any()

    def test_rejects_invalid_inputs(self) -> None:
        coords = torch.zeros(1, 2, 3)
        mask = torch.ones(1, 2, dtype=torch.bool)
        with pytest.raises(ValueError, match="num_neighbors"):
            masked_knn(coords, mask, -1)
        with pytest.raises(TypeError, match="NestedTensor"):
            masked_knn(coords, NestedTensor([torch.ones(2, dtype=torch.bool)], ragged_dims=(0,)), 1)

    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize(
        ("points_data", "expected_order"),
        [
            pytest.param([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [1.0, 0.0, 0.0]], [0, 2, 1], id="distinct"),
            pytest.param([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [0, 1, 2], id="tie"),
        ],
    )
    def test_ties_and_gradients(
        self, dtype: torch.dtype, points_data: list[list[float]], expected_order: list[int]
    ) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        points = torch.tensor(points_data, dtype=dtype, device=device, requires_grad=True)
        mask = torch.ones(3, dtype=torch.bool, device=device)
        coordinates = NestedTensor([points], ragged_dims=(0,))
        masks = NestedTensor([mask], ragged_dims=(0,))
        neighbor = expected_order[1]
        for backend in ("eager", "auto"):
            _, dense_indices, _ = masked_knn(points, mask, 3, eps=0, backend=backend)
            assert dense_indices[0].tolist() == expected_order
            distances, indices, valid = masked_knn(coordinates, masks, 3, eps=0, backend=backend)
            assert indices[0][0].tolist() == expected_order
            assert valid[0][0].all()
            expected = torch.linalg.vector_norm((points[neighbor] - points[0]).float()).to(dtype)
            if dtype == torch.float64:
                expected = torch.linalg.vector_norm(points[neighbor] - points[0])
            torch.testing.assert_close(distances[0][0, 1], expected)
            torch.testing.assert_close(
                torch.autograd.grad(distances[0][0, 1], points, retain_graph=True),
                torch.autograd.grad(expected, points),
            )

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("num_neighbors", [0, 2, 5])
    def test_nested_empty_and_padding(self, dtype: torch.dtype, num_neighbors: int) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        samples = [
            torch.tensor(
                [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 0.0, 0.0]], device=device, dtype=dtype, requires_grad=True
            ),
            torch.empty(0, 3, device=device, dtype=dtype, requires_grad=True),
            torch.tensor([[3.0, 4.0, 0.0]], device=device, dtype=dtype, requires_grad=True),
        ]
        masks = [torch.ones(s.shape[0], device=device, dtype=torch.bool) for s in samples]
        distances, indices, valid = masked_knn(
            NestedTensor(samples, ragged_dims=(0,)),
            NestedTensor(masks, ragged_dims=(0,)),
            num_neighbors,
            eps=0,
        )
        for sample, d, idx, v in zip(samples, distances, indices, valid, strict=True):
            count = min(len(sample), num_neighbors)
            expected, order = torch.cdist(sample, sample).sort(stable=True)
            torch.testing.assert_close(d[:, :count], expected[:, :count])
            torch.testing.assert_close(idx[:, :count], order[:, :count])
            assert v[:, :count].all() and not v[:, count:].any()
            assert not idx[:, count:].any()
            if len(sample) and num_neighbors > count:
                torch.testing.assert_close(d[:, count:], (expected[:, -1:] + 1).expand_as(d[:, count:]))
        padding = distances.values().masked_fill(valid.values(), 0)
        for grad in torch.autograd.grad(padding.sum(), samples):
            torch.testing.assert_close(grad, torch.zeros_like(grad))


class TestGatherNodes:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_dense_and_nested_gather(self, dtype: torch.dtype) -> None:
        nodes = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]], dtype=dtype, requires_grad=True)
        neighbors = torch.tensor([[[2, 0], [1, 2], [0, 1]]])
        gathered = gather_nodes(nodes, neighbors)
        assert gathered.shape == (1, 3, 2, 2) and gathered.dtype == dtype
        torch.testing.assert_close(gathered[0, 0], torch.tensor([[5.0, 6.0], [1.0, 2.0]], dtype=dtype))
        gathered.float().sum().backward()
        assert nodes.grad is not None and torch.isfinite(nodes.grad).all()

        nested_nodes = NestedTensor([torch.tensor([[1.0], [2.0]], dtype=dtype), torch.tensor([[9.0]], dtype=dtype)])
        nested_idx = NestedTensor([torch.tensor([[1], [0]]), torch.tensor([[0]])])
        nested_out = gather_nodes(nested_nodes, nested_idx)
        torch.testing.assert_close(nested_out[0], torch.tensor([[[2.0]], [[1.0]]], dtype=dtype))

        with pytest.raises(TypeError, match="NestedTensor"):
            gather_nodes(nodes, nested_idx)
