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

r"""Behaviour of ofoldx.functions.graph: masked k-nearest neighbours and node gathers."""

from __future__ import annotations

import pytest
import torch

from ofoldx.functions.graph import gather_nodes, masked_knn


class TestMaskedKnn:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_excludes_masked_neighbors(self, dtype: torch.dtype, device: str) -> None:
        coordinates = torch.tensor(
            [[[0.0, 0.0, 0.0], [float("nan"), 0.0, 0.0], [5.0, 0.0, 0.0], [1.0, 0.0, 0.0]]],
            device=device,
            dtype=dtype,
            requires_grad=True,
        )
        mask = torch.tensor([[True, False, True, True]], device=device)

        distances, indices, valid = masked_knn(coordinates, mask, 4, eps=1e-6)
        assert distances.dtype == dtype
        assert indices[0, 0].tolist() == [0, 3, 2, 0]
        assert valid[0, 0].tolist() == [True, True, True, False]
        assert not valid[0, 1].any()

        grad = torch.autograd.grad(distances.sum(), coordinates)[0]
        assert torch.isfinite(grad).all() and torch.count_nonzero(grad[:, 1]) == 0


class TestGatherNodes:
    def test_gathers_neighbor_features(self) -> None:
        nodes = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]], requires_grad=True)
        neighbors = torch.tensor([[[2, 0], [1, 2], [0, 1]]])
        gathered = gather_nodes(nodes, neighbors)
        assert gathered.shape == (1, 3, 2, 2)
        torch.testing.assert_close(gathered[0, 0], torch.tensor([[5.0, 6.0], [1.0, 2.0]]))
        gathered.sum().backward()
        torch.testing.assert_close(nodes.grad, torch.full_like(nodes, 2))
