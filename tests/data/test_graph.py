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

r"""Collation and reconstruction of heterogeneous graph inputs."""

from __future__ import annotations

import pytest
import torch

from ofoldx.data.graph import HeteroData, batch_graphs


class TestBatchGraphs:
    def test_roundtrip(self, device: str) -> None:
        first, second = HeteroData(), HeteroData()
        first["a"].x = torch.ones(2, 1, device=device)
        first["b"].x = torch.ones(3, 1, device=device)
        second["a"].x = torch.ones(1, 1, device=device)
        second["b"].x = torch.ones(2, 1, device=device)
        edge = torch.tensor([[0], [1]], device=device)
        second["a", "b"].edge_index = edge

        batch = batch_graphs([first, second])
        torch.testing.assert_close(batch["a", "b"].edge_index, edge + edge.new_tensor([[2], [3]]))
        empty, restored = batch.to_data_list()
        assert empty["a", "b"].edge_index.shape == (2, 0)
        torch.testing.assert_close(restored["a", "b"].edge_index, edge)
        torch.testing.assert_close(restored["b"].batch, torch.zeros(2, dtype=torch.long, device=device))

    @pytest.mark.parametrize("shapes", [((), ()), ((4, 1), (5, 1))], ids=["scalar", "ragged"])
    def test_attribute_gradients(self, shapes: tuple[tuple[int, ...], ...]) -> None:
        graphs = [HeteroData(), HeteroData()]
        scores = [torch.ones(shape, dtype=torch.float64, requires_grad=True) for shape in shapes]
        for graph, score in zip(graphs, scores, strict=True):
            graph["a"].x = torch.ones(2, 1)
            graph["a"].score = score

        batch = batch_graphs(graphs)
        second = batch.to_data_list()[1]
        loss = batch["a"].score[0].sum() + 2 * second["a"].score.sum()
        first_grad, second_grad = torch.autograd.grad(loss, scores)
        torch.testing.assert_close(first_grad, torch.ones_like(scores[0]))
        torch.testing.assert_close(second_grad, torch.full_like(scores[1], 2))

    @pytest.mark.parametrize("index", [0, 1], ids=["first", "last"])
    def test_missing_edge_attribute(self, index: int) -> None:
        graphs = [HeteroData(), HeteroData()]
        for graph in graphs:
            graph["a"].x = torch.ones(2, 1)
            graph["a", "a"].edge_index = torch.tensor([[0], [1]])
        graphs[index]["a", "a"].label = torch.tensor(7)

        restored = batch_graphs(graphs).to_data_list()
        assert restored[index]["a", "a"].label == 7
        assert "label" not in restored[1 - index]["a", "a"]
