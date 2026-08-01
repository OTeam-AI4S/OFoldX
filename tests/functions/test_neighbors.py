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

r"""Neighborhood selection and pair alignment."""

from __future__ import annotations

import torch

from ofoldx.functions.neighbors import make_full_graph, make_protein_topk_graph, make_topk_graph


class TestNeighbors:
    def test_local_budget_and_full(self) -> None:
        # Nodes 0 and 1 are sequence neighbors, while each is spatially closer to node 2.
        coordinates = torch.tensor([[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [1.0, 0.0, 0.0]]], dtype=torch.float64)
        pair = torch.arange(9).reshape(1, 3, 3, 1)
        index = torch.tensor([[0, 1, 50]])
        _, local = make_topk_graph(coordinates, pair, index, top_k=1, local_cutoff=2)
        _, independent = make_protein_topk_graph(coordinates, pair, index, top_k=1, local_cutoff=2)
        full_graph, full_values = make_full_graph(coordinates, pair, index)
        assert local.flatten().tolist() == [1, 3, 6]
        assert independent.flatten().tolist() == [1, 2, 3, 5, 6]
        assert full_graph.src.numel() == 6 and full_values.flatten().tolist() == [1, 2, 3, 5, 6, 7]
