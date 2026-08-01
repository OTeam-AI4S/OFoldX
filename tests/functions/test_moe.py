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

from ofoldx.data.tokenization import TOKENS
from ofoldx.functions.moe import (
    MODALITIES,
    PAIR_ROUTING_GROUPS,
    build_atom_window_routing,
    build_pair_routing,
    token_modalities_from_classes,
)


class TestMoeRouting:
    def test_multimodal_token_and_pair(self) -> None:
        assert len(MODALITIES) == 4 and len(PAIR_ROUTING_GROUPS) == 14
        token_ids = torch.tensor(
            [[TOKENS.index("A"), TOKENS.index("DNA_A"), TOKENS.index("RNA_A"), TOKENS.index("OTHER"), 0]]
        )
        token_mask = torch.tensor([[True, True, True, True, False]])
        chain_index = torch.tensor([[0, 1, 2, 3, -1]])

        modalities = token_modalities_from_classes(token_ids)
        assert modalities[0, :4].tolist() == [0, 1, 2, 3]

        masked_modalities = modalities.clone()
        masked_modalities[0, 4] = -99
        pair_group_indices, pair_mask = build_pair_routing(masked_modalities, chain_index, token_mask)
        assert pair_mask is not None and pair_group_indices.shape == (1, 5, 5)
        assert [int(pair_group_indices[0, i, i]) for i in range(4)] == [0, 1, 2, 3]
        assert int(pair_group_indices[0, 0, 1]) == int(pair_group_indices[0, 1, 0]) == 5
        assert int(pair_group_indices[0, 1, 2]) == int(pair_group_indices[0, 2, 1]) == 9
        assert not bool(pair_mask[0, :, 4].any())

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
    def test_graph_replay(self) -> None:
        token_ids = torch.arange(len(TOKENS), device="cuda").unsqueeze(0)
        chain_index = token_ids.clone()
        mask = torch.ones_like(token_ids, dtype=torch.bool)

        def route() -> tuple[torch.Tensor, torch.Tensor]:
            modalities = token_modalities_from_classes(token_ids)
            pair, _ = build_pair_routing(modalities, chain_index, mask)
            _, _, atom_pair, _ = build_atom_window_routing(
                modalities, chain_index, mask, chain_index, mask, num_query_atoms=4, num_key_atoms=8
            )
            return pair, atom_pair

        route()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = route()
        token_ids.copy_(token_ids.flip(-1))
        graph.replay()
        torch.testing.assert_close(captured, route())
