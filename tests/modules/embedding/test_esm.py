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

r"""ESM embedding projection onto residue tokens."""

from __future__ import annotations

import pytest
import torch
from danling.tensors import NestedTensor
from multimolecule import Esm2Config, Esm2Model

from ofoldx.modules.embedding.esm import esm_token_embedding


class TestEsmEmbedding:
    @pytest.mark.parametrize("nested", [False, True], ids=["dense", "nested"])
    def test_token_embedding(self, nested: bool) -> None:
        encoder = Esm2Model(
            Esm2Config(
                vocab_size=16,
                hidden_size=8,
                num_hidden_layers=1,
                num_attention_heads=2,
                intermediate_size=16,
                pad_token_id=0,
            ),
            add_pooling_layer=False,
        ).eval()
        rows = torch.tensor([[1, 6, 2, 0], [1, 7, 8, 2]])
        short = torch.tensor([[1, 8, 2]])
        indices = torch.tensor([6, 1, 0])
        if nested:
            tokens = NestedTensor([rows, short], ragged_dims=(0, 1))
            residue = NestedTensor([indices, torch.tensor([1])])
        else:
            tokens = rows.unsqueeze(0)
            residue = indices.unsqueeze(0)

        result = esm_token_embedding(encoder, tokens, tokens != 0, residue, residue != 0)
        hidden = encoder(rows, attention_mask=rows != 0).last_hidden_state
        expected = torch.stack((hidden[1, 2], hidden[0, 1], hidden.new_zeros(8)))
        torch.testing.assert_close(result[0], expected)
        if nested:
            torch.testing.assert_close(result[1], encoder(short).last_hidden_state[0, 1:2])
