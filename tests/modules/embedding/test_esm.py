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

import torch
from transformers import EsmConfig, EsmModel

from ofoldx.modules.embedding.esm import esm_token_embedding


class TestEsmEmbedding:
    def test_token_embedding(self) -> None:
        encoder = EsmModel(
            EsmConfig(vocab_size=16, hidden_size=8, num_hidden_layers=1, num_attention_heads=2, pad_token_id=0),
            add_pooling_layer=False,
        ).eval()
        tokens = torch.tensor([[[1, 3, 2], [1, 4, 2]]])
        residue = torch.tensor([[4, 1, 0]])
        available = torch.tensor([[True, True, False]])

        result = esm_token_embedding(encoder, tokens, tokens != 0, residue, available)
        hidden = encoder(tokens[0]).last_hidden_state
        expected = torch.stack((hidden[1, 1], hidden[0, 1], hidden.new_zeros(8))).unsqueeze(0)
        torch.testing.assert_close(result, expected)
