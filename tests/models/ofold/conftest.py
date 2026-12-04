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

r"""Fixtures for OFold tests."""

from __future__ import annotations

import pytest

from ofoldx.models.ofold import OFoldConfig


@pytest.fixture
def ofold_config():
    def build(**overrides) -> OFoldConfig:
        values = {
            "single_size": 16,
            "pair_size": 8,
            "num_recycles": 1,
            "template": {"hidden_size": 8, "num_blocks": 1, "num_distogram_bins": 3},
            "trunk": {"num_pairformer_blocks": 1, "num_msa_stages": 2},
            "denoiser": {
                "num_token_encoder_blocks": 1,
                "num_token_encoder_attention_heads": 1,
                "atom_hidden_size": 8,
                "atom_pair_hidden_size": 4,
                "token_hidden_size": 16,
                "num_atom_encoder_blocks": 1,
                "num_atom_encoder_attention_heads": 1,
                "num_atom_decoder_blocks": 1,
                "num_atom_decoder_attention_heads": 1,
                "num_query_atoms": 32,
                "num_key_atoms": 128,
            },
            "confidence": {"num_pairformer_blocks": 1},
        }
        return OFoldConfig(**(values | overrides))

    return build
