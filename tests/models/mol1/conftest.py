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

r"""Fixtures for Mol-1 tests."""

from __future__ import annotations

import pytest

from ofoldx.models.mol1 import Mol1Config


@pytest.fixture
def mol1_config() -> Mol1Config:
    return Mol1Config(
        single_size=8,
        pair_size=8,
        num_recycles=1,
        input_embeddings={
            "atom_hidden_size": 8,
            "atom_pair_hidden_size": 4,
            "num_atom_encoder_blocks": 1,
            "num_atom_encoder_attention_heads": 1,
            "num_query_atoms": 4,
            "num_key_atoms": 8,
        },
        trunk={
            "num_pairmixer_blocks": 1,
            "num_pairformer_blocks": 1,
            "pairmixer_pair_size": 6,
            "pairformer_pair_size": 4,
            "num_msa_stages": 1,
            "msa_size": 8,
            "msa_outer_product_hidden_size": 4,
            "msa_triangle_multiplication_hidden_size": 8,
            "msa_triangle_attention_head_size": 4,
            "num_msa_triangle_attention_heads": 1,
            "trunk_triangle_attention_head_size": 2,
            "num_trunk_triangle_attention_heads": 2,
            "num_pair_attention_heads": 1,
        },
        template={
            "hidden_size": 4,
            "num_blocks": 1,
            "num_distogram_bins": 4,
            "triangle_multiplication_hidden_size": 4,
            "triangle_attention_head_size": 2,
            "num_triangle_attention_heads": 1,
        },
        denoiser={
            "atom_hidden_size": 8,
            "atom_pair_hidden_size": 4,
            "token_hidden_size": 16,
            "num_token_encoder_blocks": 1,
            "num_token_encoder_attention_heads": 1,
            "num_atom_encoder_blocks": 1,
            "num_atom_encoder_attention_heads": 1,
            "num_atom_decoder_blocks": 1,
            "num_atom_decoder_attention_heads": 1,
            "num_query_atoms": 4,
            "num_key_atoms": 8,
        },
        confidence={
            "num_pairformer_blocks": 1,
            "num_pair_attention_heads": 1,
            "triangle_multiplication_hidden_size": 8,
            "triangle_attention_head_size": 4,
            "num_triangle_attention_heads": 1,
        },
    )
