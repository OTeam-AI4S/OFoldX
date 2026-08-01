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

r"""Fixtures for Boltz-1 tests."""

import pytest

from ofoldx.models.boltz1 import Boltz1Config


@pytest.fixture
def boltz1_config():
    def make(imitate_trunk=False, use_single_diffusion=False):
        return Boltz1Config(
            {
                "single_size": 8,
                "pair_size": 8,
                "atom_hidden_size": 8,
                "atom_pair_hidden_size": 4,
                "fourier_embedding_size": 8,
                "num_distogram_bins": 4,
                "num_recycles": 1,
                "use_msa": False,
                "input_embeddings": {"num_atom_encoder_blocks": 1, "num_atom_encoder_attention_heads": 1},
                "trunk": {
                    "num_pairformer_blocks": 1,
                    "num_pair_attention_heads": 1,
                    "trunk_triangle_attention_head_size": 4,
                    "num_trunk_triangle_attention_heads": 1,
                    "trunk_pair_dropout": 0,
                },
                "denoiser": {
                    "atom_hidden_size": 8,
                    "atom_pair_hidden_size": 4,
                    "num_query_atoms": 4,
                    "num_key_atoms": 4,
                    "num_atom_encoder_blocks": 1,
                    "num_atom_decoder_blocks": 1,
                    "num_token_encoder_blocks": 1,
                    "num_atom_attention_heads": 1,
                    "num_token_encoder_attention_heads": 1,
                    "num_conditioning_transitions": 2,
                },
                "confidence": {
                    "imitate_trunk": imitate_trunk,
                    "num_pairformer_blocks": 1,
                    "num_pair_attention_heads": 1,
                    "triangle_attention_head_size": 4,
                    "num_triangle_attention_heads": 1,
                    "num_distogram_bins": 4,
                    "num_plddt_bins": 4,
                    "num_pae_bins": 4,
                    "num_pde_bins": 4,
                    "pair_dropout": 0,
                    "use_single_diffusion": use_single_diffusion,
                },
            }
        )

    return make
