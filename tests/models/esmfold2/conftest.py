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

r"""Shared ESMFold2 test fixtures."""

from __future__ import annotations

import pytest


@pytest.fixture
def esm_config():
    from ofoldx.models.esmfold2 import EsmFold2Config, EsmFold2ExperimentalConfig

    def make_config(experimental):
        config_type = EsmFold2ExperimentalConfig if experimental else EsmFold2Config
        return config_type(
            {
                "single_size": 16,
                "pair_size": 16,
                "num_recycles": 1,
                "input_embeddings": {
                    "atom_encoder": {
                        "atom_hidden_size": 8,
                        "token_hidden_size": 16,
                        "num_blocks": 1,
                        "num_attention_heads": 1,
                        "sliding_window_size": 8,
                        "num_spatial_rope_pairs_per_axis": 1,
                        "num_reference_space_rope_pairs": 1,
                    },
                },
                "esmc": {
                    "hidden_size": 8,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 1,
                    "intermediate_size": 16,
                    "max_position_embeddings": 16,
                },
                "language_model_encoder": {"enabled": False, "dropout": 0},
                "language_model_dropout": 0,
                "force_language_model_dropout": False,
                "use_msa_features": False,
                "msa_encoder": {"enabled": False},
                "folding_stack": {"num_blocks": 1},
                "parcae": {"num_coda_blocks": 0},
                "diffusion_structure_head": {
                    "num_distogram_bins": 4,
                    "denoiser": {
                        "atom_hidden_size": 8,
                        "token_hidden_size": 8,
                        "pair_size": 16,
                        "fourier_embedding_size": 8,
                        "num_atom_blocks": 1,
                        "num_atom_attention_heads": 1,
                        "num_token_encoder_blocks": 1,
                        "num_token_encoder_attention_heads": 1,
                    },
                },
                "confidence": {
                    "num_plddt_bins": 4,
                    "num_pae_bins": 4,
                    "num_pde_bins": 4,
                    "num_distogram_bins": 4,
                    "folding_stack": {"num_blocks": 1},
                },
            }
        )

    return make_config
