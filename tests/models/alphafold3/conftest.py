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

r"""Fixtures for AlphaFold 3 tests."""

import pytest

from ofoldx.models.alphafold3 import AlphaFold3Config, AlphaFold3Model


@pytest.fixture
def alphafold3_model():
    def build(**settings):
        config = AlphaFold3Config(
            single_size=16,
            pair_size=8,
            num_recycles=1,
            trunk={
                "num_pairformer_blocks": 1,
                "msa_size": 8,
                "num_msa_stages": 2,
                "num_msa_attention_heads": 2,
            },
            denoiser={"num_token_encoder_blocks": 1, "num_atom_encoder_blocks": 1, "num_atom_decoder_blocks": 1},
            confidence={"num_pairformer_blocks": 1},
            **settings,
        )
        return AlphaFold3Model(config).eval().set_backend("eager")

    return build
