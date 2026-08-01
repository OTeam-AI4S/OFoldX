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

from pathlib import Path

import pytest

from ofoldx.chemistry.definitions import define_component
from ofoldx.data.molecular import DefinitionScope
from ofoldx.io.cif import read_cif
from ofoldx.io.mmcif.decode import decode_components
from ofoldx.models.odesign import ODesignConfig, ODesignModel


@pytest.fixture(scope="module")
def inosine_components():
    # DI and I are cut from the wwPDB CCD snapshot.
    # Source SHA256: d5be0434a719108e2dd50708b17b0af26b088c1ce7d751a668aeecf9bdc26949.
    fixture = Path(__file__).parent / "fixtures" / "inosine.cif"
    return {
        block.name: define_component(
            decode_components(block.categories, block=block.name).components[block.name], scope=DefinitionScope.ARCHIVE
        )
        for block in read_cif(fixture).blocks
    }


@pytest.fixture
def odesign_model() -> ODesignModel:
    config = ODesignConfig(
        single_size=16,
        pair_size=8,
        num_recycles=1,
        input_embeddings={
            "atom_hidden_size": 8,
            "atom_pair_hidden_size": 4,
            "num_atom_encoder_blocks": 1,
            "num_atom_encoder_attention_heads": 1,
            "num_query_atoms": 4,
            "num_key_atoms": 4,
        },
        constraint_embeddings={"hidden_size": 8, "num_blocks": 1, "num_distogram_bins": 4},
        trunk={"num_pairformer_blocks": 1, "num_msa_stages": 2, "msa_pair_dropout": 0.37},
        denoiser={
            "num_token_encoder_blocks": 1,
            "num_token_encoder_attention_heads": 1,
            "atom_hidden_size": 8,
            "atom_pair_hidden_size": 4,
            "token_hidden_size": 16,
            "num_atom_encoder_blocks": 1,
            "num_atom_encoder_attention_heads": 1,
            "num_atom_decoder_blocks": 1,
            "num_atom_decoder_attention_heads": 1,
            "num_query_atoms": 4,
            "num_key_atoms": 4,
        },
        pairwise={"num_distogram_bins": 4, "bond_hidden_size": 8, "num_bond_classes": 3},
    )
    return ODesignModel(config).eval().set_backend("eager")
