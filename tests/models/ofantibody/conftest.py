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

from ofoldx.chemistry.construction import PolymerSequence, Recipe, build_system
from ofoldx.models.ofantibody import OFAntibodyConfig, OFAntibodyDenoiserConfig, OFAntibodyModel


@pytest.fixture
def antibody_complex(library, placed):
    recipe = Recipe(
        {
            "Ag": PolymerSequence("polypeptide(L)", ("ALA", "SER", "LYS")),
            "Ab": PolymerSequence("polypeptide(L)", ("ALA", "GLY", "SER")),
        },
        {"A": "Ag", "B": "Ab"},
    )
    system, _, _ = build_system(recipe, library)
    return placed(system)


@pytest.fixture
def antibody_model():
    config = OFAntibodyConfig(
        single_size=16,
        pair_size=8,
        num_recycles=1,
        input_embeddings={
            "atom_hidden_size": 8,
            "atom_pair_hidden_size": 4,
            "num_atom_encoder_blocks": 1,
            "num_atom_encoder_attention_heads": 2,
            "num_query_atoms": 8,
            "num_key_atoms": 8,
        },
        constraint_embeddings={
            "hidden_size": 8,
            "num_blocks": 1,
            "num_distogram_bins": 8,
            "dropout": 0.0,
        },
        trunk={
            "num_pairformer_blocks": 1,
            "num_msa_stages": 1,
            "trunk_pair_dropout": 0.0,
            "msa_dropout": 0.0,
            "msa_pair_dropout": 0.0,
        },
        denoiser=OFAntibodyDenoiserConfig(
            num_common_blocks=1,
            num_head_blocks=1,
            num_token_encoder_attention_heads=2,
            heads=("crystal", "distill", "crystal_pdb"),
            default_head="crystal",
            atom_hidden_size=8,
            atom_pair_hidden_size=4,
            token_hidden_size=16,
            num_atom_encoder_blocks=1,
            num_atom_encoder_attention_heads=2,
            num_atom_decoder_blocks=1,
            num_atom_decoder_attention_heads=2,
            num_query_atoms=8,
            num_key_atoms=8,
        ),
        sampler={"num_sampling_steps": 3},
        distogram={"num_bins": 8},
        confidence={
            "num_pairformer_blocks": 1,
            "num_plddt_bins": 8,
            "num_pae_bins": 8,
            "num_pde_bins": 8,
        },
    )
    return OFAntibodyModel(config).eval().set_backend("eager")
