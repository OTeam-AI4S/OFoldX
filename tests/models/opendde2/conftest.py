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

r"""Fixtures for OpenDDE v2 tests."""

from __future__ import annotations

import pytest

from ofoldx.models.opendde2 import OpenDDE2Config


@pytest.fixture
def opendde2_config() -> OpenDDE2Config:
    return OpenDDE2Config(
        single_size=16,
        pair_size=8,
        atom_token_size=16,
        diffusion_pair_size=8,
        num_recycles=1,
        max_constraint_distance=16.0,
        trunk={
            "num_pairformer_blocks": 1,
            "num_pair_attention_heads": 4,
            "triangle_attention_head_size": 4,
            "num_msa_stages": 1,
        },
        template={"hidden_size": 8, "num_blocks": 1, "num_distogram_bins": 3},
        structural_tokens={"num_refiner_blocks": 1, "num_pair_attention_heads": 4},
        denoiser={"num_token_encoder_blocks": 1, "num_atom_encoder_blocks": 1, "num_atom_decoder_blocks": 1},
        confidence={"num_pairformer_blocks": 1, "num_pair_attention_heads": 4},
    )
