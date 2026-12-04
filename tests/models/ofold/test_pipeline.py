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

"""Behavior of ofoldx.models.ofold.pipeline."""

import numpy as np
import pytest

from ofoldx import pipeline as load_pipeline
from ofoldx.models.ofold import OFoldConfig, OFoldModel, OFoldPipeline, OFoldProcessor


@pytest.mark.parametrize("moe", [None, {"num_experts": 4, "top_k": 2, "hidden_divisor": 2}])
def test_fold_roundtrip(tmp_path, peptide, moe):
    config = OFoldConfig(
        single_size=16,
        pair_size=8,
        moe=moe,
        num_recycles=1,
        template={"hidden_size": 8, "num_blocks": 1, "num_distogram_bins": 3},
        trunk={"num_pairformer_blocks": 1, "num_msa_stages": 2},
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
            "num_query_atoms": 32,
            "num_key_atoms": 128,
        },
        confidence={"num_pairformer_blocks": 1},
    )
    model = OFoldModel(config).eval().set_backend("eager")
    OFoldPipeline(model=model, processor=OFoldProcessor.from_model(model)).save(tmp_path)
    fold = load_pipeline("fold", model=tmp_path, backend="eager")
    structure = peptide("ALA", "GLY")
    result = fold(structure, num_samples=1, num_sampling_steps=1, seed=1016)
    prediction = result.predictions[0].structure
    assert prediction.coordinates.shape == structure.coordinates.shape
    assert prediction.coordinate_mask.any()
    assert np.isfinite(prediction.coordinates[prediction.coordinate_mask]).all()
