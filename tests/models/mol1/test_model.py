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

"""Mol-1's mixed-width trunk survives a native repository round trip."""

import numpy as np
import torch

from ofoldx.models.mol1 import Mol1Config, Mol1Model, Mol1Pipeline, Mol1Processor


def test_mol1_repository_roundtrip(native_repository_roundtrip, peptide, tmp_path):
    config = Mol1Config(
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
    model = Mol1Model(config).double().eval().set_backend("eager")
    processor = Mol1Processor.from_model(model, dtype=torch.float64)
    loaded, loaded_processor = native_repository_roundtrip(model, processor, tmp_path / "mol1")
    assert isinstance(loaded, Mol1Model)
    assert isinstance(loaded_processor, Mol1Processor)

    structure = peptide("GLY", "ALA")
    original = Mol1Pipeline(model=model, processor=processor)
    restored = Mol1Pipeline(model=loaded, processor=loaded_processor)
    options = {"num_samples": 1, "num_sampling_steps": 1, "seed": 1016}
    expected = original(structure, **options).predictions[0].structure
    result = restored(structure, **options)
    assert len(result.predictions) == 1
    actual = result.predictions[0].structure
    mask = actual.coordinate_mask
    np.testing.assert_array_equal(mask, expected.coordinate_mask)
    assert mask.any() and np.isfinite(actual.coordinates[mask]).all()
    np.testing.assert_allclose(actual.coordinates[mask], expected.coordinates[mask])
