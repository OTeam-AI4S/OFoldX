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

r"""Behavior of the OpenDDE v1 folding pipeline."""

from __future__ import annotations

import numpy as np

from ofoldx import pipeline
from ofoldx.models.opendde1 import OpenDDE1Config, OpenDDE1Model, OpenDDE1Pipeline, OpenDDE1Processor


def test_local_folding(tmp_path, peptide):
    config = OpenDDE1Config(
        single_size=16,
        pair_size=8,
        atom_token_size=16,
        diffusion_pair_size=8,
        num_recycles=1,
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
    model = OpenDDE1Model(config)
    OpenDDE1Pipeline(model=model, processor=OpenDDE1Processor.from_model(model)).save(tmp_path)
    fold = pipeline("fold", model=tmp_path, backend="eager")
    structure = peptide("ALA", "GLY")

    (prediction,) = fold(
        structure, num_samples=1, num_sampling_steps=1, churn_rate=0.0, step_scale=1.0, seed=1016
    ).predictions

    assert prediction.structure.coordinates.shape == structure.coordinates.shape
    assert prediction.structure.coordinate_mask.any()
    assert np.isfinite(prediction.structure.coordinates[prediction.structure.coordinate_mask]).all()
    assert {"mean_plddt", "ptm", "ranking_score"} <= prediction.scores.keys()
    assert np.isfinite(prediction.scores["ranking_score"].value)
