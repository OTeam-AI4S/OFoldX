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

r"""Behavior of the OpenDDE v2 folding pipeline."""

from __future__ import annotations

import numpy as np

from ofoldx import pipeline
from ofoldx.data.molecular import AtomSite, ComponentRef
from ofoldx.models.opendde2 import (
    OpenDDE2Config,
    OpenDDE2Model,
    OpenDDE2PairDistanceConstraint,
    OpenDDE2Pipeline,
    OpenDDE2Processor,
    OpenDDE2SiteDistanceConstraint,
)


def test_local_folding(tmp_path, peptide):
    config = OpenDDE2Config(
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
    model = OpenDDE2Model(config)
    OpenDDE2Pipeline(model=model, processor=OpenDDE2Processor.from_model(model)).save(tmp_path)
    fold = pipeline("fold", model=tmp_path, backend="eager")
    structure = peptide("ALA", "GLY")

    first, second = (AtomSite("A", 0, "CA"),), (ComponentRef("A", 1),)
    constraints = {
        "pair_constraints": (
            OpenDDE2PairDistanceConstraint(first, second, max_distance=8.0, min_distance=4.0),
            OpenDDE2PairDistanceConstraint(second, first, max_distance=6.0),
        ),
        "site_constraints": (OpenDDE2SiteDistanceConstraint(second, first, max_distance=10.0),),
    }
    assert fold.prepare(structure).features.residue.distance_constraint is None
    prepared = fold.prepare(structure, **constraints)
    expected = np.zeros((1, 2, 2, 5))
    expected[0, 0, 1, :3] = expected[0, 1, 0, :3] = (1.0, 0.25, 0.375)
    expected[0, 1, 0, 3:] = (1.0, 0.625)
    np.testing.assert_array_equal(prepared.features.residue.distance_constraint, expected)

    (prediction,) = fold(
        structure, num_samples=1, num_sampling_steps=1, churn_rate=0.0, step_scale=1.0, seed=1016, **constraints
    ).predictions

    assert prediction.structure.coordinates.shape == structure.coordinates.shape
    assert prediction.structure.coordinate_mask.any()
    assert np.isfinite(prediction.structure.coordinates[prediction.structure.coordinate_mask]).all()
    assert {"mean_plddt", "ptm", "ranking_score"} <= prediction.scores.keys()
    assert np.isfinite(prediction.scores["ranking_score"].value)
