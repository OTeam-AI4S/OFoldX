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

r"""Behavior of ofoldx.models.opendde2.pipeline."""

from __future__ import annotations

import numpy as np

from ofoldx import pipeline
from ofoldx.data.molecular import AtomSite, ComponentRef
from ofoldx.models.opendde2 import (
    OpenDDE2Model,
    OpenDDE2PairDistanceConstraint,
    OpenDDE2Pipeline,
    OpenDDE2Processor,
    OpenDDE2SiteDistanceConstraint,
)


class TestOpenDDE2Pipeline:
    def test_local_folding(self, tmp_path, peptide, opendde2_config):
        model = OpenDDE2Model(opendde2_config)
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
        (prediction,) = fold(
            structure, num_samples=1, num_sampling_steps=1, churn_rate=0.0, step_scale=1.0, seed=1016, **constraints
        ).predictions

        assert prediction.structure.coordinates.shape == structure.coordinates.shape
        assert prediction.structure.coordinate_mask.any()
        assert np.isfinite(prediction.structure.coordinates[prediction.structure.coordinate_mask]).all()
        assert {"mean_plddt", "ptm", "ranking_score"} <= prediction.scores.keys()
        assert np.isfinite(prediction.scores["ranking_score"].value)
