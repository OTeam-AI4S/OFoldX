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

r"""Behavior of ofoldx.models.opendde1.pipeline."""

from __future__ import annotations

import numpy as np

from ofoldx import pipeline
from ofoldx.models.opendde1 import OpenDDE1Model, OpenDDE1Pipeline, OpenDDE1Processor


class TestOpenDDE1Pipeline:
    def test_local_folding(self, tmp_path, peptide, opendde1_config):
        model = OpenDDE1Model(opendde1_config)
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
