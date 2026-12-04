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

r"""Behavior of ofoldx.models.ofold.pipeline."""

from __future__ import annotations

import numpy as np
import pytest

from ofoldx import pipeline as load_pipeline
from ofoldx.models.ofold import OFoldModel, OFoldPipeline, OFoldProcessor


class TestOFoldPipeline:
    @pytest.mark.parametrize(
        ("moe", "msa_row_gate", "diffusion_loop"),
        [
            (None, None, None),
            (
                {"num_experts": 4, "top_k": 2, "hidden_divisor": 2},
                {"hidden_size": 8, "uniform_floor": 0.1},
                {"sigma_threshold": 16.0, "eval_passes": 2},
            ),
        ],
        ids=["base", "medium"],
    )
    def test_fold_roundtrip(self, tmp_path, peptide, ofold_config, moe, msa_row_gate, diffusion_loop):
        config = ofold_config(
            moe=moe,
            diffusion_loop=diffusion_loop,
            trunk={"num_pairformer_blocks": 1, "num_msa_stages": 2, "msa_row_gate": msa_row_gate},
        )
        model = OFoldModel(config).eval().set_backend("eager")
        OFoldPipeline(model=model, processor=OFoldProcessor.from_model(model)).save(tmp_path)
        fold = load_pipeline("fold", model=tmp_path, backend="eager")
        structure = peptide("ALA", "GLY")
        result = fold(structure, num_samples=1, num_sampling_steps=1, seed=1016)
        candidate = result.best_by("ranking_score")
        prediction = candidate.structure
        assert np.isnan(candidate.scores["iptm"].value)
        assert candidate.scores["ranking_score"].value == pytest.approx(0.2 * candidate.scores["ptm"].value)
        assert prediction.coordinates.shape == structure.coordinates.shape
        assert prediction.coordinate_mask.any()
        assert np.isfinite(prediction.coordinates[prediction.coordinate_mask]).all()
