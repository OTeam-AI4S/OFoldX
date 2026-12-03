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

r"""Behavior of ofoldx.models.mol1.pipeline."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ofoldx.models.mol1 import Mol1Model, Mol1Pipeline, Mol1Processor


class TestMol1Pipeline:
    def test_fold_roundtrip(self, mol1_config, peptide, tmp_path):
        model = Mol1Model(mol1_config).double().eval().set_backend("eager")
        processor = Mol1Processor.from_model(model, dtype=torch.float64)
        original = Mol1Pipeline(model=model, processor=processor)
        original.save(tmp_path / "mol1")
        restored = Mol1Pipeline.from_pretrained(tmp_path / "mol1", dtype=torch.float64, backend="eager")

        structure = peptide("GLY", "ALA")
        options = {"num_samples": 1, "num_sampling_steps": 1, "seed": 1016}
        expected = original(structure, **options).predictions[0].structure
        result = restored(structure, **options)
        assert len(result.predictions) == 1
        candidate = result.best_by("ranking_score")
        actual = candidate.structure
        assert np.isnan(candidate.scores["iptm"].value)
        assert candidate.scores["ranking_score"].value == pytest.approx(0.2 * candidate.scores["ptm"].value)
        mask = actual.coordinate_mask
        np.testing.assert_array_equal(mask, expected.coordinate_mask)
        assert mask.any() and np.isfinite(actual.coordinates[mask]).all()
        np.testing.assert_allclose(actual.coordinates[mask], expected.coordinates[mask])
