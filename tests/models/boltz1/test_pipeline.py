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

r"""Behavior of ofoldx.models.boltz1.pipeline."""

from __future__ import annotations

import numpy as np
import pytest

from ofoldx.data.molecular import ComponentRef
from ofoldx.data.structure import CoordinateEvidence
from ofoldx.errors import InvalidRequestError
from ofoldx.models.boltz1 import Boltz1AtomFeaturesConfig, Boltz1Model, Boltz1Pipeline, Boltz1Processor


class TestBoltz1Pipeline:
    def test_guided_predictions(self, peptide, boltz1_config):
        config = boltz1_config()
        config.atom_features = Boltz1AtomFeaturesConfig(element_vocab_size=124, atom_name_vocab_size=65)
        model = Boltz1Model(config).eval().set_backend("eager")
        with pytest.raises(InvalidRequestError, match="atom_features"):
            Boltz1Pipeline(model=model, processor=Boltz1Processor())
        fold = Boltz1Pipeline(model=model, processor=Boltz1Processor.from_model(model))
        structure = peptide("ALA", "GLY")

        result = fold(
            structure, num_samples=2, num_sampling_steps=2, physical_guidance=True, num_guidance_steps=1, seed=1016
        )

        assert len(result.predictions) == 2
        for prediction in result.predictions:
            target = prediction.structure
            assert target.coordinates.shape == structure.coordinates.shape
            predicted = target.coordinate_evidence == CoordinateEvidence.PREDICTED
            assert predicted.any()
            assert np.isfinite(target.coordinates[predicted]).all()
            assert prediction.metrics["plddt"].axis == (ComponentRef("A", 0), ComponentRef("A", 1))
            assert all(np.isfinite(prediction.scores[name].value) for name in ("confidence_score", "mean_plddt"))
