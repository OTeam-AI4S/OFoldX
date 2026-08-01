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

r"""Behavior of ofoldx.models.alphafold3.pipeline."""

from __future__ import annotations

import numpy as np
import pytest

from ofoldx.data.molecular import AtomSite, ComponentRef
from ofoldx.data.structure import CoordinateEvidence, replace_coordinates
from ofoldx.models.alphafold3 import (
    AlphaFold3Pipeline,
    AlphaFold3Processor,
    alphafold3_has_clash,
)


class TestAlphaFold3Pipeline:
    def test_fold_roundtrip(self, tmp_path, peptide, alphafold3_model):
        structure = peptide("ALA", "GLY")
        model = alphafold3_model(
            template={"num_distogram_bins": 3},
            atom_features={"element_vocab_size": 131, "atom_name_vocab_size": 67},
        )
        pipeline = AlphaFold3Pipeline(model=model, processor=AlphaFold3Processor.from_model(model))
        pipeline.save(tmp_path)
        restored = AlphaFold3Pipeline.from_pretrained(tmp_path, backend="eager")

        result = restored(structure, num_samples=2, num_sampling_steps=1, seed=1016)

        assert len(result.predictions) == 2
        for prediction in result.predictions:
            target = prediction.structure
            assert target.coordinates.shape == structure.coordinates.shape
            predicted = target.coordinate_evidence == CoordinateEvidence.PREDICTED
            assert predicted.any()
            assert np.isfinite(target.coordinates[predicted]).all()
            assert prediction.pair_metrics["pae"].row_axis == (ComponentRef("A", 0), ComponentRef("A", 1))

    def test_masked_prediction(self, peptide, alphafold3_model):
        structure = peptide("ALA", copies=2)
        model = alphafold3_model()
        fold = AlphaFold3Pipeline(model=model, processor=AlphaFold3Processor.from_model(model))
        prepared = fold.prepare(structure)
        features = prepared.features
        features.token_mask[0, 1] = False
        features.atom_mask[0, features.atom_to_token[0] == 1] = False

        output = fold.forward(prepared, num_samples=1, num_sampling_steps=1)
        prediction = fold.postprocess(prepared, output).predictions[0]

        atom = structure.system.atom_index([AtomSite("B", 0, "CA")])[0]
        assert not prediction.structure.coordinate_mask[atom]
        plddt = prediction.metrics["plddt"]
        assert 0 < len(plddt.axis) == plddt.values.size
        assert all(isinstance(site, AtomSite) and site.instance == "A" for site in plddt.axis)
        pae = prediction.pair_metrics["pae"]
        assert pae.row_axis == pae.column_axis == (ComponentRef("A", 0),)
        assert pae.values.shape == (1, 1)
        assert prediction.metrics["chain_ptm"].axis == ("A",)

    @pytest.mark.parametrize("collapsed", [False, True])
    def test_collapsed_chain(self, peptide, collapsed):
        structure = peptide("ALA", "GLY", "ALA")
        if collapsed:
            every = np.ones(len(structure.coordinates), dtype=bool)
            structure, _ = replace_coordinates(
                structure,
                np.flatnonzero(every),
                np.zeros((len(every), 3)),
                scope=every,
                evidence=CoordinateEvidence.PREDICTED,
            )
        assert alphafold3_has_clash(structure) is collapsed
