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

r"""Behavior of ofoldx.models.boltz2.pipeline."""

from __future__ import annotations

import numpy as np
import pytest

from ofoldx.data.molecular import ComponentRef
from ofoldx.data.structure import CoordinateEvidence
from ofoldx.errors import InvalidRequestError
from ofoldx.models.boltz2 import (
    Boltz2AffinityConfig,
    Boltz2AffinityHeadConfig,
    Boltz2AffinityModel,
    Boltz2AffinityProcessor,
    Boltz2AffinityScorePipeline,
    Boltz2AtomFeaturesConfig,
    Boltz2Model,
    Boltz2Pipeline,
    Boltz2Processor,
)


class TestBoltz2Pipeline:
    @pytest.mark.parametrize("designed", [(), (ComponentRef("A", 1),)])
    def test_fold_predictions(self, peptide, boltz2_config, designed):
        config = boltz2_config()
        config.atom_features = Boltz2AtomFeaturesConfig(element_vocab_size=124, atom_name_vocab_size=65)
        model = Boltz2Model(config).eval().set_backend("eager")
        with pytest.raises(InvalidRequestError, match="atom_features"):
            Boltz2Pipeline(model=model, processor=Boltz2Processor())
        fold = Boltz2Pipeline(model=model, processor=Boltz2Processor.from_model(model))
        structure = peptide("ALA", "GLY")

        result = fold(structure, designed_positions=designed, num_samples=2, num_sampling_steps=1, seed=1016)

        assert len(result.predictions) == 2
        for prediction in result.predictions:
            target = prediction.structure
            assert target.coordinates.shape == structure.coordinates.shape
            predicted = target.coordinate_evidence == CoordinateEvidence.PREDICTED
            assert predicted.any()
            assert np.isfinite(target.coordinates[predicted]).all()
            assert prediction.metrics["plddt"].axis == (ComponentRef("A", 0), ComponentRef("A", 1))
            assert all(np.isfinite(prediction.scores[name].value) for name in ("confidence_score", "mean_plddt"))
            assert ("design_iptm" in prediction.scores) == bool(designed)


class TestAffinityScore:
    def test_ligand_scores(self, peptide, boltz2_config, tmp_path):
        config = Boltz2AffinityConfig(dict(boltz2_config()))
        config.atom_features = Boltz2AtomFeaturesConfig(element_vocab_size=132)
        config.max_relative_residue = 3
        config.max_relative_chain = 1
        config.num_contact_classes = 6
        head = Boltz2AffinityHeadConfig(
            num_pair_update_blocks=1,
            num_distogram_bins=4,
            num_conditioning_transitions=1,
            triangle_attention_head_size=4,
            num_triangle_attention_heads=1,
            dropout=0.0,
        )
        config.affinity_heads = (head, head)
        model = Boltz2AffinityModel(config).eval().set_backend("eager")
        processor = Boltz2AffinityProcessor.from_model(model)
        pipeline = Boltz2AffinityScorePipeline(model=model, processor=processor)
        pipeline.save(tmp_path)
        restored = Boltz2AffinityScorePipeline.from_pretrained(tmp_path, backend="eager")
        structure = peptide("ALA", "GLY", ligands=("ACT",))

        result = restored(structure, ligand="B", num_samples=1, num_sampling_steps=2, seed=1016)

        assert result.target.coordinates.shape == structure.coordinates.shape
        assert {"affinity_value", "affinity_probability_binary"} <= result.scores.keys()
        assert 0 <= result.scores["affinity_probability_binary"].value <= 1
        assert all(score.scope == frozenset({"B"}) and np.isfinite(score.value) for score in result.scores.values())
