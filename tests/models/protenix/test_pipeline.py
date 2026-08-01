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

r"""Behavior of ofoldx.models.protenix.pipeline."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ofoldx import pipeline as load_pipeline
from ofoldx.data.molecular import AtomSite, ComponentRef
from ofoldx.data.structure import CoordinateEvidence
from ofoldx.models.protenix import (
    ProtenixAtomFeaturesConfig,
    ProtenixConstraintModel,
    ProtenixConstraintPipeline,
    ProtenixConstraintProcessor,
    ProtenixModel,
    ProtenixPipeline,
    ProtenixProcessor,
    ProtenixSamplingOutput,
    ProtenixStructureConditionModel,
    ProtenixStructureConditionPipeline,
    ProtenixStructureConditionProcessor,
    ProtenixTemplateConfig,
)


@pytest.fixture
def predict_confidence(peptide, protenix_model):
    pipeline = ProtenixPipeline(model=protenix_model, processor=ProtenixProcessor())
    prepared = pipeline.prepare(peptide(*(["ALA"] * 10), copies=3))
    features = prepared.prepared.features
    config = protenix_model.config
    num_tokens = features.token_mask.shape[-1]
    num_atoms = features.atom_mask.shape[-1]

    def predict(bins, frames):
        features.frame_mask = frames.unsqueeze(0)
        logits = torch.full((num_tokens, num_tokens, config.confidence.num_pae_bins), -torch.inf)
        logits.scatter_(-1, bins.unsqueeze(-1), 0.0)
        output = ProtenixSamplingOutput(
            single=logits.new_zeros(1, num_tokens, config.single_size),
            pair=logits.new_zeros(1, num_tokens, num_tokens, config.pair_size),
            coordinates=features.reference_positions.unsqueeze(1),
            pae_logits=logits[None, None],
            pde_logits=logits.new_zeros(1, 1, num_tokens, num_tokens, config.confidence.num_pde_bins),
            distogram_logits=logits.new_zeros(1, num_tokens, num_tokens, config.distogram.num_bins),
            plddt_logits=logits.new_zeros(1, 1, num_atoms, config.confidence.num_plddt_bins),
            resolved_logits=logits.new_zeros(1, 1, num_atoms, config.confidence.num_resolved_bins),
            batch_size=[1],
        )
        return pipeline.postprocess(prepared, output).predictions[0]

    return predict


class TestProtenixPipeline:
    def test_fold_roundtrip(self, tmp_path, peptide, protenix_config):
        structure = peptide("ALA", "GLY")
        protenix_config.atom_features = ProtenixAtomFeaturesConfig(element_vocab_size=131, atom_name_vocab_size=67)
        protenix_config.max_relative_residue = 35
        protenix_config.max_relative_chain = 3
        protenix_config.template = ProtenixTemplateConfig(hidden_size=8, num_blocks=1, num_distogram_bins=3)
        model = ProtenixModel(protenix_config).eval().set_backend("eager")
        pipeline = ProtenixPipeline(model=model, processor=ProtenixProcessor.from_model(model))
        pipeline.save(tmp_path)
        restored = ProtenixPipeline.from_pretrained(tmp_path, backend="eager")

        result = restored(structure, num_samples=2, num_sampling_steps=1, seed=1016)

        for prediction in result.predictions:
            scores = prediction.scores
            assert np.isnan(scores["iptm"].value)
            assert scores["ranking_score"].value == pytest.approx(0.2 * scores["ptm"].value)
        assert result.best_by("ranking_score") is result.best_by("ptm")

        assert restored.model.config.max_relative_residue == 35
        assert restored.model.config.max_relative_chain == 3
        assert restored.processor.config.atom_features == protenix_config.atom_features
        assert restored.processor.config.template_distogram.num_bins == 3
        target = result.predictions[0].structure
        assert target.coordinates.shape == structure.coordinates.shape
        assert target.coordinate_mask.any()
        assert np.isfinite(target.coordinates[target.coordinate_mask]).all()

    @pytest.mark.parametrize(
        ("model_type", "processor_type", "pipeline_type", "condition"),
        [
            pytest.param(
                ProtenixStructureConditionModel,
                ProtenixStructureConditionProcessor,
                ProtenixStructureConditionPipeline,
                "structure_condition",
                id="coordinate-condition",
            ),
            pytest.param(
                ProtenixConstraintModel,
                ProtenixConstraintProcessor,
                ProtenixConstraintPipeline,
                "substructure",
                id="constraint",
            ),
        ],
    )
    def test_variant_roundtrip(
        self, tmp_path, peptide, protenix_config, model_type, processor_type, pipeline_type, condition
    ):
        model = model_type(model_type.config_class(protenix_config.dict()))
        pipeline_type(model=model, processor=processor_type.from_model(model)).save(tmp_path)
        restored = load_pipeline("fold", model=tmp_path, backend="eager")

        structure = peptide("ALA", "GLY")
        result = restored(structure, **{condition: structure}, num_samples=1, num_sampling_steps=1, seed=1016)

        assert isinstance(restored, pipeline_type)
        target = result.predictions[0].structure
        assert target.coordinate_mask.any()
        assert np.isfinite(target.coordinates[target.coordinate_mask]).all()

    def test_complex_fold(self, peptide, protenix_model):
        structure = peptide("ALA", "GLY", ligands=("ACT",))
        fold = ProtenixPipeline(model=protenix_model, processor=ProtenixProcessor())

        result = fold(structure, num_samples=2, num_sampling_steps=1, seed=1016)

        assert len(result.predictions) == 2
        for prediction in result.predictions:
            target = prediction.structure
            assert target.coordinates.shape == structure.coordinates.shape
            predicted = target.coordinate_evidence == CoordinateEvidence.PREDICTED
            assert predicted.any()
            assert np.isfinite(target.coordinates[predicted]).all()
            assert prediction.metrics["chain_plddt"].axis == ("A", "B")
            residues, ligand = prediction.pair_metrics["pae"].row_axis[:2], prediction.pair_metrics["pae"].row_axis[2:]
            assert residues == (ComponentRef("A", 0), ComponentRef("A", 1))
            assert ligand and all(isinstance(atom, AtomSite) and atom.instance == "B" for atom in ligand)
            scores = prediction.scores
            assert scores["ranking_score"].value == pytest.approx(
                0.8 * scores["iptm"].value + 0.2 * scores["ptm"].value - 100.0 * scores["has_clash"].value
            )

    def test_pair_confidence(self, predict_confidence):
        prediction = predict_confidence(torch.full((30, 30), 4), torch.ones(30, dtype=torch.bool))
        pair = prediction.pair_metrics["chain_pair_complex_iptm"]

        assert pair.row_axis == pair.column_axis == ("A", "B", "C")
        assert np.all(pair.values[np.triu_indices(3, k=1)] < prediction.scores["ptm"].value)

    def test_partner_confidence(self, predict_confidence):
        bins = torch.full((30, 30), 4)
        bins[:10, 10:20] = bins[10:20, :10] = 8
        bins[:10, 20:] = bins[20:, :10] = 1
        frames = torch.arange(30) < 20

        prediction = predict_confidence(bins, frames)
        pairs = prediction.pair_metrics["chain_pair_complex_iptm"].values
        means = prediction.metrics["chain_mean_partner_iptm"]
        assert means.axis == ("A", "B", "C")
        assert pairs[0, 1] < pairs[0, 2]
        assert means.values[0] == pytest.approx(pairs[0, 1:].mean())

        absent = predict_confidence(bins, torch.zeros_like(frames)).metrics["chain_mean_partner_iptm"]
        assert np.isnan(absent.values).all()
