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

r"""Behavior of ofoldx.models.alphafold2.pipeline."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ofoldx.data.molecular import ComponentRef
from ofoldx.data.structure import CoordinateEvidence
from ofoldx.errors import InvalidRequestError
from ofoldx.models.alphafold2 import AlphaFold2Casp14Pipeline


class TestFold:
    @pytest.mark.parametrize("kind", ["monomer", "multimer"])
    @pytest.mark.parametrize("with_template", [False, True])
    def test_config_roundtrip(self, tmp_path, kind, with_template, tiny_alphafold2, chains):
        pipeline = tiny_alphafold2(
            kind, template={} if with_template else None, input_embeddings={"max_relative_residue": 4}
        )
        pipeline.save(tmp_path)
        loaded = type(pipeline).from_pretrained(tmp_path, backend="eager")
        config = loaded.model.config
        assert config.input_embeddings.max_relative_residue == 4
        assert (config.template is not None) == with_template
        assert config.structure_module.num_query_key_points == 1
        assert config.structure_module.num_value_points == 1
        assert config.heads.distogram.num_bins == 4

        structure = chains(A=("ALA", "GLY"), B=("GLY",)) if kind == "multimer" else chains(A=("ALA", "GLY"))
        expected = pipeline(structure, seed=1016).predictions[0].structure.coordinates
        actual = loaded(structure, seed=1016).predictions[0].structure.coordinates
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)

    @pytest.mark.parametrize("kind", ["monomer", "multimer"])
    def test_disabled_templates(self, kind, tiny_alphafold2, peptide, glycine_template):
        pipeline = tiny_alphafold2(kind, template=None)
        structure = peptide("ALA", "GLY", copies=2 if kind == "multimer" else 1)

        for predict in (pipeline.prepare, pipeline):
            with pytest.raises(InvalidRequestError, match="templates"):
                predict(structure, templates=(glycine_template,))

    @pytest.mark.parametrize("kind", ["monomer", "multimer"])
    def test_reproducible_sampling(self, kind, tiny_alphafold2, chains):
        pipeline = tiny_alphafold2(kind)
        structure = chains(A=("ALA", "GLY"), B=("GLY",)) if kind == "multimer" else chains(A=("ALA", "GLY"))
        first = pipeline(structure, num_samples=2, seed=1016)
        second = pipeline(structure, num_samples=2, seed=1016)
        assert len(first.predictions) == 2
        for expected, actual in zip(first.predictions, second.predictions, strict=True):
            np.testing.assert_array_equal(actual.structure.coordinates, expected.structure.coordinates)
        axis = first.predictions[0].metrics["plddt"].axis
        assert axis[:2] == (ComponentRef("A", 0), ComponentRef("A", 1))

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
    def test_decoded_onto_target(self, tiny_alphafold2, peptide, dtype):
        pipeline = tiny_alphafold2("monomer").to(dtype=dtype)
        prepared = pipeline.prepare(peptide("ALA", "GLY"))
        raw = pipeline.forward(prepared, generator=torch.Generator().manual_seed(1016))
        decoded = pipeline.postprocess(prepared, raw).predictions[0].structure
        atom = prepared.context.slots.atom
        valid = (raw[0].final_atom_mask[0].reshape(-1) > 0).numpy() & (atom >= 0)
        positions = raw[0].final_atom_positions[0].reshape(-1, 3).double().numpy()
        np.testing.assert_array_equal(decoded.coordinates[atom[valid]], positions[valid])
        assert (decoded.coordinate_evidence[atom[valid]] == CoordinateEvidence.PREDICTED).all()
        assert decoded.coordinate_mask.sum() == valid.sum()  # hydrogens and OXT are not predicted


class TestInitialGuess:
    def test_binder_scores(self, tiny_alphafold2, chains):
        pipeline = tiny_alphafold2("initial_guess")
        result = pipeline(chains(A=("ALA", "GLY"), B=("GLY", "ALA")), binder_instance_id="B", seed=1016)
        scores = result.predictions[0].scores
        assert scores["binder_mean_plddt"].scope == frozenset({ComponentRef("B", 0), ComponentRef("B", 1)})
        assert {"ptm", "iptm", "interface_pae", "normalized_interface_pae"} <= scores.keys()


class TestCasp14:
    def test_ranked_by_plddt(self, tiny_alphafold2, peptide, glycine_template):
        disabled = tiny_alphafold2("monomer", num_ensembles=8)
        enabled = tiny_alphafold2("monomer", num_ensembles=8, template={})
        pipeline = AlphaFold2Casp14Pipeline(
            model_1=disabled, model_2=enabled, model_3=disabled, model_4=disabled, model_5=disabled
        )
        result = pipeline(peptide("ALA", "GLY"), templates=(glycine_template,), seed=1016, models_to_relax="none")
        scores = [item.prediction.scores["mean_plddt"].value for item in result.ranked]
        assert scores == sorted(scores, reverse=True)
        assert {item.model_name for item in result.ranked} == {f"model_{k}" for k in range(1, 6)}
        assert all(item.relaxation is None for item in result.ranked)

    def test_disabled_templates(self, tiny_alphafold2, peptide, glycine_template):
        child = tiny_alphafold2("monomer", num_ensembles=8)
        pipeline = AlphaFold2Casp14Pipeline(model_1=child, model_2=child, model_3=child, model_4=child, model_5=child)
        structure = peptide("ALA", "GLY")
        pipeline.prepare(structure)

        with pytest.raises(InvalidRequestError, match="templates"):
            pipeline(structure, templates=(glycine_template,), models_to_relax="none")
