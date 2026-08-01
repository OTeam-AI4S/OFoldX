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

r"""Behavior of ofoldx.models.membranempnn.pipeline."""

from __future__ import annotations

import json
import math

import pytest
import torch

import ofoldx
from ofoldx.data.molecular import ComponentRef
from ofoldx.errors import InvalidRequestError
from ofoldx.models.conditions import AllowedResidueIdentities
from ofoldx.models.design import PositionSelection
from ofoldx.models.membranempnn import (
    MembraneMpnnConfig,
    MembraneMpnnModel,
    MembraneMpnnPipeline,
    MembraneMpnnProcessor,
    MembraneMpnnProcessorConfig,
    MembraneMpnnScorePipeline,
)


class TestMembraneMpnnPipeline:
    def test_replaces_designed_residue(self, designer, peptide, library):
        condition = AllowedResidueIdentities((ComponentRef("A", 0),), frozenset({"LYS"}))
        result = designer.design(
            peptide("ALA", "GLY"), membrane_labels=2, conditions=(condition,), seed=1016, library=library
        )
        target = result.candidates[0].target
        assert target.system.text("component", target.system.component_symbol)[0] == "LYS"
        assert 0 in result.records[0].replaced().tolist()

    def test_recovery_counts_mismatch(self, designer, peptide, library):
        positions = (ComponentRef("A", 0), ComponentRef("A", 1))
        condition = AllowedResidueIdentities(positions, frozenset({"ALA"}))
        result = designer(peptide("ALA", "GLY"), conditions=(condition,), seed=1016, library=library)
        recovery = result.candidates[0].scores["sequence_recovery"]
        assert recovery.value == 0.5
        assert recovery.scope == frozenset(positions)

    def test_per_residue_roundtrip(self, tmp_path, designer, peptide):
        designer.save(tmp_path)
        loaded = ofoldx.pipeline("design", model=tmp_path, backend="eager")
        assert loaded.model.config.label_mode == loaded.processor.config.label_mode == "per_residue"
        prepared = loaded.processor.prepare_input(peptide("ALA"), membrane_labels=2)
        assert prepared.features.membrane_labels.tolist() == [[2]]
        with pytest.raises(InvalidRequestError, match="label_mode"):
            type(designer)(
                model=designer.model, processor=MembraneMpnnProcessor(MembraneMpnnProcessorConfig(label_mode="global"))
            )
        model_path = tmp_path / "model.json"
        model_config = json.loads(model_path.read_text())
        model_config.pop("label_mode")
        model_path.write_text(json.dumps(model_config))
        with pytest.raises(InvalidRequestError, match="label_mode"):
            ofoldx.pipeline("design", model=tmp_path, backend="eager")

    def test_global_mode_roundtrip(self, tmp_path, peptide):
        model = MembraneMpnnModel(
            MembraneMpnnConfig(
                label_mode="global", hidden_size=8, num_encoder_blocks=1, num_decoder_blocks=1, num_neighbors=2
            )
        )
        processor = MembraneMpnnProcessor.from_model(model)
        MembraneMpnnPipeline(model=model, processor=processor).save(tmp_path)
        loaded = ofoldx.pipeline("score", model=tmp_path, backend="eager")
        score = loaded(peptide("ALA", "GLY"), membrane_labels=1, seed=1016)
        assert math.isfinite(score.scores["global_sequence_nll"].value)
        with pytest.raises(InvalidRequestError, match="membrane_labels"):
            loaded(peptide("ALA", "GLY"), membrane_labels=2, seed=1016)


class TestMembraneMpnnScorePipeline:
    @pytest.mark.parametrize("use_sequence", [True, False])
    def test_scores_selected_positions(self, designer, peptide, use_sequence):
        scorer = MembraneMpnnScorePipeline(model=designer.model, processor=designer.processor)
        result = scorer.score(
            peptide("ALA", "GLY"),
            membrane_labels={ComponentRef("A", 0): 2},
            design=PositionSelection(components=(ComponentRef("A", 1),)),
            use_sequence=use_sequence,
            num_decoding_orders=2,
            seed=1016,
        )
        assert result.scores["designed_sequence_nll"].scope == frozenset({ComponentRef("A", 1)})
        assert len(result.scores["global_sequence_nll"].evaluations) == 2

    def test_refuses_empty_scope(self, designer, peptide):
        scorer = MembraneMpnnScorePipeline(model=designer.model, processor=designer.processor)
        prepared = scorer.prepare(peptide("ALA", "GLY"), design=PositionSelection(components=()))
        generator = torch.Generator().manual_seed(1016)
        state = generator.get_state()
        with pytest.raises(InvalidRequestError, match="no valid scoring position"):
            scorer.forward(prepared=prepared, generator=generator)
        assert torch.equal(generator.get_state(), state)
