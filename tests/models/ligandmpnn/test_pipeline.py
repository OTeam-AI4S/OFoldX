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

r"""Behavior of ofoldx.models.ligandmpnn.pipeline."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ofoldx.data.molecular import ComponentRef
from ofoldx.data.structure import CoordinateEvidence
from ofoldx.errors import InvalidRequestError
from ofoldx.models.conditions import AllowedResidueIdentities
from ofoldx.models.design import PositionSelection
from ofoldx.models.ligandmpnn import LigandMpnnDesignAndPackPipeline, LigandMpnnScorePipeline
from ofoldx.models.mpnn_packer import (
    MpnnPackerConfig,
    MpnnPackerModel,
    MpnnPackerPipeline,
    MpnnPackerProcessor,
    MpnnPackerProcessorConfig,
)


def only(component: int, identity: str) -> AllowedResidueIdentities:
    return AllowedResidueIdentities((ComponentRef("A", component),), frozenset({identity}))


def at(component: int) -> PositionSelection:
    return PositionSelection(components=(ComponentRef("A", component),))


def ids(structure) -> list[str]:
    return structure.system.text("component", structure.system.component_symbol).tolist()


class TestLigandMpnnPipeline:
    def test_retains_encoded_source(self, designer, peptide, library):
        structure = peptide("ALA", "MSE", "GLY", ligands=("ACT",))
        result = designer.design(structure, design=at(1), conditions=(only(1, "MET"),), seed=1016, library=library)
        assert ids(result.candidates[0].target)[1] == "MSE"
        assert result.records[0].positions[0].basis == "retained_encoded"

    def test_replaces_designed_residue(self, designer, peptide, library):
        result = designer.design(
            peptide("ALA", "GLY"), design=at(0), conditions=(only(0, "LYS"),), seed=1016, library=library
        )
        assert ids(result.candidates[0].target)[0] == "LYS"
        assert 0 in result.records[0].replaced().tolist()

    def test_scopes_sequence_recovery(self, designer, peptide, library):
        result = designer(
            peptide("ALA", "UNK"), conditions=(only(0, "ALA"), only(1, "ALA")), seed=1016, library=library
        )
        recovery = result.candidates[0].scores["sequence_recovery"]
        assert recovery.value == 1.0
        assert recovery.scope == frozenset({ComponentRef("A", 0)})


class TestLigandMpnnScorePipeline:
    def test_scores_selected_positions(self, designer, peptide):
        scorer = LigandMpnnScorePipeline(model=designer.model, processor=designer.processor)
        selection = PositionSelection(components=(ComponentRef("A", 1),))
        result = scorer.score(peptide("ALA", "GLY"), design=selection, num_decoding_orders=2, seed=1016)
        assert result.scores["designed_sequence_nll"].scope == frozenset({ComponentRef("A", 1)})
        assert len(result.scores["global_sequence_nll"].evaluations) == 2

    def test_refuses_empty_scope(self, designer, peptide):
        scorer = LigandMpnnScorePipeline(model=designer.model, processor=designer.processor)
        prepared = scorer.prepare(peptide("ALA", "GLY"), design=PositionSelection(components=()))
        generator = torch.Generator().manual_seed(1016)
        state = generator.get_state()
        with pytest.raises(InvalidRequestError, match="no valid scoring position"):
            scorer.forward(prepared=prepared, generator=generator)
        assert torch.equal(generator.get_state(), state)


class TestLigandMpnnDesignAndPackPipeline:
    @pytest.mark.parametrize("repack_everything", [False, True])
    def test_packs_replaced_positions(self, designer, peptide, library, repack_everything):
        packer = MpnnPackerPipeline(
            model=MpnnPackerModel(
                MpnnPackerConfig(
                    hidden_size=8,
                    edge_size=8,
                    num_encoder_blocks=1,
                    num_decoder_blocks=1,
                    num_neighbors=2,
                    num_context_atoms=1,
                )
            ).eval(),
            processor=MpnnPackerProcessor(MpnnPackerProcessorConfig(num_context_atoms=1)),
        )
        workflow = LigandMpnnDesignAndPackPipeline(designer=designer, packer=packer)
        result = workflow.design(
            peptide("ALA", "GLY", "ALA"),
            design=PositionSelection(components=(ComponentRef("A", 1),)),
            conditions=(only(1, "LYS"),),
            repack_everything=repack_everything,
            num_packs_per_candidate=1,
            num_denoising_steps=1,
            num_torsion_samples=2,
            seed=1016,
            library=library,
        )
        packed = result.packs[0].predictions[0].structure
        system = packed.system
        evidence = packed.coordinate_evidence
        names = system.text("atom", system.atom_symbol)
        owner = np.repeat(np.arange(len(system.component_symbol)), np.diff(system.component_atom_ptr))
        assert (evidence[(owner == 1) & np.isin(names, ["CB", "NZ"])] == CoordinateEvidence.GENERATED).all()
        assert (evidence[(owner == 0) & (names == "CB")] == CoordinateEvidence.GENERATED).all() == repack_everything
