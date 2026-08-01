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

r"""Behavior of ofoldx.models.mpnn_packer.processor."""

from __future__ import annotations

import numpy as np
import pytest

from ofoldx.data.molecular import AtomSite, ComponentRef
from ofoldx.data.structure import CoordinateEvidence, replace_coordinates
from ofoldx.data.tokenization import TOKEN_INDEX
from ofoldx.errors import UnsupportedError
from ofoldx.models.design import PositionSelection
from ofoldx.models.mpnn_packer import MpnnPackerProcessor, MpnnPackerProcessorConfig


@pytest.fixture
def processor() -> MpnnPackerProcessor:
    return MpnnPackerProcessor(MpnnPackerProcessorConfig(num_context_atoms=1))


class TestMpnnPackerProcessor:
    def test_packs_tabled_residues(self, processor, peptide):
        prepared = processor.prepare_input(peptide("LYS", "MSE", "ALA"))
        assert prepared.features.pack_mask.tolist() == [[True, False, True]]
        assert prepared.features.sequence_tokens.tolist() == [[TOKEN_INDEX["K"], TOKEN_INDEX["X"], TOKEN_INDEX["A"]]]
        assert prepared.context.record.records.counts().get("encoding_loss") == 1

    def test_selects_sidechain_scope(self, processor, peptide):
        structure = peptide("LYS")
        prepared = processor.prepare_input(structure)
        names = set(structure.system.text("atom", structure.system.atom_symbol[prepared.context.scope.atoms]).tolist())
        assert {"CB", "NZ"} <= names
        assert not names & {"N", "CA", "C", "O"}

    def test_refuses_packed_mse(self, processor, peptide):
        selection = PositionSelection(components=(ComponentRef("A", 1),))
        with pytest.raises(UnsupportedError, match="model_capacity"):
            processor.prepare_input(peptide("LYS", "MSE", "ALA"), positions=selection)

    def test_includes_ligand_context(self, processor, peptide):
        structure = peptide("LYS", "LYS", ligands=("ACT",))
        missing = structure.system.atom_index([AtomSite("A", 1, "N")])[0]
        structure, _ = replace_coordinates(
            structure,
            np.empty(0, dtype=np.int64),
            np.empty((0, 3)),
            scope=np.arange(len(structure.coordinates)) == missing,
            evidence=CoordinateEvidence.OBSERVED,
        )
        prepared = processor.prepare_input(structure)
        ligand = range(structure.system.component_atom_ptr[2], structure.system.component_atom_ptr[3])
        assert any(atom in ligand for atom in prepared.context.slots.atom.tolist())
        assert prepared.features.residue_mask.tolist() == [[True, False]]
        assert prepared.features.context_mask[0, :, 0].tolist() == [True, False]
        assert not prepared.features.context_coordinates[0, 1].any()
        assert not prepared.features.atom37_mask[0, 1].any()
