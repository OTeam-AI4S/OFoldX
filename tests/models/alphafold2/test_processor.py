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

r"""Behavior of ofoldx.models.alphafold2.processor."""

from __future__ import annotations

import numpy as np
import pytest

from ofoldx.data import residue_constants
from ofoldx.data.tokenization import TOKEN_INDEX
from ofoldx.errors import InvalidRequestError, UnsupportedError
from ofoldx.models.alphafold2 import (
    AlphaFold2InitialGuessProcessor,
    AlphaFold2MultimerProcessor,
    AlphaFold2MultimerProcessorConfig,
    AlphaFold2Processor,
)
from ofoldx.msa import MSA, MsaCollection

CA_INDEX = residue_constants.atom_order["CA"]
AA_CODES = residue_constants.AMINO_ACID_ONE_LETTER_CODES


class TestProcessorConfig:
    @pytest.mark.parametrize("processor_class", [AlphaFold2Processor, AlphaFold2MultimerProcessor])
    def test_default_config(self, processor_class):
        class CustomConfig(processor_class.config_class):
            max_templates: int = 2

        class CustomProcessor(processor_class):
            config_class = CustomConfig

        assert CustomProcessor().config.max_templates == 2

    def test_from_model(self, tiny_alphafold2):
        for kind, processor_class in (
            ("monomer", AlphaFold2Processor),
            ("initial_guess", AlphaFold2InitialGuessProcessor),
            ("multimer", AlphaFold2MultimerProcessor),
        ):
            model = tiny_alphafold2(kind).model
            processor = processor_class.from_model(model)
            assert isinstance(processor, processor_class)


class TestPrepare:
    def test_atom37_slots(self, peptide):
        structure = peptide("ALA", "GLY")
        prepared = AlphaFold2Processor().prepare_input(structure)
        atoms = prepared.context.slots.atom.reshape(-1, residue_constants.NUM_ATOM_TYPES)
        names = structure.system.text("atom", structure.system.atom_symbol[atoms[:, CA_INDEX]])
        assert names.tolist() == ["CA", "CA"]
        assert prepared.context.scope.rule == "all" and prepared.context.scope.frame == "new"
        assert prepared.features.token_features.shape == (1, 2, 1 + len(TOKEN_INDEX))

    def test_mse_reads_methionine(self, peptide):
        prepared = AlphaFold2Processor().prepare_input(peptide("ALA", "MSE"))
        assert prepared.features.residue_type_ids[0].tolist() == [AA_CODES.index("A"), AA_CODES.index("M")]

    def test_ligand_not_addressed(self, peptide):
        prepared = AlphaFold2Processor().prepare_input(peptide("ALA", ligands=("ACT",)))
        assert prepared.features.residue_type_ids.shape == (1, 1)

    def test_two_chains_refused(self, chains):
        with pytest.raises(UnsupportedError, match="model_capacity"):
            AlphaFold2Processor().prepare_input(chains(A=("ALA",), B=("GLY",)))

    def test_msa_pool(self, peptide):
        msa = MSA("P", ("AG", "AA", "AG"), np.zeros((3, 2), np.uint32), ("AG",), np.zeros((1, 2), np.uint32))
        prepared = AlphaFold2Processor().prepare_input(peptide("ALA", "GLY"), msa={"A": msa})
        tokens = prepared.features.msa_tokens[0]
        assert tokens[:, 1].tolist() == [TOKEN_INDEX["G"], TOKEN_INDEX["A"]]  # the duplicate row is dropped
        assert prepared.features.msa_profile.shape == (1, 2, len(TOKEN_INDEX))

    def test_template_features(self, peptide, glycine_template):
        prepared = AlphaFold2Processor().prepare_input(peptide("ALA", "GLY"), templates=(glycine_template,))
        assert prepared.features.template_residue_type_ids[0, 0].tolist() == [TOKEN_INDEX["-"], TOKEN_INDEX["G"]]
        assert prepared.features.template_all_atom_mask[0, 0, :, CA_INDEX].tolist() == [0.0, 1.0]


class TestInitialGuess:
    def test_binder_roles(self, chains):
        structure = chains(B=("GLY",), A=("ALA", "GLY"))
        prepared = AlphaFold2InitialGuessProcessor().prepare_input(structure, binder_instance_id="B")
        assert prepared.features.binder_mask[0].tolist() == [True, False, False]


class TestMultimer:
    def test_msa_depth_limit(self, peptide):
        structure = peptide("ALA", "GLY")
        counts = np.zeros((2, 2), dtype=np.uint32)
        alignment = MSA("P", ("AG", "AA"), counts, ("AG",), counts[:1])
        processor = AlphaFold2MultimerProcessor(AlphaFold2MultimerProcessorConfig(max_msa_depth=1))
        assert processor.prepare_input(structure, msa={"A": alignment}).features.msa_tokens.shape[-2] == 1

        plan = MsaCollection((alignment,), np.array([[0], [1]]), np.array([[True], [False]]))
        with pytest.raises(InvalidRequestError, match="msa_plan_too_deep"):
            processor.prepare_input(structure, msa=plan)

    def test_chain_features(self, chains):
        prepared = AlphaFold2MultimerProcessor().prepare_input(chains(A=("ALA",), B=("GLY",), C=("ALA",)))
        assert prepared.features.chain_index[0].tolist() == [1, 2, 3]
        assert prepared.features.entity_index[0].tolist() == [1, 2, 1]
        assert prepared.features.symmetry_index[0].tolist() == [1, 1, 2]
