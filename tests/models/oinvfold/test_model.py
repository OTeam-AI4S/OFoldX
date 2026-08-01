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

r"""Behavior of ofoldx.models.oinvfold.model."""

from __future__ import annotations

import pytest
import torch

from ofoldx.data.tokenization import STANDARD_AMINO_ACID_TOKENS, TOKEN_INDEX, TOKENS
from ofoldx.models.oinvfold import (
    OInvFoldLigandConfig,
    OInvFoldLigandModel,
    OInvFoldLigandProcessor,
    OInvFoldPolymerConfig,
    OInvFoldPolymerModel,
    OInvFoldPolymerProcessor,
    OInvFoldPolymerProcessorConfig,
)
from ofoldx.models.training import collate


class TestOInvFoldPolymerModel:
    @pytest.mark.parametrize(
        ("modality", "polymer", "components", "shared"),
        [
            ("protein", "polypeptide(L)", ("ALA", "GLY"), "RNA"),
            ("dna", "polydeoxyribonucleotide", ("DA", "DG"), "DNA"),
            ("rna", "polyribonucleotide", ("A", "G"), "RNA"),
        ],
    )
    def test_predicts_modality_classes(self, polymer_model, chains, modality, polymer, components, shared):
        config = OInvFoldPolymerConfig({**dict(polymer_model.config), "modality": modality})
        model = OInvFoldPolymerModel(config).double().eval()
        processor = OInvFoldPolymerProcessor(OInvFoldPolymerProcessorConfig(modality=modality), dtype=torch.float64)
        features = processor.prepare_input(chains(polymer, *components)).features
        with torch.no_grad():
            logits = model(features, mask_probability=0.0).logits

        assert logits.shape == (2, len(TOKENS))
        classes = (*STANDARD_AMINO_ACID_TOKENS, "DNA_T", "RNA_U", *(f"{shared}_{letter}" for letter in "ACG"))
        expected = torch.zeros(len(TOKENS), dtype=torch.bool, device=logits.device)
        expected[[TOKEN_INDEX[token] for token in classes]] = True
        assert torch.equal(torch.isfinite(logits), expected.expand_as(logits))
        assert torch.isneginf(logits[:, ~expected]).all()

    def test_evaluates_packed_batch(self, polymer_model, peptide):
        model = polymer_model.eval()
        processor = OInvFoldPolymerProcessor(dtype=torch.float64)
        inputs = [
            processor.prepare_input(structure).features
            for structure in (peptide("ALA", "GLY"), peptide("ALA", "GLY", "SER"))
        ]
        batch = collate(inputs, packed=True)
        with torch.no_grad():
            separate = torch.cat([model(item, mask_probability=0).logits for item in inputs])
            torch.testing.assert_close(model(batch, mask_probability=0).logits, separate)
        model.train()
        logits = model(batch).logits[:, TOKEN_INDEX["A"]]
        logits.sum().backward()
        assert all(
            torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None
        )


class TestOInvFoldLigandModel:
    def test_predicts_element_logits(self, peptide):
        config = OInvFoldLigandConfig(
            hidden_size=8,
            num_encoder_blocks=1,
            num_virtual_atoms=2,
            num_attention_heads=1,
            num_geometric_layers=1,
            num_edge_layers=1,
        )
        model = OInvFoldLigandModel(config).double().eval()
        features = (
            OInvFoldLigandProcessor(dtype=torch.float64).prepare_input(peptide("ALA", "GLY", ligands=("ACT",))).features
        )
        with torch.no_grad():
            logits = model(features, mask_probability=0.0).logits
        assert logits.shape == (len(features.slot_ids), 37)
        assert torch.isfinite(logits).all()
