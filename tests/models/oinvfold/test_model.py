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

"""Behavior of ofoldx.models.oinvfold.model."""

from __future__ import annotations

import pytest
import torch

from ofoldx.data.tokenization import STANDARD_AMINO_ACID_TOKENS, TOKEN_INDEX, TOKENS
from ofoldx.models.oinvfold import (
    OInvFoldPolymerConfig,
    OInvFoldPolymerModel,
    OInvFoldPolymerProcessor,
    OInvFoldPolymerProcessorConfig,
)


@pytest.mark.parametrize(
    ("modality", "polymer", "components", "shared"),
    [
        ("protein", "polypeptide(L)", ("ALA", "GLY"), "RNA"),
        ("dna", "polydeoxyribonucleotide", ("DA", "DG"), "DNA"),
        ("rna", "polyribonucleotide", ("A", "G"), "RNA"),
    ],
)
def test_supported_logits(polymer_model, chains, modality, polymer, components, shared):
    config = OInvFoldPolymerConfig({**dict(polymer_model.config), "modality": modality})
    model = OInvFoldPolymerModel(config).double().eval()
    processor = OInvFoldPolymerProcessor(OInvFoldPolymerProcessorConfig(modality=modality), dtype=torch.float64)
    inputs = processor.prepare_input(chains(polymer, *components)).features
    with torch.no_grad():
        logits = model(inputs, mask_probability=0.0).logits

    assert logits.shape == (2, len(TOKENS))
    classes = (*STANDARD_AMINO_ACID_TOKENS, "DNA_T", "RNA_U", *(f"{shared}_{letter}" for letter in "ACG"))
    expected = torch.zeros(len(TOKENS), dtype=torch.bool, device=logits.device)
    expected[[TOKEN_INDEX[token] for token in classes]] = True
    assert torch.equal(torch.isfinite(logits), expected.expand_as(logits))
    assert torch.isneginf(logits[:, ~expected]).all()


def test_batched_training(polymer_model, peptide):
    from ofoldx.models.oinvfold.training import TRAINING

    model = polymer_model.eval()
    processor = OInvFoldPolymerProcessor(dtype=torch.float64)
    structures = (peptide("ALA", "GLY"), peptide("ALA", "GLY", "SER"))
    samples = []
    for structure in structures:
        prepared, target = processor.prepare(structure, target=structure)
        samples.append((prepared.features, target))
    batch = TRAINING.collate(samples)
    with torch.no_grad():
        separate = torch.cat([model(features, mask_probability=0).logits for features, _ in samples])
        torch.testing.assert_close(model(batch["input"], mask_probability=0).logits, separate)
    model.train()
    output = model(batch["input"])
    loss = TRAINING.criterion(model, processor)(output, batch["target"])
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None)
