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

"""Behavior of ofoldx.models.odesign.model."""

from __future__ import annotations

import pytest
import torch

from ofoldx import AutoModel, AutoProcessor, save_model
from ofoldx.models.odesign import (
    ODesignAtomFeaturesConfig,
    ODesignConfig,
    ODesignLigandProcessor,
    ODesignModel,
    ODesignProcessor,
)
from ofoldx.models.odesign.training import collate_odesign, criterion


@pytest.mark.parametrize(
    ("processor_type", "options"),
    [(ODesignProcessor, {}), (ODesignLigandProcessor, {"generated_atoms": 1})],
    ids=("polymer", "ligand"),
)
def test_repository_roundtrip(odesign_model, tmp_path, peptide, processor_type, options):
    layout = ODesignAtomFeaturesConfig(element_vocab_size=131, atom_name_vocab_size=67)
    config = ODesignConfig(odesign_model.config, atom_features=layout)
    model = ODesignModel(config)
    processor = processor_type.from_model(model)
    save_model(tmp_path, model=model, processor=processor)
    loaded = AutoModel.from_pretrained(tmp_path, backend="eager")
    processor = AutoProcessor.from_pretrained(tmp_path)
    assert loaded.config.trunk.msa_pair_dropout == config.trunk.msa_pair_dropout

    features = processor.prepare_input(peptide("ALA", "GLY"), **options).features
    assert features.atom_features.shape[-1] == config.atom_feature_size
    output = loaded.sample(features, num_sampling_steps=1, generator=torch.Generator().manual_seed(1016))
    num_tokens = features.token_mask.shape[-1]
    assert output.single.shape == (1, 1, num_tokens, config.single_size)
    assert output.pair.shape == (1, 1, num_tokens, num_tokens, config.pair_size)
    assert output.coordinates.shape[-2:] == (features.atom_mask.shape[-1], 3)
    assert torch.isfinite(output.coordinates).all()
    assert output.token_bond_logits.shape[-1] == 3


def test_masked_msa_is_ignored(odesign_model, peptide):
    features = ODesignProcessor().prepare_input(peptide("ALA", "GLY")).features
    features.msa_mask.zero_()
    expected = odesign_model.sample(features, num_sampling_steps=1, generator=torch.Generator().manual_seed(1016))
    features.msa_tokens.fill_(-10_000)
    actual = odesign_model.sample(features, num_sampling_steps=1, generator=torch.Generator().manual_seed(1016))
    torch.testing.assert_close(actual.coordinates, expected.coordinates)


def test_ragged_training(peptide, odesign_model):
    model = odesign_model.train()
    processor = ODesignProcessor.from_model(model)
    structures = (peptide("ALA", "GLY"), peptide("ALA", "GLY", "SER"))
    samples = []
    for structure in structures:
        prepared, target = processor.prepare(structure, target=structure)
        samples.append((prepared.features, target))
    batch = collate_odesign(samples)
    output = model(**batch["input"])
    assert output.single.shape[-1] == model.config.single_size
    assert output.pair.shape[-1] == model.config.pair_size
    loss = criterion(model, processor)(output, batch["target"])
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None)
