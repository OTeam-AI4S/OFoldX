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

"""Behavior of ofoldx.models.boltzgen.model."""

from __future__ import annotations

import pytest
import torch

from ofoldx.errors import InvalidRequestError, UnsupportedError
from ofoldx.models.boltzgen import (
    BoltzGenAtomFeaturesConfig,
    BoltzGenConfidenceConfig,
    BoltzGenConfidenceModel,
    BoltzGenInverseFoldingModel,
    BoltzGenInverseFoldingProcessor,
    BoltzGenMiniformerConfig,
    BoltzGenMiniformerModel,
    BoltzGenModel,
    BoltzGenProcessor,
)
from ofoldx.models.boltzgen.training import (
    INVERSE_FOLDING_TRAINING,
    collate_boltzgen_denoising,
    collate_boltzgen_inverse_folding,
)
from ofoldx.training import denoising_criterion


@pytest.mark.parametrize(("enabled", "token_hidden_size"), [(False, None), (True, 8)])
def test_repository_roundtrip(
    enabled, token_hidden_size, tmp_path, design_config, peptide, native_repository_roundtrip
):
    config = design_config
    config.atom_features = BoltzGenAtomFeaturesConfig(element_vocab_size=131, atom_name_vocab_size=67)
    config.max_relative_residue = 4
    config.max_relative_chain = 1
    config.input_embeddings.add_secondary_structure_specification = enabled
    if enabled:
        config.num_contact_classes = 6
        config.input_embeddings.num_binding_types = 4
        config.input_embeddings.num_secondary_structure_types = 5
    config.denoiser.align_reverse_diffusion = enabled
    config.denoiser.token_hidden_size = token_hidden_size
    config.sampler.num_sampling_steps = 1
    config.trunk.trunk_pair_dropout = 0.17
    config.trunk.msa_pair_dropout = 0.43
    model = BoltzGenModel(config).double().eval().set_backend("eager")
    processor = BoltzGenProcessor.from_model(model, dtype=torch.float64)

    loaded, processor = native_repository_roundtrip(model, processor, tmp_path / "native")

    assert loaded.config.input_embeddings.add_secondary_structure_specification is enabled
    assert loaded.config.denoiser.align_reverse_diffusion is enabled
    assert loaded.config.denoiser.token_hidden_size == token_hidden_size
    assert loaded.config.trunk.trunk_pair_dropout == 0.17
    assert loaded.config.trunk.msa_pair_dropout == 0.43
    loaded.config.sampler.num_sampling_steps = 2
    prepared = processor.prepare_input(peptide("ALA", "GLY", copies=2))
    assert prepared.features.contact_conditioning.shape[-1] == config.num_contact_classes
    with torch.inference_mode():
        sample = loaded.sample(
            prepared.features,
            num_samples=1,
            num_recycles=1,
            generator=torch.Generator().manual_seed(1016),
            return_trajectory=True,
        )

    assert sample.coordinates.shape == (1, 1, prepared.features.atom_mask.shape[-1], 3)
    assert torch.isfinite(sample.coordinates).all()
    assert sample.coordinate_trajectory is not None
    assert sample.coordinate_trajectory.shape[2] == 3


@torch.inference_mode()
def test_msa_availability(peptide, design_config):
    torch.manual_seed(1016)
    design_config.denoiser.align_reverse_diffusion = False
    design_config.sampler.max_noise_level = 1.0
    model = BoltzGenModel(design_config).half().eval().set_backend("eager")
    value = BoltzGenProcessor().prepare_input(peptide("ALA", "GLY")).features
    value.msa_tokens = torch.tensor([[[1, 0]]])
    value.msa_mask = torch.tensor([[[True, False]]])
    value.token_mask = torch.tensor([[True, False]])
    value.has_deletion = torch.tensor([[[1.0, 0.0]]])
    value.deletion_value = torch.tensor([[[0.5, 0.0]]])
    value.msa_paired = torch.zeros_like(value.deletion_value)

    def sample():
        return model.sample(value, num_sampling_steps=1, generator=torch.Generator().manual_seed(1016))

    expected = sample()
    value.msa_tokens[0, 0, 1] = -10000
    value.has_deletion[0, 0, 1] = torch.nan
    value.deletion_value[0, 0, 1] = torch.nan
    value.msa_paired[0, 0, 1] = torch.nan
    actual = sample()

    assert actual.distogram_logits.dtype == torch.float16
    torch.testing.assert_close(actual.distogram_logits, expected.distogram_logits, rtol=0, atol=0)
    torch.testing.assert_close(actual.coordinates, expected.coordinates, rtol=0, atol=0)
    assert value.msa_tokens[0, 0, 1] == -10000
    assert torch.isnan(value.deletion_value[0, 0, 1])
    value.msa_tokens[0, 0, 0] = -1
    with pytest.raises(InvalidRequestError, match="MSA tokens"):
        sample()
    value.msa_tokens[0, 0, 0] = 1
    value.deletion_value[0, 0, 0] = 70000.0
    with pytest.raises(UnsupportedError, match="not representable"):
        sample()


@pytest.mark.parametrize("miniformer", [False, True])
def test_ragged_training(peptide, design_config, miniformer):
    if miniformer:
        model = BoltzGenMiniformerModel(BoltzGenMiniformerConfig(design_config.dict())).train().set_backend("eager")
    else:
        model = BoltzGenModel(design_config).train().set_backend("eager")
    processor = BoltzGenProcessor.from_model(model)
    structures = (peptide("ALA", "GLY"), peptide("ALA", "GLY", "SER"))
    samples = []
    for structure in structures:
        prepared, target = processor.prepare(structure, target=structure)
        samples.append((prepared.features, target))
    batch = collate_boltzgen_denoising(samples)
    output = model(**batch["input"])
    loss = denoising_criterion(model, processor)(output, batch["target"])
    assert torch.isfinite(loss)
    loss.backward()


def test_inverse_folding_ragged_training(peptide, inverse_folding_config):
    model = BoltzGenInverseFoldingModel(inverse_folding_config).train().set_backend("eager")
    processor = BoltzGenInverseFoldingProcessor.from_model(model)
    structures = (peptide("ALA", "GLY"), peptide("ALA", "GLY", "SER"))
    samples = []
    for structure in structures:
        prepared, target = processor.prepare(structure, target=structure)
        samples.append((prepared.features, target))
    batch = collate_boltzgen_inverse_folding(samples)
    arguments = INVERSE_FOLDING_TRAINING.teacher_input(batch["input"], batch["target"]["target"], model)
    model.eval()
    with torch.no_grad():
        generator = torch.Generator().manual_seed(1016)
        combined = model(**arguments, generator=generator).logits
        generator = torch.Generator().manual_seed(1016)
        for index, (features, truth) in enumerate(samples):
            single = INVERSE_FOLDING_TRAINING.teacher_input(features, truth, model)
            torch.testing.assert_close(combined[index], model(**single, generator=generator).logits[0])
    model.train()
    output = model(**arguments)
    loss = INVERSE_FOLDING_TRAINING.criterion(model, processor)(output, batch["target"])
    assert torch.isfinite(loss)
    loss.backward()


def test_confidence_model_sample_and_confidence(peptide, design_config):
    confidence_dict = {
        **design_config.dict(),
        "confidence": {
            "num_pairformer_blocks": 1,
            "num_pair_attention_heads": 1,
            "triangle_attention_head_size": 4,
            "num_triangle_attention_heads": 1,
            "pair_dropout": 0,
            "num_distogram_bins": 4,
            "num_plddt_bins": 4,
            "num_pae_bins": 4,
            "num_pde_bins": 4,
        },
    }
    model = BoltzGenConfidenceModel(BoltzGenConfidenceConfig(confidence_dict)).eval().set_backend("eager")
    processor = BoltzGenProcessor.from_model(model)
    prepared, target = processor.prepare(peptide("ALA", "GLY"), target=peptide("ALA", "GLY"))

    sampled = model.sample(
        prepared.features,
        num_samples=2,
        num_recycles=1,
        num_sampling_steps=1,
        generator=torch.Generator().manual_seed(1016),
    )
    assert sampled.coordinates.shape == (1, 2, prepared.features.atom_mask.shape[-1], 3)
    assert sampled.plddt is not None and sampled.ptm is not None and sampled.confidence_score is not None

    without_confidence = model.sample(
        prepared.features,
        num_samples=1,
        num_recycles=1,
        num_sampling_steps=1,
        compute_confidence=False,
        generator=torch.Generator().manual_seed(1016),
    )
    assert without_confidence.plddt is None and without_confidence.ptm is None

    scored = model.confidence(
        prepared.features,
        sampled.coordinates,
        num_recycles=1,
        generator=torch.Generator().manual_seed(1016),
    )
    assert scored.plddt.shape == sampled.plddt.shape

    model.train()
    training_output = model(prepared.features, target, num_recycles=1)
    assert training_output.coordinates.shape == (1, 1, prepared.features.atom_mask.shape[-1], 3)
