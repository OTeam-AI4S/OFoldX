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

"""Behavior of ofoldx.models.alphafold3.model."""

from __future__ import annotations

import pytest
import torch

from ofoldx.errors import InvalidRequestError
from ofoldx.models.alphafold3 import AlphaFold3Processor
from ofoldx.training import coordinate_batch, denoising_criterion


def test_masked_reference_gradients(peptide, alphafold3_model):
    model = alphafold3_model()
    value = AlphaFold3Processor().prepare_input(peptide("ALA", "GLY")).features
    noisy_coordinates = value.reference_positions.unsqueeze(1)
    positions = value.reference_positions.clone()
    positions[:, 1] = torch.tensor([torch.nan, torch.inf, 0.0])
    value.reference_positions = positions.requires_grad_()
    value.reference_mask[:, 1] = False

    output = model.denoise(value, noisy_coordinates=noisy_coordinates, noise_level=torch.ones(1, 1))

    assert torch.isfinite(output.single).all()
    gradient = torch.autograd.grad(output.single.square().sum(), positions)[0]
    assert torch.isfinite(gradient).all()
    torch.testing.assert_close(gradient[:, 1], torch.zeros(1, 3))


def test_custom_positions(peptide, alphafold3_model):
    model = alphafold3_model(max_relative_residue=7, max_relative_chain=1)
    features = AlphaFold3Processor().prepare_input(peptide("ALA", "GLY")).features
    with torch.no_grad():
        output = model.sample(features, num_samples=1, num_sampling_steps=1)
    assert output.coordinates.shape == (1, 1, features.reference_positions.shape[1], 3)
    assert torch.isfinite(output.coordinates).all()


@torch.inference_mode()
def test_sampling_defaults_use_current_config(peptide, alphafold3_model):
    model = alphafold3_model()
    features = AlphaFold3Processor.from_model(model).prepare_input(peptide("ALA", "GLY")).features

    model.config.num_recycles = 0
    with pytest.raises(InvalidRequestError, match="num_recycles"):
        model.sample(features, num_samples=1)

    model.config.sampler.num_sampling_steps = 0
    with pytest.raises(InvalidRequestError, match="num_sampling_steps"):
        model.sample(features, num_samples=1, num_recycles=1)

    output = model.sample(features, num_samples=1, num_recycles=1, num_sampling_steps=1)
    assert torch.isfinite(output.coordinates).all()


@torch.inference_mode()
def test_msa_availability(peptide, alphafold3_model):
    model = alphafold3_model().half()
    value = AlphaFold3Processor().prepare_input(peptide("ALA", "GLY")).features
    value.msa_mask = torch.tensor([[[True, False]]])
    value.token_mask = torch.tensor([[True, False]])
    value.msa_tokens = torch.tensor([[[1, -10000]]])
    value.msa_deletion_counts = torch.tensor([[[100000.0, torch.nan]]], dtype=torch.float64)

    def predict():
        return model.denoise(
            value,
            noisy_coordinates=value.reference_positions.unsqueeze(1),
            noise_level=torch.ones(1, 1),
        )

    assert torch.isfinite(predict().coordinates).all()
    assert value.msa_tokens[0, 0, 1] == -10000
    assert torch.isnan(value.msa_deletion_counts[0, 0, 1])
    value.msa_tokens[0, 0, 0] = -1
    with pytest.raises(InvalidRequestError, match="MSA tokens"):
        predict()


def test_template_availability(peptide, alphafold3_model):
    model = alphafold3_model()
    value = AlphaFold3Processor.from_model(model).prepare_input(peptide("ALA", "GLY")).features
    templates = value.template_features
    assert templates is not None
    templates.distogram = torch.full_like(templates.distogram, torch.nan, requires_grad=True)
    templates.unit_vector = torch.full_like(templates.unit_vector, torch.nan, requires_grad=True)
    templates.residue_type_ids.fill_(-10000)
    template_mask = torch.zeros_like(templates.residue_type_ids[..., 0], dtype=torch.bool)
    templates.template_mask = template_mask

    def predict():
        return model.denoise(
            value,
            noisy_coordinates=value.reference_positions.unsqueeze(1),
            noise_level=torch.ones(1, 1),
        )

    output = predict()
    assert torch.isfinite(output.coordinates).all()

    gradients = torch.autograd.grad(output.pair.sum(), (templates.distogram, templates.unit_vector))
    for gradient in gradients:
        assert torch.equal(gradient, torch.zeros_like(gradient))
    template_mask.fill_(True)
    with pytest.raises(InvalidRequestError, match="template classes"):
        predict()


def test_ragged_training(peptide, alphafold3_model):
    model = alphafold3_model().train()
    processor = AlphaFold3Processor.from_model(model)
    structures = (peptide("ALA", "GLY"), peptide("ALA", "GLY", "SER"))
    samples = []
    for structure in structures:
        prepared, target = processor.prepare(structure, target=structure)
        samples.append((prepared.features, target))
    batch = coordinate_batch(samples)
    output = model(**batch["input"], compute_auxiliary_heads=False)
    loss = denoising_criterion(model, processor)(output, batch["target"])
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None)
