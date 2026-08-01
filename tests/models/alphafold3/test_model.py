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

r"""Behavior of ofoldx.models.alphafold3.model."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from ofoldx.errors import InvalidRequestError
from ofoldx.models.alphafold3 import AlphaFold3Processor
from ofoldx.models.alphafold3.model import AlphaFold3MsaPairBlock
from ofoldx.models.training import coordinate_batch, denoising_criterion


class TestAlphaFold3MsaPairBlock:
    @pytest.mark.parametrize("has_msa_mask", [False, True])
    def test_sampled_msa_keys(self, has_msa_mask):
        block = AlphaFold3MsaPairBlock(msa_size=4, pair_size=4, num_msa_attention_heads=1, backend="eager").eval()
        averaging = block.msa_update.msa_pair_weighted_averaging
        with torch.no_grad():
            averaging.value_projection.weight.copy_(torch.eye(4))
            averaging.output_projection.weight.copy_(torch.eye(4))
            averaging.gate_projection.weight.zero_()
            averaging.pair_projection.weight.zero_()
            for parameter in block.msa_update.transition.parameters():
                parameter.zero_()
        msa = torch.arange(24.0).reshape(1, 2, 3, 4).remainder(7).requires_grad_()
        pair = torch.zeros(1, 3, 3, 4)
        pair_mask = torch.tensor([[[False, False, True]]]).expand(1, 3, 3)
        msa_mask = torch.tensor([[[True, False, False], [False, True, False]]]) if has_msa_mask else None

        actual, _ = block(msa, pair, msa_mask=msa_mask, pair_mask=pair_mask)
        keys = msa[..., :2, :] if has_msa_mask else msa
        expected = msa + 0.5 * F.layer_norm(keys, (4,)).mean(dim=-2, keepdim=True)
        torch.testing.assert_close(actual, expected)
        grad = torch.arange(24.0).reshape_as(msa)
        torch.testing.assert_close(
            torch.autograd.grad(actual, msa, grad)[0], torch.autograd.grad(expected, msa, grad)[0]
        )


class TestAlphaFold3Model:
    def test_masked_reference_gradients(self, peptide, alphafold3_model):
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

    def test_custom_relative_positions(self, peptide, alphafold3_model):
        model = alphafold3_model(max_relative_residue=7, max_relative_chain=1)
        features = AlphaFold3Processor().prepare_input(peptide("ALA", "GLY")).features
        with torch.no_grad():
            output = model.sample(features, num_samples=1, num_sampling_steps=1)
        assert output.coordinates.shape == (1, 1, features.reference_positions.shape[1], 3)
        assert torch.isfinite(output.coordinates).all()

    @torch.inference_mode()
    def test_sampling_config_defaults(self, peptide, alphafold3_model):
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
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
    def test_multi_dtype_sampling(self, peptide, alphafold3_model, dtype):
        model = alphafold3_model(sampler={"max_noise_level": 1.0}).to(dtype)
        features = AlphaFold3Processor.from_model(model).prepare_input(peptide("ALA", "GLY")).features
        output = model.sample(
            features,
            num_samples=1,
            num_recycles=1,
            num_sampling_steps=1,
            generator=torch.Generator().manual_seed(1016),
        )
        assert output.coordinates.dtype == dtype
        assert torch.isfinite(output.coordinates).all()
        assert torch.isfinite(output.plddt_logits).all()
        assert torch.isfinite(output.pae_logits).all()

    @torch.inference_mode()
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
    def test_msa_availability(self, peptide, alphafold3_model, dtype):
        model = alphafold3_model().to(dtype)
        value = AlphaFold3Processor.from_model(model).prepare_input(peptide("ALA", "GLY")).features
        value.msa_mask = torch.tensor([[[True, False]]])
        value.token_mask = torch.tensor([[True, False]])
        value.msa_tokens = torch.tensor([[[1, -10000]]])
        value.msa_deletion_counts = torch.tensor([[[100000.0, torch.nan]]], dtype=torch.float64)

        def predict():
            return model.denoise(
                value,
                noisy_coordinates=value.reference_positions.to(dtype).unsqueeze(1),
                noise_level=torch.ones(1, 1, dtype=dtype),
            )

        output = predict()
        assert output.coordinates.dtype == dtype
        assert torch.isfinite(output.coordinates).all()
        assert value.msa_tokens[0, 0, 1] == -10000
        assert torch.isnan(value.msa_deletion_counts[0, 0, 1])
        value.msa_tokens[0, 0, 0] = -1
        with pytest.raises(InvalidRequestError, match="MSA tokens"):
            predict()

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
    def test_template_availability(self, peptide, alphafold3_model, dtype):
        model = alphafold3_model().to(dtype)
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
                noisy_coordinates=value.reference_positions.to(dtype).unsqueeze(1),
                noise_level=torch.ones(1, 1, dtype=dtype),
            )

        output = predict()
        assert torch.isfinite(output.coordinates).all()

        gradients = torch.autograd.grad(output.pair.sum(), (templates.distogram, templates.unit_vector))
        for gradient in gradients:
            assert torch.equal(gradient, torch.zeros_like(gradient))
        template_mask.fill_(True)
        with pytest.raises(InvalidRequestError, match="template classes"):
            predict()

    def test_ragged_training(self, peptide, alphafold3_model):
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
        assert all(
            torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None
        )

    @torch.inference_mode()
    def test_padded_token_masking(self, peptide, alphafold3_model):
        model = alphafold3_model()
        for parameter in model.parameters():
            torch.nn.init.normal_(parameter, std=0.05)
        processor = AlphaFold3Processor.from_model(model)
        base = processor.prepare_input(peptide("ALA", "GLY", "SER")).features
        padded_atoms = base.atom_to_token[0] == 2
        base.token_mask[0, 2] = False
        base.atom_mask[0, padded_atoms] = False
        base.reference_mask[0, padded_atoms] = False
        base.frame_mask[0, 2] = False

        perturbed = base.clone()
        perturbed.token_features = base.token_features.clone()
        perturbed.token_features[0, 2] = 50.0
        perturbed.reference_positions = base.reference_positions.clone()
        perturbed.reference_positions[0, padded_atoms] = torch.nan
        noisy_base = base.reference_positions.unsqueeze(1).clone()
        noisy_perturbed = noisy_base.clone()
        noisy_perturbed[:, :, padded_atoms] = 500.0

        expected = model.denoise(
            base,
            noisy_coordinates=noisy_base,
            noise_level=torch.ones(1, 1),
            generator=torch.Generator().manual_seed(1016),
        )
        actual = model.denoise(
            perturbed,
            noisy_coordinates=noisy_perturbed,
            noise_level=torch.ones(1, 1),
            generator=torch.Generator().manual_seed(1016),
        )

        valid_atoms = ~padded_atoms
        torch.testing.assert_close(actual.coordinates[:, :, valid_atoms], expected.coordinates[:, :, valid_atoms])
        torch.testing.assert_close(actual.plddt_logits[:, :, valid_atoms], expected.plddt_logits[:, :, valid_atoms])
        torch.testing.assert_close(
            actual.resolved_logits[:, :, valid_atoms], expected.resolved_logits[:, :, valid_atoms]
        )
        torch.testing.assert_close(actual.pae_logits[:, :, :2, :2], expected.pae_logits[:, :, :2, :2])
        torch.testing.assert_close(actual.pde_logits[:, :, :2, :2], expected.pde_logits[:, :, :2, :2])
