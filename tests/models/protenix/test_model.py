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

r"""Behavior of ofoldx.models.protenix.model."""

from __future__ import annotations

from contextlib import nullcontext

import pytest
import torch

from ofoldx.errors import InvalidRequestError
from ofoldx.models.protenix import (
    ProtenixConfig,
    ProtenixConstraintConfig,
    ProtenixConstraintModel,
    ProtenixConstraintProcessor,
    ProtenixModel,
    ProtenixProcessor,
    ProtenixProcessorConfig,
    ProtenixStructureConditionConfig,
    ProtenixStructureConditionModel,
    ProtenixStructureConditionProcessor,
    ProtenixTemplateConfig,
    ProtenixTfgGuidance,
)
from ofoldx.models.training import collate, coordinate_batch, denoising_criterion


class TestProtenixModel:
    @torch.inference_mode()
    def test_masked_structure_condition(self, peptide, protenix_config):
        config = ProtenixStructureConditionConfig(protenix_config.dict())
        model = ProtenixStructureConditionModel(config).eval().set_backend("eager")
        processor = ProtenixStructureConditionProcessor.from_model(model)
        features = processor.prepare_input(peptide("ALA", "GLY")).features
        features.structure_rep_positions = torch.tensor([[[1.0, 2.0, 3.0], [float("nan"), float("inf"), 0.0]]])
        features.structure_rep_mask = torch.tensor([[True, False]])

        output = model.denoise(
            features,
            noisy_coordinates=features.reference_positions.unsqueeze(1),
            noise_level=torch.ones(1, 1),
        )

        assert torch.isfinite(output.coordinates).all()
        assert torch.isnan(features.structure_rep_positions[0, 1, 0])

    @torch.inference_mode()
    def test_sampling_config_defaults(self, peptide, protenix_model):
        model = protenix_model
        features = ProtenixProcessor.from_model(model).prepare_input(peptide("ALA", "GLY")).features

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
    def test_msa_availability(self, peptide, protenix_config, dtype):
        protenix_config.template = ProtenixTemplateConfig(
            hidden_size=8,
            num_blocks=1,
            num_distogram_bins=3,
            triangle_multiplication_hidden_size=8,
            triangle_attention_head_size=4,
            num_triangle_attention_heads=2,
        )
        model = ProtenixModel(protenix_config).to(dtype).eval().set_backend("eager")
        value = ProtenixProcessor.from_model(model).prepare_input(peptide("ALA", "GLY")).features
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

    @pytest.mark.parametrize("use_template", [False, True])
    def test_template_layout(self, peptide, protenix_config, use_template):
        protenix_config.template = ProtenixTemplateConfig(num_distogram_bins=3) if use_template else None
        model = ProtenixModel(protenix_config).eval().set_backend("eager")
        config = ProtenixProcessorConfig(template_distogram=None if use_template else {"num_bins": 3})
        features = ProtenixProcessor(config).prepare_input(peptide("GLY", "ALA")).features

        with pytest.raises(InvalidRequestError, match="template_features"):
            model.denoise(
                features,
                noisy_coordinates=features.reference_positions.unsqueeze(1),
                noise_level=torch.ones(1, 1),
            )

    @torch.inference_mode()
    def test_ragged_sampling(self, peptide, protenix_model):
        processor = ProtenixProcessor()
        inputs = [processor.prepare_input(peptide(*(["GLY"] * length))).features for length in (2, 3)]

        output = protenix_model.sample(
            collate(inputs),
            num_samples=2,
            num_sampling_steps=1,
            generator=torch.Generator().manual_seed(1016),
        )

        for index, value in enumerate(inputs):
            assert output.coordinates[index].shape == (2, value.atom_mask.shape[-1], 3)
            assert torch.isfinite(output.coordinates[index]).all()

    @pytest.mark.parametrize("autocast_dtype", [None, torch.float16, torch.bfloat16])
    def test_tfg_sampling(self, peptide, protenix_model, autocast_dtype):
        features = (
            ProtenixProcessor.from_model(protenix_model)
            .prepare_input(peptide("ALA", "GLY"), tfg_guidance=True)
            .features
        )
        guidance = ProtenixTfgGuidance(
            rho=0.025,
            num_inner_steps=1,
            num_projection_inner_steps=1,
            num_projection_outer_steps=1,
        )
        context = nullcontext() if autocast_dtype is None else torch.autocast("cpu", dtype=autocast_dtype)
        with context:
            output = protenix_model.sample(
                features,
                num_samples=1,
                num_sampling_steps=1,
                tfg_guidance=guidance,
                generator=torch.Generator().manual_seed(1016),
            )
        assert output.coordinates.dtype == torch.float32
        assert output.plddt_logits.dtype == torch.float32
        assert torch.isfinite(output.coordinates).all()

    @pytest.mark.parametrize(
        ("model_type", "processor_type", "config_type"),
        [
            (ProtenixModel, ProtenixProcessor, ProtenixConfig),
            (ProtenixStructureConditionModel, ProtenixStructureConditionProcessor, ProtenixStructureConditionConfig),
            (ProtenixConstraintModel, ProtenixConstraintProcessor, ProtenixConstraintConfig),
        ],
    )
    def test_ragged_training(self, peptide, protenix_config, model_type, processor_type, config_type):
        model = model_type(config_type(protenix_config.dict())).train().set_backend("eager")
        processor = processor_type.from_model(model)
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
