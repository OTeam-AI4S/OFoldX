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

r"""Behavior of ofoldx.models.boltzgen.model."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from ofoldx.data.tokenization import TOKENS
from ofoldx.errors import InvalidRequestError, UnsupportedError
from ofoldx.models.boltzgen import (
    BoltzGenAtomFeaturesConfig,
    BoltzGenConfidenceModel,
    BoltzGenInverseFoldingModel,
    BoltzGenInverseFoldingProcessor,
    BoltzGenMiniformerConfig,
    BoltzGenMiniformerModel,
    BoltzGenModel,
    BoltzGenProcessor,
)
from ofoldx.models.training import collate


class TestBoltzGenModel:
    @pytest.mark.parametrize(("enabled", "token_hidden_size"), [(False, None), (True, 8)])
    def test_repository_roundtrip(
        self, enabled, token_hidden_size, tmp_path, design_config, peptide, native_repository_roundtrip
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

        loaded, restored_processor = native_repository_roundtrip(model, processor, tmp_path / "native")

        assert loaded.config.input_embeddings.add_secondary_structure_specification is enabled
        assert loaded.config.denoiser.align_reverse_diffusion is enabled
        assert loaded.config.denoiser.token_hidden_size == token_hidden_size
        assert loaded.config.trunk.trunk_pair_dropout == 0.17
        assert loaded.config.trunk.msa_pair_dropout == 0.43
        loaded.config.sampler.num_sampling_steps = 2
        prepared = restored_processor.prepare_input(peptide("ALA", "GLY", copies=2))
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
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
    def test_ignores_unavailable_msa(self, peptide, design_config, dtype):
        torch.manual_seed(1016)
        design_config.denoiser.align_reverse_diffusion = False
        design_config.sampler.max_noise_level = 1.0
        model = BoltzGenModel(design_config).to(dtype).eval().set_backend("eager")
        value = BoltzGenProcessor().prepare_input(peptide("ALA", "GLY")).features
        value.msa_tokens = torch.tensor([[[1, 0]]])
        value.msa_mask = torch.tensor([[[True, False]]])
        value.token_mask = torch.tensor([[True, False]])
        value.has_deletion = torch.tensor([[[1.0, 0.0]]])
        value.deletion_value = torch.tensor([[[0.5, 0.0]]], dtype=torch.float64)
        value.msa_paired = torch.zeros_like(value.has_deletion)

        def sample():
            return model.sample(value, num_sampling_steps=1, generator=torch.Generator().manual_seed(1016))

        expected = sample()
        value.msa_tokens[0, 0, 1] = -10000
        value.has_deletion[0, 0, 1] = torch.nan
        value.deletion_value[0, 0, 1] = torch.nan
        value.msa_paired[0, 0, 1] = torch.nan
        actual = sample()

        assert actual.distogram_logits.dtype == dtype
        torch.testing.assert_close(actual.distogram_logits, expected.distogram_logits, rtol=0, atol=0)
        torch.testing.assert_close(actual.coordinates, expected.coordinates, rtol=0, atol=0)
        assert value.msa_tokens[0, 0, 1] == -10000
        assert torch.isnan(value.deletion_value[0, 0, 1])
        value.msa_tokens[0, 0, 0] = -1
        with pytest.raises(InvalidRequestError, match="MSA tokens"):
            sample()
        if dtype != torch.float64:
            value.msa_tokens[0, 0, 0] = 1
            value.deletion_value[0, 0, 0] = 1e100
            with pytest.raises(UnsupportedError, match="not representable"):
                sample()

    @pytest.mark.parametrize("miniformer", [False, True])
    def test_evaluates_ragged_batch(self, peptide, design_config, miniformer):
        if miniformer:
            model = BoltzGenMiniformerModel(BoltzGenMiniformerConfig(design_config.dict())).train().set_backend("eager")
        else:
            model = BoltzGenModel(design_config).train().set_backend("eager")
        processor = BoltzGenProcessor.from_model(model)
        inputs = []
        targets = []
        for structure in (peptide("ALA", "GLY"), peptide("ALA", "GLY", "SER")):
            prepared, target = processor.prepare(structure, target=structure)
            inputs.append(prepared.features)
            targets.append(target)
        output = model(collate(inputs), collate(targets))
        loss = sum(value.square().sum() for value in output.coordinates.unbind())
        assert torch.isfinite(loss)
        loss.backward()


class TestBoltzGenConfidenceModel:
    def test_samples_and_scores_confidence(self, peptide, confidence_config):
        model = BoltzGenConfidenceModel(confidence_config).eval().set_backend("eager")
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


class TestBoltzGenInverseFoldingModel:
    def test_evaluates_ragged_batch(self, peptide, inverse_folding_config):
        model = BoltzGenInverseFoldingModel(inverse_folding_config).eval().set_backend("eager")
        processor = BoltzGenInverseFoldingProcessor.from_model(model)
        inputs = []
        targets = []
        for structure in (peptide("ALA", "GLY"), peptide("ALA", "GLY", "SER")):
            prepared, target = processor.prepare(structure, target=structure)
            inputs.append(prepared.features)
            targets.append(F.one_hot(target.tokens, len(TOKENS)).to(prepared.features.residue_type_features))
        batch_input = collate(inputs)
        batch_target = collate(targets)
        with torch.no_grad():
            generator = torch.Generator().manual_seed(1016)
            combined = model(batch_input, batch_target, generator=generator).logits
            generator = torch.Generator().manual_seed(1016)
            for index, (item_input, item_target) in enumerate(zip(inputs, targets, strict=True)):
                single = model(item_input, item_target, generator=generator).logits[0]
                torch.testing.assert_close(combined[index], single)
        designed = model.design(inputs[0], temperature=None, generator=torch.Generator().manual_seed(1016))
        assert designed.sequence_tokens.shape == (1, 2)
        model.train()
        output = model(batch_input, batch_target)
        loss = sum(value[value.isfinite()].square().sum() for value in output.logits.unbind())
        assert torch.isfinite(loss)
        loss.backward()
