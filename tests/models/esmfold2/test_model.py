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

r"""Behavior of ofoldx.models.esmfold2.model."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from multimolecule import EsmCConfig, EsmCForMaskedLM, EsmCModel
from safetensors.torch import load_file, save_file

from ofoldx import AutoModel, save_model
from ofoldx.data.tokenization import TOKENS
from ofoldx.errors import InvalidRequestError, UnsupportedError
from ofoldx.models.esmfold2 import (
    EsmFold2ExperimentalModel,
    EsmFold2ExperimentalPipeline,
    EsmFold2ExperimentalProcessor,
    EsmFold2Model,
    EsmFold2Pipeline,
    EsmFold2Processor,
    EsmFold2ProcessorConfig,
)
from ofoldx.models.esmfold2.model import EsmFold2ExperimentalMsaEncoderBlock, EsmFold2MsaEncoderBlock


@pytest.fixture
def referenced_repository(tmp_path, esm_config):
    config = esm_config(False)
    config.max_relative_residue = 4
    config.max_relative_chain = 1
    backbone = EsmCModel(EsmCConfig(**config.esmc.dict()), add_pooling_layer=False)
    config.esmc_repository = str(tmp_path / "esmc")
    backbone.save_pretrained(config.esmc_repository)
    pipeline = EsmFold2Pipeline(
        model=EsmFold2Model(config, esmc=backbone).eval().set_backend("eager"),
        processor=EsmFold2Processor(EsmFold2ProcessorConfig(msa_conditioning=False)),
    )
    destination = tmp_path / "native"
    pipeline.save(destination)
    return destination, pipeline


@pytest.fixture
def experimental_referenced_repository(tmp_path, esm_config):
    config = esm_config(True)
    config.max_relative_residue = 4
    config.max_relative_chain = 1
    config.confidence.enabled = False
    torch.manual_seed(1016)
    language_model = EsmCForMaskedLM(EsmCConfig(**config.esmc.dict()))
    config.esmc_repository = str(tmp_path / "esmc")
    language_model.save_pretrained(config.esmc_repository)
    pipeline = EsmFold2ExperimentalPipeline(
        model=EsmFold2ExperimentalModel(config, esmc=language_model).eval().set_backend("eager"),
        processor=EsmFold2ExperimentalProcessor(),
    )
    destination = tmp_path / "native"
    pipeline.save(destination)
    return destination, pipeline


class TestReferencedRepository:
    def test_repository_roundtrip(self, tmp_path, referenced_repository, floating_dtype, peptide):
        directory, reference = referenced_repository
        cast = AutoModel.from_pretrained(directory, dtype=floating_dtype)
        destination = tmp_path / "repacked"
        save_model(destination, model=cast, processor=reference.processor)

        loaded = AutoModel.from_pretrained(destination, backend="eager")
        assert loaded.config.esmc_repository == reference.model.config.esmc_repository
        assert next(loaded.esmc.parameters()).dtype == floating_dtype
        features = reference.processor.prepare_input(peptide("GLY", "GLY")).features
        with torch.no_grad():
            output = loaded.sample(
                features, num_recycles=1, num_sampling_steps=1, generator=torch.Generator().manual_seed(1016)
            )
        assert output.coordinates.shape == (1, 1, features.reference_positions.shape[-2], 3)
        assert output.coordinates.dtype == floating_dtype
        assert torch.isfinite(output.coordinates).all()

    def test_input_gradients(self, experimental_referenced_repository, peptide):
        directory, reference = experimental_referenced_repository
        loaded = AutoModel.from_pretrained(directory, backend="eager")
        features = reference.processor.prepare_input(peptide("ALA", "GLY")).features
        probabilities = torch.full((1, 2, len(TOKENS)), 1 / len(TOKENS), requires_grad=True)
        logits = loaded(features, residue_type_probabilities=probabilities, num_recycles=1)
        (gradient,) = torch.autograd.grad(logits.sum(), probabilities)
        assert gradient.shape == probabilities.shape
        assert torch.isfinite(gradient).all()
        assert gradient.any()

    @pytest.mark.parametrize("fixture", ["referenced_repository", "experimental_referenced_repository"])
    def test_unexpected_weights(self, request, fixture):
        directory, _ = request.getfixturevalue(fixture)
        path = directory / "model.safetensors"
        weights = load_file(path)
        weights["unrecognized.weight"] = torch.zeros(1)
        save_file(weights, path)
        with pytest.raises(RuntimeError, match="folding-head parameters"):
            AutoModel.from_pretrained(directory)

    @pytest.mark.parametrize("fixture", ["referenced_repository", "experimental_referenced_repository"])
    def test_esmc_architecture(self, request, fixture):
        directory, pipeline = request.getfixturevalue(fixture)
        path = Path(pipeline.model.config.esmc_repository) / "config.json"
        values = json.loads(path.read_text(encoding="utf-8"))
        values["residue_scaling_factor"] = 2.0
        path.write_text(json.dumps(values), encoding="utf-8")

        with pytest.raises(
            RuntimeError, match="ESMC repository configuration does not match the folding head.*residue_scaling_factor"
        ):
            AutoModel.from_pretrained(directory, device="cpu")


class TestEsmFold2Model:
    @pytest.mark.parametrize("block_type", [EsmFold2MsaEncoderBlock, EsmFold2ExperimentalMsaEncoderBlock])
    def test_msa_pair_mask(self, block_type, msa_mask_backend, check_msa_pair_mask):
        block = block_type(4, 4, 2, 1, 4, backend=msa_mask_backend)
        check_msa_pair_mask(
            block.msa_pair_weighted_averaging,
            lambda logits, keep: logits.masked_fill(~keep, -1e5),
            first_projection_weight=-1e5,
        )

    @pytest.mark.parametrize(("value", "error"), [(float("nan"), InvalidRequestError), (1e100, UnsupportedError)])
    def test_invalid_reference_coordinates(self, value, error, esm_config, peptide):
        model = EsmFold2Model(esm_config(False)).eval().set_backend("eager")
        processor = EsmFold2Processor(dtype=torch.float64)
        features = processor.prepare_input(peptide("GLY", "GLY")).features
        features.reference_positions[0, 0, 0] = value
        with pytest.raises(error):
            model.sample(features, num_recycles=1, num_sampling_steps=1)

    @pytest.mark.parametrize("experimental", [False, True])
    def test_atom_vocabulary_roundtrip(self, experimental, tmp_path, peptide, esm_config, native_repository_roundtrip):
        torch.manual_seed(1016)
        model_type = EsmFold2ExperimentalModel if experimental else EsmFold2Model
        processor_type = EsmFold2ExperimentalProcessor if experimental else EsmFold2Processor
        config = esm_config(experimental)
        if experimental:
            config.use_msa_features = True
        config.input_embeddings.atom_encoder.element_vocab_size = 131
        config.input_embeddings.atom_encoder.atom_name_vocab_size = 67
        config.input_embeddings.atom_encoder.token_hidden_size = 24
        config.diffusion_structure_head.denoiser.layer_norm_eps = 1e-4
        model = model_type(config).double().eval().set_backend("eager")
        processor = processor_type.from_model(model, dtype=torch.float64)
        loaded, loaded_processor = native_repository_roundtrip(model, processor, tmp_path / "native")
        assert loaded_processor.config.msa_conditioning is experimental
        atom_encoder = loaded.config.input_embeddings.atom_encoder
        assert atom_encoder.element_vocab_size == 131
        assert atom_encoder.atom_name_vocab_size == 67
        assert atom_encoder.token_hidden_size == 24
        assert loaded.config.diffusion_structure_head.denoiser.layer_norm_eps == 1e-4
        features = loaded_processor.prepare_input(peptide("GLY", "GLY")).features
        with torch.no_grad():
            output = loaded.sample(
                features,
                num_samples=2,
                num_recycles=1,
                num_sampling_steps=1,
                generator=torch.Generator().manual_seed(1013),
            )
        assert output.coordinates.shape == (1, 2, features.reference_positions.shape[-2], 3)
        assert output.chain_pair_mean_tm is not None
        assert output.chain_pair_mean_tm.shape == (1, 2, 1, 1)
        assert torch.isfinite(output.coordinates).all()
        assert torch.isfinite(output.chain_pair_mean_tm).all()
