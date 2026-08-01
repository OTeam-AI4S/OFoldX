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

r"""Behavior of ofoldx.models.boltz1.model."""

from __future__ import annotations

import pytest
import torch

from ofoldx.errors import InvalidRequestError, UnsupportedError
from ofoldx.models.boltz1 import Boltz1Model, Boltz1Processor
from ofoldx.models.boltz1.model import Boltz1MsaTrunk
from ofoldx.models.training import coordinate_batch, denoising_criterion


class TestBoltz1Model:
    def test_msa_pair_mask(self, msa_mask_backend, check_msa_pair_mask):
        trunk = Boltz1MsaTrunk(
            msa_size=4,
            pair_size=4,
            num_blocks=1,
            num_msa_attention_heads=1,
            msa_attention_head_size=4,
            backend=msa_mask_backend,
        )
        check_msa_pair_mask(
            trunk.blocks[0].pair_weighted_averaging, lambda logits, keep: logits + (1 - keep.float()) * -1e6
        )

    @pytest.mark.parametrize("imitate_trunk", [False, True])
    def test_repository_roundtrip(self, tmp_path, boltz1_config, native_repository_roundtrip, peptide, imitate_trunk):
        config = boltz1_config(imitate_trunk=imitate_trunk, use_single_diffusion=True)
        config.denoiser.align_reverse_diffusion = True
        config.max_relative_residue = 3
        config.max_relative_chain = 1
        model = Boltz1Model(config).double().eval().set_backend("eager")
        processor = Boltz1Processor(dtype=torch.float64)

        loaded, loaded_processor = native_repository_roundtrip(model, processor, tmp_path / "native")
        features = loaded_processor.prepare_input(peptide("GLY", "ALA")).features
        output = loaded.sample(features, num_samples=2, num_sampling_steps=1)

        assert loaded.config.denoiser.align_reverse_diffusion
        assert (loaded.config.max_relative_residue, loaded.config.max_relative_chain) == (3, 1)
        assert output.coordinates.shape == (1, 2, features.atom_mask.shape[-1], 3)
        assert torch.isfinite(output.coordinates).all()
        assert output.plddt is not None and torch.isfinite(output.plddt).all()
        without_confidence = loaded.sample(features, num_samples=1, num_sampling_steps=1, compute_confidence=False)
        assert without_confidence.plddt is None
        confidence = loaded.confidence(features, num_samples=1, num_sampling_steps=1)
        assert confidence.plddt.shape == (1, 1, features.token_mask.shape[-1])

    @torch.inference_mode()
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
    def test_msa_availability(self, peptide, boltz1_config, dtype):
        torch.manual_seed(1016)
        config = boltz1_config()
        config.use_msa = True
        config.trunk.num_msa_blocks = 1
        config.trunk.use_paired_feature = True
        model = Boltz1Model(config).to(dtype).eval().set_backend("eager")
        value = Boltz1Processor().prepare_input(peptide("ALA", "GLY")).features
        value.msa_mask = torch.tensor([[[True, False]]])
        value.token_mask = torch.tensor([[True, False]])
        value.msa_tokens = torch.tensor([[[1, -10000]]])
        value.has_deletion = torch.tensor([[[1.0, torch.nan]]])
        value.deletion_value = torch.tensor([[[0.5, torch.nan]]], dtype=torch.float64)
        value.msa_paired = torch.tensor([[[0.0, torch.nan]]])

        pair = model.representations(value).pair
        assert pair.dtype == dtype
        assert torch.isfinite(pair).all()
        assert value.msa_tokens[0, 0, 1] == -10000
        assert torch.isnan(value.deletion_value[0, 0, 1])
        value.msa_tokens[0, 0, 0] = -1
        with pytest.raises(InvalidRequestError, match="MSA tokens"):
            model.representations(value)
        if dtype != torch.float64:
            value.msa_tokens[0, 0, 0] = 1
            value.deletion_value[0, 0, 0] = 1e100
            with pytest.raises(UnsupportedError, match="not representable"):
                model.representations(value)

    def test_ragged_training(self, peptide, boltz1_config):
        model = Boltz1Model(boltz1_config()).train().set_backend("eager")
        processor = Boltz1Processor()
        structures = (peptide("ALA", "GLY"), peptide("ALA", "GLY", "SER"))
        samples = []
        for structure in structures:
            prepared, target = processor.prepare(structure, target=structure)
            samples.append((prepared.features, target))
        batch = coordinate_batch(samples)
        output = model(**batch["input"])
        loss = denoising_criterion(model, processor)(output, batch["target"])
        assert torch.isfinite(loss)
        loss.backward()
        gradient = model.coordinate_diffusion.denoiser.atom_decoder.position_update_projection.weight.grad
        assert gradient is not None
        assert torch.isfinite(gradient).all()
