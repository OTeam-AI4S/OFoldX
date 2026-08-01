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

r"""Behavior of ofoldx.models.boltz2.model."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ofoldx.errors import InvalidRequestError, UnsupportedError
from ofoldx.models.boltz2 import Boltz2Model, Boltz2Processor, Boltz2Template
from ofoldx.models.boltz2.model import Boltz2MsaTrunk
from ofoldx.models.training import coordinate_batch, denoising_criterion


class TestBoltz2Model:
    def test_msa_pair_mask(self, msa_mask_backend, check_msa_pair_mask):
        trunk = Boltz2MsaTrunk(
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

    def test_repository_roundtrip(self, tmp_path, boltz2_config, native_repository_roundtrip, peptide, template):
        config = boltz2_config()
        config.template = None
        config.max_relative_residue = 3
        config.max_relative_chain = 1
        config.num_contact_classes = 6
        config.sampler.min_churn_noise_level = 1.25
        model = Boltz2Model(config).double().eval().set_backend("eager")
        processor = Boltz2Processor.from_model(model, dtype=torch.float64)

        loaded, loaded_processor = native_repository_roundtrip(model, processor, tmp_path / "native")
        structure = peptide("GLY", "ALA")
        evidence = template(structure, "A", (None, ((0, 0), (1, 1))))
        features = loaded_processor.prepare_input(structure, templates=(Boltz2Template(evidence, force=True),)).features
        output = loaded.sample(features, num_samples=2, num_sampling_steps=1)

        assert loaded.config.template is None
        assert (loaded.config.max_relative_residue, loaded.config.max_relative_chain) == (3, 1)
        assert features.contact_conditioning.shape[-1] == loaded.config.num_contact_classes == 6
        assert loaded.config.sampler.min_churn_noise_level == 1.25
        assert output.coordinates.shape == (1, 2, features.atom_mask.shape[-1], 3)
        assert torch.isfinite(output.coordinates).all()
        assert output.plddt is not None and torch.isfinite(output.plddt).all()
        without_confidence = loaded.sample(features, num_samples=1, num_sampling_steps=1, compute_confidence=False)
        assert without_confidence.plddt is None

    def test_masked_atom_gradients(self, boltz2_config, peptide):
        value = Boltz2Processor().prepare_input(peptide("ALA"), generator=np.random.default_rng(1016)).features
        value.atom_mask[..., -1] = False
        positions = value.reference_positions.detach().clone()
        positions[..., -1, :] = float("nan")
        features = value.atom_features.detach().clone()
        features[..., -1, :] = float("inf")
        value.reference_positions, value.atom_features = positions.requires_grad_(), features.requires_grad_()
        model = Boltz2Model(boltz2_config()).eval().set_backend("eager")
        output = model.representations(value, num_recycles=1, generator=torch.Generator().manual_seed(1013))
        assert torch.isfinite(output.single).all()
        for gradient in torch.autograd.grad(output.single.square().sum(), (positions, features)):
            assert torch.isfinite(gradient).all() and not gradient[..., -1, :].any()

    @torch.inference_mode()
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
    def test_msa_availability(self, peptide, boltz2_config, dtype):
        torch.manual_seed(1016)
        model = Boltz2Model(boltz2_config()).to(dtype).eval().set_backend("eager")
        value = Boltz2Processor().prepare_input(peptide("ALA", "GLY")).features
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

    def test_ragged_training(self, peptide, boltz2_config):
        model = Boltz2Model(boltz2_config()).train().set_backend("eager")
        processor = Boltz2Processor.from_model(model)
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
