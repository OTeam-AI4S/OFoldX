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

r"""Behavior of ofoldx.models.opendde2.model."""

from __future__ import annotations

import pytest
import torch

from ofoldx.data.molecular import ComponentRef
from ofoldx.models.opendde2 import OpenDDE2Model, OpenDDE2PairDistanceConstraint, OpenDDE2Processor
from ofoldx.modules.diffusion.loss import edm_denoising_loss, resolved_atom_mask


class TestOpenDDE2Model:
    def test_forward_backward(self, peptide, opendde2_config):
        model = OpenDDE2Model(opendde2_config).set_backend("eager").train()
        processor = OpenDDE2Processor.from_model(model)
        structure = peptide("ALA", "GLY")
        constraint = OpenDDE2PairDistanceConstraint((ComponentRef("A", 0),), (ComponentRef("A", 1),), max_distance=8.0)
        prepared, target = processor.prepare(structure, target=structure, pair_constraints=(constraint,))
        output = model(prepared.features, target, generator=torch.Generator().manual_seed(1016))
        mask = resolved_atom_mask(
            target.coordinate_mask, prepared.features.residue.atom_mask, prepared.features.residue.atom_index
        )
        loss = edm_denoising_loss(output, mask, sigma_data=opendde2_config.denoiser.sigma_data, backend="eager")
        loss.backward()

        assert torch.isfinite(loss)
        assert any(parameter.grad is not None for parameter in model.parameters())

    @torch.inference_mode()
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
    def test_multi_dtype_sampling(self, peptide, opendde2_config, dtype):
        opendde2_config.sampler.max_noise_level = 1.0
        model = OpenDDE2Model(opendde2_config).to(dtype).set_backend("eager").eval()
        features = OpenDDE2Processor.from_model(model, dtype=dtype).prepare_input(peptide("ALA", "GLY")).features
        output = model.sample(
            features,
            num_samples=1,
            num_sampling_steps=1,
            generator=torch.Generator().manual_seed(1016),
        )
        for tensor in (output.coordinates, output.plddt_logits, output.distogram_logits):
            assert tensor.dtype == dtype
            assert torch.isfinite(tensor).all()
