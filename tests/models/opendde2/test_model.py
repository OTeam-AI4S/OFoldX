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

"""Behavior of the OpenDDE v2 model."""

import pytest
import torch

from ofoldx.data.molecular import ComponentRef
from ofoldx.errors import InvalidRequestError
from ofoldx.models.opendde2 import (
    OpenDDE2Config,
    OpenDDE2Model,
    OpenDDE2PairDistanceConstraint,
    OpenDDE2Processor,
)
from ofoldx.models.opendde2.training import TRAINING, collate_opendde2
from ofoldx.modules.diffusion.loss import edm_denoising_loss, resolved_atom_mask


class TestOpenDDE2Model:
    def test_training(self, peptide):
        config = OpenDDE2Config(
            single_size=16,
            pair_size=8,
            atom_token_size=16,
            diffusion_pair_size=8,
            num_recycles=1,
            trunk={
                "num_pairformer_blocks": 1,
                "num_pair_attention_heads": 4,
                "triangle_attention_head_size": 4,
                "num_msa_stages": 1,
            },
            template={"hidden_size": 8, "num_blocks": 1, "num_distogram_bins": 3},
            structural_tokens={"num_refiner_blocks": 1, "num_pair_attention_heads": 4},
            denoiser={"num_token_encoder_blocks": 1, "num_atom_encoder_blocks": 1, "num_atom_decoder_blocks": 1},
            confidence={"num_pairformer_blocks": 1, "num_pair_attention_heads": 4},
        )
        model = OpenDDE2Model(config).set_backend("eager").train()
        processor = OpenDDE2Processor.from_model(model)
        structure = peptide("ALA", "GLY")
        constraint = OpenDDE2PairDistanceConstraint((ComponentRef("A", 0),), (ComponentRef("A", 1),), max_distance=8.0)
        prepared, target = processor.prepare(structure, target=structure, pair_constraints=(constraint,))
        output = model(prepared.features, target, generator=torch.Generator().manual_seed(1016))
        mask = resolved_atom_mask(
            target.coordinate_mask, prepared.features.residue.atom_mask, prepared.features.residue.atom_index
        )
        loss = edm_denoising_loss(output, mask, sigma_data=config.denoiser.sigma_data, backend="eager")
        loss.backward()

        assert torch.isfinite(loss)
        assert any(parameter.grad is not None for parameter in model.parameters())

    def test_processor_cropper_and_collate(self, peptide):
        assert TRAINING.collate is collate_opendde2
        structure = peptide("ALA", "GLY")
        processor = OpenDDE2Processor()
        with pytest.raises(InvalidRequestError):
            processor.prepare_input(structure, cropper=object())
        prepared, target = processor.prepare(structure, target=structure)
        batch = collate_opendde2([(prepared.features, target)])
        assert "input" in batch and "target" in batch
