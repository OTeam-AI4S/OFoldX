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

r"""Behavior of ofoldx.models.rfdiffusion.model."""

from __future__ import annotations

import pytest
import torch

from ofoldx.data.tokenization import STANDARD_AMINO_ACID_TOKENS, TOKEN_INDEX, TOKENS
from ofoldx.models.rfdiffusion import (
    RFDIFFUSION_MASK_TOKEN_ID,
    RFDIFFUSION_UNKNOWN_TOKEN_ID,
    RfDiffusionConfig,
    RfDiffusionModel,
    RfDiffusionProcessor,
    rfdiffusion_residue_token_id,
)


@pytest.fixture
def denoising_case(peptide, library):
    config = RfDiffusionConfig(
        denoiser={
            "num_extra_blocks": 0,
            "num_main_blocks": 0,
            "num_refinement_blocks": 1,
            "pairwise_geometry": {"num_distance_bins": 2, "num_omega_bins": 3, "num_theta_bins": 4, "num_phi_bins": 5},
        }
    )
    model = RfDiffusionModel(config).eval().set_backend("eager")
    inputs = RfDiffusionProcessor().prepare_input(peptide("ALA", "GLY"), library=library).features
    return model, inputs


class TestRfDiffusionModel:
    def test_predicts_geometry_bins(self, denoising_case):
        model, inputs = denoising_case
        with torch.inference_mode():
            output = model(inputs)
        logits = output.distance_logits, output.omega_logits, output.theta_logits, output.phi_logits
        assert tuple(value.shape for value in logits) == tuple((1, 2, 2, bins) for bins in (2, 3, 4, 5))
        assert all(torch.isfinite(value).all() for value in logits)

    def test_predicts_sequence_logits(self, denoising_case):
        model, inputs = denoising_case
        with torch.inference_mode():
            logits = model(inputs).sequence_logits

        supported = [TOKEN_INDEX[token] for token in (*STANDARD_AMINO_ACID_TOKENS, "X")]
        assert logits.shape == (1, 2, len(TOKENS))
        assert torch.isfinite(logits[..., supported]).all()
        assert torch.isneginf(logits).sum(dim=-1).tolist() == [[len(TOKENS) - len(supported)] * 2]

    def test_maps_residue_token_ids(self):
        assert rfdiffusion_residue_token_id("ala") == TOKEN_INDEX["A"]
        assert rfdiffusion_residue_token_id("MAS") == RFDIFFUSION_MASK_TOKEN_ID == TOKEN_INDEX["<mask>"]
        assert rfdiffusion_residue_token_id("MSE") == RFDIFFUSION_UNKNOWN_TOKEN_ID == TOKEN_INDEX["X"]

    def test_ignores_unavailable_atoms(self, denoising_case):
        model, inputs = denoising_case
        inputs.noisy_coordinate_mask[0, 0, 4] = False
        inputs.noisy_coordinates[0, 0, 4] = float("nan")
        with torch.inference_mode():
            output = model(inputs)
        assert output.backbone_coordinates.shape == (1, 2, 3, 3)
        assert torch.isfinite(output.backbone_coordinates).all()
