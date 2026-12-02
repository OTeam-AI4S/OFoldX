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

r"""Behavior of ofoldx.models.ofantibody.model."""

from __future__ import annotations

import pytest
import torch

from ofoldx.data.molecular import ComponentRef
from ofoldx.errors import InvalidRequestError
from ofoldx.models.design import PositionSelection
from ofoldx.models.ofantibody import OFAntibodyProcessor, OFAntibodyProcessorConfig


@pytest.fixture
def features(antibody_complex, library):
    processor = OFAntibodyProcessor(OFAntibodyProcessorConfig(augment_reference_positions=False))
    design = PositionSelection(components=(ComponentRef("B", 1),))
    return processor.prepare_input(antibody_complex, design=design, library=library).features


class TestOFAntibodyModel:
    def test_ignores_masked_msa(self, antibody_model, features):
        features.msa_mask.zero_()
        expected = antibody_model.sample(features, num_sampling_steps=1, generator=torch.Generator().manual_seed(1016))
        features.msa_tokens.fill_(-999)
        actual = antibody_model.sample(features, num_sampling_steps=1, generator=torch.Generator().manual_seed(1016))
        torch.testing.assert_close(actual.coordinates, expected.coordinates)

    def test_overrides_step_scale(self, antibody_model, features):
        default_first = antibody_model.sample(
            features, num_sampling_steps=2, generator=torch.Generator().manual_seed(1016)
        )
        overridden = antibody_model.sample(
            features, num_sampling_steps=2, step_scale=0.5, generator=torch.Generator().manual_seed(1016)
        )
        default_second = antibody_model.sample(
            features, num_sampling_steps=2, generator=torch.Generator().manual_seed(1016)
        )
        assert torch.isfinite(overridden.coordinates).all()
        assert not torch.allclose(overridden.coordinates, default_first.coordinates)
        torch.testing.assert_close(default_second.coordinates, default_first.coordinates)

    @pytest.mark.parametrize("decode_head", ["crystal", "distill"])
    def test_denoises_configured_heads(self, antibody_model, features, decode_head):
        noisy = features.reference_positions[:, None]
        noise_level = noisy.new_ones((1, 1))
        with torch.inference_mode():
            output = antibody_model.denoise(
                features, noisy_coordinates=noisy, noise_level=noise_level, decode_head=decode_head
            )
        assert output.coordinates.shape == noisy.shape
        assert torch.isfinite(output.coordinates).all()
        with pytest.raises(InvalidRequestError, match="decode_head"):
            antibody_model.denoise(
                features, noisy_coordinates=noisy, noise_level=noise_level, decode_head="unknown_head"
            )
