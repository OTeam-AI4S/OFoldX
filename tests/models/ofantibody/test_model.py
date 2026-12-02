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

"""Behavior of ofoldx.models.ofantibody.model."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import torch

from ofoldx.data.molecular import ComponentRef
from ofoldx.models.design import PositionSelection
from ofoldx.models.ofantibody import OFAntibodyProcessor, OFAntibodyProcessorConfig
from ofoldx.models.ofantibody.model import OFAntibodyEdmSampler
from ofoldx.modules.atom import LocalAtomWindowing
from ofoldx.modules.diffusion import CoordinateDenoiseContext, EdmScheduler
from ofoldx.modules.embedding import generate_relative_position_features


def test_masked_msa_is_ignored(antibody_model, antibody_complex, library):
    processor = OFAntibodyProcessor(OFAntibodyProcessorConfig(augment_reference_positions=False))
    design = PositionSelection(components=(ComponentRef("B", 1),))
    features = processor.prepare_input(antibody_complex, design=design, library=library).features
    features.msa_mask.zero_()
    expected = antibody_model.sample(features, num_sampling_steps=1, generator=torch.Generator().manual_seed(1016))
    features.msa_tokens.fill_(-999)
    actual = antibody_model.sample(features, num_sampling_steps=1, generator=torch.Generator().manual_seed(1016))
    torch.testing.assert_close(actual.coordinates, expected.coordinates)


def test_concurrent_step_scale():
    coordinates = torch.zeros(1, 4, 3)
    atom_to_token = torch.zeros(1, 4, dtype=torch.long)
    atom_mask = torch.ones(1, 4, dtype=torch.bool)
    token_index = torch.zeros(1, 1, dtype=torch.long)
    single = torch.zeros(1, 1, 1)
    context = CoordinateDenoiseContext(
        atom_features=torch.zeros(1, 4, 1),
        atom_to_token=atom_to_token,
        reference_positions=coordinates,
        reference_charges=torch.zeros(1, 4, 1),
        reference_mask=atom_mask,
        atom_mask=atom_mask,
        token_embedding=single,
        single=single,
        conditioning_single=single,
        conditioning_pair=torch.zeros(1, 1, 1, 1),
        relative_features=generate_relative_position_features(
            residue_index=token_index,
            chain_index=token_index,
            entity_index=token_index,
            symmetry_index=token_index,
            token_index=token_index,
            dtype=coordinates.dtype,
        ),
        local_geometry=LocalAtomWindowing(num_query_atoms=2, num_key_atoms=4)(coordinates, atom_to_token, atom_mask),
    )
    sampler = OFAntibodyEdmSampler(scheduler=EdmScheduler(max_noise_level=4.0, min_noise_level=1.0))

    def denoise(inputs):
        return torch.zeros_like(inputs.noisy_coordinates)

    def sample(step_scale, predict=denoise):
        return sampler(
            predict,
            context=context,
            num_sampling_steps=2,
            step_scale=step_scale,
            generator=torch.Generator().manual_seed(1016),
        )

    expected_default, expected_override = sample(None), sample(0.5)
    default_entered, override_entered, default_finished = Event(), Event(), Event()

    def denoise_default(inputs):
        default_entered.set()
        assert override_entered.wait(timeout=10)
        return denoise(inputs)

    def denoise_override(inputs):
        override_entered.set()
        assert default_finished.wait(timeout=10)
        return denoise(inputs)

    with ThreadPoolExecutor(max_workers=2) as pool:
        default = pool.submit(sample, None, denoise_default)
        assert default_entered.wait(timeout=10)
        override = pool.submit(sample, 0.5, denoise_override)
        try:
            actual_default = default.result(timeout=10)
        finally:
            default_finished.set()
        actual_override = override.result(timeout=10)

    torch.testing.assert_close(actual_default, expected_default)
    torch.testing.assert_close(actual_override, expected_override)
