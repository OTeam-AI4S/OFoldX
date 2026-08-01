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

"""Behavior of ofoldx.models.mpnn_packer.model."""

import pytest
import torch

from ofoldx.data.tokenization import TOKEN_INDEX
from ofoldx.errors import InvalidRequestError, UnsupportedError


def test_unavailable_coordinates(small_packer, peptide):
    input = small_packer.prepare(peptide("LYS", "LYS")).features
    input.context_mask[:] = False
    input.residue_mask[0, -1] = False
    points = torch.zeros((1, 2, 14, 3))
    available = torch.ones((1, 2, 14), dtype=torch.bool)
    available[0, -1] = False
    model = small_packer.model

    def evaluate():
        return model(input, atom14_coordinates=points, atom14_mask=available).mean

    expected = evaluate()
    input.sequence_tokens[0, -1] = 10**6
    input.context_atomic_numbers.fill_(10**6)
    input.context_coordinates.fill_(float("nan"))
    points[~available] = float("nan")
    points.requires_grad_()
    actual = evaluate()
    torch.testing.assert_close(actual, expected)
    gradient = torch.autograd.grad(actual.square().sum(), points)[0]
    assert torch.isfinite(gradient).all()
    assert not gradient[~available].any()


def test_inactive_sample_features(small_packer, peptide):
    input = small_packer.prepare(peptide("LYS", "LYS")).features
    input.residue_mask[0, -1] = False
    input.pack_mask[0, -1] = False

    def sample():
        return small_packer.model.sample(
            input,
            num_denoising_steps=1,
            num_torsion_samples=1,
            generator=torch.Generator().manual_seed(1016),
        )

    expected = sample()
    input.sequence_tokens[0, -1] = -1
    input.backbone_coordinates[0, -1] = float("nan")
    input.atom37_coordinates[0, -1] = float("nan")
    input.context_coordinates[0, -1] = float("nan")
    input.context_atomic_numbers[0, -1] = -1
    input.context_mask[0, -1] = True
    actual = sample()
    torch.testing.assert_close(actual.atom14_coordinates, expected.atom14_coordinates)
    assert torch.equal(actual.atom14_mask, expected.atom14_mask)
    assert input.sequence_tokens[0, -1] == -1


def test_active_token_range(small_packer, peptide):
    input = small_packer.prepare(peptide("LYS")).features
    input.sequence_tokens[0, 0] = -1
    with pytest.raises(InvalidRequestError):
        small_packer.model(
            input,
            atom14_coordinates=torch.zeros((1, 1, 14, 3)),
            atom14_mask=torch.ones((1, 1, 14), dtype=torch.bool),
        )


def test_unknown_packing_template(small_packer, peptide):
    input = small_packer.prepare(peptide("LYS")).features
    input.sequence_tokens[0, 0] = TOKEN_INDEX["X"]
    with pytest.raises(UnsupportedError):
        small_packer.model.sample(input, num_denoising_steps=1, num_torsion_samples=1)


@pytest.mark.parametrize("element", [-1, 120, float("nan"), 1.5])
class TestContextElements:
    @pytest.fixture
    def context_input(self, small_packer, peptide, element):
        input = small_packer.prepare(peptide("LYS")).features
        input.context_mask[..., 0] = True
        input.context_atomic_numbers = input.context_atomic_numbers.to(torch.float64)
        input.context_atomic_numbers[..., 0] = element
        return input

    @pytest.fixture
    def atom_state(self):
        return {
            "atom14_coordinates": torch.zeros((1, 1, 14, 3)),
            "atom14_mask": torch.ones((1, 1, 14), dtype=torch.bool),
        }

    def test_invalid_context(self, small_packer, context_input, atom_state):
        with pytest.raises(InvalidRequestError):
            small_packer.model(context_input, **atom_state)
