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

r"""Behavior of ofoldx.models.mpnn_packer.model."""

from __future__ import annotations

import pytest
import torch

from ofoldx.data.tokenization import TOKEN_INDEX
from ofoldx.errors import InvalidRequestError, UnsupportedError


class TestMpnnPackerModel:
    def test_ignores_unavailable_coordinates(self, small_packer, peptide):
        features = small_packer.prepare(peptide("LYS", "LYS")).features
        features.context_mask[:] = False
        features.residue_mask[0, -1] = False
        points = torch.zeros((1, 2, 14, 3))
        available = torch.ones((1, 2, 14), dtype=torch.bool)
        available[0, -1] = False
        model = small_packer.model

        def evaluate():
            return model(features, atom14_coordinates=points, atom14_mask=available).mean

        expected = evaluate()
        features.sequence_tokens[0, -1] = 10**6
        features.context_atomic_numbers.fill_(10**6)
        features.context_coordinates.fill_(float("nan"))
        points[~available] = float("nan")
        points.requires_grad_()
        actual = evaluate()
        torch.testing.assert_close(actual, expected)
        gradient = torch.autograd.grad(actual.square().sum(), points)[0]
        assert torch.isfinite(gradient).all()
        assert not gradient[~available].any()

    def test_ignores_inactive_sample_features(self, small_packer, peptide):
        features = small_packer.prepare(peptide("LYS", "LYS")).features
        features.residue_mask[0, -1] = False
        features.pack_mask[0, -1] = False

        def sample():
            return small_packer.model.sample(
                features,
                num_denoising_steps=1,
                num_torsion_samples=1,
                generator=torch.Generator().manual_seed(1016),
            )

        expected = sample()
        features.sequence_tokens[0, -1] = -1
        features.backbone_coordinates[0, -1] = float("nan")
        features.atom37_coordinates[0, -1] = float("nan")
        features.context_coordinates[0, -1] = float("nan")
        features.context_atomic_numbers[0, -1] = -1
        features.context_mask[0, -1] = True
        actual = sample()
        torch.testing.assert_close(actual.atom14_coordinates, expected.atom14_coordinates)
        assert torch.equal(actual.atom14_mask, expected.atom14_mask)
        assert features.sequence_tokens[0, -1] == -1

    def test_validates_active_token_range(self, small_packer, peptide):
        features = small_packer.prepare(peptide("LYS")).features
        features.sequence_tokens[0, 0] = -1
        with pytest.raises(InvalidRequestError):
            small_packer.model(
                features,
                atom14_coordinates=torch.zeros((1, 1, 14, 3)),
                atom14_mask=torch.ones((1, 1, 14), dtype=torch.bool),
            )

    def test_refuses_unknown_packing_template(self, small_packer, peptide):
        features = small_packer.prepare(peptide("LYS")).features
        features.sequence_tokens[0, 0] = TOKEN_INDEX["X"]
        with pytest.raises(UnsupportedError):
            small_packer.model.sample(features, num_denoising_steps=1, num_torsion_samples=1)

    @pytest.mark.parametrize("element", [-1, 120, float("nan"), 1.5])
    def test_refuses_invalid_context_element(self, small_packer, peptide, element):
        features = small_packer.prepare(peptide("LYS")).features
        features.context_mask[..., 0] = True
        features.context_atomic_numbers = features.context_atomic_numbers.to(torch.float64)
        features.context_atomic_numbers[..., 0] = element
        with pytest.raises(InvalidRequestError):
            small_packer.model(
                features,
                atom14_coordinates=torch.zeros((1, 1, 14, 3)),
                atom14_mask=torch.ones((1, 1, 14), dtype=torch.bool),
            )
