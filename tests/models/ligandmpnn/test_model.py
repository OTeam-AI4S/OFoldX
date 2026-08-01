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

r"""Behavior of ofoldx.models.ligandmpnn.model."""

from __future__ import annotations

import pytest
import torch

from ofoldx.data.tokenization import TOKEN_INDEX
from ofoldx.errors import InvalidRequestError

RANKS = torch.arange(3).unsqueeze(0)


@pytest.fixture
def case(designer, peptide):
    features = designer.processor.prepare_input(peptide("ALA", "GLY", "LYS", ligands=("ACT",))).features
    features.residue_mask[0, -1] = False
    return designer.model, features


class TestLigandMpnnModel:
    def test_excludes_untrained_classes(self, case):
        model, features = case
        logits = model(features, decoding_ranks=RANKS).logits
        assert torch.isneginf(logits[..., TOKEN_INDEX["OTHER"]]).all()
        assert torch.isfinite(logits[..., TOKEN_INDEX["X"]]).all()

    def test_sampling_omits_unknown(self, case):
        model, features = case
        sampled = model.sample(features, num_samples=8, temperature=10.0, generator=torch.Generator().manual_seed(1016))
        assert (sampled.sequence_tokens[:, :2] != TOKEN_INDEX["X"]).all()

    @pytest.mark.parametrize("payload", [-1, 2**40])
    def test_validates_sequence_categories(self, case, payload):
        model, features = case
        expected = model(features, decoding_ranks=RANKS).logits[features.residue_mask]
        features.sequence_tokens[~features.residue_mask] = payload
        actual = model(features, decoding_ranks=RANKS).logits[features.residue_mask]
        torch.testing.assert_close(actual, expected)
        features.sequence_tokens[0, 0] = payload
        with pytest.raises(InvalidRequestError, match="sequence tokens"):
            model(features, decoding_ranks=RANKS)

    def test_ignores_unavailable_context(self, case):
        model, features = case
        expected = model(features, decoding_ranks=RANKS).logits
        values = features.context_coordinates.detach().clone()
        values[~features.context_mask] = float("nan")
        values.requires_grad_()
        features.context_coordinates = values
        actual = model(features, decoding_ranks=RANKS).logits
        torch.testing.assert_close(actual, expected)
        finite = torch.where(torch.isfinite(actual), actual, 0.0)
        gradient = torch.autograd.grad(finite.square().sum(), values)[0]
        assert torch.isfinite(gradient).all()
        assert not gradient[~features.context_mask].any()

    def test_refuses_invalid_element(self, case):
        model, features = case
        features.context_mask[0, 0, 0] = True
        features.context_atomic_numbers[0, 0, 0] = 120
        with pytest.raises(InvalidRequestError, match="element IDs"):
            model(features, decoding_ranks=RANKS, use_sidechain_context=True)
