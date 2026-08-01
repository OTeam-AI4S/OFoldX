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

r"""Behavior of ofoldx.models.proteinmpnn.model."""

from __future__ import annotations

import pytest
import torch

from ofoldx.data.molecular import ComponentRef
from ofoldx.data.tokenization import TOKEN_INDEX
from ofoldx.errors import InvalidRequestError
from ofoldx.models.conditions import TiedResidueIdentities
from ofoldx.models.proteinmpnn import (
    ProteinMpnnConfig,
    ProteinMpnnModel,
    ProteinMpnnProcessor,
    ProteinMpnnSequenceModel,
)

from .conftest import SMALL

RANKS = torch.arange(3).unsqueeze(0)


@pytest.fixture(params=[False, True], ids=["backbone", "alpha-carbon"])
def model(request) -> ProteinMpnnModel:
    torch.manual_seed(1016)
    return ProteinMpnnModel(ProteinMpnnConfig({**SMALL, "num_neighbors": 3, "ca_only": request.param})).eval()


@pytest.fixture
def coordinate_case(model, peptide):
    processor = ProteinMpnnProcessor.from_model(model)
    features = processor.prepare_input(peptide("ALA", "GLY", "LYS")).features
    features.residue_mask[0, -1] = False
    return model, features


class TestProteinMpnnModel:
    @torch.inference_mode()
    def test_honours_tied_ranks(self, model, peptide):
        processor = ProteinMpnnProcessor.from_model(model)
        tie = TiedResidueIdentities(((ComponentRef("A", 0), ComponentRef("A", 1)),))
        features = processor.prepare_input(peptide("ALA", "ALA", "GLY"), conditions=(tie,)).features
        ranks = torch.tensor([[-7, -7, 9]])

        torch.testing.assert_close(model(features, decoding_ranks=ranks).decoding_ranks, ranks)
        with pytest.raises(AssertionError, match="equal decoding ranks"):
            model(features, decoding_ranks=torch.tensor([[-7, -6, 9]]))

    def test_ignores_unavailable_backbone(self, coordinate_case):
        model, features = coordinate_case
        expected = model(features, decoding_ranks=RANKS).logits
        values = features.backbone_coordinates.detach().clone()
        values[0, -1] = float("nan")
        values.requires_grad_()
        features.backbone_coordinates = values
        actual = model(features, decoding_ranks=RANKS).logits
        torch.testing.assert_close(actual, expected)
        finite = torch.where(torch.isfinite(actual), actual, 0.0)
        gradient = torch.autograd.grad(finite.square().sum(), values)[0]
        assert torch.isfinite(gradient).all()
        assert not gradient[0, -1].any()

    def test_excludes_untrained_classes(self, coordinate_case):
        model, features = coordinate_case
        logits = model(features, decoding_ranks=RANKS).logits
        assert torch.isneginf(logits[..., TOKEN_INDEX["OTHER"]]).all()
        assert torch.isfinite(logits[..., TOKEN_INDEX["A"]]).all()

    @pytest.mark.parametrize("payload", [-1, 2**40])
    def test_validates_sequence_categories(self, coordinate_case, payload):
        model, features = coordinate_case
        expected = model(features, decoding_ranks=RANKS).logits[features.residue_mask]
        features.sequence_tokens[~features.residue_mask] = payload
        actual = model(features, decoding_ranks=RANKS).logits[features.residue_mask]
        torch.testing.assert_close(actual, expected)
        features.sequence_tokens[0, 0] = payload
        with pytest.raises(InvalidRequestError, match="sequence tokens"):
            model(features, decoding_ranks=RANKS)

    def test_samples_valid_tokens(self, coordinate_case):
        model, features = coordinate_case
        sampled = model.sample(features, num_samples=2, generator=torch.Generator().manual_seed(1016))
        assert sampled.sequence_tokens.shape == (2, 3)
        assert model.trained_classes[sampled.sequence_tokens[:, :2]].all()
        assert torch.isfinite(sampled.sampling_probabilities).all()


class TestProteinMpnnSequenceModel:
    def test_scores_and_samples(self, peptide):
        model = ProteinMpnnSequenceModel(ProteinMpnnConfig(SMALL)).eval()
        features = ProteinMpnnProcessor.from_model(model).prepare_input(peptide("ALA", "GLY")).features
        ranks = torch.arange(2).unsqueeze(0)
        with torch.inference_mode():
            output = model(features, decoding_ranks=ranks)
            conditional = model.conditional_probabilities(
                features, num_decoding_orders=2, generator=torch.Generator().manual_seed(1016)
            )
        sampled = model.sample(features, num_samples=2, generator=torch.Generator().manual_seed(1016))
        assert torch.isfinite(output.logits[..., TOKEN_INDEX["A"]]).all()
        assert conditional.logits.shape[:2] == (2, 2)
        assert sampled.sequence_tokens.shape == (2, 2)
