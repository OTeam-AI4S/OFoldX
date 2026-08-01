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

r"""Behavior of ofoldx.models.membranempnn.model."""

from __future__ import annotations

import pytest
import torch
from danling.tensors import NestedTensor

from ofoldx.data.molecular import ComponentRef
from ofoldx.data.tokenization import TOKEN_INDEX
from ofoldx.errors import InvalidRequestError
from ofoldx.models.conditions import TiedResidueIdentities
from ofoldx.models.membranempnn import (
    MembraneMpnnConfig,
    MembraneMpnnModel,
    MembraneMpnnProcessor,
    MembraneMpnnProcessorConfig,
)
from ofoldx.models.training import collate

RANKS = torch.arange(3).unsqueeze(0)


@pytest.fixture
def case(designer, peptide):
    features = designer.processor.prepare_input(peptide("ALA", "GLY", "LYS"), membrane_labels=1).features
    features.residue_mask[0, -1] = False
    return designer.model, features


@pytest.fixture(
    params=[
        "cpu",
        pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
    ]
)
def ragged_case(peptide, request):
    device = request.param
    processor = MembraneMpnnProcessor(MembraneMpnnProcessorConfig(label_mode="global"), device=device)
    inputs = [
        processor.prepare_input(peptide("ALA", "GLY"), membrane_labels=0).features,
        processor.prepare_input(peptide("ALA", "GLY", "LYS"), membrane_labels=1).features,
    ]
    config = MembraneMpnnConfig(
        label_mode="global", hidden_size=8, num_encoder_blocks=1, num_decoder_blocks=1, num_neighbors=2
    )
    model = MembraneMpnnModel(config).to(device).eval().set_backend("eager")
    return model, collate(inputs)


class TestMembraneMpnnModel:
    @pytest.mark.parametrize("payload", [-1, 2**40])
    def test_validates_membrane_categories(self, case, payload):
        model, features = case
        expected = model(features, decoding_ranks=RANKS).logits[features.residue_mask]
        features.membrane_labels[~features.residue_mask] = payload
        actual = model(features, decoding_ranks=RANKS).logits[features.residue_mask]
        torch.testing.assert_close(actual, expected)
        features.membrane_labels[0, 0] = payload
        with pytest.raises(InvalidRequestError, match="membrane labels"):
            model(features, decoding_ranks=RANKS)

    def test_requires_membrane_labels(self, case):
        model, features = case
        features.membrane_labels = None
        with pytest.raises(InvalidRequestError, match="membrane_labels"):
            model(features, decoding_ranks=RANKS)

    @pytest.mark.parametrize("weight", [0.0, -1.0])
    def test_handles_degenerate_tied_weight(self, designer, peptide, weight):
        pair = (ComponentRef("A", 0), ComponentRef("A", 1))
        features = designer.processor.prepare_input(
            peptide("ALA", "GLY"), conditions=(TiedResidueIdentities((pair,)),), tied_weights={pair[0]: weight}
        ).features
        output = designer.model.sample(features, decoding_ranks=torch.zeros(1, 2, dtype=torch.long))
        assert torch.isfinite(output.sampling_probabilities).all()

    def test_requires_uniform_global_labels(self, case):
        model, features = case
        model.config.label_mode = "global"
        model(features, decoding_ranks=RANKS)
        features.membrane_labels[0, 0] = 2
        with pytest.raises(InvalidRequestError, match="membrane labels"):
            model(features, decoding_ranks=RANKS)
        features.membrane_labels[0, 0] = 0
        with pytest.raises(InvalidRequestError, match="global labels must be uniform"):
            model(features, decoding_ranks=RANKS)

    def test_evaluates_ragged_batch(self, ragged_case):
        model, batch = ragged_case
        with torch.inference_mode():
            output = model(batch, decoding_ranks=batch.tied_group_ids)
        rows = output.logits.unbind()
        assert tuple(value.shape[0] for value in rows) == (2, 3)
        assert all(torch.isfinite(value[:, TOKEN_INDEX["A"]]).all() for value in rows)

    def test_refuses_nonuniform_ragged_labels(self, ragged_case):
        model, batch = ragged_case
        labels = [torch.tensor(values, device=batch.sequence_tokens.device) for values in ((0, 0), (1, 0, 1))]
        batch.membrane_labels = NestedTensor(labels, ragged_dims=(0,))
        with pytest.raises(InvalidRequestError, match="global labels must be uniform"):
            model(batch, decoding_ranks=batch.tied_group_ids)
