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

"""Behavior of ofoldx.models.membranempnn.model."""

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
from ofoldx.training import collate

RANKS = torch.arange(3).unsqueeze(0)


@pytest.fixture
def case(designer, peptide):
    input = designer.processor.prepare_input(peptide("ALA", "GLY", "LYS"), membrane_labels=1).features
    input.residue_mask[0, -1] = False
    return designer.model, input


@pytest.mark.parametrize("payload", [-1, 2**40])
def test_membrane_categories(case, payload):
    model, input = case
    expected = model(input, decoding_ranks=RANKS).logits[input.residue_mask]
    input.membrane_labels[~input.residue_mask] = payload
    actual = model(input, decoding_ranks=RANKS).logits[input.residue_mask]
    torch.testing.assert_close(actual, expected)
    input.membrane_labels[0, 0] = payload
    with pytest.raises(InvalidRequestError, match="membrane labels"):
        model(input, decoding_ranks=RANKS)


def test_labels_required(case):
    model, input = case
    input.membrane_labels = None
    with pytest.raises(InvalidRequestError, match="membrane_labels"):
        model(input, decoding_ranks=RANKS)


@pytest.mark.parametrize("weight", [0.0, -1.0])
def test_degenerate_tied_weight(designer, peptide, weight):
    pair = (ComponentRef("A", 0), ComponentRef("A", 1))
    input = designer.processor.prepare_input(
        peptide("ALA", "GLY"), conditions=(TiedResidueIdentities((pair,)),), tied_weights={pair[0]: weight}
    ).features
    output = designer.model.sample(input, decoding_ranks=torch.zeros(1, 2, dtype=torch.long))
    assert torch.isfinite(output.sampling_probabilities).all()


def test_global_labels_uniform(case):
    model, input = case
    model.config.label_mode = "global"
    model(input, decoding_ranks=RANKS)
    input.membrane_labels[0, 0] = 2
    with pytest.raises(InvalidRequestError, match="membrane labels"):
        model(input, decoding_ranks=RANKS)
    input.membrane_labels[0, 0] = 0
    with pytest.raises(InvalidRequestError, match="global labels must be uniform"):
        model(input, decoding_ranks=RANKS)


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


def test_ragged_labels(ragged_case):
    model, batch = ragged_case
    with torch.inference_mode():
        output = model(batch, decoding_ranks=batch.tied_group_ids)
    rows = output.logits.unbind()
    assert tuple(value.shape[0] for value in rows) == (2, 3)
    assert all(torch.isfinite(value[:, TOKEN_INDEX["A"]]).all() for value in rows)


def test_ragged_nonuniform_labels(ragged_case):
    model, batch = ragged_case
    labels = [torch.tensor(values, device=batch.sequence_tokens.device) for values in ((0, 0), (1, 0, 1))]
    batch.membrane_labels = NestedTensor(labels, ragged_dims=(0,))
    with pytest.raises(InvalidRequestError, match="global labels must be uniform"):
        model(batch, decoding_ranks=batch.tied_group_ids)
