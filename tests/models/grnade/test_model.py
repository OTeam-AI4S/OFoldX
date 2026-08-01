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

r"""Behavior of ofoldx.models.grnade.model."""

from __future__ import annotations

import pytest
import torch

from ofoldx.data.tokenization import TOKEN_INDEX
from ofoldx.models.grnade import GrnadeProcessor
from ofoldx.models.training import collate


@pytest.fixture
def case(rna, make_model):
    source = rna(2)
    features = GrnadeProcessor(dtype=torch.float64).prepare_input((source, source)).features
    return make_model(features.edge_scalar_features.shape[-1]), features


class TestGrnadeModel:
    def test_ignores_unavailable_conformation(self, case):
        model, features = case
        features.conformation_mask = features.conformation_mask.clone()
        features.conformation_mask[:, -1] = False
        expected = model(features).logits
        for field in ("node_scalar_features", "node_vector_features", "edge_scalar_features", "edge_vector_features"):
            values = getattr(features, field).clone()
            values[:, -1] = float("nan")
            setattr(features, field, values)
        features.node_scalar_features.requires_grad_()
        actual = model(features).logits
        torch.testing.assert_close(actual, expected)
        finite = torch.where(torch.isfinite(actual), actual, 0.0)
        gradient = torch.autograd.grad(finite.square().sum(), features.node_scalar_features)[0]
        assert torch.isfinite(gradient).all()
        assert not gradient[:, -1].any()

    def test_excludes_untrained_classes(self, case):
        model, features = case
        logits = model(features).logits
        assert torch.isneginf(logits[..., TOKEN_INDEX["DNA_A"]]).all()
        assert torch.isfinite(logits[..., TOKEN_INDEX["RNA_U"]]).all()

    def test_preserves_fixed_identities(self, case):
        model, features = case
        features.design_mask = torch.tensor([False, True])
        sampled = model.sample(features, num_samples=4, generator=torch.Generator().manual_seed(1016)).sequence_tokens
        assert (sampled[:, 0] == TOKEN_INDEX["RNA_A"]).all()

    @pytest.mark.parametrize("use_coordinates", [False, True])
    def test_sample_matches_forward(self, rna, make_model, use_coordinates):
        structure = rna(4)
        processor = GrnadeProcessor(dtype=torch.float64)
        features = processor.prepare_input(
            structure, secondary_structure="(..)", use_coordinates=use_coordinates
        ).features
        unpaired = processor.prepare_input(structure, use_coordinates=use_coordinates).features
        model = make_model(features.edge_scalar_features.shape[-1])
        sampled = model.sample(features, num_samples=1, temperature=0.5, generator=torch.Generator().manual_seed(1016))
        teacher_input = features.clone()
        teacher_input.sequence_tokens = sampled.sequence_tokens[0]
        unpaired.sequence_tokens = sampled.sequence_tokens[0]
        with torch.no_grad():
            teacher_logits = model(teacher_input).logits
            unpaired_logits = model(unpaired).logits
        torch.testing.assert_close(sampled.logits[0], teacher_logits)
        assert not torch.equal(unpaired_logits, teacher_logits)

    def test_evaluates_packed_batch(self, rna, make_model):
        processor = GrnadeProcessor(dtype=torch.float64)
        inputs = [processor.prepare_input(structure).features for structure in (rna(2), rna(3))]
        model = make_model(inputs[0].edge_scalar_features.shape[-1]).eval()
        batch = collate(inputs, packed=True)
        with torch.no_grad():
            separate = torch.cat([model(item).logits for item in inputs])
            torch.testing.assert_close(model(batch).logits, separate)
        model.train()
        logits = model(batch).logits[:, TOKEN_INDEX["RNA_A"]]
        logits.sum().backward()
        assert all(
            torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None
        )
