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

r"""Behavior of ofoldx.metrics.correspondence.contact_scores."""

from __future__ import annotations

import pytest
import torch

from ofoldx.metrics.correspondence import build_chain_contact_scores, qs_contact_weights
from ofoldx.metrics.correspondence.contact_scores import qs_terms


class TestContactScores:
    def test_qs_weights_and_terms(self) -> None:
        weights = qs_contact_weights(torch.tensor([4.0, 13.0]))
        assert weights[0].item() == pytest.approx(1.0)
        assert weights[1].item() == 0.0
        dist = torch.tensor([[4.0]])
        matched, total = qs_terms(dist, dist)
        assert matched.item() == pytest.approx(total.item())

    def test_chain_contact_ranking(self) -> None:
        ref_a = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        ref_b = torch.tensor([[0.0, 4.0, 0.0], [1.0, 4.0, 0.0]])
        models_a = torch.stack((torch.stack((ref_a, ref_b)),))
        models_b = torch.stack((torch.stack((ref_a, ref_b)),))
        scorer = build_chain_contact_scores([models_a, models_b], [ref_a, ref_b], nucleic=False)
        scores = scorer(torch.tensor([[[0, 1], [0, 0]]]))
        assert scores[0, 0].item() > scores[0, 1].item()

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
    def test_chain_contact_dtype_preservation(self, dtype: torch.dtype) -> None:
        ref_a = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=dtype)
        ref_b = torch.tensor([[0.0, 4.0, 0.0], [1.0, 4.0, 0.0]], dtype=dtype)
        models_a = torch.stack((torch.stack((ref_a, ref_b)),))
        models_b = torch.stack((torch.stack((ref_a, ref_b)),))
        scorer = build_chain_contact_scores([models_a, models_b], [ref_a, ref_b], nucleic=False)
        scores = scorer(torch.tensor([[[0, 1], [0, 0]]]))
        assert scores.dtype == dtype
        assert scores[0, 0].item() > scores[0, 1].item()
