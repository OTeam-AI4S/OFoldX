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

r"""Behavior of ofoldx.metrics.confidence.categorical."""

from __future__ import annotations

import math

import pytest
import torch

from ofoldx.metrics.confidence import (
    categorical_entropy_from_logits,
    categorical_mean,
    categorical_probability_below,
    interface_confidence_weights,
    minimum_confidence_error,
    plddt_from_logits,
    resolved_probability_from_logits,
)


class TestCategoricalReductions:
    def test_plddt_and_mean(self) -> None:
        peaked = torch.tensor([[-100.0, -100.0, 100.0, -100.0]])
        assert categorical_mean(peaked, start=0.0, end=4.0).item() == pytest.approx(2.5)
        assert plddt_from_logits(torch.zeros((3, 50))).mean().item() == pytest.approx(50.0)
        assert plddt_from_logits(torch.zeros((1, 50), dtype=torch.bfloat16)).item() == pytest.approx(50.0)

    def test_entropy_and_masked_bins(self) -> None:
        logits = torch.tensor([[0.0, 0.0, -torch.inf]])
        assert categorical_entropy_from_logits(logits).item() == pytest.approx(math.log(2.0))
        assert math.isnan(categorical_entropy_from_logits(torch.full((1, 2), -torch.inf)).item())

    def test_cutoff_and_resolved(self) -> None:
        bins = torch.tensor([2.0, 3.0], dtype=torch.bfloat16)
        logits = torch.zeros_like(bins)
        assert categorical_probability_below(logits, bins, 2.0).item() == 0.0
        assert categorical_probability_below(logits, bins, 2.5).item() == 0.5
        assert resolved_probability_from_logits(torch.tensor([0.0, 0.0])).item() == pytest.approx(0.5)

    def test_interface_weights(self) -> None:
        distances = torch.tensor([[0, 4, 12], [4, 0, 12], [12, 12, 0]], dtype=torch.float16)
        weights = interface_confidence_weights(
            distances,
            chain_index=torch.tensor([0, 1, 2]),
            is_ligand=torch.tensor([False, True, False]),
            valid=torch.tensor([True, True, True]),
            cutoff=12.0,
        )
        assert weights.tolist() == [1.0, 2.0, 0.0]

    def test_minimum_error(self) -> None:
        distances = torch.tensor([[0.0, 4.0], [4.0, 0.0]])
        mask = torch.tensor([[False, True], [True, False]])
        assert minimum_confidence_error(distances, mask).item() == pytest.approx(4.0)
        with pytest.raises(ValueError, match="appears more than once"):
            minimum_confidence_error(distances, mask, dim=(-1, 1))
