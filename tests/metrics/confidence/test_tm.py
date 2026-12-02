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

r"""Behavior of ofoldx.metrics.confidence.tm."""

from __future__ import annotations

import pytest
import torch

from ofoldx.metrics.confidence import (
    chain_pair_ipsae,
    chain_pair_mean_tm_scores,
    chain_pair_tm_scores,
    directional_ipsae,
    mean_partner_tm_scores,
    predicted_tm_score,
    tm_length_scale,
    tm_weight_from_pae,
)


class TestPredictedTm:
    def test_length_scale_floor(self) -> None:
        assert tm_length_scale(10) == tm_length_scale(19)
        assert tm_length_scale(100) > tm_length_scale(20)

    def test_pae_and_frame_selection(self) -> None:
        pae_logits = torch.zeros((2, 2, 4))
        centers = torch.tensor([0.5, 1.5, 2.5, 3.5])
        weights = tm_weight_from_pae(pae_logits, 50, bin_centers=centers)
        score = predicted_tm_score(weights)
        assert 0.0 < score.item() < 1.0

    def test_chain_pair_reductions(self) -> None:
        tm_terms = torch.tensor(
            [
                [0.9, 0.8, 0.4, 0.4],
                [0.8, 0.9, 0.6, 0.6],
                [0.5, 0.5, 0.9, 0.8],
                [0.5, 0.5, 0.8, 0.9],
            ]
        )
        chains = torch.tensor([0, 0, 1, 1])
        best = chain_pair_tm_scores(tm_terms, chains, (0, 1))
        mean = chain_pair_mean_tm_scores(tm_terms, chains, (0, 1))
        assert best[0, 1].item() == pytest.approx(0.6)
        assert mean[0, 1].item() == pytest.approx(0.5)
        assert mean_partner_tm_scores(best).tolist() == pytest.approx([0.6, 0.5])

    def test_ipsae(self) -> None:
        pae = torch.tensor([[0.0, 1.0, 15.0], [1.0, 0.0, 3.0], [15.0, 3.0, 0.0]])
        chains = torch.tensor([0, 1, 1])
        valid = torch.ones(3, dtype=torch.bool)
        cutoff = 15.0
        matrix = chain_pair_ipsae(pae, chains, (0, 1), frame_mask=valid, token_mask=valid, cutoff=cutoff)
        score = directional_ipsae(
            pae,
            source_mask=chains == 0,
            target_mask=chains == 1,
            frame_mask=valid,
            token_mask=valid,
            cutoff=cutoff,
        )
        # Only the 1 Å error is below the cutoff. Its weight at d0=1 is 1/2.
        torch.testing.assert_close(score, torch.tensor(0.5))
        torch.testing.assert_close(matrix[0, 1], score)
