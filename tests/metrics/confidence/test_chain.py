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

from __future__ import annotations

import torch

from ofoldx.metrics.confidence import confidence_tm_scores


class TestConfidenceTmScores:
    def test_pair_length_calibration(self) -> None:
        # The three complexes have 20, 12 and 10 tokens, versus 21 in the assembly.
        chains = torch.tensor([2] * 11 + [5] * 9 + [8])
        probabilities = torch.zeros(21, 21, 2, dtype=torch.float64)
        probabilities[..., 0] = 1
        _, iptm, _, _, pairs, _ = confidence_tm_scores(
            probabilities,
            token_has_frame=torch.ones_like(chains, dtype=torch.bool),
            token_chain=chains,
            atom_to_token=torch.arange(21),
            atom_is_polymer=torch.ones_like(chains, dtype=torch.bool),
            backend="eager",
        )

        def score(length: int) -> float:
            scale = 1.24 * (max(length, 19) - 15) ** (1 / 3) - 1.8
            return 1 / (1 + (8 / scale) ** 2)

        expected = probabilities.new_tensor(
            [[0, score(20), score(12)], [score(20), 0, score(10)], [score(12), score(10), 0]]
        )
        torch.testing.assert_close(iptm, probabilities.new_tensor(score(21)), rtol=1e-12, atol=1e-14)
        torch.testing.assert_close(pairs, expected, rtol=1e-12, atol=1e-14)
