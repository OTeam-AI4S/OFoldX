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

from types import SimpleNamespace

import torch

from ofoldx.models.confidence import confidence_summary


class TestConfidenceSummary:
    def test_masked_monomer(self) -> None:
        present = torch.tensor([[False, True]])
        inputs = SimpleNamespace(
            token_mask=present,
            atom_mask=present,
            frame_mask=present,
            chain_index=torch.tensor([[0, 1]]),
            atom_to_token=torch.tensor([[0, 1]]),
            atom_is_polymer=present,
        )
        logits = torch.tensor([[[[2.0, 1.0], [-1.0, 1.0]]]], dtype=torch.float64, requires_grad=True)
        output = SimpleNamespace(
            plddt_logits=logits,
            resolved_logits=logits,
            pae_logits=logits.new_zeros(1, 1, 2, 2, 2),
            pde_logits=logits.new_zeros(1, 1, 2, 2, 2),
            distogram_logits=logits.new_zeros(1, 2, 2, 4),
        )
        scores = confidence_summary(output, inputs, logits.new_zeros(1, 1, 2, 3), backend="eager")
        expected = 25 + 50 * (logits[0, :, 1:, 1] - logits[0, :, 1:, 0]).sigmoid()
        torch.testing.assert_close(scores["plddt"], expected)
        actual_grad = torch.autograd.grad(scores["plddt"].sum(), logits)[0]
        torch.testing.assert_close(actual_grad, torch.autograd.grad(expected.sum(), logits)[0])
        torch.testing.assert_close(scores["ranking_score"], 0.2 * scores["ptm"])
