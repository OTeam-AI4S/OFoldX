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

r"""Training objectives for OInvFold."""

from __future__ import annotations

import torch
from danling.tensors import NestedTensor
from torch import Tensor, nn

from ...errors import RequestRef, fail
from ...functions import weighted_mean
from ..processing import model_log_probabilities
from ..targets import SequenceTarget
from .model import OInvFoldOutput


class OInvFoldLoss(nn.Module):
    r"""Average released polymer negative log likelihood over designable nodes."""

    def forward(self, output: OInvFoldOutput, target: SequenceTarget, *, mask: Tensor | None = None) -> Tensor:
        r"""
        Score aligned sequence targets within an optional task domain.

        Args:
            output: Predicted canonical-class logits.
            target: Aligned classes and their knownness mask.
            mask: Optional scoring domain, intersected with target knownness.

        Returns:
            Mean sequence loss over the selected rows.
        """
        logits = output.logits.values() if isinstance(output.logits, NestedTensor) else output.logits
        tokens = target.tokens.values() if isinstance(target.tokens, NestedTensor) else target.tokens
        selected = target.mask.values() if isinstance(target.mask, NestedTensor) else target.mask
        if mask is not None:
            score_mask = mask.values() if isinstance(mask, NestedTensor) else mask
            selected = selected & score_mask.bool()
        log_probabilities = model_log_probabilities(logits, selected, feature="OInvFold scored logits")
        num_classes = log_probabilities.shape[-1]
        safe_tokens = torch.where(selected, tokens, 0)
        in_range = ~selected | ((safe_tokens >= 0) & (safe_tokens < num_classes))
        gathered = log_probabilities.gather(-1, safe_tokens.clamp(0, num_classes - 1).unsqueeze(-1)).squeeze(-1)
        scorable = (in_range & (~selected | torch.isfinite(gathered))).all()
        if torch.compiler.is_compiling():
            torch._assert_async(scorable, "OInvFold scored classes must be classes the model predicts")
        elif not bool(scorable):
            fail("model_capacity", RequestRef("target", "a scored class the model does not predict"))
        return weighted_mean(-gathered.reshape(-1), selected.reshape(-1).to(gathered.dtype))
