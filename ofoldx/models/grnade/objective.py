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

r"""Training objectives for gRNAde."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from ...data.tokenization import STANDARD_RNA_TOKEN_IDS
from ...functions.losses.cross_entropy import cross_entropy
from ..targets import SequenceTarget
from .model import GrnadeOutput


class GrnadeLoss(nn.Module):
    r"""
    Cross entropy over designable residues with a standard RNA identity. Label smoothing is distributed
    over the four standard RNA nucleotides.

    Args:
        label_smoothing: Uniform label-smoothing mass distributed over the predicted classes.
        backend: Operator provider.
    """

    def __init__(self, *, label_smoothing: float = 0.05, backend: str = "auto") -> None:
        super().__init__()
        self.label_smoothing = label_smoothing
        self.backend = backend

    def forward(self, output: GrnadeOutput, target: SequenceTarget, *, mask: Tensor | None = None) -> Tensor:
        r"""
        Score aligned sequence targets within an optional task domain.

        Args:
            output: Predicted canonical-class logits.
            target: Aligned classes and their knownness mask.
            mask: Optional scoring domain, intersected with target knownness.

        Returns:
            Mean sequence loss over the selected rows.
        """
        classes = torch.tensor(STANDARD_RNA_TOKEN_IDS, device=target.tokens.device)
        matches = target.tokens.unsqueeze(-1) == classes
        known_design = target.mask & matches.any(dim=-1)
        if mask is not None:
            known_design = known_design & mask.bool()
        return cross_entropy(
            output.logits[known_design][:, classes],
            matches[known_design].long().argmax(dim=-1),
            label_smoothing=self.label_smoothing,
            backend=self.backend,
        ).mean()
