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

r"""AlphaFold 2 training objectives."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn

from ...data.tokenization import TOKENS
from ...functions.losses.cross_entropy import cross_entropy
from ..processing import project_model_categories


class AlphaFold2MaskedMsaLoss(nn.Module):
    r"""
    Score the released masked-MSA reconstruction head.

    AlphaFold 2 averages the token cross entropy within each example over the
    BERT mask, then averages the examples. The realized labels and mask belong to
    the output because MSA corruption is sampled inside the Model.
    """

    def __init__(self, *, backend: str = "auto") -> None:
        super().__init__()
        self.backend = backend

    def forward(self, output: Any, target: Any) -> Tensor:
        del target
        logits = output.masked_msa_logits
        mask = output.bert_mask
        active = mask != 0
        tokens = project_model_categories(
            output.true_msa, active, num_classes=len(TOKENS), feature="AlphaFold2 MSA labels"
        )
        supported = ~logits.gather(-1, tokens.unsqueeze(-1)).squeeze(-1).isneginf()
        scored = active & supported
        logits = torch.where(scored[..., None], logits, 0.0)
        per_token = cross_entropy(logits, tokens, backend=self.backend)
        per_token = torch.where(scored, per_token, 0.0)
        dtype = torch.promote_types(per_token.dtype, mask.dtype)
        mask = mask.to(torch.promote_types(dtype, torch.float32))
        scope = mask.sum(dim=(-2, -1))
        denominator = torch.where(scope > 0, scope + 1e-8, 1.0)
        per_example = (per_token * mask).sum(dim=(-2, -1)) / denominator
        return per_example.mean().to(dtype)
