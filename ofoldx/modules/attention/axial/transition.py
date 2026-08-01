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

r"""Pre-normalized axial feed-forward transition."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from torch import nn

from ....functions.backend import resolve_config_backend
from ...normalization import LayerNorm
from ._chunks import _apply_token_chunks


class AxialTransition(nn.Module):
    r"""Return the pre-normalized feed-forward update without the outer residual."""

    def __init__(self, hidden_size: int, expansion: int, dropout: float = 0.1, *, backend: str = "auto") -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.input_norm = LayerNorm(hidden_size, backend=backend)
        self.input_projection = nn.Linear(hidden_size, hidden_size * expansion)
        self.dropout = nn.Dropout(dropout)
        self.output_projection = nn.Linear(hidden_size * expansion, hidden_size)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_normal_(self.input_projection.weight, nonlinearity="relu")
        nn.init.zeros_(self.input_projection.bias)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def forward(self, hidden: torch.Tensor, chunk_size: int = 0) -> torch.Tensor:
        if not isinstance(hidden, NestedTensor) and not self.training and 0 < chunk_size < hidden.shape[-2]:
            return _apply_token_chunks(self._transition, hidden, chunk_size)
        return self._transition(hidden)

    def _transition(self, hidden: torch.Tensor) -> torch.Tensor:
        hidden = self.input_norm(hidden)
        return self.output_projection(self.dropout(F.relu(self.input_projection(hidden))))
