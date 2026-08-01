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

r"""Chunked reduction helpers for axial attention modules."""

from __future__ import annotations

from collections.abc import Callable

import torch


def _add_chunk(total: torch.Tensor, chunk: torch.Tensor) -> torch.Tensor:
    r"""Accumulate partial contractions in at least FP32 until the reduction is complete."""
    return total.to(torch.promote_types(total.dtype, torch.float32)) + chunk


def _apply_token_chunks(
    transform: Callable[[torch.Tensor], torch.Tensor], hidden: torch.Tensor, chunk_size: int
) -> torch.Tensor:
    r"""Apply a shape-preserving update independently along the token axis."""
    for start in range(0, hidden.shape[-2], chunk_size):
        columns = slice(start, start + chunk_size)
        chunk = transform(hidden[..., columns, :])
        if start == 0:
            output = chunk.new_empty(hidden.shape)
        output[..., columns, :] = chunk
    return output
