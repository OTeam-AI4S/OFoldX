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

r"""Evoformer blocks and stacks for joint MSA/pair refinement."""

from __future__ import annotations

import math
import operator

import torch
from torch import Tensor

from .msa import resolve_msa_row_chunk


def resolve_evoformer_msa_chunks(
    msa: Tensor,
    *,
    explicit_chunk: int | None,
    cell_budget: int | None,
    training: bool,
) -> tuple[int | None, int | None, int | None]:
    if explicit_chunk is not None:
        explicit_chunk = operator.index(explicit_chunk)
        if explicit_chunk <= 0:
            raise ValueError("chunk_size must be positive")
        num_tokens = max(1, msa.shape[-2]) if msa.ndim >= 2 else 1
        return explicit_chunk, explicit_chunk, explicit_chunk * num_tokens
    if training or cell_budget is None:
        return None, None, None
    row_chunk = resolve_msa_row_chunk(msa, cell_budget)
    col_chunk: int | None = None
    if (
        not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and type(msa) is Tensor
        and msa.ndim >= 3
        and cell_budget > 0
    ):
        num_rows, num_cols = msa.shape[-3], msa.shape[-2]
        if num_cols > 1 and num_rows > 0:
            batch_elems = max(1, math.prod(msa.shape[:-3]))
            candidate = max(1, cell_budget // (batch_elems * num_rows))
            if candidate < num_cols:
                col_chunk = candidate
    return row_chunk, col_chunk, None
