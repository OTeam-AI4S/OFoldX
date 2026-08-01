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

r"""ESM embeddings aligned to model tokens."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from danling.tensors import NestedTensor
from torch import Tensor

if TYPE_CHECKING:
    from transformers import EsmModel


def esm_token_embedding(encoder: EsmModel, tokens: Tensor, mask: Tensor, residue: Tensor, available: Tensor) -> Tensor:
    r"""Encode distinct ESM sequences and gather residues indexed within each sample's own row width."""
    rows = tokens.flatten(0, 1)
    if rows.shape[0] == 0:
        if isinstance(residue, NestedTensor):
            zeros = torch.zeros(
                residue.values().numel(), encoder.config.hidden_size, device=tokens.device, dtype=encoder.dtype
            )
            return residue.packed_with_static_tail(zeros)
        return torch.zeros(*residue.shape, encoder.config.hidden_size, device=tokens.device, dtype=encoder.dtype)

    row_mask = mask.flatten(0, 1)
    if isinstance(tokens, NestedTensor):
        # Flatten only real rows. Each processor indexed residues before batch padding.
        nested_rows = cast(NestedTensor, rows)
        nested_row_mask = cast(NestedTensor, row_mask)
        nested_residue = cast(NestedTensor, residue)
        hidden = encoder(nested_rows.tensor, attention_mask=nested_row_mask.tensor, return_dict=True).last_hidden_state
        batch = nested_residue.packed_batch_indices()
        width = tokens.element_sizes(device=tokens.device)[:, 1].clamp_min(1)[batch]
        start = tokens.ragged_level_offsets(0, device=tokens.device)[batch]
        valid = available.values()
        index = nested_residue.values()
        row = torch.where(valid, start + index // width, 0)
        embedding = hidden[row, index % width]
        return nested_residue.packed_with_static_tail(embedding.masked_fill(~valid[:, None], 0))

    hidden = encoder(rows, attention_mask=row_mask, return_dict=True).last_hidden_state
    hidden = hidden.reshape(tokens.shape[0], -1, hidden.shape[-1])
    embedding = hidden.gather(1, residue.unsqueeze(-1).expand(*residue.shape, hidden.shape[-1]))
    return embedding.masked_fill(~available.unsqueeze(-1), 0)
