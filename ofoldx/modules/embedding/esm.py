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

from typing import cast

import torch
from chanfig import Config
from danling.tensors import NestedTensor
from multimolecule import Esm2Config, Esm2Model
from torch import Tensor

from ...data.tokenization import TOKEN_INDEX, TOKENS


def build_esm2_encoder(config: Config) -> Esm2Model:
    r"""Build a frozen MultiMolecule ESM2 encoder on the canonical token axis."""
    encoder = Esm2Model(
        Esm2Config(
            vocab_size=len(TOKENS),
            hidden_size=config.hidden_size,
            num_hidden_layers=config.num_layers,
            num_attention_heads=config.num_attention_heads,
            intermediate_size=config.intermediate_size,
            max_position_embeddings=config.max_position_embeddings,
            rope_theta=config.rope_theta,
            layer_norm_eps=config.layer_norm_eps,
            hidden_dropout=config.hidden_dropout,
            attention_dropout=config.attention_dropout,
            pad_token_id=TOKEN_INDEX["<pad>"],
            mask_token_id=TOKEN_INDEX["<mask>"],
            bos_token_id=TOKEN_INDEX["<cls>"],
            eos_token_id=TOKEN_INDEX["<eos>"],
            unk_token_id=TOKEN_INDEX["<unk>"],
            null_token_id=TOKEN_INDEX["<null>"],
            token_dropout=config.token_dropout,
        ),
        add_pooling_layer=False,
    )
    return encoder.requires_grad_(False)


def esm_token_embedding(encoder: Esm2Model, tokens: Tensor, mask: Tensor, residue: Tensor, available: Tensor) -> Tensor:
    r"""Encode distinct ESM sequences and gather residues indexed within each sample's own row width."""
    rows = tokens.flatten(0, 1)
    if rows.shape[0] == 0:
        if isinstance(residue, NestedTensor):
            zeros = torch.zeros(
                residue.values().numel(), encoder.config.hidden_size, device=tokens.device, dtype=encoder.dtype
            )
            return residue.packed_with_static_tail(zeros)
        return torch.zeros(*residue.shape, encoder.config.hidden_size, device=tokens.device, dtype=encoder.dtype)

    hidden = encoder(rows, attention_mask=mask.flatten(0, 1), return_dict=True).last_hidden_state
    if isinstance(tokens, NestedTensor):
        # Each processor flattened its own rectangular ESM table before batch collation.
        indices = cast(NestedTensor, residue)
        starts = tokens.packed_offsets(device=tokens.device)[indices.packed_batch_indices()]
        valid = available.values()
        positions = torch.where(valid, starts + indices.values(), 0)
        embedding = hidden.values()[positions]
        return indices.packed_with_static_tail(embedding.masked_fill(~valid[:, None], 0))

    hidden = hidden.reshape(tokens.shape[0], -1, hidden.shape[-1])
    embedding = hidden.gather(1, residue.unsqueeze(-1).expand(*residue.shape, hidden.shape[-1]))
    return embedding.masked_fill(~available.unsqueeze(-1), 0)
