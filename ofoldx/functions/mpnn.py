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

r"""MPNN decoding masks and graph features."""

from __future__ import annotations

import torch
from torch import Tensor

from .graph import gather_nodes


def cat_neighbors_nodes(node_states: Tensor, neighbor_states: Tensor, neighbor_indices: Tensor) -> Tensor:
    r"""
    Append the gathered neighbour-node states to an aligned edge context.

    Args:
        node_states: Node states `[B, L, H]`.
        neighbor_states: Edge states aligned to ``neighbor_indices``, `[B, L, K, C]`.
        neighbor_indices: Neighbour indices `[B, L, K]`.

    Returns:
        The edge context `[B, L, K, C + H]`.
    """
    return torch.cat((neighbor_states, gather_nodes(node_states, neighbor_indices)), dim=-1)


def validate_decoding_ranks(
    decoding_ranks: Tensor,
    tied_group_ids: Tensor,
) -> None:
    r"""Assert the exact explicit-rank tensor and its causal-unit identity."""
    if decoding_ranks.shape != tied_group_ids.shape:
        raise ValueError("decoding_ranks has the wrong exact shape")
    if decoding_ranks.dtype != torch.long:
        raise TypeError("decoding_ranks must have dtype torch.long")

    group_order = torch.argsort(tied_group_ids, dim=1)
    groups_by_group = torch.gather(tied_group_ids, 1, group_order)
    ranks_by_group = torch.gather(decoding_ranks, 1, group_order)
    same_group = groups_by_group[:, 1:] == groups_by_group[:, :-1]
    torch._assert(
        torch.all(~same_group | (ranks_by_group[:, 1:] == ranks_by_group[:, :-1])),
        "tied members must have equal decoding ranks",
    )

    rank_order = torch.argsort(decoding_ranks, dim=1)
    ranks_by_rank = torch.gather(decoding_ranks, 1, rank_order)
    groups_by_rank = torch.gather(tied_group_ids, 1, rank_order)
    same_rank = ranks_by_rank[:, 1:] == ranks_by_rank[:, :-1]
    torch._assert(
        torch.all(~same_rank | (groups_by_rank[:, 1:] == groups_by_rank[:, :-1])),
        "distinct causal units must have distinct decoding ranks",
    )


def autoregressive_masks(
    decoding_ranks: Tensor,
    neighbor_indices: Tensor,
    residue_mask: Tensor,
    neighbor_valid: Tensor,
) -> tuple[Tensor, Tensor]:
    r"""
    Build the backward and forward neighbour masks implied by a decoding order.

    A neighbour is *backward* when it decodes before the query residue, so its already-chosen token
    may be conditioned on; the forward mask is the complement over valid neighbours.

    Args:
        decoding_ranks: Autoregressive rank of each residue `[B, L]`.
        neighbor_indices: Neighbour indices `[B, L, K]`.
        residue_mask: Valid-residue mask `[B, L]`.
        neighbor_valid: Real-neighbour mask `[B, L, K]`, zero for filler slots.

    Returns:
        backward: Mask `[B, L, K, 1]` selecting already-decoded neighbours.
        forward: Mask `[B, L, K, 1]` selecting not-yet-decoded neighbours.
    """
    neighbor_ranks = gather_nodes(decoding_ranks.unsqueeze(-1), neighbor_indices).squeeze(-1)
    backward = neighbor_ranks < decoding_ranks.unsqueeze(-1)
    query_mask = residue_mask.unsqueeze(-1).unsqueeze(-1) * neighbor_valid.unsqueeze(-1)
    return (
        query_mask * backward.unsqueeze(-1),
        query_mask * (~backward).unsqueeze(-1),
    )
