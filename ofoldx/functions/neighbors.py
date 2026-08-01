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

r"""Residue neighborhoods and aligned pair features for dense and packed batches."""

from __future__ import annotations

from typing import cast

import torch
from danling.tensors import NestedTensor
from multimolecule.graph import knn_graph, radius_graph
from torch import Tensor

from ..data.graph import Graph


def make_full_graph(coordinates: Tensor, pair: Tensor, residue_index: Tensor) -> tuple[Graph, Tensor]:
    r"""Link all distinct residue indices in each sample, retaining coordinate gradients.

    Coordinates have shape ``(B, N, 3)``, residue indices ``(B, N)``, and pair features
    ``(B, N, N, C)``. Nested batches use per-sample lengths. The graph uses flat node
    indices, and edge features have shape ``(E, C, 1)`` in source-major order.
    """
    if isinstance(coordinates, NestedTensor):
        values = coordinates.values()
        batch = coordinates.packed_batch_indices()
        indices = residue_index.values() if isinstance(residue_index, NestedTensor) else residue_index.reshape(-1)
        max_length = coordinates.size(1 if coordinates.batch_first else 0)
        destination, source = knn_graph(values, max(max_length - 1, 0), batch)
        keep = (indices[source] - indices[destination]).abs() > 0
        return _packed_graph(coordinates, pair, batch, source[keep], destination[keep])
    separation = residue_index[:, None, :] - residue_index[:, :, None]
    return _dense_graph(coordinates, pair, separation.abs() > 0)


def make_topk_graph(
    coordinates: Tensor,
    pair: Tensor,
    residue_index: Tensor,
    *,
    top_k: int = 128,
    local_cutoff: int = 33,
    include_local_in_top_k: bool = True,
    eps: float = 1e-6,
    self_loops_when_full: bool = False,
) -> tuple[Graph, Tensor]:
    r"""Return spatial neighbors and all edges with residue separation below ``local_cutoff``.

    Local edges consume the spatial budget when ``include_local_in_top_k`` is true.
    Nonpositive ``top_k`` selects only local edges. With ``self_loops_when_full``, each
    sample with at most ``top_k`` nodes also receives self edges. Edge features are
    differentiable, while relative positions are detached.

    Dense inputs rank all distances adjusted by ``eps`` times sequence separation.
    Packed inputs use MultiMolecule spatial candidates, then apply the correction
    to nonlocal candidates competing for the remaining budget.
    """
    if isinstance(coordinates, NestedTensor):
        return _packed_neighbors(
            coordinates, pair, residue_index, top_k, local_cutoff, include_local_in_top_k, eps, self_loops_when_full
        )
    return _dense_neighbors(
        coordinates, pair, residue_index, top_k, local_cutoff, include_local_in_top_k, eps, self_loops_when_full, 9999.9
    )


def make_protein_topk_graph(
    coordinates: Tensor, pair: Tensor, residue_index: Tensor, *, top_k: int = 128, local_cutoff: int = 32
) -> tuple[Graph, Tensor]:
    r"""Return the protein track's independent spatial and sequence neighborhoods.

    Nonpositive ``top_k`` includes all other nodes. Local edges never reduce the
    spatial budget. Dense scores retain the protein track's original self penalty.
    """
    if top_k <= 0:
        top_k = coordinates.size(0 if isinstance(coordinates, NestedTensor) and not coordinates.batch_first else 1) - 1
    if isinstance(coordinates, NestedTensor):
        return _packed_neighbors(coordinates, pair, residue_index, top_k, local_cutoff, False, 1e-6, False)
    return _dense_neighbors(coordinates, pair, residue_index, top_k, local_cutoff, False, 1e-6, False, 999.9)


def _dense_neighbors(
    coordinates: Tensor,
    pair: Tensor,
    residue_index: Tensor,
    top_k: int,
    local_cutoff: int,
    include_local_in_top_k: bool,
    eps: float,
    self_loops_when_full: bool,
    self_penalty: float,
) -> tuple[Graph, Tensor]:
    coordinates = coordinates.detach()
    batch_size, num_tokens = coordinates.shape[:2]
    if self_loops_when_full and top_k >= num_tokens:
        mask = torch.ones((batch_size, num_tokens, num_tokens), device=coordinates.device, dtype=torch.bool)
    else:
        diagonal = torch.eye(num_tokens, device=coordinates.device).unsqueeze(0) * self_penalty
        separation = (residue_index[:, None, :] - residue_index[:, :, None]).abs() + diagonal
        mask = separation < local_cutoff
        count = min(top_k, num_tokens - 1)
        if count > 0:
            # Ranking includes a sequence-dependent term, so Euclidean kNN alone cannot select these edges.
            scores = torch.cdist(coordinates, coordinates) + diagonal + separation * eps
            if include_local_in_top_k:
                scores.masked_fill_(mask, 0.0)
            mask.scatter_(2, scores.topk(count, largest=False).indices, True)
    return _dense_graph(coordinates, pair, mask)


def _dense_graph(coordinates: Tensor, pair: Tensor, mask: Tensor) -> tuple[Graph, Tensor]:
    batch_size, num_tokens = coordinates.shape[:2]
    batch, row, column = torch.where(mask)
    source = batch * num_tokens + row
    destination = batch * num_tokens + column
    relative = coordinates[batch, column] - coordinates[batch, row]
    graph = Graph(source, destination, batch_size * num_tokens, relative)
    return graph, pair[batch, row, column].unsqueeze(-1)


def _packed_neighbors(
    coordinates: NestedTensor,
    pair: Tensor,
    residue_index: Tensor,
    top_k: int,
    local_cutoff: int,
    include_local_in_top_k: bool,
    eps: float,
    self_loops_when_full: bool,
) -> tuple[Graph, Tensor]:
    coordinates = cast(NestedTensor, coordinates.detach())
    values = coordinates.values()
    batch = coordinates.packed_batch_indices()
    lengths = coordinates.packed_offsets(device=values.device).diff()
    indices = residue_index.values() if isinstance(residue_index, NestedTensor) else residue_index.reshape(-1)
    max_length = coordinates.size(1 if coordinates.batch_first else 0)
    # MultiMolecule emits (neighbor, query). Pair features are indexed by (query, neighbor).
    local_destination, local_source = radius_graph(
        indices.double().unsqueeze(-1), max(0, local_cutoff), batch, max_num_neighbors=max_length
    )
    destination, source = knn_graph(values, max(0, top_k), batch)
    if include_local_in_top_k and top_k > 0:
        separation = (indices[source] - indices[destination]).abs()
        nonlocal_edges = separation >= local_cutoff
        source, destination = source[nonlocal_edges], destination[nonlocal_edges]
        scores = torch.linalg.norm(values[source] - values[destination], dim=-1)
        scores = scores + separation[nonlocal_edges].to(scores.dtype) * eps
        order = scores.argsort(stable=True)
        order = order[source[order].argsort(stable=True)]
        source, destination = source[order], destination[order]
        num_nodes = values.shape[0]
        counts = torch.bincount(source, minlength=num_nodes)
        starts = counts.cumsum(0) - counts
        rank = torch.arange(source.numel(), device=values.device) - starts[source]
        capacity = (lengths[batch] - 1).clamp_max(top_k) - torch.bincount(local_source, minlength=num_nodes)
        keep = rank < capacity[source]
        source, destination = source[keep], destination[keep]
    source = torch.cat((local_source, source))
    destination = torch.cat((local_destination, destination))
    if self_loops_when_full and top_k > 0:
        loops = torch.where(lengths[batch] <= top_k)[0]
        source = torch.cat((source, loops))
        destination = torch.cat((destination, loops))
    return _packed_graph(coordinates, pair, batch, source, destination)


def _packed_graph(
    coordinates: NestedTensor, pair: Tensor, batch: Tensor, source: Tensor, destination: Tensor
) -> tuple[Graph, Tensor]:
    values = coordinates.values()
    num_nodes = values.shape[0]
    if source.numel():
        edges = torch.unique(source * num_nodes + destination, sorted=True)
        source, destination = edges // num_nodes, edges % num_nodes
    graph = Graph(source, destination, num_nodes, values[destination] - values[source])
    sample = batch[source]
    offsets = coordinates.packed_offsets(device=values.device)
    row = source - offsets[sample]
    column = destination - offsets[sample]
    if isinstance(pair, NestedTensor):
        pair_offsets = pair.packed_offsets(device=values.device)
        flat = pair_offsets[sample] + row * offsets.diff()[sample] + column
        edge_features = pair.values()[flat]
    else:
        edge_features = pair[sample, row, column]
    return graph, edge_features.unsqueeze(-1)
