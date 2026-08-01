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

import math
from typing import cast

import torch
from danling.tensors import NestedTensor
from multimolecule.graph import knn_graph, radius_graph
from torch import Tensor

from ..data.graph import Graph


def pair_token_indices(tokens: Tensor, pair: Tensor) -> tuple[Tensor, Tensor]:
    r"""Return global row and column token indices in pair storage order."""
    device = tokens.device
    if isinstance(tokens, NestedTensor) and tokens.ragged_dims:
        token_axis = tokens.ndim - 3 if tokens.ndim >= 3 else 0
        if token_axis in tokens.ragged_dims:
            sizes = tokens.element_sizes(device=device)
            token_lengths = sizes[:, token_axis]
            prefix_ragged = [axis for axis in tokens.ragged_dims if axis < token_axis]
            if prefix_ragged:
                prefix_counts = sizes[:, prefix_ragged].prod(dim=1)
                lengths = torch.repeat_interleave(token_lengths, prefix_counts)
            else:
                lengths = token_lengths
            offsets = torch.cat((lengths.new_zeros(1), lengths.cumsum(0)))
            counts = lengths.square()
            pair_offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
            slice_ids = torch.repeat_interleave(torch.arange(lengths.numel(), device=device), counts)
            local = torch.arange(slice_ids.numel(), device=device) - pair_offsets[slice_ids]
            base, width = offsets[slice_ids], lengths[slice_ids]
            row, column = base + local // width, base + local % width
        else:
            num_slices = int(tokens.packed_offsets(device=device, dtype=torch.long)[-1].item())
            length = tokens.shape[-2] if tokens.ndim >= 3 else tokens.shape[-1]
            indices = torch.arange(num_slices * length, device=device).reshape(num_slices, length)
            rows, columns = torch.broadcast_tensors(indices.unsqueeze(2), indices.unsqueeze(1))
            row, column = rows.reshape(-1), columns.reshape(-1)
    else:
        if tokens.ndim == 1:
            batch_size, length = 1, tokens.shape[0]
        elif tokens.ndim == 2:
            if isinstance(tokens, NestedTensor) and not tokens.batch_first:
                length, batch_size = tokens.shape[:2]
            else:
                batch_size, length = tokens.shape[:2]
        elif isinstance(tokens, NestedTensor) and not tokens.batch_first and tokens.ndim == 3:
            length, batch_size = tokens.shape[:2]
        else:
            length = tokens.shape[-2]
            batch_size = math.prod(tokens.shape[:-2])
        indices = torch.arange(batch_size * length, device=device).reshape(batch_size, length)
        rows, columns = torch.broadcast_tensors(indices.unsqueeze(2), indices.unsqueeze(1))
        row, column = rows.reshape(-1), columns.reshape(-1)
    return (column, row) if _column_major(pair) else (row, column)


def make_full_graph(coordinates: Tensor, pair: Tensor, residue_index: Tensor) -> tuple[Graph, Tensor]:
    r"""Link all distinct residue indices in each sample, retaining coordinate gradients.

    Coordinates have shape ``(B, N, 3)``, residue indices ``(B, N)``, and pair features
    ``(B, N, N, C)``. Nested batches use per-sample lengths. The graph uses flat node
    indices, and edge features have shape ``(E, C, 1)`` in source-major order.
    """
    if isinstance(coordinates, NestedTensor):
        if isinstance(residue_index, NestedTensor):
            indices = residue_index.values().reshape(-1)
        elif residue_index.ndim == 2 and coordinates.ragged_dims:
            indices = residue_index[coordinates.packed_batch_indices(), coordinates.packed_local_indices()]
        else:
            indices = residue_index.reshape(-1)
        source, destination = pair_token_indices(coordinates, pair)
        edges = torch.where((indices[source] - indices[destination]).abs() > 0)[0]
        if _column_major(pair):
            edges = edges[source[edges].argsort(stable=True)]
        source, destination = source[edges], destination[edges]
        values = coordinates.values().flatten(0, -2)
        graph = _graph(values, source, destination)
        if isinstance(pair, NestedTensor):
            features = pair.values().flatten(0, -2)[edges]
        elif coordinates.ragged_dims:
            sample = coordinates.packed_batch_indices()[source]
            starts = coordinates.packed_offsets(device=values.device)[sample]
            features = pair[sample, source - starts, destination - starts]
        else:
            length = pair.shape[1]
            features = pair[source // length, source % length, destination % length]
        return graph, features.unsqueeze(-1)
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


def _column_major(pair: Tensor) -> bool:
    r"""Return whether a nested pair tensor stores its token axes in column-major order."""
    if not isinstance(pair, NestedTensor) or pair.ndim < 3:
        return False
    pair_axes = (pair.ndim - 4, pair.ndim - 3) if pair.ndim >= 4 else (0, 1)
    return pair.packed_dim_order.index(pair_axes[0]) > pair.packed_dim_order.index(pair_axes[1])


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
    num_nodes = batch_size * num_tokens
    torch._check(source.shape[0] <= num_nodes * num_nodes)
    graph = Graph(source, destination, num_nodes, relative)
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
    values = coordinates.values().flatten(0, -2)
    if coordinates.ragged_dims:
        batch = coordinates.packed_batch_indices(device=values.device)
        lengths = coordinates.packed_offsets(device=values.device).diff()
    else:
        lengths = coordinates.element_sizes(device=values.device)[:, 0]
        batch = torch.repeat_interleave(torch.arange(lengths.numel(), device=values.device), lengths)
    if isinstance(residue_index, NestedTensor):
        indices = residue_index.values().reshape(-1)
    elif residue_index.ndim == 2 and coordinates.ragged_dims:
        indices = residue_index[coordinates.packed_batch_indices(), coordinates.packed_local_indices()]
    else:
        indices = residue_index.reshape(-1)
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
    num_nodes = values.shape[0]
    edges = torch.unique(source * num_nodes + destination, sorted=True)
    denom = max(num_nodes, 1)
    return _packed_graph(coordinates, pair, batch, edges // denom, edges % denom)


def _graph(values: Tensor, source: Tensor, destination: Tensor) -> Graph:
    num_nodes = values.shape[0]
    torch._check(source.shape[0] <= num_nodes * num_nodes)
    return Graph(source, destination, num_nodes, values[destination] - values[source])


def _packed_graph(
    coordinates: NestedTensor, pair: Tensor, batch: Tensor, source: Tensor, destination: Tensor
) -> tuple[Graph, Tensor]:
    values = coordinates.values().flatten(0, -2)
    graph = _graph(values, source, destination)
    sample = batch[source]
    if coordinates.ragged_dims:
        offsets = coordinates.packed_offsets(device=values.device)
        lengths = offsets.diff()
    else:
        lengths = coordinates.element_sizes(device=values.device)[:, 0]
        offsets = torch.cat((lengths.new_zeros(1), lengths.cumsum(0)))
    row = source - offsets[sample]
    column = destination - offsets[sample]
    if isinstance(pair, NestedTensor):
        widths = lengths[sample]
        if pair.ragged_dims:
            pair_offsets = pair.packed_offsets(device=values.device)
        else:
            pair_counts = lengths.square()
            pair_offsets = torch.cat((pair_counts.new_zeros(1), pair_counts.cumsum(0)))
        if _column_major(pair):
            flat = pair_offsets[sample] + column * widths + row
        else:
            flat = pair_offsets[sample] + row * widths + column
        edge_features = pair.values().flatten(0, -2)[flat]
    else:
        edge_features = pair[sample, row, column]
    return graph, edge_features.unsqueeze(-1)
