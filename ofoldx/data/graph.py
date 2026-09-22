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

r"""Sparse edge tensors, heterogeneous graphs and per-example collation."""

from __future__ import annotations

import copy
from collections.abc import Iterable
from itertools import accumulate, pairwise
from typing import Any, NamedTuple, Self

import torch
from torch import Tensor


class Graph(NamedTuple):
    r"""Minimal sparse graph representation carrying edge indices and relative positions."""

    src: Tensor
    dst: Tensor
    num_nodes: int
    rel_pos: Tensor


def canonical_edge_key(key: tuple[str, ...]) -> tuple[str, str, str]:
    r"""Normalize a two- or three-element edge relation key."""
    if len(key) == 2:
        return key[0], f"{key[0]}_{key[1]}", key[1]
    if len(key) == 3:
        return key[0], key[1], key[2]
    raise KeyError(f"invalid edge key {key!r}")


class _AttrStore:
    def __init__(self) -> None:
        self._attrs: dict[str, Any] = {}

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_") or name not in self._attrs:
            raise AttributeError(name)
        return self._attrs[name]

    def __setattr__(self, name: str, value: Any) -> None:
        if name.startswith("_"):
            object.__setattr__(self, name, value)
        else:
            self._attrs[name] = value

    def __contains__(self, name: str) -> bool:
        return name in self._attrs

    def keys(self) -> Iterable[str]:
        return self._attrs.keys()

    def items(self) -> Iterable[tuple[str, Any]]:
        return self._attrs.items()

    def get(self, name: str, default: Any = None) -> Any:
        return self._attrs.get(name, default)

    def to(self, device: torch.device | str) -> Self:
        self._attrs = _move(self._attrs, device)
        return self

    @torch.no_grad()
    def __deepcopy__(self, memo: dict[int, Any]) -> Self:
        result = object.__new__(type(self))
        memo[id(self)] = result
        vars(result).update(_clone(vars(self), memo))
        return result


class NodeStore(_AttrStore):
    r"""Node features of one node type."""

    def __init__(self, name: str) -> None:
        super().__init__()
        self._name = name

    @property
    def num_nodes(self) -> int:
        for key in ("pos", "x", "batch"):
            value = self.get(key)
            if isinstance(value, Tensor):
                return value.shape[0]
        return 0


class EdgeStore(_AttrStore):
    r"""Edges and associated features of one relation."""

    def __init__(self, key: tuple[str, str, str]) -> None:
        super().__init__()
        self._key = key

    @property
    def num_edges(self) -> int:
        edge_index = self.get("edge_index")
        return edge_index.shape[1] if isinstance(edge_index, Tensor) else 0


class HeteroData(_AttrStore):
    r"""Graph with named node stores and directed edge relations.

    Access a node store by name and an edge store with a pair of node names or
    a ``(source, relation, destination)`` triple. Indexing creates a missing store.
    """

    def __init__(self) -> None:
        super().__init__()
        self._nodes: dict[str, NodeStore] = {}
        self._edges: dict[tuple[str, str, str], EdgeStore] = {}
        self._layout: dict[Any, Any] | None = None

    def __getitem__(self, key: str | tuple[str, ...]) -> Any:
        if isinstance(key, str):
            if key not in self._nodes:
                self._nodes[key] = NodeStore(key)
            return self._nodes[key]
        relation = canonical_edge_key(key)
        if relation not in self._edges:
            self._edges[relation] = EdgeStore(relation)
        return self._edges[relation]

    def __setitem__(self, key: str | tuple[str, ...], value: Any) -> None:
        if isinstance(key, str):
            self._nodes[key] = value
        else:
            self._edges[canonical_edge_key(key)] = value

    def __contains__(self, key: object) -> bool:
        if isinstance(key, str):
            return key in self._nodes
        return isinstance(key, tuple) and canonical_edge_key(key) in self._edges

    @property
    def node_types(self) -> list[str]:
        return list(self._nodes)

    @property
    def edge_types(self) -> list[tuple[str, str, str]]:
        return list(self._edges)

    def keys(self) -> list[Any]:
        return [*self._nodes, *self._edges]

    @property
    def num_graphs(self) -> int:
        if "num_graphs" in self._attrs:
            return int(self._attrs["num_graphs"])
        return max(
            (
                int(batch.max()) + 1
                for store in self._nodes.values()
                if isinstance(batch := store.get("batch"), Tensor) and batch.numel()
            ),
            default=1,
        )

    @num_graphs.setter
    def num_graphs(self, value: int) -> None:
        self._attrs["num_graphs"] = value

    @property
    def num_nodes(self) -> int:
        return sum(store.num_nodes for store in self._nodes.values())

    def to(self, device: torch.device | str) -> Self:
        for store in self._nodes.values():
            store.to(device)
        for edge_store in self._edges.values():
            edge_store.to(device)
        return super().to(device)

    def clone(self) -> HeteroData:
        r"""Copy the graph and its payloads without recording gradients."""
        return copy.deepcopy(self)

    def to_data_list(self) -> list[HeteroData]:
        r"""Split the current feature values using the boundaries recorded by ``batch_graphs``."""
        if self._layout is None:
            item = self.clone()
            item.num_graphs = 1
            return [item]
        result = [HeteroData() for _ in range(self.num_graphs)]
        for item in result:
            item.num_graphs = 1
        _unpack_fields(self._attrs, self._layout[None], [item._attrs for item in result])

        offsets: dict[str, list[int]] = {}
        for name, store in self._nodes.items():
            counts, fields = self._layout[name]
            offsets[name] = list(accumulate(counts, initial=0))
            _unpack_fields(store._attrs, fields, [item[name]._attrs for item in result])
            for item, count in zip(result, counts, strict=True):
                item[name].batch = store.batch.new_zeros(count)
        for key, edges in self._edges.items():
            counts, fields = self._layout[key]
            _unpack_fields(edges._attrs, fields, [item[key]._attrs for item in result])
            for i, part in enumerate(edges.edge_index.split(counts, dim=1)):
                local = part.clone()
                for axis, name in enumerate((key[0], key[2])):
                    if name in offsets:
                        local[axis] -= offsets[name][i]
                result[i][key].edge_index = local
        return result


def batch_graphs(graphs: list[HeteroData]) -> HeteroData:
    r"""Batch heterogeneous graphs, offsetting edge endpoints independently for each node type.

    Row-aligned tensors concatenate, scalar tensors stack and optional fields keep their per-graph
    presence. An absent relation contributes no edges. Unbatching restores local indices.
    Packing and unpacking preserve gradients for tensor attributes, including per-graph lists.
    """
    if not graphs:
        raise ValueError("cannot batch an empty graph list")
    result = HeteroData()
    result.num_graphs = len(graphs)
    layout: dict[Any, Any] = {}
    result._layout = layout
    layout[None] = _pack_fields([g._attrs for g in graphs], result._attrs, skip="num_graphs")

    edge_counts = {
        key: [g[key].num_edges if key in g else 0 for g in graphs]
        for key in dict.fromkeys(key for g in graphs for key in g.edge_types)
    }
    offsets: dict[str, list[int]] = {}
    for name in dict.fromkeys(name for g in graphs for name in g.node_types):
        counts = [g[name].num_nodes if name in g else 0 for g in graphs]
        offsets[name] = list(accumulate(counts, initial=0))
        # Some node stores also carry one mask entry per edge of a self-relation.
        self_edges = [sizes for key, sizes in edge_counts.items() if key[0] == key[2] == name]
        fields = [g[name]._attrs if name in g else {} for g in graphs]
        node = result[name]
        layout[name] = counts, _pack_fields(fields, node._attrs, (counts, *self_edges), skip="batch")
        device = next((value.device for value in node._attrs.values() if isinstance(value, Tensor)), None)
        node.batch = torch.cat([torch.full((n,), i, dtype=torch.long, device=device) for i, n in enumerate(counts)])

    for key, counts in edge_counts.items():
        fields = [g[key]._attrs if key in g else {} for g in graphs]
        indices = []
        for i, attrs in enumerate(fields):
            if attrs.get("edge_index") is None:
                continue
            part = attrs["edge_index"].to(dtype=torch.long, copy=True)
            for axis, name in enumerate((key[0], key[2])):
                if name in offsets:
                    part[axis] += offsets[name][i]
            indices.append(part)
        edge = result[key]
        edge.edge_index = torch.cat(indices, dim=1) if indices else torch.empty((2, 0), dtype=torch.long)
        layout[key] = counts, _pack_fields(fields, edge._attrs, (counts,), skip="edge_index")
    return result


def _pack_fields(
    records: list[dict[str, Any]],
    packed: dict[str, Any],
    row_counts: tuple[list[int], ...] = (),
    *,
    skip: str | None = None,
) -> dict[str, Any]:
    r"""Keep each field's row splits or nested layout, and which graphs supplied it."""
    layout: dict[str, Any] = {}
    for name in dict.fromkeys(name for record in records for name in record if name != skip):
        present = [name in record for record in records]
        values: list[Any] = [record.get(name) for record in records]
        split: dict[str, Any] | list[int] | None = None
        if all(isinstance(value, dict) for value in values):
            packed[name] = {}
            split = _pack_fields(values, packed[name], row_counts)
        elif not row_counts and all(isinstance(value, list) for value in values):
            packed[name] = [_clone(item) for value in values for item in value]
            split = [len(value) for value in values]
        elif all(isinstance(value, Tensor) and value.ndim == 0 for value in values):
            packed[name] = torch.stack(values)
        else:
            # Missing fields can contribute an empty slice only when there are no rows.
            tensors = [value for value in values if isinstance(value, Tensor) and value.ndim > 0]
            lengths = [len(value) if isinstance(value, Tensor) and value.ndim else 0 for value in values]
            if (
                tensors
                and len(tensors) == sum(present)
                and all(t.shape[1:] == tensors[0].shape[1:] for t in tensors)
                and (lengths in row_counts or (all(present) and (not row_counts or len(set(lengths)) == 1)))
            ):
                packed[name] = torch.cat(tensors)
                split = lengths
            else:
                packed[name] = [_clone(value) for value in values]
        layout[name] = split, present
    return layout


def _unpack_fields(packed: dict[str, Any], layout: dict[str, Any], records: list[dict[str, Any]]) -> None:
    for name, (split, present) in layout.items():
        value = packed[name]
        parts: list[Any]
        if isinstance(split, dict):
            nested: list[dict[str, Any]] = [{} for _ in records]
            _unpack_fields(value, split, nested)
            parts = nested
        elif split is None:
            parts = [_clone(part) for part in value]
        elif isinstance(value, Tensor):
            parts = [part.clone() for part in value.split(split)]
        else:
            offsets = list(accumulate(split, initial=0))
            parts = [_clone(value[start:stop]) for start, stop in pairwise(offsets)]
        for record, part, exists in zip(records, parts, present, strict=True):
            if exists:
                record[name] = part


def _clone(value: Any, memo: dict[int, Any] | None = None) -> Any:
    if isinstance(value, Tensor):
        return value.clone()
    if isinstance(value, dict):
        return {key: _clone(item, memo) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone(item, memo) for item in value]
    if isinstance(value, tuple):
        return tuple(_clone(item, memo) for item in value)
    return copy.deepcopy(value, memo)


def _move(value: Any, device: torch.device | str) -> Any:
    if isinstance(value, Tensor):
        return value.to(device=device)
    if isinstance(value, dict):
        return {key: _move(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_move(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_move(item, device) for item in value)
    return value
