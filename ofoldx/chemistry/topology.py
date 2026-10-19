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

r"""Derive connectivity, local frames and rotatable fragments from bond topology."""

from __future__ import annotations

import torch
from multimolecule.graph import UndirectedGraph
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from torch import Tensor

from .payload import ChemistryProfile
from .profile import get_chem_data


def bond_graph(bond_features: Tensor) -> UndirectedGraph:
    r"""Build an undirected atom graph from bond orders 1 through 4, keeping isolated atoms."""
    return _undirected_graph(_atom_bonds(bond_features))


def bond_distances(bond_features: Tensor) -> Tensor:
    r"""Return float32 bond counts, with infinity between disconnected tokens."""
    adjacency = csr_matrix(_atom_bonds(bond_features).cpu().numpy())
    distances = shortest_path(adjacency, directed=False, unweighted=True)
    return torch.from_numpy(distances).to(device=bond_features.device, dtype=torch.float32)


def same_chain_from_bonds(bond_features: Tensor) -> Tensor:
    r"""Return a binary same-component matrix using every positive bond code, including chain links."""
    components = _undirected_graph(bond_features > 0).connected_components()
    labels = torch.empty(bond_features.shape[0], dtype=torch.long, device=bond_features.device)
    for index, nodes in enumerate(components):
        labels[nodes] = index
    return (labels[:, None] == labels[None, :]).long()


def atom_frames(
    chemistry_rows: Tensor,
    graph: UndirectedGraph,
    *,
    profile: ChemistryProfile = ChemistryProfile.ALL_ATOM_CIF_TRP,
) -> Tensor:
    r"""Select bonded three-atom frames in chemistry-table order.

    A frame centred at the atom takes precedence over frames with that atom at an endpoint.
    Each output row holds three relative atom indices paired with coordinate slot 1.
    """
    chemistry = get_chem_data(profile)
    symbols = [chemistry.num2aa[index] for index in chemistry_rows.tolist()]
    priority = chemistry.atom2frame_priority
    neighbors = [graph.neighbors(node).tolist() for node in range(len(symbols))]
    # Keep the original traversal and set iteration order for ties in chemistry priority.
    paths = {
        (start, center, end)
        for start, adjacent in enumerate(neighbors)
        for center in adjacent
        for end in neighbors[center]
        if start < end
    }
    frames = []
    for atom in range(len(symbols)):
        candidates = [path for path in paths if path[1] == atom] or [path for path in paths if atom in path]
        frame = min(
            candidates,
            key=lambda path: sorted(priority[symbols[i]] for i in path if i != atom),
            default=(atom, atom, atom),
        )
        frames.append([(index - atom, 1) for index in frame])
    return torch.tensor(frames, dtype=torch.long, device="cpu").reshape(-1, 3, 2)


def standardize_dihedral_retain_first(a: int, b: int, c: int, d: int) -> tuple[int, int, int, int]:
    r"""Order the middle indices of a dihedral while retaining its first and last indices."""
    return a, min(b, c), max(b, c), d


def torsion_masks(edge_index: Tensor, *, num_nodes: int) -> tuple[Tensor, Tensor]:
    r"""
    Select the directed bonds and the corresponding rotating fragments.

    Args:
        edge_index: Bond endpoints shaped ``[2, num_edges]``, with each edge immediately
            followed by its reverse.
        num_nodes: Number of atoms, including isolated atoms.

    Returns:
        A boolean edge mask and a boolean fragment mask with one row per selected edge.
        The directed edge points into the smaller of the two endpoint components. Equal sizes select the
        component containing the lowest atom index.
    """
    bonds = edge_index[:, ::2].mT
    bond_indices = torch.arange(len(bonds), device=edge_index.device)
    edge_mask = torch.zeros(edge_index.shape[1], device=edge_index.device, dtype=torch.bool)
    fragments = []
    for index, bond in enumerate(bonds):
        remaining = UndirectedGraph(edge_index=bonds[bond_indices != index], num_nodes=num_nodes)
        sides = [nodes for nodes in remaining.connected_components() if bond[0] in nodes or bond[1] in nodes]
        if len(sides) != 2:
            continue
        fragment = min(sides, key=lambda nodes: (len(nodes), nodes[0]))
        if len(fragment) == 1:
            continue
        edge_mask[2 * index + int(bond[0] in fragment)] = True
        fragments.append(fragment)

    rotation_mask = edge_mask.new_zeros((len(fragments), num_nodes))
    for row, fragment in enumerate(fragments):
        rotation_mask[row, fragment] = True
    return edge_mask, rotation_mask


def _atom_bonds(bond_features: Tensor) -> Tensor:
    return (bond_features > 0) & (bond_features < 5)


def _undirected_graph(adjacency: Tensor) -> UndirectedGraph:
    edges = torch.triu(adjacency | adjacency.T, diagonal=1).nonzero()
    return UndirectedGraph(edge_index=edges, num_nodes=adjacency.shape[0])
