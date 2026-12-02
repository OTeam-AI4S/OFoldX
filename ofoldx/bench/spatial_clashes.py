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

r"""Sparse broad-phase steric clash candidates in any of several frames."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import product

import torch
from torch import Tensor

from ..modules.functional import pairwise_distance

_NEIGHBOR_OFFSETS = tuple(offset for offset in product((-1, 0, 1), repeat=3) if offset >= (0, 0, 0))
_MAX_PAIR_BATCH = 500_000


@torch.no_grad()
def spatial_clash_pairs(
    coordinates: Tensor,
    bonds: Sequence[tuple[int, int]],
    radii: Tensor,
    thiol: Tensor,
    *,
    required_overlap: float,
    thiol_cutoff: float,
) -> tuple[Tensor, Tensor] | None:
    """Return ordered noncovalent pairs closer than their cutoff in any frame.

    Coordinates have shape ``[frames, atoms, 3]``. Nonfinite positions and
    nonpositive radii are excluded. Bonds contain ordered atom indices.
    Return None if the coordinates require a dense search because integer
    cell keys cannot be represented safely or a cell holds too many atoms.
    """
    frame_count, atom_count = coordinates.shape[:2]
    valid = (radii > 0) & torch.isfinite(coordinates).all(dim=-1)
    frames, atoms = valid.nonzero(as_tuple=True)
    if not len(atoms):
        empty = torch.empty((0, 2), dtype=torch.long, device=coordinates.device)
        return empty, coordinates.new_empty(0)

    # Any pair inside its cutoff must be in the same cell or a neighboring cell.
    width = max(thiol_cutoff, 2 * float(radii.max()) - required_overlap) + 0.025
    placed = coordinates[frames, atoms]
    cell = torch.floor(placed.to(torch.float64) / width)
    minimum, maximum = torch.aminmax(cell, dim=0)
    minima, maxima = minimum.tolist(), maximum.tolist()
    # Keep rounding in the cell calculation well below the width margin.
    if max(abs(value) for value in minima + maxima) >= 2**40:
        return None
    size_x, size_y, size_z = (int(hi - lo) + 3 for lo, hi in zip(minima, maxima, strict=True))
    volume = size_x * size_y * size_z
    if volume * frame_count >= 2**62:
        return None

    # The empty shell prevents neighbor offsets from crossing grid or frame boundaries.
    cell_index = (cell - minimum).to(torch.long) + 1
    ids = (cell_index[:, 0] * size_y + cell_index[:, 1]) * size_z + cell_index[:, 2] + volume * frames
    sorted_ids, order = ids.sort()
    occupied, counts = sorted_ids.unique_consecutive(return_counts=True)
    if int(counts.max()) ** 2 > _MAX_PAIR_BATCH:
        return None

    offsets = occupied.new_tensor([(dx * size_y + dy) * size_z + dz for dx, dy, dz in _NEIGHBOR_OFFSETS])
    keys = occupied[:, None] + offsets
    neighbor_indices = torch.searchsorted(occupied, keys).clamp_max(len(occupied) - 1)
    source, neighbors = (occupied[neighbor_indices] == keys).nonzero(as_tuple=True)
    destination = neighbor_indices[source, neighbors]
    sizes = counts[source] * counts[destination]
    pair_ends = sizes.cumsum(dim=0)
    total = int(pair_ends[-1])
    caps = torch.arange(_MAX_PAIR_BATCH, max(total, _MAX_PAIR_BATCH), _MAX_PAIR_BATCH, device=coordinates.device)
    split = torch.searchsorted(pair_ends, caps, right=True)
    boundaries = torch.cat((split.new_zeros(1), split, split.new_full((1,), len(source)))).unique_consecutive()
    cumulative = torch.cat((pair_ends.new_zeros(1), pair_ends))
    borders = torch.stack((boundaries, cumulative[boundaries]), dim=-1).tolist()

    starts = counts.cumsum(dim=0) - counts
    hits = []
    for (first, count_before), (last, count_after) in zip(borders[:-1], borders[1:], strict=True):
        sizes_in_batch = sizes[first:last]
        total_in_batch = count_after - count_before
        group = torch.arange(last - first, device=coordinates.device).repeat_interleave(
            sizes_in_batch, output_size=total_in_batch
        )
        local_starts = sizes_in_batch.cumsum(dim=0) - sizes_in_batch
        within_pair = torch.arange(total_in_batch, device=coordinates.device) - local_starts[group]
        left_cell, right_cell = source[first:last][group], destination[first:last][group]
        left = starts[left_cell] + within_pair // counts[right_cell]
        right = starts[right_cell] + within_pair % counts[right_cell]

        # The half-neighborhood gives left < right across cells. This also trims same-cell duplicates.
        distinct = left < right
        left, right = order[left[distinct]], order[right[distinct]]
        a, b = atoms[left], atoms[right]
        cutoff = torch.where(thiol[a] & thiol[b], thiol_cutoff, radii[a] + radii[b] - required_overlap)
        distance = pairwise_distance(placed[left, None, :], placed[right, None, :]).reshape(-1)
        close = distance < cutoff
        a, b = a[close], b[close]
        hits.append(torch.minimum(a, b) * atom_count + torch.maximum(a, b))

    encoded = torch.cat(hits).unique(sorted=True)
    if bonds and len(encoded):
        edges = torch.as_tensor(bonds, dtype=torch.long, device=coordinates.device)
        bond_keys = (edges[:, 0] * atom_count + edges[:, 1]).sort().values
        positions = torch.searchsorted(bond_keys, encoded).clamp_max(len(bond_keys) - 1)
        encoded = encoded[bond_keys[positions] != encoded]
    a, b = encoded // atom_count, encoded % atom_count
    cutoff = torch.where(thiol[a] & thiol[b], thiol_cutoff, radii[a] + radii[b] - required_overlap)
    return torch.stack((a, b), dim=-1), cutoff
