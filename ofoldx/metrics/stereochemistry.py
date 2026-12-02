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

r"""Geometric bond, angle, and steric clash stereochemistry checks."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import product
from math import isfinite
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from ..functions import pairwise_distance
from .coordinates import compact_labels, coordinate_dtype, prepare_coordinates
from .distances import strict_contacts

CLASH_RADII = {6: 1.70, 7: 1.55, 8: 1.52, 15: 1.80, 16: 1.80}
CLASH_OVERLAP = 1.5
THIOL_CLASH_CUTOFF = 1.03
_NEIGHBOR_OFFSETS = tuple(offset for offset in product((-1, 0, 1), repeat=3) if offset >= (0, 0, 0))
_MAX_PAIR_BATCH = 500_000


class StereochemistryResult(NamedTuple):
    r"""Per-atom keep mask and Boolean evidence on the supplied bond, angle, and clash rows."""

    keep: Tensor
    bad_bonds: Tensor
    bad_angles: Tensor
    clashes: Tensor


def measure_restraints(coordinates: Tensor, indices: Tensor) -> Tensor:
    r"""
    Measure bond lengths for pairs or angles in degrees for triples.

    An angle row lists its central atom second. An unobserved atom or a
    zero-length angle segment leaves its measurement undefined (``NaN``).
    """
    out_dtype = coordinate_dtype(coordinates)
    (coordinates,) = prepare_coordinates(coordinates)
    if indices.ndim != 2 or indices.shape[-1] not in (2, 3):
        raise ValueError("Restraint rows must contain two or three atom indices")
    rows = _index_table(indices, indices.shape[-1], coordinates.device)
    return _measure_restraints(coordinates, rows).to(out_dtype)


def outside_restraint_tolerance(value: Tensor, mean: Tensor, std: Tensor, tolerance: float) -> Tensor:
    r"""Identify defined measurements deviating by more than tolerance times their standard deviation."""
    work_dtype = torch.promote_types(value.dtype, torch.float32)
    work_value = value.to(dtype=work_dtype)
    mean = torch.broadcast_to(mean.to(device=value.device, dtype=work_dtype), value.shape)
    std = torch.broadcast_to(std.to(device=value.device, dtype=work_dtype), value.shape)
    return torch.isfinite(mean) & torch.isfinite(std) & (std >= 0) & ((work_value - mean).abs() > tolerance * std)


@torch.no_grad()
def stereochemistry(
    coordinates: Tensor,
    residue_index: Tensor,
    backbone_mask: Tensor,
    *,
    bond_indices: Tensor,
    bond_mean: Tensor,
    bond_std: Tensor,
    angle_indices: Tensor,
    angle_mean: Tensor,
    angle_std: Tensor,
    clash_indices: Tensor,
    clash_cutoff: float | Tensor,
    atom_mask: Tensor | None = None,
    restraint_measurements: tuple[Tensor, Tensor] | None = None,
    bond_tolerance: float = 12.0,
    angle_tolerance: float = 12.0,
) -> StereochemistryResult:
    r"""
    Evaluate prepared geometry rows and derive the residue stereochemistry mask.

    Coordinates have shape ``[..., N, 3]`` in angstroms. The optional atom
    mask broadcasts to ``[..., N]``, and nonfinite coordinates are absent.
    ``residue_index`` identifies the residue of each atom, with distinct
    identifiers across chains. ``backbone_mask`` identifies backbone atoms
    on the same axis. Both are one-dimensional.

    Bonds and clashes are atom pairs, and angles are atom triples with the
    central atom in the middle. Row indices are zero-based. Bond statistics
    and clash cutoffs are in angstroms, and angle statistics are in degrees.
    Parameter tensors broadcast to the corresponding batch and row axes.
    Bond and angle deviations strictly greater than the tolerance times the
    standard deviation are flagged. Clashes are strictly below the supplied
    cutoff. An absent atom, undefined angle, or nonfinite parameter cannot
    provide evidence. Parameter lookup, clash-pair exclusions, and choice of
    eligible atoms are caller responsibilities. ``restraint_measurements``
    can reuse bond lengths and angles from ``measure_restraints`` when
    selecting parameter sets for these same coordinates and rows. Eligibility
    is still evaluated against ``atom_mask``.

    A violation marks all atoms in its row. A residue flagged on a backbone
    atom is dropped entirely. A residue flagged only on a nonbackbone atom
    retains its backbone. The keep mask includes only present eligible atoms.
    The result's evidence masks retain the ordering of the input rows.

    Examples:
        >>> import torch
        >>> from ofoldx.metrics import stereochemistry
        >>> coords = torch.tensor([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [1.5, 1.5, 0.0]])
        >>> empty3 = torch.empty((0, 3), dtype=torch.long)
        >>> empty2 = torch.empty((0, 2), dtype=torch.long)
        >>> res = stereochemistry(
        ...     coords, torch.tensor([0, 0, 0]), torch.tensor([True, True, False]),
        ...     bond_indices=torch.tensor([[0, 1]]), bond_mean=torch.tensor([1.5]), bond_std=torch.tensor([0.05]),
        ...     angle_indices=empty3, angle_mean=torch.empty(0), angle_std=torch.empty(0),
        ...     clash_indices=empty2, clash_cutoff=1.0,
        ... )
        >>> res.keep.tolist()
        [True, True, True]
    """
    out_dtype = coordinate_dtype(coordinates)
    (coordinates,) = prepare_coordinates(coordinates)
    if residue_index.shape != (coordinates.shape[-2],) or backbone_mask.shape != residue_index.shape:
        raise ValueError("residue_index and backbone_mask must have one entry per atom")
    if residue_index.dtype not in (torch.int32, torch.int64):
        raise ValueError("residue_index must contain integer identifiers")
    if any(not isfinite(value) or value < 0 for value in (bond_tolerance, angle_tolerance)):
        raise ValueError("Stereochemistry tolerances must be finite and nonnegative")

    device = coordinates.device
    bonds = _index_table(bond_indices, 2, device)
    angles = _index_table(angle_indices, 3, device)
    pairs = _index_table(clash_indices, 2, device)
    present = torch.isfinite(coordinates).all(dim=-1)
    if atom_mask is not None:
        present = present & torch.broadcast_to(atom_mask.to(device=device, dtype=torch.bool), present.shape)

    if restraint_measurements is None:
        bond_length = _measure_restraints(coordinates, bonds).to(out_dtype)
        angle_size = _measure_restraints(coordinates, angles).to(out_dtype)
    else:
        bond_length, angle_size = restraint_measurements
        if bond_length.shape != (*present.shape[:-1], len(bonds)) or angle_size.shape != (
            *present.shape[:-1],
            len(angles),
        ):
            raise ValueError("Restraint measurements must match the coordinate batches and restraint rows")
        work_dtype = torch.promote_types(coordinates.dtype, torch.float32)
        bond_length = bond_length.to(device=device, dtype=work_dtype)
        angle_size = angle_size.to(device=device, dtype=work_dtype)
    bad_bonds = _allowed_atoms(present, bonds) & outside_restraint_tolerance(
        bond_length, bond_mean, bond_std, bond_tolerance
    )
    bad_angles = _allowed_atoms(present, angles) & outside_restraint_tolerance(
        angle_size, angle_mean, angle_std, angle_tolerance
    )

    clashes = present[..., :0]
    if len(pairs):
        first, second = (coordinates.index_select(-2, index) for index in pairs.unbind(dim=-1))
        distance = torch.linalg.vector_norm(first - second, dim=-1)
        if isinstance(clash_cutoff, Tensor):
            cutoff = torch.broadcast_to(clash_cutoff.to(device=device), distance.shape)
            clashes = _allowed_atoms(present, pairs) & cutoff.isfinite() & strict_contacts(distance, cutoff)
        elif isfinite(clash_cutoff):
            clashes = _allowed_atoms(present, pairs) & strict_contacts(distance, clash_cutoff)
        else:
            clashes = torch.zeros_like(distance, dtype=torch.bool)

    keep = _retain_atoms(
        present, residue_index, backbone_mask, ((bonds, bad_bonds), (angles, bad_angles), (pairs, clashes))
    )
    return StereochemistryResult(keep, bad_bonds, bad_angles, clashes)


@torch.inference_mode()
def spatial_clash_pairs(
    coordinates: Tensor,
    bonds: Sequence[tuple[int, int]],
    radii: Tensor,
    thiol: Tensor,
    *,
    required_overlap: float,
    thiol_cutoff: float,
) -> tuple[Tensor, Tensor] | None:
    r"""
    Return ordered noncovalent pairs closer than their cutoff in any frame.

    Coordinates have shape ``[frames, atoms, 3]``. Nonfinite positions and
    nonpositive radii are excluded. Bonds contain ordered atom indices.
    Return ``None`` if the coordinates require a dense search because integer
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
    grid_dtype = torch.promote_types(placed.dtype, torch.float32)
    cell_limit = 2**40 if grid_dtype == torch.float64 else 2**22
    cell = torch.floor(placed.to(grid_dtype) / width)
    minimum, maximum = torch.aminmax(cell, dim=0)
    minima, maxima = minimum.tolist(), maximum.tolist()
    if max(abs(value) for value in minima + maxima) >= cell_limit:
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

        # The half-neighborhood gives left < right across cells and trims same-cell duplicates.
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


def close_clash_pairs(
    coordinates: Tensor,
    bonds: Sequence[tuple[int, int]],
    elements: np.ndarray,
    thiol: np.ndarray,
) -> tuple[Tensor, Tensor]:
    r"""Discover candidate noncovalent atom pairs within Bondi overlap or disulfide cutoffs."""
    n = coordinates.shape[-2]
    radii = coordinates.new_tensor([CLASH_RADII.get(int(z), 0.0) for z in elements])
    sulfurs = torch.as_tensor(thiol, device=coordinates.device)
    max_cutoff = max(THIOL_CLASH_CUTOFF, 2 * max(CLASH_RADII.values()) - CLASH_OVERLAP)
    slack = 16 * torch.finfo(coordinates.dtype).eps * max_cutoff
    if coordinates.is_cuda and n >= 512:
        spatial_pairs = spatial_clash_pairs(
            coordinates,
            bonds,
            radii,
            sulfurs,
            required_overlap=CLASH_OVERLAP - slack,
            thiol_cutoff=THIOL_CLASH_CUTOFF + slack,
        )
        if spatial_pairs is not None:
            pairs, _ = spatial_pairs
            i, j = pairs.unbind(dim=-1)
            cutoff = torch.where(sulfurs[i] & sulfurs[j], THIOL_CLASH_CUTOFF, radii[i] + radii[j] - CLASH_OVERLAP)
            return pairs, cutoff

    axis = torch.arange(n, device=coordinates.device)
    edges = torch.as_tensor(bonds, dtype=torch.long, device=coordinates.device).reshape(-1, 2)
    pairs, thresholds = [], []
    block = max(1, 1_000_000 // (len(coordinates) * n))
    for start in range(0, n, block):
        end = min(n, start + block)
        cutoff = radii[start:end, None] + radii[None, :] - CLASH_OVERLAP
        cutoff = torch.where(sulfurs[start:end, None] & sulfurs[None, :], THIOL_CLASH_CUTOFF, cutoff)
        eligible = (axis[start:end, None] < axis[None, :]) & (radii[start:end, None] > 0) & (radii[None, :] > 0)
        eb = edges[(edges[:, 0] >= start) & (edges[:, 0] < end)]
        eligible[eb[:, 0] - start, eb[:, 1]] = False
        distance = pairwise_distance(coordinates[:, start:end], coordinates)
        i, j = ((distance <= cutoff + slack).any(dim=0) & eligible).nonzero(as_tuple=True)
        pairs.append(torch.stack((i + start, j), dim=-1))
        thresholds.append(cutoff[i, j])
    return torch.cat(pairs), torch.cat(thresholds)


def _index_table(indices: Tensor, width: int, device: torch.device) -> Tensor:
    r"""Normalize a table of atom indices to the coordinates device."""
    if indices.ndim != 2 or indices.shape[-1] != width or indices.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"Expected integer atom indices with shape [rows, {width}]")
    return indices.to(device=device, dtype=torch.int64)


def _allowed_atoms(present: Tensor, rows: Tensor) -> Tensor:
    r"""Require every endpoint of a row to be eligible."""
    return present.index_select(-1, rows.flatten()).unflatten(-1, rows.shape).all(dim=-1)


def _measure_restraints(coordinates: Tensor, rows: Tensor) -> Tensor:
    r"""Measure indexed rows in at least single precision."""
    work_dtype = torch.promote_types(coordinates.dtype, torch.float32)
    work_coordinates = coordinates.to(dtype=work_dtype)
    first, center, *ends = (work_coordinates.index_select(-2, index) for index in rows.unbind(dim=-1))
    left = first - center
    if not ends:
        distance = torch.linalg.vector_norm(left, dim=-1)
        return distance.masked_fill(~(first.isfinite() & center.isfinite()).all(dim=-1), torch.nan)
    (last,) = ends
    right = last - center
    cross_norm = torch.linalg.vector_norm(torch.linalg.cross(left, right), dim=-1)
    size = torch.rad2deg(torch.atan2(cross_norm, (left * right).sum(dim=-1)))
    present = (first.isfinite() & center.isfinite() & last.isfinite()).all(dim=-1)
    defined = present & left.ne(0).any(dim=-1) & right.ne(0).any(dim=-1)
    return size.masked_fill(~defined, torch.nan)


def _retain_atoms(
    present: Tensor, residue_index: Tensor, backbone_mask: Tensor, evidence: tuple[tuple[Tensor, Tensor], ...]
) -> Tensor:
    r"""Apply the per-residue filtering policy to measured row violations."""
    owner = compact_labels(residue_index).to(device=present.device)
    backbone = backbone_mask.to(device=present.device, dtype=torch.bool)
    violations = torch.zeros_like(present, dtype=torch.int32)
    for rows, flags in evidence:
        counts = flags.to(violations.dtype)
        for index in rows.unbind(dim=-1):
            violations.scatter_add_(-1, index.expand_as(counts), counts)

    atom_severity = (violations > 0).to(torch.int32) * (1 + backbone.to(torch.int32))
    residue_severity = torch.zeros_like(atom_severity)
    residue_severity.scatter_reduce_(-1, owner.expand_as(atom_severity), atom_severity, reduce="amax")
    severity = residue_severity.index_select(-1, owner)
    return present & ((severity == 0) | ((severity == 1) & backbone))
