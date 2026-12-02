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

r"""Geometric stereochemistry checks on a prepared atom layout."""

from __future__ import annotations

from math import isfinite
from typing import NamedTuple

import torch
from torch import Tensor

from ._coordinates import compact_labels, prepare_coordinates


class StereochemistryResult(NamedTuple):
    r"""Per-atom keep mask and Boolean evidence on the supplied bond, angle and clash rows."""

    keep: Tensor
    bad_bonds: Tensor
    bad_angles: Tensor
    clashes: Tensor


def _index_table(indices: Tensor, width: int, device: torch.device) -> Tensor:
    if indices.ndim != 2 or indices.shape[-1] != width or indices.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"Expected integer atom indices with shape [rows, {width}]")
    return indices.to(device=device, dtype=torch.int64)


def _allowed_atoms(present: Tensor, rows: Tensor) -> Tensor:
    return present.index_select(-1, rows.flatten()).unflatten(-1, rows.shape).all(dim=-1)


def _distance(coordinates: Tensor, rows: Tensor) -> Tensor:
    first, second = (coordinates.index_select(-2, index) for index in rows.unbind(dim=-1))
    return torch.linalg.vector_norm(first - second, dim=-1)


def _outside_tolerance(value: Tensor, mean: Tensor, std: Tensor, tolerance: float) -> Tensor:
    mean = torch.broadcast_to(mean.to(value), value.shape)
    std = torch.broadcast_to(std.to(value), value.shape)
    return torch.isfinite(mean) & torch.isfinite(std) & (std >= 0) & ((value - mean).abs() > tolerance * std)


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
    bond_tolerance: float = 12.0,
    angle_tolerance: float = 12.0,
) -> StereochemistryResult:
    r"""Evaluate prepared geometry rows and derive the residue stereochemistry mask.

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
    cutoff. An absent atom, undefined angle or nonfinite parameter cannot
    provide evidence. Parameter lookup, clash-pair exclusions and choice of
    eligible atoms are caller responsibilities.

    A violation marks all atoms in its row. A residue flagged on a backbone
    atom is dropped entirely. A residue flagged only on a nonbackbone atom
    retains its backbone. The keep mask includes only present eligible atoms.
    The result's evidence masks retain the ordering of the input rows.
    """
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
    owner = compact_labels(residue_index).to(device=device)
    backbone = backbone_mask.to(device=device, dtype=torch.bool)
    cutoff = torch.as_tensor(clash_cutoff, device=device, dtype=coordinates.dtype)
    present = torch.isfinite(coordinates).all(dim=-1)
    if atom_mask is not None:
        present = present & torch.broadcast_to(atom_mask.to(device=device, dtype=torch.bool), present.shape)

    bond_length = _distance(coordinates, bonds)
    bad_bonds = _allowed_atoms(present, bonds) & _outside_tolerance(bond_length, bond_mean, bond_std, bond_tolerance)

    first, center, last = (coordinates.index_select(-2, index) for index in angles.unbind(dim=-1))
    left, right = first - center, last - center
    cross_norm = torch.linalg.vector_norm(torch.linalg.cross(left, right), dim=-1)
    angle_size = torch.rad2deg(torch.atan2(cross_norm, (left * right).sum(dim=-1)))
    defined = left.ne(0).any(dim=-1) & right.ne(0).any(dim=-1)
    bad_angles = (
        _allowed_atoms(present, angles)
        & defined
        & _outside_tolerance(angle_size, angle_mean, angle_std, angle_tolerance)
    )

    clash_distance = _distance(coordinates, pairs)
    cutoff = torch.broadcast_to(cutoff, clash_distance.shape)
    clashes = _allowed_atoms(present, pairs) & torch.isfinite(cutoff) & (clash_distance < cutoff)

    violations = torch.zeros_like(present, dtype=torch.int32)
    for rows, flags in ((bonds, bad_bonds), (angles, bad_angles), (pairs, clashes)):
        counts = flags.to(violations.dtype)
        for index in rows.unbind(dim=-1):
            violations.scatter_add_(-1, index.expand_as(counts), counts)

    atom_severity = (violations > 0).to(torch.int32) * (1 + backbone.to(torch.int32))
    residue_severity = torch.zeros_like(atom_severity)
    residue_severity.scatter_reduce_(-1, owner.expand_as(atom_severity), atom_severity, reduce="amax")
    severity = residue_severity.index_select(-1, owner)
    keep = present & ((severity == 0) | ((severity == 1) & backbone))
    return StereochemistryResult(keep, bad_bonds, bad_angles, clashes)
