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

r"""All-atom distance and orientation tensors for 68-channel template features."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

from ..geometry import bond_angle, pairwise_distance, reconstruct_beta_carbon, stabilized_dihedral_angle

_DISTANCE_CUTOFF = 20.0
_MISSING_DISTANCE = 999.9
_BINS_PER_RANGE = 30
_OVERFLOW_BIN = 2 * _BINS_PER_RANGE


def template_pair_features(template_coordinates: Tensor, pair_mask: Tensor, *, use_cbeta: bool = False) -> Tensor:
    r"""Encode template pairs as 61 distance classes, six orientation features and a mask.

    ``template_coordinates`` has shape ``(B, T, N, A, 3)`` with N, CA and C in the first three
    slots. The ``(B, T, N, N)`` pair mask scales all features and supplies the last channel.
    The distance one-hot uses the coordinate dtype. The orientation channels also use it.
    """
    geometry = pair_geometry(template_coordinates.flatten(0, 1), use_cbeta=use_cbeta)
    geometry = geometry.unflatten(0, template_coordinates.shape[:2])
    distances = F.one_hot(distogram_bins(geometry[..., 0]), num_classes=_OVERFLOW_BIN + 1).to(dtype=geometry.dtype)
    angles = geometry[..., 1:]
    orientation = torch.cat((angles.sin(), angles.cos()), dim=-1)
    mask = pair_mask.unsqueeze(-1)
    return torch.cat((distances * mask, orientation * mask, mask), dim=-1)


def pair_geometry(coordinates: Tensor, *, use_cbeta: bool = False) -> Tensor:
    r"""Return distance in Angstrom and omega, theta, phi in radians for each ordered pair.

    Input shape is ``(B, N, A, 3)`` and output shape is ``(B, N, N, 4)``. Distances use CA by
    default or reconstructed CB when requested. Self-pairs, missing distances and distances
    of at least 20 Angstrom receive distance 999.9 and zero angles.
    """
    nitrogen, alpha_carbon, carbon = coordinates[..., :3, :].unbind(-2)
    beta_carbon = reconstruct_beta_carbon(nitrogen, alpha_carbon, carbon)
    positions = beta_carbon if use_cbeta else alpha_carbon
    distances = pairwise_distance(positions)
    diagonal = torch.eye(distances.shape[-1], dtype=torch.bool, device=coordinates.device)
    valid = (distances < _DISTANCE_CUTOFF) & ~diagonal
    batch, source, target = torch.where(valid)
    source_alpha = alpha_carbon[batch, source]
    source_beta = beta_carbon[batch, source]
    target_beta = beta_carbon[batch, target]
    omega = stabilized_dihedral_angle(source_alpha, source_beta, target_beta, alpha_carbon[batch, target])
    theta = stabilized_dihedral_angle(nitrogen[batch, source], source_alpha, source_beta, target_beta)
    phi = bond_angle(source_alpha, source_beta, target_beta)
    geometry = coordinates.new_zeros((*distances.shape, 4))
    geometry[..., 0] = distances.masked_fill(~valid, _MISSING_DISTANCE)
    geometry[batch, source, target, 1:] = torch.stack((omega, theta, phi), dim=-1).to(coordinates.dtype)
    return geometry.nan_to_num()


def distogram_bins(distances: Tensor) -> Tensor:
    r"""Return zero-based distance classes using two grids of right-inclusive upper bounds.

    The grids span 1 to 4 and 4 to 20 Angstrom, each with 30 bins. The final class holds
    missing and over-range distances. Exactly 20 belongs to the last finite bin when
    supplied directly. ``pair_geometry`` applies its strict cutoff before binning.
    """
    min_distance, split_distance = 1.0, 4.0
    near_step = (split_distance - min_distance) / _BINS_PER_RANGE
    far_step = (_DISTANCE_CUTOFF - split_distance) / _BINS_PER_RANGE
    near = torch.linspace(
        min_distance + near_step, split_distance, _BINS_PER_RANGE, dtype=distances.dtype, device=distances.device
    )
    far = torch.linspace(
        split_distance + far_step, _DISTANCE_CUTOFF, _BINS_PER_RANGE, dtype=distances.dtype, device=distances.device
    )
    return torch.bucketize(distances.nan_to_num(nan=_MISSING_DISTANCE).contiguous(), torch.cat((near, far)))


def pair_geometry_bins(geometry: Tensor, *, pair_mask: Tensor | None = None) -> Tensor:
    r"""Discretize distance, omega, theta and phi on the last axis.

    Full-turn angles have 36 bins and phi has 18. Masked and out-of-range pairs receive
    the extra class of each channel. Pass a same-chain mask to exclude inter-chain pairs.
    """
    distances, omega, theta, phi = geometry.unbind(-1)
    distance_bins = distogram_bins(distances)
    if pair_mask is not None:
        distance_bins = distance_bins.masked_fill(~pair_mask.bool(), _OVERFLOW_BIN)
    missing = distance_bins == _OVERFLOW_BIN
    num_angle_bins = 36
    step = 2 * math.pi / num_angle_bins
    omega_bins = torch.round((omega + math.pi - step / 2) / step)
    theta_bins = torch.round((theta + math.pi - step / 2) / step)
    phi_bins = torch.round((phi - step / 2) / step)
    return torch.stack(
        (
            distance_bins,
            omega_bins.masked_fill(missing, num_angle_bins),
            theta_bins.masked_fill(missing, num_angle_bins),
            phi_bins.masked_fill(missing, num_angle_bins // 2),
        ),
        dim=-1,
    ).long()
