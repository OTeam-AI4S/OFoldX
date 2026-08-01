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

r"""Distance and orientation transforms for the 44-channel nucleic acid template convention."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from ..geometry import bond_angle, reconstruct_beta_carbon, stabilized_dihedral_angle
from .pair import (
    DISTANCE_STEP,
    MIN_DISTANCE,
    NUM_ANGLE_BINS,
    NUM_DISTANCE_BINS,
    _pair_geometry,
    encode_template_pairs,
)


def template_pair_features(template_coordinates: Tensor, pair_mask: Tensor) -> Tensor:
    r"""Encode N, CA and C coordinates in the first three slots of each template residue.

    Inputs have shapes ``(B, T, N, A, 3)`` and ``(B, T, N, N)``. The output has shape
    ``(B, T, N, N, 44)``. The mask scales the features and supplies the last channel.
    """
    geometry = pair_geometry(template_coordinates.flatten(0, 1))
    return encode_template_pairs(geometry.unflatten(0, template_coordinates.shape[:2]), pair_mask)


def pair_geometry(coordinates: Tensor) -> Tensor:
    r"""Return beta-carbon distance and omega, theta and phi angles of shape ``(B, N, N, 4)``.

    The input has shape ``(B, N, A, 3)``. Self-pairs and distances of at least 20 Angstrom
    receive distance 999.9 and zero angles. NaN distances and angles become zero.
    """
    nitrogen, alpha_carbon, carbon = coordinates[..., :3, :].unbind(-2)
    beta_carbon = reconstruct_beta_carbon(nitrogen, alpha_carbon, carbon)
    return _pair_geometry(nitrogen, alpha_carbon, beta_carbon, dihedral=stabilized_dihedral_angle, angle=bond_angle)


def pair_geometry_bins(geometry: Tensor, *, pair_mask: Tensor | None = None) -> Tensor:
    r"""Round to nearest training bin centers with ties to even, returning integer labels.

    These labels use a distinct boundary convention from the template one-hot. Masked
    or distant pairs receive the extra class of each channel.
    """
    distances, omega, theta, phi = geometry.unbind(-1)
    distance_bins = torch.round((distances - MIN_DISTANCE - DISTANCE_STEP / 2) / DISTANCE_STEP)
    distance_bins = distance_bins.clamp(0, NUM_DISTANCE_BINS)
    if pair_mask is not None:
        distance_bins = distance_bins.masked_fill(~pair_mask.bool(), NUM_DISTANCE_BINS)
    missing = distance_bins == NUM_DISTANCE_BINS
    step = 2 * math.pi / NUM_ANGLE_BINS
    omega_bins = torch.round((omega + math.pi - step / 2) / step).masked_fill(missing, NUM_ANGLE_BINS)
    theta_bins = torch.round((theta + math.pi - step / 2) / step).masked_fill(missing, NUM_ANGLE_BINS)
    phi_bins = torch.round((phi - step / 2) / step).masked_fill(missing, NUM_ANGLE_BINS // 2)
    return torch.stack((distance_bins, omega_bins, theta_bins, phi_bins), dim=-1).long()
