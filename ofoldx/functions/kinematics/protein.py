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

r"""Distance and orientation transforms for the protein 44-channel template convention."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from ..geometry import virtual_beta_carbon
from .pair import (
    NUM_ANGLE_BINS,
    NUM_DISTANCE_BINS,
    _pair_geometry,
    distogram_bins,
    encode_template_pairs,
)


def normalize_quaternions(quaternions: Tensor) -> Tensor:
    r"""Normalize quaternions along the final dimension."""
    return quaternions / torch.sqrt(torch.sum(quaternions * quaternions, dim=-1, keepdim=True).clamp(min=1e-12))


def quaternions_to_rotations(quaternions: Tensor) -> Tensor:
    r"""Convert quaternion vectors to rotation matrices."""
    rotations = torch.zeros((*quaternions.shape[:-1], 3, 3), device=quaternions.device, dtype=quaternions.dtype)
    w, x, y, z = quaternions[..., 0], quaternions[..., 1], quaternions[..., 2], quaternions[..., 3]
    rotations[..., 0, 0] = w * w + x * x - y * y - z * z
    rotations[..., 0, 1] = 2 * x * y - 2 * w * z
    rotations[..., 0, 2] = 2 * x * z + 2 * w * y
    rotations[..., 1, 0] = 2 * x * y + 2 * w * z
    rotations[..., 1, 1] = w * w - x * x + y * y - z * z
    rotations[..., 1, 2] = 2 * y * z - 2 * w * x
    rotations[..., 2, 0] = 2 * x * z - 2 * w * y
    rotations[..., 2, 1] = 2 * y * z + 2 * w * x
    rotations[..., 2, 2] = w * w - x * x - y * y + z * z
    return rotations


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
    nitrogen, alpha_carbon = coordinates[..., 0, :], coordinates[..., 1, :]
    beta_carbon = virtual_beta_carbon(*coordinates[..., :3, :].unbind(-2))
    return _pair_geometry(nitrogen, alpha_carbon, beta_carbon, dihedral=_dihedral, angle=_angle)


def pair_geometry_bins(geometry: Tensor) -> Tensor:
    r"""Bucketize protein distances and radians into right-inclusive unsigned byte labels."""
    distances, omega, theta, phi = geometry.unbind(-1)
    distance_bins = distogram_bins(distances)
    missing = distance_bins == NUM_DISTANCE_BINS
    step = 2 * math.pi / NUM_ANGLE_BINS
    full_turn = torch.linspace(-math.pi + step, math.pi, NUM_ANGLE_BINS, dtype=geometry.dtype, device=geometry.device)
    half_turn = torch.linspace(step, math.pi, NUM_ANGLE_BINS // 2, dtype=geometry.dtype, device=geometry.device)
    omega_bins = torch.bucketize(omega.contiguous(), full_turn).masked_fill(missing, NUM_ANGLE_BINS)
    theta_bins = torch.bucketize(theta.contiguous(), full_turn).masked_fill(missing, NUM_ANGLE_BINS)
    phi_bins = torch.bucketize(phi.contiguous(), half_turn).masked_fill(missing, NUM_ANGLE_BINS // 2)
    return torch.stack((distance_bins, omega_bins, theta_bins, phi_bins), dim=-1).to(torch.uint8)


def _angle(first: Tensor, center: Tensor, last: Tensor) -> Tensor:
    left = first - center
    right = last - center
    left = left / (torch.norm(left, dim=-1, keepdim=True) + 1e-8)
    right = right / (torch.norm(right, dim=-1, keepdim=True) + 1e-8)
    return torch.acos(torch.sum(left * right, dim=-1).clamp(-1.0, 1.0))


def _dihedral(first: Tensor, second: Tensor, third: Tensor, fourth: Tensor) -> Tensor:
    # The protein convention regularizes the bond length only, then takes the unshifted atan2.
    axis = third - second
    axis = axis / (torch.norm(axis, dim=-1, keepdim=True) + 1e-8)
    left = first - second
    right = fourth - third
    left = left - torch.sum(left * axis, dim=-1, keepdim=True) * axis
    right = right - torch.sum(right * axis, dim=-1, keepdim=True) * axis
    cosine = torch.sum(left * right, dim=-1)
    sine = torch.sum(torch.cross(axis, left, dim=-1) * right, dim=-1)
    return torch.atan2(sine, cosine)
