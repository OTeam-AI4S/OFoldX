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

r"""Shared distance and orientation encoding for 44-channel template features."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import Tensor

from ..geometry import pairwise_distance

MIN_DISTANCE = 2.0
MAX_DISTANCE = 20.0
NUM_DISTANCE_BINS = 36
DISTANCE_STEP = (MAX_DISTANCE - MIN_DISTANCE) / NUM_DISTANCE_BINS
NUM_ANGLE_BINS = 36
_MISSING_DISTANCE = 999.9


def distogram_bins(distances: Tensor) -> Tensor:
    r"""Assign distances to right-inclusive half-Angstrom bins with upper bounds 2.5 to 20.

    The overflow class is 36. Templates map distances of exactly 20 to overflow before bucketing.
    """
    upper_bounds = torch.linspace(
        MIN_DISTANCE + DISTANCE_STEP, MAX_DISTANCE, NUM_DISTANCE_BINS, dtype=distances.dtype, device=distances.device
    )
    return torch.bucketize(distances.contiguous(), upper_bounds)


def encode_template_pairs(geometry: Tensor, pair_mask: Tensor) -> Tensor:
    r"""Encode the 37 distance channels, orientation sines and cosines, and pair mask."""
    distances = F.one_hot(distogram_bins(geometry[..., 0]), num_classes=NUM_DISTANCE_BINS + 1).to(dtype=geometry.dtype)
    angles = geometry[..., 1:]
    orientation = torch.cat((angles.sin(), angles.cos()), dim=-1)
    mask = pair_mask.unsqueeze(-1)
    return torch.cat((distances * mask, orientation * mask, mask), dim=-1)


def _pair_geometry(
    nitrogen: Tensor,
    alpha_carbon: Tensor,
    beta_carbon: Tensor,
    *,
    dihedral: Callable[[Tensor, Tensor, Tensor, Tensor], Tensor],
    angle: Callable[[Tensor, Tensor, Tensor], Tensor],
) -> Tensor:
    r"""Evaluate the family's angles only for non-diagonal pairs within the distance cutoff."""
    distances = pairwise_distance(beta_carbon)
    diagonal = torch.eye(distances.shape[-1], device=distances.device, dtype=distances.dtype)
    distances = distances + _MISSING_DISTANCE * diagonal
    batch, source, target = torch.where(distances < MAX_DISTANCE)
    # Keep each orientation's gather independent to preserve per-angle gradient accumulation.
    geometry = distances.new_zeros((*distances.shape, 4))
    geometry[..., 0] = distances.masked_fill(distances >= MAX_DISTANCE, _MISSING_DISTANCE)
    geometry[batch, source, target, 1] = dihedral(
        alpha_carbon[batch, source], beta_carbon[batch, source], beta_carbon[batch, target], alpha_carbon[batch, target]
    )
    geometry[batch, source, target, 2] = dihedral(
        nitrogen[batch, source], alpha_carbon[batch, source], beta_carbon[batch, source], beta_carbon[batch, target]
    )
    geometry[batch, source, target, 3] = angle(
        alpha_carbon[batch, source], beta_carbon[batch, source], beta_carbon[batch, target]
    )
    return geometry.nan_to_num()
