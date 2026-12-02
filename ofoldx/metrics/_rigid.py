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

r"""Precision and observation handling for coordinate metrics with a rigid fit."""

import torch
from torch import Tensor

from ..modules.geometry import apply_rigid_transform, rigid_alignment_transform


def paired_observations(source: Tensor, target: Tensor) -> Tensor:
    r"""Select corresponding positions with finite coordinates on both sides."""
    return (torch.isfinite(source) & torch.isfinite(target)).all(dim=-1)


def align_coordinates(source: Tensor, target: Tensor, fit_mask: Tensor, *, coordinates: Tensor | None = None) -> Tensor:
    r"""Fit selected paired points and apply the transform to prepared coordinates."""
    points = source if coordinates is None else coordinates
    with torch.autocast(source.device.type, enabled=False):
        rotation, source_center, target_center = rigid_alignment_transform(
            source=source, target=target, weight=fit_mask.to(dtype=source.dtype), backend="eager"
        )
        return apply_rigid_transform(points - source_center, rotation, target_center.squeeze(-2))


def measured_rmsd(aligned: Tensor, target: Tensor, selected: Tensor, paired: Tensor) -> Tensor:
    r"""Measure RMSD on selected points, requiring finite coordinates for each selected pair."""
    count = selected.sum(dim=-1)
    square_error = (aligned - target).square().sum(dim=-1).masked_fill(~selected, 0)
    score = (square_error.sum(dim=-1) / count.clamp_min(1)).sqrt()
    valid = (count > 0) & (paired | ~selected).all(dim=-1)
    return score.masked_fill(~valid, float("nan"))
