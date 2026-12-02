# OFoldX
# Copyright (C) 2026-Present  Valhalla Technology
#
# This file is part of OFoldX.
#
# OFoldX is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
#
# For additional terms and clarifications, please refer to our License FAQ at:
# <https://ofoldx.valtech.ai/about/license-faq/>.

r"""Private moments for scoring many rigid fits over a fixed correspondence."""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor


def _orientation(matrix: Tensor) -> Tensor:
    """Return the determinant sign of an orthogonal 3x3 matrix."""
    return (torch.linalg.cross(matrix[..., 0, :], matrix[..., 1, :]) * matrix[..., 2, :]).sum(dim=-1).sign()


class _RigidFitMoments(NamedTuple):
    source: Tensor
    target: Tensor
    points: Tensor
    extent_squared: Tensor
    large_coordinates: Tensor

    @classmethod
    def from_coordinates(cls, source: Tensor, target: Tensor, paired: Tensor) -> _RigidFitMoments:
        """Prepare pairwise products once for these finite FP64 traces."""
        unpaired = ~paired.unsqueeze(-1)
        count = paired.sum(dim=-1, keepdim=True).clamp_min(1).unsqueeze(-1)
        source = source.masked_fill(unpaired, 0)
        target = target.masked_fill(unpaired, 0)
        large = torch.maximum(source.abs().amax(dim=(-2, -1)), target.abs().amax(dim=(-2, -1))) > 100_000
        source = source.masked_fill(large[..., None, None], 0)
        target = target.masked_fill(large[..., None, None], 0)
        source = (source - source.sum(dim=-2, keepdim=True) / count).masked_fill(unpaired, 0)
        target = (target - target.sum(dim=-2, keepdim=True) / count).masked_fill(unpaired, 0)
        extent = torch.maximum(source.abs().amax(dim=(-2, -1)), target.abs().amax(dim=(-2, -1)))
        products = (target.unsqueeze(-1) * source.unsqueeze(-2)).flatten(-2)
        return cls(source, target, torch.cat((source, target, products), dim=-1), extent.square(), large)

    def squared_distances(self, weights: Tensor) -> tuple[Tensor, Tensor]:
        """Fit broadcast fragment weights and flag numerically sensitive rotations."""
        count = weights.sum(dim=-1, keepdim=True).clamp_min(1)
        averages = (weights.to(self.points) @ self.points) / count
        source_center, target_center, products = averages.split((3, 3, 9), dim=-1)
        covariance = products.unflatten(-1, (3, 3)) - target_center.unsqueeze(-1) * source_center.unsqueeze(-2)
        left, singular, right = torch.linalg.svd(covariance)
        sign = _orientation(left) * _orientation(right)
        corrected = torch.cat((right[..., :2, :], right[..., 2:, :] * sign[..., None, None]), dim=-2)
        rotation = left @ corrected
        centered = self.source.unsqueeze(-3) - source_center.unsqueeze(-2)
        aligned = centered @ rotation.mT + target_center.unsqueeze(-2)
        squared = (aligned - self.target.unsqueeze(-3)).square().sum(dim=-1)

        # Moment subtraction is ill-conditioned when the fitted points have
        # little spread relative to the complete trace. The rotation is also
        # non-unique at a rank-one covariance or a tied reflection correction.
        tolerance = 1e-10 * self.extent_squared.unsqueeze(-1)
        uncertain = (singular[..., 1] <= tolerance) | ((sign < 0) & (singular[..., 1] - singular[..., 2] <= tolerance))
        return squared, uncertain
