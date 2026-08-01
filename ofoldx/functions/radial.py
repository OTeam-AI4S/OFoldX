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

r"""Radial basis helpers."""

from __future__ import annotations

import torch
from torch import Tensor


def gaussian_radial_basis(distances: Tensor, centers: Tensor, width: float | Tensor) -> Tensor:
    r"""
    Expand scalar distances as ``exp(-((distance - center) / width)**2)``.

    Centers occupy the output feature axis; width broadcasts with that axis.
    Coordinates, centers and width retain ordinary PyTorch dtype promotion.
    """
    return torch.exp(-(((distances.unsqueeze(-1) - centers) / width) ** 2))


def radial_basis(
    distances: Tensor,
    num_bins: int = 16,
    lower_bound: float = 2.0,
    upper_bound: float = 22.0,
    *,
    width: float | None = None,
) -> Tensor:
    r"""
    Expand distances over evenly spaced Gaussian radial-basis centers.

    Centers are ``num_bins`` points spanning ``[lower_bound, upper_bound]`` inclusive, and the shared
    default width is ``(upper_bound - lower_bound) / num_bins``. This is the range divided by
    the bin count, not the spacing between centers. An explicit ``width`` selects another
    Gaussian scale without changing the centers.

    Args:
        distances: Distances of any shape `[...]`, in Angstrom.
        num_bins: Number of radial-basis centers.
        lower_bound: First center, in Angstrom.
        upper_bound: Last center, in Angstrom.
        width: Gaussian width, in Angstrom. ``None`` uses the range divided by the bin count.

    Returns:
        Radial-basis features `[..., num_bins]`.

    Examples:
        >>> import torch
        >>> from ofoldx.functions import radial_basis
        >>> radial_basis(torch.tensor([2.0]), num_bins=4, lower_bound=2.0, upper_bound=10.0).shape
        torch.Size([1, 4])
        >>> float(radial_basis(torch.tensor([2.0]), num_bins=4, lower_bound=2.0, upper_bound=10.0)[0, 0])
        1.0
    """
    centers = torch.linspace(
        lower_bound,
        upper_bound,
        num_bins,
        device=distances.device,
        dtype=distances.dtype,
    )
    if width is None:
        width = (upper_bound - lower_bound) / num_bins
    return gaussian_radial_basis(distances, centers, width)


def uniform_radial_basis(
    distances: Tensor, min_distance: float = 0.0, num_basis: int = 64, width: float = 0.5
) -> Tensor:
    r"""Expand distances into Gaussian features with both center spacing and width set to ``width``."""
    max_distance = min_distance + (num_basis - 1) * width
    dtype = distances.dtype if distances.dtype.is_floating_point or distances.dtype.is_complex else None
    centers = torch.linspace(min_distance, max_distance, num_basis, device=distances.device, dtype=dtype)
    return gaussian_radial_basis(distances, centers, width)
