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

r"""Coordinate EDM sampler variants."""

from __future__ import annotations

import torch
from torch import Tensor

from ..types import StepDenoiseFn
from .sampler import CoordinateEdmSampler


class HeunCoordinateEdmSampler(CoordinateEdmSampler):
    r"""
    EDM sampler whose steps follow Heun's second-order method.

    After the Euler prediction the denoiser runs once more at the predicted coordinates, and the step
    advances along the mean of the two derivatives. A step ending at zero noise stays an Euler step
    because the derivative there is undefined.
    """

    def _correct(
        self,
        denoise: StepDenoiseFn,
        noisy_coordinates: Tensor,
        next_coordinates: Tensor,
        derivative: Tensor,
        *,
        step_size: Tensor,
        sigma_next: Tensor,
        condition_coordinates: Tensor | None,
        condition_mask: Tensor | None,
        is_terminal: bool,
    ) -> Tensor:
        if is_terminal and (self.scheduler.terminal_zero or self.scheduler.min_noise_level == 0):
            return next_coordinates
        level_shape = next_coordinates.shape[:-2]
        next_noise_level = sigma_next.reshape((1,) * len(level_shape)).expand(level_shape)
        next_denoised_coordinates = denoise(next_coordinates, next_noise_level)
        next_derivative = self._derivative(next_coordinates, next_denoised_coordinates, next_noise_level)
        next_coordinates = noisy_coordinates + step_size[..., None, None] * 0.5 * (derivative + next_derivative)
        if condition_mask is not None and condition_coordinates is not None:
            next_coordinates = self._apply_condition(next_coordinates, condition_coordinates, condition_mask)
        return next_coordinates


class UnaugmentedCoordinateEdmSampler(CoordinateEdmSampler):
    r"""
    EDM sampler that keeps one coordinate frame throughout: no step centers, rotates, or translates the
    coordinates.
    """

    def _augment(
        self,
        coordinates: Tensor,
        *,
        atom_mask: Tensor | None,
        generator: torch.Generator | None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor, Tensor] | None]:
        del atom_mask, generator
        return coordinates, None
