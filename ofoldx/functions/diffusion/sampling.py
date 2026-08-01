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

r"""Tensor operations for diffusion sampling."""

from __future__ import annotations

import math

import torch
from torch import Tensor


def reverse_ve_step(
    score: Tensor,
    *,
    sigma: Tensor | float,
    sigma_min: float,
    sigma_max: float,
    dt: Tensor | float,
    noise: Tensor | None = None,
    ode: bool = False,
    temperature: float = 1.0,
    temp_psi: float = 0.0,
    temp_sigma_data: float = 0.5,
) -> Tensor:
    r"""
    Compute one reverse variance-exploding diffusion or probability-flow ODE step.

    Args:
        score: Predicted score tensor.
        sigma: Current noise standard deviation.
        sigma_min: Minimum noise standard deviation of the geometric schedule.
        sigma_max: Maximum noise standard deviation of the geometric schedule.
        dt: Reverse time step size.
        noise: Standard-normal noise tensor. ``None`` uses zeros.
        ode: Omit stochastic noise. At unit temperature this uses the probability-flow
            half-step. A non-unit temperature retains its own drift coefficient.
        temperature: Score temperature scale; values other than one apply
            temperature and ``temp_psi`` damping with ``temp_sigma_data``.
        temp_psi: Noise-injection damping factor used with temperature scaling.
        temp_sigma_data: Geometric interpolation weight for the temperature data scale.

    Returns:
        The score step update with the score tensor's shape.
    """
    diffusion_scale = sigma * math.sqrt(2.0 * math.log(sigma_max / sigma_min))
    if temperature == 1.0:
        drift = (0.5 if ode else 1.0) * diffusion_scale**2 * dt * score
        noise_variance = dt
    else:
        sigma_data = math.exp(temp_sigma_data * math.log(sigma_max) + (1 - temp_sigma_data) * math.log(sigma_min))
        weight = (sigma_data + sigma) / (sigma_data + sigma / temperature)
        drift = diffusion_scale**2 * dt * (weight + temperature * temp_psi / 2) * score
        noise_variance = dt * (1 + temp_psi)
    if ode or noise is None:
        return drift
    noise_std = noise_variance.sqrt() if isinstance(noise_variance, Tensor) else math.sqrt(noise_variance)
    return drift + diffusion_scale * noise_std * noise


def draw_normal(
    size: tuple[int, ...] | torch.Size,
    *,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator | None,
) -> Tensor:
    r"""Draw standard-normal values from ``generator`` and place them on ``device``."""
    random_device = device if generator is None else generator.device
    return torch.randn(
        size,
        device=random_device,
        dtype=dtype,
        generator=generator,
    ).to(device)


def draw_normal_like(reference: Tensor, generator: torch.Generator | None) -> Tensor:
    r"""
    Draw standard-normal values with the reference layout on the generator device.

    Restore the reference device after drawing; dtype and memory layout follow
    ``empty_like(reference)``.
    """
    random_device = reference.device if generator is None else generator.device
    return torch.empty_like(reference, device=random_device).normal_(generator=generator).to(reference.device)


def atom_mask_for_coordinates(atom_mask: Tensor, coordinates: Tensor) -> Tensor:
    r"""
    Broadcast ``atom_mask`` to align with the atom and coordinate axes of ``coordinates``.

    Args:
        atom_mask: Validity mask whose last axis must match the atom axis of ``coordinates``.
        coordinates: Coordinate tensor of shape `[..., N_atom, 3]`.

    Returns:
        The mask reshaped to `[..., N_atom, 1]`.

    """
    while atom_mask.dim() < coordinates.dim() - 1:
        atom_mask = atom_mask.unsqueeze(-2)
    return atom_mask.unsqueeze(-1)
