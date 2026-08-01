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

r"""Elucidated-diffusion-model preconditioning."""

from __future__ import annotations

import torch
from torch import Tensor

from .sampling import draw_normal


def lognormal_training_noise(
    batch_size: int,
    *,
    sigma_data: float,
    log_mean: float,
    log_std: float,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator | None = None,
) -> Tensor:
    r"""
    Draw EDM training noise levels from the configured log-normal law.

    Draw on the supplied generator's device, then place the normal samples on
    the requested output device before applying the physical noise scale.
    """
    normal = draw_normal((batch_size,), device=device, dtype=dtype, generator=generator)
    return sigma_data * (log_mean + log_std * normal).exp()


def edm_loss_weight(noise_level: Tensor, sigma_data: float) -> Tensor:
    r"""
    Return the EDM loss weight ``1 / c_out(sigma)**2``.

    Args:
        noise_level: Per-sample noise standard deviations.
        sigma_data: Data noise scale used by EDM preconditioning.

    Returns:
        ``(sigma**2 + sigma_data**2) / (sigma * sigma_data)**2``.
    """
    work = noise_level.to(torch.promote_types(noise_level.dtype, torch.float32))
    return (work.reciprocal().square() + 1.0 / (sigma_data * sigma_data)).to(noise_level.dtype)
