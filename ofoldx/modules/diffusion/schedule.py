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

r"""EDM noise schedules."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn


class EdmScheduler(nn.Module):
    r"""
    Construct a rho-spaced EDM noise schedule.

    The configured endpoints are expressed before multiplication by ``sigma_data``.
    The lower endpoint controls grid spacing. Some samplers replace the final grid entry with zero.

    Args:
        max_noise_level: Upper interpolation endpoint before ``sigma_data`` scaling.
        min_noise_level: Lower interpolation endpoint before ``sigma_data`` scaling.
        rho: Exponent controlling the concentration of steps at low noise.
        sigma_data: Scale applied to every nonzero schedule entry.
        terminal_zero: Replace the lower endpoint with zero while preserving the number of transitions.
    """

    def __init__(
        self,
        *,
        max_noise_level: float = 160.0,
        min_noise_level: float = 4e-4,
        rho: float = 7.0,
        sigma_data: float = 16.0,
        terminal_zero: bool = True,
    ) -> None:
        super().__init__()
        if not math.isfinite(max_noise_level) or max_noise_level <= 0:
            raise ValueError("max_noise_level must be a finite positive number")
        self.max_noise_level = max_noise_level
        self.min_noise_level = min_noise_level
        self.rho = rho
        self.sigma_data = sigma_data
        self.terminal_zero = terminal_zero

    def forward(
        self,
        num_sampling_steps: int = 200,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype,
        max_noise_level: float | None = None,
    ) -> Tensor:
        r"""
        Return descending EDM noise levels.

        Args:
            num_sampling_steps: Number of consecutive sampler transitions.
            device: Device of the returned schedule.
            dtype: Floating-point dtype of the returned schedule.
            max_noise_level: Optional upper interpolation endpoint before ``sigma_data``
                scaling.

        Returns:
            A tensor with shape ``(num_sampling_steps + 1,)``. The first entry is
                ``sigma_data * max_noise_level``. The final entry is zero when ``terminal_zero`` is
                enabled and ``sigma_data * min_noise_level`` otherwise.

        Raises:
            ValueError: If the step count or maximum noise level is invalid.
        """
        if num_sampling_steps < 1:
            raise ValueError(f"num_sampling_steps must be positive, got {num_sampling_steps}")
        step_size = 1 / num_sampling_steps
        step_indices = torch.arange(num_sampling_steps + 1, device=device, dtype=dtype)
        maximum = self.max_noise_level if max_noise_level is None else max_noise_level
        if max_noise_level is not None:
            if torch.compiler.is_compiling():
                torch._check(maximum > 0)
                torch._check(maximum < math.inf)
            elif not math.isfinite(maximum) or maximum <= 0:
                raise ValueError("max_noise_level must be a finite positive number")
        max_root = maximum ** (1 / self.rho)
        min_root = self.min_noise_level ** (1 / self.rho)
        schedule_base = max_root + step_indices * step_size * (min_root - max_root)
        schedule = self.sigma_data * schedule_base**self.rho
        schedule[..., -1] = 0 if self.terminal_zero else self.sigma_data * self.min_noise_level
        return schedule


def sigmoid(t: Any) -> Any:
    r"""Return the logistic function evaluated elementwise with NumPy."""
    return 1.0 / (1.0 + np.exp(-np.asarray(t)))


def sigmoid_schedule(t: Any, k: float = 10, m: float = 0.5) -> Any:
    r"""
    Warp continuous time through a logistic schedule rescaled to ``[0, 1]``.

    Args:
        t: Continuous times.
        k: Logistic steepness.
        m: Logistic midpoint.

    Returns:
        Schedule values with the same shape as ``t`` and endpoints zero and one.
    """

    def scaled(value: Any) -> Any:
        return sigmoid(k * (np.asarray(value) - m))

    return (scaled(t) - scaled(0)) / (scaled(1) - scaled(0))


def noise_level_from_time(
    t: Any,
    schedule_type: str,
    sigma_min: float,
    sigma_max: float,
    schedule_k: float = 10,
    schedule_m: float = 0.4,
) -> Any:
    r"""
    Map continuous diffusion time to a noise standard deviation.

    Args:
        t: Continuous diffusion time.
        schedule_type: ``"exponential"`` or ``"sigmoid"``.
        sigma_min: Noise scale at time zero.
        sigma_max: Noise scale at time one.
        schedule_k: Logistic steepness for the sigmoid schedule.
        schedule_m: Logistic midpoint for the sigmoid schedule.

    Returns:
        The interpolated noise standard deviation.

    Raises:
        ValueError: If ``schedule_type`` is unsupported.
    """
    if schedule_type == "exponential":
        return sigma_min ** (1 - t) * sigma_max**t
    if schedule_type == "sigmoid":
        return sigmoid_schedule(t, k=schedule_k, m=schedule_m) * (sigma_max - sigma_min) + sigma_min
    raise ValueError(f"unsupported noise schedule {schedule_type!r}")


def inference_time_schedule(
    time_schedule: str,
    num_sampling_steps: int,
    *,
    schedule_alpha: float = 1,
    schedule_beta: float = 1,
    t_max: float = 1,
) -> np.ndarray:
    r"""
    Return the decreasing reverse-diffusion time grid for an inference schedule.

    Args:
        time_schedule: ``"expbeta"`` or ``"linear"``.
        num_sampling_steps: Number of transitions in the grid.
        schedule_alpha: First beta-distribution shape parameter for ``"expbeta"``.
        schedule_beta: Second beta-distribution shape parameter for ``"expbeta"``.
        t_max: Upper time endpoint.

    Returns:
        One-dimensional time grid without the terminal endpoint.

    Raises:
        ValueError: If ``time_schedule`` is unsupported.
    """
    if time_schedule == "expbeta":
        from scipy.stats import beta

        lin_max = beta.cdf(t_max, a=schedule_alpha, b=schedule_beta)
        c = np.linspace(lin_max, 0, num_sampling_steps + 1)[:-1]
        return beta.ppf(c, a=schedule_alpha, b=schedule_beta)
    if time_schedule == "linear":
        return np.linspace(t_max, 0, num_sampling_steps + 1)[:-1]
    raise ValueError(f"unsupported inference time schedule {time_schedule!r}")
