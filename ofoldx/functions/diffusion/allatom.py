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

r"""Tensor operations for translation and rotation diffusion."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor


def cosine_interp(num_timesteps: int, eta_max: float, eta_min: float) -> Tensor:
    r"""Cosine interpolation between ``eta_max`` and ``eta_min`` over ``num_timesteps`` steps."""
    t = torch.arange(num_timesteps)
    return eta_max + 0.5 * (eta_min - eta_max) * (1 + torch.cos((t / num_timesteps) * math.pi))


def get_beta_schedule(
    num_timesteps: int,
    beta_initial: float,
    beta_final: float,
    schedule_type: str,
) -> tuple[Tensor, Tensor, Tensor]:
    r"""Create the beta, alpha and cumulative-alpha translation schedules."""
    assert schedule_type in ["linear", "geometric", "cosine"]
    if num_timesteps not in [1, 2]:
        assert num_timesteps >= 15, "With discrete time and T < 15, the schedule is badly approximated"
        beta_initial *= 200 / num_timesteps
        beta_final *= 200 / num_timesteps
    if schedule_type == "linear":
        schedule = torch.linspace(beta_initial, beta_final, num_timesteps, device="cpu")
    elif schedule_type == "geometric":
        raise NotImplementedError("geometric schedule is not supported")
    else:
        raise NotImplementedError(
            "Cosine schedule has been disabled because variance with different T will need to be worked out"
        )
    alpha_schedule = 1 - schedule
    alpha_bar_schedule = torch.cumprod(alpha_schedule, dim=0)
    return schedule, alpha_schedule, alpha_bar_schedule


def axis_angle_to_matrix(rotation_vector: Tensor) -> Tensor:
    r"""Convert axis-angle vectors ``(..., 3)`` to rotation matrices ``(..., 3, 3)``."""
    rotation_vector = torch.as_tensor(rotation_vector)
    angle = torch.linalg.vector_norm(rotation_vector, dim=-1, keepdim=True)
    small = angle < 1e-6
    safe_angle = torch.where(small, torch.ones_like(angle), angle)
    axis = rotation_vector / safe_angle
    x, y, z = axis.unbind(dim=-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1).reshape(rotation_vector.shape[:-1] + (3, 3))
    identity = torch.eye(3, dtype=rotation_vector.dtype, device=rotation_vector.device)
    sin = torch.sin(angle)[..., None]
    cos = torch.cos(angle)[..., None]
    rot = identity + sin * skew + (1.0 - cos) * (skew @ skew)
    cross = torch.stack(
        (
            zero,
            -rotation_vector[..., 2],
            rotation_vector[..., 1],
            rotation_vector[..., 2],
            zero,
            -rotation_vector[..., 0],
            -rotation_vector[..., 1],
            rotation_vector[..., 0],
            zero,
        ),
        dim=-1,
    ).reshape(rotation_vector.shape[:-1] + (3, 3))
    small_rot = identity + cross + 0.5 * (cross @ cross)
    return torch.where(small[..., None], small_rot, rot)


def matrix_to_axis_angle(matrix: Tensor) -> Tensor:
    r"""Convert rotation matrices ``(..., 3, 3)`` to axis-angle rotation vectors."""
    matrix = torch.as_tensor(matrix)
    q = _matrix_to_quaternion(matrix)
    w = q[..., 0]
    vec = q[..., 1:]
    # Choose the hemisphere with non-negative scalar part so the angle is in [0, pi].
    sign = torch.where(w < 0, -torch.ones_like(w), torch.ones_like(w))
    q = q * sign[..., None]
    w = q[..., 0].clamp(-1.0, 1.0)
    vec = q[..., 1:]
    norm_v = torch.linalg.vector_norm(vec, dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(norm_v, w.unsqueeze(-1))
    axis = torch.where(norm_v > 1e-12, vec / norm_v.clamp_min(1e-12), torch.zeros_like(vec))
    rotvec = axis * angle
    # Small-angle linearisation for numerical stability.
    small = norm_v.squeeze(-1) < 1e-7
    rotvec = torch.where(small[..., None], vec * 2.0, rotvec)
    return rotvec


def slerp_update(r_t: Tensor, r_0: Tensor, t: float, mask: bool = False) -> Tensor:
    r"""Compute the incremental rotation interpolating a frame toward ``r_0`` by ``1/t``."""
    r_t = torch.as_tensor(r_t)
    r_0 = torch.as_tensor(r_0)
    if mask is not None:
        mask_t = torch.as_tensor(mask)
        if bool(mask_t.reshape(-1)[0]):
            return torch.eye(3, dtype=r_t.dtype, device=r_t.device)[None, ...]
    delta = r_0 @ r_t.transpose(-1, -2)
    rotvec = matrix_to_axis_angle(delta)
    return axis_angle_to_matrix(rotvec / float(t))[None, ...]


def get_mu_xt_x0(
    noisy_coordinates: Tensor,
    predicted_coordinates: Tensor,
    t: int,
    beta_schedule: Tensor,
    alpha_bar_schedule: Tensor,
    eps: float = 1e-6,
) -> tuple[Tensor, Tensor]:
    r"""Return the one-based translation posterior, which collapses to the clean prediction at ``t=1``."""
    predicted_ca = predicted_coordinates[:, 1, :]
    if t == 1:
        return predicted_ca, noisy_coordinates.new_zeros(())
    timestep_index = t - 1
    device = noisy_coordinates.device
    beta = beta_schedule.to(device=device, dtype=noisy_coordinates.dtype)
    alpha_bar = alpha_bar_schedule.to(device=device, dtype=noisy_coordinates.dtype)
    variance = ((1 - alpha_bar[timestep_index - 1]) / (1 - alpha_bar[timestep_index])) * beta[timestep_index]
    noisy_ca = noisy_coordinates[:, 1, :]
    clean_term = (
        (torch.sqrt(alpha_bar[timestep_index - 1] + eps) * beta[timestep_index]) / (1 - alpha_bar[timestep_index])
    ) * predicted_ca
    noisy_term = (
        (torch.sqrt(1 - beta[timestep_index] + eps) * (1 - alpha_bar[timestep_index - 1]))
        / (1 - alpha_bar[timestep_index])
    ) * noisy_ca
    return clean_term + noisy_term, variance


def _matrix_to_quaternion(matrix: Tensor) -> Tensor:
    r"""Convert rotation matrices to unit quaternions ``(w, x, y, z)``."""
    m00, m01, m02 = matrix[..., 0, 0], matrix[..., 0, 1], matrix[..., 0, 2]
    m10, m11, m12 = matrix[..., 1, 0], matrix[..., 1, 1], matrix[..., 1, 2]
    m20, m21, m22 = matrix[..., 2, 0], matrix[..., 2, 1], matrix[..., 2, 2]
    trace = m00 + m11 + m22
    q = torch.zeros(matrix.shape[:-2] + (4,), dtype=matrix.dtype, device=matrix.device)

    case0 = trace > 0
    s0 = torch.sqrt(torch.clamp(trace + 1.0, min=1e-12)) * 2.0
    q0 = torch.stack(
        (
            0.25 * s0,
            (m21 - m12) / s0,
            (m02 - m20) / s0,
            (m10 - m01) / s0,
        ),
        dim=-1,
    )
    q = torch.where(case0[..., None], q0, q)

    case1 = (~case0) & (m00 > m11) & (m00 > m22)
    s1 = torch.sqrt(torch.clamp(1.0 + m00 - m11 - m22, min=1e-12)) * 2.0
    q1 = torch.stack(
        (
            (m21 - m12) / s1,
            0.25 * s1,
            (m01 + m10) / s1,
            (m02 + m20) / s1,
        ),
        dim=-1,
    )
    q = torch.where(case1[..., None], q1, q)

    case2 = (~case0) & (~case1) & (m11 > m22)
    s2 = torch.sqrt(torch.clamp(1.0 + m11 - m00 - m22, min=1e-12)) * 2.0
    q2 = torch.stack(
        (
            (m02 - m20) / s2,
            (m01 + m10) / s2,
            0.25 * s2,
            (m12 + m21) / s2,
        ),
        dim=-1,
    )
    q = torch.where(case2[..., None], q2, q)

    case3 = (~case0) & (~case1) & (~case2)
    s3 = torch.sqrt(torch.clamp(1.0 + m22 - m00 - m11, min=1e-12)) * 2.0
    q3 = torch.stack(
        (
            (m10 - m01) / s3,
            (m02 + m20) / s3,
            (m12 + m21) / s3,
            0.25 * s3,
        ),
        dim=-1,
    )
    q = torch.where(case3[..., None], q3, q)
    return F.normalize(q, dim=-1, eps=1e-12)
