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

r"""Translation and rotation samplers with precomputed diffusion schedules."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from ...functions.atom.allatom import rigid_from_3_points
from ...functions.diffusion.allatom import axis_angle_to_matrix, get_beta_schedule, get_mu_xt_x0, matrix_to_axis_angle
from ...functions.geometry import unit_quaternion_to_rotation


class EuclideanDiffuser:
    r"""Translation diffusion on C-alpha coordinates."""

    def __init__(
        self,
        num_timesteps: int,
        beta_initial: float,
        beta_final: float,
        schedule_type: str = "linear",
    ) -> None:
        self.num_timesteps = int(num_timesteps)
        self.beta_schedule, self.alpha_schedule, self.alpha_bar_schedule = get_beta_schedule(
            self.num_timesteps, beta_initial, beta_final, schedule_type
        )

    def diffuse_translations(
        self, coordinates: Tensor, diffusion_mask: Tensor | None = None, variance_scale: float = 1, generator=None
    ) -> tuple[Tensor, Tensor]:
        return self.apply_kernel_recursive(coordinates, diffusion_mask, variance_scale, generator=generator)

    def apply_kernel(
        self,
        coordinates: Tensor,
        t: int,
        diffusion_mask: Tensor | None = None,
        variance_scale: float = 1,
        generator=None,
    ) -> tuple[Tensor, Tensor]:
        timestep_index = t - 1
        assert len(coordinates.shape) == 3
        num_residues, _, _ = coordinates.shape
        ca_coordinates = coordinates[:, 1, :]
        beta = self.beta_schedule[timestep_index].to(device=coordinates.device, dtype=coordinates.dtype)
        mean = torch.sqrt(1 - beta) * ca_coordinates
        variance = (
            torch.ones((num_residues, 3), dtype=coordinates.dtype, device=coordinates.device) * beta * variance_scale
        )
        if generator is not None and generator.device != mean.device:
            coordinate_noise = torch.randn(mean.shape, dtype=mean.dtype, device=generator.device, generator=generator)
            sampled_coordinates = mean + torch.sqrt(variance) * coordinate_noise.to(device=mean.device)
        else:
            sampled_coordinates = torch.normal(mean, torch.sqrt(variance), generator=generator)
        delta = sampled_coordinates - ca_coordinates
        if diffusion_mask is not None:
            mask = torch.as_tensor(diffusion_mask, device=coordinates.device).bool()
            delta = torch.where(mask[:, None], torch.zeros_like(delta), delta)
        updated_coordinates = coordinates + delta[:, None, :]
        return updated_coordinates, delta

    def apply_kernel_recursive(
        self, coordinates: Tensor, diffusion_mask: Tensor | None = None, variance_scale: float = 1, generator=None
    ) -> tuple[Tensor, Tensor]:
        coordinate_steps = []
        translation_steps = []
        current_coordinates = coordinates.clone()
        for t in range(1, self.num_timesteps + 1):
            current_coordinates, translation = self.apply_kernel(
                current_coordinates,
                t,
                variance_scale=variance_scale,
                diffusion_mask=diffusion_mask,
                generator=generator,
            )
            coordinate_steps.append(current_coordinates)
            translation_steps.append(translation)
        return torch.stack(coordinate_steps).transpose(0, 1), torch.stack(translation_steps).transpose(0, 1)


class Igso3:
    r"""Isotropic Gaussian diffusion on SO(3) backed by the shared lookup table.

    Frame updates use the common dtype of the input and the lookup table and return the input dtype.
    """

    def __init__(
        self,
        *,
        num_timesteps: int,
        min_rotation_sigma: float,
        max_rotation_sigma: float,
        min_rotation_beta: float,
        max_rotation_beta: float,
        schedule: str = "linear",
    ) -> None:
        self.num_timesteps = int(num_timesteps)
        self.schedule = schedule
        self.min_rotation_sigma = float(min_rotation_sigma)
        self.max_rotation_sigma = float(max_rotation_sigma)
        self.min_rotation_beta = float(min_rotation_beta)
        self.max_rotation_beta = float(max_rotation_beta)
        if self.schedule == "linear":
            self.max_rotation_sigma = float(self.sigma(torch.tensor(1.0, device="cpu")))
        from ...reference.igso3 import load_igso3_table

        table = load_igso3_table()
        self.discrete_sigma = table["discrete_sigma"]
        self.cdf = table["cdf"]
        self.score_norm_table = table["score_norm"]
        self.exp_score_norms = table["exp_score_norms"]
        self.discrete_omega = table["discrete_omega"]
        self.step_size = 1.0 / self.num_timesteps

    def sigma_index(self, sigma: Tensor | float) -> int:
        sigma_t = torch.as_tensor(sigma, dtype=self.discrete_sigma.dtype).reshape(-1)[0]
        index = int(torch.searchsorted(self.discrete_sigma, sigma_t).item()) - 1
        return max(0, min(index, self.discrete_sigma.numel() - 1))

    def timestep_to_index(self, t: int) -> int:
        continuous_t = torch.tensor(float(t) / self.num_timesteps, dtype=torch.float64)
        return self.sigma_index(self.sigma(continuous_t))

    def sigma(self, t: Tensor | float) -> Tensor:
        r"""Rotation diffusion standard deviation at normalized time ``t``."""
        if not torch.is_tensor(t):
            t = torch.tensor(t)
        if bool(torch.any(t < 0)) or bool(torch.any(t > 1)):
            raise ValueError(f"Invalid t={t}")
        if self.schedule == "exponential":
            log_sigma = t * math.log10(self.max_rotation_sigma) + (1 - t) * math.log10(self.min_rotation_sigma)
            return 10**log_sigma
        if self.schedule == "linear":
            return (
                self.min_rotation_sigma
                + t * self.min_rotation_beta
                + 0.5 * (t**2) * (self.max_rotation_beta - self.min_rotation_beta)
            )
        raise ValueError(f"Unrecognize schedule {self.schedule}")

    def diffusion_coefficient(self, t: float | Tensor) -> Tensor:
        r"""Diffusion coefficient ``g(t) = sqrt(d sigma(t)^2 / dt)``."""
        t_tensor = torch.as_tensor(t, dtype=torch.float64)
        sigma = self.sigma(t_tensor)
        if self.schedule == "exponential":
            derivative = math.log(10.0) * (math.log10(self.max_rotation_sigma) - math.log10(self.min_rotation_sigma))
            return torch.sqrt(torch.clamp(2.0 * sigma * sigma * derivative, min=0.0))
        slope = self.min_rotation_beta + t_tensor * (self.max_rotation_beta - self.min_rotation_beta)
        return torch.sqrt(torch.clamp(2.0 * sigma * slope, min=0.0))

    def sample(self, timesteps: Iterable[int], num_samples: int = 1, generator=None) -> Tensor:
        r"""Sample rotation angles from IGSO(3) at one-indexed timesteps."""
        timestep_list = [int(t) for t in timesteps]
        assert all(t != 0 for t in timestep_list), "assumes one-indexed, not zero indexed"
        all_samples = []
        random_device = self.cdf.device if generator is None else generator.device
        for t in timestep_list:
            sigma_index = self.timestep_to_index(t)
            uniform = torch.rand(num_samples, generator=generator, dtype=self.cdf.dtype, device=random_device)
            angles = self._inverse_cdf(self.cdf[sigma_index], uniform)
            all_samples.append(angles)
        return torch.stack(all_samples, dim=0)

    def sample_vec(self, timesteps: Iterable[int], num_samples: int = 1, generator=None) -> Tensor:
        timestep_list = [int(t) for t in timesteps]
        random_device = self.cdf.device if generator is None else generator.device
        axes = torch.randn(
            (len(timestep_list), num_samples, 3), generator=generator, dtype=self.cdf.dtype, device=random_device
        )
        axes = F.normalize(axes, dim=-1, eps=1e-12)
        return axes * self.sample(timestep_list, num_samples=num_samples, generator=generator)[..., None]

    def score_norm(self, t: int, omega: Tensor | float) -> Tensor:
        sigma_index = self.timestep_to_index(t)
        row = self.score_norm_table[sigma_index]
        if isinstance(omega, Tensor):
            row = row.to(device=omega.device)
            omega_t = omega.to(dtype=row.dtype)
        else:
            omega_t = torch.as_tensor(omega, dtype=row.dtype)
        return self._interp_table(row, omega_t)

    def score_vec(self, timesteps: Iterable[int], vec: Tensor) -> Tensor:
        r"""Return scores for rotation vectors of shape ``(timesteps, ..., 3)``."""
        omega = torch.linalg.vector_norm(vec, dim=-1)
        score_norm = torch.stack([self.score_norm(int(t), omega[i]) for i, t in enumerate(timesteps)])
        return score_norm[..., None] * vec / omega[..., None].clamp_min(1e-12)

    def exp_score_norm(self, timesteps: Iterable[int]) -> Tensor:
        indices = [self.timestep_to_index(int(t)) for t in timesteps]
        return self.exp_score_norms[torch.tensor(indices, dtype=torch.long)]

    def diffuse_frames(
        self,
        coordinates: Tensor,
        timesteps: Sequence[int] | None = None,
        diffusion_mask: Tensor | None = None,
        generator=None,
    ) -> tuple[Tensor, Tensor]:
        r"""Forward-diffuse backbone frames over all timesteps ``1..num_timesteps``."""
        if not torch.is_tensor(coordinates):
            coordinates = torch.as_tensor(coordinates)
        device = coordinates.device
        output_dtype = coordinates.dtype
        coordinates = coordinates.to(torch.promote_types(output_dtype, self.cdf.dtype))
        all_timesteps = range(1, self.num_timesteps + 1)
        num_residues = len(coordinates)
        n_coordinates = coordinates[None, :, 0, :]
        ca_coordinates = coordinates[None, :, 1, :]
        c_coordinates = coordinates[None, :, 2, :]
        reference_rotations, ca_coordinates = rigid_from_3_points(n_coordinates, ca_coordinates, c_coordinates)
        reference_rotations = reference_rotations[0]
        ca_coordinates = ca_coordinates[0]
        rotation_vectors = self.sample_vec(all_timesteps, num_samples=num_residues, generator=generator).to(coordinates)
        if diffusion_mask is not None:
            mask = torch.as_tensor(diffusion_mask, device=device, dtype=torch.bool)
            rotation_vectors = rotation_vectors.masked_fill(mask[None, :, None], 0)
        sampled_rotations = axis_angle_to_matrix(rotation_vectors)
        perturbed_rotations = torch.einsum("tnij,njk->tnik", sampled_rotations, reference_rotations)
        centered = coordinates[:, :3, :] - ca_coordinates[:, None, :]
        perturbed_coordinates = (
            torch.einsum("tnij,naj->tnai", sampled_rotations, centered) + ca_coordinates[None, :, None, :]
        )
        if timesteps is not None:
            timestep_indices = [int(timestep) - 1 for timestep in timesteps]
            perturbed_coordinates = perturbed_coordinates[timestep_indices]
            perturbed_rotations = perturbed_rotations[timestep_indices]
        return (
            perturbed_coordinates.transpose(0, 1).to(output_dtype),
            perturbed_rotations.transpose(0, 1).to(output_dtype),
        )

    def reverse_sample(
        self,
        r_t: Tensor,
        r_0: Tensor,
        t: int,
        noise_level: float = 0.5,
        mask: Tensor | bool | None = None,
        generator=None,
    ) -> Tensor:
        r"""Update rotations from ``t`` to ``t-1``, preserving each rotation whose mask is true."""
        device = r_t.device if torch.is_tensor(r_t) else (r_0.device if torch.is_tensor(r_0) else torch.device("cpu"))
        output_dtype = r_t.dtype if torch.is_tensor(r_t) else (r_0.dtype if torch.is_tensor(r_0) else torch.float32)
        dtype = torch.promote_types(output_dtype, self.score_norm_table.dtype)
        r_t = torch.as_tensor(r_t, dtype=dtype, device=device)
        r_0 = torch.as_tensor(r_0, dtype=dtype, device=device)
        r_0t = torch.einsum("...ij,...kj->...ik", r_t, r_0)
        r_0t_rotvec = matrix_to_axis_angle(r_0t)
        omega = torch.linalg.vector_norm(r_0t_rotvec, dim=-1)
        score_norm = self.score_norm(int(t), omega)
        safe_omega = omega.clamp_min(1e-12)
        score_approx = torch.where(
            (omega > 1e-12)[..., None],
            r_0t_rotvec * (score_norm / safe_omega)[..., None],
            torch.zeros_like(r_0t_rotvec),
        )
        continuous_t = float(t) / self.num_timesteps
        rotation_diffusion_coefficient = self.diffusion_coefficient(continuous_t).to(device=device, dtype=dtype)
        random_device = device if generator is None else generator.device
        z = torch.randn(r_0t_rotvec.shape, generator=generator, dtype=dtype, device=random_device).to(device=device)
        z = z * float(noise_level)
        perturb_rotvec = (
            rotation_diffusion_coefficient**2
        ) * self.step_size * score_approx + rotation_diffusion_coefficient * math.sqrt(self.step_size) * z
        if mask is not None:
            mask_values = torch.as_tensor(mask, device=device)
            perturb_rotvec = perturb_rotvec * (1 - mask_values.long())[..., None]
        perturb = axis_angle_to_matrix(perturb_rotvec)
        return torch.einsum("...ij,...jk->...ik", perturb, r_t).to(output_dtype)

    def _interp_table(self, row: Tensor, values: Tensor) -> Tensor:
        values = values.to(dtype=row.dtype, device=row.device)
        table_x = self.discrete_omega.to(device=row.device, dtype=row.dtype)
        x_clamped = values.clamp(table_x[0], table_x[-1])
        right = torch.searchsorted(table_x.contiguous(), x_clamped.contiguous()).clamp(1, table_x.numel() - 1)
        left = right - 1
        denom = (table_x[right] - table_x[left]).clamp_min(1e-12)
        weight = (x_clamped - table_x[left]) / denom
        return row[left] * (1.0 - weight) + row[right] * weight

    def _inverse_cdf(self, row: Tensor, uniform: Tensor) -> Tensor:
        # Reproduce np.interp(uniform, cdf_row, discrete_omega).
        cdf = row.to(device=uniform.device, dtype=uniform.dtype)
        omega = self.discrete_omega.to(device=uniform.device, dtype=uniform.dtype)
        right = torch.searchsorted(cdf.contiguous(), uniform.contiguous(), right=True).clamp(1, cdf.numel() - 1)
        left = right - 1
        denom = (cdf[right] - cdf[left]).clamp_min(1e-12)
        weight = ((uniform - cdf[left]) / denom).clamp(0.0, 1.0)
        out = omega[left] + weight * (omega[right] - omega[left])
        out = torch.where(uniform <= cdf[0], omega[0], out)
        out = torch.where(uniform >= cdf[-1], omega[-1], out)
        return out


class Slerp:
    r"""Spherical linear interpolation baseline on backbone frames."""

    def __init__(self, num_timesteps: int) -> None:
        self.num_timesteps = int(num_timesteps)

    def diffuse_frames(
        self,
        coordinates: Tensor,
        timesteps: Sequence[int] | None = None,
        diffusion_mask: Tensor | None = None,
        generator=None,
    ) -> tuple[Tensor, Tensor]:
        interpolated_coordinates, interpolated_frames = self.slerp(coordinates, diffusion_mask, generator=generator)
        if timesteps is not None:
            timestep_indices = [int(t) - 1 for t in timesteps]
            interpolated_coordinates = interpolated_coordinates[:, timestep_indices]
            interpolated_frames = interpolated_frames[:, timestep_indices]
        return interpolated_coordinates, interpolated_frames

    def slerp(self, coordinates: Tensor, diffusion_mask: Tensor | None = None, generator=None) -> tuple[Tensor, Tensor]:
        if not torch.is_tensor(coordinates):
            coordinates = torch.as_tensor(coordinates)
        device = coordinates.device
        dtype = coordinates.dtype if coordinates.dtype in (torch.float32, torch.float64) else torch.float32
        coordinates = coordinates.to(dtype=dtype)
        num_residues = len(coordinates)
        alpha = torch.arange(self.num_timesteps, device=device, dtype=dtype) / self.num_timesteps
        random_rotations = _random_haar_rotations(num_residues, dtype, device, generator)
        n_coordinates = coordinates[None, :, 0, :]
        ca_coordinates = coordinates[None, :, 1, :]
        c_coordinates = coordinates[None, :, 2, :]
        batched_rotations, batched_ca_coordinates = rigid_from_3_points(n_coordinates, ca_coordinates, c_coordinates)
        reference_rotations = batched_rotations[0]
        ca_coordinates = batched_ca_coordinates[0]
        rotation_frames: list[Tensor] = []
        for i in range(num_residues):
            reference_rotation = reference_rotations[i]
            random_rotation = random_rotations[i]
            if not bool(torch.isnan(reference_rotation).any()):
                if diffusion_mask is None or not bool(torch.as_tensor(diffusion_mask)[i]):
                    target_rotation = random_rotation
                else:
                    target_rotation = reference_rotation
            else:
                target_rotation = torch.eye(3, dtype=dtype, device=device)
            delta = target_rotation @ reference_rotation.transpose(-1, -2)
            rotvec = matrix_to_axis_angle(delta)
            frames = axis_angle_to_matrix(rotvec[None, :] * alpha[:, None]) @ reference_rotation[None]
            inverse_rotation = torch.linalg.inv(reference_rotation)
            rotation_update = frames @ inverse_rotation
            rotation_frames.append(rotation_update)
        rotation_updates = torch.stack(rotation_frames, dim=0)  # [num_residues, num_timesteps, 3, 3]
        interpolated_frames = torch.einsum("lrij,ljk->lrik", rotation_updates, reference_rotations)
        centered = coordinates[:, :3, :] - ca_coordinates[:, None, :]
        interpolated_coordinates = (
            torch.einsum("lrij,laj->lrai", rotation_updates, centered) + ca_coordinates[:, None, None, :]
        )
        return interpolated_coordinates, interpolated_frames


def get_next_ca(
    noisy_coordinates: Tensor,
    predicted_coordinates: Tensor,
    t: int,
    diffusion_mask: Tensor | None,
    coordinate_scale: float,
    beta_schedule: Tensor,
    alpha_bar_schedule: Tensor,
    noise_scale: float = 1.0,
    generator=None,
) -> tuple[Tensor, Tensor]:
    r"""Sample the next C-alpha translation and scale back to angstroms."""
    scaled_predicted_coordinates = predicted_coordinates * coordinate_scale
    scaled_noisy_coordinates = noisy_coordinates * coordinate_scale
    mean, variance = get_mu_xt_x0(
        scaled_noisy_coordinates, scaled_predicted_coordinates, t, beta_schedule, alpha_bar_schedule
    )
    standard_deviation = torch.sqrt(variance * noise_scale)
    if generator is not None and generator.device != mean.device:
        coordinate_noise = torch.randn(mean.shape, dtype=mean.dtype, device=generator.device, generator=generator)
        sampled_coordinates = mean + standard_deviation.expand_as(mean) * coordinate_noise.to(device=mean.device)
    else:
        sampled_coordinates = torch.normal(mean, standard_deviation.expand_as(mean), generator=generator)
    delta = sampled_coordinates - scaled_noisy_coordinates[:, 1, :]
    if diffusion_mask is not None:
        mask = torch.as_tensor(diffusion_mask, device=noisy_coordinates.device).bool()
        delta = torch.where(mask[:, None], torch.zeros_like(delta), delta)
    updated_coordinates = scaled_noisy_coordinates + delta[:, None, :]
    return updated_coordinates / coordinate_scale, delta / coordinate_scale


def _random_haar_rotations(count: int, dtype: torch.dtype, device: torch.device, generator=None) -> Tensor:
    random_device = device if generator is None else generator.device
    q = torch.randn((count, 4), generator=generator, dtype=dtype, device=random_device).to(device=device)
    q = F.normalize(q, dim=-1, eps=1e-12)
    return unit_quaternion_to_rotation(q)
