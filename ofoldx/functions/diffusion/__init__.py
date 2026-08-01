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

r"""Tensor operations for diffusion schedules, projections and objectives."""

from __future__ import annotations

from .allatom import (
    axis_angle_to_matrix,
    cosine_interp,
    get_beta_schedule,
    get_mu_xt_x0,
    matrix_to_axis_angle,
    slerp_update,
)
from .ddpm import ddpm_forward_step, ddpm_posterior
from .edm import edm_loss_weight, lognormal_training_noise
from .embedding import sinusoidal_timestep_embedding
from .igso3 import igso3_expansion, so3_exp_map, so3_log_map, so3_project_to_rotation
from .loss import (
    bond_loss,
    distogram_loss,
    edm_denoising_loss,
    pae_confidence_loss,
    pde_confidence_loss,
    plddt_confidence_loss,
    resolved_atom_mask,
    resolved_confidence_loss,
    smooth_lddt_loss,
    smooth_lddt_loss_with_counts,
    weighted_edm_mse_loss,
)
from .sampling import draw_normal, draw_normal_like, reverse_ve_step
from .schedule import beta_scale_schedule, karras_noise_schedule

__all__ = [
    "axis_angle_to_matrix",
    "beta_scale_schedule",
    "bond_loss",
    "cosine_interp",
    "ddpm_forward_step",
    "ddpm_posterior",
    "distogram_loss",
    "draw_normal",
    "draw_normal_like",
    "edm_denoising_loss",
    "edm_loss_weight",
    "get_beta_schedule",
    "get_mu_xt_x0",
    "igso3_expansion",
    "karras_noise_schedule",
    "lognormal_training_noise",
    "matrix_to_axis_angle",
    "pae_confidence_loss",
    "pde_confidence_loss",
    "plddt_confidence_loss",
    "resolved_atom_mask",
    "resolved_confidence_loss",
    "reverse_ve_step",
    "sinusoidal_timestep_embedding",
    "slerp_update",
    "smooth_lddt_loss",
    "smooth_lddt_loss_with_counts",
    "so3_exp_map",
    "so3_log_map",
    "so3_project_to_rotation",
    "weighted_edm_mse_loss",
]
