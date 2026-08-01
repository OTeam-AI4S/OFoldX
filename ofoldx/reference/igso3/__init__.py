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

r"""Shared IGSO(3) lookup tables for rotation schedules."""

from __future__ import annotations

import os
from functools import cache
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torch import Tensor

from ...functions.diffusion.igso3 import NUM_IGSO3_TERMS, igso3_expansion


def load_igso3_table(
    *,
    repo_id: str = "oteam/igso3",
    revision: str = "main",
    local_files_only: bool = False,
) -> dict[str, Tensor]:
    r"""Load the shared SO(3) table on CPU. OFOLDX_IGSO3_ARTIFACT selects a local safetensors file."""
    path = os.getenv("OFOLDX_IGSO3_ARTIFACT")
    if not path:
        path = hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            filename="igso3.safetensors",
            revision=revision,
            local_files_only=local_files_only,
        )
    return _load_table(Path(path).expanduser().resolve())


def igso3_log_derivative(
    omega: np.ndarray,
    variance: float,
    num_terms: int = NUM_IGSO3_TERMS,
) -> np.ndarray:
    r"""Evaluate the IGSO(3) log-density derivative with respect to rotation angle."""
    with torch.inference_mode(False), torch.enable_grad():
        omega_tensor = torch.tensor(omega, requires_grad=True)
        log_density = torch.log(igso3_expansion(omega_tensor, variance, num_terms=num_terms))
        return torch.autograd.grad(log_density.sum(), omega_tensor)[0].detach().numpy()


def igso3_angle_density(
    omega: np.ndarray,
    variance: float,
    num_terms: int = NUM_IGSO3_TERMS,
) -> np.ndarray:
    r"""Evaluate the IGSO(3) density including the angular Haar factor."""
    omega_tensor = torch.tensor(omega)
    density = igso3_expansion(omega_tensor, variance, num_terms=num_terms).detach().numpy()
    return density * (1 - np.cos(omega)) / np.pi


def calculate_igso3(
    *,
    num_sigma: int,
    num_omega: int,
    min_sigma: float,
    max_sigma: float,
    num_terms: int = NUM_IGSO3_TERMS,
) -> dict[str, np.ndarray]:
    r"""Precompute inverse-CDF and score tables over a sigma/angle grid."""
    discrete_omega = np.linspace(0, np.pi, num_omega + 1, dtype=np.float64)[1:]
    discrete_sigma = 10 ** np.linspace(np.log10(min_sigma), np.log10(max_sigma), num_sigma + 1, dtype=np.float64)[1:]
    densities = np.asarray(
        [igso3_angle_density(discrete_omega, float(sigma**2), num_terms=num_terms) for sigma in discrete_sigma]
    )
    cdf = np.asarray([density.cumsum() / num_omega * np.pi for density in densities])
    score = np.asarray(
        [igso3_log_derivative(discrete_omega, float(sigma**2), num_terms=num_terms) for sigma in discrete_sigma]
    )
    score_moment = np.sum(score**2 * densities, axis=1) / np.sum(densities, axis=1)
    # The second moment is nonnegative; truncated-series roundoff can cross zero.
    return {
        "cdf": cdf,
        "score_norm": score,
        "exp_score_norms": np.sqrt(np.clip(score_moment, a_min=0.0, a_max=None)),
        "discrete_omega": discrete_omega,
        "discrete_sigma": discrete_sigma,
    }


@cache
def _load_table(path: Path) -> dict[str, Tensor]:
    return load_file(path, device="cpu")
