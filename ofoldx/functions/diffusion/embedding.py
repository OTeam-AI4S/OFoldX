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

r"""Diffusion timestep embeddings."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor


def sinusoidal_timestep_embedding(
    timesteps: Tensor,
    embedding_size: int,
    max_positions: int = 10000,
) -> Tensor:
    r"""
    Compute deterministic sinusoidal timestep embeddings.

    Args:
        timesteps: One-dimensional timestep tensor.
        embedding_size: Embedding width.
        max_positions: Maximum period scale.

    Returns:
        Embeddings with shape ``(len(timesteps), embedding_size)``.
    """
    assert timesteps.ndim == 1
    num_frequencies = embedding_size // 2
    log_spacing = math.log(max_positions) / (num_frequencies - 1)
    dtype = timesteps.dtype if timesteps.is_floating_point() else torch.float32
    frequencies = torch.exp(torch.arange(num_frequencies, dtype=dtype, device=timesteps.device) * -log_spacing)
    phase = timesteps.to(dtype=dtype)[:, None] * frequencies[None, :]
    embedding = torch.cat([torch.sin(phase), torch.cos(phase)], dim=1)
    if embedding_size % 2 == 1:
        embedding = F.pad(embedding, (0, 1), mode="constant")
    assert embedding.shape == (timesteps.shape[0], embedding_size)
    return embedding
