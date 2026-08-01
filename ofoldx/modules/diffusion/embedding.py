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

from collections.abc import Callable

import numpy as np
import torch
from torch import Tensor, nn

from ...functions.diffusion.embedding import sinusoidal_timestep_embedding


class GaussianFourierProjection(nn.Module):
    r"""Random Fourier features for continuous noise levels."""

    def __init__(self, embedding_size: int = 256, scale: float = 1.0) -> None:
        super().__init__()
        self.W = nn.Parameter(torch.randn(embedding_size // 2) * scale, requires_grad=False)

    def forward(self, noise_level: Tensor) -> Tensor:
        r"""Project continuous noise levels to a sine and cosine feature pair."""
        phase = noise_level[:, None] * self.W[None, :] * 2 * np.pi
        return torch.cat([torch.sin(phase), torch.cos(phase)], dim=-1)


def get_timestep_embedding(
    embedding_type: str,
    embedding_size: int,
    embedding_scale: float = 10000,
) -> Callable[[Tensor], Tensor]:
    r"""
    Return the configured noise-level embedding callable.

    Args:
        embedding_type: ``"sinusoidal"`` or ``"fourier"``.
        embedding_size: Embedding width.
        embedding_scale: Frequency scale passed to the embedding.

    Returns:
        A callable mapping a one-dimensional noise-level tensor to embeddings.

    Raises:
        NotImplementedError: If ``embedding_type`` is unsupported.
    """
    if embedding_type == "sinusoidal":
        return lambda noise_level: sinusoidal_timestep_embedding(embedding_scale * noise_level, embedding_size)
    if embedding_type == "fourier":
        return GaussianFourierProjection(embedding_size=embedding_size, scale=embedding_scale)
    raise NotImplementedError(f"unsupported embedding type {embedding_type!r}")
