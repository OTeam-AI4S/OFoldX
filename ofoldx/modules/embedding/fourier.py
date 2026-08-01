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

r"""
Fourier feature embeddings.

Random Fourier features lift a scalar (e.g. a diffusion timestep) into a higher-dimensional
periodic embedding that a network can use for diffusion timesteps and other scalar conditions.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class FrozenFourierEmbedding(nn.Module):
    r"""
    Frozen random Fourier features ``cos(2*pi * projection(x))``.

    A single ``1 -> embedding_size`` linear layer with standard-normal weight and bias is drawn once, frozen
    (``requires_grad_(False)``), and reused as a fixed random projection; taking the cosine of the
    scaled projection yields ``embedding_size`` periodic features per scalar input.

    Args:
        embedding_size: Number of Fourier feature channels.

    Examples:
        >>> import torch
        >>> from ofoldx.modules.embedding import FrozenFourierEmbedding
        >>> FrozenFourierEmbedding(4)(torch.zeros(2, 3)).shape
        torch.Size([2, 3, 4])
    """

    def __init__(self, embedding_size: int) -> None:
        super().__init__()
        self.projection = nn.Linear(1, embedding_size)
        self.reset_parameters()
        self.projection.requires_grad_(False)

    def reset_parameters(self) -> None:
        r"""Re-draw the frozen projection weight and bias from a standard normal distribution."""
        nn.init.normal_(self.projection.weight, mean=0.0, std=1.0)
        nn.init.normal_(self.projection.bias, mean=0.0, std=1.0)

    def forward(self, times: Tensor) -> Tensor:
        r"""
        Return Fourier features for scalar times.

        Args:
            times: ``[...]`` scalar values (e.g. diffusion timesteps) to embed; a trailing
                channel axis is added internally before the projection.

        Returns:
            ``[..., embedding_size]`` Fourier features ``cos(2*pi * projection(times))``.
        """
        weight = self.projection.weight
        if (
            times.is_floating_point()
            and times.dtype != torch.float64
            and weight.dtype != torch.float64
            and torch.is_autocast_enabled(times.device.type)
        ):
            inputs = times.to(device=weight.device).unsqueeze(-1)
        else:
            inputs = times.to(weight).unsqueeze(-1)
        projected = self.projection(inputs)
        return torch.cos(2 * torch.pi * projected)
