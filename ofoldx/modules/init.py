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


r"""Weight initialization for shared neural network layers."""

from __future__ import annotations

import math

import torch
from torch import Tensor


@torch.no_grad()
def lecun_normal_(weight: Tensor, scale: float = 1.0) -> Tensor:
    r"""Fill a weight in place with a truncated normal of variance ``scale / fan_in``.

    The last axis is fan-in. Sample in FP32 before casting to the weight dtype.
    """
    if weight.is_meta:
        return weight
    shape = tuple(weight.shape)
    stddev = math.sqrt(scale / shape[-1]) / 0.87962566103423978
    uniform = torch.rand(shape, dtype=torch.float32, device=weight.device)
    normal = torch.distributions.normal.Normal(0.0, 1.0)
    alpha_cdf = normal.cdf(torch.tensor(-2.0)).to(weight.device)
    beta_cdf = normal.cdf(torch.tensor(2.0)).to(weight.device)
    p = alpha_cdf + (beta_cdf - alpha_cdf) * uniform
    v = torch.clamp(2.0 * p - 1.0, -1.0 + 1e-8, 1.0 - 1e-8)
    x = torch.clamp(math.sqrt(2.0) * torch.erfinv(v), -2.0, 2.0)
    return weight.copy_(stddev * x)
