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

r"""Normalized-key coordinate denoising."""

from __future__ import annotations

import torch
from danling.tensors import NestedTensor
from torch import Tensor

from ..batch import nested_batch_dim, nested_like


def has_high_noise(noise_level: Tensor, threshold: float) -> bool:
    if isinstance(noise_level, NestedTensor):
        return bool((noise_level.values() >= threshold).any())
    return bool((noise_level >= threshold).any())


def loop_high_mask(initial: Tensor, noise_level: Tensor, sigma_threshold: float) -> Tensor | tuple[Tensor, ...]:
    if isinstance(initial, NestedTensor):
        levels = (
            noise_level.unbind(nested_batch_dim(noise_level))
            if isinstance(noise_level, NestedTensor)
            else tuple(noise_level)
        )
        return tuple(
            torch.broadcast_to(level >= sigma_threshold, item.shape[:-2])
            for item, level in zip(initial.unbind(nested_batch_dim(initial)), levels, strict=True)
        )
    return torch.broadcast_to(noise_level >= sigma_threshold, initial.shape[:-2])


def mask_loop_state(previous: Tensor, high_mask: Tensor | tuple[Tensor, ...]) -> Tensor:
    if isinstance(previous, NestedTensor):
        assert isinstance(high_mask, tuple)
        return nested_like(
            previous,
            [
                torch.where(mask[..., None, None], item, 0)
                for item, mask in zip(previous.unbind(nested_batch_dim(previous)), high_mask, strict=True)
            ],
        )
    assert isinstance(high_mask, Tensor)
    return torch.where(high_mask[..., None, None], previous, 0)
