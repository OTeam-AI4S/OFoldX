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

from ..batch import nested_batch_dim


def has_high_noise(noise_level: Tensor, threshold: float) -> bool:
    if isinstance(noise_level, NestedTensor):
        return bool((noise_level.values() >= threshold).any())
    return bool((noise_level >= threshold).any())


def loop_high_mask(initial: Tensor, noise_level: Tensor, sigma_threshold: float) -> Tensor:
    r"""Select high-noise samples while keeping the batch axis separate from the sample axes."""
    mask = noise_level >= sigma_threshold
    if isinstance(initial, NestedTensor) and nested_batch_dim(initial):
        initial = initial.transpose(0, 1)
    if isinstance(mask, NestedTensor) and nested_batch_dim(mask):
        mask = mask.transpose(0, 1)
    target_ndim = initial.ndim - 2
    if mask.ndim > 0 and mask.ndim < target_ndim:
        if mask.shape[0] != initial.shape[0]:
            raise ValueError("noise levels must match the state batch size")
        while mask.ndim < target_ndim:
            mask = mask.unsqueeze(-1)
    if isinstance(initial, NestedTensor):
        if mask.ndim == 0 or mask.shape[0] != initial.shape[0]:
            raise ValueError("noise levels must match the state batch size")
        if isinstance(mask, NestedTensor):
            return mask
    return torch.broadcast_to(mask, initial.shape[:-2])


def mask_loop_state(previous: Tensor, high_mask: Tensor) -> Tensor:
    r"""Keep token and feature axes intact when gating the previous loop state."""
    mask = high_mask[..., None, None]
    if isinstance(previous, NestedTensor) and nested_batch_dim(previous):
        mask = mask.transpose(0, 1)
    return torch.where(mask, previous, 0)
