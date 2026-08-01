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

r"""Logical batch and sample-axis tensor helpers."""

from __future__ import annotations

from collections.abc import Iterable

import torch
from danling.tensors import NestedTensor
from torch import Tensor


def nested_gather(values: NestedTensor, indices: NestedTensor) -> NestedTensor:
    r"""Gather leading-axis rows from a nested tensor with nested per-batch indices."""
    device = values.device
    value_lengths = values.element_sizes(device=device, dtype=torch.long)[:, 0]
    value_offsets = value_lengths.cumsum(0) - value_lengths
    index_batch = indices.packed_batch_indices(device=device, dtype=torch.long)
    gather = value_offsets[index_batch] + indices.values().to(device=device, dtype=torch.long)
    selected = values.values().index_select(0, gather)
    return indices.packed_with_static_tail(selected)


def insert_sample_axis(input: Tensor, num_samples: int, *, dim: int = -2) -> Tensor:
    r"""Insert and expand one sample axis of a tensor."""
    expanded = input.unsqueeze(dim)
    sizes = [-1] * expanded.dim()
    sizes[dim] = num_samples
    return expanded.expand(*sizes)


def repeat_batch(input: Tensor, num_repeats: int) -> Tensor:
    r"""Repeat complete logical batch elements in interleaved order."""
    return input.repeat_interleave(num_repeats, dim=0)


def unflatten_batch(input: Tensor, sizes: tuple[int, int]) -> Tensor:
    r"""Group interleaved samples from ``(B*S, N, ...)`` into ``(B, S, N, ...)``."""
    return input.unflatten(0, sizes)


def flatten_batch(input: Tensor) -> Tensor:
    r"""Flatten ``(B, S, N, ...)`` into interleaved ``(B*S, N, ...)`` samples."""
    return input.flatten(0, 1)


def nested_batch_dim(tensor: NestedTensor) -> int:
    r"""Return the batch axis of a NestedTensor."""
    return 0 if tensor.batch_first else min(1, tensor.ndim - 1)


def nested_like(
    reference: NestedTensor,
    values: Iterable[Tensor],
    *,
    ragged_dims: tuple[int, ...] | None = None,
    batch_first: bool | None = None,
) -> NestedTensor:
    r"""
    Build a ``NestedTensor`` preserving ``(batch_first, padding_value, mask_value)`` from ``reference``.

    Args:
        reference: Source ``NestedTensor`` supplying batch layout and padding/mask metadata.
        values: Per-sample element tensors.
        ragged_dims: Optional ragged element axes; defaults to ``reference.ragged_dims``.
        batch_first: Optional batch-axis placement override; defaults to ``reference.batch_first``.

    Returns:
        A ``NestedTensor`` carrying ``values`` and ``reference``'s metadata.
    """
    elements = values if isinstance(values, (list, tuple)) else list(values)
    return NestedTensor(
        elements,
        ragged_dims=reference.ragged_dims if ragged_dims is None else ragged_dims,
        batch_first=reference.batch_first if batch_first is None else batch_first,
        padding_value=reference.padding_value,
        mask_value=reference.mask_value,
    )
