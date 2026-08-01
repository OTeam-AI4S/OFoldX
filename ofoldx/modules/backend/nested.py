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

r"""Metadata-preserving NestedTensor construction helpers."""

from __future__ import annotations

from collections.abc import Iterable

from danling.tensors import NestedTensor
from torch import Tensor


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
