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

r"""Tensor shape and precision helpers for atom projections."""

from __future__ import annotations

from torch import Tensor


def insert_prefix_axes(tensor: Tensor, prefix_ndim: int, target_prefix_ndim: int) -> Tensor:
    r"""Insert singleton axes after the leading ``prefix_ndim`` axes until ``target_prefix_ndim`` lead."""
    missing = target_prefix_ndim - prefix_ndim
    if missing <= 0:
        return tensor
    return tensor.reshape(*tensor.shape[:prefix_ndim], *((1,) * missing), *tensor.shape[prefix_ndim:])
