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

r"""Strict comparisons on computed distances."""

from __future__ import annotations

import torch
from torch import Tensor

from ..functions.alignment import LDDT_THRESHOLDS


def strict_contacts(distances: Tensor, cutoff: float | Tensor) -> Tensor:
    r"""Compare distances with a scalar or broadcast cutoff using PyTorch type promotion."""
    if isinstance(cutoff, Tensor):
        cutoff = cutoff.to(device=distances.device)
    return distances < cutoff


def strict_distance_error_counts(predicted_distance: Tensor, reference_distance: Tensor, contacts: Tensor) -> Tensor:
    r"""Count strict lDDT thresholds satisfied by the computed distance error."""
    error = (predicted_distance - reference_distance).abs()
    counts = torch.zeros_like(error, dtype=torch.int8)
    for threshold in LDDT_THRESHOLDS:
        counts += error < threshold
    return counts.masked_fill(~contacts, 0)
