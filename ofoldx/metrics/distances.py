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

import math

import torch
from torch import Tensor

LDDT_THRESHOLDS = (0.5, 1.0, 2.0, 4.0)


def _strict_float_threshold(cutoff: float, dtype: torch.dtype) -> float:
    r"""Return the native-dtype scalar ``threshold`` such that ``d < threshold`` matches ``real(d) < cutoff``."""
    if math.isnan(cutoff) or math.isinf(cutoff):
        return float(cutoff)
    if cutoff > torch.finfo(dtype).max:
        return float("inf")
    candidate = torch.tensor(cutoff, dtype=dtype)
    if float(candidate.item()) < cutoff:
        candidate = torch.nextafter(candidate, torch.tensor(float("inf"), dtype=dtype))
    return float(candidate.item())


def strict_contacts(distances: Tensor, cutoff: float | Tensor) -> Tensor:
    r"""Compare computed distances strictly below a scalar or broadcast cutoff."""
    if not isinstance(cutoff, Tensor):
        if distances.is_floating_point():
            return distances < _strict_float_threshold(float(cutoff), distances.dtype)
        return distances < cutoff
    if distances.is_floating_point() and (cutoff.is_floating_point() or cutoff.dtype != torch.bool):
        wide_dtype = torch.promote_types(distances.dtype, cutoff.dtype) if cutoff.is_floating_point() else torch.float64
        if wide_dtype == distances.dtype and cutoff.is_floating_point():
            return distances < cutoff.to(device=distances.device, dtype=distances.dtype)
        radius = cutoff.to(device=distances.device, dtype=wide_dtype)
        narrow = radius.to(dtype=distances.dtype)
        up = torch.full_like(narrow, torch.inf)
        threshold = torch.where(narrow.to(dtype=wide_dtype) < radius, torch.nextafter(narrow, up), narrow)
        threshold = torch.where(radius > torch.finfo(distances.dtype).max, up, threshold)
        return distances < threshold
    radius = cutoff.to(device=distances.device)
    return distances < (radius.expand_as(distances) if radius.ndim == 0 else radius)


def strict_distance_error_counts(predicted_distance: Tensor, reference_distance: Tensor, contacts: Tensor) -> Tensor:
    r"""Count strict lDDT thresholds satisfied by the computed distance error."""
    error = (predicted_distance - reference_distance).abs()
    counts = torch.zeros_like(error, dtype=torch.int8)
    for threshold in LDDT_THRESHOLDS:
        counts += error < threshold
    return counts.masked_fill(~contacts, 0)
