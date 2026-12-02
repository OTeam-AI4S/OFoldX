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

r"""Behavior of ofoldx.metrics.distances."""

from __future__ import annotations

import pytest
import torch

from ofoldx.metrics.distances import strict_contacts, strict_distance_error_counts


class TestStrictDistances:
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
    def test_strict_boundary(self, dtype: torch.dtype) -> None:
        distance = torch.tensor([[5.0, 4.9]], dtype=dtype)
        assert strict_contacts(distance, 5.0).tolist() == [[False, True]]
        cutoff = 5.0 + 2**-30
        assert strict_contacts(distance, cutoff).tolist() == [[dtype == torch.float64, True]]
        # A vector cutoff participates in tensor promotion, unlike a scalar.
        assert strict_contacts(distance, torch.tensor([cutoff], dtype=torch.float64)).all()

    def test_error_threshold_counts(self) -> None:
        predicted = torch.tensor([[4.5, 4.75, 5.0]])
        reference = torch.full_like(predicted, 4.0)
        contacts = torch.tensor([[True, False, True]])
        counts = strict_distance_error_counts(predicted, reference, contacts)
        assert counts.tolist() == [[3, 0, 2]]
