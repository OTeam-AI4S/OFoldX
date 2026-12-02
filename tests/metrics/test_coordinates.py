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

r"""Behavior of ofoldx.metrics.coordinates."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ofoldx.metrics.coordinates import (
    check_correspondence,
    compact_labels,
    coordinate_dtype,
    numpy_coordinates,
    prepare_coordinates,
)


class TestCoordinates:
    def test_precision_promotion(self) -> None:
        half = torch.zeros((2, 3), dtype=torch.float16)
        bf16 = torch.zeros((2, 3), dtype=torch.bfloat16)
        single = torch.zeros((2, 3), dtype=torch.float32)
        double = torch.zeros((2, 3), dtype=torch.float64)
        integer = torch.zeros((2, 3), dtype=torch.int64)
        assert coordinate_dtype(half, half) == torch.float16
        assert coordinate_dtype(bf16, bf16) == torch.bfloat16
        assert coordinate_dtype(half, bf16) == torch.float32
        assert coordinate_dtype(single, single) == torch.float32
        assert coordinate_dtype(half, double) == torch.float64
        assert coordinate_dtype(integer, integer) == torch.float32
        assert all(tensor.dtype == torch.float16 for tensor in prepare_coordinates(half, half))
        assert all(tensor.dtype == torch.bfloat16 for tensor in prepare_coordinates(bf16, bf16))
        promoted = prepare_coordinates(half, double)
        assert all(tensor.dtype == torch.float64 for tensor in promoted)

    def test_correspondence_and_labels(self) -> None:
        check_correspondence(torch.zeros((3, 2, 3)), torch.zeros((2, 3)))
        with pytest.raises(ValueError, match="matching atom axes"):
            check_correspondence(torch.zeros((2, 3)), torch.zeros((4, 3)))
        assert compact_labels(torch.tensor([10, 40, 10, 20])).tolist() == [0, 2, 0, 1]
        assert numpy_coordinates(np.zeros((2, 3), dtype=np.float32)).dtype == np.float64
