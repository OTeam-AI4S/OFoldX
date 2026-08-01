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

from __future__ import annotations

import pytest
import torch

from ofoldx.processor import Processor


class TestProcessor:
    def test_placement(self) -> None:
        processor = Processor()
        assert processor.device == torch.device("cpu")
        assert processor.dtype == torch.float32

        processor = Processor(device="meta", dtype=torch.float64)
        assert processor.to() is processor
        assert processor.device == torch.device("meta")
        assert processor.dtype == torch.float64

        processor.to(device="cpu", dtype=torch.float32)
        assert processor.device == torch.device("cpu")
        assert processor.dtype == torch.float32

    @pytest.mark.parametrize("dtype", [torch.int64, torch.complex64])
    def test_invalid_dtype(self, dtype) -> None:
        with pytest.raises(TypeError, match="floating-point torch dtype"):
            Processor(dtype=dtype)

        processor = Processor()
        with pytest.raises(TypeError, match="floating-point torch dtype"):
            processor.to(device="meta", dtype=dtype)

        assert processor.device == torch.device("cpu")
        assert processor.dtype == torch.float32
