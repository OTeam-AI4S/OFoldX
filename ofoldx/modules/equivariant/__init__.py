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

r"""Equivariant tensor-product utilities and graph convolution layers."""

from __future__ import annotations

from .conv import ChunkedTensorProductConvLayer, TensorProductConvLayer
from .irreps import Instruction, Irrep, Irreps, _MulIr, irrep_sequence
from .se3_ops import (
    Se3Basis,
    SegmentSoftmaxCsr,
    SegmentSumCsr,
    SphericalHarmonics,
    WeightedTensorProduct,
)
from .tensor_product import (
    BatchNorm,
    FasterTensorProduct,
    FullTensorProduct,
    FullyConnectedTensorProduct,
    Linear,
    TensorProduct,
)

__all__ = [
    "BatchNorm",
    "ChunkedTensorProductConvLayer",
    "FasterTensorProduct",
    "FullTensorProduct",
    "FullyConnectedTensorProduct",
    "Instruction",
    "Irrep",
    "Irreps",
    "Linear",
    "Se3Basis",
    "SegmentSoftmaxCsr",
    "SegmentSumCsr",
    "SphericalHarmonics",
    "TensorProduct",
    "TensorProductConvLayer",
    "WeightedTensorProduct",
    "irrep_sequence",
]
