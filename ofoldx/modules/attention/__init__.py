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

r"""Reusable attention blocks."""

from __future__ import annotations

from .axial import (
    Attention,
    AxialMsaColumnAttention,
    AxialMsaColumnGlobalAttention,
    AxialMsaRowAttentionWithBias,
    AxialTransition,
    BiasedAxialAttention,
    BiasedUntiedAxialAttention,
    LengthNormalizedBiasedAxialAttention,
    SequenceWeight,
)
from .msa import MsaColumnAttention, MsaColumnGlobalAttention, MsaRowAttentionWithPairBias
from .multihead import (
    GatedMultiheadAttentionProjection,
    GlobalAttention,
    MultiheadAttention,
    MultiheadAttentionProjection,
    ProjectedAttention,
    QueryKeyNormGatedMultiheadAttentionProjection,
)
from .pair_bias import PairBiasedSelfAttention, PerBlockPairBiasProjection
from .triangle import TriangleAttention

__all__ = [
    "Attention",
    "BiasedAxialAttention",
    "BiasedUntiedAxialAttention",
    "LengthNormalizedBiasedAxialAttention",
    "AxialTransition",
    "GatedMultiheadAttentionProjection",
    "GlobalAttention",
    "AxialMsaColumnAttention",
    "AxialMsaColumnGlobalAttention",
    "AxialMsaRowAttentionWithBias",
    "MsaColumnAttention",
    "MsaColumnGlobalAttention",
    "MsaRowAttentionWithPairBias",
    "MultiheadAttention",
    "MultiheadAttentionProjection",
    "PairBiasedSelfAttention",
    "PerBlockPairBiasProjection",
    "ProjectedAttention",
    "QueryKeyNormGatedMultiheadAttentionProjection",
    "SequenceWeight",
    "TriangleAttention",
]
