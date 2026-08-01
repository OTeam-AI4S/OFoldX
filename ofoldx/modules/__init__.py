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

r"""Shared neural-network modules."""

from __future__ import annotations

from .attention import GatedMultiheadAttentionProjection, MultiheadAttention, MultiheadAttentionProjection
from .dropout import AxialDropout, StructuredDropout
from .equivariant import (
    BatchNorm,
    FullTensorProduct,
    FullyConnectedTensorProduct,
    Irrep,
    Irreps,
    Linear,
    TensorProduct,
)
from .feedforward import FeedForward, SwiGluFeedForward
from .gvp import Gvp, GvpDropout, GvpLayerNorm
from .moe import (
    MoeAtomPair,
    MoeConfig,
    MoeExpert,
    MoeExperts,
    MoeRouting,
    MoeTransition,
    clear_moe_pending_counts,
    enable_moe_gradient_checkpointing,
    update_moe_after_optimizer_step,
)
from .transition import ConditionedTransition, FeedForwardTransition, Transition

__all__ = [
    "AxialDropout",
    "BatchNorm",
    "ConditionedTransition",
    "FeedForward",
    "FeedForwardTransition",
    "FullTensorProduct",
    "FullyConnectedTensorProduct",
    "GatedMultiheadAttentionProjection",
    "Gvp",
    "GvpDropout",
    "GvpLayerNorm",
    "Irrep",
    "Irreps",
    "Linear",
    "MoeConfig",
    "MoeRouting",
    "MoeAtomPair",
    "MoeExpert",
    "MoeExperts",
    "MoeTransition",
    "MultiheadAttention",
    "MultiheadAttentionProjection",
    "StructuredDropout",
    "SwiGluFeedForward",
    "TensorProduct",
    "Transition",
    "clear_moe_pending_counts",
    "enable_moe_gradient_checkpointing",
    "update_moe_after_optimizer_step",
]
