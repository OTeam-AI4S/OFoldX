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

r"""Backend-dispatched Mixture-of-Experts execution kernels."""

from __future__ import annotations

from typing import cast

import torch.nn.functional as F
from torch import Tensor

from .oops import OOpsUnsupportedError, oops_kernel
from .resolve import resolve_tensor_backend

_oops_routed_swiglu = oops_kernel("routed_swiglu")
_oops_moe_dispatch = oops_kernel("moe_dispatch")
_oops_moe_combine = oops_kernel("moe_combine")
_oops_grouped_mm = oops_kernel("grouped_mm")


def resolve_moe_backend(
    requested: str,
    *,
    values: Tensor,
    activation: str,
    supported: tuple[str, ...],
) -> str:
    r"""Resolve the MoE provider for ``values`` and ``activation``."""
    kernel = _oops_routed_swiglu if activation == "swiglu" else _oops_moe_dispatch
    return resolve_tensor_backend(
        requested,
        tensors=(values,),
        supported=supported,
        public_default="eager",
        oops=kernel,
    )


def oops_routed_experts(
    routed_input: Tensor,
    selected: Tensor,
    weights: Tensor,
    expert_weights: tuple[Tensor, Tensor, Tensor],
    *,
    activation: str,
    num_experts: int,
    shared: Tensor,
    scale: float,
    requested_backend: str,
) -> Tensor | None:
    r"""Execute routed experts on OOps, returning ``None`` when ``"auto"`` falls back on unsupported inputs."""
    first, second, third = expert_weights
    try:
        if activation == "swiglu":
            return cast(
                Tensor,
                _oops_routed_swiglu(
                    routed_input,
                    selected,
                    weights,
                    gate_weight=first,
                    up_weight=second,
                    down_weight=third,
                    shared=shared,
                    scale=scale,
                ),
            )
        packed, offsets, inverse = cast(
            tuple[Tensor, Tensor, Tensor],
            _oops_moe_dispatch(routed_input, selected, num_experts, output_dtype=first.dtype),
        )
        packed = F.relu(cast(Tensor, _oops_grouped_mm(packed, first, offsets)))
        packed = F.relu(cast(Tensor, _oops_grouped_mm(packed, second, offsets)))
        packed = cast(Tensor, _oops_grouped_mm(packed, third, offsets))
        return cast(
            Tensor,
            _oops_moe_combine(packed, inverse, weights, shared=shared, scale=scale),
        )
    except OOpsUnsupportedError:
        if requested_backend != "auto":
            raise
        return None
