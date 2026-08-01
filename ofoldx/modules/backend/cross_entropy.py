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

r"""Backend-dispatched categorical cross entropy."""

from __future__ import annotations

from collections.abc import Callable
from inspect import signature
from typing import cast

import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from torch import Tensor

from ..._oops import MissingOopsKernel, oops_kernel
from .resolve import resolve_tensor_backend

_oops_cross_entropy = cast(Callable[..., Tensor], oops_kernel("cross_entropy"))
_oops_smoothed_cross_entropy = (
    _oops_cross_entropy
    if "label_smoothing" in signature(_oops_cross_entropy).parameters
    else MissingOopsKernel("cross_entropy(label_smoothing)")
)


def cross_entropy(logits: Tensor, labels: Tensor, *, label_smoothing: float = 0.0, backend: str) -> Tensor:
    r"""Score integer labels on the final logits axis without reduction."""
    if isinstance(logits, NestedTensor):
        return F.cross_entropy(logits.movedim(-1, 1), labels, reduction="none", label_smoothing=label_smoothing)
    supported = ("eager",) if logits.dtype == torch.float64 else ("oops", "eager")
    kernel = _oops_smoothed_cross_entropy if label_smoothing else _oops_cross_entropy
    provider = resolve_tensor_backend(
        backend, tensors=(logits, labels), supported=supported, public_default="eager", oops=kernel
    )
    if provider == "oops":
        if label_smoothing:
            return cast(Tensor, kernel(logits, labels, label_smoothing=label_smoothing))
        return cast(Tensor, kernel(logits, labels))
    return F.cross_entropy(logits.movedim(-1, 1), labels, reduction="none", label_smoothing=label_smoothing)
