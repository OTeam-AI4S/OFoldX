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

r"""Backend-dispatched cross-entropy loss."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from torch import Tensor

from ..backend.oops import OOpsUnsupportedError, oops_kernel
from ..backend.resolve import resolve_tensor_backend

_oops_cross_entropy = cast(Callable[..., Tensor], oops_kernel("cross_entropy"))
_INTEGER_DTYPES = (
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint8,
    torch.uint16,
    torch.uint32,
    torch.uint64,
)


def cross_entropy(logits: Tensor, labels: Tensor, *, label_smoothing: float = 0.0, backend: str = "auto") -> Tensor:
    r"""Return unreduced cross entropy for class-last logits and integer labels in ``[0, C)``.

    ``label_smoothing`` mixes the target with a uniform distribution over all classes.
    """
    if not 0 <= label_smoothing <= 1:
        raise ValueError("label_smoothing must be in [0, 1]")
    if labels.dtype not in _INTEGER_DTYPES:
        raise TypeError("cross_entropy labels must be integer class indices")

    nested = isinstance(logits, NestedTensor) or isinstance(labels, NestedTensor)
    supported = ("eager",) if backend == "auto" and (nested or logits.dtype == torch.float64) else ("oops", "eager")
    provider = resolve_tensor_backend(
        backend, tensors=(logits, labels), supported=supported, public_default="eager", oops=_oops_cross_entropy
    )
    if provider == "oops":
        try:
            if nested:
                raise OOpsUnsupportedError("OOps cross_entropy requires dense operands")
            return _oops_cross_entropy(logits, labels, label_smoothing=label_smoothing)
        except OOpsUnsupportedError:
            if backend != "auto":
                raise
    # PyTorch reserves axis 1 for classes, so move a sequence-first batch out of its way.
    reference = logits if isinstance(logits, NestedTensor) else labels
    sequence_first = isinstance(reference, NestedTensor) and not reference.batch_first
    if sequence_first:
        logits, labels = logits.transpose(0, 1), labels.transpose(0, 1)
    class_first = logits if logits.ndim == 1 else logits.movedim(-1, 1)
    loss = F.cross_entropy(class_first, labels.long(), reduction="none", label_smoothing=label_smoothing)
    return loss.transpose(0, 1) if sequence_first else loss
