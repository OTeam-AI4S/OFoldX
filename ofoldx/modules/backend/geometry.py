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

r"""Backend-dispatched geometry primitives."""

from __future__ import annotations

import math
from numbers import Real
from typing import cast

import torch
from danling.tensors import NestedTensor
from torch import Tensor

from .oops import OOpsUnsupportedError, oops_kernel
from .resolve import resolve_tensor_backend

_oops_smoothed_vector_norm = oops_kernel("smoothed_vector_norm")


def smoothed_vector_norm(vectors: Tensor, *, eps: float = 1e-8, keepdim: bool = False, backend: str = "auto") -> Tensor:
    r"""
    Compute a smoothed Euclidean norm over the final vector axis.

    Args:
        vectors: Input tensor with a static final vector axis. Nested inputs retain
            their logical axes and packed ragged layout.
        eps: Finite nonnegative smoothing term added to the sum of squares.
        keepdim: Whether to retain the final axis with length one.
        backend: Operator backend request, such as eager, auto, or oops.

    Returns:
        ``sqrt(sum(vectors**2, dim=-1) + eps)`` in the input dtype. Logical axes,
            nested cardinality, and empty batches are retained.
    """
    if isinstance(eps, bool) or not isinstance(eps, Real):
        raise TypeError("smoothed_vector_norm eps must be a real scalar")
    if not 0 <= eps < math.inf:
        raise ValueError("smoothed_vector_norm eps must be finite and non-negative")
    if type(keepdim) is not bool:
        raise TypeError("smoothed_vector_norm keepdim must be a bool")
    if vectors.dim() == 0 or (isinstance(vectors, NestedTensor) and vectors.dim() == 1):
        raise ValueError("smoothed_vector_norm vectors must have at least one axis")
    if isinstance(vectors, NestedTensor):
        rank = vectors.dim() - 1
        ragged = vectors.ragged_dims
        if rank - 1 in ragged:
            raise NotImplementedError("smoothed_vector_norm requires a static final vector axis")
        order = vectors.packed_dim_order
        vector_axis = 1 + order[len(ragged) :].index(rank - 1)
        batch_axis = 0 if vectors.batch_first else 1
        logical_axes = tuple(axis for axis in range(vectors.dim()) if axis != batch_axis)
        values = smoothed_vector_norm(
            vectors.values().movedim(vector_axis, -1), eps=eps, keepdim=True, backend=backend
        ).movedim(-1, vector_axis)
        if not ragged:
            sizes = vectors.element_sizes().clone()
            sizes[:, -1] = 1
            shape = list(vectors.shape)
            shape[logical_axes[-1]] = 1
            result = NestedTensor.from_packed(
                values,
                vectors.packed_offsets(),
                sizes,
                permutation=order,
                ragged_dims=(),
                batch_first=vectors.batch_first,
                padding_value=vectors.padding_value,
                mask_value=vectors.mask_value,
                outer_size=tuple(shape),
                validate=False,
                materialize_python_metadata=False,
                mark_dynamic=False,
            )
            return result if keepdim else result.squeeze(logical_axes[-1])
        canonical_axes = [logical_axes[axis] for axis in order]
        canonical_axes.insert(batch_axis, batch_axis)
        reference = vectors.permute(canonical_axes)
        result = reference.packed_with_static_tail(values)
        result = result.permute(tuple(canonical_axes.index(axis) for axis in range(vectors.dim())))
        return result if keepdim else result.squeeze(-1)
    resolved = resolve_tensor_backend(
        backend,
        tensors=(vectors,),
        supported=("oops", "eager"),
        public_default="eager",
        oops=_oops_smoothed_vector_norm,
    )
    if resolved == "oops":
        try:
            return cast(Tensor, _oops_smoothed_vector_norm(vectors, eps=eps, keepdim=keepdim))
        except OOpsUnsupportedError:
            if backend != "auto":
                raise
    if eps == 0:
        return torch.linalg.vector_norm(vectors, dim=-1, keepdim=keepdim).to(vectors.dtype)
    norm = torch.linalg.vector_norm(vectors, dim=-1, keepdim=keepdim)
    work = torch.float64 if vectors.dtype == torch.float64 else torch.float32
    return (norm.to(work).square() + eps).sqrt().to(vectors.dtype)
