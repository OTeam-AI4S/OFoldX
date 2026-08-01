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

r"""Backend-dispatched gated triangle multiplication."""

from __future__ import annotations

import math
import operator
from collections.abc import Callable
from typing import Literal, cast

import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from torch import Tensor

from ._cueq import cueq_triangle_multiplication
from .normalization import layer_norm
from .oops import OOpsUnsupportedError, oops_kernel
from .resolve import CUEQ_AVAILABLE, resolve_tensor_backend

_oops_triangle_multiplication = cast(Callable[..., Tensor], oops_kernel("triangle_multiplication"))

_SUPPORTED = ("oops", "cueq", "eager")
_EQUATIONS = {"outgoing": "...ikh,...jkh->...ijh", "incoming": "...kih,...kjh->...ijh"}
_EAGER_INFERENCE_PAIR_CELLS = 1_048_576
_HUGE_INFERENCE_PAIR_CELLS = 4_194_304


def triangle_multiplication(
    pair: Tensor,
    pair_mask: Tensor | None,
    *,
    direction: Literal["incoming", "outgoing"],
    input_norm_weight: Tensor,
    input_norm_bias: Tensor,
    left_value_weight: Tensor,
    left_gate_weight: Tensor,
    right_value_weight: Tensor,
    right_gate_weight: Tensor,
    output_norm_weight: Tensor,
    output_norm_bias: Tensor,
    output_weight: Tensor,
    output_gate_weight: Tensor,
    input_norm_eps: float,
    output_norm_eps: float,
    left_value_bias: Tensor | None = None,
    left_gate_bias: Tensor | None = None,
    right_value_bias: Tensor | None = None,
    right_gate_bias: Tensor | None = None,
    output_bias: Tensor | None = None,
    output_gate_bias: Tensor | None = None,
    chunk_size: int | None = None,
    backend: str = "auto",
) -> Tensor:
    r"""Apply the gated triangle multiplicative update to ``pair`` on the selected backend."""
    if chunk_size is not None:
        chunk_size = operator.index(chunk_size)
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")

    hidden_size = left_value_weight.shape[0]
    pair_size = pair.shape[-1]
    automatic = backend == "auto"
    supported: tuple[str, ...] = _SUPPORTED
    if automatic and pair.dtype == torch.float64:
        supported = ("eager",)
    elif (
        automatic
        and CUEQ_AVAILABLE
        and (
            isinstance(pair, NestedTensor)
            or hidden_size != pair_size
            or input_norm_eps != output_norm_eps
            or pair_size % 32 != 0
            or pair.dtype not in {torch.float16, torch.bfloat16, torch.float32}
        )
    ):
        supported = ("oops", "eager")

    dense_pair = type(pair) is Tensor
    inference = not torch.is_grad_enabled() and not torch.compiler.is_compiling()
    pair_cells = math.prod(pair.shape[:-1]) if dense_pair else 0
    auto_huge_chunk: int | None = None
    if chunk_size is None and automatic and dense_pair and inference and pair_cells >= _HUGE_INFERENCE_PAIR_CELLS:
        non_row_cells = max(1, pair_cells // max(1, pair.shape[-3]))
        auto_huge_chunk = max(1, _EAGER_INFERENCE_PAIR_CELLS // non_row_cells)

    resolved = resolve_tensor_backend(
        backend,
        tensors=(pair, pair_mask),
        supported=supported,
        public_default="eager",
        oops=_oops_triangle_multiplication,
    )
    if (
        dense_pair
        and resolved != "cueq"
        and ((chunk_size is not None and backend != "oops") or (auto_huge_chunk is not None and automatic))
    ):
        effective_chunk = chunk_size if chunk_size is not None else auto_huge_chunk
        assert effective_chunk is not None
        if 0 < effective_chunk < pair.shape[-3]:
            return _chunked_triangle_multiplication(
                pair,
                pair_mask,
                direction=direction,
                input_norm_weight=input_norm_weight,
                input_norm_bias=input_norm_bias,
                left_value_weight=left_value_weight,
                left_gate_weight=left_gate_weight,
                right_value_weight=right_value_weight,
                right_gate_weight=right_gate_weight,
                output_norm_weight=output_norm_weight,
                output_norm_bias=output_norm_bias,
                output_weight=output_weight,
                output_gate_weight=output_gate_weight,
                input_norm_eps=input_norm_eps,
                output_norm_eps=output_norm_eps,
                left_value_bias=left_value_bias,
                left_gate_bias=left_gate_bias,
                right_value_bias=right_value_bias,
                right_gate_bias=right_gate_bias,
                output_bias=output_bias,
                output_gate_bias=output_gate_bias,
                chunk_size=effective_chunk,
                norm_backend=backend,
            )
    if resolved == "oops":
        try:
            return _oops_triangle_multiplication(
                pair,
                pair_mask,
                direction=direction,
                input_norm_weight=input_norm_weight,
                input_norm_bias=input_norm_bias,
                left_value_weight=left_value_weight,
                left_gate_weight=left_gate_weight,
                right_value_weight=right_value_weight,
                right_gate_weight=right_gate_weight,
                output_norm_weight=output_norm_weight,
                output_norm_bias=output_norm_bias,
                output_weight=output_weight,
                output_gate_weight=output_gate_weight,
                left_value_bias=left_value_bias,
                left_gate_bias=left_gate_bias,
                right_value_bias=right_value_bias,
                right_gate_bias=right_gate_bias,
                output_bias=output_bias,
                output_gate_bias=output_gate_bias,
                input_norm_eps=input_norm_eps,
                output_norm_eps=output_norm_eps,
            )
        except OOpsUnsupportedError:
            if not automatic:
                raise
            resolved = "eager"
            backend = "eager"

    if resolved == "cueq" and pair.is_cuda and hidden_size == pair_size and input_norm_eps == output_norm_eps:
        input_bias = _concatenate_optional_biases(
            left_value_bias,
            right_value_bias,
            left_value_weight,
            right_value_weight,
        )
        input_gate_bias = _concatenate_optional_biases(
            left_gate_bias,
            right_gate_bias,
            left_gate_weight,
            right_gate_weight,
        )
        return cueq_triangle_multiplication(
            pair,
            direction=direction,
            mask=pair_mask,
            input_norm_weight=input_norm_weight,
            input_norm_bias=input_norm_bias,
            input_weight=torch.cat((left_value_weight, right_value_weight)),
            input_bias=input_bias,
            input_gate_weight=torch.cat((left_gate_weight, right_gate_weight)),
            input_gate_bias=input_gate_bias,
            output_norm_weight=output_norm_weight,
            output_norm_bias=output_norm_bias,
            output_weight=output_weight,
            output_bias=output_bias,
            output_gate_weight=output_gate_weight,
            output_gate_bias=output_gate_bias,
            eps=input_norm_eps,
        )

    if dense_pair and inference and pair_cells > _EAGER_INFERENCE_PAIR_CELLS and pair.shape[-3] > 1:
        non_row_cells = max(1, pair_cells // pair.shape[-3])
        eager_chunk = max(1, _EAGER_INFERENCE_PAIR_CELLS // non_row_cells)
        if eager_chunk < pair.shape[-3]:
            return _chunked_triangle_multiplication(
                pair,
                pair_mask,
                direction=direction,
                input_norm_weight=input_norm_weight,
                input_norm_bias=input_norm_bias,
                left_value_weight=left_value_weight,
                left_gate_weight=left_gate_weight,
                right_value_weight=right_value_weight,
                right_gate_weight=right_gate_weight,
                output_norm_weight=output_norm_weight,
                output_norm_bias=output_norm_bias,
                output_weight=output_weight,
                output_gate_weight=output_gate_weight,
                input_norm_eps=input_norm_eps,
                output_norm_eps=output_norm_eps,
                left_value_bias=left_value_bias,
                left_gate_bias=left_gate_bias,
                right_value_bias=right_value_bias,
                right_gate_bias=right_gate_bias,
                output_bias=output_bias,
                output_gate_bias=output_gate_bias,
                chunk_size=eager_chunk,
                norm_backend=backend,
            )

    normalized = layer_norm(
        pair,
        (pair_size,),
        input_norm_weight,
        input_norm_bias,
        input_norm_eps,
        backend=backend,
    )
    left = F.linear(normalized, left_value_weight, left_value_bias) * torch.sigmoid(
        F.linear(normalized, left_gate_weight, left_gate_bias)
    )
    right = F.linear(normalized, right_value_weight, right_value_bias) * torch.sigmoid(
        F.linear(normalized, right_gate_weight, right_gate_bias)
    )
    left, right = _mask_triangle_factors(left, right, pair_mask)
    update = torch.einsum(_EQUATIONS[direction], left, right)
    normed_update = layer_norm(
        update,
        (hidden_size,),
        output_norm_weight,
        output_norm_bias,
        output_norm_eps,
        backend=backend,
    )
    update = F.linear(normed_update, output_weight, output_bias)
    return update * torch.sigmoid(F.linear(normalized, output_gate_weight, output_gate_bias))


def _chunked_triangle_multiplication(
    pair: Tensor,
    pair_mask: Tensor | None,
    *,
    direction: Literal["incoming", "outgoing"],
    input_norm_weight: Tensor,
    input_norm_bias: Tensor,
    left_value_weight: Tensor,
    left_gate_weight: Tensor,
    right_value_weight: Tensor,
    right_gate_weight: Tensor,
    output_norm_weight: Tensor,
    output_norm_bias: Tensor,
    output_weight: Tensor,
    output_gate_weight: Tensor,
    input_norm_eps: float,
    output_norm_eps: float,
    left_value_bias: Tensor | None,
    left_gate_bias: Tensor | None,
    right_value_bias: Tensor | None,
    right_gate_bias: Tensor | None,
    output_bias: Tensor | None,
    output_gate_bias: Tensor | None,
    chunk_size: int,
    norm_backend: str,
) -> Tensor:
    pair_size = pair.shape[-1]
    hidden_size = left_value_weight.shape[0]
    num_rows = pair.shape[-3]
    mask = None if pair_mask is None else torch.broadcast_to(pair_mask, pair.shape[:-1])
    inference = not torch.is_grad_enabled()

    right: Tensor | None = None
    right_pieces: list[Tensor] = []
    for start in range(0, num_rows, chunk_size):
        rows = slice(start, min(start + chunk_size, num_rows))
        norm_chunk = layer_norm(
            pair[..., rows, :, :],
            (pair_size,),
            input_norm_weight,
            input_norm_bias,
            input_norm_eps,
            backend=norm_backend,
        )
        right_chunk = F.linear(norm_chunk, right_value_weight, right_value_bias) * torch.sigmoid(
            F.linear(norm_chunk, right_gate_weight, right_gate_bias)
        )
        if mask is not None:
            right_chunk = right_chunk * mask[..., rows, :, None].to(dtype=right_chunk.dtype)
        if inference:
            if right is None:
                right = right_chunk.new_empty((*pair.shape[:-1], hidden_size))
            right[..., rows, :, :] = right_chunk
        else:
            right_pieces.append(right_chunk)
    if right is None:
        right = torch.cat(right_pieces, dim=-3)

    equation = _EQUATIONS[direction]
    output: Tensor | None = None
    out_pieces: list[Tensor] = []
    for start in range(0, num_rows, chunk_size):
        rows = slice(start, min(start + chunk_size, num_rows))
        norm_row = layer_norm(
            pair[..., rows, :, :],
            (pair_size,),
            input_norm_weight,
            input_norm_bias,
            input_norm_eps,
            backend=norm_backend,
        )
        if direction == "outgoing":
            left_norm = norm_row
            left_mask = None if mask is None else mask[..., rows, :, None]
        else:
            left_norm = layer_norm(
                pair[..., :, rows, :],
                (pair_size,),
                input_norm_weight,
                input_norm_bias,
                input_norm_eps,
                backend=norm_backend,
            )
            left_mask = None if mask is None else mask[..., :, rows, None]
        left_chunk = F.linear(left_norm, left_value_weight, left_value_bias) * torch.sigmoid(
            F.linear(left_norm, left_gate_weight, left_gate_bias)
        )
        if left_mask is not None:
            left_chunk = left_chunk * left_mask.to(dtype=left_chunk.dtype)
        update_chunk = torch.einsum(equation, left_chunk, right)
        normed_update = layer_norm(
            update_chunk,
            (hidden_size,),
            output_norm_weight,
            output_norm_bias,
            output_norm_eps,
            backend=norm_backend,
        )
        out_chunk = F.linear(normed_update, output_weight, output_bias) * torch.sigmoid(
            F.linear(norm_row, output_gate_weight, output_gate_bias)
        )
        if inference:
            if output is None:
                output = out_chunk.new_empty(pair.shape)
            output[..., rows, :, :] = out_chunk
        else:
            out_pieces.append(out_chunk)
    if output is not None:
        return output
    return torch.cat(out_pieces, dim=-3)


def _concatenate_optional_biases(
    first: Tensor | None,
    second: Tensor | None,
    first_weight: Tensor,
    second_weight: Tensor,
) -> Tensor | None:
    r"""Pack two optional projection biases for cuEquivariance's fused input projection."""
    if first is None and second is None:
        return None
    if first is None:
        first = first_weight.new_zeros(first_weight.shape[0])
    if second is None:
        second = second_weight.new_zeros(second_weight.shape[0])
    return torch.cat((first, second))


def _mask_triangle_factors(left: Tensor, right: Tensor, pair_mask: Tensor | None) -> tuple[Tensor, Tensor]:
    r"""Zero masked entries of the left/right factors before the triangle contraction."""
    if pair_mask is None:
        return left, right
    pair_mask = pair_mask[..., None].to(dtype=left.dtype)
    return left * pair_mask, right * pair_mask
