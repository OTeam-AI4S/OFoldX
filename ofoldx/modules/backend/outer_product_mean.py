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

r"""Backend-dispatched outer-product mean."""

from __future__ import annotations

import math
import operator
from collections.abc import Callable
from typing import cast

import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from torch import Tensor

from .normalization import layer_norm
from .oops import OOpsUnsupportedError, oops_kernel
from .resolve import resolve_tensor_backend

_oops_outer_product_mean = cast(Callable[..., Tensor], oops_kernel("outer_product_mean"))

_SUPPORTED = ("oops", "eager")
# Cap temporary (..., row_chunk, col_chunk, H, H) outer-product workspace to ~64 MiB in FP32.
_EAGER_OUTER_PRODUCT_ELEMENTS = 16_777_216


def outer_product_mean(
    msa: Tensor,
    msa_mask: Tensor | None,
    *,
    msa_norm_weight: Tensor,
    msa_norm_bias: Tensor,
    left_weight: Tensor,
    right_weight: Tensor,
    output_weight: Tensor,
    output_bias: Tensor,
    msa_norm_eps: float,
    denominator_eps: float,
    divide_before_projection: bool,
    clamp_denominator: bool,
    left_bias: Tensor | None = None,
    right_bias: Tensor | None = None,
    chunk_size: int | None = None,
    backend: str = "auto",
) -> Tensor:
    r"""
    Form the mask-weighted mean over sequence rows of the outer product of the left/right MSA
    projections and project it to a pair update, on the selected backend.
    """
    if chunk_size is not None:
        chunk_size = operator.index(chunk_size)
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")

    if msa_mask is not None:
        coefficients = msa_mask[..., None]
        keep = (
            coefficients
            if coefficients.dtype == torch.bool
            else ((coefficients != 0) | torch.isfinite(msa).all(-1, keepdim=True))
        )
        msa = torch.where(keep, msa, 0)

    resolved = resolve_tensor_backend(
        backend,
        tensors=(msa, msa_mask),
        supported=_SUPPORTED,
        public_default="eager",
        oops=_oops_outer_product_mean,
    )
    if resolved == "oops":
        prefix = msa.shape[:-3]
        flat_msa, flat_mask = msa, msa_mask
        dense = not isinstance(msa, NestedTensor) and msa.dim() >= 3 and msa.dim() != 4
        if dense:
            flat_batch = math.prod(prefix)
            flat_msa = msa.reshape(flat_batch, *msa.shape[-3:])
            if msa_mask is not None:
                flat_mask = torch.broadcast_to(msa_mask, msa.shape[:-1]).reshape(flat_batch, *msa.shape[-3:-1])
        elif (
            not isinstance(msa, NestedTensor)
            and msa.dim() == 4
            and msa_mask is not None
            and msa_mask.shape != msa.shape[:-1]
        ):
            flat_mask = torch.broadcast_to(msa_mask, msa.shape[:-1])
        try:
            result = _oops_outer_product_mean(
                flat_msa,
                flat_mask,
                msa_norm_weight=msa_norm_weight,
                msa_norm_bias=msa_norm_bias,
                left_weight=left_weight,
                right_weight=right_weight,
                output_weight=output_weight,
                left_bias=left_bias,
                right_bias=right_bias,
                output_bias=output_bias,
                msa_norm_eps=msa_norm_eps,
                denominator_eps=denominator_eps,
                divide_before_projection=divide_before_projection,
                clamp_denominator=clamp_denominator,
            )
        except OOpsUnsupportedError:
            if backend != "auto":
                raise
            backend = "eager"
        else:
            return result.reshape(*prefix, msa.shape[-2], msa.shape[-2], result.shape[-1]) if dense else result

    msa = layer_norm(
        msa,
        (msa.shape[-1],),
        msa_norm_weight,
        msa_norm_bias,
        msa_norm_eps,
        backend=backend,
    )
    left = F.linear(msa, left_weight, left_bias)
    right = F.linear(msa, right_weight, right_bias)
    if msa_mask is None:
        msa_mask = torch.ones_like(msa[..., 0] if msa.shape[-1] else msa.sum(-1))
    elif not isinstance(msa, NestedTensor):
        msa_mask = torch.broadcast_to(msa_mask, msa.shape[:-1])
    msa_mask = msa_mask.to(dtype=msa.dtype)
    left = left * msa_mask[..., None]
    right = right * msa_mask[..., None]

    if not isinstance(msa, NestedTensor):
        num_tokens = left.shape[-2]
        outer_channels = max(1, left.shape[-1] * right.shape[-1])
        batch_elems = max(1, math.prod(left.shape[:-3]))
        row_chunk = chunk_size
        col_chunk = num_tokens
        if row_chunk is None and not torch.compiler.is_compiling() and num_tokens > 1:
            total_elements = batch_elems * num_tokens * num_tokens * outer_channels
            if total_elements > _EAGER_OUTER_PRODUCT_ELEMENTS:
                per_row = batch_elems * num_tokens * outer_channels
                if per_row <= _EAGER_OUTER_PRODUCT_ELEMENTS:
                    row_chunk = max(1, _EAGER_OUTER_PRODUCT_ELEMENTS // per_row)
                else:
                    row_chunk = 1
                    col_chunk = max(1, _EAGER_OUTER_PRODUCT_ELEMENTS // (batch_elems * outer_channels))
        elif row_chunk is not None:
            col_chunk = num_tokens
        if row_chunk is not None and (row_chunk < num_tokens or col_chunk < num_tokens):
            return _chunked_outer_product_projection(
                left,
                right,
                msa_mask,
                output_weight=output_weight,
                output_bias=output_bias,
                denominator_eps=denominator_eps,
                divide_before_projection=divide_before_projection,
                clamp_denominator=clamp_denominator,
                row_chunk=row_chunk,
                col_chunk=col_chunk,
            )

    return _outer_product_tile(
        left,
        right,
        msa_mask,
        msa_mask,
        output_weight=output_weight,
        output_bias=output_bias,
        denominator_eps=denominator_eps,
        divide_before_projection=divide_before_projection,
        clamp_denominator=clamp_denominator,
    )


def _outer_product_tile(
    left: Tensor,
    right: Tensor,
    left_mask: Tensor,
    right_mask: Tensor,
    *,
    output_weight: Tensor,
    output_bias: Tensor,
    denominator_eps: float,
    divide_before_projection: bool,
    clamp_denominator: bool,
) -> Tensor:
    outer = torch.einsum("...sih,...sjk->...ijhk", left, right)
    outer = outer.reshape(*outer.shape[:-2], outer.shape[-2] * outer.shape[-1])
    count = torch.einsum("...si,...sj->...ij", left_mask, right_mask).unsqueeze(-1)
    if divide_before_projection:
        return F.linear(outer / count.clamp(min=1), output_weight, output_bias)
    denominator = count + denominator_eps
    if clamp_denominator:
        denominator = denominator.clamp_min(1)
    return F.linear(outer, output_weight, output_bias) / denominator


def _chunked_outer_product_projection(
    left: Tensor,
    right: Tensor,
    msa_mask: Tensor,
    *,
    output_weight: Tensor,
    output_bias: Tensor,
    denominator_eps: float,
    divide_before_projection: bool,
    clamp_denominator: bool,
    row_chunk: int,
    col_chunk: int,
) -> Tensor:
    num_tokens = left.shape[-2]
    prefix = left.shape[:-3]
    pair_size = output_weight.shape[0]
    inference = not torch.is_grad_enabled()
    output: Tensor | None = None
    row_pieces: list[Tensor] = []

    for row_start in range(0, num_tokens, row_chunk):
        rows = slice(row_start, min(row_start + row_chunk, num_tokens))
        left_tile = left[..., :, rows, :]
        left_mask_tile = msa_mask[..., :, rows]
        if col_chunk >= num_tokens:
            tile = _outer_product_tile(
                left_tile,
                right,
                left_mask_tile,
                msa_mask,
                output_weight=output_weight,
                output_bias=output_bias,
                denominator_eps=denominator_eps,
                divide_before_projection=divide_before_projection,
                clamp_denominator=clamp_denominator,
            )
            if inference:
                if output is None:
                    output = tile.new_empty((*prefix, num_tokens, num_tokens, pair_size))
                output[..., rows, :, :] = tile
            else:
                row_pieces.append(tile)
        else:
            col_pieces: list[Tensor] = []
            for col_start in range(0, num_tokens, col_chunk):
                cols = slice(col_start, min(col_start + col_chunk, num_tokens))
                tile = _outer_product_tile(
                    left_tile,
                    right[..., :, cols, :],
                    left_mask_tile,
                    msa_mask[..., :, cols],
                    output_weight=output_weight,
                    output_bias=output_bias,
                    denominator_eps=denominator_eps,
                    divide_before_projection=divide_before_projection,
                    clamp_denominator=clamp_denominator,
                )
                if inference:
                    if output is None:
                        output = tile.new_empty((*prefix, num_tokens, num_tokens, pair_size))
                    output[..., rows, cols, :] = tile
                else:
                    col_pieces.append(tile)
            if not inference:
                row_pieces.append(torch.cat(col_pieces, dim=-2))
    if output is not None:
        return output
    return torch.cat(row_pieces, dim=-3)
