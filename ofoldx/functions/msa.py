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

r"""MSA encoding, joint MSA/pair updates, and outer-product projections."""

from __future__ import annotations

import math
import operator
from collections.abc import Callable
from typing import Any, Literal, cast

import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from torch import Tensor, is_grad_enabled

from .backend.oops import OOpsUnsupportedError, oops_kernel
from .backend.resolve import resolve_tensor_backend
from .batch import nested_batch_dim, nested_like
from .normalization import layer_norm


def sample_msa_row_indices(
    reference: NestedTensor,
    *,
    generator: torch.Generator | None = None,
) -> NestedTensor:
    r"""Draw one uniformly sized random row subset per nested MSA batch item."""
    device = reference.device
    random_device = device if generator is None else generator.device
    lengths = reference.element_sizes()[:, 0]
    batch_size = lengths.numel()
    total_rows = int(lengths.sum())
    row_lengths = lengths.to(device)
    if total_rows == 0:
        return reference.packed_with_lengths(row_lengths.new_empty((0,)), torch.zeros(batch_size, dtype=torch.long))
    row_lengths_random = row_lengths.to(device=random_device, dtype=torch.float32)
    counts = (
        (torch.rand(batch_size, device=random_device, dtype=torch.float32, generator=generator) * row_lengths_random)
        .floor()
        .to(device=device, dtype=torch.long)
        .add(1)
        .clamp_max(16384)
        .minimum(row_lengths)
    )
    keys = torch.rand(total_rows, device=random_device, dtype=torch.float32, generator=generator).to(device)
    row_batch = torch.repeat_interleave(
        torch.arange(batch_size, device=device, dtype=torch.long), row_lengths, output_size=total_rows
    )
    order = torch.argsort(keys, descending=True, stable=True)
    order = order[torch.argsort(row_batch[order], stable=True)]
    sorted_batch = row_batch[order]
    row_offsets = row_lengths.cumsum(0) - row_lengths
    ranks = torch.arange(total_rows, device=device, dtype=torch.long) - row_offsets[sorted_batch]
    keep = ranks < counts[sorted_batch]
    selected = order[keep] - row_offsets[sorted_batch[keep]]
    return reference.packed_with_lengths(selected, counts.to(device="cpu", dtype=torch.long))


def select_msa_row_indices(
    msa_tokens: NestedTensor,
    msa_mask: Tensor,
    *,
    num_rows: int,
    gap_token_id: int,
    generator: torch.Generator | None = None,
) -> NestedTensor:
    r"""Select per-item recycle MSA row indices with valid rows before padded rows."""
    device = msa_tokens.device
    row_valid = msa_mask.bool().any(dim=-1)
    valid_values = row_valid.values().bool()
    if bool(valid_values.all()):
        row_valid = (msa_tokens != gap_token_id).any(dim=-1)
        valid_values = row_valid.values().bool()
    lengths = msa_tokens.element_sizes()[:, 0]
    batch_size = lengths.numel()
    total_rows = int(lengths.sum())
    row_lengths = lengths.to(device)
    if total_rows == 0 or num_rows <= 0:
        return msa_tokens.packed_with_lengths(
            torch.empty(0, device=device, dtype=torch.long), torch.zeros(batch_size, dtype=torch.long)
        )
    row_offsets = row_lengths.cumsum(0) - row_lengths
    row_batch = torch.repeat_interleave(
        torch.arange(batch_size, device=device, dtype=torch.long), row_lengths, output_size=total_rows
    )
    local_rows = torch.arange(total_rows, device=device, dtype=torch.long) - row_offsets[row_batch]
    random_device = device if generator is None else generator.device
    keys = torch.rand(total_rows, device=random_device, dtype=torch.float32, generator=generator).to(device)
    order = torch.argsort(keys, descending=True, stable=True)
    group = row_batch[order] * 2 + (~valid_values[order]).to(torch.long)
    order = order[torch.argsort(group, stable=True)]
    target = row_lengths.clamp_max(num_rows)
    ordered_batch = row_batch[order]
    ranks = torch.arange(total_rows, device=device, dtype=torch.long) - row_offsets[ordered_batch]
    selected = order[ranks < target[ordered_batch]]
    selected_local = local_rows[selected]
    return msa_tokens.packed_with_lengths(selected_local, target.to(device="cpu", dtype=torch.long))


def unbind_nested_or_batch(value: Tensor | None, *, batch_dim: int, count: int) -> tuple[Any, ...]:
    if value is None:
        return (None,) * count
    if isinstance(value, NestedTensor):
        return value.unbind(nested_batch_dim(value))
    return value.unbind(min(batch_dim, max(0, value.ndim - 1)))


def weighted_msa_mask(msa: Tensor, row_weights: Tensor, msa_mask: Tensor | None = None) -> Tensor:
    r"""Return ``structural_mask * sqrt(row_weights)`` for row-weighted outer-product mean."""
    if isinstance(msa, NestedTensor):
        batch_dim = nested_batch_dim(msa)
        msa_items = msa.unbind(batch_dim)
        count = len(msa_items)
        weight_parts = unbind_nested_or_batch(row_weights, batch_dim=batch_dim, count=count)
        masks = unbind_nested_or_batch(msa_mask, batch_dim=batch_dim, count=count)
        last_sample_dim = msa.ndim - 2
        ragged = tuple(dim for dim in msa.ragged_dims if dim < last_sample_dim)
        return nested_like(
            msa,
            [weighted_msa_mask(m, w, mask) for m, w, mask in zip(msa_items, weight_parts, masks, strict=True)],
            ragged_dims=ragged,
        )
    dtype = torch.promote_types(msa.dtype, row_weights.dtype)
    weights = row_weights.to(dtype=dtype)
    root = torch.where(
        weights > 0,
        torch.sqrt(weights.clamp_min(torch.finfo(dtype).tiny)),
        torch.zeros_like(weights),
    )
    if msa_mask is None:
        return root.unsqueeze(-1).expand(msa.shape[:-1])
    return msa_mask.to(dtype=dtype) * root.unsqueeze(-1)


def resolve_msa_row_chunk(msa: Tensor, cell_budget: int | None) -> int | None:
    if (
        cell_budget is None
        or cell_budget <= 0
        or is_grad_enabled()
        or torch.compiler.is_compiling()
        or not (type(msa) is Tensor or (isinstance(msa, NestedTensor) and msa.batch_first and msa.ndim == 4))
        or msa.ndim < 3
    ):
        return None
    num_rows, num_tokens = msa.shape[-3], msa.shape[-2]
    if num_rows <= 1 or num_tokens <= 0:
        return None
    if isinstance(msa, NestedTensor):
        if len(msa) == 0:
            return None
        total_tokens = int(msa.element_sizes()[:, 1].sum().item())
        if total_tokens <= 0:
            return None
        row_chunk = max(1, cell_budget // total_tokens)
        return row_chunk if num_rows > row_chunk else None
    batch_elems = max(1, math.prod(msa.shape[:-3]))
    row_chunk = max(1, cell_budget // (batch_elems * num_tokens))
    return row_chunk if num_rows > row_chunk else None


def token_valid_from_pair_mask(pair_mask: Tensor) -> Tensor:
    mask = pair_mask.bool()
    return mask.any(dim=-1) | mask.any(dim=-2)


_oops_pair_weighted_average = cast(Callable[..., Tensor], oops_kernel("pair_weighted_average"))


def pair_weighted_average(
    msa: Tensor,
    pair: Tensor,
    pair_mask: Tensor | None,
    *,
    msa_norm_weight: Tensor,
    msa_norm_bias: Tensor,
    pair_norm_weight: Tensor,
    pair_norm_bias: Tensor,
    value_weight: Tensor,
    gate_weight: Tensor,
    pair_logits_weight: Tensor,
    output_weight: Tensor,
    msa_norm_eps: float,
    pair_norm_eps: float,
    mask_mode: Literal["replace", "add"] = "replace",
    mask_value: float = -1e6,
    mask_in_projection_dtype: bool = False,
    backend: str,
) -> Tensor:
    r"""
    Average MSA values along the query-residue axis with per-head weights softmaxed from the pair
    representation, then sigmoid-gate and project back, on the selected backend.
    FP16 pair logits widen to FP32 only when needed to represent ``mask_value``, and FP64 is preserved.
    The eager and automatic backends also accept inputs without the leading batch axis.

    Args:
        msa: ``(B, S, N, msa_size)`` MSA representation.
        pair: ``(B, N, N, pair_size)`` pair representation.
        pair_mask: Optional validity mask broadcastable to ``(B, N, N)``. Zero selects an invalid key.
        msa_norm_weight: MSA LayerNorm weight.
        msa_norm_bias: MSA LayerNorm bias.
        pair_norm_weight: Pair LayerNorm weight.
        pair_norm_bias: Pair LayerNorm bias.
        value_weight: Bias-free value projection weight of shape ``(H * D, msa_size)``, with head width ``D``.
        gate_weight: Bias-free gate projection weight.
        pair_logits_weight: Bias-free pair-logit projection weight of shape ``(H, pair_size)``, with ``H`` heads.
        output_weight: Bias-free output projection weight.
        msa_norm_eps: Epsilon used by the MSA LayerNorm.
        pair_norm_eps: Epsilon used by the pair LayerNorm.
        mask_mode: Replace invalid logits or add the mask bias to them.
        mask_value: Finite bias for invalid logits. Replacement gives fully masked rows uniform weights
            and zero pair-logit gradients. Addition retains the gradient through every logit.
        mask_in_projection_dtype: Apply the bias in the projected dtype when it can represent the
            magnitude. Otherwise mask and normalize in at least FP32.
        backend: Operator provider; see [ofoldx.functions.backend][].

    Returns:
        ``(B, S, N, msa_size)`` MSA update, matching the shape of ``msa``.
    """
    if mask_mode not in ("replace", "add"):
        raise ValueError("mask_mode must be 'replace' or 'add'")
    if not abs(mask_value) <= torch.finfo(torch.float32).max:
        raise ValueError("mask_value must be finite in float32")
    if mask_in_projection_dtype:
        projection_dtype = msa.dtype
        if projection_dtype != torch.float64 and torch.is_autocast_enabled(msa.device.type):
            projection_dtype = torch.get_autocast_dtype(msa.device.type)
        mask_in_projection_dtype = abs(mask_value) <= torch.finfo(projection_dtype).max
    automatic = backend == "auto"
    if automatic and (
        msa.ndim == 3
        or torch.float64 in (msa.dtype, pair.dtype)
        or (msa.dtype != pair.dtype and not torch.is_autocast_enabled(msa.device.type))
        or (pair_mask is not None and pair_mask.dtype != torch.bool and not pair_mask.is_floating_point())
    ):
        backend = "eager"
    resolved = resolve_tensor_backend(
        backend,
        tensors=(msa, pair, pair_mask),
        supported=("oops", "eager"),
        public_default="eager",
        oops=_oops_pair_weighted_average,
    )
    num_attention_heads = pair_logits_weight.shape[0]
    if resolved == "oops":
        try:
            return _oops_pair_weighted_average(
                msa,
                pair,
                pair_mask,
                msa_norm_weight=msa_norm_weight,
                msa_norm_bias=msa_norm_bias,
                pair_norm_weight=pair_norm_weight,
                pair_norm_bias=pair_norm_bias,
                value_weight=value_weight,
                gate_weight=gate_weight,
                pair_logits_weight=pair_logits_weight,
                output_weight=output_weight,
                num_heads=num_attention_heads,
                msa_norm_eps=msa_norm_eps,
                pair_norm_eps=pair_norm_eps,
                mask_mode=mask_mode,
                mask_value=mask_value,
                mask_in_projection_dtype=mask_in_projection_dtype,
            )
        except OOpsUnsupportedError:
            if not automatic:
                raise
            backend = "eager"

    normalized = layer_norm(msa, (msa.shape[-1],), msa_norm_weight, msa_norm_bias, msa_norm_eps, backend=backend)
    values = torch.nn.functional.linear(normalized, value_weight).unflatten(-1, (num_attention_heads, -1))
    pair_normalized = layer_norm(
        pair,
        (pair.shape[-1],),
        pair_norm_weight,
        pair_norm_bias,
        pair_norm_eps,
        backend=backend,
    )
    logits = torch.nn.functional.linear(pair_normalized, pair_logits_weight).movedim(-1, -3)
    if pair_mask is not None:
        # Finite additive mask biases (e.g. -1e6, BF16 ULP = 4096) erase O(1) logits in half precision
        # unless mask_in_projection_dtype=True explicitly requests projection-dtype masking.
        if not mask_in_projection_dtype:
            logits = logits.to(torch.promote_types(logits.dtype, torch.float32))
        if pair_mask.ndim < 2:
            pair_mask = torch.atleast_2d(pair_mask)
        invalid = ~pair_mask.unsqueeze(-3).bool()
        if mask_mode == "add":
            logits = logits + invalid.to(logits.dtype) * mask_value
        else:
            logits = logits.masked_fill(invalid, mask_value)

    with torch.autocast(device_type=logits.device.type, enabled=False):
        weights = torch.softmax(logits, dim=-1).to(dtype=values.dtype)
    averaged = torch.einsum("...hij,...sjhd->...sihd", weights, values)
    averaged = averaged.reshape(*normalized.shape[:-1], value_weight.shape[0])
    gate_logits = torch.nn.functional.linear(normalized, gate_weight)
    gated = averaged * torch.sigmoid(gate_logits)
    return torch.nn.functional.linear(gated, output_weight)


_oops_outer_product_mean = cast(Callable[..., Tensor], oops_kernel("outer_product_mean"))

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
        supported=("oops", "eager"),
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


_oops_categorical_msa_projection = cast(Callable[..., Tensor], oops_kernel("categorical_msa_projection"))


def categorical_msa_projection(
    tokens: Tensor,
    continuous_features: Tensor,
    weight: Tensor,
    *,
    backend: str,
) -> Tensor:
    r"""
    Project categorical MSA tokens and two continuous features without materializing one-hot vectors.

    Args:
        tokens: MSA token indices with shape ``[..., M, N]``.
        continuous_features: Continuous MSA features with shape ``[..., M, N, 2]``.
        weight: Packed projection weight with shape ``[C, V + 2]``.
        backend: Operator provider; see [ofoldx.functions.backend][].

    Returns:
        Projected MSA features with shape ``[..., M, N, C]``.
    """
    expected_continuous_shape = (*tokens.shape, 2)
    if continuous_features.shape != expected_continuous_shape:
        raise ValueError(
            f"continuous_features must have shape {expected_continuous_shape}; "
            f"got {tuple(continuous_features.shape)}"
        )

    resolved = resolve_tensor_backend(
        backend,
        tensors=(tokens, continuous_features, weight),
        supported=("oops", "eager"),
        public_default="eager",
        oops=_oops_categorical_msa_projection,
    )
    if resolved == "oops":
        try:
            return _oops_categorical_msa_projection(tokens, continuous_features, weight)
        except OOpsUnsupportedError:
            if backend != "auto":
                raise

    continuous_projection = F.linear(
        continuous_features,
        weight[:, -2:],
    )
    categorical_table = weight[:, :-2].to(dtype=continuous_projection.dtype).T
    categorical_projection = F.embedding(tokens, categorical_table)
    return categorical_projection + continuous_projection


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
