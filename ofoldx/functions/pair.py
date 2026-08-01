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

r"""Pair-representation triangle updates and stacks."""

from __future__ import annotations

import math
import operator
from collections.abc import Callable
from typing import Literal, cast

import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from torch import Tensor, is_grad_enabled

from .backend.cueq import cueq_triangle_multiplication
from .backend.oops import OOpsUnsupportedError, oops_kernel
from .backend.resolve import CUEQ_AVAILABLE, resolve_tensor_backend
from .normalization import layer_norm

PairProjectionLayout = Literal["head_last", "head_major"]

_oops_pair_mask_from_token_mask = oops_kernel("pair_mask_from_token_mask")
_oops_pair_mask_from_msa_mask = oops_kernel("pair_mask_from_msa_mask")
_oops_norm_projection = oops_kernel("norm_projection")
_oops_factorized_pair_linear = cast(Callable[..., Tensor], oops_kernel("factorized_linear"))
_oops_triangle_multiplication = cast(Callable[..., Tensor], oops_kernel("triangle_multiplication"))

_EQUATIONS = {"outgoing": "...ikh,...jkh->...ijh", "incoming": "...kih,...kjh->...ijh"}
_EAGER_INFERENCE_PAIR_CELLS = 1_048_576
_HUGE_INFERENCE_PAIR_CELLS = 4_194_304


def residual_add(target: Tensor, update: Tensor, *, inplace: bool) -> Tensor:
    if (
        inplace
        and not is_grad_enabled()
        and not torch.compiler.is_compiling()
        and not torch._C._are_functorch_transforms_active()
        and type(target) is Tensor
        and type(update) is Tensor
        and target.shape == update.shape
        and target.dtype == torch.promote_types(target.dtype, update.dtype)
        and all(size <= 1 or stride != 0 for size, stride in zip(target.shape, target.stride(), strict=True))
    ):
        return target.add_(update)
    return target + update


def banded_pair_mask(axis: Tensor | NestedTensor, half_window: int) -> Tensor | NestedTensor:
    r"""
    Build a pair mask keeping positions within ``half_window`` of each other along one axis.

    A pair ``(i, j)`` is kept when ``abs(i - j) <= half_window``, where ``i`` and ``j`` count
    positions inside their own batch element. The diagonal is always kept, so a window of ``0``
    leaves every position attending only to itself. ``axis`` supplies the axis topology and its
    values are not read: for a dense tensor every row is a real position, and for a
    ``NestedTensor`` each element's own length bounds its band.

    Args:
        axis: `[..., N]` tensor, or a nested tensor with canonical ``(N_i,)`` elements, whose
            trailing axis is the banded one.
        half_window: Largest kept separation in positions; must not be negative.

    Returns:
        `[..., N, N]` boolean pair mask, nested when ``axis`` is nested.

    Raises:
        ValueError: If ``half_window`` is negative, or a nested ``axis`` is not canonically packed.
    """
    if half_window < 0:
        raise ValueError(f"half_window must not be negative, got {half_window}")

    if isinstance(axis, NestedTensor):
        if not axis.batch_first or axis.dim() != 2 or axis.ragged_dims != (0,) or axis.packed_dim_order != (0,):
            raise ValueError("nested axis elements must use explicit canonical (N_i,) packing")
        cpu_offsets = axis.packed_offsets(dtype=torch.int64)
        lengths = cpu_offsets[1:] - cpu_offsets[:-1]
        device = axis.values().device
        pair_values = _packed_banded_mask(
            axis.packed_offsets(device=device, dtype=torch.int64),
            half_window,
        )
        return axis.packed_with_square_lengths(pair_values, lengths)

    positions = torch.arange(axis.shape[-1], device=axis.device)
    mask = (positions[:, None] - positions[None, :]).abs() <= half_window
    return mask.expand(*axis.shape[:-1], *mask.shape)


def pair_mask_from_token_mask(token_mask: Tensor | NestedTensor, *, backend: str = "auto") -> Tensor | NestedTensor:
    r"""
    Build a pair-validity mask by taking the outer conjunction of a token mask.

    A token pair ``(i, j)`` is valid only when both token ``i`` and token ``j`` are valid, so the
    result is ``token_mask[..., :, None] & token_mask[..., None, :]``.

    Args:
        token_mask: ``[..., N_token]`` token-validity mask or nested ``(N_i,)`` elements.
            Nonzero values are valid.
        backend: Operator provider.

    Returns:
        ``[..., N_token, N_token]`` boolean pair-validity mask.
    """
    if not isinstance(token_mask, NestedTensor):
        if token_mask.dim() < 1:
            raise ValueError("token_mask must have at least one dimension")
        tokens = token_mask.bool()
        return tokens.unsqueeze(-1) & tokens.unsqueeze(-2)
    if token_mask.dim() != 2:
        raise ValueError("nested token_mask elements must have shape (N_i,)")
    provider = resolve_tensor_backend(
        backend,
        tensors=(token_mask,),
        supported=("oops", "eager"),
        public_default="eager",
        oops=_oops_pair_mask_from_token_mask,
    )
    if provider == "oops":
        try:
            return cast(NestedTensor, _oops_pair_mask_from_token_mask(token_mask))
        except OOpsUnsupportedError:
            if backend != "auto":
                raise
    return _nested_pair_mask(token_mask.bool(), token_mask)


def pair_mask_from_msa_mask(msa_mask: Tensor | NestedTensor, *, backend: str = "auto") -> Tensor | NestedTensor:
    r"""
    Build a token-pair mask from an MSA mask, keeping tokens with any valid MSA row.

    Args:
        msa_mask: ``[..., N_msa, N_token]`` MSA-validity mask or nested ``(M_i, N_i)`` elements.
            Nonzero values are valid.
        backend: Operator provider.

    Returns:
        ``[..., N_token, N_token]`` boolean pair-validity mask for tokens with at least one valid
            MSA row.
    """
    if not isinstance(msa_mask, NestedTensor):
        if msa_mask.dim() < 2:
            raise ValueError("msa_mask must have at least two dimensions")
        return pair_mask_from_token_mask(msa_mask.bool().any(dim=-2), backend=backend)
    if msa_mask.dim() != 3:
        raise ValueError("nested msa_mask elements must have shape (M_i, N_i)")
    provider = resolve_tensor_backend(
        backend,
        tensors=(msa_mask,),
        supported=("oops", "eager"),
        public_default="eager",
        oops=_oops_pair_mask_from_msa_mask,
    )
    if provider == "oops":
        try:
            return cast(NestedTensor, _oops_pair_mask_from_msa_mask(msa_mask))
        except OOpsUnsupportedError:
            if backend != "auto":
                raise
    tokens = msa_mask.bool().any(dim=1 if msa_mask.batch_first else 0)
    return _nested_pair_mask(tokens, msa_mask)


def pair_norm_projection(
    pair: Tensor,
    norm_weight: Tensor,
    norm_bias: Tensor | None,
    projection_weight: Tensor,
    eps: float = 1e-5,
    *,
    output_layout: PairProjectionLayout = "head_last",
    backend: str,
) -> Tensor:
    r"""
    Normalize pair features and project them to attention heads.

    ``pair`` has shape ``[..., Q, K, C]`` and ``projection_weight`` has shape
    ``[H, C]``. ``output_layout="head_last"`` returns ``[..., Q, K, H]``;
    ``"head_major"`` returns a contiguous ``[..., H, Q, K]`` tensor.

    Both layouts normalize the channel axis with standard PyTorch LayerNorm
    semantics before the bias-free linear projection. An explicit ``"oops"``
    request uses the OOps projection. With ``"auto"``, an unsupported OOps
    projection falls back to LayerNorm followed by a linear projection.

    Args:
        pair: Pair representation ``[..., Q, K, C]``.
        norm_weight: LayerNorm scale ``[C]``.
        norm_bias: Optional LayerNorm shift ``[C]``.
        projection_weight: Bias-free projection weight ``[H, C]``.
        eps: Value added to the variance for numerical stability.
        output_layout: Position of the projected head dimension.
        backend: Operator provider; see [ofoldx.functions.backend][].

    Returns:
        Projected pair features in the requested layout.

    Raises:
        ValueError: If tensor shapes or ``output_layout`` are unsupported.
    """
    _check_shapes(pair, norm_weight, norm_bias, projection_weight)
    if output_layout not in ("head_last", "head_major"):
        raise ValueError("output_layout must be 'head_last' or 'head_major'")

    resolved = resolve_tensor_backend(
        backend,
        tensors=(pair, norm_weight, norm_bias, projection_weight),
        supported=("oops", "eager"),
        public_default="eager",
        oops=_oops_norm_projection,
    )
    if resolved == "oops":
        try:
            return cast(
                Tensor,
                _oops_norm_projection(
                    pair,
                    pair_norm_weight=norm_weight,
                    pair_norm_bias=norm_bias,
                    projection_weight=projection_weight,
                    pair_norm_eps=eps,
                    output_layout=output_layout,
                ),
            )
        except OOpsUnsupportedError:
            if backend != "auto":
                raise
        backend = "eager"
    normalized = layer_norm(pair, (pair.shape[-1],), norm_weight, norm_bias, eps, backend=backend)
    projected = F.linear(normalized, projection_weight)
    if output_layout == "head_last":
        return projected
    return projected.movedim(-1, -3).contiguous()


def factorized_pair_linear(
    pair_features: Tensor,
    token_features: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    *,
    pair_prefix_size: int,
    backend: str,
) -> Tensor:
    r"""
    Project pair features and one token feature track used on both pair axes.

    ``weight`` follows the packed column order
    ``[pair_prefix, token_i, token_j, pair_suffix]``.

    Args:
        pair_features: Pairwise features with shape ``[..., N, N, P]``.
        token_features: Per-token features with shape ``[..., N, T]``.
        weight: Linear projection weight with shape ``[C, P + 2 * T]``.
        bias: Optional linear projection bias with shape ``[C]``.
        pair_prefix_size: Number of pair-feature columns before the token blocks.
        backend: Operator provider; see [ofoldx.functions.backend][].

    Returns:
        Projected pair features with shape ``[..., N, N, C]``.
    """
    resolved = resolve_tensor_backend(
        backend,
        tensors=(pair_features, token_features, weight, bias),
        supported=("oops", "eager"),
        public_default="eager",
        oops=_oops_factorized_pair_linear,
    )
    if resolved == "oops":
        try:
            return _oops_factorized_pair_linear(
                pair_features,
                token_features,
                weight,
                bias,
                pair_prefix_size=pair_prefix_size,
            )
        except OOpsUnsupportedError:
            if backend != "auto":
                raise

    token_size = token_features.shape[-1]
    left_end = pair_prefix_size + token_size
    right_end = left_end + token_size
    pair_weight = torch.cat((weight[:, :pair_prefix_size], weight[:, right_end:]), dim=-1)
    return (
        F.linear(pair_features, pair_weight)
        + F.linear(token_features, weight[:, pair_prefix_size:left_end]).unsqueeze(-2)
        + F.linear(token_features, weight[:, left_end:right_end], bias).unsqueeze(-3)
    )


def triangle_multiplication(
    pair: Tensor,
    pair_mask: Tensor | None,
    *,
    direction: Literal["incoming", "outgoing"],
    input_norm_weight: Tensor | None,
    input_norm_bias: Tensor | None,
    left_value_weight: Tensor,
    left_gate_weight: Tensor,
    right_value_weight: Tensor,
    right_gate_weight: Tensor,
    output_norm_weight: Tensor | None,
    output_norm_bias: Tensor | None,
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
    supported: tuple[str, ...] = ("oops", "cueq", "eager")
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

    affine = all(
        value is not None for value in (input_norm_weight, input_norm_bias, output_norm_weight, output_norm_bias)
    )
    if automatic and not affine:
        supported = tuple(provider for provider in supported if provider != "oops")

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
        if not affine:
            raise OOpsUnsupportedError("OOps triangle multiplication requires affine input and output normalization")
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


@torch.library.custom_op("ofoldx::_packed_banded_mask", mutates_args=())
def _packed_banded_mask(offsets: Tensor, half_window: int) -> Tensor:
    r"""Build packed square band values from device row splits."""
    lengths = offsets[1:] - offsets[:-1]
    batch_indices = torch.arange(lengths.shape[0], device=offsets.device, dtype=torch.long)
    pair_lengths = lengths.square()
    pair_batch_indices = torch.repeat_interleave(batch_indices, pair_lengths)
    pair_offsets = F.pad(pair_lengths.cumsum(0), (1, 0))
    positions = torch.arange(pair_batch_indices.shape[0], device=offsets.device, dtype=torch.long)
    local_positions = positions - pair_offsets.index_select(0, pair_batch_indices)
    pair_token_counts = lengths.index_select(0, pair_batch_indices)
    rows = torch.div(local_positions, pair_token_counts, rounding_mode="floor")
    columns = torch.remainder(local_positions, pair_token_counts)
    return (rows - columns).abs() <= half_window


@torch.library.register_fake(_packed_banded_mask)
def _packed_banded_mask_fake(offsets: Tensor, half_window: int) -> Tensor:
    del half_window
    output_size = torch.library.get_ctx().new_dynamic_size(min=0)
    return offsets.new_empty((output_size,), dtype=torch.bool)


def _nested_pair_mask(tokens: Tensor, reference: NestedTensor) -> NestedTensor:
    # Reducing a ragged MSA depth can leave dense (batch, tokens) values.
    if isinstance(tokens, NestedTensor) and tokens.ragged_dims:
        rows = tokens if tokens.batch_first else tokens.transpose(0, 1)
        pairs = rows.unsqueeze(-1) & rows.unsqueeze(-2)
        return cast(NestedTensor, pairs if reference.batch_first else pairs.transpose(0, 1))
    values = tokens.values() if isinstance(tokens, NestedTensor) else tokens
    pairs = values.unsqueeze(-1) & values.unsqueeze(-2)
    return reference.packed_with_square_lengths(pairs.flatten(), reference.element_sizes()[:, -1])


def _check_shapes(
    pair: Tensor,
    norm_weight: Tensor,
    norm_bias: Tensor | None,
    projection_weight: Tensor,
) -> None:
    if pair.dim() < 3:
        raise ValueError("pair must have shape (..., Q, K, C)")
    pair_size = pair.shape[-1]
    if norm_weight.shape != (pair_size,):
        raise ValueError(f"norm_weight must have shape {(pair_size,)}; got {tuple(norm_weight.shape)}")
    if norm_bias is not None and norm_bias.shape != (pair_size,):
        raise ValueError(f"norm_bias must have shape {(pair_size,)}; got {tuple(norm_bias.shape)}")
    if projection_weight.dim() != 2 or projection_weight.shape[1] != pair_size or projection_weight.shape[0] <= 0:
        raise ValueError(f"projection_weight must have shape (H, {pair_size}) with H > 0")


def _chunked_triangle_multiplication(
    pair: Tensor,
    pair_mask: Tensor | None,
    *,
    direction: Literal["incoming", "outgoing"],
    input_norm_weight: Tensor | None,
    input_norm_bias: Tensor | None,
    left_value_weight: Tensor,
    left_gate_weight: Tensor,
    right_value_weight: Tensor,
    right_gate_weight: Tensor,
    output_norm_weight: Tensor | None,
    output_norm_bias: Tensor | None,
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
