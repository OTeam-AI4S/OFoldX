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

r"""Shared attention contract and backend orchestration."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal, overload

import torch
from danling.tensors import NestedTensor
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

from ..backend.oops import OOpsUnsupportedError
from ..backend.resolve import DEEPSPEED_AVAILABLE, resolve_config_backend, resolve_tensor_backend


@overload
def projected_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    biases: Sequence[Tensor] | None = ...,
    attention_mask: Tensor | None = ...,
    dropout_p: float = ...,
    scale: float | None = ...,
    return_weights: Literal[False] = ...,
    backend: str = ...,
) -> Tensor: ...


@overload
def projected_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    biases: Sequence[Tensor] | None = ...,
    attention_mask: Tensor | None = ...,
    dropout_p: float = ...,
    scale: float | None = ...,
    return_weights: Literal[True],
    backend: str = ...,
) -> tuple[Tensor, Tensor]: ...


def projected_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    biases: Sequence[Tensor] | None = None,
    attention_mask: Tensor | None = None,
    dropout_p: float = 0.0,
    scale: float | None = None,
    return_weights: bool = False,
    backend: str = "auto",
) -> Tensor | tuple[Tensor, Tensor]:
    r"""
    Apply attention to projected head-major query, key, and value tensors.
    Queries with no valid keys have zero output and zero attention weights.

    Args:
        query: Query tensor with shape
            ``(..., num_attention_heads, num_query_tokens, head_size)``.
        key: Key tensor with shape
            ``(..., num_attention_heads, num_key_tokens, head_size)``.
        value: Value tensor with shape
            ``(..., num_attention_heads, num_key_tokens, value_size)``.
        biases: Optional additive pair biases broadcastable to
            ``(..., num_attention_heads, num_query_tokens, num_key_tokens)``.
            For nested queries with ``(*prefix, S, H, Q, D)`` elements, a nested
            ``(*prefix, H, Q, K)`` bias is shared across groups if its prefix broadcasts
            in every sample. Use explicit singleton prefix axes to vary the bias by group.
        attention_mask: Optional boolean pair-first keep-mask. A trailing
            ``(num_query_tokens, num_key_tokens)`` payload is a pair mask;
            ``(num_key_tokens,)`` is shared key validity, and an explicit
            singleton query axis disambiguates prefix-specific key validity.
            Head-specific masks retain every prefix position followed by the
            head axis.
        dropout_p: Dropout probability applied to attention weights.
        scale: Optional multiplier applied to query-key logits. ``None`` uses
            ``head_size ** -0.5``.
        return_weights: Return the post-dropout weights in the eager accumulation dtype.
        backend: Backend preference. Returning weights requires eager attention.

    Returns:
        Attention values with shape
            ``(..., num_attention_heads, num_query_tokens, value_size)``. With ``return_weights=True``,
            return a tuple of these values and the attention weights of shape
            ``(..., num_attention_heads, num_query_tokens, num_key_tokens)``.
    """
    from .eager import _eager_attention
    from .oops import _oops_pair_bias_attention

    attention_mask = _prepare_attention_mask(query, key, value, attention_mask)
    if return_weights:
        resolve_config_backend(backend)
        output, weights = _eager_attention(
            query,
            key,
            value,
            biases=biases,
            attention_mask=attention_mask,
            dropout_p=dropout_p,
            scale=scale,
            return_weights=True,
        )
        return _zero_fully_masked_rows(output, attention_mask), weights
    supported: tuple[str, ...]
    if dropout_p or value.shape[-1] != query.shape[-1]:
        supported = ("sdpa", "eager")
    elif isinstance(query, NestedTensor):
        supported = _nested_attention_backends(backend, query, biases)
    else:
        supported = ("oops", "sdpa", "eager")
    resolved = resolve_tensor_backend(
        backend,
        tensors=(query, key, value, attention_mask, *(biases or ())),
        supported=supported,
        public_default="sdpa",
        oops=_oops_pair_bias_attention,
    )
    return _attend(
        query,
        key,
        value,
        biases=biases,
        attention_mask=attention_mask,
        dropout_p=dropout_p,
        scale=scale,
        backend=resolved,
        automatic=backend == "auto",
    )


def multihead_projected_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    biases: Sequence[Tensor] | None = None,
    attention_mask: Tensor | None = None,
    dropout_p: float = 0.0,
    single: Tensor | None = None,
    gate_weight: Tensor | None = None,
    gate_bias: Tensor | None = None,
    output_weight: Tensor | None = None,
    output_bias: Tensor | None = None,
    backend: str = "auto",
) -> tuple[Tensor, bool]:
    r"""
    Dispatch unscaled head-major projections across attention providers.

    When ``single``, ``gate_weight``, and ``output_weight`` are supplied alongside a nonempty
    ``biases`` sequence and ``backend`` resolves to ``"oops"``, runs the fused gated attention and
    output projection kernel and returns ``(merged_output, True)``. Otherwise returns
    ``(head_output, False)`` with shape ``(..., num_query_tokens, num_attention_heads, value_size)``.
    """
    from .oops import _oops_gated_attention, _oops_gated_pair_bias_attention, _oops_pair_bias_attention

    attention_mask = _prepare_attention_mask(query, key, value, attention_mask)
    supported: tuple[str, ...]
    if dropout_p or value.shape[-1] != query.shape[-1]:
        supported = ("sdpa", "eager")
    elif isinstance(query, NestedTensor):
        supported = _nested_attention_backends(backend, query, biases)
    else:
        supported = ("oops", "apex", "deepspeed", "sdpa", "eager")
    gated = bool(biases) and single is not None and gate_weight is not None and output_weight is not None
    automatic = backend == "auto"
    resolved = resolve_tensor_backend(
        backend,
        tensors=(single, query, key, value, attention_mask, *(biases or ())),
        supported=supported,
        public_default="sdpa",
        oops=_oops_gated_pair_bias_attention if gated else _oops_pair_bias_attention,
    )
    if resolved in {"eager", "apex", "deepspeed"}:
        scale: float | None = None
    else:
        query = query / math.sqrt(query.shape[-1])
        scale = 1.0
    if resolved == "oops" and gated:
        assert single is not None and gate_weight is not None and output_weight is not None
        try:
            return (
                _oops_gated_attention(
                    single,
                    query,
                    key,
                    value,
                    biases=biases,
                    attention_mask=attention_mask,
                    gate_weight=gate_weight,
                    output_weight=output_weight,
                    gate_bias=gate_bias,
                    output_bias=output_bias,
                ),
                True,
            )
        except OOpsUnsupportedError:
            if not automatic:
                raise
            resolved = "sdpa"
    output = _attend(
        query,
        key,
        value,
        biases=biases,
        attention_mask=attention_mask,
        dropout_p=dropout_p,
        scale=scale,
        backend=resolved,
        automatic=automatic,
    )
    return output.transpose(-2, -3), False


def _prepare_attention_mask(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    attention_mask: Tensor | None,
) -> Tensor | None:
    r"""Normalize key or pair masks before projection-specific provider selection."""
    num_attention_heads = query.shape[-3]
    if isinstance(query, NestedTensor):
        if not isinstance(key, NestedTensor) or not isinstance(value, NestedTensor):
            raise ValueError("nested attention requires NestedTensor query/key/value")
        if attention_mask is not None and not isinstance(attention_mask, NestedTensor):
            raise ValueError("nested attention requires a NestedTensor mask")
        return _normalize_nested_mask(
            None if attention_mask is None else attention_mask.bool(),
            prefix_rank=query.dim() - 3,
            num_attention_heads=num_attention_heads,
            num_queries=query.shape[-2],
            num_keys=key.shape[-2],
        )
    return _normalize_attention_mask(
        attention_mask,
        prefix_shape=query.shape[:-3],
        num_attention_heads=num_attention_heads,
        num_queries=query.shape[-2],
        num_keys=key.shape[-2],
    )


def _attend(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    biases: Sequence[Tensor] | None,
    attention_mask: Tensor | None,
    dropout_p: float,
    scale: float | None,
    backend: str,
    automatic: bool,
) -> Tensor:
    r"""Run the selected provider on head-major projections with a normalized keep-mask."""
    from .eager import _eager_attention
    from .oops import _oops_attention
    from .sdpa import _sdpa_attention

    if backend == "oops":
        try:
            return _oops_attention(query, key, value, biases=biases, attention_mask=attention_mask, scale=scale)
        except OOpsUnsupportedError:
            if not automatic:
                raise
    if backend in {"apex", "deepspeed"}:
        from .apex import _apex_attention
        from .deepspeed import _deepspeed_attention

        provider_output = None
        if backend == "apex":
            provider_output = _apex_attention(query, key, value, biases=biases, attention_mask=attention_mask)
        if provider_output is None and (backend == "deepspeed" or (automatic and DEEPSPEED_AVAILABLE)):
            provider_output = _deepspeed_attention(query, key, value, biases=biases, attention_mask=attention_mask)
        if provider_output is not None:
            return _zero_fully_masked_rows(provider_output, attention_mask)
    if backend == "eager":
        output = _eager_attention(
            query, key, value, biases=biases, attention_mask=attention_mask, dropout_p=dropout_p, scale=scale
        )
    else:
        output = _sdpa_attention(
            query, key, value, biases=biases, attention_mask=attention_mask, dropout_p=dropout_p, scale=scale
        )
    return _zero_fully_masked_rows(output, attention_mask)


def _nested_attention_backends(backend: str, query: NestedTensor, biases: Sequence[Tensor] | None) -> tuple[str, ...]:
    r"""OOps accepts one ragged group axis after a static prefix and requires a nested bias."""
    if backend == "auto":
        group_axis = query.dim() - 5
        if any(axis < group_axis for axis in query.ragged_dims):
            return ("sdpa", "eager")
        if biases and not any(isinstance(bias, NestedTensor) for bias in biases):
            return ("sdpa", "eager")
    return ("oops", "sdpa", "eager")


def _normalize_attention_mask(
    attention_mask: Tensor | None,
    *,
    prefix_shape: torch.Size,
    num_attention_heads: int,
    num_queries: int,
    num_keys: int,
) -> Tensor | None:
    r"""
    Normalize a public pair-first keep-mask before provider dispatch.

    A mask without a head axis is returned as ``(..., q|1, k)``; an
    explicitly head-specific mask is returned as ``(..., heads|1, q|1, k)``.
    Prefix axes are expanded to ``prefix_shape`` while singleton query and
    head axes are retained for provider capability checks. Head-specific
    forms include every prefix position so the head axis cannot change
    ownership when two dimension sizes happen to coincide.
    """
    if attention_mask is None:
        return None
    mask = attention_mask.bool()

    if mask.dim() >= 2 and _size_in(mask.shape[-2], num_queries, 1) and _size_in(mask.shape[-1], num_keys, 1):
        query_payload = mask.shape[-2]
        if mask.dim() - 2 <= len(prefix_shape):
            normalized = _try_broadcast_to_attention_shape(
                mask,
                (*prefix_shape, query_payload, num_keys),
                tail_dims=2,
            )
            if normalized is not None:
                return normalized

        if mask.dim() == len(prefix_shape) + 3 and _size_in(mask.shape[-3], num_attention_heads, 1):
            head_payload = mask.shape[-3]
            normalized = _try_broadcast_to_attention_shape(
                mask,
                (*prefix_shape, head_payload, query_payload, num_keys),
                tail_dims=3,
            )
            if normalized is not None:
                return normalized

    if (
        mask.dim() == len(prefix_shape) + 2
        and _size_in(mask.shape[-2], num_attention_heads, 1)
        and _size_in(mask.shape[-1], num_keys, 1)
    ):
        head_payload = mask.shape[-2]
        normalized = _try_broadcast_to_attention_shape(
            mask,
            (*prefix_shape, head_payload, num_keys),
            tail_dims=2,
        )
        if normalized is not None:
            return normalized.unsqueeze(-2)

    if mask.dim() >= 1 and _size_in(mask.shape[-1], num_keys, 1) and mask.dim() - 1 <= len(prefix_shape):
        normalized = _try_broadcast_to_attention_shape(
            mask,
            (*prefix_shape, num_keys),
            tail_dims=1,
        )
        if normalized is not None:
            return normalized.unsqueeze(-2)

    raise ValueError(
        "attention_mask must be a pair-first boolean mask with trailing "
        f"({num_queries}, {num_keys}), (..., 1, {num_keys}), "
        f"(..., {num_attention_heads}, {num_keys}), or ({num_keys},); "
        f"got {tuple(attention_mask.shape)}"
    )


def _try_broadcast_to_attention_shape(
    tensor: Tensor,
    target_shape: tuple[int, ...],
    *,
    tail_dims: int,
) -> Tensor | None:
    r"""Return the ordinary broadcast to ``target_shape``, or ``None`` when incompatible."""
    try:
        return _align_attention_prefix(tensor, len(target_shape), tail_dims=tail_dims).expand(target_shape)
    except RuntimeError:
        return None


def _size_in(size: int, *candidates: int) -> bool:
    r"""Compare an axis size by equality; hashing a symbolic size would specialize it under compilation."""
    return any(size == candidate for candidate in candidates)


def _normalize_nested_mask(
    mask: Tensor | None,
    *,
    prefix_rank: int,
    num_attention_heads: int,
    num_queries: int,
    num_keys: int,
) -> Tensor | None:
    r"""Declare key, query and optional head axes without padding ragged masks."""
    if mask is None:
        return None
    torch._check_value(
        (mask.shape[-1] == 1) | (mask.shape[-1] == num_keys),
        lambda: "nested attention mask key axis must match key tokens",
    )
    if mask.dim() == prefix_rank + 1:
        return mask.unsqueeze(-2)
    if mask.dim() == prefix_rank + 2:
        # A pair mask may have an independently computed, data-dependent
        # query extent. Only a known head axis can denote per-head keys.
        rows = mask.shape[-2]
        if statically_known_true(rows == num_attention_heads) and not (
            statically_known_true(rows == 1) or statically_known_true(rows == num_queries)
        ):
            return mask.unsqueeze(-2)
        mask = mask.unsqueeze(-3)
    if mask.dim() != prefix_rank + 3:
        raise ValueError("nested attention mask must declare key validity or pair-first query/key axes")
    torch._check_value(
        ((mask.shape[-3] == 1) | (mask.shape[-3] == num_attention_heads))
        & ((mask.shape[-2] == 1) | (mask.shape[-2] == num_queries)),
        lambda: "nested attention mask must declare key validity or pair-first query/key axes",
    )
    return mask


def _align_nested_bias(query: Tensor, bias: Tensor) -> Tensor:
    r"""An omitted group axis takes precedence only if every sample matches the prefix."""
    if not isinstance(query, NestedTensor) or not isinstance(bias, NestedTensor):
        return bias
    prefix_rank = query.dim() - 5  # Exclude batch, groups, heads, tokens and channels.
    if prefix_rank < 1 or bias.dim() != query.dim() - 1:
        return bias
    if query.batch_first != bias.batch_first:
        bias = bias.transpose(0, 1)
    if any(axis < prefix_rank for axis in query.ragged_dims + bias.ragged_dims):
        prefix = bias.element_sizes()[:, :-3]
        shared = bool(torch.all((prefix == 1) | (prefix == query.element_sizes()[:, :-4])))
    else:
        # Static axes can be compared symbolically without reading tensor data.
        shared = all(_size_in(b, 1, q) for b, q in zip(bias.shape[:-3], query.shape[:-4], strict=True))
    if shared:
        return bias.unsqueeze(-4)
    # Keep the sample axis in place when combining shared and per-group biases.
    return bias.unsqueeze(1) if bias.batch_first else bias.unsqueeze(2).transpose(0, 2)


def _attention_dtype(query: Tensor, biases: Sequence[Tensor] | None) -> torch.dtype:
    r"""Keep the precision of the query and every additive bias."""
    dtype = query.dtype
    for bias in biases or ():
        dtype = torch.promote_types(dtype, bias.dtype)
    return dtype


def _sum_biases(biases: Sequence[Tensor]) -> Tensor:
    r"""Add a nonempty sequence of broadcastable attention biases."""
    total = biases[0]
    for bias in biases[1:]:
        total = total + bias
    return total


def _zero_fully_masked_rows(
    output: Tensor,
    attention_mask: Tensor | None,
) -> Tensor:
    r"""
    Zero pre-projection attention values for queries with no valid key.

    ``output`` has head-major shape ``(..., heads, queries, value_size)`` and
    the public mask has already been normalized. Zeroing here preserves any
    bias subsequently owned by an output projection.
    """
    if attention_mask is None:
        return output
    valid_rows = _attention_mask_view(output, attention_mask).any(dim=-1, keepdim=True)
    return output.masked_fill(~valid_rows, 0)


def _attention_mask_view(reference: Tensor, attention_mask: Tensor) -> Tensor:
    r"""
    Insert the omitted head axis without materializing broadcast attention weights.

    ``reference`` has head-major shape ``(..., heads, queries, channels)`` and
    ``attention_mask`` has already been normalized.
    """
    if attention_mask.dim() == reference.dim():
        return attention_mask
    if attention_mask.dim() == reference.dim() - 1:
        return attention_mask.unsqueeze(-3)
    raise ValueError(
        f"normalized attention_mask with shape {tuple(attention_mask.shape)} does not match "
        f"attention reference with shape {tuple(reference.shape)}"
    )


def _align_attention_prefix(tensor: Tensor, ndim: int, *, tail_dims: int) -> Tensor:
    r"""Insert missing sample axes between the supplied batch prefix and the attention payload."""
    if tensor.ndim >= ndim:
        return tensor
    source_prefix = tensor.shape[:-tail_dims]
    source_tail = tensor.shape[-tail_dims:]
    return tensor.reshape(*source_prefix, *((1,) * (ndim - tensor.ndim)), *source_tail)
