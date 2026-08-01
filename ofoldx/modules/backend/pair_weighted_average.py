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

r"""Backend-dispatched MSA pair-weighted averaging."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal, cast

import torch
from torch import Tensor

from .normalization import layer_norm
from .oops import OOpsUnsupportedError, oops_kernel
from .resolve import resolve_tensor_backend

_oops_pair_weighted_average = cast(Callable[..., Tensor], oops_kernel("pair_weighted_average"))

_SUPPORTED = ("oops", "eager")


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
    num_attention_heads: int,
    head_size: int,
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
        value_weight: Bias-free value projection weight.
        gate_weight: Bias-free gate projection weight.
        pair_logits_weight: Bias-free pair-logit projection weight.
        output_weight: Bias-free output projection weight.
        num_attention_heads: Number of attention heads.
        head_size: Width of each attention head.
        msa_norm_eps: Epsilon used by the MSA LayerNorm.
        pair_norm_eps: Epsilon used by the pair LayerNorm.
        mask_mode: Replace invalid logits or add the mask bias to them.
        mask_value: Finite bias for invalid logits. Replacement gives fully masked rows uniform weights
            and zero pair-logit gradients. Addition retains the gradient through every logit.
        mask_in_projection_dtype: Apply the bias in the projected dtype when it can represent the
            magnitude. Otherwise mask and normalize in at least FP32.
        backend: Operator provider; see [ofoldx.modules.backend][].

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
        supported=_SUPPORTED,
        public_default="eager",
        oops=_oops_pair_weighted_average,
    )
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
    values = torch.nn.functional.linear(normalized, value_weight).reshape(
        *normalized.shape[:-1],
        num_attention_heads,
        head_size,
    )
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
    averaged = averaged.reshape(*normalized.shape[:-1], num_attention_heads * head_size)
    gate_logits = torch.nn.functional.linear(normalized, gate_weight)
    gated = averaged * torch.sigmoid(gate_logits)
    return torch.nn.functional.linear(gated, output_weight)
