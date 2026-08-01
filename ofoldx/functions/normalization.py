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

r"""Backend-dispatched normalization operators."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import cast

import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from torch import Tensor

from .backend.apex import apex_layer_norm
from .backend.deepspeed import deepspeed_layer_norm
from .backend.oops import OOpsUnsupportedError, oops_kernel
from .backend.resolve import resolve_tensor_backend

_oops_layer_norm = oops_kernel("layer_norm")
_oops_adaptive_layer_norm = cast(Callable[..., Tensor], oops_kernel("adaptive_layer_norm"))


def layer_norm(
    input: Tensor,
    normalized_shape: Sequence[int],
    weight: Tensor | None,
    bias: Tensor | None,
    eps: float,
    *,
    backend: str,
) -> Tensor:
    r"""
    Apply layer normalization with a selectable backend.

    The eager and OOps backends support float32 affine parameters with half-precision activations. The result keeps
    the activation dtype.

    Args:
        input: Tensor whose trailing dimensions are normalized.
        normalized_shape: Sizes of the trailing dimensions to normalize.
        weight: Optional affine scale with shape ``normalized_shape``.
        bias: Optional affine bias with shape ``normalized_shape``.
        eps: Value added to the variance for numerical stability.
        backend: Backend used for normalization.

    Returns:
        A normalized tensor with the same shape as ``input``.
    """
    automatic = backend == "auto"
    autocast = torch.is_autocast_enabled(input.device.type)
    affine_dtypes = {t.dtype for t in (weight, bias) if t is not None}
    mixed_affine = not autocast and input.dtype in (torch.float16, torch.bfloat16) and affine_dtypes == {torch.float32}
    supported: tuple[str, ...] = ("oops", "apex", "deepspeed", "eager")
    if automatic:
        dtypes = affine_dtypes | {input.dtype}
        if mixed_affine:
            supported = ("oops", "eager")
        elif torch.float64 in dtypes or (not autocast and len(dtypes) > 1):
            supported = ("eager",)
        elif isinstance(input, NestedTensor):
            supported = ("oops", "eager")
    resolved = resolve_tensor_backend(
        backend,
        tensors=(input, weight, bias),
        supported=supported,
        public_default="eager",
        oops=_oops_layer_norm,
    )
    if resolved == "oops":
        try:
            return cast(Tensor, _oops_layer_norm(input, normalized_shape, weight=weight, bias=bias, eps=eps))
        except OOpsUnsupportedError:
            if not automatic:
                raise
            resolved = resolve_tensor_backend(
                "auto",
                tensors=(input, weight, bias),
                supported=tuple(provider for provider in supported if provider != "oops"),
                public_default="eager",
            )
    if resolved == "apex" and input.is_cuda:
        output = apex_layer_norm(input, normalized_shape, weight, bias, eps)
        if output is not None:
            return output
        if automatic:
            resolved = resolve_tensor_backend(
                "auto", tensors=(input,), supported=("deepspeed", "eager"), public_default="eager"
            )
    needs_grad = torch.is_grad_enabled() and any(
        tensor is not None and tensor.requires_grad for tensor in (input, weight, bias)
    )
    if resolved == "deepspeed" and input.is_cuda and len(normalized_shape) == 1 and not needs_grad:
        return deepspeed_layer_norm(input, weight, bias, eps)
    activation = input.to(dtype=torch.float32) if mixed_affine else input
    output = F.layer_norm(activation, tuple(normalized_shape), weight, bias, eps)
    return output.to(dtype=input.dtype) if autocast or mixed_affine else output


def adaptive_layer_norm(
    hidden: Tensor,
    conditioning: Tensor,
    *,
    conditioning_norm_weight: Tensor,
    projection_weight: Tensor,
    scale_bias: Tensor,
    input_norm_eps: float,
    conditioning_norm_eps: float,
    backend: str,
) -> Tensor:
    r"""
    Apply adaptive layer norm ``sigmoid(scale) * norm(hidden) + shift`` on the selected backend.

    ``hidden`` is layer-normed affine-free; ``conditioning`` is layer-normed with
    ``conditioning_norm_weight`` (no bias). The normed conditioning is projected once through the fused
    ``projection_weight`` and split into the raw ``scale`` and ``shift`` halves; ``scale_bias`` is added
    to the scale half before the sigmoid gate. The ``"oops"`` backend delegates to OOps dispatch.
    ``"auto"`` preserves PyTorch autocast, dtype promotion and dense broadcasting semantics.

    Args:
        hidden: ``[..., hidden_size]`` input activations.
        conditioning: ``[..., conditioning_size]`` activations with broadcastable leading dimensions.
        conditioning_norm_weight: ``[conditioning_size]`` LayerNorm scale for the conditioning norm.
        projection_weight: ``[2 * hidden_size, conditioning_size]`` fused bias-free scale/shift projection
            weight; the first ``hidden_size`` rows produce the scale, the remainder the shift.
        scale_bias: ``[hidden_size]`` additive bias applied to the scale half before the sigmoid.
        input_norm_eps: LayerNorm epsilon for ``hidden``.
        conditioning_norm_eps: LayerNorm epsilon for ``conditioning``.
        backend: Operator provider; see [ofoldx.functions.backend][].

    Returns:
        ``[..., hidden_size]`` conditioned activations.
    """
    automatic = backend == "auto"
    operands = (hidden, conditioning, conditioning_norm_weight, projection_weight, scale_bias)
    if automatic and hidden.is_cuda and not _can_fuse(*operands):
        backend = "eager"
    resolved = resolve_tensor_backend(
        backend,
        tensors=(hidden, conditioning),
        supported=("oops", "eager"),
        public_default="eager",
        oops=_oops_adaptive_layer_norm,
    )
    if resolved == "oops":
        try:
            return _oops_adaptive_layer_norm(
                hidden,
                conditioning,
                conditioning_projection_weight=projection_weight,
                conditioning_scale_bias=scale_bias,
                conditioning_norm_weight=conditioning_norm_weight,
                input_norm_eps=input_norm_eps,
                conditioning_norm_eps=conditioning_norm_eps,
            )
        except OOpsUnsupportedError:
            if not automatic:
                raise
            backend = "eager"
    device_type = hidden.device.type
    if torch.is_autocast_enabled(device_type) and all(value.dtype != torch.float64 for value in operands):
        amp_dtype = torch.get_autocast_dtype(device_type)
        if amp_dtype in (torch.float16, torch.bfloat16):
            hidden = hidden.to(dtype=amp_dtype)
            conditioning = conditioning.to(dtype=amp_dtype)
            scale_bias = scale_bias.to(dtype=amp_dtype)
    hidden_normed = layer_norm(
        hidden,
        (hidden.shape[-1],),
        None,
        None,
        input_norm_eps,
        backend=backend,
    )
    conditioning_normed = layer_norm(
        conditioning,
        (conditioning.shape[-1],),
        conditioning_norm_weight,
        None,
        conditioning_norm_eps,
        backend=backend,
    )
    scale, shift = F.linear(conditioning_normed, projection_weight).chunk(2, dim=-1)
    return torch.sigmoid(scale + scale_bias) * hidden_normed + shift


def _can_fuse(hidden: Tensor, conditioning: Tensor, *parameters: Tensor) -> bool:
    operands = (hidden, conditioning, *parameters)
    if any(value.dtype == torch.float64 for value in operands):
        return False
    if not (hidden.is_cuda and torch.is_autocast_enabled("cuda")) and any(
        value.dtype != hidden.dtype for value in operands[1:]
    ):
        return False
    if isinstance(hidden, NestedTensor) or isinstance(conditioning, NestedTensor):
        return isinstance(hidden, NestedTensor) and isinstance(conditioning, NestedTensor)
    # Only the sample axis in (..., samples, tokens, channels) can broadcast.
    return hidden.shape[:-1] == conditioning.shape[:-1] or (
        hidden.ndim == conditioning.ndim >= 3
        and conditioning.shape[-3] == 1
        and hidden.shape[:-3] == conditioning.shape[:-3]
        and hidden.shape[-2] == conditioning.shape[-2]
    )
