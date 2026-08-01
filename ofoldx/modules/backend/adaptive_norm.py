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

r"""Backend-dispatched adaptive layer normalization."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from torch import Tensor

from .normalization import layer_norm
from .oops import OOpsUnsupportedError, oops_kernel
from .resolve import resolve_tensor_backend

_oops_adaptive_layer_norm = cast(Callable[..., Tensor], oops_kernel("adaptive_layer_norm"))

_SUPPORTED = ("oops", "eager")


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
        backend: Operator provider; see [ofoldx.modules.backend][].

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
        supported=_SUPPORTED,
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
