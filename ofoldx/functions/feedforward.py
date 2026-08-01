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

r"""Feed-forward computations shared across model architectures."""

from __future__ import annotations

import math
import operator
from collections.abc import Callable
from typing import cast

import torch
import torch.nn.functional as F
from torch import Tensor

from .backend.oops import OOpsUnsupportedError, oops_kernel
from .backend.resolve import resolve_tensor_backend
from .normalization import layer_norm

SUPPORTED_BACKENDS = ("oops", "eager")

_oops_swiglu = cast(Callable[..., Tensor], oops_kernel("swiglu"))


def dropout(input: Tensor, p: float, *, generator: torch.Generator | None = None) -> Tensor:
    r"""Apply dropout using the caller's random stream."""
    # Forking the caller's own stream would undo dropout's random draws on exit.
    if (
        generator is None
        or (input.is_cpu and generator is torch.default_generator)
        or (input.is_cuda and generator is torch.cuda.default_generators[input.get_device()])
    ):
        return F.dropout(input, p=p, training=True)
    if p == 0.0:
        return input
    if p == 1.0:
        return torch.zeros_like(input)
    if input.device.type != generator.device.type:
        mask = dropout(torch.ones_like(input, device=generator.device), p, generator=generator)
        return input * mask.to(input.device)
    if input.is_cuda:
        with torch.random.fork_rng(devices=[input.device]):
            torch.cuda.set_rng_state(generator.get_state(), input.device)
            output = F.dropout(input, p=p, training=True)
            generator.set_state(torch.cuda.get_rng_state(input.device))
        return output
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(generator.get_state())
        output = F.dropout(input, p=p, training=True)
        generator.set_state(torch.get_rng_state())
    return output


def swiglu(
    hidden: Tensor,
    gate_weight: Tensor,
    up_weight: Tensor,
    down_weight: Tensor,
    *,
    backend: str,
) -> Tensor:
    r"""Apply a bias-free SwiGLU feed-forward update."""
    provider = resolve_tensor_backend(
        backend, tensors=(hidden,), supported=SUPPORTED_BACKENDS, public_default="eager", oops=_oops_swiglu
    )
    if provider == "oops":
        try:
            return _oops_swiglu(hidden, gate_weight=gate_weight, up_weight=up_weight, down_weight=down_weight)
        except OOpsUnsupportedError:
            if backend != "auto":
                raise
    return F.linear(F.silu(F.linear(hidden, gate_weight)) * F.linear(hidden, up_weight), down_weight)


_oops_transition = cast(Callable[..., Tensor], oops_kernel("transition"))

_INFERENCE_POSITION_CHUNK_SIZE = 1_048_576


def transition(
    hidden: Tensor,
    *,
    input_norm_weight: Tensor,
    input_norm_bias: Tensor,
    gate_weight: Tensor,
    up_weight: Tensor,
    down_weight: Tensor,
    input_norm_eps: float,
    chunk_size: int | None = None,
    backend: str,
) -> Tensor:
    r"""
    Apply the SwiGLU transition ``down(silu(gate(norm(x))) * up(norm(x)))`` on the selected backend.
    """
    if chunk_size is not None:
        chunk_size = operator.index(chunk_size)
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")

    resolved = resolve_tensor_backend(
        backend,
        tensors=(hidden,),
        supported=SUPPORTED_BACKENDS,
        public_default="eager",
        oops=_oops_transition,
    )
    if resolved == "oops" and chunk_size is None:
        try:
            return _oops_transition(
                hidden,
                input_norm_weight=input_norm_weight,
                input_norm_bias=input_norm_bias,
                gate_weight=gate_weight,
                up_weight=up_weight,
                down_weight=down_weight,
                input_norm_eps=input_norm_eps,
            )
        except OOpsUnsupportedError:
            if backend != "auto":
                raise
            backend = "eager"

    effective_chunk = chunk_size
    if (
        effective_chunk is None
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and type(hidden) is Tensor
    ):
        num_positions = hidden[..., 0].numel() if hidden.shape[-1] else math.prod(hidden.shape[:-1])
        if num_positions > _INFERENCE_POSITION_CHUNK_SIZE:
            effective_chunk = _INFERENCE_POSITION_CHUNK_SIZE

    if effective_chunk is not None and type(hidden) is Tensor and hidden.shape[-1] > 0:
        flat_hidden = hidden.reshape(-1, hidden.shape[-1])
        if 0 < effective_chunk < flat_hidden.shape[0]:
            return _chunked_eager_transition(
                flat_hidden,
                hidden.shape,
                input_norm_weight=input_norm_weight,
                input_norm_bias=input_norm_bias,
                gate_weight=gate_weight,
                up_weight=up_weight,
                down_weight=down_weight,
                input_norm_eps=input_norm_eps,
                chunk_size=effective_chunk,
                backend=backend,
            )

    return _eager_transition_step(
        hidden,
        input_norm_weight=input_norm_weight,
        input_norm_bias=input_norm_bias,
        gate_weight=gate_weight,
        up_weight=up_weight,
        down_weight=down_weight,
        input_norm_eps=input_norm_eps,
        backend=backend,
    )


def _eager_transition_step(
    hidden: Tensor,
    *,
    input_norm_weight: Tensor,
    input_norm_bias: Tensor,
    gate_weight: Tensor,
    up_weight: Tensor,
    down_weight: Tensor,
    input_norm_eps: float,
    backend: str,
) -> Tensor:
    normed = layer_norm(
        hidden,
        (hidden.shape[-1],),
        input_norm_weight,
        input_norm_bias,
        input_norm_eps,
        backend=backend,
    )
    return F.linear(F.silu(F.linear(normed, gate_weight)) * F.linear(normed, up_weight), down_weight)


def _chunked_eager_transition(
    flat_hidden: Tensor,
    original_shape: torch.Size,
    *,
    input_norm_weight: Tensor,
    input_norm_bias: Tensor,
    gate_weight: Tensor,
    up_weight: Tensor,
    down_weight: Tensor,
    input_norm_eps: float,
    chunk_size: int,
    backend: str,
) -> Tensor:
    inference = not torch.is_grad_enabled()
    output: Tensor | None = None
    pieces: list[Tensor] = []
    for start in range(0, flat_hidden.shape[0], chunk_size):
        page = slice(start, min(start + chunk_size, flat_hidden.shape[0]))
        part = _eager_transition_step(
            flat_hidden[page],
            input_norm_weight=input_norm_weight,
            input_norm_bias=input_norm_bias,
            gate_weight=gate_weight,
            up_weight=up_weight,
            down_weight=down_weight,
            input_norm_eps=input_norm_eps,
            backend=backend,
        )
        if inference:
            if output is None:
                output = part.new_empty((flat_hidden.shape[0], part.shape[-1]))
            output[page] = part
        else:
            pieces.append(part)
    if output is not None:
        return output.reshape(original_shape)
    return torch.cat(pieces, dim=0).reshape(original_shape)
