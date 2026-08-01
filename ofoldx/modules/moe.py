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

r"""Multimodal mixture-of-experts transitions, routing, and load-balancing primitives."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from threading import local
from typing import Any, Literal, cast

import torch
import torch.distributed as dist
import torch.nn.functional as F
from chanfig import Config
from danling.tensors import NestedTensor
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from ..errors import RequestRef, fail
from ..functions.backend import resolve_config_backend
from ..functions.moe import (
    MODALITIES,
    PAIR_ROUTING_GROUPS,
    _resolve_moe_backend,
    _routed_experts,
    align_routes,
    build_atom_window_routing,
    build_pair_routing,
    token_modalities_from_classes,
)

MoeActivation = Literal["swiglu", "relu"]
MoeRoutingKind = Literal["token", "pair", "atom"]

_FP32_PROTECTED_BUFFERS: tuple[str, ...] = (
    "routing_bias",
    "global_routing_bias",
    "modality_floor_load_ema",
    "modality_floor_assignment_ema",
)


class MoeConfig(Config):
    r"""
    Configure multimodal routed experts and modality-floor load balancing.

    Attributes:
        num_experts: Number of routed experts per layer.
        top_k: Number of routed experts selected per position.
        hidden_divisor: Divisor applied to the dense hidden width for each expert.
        routed_scale: Multiplicative scale applied to the combined routed expert output.
        bias_update_rate: Sign-feedback learning rate for ``global_routing_bias``.
        floor_ema_beta: Exponential moving-average decay for per-modality expert loads.
        floor_min_effective_experts: Minimum effective expert count targeted per modality.
        floor_update_rate: Update step size for modality-specific ``routing_bias``.
        floor_bias_decay: L2-like decay applied to modality-specific ``routing_bias``.
        floor_max_bias: Maximum absolute magnitude of modality-specific ``routing_bias``.
        floor_min_positions: Minimum observed positions before updating a modality's bias.
    """

    num_experts: int = 64
    top_k: int = 7
    hidden_divisor: int = 8
    routed_scale: float = 1.0
    bias_update_rate: float = 0.001
    floor_ema_beta: float = 0.9
    floor_min_effective_experts: float = 12.0
    floor_update_rate: float = 0.0001
    floor_bias_decay: float = 0.01
    floor_max_bias: float = 0.05
    floor_min_positions: int = 128

    def validate(self) -> None:
        super().validate()
        if self.num_experts < 1:
            fail("value_invalid", RequestRef("num_experts", str(self.num_experts)), minimum=1)
        if self.top_k < 1 or self.top_k > self.num_experts:
            fail("value_invalid", RequestRef("top_k", str(self.top_k)), maximum=self.num_experts)
        if self.hidden_divisor < 1:
            fail("value_invalid", RequestRef("hidden_divisor", str(self.hidden_divisor)), minimum=1)
        if self.routed_scale < 0.0:
            fail("value_invalid", RequestRef("routed_scale", str(self.routed_scale)), minimum=0.0)
        if self.bias_update_rate < 0.0:
            fail("value_invalid", RequestRef("bias_update_rate", str(self.bias_update_rate)), minimum=0.0)
        if not (0.0 <= self.floor_ema_beta < 1.0):
            fail("value_invalid", RequestRef("floor_ema_beta", str(self.floor_ema_beta)))
        if self.floor_min_effective_experts <= 0.0:
            fail(
                "value_invalid",
                RequestRef("floor_min_effective_experts", str(self.floor_min_effective_experts)),
            )
        if self.floor_update_rate < 0.0:
            fail("value_invalid", RequestRef("floor_update_rate", str(self.floor_update_rate)), minimum=0.0)
        if not (0.0 <= self.floor_bias_decay < 1.0):
            fail("value_invalid", RequestRef("floor_bias_decay", str(self.floor_bias_decay)))
        if self.floor_max_bias <= 0.0:
            fail("value_invalid", RequestRef("floor_max_bias", str(self.floor_max_bias)))
        if self.floor_min_positions < 1:
            fail("value_invalid", RequestRef("floor_min_positions", str(self.floor_min_positions)), minimum=1)


@dataclass
class MoeRouting:
    r"""Per-position group indices and validity masks for token, pair, atom, and atom-pair routing."""

    token: Tensor
    token_mask: Tensor | None = None
    pair: Tensor | None = None
    pair_mask: Tensor | None = None
    atom: Tensor | None = None
    atom_mask: Tensor | None = None
    atom_pair: Tensor | None = None
    atom_pair_mask: Tensor | None = None
    collect_stats: bool = True


class MoeTransition(nn.Module):
    r"""Normalized or conditioned transition whose feed-forward core uses routed [`MoeExperts`][]."""

    def __init__(
        self,
        dense: nn.Module,
        config: MoeConfig,
        kind: MoeRoutingKind | str = "token",
    ) -> None:
        super().__init__()
        if kind not in {"token", "pair", "atom"}:
            raise ValueError(f"Unsupported MoE transition routing kind: {kind!r}")
        self.kind = kind
        dense_any = cast(Any, dense)
        self.conditioned = hasattr(dense, "conditioned_norm")
        if self.conditioned:
            self.conditioned_norm = dense_any.conditioned_norm
            self.conditioning_gate_projection = dense_any.conditioning_gate_projection
        else:
            self.input_norm = dense_any.input_norm
        projection = dense_any.feed_forward.gate_projection
        num_groups = len(PAIR_ROUTING_GROUPS) if kind == "pair" else len(MODALITIES)
        self.feed_forward = MoeExperts(
            projection.in_features,
            projection.out_features,
            config,
            num_groups,
            "swiglu",
            device=projection.weight.device,
            dtype=projection.weight.dtype,
            backend=dense_any.feed_forward.backend,
        )

    def forward(
        self,
        hidden: Tensor,
        conditioning: Tensor | None = None,
        *,
        routing: Any | None = None,
        expert_weights: tuple[Tensor, Tensor, Tensor] | None = None,
    ) -> Tensor:
        r"""Apply the transition with explicit routing or the active eager routing context."""
        if routing is None:
            routing = moe_routing_context.get()
        if routing is None:
            raise RuntimeError("MoeTransition requires an active MoE routing context or explicit `routing`")
        raw_group_indices = getattr(routing, self.kind, None)
        if raw_group_indices is None:
            raise RuntimeError(f"Active MoE routing context does not define {self.kind!r} groups")
        raw_mask = getattr(routing, f"{self.kind}_mask", None)
        collect_stats = bool(getattr(routing, "collect_stats", True))
        num_route_dims = 2 if self.kind == "pair" else 1
        group_indices = align_routes(raw_group_indices, hidden, num_route_dims)
        mask = None if raw_mask is None else align_routes(raw_mask, hidden, num_route_dims).bool()
        input_dtype = hidden.dtype

        fixed_routes = torch.compiler.is_compiling() or (hidden.is_cuda and torch.cuda.is_current_stream_capturing())
        chunk_size = self.feed_forward.inference_position_chunk_size
        if (
            not self.conditioned
            and not self.training
            and not self.feed_forward.training
            and not torch.is_grad_enabled()
            and not fixed_routes
            and not isinstance(hidden, NestedTensor)
            and chunk_size is not None
            and hidden[..., 0].numel() > chunk_size
        ):
            flat_hidden = hidden.reshape(-1, hidden.shape[-1])
            flat_group_indices = group_indices.reshape(-1)
            flat_mask = None if mask is None else mask.reshape(-1)
            output = torch.empty_like(flat_hidden)
            for start in range(0, flat_hidden.shape[0], chunk_size):
                page = slice(start, start + chunk_size)
                chunk_hidden = flat_hidden[page]
                chunk_mask = None if flat_mask is None else flat_mask[page]
                if chunk_mask is not None:
                    chunk_hidden = torch.where(chunk_mask[:, None], chunk_hidden, 0)
                chunk_hidden = self.input_norm(chunk_hidden)
                chunk_output = self.feed_forward(
                    chunk_hidden,
                    flat_group_indices[page],
                    chunk_mask,
                    collect_stats=False,
                    expert_weights=expert_weights,
                )
                output[page] = chunk_output if chunk_output.dtype == input_dtype else chunk_output.to(input_dtype)
            return output.reshape(hidden.shape)

        if mask is not None:
            if isinstance(mask, NestedTensor) and isinstance(hidden, NestedTensor):
                if mask.batch_first != hidden.batch_first:
                    mask = mask.transpose(0, 1)
                mask = mask.expand_as(hidden[..., 0])
            valid = mask.unsqueeze(-1)
            hidden = torch.where(valid, hidden, 0)
            if conditioning is not None:
                conditioning = torch.where(valid, conditioning, 0)
        if self.conditioned:
            if conditioning is None:
                raise ValueError("Conditioned MoeTransition requires `conditioning`")
            hidden = self.conditioned_norm(hidden, conditioning)
        else:
            hidden = self.input_norm(hidden)
        output = self.feed_forward(
            hidden,
            group_indices,
            mask,
            collect_stats=collect_stats,
            expert_weights=expert_weights,
        )
        if self.conditioned:
            output = output * torch.sigmoid(self.conditioning_gate_projection(conditioning))
        return output if output.dtype == input_dtype else output.to(input_dtype)


class MoeAtomPair(nn.Module):
    r"""Routed three-layer ReLU updates for local atom pairs across 14 modality-pair groups."""

    def __init__(self, dense: nn.Module, config: MoeConfig, *, backend: str = "auto") -> None:
        super().__init__()
        projection = cast(Any, dense).input_projection
        self.feed_forward = MoeExperts(
            projection.in_features,
            projection.out_features,
            config,
            len(PAIR_ROUTING_GROUPS),
            "relu",
            device=projection.weight.device,
            dtype=projection.weight.dtype,
            backend=backend,
        )

    def forward(
        self,
        hidden: Tensor,
        *,
        routing: Any | None = None,
        expert_weights: tuple[Tensor, Tensor, Tensor] | None = None,
    ) -> Tensor:
        r"""Update atom-pair representations with explicit routing or the active eager routing context."""
        if routing is None:
            routing = moe_routing_context.get()
        raw_group_indices = getattr(routing, "atom_pair", None)
        if raw_group_indices is None:
            raise RuntimeError("MoeAtomPair requires an active MoE routing context with `atom_pair` groups")
        group_indices = align_routes(raw_group_indices, hidden, 3)
        raw_mask = getattr(routing, "atom_pair_mask", None)
        mask = None if raw_mask is None else align_routes(raw_mask, hidden, 3)
        collect_stats = bool(getattr(routing, "collect_stats", True))
        return self.feed_forward(
            hidden,
            group_indices,
            mask,
            collect_stats=collect_stats,
            expert_weights=expert_weights,
        )


class MoeExperts(nn.Module):
    r"""
    Top-k dropless routed experts with one shared expert and modality-floor routing biases.

    Each position in ``group_indices`` selects one of ``num_groups`` rows in the routing table.
    Routed projections have shape ``(num_experts, out_features, in_features)``.
    Optional ``expert_weights`` replace them in gate/value/output order for SwiGLU
    or input/intermediate/output order for ReLU. Gradients flow to the supplied tensors.
    Shared projections follow native ``nn.Linear`` dtype and autocast rules.
    Routed projections use the hidden dtype or the active autocast dtype for
    non-FP64 inputs. The combined output retains the hidden dtype.
    """

    routing_bias: Tensor
    global_routing_bias: Tensor
    load_window: Tensor
    token_window: Tensor
    bias_update_steps: Tensor
    global_bias_update_steps: Tensor
    modality_floor_load_ema: Tensor
    modality_floor_assignment_ema: Tensor
    modality_floor_initialized: Tensor
    modality_floor_seen_tokens: Tensor

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        config: MoeConfig,
        num_groups: int,
        activation: MoeActivation | str = "swiglu",
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        if activation not in {"swiglu", "relu"}:
            raise ValueError(f"Unsupported MoE expert activation: {activation!r}")
        if num_groups < 1:
            raise ValueError(f"num_groups must be positive, got {num_groups}")
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_groups = num_groups
        self.num_experts = config.num_experts
        self.top_k = config.top_k
        self.config = config
        self.backend = resolve_config_backend(backend)
        self.activation = activation
        self.routed_scale = config.routed_scale
        expert_hidden_size = hidden_size // config.hidden_divisor
        if expert_hidden_size < 1:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be at least config.hidden_divisor ({config.hidden_divisor})"
            )

        def projection(in_features: int, out_features: int) -> nn.Parameter:
            # The expert axis is a batch of independent bias-free linear maps.
            bound = in_features**-0.5
            weight = torch.empty(self.num_experts, out_features, in_features, device=device, dtype=dtype)
            return nn.Parameter(weight.uniform_(-bound, bound))

        if activation == "swiglu":
            self.gate_weight = projection(input_size, expert_hidden_size)
            self.value_weight = projection(input_size, expert_hidden_size)
        else:
            self.input_weight = projection(input_size, expert_hidden_size)
            self.intermediate_weight = projection(expert_hidden_size, expert_hidden_size)
        self.output_weight = projection(expert_hidden_size, input_size)
        self.shared_expert = MoeExpert(input_size, expert_hidden_size, activation, device=device, dtype=dtype)
        self.router = nn.Linear(input_size, config.num_experts, bias=False, device=device, dtype=dtype)
        stats_dtype = torch.promote_types(self.router.weight.dtype, torch.float32)
        self.register_buffer(
            "routing_bias", torch.zeros(num_groups, self.num_experts, device=device, dtype=stats_dtype)
        )
        self.register_buffer("global_routing_bias", torch.zeros(self.num_experts, device=device, dtype=stats_dtype))
        self.register_buffer("load_window", torch.zeros(num_groups, self.num_experts, device=device, dtype=torch.long))
        self.register_buffer("token_window", torch.zeros(num_groups, device=device, dtype=torch.long))
        self.register_buffer("bias_update_steps", torch.zeros_like(self.token_window))
        self.register_buffer("global_bias_update_steps", torch.zeros((), device=device, dtype=torch.long))
        self.register_buffer("modality_floor_load_ema", torch.zeros_like(self.routing_bias))
        self.register_buffer("modality_floor_assignment_ema", torch.zeros(num_groups, device=device, dtype=stats_dtype))
        self.register_buffer("modality_floor_initialized", torch.zeros(num_groups, device=device, dtype=torch.bool))
        self.register_buffer("modality_floor_seen_tokens", torch.zeros_like(self.token_window))

        # Rank-local until the optimizer step. DDP broadcasts registered buffers before forward.
        self._pending_loads = torch.zeros_like(self.load_window)
        self.inference_position_chunk_size: int | None = 65_536

    def forward(
        self,
        hidden: Tensor,
        group_indices: Tensor,
        mask: Tensor | None,
        *,
        collect_stats: bool = True,
        expert_weights: tuple[Tensor, Tensor, Tensor] | None = None,
    ) -> Tensor:
        if isinstance(hidden, NestedTensor):
            if not isinstance(group_indices, NestedTensor) or (mask is not None and not isinstance(mask, NestedTensor)):
                raise ValueError("MoE hidden, group_indices, and mask must all be NestedTensor or all be dense")
            hidden_parts = hidden.unbind(0 if hidden.batch_first else 1)
            # Broadcast on real sample shapes, then route in the physical order of the packed positions.
            feature_dim = hidden.ndim - 2
            position_order = tuple(dim for dim in hidden.packed_dim_order if dim != feature_dim)
            packed_feature_dim = 1 + hidden.packed_dim_order[len(hidden.ragged_dims) :].index(feature_dim)

            def pack(routes: NestedTensor) -> Tensor:
                parts = routes.unbind(0 if routes.batch_first else 1)
                return torch.cat(
                    [
                        route.expand(value.shape[:-1]).permute(position_order).reshape(-1)
                        for value, route in zip(hidden_parts, parts, strict=True)
                    ]
                )

            output = self.forward(
                hidden.values().movedim(packed_feature_dim, -1),
                pack(group_indices),
                None if mask is None else pack(mask),
                collect_stats=collect_stats,
                expert_weights=expert_weights,
            )
            return hidden.packed_like(output.movedim(-1, packed_feature_dim))
        if isinstance(group_indices, NestedTensor) or isinstance(mask, NestedTensor):
            raise ValueError("MoE hidden, group_indices, and mask must all be NestedTensor or all be dense")
        shape = hidden.shape
        values = hidden.reshape(-1, shape[-1])
        flat_group_indices = group_indices.reshape(-1)
        valid = None if mask is None else mask.reshape(-1).bool()
        fixed_routes = torch.compiler.is_compiling() or (values.is_cuda and torch.cuda.is_current_stream_capturing())
        inference = not torch.is_grad_enabled()
        routing_dtype = torch.promote_types(values.dtype, self.router.weight.dtype)
        accumulation_dtype = torch.promote_types(routing_dtype, torch.float32)
        backend = _resolve_moe_backend(self.backend, values, self.activation, accumulation_dtype)
        active_positions = None
        if valid is not None and not fixed_routes and not (backend == "oops" and inference):
            valid_positions = valid.nonzero().flatten()
            # A fully masked batch still has a zero VJP, as in the fixed-shape path.
            if valid_positions.numel():
                active_positions = valid_positions
                flat_group_indices = flat_group_indices.index_select(0, active_positions)
                values = values.index_select(0, active_positions)
                valid = None

        projection_dtype = values.dtype
        if projection_dtype != torch.float64 and torch.is_autocast_enabled(values.device.type):
            projection_dtype = torch.get_autocast_dtype(values.device.type)
        if moe_routing_context.replaying:
            collect_stats = False
        if expert_weights is None:
            if self.activation == "swiglu":
                expert_weights = self.gate_weight, self.value_weight, self.output_weight
            else:
                expert_weights = self.input_weight, self.intermediate_weight, self.output_weight
        elif any(weight.shape[0] != self.num_experts for weight in expert_weights):
            raise ValueError("expert_weights must have one row per routed expert")
        first, second, third = expert_weights
        expert_weights = first.to(projection_dtype), second.to(projection_dtype), third.to(projection_dtype)
        # Torch's grouped GEMM copies offsets to the host outside its BF16 CUDA fast path
        # and requires 16-byte aligned expert matrix strides.
        use_grouped_mm = (
            fixed_routes
            and backend != "oops"
            and values.is_cuda
            and projection_dtype == torch.bfloat16
            and torch.cuda.get_device_capability(values.device)[0] in (9, 10)
            and all(
                weight.is_contiguous() and weight.shape[-1] % 8 == 0 and weight.shape[-2] % 8 == 0
                for weight in expert_weights
            )
        )

        page_size = values.shape[0]
        native_swiglu = backend == "oops" and self.activation == "swiglu"
        if native_swiglu:
            if inference:
                # OOps pages expert workspaces; bound the router scores and shared activations here.
                page_size = max(1, 16_777_216 // max(values.shape[-1], self.num_experts))
        elif (backend == "oops" and inference) or fixed_routes:
            # Each routed row can carry both a token and an expert activation.
            page_size = max(1, 262_144 // self.top_k)
            if backend != "oops" and not use_grouped_mm:
                max_projection_elements = max(first[0].numel(), second[0].numel(), third[0].numel())
                page_size = min(page_size, max(1, 8_388_608 // (self.top_k * max_projection_elements)))

        result: Tensor | None
        if values.shape[0] == 0:
            result = values * 0.0
        elif values.shape[0] <= page_size:
            result = self._route_page(
                values,
                flat_group_indices,
                valid,
                fixed_routes,
                use_grouped_mm,
                collect_stats,
                expert_weights,
                accumulation_dtype,
                backend,
            )
        else:
            result = torch.empty_like(values) if inference else None
            page_outputs: list[Tensor] = []
            for start in range(0, values.shape[0], page_size):
                page = slice(start, start + page_size)
                page_output = self._route_page(
                    values[page],
                    flat_group_indices[page],
                    None if valid is None else valid[page],
                    fixed_routes,
                    use_grouped_mm,
                    collect_stats,
                    expert_weights,
                    accumulation_dtype,
                    backend,
                )
                if result is None:
                    page_outputs.append(page_output)
                else:
                    result[page] = page_output
            if result is None:
                result = torch.cat(page_outputs)
        if active_positions is not None:
            return (
                torch.zeros_like(hidden.reshape(-1, shape[-1])).index_copy(0, active_positions, result).reshape(shape)
            )
        return result.reshape(shape)

    def clear_pending_counts(self) -> None:
        r"""Discard uncommitted routing counts."""
        self._pending_loads.zero_()

    @torch.no_grad()
    def after_optimizer_step(self, success: bool) -> None:
        r"""Commit accumulated expert loads and update global/modality-floor routing biases."""
        if not success:
            self.clear_pending_counts()
            return
        loads = self.load_window.copy_(self._pending_loads)
        self.clear_pending_counts()
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(loads)
        # Dropless routing assigns every valid token to exactly top_k experts.
        group_assignments = loads.sum(dim=-1)
        token_counts = self.token_window.copy_(group_assignments // self.top_k)

        active_groups = token_counts > 0
        expert_loads = loads.sum(dim=0)
        num_assignments = expert_loads.sum()
        dtype = self.global_routing_bias.dtype
        adjustment = (num_assignments - self.num_experts * expert_loads).sign().to(dtype) * self.config.bias_update_rate
        candidate = self.global_routing_bias + adjustment
        candidate = candidate - candidate.mean()
        self.global_routing_bias.copy_(torch.where(num_assignments > 0, candidate, self.global_routing_bias))
        self.global_bias_update_steps.add_((num_assignments > 0).long())

        beta = self.config.floor_ema_beta
        load_ema = loads.to(dtype)
        assignment_ema = group_assignments.to(dtype)
        load_ema = torch.where(
            self.modality_floor_initialized[:, None],
            beta * self.modality_floor_load_ema + (1.0 - beta) * load_ema,
            load_ema,
        )
        assignment_ema = torch.where(
            self.modality_floor_initialized,
            beta * self.modality_floor_assignment_ema + (1.0 - beta) * assignment_ema,
            assignment_ema,
        )
        self.modality_floor_load_ema.copy_(torch.where(active_groups[:, None], load_ema, self.modality_floor_load_ema))
        self.modality_floor_assignment_ema.copy_(
            torch.where(active_groups, assignment_ema, self.modality_floor_assignment_ema)
        )
        self.modality_floor_initialized.logical_or_(active_groups)
        self.modality_floor_seen_tokens.add_(token_counts)

        tiny = torch.finfo(dtype).tiny
        probability = self.modality_floor_load_ema / self.modality_floor_assignment_ema[:, None].clamp_min(tiny)
        entropy = -(probability * probability.clamp_min(tiny).log()).sum(-1)
        effective_experts = torch.where(self.modality_floor_initialized, entropy.exp(), torch.zeros_like(entropy))
        eligible = active_groups & (self.modality_floor_seen_tokens >= self.config.floor_min_positions)
        triggered = eligible & (effective_experts < self.config.floor_min_effective_experts)
        excess = (probability * self.config.floor_min_effective_experts - 1.0).clamp(0.0, 1.0)
        correction = (1.0 - self.config.floor_bias_decay) * self.routing_bias - self.config.floor_update_rate * (
            triggered[:, None] * excess
        )
        correction = correction - correction.mean(dim=-1, keepdim=True)
        scale = (self.config.floor_max_bias / correction.abs().amax(dim=-1, keepdim=True).clamp_min(tiny)).clamp(
            max=1.0
        )
        self.routing_bias.copy_(torch.where(eligible[:, None], correction * scale, self.routing_bias))
        self.bias_update_steps.add_(eligible.long())

    def _load_from_state_dict(self, *args: Any, **kwargs: Any) -> None:
        super()._load_from_state_dict(*args, **kwargs)
        self._pending_loads = torch.zeros_like(self.load_window)
        for name in _FP32_PROTECTED_BUFFERS:
            current = getattr(self, name, None)
            if current is not None and current.is_floating_point() and current.element_size() < 4:
                setattr(self, name, current.to(dtype=torch.float32))

    def _apply(self, fn: Callable[[Tensor], Tensor], recurse: bool = True) -> MoeExperts:
        preserved = {name: getattr(self, name, None) for name in _FP32_PROTECTED_BUFFERS}
        result = super()._apply(fn, recurse=recurse)
        for name, old in preserved.items():
            if old is None:
                continue
            current = getattr(self, name)
            if current.is_floating_point() and current.element_size() < 4:
                restored = (
                    current.to(dtype=torch.float32)
                    if old.is_meta
                    else old.to(device=current.device, dtype=torch.float32)
                )
                setattr(self, name, restored)
        if self._pending_loads.is_meta:
            self._pending_loads = torch.zeros_like(self.load_window)
        else:
            self._pending_loads = self._pending_loads.to(self.load_window.device)
        return result

    def _route_page(
        self,
        values: Tensor,
        group_indices: Tensor,
        valid: Tensor | None,
        fixed_routes: bool,
        use_grouped_mm: bool,
        collect_stats: bool,
        expert_weights: tuple[Tensor, Tensor, Tensor],
        accumulation_dtype: torch.dtype,
        backend: str,
    ) -> Tensor:
        r"""Select and combine the routed experts for one page of positions."""
        if valid is not None:
            values = torch.where(valid[:, None], values, 0)
            group_indices = torch.where(valid, group_indices, 0)
        with torch.autocast(device_type=values.device.type, enabled=False):
            scores = F.linear(values.to(accumulation_dtype), self.router.weight.to(accumulation_dtype)).sigmoid()
        expert_indices = (scores + self.routing_bias[group_indices] + self.global_routing_bias).argsort(
            dim=-1,
            descending=True,
            stable=True,
        )[:, : self.top_k]
        if backend == "oops" and self.activation == "swiglu":
            expert_indices = expert_indices.contiguous()
        if self.training and torch.is_grad_enabled() and collect_stats:
            with torch.no_grad():
                group_indices = group_indices.long()
                assignment_mask = torch.ones_like(group_indices) if valid is None else valid.to(group_indices.dtype)
                load_indices = group_indices[:, None] * self.num_experts + expert_indices
                self._pending_loads.view(-1).scatter_add_(
                    0, load_indices.flatten(), assignment_mask[:, None].expand_as(load_indices).flatten()
                )
        routing_weights = scores.gather(-1, expert_indices)
        routing_weights = routing_weights / routing_weights.sum(dim=-1, keepdim=True).clamp_min(
            torch.finfo(routing_weights.dtype).tiny
        )
        result = _routed_experts(
            values,
            expert_indices,
            routing_weights,
            expert_weights,
            activation=self.activation,
            shared=self.shared_expert(values).to(accumulation_dtype),
            scale=self.routed_scale,
            fixed_routes=fixed_routes,
            use_grouped_mm=use_grouped_mm,
            backend=backend,
            automatic=self.backend == "auto",
        ).to(values.dtype)
        return result if valid is None else torch.where(valid[:, None], result, 0)


class MoeExpert(nn.Module):
    r"""Single routed or shared feed-forward expert (SwiGLU or three-linear ReLU)."""

    input_projection: nn.Linear
    intermediate_projection: nn.Linear
    gate_projection: nn.Linear
    value_projection: nn.Linear
    output_projection: nn.Linear

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        activation: MoeActivation | str = "swiglu",
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if activation not in {"swiglu", "relu"}:
            raise ValueError(f"Unsupported MoE expert activation: {activation!r}")
        self.activation = activation
        if activation == "relu":
            self.input_projection = nn.Linear(input_size, hidden_size, bias=False, device=device, dtype=dtype)
            self.intermediate_projection = nn.Linear(hidden_size, hidden_size, bias=False, device=device, dtype=dtype)
        else:
            self.gate_projection = nn.Linear(input_size, hidden_size, bias=False, device=device, dtype=dtype)
            self.value_projection = nn.Linear(input_size, hidden_size, bias=False, device=device, dtype=dtype)
        self.output_projection = nn.Linear(hidden_size, input_size, bias=False, device=device, dtype=dtype)

    def forward(self, hidden: Tensor) -> Tensor:
        if self.activation == "relu":
            activated = F.relu(self.intermediate_projection(F.relu(self.input_projection(hidden))))
        else:
            activated = F.silu(self.gate_projection(hidden)) * self.value_projection(hidden)
        return self.output_projection(activated)


@contextmanager
def restore_moe_routing(context: MoeRouting | None) -> Iterator[MoeRouting | None]:
    r"""Bind or restore ``context`` as the active thread-local MoE routing state."""
    previous = moe_routing_context.routing
    moe_routing_context.routing = context
    try:
        yield context
    finally:
        moe_routing_context.routing = previous


@contextmanager
def multimodal_moe_routing(
    *,
    token_ids: Tensor | None = None,
    token_modalities: Tensor | None = None,
    token_mask: Tensor,
    chain_index: Tensor,
    atom_to_token: Tensor | None = None,
    atom_mask: Tensor | None = None,
    num_query_atoms: int | None = None,
    num_key_atoms: int | None = None,
    collect_stats: bool = True,
) -> Iterator[MoeRouting]:
    r"""Compute and bind multimodal token, pair, and optional local-atom MoE routing."""
    if token_modalities is None:
        if token_ids is None:
            raise ValueError("either token_ids or token_modalities must be provided")
        token_modalities = token_modalities_from_classes(token_ids)
    valid_tokens = token_mask.bool()
    pair_group_indices, pair_mask = build_pair_routing(token_modalities, chain_index, valid_tokens)
    atom_group_indices: Tensor | None = None
    atom_window_mask: Tensor | None = None
    atom_pair_group_indices: Tensor | None = None
    atom_pair_mask: Tensor | None = None
    if (
        atom_to_token is not None
        and atom_mask is not None
        and num_query_atoms is not None
        and num_key_atoms is not None
    ):
        atom_group_indices, atom_window_mask, atom_pair_group_indices, atom_pair_mask = build_atom_window_routing(
            token_modalities,
            chain_index,
            valid_tokens,
            atom_to_token,
            atom_mask,
            num_query_atoms=num_query_atoms,
            num_key_atoms=num_key_atoms,
        )
    context = MoeRouting(
        token=token_modalities,
        token_mask=valid_tokens,
        pair=pair_group_indices,
        pair_mask=pair_mask,
        atom=atom_group_indices,
        atom_mask=atom_window_mask,
        atom_pair=atom_pair_group_indices,
        atom_pair_mask=atom_pair_mask,
        collect_stats=collect_stats,
    )
    with restore_moe_routing(context):
        yield context


def moe_checkpoint(function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    r"""Run non-reentrant gradient checkpointing while suppressing duplicate routing stats on replay."""
    context = moe_routing_context.get()
    replay = False

    def run(*inputs: Any, **options: Any) -> Any:
        if not replay:
            return function(*inputs, **options)
        # A retained graph can replay repeatedly, each time in a different routing scope.
        previous = moe_routing_context.replaying
        moe_routing_context.replaying = True
        try:
            with restore_moe_routing(context):
                return function(*inputs, **options)
        finally:
            moe_routing_context.replaying = previous

    result = checkpoint(run, *args, use_reentrant=False, **kwargs)
    replay = True
    return result


def update_moe_after_optimizer_step(module: nn.Module, success: bool) -> None:
    r"""Commit routing load windows and update biases on every [`MoeExperts`][] submodule."""
    for child in module.modules():
        if isinstance(child, MoeExperts):
            child.after_optimizer_step(success)


def clear_moe_pending_counts(module: nn.Module) -> None:
    r"""Discard uncommitted routing counts on every [`MoeExperts`][] submodule."""
    for child in module.modules():
        if isinstance(child, MoeExperts):
            child.clear_pending_counts()


def enable_moe_gradient_checkpointing(module: nn.Module) -> None:
    r"""Bind [`moe_checkpoint`][] to every checkpointable submodule inside ``module``."""
    for child in module.modules():
        if hasattr(child, "gradient_checkpointing"):
            cast(Any, child)._gradient_checkpointing_func = moe_checkpoint


class _RoutingContext(local):
    # Dynamo lifts the active thread's routing tensors into the compiled region's inputs.
    def __init__(self) -> None:
        self.routing: MoeRouting | None = None
        self.replaying = False

    def get(self) -> MoeRouting | None:
        return self.routing


moe_routing_context = _RoutingContext()
