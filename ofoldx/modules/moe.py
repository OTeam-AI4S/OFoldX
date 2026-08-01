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
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Any, Literal, cast

import torch
import torch.distributed as dist
import torch.nn.functional as F
from chanfig import Config
from danling.tensors import NestedTensor
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from ..data.molecular import MonomerType
from ..data.tokenization import CLASS_MONOMER
from ..errors import RequestRef, fail
from .atom import LocalAtomWindowing
from .backend.oops import oops_kernel
from .backend.resolve import resolve_tensor_backend

MoEActivation = Literal["swiglu", "relu"]
MoERoutingKind = Literal["token", "pair", "atom"]

MODALITIES: tuple[str, ...] = ("protein", "dna", "rna", "ligand")
PAIR_ROUTING_GROUPS: tuple[str, ...] = (
    "intra_protein",
    "intra_dna",
    "intra_rna",
    "intra_ligand",
    "inter_protein_protein",
    "inter_protein_dna",
    "inter_protein_rna",
    "inter_protein_ligand",
    "inter_dna_dna",
    "inter_dna_rna",
    "inter_dna_ligand",
    "inter_rna_rna",
    "inter_rna_ligand",
    "inter_ligand_ligand",
)
_INTER_PAIR_GROUP_TABLE: tuple[tuple[int, int, int, int], ...] = (
    (4, 5, 6, 7),
    (5, 8, 9, 10),
    (6, 9, 11, 12),
    (7, 10, 12, 13),
)
_FP32_PROTECTED_BUFFERS: tuple[str, ...] = (
    "routing_bias",
    "global_routing_bias",
    "modality_floor_load_ema",
    "modality_floor_assignment_ema",
)

_oops_routed_swiglu = oops_kernel("routed_swiglu")
_oops_moe_dispatch = oops_kernel("moe_dispatch")
_oops_moe_combine = oops_kernel("moe_combine")
_oops_grouped_mm = oops_kernel("grouped_mm")


class MoEConfig(Config):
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
class MoERouting:
    r"""Active expert-routing decisions across token, pair, atom, and atom-pair axes."""

    token: Tensor
    token_mask: Tensor | None = None
    pair: Tensor | None = None
    pair_mask: Tensor | None = None
    atom: Tensor | None = None
    atom_mask: Tensor | None = None
    atom_pair: Tensor | None = None
    atom_pair_mask: Tensor | None = None
    collect_stats: bool = True


moe_routing_context: ContextVar[MoERouting | None] = ContextVar("ofoldx_moe_routing", default=None)
_INFERENCE_WEIGHT_SCOPE: ContextVar[object | None] = ContextVar("ofoldx_moe_weight_scope", default=None)


@contextmanager
def restore_moe_routing(context: MoERouting) -> Iterator[MoERouting]:
    r"""Bind or restore ``context`` as the active thread-local MoE routing state."""
    handle = moe_routing_context.set(context)
    try:
        yield context
    finally:
        moe_routing_context.reset(handle)


@contextmanager
def fixed_moe_inference_weights() -> Iterator[None]:
    r"""
    Mark a fixed-weight inference scope (such as multi-step reverse-diffusion sampling).

    Within this scope, each [`MoEExperts`][] layer validates its packed expert-weight
    cache at most once per ``(dtype, device)`` instead of re-checking parameter metadata
    on every recycling and denoising step.
    """
    token = _INFERENCE_WEIGHT_SCOPE.set(object())
    try:
        yield
    finally:
        _INFERENCE_WEIGHT_SCOPE.reset(token)


def token_modalities_from_classes(token_ids: Tensor) -> Tensor:
    r"""
    Map canonical token vocabulary indices ``[..., N]`` to modality IDs in ``0..3``.

    The modality IDs are ``0 = protein``, ``1 = dna``, ``2 = rna``, and
    ``3 = ligand`` (including ions, glycans, and non-polymers).
    """
    categories = torch.tensor(CLASS_MONOMER, device=token_ids.device)[token_ids]
    modalities = torch.full_like(token_ids, 3)
    modalities = torch.where(categories == MonomerType.PROTEIN, 0, modalities)
    modalities = torch.where(categories == MonomerType.DNA, 1, modalities)
    modalities = torch.where(categories == MonomerType.RNA, 2, modalities)
    return modalities


def build_pair_routing(
    token_modalities: Tensor,
    chain_index: Tensor,
    token_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor | None]:
    r"""
    Classify ordered token pairs into 4 intra-chain and 10 inter-chain modality groups.

    Args:
        token_modalities: Token modality IDs in ``0..3`` with shape ``[..., N]``.
        chain_index: Molecular-instance chain IDs with shape ``[..., N]``.
        token_mask: Optional valid-token boolean mask with shape ``[..., N]``.

    Returns:
        ``(pair_groups, pair_mask)`` with shape ``[..., N, N]`` and group IDs in ``0..13``.
    """
    valid = None if token_mask is None else token_mask.bool()
    safe_tokens = token_modalities.long()
    if valid is not None:
        safe_tokens = torch.where(valid, safe_tokens, 0)
    safe_tokens = safe_tokens.clamp(0, len(MODALITIES) - 1)
    matrix = torch.tensor(_INTER_PAIR_GROUP_TABLE, device=safe_tokens.device, dtype=safe_tokens.dtype)
    left, right = safe_tokens.unsqueeze(-1), safe_tokens.unsqueeze(-2)
    same_chain = chain_index.unsqueeze(-1) == chain_index.unsqueeze(-2)
    pair_groups = torch.where(same_chain, left, matrix[left, right])
    pair_mask = None if valid is None else (valid.unsqueeze(-1) & valid.unsqueeze(-2))
    return pair_groups, pair_mask


def build_atom_window_routing(
    token_modalities: Tensor,
    chain_index: Tensor,
    token_mask: Tensor,
    atom_to_token: Tensor,
    atom_mask: Tensor,
    *,
    query_size: int,
    key_size: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    r"""
    Build local atom-window and atom-pair routing metadata from token-level modalities.

    Returns:
        ``(atom_groups, atom_window_mask, atom_pair_groups, atom_pair_mask)`` aligned
        to ``LocalAtomWindowing(query_size, key_size)``.
    """
    valid_tokens = token_mask.bool()
    safe_tokens = torch.where(valid_tokens, token_modalities.long(), 0).clamp(0, len(MODALITIES) - 1)
    atom_index = atom_to_token.long()
    atom_type = safe_tokens.gather(-1, atom_index)
    atom_chain = chain_index.gather(-1, atom_index)
    atom_valid = atom_mask.bool() & valid_tokens.gather(-1, atom_index)
    window = LocalAtomWindowing(query_size, key_size).window_info(atom_valid)
    query_type, key_type = window.gather(atom_type.unsqueeze(-1))
    query_chain, key_chain = window.gather(atom_chain.unsqueeze(-1))
    query_type = query_type.squeeze(-1).clamp(0, len(MODALITIES) - 1)
    key_type = key_type.squeeze(-1).clamp(0, len(MODALITIES) - 1)
    matrix = torch.tensor(_INTER_PAIR_GROUP_TABLE, device=safe_tokens.device, dtype=query_type.dtype)
    same_atom_chain = query_chain.squeeze(-1).unsqueeze(-1) == key_chain.squeeze(-1).unsqueeze(-2)
    atom_pair = torch.where(
        same_atom_chain,
        query_type.unsqueeze(-1),
        matrix[query_type.unsqueeze(-1), key_type.unsqueeze(-2)],
    )
    query_valid, _ = window.gather(atom_valid.unsqueeze(-1))
    return (
        query_type.reshape(-1, query_size),
        query_valid.squeeze(-1).reshape(-1, query_size).bool(),
        atom_pair,
        window.attention_mask,
    )


@contextmanager
def multimodal_moe_routing(
    *,
    token_ids: Tensor | None = None,
    token_modalities: Tensor | None = None,
    token_mask: Tensor,
    chain_index: Tensor,
    atom_to_token: Tensor | None = None,
    atom_mask: Tensor | None = None,
    query_size: int | None = None,
    key_size: int | None = None,
    collect_stats: bool = True,
) -> Iterator[MoERouting]:
    r"""Compute and bind multimodal token, pair, and optional local-atom MoE routing."""
    if token_modalities is None:
        if token_ids is None:
            raise ValueError("either token_ids or token_modalities must be provided")
        token = token_modalities_from_classes(token_ids)
    else:
        token = token_modalities
    valid_tokens = token_mask.bool()
    pair, pair_mask = build_pair_routing(token, chain_index, valid_tokens)
    atom: Tensor | None = None
    atom_window_mask: Tensor | None = None
    atom_pair: Tensor | None = None
    atom_pair_mask: Tensor | None = None
    if atom_to_token is not None and atom_mask is not None and query_size is not None and key_size is not None:
        atom, atom_window_mask, atom_pair, atom_pair_mask = build_atom_window_routing(
            token,
            chain_index,
            valid_tokens,
            atom_to_token,
            atom_mask,
            query_size=query_size,
            key_size=key_size,
        )
    context = MoERouting(
        token=token,
        token_mask=valid_tokens,
        pair=pair,
        pair_mask=pair_mask,
        atom=atom,
        atom_mask=atom_window_mask,
        atom_pair=atom_pair,
        atom_pair_mask=atom_pair_mask,
        collect_stats=collect_stats,
    )
    with restore_moe_routing(context):
        yield context


def moe_checkpoint(function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    r"""Run non-reentrant gradient checkpointing while suppressing duplicate routing stats on replay."""
    context = moe_routing_context.get()
    if context is None:
        return checkpoint(function, *args, use_reentrant=False, **kwargs)
    return checkpoint(
        function,
        *args,
        use_reentrant=False,
        context_fn=lambda: (nullcontext(), restore_moe_routing(replace(context, collect_stats=False))),
        **kwargs,
    )


class MoETransition(nn.Module):
    r"""Normalized or conditioned transition whose feed-forward core uses routed [`MoEExperts`][]."""

    def __init__(
        self,
        dense: nn.Module,
        config: MoEConfig,
        kind: MoERoutingKind | str = "token",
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
        groups = len(PAIR_ROUTING_GROUPS) if kind == "pair" else len(MODALITIES)
        self.feed_forward = MoEExperts(
            projection.in_features,
            projection.out_features,
            config,
            groups,
            "swiglu",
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
            raise RuntimeError("MoETransition requires an active MoE routing context or explicit `routing`")
        raw_groups = getattr(routing, self.kind, None)
        if raw_groups is None:
            raise RuntimeError(f"Active MoE routing context does not define {self.kind!r} groups")
        raw_mask = getattr(routing, f"{self.kind}_mask", None)
        collect_stats = bool(getattr(routing, "collect_stats", True))
        dimensions = 2 if self.kind == "pair" else 1
        shape = hidden.shape[:-1]
        groups = _broadcast(raw_groups, shape, dimensions)
        mask = None if raw_mask is None else _broadcast(raw_mask, shape, dimensions).bool()
        incoming = hidden.dtype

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
            flat_groups = groups.reshape(-1)
            flat_valid = None if mask is None else mask.reshape(-1)
            output = torch.empty_like(flat_hidden)
            for start in range(0, flat_hidden.shape[0], chunk_size):
                page = slice(start, start + chunk_size)
                chunk_hidden = flat_hidden[page]
                chunk_valid = None if flat_valid is None else flat_valid[page]
                if chunk_valid is not None:
                    chunk_hidden = torch.where(chunk_valid[:, None], chunk_hidden, 0)
                chunk_hidden = self._normalize_input(chunk_hidden)
                chunk_out = self.feed_forward(
                    chunk_hidden,
                    flat_groups[page],
                    chunk_valid,
                    collect_stats=False,
                    expert_weights=expert_weights,
                )
                output[page] = chunk_out.to(incoming)
            return output.reshape(hidden.shape)

        if mask is not None and not isinstance(hidden, NestedTensor):
            hidden = torch.where(mask.unsqueeze(-1), hidden, 0)
            if conditioning is not None:
                conditioning = torch.where(mask.unsqueeze(-1), conditioning, 0)
        if self.conditioned:
            if conditioning is None:
                raise ValueError("Conditioned MoETransition requires `conditioning`")
            norm_dtype = self.conditioned_norm.conditioning_projection.weight.dtype
            with torch.autocast(device_type=hidden.device.type, enabled=False):
                hidden = self.conditioned_norm(hidden.to(norm_dtype), conditioning.to(norm_dtype))
        else:
            hidden = self._normalize_input(hidden)
        output = self.feed_forward(
            hidden,
            groups,
            mask,
            collect_stats=collect_stats,
            expert_weights=expert_weights,
        )
        if self.conditioned:
            output = output * torch.sigmoid(self.conditioning_gate_projection(conditioning))
        return output.to(incoming)

    def _normalize_input(self, hidden: Tensor) -> Tensor:
        r"""Normalize the input in the layer's parameter dtype."""
        norm_dtype = self.input_norm.weight.dtype
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            return cast(Tensor, self.input_norm(hidden.to(norm_dtype)))


class MoEAtomPair(nn.Module):
    r"""Routed three-layer ReLU updates for local atom pairs across 14 modality-pair groups."""

    def __init__(self, dense: nn.Module, config: MoEConfig) -> None:
        super().__init__()
        projection = cast(Any, dense).input_projection
        self.feed_forward = MoEExperts(
            projection.in_features,
            projection.out_features,
            config,
            len(PAIR_ROUTING_GROUPS),
            "relu",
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
        if routing is None or getattr(routing, "atom_pair", None) is None:
            raise RuntimeError("MoEAtomPair requires an active MoE routing context with `atom_pair` groups")
        shape = hidden.shape[:-1]
        groups = _broadcast(routing.atom_pair, shape, 3)
        raw_mask = getattr(routing, "atom_pair_mask", None)
        mask = None if raw_mask is None else _broadcast(raw_mask, shape, 3)
        collect_stats = bool(getattr(routing, "collect_stats", True))
        return self.feed_forward(
            hidden,
            groups,
            mask,
            collect_stats=collect_stats,
            expert_weights=expert_weights,
        )


class MoEExperts(nn.Module):
    r"""
    Top-k dropless routed experts with one shared expert and modality-floor routing biases.

    Supports both ``"swiglu"`` and three-linear ``"relu"`` experts across ``"oops"`` and
    ``"eager"`` backends, preserves FP32 routing/EMA state across ``.bfloat16()`` / ``.half()``
    casts, caches packed expert weights during no-grad inference, and optionally clears
    gradients on globally unactivated experts before optimizer steps.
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
        config: MoEConfig,
        groups: int,
        activation: MoEActivation | str = "swiglu",
    ) -> None:
        super().__init__()
        if activation not in {"swiglu", "relu"}:
            raise ValueError(f"Unsupported MoE expert activation: {activation!r}")
        if groups < 1:
            raise ValueError(f"groups must be positive, got {groups}")
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.groups = groups
        self.top_k = config.top_k
        self.config = config
        self.backend = "auto"
        self.activation = activation
        self.routed_scale = config.routed_scale
        width = hidden_size // config.hidden_divisor
        if width < 1:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be at least config.hidden_divisor ({config.hidden_divisor})"
            )
        self.experts = nn.ModuleList(MoEExpert(input_size, width, activation) for _ in range(config.num_experts))
        self.shared_expert = MoEExpert(input_size, width, activation)
        self.router = nn.Linear(input_size, config.num_experts, bias=False)
        self.register_buffer("routing_bias", torch.zeros(groups, config.num_experts, dtype=torch.float32))
        self.register_buffer("global_routing_bias", torch.zeros(config.num_experts, dtype=torch.float32))
        self.register_buffer("load_window", torch.zeros(groups, config.num_experts, dtype=torch.long))
        self.register_buffer("token_window", torch.zeros(groups, dtype=torch.long))
        self.register_buffer("bias_update_steps", torch.zeros(groups, dtype=torch.long))
        self.register_buffer("global_bias_update_steps", torch.zeros((), dtype=torch.long))
        self.register_buffer("modality_floor_load_ema", torch.zeros(groups, config.num_experts, dtype=torch.float32))
        self.register_buffer("modality_floor_assignment_ema", torch.zeros(groups, dtype=torch.float32))
        self.register_buffer("modality_floor_initialized", torch.zeros(groups, dtype=torch.bool))
        self.register_buffer("modality_floor_seen_tokens", torch.zeros(groups, dtype=torch.long))

        self._pending_loads: Tensor | None = None
        self._pending_tokens: Tensor | None = None
        self._optimizer_preparation_enabled = False
        self._optimizer_process_group: Any = None
        self._pending_optimizer_usage: Tensor | None = None
        self._prepared_step_counts: tuple[Tensor, Tensor, Tensor] | None = None

        self.inference_cache_enabled = True
        self.inference_position_chunk_size: int | None = 65_536
        self._inference_expert_cache: (
            tuple[
                object | None,
                torch.dtype,
                torch.device,
                tuple[tuple[int, int, torch.dtype], ...],
                tuple[Tensor, Tensor, Tensor],
            ]
            | None
        ) = None

    def clear_inference_cache(self) -> None:
        r"""Release cached packed expert weights."""
        self._inference_expert_cache = None

    def train(self, mode: bool = True) -> MoEExperts:
        if mode:
            self.clear_inference_cache()
        return super().train(mode)

    def prepare_weights(self, *, dtype: torch.dtype | None = None) -> tuple[Tensor, Tensor, Tensor]:
        r"""
        Pack projection weights in expert order for ``expert_weights``.

        Returns ``(gate, value, output)`` weights for SwiGLU, or
        ``(input, intermediate, output)`` weights for three-linear ReLU.
        """
        if self.activation == "swiglu":
            first = torch.stack([cast(MoEExpert, expert).gate_projection.weight for expert in self.experts])
            second = torch.stack([cast(MoEExpert, expert).value_projection.weight for expert in self.experts])
        else:
            first = torch.stack([cast(MoEExpert, expert).input_projection.weight for expert in self.experts])
            second = torch.stack([cast(MoEExpert, expert).intermediate_projection.weight for expert in self.experts])
        third = torch.stack([cast(MoEExpert, expert).output_projection.weight for expert in self.experts])
        return first.to(dtype=dtype), second.to(dtype=dtype), third.to(dtype=dtype)

    def forward(
        self,
        hidden: Tensor,
        groups: Tensor,
        mask: Tensor | None,
        *,
        collect_stats: bool = True,
        expert_weights: tuple[Tensor, Tensor, Tensor] | None = None,
    ) -> Tensor:
        if isinstance(hidden, NestedTensor):
            masks = (None,) * len(hidden) if mask is None else mask
            return NestedTensor(
                [
                    self.forward(value, group, valid, collect_stats=collect_stats, expert_weights=expert_weights)
                    for value, group, valid in zip(hidden, groups, masks, strict=True)
                ],
                ragged_dims=hidden.ragged_dims,
                batch_first=hidden.batch_first,
                padding_value=hidden.padding_value,
                mask_value=hidden.mask_value,
            )
        shape = hidden.shape
        values = hidden.reshape(-1, shape[-1])
        ids = groups.reshape(-1)
        valid = None if mask is None else mask.reshape(-1).bool()
        fixed_routes = torch.compiler.is_compiling() or (values.is_cuda and torch.cuda.is_current_stream_capturing())
        inference = not torch.is_grad_enabled()
        routing_dtype = torch.promote_types(values.dtype, self.router.weight.dtype)
        accumulation_dtype = torch.promote_types(routing_dtype, torch.float32)
        supported = ("eager",) if accumulation_dtype == torch.float64 else ("oops", "eager")
        kernel = _oops_routed_swiglu if self.activation == "swiglu" else _oops_moe_dispatch
        backend = resolve_tensor_backend(
            self.backend,
            tensors=(values,),
            supported=supported,
            public_default="eager",
            oops=kernel,
        )
        active = None
        if valid is not None and not fixed_routes and not (backend == "oops" and inference):
            active = valid.nonzero().flatten()
            ids = ids.index_select(0, active)
            values = values.index_select(0, active)
            valid = None

        dtype = values.dtype
        if dtype != torch.float64 and torch.is_autocast_enabled(values.device.type):
            dtype = torch.get_autocast_dtype(values.device.type)
        # Torch's grouped GEMM copies offsets to the host outside its BF16 CUDA fast path.
        grouped = (
            fixed_routes
            and backend != "oops"
            and values.is_cuda
            and dtype == torch.bfloat16
            and torch.cuda.get_device_capability(values.device)[0] in (9, 10)
        )
        if expert_weights is not None:
            first, second, third = expert_weights
            expert_weights = first.to(dtype), second.to(dtype), third.to(dtype)
        elif backend == "oops" or fixed_routes:
            if inference and not fixed_routes:
                expert_weights = self._resolve_inference_weights(dtype, values.device)
            else:
                expert_weights = self.prepare_weights(dtype=dtype)

        page_size = values.shape[0]
        native_swiglu = backend == "oops" and self.activation == "swiglu"
        if native_swiglu:
            if inference:
                # OOps pages expert workspaces; bound the router scores and shared activations here.
                page_size = max(1, 16_777_216 // max(values.shape[-1], len(self.experts)))
        elif (backend == "oops" and inference) or fixed_routes:
            # Each routed row can carry both a token and an expert activation.
            page_size = max(1, 262_144 // self.top_k)
            if backend != "oops" and not grouped:
                first, second, third = cast(tuple[Tensor, Tensor, Tensor], expert_weights)
                max_projection = max(first[0].numel(), second[0].numel(), third[0].numel())
                page_size = min(page_size, max(1, 8_388_608 // (self.top_k * max_projection)))

        if values.shape[0] == 0:
            result = values * 0.0
        elif values.shape[0] <= page_size:
            result = self._route_page(
                values,
                ids,
                valid,
                fixed_routes,
                grouped,
                collect_stats,
                expert_weights,
                accumulation_dtype,
                backend,
            )
        else:
            result = torch.empty_like(values) if inference else None
            pieces = []
            for start in range(0, values.shape[0], page_size):
                page = slice(start, start + page_size)
                part = self._route_page(
                    values[page],
                    ids[page],
                    None if valid is None else valid[page],
                    fixed_routes,
                    grouped,
                    collect_stats,
                    expert_weights,
                    accumulation_dtype,
                    backend,
                )
                if result is None:
                    pieces.append(part)
                else:
                    result[page] = part
            if result is None:
                result = torch.cat(pieces)
        if active is not None:
            return torch.zeros_like(hidden.reshape(-1, shape[-1])).index_copy(0, active, result).reshape(shape)
        return result.reshape(shape)

    def enable_optimizer_preparation(self, process_group: Any = None) -> None:
        r"""Enable global backward-usage tracking so unused experts get ``grad = None`` before optimizer steps."""
        if self._optimizer_preparation_enabled:
            if process_group is not self._optimizer_process_group:
                raise RuntimeError("The optimizer process group cannot change after preparation is enabled")
            return
        if process_group is not None and (not dist.is_available() or not dist.is_initialized()):
            raise RuntimeError("An explicit optimizer process group requires initialized torch.distributed")
        self._optimizer_process_group = process_group
        self._optimizer_preparation_enabled = True
        self._pending_optimizer_usage = self.load_window.new_zeros(len(self.experts) + 2, dtype=torch.bool)

    def clear_pending_counts(self) -> None:
        r"""Discard uncommitted step routing counts and backward usage flags."""
        self._pending_loads = None
        self._pending_tokens = None
        if self._pending_optimizer_usage is not None:
            # A graph retained across steps may still hold the old recording destination.
            self._pending_optimizer_usage = torch.zeros_like(self._pending_optimizer_usage)
        self._prepared_step_counts = None

    @torch.no_grad()
    def prepare_optimizer_step(self) -> None:
        r"""Clear gradients on experts that received zero backward participation across all ranks."""
        if not self._optimizer_preparation_enabled:
            return
        if self._prepared_step_counts is None:
            self._prepared_step_counts = self._reduce_step_counts()
        usage = self._prepared_step_counts[2].cpu().tolist()
        for expert, used in zip(self.experts, usage[: len(self.experts)], strict=True):
            if not used:
                for parameter in expert.parameters():
                    parameter.grad = None
        for module, used in zip((self.router, self.shared_expert), usage[-2:], strict=True):
            if not used:
                for parameter in module.parameters():
                    parameter.grad = None

    @torch.no_grad()
    def after_optimizer_step(self, success: bool) -> None:
        r"""Commit accumulated expert loads and update global/modality-floor routing biases."""
        prepared = self._prepared_step_counts
        if not success:
            self.clear_pending_counts()
            return
        loads, tokens, _usage = self._reduce_step_counts() if prepared is None else prepared
        self.clear_pending_counts()
        self.load_window.copy_(loads)
        self.token_window.copy_(tokens)

        active = tokens > 0
        total = loads.sum(dim=0)
        assignments = total.sum()
        adjustment = (assignments - len(self.experts) * total).sign().float() * self.config.bias_update_rate
        candidate = self.global_routing_bias + adjustment
        candidate = candidate - candidate.mean()
        self.global_routing_bias.copy_(torch.where(assignments > 0, candidate, self.global_routing_bias))
        self.global_bias_update_steps.add_((assignments > 0).long())

        beta = self.config.floor_ema_beta
        counts = loads.float()
        current = loads.sum(dim=-1).float()
        counts = torch.where(
            self.modality_floor_initialized[:, None],
            beta * self.modality_floor_load_ema + (1.0 - beta) * counts,
            counts,
        )
        current = torch.where(
            self.modality_floor_initialized,
            beta * self.modality_floor_assignment_ema + (1.0 - beta) * current,
            current,
        )
        self.modality_floor_load_ema.copy_(torch.where(active[:, None], counts, self.modality_floor_load_ema))
        self.modality_floor_assignment_ema.copy_(torch.where(active, current, self.modality_floor_assignment_ema))
        self.modality_floor_initialized.logical_or_(active)
        self.modality_floor_seen_tokens.add_(tokens)

        tiny = torch.finfo(torch.float32).tiny
        probability = self.modality_floor_load_ema / self.modality_floor_assignment_ema[:, None].clamp_min(tiny)
        entropy = -(probability * probability.clamp_min(tiny).log()).sum(-1)
        effective = torch.where(self.modality_floor_initialized, entropy.exp(), torch.zeros_like(entropy))
        eligible = active & (self.modality_floor_seen_tokens >= self.config.floor_min_positions)
        triggered = eligible & (effective < self.config.floor_min_effective_experts)
        excess = (probability * self.config.floor_min_effective_experts - 1.0).clamp(0.0, 1.0)
        correction = (
            1.0 - self.config.floor_bias_decay
        ) * self.routing_bias - self.config.floor_update_rate * triggered[:, None] * excess
        correction = correction - correction.mean(dim=-1, keepdim=True)
        scale = (self.config.floor_max_bias / correction.abs().amax(dim=-1, keepdim=True).clamp_min(tiny)).clamp(
            max=1.0
        )
        self.routing_bias.copy_(torch.where(eligible[:, None], correction * scale, self.routing_bias))
        self.bias_update_steps.add_(eligible.long())

    def _load_from_state_dict(self, *args: Any, **kwargs: Any) -> None:
        self.clear_inference_cache()
        super()._load_from_state_dict(*args, **kwargs)
        for name in _FP32_PROTECTED_BUFFERS:
            current = getattr(self, name, None)
            if current is not None and current.is_floating_point() and current.element_size() < 4:
                setattr(self, name, current.to(dtype=torch.float32))

    def _apply(self, fn: Callable[[Tensor], Tensor], recurse: bool = True) -> MoEExperts:
        self.clear_inference_cache()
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
        device = self.routing_bias.device
        if self._pending_loads is not None:
            self._pending_loads = self._pending_loads.to(device)
        if self._pending_tokens is not None:
            self._pending_tokens = self._pending_tokens.to(device)
        if self._pending_optimizer_usage is not None:
            self._pending_optimizer_usage = self._pending_optimizer_usage.to(device)
        return result

    def _weight_signature(self) -> tuple[tuple[int, int, torch.dtype], ...]:
        if self.activation == "swiglu":
            return tuple(
                (weight.data_ptr(), weight._version, weight.dtype)
                for expert in self.experts
                for weight in (
                    cast(MoEExpert, expert).gate_projection.weight,
                    cast(MoEExpert, expert).value_projection.weight,
                    cast(MoEExpert, expert).output_projection.weight,
                )
            )
        return tuple(
            (weight.data_ptr(), weight._version, weight.dtype)
            for expert in self.experts
            for weight in (
                cast(MoEExpert, expert).input_projection.weight,
                cast(MoEExpert, expert).intermediate_projection.weight,
                cast(MoEExpert, expert).output_projection.weight,
            )
        )

    def _resolve_inference_weights(self, dtype: torch.dtype, device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
        if not self.inference_cache_enabled:
            return self.prepare_weights(dtype=dtype)
        scope = _INFERENCE_WEIGHT_SCOPE.get()
        cached = self._inference_expert_cache
        if cached is not None:
            cached_scope, cached_dtype, cached_device, cached_sig, cached_weights = cached
            if cached_dtype == dtype and cached_device == device:
                if scope is not None and cached_scope is scope:
                    return cached_weights
                current_sig = self._weight_signature()
                if cached_sig == current_sig:
                    if scope is not None:
                        self._inference_expert_cache = (scope, dtype, device, current_sig, cached_weights)
                    return cached_weights
                packed = self.prepare_weights(dtype=dtype)
                self._inference_expert_cache = (scope, dtype, device, current_sig, packed)
                return packed
        signature = self._weight_signature()
        packed = self.prepare_weights(dtype=dtype)
        self._inference_expert_cache = (scope, dtype, device, signature, packed)
        return packed

    def _track_optimizer_backward(self, output: Tensor, selected: Tensor, valid: Tensor | None) -> None:
        r"""Record only routes in pages whose outputs actually participate in backward."""
        pending = self._pending_optimizer_usage
        if pending is None or not torch.is_grad_enabled() or not output.requires_grad:
            return
        num_experts = len(self.experts)
        weights = torch.ones_like(selected) if valid is None else valid[:, None].expand_as(selected).long()
        used = selected.new_zeros(num_experts).scatter_add_(0, selected.reshape(-1), weights.reshape(-1)) > 0
        usage = torch.cat((used, used.any().expand(2)))

        def record(grad: Tensor) -> Tensor:
            r"""Mark the selected routes without changing the gradient."""
            pending.logical_or_(usage)
            return grad

        output.register_hook(record)

    def _reduce_step_counts(self) -> tuple[Tensor, Tensor, Tensor]:
        loads = (
            torch.zeros_like(self.load_window)
            if self._pending_loads is None
            else self._pending_loads.to(dtype=torch.long)
        )
        tokens = (
            torch.zeros_like(self.token_window)
            if self._pending_tokens is None
            else self._pending_tokens.to(dtype=torch.long)
        )
        num_experts = len(self.experts)
        pieces = [loads.reshape(-1), tokens]
        if self._optimizer_preparation_enabled:
            usage = (
                torch.zeros(num_experts + 2, device=loads.device, dtype=torch.long)
                if self._pending_optimizer_usage is None
                else self._pending_optimizer_usage.to(dtype=torch.long)
            )
            pieces.append(usage)
        packed = torch.cat(pieces)
        if dist.is_available() and dist.is_initialized():
            if self._optimizer_process_group is None:
                dist.all_reduce(packed, op=dist.ReduceOp.SUM)
            else:
                dist.all_reduce(packed, op=dist.ReduceOp.SUM, group=self._optimizer_process_group)
        load_numel = self.load_window.numel()
        token_end = load_numel + self.token_window.numel()
        return (
            packed[:load_numel].reshape_as(self.load_window),
            packed[load_numel:token_end],
            packed[token_end:] > 0,
        )

    def _route_page(
        self,
        values: Tensor,
        groups: Tensor,
        valid: Tensor | None,
        fixed_routes: bool,
        grouped: bool,
        collect_stats: bool,
        expert_weights: tuple[Tensor, Tensor, Tensor] | None,
        accumulation_dtype: torch.dtype,
        backend: str,
    ) -> Tensor:
        r"""Select and combine the routed experts for one page of positions."""
        if valid is not None:
            values = torch.where(valid[:, None], values, 0)
            groups = torch.where(valid, groups, 0)
        with torch.autocast(device_type=values.device.type, enabled=False):
            scores = F.linear(values.to(accumulation_dtype), self.router.weight.to(accumulation_dtype)).sigmoid()
        selected = (scores + self.routing_bias[groups] + self.global_routing_bias).argsort(
            dim=-1,
            descending=True,
            stable=True,
        )[:, : self.top_k]
        if backend == "oops" and self.activation == "swiglu":
            selected = selected.contiguous()
        if self.training and torch.is_grad_enabled() and collect_stats:
            with torch.no_grad():
                experts = len(self.experts)
                active = torch.ones_like(groups) if valid is None else valid.to(groups.dtype)
                indices = groups[:, None] * experts + selected
                loads = (
                    self.load_window.new_zeros(self.load_window.numel())
                    .scatter_add(0, indices.flatten(), active[:, None].expand_as(indices).flatten())
                    .reshape_as(self.load_window)
                )
                tokens = torch.zeros_like(self.token_window).scatter_add(0, groups, active)
                self._pending_loads = loads if self._pending_loads is None else self._pending_loads + loads
                self._pending_tokens = tokens if self._pending_tokens is None else self._pending_tokens + tokens
        weights = scores.gather(-1, selected)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(weights.dtype).tiny)
        result = self.shared_expert(values).to(accumulation_dtype)
        if backend == "oops":
            first, second, third = cast(tuple[Tensor, Tensor, Tensor], expert_weights)
            if self.activation == "swiglu":
                result = cast(
                    Tensor,
                    _oops_routed_swiglu(
                        values,
                        selected,
                        weights,
                        gate_weight=first,
                        up_weight=second,
                        down_weight=third,
                        shared=result,
                        scale=self.routed_scale,
                    ),
                )
            else:
                packed, offsets, inverse = cast(
                    tuple[Tensor, Tensor, Tensor],
                    _oops_moe_dispatch(values, selected, len(self.experts), output_dtype=first.dtype),
                )
                packed = F.relu(cast(Tensor, _oops_grouped_mm(packed, first, offsets)))
                packed = F.relu(cast(Tensor, _oops_grouped_mm(packed, second, offsets)))
                packed = cast(Tensor, _oops_grouped_mm(packed, third, offsets))
                result = cast(
                    Tensor,
                    _oops_moe_combine(packed, inverse, weights, shared=result, scale=self.routed_scale),
                )
        elif fixed_routes:
            routed = self._torch_fixed_experts(
                values,
                selected,
                cast(tuple[Tensor, Tensor, Tensor], expert_weights),
                grouped,
            )
            order = selected.argsort(dim=-1, stable=True)
            routed = routed.gather(1, order[..., None].expand_as(routed)).to(accumulation_dtype)
            weights = weights.gather(1, order)
            for slot in range(self.top_k):
                result = result + (routed[:, slot] * weights[:, slot, None]) * self.routed_scale
        else:
            per_expert = None
            if expert_weights is not None:
                first, second, third = expert_weights
                per_expert = tuple(zip(first.unbind(), second.unbind(), third.unbind(), strict=True))
            for index, expert in enumerate(self.experts):
                positions, slots = (selected == index).nonzero(as_tuple=True)
                if positions.numel():
                    inputs = values.index_select(0, positions)
                    if per_expert is None:
                        outputs = expert(inputs)
                    else:
                        projections = per_expert[index]
                        outputs = self._project_expert(inputs.to(projections[0].dtype), projections, F.linear)
                    result = result.index_add(
                        0,
                        positions,
                        outputs.to(accumulation_dtype) * weights[positions, slots, None] * self.routed_scale,
                    )
        result = result.to(values.dtype)
        output = result if valid is None else torch.where(valid[:, None], result, 0)
        self._track_optimizer_backward(output, selected, valid)
        return output

    def _torch_fixed_experts(
        self,
        values: Tensor,
        selected: Tensor,
        expert_weights: tuple[Tensor, Tensor, Tensor],
        grouped: bool,
    ) -> Tensor:
        r"""Evaluate selected experts with fixed-shape PyTorch operations."""
        flat = selected.flatten()
        values = values.to(expert_weights[0].dtype)
        if grouped and values.shape[0] != 0:
            order = flat.argsort(stable=True)
            counts = torch.zeros(len(self.experts), device=values.device, dtype=torch.int32).scatter_add(
                0,
                flat,
                torch.ones_like(flat, dtype=torch.int32),
            )
            offsets = counts.cumsum(0, dtype=torch.int32)
            inverse = torch.empty_like(order).scatter_(0, order, torch.arange(order.numel(), device=values.device))
            packed = values.index_select(0, order // self.top_k)

            def project(hidden: Tensor, weight: Tensor) -> Tensor:
                return F.grouped_mm(hidden, weight.transpose(-2, -1), offs=offsets)

        else:
            inverse = None
            packed = values.repeat_interleave(self.top_k, dim=0, output_size=flat.numel())

            def project(hidden: Tensor, weight: Tensor) -> Tensor:
                return torch.bmm(weight.index_select(0, flat), hidden.unsqueeze(-1)).squeeze(-1)

        output = self._project_expert(packed, expert_weights, project)
        if inverse is not None:
            output = output.index_select(0, inverse)
        return output.reshape(*selected.shape, values.shape[-1])

    def _project_expert(
        self,
        values: Tensor,
        expert_weights: tuple[Tensor, Tensor, Tensor],
        project: Callable[[Tensor, Tensor], Tensor],
    ) -> Tensor:
        r"""Apply the supplied projections to an expert's rows or a fixed batch of routes."""
        first, second, third = expert_weights
        with torch.autocast(device_type=values.device.type, enabled=False):
            activated = project(values, first)
            if self.activation == "swiglu":
                up = project(values, second)
                if activated.dtype in (torch.float16, torch.bfloat16):
                    activated = (F.silu(activated.float()) * up.float()).to(activated.dtype)
                else:
                    activated = F.silu(activated) * up
            else:
                activated = F.relu(project(F.relu(activated), second))
            return project(activated, third)


class MoEExpert(nn.Module):
    r"""Single routed or shared feed-forward expert (SwiGLU or three-linear ReLU)."""

    input_projection: nn.Linear
    intermediate_projection: nn.Linear
    gate_projection: nn.Linear
    value_projection: nn.Linear
    output_projection: nn.Linear

    def __init__(self, input_size: int, hidden_size: int, activation: MoEActivation | str = "swiglu") -> None:
        super().__init__()
        if activation not in {"swiglu", "relu"}:
            raise ValueError(f"Unsupported MoE expert activation: {activation!r}")
        self.activation = activation
        if activation == "relu":
            self.input_projection = nn.Linear(input_size, hidden_size, bias=False)
            self.intermediate_projection = nn.Linear(hidden_size, hidden_size, bias=False)
        else:
            self.gate_projection = nn.Linear(input_size, hidden_size, bias=False)
            self.value_projection = nn.Linear(input_size, hidden_size, bias=False)
        self.output_projection = nn.Linear(hidden_size, input_size, bias=False)

    def forward(self, hidden: Tensor) -> Tensor:
        if self.activation == "relu":
            return self.output_projection(F.relu(self.intermediate_projection(F.relu(self.input_projection(hidden)))))
        gate = self.gate_projection(hidden)
        value = self.value_projection(hidden)
        if gate.dtype in (torch.float16, torch.bfloat16):
            activated = (F.silu(gate.float()) * value.float()).to(gate.dtype)
        else:
            activated = F.silu(gate) * value
        return self.output_projection(activated)


def update_moe_after_optimizer_step(module: nn.Module, success: bool) -> None:
    r"""Commit routing load windows and update biases on every [`MoEExperts`][] submodule."""
    for child in module.modules():
        if isinstance(child, MoEExperts):
            child.after_optimizer_step(success)


def enable_moe_optimizer_preparation(module: nn.Module, process_group: Any = None) -> None:
    r"""Enable global unused-expert gradient clearing on every [`MoEExperts`][] submodule."""
    for child in module.modules():
        if isinstance(child, MoEExperts):
            child.enable_optimizer_preparation(process_group=process_group)


def prepare_moe_optimizer_step(module: nn.Module) -> None:
    r"""Clear ``grad`` on globally unactivated experts across all prepared [`MoEExperts`][] submodules."""
    for child in module.modules():
        if isinstance(child, MoEExperts) and child._optimizer_preparation_enabled:
            child.prepare_optimizer_step()


def clear_moe_pending_counts(module: nn.Module) -> None:
    r"""Discard uncommitted routing counts on every [`MoEExperts`][] submodule."""
    for child in module.modules():
        if isinstance(child, MoEExperts):
            child.clear_pending_counts()


def clear_moe_inference_cache(module: nn.Module) -> None:
    r"""Clear cached packed inference weights on every [`MoEExperts`][] submodule."""
    for child in module.modules():
        if isinstance(child, MoEExperts):
            child.clear_inference_cache()


def enable_moe_gradient_checkpointing(module: nn.Module) -> None:
    r"""Bind [`moe_checkpoint`][] to every checkpointable submodule inside ``module``."""
    for child in module.modules():
        if hasattr(child, "gradient_checkpointing"):
            cast(Any, child)._gradient_checkpointing_func = moe_checkpoint


def _broadcast(value: Tensor, shape: torch.Size, dimensions: int) -> Tensor:
    prefix = value.shape[:-dimensions]
    return value.reshape(*prefix, *((1,) * (len(shape) - value.ndim)), *value.shape[-dimensions:]).expand(shape)
