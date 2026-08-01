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

r"""Stateless tensor operations for multimodal routing and expert projections."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from torch import Tensor

from ..data.molecular import MonomerType
from ..data.tokenization import CLASS_MONOMER
from .atom.window import centred_atom_windows, check_window_sizes, gather_atom_windows
from .backend.oops import MissingOopsKernel, OOpsUnsupportedError, oops_kernel
from .backend.resolve import resolve_tensor_backend

_oops_routed_swiglu = oops_kernel("routed_swiglu")
_oops_moe_dispatch = oops_kernel("moe_dispatch")
_oops_moe_combine = oops_kernel("moe_combine")
_oops_grouped_mm = oops_kernel("grouped_mm")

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

# Canonical polymer classes occupy contiguous ranges in the token vocabulary.
_POLYMER_TOKEN_IDS = tuple(
    tuple(index for index, kind in enumerate(CLASS_MONOMER) if kind == monomer)
    for monomer in (MonomerType.PROTEIN, MonomerType.DNA, MonomerType.RNA)
)


def token_modalities_from_classes(token_ids: Tensor) -> Tensor:
    r"""
    Map canonical token vocabulary indices ``[..., N]`` to modality IDs in ``0..3``.

    The modality IDs are ``0 = protein``, ``1 = dna``, ``2 = rna``, and
    ``3 = ligand`` (including ions, glycans, and non-polymers).
    """
    token_modalities = torch.full_like(token_ids, 3)
    for modality, classes in enumerate(_POLYMER_TOKEN_IDS):
        token_modalities = torch.where(
            (token_ids >= classes[0]) & (token_ids <= classes[-1]), modality, token_modalities
        )
    return token_modalities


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
        ``(pair_group_indices, pair_mask)`` with shape ``[..., N, N]`` and group IDs in ``0..13``.
    """
    valid_tokens = None if token_mask is None else token_mask.bool()
    modality_ids = token_modalities.long()
    if valid_tokens is not None:
        modality_ids = torch.where(valid_tokens, modality_ids, 0)
    modality_ids = modality_ids.clamp(0, len(MODALITIES) - 1)
    left_modalities, right_modalities = modality_ids.unsqueeze(-1), modality_ids.unsqueeze(-2)
    same_chain = chain_index.unsqueeze(-1) == chain_index.unsqueeze(-2)
    pair_group_indices = _pair_groups(left_modalities, right_modalities, same_chain)
    pair_mask = None if valid_tokens is None else (valid_tokens.unsqueeze(-1) & valid_tokens.unsqueeze(-2))
    return pair_group_indices, pair_mask


def build_atom_window_routing(
    token_modalities: Tensor,
    chain_index: Tensor,
    token_mask: Tensor,
    atom_to_token: Tensor,
    atom_mask: Tensor,
    *,
    num_query_atoms: int,
    num_key_atoms: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    r"""
    Build local atom-window and atom-pair routing metadata from token-level modalities.

    Returns:
        ``(atom_group_indices, atom_window_mask, atom_pair_group_indices, atom_pair_mask)`` aligned
        to ``LocalAtomWindowing(num_query_atoms, num_key_atoms)``.
    """
    check_window_sizes(num_query_atoms, num_key_atoms)

    valid_tokens = token_mask.bool()
    modality_ids = torch.where(valid_tokens, token_modalities.long(), 0).clamp(0, len(MODALITIES) - 1)
    atom_to_token = atom_to_token.long()
    atom_modalities = modality_ids.gather(-1, atom_to_token)
    atom_chain_index = chain_index.gather(-1, atom_to_token)
    valid_atoms = atom_mask.bool() & valid_tokens.gather(-1, atom_to_token)
    window = centred_atom_windows(valid_atoms, num_query_atoms, num_key_atoms)
    query_modalities, key_modalities = gather_atom_windows(atom_modalities.unsqueeze(-1), window)
    query_chain_index, key_chain_index = gather_atom_windows(atom_chain_index.unsqueeze(-1), window)
    query_modalities = query_modalities.squeeze(-1).clamp(0, len(MODALITIES) - 1)
    key_modalities = key_modalities.squeeze(-1).clamp(0, len(MODALITIES) - 1)
    same_chain = query_chain_index.squeeze(-1).unsqueeze(-1) == key_chain_index.squeeze(-1).unsqueeze(-2)
    atom_pair_group_indices = _pair_groups(query_modalities.unsqueeze(-1), key_modalities.unsqueeze(-2), same_chain)
    return (
        query_modalities.reshape(-1, num_query_atoms),
        window.attention_mask.any(dim=-1).reshape(-1, num_query_atoms),
        atom_pair_group_indices,
        window.attention_mask,
    )


def align_routes(value: Tensor, hidden: Tensor, num_route_dims: int) -> Tensor:
    # Insert extra position axes after the optional prefix. Nested routes expand after unbinding.
    num_extra_dims = hidden.ndim - 1 - value.ndim
    if isinstance(value, NestedTensor):
        if value.ndim > num_route_dims + 1:
            for _ in range(num_extra_dims):
                value = value.unsqueeze(-num_route_dims - 1)
        return value
    prefix = value.shape[:-num_route_dims]
    return value.reshape(*prefix, *((1,) * num_extra_dims), *value.shape[-num_route_dims:]).expand(hidden.shape[:-1])


def _pair_groups(left: Tensor, right: Tensor, same_chain: Tensor) -> Tensor:
    r"""Use the left modality within a chain and the packed upper triangle across chains."""
    first = torch.minimum(left, right)
    second = torch.maximum(left, right)
    num_modalities = len(MODALITIES)
    row_offset = first * (2 * num_modalities - first - 1) // 2
    return torch.where(same_chain, left, num_modalities + row_offset + second)


def _resolve_moe_backend(
    requested: str,
    values: Tensor,
    activation: str,
    accumulation_dtype: torch.dtype,
) -> str:
    r"""Resolve the operator set before choosing the routing and workspace layout."""
    kernel = _oops_routed_swiglu
    if activation == "relu":
        # Report the first missing operation before dispatch allocates the packed rows.
        for kernel in (_oops_moe_dispatch, _oops_grouped_mm, _oops_moe_combine):
            if isinstance(kernel, MissingOopsKernel):
                break
    return resolve_tensor_backend(
        requested,
        tensors=(values,),
        supported=("eager",) if accumulation_dtype == torch.float64 else ("oops", "eager"),
        public_default="eager",
        oops=kernel,
    )


def _routed_experts(
    values: Tensor,
    expert_indices: Tensor,
    routing_weights: Tensor,
    expert_weights: tuple[Tensor, Tensor, Tensor],
    *,
    activation: str,
    shared: Tensor,
    scale: float,
    fixed_routes: bool,
    use_grouped_mm: bool,
    backend: str,
    automatic: bool,
) -> Tensor:
    r"""Accumulate one page of selected expert projections into the shared output."""
    first, second, third = expert_weights
    # Accumulate routed input gradients before narrowing under FP32 autocast.
    routed_input = values.to(first.dtype) if first.dtype == torch.float32 else values
    if backend == "oops":
        try:
            return _oops_routed_experts(
                routed_input,
                expert_indices,
                routing_weights,
                expert_weights,
                activation=activation,
                shared=shared,
                scale=scale,
            )
        except OOpsUnsupportedError:
            if not automatic:
                raise

    result = shared
    if fixed_routes:
        routed = _fixed_experts(routed_input, expert_indices, expert_weights, activation, use_grouped_mm)
        expert_order = expert_indices.argsort(dim=-1, stable=True)
        routed = routed.gather(1, expert_order[..., None].expand_as(routed))
        routing_weights = routing_weights.gather(1, expert_order)
        for slot in range(expert_indices.shape[-1]):
            result = result + (routed[:, slot].to(shared.dtype) * routing_weights[:, slot, None]) * scale
    else:
        projections = zip(first.unbind(), second.unbind(), third.unbind(), strict=True)
        for expert_index, projection in enumerate(projections):
            positions, slots = (expert_indices == expert_index).nonzero(as_tuple=True)
            if positions.numel():
                inputs = routed_input.index_select(0, positions).to(first.dtype)
                outputs = _project_expert(inputs, projection, activation, F.linear)
                result = result.index_add(
                    0, positions, outputs.to(shared.dtype) * routing_weights[positions, slots, None] * scale
                )
    return result


def _oops_routed_experts(
    routed_input: Tensor,
    expert_indices: Tensor,
    routing_weights: Tensor,
    expert_weights: tuple[Tensor, Tensor, Tensor],
    *,
    activation: str,
    shared: Tensor,
    scale: float,
) -> Tensor:
    r"""Execute a routed expert projection using OOps."""
    first, second, third = expert_weights
    if activation == "swiglu":
        return cast(
            Tensor,
            _oops_routed_swiglu(
                routed_input,
                expert_indices,
                routing_weights,
                gate_weight=first,
                up_weight=second,
                down_weight=third,
                shared=shared,
                scale=scale,
            ),
        )
    packed_hidden, expert_offsets, inverse_indices = cast(
        tuple[Tensor, Tensor, Tensor],
        _oops_moe_dispatch(routed_input, expert_indices, first.shape[0], output_dtype=first.dtype),
    )
    packed_hidden = F.relu(cast(Tensor, _oops_grouped_mm(packed_hidden, first, expert_offsets)))
    packed_hidden = F.relu(cast(Tensor, _oops_grouped_mm(packed_hidden, second, expert_offsets)))
    packed_hidden = cast(Tensor, _oops_grouped_mm(packed_hidden, third, expert_offsets))
    return cast(
        Tensor,
        _oops_moe_combine(packed_hidden, inverse_indices, routing_weights, shared=shared, scale=scale),
    )


def _fixed_experts(
    values: Tensor,
    expert_indices: Tensor,
    expert_weights: tuple[Tensor, Tensor, Tensor],
    activation: str,
    use_grouped_mm: bool,
) -> Tensor:
    r"""Evaluate selected experts with fixed-shape PyTorch operations."""
    top_k = expert_indices.shape[-1]
    flat_expert_indices = expert_indices.flatten()
    values = values.to(expert_weights[0].dtype)
    if use_grouped_mm and values.shape[0] != 0:
        expert_order = flat_expert_indices.argsort(stable=True)
        expert_counts = torch.zeros(expert_weights[0].shape[0], device=values.device, dtype=torch.int32).scatter_add(
            0,
            flat_expert_indices,
            torch.ones_like(flat_expert_indices, dtype=torch.int32),
        )
        expert_offsets = expert_counts.cumsum(0, dtype=torch.int32)
        inverse_order = torch.empty_like(expert_order).scatter_(
            0, expert_order, torch.arange(expert_order.numel(), device=values.device)
        )
        packed = values.index_select(0, expert_order // top_k)

        def project(hidden: Tensor, weight: Tensor) -> Tensor:
            return F.grouped_mm(hidden, weight.transpose(-2, -1), offs=expert_offsets)

    else:
        inverse_order = None
        packed = values.repeat_interleave(top_k, dim=0, output_size=flat_expert_indices.numel())

        def project(hidden: Tensor, weight: Tensor) -> Tensor:
            return torch.bmm(weight.index_select(0, flat_expert_indices), hidden.unsqueeze(-1)).squeeze(-1)

    output = _project_expert(packed, expert_weights, activation, project)
    if inverse_order is not None:
        output = output.index_select(0, inverse_order)
    return output.reshape(*expert_indices.shape, values.shape[-1])


def _project_expert(
    values: Tensor,
    expert_weights: tuple[Tensor, Tensor, Tensor],
    activation: str,
    project: Callable[[Tensor, Tensor], Tensor],
) -> Tensor:
    r"""Apply the supplied projections to an expert's rows or a fixed batch of routes."""
    first, second, third = expert_weights
    with torch.autocast(device_type=values.device.type, enabled=False):
        activated = project(values, first)
        if activation == "swiglu":
            activated = F.silu(activated) * project(values, second)
        else:
            activated = F.relu(project(F.relu(activated), second))
        return project(activated, third)
