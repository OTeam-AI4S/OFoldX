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

r"""Local atom windowing modules."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import cast

import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from torch import Tensor

from ...data.atom import LocalAtomWindowInfo, PackedLocalAtomLayout
from ..backend.oops import OOpsUnsupportedError, oops_kernel
from ..backend.resolve import resolve_tensor_backend
from ..batch import nested_like
from .nested import gather_packed_atom_windows, packed_local_atom_layout

_oops_atom_to_token_mean = cast(Callable[..., Tensor], oops_kernel("atom_to_token_mean"))
_oops_token_pair_to_atom_window_gather = cast(Callable[..., Tensor], oops_kernel("token_pair_to_atom_window_gather"))
_oops_token_to_atom_broadcast = cast(Callable[..., Tensor], oops_kernel("token_to_atom_broadcast"))

SUPPORTED_BACKENDS = ("oops", "eager")


def gather_atom_windows(tensor: Tensor | NestedTensor, window_info: LocalAtomWindowInfo) -> tuple[Tensor, Tensor]:
    r"""Gather the query and key windows of an atom-axis tensor.

    Args:
        tensor: Atom features ``[..., N_atom, C]`` or their packed NestedTensor.
        window_info: Partition of the atom axis shared by the query and key windows.

    Returns:
        Query and key tensors with trailing dimensions ``[num_query_atoms, C]``
        and ``[num_key_atoms, C]``. Packed inputs concatenate windows across samples.
    """
    values = window_info.values(tensor)
    if window_info.packed_layout is not None:
        return gather_packed_atom_windows(values, window_info.packed_layout)

    num_windows = window_info.attention_mask.shape[-3]
    num_query_atoms = window_info.num_query_atoms
    padding = num_windows * num_query_atoms - values.shape[-2]
    query = F.pad(values, (0, 0, 0, padding)).unflatten(-2, (num_windows, num_query_atoms))
    key = gather_key_windows(values, num_query_atoms, window_info.num_key_atoms, window_info.key_index)
    return query, key


def gather_key_windows(
    single: Tensor,
    num_query_atoms: int,
    num_key_atoms: int,
    key_index: Tensor | None = None,
) -> Tensor:
    r"""
    Gather each query window's overlapping key-atom neighbourhood from a flat ``(B, N, D)`` atom tensor.

    ``key_index`` carries the exact layout as atom indices with ``-1`` marking invalid
    slots. When omitted, the ordinary centred zero-padded layout is constructed.

    Args:
        single: ``[..., N_atom, C]`` atom features.
        num_query_atoms: Number of query atoms per local window.
        num_key_atoms: Number of key atoms gathered around each query window.
        key_index: Optional ``[..., N_window, num_key_atoms]`` atom indices.

    Returns:
        ``[..., N_window, num_key_atoms, C]`` key windows.
    """
    num_atoms = single.shape[-2]
    num_windows = (num_atoms + num_query_atoms - 1) // num_query_atoms
    if key_index is None:
        key_padding_left = (num_key_atoms - num_query_atoms) // 2
        key_padding_right = num_windows * num_query_atoms - num_atoms + key_padding_left
        padded = F.pad(single, (0, 0, key_padding_left, key_padding_right))
        return padded.unfold(-2, num_key_atoms, num_query_atoms).movedim(-1, -2)

    source_prefix = tuple(key_index.shape[:-2])
    target_prefix = tuple(single.shape[:-2])
    rank = max(len(source_prefix), len(target_prefix))
    padded_source = source_prefix + (1,) * (rank - len(source_prefix))
    padded_target = target_prefix + (1,) * (rank - len(target_prefix))
    prefix = tuple(torch.broadcast_shapes(padded_source, padded_target))
    key_index = key_index.reshape(*padded_source, *key_index.shape[-2:]).expand(*prefix, *key_index.shape[-2:])

    gather_index = key_index.clamp_min(0).unsqueeze(-1).expand(*key_index.shape, single.shape[-1])
    source = single.reshape(*padded_target, 1, num_atoms, single.shape[-1]).expand(
        *prefix, num_windows, num_atoms, single.shape[-1]
    )
    gathered = source.gather(-2, gather_index)
    valid = (key_index >= 0).unsqueeze(-1)
    if single.dtype == torch.bool:
        return gathered & valid
    return gathered * valid.to(dtype=single.dtype)


def check_window_sizes(num_query_atoms: int, num_key_atoms: int) -> None:
    r"""Check the widths of a centred atom window and its key neighbourhood."""
    if num_query_atoms <= 0 or num_key_atoms < num_query_atoms or num_query_atoms % 2 or num_key_atoms % 2:
        raise ValueError(
            "num_key_atoms and num_query_atoms must be even and positive, with num_key_atoms >= num_query_atoms"
        )


def centred_atom_windows(
    atom_mask: Tensor | NestedTensor,
    num_query_atoms: int,
    num_key_atoms: int,
    *,
    key_starts: Callable[[Tensor, Tensor], Tensor] | None = None,
) -> LocalAtomWindowInfo:
    r"""Partition an atom mask for local attention and routing."""
    if isinstance(atom_mask, NestedTensor):
        layout = packed_local_atom_layout(atom_mask, num_query_atoms, num_key_atoms, key_starts)
        return LocalAtomWindowInfo(
            layout.query_valid.unsqueeze(-1) & layout.key_valid.unsqueeze(-2), packed_layout=layout
        )
    atom_mask = atom_mask.bool()
    num_atoms = atom_mask.shape[-1]
    if num_atoms == 0:
        raise ValueError("local atom windows require every batch element to contain at least one atom")
    num_windows = (num_atoms + num_query_atoms - 1) // num_query_atoms
    query_valid = F.pad(atom_mask, (0, num_windows * num_query_atoms - num_atoms)).unflatten(
        -1, (num_windows, num_query_atoms)
    )
    key_valid = gather_key_windows(atom_mask.unsqueeze(-1), num_query_atoms, num_key_atoms)
    return LocalAtomWindowInfo(query_valid.unsqueeze(-1) & key_valid.squeeze(-1).unsqueeze(-2))


def expand_atom_prefix(tensor: Tensor | NestedTensor, prefix: tuple[int, ...]) -> Tensor:
    r"""Broadcast a dense ``[..., N_atom]`` tensor whose prefix leads ``prefix`` to ``(*prefix, N_atom)``."""
    if isinstance(tensor, NestedTensor):
        raise ValueError("dense local atom windows require dense reference_space_id and atom_mask tensors")
    missing = len(prefix) - (tensor.dim() - 1)
    if missing > 0:
        tensor = tensor.reshape(*tensor.shape[:-1], *((1,) * missing), tensor.shape[-1])
    return tensor.expand(*prefix, tensor.shape[-1])


def atom_to_token_mean(
    atom: Tensor | NestedTensor,
    atom_to_token: Tensor | NestedTensor,
    *,
    token_reference: Tensor | NestedTensor,
    atom_mask: Tensor | NestedTensor | None,
    backend: str,
) -> Tensor | NestedTensor:
    r"""
    Exact masked mean-pool of atom features onto tokens on the selected backend.

    Args:
        atom: ``[..., N_atom, C]`` atom features.
        atom_to_token: ``[..., N_atom]`` long token index for each atom.
        token_reference: Token-axis tensor whose ``N_token`` topology defines the
            output. Its values are not read.
        atom_mask: Optional ``[..., N_atom]`` weights for both sum and count. Zero excludes an atom.
        backend: Operator provider; see [ofoldx.functions.backend][].

    Returns:
        ``[..., N_token, C]`` token features; tokens without a valid atom are zero.

    Raises:
        ValueError: The index length differs from the atom count.
    """
    nested = isinstance(atom, NestedTensor)
    oops_layout = _oops_atom_layout(atom, atom_to_token) and all(
        isinstance(tensor, NestedTensor) == nested for tensor in (token_reference, atom_mask) if tensor is not None
    )
    resolved = resolve_tensor_backend(
        backend,
        tensors=(atom, atom_to_token, atom_mask),
        supported=("eager",) if backend == "auto" and not oops_layout else SUPPORTED_BACKENDS,
        public_default="eager",
        oops=_oops_atom_to_token_mean,
    )
    if resolved == "oops":
        try:
            if isinstance(atom, NestedTensor):
                if not isinstance(token_reference, NestedTensor):
                    raise ValueError("nested atom_to_token_mean requires a NestedTensor token_reference")
                return _oops_atom_to_token_mean(
                    atom,
                    atom_to_token,
                    token_reference=token_reference,
                    atom_mask=atom_mask,
                )
            if isinstance(token_reference, NestedTensor):
                raise ValueError("dense atom_to_token_mean requires a dense token_reference")
            mask = None if atom_mask is None else _broadcast_atom_axis(atom_mask, tuple(atom.shape[:-2]))
            return _oops_atom_to_token_mean(
                atom,
                atom_to_token,
                num_tokens=token_reference.shape[-2],
                atom_mask=mask,
            )
        except OOpsUnsupportedError:
            if backend != "auto":
                raise
    nested_reference = next(
        (value for value in (atom, atom_to_token, token_reference, atom_mask) if isinstance(value, NestedTensor)), None
    )
    if nested_reference is not None:
        outputs = [
            atom_to_token_mean(
                cast(Tensor, _sample_tensor(atom, sample, 2, nested_reference.batch_first)),
                cast(Tensor, _sample_tensor(atom_to_token, sample, 1, nested_reference.batch_first)),
                token_reference=cast(Tensor, _sample_tensor(token_reference, sample, 2, nested_reference.batch_first)),
                atom_mask=_sample_tensor(atom_mask, sample, 1, nested_reference.batch_first),
                backend="eager",
            )
            for sample in range(nested_reference.size(0 if nested_reference.batch_first else 1))
        ]
        prefix_axes: tuple[int, ...] = ()
        if isinstance(atom, NestedTensor):
            prefix_axes = tuple(axis for axis in atom.ragged_dims if axis < outputs[0].dim() - 2)
        if isinstance(token_reference, NestedTensor):
            extra_axes = outputs[0].dim() - (token_reference.dim() - 1)
            token_axes = tuple(axis + extra_axes for axis in token_reference.ragged_dims)
        else:
            token_axes = ()
        if prefix_axes or isinstance(token_reference, NestedTensor):
            return nested_like(
                nested_reference,
                outputs,
                ragged_dims=tuple(sorted({*prefix_axes, *token_axes})),
            )
        return torch.stack(outputs, dim=0 if nested_reference.batch_first else 1)
    num_tokens = token_reference.shape[-2]
    # scatter_add_ silently discards trailing source rows when the index is shorter.
    torch._check_value(atom_to_token.shape[-1] == atom.shape[-2], lambda: "atom_to_token must index every atom")
    index = _broadcast_atom_axis(atom_to_token, tuple(atom.shape[:-2]))
    if atom_mask is not None:
        atom_mask = _broadcast_atom_axis(atom_mask, tuple(atom.shape[:-2]))
    dtype = atom.dtype
    if atom.is_floating_point():
        dtype = torch.promote_types(dtype, torch.float32)
        if atom_mask is not None:
            dtype = torch.promote_types(dtype, atom_mask.dtype)
    values = atom.to(dtype)
    weights = values.new_ones(*index.shape, 1) if atom_mask is None else atom_mask.to(values.dtype).unsqueeze(-1)
    if atom_mask is not None:
        values = values.masked_fill((weights == 0) & ~torch.isfinite(values), 0) * weights
    scatter_index = index.unsqueeze(-1).expand(*index.shape, atom.shape[-1])
    out = values.new_zeros(*atom.shape[:-2], num_tokens, atom.shape[-1])
    out.scatter_add_(-2, scatter_index, values)

    denom = values.new_zeros(*atom.shape[:-2], num_tokens, 1)
    denom.scatter_add_(-2, index.unsqueeze(-1), weights)
    mean = out / torch.where(denom > 0, denom, torch.ones_like(denom))
    return mean.to(atom.dtype) if values.dtype != atom.dtype else mean


def token_to_atom_broadcast(token: Tensor, atom_to_token: Tensor, *, backend: str) -> Tensor:
    r"""
    Broadcast token features to atoms by gathering each atom's token row on the selected backend.

    Args:
        token: ``[..., N_token, C]`` token features.
        atom_to_token: ``[..., N_atom]`` long token index for each atom.
        backend: Operator provider; see [ofoldx.functions.backend][].

    Returns:
        ``[..., N_atom, C]`` atom features.
    """
    automatic = backend == "auto"
    resolved = resolve_tensor_backend(
        backend,
        tensors=(token, atom_to_token),
        supported=("eager",) if automatic and not _oops_atom_layout(token, atom_to_token) else SUPPORTED_BACKENDS,
        public_default="eager",
        oops=_oops_token_to_atom_broadcast,
    )
    if resolved == "oops":
        try:
            return _oops_token_to_atom_broadcast(token, atom_to_token)
        except OOpsUnsupportedError:
            if not automatic:
                raise
    reference = next((value for value in (token, atom_to_token) if isinstance(value, NestedTensor)), None)
    prefix_axes = (
        tuple(axis for axis in token.ragged_dims if axis < token.dim() - 3) if isinstance(token, NestedTensor) else ()
    )
    if reference is not None and (prefix_axes or not reference.batch_first):
        # A ragged group axis must expand the mapping to the local group count.
        batch_axis = 0 if reference.batch_first else 1
        outputs = [
            token_to_atom_broadcast(
                cast(Tensor, _sample_tensor(token, sample, 2, reference.batch_first)),
                cast(Tensor, _sample_tensor(atom_to_token, sample, 1, reference.batch_first)),
                backend="eager",
            )
            for sample in range(reference.size(batch_axis))
        ]
        atom_axes: tuple[int, ...] = ()
        if isinstance(atom_to_token, NestedTensor):
            extra_axes = outputs[0].dim() - atom_to_token.dim()
            atom_axes = tuple(axis + extra_axes for axis in atom_to_token.ragged_dims)
        if prefix_axes or isinstance(atom_to_token, NestedTensor):
            return nested_like(
                reference,
                outputs,
                ragged_dims=tuple(sorted({*prefix_axes, *atom_axes})),
            )
        return torch.stack(outputs, dim=batch_axis)
    # Gather the token row for every atom along the token axis.
    atom_to_token = _broadcast_atom_axis(atom_to_token, tuple(token.shape[:-2]))
    gather_idx = atom_to_token.unsqueeze(-1).expand(*((-1,) * atom_to_token.dim()), token.shape[-1])
    return token.gather(-2, gather_idx)


def token_pair_to_atom_window_gather(
    token_pair: Tensor | NestedTensor,
    atom_to_token: Tensor | NestedTensor,
    *,
    num_query_atoms: int,
    num_key_atoms: int,
    key_index: Tensor | NestedTensor | None = None,
    packed_layout: PackedLocalAtomLayout | None = None,
    backend: str = "auto",
) -> Tensor | NestedTensor:
    r"""
    Gather token-pair features into atom-local pair windows on the selected backend.

    Args:
        token_pair: ``[..., N_token, N_token, C]`` token-pair features.
        atom_to_token: ``[..., N_atom]`` long token indices. Shared 1-D or
            broadcasted maps are supported where compatible with the selected backend.
        num_query_atoms: Query atoms per window.
        num_key_atoms: Key atoms gathered around each query window.
        key_index: Optional ``[..., N_block, num_key_atoms]`` atom indices carrying an
            explicit row-specific key layout. ``-1`` marks invalid keys.
        packed_layout: Exact prepared packed query/key indices. When present, the
            indexed PyTorch composition consumes those choices directly.
        backend: Operator provider; see [ofoldx.functions.backend][].

    Returns:
        ``[..., N_blocks, num_query_atoms, num_key_atoms, C]`` local atom-pair features.
    """
    if packed_layout is not None:
        resolve_tensor_backend(
            backend, tensors=(token_pair, atom_to_token), supported=("eager",), public_default="eager"
        )
        if not isinstance(token_pair, NestedTensor) or not isinstance(atom_to_token, NestedTensor):
            raise ValueError("a prepared packed window layout requires nested pair and atom mappings")
        return _prepared_token_pair_windows(token_pair, atom_to_token, packed_layout)
    nested = isinstance(token_pair, NestedTensor)
    shared_mapping = (
        isinstance(atom_to_token, NestedTensor)
        or atom_to_token.dim() == 1
        or all(
            size == 1 or stride == 0
            for size, stride in zip(atom_to_token.shape[:-1], atom_to_token.stride()[:-1], strict=True)
        )
    )
    automatic = backend == "auto"
    oops_can_reconstruct = key_index is None and shared_mapping
    if automatic and (token_pair.dtype == torch.float64 or not _oops_atom_layout(token_pair, atom_to_token, pair=True)):
        oops_can_reconstruct = False
    resolved = resolve_tensor_backend(
        backend,
        tensors=(token_pair, atom_to_token, key_index),
        supported=SUPPORTED_BACKENDS if oops_can_reconstruct else ("eager",),
        public_default="eager",
        oops=_oops_token_pair_to_atom_window_gather,
    )
    if resolved == "oops":
        if nested and not isinstance(atom_to_token, NestedTensor):
            raise ValueError("nested token_pair_to_atom_window_gather requires a NestedTensor atom_to_token")
        try:
            return _oops_token_pair_to_atom_window_gather(
                token_pair,
                atom_to_token,
                num_query_atoms=num_query_atoms,
                num_key_atoms=num_key_atoms,
            )
        except OOpsUnsupportedError:
            if not automatic:
                raise
    nested_reference = next(
        (value for value in (token_pair, atom_to_token, key_index) if isinstance(value, NestedTensor)), None
    )
    if nested_reference is not None:
        outputs = [
            token_pair_to_atom_window_gather(
                cast(Tensor, _sample_tensor(token_pair, sample, 3, nested_reference.batch_first)),
                cast(Tensor, _sample_tensor(atom_to_token, sample, 1, nested_reference.batch_first)),
                num_query_atoms=num_query_atoms,
                num_key_atoms=num_key_atoms,
                backend="eager",
                key_index=_sample_tensor(key_index, sample, 2, nested_reference.batch_first),
            )
            for sample in range(nested_reference.size(0 if nested_reference.batch_first else 1))
        ]
        window_axis = outputs[0].dim() - 4
        prefix_axes = tuple(axis for axis in nested_reference.ragged_dims if axis < window_axis)
        return nested_like(nested_reference, outputs, ragged_dims=(*prefix_axes, window_axis))
    pair_prefix = tuple(token_pair.shape[:-3])
    atom_to_token = _broadcast_atom_axis(atom_to_token, pair_prefix)
    if atom_to_token.shape[-1] == 0:
        out_prefix = tuple(atom_to_token.shape[:-1])
        return (
            token_pair.sum(dim=(-3, -2))
            .reshape(*pair_prefix, *((1,) * (len(out_prefix) - len(pair_prefix))), 1, 1, 1, token_pair.shape[-1])
            .expand(*out_prefix, 0, num_query_atoms, num_key_atoms, token_pair.shape[-1])
        )
    query_indices, key_indices = _local_indices(atom_to_token, num_query_atoms, num_key_atoms, key_index)
    index_prefix = tuple(query_indices.shape[:-2])
    rank = max(len(pair_prefix), len(index_prefix))
    padded_pair = pair_prefix + (1,) * (rank - len(pair_prefix))
    padded_index = index_prefix + (1,) * (rank - len(index_prefix))
    prefix = tuple(torch.broadcast_shapes(padded_pair, padded_index))
    num_windows = query_indices.shape[-2]
    pair_size = token_pair.shape[-1]
    flat_token_pair = (
        token_pair.reshape(*padded_pair, *token_pair.shape[-3:])
        .expand(*prefix, *token_pair.shape[-3:])
        .reshape(-1, token_pair.shape[-3], token_pair.shape[-2], pair_size)
    )
    flat_query_indices = (
        query_indices.reshape(*padded_index, num_windows, num_query_atoms)
        .expand(*prefix, num_windows, num_query_atoms)
        .reshape(-1, num_windows, num_query_atoms)
    )
    flat_key_indices = (
        key_indices.reshape(*padded_index, num_windows, num_key_atoms)
        .expand(*prefix, num_windows, num_key_atoms)
        .reshape(-1, num_windows, num_key_atoms)
    )
    batch_index = torch.arange(flat_token_pair.shape[0], device=token_pair.device).view(-1, 1, 1, 1)
    row_index = flat_query_indices.unsqueeze(-1).expand(-1, -1, -1, num_key_atoms)
    column_index = flat_key_indices.unsqueeze(-2).expand(-1, -1, num_query_atoms, -1)
    gathered = flat_token_pair[batch_index, row_index, column_index]
    return gathered.reshape(*prefix, num_windows, num_query_atoms, num_key_atoms, pair_size)


def _oops_atom_layout(features: Tensor, mapping: Tensor, *, pair: bool = False) -> bool:
    r"""OOps nested mappings are shared across a static group prefix."""
    if not isinstance(features, NestedTensor):
        return not isinstance(mapping, NestedTensor)
    if not isinstance(mapping, NestedTensor) or mapping.dim() != 2:
        return False
    point = features.dim() - 3
    if pair:
        return all(axis in (point - 1, point) for axis in features.ragged_dims)
    return point in (0, 1) and features.ragged_dims in ((), (point,))


def _broadcast_atom_axis(tensor: Tensor, target_prefix: tuple[int, ...]) -> Tensor:
    r"""Broadcast a sample-independent atom axis across missing logical prefix dimensions."""
    source_prefix = tuple(tensor.shape[:-1])
    rank = max(len(source_prefix), len(target_prefix))
    padded_source = source_prefix + (1,) * (rank - len(source_prefix))
    padded_target = target_prefix + (1,) * (rank - len(target_prefix))
    prefix = tuple(torch.broadcast_shapes(padded_source, padded_target))
    return tensor.reshape(*padded_source, tensor.shape[-1]).expand(*prefix, tensor.shape[-1])


def _sample_tensor(
    value: Tensor | NestedTensor | None, sample: int, tail_dims: int, batch_first: bool
) -> Tensor | None:
    r"""Select one logical batch row, retaining shared tensors without a batch prefix."""
    if value is None:
        return None
    if isinstance(value, NestedTensor):
        return value.select(0 if value.batch_first else 1, sample)
    if value.dim() > tail_dims:
        batch_axis = 0 if batch_first else 1
        return value.select(batch_axis, 0 if value.shape[batch_axis] == 1 else sample)
    return value


def _prepared_token_pair_windows(
    token_pair: NestedTensor, atom_to_token: NestedTensor, layout: PackedLocalAtomLayout
) -> NestedTensor:
    r"""Gather the exact prepared windows from canonical packed token pairs."""
    if (
        token_pair.ragged_dims != (0, 1)
        or token_pair.packed_dim_order != (0, 1, 2)
        or atom_to_token.ragged_dims != (0,)
        or atom_to_token.packed_dim_order != (0,)
    ):
        raise ValueError("prepared pair windows require canonical (N,N,C) pairs and (A,) atom mappings")
    batch_size = token_pair.size(0 if token_pair.batch_first else 1)
    mapping_size = atom_to_token.size(0 if atom_to_token.batch_first else 1)
    if mapping_size != batch_size or layout.block_lengths.shape != (batch_size,):
        raise ValueError("prepared pair windows must share the pair and atom batch axis")
    device = token_pair.device
    sizes = token_pair.element_sizes().to(device=device)
    block_to_sample = torch.repeat_interleave(
        torch.arange(batch_size, device=device),
        layout.block_lengths.to(device=device),
        output_size=layout.query_atom_index.shape[0],
    )
    token_count = sizes[:, 0].index_select(0, block_to_sample)
    mapping = atom_to_token.values()
    queries = mapping.index_select(0, layout.query_atom_index.reshape(-1)).reshape(layout.query_atom_index.shape)
    keys = mapping.index_select(0, layout.key_atom_index.reshape(-1)).reshape(layout.key_atom_index.shape)
    queries = torch.where(layout.query_storage_valid, queries, 0)
    keys = torch.where(layout.key_valid, keys, 0)
    valid = (
        ((queries >= 0) & (queries < token_count[:, None])).all()
        & ((keys >= 0) & (keys < token_count[:, None])).all()
        & (sizes[:, 0] == sizes[:, 1]).all()
    )
    if torch.compiler.is_compiling():
        torch._assert_async(valid, "prepared window token indices must address their square pair sample")
    elif not bool(valid):
        raise ValueError("prepared window token indices must address their square pair sample")
    starts = token_pair.packed_offsets(device=device, dtype=torch.long)[:-1].index_select(0, block_to_sample)
    indices = starts[:, None, None] + queries[:, :, None] * token_count[:, None, None] + keys[:, None, :]
    values = token_pair.values().index_select(0, indices.reshape(-1)).reshape(*indices.shape, token_pair.shape[-1])
    return atom_to_token.packed_with_lengths(values, layout.block_lengths)


def _local_indices(
    atom_to_token: Tensor,
    num_query_atoms: int,
    num_key_atoms: int,
    key_index: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    r"""
    Build the per-window query/key token indices for the atom-local pair windows.

    Splits the atoms into ``ceil(N_atom / num_query_atoms)`` blocks and, for each block, records the token
    index of every query atom and of the ``num_key_atoms`` atoms in the key window.
    ``key_index`` supplies the exact atom indices used by geometry and attention;
    otherwise the fixed centred layout is constructed.

    Args:
        atom_to_token: ``[..., N_atom]`` long token indices.
        num_query_atoms: Query atoms per window.
        num_key_atoms: Key atoms gathered around each query window.
        key_index: Optional ``[..., N_block, num_key_atoms]`` atom indices. ``-1`` marks
            invalid keys.

    Returns:
        A ``(query_indices, key_indices)`` pair of shapes ``[N_blocks, num_query_atoms]`` and
            ``[N_blocks, num_key_atoms]`` holding token indices into the pair axes.
    """
    num_atoms = atom_to_token.shape[-1]
    num_windows = math.ceil(num_atoms / num_query_atoms)
    q_pad = num_windows * num_query_atoms - num_atoms
    pad_left = (num_key_atoms - num_query_atoms) // 2
    query_indices = F.pad(atom_to_token, (0, q_pad), value=0).reshape(
        *atom_to_token.shape[:-1], num_windows, num_query_atoms
    )
    if key_index is not None:
        source_prefix = tuple(key_index.shape[:-2])
        target_prefix = tuple(atom_to_token.shape[:-1])
        rank = max(len(source_prefix), len(target_prefix))
        padded_source = source_prefix + (1,) * (rank - len(source_prefix))
        padded_target = target_prefix + (1,) * (rank - len(target_prefix))
        prefix = tuple(torch.broadcast_shapes(padded_source, padded_target))
        query_indices = query_indices.reshape(*padded_target, num_windows, num_query_atoms).expand(
            *prefix, num_windows, num_query_atoms
        )
        key_index = key_index.reshape(*padded_source, num_windows, num_key_atoms).expand(
            *prefix, num_windows, num_key_atoms
        )
        key_indices = (
            atom_to_token.reshape(*padded_target, 1, num_atoms)
            .expand(*prefix, num_windows, num_atoms)
            .gather(-1, key_index.clamp_min(0))
        )
        key_indices = torch.where(key_index >= 0, key_indices, 0)
        return query_indices, key_indices
    pad_right = int((num_windows - 1 / 2) * num_query_atoms + num_key_atoms / 2 - num_atoms + 1 / 2)
    key_indices = F.pad(atom_to_token, (pad_left, pad_right), value=0).unfold(-1, num_key_atoms, num_query_atoms)
    return query_indices, key_indices
