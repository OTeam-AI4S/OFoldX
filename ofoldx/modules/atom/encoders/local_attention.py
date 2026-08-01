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

r"""Local atom attention over windowed atom sets."""

from __future__ import annotations

from math import prod

import torch.nn.functional as F
from danling.tensors import NestedTensor
from torch import Tensor, nn

from ....data.atom import LocalAtomWindowInfo
from ....functions.atom.encoders import insert_prefix_axes
from ....functions.atom.nested import gather_packed_atom_windows, gather_packed_window_keys
from ....functions.atom.window import gather_key_windows
from ...transformer import ConditionedTransformerEncoder
from ._types import AtomTransformerBlock


class LocalAtomAttention(nn.Module):
    r"""
    Run a conditioned Transformer encoder over local atom windows under a packed per-block pair bias.

    Flattens arbitrary leading (batch[, sample]) axes into one batch axis, splits the atom axis into the
    query windows of ``window_info``, attends every window to its key neighbourhood, and restores the
    atom axis. ``packed_bias`` stores every block's heads on its last axis.

    Args:
        num_blocks: Number of Transformer-encoder blocks.
        num_attention_heads: Attention heads per block.
        hidden_size: Width of the atom hidden state.
        conditioning_size: Width of the per-atom conditioning.
        block: Block class of every block.
        backend: Backend selector forwarded to every block.

    Examples:
        >>> import torch
        >>> from ofoldx.modules.atom import LocalAtomAttention, LocalAtomWindowing
        >>> from ofoldx.modules.transformer import ConditionedTransformerEncoderBlock
        >>> attention = LocalAtomAttention(2, 2, 8, 8, block=ConditionedTransformerEncoderBlock)
        >>> atom_mask = torch.ones(1, 10, dtype=torch.bool)
        >>> window_info = LocalAtomWindowing(4, 8).window_info(atom_mask)
        >>> hidden = torch.randn(1, 10, 8)
        >>> attention(hidden, hidden, torch.randn(1, 3, 4, 8, 4), atom_mask, window_info).shape
        torch.Size([1, 10, 8])
    """

    def __init__(
        self,
        num_blocks: int = 3,
        num_attention_heads: int = 4,
        hidden_size: int = 128,
        conditioning_size: int = 128,
        *,
        block: AtomTransformerBlock,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.transformer = ConditionedTransformerEncoder(
            num_blocks=num_blocks,
            num_attention_heads=num_attention_heads,
            hidden_size=hidden_size,
            conditioning_size=conditioning_size,
            block=block,
            backend=backend,
        )

    def forward(
        self,
        atom_hidden: Tensor | NestedTensor,
        conditioning: Tensor | NestedTensor,
        packed_bias: Tensor | NestedTensor,
        atom_mask: Tensor | NestedTensor,
        window_info: LocalAtomWindowInfo,
    ) -> Tensor | NestedTensor:
        r"""
        Apply local-window atom attention.

        Args:
            atom_hidden: `[..., N_atom, hidden_size]` atom query states.
            conditioning: `[..., N_atom, conditioning_size]` per-atom conditioning.
            packed_bias: Local pair bias `[..., N_window, Q, K, num_blocks * num_attention_heads]`.
            atom_mask: `[..., N_atom]` valid-atom mask; invalid atoms are no keys.
            window_info: The local window partition of the atom axis.

        Returns:
            Updated atom hidden states of shape `[..., N_atom, hidden_size]`.
        """
        layout = window_info.packed_layout
        if isinstance(atom_hidden, NestedTensor):
            if not isinstance(conditioning, NestedTensor) or not isinstance(packed_bias, NestedTensor):
                raise ValueError("packed atom attention requires NestedTensor hidden, conditioning, and bias")
            if not isinstance(atom_mask, NestedTensor):
                raise ValueError("packed atom attention requires a NestedTensor atom_mask")
            if layout is None:
                raise ValueError("packed atom attention requires a packed window partition")

            atom_values = atom_hidden.values()
            bias_values = packed_bias.values()
            sampled = atom_values.dim() == 3

            def to_query_windows(values: Tensor, operand: str) -> Tensor:
                windows = gather_packed_atom_windows(values, layout)[0]
                if values.dim() == 2:
                    return windows.unsqueeze(1)
                if values.dim() == 3:
                    return windows.movedim(2, 1)
                raise ValueError(f"packed atom attention {operand} must have shape (A_i, C) or (S, A_i, C)")

            query = to_query_windows(atom_values, "hidden")
            conditioning_query = to_query_windows(conditioning.values(), "conditioning")
            # OOps gives rank-4 head-major QKV the mathematical meaning
            # ``(sample, head, token, channel)``. Local atom windows are
            # independent execution batches, not samples sharing one bias, so
            # retain an explicit unit sample axis instead of letting the dynamic
            # block count become the bias-sharing axis.
            if bias_values.dim() == 4:
                bias = bias_values.unsqueeze(1)
            elif bias_values.dim() == 5:
                bias = bias_values
            else:
                raise ValueError("packed atom attention bias must be shared or sample-specific")
            mask = gather_packed_atom_windows(atom_mask.values().bool().unsqueeze(-1), layout)[0].squeeze(-1)
            mask = mask.unsqueeze(1) if mask.dim() == 2 else mask.movedim(2, 1)

            def to_packed_keys_windowed(hidden: Tensor) -> Tensor:
                hidden = hidden.movedim(1, 2)
                return gather_packed_window_keys(hidden, layout).movedim(2, 1)

            output = self.transformer(query, conditioning_query, bias, mask, to_packed_keys_windowed)
            output_values = output.movedim(1, 2).flatten(0, 1).index_select(0, layout.atom_window_index)
            if not sampled:
                output_values = output_values.squeeze(1)
            return atom_hidden.packed_with_static_tail(output_values)
        if (
            isinstance(conditioning, NestedTensor)
            or isinstance(packed_bias, NestedTensor)
            or isinstance(atom_mask, NestedTensor)
        ):
            raise ValueError("dense atom attention requires dense conditioning, bias, and atom_mask tensors")
        if layout is not None:
            raise ValueError("dense atom attention requires a dense window partition")

        num_query_atoms = window_info.num_query_atoms
        num_key_atoms = window_info.num_key_atoms
        prefix = tuple(atom_hidden.shape[:-2])
        batch_prefix = prefix[:-1] if len(prefix) > 1 else prefix
        sample_axis = len(batch_prefix)
        num_atoms = atom_hidden.shape[-2]
        padding = (-num_atoms) % num_query_atoms
        padded_atoms = num_atoms + padding
        num_windows = padded_atoms // num_query_atoms
        window_groups = prod(batch_prefix) * num_windows

        def window_major(values: Tensor, window_ndim: int) -> Tensor:
            # Keep shared operands at one sample when combining batch and window.
            values = insert_prefix_axes(values, values.dim() - window_ndim, sample_axis + 1)
            samples, windows, *tail = values.shape[sample_axis:]
            values = values.expand(*batch_prefix, samples, windows, *tail)
            return values.transpose(sample_axis, sample_axis + 1).reshape(window_groups, samples, *tail)

        def restore_atoms(values: Tensor) -> Tensor:
            values = values.unflatten(0, (*batch_prefix, num_windows)).transpose(sample_axis, sample_axis + 1)
            return values.reshape(*prefix, padded_atoms, values.shape[-1])

        mask = insert_prefix_axes(atom_mask.bool(), atom_mask.dim() - 1, len(prefix)).expand(*prefix, num_atoms)
        if padding:
            atom_hidden = F.pad(atom_hidden, (0, 0, 0, padding))
            conditioning = F.pad(conditioning, (0, 0, 0, padding))
            mask = F.pad(mask, (0, padding))
        query = window_major(atom_hidden.unflatten(-2, (num_windows, num_query_atoms)), 3)
        conditioning = window_major(conditioning.unflatten(-2, (num_windows, num_query_atoms)), 3)
        mask = window_major(mask.unflatten(-1, (num_windows, num_query_atoms)), 2)
        bias = window_major(packed_bias, 4)

        def to_keys_windowed(hidden: Tensor) -> Tensor:
            keys = gather_key_windows(restore_atoms(hidden), num_query_atoms, num_key_atoms, window_info.key_index)
            return window_major(keys, 3)

        output = self.transformer(query, conditioning, bias, mask, to_keys_windowed)
        return restore_atoms(output)[..., :num_atoms, :]
