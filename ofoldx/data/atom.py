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


r"""Local atom-window layouts and reference geometry."""

from __future__ import annotations

from dataclasses import dataclass

from danling.tensors import NestedTensor
from torch import Tensor


@dataclass(eq=False)
class PackedLocalAtomLayout:
    r"""
    Device indices and CPU lengths for one packed local-window partition.

    Attributes:
        block_lengths: CPU ``(B,)`` number of query windows of each sample.
        valid_extent: ``(B,)`` exclusive extent of each sample's valid atoms.
        query_atom_index: ``(sum blocks, Q)`` packed atom index of every query slot.
        query_storage_valid: ``(sum blocks, Q)`` whether a query slot holds a stored atom.
        query_valid: ``(sum blocks, Q)`` whether a query slot holds a valid atom.
        key_atom_index: ``(sum blocks, K)`` packed atom index of every key slot.
        key_window_index: ``(sum blocks, K)`` index of every key slot into the flattened query windows.
        key_valid: ``(sum blocks, K)`` whether a key slot holds a valid atom.
        atom_window_index: ``(sum A,)`` flattened query-window slot of every packed atom.
    """

    block_lengths: Tensor
    valid_extent: Tensor
    query_atom_index: Tensor
    query_storage_valid: Tensor
    query_valid: Tensor
    key_atom_index: Tensor
    key_window_index: Tensor
    key_valid: Tensor
    atom_window_index: Tensor


@dataclass(eq=False)
class LocalAtomWindowInfo:
    r"""
    One local-window partition of an atom axis, shared by every gather over that axis.

    Attributes:
        attention_mask: `[..., N_window, num_query_atoms, num_key_atoms]` boolean mask; ``True``
            where the query and key slot of a window both hold a valid atom.
        key_index: Optional `[..., N_window, num_key_atoms]` row-specific atom indices of a dense
            layout; ``-1`` marks an invalid key and ``None`` selects the centred layout.
        valid_extent: Optional ``(B,)`` exclusive valid-atom extent of every sample of a packed clamped
            layout; ``None`` for the centred layout.
        packed_layout: Index metadata of a packed NestedTensor partition.
    """

    attention_mask: Tensor
    key_index: Tensor | None = None
    valid_extent: Tensor | None = None
    packed_layout: PackedLocalAtomLayout | None = None

    @property
    def num_query_atoms(self) -> int:
        r"""Query atoms per window."""
        return self.attention_mask.shape[-2]

    @property
    def num_key_atoms(self) -> int:
        r"""Key atoms gathered around each query window."""
        return self.attention_mask.shape[-1]

    def values(self, tensor: Tensor | NestedTensor) -> Tensor:
        r"""Return local-window values from their dense or packed carrier."""
        if self.packed_layout is None:
            if isinstance(tensor, NestedTensor):
                raise ValueError("dense local atom windows require dense values")
            return tensor
        if not isinstance(tensor, NestedTensor):
            raise ValueError("packed local atom windows require packed values")
        return tensor.values()

    def pack_like(self, reference: Tensor | NestedTensor, values: Tensor) -> Tensor | NestedTensor:
        r"""Wrap local-window values with the packed batch topology of ``reference`` when needed."""
        if self.packed_layout is None:
            if isinstance(reference, NestedTensor):
                raise ValueError("dense local atom windows require a dense reference")
            return values
        if not isinstance(reference, NestedTensor):
            raise ValueError("packed local atom windows require a packed reference")
        return reference.packed_with_lengths(values, self.packed_layout.block_lengths)


@dataclass(eq=False)
class LocalAtomGeometry:
    r"""
    Windowed reference geometry of the local atom pairs.

    Attributes:
        distance_vectors: `[..., N_window, num_query_atoms, num_key_atoms, 3]`
            query-minus-key reference displacements.
        distance_mask: `[..., N_window, num_query_atoms, num_key_atoms, 1]` mask that is one where
            both atoms are valid, have available reference positions, and share a reference space.
        window_info: The local window partition of the atom axis.
    """

    distance_vectors: Tensor
    distance_mask: Tensor
    window_info: LocalAtomWindowInfo
