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

import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from torch import Tensor, nn

from ...data.atom import LocalAtomGeometry, LocalAtomWindowInfo
from ...functions.atom.coordinates import project_coordinates
from ...functions.atom.window import (
    centred_atom_windows,
    check_window_sizes,
    expand_atom_prefix,
    gather_atom_windows,
)


class LocalAtomWindowing(nn.Module):
    r"""
    Partition an atom axis into non-overlapping query windows and centred overlapping key neighbourhoods.

    The layout that makes atom attention local: query atoms are chunked into fixed windows while
    each window's key neighbourhood reaches ``(num_key_atoms - num_query_atoms) / 2`` atoms to either
    side of it, so neighbouring windows overlap. Slots outside the atom axis are padding. Calling the
    module windows the reference geometry once; the returned window partition then serves every
    other gather over the same atoms.

    Args:
        num_query_atoms: Number of query atoms per local window.
        num_key_atoms: Number of key atoms gathered around each query window.

    Raises:
        ValueError: If window sizes are nonpositive or odd, or ``num_key_atoms < num_query_atoms``.

    Examples:
        >>> import torch
        >>> from ofoldx.modules.atom import LocalAtomWindowing
        >>> geometry = LocalAtomWindowing(4, 8)(
        ...     torch.randn(1, 10, 3), torch.zeros(1, 10, dtype=torch.long), torch.ones(1, 10, dtype=torch.bool)
        ... )
        >>> geometry.distance_vectors.shape, geometry.window_info.key_index is None
        (torch.Size([1, 3, 4, 8, 3]), True)
    """

    def __init__(self, num_query_atoms: int = 32, num_key_atoms: int = 128) -> None:
        super().__init__()
        check_window_sizes(num_query_atoms, num_key_atoms)
        self.num_query_atoms = num_query_atoms
        self.num_key_atoms = num_key_atoms

    def forward(
        self,
        reference_positions: Tensor | NestedTensor,
        reference_space_id: Tensor | NestedTensor,
        atom_mask: Tensor | NestedTensor,
        reference_mask: Tensor | NestedTensor | None = None,
    ) -> LocalAtomGeometry:
        r"""
        Window the reference geometry of the local atom pairs.

        Args:
            reference_positions: ``[..., N_atom, 3]`` reference coordinates.
            reference_space_id: ``[..., N_atom]`` reference-space ids; atoms pair geometrically only
                within one space. A shorter dense prefix broadcasts over the coordinates' trailing
                prefix axes.
            atom_mask: ``[..., N_atom]`` valid-atom mask, broadcast like ``reference_space_id``.
            reference_mask: Optional reference-position availability, broadcast like ``atom_mask``.
                Atom existence still defines the windows and attention; omitted means all references available.

        Returns:
            The windowed geometry and its window partition.
        """
        if not isinstance(reference_positions, NestedTensor):
            prefix = tuple(reference_positions.shape[:-2])
            reference_space_id = expand_atom_prefix(reference_space_id, prefix)
            atom_mask = expand_atom_prefix(atom_mask, prefix)
            if reference_mask is not None:
                reference_mask = expand_atom_prefix(reference_mask, prefix)
        info = self.window_info(atom_mask)
        available = atom_mask.bool()
        if reference_mask is not None:
            available = available & reference_mask.bool()
        reference_positions = project_coordinates(reference_positions, available)
        position_query, position_key = gather_atom_windows(reference_positions, info)
        space_query, space_key = gather_atom_windows(reference_space_id.unsqueeze(-1), info)
        distance_vectors = position_query.unsqueeze(-2) - position_key.unsqueeze(-3)
        same_space = space_query.unsqueeze(-2) == space_key.unsqueeze(-3)
        distance_mask = same_space & info.attention_mask.unsqueeze(-1)
        if reference_mask is not None:
            available_query, available_key = gather_atom_windows(available.unsqueeze(-1), info)
            distance_mask = distance_mask & available_query.unsqueeze(-2) & available_key.unsqueeze(-3)
        distance_vectors = distance_vectors.masked_fill(~distance_mask, 0)
        return LocalAtomGeometry(distance_vectors, distance_mask.to(distance_vectors.dtype), info)

    def window_info(self, atom_mask: Tensor | NestedTensor) -> LocalAtomWindowInfo:
        r"""
        Partition the atom axis of ``atom_mask`` into local windows.

        The dense centred layout is the implicit zero-padded unfold, so it carries no key indices.

        Args:
            atom_mask: ``[..., N_atom]`` valid-atom mask, or its packed NestedTensor.

        Returns:
            The window partition; masked and out-of-range slots are invalid.
        """
        return centred_atom_windows(atom_mask, self.num_query_atoms, self.num_key_atoms, key_starts=self.key_starts)

    def key_starts(self, centred: Tensor, valid_extent: Tensor) -> Tensor:
        r"""
        Return the start of each key neighbourhood: the centred layout keeps the centred starts.

        Args:
            centred: Centred key starts of the query windows.
            valid_extent: Exclusive valid-atom extent of each window's row, broadcastable to ``centred``.

        Returns:
            Key starts with the shape of ``centred``.
        """
        return centred


class ClampedLocalAtomWindowing(LocalAtomWindowing):
    r"""
    Local atom windows whose key neighbourhoods are shifted inward to hold only valid atoms.

    Each centred key start is clamped into ``[0, max(V - num_key_atoms, 0)]`` for the row's exclusive
    valid-atom extent ``V``, the AlphaFold 3 layout: a row with at least ``num_key_atoms`` valid atoms
    keeps every key neighbourhood inside them, and a shorter row starts every neighbourhood at zero,
    so each one holds all of the row's valid atoms. Dense rows carry explicit key indices; packed
    rows carry their valid extents describing the same clamped layout.

    Args:
        num_query_atoms: Number of query atoms per local window.
        num_key_atoms: Number of key atoms gathered around each query window.

    Examples:
        >>> import torch
        >>> from ofoldx.modules.atom import ClampedLocalAtomWindowing
        >>> info = ClampedLocalAtomWindowing(4, 8).window_info(torch.arange(12) < 10)
        >>> info.key_index
        tensor([[0, 1, 2, 3, 4, 5, 6, 7],
                [2, 3, 4, 5, 6, 7, 8, 9],
                [2, 3, 4, 5, 6, 7, 8, 9]])
    """

    def window_info(self, atom_mask: Tensor | NestedTensor) -> LocalAtomWindowInfo:
        if isinstance(atom_mask, NestedTensor):
            info = super().window_info(atom_mask)
            layout = info.packed_layout
            assert layout is not None
            return LocalAtomWindowInfo(info.attention_mask, valid_extent=layout.valid_extent, packed_layout=layout)
        atom_mask = atom_mask.bool()
        num_atoms = atom_mask.shape[-1]
        if num_atoms == 0:
            raise ValueError("local atom windows require every batch element to contain at least one atom")
        num_windows = (num_atoms + self.num_query_atoms - 1) // self.num_query_atoms
        device = atom_mask.device
        atom_index = torch.arange(num_atoms, device=device)
        valid_extent = torch.where(atom_mask, atom_index + 1, 0).amax(dim=-1)
        centred = torch.arange(num_windows, device=device) * self.num_query_atoms
        starts = self.key_starts(centred - (self.num_key_atoms - self.num_query_atoms) // 2, valid_extent.unsqueeze(-1))
        key_index = starts.unsqueeze(-1) + torch.arange(self.num_key_atoms, device=device)
        in_range = (key_index >= 0) & (key_index < num_atoms)
        safe_index = key_index.clamp(0, num_atoms - 1)
        key_valid = in_range & torch.take_along_dim(atom_mask.unsqueeze(-2), safe_index, dim=-1)
        query_valid = F.pad(atom_mask, (0, num_windows * self.num_query_atoms - num_atoms)).reshape(
            *atom_mask.shape[:-1],
            num_windows,
            self.num_query_atoms,
        )
        return LocalAtomWindowInfo(
            query_valid.unsqueeze(-1) & key_valid.unsqueeze(-2),
            key_index=torch.where(key_valid, safe_index, -1),
        )

    def key_starts(self, centred: Tensor, valid_extent: Tensor) -> Tensor:
        r"""
        Clamp each centred key start into ``[0, max(valid_extent - num_key_atoms, 0)]``.

        Args:
            centred: Centred key starts of the query windows.
            valid_extent: Exclusive valid-atom extent of each window's row, broadcastable to ``centred``.

        Returns:
            Key starts with the broadcast shape of ``centred`` and ``valid_extent``.
        """
        return torch.minimum(centred.clamp_min(0), (valid_extent - self.num_key_atoms).clamp_min(0))
