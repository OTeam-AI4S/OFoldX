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

r"""Atom conditioning and pair encoders."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from torch import Tensor, nn

from ....data.atom import LocalAtomGeometry, LocalAtomWindowInfo
from ....functions.atom.coordinates import project_coordinates
from ....functions.atom.encoders import insert_prefix_axes
from ....functions.atom.window import gather_atom_windows
from ...feedforward import FeedForward
from ...normalization import LayerNorm
from ..transfer import TokenPairToLocalAtomPairBroadcast, TokenToAtomBroadcast


class AtomConditioner(nn.Module):
    r"""
    Build per-atom conditioning states from reference position, charge, and feature inputs.

    Projects each reference input to the atom hidden width and sums them, giving the shared per-atom
    conditioning consumed by the atom-pair encoder and atom self-attention. Formal charges are squashed
    with ``arcsinh`` before their projection.

    Args:
        atom_feature_size: Width of the raw reference atom-feature vector.
        atom_hidden_size: Width of the produced conditioning channel.
    """

    def __init__(self, atom_feature_size: int = 385, atom_hidden_size: int = 128) -> None:
        super().__init__()
        self.reference_position_projection = nn.Linear(3, atom_hidden_size, bias=False)
        self.reference_charge_projection = nn.Linear(1, atom_hidden_size, bias=False)
        self.atom_feature_projection = nn.Linear(atom_feature_size, atom_hidden_size, bias=False)

    def forward(
        self,
        atom_features: Tensor,
        *,
        reference_positions: Tensor,
        reference_charges: Tensor,
        reference_mask: Tensor,
    ) -> Tensor:
        r"""
        Sum projections of reference position, charge, and atom features into per-atom conditioning.

        The position projection retains its weight dtype under autocast. Masked atoms contribute zero.

        Args:
            atom_features: `[..., N_atom, atom_feature_size]` raw reference atom features.
            reference_positions: `[..., N_atom, 3]` reference coordinates.
            reference_charges: `[..., N_atom, 1]` reference formal charges.
            reference_mask: `[..., N_atom]` validity mask; absent atoms are zeroed.

        Returns:
            Per-atom conditioning of shape `[..., N_atom, atom_hidden_size]`.
        """
        absent = ~reference_mask.bool().unsqueeze(-1)
        reference_positions = project_coordinates(reference_positions, reference_mask.to(torch.bool))
        reference_charges = reference_charges.masked_fill(absent, 0)
        atom_features = atom_features.masked_fill(absent, 0)
        dtype = self.reference_position_projection.weight.dtype
        with torch.autocast(device_type=reference_positions.device.type, enabled=False):
            conditioning = self.reference_position_projection(reference_positions.to(dtype=dtype))
        conditioning = conditioning + self.reference_charge_projection(torch.arcsinh(reference_charges).to(dtype=dtype))
        conditioning = conditioning + self.atom_feature_projection(atom_features.to(dtype=dtype))
        if isinstance(conditioning, NestedTensor):
            if not isinstance(reference_mask, NestedTensor):
                raise ValueError("packed atom conditioning requires a NestedTensor reference_mask")
            mask_values = (
                reference_mask.values()
                .unsqueeze(-1)
                .to(
                    device=conditioning.device,
                    dtype=conditioning.dtype,
                )
            )
            return conditioning.packed_with_static_tail(conditioning.values() * mask_values)
        if isinstance(reference_mask, NestedTensor):
            raise ValueError("dense atom conditioning requires a dense reference_mask")
        return conditioning * reference_mask.reshape(*conditioning.shape[:-1], 1).to(
            device=conditioning.device,
            dtype=conditioning.dtype,
        )


class AtomPairEncoder(nn.Module):
    r"""
    Encode the local atom pairs from their reference geometry and the per-atom states.

    Each pair encodes its query-minus-key reference displacement, the reciprocal of one plus its squared
    length, and its validity (both atoms valid and in one reference space), together with the ReLU'd
    states of both atoms and an optional pair input, followed by a residual feed-forward. The pair
    states keep the packed batch topology of the atom states.

    Args:
        atom_hidden_size: Width of the per-atom states.
        atom_pair_hidden_size: Width of the encoded atom-pair states.

    Examples:
        >>> import torch
        >>> from ofoldx.modules.atom import AtomPairEncoder, LocalAtomWindowing
        >>> geometry = LocalAtomWindowing(4, 8)(
        ...     torch.randn(1, 10, 3), torch.zeros(1, 10, dtype=torch.long), torch.ones(1, 10, dtype=torch.bool)
        ... )
        >>> AtomPairEncoder(6, 5)(torch.randn(1, 10, 6), geometry).shape
        torch.Size([1, 3, 4, 8, 5])
    """

    def __init__(self, atom_hidden_size: int = 128, atom_pair_hidden_size: int = 16) -> None:
        super().__init__()
        self.distance_vector_projection = nn.Linear(3, atom_pair_hidden_size, bias=False)
        self.inverse_distance_projection = nn.Linear(1, atom_pair_hidden_size, bias=False)
        self.distance_mask_projection = nn.Linear(1, atom_pair_hidden_size, bias=False)
        self.left_atom_projection = nn.Linear(atom_hidden_size, atom_pair_hidden_size, bias=False)
        self.right_atom_projection = nn.Linear(atom_hidden_size, atom_pair_hidden_size, bias=False)
        self.feed_forward = FeedForward(
            atom_pair_hidden_size,
            atom_pair_hidden_size,
            num_hidden_layers=2,
            bias=False,
            activation="relu",
        )

    def forward(
        self,
        atom_states: Tensor | NestedTensor,
        geometry: LocalAtomGeometry,
        pair: Tensor | NestedTensor | None = None,
    ) -> Tensor | NestedTensor:
        r"""
        Encode the local atom pairs of ``geometry``.

        Leading axes the states, geometry, and pair input do not share follow their shared prefix and
        broadcast. The offset projection retains its weight dtype under autocast.

        Args:
            atom_states: `[..., N_atom, atom_hidden_size]` per-atom states.
            geometry: The windowed reference geometry of the atom axis.
            pair: Optional `[..., N_window, num_query_atoms, num_key_atoms, atom_pair_hidden_size]` pair input.

        Returns:
            Local pair states `[..., N_window, num_query_atoms, num_key_atoms, atom_pair_hidden_size]`.
        """
        info = geometry.window_info
        query, key = gather_atom_windows(atom_states, info)
        distance_vectors = geometry.distance_vectors
        valid = geometry.distance_mask
        prefix_ndim = max(query.dim() - 3, distance_vectors.dim() - 4)
        distance_vectors = insert_prefix_axes(distance_vectors, distance_vectors.dim() - 4, prefix_ndim)
        valid = insert_prefix_axes(valid, valid.dim() - 4, prefix_ndim)
        query = insert_prefix_axes(query, query.dim() - 3, prefix_ndim)
        key = insert_prefix_axes(key, key.dim() - 3, prefix_ndim)

        inverse_distance = 1 / (1 + (distance_vectors * distance_vectors).sum(dim=-1, keepdim=True))
        dtype = self.distance_vector_projection.weight.dtype
        valid_float = valid.to(dtype=dtype)
        with torch.autocast(device_type=distance_vectors.device.type, enabled=False):
            state = self.distance_vector_projection(distance_vectors.to(dtype=dtype)) * valid_float
        state = state + self.inverse_distance_projection(inverse_distance.to(dtype=dtype)) * valid_float
        state = state + self.distance_mask_projection(valid_float)
        state = (
            state
            + self.left_atom_projection(F.relu(query).unsqueeze(-2))
            + self.right_atom_projection(F.relu(key).unsqueeze(-3))
        )
        if pair is not None:
            pair_values = info.values(pair)
            pair_prefix_ndim = pair_values.dim() - 4
            target_ndim = max(prefix_ndim, pair_prefix_ndim)
            state = insert_prefix_axes(state, prefix_ndim, target_ndim)
            state = state + insert_prefix_axes(pair_values, pair_prefix_ndim, target_ndim)
        state = state + self.feed_forward(F.relu(state))
        return info.pack_like(atom_states, state)


class TrunkToAtomConditioning(nn.Module):
    r"""
    Condition per-atom states and local atom pairs on the trunk single and pair representations.

    Each atom adds the normalized, projected single state of its token; each local atom pair takes the
    normalized, projected pair state of its two atoms' tokens.

    Args:
        single_size: Width of the trunk single representation.
        pair_size: Width of the trunk pair representation.
        atom_hidden_size: Width of the per-atom states.
        atom_pair_hidden_size: Width of the local atom-pair states.
        bias: Whether the two layer normalizations have a learnable bias.
        backend: Backend selector forwarded to the normalizations and the token-to-atom transfers.

    Examples:
        >>> import torch
        >>> from ofoldx.modules.atom import LocalAtomWindowing, TrunkToAtomConditioning
        >>> window_info = LocalAtomWindowing(4, 8).window_info(torch.ones(1, 10, dtype=torch.bool))
        >>> conditioning, pair = TrunkToAtomConditioning(5, 3, 8, 4)(
        ...     torch.randn(1, 10, 8),
        ...     torch.randn(1, 5, 5),
        ...     torch.randn(1, 5, 5, 3),
        ...     torch.arange(10).div(2, rounding_mode="floor").unsqueeze(0),
        ...     window_info,
        ... )
        >>> conditioning.shape, pair.shape
        (torch.Size([1, 10, 8]), torch.Size([1, 3, 4, 8, 4]))
    """

    def __init__(
        self,
        single_size: int = 384,
        pair_size: int = 128,
        atom_hidden_size: int = 128,
        atom_pair_hidden_size: int = 16,
        *,
        bias: bool = True,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.single_norm = LayerNorm(single_size, bias=bias, backend=backend)
        self.single_projection = nn.Linear(single_size, atom_hidden_size, bias=False)
        self.token_to_atom_broadcast = TokenToAtomBroadcast(backend=backend)
        self.pair_norm = LayerNorm(pair_size, bias=bias, backend=backend)
        self.pair_projection = nn.Linear(pair_size, atom_pair_hidden_size, bias=False)
        self.token_pair_to_local_atom_pair_broadcast = TokenPairToLocalAtomPairBroadcast(backend=backend)

    def forward(
        self,
        atom_states: Tensor | NestedTensor,
        single: Tensor | NestedTensor,
        pair: Tensor | NestedTensor,
        atom_to_token: Tensor | NestedTensor,
        window_info: LocalAtomWindowInfo,
    ) -> tuple[Tensor | NestedTensor, Tensor | NestedTensor]:
        r"""
        Args:
            atom_states: Per-atom states `[..., N_atom, atom_hidden_size]`.
            single: Trunk single representation `[..., N_token, single_size]`.
            pair: Trunk pair representation `[..., N_token, N_token, pair_size]`.
            atom_to_token: Token index of each atom `[..., N_atom]`.
            window_info: The local window partition of the atom axis.

        Returns:
            atom_conditioning: Trunk-conditioned atom states `[..., N_atom, atom_hidden_size]`; a sample axis
                of ``single`` is inserted before the atom axis of ``atom_states``.
            local_pair: Local atom-pair input `[..., N_window, Q, K, atom_pair_hidden_size]`.
        """
        single = self.single_projection(self.single_norm(single.to(dtype=self.single_projection.weight.dtype)))
        single = self.token_to_atom_broadcast(single, atom_to_token)
        if single.dim() == atom_states.dim() + 1:
            atom_states = atom_states.unsqueeze(-3)
        atom_conditioning = atom_states + single
        pair = self.pair_projection(self.pair_norm(pair))
        return atom_conditioning, self.token_pair_to_local_atom_pair_broadcast(pair, atom_to_token, window_info)
