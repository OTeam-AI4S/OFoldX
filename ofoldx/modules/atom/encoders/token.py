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

r"""Atom/token encoder and decoder modules."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from torch import Tensor, nn

from ....data.atom import LocalAtomWindowInfo
from ....functions.atom.coordinates import project_coordinates
from ...normalization import LayerNorm
from ..transfer import AtomToTokenMean, TokenToAtomBroadcast
from ._types import AtomTransformerBlock
from .local_attention import LocalAtomAttention


class AtomToTokenEncoder(nn.Module):
    r"""
    Attend locally over atom states and mean-pool them to tokens.

    The atom states are both the attention queries and their conditioning, under a pair bias already
    packed per block. The attended atoms are projected, ReLU'd, and averaged over the valid atoms of each
    token.

    Args:
        atom_hidden_size: Width of the atom states.
        token_hidden_size: Width of the produced token representation.
        num_blocks: Number of Transformer-encoder blocks.
        num_attention_heads: Number of attention heads per block.
        block: Block class of every block.
        backend: Backend selector forwarded to the transformer and the pooling.

    Examples:
        >>> import torch
        >>> from ofoldx.modules.atom import AtomToTokenEncoder, LocalAtomWindowing
        >>> from ofoldx.modules.transformer import ConditionedTransformerEncoderBlock
        >>> encoder = AtomToTokenEncoder(
        ...     8, 6, num_blocks=1, num_attention_heads=2, block=ConditionedTransformerEncoderBlock
        ... )
        >>> atom_mask = torch.ones(1, 10, dtype=torch.bool)
        >>> window_info = LocalAtomWindowing(4, 8).window_info(atom_mask)
        >>> atom_to_token = torch.arange(10).div(2, rounding_mode="floor").unsqueeze(0)
        >>> encoder(
        ...     torch.randn(1, 10, 8),
        ...     torch.randn(1, 3, 4, 8, 2),
        ...     atom_mask,
        ...     atom_to_token,
        ...     torch.zeros(1, 5, 1),
        ...     window_info,
        ... ).shape
        torch.Size([1, 5, 6])
    """

    def __init__(
        self,
        atom_hidden_size: int = 128,
        token_hidden_size: int = 384,
        num_blocks: int = 3,
        num_attention_heads: int = 4,
        *,
        block: AtomTransformerBlock,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.atom_transformer = LocalAtomAttention(
            num_blocks=num_blocks,
            num_attention_heads=num_attention_heads,
            hidden_size=atom_hidden_size,
            conditioning_size=atom_hidden_size,
            block=block,
            backend=backend,
        )
        self.token_projection = nn.Linear(atom_hidden_size, token_hidden_size, bias=False)
        self.atom_to_token_mean = AtomToTokenMean(backend=backend)

    def forward(
        self,
        atom_states: Tensor | NestedTensor,
        atom_pair_bias: Tensor | NestedTensor,
        atom_mask: Tensor | NestedTensor,
        atom_to_token: Tensor | NestedTensor,
        token_reference: Tensor | NestedTensor,
        window_info: LocalAtomWindowInfo,
    ) -> Tensor | NestedTensor:
        r"""
        Args:
            atom_states: Atom states `[..., N_atom, atom_hidden_size]`.
            atom_pair_bias: Per-block attention bias `[..., N_window, Q, K, num_blocks * num_attention_heads]`.
            atom_mask: Valid-atom mask `[..., N_atom]`.
            atom_to_token: Token index of each atom `[..., N_atom]`.
            token_reference: Token-axis tensor whose topology defines the output; its values are not read.
            window_info: The local window partition of the atom axis.

        Returns:
            Token representation `[..., N_token, token_hidden_size]`.
        """
        atom_states = self.atom_transformer(atom_states, atom_states, atom_pair_bias, atom_mask, window_info)
        return self.atom_to_token_mean(
            F.relu(self.token_projection(atom_states)),
            atom_to_token,
            token_reference,
            atom_mask,
        )


class CoordinateAtomToTokenEncoder(nn.Module):
    r"""
    Add embedded noisy atom coordinates to the atom queries, attend locally, and mean-pool to tokens.

    The embedded noisy coordinates
    ([`embed_noisy_positions`][ofoldx.modules.atom.encoders.CoordinateAtomToTokenEncoder.embed_noisy_positions])
    are added to the atom queries of every sample, which attend under a pair bias already packed per block.
    The attended atoms are projected, ReLU'd, and averaged over the valid atoms of each token.

    Args:
        atom_hidden_size: Width of the atom query and conditioning states.
        token_hidden_size: Width of the produced token representation.
        num_blocks: Number of Transformer-encoder blocks.
        num_attention_heads: Number of attention heads per block.
        block: Block class of every block.
        backend: Backend selector forwarded to the transformer and the pooling.

    Examples:
        >>> import torch
        >>> from ofoldx.modules.atom import CoordinateAtomToTokenEncoder, LocalAtomWindowing
        >>> from ofoldx.modules.transformer import ConditionedTransformerEncoderBlock
        >>> encoder = CoordinateAtomToTokenEncoder(
        ...     8, 6, num_blocks=1, num_attention_heads=2, block=ConditionedTransformerEncoderBlock
        ... )
        >>> atom_mask = torch.ones(1, 10, dtype=torch.bool)
        >>> window_info = LocalAtomWindowing(4, 8).window_info(atom_mask)
        >>> atom_to_token = torch.arange(10).div(2, rounding_mode="floor").unsqueeze(0)
        >>> token, atom_query = encoder(
        ...     torch.randn(1, 2, 10, 3),
        ...     torch.randn(1, 10, 8),
        ...     torch.randn(1, 10, 8),
        ...     torch.randn(1, 3, 4, 8, 2),
        ...     atom_mask,
        ...     atom_to_token,
        ...     torch.zeros(1, 5, 1),
        ...     window_info,
        ... )
        >>> token.shape, atom_query.shape
        (torch.Size([1, 2, 5, 6]), torch.Size([1, 2, 10, 8]))
    """

    def __init__(
        self,
        atom_hidden_size: int = 128,
        token_hidden_size: int = 768,
        num_blocks: int = 3,
        num_attention_heads: int = 4,
        *,
        block: AtomTransformerBlock,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.noisy_position_projection = nn.Linear(3, atom_hidden_size, bias=False)
        self.atom_transformer = LocalAtomAttention(
            num_blocks=num_blocks,
            num_attention_heads=num_attention_heads,
            hidden_size=atom_hidden_size,
            conditioning_size=atom_hidden_size,
            block=block,
            backend=backend,
        )
        self.token_projection = nn.Linear(atom_hidden_size, token_hidden_size, bias=False)
        self.atom_to_token_mean = AtomToTokenMean(backend=backend)

    def embed_noisy_positions(self, noisy_positions: Tensor | NestedTensor) -> Tensor | NestedTensor:
        r"""
        Embed noisy atom coordinates at the atom hidden width.

        Args:
            noisy_positions: Scaled noisy coordinates `[..., N_sample, N_atom, 3]`.

        Returns:
            The coordinate embedding `[..., N_sample, N_atom, atom_hidden_size]`.
        """
        weight_dtype = self.noisy_position_projection.weight.dtype
        if (
            not torch.is_autocast_enabled(noisy_positions.device.type)
            or noisy_positions.dtype == torch.float64
            or weight_dtype == torch.float64
        ):
            noisy_positions = noisy_positions.to(dtype=weight_dtype)
        return self.noisy_position_projection(noisy_positions)

    def forward(
        self,
        noisy_positions: Tensor | NestedTensor,
        atom_query: Tensor | NestedTensor,
        atom_conditioning: Tensor | NestedTensor,
        atom_pair_bias: Tensor | NestedTensor,
        atom_mask: Tensor | NestedTensor,
        atom_to_token: Tensor | NestedTensor,
        token_reference: Tensor | NestedTensor,
        window_info: LocalAtomWindowInfo,
    ) -> tuple[Tensor | NestedTensor, Tensor | NestedTensor]:
        r"""
        Args:
            noisy_positions: Scaled noisy coordinates `[..., N_sample, N_atom, 3]`.
            atom_query: Atom query states `[..., N_atom, atom_hidden_size]`, optionally with the sample axis.
            atom_conditioning: Atom conditioning `[..., N_atom, atom_hidden_size]`, optionally with the
                sample axis.
            atom_pair_bias: Per-block attention bias `[..., N_window, Q, K, num_blocks * num_attention_heads]`.
            atom_mask: Valid-atom mask `[..., N_atom]`.
            atom_to_token: Token index of each atom `[..., N_atom]`.
            token_reference: Token-axis tensor whose topology defines the output; its values are not read.
            window_info: The local window partition of the atom axis.

        Returns:
            token: Token representation `[..., N_sample, N_token, token_hidden_size]`.
            atom_query: Attended atom states `[..., N_sample, N_atom, atom_hidden_size]`.
        """
        observed = atom_mask.to(torch.bool)
        while observed.dim() < noisy_positions.dim() - 1:
            observed = observed.unsqueeze(-2)
        observation_mask = (
            observed.expand_as(noisy_positions[..., 0])
            if not isinstance(noisy_positions, NestedTensor) and not isinstance(observed, NestedTensor)
            else observed & torch.ones_like(noisy_positions[..., 0], dtype=torch.bool)
        )
        noisy_positions = project_coordinates(noisy_positions, observation_mask)
        if noisy_positions.dim() == atom_query.dim() + 1:
            atom_query = atom_query.unsqueeze(-3)
        if noisy_positions.dim() == atom_conditioning.dim() + 1:
            atom_conditioning = atom_conditioning.unsqueeze(-3)
        embedded_positions = self.embed_noisy_positions(noisy_positions)
        atom_query = atom_query + embedded_positions
        atom_query = self.atom_transformer(atom_query, atom_conditioning, atom_pair_bias, atom_mask, window_info)
        token = self.atom_to_token_mean(
            F.relu(self.token_projection(atom_query)),
            atom_to_token,
            token_reference,
            atom_mask,
        )
        return token, atom_query


class TokenToAtomDecoder(nn.Module):
    r"""
    Broadcast refined token states onto attended atom states and predict per-atom coordinate updates.

    The projected token states are added to the atom states of their atoms, which attend locally under a
    pair bias already packed per block
    ([`decode_atoms`][ofoldx.modules.atom.encoders.TokenToAtomDecoder.decode_atoms]); a normalized
    projection gives each atom's coordinate update.

    Args:
        token_hidden_size: Width of the refined token representation.
        atom_hidden_size: Width of the atom query and conditioning states.
        num_blocks: Number of Transformer-encoder blocks.
        num_attention_heads: Number of attention heads per block.
        block: Block class of every block.
        bias: Whether the output layer normalization has a learnable bias.
        backend: Backend selector forwarded to the transformer, the broadcast, and the normalization.

    Examples:
        >>> import torch
        >>> from ofoldx.modules.atom import LocalAtomWindowing, TokenToAtomDecoder
        >>> from ofoldx.modules.transformer import ConditionedTransformerEncoderBlock
        >>> decoder = TokenToAtomDecoder(
        ...     6, 8, num_blocks=1, num_attention_heads=2, block=ConditionedTransformerEncoderBlock
        ... )
        >>> atom_mask = torch.ones(1, 10, dtype=torch.bool)
        >>> window_info = LocalAtomWindowing(4, 8).window_info(atom_mask)
        >>> atom_to_token = torch.arange(10).div(2, rounding_mode="floor").unsqueeze(0)
        >>> decoder(
        ...     torch.randn(1, 2, 5, 6),
        ...     torch.randn(1, 2, 10, 8),
        ...     torch.randn(1, 10, 8),
        ...     torch.randn(1, 3, 4, 8, 2),
        ...     atom_mask,
        ...     atom_to_token,
        ...     window_info,
        ... ).shape
        torch.Size([1, 2, 10, 3])
    """

    def __init__(
        self,
        token_hidden_size: int = 768,
        atom_hidden_size: int = 128,
        num_blocks: int = 3,
        num_attention_heads: int = 4,
        *,
        block: AtomTransformerBlock,
        bias: bool = True,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.token_projection = nn.Linear(token_hidden_size, atom_hidden_size, bias=False)
        self.token_to_atom_broadcast = TokenToAtomBroadcast(backend=backend)
        self.atom_transformer = LocalAtomAttention(
            num_blocks=num_blocks,
            num_attention_heads=num_attention_heads,
            hidden_size=atom_hidden_size,
            conditioning_size=atom_hidden_size,
            block=block,
            backend=backend,
        )
        self.position_norm = LayerNorm(atom_hidden_size, bias=bias, backend=backend)
        self.position_update_projection = nn.Linear(atom_hidden_size, 3, bias=False)

    def decode_atoms(
        self,
        token: Tensor | NestedTensor,
        atom_query: Tensor | NestedTensor,
        atom_conditioning: Tensor | NestedTensor,
        atom_pair_bias: Tensor | NestedTensor,
        atom_mask: Tensor | NestedTensor,
        atom_to_token: Tensor | NestedTensor,
        window_info: LocalAtomWindowInfo,
    ) -> Tensor | NestedTensor:
        r"""
        Decode refined token states into attended atom states.

        Args:
            token: Refined token representation `[..., N_sample, N_token, token_hidden_size]`.
            atom_query: Attended atom states of the encoder `[..., N_sample, N_atom, atom_hidden_size]`.
            atom_conditioning: Atom conditioning `[..., N_atom, atom_hidden_size]`, optionally with the
                sample axis.
            atom_pair_bias: Per-block attention bias `[..., N_window, Q, K, num_blocks * num_attention_heads]`.
            atom_mask: Valid-atom mask `[..., N_atom]`.
            atom_to_token: Token index of each atom `[..., N_atom]`.
            window_info: The local window partition of the atom axis.

        Returns:
            Attended atom states `[..., N_sample, N_atom, atom_hidden_size]`.
        """
        atom_query = atom_query + self.token_to_atom_broadcast(self.token_projection(token), atom_to_token)
        return self.atom_transformer(atom_query, atom_conditioning, atom_pair_bias, atom_mask, window_info)

    def forward(
        self,
        token: Tensor | NestedTensor,
        atom_query: Tensor | NestedTensor,
        atom_conditioning: Tensor | NestedTensor,
        atom_pair_bias: Tensor | NestedTensor,
        atom_mask: Tensor | NestedTensor,
        atom_to_token: Tensor | NestedTensor,
        window_info: LocalAtomWindowInfo,
    ) -> Tensor | NestedTensor:
        r"""
        Args:
            token: Refined token representation `[..., N_sample, N_token, token_hidden_size]`.
            atom_query: Attended atom states of the encoder `[..., N_sample, N_atom, atom_hidden_size]`.
            atom_conditioning: Atom conditioning `[..., N_atom, atom_hidden_size]`, optionally with the
                sample axis.
            atom_pair_bias: Per-block attention bias `[..., N_window, Q, K, num_blocks * num_attention_heads]`.
            atom_mask: Valid-atom mask `[..., N_atom]`.
            atom_to_token: Token index of each atom `[..., N_atom]`.
            window_info: The local window partition of the atom axis.

        Returns:
            Per-atom coordinate updates `[..., N_sample, N_atom, 3]`.
        """
        atom_query = self.decode_atoms(
            token,
            atom_query,
            atom_conditioning,
            atom_pair_bias,
            atom_mask,
            atom_to_token,
            window_info,
        )
        return self.position_update_projection(self.position_norm(atom_query))
