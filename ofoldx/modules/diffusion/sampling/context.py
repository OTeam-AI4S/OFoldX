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

r"""Coordinate-denoising context and single-step application."""

from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from ..types import CoordinateDenoiseFn, CoordinateDenoisingInput

if TYPE_CHECKING:
    from ....data.atom import LocalAtomGeometry
    from ....functions.embedding.position import RelativePositionBuckets


@dataclass(eq=False)
class CoordinateDenoiseContext:
    r"""
    Conditioning tensors shared by coordinate-denoising steps.

    Attributes:
        atom_features: Per-atom features with shape ``[..., N_atom, C_atom]``.
        atom_to_token: Token index for each atom with shape ``[..., N_atom]``.
        reference_positions: Centered reference coordinates with shape
            ``[..., N_atom, 3]``.
        reference_charges: Formal charges with shape ``[..., N_atom, 1]``.
        reference_mask: Reference-coordinate mask with shape ``[..., N_atom]``.
        atom_mask: Atom validity mask with shape ``[..., N_atom]``.
        token_embedding: Token embeddings with shape ``[..., N_token, C_token]``.
        single: Trunk single representation used by the atom path, with shape
            ``[..., N_token, C_single]``.
        conditioning_single: Single representation supplied to diffusion
            conditioning, with shape ``[..., N_token, C_single]``.
        conditioning_pair: Pair representation supplied to diffusion
            conditioning, with shape ``[..., N_token, N_token, C_pair]``.
        relative_features: Relative-position feature bundle.
        local_geometry: Local atom-window geometry.
        token_attention_bias: Optional additive token-pair attention bias with shape
            ``[..., N_token, N_token]`` for the denoising token transformer.
    """

    atom_features: Tensor
    atom_to_token: Tensor
    reference_positions: Tensor
    reference_charges: Tensor
    reference_mask: Tensor
    atom_mask: Tensor
    token_embedding: Tensor
    single: Tensor
    conditioning_single: Tensor
    conditioning_pair: Tensor
    relative_features: RelativePositionBuckets
    local_geometry: LocalAtomGeometry
    token_attention_bias: Tensor | None = None

    @property
    def batch_shape(self) -> torch.Size:
        r"""
        Leading dimensions before the token and channel axes.

        Returns:
            The shared leading shape of the context tensors.
        """
        return self.token_embedding.shape[:-2]

    @property
    def device(self) -> torch.device:
        r"""
        Device of the context tensors.

        Returns:
            The device of the token embedding.
        """
        return self.token_embedding.device

    @property
    def dtype(self) -> torch.dtype:
        r"""
        Floating-point dtype for sampling from the reference coordinates.

        Returns:
            The dtype of the reference positions.
        """
        return self.reference_positions.dtype

    @property
    def num_atoms(self) -> int:
        r"""
        Number of atoms in the context.

        Returns:
            The size of the atom axis.
        """
        return self.atom_to_token.size(-1)

    def to_denoising_input(
        self,
        noisy_coordinates: Tensor,
        noise_level: Tensor,
    ) -> CoordinateDenoisingInput:
        r"""
        Combine this context with one step's noisy coordinates and noise level.

        Args:
            noisy_coordinates: Noisy coordinates with shape
                ``[..., N_sample, N_atom, 3]``.
            noise_level: Noise levels with shape ``[..., N_sample]``.
        Returns:
            A denoising input carrying the context and step-specific tensors.
        """
        return CoordinateDenoisingInput(
            atom_features=self.atom_features,
            atom_to_token=self.atom_to_token,
            token_embedding=self.token_embedding,
            single=self.single,
            conditioning_single=self.conditioning_single,
            conditioning_pair=self.conditioning_pair,
            relative_features=self.relative_features,
            noise_level=noise_level,
            reference_positions=self.reference_positions,
            reference_charges=self.reference_charges,
            reference_mask=self.reference_mask,
            atom_mask=self.atom_mask,
            noisy_coordinates=noisy_coordinates,
            local_geometry=self.local_geometry,
            token_attention_bias=self.token_attention_bias,
        )


def denoise_coordinates(
    denoise: CoordinateDenoiseFn,
    *,
    context: CoordinateDenoiseContext,
    noisy_coordinates: Tensor,
    noise_level: Tensor,
    sample_chunk_size: int | None = None,
) -> Tensor:
    r"""
    Denoise coordinate samples, optionally bounding the samples processed together.

    Callers draw target augmentation, noise levels, and coordinate noise and build
    the shared context before this function. Chunking therefore does not change the
    corrupted coordinate inputs or repeat trunk computation.

    Args:
        denoise: Coordinate denoiser.
        context: Conditioning shared by all samples.
        noisy_coordinates: Noisy coordinates with shape ``[..., S, N_atom, 3]``.
        noise_level: Noise levels with shape ``[..., S]``.
        sample_chunk_size: Maximum number of samples denoised together. ``None``
            denoises all samples in one call.

    Returns:
        Denoised coordinates with the same shape as ``noisy_coordinates``.

    Raises:
        ValueError: If ``sample_chunk_size`` is not positive.
    """
    if sample_chunk_size is not None:
        sample_chunk_size = operator.index(sample_chunk_size)
        if sample_chunk_size < 1:
            raise ValueError("sample_chunk_size must be positive")
    if sample_chunk_size is None or sample_chunk_size >= noisy_coordinates.shape[-3]:
        return denoise(context.to_denoising_input(noisy_coordinates=noisy_coordinates, noise_level=noise_level))
    return torch.cat(
        [
            denoise(context.to_denoising_input(noisy_coordinates=coordinates, noise_level=sigma))
            for coordinates, sigma in zip(
                noisy_coordinates.split(sample_chunk_size, dim=-3),
                noise_level.split(sample_chunk_size, dim=-1),
            )
        ],
        dim=-3,
    )
