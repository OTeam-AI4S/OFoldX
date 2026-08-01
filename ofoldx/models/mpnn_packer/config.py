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

r"""Configuration for MPNN Packer."""

from __future__ import annotations

from chanfig import Config

from ...errors import RequestRef, fail


class MpnnPackerConfig(Config):
    r"""
    Configure the [`MpnnPackerModel`][ofoldx.models.mpnn_packer.MpnnPackerModel] residue graph.

    Attributes:
        hidden_size: Width of graph hidden states.
        edge_size: Width of projected edge features.
        num_encoder_blocks: Number of graph encoder blocks.
        num_decoder_blocks: Number of autoregressive decoder blocks.
        num_context_blocks: Number of atom-context and residue-context blocks.
        num_neighbors: Number of nearest neighbors in each residue graph.
        num_rbf: Number of radial basis functions per distance feature.
        positional_embedding_size: Width of the relative-position embedding.
        expansion: Hidden-width multiplier in block feed-forward networks.
        scale: Message-aggregation scale factor in encoder and decoder blocks.
        dropout: Dropout probability in encoder and decoder blocks.
        num_context_atoms: Number of nearby context atoms retained per residue.
        num_element_types: Number of columns in the atom-element encoding.
        element_embedding_size: Width of projected atom-element features.
        num_mixtures: Number of mixture components predicted for each torsion.
        coordinate_noise: Training-time Gaussian coordinate-noise standard deviation.
        lower_bound: Lower distance bound for context radial-basis expansion.
        upper_bound: Upper distance bound for context radial-basis expansion.

    Examples:
        >>> from ofoldx.models.mpnn_packer import MpnnPackerConfig
        >>> config = MpnnPackerConfig()
        >>> config.num_mixtures
        3
    """

    hidden_size: int = 128
    edge_size: int = 128
    num_encoder_blocks: int = 3
    num_decoder_blocks: int = 3
    num_context_blocks: int = 2
    num_neighbors: int = 32
    num_rbf: int = 16
    positional_embedding_size: int = 16
    expansion: int = 4
    scale: float = 30.0
    dropout: float = 0.0
    num_context_atoms: int = 16
    num_element_types: int = 120
    element_embedding_size: int = 64
    num_mixtures: int = 3
    coordinate_noise: float = 0.0
    lower_bound: float = 0.0
    upper_bound: float = 20.0

    def validate(self) -> None:
        r"""Validate architectural dimensions, bounds, and probabilities."""
        super().validate()
        for name in (
            "hidden_size",
            "edge_size",
            "num_encoder_blocks",
            "num_decoder_blocks",
            "num_context_blocks",
            "num_neighbors",
            "num_rbf",
            "positional_embedding_size",
            "expansion",
            "num_context_atoms",
            "num_element_types",
            "element_embedding_size",
            "num_mixtures",
        ):
            value = getattr(self, name)
            if value <= 0:
                fail("value_invalid", RequestRef(name, str(value)))
        if self.scale <= 0:
            fail("value_invalid", RequestRef("scale", str(self.scale)))
        if not 0 <= self.dropout <= 1:
            fail("value_invalid", RequestRef("dropout", str(self.dropout)))
        if self.coordinate_noise < 0:
            fail("value_invalid", RequestRef("coordinate_noise", str(self.coordinate_noise)))
        if self.lower_bound >= self.upper_bound:
            fail("value_invalid", RequestRef("upper_bound", str(self.upper_bound)), lower_bound=self.lower_bound)


class MpnnPackerProcessorConfig(Config):
    r"""
    Configure MPNN Packer input processing.

    Attributes:
        num_context_atoms: Number of nearby context atoms retained per residue.
    """

    num_context_atoms: int = 16

    def validate(self) -> None:
        r"""Validate the context atom count."""
        super().validate()
        if self.num_context_atoms <= 0:
            fail("value_invalid", RequestRef("num_context_atoms", str(self.num_context_atoms)))
