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

r"""Configuration for gRNAde."""

from __future__ import annotations

from typing import Literal

from chanfig import Config

from ...errors import RequestRef, fail


class GrnadeConfig(Config):
    r"""
    Configure the [`GrnadeModel`][ofoldx.models.grnade.GrnadeModel] graph.

    The graph uses a GVP encoder and an autoregressive decoder.

    Attributes:
        node_scalar_size: Number of scalar input channels per graph node.
        node_vector_size: Number of vector input channels per graph node.
        node_hidden_scalar_size: Number of hidden scalar node channels.
        node_hidden_vector_size: Number of hidden vector node channels.
        edge_scalar_size: Number of scalar input channels per graph edge.
        edge_vector_size: Number of vector input channels per graph edge.
        edge_hidden_scalar_size: Number of hidden scalar edge channels.
        edge_hidden_vector_size: Number of hidden vector edge channels.
        token_embedding_size: Number of scalar channels appended to a decoder edge from its source token.
        num_blocks: Number of GVP blocks in both encoder and decoder.
        dropout: Dropout probability in GVP blocks.

    Examples:
        >>> from ofoldx.models.grnade import GrnadeConfig
        >>> config = GrnadeConfig(num_blocks=2)
        >>> config.num_blocks
        2
    """

    node_scalar_size: int = 15
    node_vector_size: int = 4
    node_hidden_scalar_size: int = 128
    node_hidden_vector_size: int = 16
    edge_scalar_size: int = 132
    edge_vector_size: int = 3
    edge_hidden_scalar_size: int = 64
    edge_hidden_vector_size: int = 4
    token_embedding_size: int = 4
    num_blocks: int = 4
    dropout: float = 0.5


class GrnadeProcessorConfig(Config):
    r"""
    Configure gRNAde v1 input processing.

    Attributes:
        num_neighbors: Maximum number of nearest neighbors selected per residue in each conformation.
            In v1, this also limits sequence separation for edges.
        num_rbf: Number of radial basis functions per distance. Use zero to omit them or at least two to include them.
        positional_embedding_size: Width of the relative-position encoding, rounded down to an even number.
        distance_epsilon: Epsilon for numerical stability in geometric features.
    """

    num_neighbors: int = 32
    num_rbf: int = 32
    positional_embedding_size: int = 32
    distance_epsilon: float = 1e-5

    def validate(self) -> None:
        r"""Validate radial-basis configuration."""
        super().validate()
        if self.num_rbf != 0 and self.num_rbf < 2:
            fail("value_invalid", RequestRef("num_rbf", str(self.num_rbf)), expected="zero or at least two")

    @property
    def edge_scalar_size(self) -> int:
        r"""Width of the edge type, distance, and relative-position features."""
        return 4 + 3 * self.num_rbf + 2 * (self.positional_embedding_size // 2)


class GrnadeV032ProcessorConfig(GrnadeProcessorConfig):
    r"""
    Configure gRNAde v0.3.2 input processing.

    Attributes:
        num_conformations: Number of conformations used to build the graph.

    Examples:
        >>> from ofoldx.models.grnade import GrnadeV032ProcessorConfig
        >>> GrnadeV032ProcessorConfig(num_conformations=3).num_conformations
        3
    """

    num_neighbors: int
    num_rbf: int
    positional_embedding_size: int
    distance_epsilon: float = 1e-3
    num_conformations: Literal[1, 2, 3, 5] = 1

    @property
    def edge_scalar_size(self) -> int:
        r"""Width of the distance and relative-position features."""
        return 3 * (self.num_rbf + 1) + 2 * (self.positional_embedding_size // 2)
