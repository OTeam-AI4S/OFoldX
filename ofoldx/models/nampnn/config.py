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

r"""Configuration for NA-MPNN."""

from __future__ import annotations

from chanfig import Config

from ...data.molecular import MonomerType
from ...errors import RequestRef, fail

# The released pair-distance projection uses this order for the backbone slots.
_RNA_SLOTS = ("OP1", "OP2", "P", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "O2'", "C1'")
MONOMER_SLOTS = {
    MonomerType.PROTEIN: ("N", "CA", "C", "O"),
    MonomerType.DNA: tuple(name for name in _RNA_SLOTS if name != "O2'"),
    MonomerType.RNA: _RNA_SLOTS,
}
BACKBONE_SLOTS = MONOMER_SLOTS[MonomerType.PROTEIN] + MONOMER_SLOTS[MonomerType.RNA]


class NaMpnnConfig(Config):
    r"""
    Configure the [`NaMpnnModel`][ofoldx.models.nampnn.NaMpnnModel] residue graph.

    Attributes:
        hidden_size: Width of node, edge, and decoder hidden states.
        feature_size: Shared width of the polymer node and geometric edge features.
        num_encoder_blocks: Number of graph encoder blocks.
        num_decoder_blocks: Number of autoregressive decoder blocks.
        num_neighbors: Number of nearest neighbors in each residue graph.
        num_rbf: Number of radial basis functions per distance feature.
        positional_embedding_size: Width of the relative-position embedding.
        expansion: Hidden-width multiplier in block feed-forward networks.
        scale: Message-aggregation scale factor in encoder and decoder blocks.
        dropout: Dropout probability in encoder and decoder blocks.
        include_predicted_na_n: Whether to append the idealized nucleobase N feature.

    Examples:
        >>> from ofoldx.models.nampnn import NaMpnnConfig
        >>> config = NaMpnnConfig()
        >>> config.num_neighbors
        32
    """

    hidden_size: int = 128
    feature_size: int = 128
    num_encoder_blocks: int = 3
    num_decoder_blocks: int = 3
    num_neighbors: int = 32
    num_rbf: int = 16
    positional_embedding_size: int = 16
    expansion: int = 4
    scale: float = 30.0
    dropout: float = 0.1
    include_predicted_na_n: bool = True

    def validate(self) -> None:
        r"""Validate architectural dimensions and probabilities."""
        super().validate()
        for name in (
            "hidden_size",
            "feature_size",
            "num_encoder_blocks",
            "num_decoder_blocks",
            "num_neighbors",
            "num_rbf",
            "positional_embedding_size",
            "expansion",
        ):
            value = getattr(self, name)
            if value <= 0:
                fail("value_invalid", RequestRef(name, str(value)))
        if self.scale <= 0:
            fail("value_invalid", RequestRef("scale", str(self.scale)))
        if not 0 <= self.dropout <= 1:
            fail("value_invalid", RequestRef("dropout", str(self.dropout)))


class NaMpnnProcessorConfig(Config):
    r"""
    Configure NA-MPNN input processing.

    Attributes:
        shared_nucleic_tokens: Whether to map RNA classes to shared DNA token ids in inputs and target labels.
    """

    shared_nucleic_tokens: bool = True
