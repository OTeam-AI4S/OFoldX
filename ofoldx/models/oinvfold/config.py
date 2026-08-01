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

r"""Configuration for OInvFold."""

from __future__ import annotations

from typing import Literal

from chanfig import Config

from ...errors import RequestRef, fail


class OInvFoldPolymerConfig(Config):
    r"""
    Configure the [`OInvFoldPolymerModel`][ofoldx.models.oinvfold.OInvFoldPolymerModel] graph.

    Attributes:
        modality: Polymer coordinate layout and interpretation of shared output classes.
            Both nucleic-acid modes accept DNA and RNA input chains.
        node_feature_size: Width of input node features per polymer residue.
        edge_feature_size: Width of input edge features per polymer edge.
        hidden_size: Width of node, edge, and decoder representations.
        num_encoder_blocks: Number of graph encoder blocks.
        num_virtual_atoms: Number of learned geometric vectors per graph node.
        num_virtual_embeddings: Capacity of the virtual global-node embedding table.
        num_attention_heads: Number of graph-attention heads.
        num_geometric_layers: Number of layers in each geometric edge update.
        num_edge_layers: Number of layers in each learned edge update.
        decoder_hidden_size: Width of the polymer decoder transition.
        decoder_dropout: Dropout probability in the parallel polymer decoder transition.
        num_decoder_blocks: Number of causal autoregressive decoder blocks.
        num_decoder_attention_heads: Number of attention heads in each autoregressive decoder block.
        max_positions: Maximum sequence length supported by autoregressive position embeddings.
        dropout: Dropout probability in the graph encoder and autoregressive decoder.

    Examples:
        >>> from ofoldx.models.oinvfold import OInvFoldPolymerConfig
        >>> config = OInvFoldPolymerConfig()
        >>> config.num_encoder_blocks
        12
    """

    modality: Literal["protein", "dna", "rna"] = "protein"
    node_feature_size: int = 133
    edge_feature_size: int = 310
    hidden_size: int = 128
    num_encoder_blocks: int = 12
    num_virtual_atoms: int = 32
    num_virtual_embeddings: int = 30
    num_attention_heads: int = 4
    num_geometric_layers: int = 3
    num_edge_layers: int = 3
    decoder_hidden_size: int = 256
    decoder_dropout: float = 0.1
    num_decoder_blocks: int = 4
    num_decoder_attention_heads: int = 8
    max_positions: int = 8192
    dropout: float = 0.0

    def validate(self) -> None:
        r"""Validate modality, dimensions, head divisibility, and probabilities."""
        super().validate()
        if self.modality not in ("protein", "dna", "rna"):
            fail("value_invalid", RequestRef("modality", str(self.modality)))
        for name in (
            "node_feature_size",
            "edge_feature_size",
            "hidden_size",
            "num_encoder_blocks",
            "num_virtual_atoms",
            "num_virtual_embeddings",
            "num_attention_heads",
            "num_geometric_layers",
            "num_edge_layers",
            "decoder_hidden_size",
            "num_decoder_blocks",
            "num_decoder_attention_heads",
            "max_positions",
        ):
            value = getattr(self, name)
            if value <= 0:
                fail("value_invalid", RequestRef(name, str(value)))
        if self.hidden_size % self.num_attention_heads:
            fail("value_invalid", RequestRef("num_attention_heads", str(self.num_attention_heads)))
        if self.decoder_hidden_size % self.num_decoder_attention_heads:
            fail("value_invalid", RequestRef("num_decoder_attention_heads", str(self.num_decoder_attention_heads)))
        for name in ("dropout", "decoder_dropout"):
            value = getattr(self, name)
            if not 0 <= value <= 1:
                fail("value_invalid", RequestRef(name, str(value)))


class OInvFoldLigandConfig(Config):
    r"""
    Configure the [`OInvFoldLigandModel`][ofoldx.models.oinvfold.OInvFoldLigandModel] graph.

    Attributes:
        node_feature_size: Width of input node features per ligand atom.
        edge_feature_size: Width of input edge features per ligand edge.
        hidden_size: Width of node and edge representations.
        num_encoder_blocks: Number of graph encoder blocks.
        num_virtual_atoms: Number of learned geometric vectors per graph node.
        num_virtual_embeddings: Capacity of the virtual global-node embedding table.
        num_attention_heads: Number of graph-attention heads.
        num_geometric_layers: Number of layers in each geometric edge update.
        num_edge_layers: Number of layers in each learned edge update.
        dropout: Dropout probability in the graph encoder.
        element_labels: Ordered labels of the ligand classifier. The default preserves the released logit axis.

    Examples:
        >>> from ofoldx.models.oinvfold import OInvFoldLigandConfig
        >>> config = OInvFoldLigandConfig()
        >>> config.num_encoder_blocks
        12
    """

    node_feature_size: int = 114
    edge_feature_size: int = 272
    hidden_size: int = 128
    num_encoder_blocks: int = 12
    num_virtual_atoms: int = 32
    num_virtual_embeddings: int = 30
    num_attention_heads: int = 4
    num_geometric_layers: int = 3
    num_edge_layers: int = 3
    dropout: float = 0.0
    element_labels: tuple[str, ...] = (
        "C",
        "O",
        "N",
        "P",
        "S",
        "Fe",
        "Os",
        "F",
        "Mg",
        "Cl",
        "Br",
        "W",
        "B",
        "Co",
        "I",
        "Mo",
        "As",
        "Be",
        "Mn",
        "Cu",
        "Ta",
        "V",
        "Al",
        "Ir",
        "Hg",
        "Se",
        "Ni",
        "Ru",
        "D",
        "Pt",
        "Ca",
        "Re",
        "Zn",
        "Si",
        "RARE",
        "UNK",
        "*",
    )

    def validate(self) -> None:
        r"""Validate dimensions and the nonempty unique element classifier."""
        super().validate()
        for name in (
            "node_feature_size",
            "edge_feature_size",
            "hidden_size",
            "num_encoder_blocks",
            "num_virtual_atoms",
            "num_virtual_embeddings",
            "num_attention_heads",
            "num_geometric_layers",
            "num_edge_layers",
        ):
            value = getattr(self, name)
            if value <= 0:
                fail("value_invalid", RequestRef(name, str(value)))
        if self.hidden_size % self.num_attention_heads:
            fail("value_invalid", RequestRef("num_attention_heads", str(self.num_attention_heads)))
        if not 0 <= self.dropout <= 1:
            fail("value_invalid", RequestRef("dropout", str(self.dropout)))
        if not self.element_labels:
            fail("value_invalid", RequestRef("element_labels", "empty"))
        if len(set(self.element_labels)) != len(self.element_labels):
            fail("value_invalid", RequestRef("element_labels", "duplicate labels"))


class OInvFoldPolymerProcessorConfig(Config):
    r"""
    Configure OInvFold polymer input processing.

    Attributes:
        modality: Polymer coordinate layout and interpretation of shared output classes.
            Both nucleic-acid modes accept DNA and RNA input chains.
    """

    modality: Literal["protein", "dna", "rna"] = "protein"

    def validate(self) -> None:
        r"""Validate the modality."""
        super().validate()
        if self.modality not in ("protein", "dna", "rna"):
            fail("value_invalid", RequestRef("modality", str(self.modality)))
