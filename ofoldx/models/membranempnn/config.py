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

r"""Configuration for MembraneMPNN."""

from __future__ import annotations

from typing import Literal

from chanfig import Config

from ...errors import RequestRef, fail

MembraneLabelMode = Literal["global", "per_residue"]


class MembraneMpnnConfig(Config):
    r"""
    Configure the [`MembraneMpnnModel`][ofoldx.models.membranempnn.MembraneMpnnModel] residue graph.

    Attributes:
        hidden_size: Width of node, edge, and decoder hidden states.
        num_encoder_blocks: Number of graph encoder blocks.
        num_decoder_blocks: Number of autoregressive decoder blocks.
        num_neighbors: Number of nearest neighbors in each residue graph.
        num_rbf: Number of radial basis functions per distance feature.
        positional_embedding_size: Width of the relative-position embedding.
        expansion: Hidden-width multiplier in block feed-forward networks.
        scale: Message-aggregation scale factor in encoder and decoder blocks.
        dropout: Dropout probability in encoder and decoder blocks.
        label_mode: The checkpoint's global or per-residue label mode. ``None`` requires selecting a mode before use.

    Examples:
        >>> from ofoldx.models.membranempnn import MembraneMpnnConfig
        >>> config = MembraneMpnnConfig(label_mode="per_residue")
        >>> config.label_mode
        'per_residue'
        >>> MembraneMpnnConfig({"label_mode": "per_residue", "ca_only": True})  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        ofoldx.errors.InvalidRequestError: value_invalid: ...ca_only...
    """

    hidden_size: int = 128
    num_encoder_blocks: int = 3
    num_decoder_blocks: int = 3
    num_neighbors: int = 48
    num_rbf: int = 16
    positional_embedding_size: int = 16
    expansion: int = 4
    scale: float = 30.0
    dropout: float = 0.0
    label_mode: MembraneLabelMode | None = None

    def validate(self) -> None:
        r"""Validate architectural dimensions and label mode."""
        super().validate()
        if "ca_only" in self:
            fail("value_invalid", RequestRef("ca_only", str(self["ca_only"])), expected="the full protein backbone")
        if self.label_mode not in (None, "global", "per_residue"):
            fail("value_invalid", RequestRef("label_mode", str(self.label_mode)))
        for name in (
            "hidden_size",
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


class MembraneMpnnProcessorConfig(Config):
    r"""
    Configure MembraneMPNN input processing.

    The processor and its paired model must use the same label mode.

    Attributes:
        label_mode: The checkpoint's global or per-residue label mode. ``None`` requires selecting a mode before use.

    Examples:
        >>> config = MembraneMpnnProcessorConfig(label_mode="per_residue")
        >>> config.dict()
        {'label_mode': 'per_residue'}
        >>> MembraneMpnnProcessorConfig({"label_mode": "per_residue", "ca_only": True})  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        ofoldx.errors.InvalidRequestError: value_invalid: ...ca_only...
    """

    label_mode: MembraneLabelMode | None = None

    def validate(self) -> None:
        r"""Validate the label mode and reject unsupported keys."""
        super().validate()
        if "ca_only" in self:
            fail("value_invalid", RequestRef("ca_only", str(self["ca_only"])), expected="the full protein backbone")
        if self.label_mode not in (None, "global", "per_residue"):
            fail("value_invalid", RequestRef("label_mode", str(self.label_mode)))
