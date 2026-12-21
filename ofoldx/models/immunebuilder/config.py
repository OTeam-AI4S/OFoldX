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

r"""Configuration for ImmuneBuilder."""

from __future__ import annotations

import math
from typing import Literal

from chanfig import Config

from ...data.tokenization import TOKENS
from ...errors import RequestRef, fail

#: Canonical variant names accepted by the ImmuneBuilder family.
IMMUNEBUILDER_VARIANTS = ("antibody", "nanobody", "tcr", "tcr_plus")

#: Width of the canonical input encoding: the 72 token classes plus two chain-region channels.
IMMUNEBUILDER_INPUT_SIZE = len(TOKENS) + 2

#: Per-variant embedding widths of the four ensemble members.
IMMUNEBUILDER_EMBEDDING_SIZES: dict[str, tuple[int, ...]] = {
    "antibody": (128, 256, 256, 256),
    "nanobody": (128, 256, 256, 256),
    "tcr": (128, 128, 256, 256),
    "tcr_plus": (256, 256, 128, 128),
}


def _coerce_field(config: Config, name: str, field_type: type[Config]) -> None:
    r"""Restore the declared nested configuration type after partial mapping updates."""
    value = getattr(config, name)
    if not isinstance(value, field_type):
        setattr(config, name, field_type(dict(value)))


class ImmuneBuilderStructureModuleConfig(Config):
    r"""
    Configure the shared blocks of an ImmuneBuilder ensemble.

    Attributes:
        input_size: Width of the canonical input encoding: the 72 token classes plus two chain-region channels.
        num_blocks: Number of structure-update blocks.
        relative_position_size: Half-width of the relative-position one-hot encoding.
        num_attention_heads: Number of invariant point-attention heads.
        head_size: Scalar query, key, and value width per head.
        num_query_points: Number of vector query and key points per head.
        num_value_points: Number of vector value points per head.
        dropout: Dropout probability in the update normalization paths.
    """

    input_size: int = IMMUNEBUILDER_INPUT_SIZE
    num_blocks: int = 8
    relative_position_size: int = 64
    num_attention_heads: int = 12
    head_size: int = 16
    num_query_points: int = 4
    num_value_points: int = 8
    dropout: float = 0.0

    def validate(self) -> None:
        super().validate()
        if (
            not isinstance(self.input_size, int)
            or isinstance(self.input_size, bool)
            or self.input_size != IMMUNEBUILDER_INPUT_SIZE
        ):
            fail(
                "value_invalid",
                RequestRef("input_size", str(self.input_size)),
                expected=IMMUNEBUILDER_INPUT_SIZE,
            )
        for name, minimum in (
            ("num_blocks", 1),
            ("relative_position_size", 1),
            ("num_attention_heads", 1),
            ("head_size", 1),
            ("num_query_points", 1),
            ("num_value_points", 1),
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                fail("value_invalid", RequestRef(name, str(value)), minimum=minimum)
        dropout = self.dropout
        if not isinstance(dropout, int | float) or isinstance(dropout, bool) or not math.isfinite(dropout):
            fail("value_invalid", RequestRef("dropout", str(dropout)))
        if not 0.0 <= float(dropout) <= 1.0:
            fail("value_invalid", RequestRef("dropout", str(dropout)), bounds=(0.0, 1.0))


class ImmuneBuilderRefinementConfig(Config):
    r"""
    Configure optional OpenMM and PDBFixer refinement.

    Attributes:
        enabled: Whether refinement is attempted. Disabled refinement leaves coordinates unchanged.
        num_tries: Number of refinement attempts per structure.
        num_iterations: Number of restrained minimization iterations per attempt.
        num_threads: OpenMM CPU thread count; non-positive values leave OpenMM's default.
        check_for_strained_bonds: Whether strained side-chain bonds are checked and repaired.
    """

    enabled: bool = False
    num_tries: int = 3
    num_iterations: int = 6
    num_threads: int = -1
    check_for_strained_bonds: bool = True

    def validate(self) -> None:
        super().validate()
        if not isinstance(self.enabled, bool):
            fail("value_invalid", RequestRef("enabled", str(self.enabled)))
        for name in ("num_tries", "num_iterations"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                fail("value_invalid", RequestRef(name, str(value)), minimum=1)
        if not isinstance(self.num_threads, int) or isinstance(self.num_threads, bool):
            fail("value_invalid", RequestRef("num_threads", str(self.num_threads)))
        if not isinstance(self.check_for_strained_bonds, bool):
            fail("value_invalid", RequestRef("check_for_strained_bonds", str(self.check_for_strained_bonds)))


class ImmuneBuilderConfig(Config):
    r"""
    Configure an ImmuneBuilder ensemble.

    Attributes:
        variant: Builder variant: ``antibody``, ``nanobody``, ``tcr``, or ``tcr_plus``.
        embedding_sizes: Hidden width of each ensemble member. Defaults to the selected variant's canonical widths.
        structure_module: Shared block configuration of every ensemble member.
        refinement: Optional post-processing refinement configuration.
    """

    variant: Literal["antibody", "nanobody", "tcr", "tcr_plus"] = "antibody"
    embedding_sizes: list[int] | None = None
    structure_module: ImmuneBuilderStructureModuleConfig = ImmuneBuilderStructureModuleConfig()
    refinement: ImmuneBuilderRefinementConfig = ImmuneBuilderRefinementConfig()

    def __post_init__(self) -> None:
        if self.embedding_sizes is None and self.variant in IMMUNEBUILDER_EMBEDDING_SIZES:
            self.embedding_sizes = list(IMMUNEBUILDER_EMBEDDING_SIZES[self.variant])

    def validate(self) -> None:
        _coerce_field(self, "structure_module", ImmuneBuilderStructureModuleConfig)
        _coerce_field(self, "refinement", ImmuneBuilderRefinementConfig)
        super().validate()
        if self.variant not in IMMUNEBUILDER_VARIANTS:
            fail("value_invalid", RequestRef("variant", str(self.variant)), supported=IMMUNEBUILDER_VARIANTS)
        if not isinstance(self.embedding_sizes, list) or not self.embedding_sizes:
            fail("value_invalid", RequestRef("embedding_sizes", str(self.embedding_sizes)))
        for value in self.embedding_sizes:
            if not isinstance(value, int) or isinstance(value, bool) or value < 2:
                fail("value_invalid", RequestRef("embedding_sizes", str(value)), minimum=2)
        if not isinstance(self.structure_module, ImmuneBuilderStructureModuleConfig):
            fail("value_invalid", RequestRef("structure_module", str(type(self.structure_module).__name__)))
        self.structure_module.validate()
        if not isinstance(self.refinement, ImmuneBuilderRefinementConfig):
            fail("value_invalid", RequestRef("refinement", str(type(self.refinement).__name__)))
        self.refinement.validate()


class ABodyBuilder2Config(ImmuneBuilderConfig):
    r"""Configuration for ABodyBuilder2 antibody structure prediction."""

    variant: Literal["antibody"] = "antibody"


class NanoBodyBuilder2Config(ImmuneBuilderConfig):
    r"""Configuration for NanoBodyBuilder2 nanobody structure prediction."""

    variant: Literal["nanobody"] = "nanobody"


class TCRBuilder2Config(ImmuneBuilderConfig):
    r"""Configuration for TCRBuilder2 T-cell receptor structure prediction with original weights."""

    variant: Literal["tcr"] = "tcr"


class TCRBuilder2PlusConfig(ImmuneBuilderConfig):
    r"""Configuration for TCRBuilder2+ T-cell receptor structure prediction."""

    variant: Literal["tcr_plus"] = "tcr_plus"


class ImmuneBuilderProcessorConfig(Config):
    r"""
    Configure ImmuneBuilder input preparation.

    Attributes:
        variant: Model variant whose chain layout and output representation are prepared.
    """

    variant: Literal["antibody", "nanobody", "tcr", "tcr_plus"] = "antibody"

    def validate(self) -> None:
        super().validate()
        if self.variant not in IMMUNEBUILDER_VARIANTS:
            fail("value_invalid", RequestRef("variant", str(self.variant)), supported=IMMUNEBUILDER_VARIANTS)
