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

r"""Configuration for RhoFold+."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

from chanfig import Config

from ...errors import RequestRef, fail


def _require_positive_int(value: Any, name: str) -> None:
    r"""Validate a positive integer configuration field."""
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        fail("value_invalid", RequestRef(name, str(value)), minimum=1)


_RHO_SEED_MAX = 2**31 - 1


def _require_seed(value: Any, name: str) -> None:
    r"""Validate a reference-conformer seed accepted by RDKit's signed 32-bit randomSeed."""
    if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= _RHO_SEED_MAX:
        fail("value_invalid", RequestRef(name, str(value)), minimum=0, maximum=_RHO_SEED_MAX)


def _require_positive_float(value: Any, name: str) -> None:
    r"""Validate a finite positive numeric configuration field."""
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)) or value <= 0:
        fail("value_invalid", RequestRef(name, str(value)), minimum=0.0)


def _require_nonnegative_float(value: Any, name: str) -> None:
    r"""Validate a finite nonnegative numeric configuration field."""
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)) or value < 0:
        fail("value_invalid", RequestRef(name, str(value)), minimum=0.0)


def _require_bool(value: Any, name: str) -> None:
    r"""Validate a boolean configuration field."""
    if not isinstance(value, bool):
        fail("value_invalid", RequestRef(name, str(value)))


def _validate_fields(config: Config, rules: dict[str, Callable[[Any, str], None]], prefix: str) -> None:
    r"""Apply a validation rule to every named field of a nested configuration."""
    for field_name, rule in rules.items():
        rule(getattr(config, field_name), f"{prefix}.{field_name}")


def _coerce_field(config: Config, name: str, field_type: type[Config]) -> None:
    r"""Restore the declared nested configuration type after partial mapping updates."""
    value = getattr(config, name)
    if not isinstance(value, field_type):
        setattr(config, name, field_type(dict(value)))


class RhoFoldRnaFmConfig(Config):
    r"""
    Configure the RNA-FM encoder attached to the MSA embedder.

    Attributes:
        enabled: Whether the frozen RNA-FM encoder is instantiated and applied.
        hidden_size: Width of the RNA-FM residue representation.
        num_blocks: Number of transformer encoder blocks.
        num_attention_heads: Number of self-attention heads per layer.
        intermediate_size: Width of each feed-forward intermediate projection.
        max_positions: Maximum supported sequence length for learned positional embeddings.
    """

    enabled: bool = True
    hidden_size: int = 640
    num_blocks: int = 12
    num_attention_heads: int = 20
    intermediate_size: int = 5120
    max_positions: int = 1024

    def validate(self) -> None:
        super().validate()
        _validate_fields(
            self,
            {
                "enabled": _require_bool,
                "hidden_size": _require_positive_int,
                "num_blocks": _require_positive_int,
                "num_attention_heads": _require_positive_int,
                "intermediate_size": _require_positive_int,
                "max_positions": _require_positive_int,
            },
            "msa_embedder.rna_fm",
        )
        if self.hidden_size % self.num_attention_heads:
            fail(
                "value_invalid",
                RequestRef("msa_embedder.rna_fm.num_attention_heads", str(self.num_attention_heads)),
                hidden_size=self.hidden_size,
            )


class RhoFoldMsaEmbedderConfig(Config):
    r"""
    Configure the MSA and pair input embedders.

    Attributes:
        max_positions: Maximum supported RNA length for learned MSA positional embeddings.
        pair_position_dropout: Dropout probability on pair positional encodings.
        rna_fm: Frozen RNA-FM encoder configuration.
    """

    max_positions: int = 4096
    pair_position_dropout: float = 0.0
    rna_fm: RhoFoldRnaFmConfig = RhoFoldRnaFmConfig()

    def validate(self) -> None:
        _coerce_field(self, "rna_fm", RhoFoldRnaFmConfig)
        super().validate()
        _validate_fields(
            self,
            {
                "max_positions": _require_positive_int,
                "pair_position_dropout": _require_nonnegative_float,
            },
            "msa_embedder",
        )
        if self.pair_position_dropout >= 1.0:
            fail(
                "value_invalid",
                RequestRef("msa_embedder.pair_position_dropout", str(self.pair_position_dropout)),
                maximum=1.0,
            )
        self.rna_fm.validate()


class RhoFoldRecyclingEmbedderConfig(Config):
    r"""
    Configure the recycling embedder.

    Attributes:
        min_bin: Smallest squared-distance bin edge in angstroms.
        max_bin: Largest squared-distance bin edge in angstroms.
        num_distogram_bins: Number of squared-distance bins.
    """

    min_bin: float = 2.0
    max_bin: float = 40.0
    num_distogram_bins: int = 40

    def validate(self) -> None:
        super().validate()
        _validate_fields(
            self,
            {
                "min_bin": _require_nonnegative_float,
                "max_bin": _require_positive_float,
                "num_distogram_bins": _require_positive_int,
            },
            "recycling_embedder",
        )
        if self.min_bin >= self.max_bin:
            fail(
                "value_invalid",
                RequestRef("recycling_embedder.min_bin", str(self.min_bin)),
                maximum=self.max_bin,
            )


class RhoFoldEncoderConfig(Config):
    r"""
    Configure the recycled Evoformer-style encoder.

    Attributes:
        msa_attention_head_size: Per-head MSA attention width.
        outer_product_hidden_size: Hidden width of the MSA outer-product mean.
        outer_product_epsilon: Normalization epsilon of the outer-product mean.
        outer_product_projection_bias: Whether left and right outer-product projections carry biases.
        triangle_multiplication_hidden_size: Hidden width of triangle multiplication.
        triangle_attention_head_size: Per-head triangle-attention width.
        triangle_projection_bias: Whether triangle multiplication and attention projections carry biases.
        num_msa_attention_heads: Number of MSA attention heads.
        num_triangle_attention_heads: Number of triangle-attention heads.
        num_blocks: Number of encoder blocks.
        expansion: Feed-forward expansion factor.
        checkpoint_group_size: Number of blocks per activation-checkpoint group.
    """

    msa_attention_head_size: int = 32
    outer_product_hidden_size: int = 32
    outer_product_epsilon: float = 1e-3
    outer_product_projection_bias: bool = True
    triangle_multiplication_hidden_size: int = 128
    triangle_attention_head_size: int = 32
    triangle_projection_bias: bool = True
    num_msa_attention_heads: int = 8
    num_triangle_attention_heads: int = 4
    num_blocks: int = 12
    expansion: int = 4
    checkpoint_group_size: int = 1

    def validate(self) -> None:
        super().validate()
        _validate_fields(
            self,
            {
                "msa_attention_head_size": _require_positive_int,
                "outer_product_hidden_size": _require_positive_int,
                "outer_product_epsilon": _require_positive_float,
                "outer_product_projection_bias": _require_bool,
                "triangle_multiplication_hidden_size": _require_positive_int,
                "triangle_attention_head_size": _require_positive_int,
                "triangle_projection_bias": _require_bool,
                "num_msa_attention_heads": _require_positive_int,
                "num_triangle_attention_heads": _require_positive_int,
                "num_blocks": _require_positive_int,
                "expansion": _require_positive_int,
                "checkpoint_group_size": _require_positive_int,
            },
            "encoder",
        )


class RhoFoldRefinerConfig(Config):
    r"""
    Configure the post-structure E(3)-equivariant refinement network.

    Attributes:
        enabled: Whether the refinement network is instantiated and applied.
        hidden_size: Hidden feature width.
        use_position_embeddings: Whether learned nucleotide position embeddings are added.
        num_blocks: Number of E(3)-equivariant blocks per refinement stage.
        num_stages: Number of alternating atom-axis and residue-axis refinement stages.
        max_positions: Maximum learned position-embedding capacity of the refiner.
        message_size: Hidden width of equivariant edge messages.
        coordinate_norm_epsilon: Stabilization epsilon of coordinate normalization.
    """

    enabled: bool = True
    hidden_size: int = 64
    use_position_embeddings: bool = True
    num_blocks: int = 4
    num_stages: int = 4
    max_positions: int = 4096
    message_size: int = 32
    coordinate_norm_epsilon: float = 1e-8

    def validate(self) -> None:
        super().validate()
        _validate_fields(
            self,
            {
                "enabled": _require_bool,
                "hidden_size": _require_positive_int,
                "use_position_embeddings": _require_bool,
                "num_blocks": _require_positive_int,
                "num_stages": _require_positive_int,
                "max_positions": _require_positive_int,
                "message_size": _require_positive_int,
                "coordinate_norm_epsilon": _require_positive_float,
            },
            "structure_module.refiner",
        )


class RhoFoldStructureModuleConfig(Config):
    r"""
    Configure the invariant-point-attention structure module.

    Attributes:
        head_size: Per-head invariant-point-attention width.
        angle_resnet_hidden_size: Width of the torsion-angle ResNet.
        num_attention_heads: Number of invariant-point-attention heads.
        num_query_key_points: Number of query/key points per attention head.
        num_value_points: Number of value points per attention head.
        num_blocks: Number of recurrent structure-module blocks.
        num_transition_blocks: Number of transition layers per block.
        num_angle_resnet_blocks: Number of torsion-angle ResNet blocks.
        num_angles: Number of torsion sine/cosine pairs predicted per residue.
        translation_scale: Translation scaling factor applied to output frames.
        epsilon: Small numerical constant used for point normalization.
        masking_value: Large negative attention bias used for masked residue pairs.
        coordinate_epsilon: Axis-normalization epsilon of the RNA coordinate converter.
        num_atom_slots: Number of per-residue all-atom coordinate slots.
        refiner: Post-structure refinement network configuration.
    """

    head_size: int = 16
    angle_resnet_hidden_size: int = 128
    num_attention_heads: int = 12
    num_query_key_points: int = 4
    num_value_points: int = 8
    num_blocks: int = 8
    num_transition_blocks: int = 1
    num_angle_resnet_blocks: int = 2
    num_angles: int = 6
    translation_scale: float = 10.0
    epsilon: float = 1e-8
    masking_value: float = 1e5
    coordinate_epsilon: float = 1e-4
    num_atom_slots: int = 23
    refiner: RhoFoldRefinerConfig = RhoFoldRefinerConfig()

    def validate(self) -> None:
        _coerce_field(self, "refiner", RhoFoldRefinerConfig)
        super().validate()
        _validate_fields(
            self,
            {
                "head_size": _require_positive_int,
                "angle_resnet_hidden_size": _require_positive_int,
                "num_attention_heads": _require_positive_int,
                "num_query_key_points": _require_positive_int,
                "num_value_points": _require_positive_int,
                "num_blocks": _require_positive_int,
                "num_transition_blocks": _require_positive_int,
                "num_angle_resnet_blocks": _require_positive_int,
                "num_angles": _require_positive_int,
                "translation_scale": _require_positive_float,
                "epsilon": _require_positive_float,
                "masking_value": _require_positive_float,
                "coordinate_epsilon": _require_positive_float,
                "num_atom_slots": _require_positive_int,
            },
            "structure_module",
        )
        if self.num_angles != 6:
            fail(
                "value_invalid",
                RequestRef("structure_module.num_angles", str(self.num_angles)),
                expected=6,
            )
        if self.num_atom_slots < 23:
            fail(
                "value_invalid",
                RequestRef("structure_module.num_atom_slots", str(self.num_atom_slots)),
                minimum=23,
            )
        _coerce_field(self, "refiner", RhoFoldRefinerConfig)
        self.refiner.validate()
        if (
            self.refiner.enabled
            and self.refiner.use_position_embeddings
            and self.refiner.max_positions < self.num_atom_slots
        ):
            fail(
                "value_invalid",
                RequestRef("structure_module.refiner.max_positions", str(self.refiner.max_positions)),
                minimum=self.num_atom_slots,
            )


class RhoFoldPlddtHeadConfig(Config):
    r"""
    Configure the per-residue pLDDT prediction head.

    Attributes:
        num_plddt_bins: Number of pLDDT output bins.
    """

    num_plddt_bins: int = 50

    def validate(self) -> None:
        super().validate()
        _validate_fields(self, {"num_plddt_bins": _require_positive_int}, "heads.plddt")


class RhoFoldSecondaryStructureHeadConfig(Config):
    r"""
    Configure the secondary-structure map prediction head.

    Attributes:
        num_classes: Number of secondary-structure output classes; must be one.
        expansion: Hidden expansion factor of the feed-forward head.
        dropout: Dropout probability inside the feed-forward head.
    """

    num_classes: int = 1
    expansion: int = 4
    dropout: float = 0.1

    def validate(self) -> None:
        super().validate()
        _validate_fields(
            self,
            {
                "num_classes": _require_positive_int,
                "expansion": _require_positive_int,
                "dropout": _require_nonnegative_float,
            },
            "heads.secondary_structure",
        )
        if self.num_classes != 1:
            fail(
                "value_invalid",
                RequestRef("heads.secondary_structure.num_classes", str(self.num_classes)),
                expected=1,
            )
        if self.dropout >= 1.0:
            fail(
                "value_invalid",
                RequestRef("heads.secondary_structure.dropout", str(self.dropout)),
                maximum=1.0,
            )


class RhoFoldDistanceHeadConfig(Config):
    r"""
    Configure the three pairwise distance-map prediction heads.

    Attributes:
        num_distogram_bins: Number of distance output bins per atom channel.
        expansion: Hidden expansion factor of each feed-forward head.
        dropout: Dropout probability inside each feed-forward head.
    """

    num_distogram_bins: int = 40
    expansion: int = 4
    dropout: float = 0.1

    def validate(self) -> None:
        super().validate()
        _validate_fields(
            self,
            {
                "num_distogram_bins": _require_positive_int,
                "expansion": _require_positive_int,
                "dropout": _require_nonnegative_float,
            },
            "heads.distance",
        )
        if self.dropout >= 1.0:
            fail(
                "value_invalid",
                RequestRef("heads.distance.dropout", str(self.dropout)),
                maximum=1.0,
            )


class RhoFoldHeadsConfig(Config):
    r"""
    Configure the confidence, secondary-structure, and distance heads.

    Attributes:
        plddt: Per-residue pLDDT head configuration.
        secondary_structure: Secondary-structure map head configuration.
        distance: Three-channel pairwise distance head configuration.
    """

    plddt: RhoFoldPlddtHeadConfig = RhoFoldPlddtHeadConfig()
    secondary_structure: RhoFoldSecondaryStructureHeadConfig = RhoFoldSecondaryStructureHeadConfig()
    distance: RhoFoldDistanceHeadConfig = RhoFoldDistanceHeadConfig()

    def validate(self) -> None:
        _coerce_field(self, "plddt", RhoFoldPlddtHeadConfig)
        _coerce_field(self, "secondary_structure", RhoFoldSecondaryStructureHeadConfig)
        _coerce_field(self, "distance", RhoFoldDistanceHeadConfig)
        super().validate()
        self.plddt.validate()
        self.secondary_structure.validate()
        self.distance.validate()


class RhoFoldConfig(Config):
    r"""
    Configure the [`RhoFoldModel`][ofoldx.models.rhofold.RhoFoldModel] graph.

    Attributes:
        msa_size: Width of the MSA representation shared by the embedder, recycling embedder,
            and encoder.
        pair_size: Width of the pair representation shared by the embedder, recycling embedder,
            encoder, structure module, and pairwise heads.
        single_size: Width of the single representation shared by the encoder, structure module,
            and pLDDT head.
        num_recycles: Number of trunk recycling cycles.
        msa_depth: Maximum number of MSA rows consumed by one recycling cycle.
        msa_embedder: MSA and pair input embedder configuration.
        recycling_embedder: Recycling embedder configuration.
        encoder: Recycled Evoformer-style encoder configuration.
        structure_module: Structure module and refinement configuration.
        heads: Confidence, secondary-structure, and distance head configuration.

    Examples:
        >>> from ofoldx.models.rhofold import RhoFoldConfig
        >>> config = RhoFoldConfig()
        >>> config.num_recycles
        10
    """

    msa_size: int = 256
    pair_size: int = 128
    single_size: int = 384
    num_recycles: int = 10
    msa_depth: int = 128
    msa_embedder: RhoFoldMsaEmbedderConfig = RhoFoldMsaEmbedderConfig()
    recycling_embedder: RhoFoldRecyclingEmbedderConfig = RhoFoldRecyclingEmbedderConfig()
    encoder: RhoFoldEncoderConfig = RhoFoldEncoderConfig()
    structure_module: RhoFoldStructureModuleConfig = RhoFoldStructureModuleConfig()
    heads: RhoFoldHeadsConfig = RhoFoldHeadsConfig()

    def validate(self) -> None:
        _coerce_field(self, "msa_embedder", RhoFoldMsaEmbedderConfig)
        _coerce_field(self, "recycling_embedder", RhoFoldRecyclingEmbedderConfig)
        _coerce_field(self, "encoder", RhoFoldEncoderConfig)
        _coerce_field(self, "structure_module", RhoFoldStructureModuleConfig)
        _coerce_field(self, "heads", RhoFoldHeadsConfig)
        super().validate()
        _require_positive_int(self.msa_size, "msa_size")
        _require_positive_int(self.pair_size, "pair_size")
        _require_positive_int(self.single_size, "single_size")
        _require_positive_int(self.num_recycles, "num_recycles")
        _require_positive_int(self.msa_depth, "msa_depth")
        if self.pair_size % 4:
            fail(
                "value_invalid",
                RequestRef("pair_size", str(self.pair_size)),
                multiple_of=4,
            )
        self.msa_embedder.validate()
        self.recycling_embedder.validate()
        self.encoder.validate()
        self.structure_module.validate()
        self.heads.validate()


class RhoFoldProcessorConfig(Config):
    r"""
    Configure RhoFold+ input processing.

    Attributes:
        max_msa_depth: Maximum number of MSA rows, including the query, passed to the model.
        single_sequence: Whether to ignore supplied MSA rows and fold the query sequence alone.
        seed: Seed in ``[0, 2**31 - 1]`` used to embed missing reference conformers during
            preparation. The bound matches RDKit's signed 32-bit ``randomSeed``.
        relax: Whether optional coordinate relaxation is requested after decoding. Relaxation is
            an opt-in OFoldX adaptation; when true, ``amber_relax`` must also be true.
        relax_steps: Maximum number of OpenMM energy-minimization iterations.
        relax_energy_tolerance: OpenMM energy tolerance in kJ/mol for optional relaxation.
        amber_relax: Whether to request OpenMM/Amber RNA relaxation when available. Ignored when
            ``relax`` is false; must be true when ``relax`` is true.
    """

    max_msa_depth: int = 128
    single_sequence: bool = False
    seed: int = 1016
    relax: bool = False
    relax_steps: int = 1000
    relax_energy_tolerance: float = 2.39
    amber_relax: bool = True

    def validate(self) -> None:
        super().validate()
        _require_positive_int(self.max_msa_depth, "max_msa_depth")
        _require_bool(self.single_sequence, "single_sequence")
        _require_seed(self.seed, "seed")
        _require_bool(self.relax, "relax")
        _require_positive_int(self.relax_steps, "relax_steps")
        _require_positive_float(self.relax_energy_tolerance, "relax_energy_tolerance")
        _require_bool(self.amber_relax, "amber_relax")
        if self.relax and not self.amber_relax:
            fail(
                "value_invalid",
                RequestRef("amber_relax", "False"),
                relax=True,
                supported="Amber relaxation through OpenMM",
            )
