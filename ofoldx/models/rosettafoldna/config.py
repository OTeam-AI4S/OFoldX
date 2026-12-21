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

r"""Configuration for RoseTTAFold2NA."""

from __future__ import annotations

from chanfig import Config

from ...chemistry.profile import NTOTALDOFS
from ...data.tokenization import TOKENS
from ...errors import RequestRef, fail

#: Number of template torsion feature channels emitted by the processor.
TEMPLATE_TORSION_CHANNELS: int = 3 * NTOTALDOFS


def clustered_msa_feature_size() -> int:
    r"""Return the clustered-MSA feature width for the canonical token vocabulary."""
    return 2 * len(TOKENS) + 4


def extra_msa_feature_size() -> int:
    r"""Return the extra-MSA feature width for the canonical token vocabulary."""
    return len(TOKENS) + 3


def template_1d_feature_size() -> int:
    r"""Return the one-dimensional template feature width: token one-hot plus confidence."""
    return len(TOKENS) + 1


def template_2d_feature_size() -> int:
    r"""Return the required two-dimensional template feature width."""
    return 44


def template_torsion_feature_size() -> int:
    r"""Return the required template torsion feature width."""
    return TEMPLATE_TORSION_CHANNELS


class RosettaFoldNASe3Config(Config):
    r"""
    Configure an SE(3) transformer stack used by the iterative track or refiner.

    Attributes:
        num_blocks: Number of SE(3) graph layers.
        hidden_size: Width of each hidden irreducible representation.
        num_degrees: Maximum interaction order plus one.
        num_attention_heads: Number of attention heads.
        channel_reduction_factor: Channel divisibility factor for attention heads.
        input_scalar_size: Number of invariant input channels.
        output_scalar_size: Number of invariant output channels.
        input_vector_size: Number of vector input channels.
        output_vector_size: Number of vector output channels.
        edge_size: Number of invariant edge channels.
    """

    num_blocks: int = 1
    hidden_size: int = 32
    num_degrees: int = 2
    num_attention_heads: int = 4
    channel_reduction_factor: int = 4
    input_scalar_size: int = 64
    output_scalar_size: int = 64
    input_vector_size: int = 3
    output_vector_size: int = 2
    edge_size: int = 64

    def to_kwargs(
        self,
        *,
        extra_invariant_channels: int = 0,
        extra_vector_channels: int = 0,
    ) -> dict[str, int]:
        r"""Return keyword arguments accepted by the shared SE(3) transformer wrapper."""
        return {
            "num_blocks": self.num_blocks,
            "hidden_size": self.hidden_size,
            "num_degrees": self.num_degrees,
            "num_attention_heads": self.num_attention_heads,
            "channel_reduction_factor": self.channel_reduction_factor,
            "input_scalar_size": self.input_scalar_size + extra_invariant_channels,
            "output_scalar_size": self.output_scalar_size,
            "input_vector_size": self.input_vector_size + extra_vector_channels,
            "output_vector_size": self.output_vector_size,
            "edge_size": self.edge_size,
        }

    def validate(self) -> None:
        r"""Validate SE(3)-Transformer channel and head sizes."""
        super().validate()
        positive = (
            "num_blocks",
            "hidden_size",
            "num_degrees",
            "num_attention_heads",
            "channel_reduction_factor",
            "input_scalar_size",
            "output_scalar_size",
            "edge_size",
        )
        for name in positive:
            value = getattr(self, name)
            if value < 1:
                fail("value_invalid", RequestRef(name, str(value)), minimum=1)
        for name in ("input_vector_size", "output_vector_size"):
            value = getattr(self, name)
            if value < 0:
                fail("value_invalid", RequestRef(name, str(value)), minimum=0)


class RosettaFoldNALoaderConfig(Config):
    r"""
    Configure MSA and template limits.

    Attributes:
        num_templates: Maximum number of template slots (upstream inference cap of four);
            no-template preparation emits one canonical blank slot while supplied evidence
            fills between one and this many slots.
        max_latent_rows: Maximum number of clustered MSA rows, including the query.
        max_extra_rows: Maximum number of extra MSA rows.
        msa_mask: Probability of masking clustered MSA tokens. Defaults to ``0.0``
            for deterministic prediction preparation; set to ``0.15`` for upstream
            training masking.
    """

    num_templates: int = 4
    max_latent_rows: int = 256
    max_extra_rows: int = 2048
    msa_mask: float = 0.0

    def validate(self) -> None:
        r"""Validate MSA, template, and masking limits."""
        super().validate()
        for name in ("num_templates", "max_latent_rows", "max_extra_rows"):
            value = getattr(self, name)
            if value < 1:
                fail("value_invalid", RequestRef(name, str(value)), minimum=1)
        if not 0.0 <= self.msa_mask <= 1.0:
            fail("value_invalid", RequestRef("msa_mask", str(self.msa_mask)), bounds=(0.0, 1.0))


class RosettaFoldNAConfig(Config):
    r"""
    Configure the [`RosettaFoldNAModel`][ofoldx.models.rosettafoldna.RosettaFoldNAModel].

    The defaults configure the protein-nucleic acid complex inference architecture.

    Attributes:
        num_extra_blocks: Number of extra-MSA update blocks.
        num_main_blocks: Number of seed-MSA update blocks.
        num_refinement_blocks: Number of all-atom SE(3) refinement blocks.
        msa_size: Width of the seed MSA representation.
        extra_msa_size: Width of the extra MSA representation.
        pair_size: Width of the pair representation.
        template_size: Width of the template pair representation.
        state_size: Width of the single-state track and 1D structural features.
        template_1d_channels: Number of template 1D feature channels (72 token classes plus confidence).
        template_2d_channels: Number of template 2D feature channels.
        template_torsion_channels: Number of template torsion feature channels.
        num_msa_attention_heads: Number of MSA attention heads.
        num_pair_attention_heads: Number of pair attention heads.
        num_template_attention_heads: Number of template attention heads.
        hidden_size: Hidden width of MSA and pair attention.
        template_hidden_size: Hidden width of template attention.
        num_template_blocks: Number of template pair-update blocks.
        template_dropout: Dropout probability inside template blocks.
        extra_msa_hidden_size: Hidden width of extra-MSA attention.
        refiner_top_k: Number of nearest-neighbor edges in the refiner graph.
        relative_position_min: Minimum relative token position bucket.
        relative_position_max: Maximum relative token position bucket.
        dropout: Dropout probability for main blocks and prediction heads.
        lennard_jones_linear_fraction: Linearized Lennard-Jones switch as a fraction of sigma.
        num_distogram_bins: Number of distogram output bins.
        num_plddt_bins: Number of per-token lDDT output bins.
        num_pae_bins: Number of predicted-aligned-error output bins.
        track_se3: SE(3) configuration for the iterative extra and main blocks.
        refiner_se3: SE(3) configuration for the all-atom refiner.
        loader: MSA and template preparation configuration.
        num_recycles: Default number of recycling cycles, including the initial pass.
    """

    num_extra_blocks: int = 4
    num_main_blocks: int = 32
    num_refinement_blocks: int = 4
    msa_size: int = 256
    extra_msa_size: int = 64
    pair_size: int = 128
    template_size: int = 64
    state_size: int = 64
    template_1d_channels: int = template_1d_feature_size()
    template_2d_channels: int = template_2d_feature_size()
    template_torsion_channels: int = template_torsion_feature_size()
    num_msa_attention_heads: int = 8
    num_pair_attention_heads: int = 4
    num_template_attention_heads: int = 4
    hidden_size: int = 32
    template_hidden_size: int = 64
    num_template_blocks: int = 2
    template_dropout: float = 0.25
    extra_msa_hidden_size: int = 8
    refiner_top_k: int = 128
    relative_position_min: int = -32
    relative_position_max: int = 32
    dropout: float = 0.0
    lennard_jones_linear_fraction: float = 0.75
    num_distogram_bins: int = 37
    num_plddt_bins: int = 50
    num_pae_bins: int = 64
    track_se3: RosettaFoldNASe3Config = RosettaFoldNASe3Config()
    refiner_se3: RosettaFoldNASe3Config = RosettaFoldNASe3Config(num_blocks=2)
    loader: RosettaFoldNALoaderConfig = RosettaFoldNALoaderConfig()
    num_recycles: int = 10

    def validate(self) -> None:
        super().validate()
        for name in ("num_extra_blocks", "num_main_blocks", "num_refinement_blocks", "num_template_blocks"):
            value = getattr(self, name)
            if value < 0:
                fail("value_invalid", RequestRef(name, str(value)), minimum=0)
        if self.num_extra_blocks + self.num_main_blocks < 1:
            fail("value_invalid", RequestRef("num_main_blocks", str(self.num_main_blocks)), minimum=1)
        for name in (
            "msa_size",
            "extra_msa_size",
            "pair_size",
            "template_size",
            "state_size",
            "template_1d_channels",
            "template_2d_channels",
            "template_torsion_channels",
            "num_msa_attention_heads",
            "num_pair_attention_heads",
            "num_template_attention_heads",
            "hidden_size",
            "template_hidden_size",
            "extra_msa_hidden_size",
            "refiner_top_k",
            "num_distogram_bins",
        ):
            value = getattr(self, name)
            if value < 1:
                fail("value_invalid", RequestRef(name, str(value)), minimum=1)
        for name in ("num_plddt_bins", "num_pae_bins"):
            value = getattr(self, name)
            if value < 2:
                fail("value_invalid", RequestRef(name, str(value)), minimum=2)
        if self.relative_position_min > self.relative_position_max:
            fail(
                "value_invalid",
                RequestRef("relative_position_min", str(self.relative_position_min)),
                maximum=self.relative_position_max,
            )
        for name in ("dropout", "template_dropout"):
            value = getattr(self, name)
            if not 0.0 <= value < 1.0:
                fail("value_invalid", RequestRef(name, str(value)), bounds=(0.0, 1.0))
        if self.lennard_jones_linear_fraction <= 0.0:
            fail("value_invalid", RequestRef("lennard_jones_linear_fraction", str(self.lennard_jones_linear_fraction)))
        for name, expected in (
            ("template_1d_channels", template_1d_feature_size()),
            ("template_2d_channels", template_2d_feature_size()),
            ("template_torsion_channels", template_torsion_feature_size()),
        ):
            value = getattr(self, name)
            if value != expected:
                fail("value_invalid", RequestRef(name, str(value)), expected=expected)
        if self.refiner_se3.output_scalar_size != self.state_size:
            fail(
                "value_invalid",
                RequestRef("refiner_se3.output_scalar_size", str(self.refiner_se3.output_scalar_size)),
                expected=self.state_size,
            )
        if self.track_se3.output_scalar_size != self.state_size:
            fail(
                "value_invalid",
                RequestRef("track_se3.output_scalar_size", str(self.track_se3.output_scalar_size)),
                expected=self.state_size,
            )
        self.loader.validate()
        self.track_se3.validate()
        self.refiner_se3.validate()
        if self.num_recycles < 1:
            fail("value_invalid", RequestRef("num_recycles", str(self.num_recycles)), minimum=1)


class RosettaFoldNAProcessorConfig(Config):
    r"""
    Configure RoseTTAFold2NA input processing.

    Attributes:
        loader: MSA, masking, and template slot configuration.
        augment_reference_positions: Whether reference-conformer embedding draws its
            seed from the caller generator stream. MSA sampling/masking, template
            realignment, and blank-template noise always draw from the caller stream.
        max_msa_depth: Maximum number of input MSA rows, including the query (upstream
            inference ``MAXSEQ`` of 2048).
        max_templates: Maximum number of supplied templates per protein chain; zero
            selects one canonical blank slot. No-template preparation always emits one
            canonical blank slot regardless of this limit.
        min_evidence_chain_length: Minimum polymer length eligible for MSA evidence pairing.
        seed: Deterministic seed for missing-reference embedding and the default preparation
            stream used when no caller generator is supplied or randomization is disabled.
        random_noise: Noise amplitude applied to blank template coordinates.
        template_1d_channels: Width of prepared template 1D features (token classes plus confidence).
        template_2d_channels: Width of prepared template 2D features.
        template_torsion_channels: Width of prepared template torsion features.
    """

    loader: RosettaFoldNALoaderConfig = RosettaFoldNALoaderConfig()
    augment_reference_positions: bool = True
    max_msa_depth: int = 2048
    max_templates: int = 4
    min_evidence_chain_length: int = 5
    seed: int = 1016
    random_noise: float = 5.0
    template_1d_channels: int = template_1d_feature_size()
    template_2d_channels: int = template_2d_feature_size()
    template_torsion_channels: int = template_torsion_feature_size()

    def validate(self) -> None:
        r"""Validate input-processing limits, random amplitudes, and template feature widths."""
        super().validate()
        self.loader.validate()
        if self.max_templates < 0 or self.max_templates > self.loader.num_templates:
            fail(
                "value_invalid",
                RequestRef("max_templates", str(self.max_templates)),
                bounds=(0, self.loader.num_templates),
            )
        if self.max_msa_depth < 1:
            fail("value_invalid", RequestRef("max_msa_depth", str(self.max_msa_depth)), minimum=1)
        if self.min_evidence_chain_length < 1:
            fail(
                "value_invalid",
                RequestRef("min_evidence_chain_length", str(self.min_evidence_chain_length)),
                minimum=1,
            )
        if self.random_noise < 0.0:
            fail("value_invalid", RequestRef("random_noise", str(self.random_noise)), minimum=0.0)
        for name, expected in (
            ("template_1d_channels", template_1d_feature_size()),
            ("template_2d_channels", template_2d_feature_size()),
            ("template_torsion_channels", template_torsion_feature_size()),
        ):
            value = getattr(self, name)
            if value != expected:
                fail("value_invalid", RequestRef(name, str(value)), expected=expected)
