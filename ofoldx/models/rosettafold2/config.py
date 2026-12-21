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

r"""Configuration for RoseTTAFold2."""

from __future__ import annotations

from chanfig import Config

from ...data.tokenization import TOKENS
from ...errors import RequestRef, fail

#: Number of backbone and side-chain torsion pairs predicted per residue.
NUM_TORSIONS: int = 10

#: Number of template torsion feature channels emitted by the processor.
TEMPLATE_TORSION_CHANNELS: int = 3 * NUM_TORSIONS


def clustered_msa_feature_size() -> int:
    r"""Return the clustered-MSA feature width for the canonical token vocabulary."""
    return 2 * len(TOKENS) + 4


def extra_msa_feature_size() -> int:
    r"""Return the extra-MSA feature width for the canonical token vocabulary."""
    return len(TOKENS) + 3


def template_1d_feature_size() -> int:
    r"""Return the one-dimensional template feature width: token classes plus confidence."""
    return len(TOKENS) + 1


def template_2d_feature_size() -> int:
    r"""Return the upstream 44-channel two-dimensional template feature width."""
    return 44


def template_torsion_feature_size() -> int:
    r"""Return the template torsion feature width."""
    return TEMPLATE_TORSION_CHANNELS


def _validate_symmetry(group: str) -> None:
    r"""Require a supported symmetry group or pseudo-symmetry label."""
    if not isinstance(group, str) or not (
        group in {"T", "O", "I"} or (group[:1] in {"C", "D"} and group[1:].isdigit() and int(group[1:]) >= 1)
    ):
        fail("value_invalid", RequestRef("symmetry", repr(group)))


class RosettaFold2Se3Config(Config):
    r"""
    Configure one SE(3)-equivariant graph transformer stack used by RoseTTAFold2.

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
    hidden_size: int = 48
    num_degrees: int = 2
    num_attention_heads: int = 4
    channel_reduction_factor: int = 4
    input_scalar_size: int = 32
    output_scalar_size: int = 32
    input_vector_size: int = 2
    output_vector_size: int = 2
    edge_size: int = 32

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
        for name in (
            "num_blocks",
            "hidden_size",
            "num_attention_heads",
            "channel_reduction_factor",
            "input_scalar_size",
            "output_scalar_size",
            "edge_size",
        ):
            value = getattr(self, name)
            if value < 1:
                fail("value_invalid", RequestRef(name, str(value)), minimum=1)
        if self.num_degrees < 2:
            fail("value_invalid", RequestRef("num_degrees", str(self.num_degrees)), minimum=2)
        if self.input_vector_size < 0:
            fail("value_invalid", RequestRef("input_vector_size", str(self.input_vector_size)), minimum=0)
        if self.output_vector_size != 2:
            fail("value_invalid", RequestRef("output_vector_size", str(self.output_vector_size)), expected=2)


class RosettaFold2LoaderConfig(Config):
    r"""
    Configure MSA sampling, template slots, and inference limits.

    Attributes:
        num_templates: Number of template slots.
        max_latent_msa_rows: Maximum number of clustered MSA rows, including the query.
        max_extra_msa_rows: Maximum number of extra MSA rows.
        num_msa_resampling_cycles: Number of MSA resampling cycles stored by preparation.
        template_pair_subcrop: Subcrop size for crop-aligned pair updates; negative disables subcropping.
        block_neighbors: Number of nearest-neighbor pair edges used by iterative update blocks.
        low_vram: Whether to offload MSA features to CPU around pair updates during evaluation.
        cyclize: Whether to apply cyclic relative-position encoding.
        msa_mask: Probability of replacing clustered MSA tokens with masked or sampled amino acids.
        symmetry: Symmetry group of the target asymmetric unit (``C1`` by default).
        symmetry_radius: Base radial scale used to place symmetry-group copies.
    """

    num_templates: int = 4
    max_latent_msa_rows: int = 256
    max_extra_msa_rows: int = 2048
    num_msa_resampling_cycles: int = 4
    template_pair_subcrop: int = -1
    block_neighbors: int = 1536
    low_vram: bool = False
    cyclize: bool = False
    msa_mask: float = 0.0
    symmetry: str = "C1"
    symmetry_radius: float = 1.0

    def validate(self) -> None:
        r"""Validate MSA, template, and inference limits."""
        super().validate()
        for name in ("num_templates", "max_latent_msa_rows", "max_extra_msa_rows", "num_msa_resampling_cycles"):
            value = getattr(self, name)
            if value < 1:
                fail("value_invalid", RequestRef(name, str(value)), minimum=1)
        if not 0.0 <= self.msa_mask <= 1.0:
            fail("value_invalid", RequestRef("msa_mask", str(self.msa_mask)), bounds=(0.0, 1.0))
        if self.symmetry_radius <= 0.0:
            fail("value_invalid", RequestRef("symmetry_radius", str(self.symmetry_radius)), minimum=0.0)
        _validate_symmetry(self.symmetry)


class RosettaFold2Config(Config):
    r"""
    Configure the [`RosettaFold2Model`][ofoldx.models.rosettafold2.RosettaFold2Model].

    The defaults configure the full protein structure prediction architecture.

    Attributes:
        num_extra_blocks: Number of extra-MSA update blocks.
        num_main_blocks: Number of seed-MSA update blocks.
        num_refinement_blocks: Number of shared structure-refiner iterations.
        msa_size: Width of the seed MSA representation.
        extra_msa_size: Width of the extra MSA representation.
        pair_size: Width of the pair representation.
        template_size: Width of the template pair representation.
        template_state_size: Width of the template pair-update state representation.
        state_size: Width of the single-state track and 1D structural features.
        template_1d_channels: Number of template 1D feature channels.
        template_2d_channels: Number of template 2D feature channels.
        template_torsion_channels: Number of template torsion feature channels.
        template_num_blocks: Number of template pair-update blocks.
        template_dropout: Dropout probability in the template embedder.
        radial_size: Number of Gaussian radial-basis distance channels.
        pair_gate_hidden_size: Hidden width of pair state gating.
        extra_msa_attention_head_size: Per-head hidden width in extra-MSA blocks.
        relative_position_range: Symmetric residue-offset range for learned relative positions.
        torsion_hidden_size: Hidden width of the torsion predictor.
        num_torsions: Number of backbone and side-chain torsion pairs predicted per residue; fixed at ten to
            match the shared protein geometry converter.
        num_msa_attention_heads: Number of MSA attention heads.
        num_pair_attention_heads: Number of pair attention heads.
        num_template_attention_heads: Number of template attention heads.
        hidden_size: Per-head hidden width of MSA and pair attention.
        template_hidden_size: Per-head hidden width of template attention.
        dropout: Dropout probability for update blocks and prediction heads.
        num_distance_bins: Number of distogram distance bins.
        num_omega_bins: Number of omega-orientation bins.
        num_theta_bins: Number of theta-orientation bins.
        num_phi_bins: Number of phi bins.
        num_plddt_bins: Number of pLDDT bin logits.
        lddt_hidden_size: Hidden width of the pLDDT head.
        num_pae_bins: Number of predicted-aligned-error bin logits.
        refinement_top_k: Number of nearest-neighbor edges in the refiner graph.
        se3: SE(3) configuration for the iterative extra and main blocks.
        refiner_se3: SE(3) configuration for the structure refiner.
        loader: MSA, template, and cycle preparation configuration.
        num_recycles: Default total number of folding passes, including the initial pass
            (one initial pass plus ``num_recycles - 1`` recycles).
    """

    num_extra_blocks: int = 4
    num_main_blocks: int = 36
    num_refinement_blocks: int = 4
    msa_size: int = 256
    extra_msa_size: int = 64
    pair_size: int = 128
    template_size: int = 64
    template_state_size: int = 32
    state_size: int = 64
    template_1d_channels: int = template_1d_feature_size()
    template_2d_channels: int = template_2d_feature_size()
    template_torsion_channels: int = template_torsion_feature_size()
    template_num_blocks: int = 2
    template_dropout: float = 0.25
    radial_size: int = 64
    pair_gate_hidden_size: int = 16
    extra_msa_attention_head_size: int = 8
    relative_position_range: int = 32
    torsion_hidden_size: int = 128
    num_torsions: int = NUM_TORSIONS
    num_msa_attention_heads: int = 8
    num_pair_attention_heads: int = 4
    num_template_attention_heads: int = 4
    hidden_size: int = 32
    template_hidden_size: int = 32
    dropout: float = 0.0
    num_distance_bins: int = 37
    num_omega_bins: int = 37
    num_theta_bins: int = 37
    num_phi_bins: int = 19
    num_plddt_bins: int = 50
    lddt_hidden_size: int = 128
    num_pae_bins: int = 64
    refinement_top_k: int = 64
    se3: RosettaFold2Se3Config = RosettaFold2Se3Config()
    refiner_se3: RosettaFold2Se3Config = RosettaFold2Se3Config(
        hidden_size=128,
        input_scalar_size=64,
        output_scalar_size=64,
        edge_size=64,
    )
    loader: RosettaFold2LoaderConfig = RosettaFold2LoaderConfig()
    num_recycles: int = 4

    def validate(self) -> None:
        r"""Validate architecture widths, template layouts, SE(3) sizes, and recycle counts."""
        super().validate()
        for name in ("num_extra_blocks", "num_main_blocks", "num_refinement_blocks", "template_num_blocks"):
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
            "template_state_size",
            "state_size",
            "template_1d_channels",
            "template_2d_channels",
            "template_torsion_channels",
            "radial_size",
            "pair_gate_hidden_size",
            "extra_msa_attention_head_size",
            "relative_position_range",
            "torsion_hidden_size",
            "num_torsions",
            "num_msa_attention_heads",
            "num_pair_attention_heads",
            "num_template_attention_heads",
            "hidden_size",
            "template_hidden_size",
            "num_distance_bins",
            "num_omega_bins",
            "num_theta_bins",
            "num_phi_bins",
            "num_plddt_bins",
            "lddt_hidden_size",
            "num_pae_bins",
        ):
            value = getattr(self, name)
            if value < 1:
                fail("value_invalid", RequestRef(name, str(value)), minimum=1)
        if self.refinement_top_k < 0:
            fail("value_invalid", RequestRef("refinement_top_k", str(self.refinement_top_k)), minimum=0)
        for name, expected in (
            ("template_1d_channels", template_1d_feature_size()),
            ("template_2d_channels", template_2d_feature_size()),
            ("template_torsion_channels", template_torsion_feature_size()),
            ("radial_size", 64),
            ("num_distance_bins", 37),
            ("num_omega_bins", 37),
            ("num_theta_bins", 37),
            ("num_phi_bins", 19),
            ("num_plddt_bins", 50),
            ("num_pae_bins", 64),
        ):
            value = getattr(self, name)
            if value != expected:
                fail("value_invalid", RequestRef(name, str(value)), expected=expected)
        if not 0.0 <= self.dropout < 1.0:
            fail("value_invalid", RequestRef("dropout", str(self.dropout)), bounds=(0.0, 1.0))
        if not 0.0 <= self.template_dropout < 1.0:
            fail("value_invalid", RequestRef("template_dropout", str(self.template_dropout)), bounds=(0.0, 1.0))
        if self.num_torsions != NUM_TORSIONS:
            fail(
                "value_invalid",
                RequestRef("num_torsions", str(self.num_torsions)),
                expected=NUM_TORSIONS,
            )
        if self.refiner_se3.output_scalar_size != self.state_size:
            fail(
                "value_invalid",
                RequestRef("refiner_se3.output_scalar_size", str(self.refiner_se3.output_scalar_size)),
                expected=self.state_size,
            )
        if self.se3.input_scalar_size != self.se3.output_scalar_size:
            fail(
                "value_invalid",
                RequestRef("se3.input_scalar_size", str(self.se3.input_scalar_size)),
                expected=self.se3.output_scalar_size,
            )
        if self.refiner_se3.input_scalar_size != self.refiner_se3.output_scalar_size:
            fail(
                "value_invalid",
                RequestRef("refiner_se3.input_scalar_size", str(self.refiner_se3.input_scalar_size)),
                expected=self.refiner_se3.output_scalar_size,
            )
        if self.num_recycles < 1:
            fail("value_invalid", RequestRef("num_recycles", str(self.num_recycles)), minimum=1)
        self.loader.validate()
        self.se3.validate()
        self.refiner_se3.validate()


class RosettaFold2ProcessorConfig(Config):
    r"""
    Configure RoseTTAFold2 input processing.

    Attributes:
        loader: MSA, template, and cycle preparation configuration.
        template_1d_channels: Width of prepared template 1D features.
        template_2d_channels: Width of prepared template 2D features.
        template_torsion_channels: Width of prepared template torsion features.
        augment_reference_positions: Whether reference-conformer embedding draws its seed
            from the caller generator stream.
        max_msa_depth: Maximum number of input MSA rows, including the query.
        max_templates: Maximum number of templates.
        seed: Seed used for reference-conformer embedding, MSA sampling/masking, and
            blank-template coordinate noise.
        chain_index_gap: Residue-index spacing inserted between protein chains.
        random_noise: Uniform noise amplitude for blank template coordinates.
        symmetry: Symmetry group of the target asymmetric unit (``C1`` by default).
    """

    loader: RosettaFold2LoaderConfig = RosettaFold2LoaderConfig()
    template_1d_channels: int = template_1d_feature_size()
    template_2d_channels: int = template_2d_feature_size()
    template_torsion_channels: int = template_torsion_feature_size()
    augment_reference_positions: bool = True
    max_msa_depth: int = 2048
    max_templates: int = 4
    seed: int = 1016
    chain_index_gap: int = 100
    random_noise: float = 5.0
    symmetry: str = "C1"

    def validate(self) -> None:
        r"""Validate MSA depth, template limits, template widths, chain gaps, and noise."""
        super().validate()
        if self.max_templates < 0 or self.max_templates > self.loader.num_templates:
            fail(
                "value_invalid",
                RequestRef("max_templates", str(self.max_templates)),
                bounds=(0, self.loader.num_templates),
            )
        if self.max_msa_depth < 1:
            fail("value_invalid", RequestRef("max_msa_depth", str(self.max_msa_depth)), minimum=1)
        if self.chain_index_gap < 1:
            fail("value_invalid", RequestRef("chain_index_gap", str(self.chain_index_gap)), minimum=1)
        if self.random_noise < 0.0:
            fail("value_invalid", RequestRef("random_noise", str(self.random_noise)), minimum=0.0)
        _validate_symmetry(self.symmetry)
        if self.symmetry != "C1" and self.loader.symmetry not in {"C1", self.symmetry}:
            fail("value_invalid", RequestRef("symmetry", repr(self.symmetry)), loader=self.loader.symmetry)
        for name, expected in (
            ("template_1d_channels", template_1d_feature_size()),
            ("template_2d_channels", template_2d_feature_size()),
            ("template_torsion_channels", template_torsion_feature_size()),
        ):
            value = getattr(self, name)
            if value != expected:
                fail("value_invalid", RequestRef(name, str(value)), expected=expected)
        self.loader.validate()
