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

r"""Configuration for RoseTTAFold All-Atom."""

from __future__ import annotations

from typing import Literal

from chanfig import Config

from ...chemistry.profile import NTOTALDOFS
from ...data.tokenization import TOKENS
from ...errors import RequestRef, fail

#: Number of template torsion channels emitted by the processor.
TEMPLATE_TORSION_CHANNELS: int = 3 * NTOTALDOFS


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
    r"""Return the upstream 68-channel two-dimensional template feature width."""
    return 68


def template_torsion_feature_size() -> int:
    r"""Return the template torsion feature width."""
    return TEMPLATE_TORSION_CHANNELS


class RosettaFoldAASe3Config(Config):
    r"""
    Configure one SE(3)-Transformer stack used by RoseTTAFold All-Atom.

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


class RosettaFoldAALoaderConfig(Config):
    r"""
    Configure MSA and template feature preparation.

    Attributes:
        num_templates: Number of template slots.
        max_latent_msa_rows: Maximum number of clustered MSA rows, including the query.
        max_extra_msa_rows: Maximum number of extra MSA rows.
        num_msa_resampling_cycles: Number of MSA resampling cycles.
        msa_mask: Probability of masking clustered MSA tokens during training preparation.
    """

    num_templates: int = 4
    max_latent_msa_rows: int = 256
    max_extra_msa_rows: int = 2048
    num_msa_resampling_cycles: int = 4
    msa_mask: float = 0.0

    def validate(self) -> None:
        r"""Validate MSA and template limits."""
        super().validate()
        for name in (
            "num_templates",
            "max_latent_msa_rows",
            "max_extra_msa_rows",
            "num_msa_resampling_cycles",
        ):
            value = getattr(self, name)
            if value < 1:
                fail("value_invalid", RequestRef(name, str(value)), minimum=1)
        if not 0.0 <= self.msa_mask <= 1.0:
            fail("value_invalid", RequestRef("msa_mask", str(self.msa_mask)), bounds=(0.0, 1.0))


class RosettaFoldAAConfig(Config):
    r"""
    Configure the [`RosettaFoldAAModel`][ofoldx.models.rosettafoldaa.RosettaFoldAAModel].

    The defaults configure the full all-atom inference architecture.

    Attributes:
        symmetrize_repeats: Whether to symmetrize repeated protein blocks in the pair track.
        repeat_length: Length of one repeat unit when symmetrizing repeats.
        symmetry_subsample_k: Number of neighbouring symmetry subunits to consider.
        symmetry_method: Block symmetrization method (``"mean"`` or ``"max"``).
        main_repeat_block: Index of the main block when copying template activations.
        copy_main_repeat_template: Whether to copy the main template block along the diagonal.
        num_extra_blocks: Number of extra-MSA blocks.
        num_main_blocks: Number of seed-MSA blocks.
        num_refinement_blocks: Number of all-atom SE(3) refinement blocks.
        msa_size: Width of the seed MSA representation.
        extra_msa_size: Width of the extra MSA representation.
        pair_size: Width of the pair representation.
        template_size: Width of the template representation.
        template_1d_channels: Number of template 1D feature channels on the canonical token axis.
        template_2d_channels: Number of template 2D feature channels.
        template_torsion_channels: Number of template torsion feature channels.
        template_num_blocks: Number of template pair-update blocks.
        template_dropout: Dropout probability inside the template embedder.
        num_msa_attention_heads: Number of MSA attention heads.
        num_pair_attention_heads: Number of pair attention heads.
        num_template_attention_heads: Number of template attention heads.
        hidden_size: Hidden width of MSA and pair attention.
        template_hidden_size: Hidden width of template attention.
        dropout: Dropout probability for main blocks and heads.
        additional_template_1d_channels: Extra template single channels.
        recycling_type: Recycling strategy (``"msa_pair"`` or ``"all"``).
        lennard_jones_linear: Linearized Lennard-Jones switch as a fraction of sigma.
        se3: SE(3) configuration for the iterative blocks.
        refiner_se3: SE(3) configuration for the refiner.
        use_chiral_gradients: Whether to supply chirality gradients as vector features.
        use_lennard_jones_gradients: Whether to supply Lennard-Jones gradients and torsion features.
        use_atom_frames: Whether ligand frames follow ``atom_frames``.
        use_same_chain: Whether to embed the same-chain pair feature.
        enable_same_chain: Whether the same-chain embedding is active.
        refinement_top_k: Number of neighbours in the refiner graph.
        get_quaternion: Whether to return frame quaternions from ``forward``.
        freeze_track_motif: Whether to freeze motif coordinates.
        fit: Whether symmetric fitting is enabled.
        translation_scale: Translation scale for symmetry fitting.
        loader: MSA and template preparation configuration.
        num_recycles: Default number of recycling cycles, including the initial pass.
        num_distance_bins: Number of distogram distance bins.
        num_omega_bins: Number of distogram omega-orientation bins.
        num_theta_bins: Number of distogram theta-orientation bins.
        num_phi_bins: Number of distogram phi-orientation bins.
        num_plddt_bins: Number of per-token lDDT bins.
        num_pae_bins: Number of predicted aligned error bins.
        num_pde_bins: Number of predicted distance error bins.
    """

    symmetrize_repeats: bool = False
    repeat_length: int | None = None
    symmetry_subsample_k: int | None = None
    symmetry_method: Literal["mean", "max"] = "mean"
    main_repeat_block: int | None = None
    copy_main_repeat_template: bool = False
    num_extra_blocks: int = 4
    num_main_blocks: int = 32
    num_refinement_blocks: int = 4
    msa_size: int = 256
    extra_msa_size: int = 64
    pair_size: int = 192
    template_size: int = 64
    template_1d_channels: int = template_1d_feature_size()
    template_2d_channels: int = template_2d_feature_size()
    template_torsion_channels: int = template_torsion_feature_size()
    template_num_blocks: int = 2
    template_dropout: float = 0.25
    num_msa_attention_heads: int = 8
    num_pair_attention_heads: int = 6
    num_template_attention_heads: int = 4
    hidden_size: int = 32
    template_hidden_size: int = 64
    dropout: float = 0.0
    additional_template_1d_channels: int = 0
    recycling_type: Literal["msa_pair", "all"] = "all"
    lennard_jones_linear: float = 0.75
    se3: RosettaFoldAASe3Config = RosettaFoldAASe3Config()
    refiner_se3: RosettaFoldAASe3Config = RosettaFoldAASe3Config(num_blocks=2)
    use_chiral_gradients: bool = True
    use_lennard_jones_gradients: bool = True
    use_atom_frames: bool = True
    use_same_chain: bool = True
    enable_same_chain: bool = False
    refinement_top_k: int = 64
    get_quaternion: bool = False
    freeze_track_motif: bool = False
    fit: bool = False
    translation_scale: float = 1.0
    loader: RosettaFoldAALoaderConfig = RosettaFoldAALoaderConfig()
    num_recycles: int = 4
    num_distance_bins: int = 61
    num_omega_bins: int = 37
    num_theta_bins: int = 37
    num_phi_bins: int = 19
    num_plddt_bins: int = 50
    num_pae_bins: int = 64
    num_pde_bins: int = 64

    def validate(self) -> None:
        r"""Validate architecture widths, block counts, recycling, and symmetry options."""
        super().validate()
        if self.recycling_type not in {"msa_pair", "all"}:
            fail("value_invalid", RequestRef("recycling_type", repr(self.recycling_type)))
        for name in (
            "num_extra_blocks",
            "num_main_blocks",
            "num_refinement_blocks",
            "additional_template_1d_channels",
            "refinement_top_k",
        ):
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
            "template_1d_channels",
            "template_2d_channels",
            "template_torsion_channels",
            "template_num_blocks",
            "num_msa_attention_heads",
            "num_pair_attention_heads",
            "num_template_attention_heads",
            "hidden_size",
            "template_hidden_size",
            "num_distance_bins",
            "num_omega_bins",
            "num_theta_bins",
            "num_phi_bins",
        ):
            value = getattr(self, name)
            if value < 1:
                fail("value_invalid", RequestRef(name, str(value)), minimum=1)
        for name in ("num_plddt_bins", "num_pae_bins", "num_pde_bins"):
            value = getattr(self, name)
            if value < 2:
                fail("value_invalid", RequestRef(name, str(value)), minimum=2)
        for name, expected in (
            ("template_1d_channels", template_1d_feature_size()),
            ("template_2d_channels", template_2d_feature_size()),
            ("template_torsion_channels", template_torsion_feature_size()),
        ):
            value = getattr(self, name)
            if value != expected:
                fail("value_invalid", RequestRef(name, str(value)), expected=expected)
        if not 0.0 <= self.dropout < 1.0:
            fail("value_invalid", RequestRef("dropout", str(self.dropout)), bounds=(0.0, 1.0))
        if not 0.0 <= self.template_dropout < 1.0:
            fail(
                "value_invalid",
                RequestRef("template_dropout", str(self.template_dropout)),
                bounds=(0.0, 1.0),
            )
        if self.lennard_jones_linear <= 0.0:
            fail("value_invalid", RequestRef("lennard_jones_linear", str(self.lennard_jones_linear)))
        if self.symmetry_method not in {"mean", "max"}:
            fail("value_invalid", RequestRef("symmetry_method", repr(self.symmetry_method)))
        if self.symmetrize_repeats:
            if self.repeat_length is None or self.repeat_length < 1:
                fail("value_invalid", RequestRef("repeat_length", str(self.repeat_length)), minimum=1)
            if self.symmetry_subsample_k is None or self.symmetry_subsample_k < 0:
                fail(
                    "value_invalid",
                    RequestRef("symmetry_subsample_k", str(self.symmetry_subsample_k)),
                    minimum=0,
                )
        if self.copy_main_repeat_template:
            if not self.symmetrize_repeats:
                fail("value_invalid", RequestRef("copy_main_repeat_template", str(self.copy_main_repeat_template)))
            if self.main_repeat_block is None or self.main_repeat_block < 0:
                fail("value_invalid", RequestRef("main_repeat_block", str(self.main_repeat_block)), minimum=0)
        if self.enable_same_chain and not self.use_same_chain:
            fail(
                "value_invalid", RequestRef("enable_same_chain", str(self.enable_same_chain)), expected="use_same_chain"
            )
        if self.refiner_se3.output_scalar_size != self.se3.output_scalar_size:
            fail(
                "value_invalid",
                RequestRef("refiner_se3.output_scalar_size", str(self.refiner_se3.output_scalar_size)),
                expected=self.se3.output_scalar_size,
            )
        self.loader.validate()
        self.se3.validate()
        self.refiner_se3.validate()
        if self.num_recycles < 1:
            fail("value_invalid", RequestRef("num_recycles", str(self.num_recycles)), minimum=1)


class RosettaFoldAAProcessorConfig(Config):
    r"""
    Configure RoseTTAFold All-Atom input processing.

    Attributes:
        loader: MSA and template preparation configuration.
        template_1d_channels: Number of template single features on the canonical token axis.
        template_2d_channels: Number of template pair feature channels.
        template_torsion_channels: Number of template torsion feature channels.
        augment_reference_positions: Whether to randomly rotate and translate template/reference coordinates.
        max_msa_depth: Maximum number of input MSA rows, including the query.
        max_templates: Maximum number of templates per protein chain.
        seed: Seed used for embedding missing reference conformers.
        random_noise: Noise amplitude applied to blank template coordinates.
    """

    loader: RosettaFoldAALoaderConfig = RosettaFoldAALoaderConfig()
    template_1d_channels: int = template_1d_feature_size()
    template_2d_channels: int = template_2d_feature_size()
    template_torsion_channels: int = template_torsion_feature_size()
    augment_reference_positions: bool = True
    max_msa_depth: int = 16384
    max_templates: int = 4
    seed: int = 1016
    random_noise: float = 5.0

    def validate(self) -> None:
        r"""Validate MSA depth, template limits, template widths, and template noise."""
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
        for name, expected in (
            ("template_1d_channels", template_1d_feature_size()),
            ("template_2d_channels", template_2d_feature_size()),
            ("template_torsion_channels", template_torsion_feature_size()),
        ):
            value = getattr(self, name)
            if value != expected:
                fail("value_invalid", RequestRef(name, str(value)), expected=expected)
        if self.random_noise < 0.0:
            fail(
                "value_invalid",
                RequestRef("random_noise", str(self.random_noise)),
                minimum=0.0,
            )
