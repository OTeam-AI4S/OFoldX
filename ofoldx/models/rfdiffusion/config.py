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

r"""Configuration for RFdiffusion."""

from __future__ import annotations

from typing import Literal

from chanfig import Config

from ...data.tokenization import TOKENS
from ...errors import RequestRef, fail

_BASE_TEMPLATE_SINGLE_FEATURES = len(TOKENS) + 1
_BASE_TEMPLATE_PAIR_FEATURES = 44
_SECONDARY_STRUCTURE_FEATURES = 4
_HOTSPOT_FEATURES = 2
_BLOCK_ADJACENCY_FEATURES = 3
_NUM_IGSO3_SIGMA = 500
_NUM_IGSO3_OMEGA = 1000


class RfDiffusionSe3Config(Config):
    r"""
    Configure one SE(3)-Transformer stack.

    Attributes:
        num_blocks: Number of SE(3)-Transformer blocks.
        hidden_size: Number of channels per irreducible representation.
        num_degrees: Number of representation degrees.
        num_attention_heads: Number of equivariant attention heads.
        channel_reduction_factor: Divisor used to size intermediate equivariant channels.
        input_scalar_size: Number of scalar input features.
        output_scalar_size: Number of scalar output features.
        input_vector_size: Number of vector input features.
        output_vector_size: Number of vector output features.
        edge_size: Width of edge features.
    """

    num_blocks: int = 1
    hidden_size: int = 32
    num_degrees: int = 2
    num_attention_heads: int = 4
    channel_reduction_factor: int = 4
    input_scalar_size: int = 8
    output_scalar_size: int = 8
    input_vector_size: int = 3
    output_vector_size: int = 2
    edge_size: int = 32

    def validate(self) -> None:
        r"""Validate block counts, representation widths, heads, and channel reduction."""
        super().validate()
        if self.num_blocks < 0:
            fail("value_invalid", RequestRef("num_blocks", str(self.num_blocks)), minimum=0)
        for name in (
            "hidden_size",
            "num_degrees",
            "num_attention_heads",
            "channel_reduction_factor",
            "input_scalar_size",
            "output_scalar_size",
            "edge_size",
        ):
            value = getattr(self, name)
            if value < 1:
                fail("value_invalid", RequestRef(name, str(value)), minimum=1)
        if self.input_vector_size < 1:
            fail("value_invalid", RequestRef("input_vector_size", str(self.input_vector_size)), minimum=1)
        if self.output_vector_size < 2:
            fail("value_invalid", RequestRef("output_vector_size", str(self.output_vector_size)), minimum=2)
        if self.hidden_size // self.channel_reduction_factor < 1:
            fail(
                "value_invalid",
                RequestRef(
                    "channel_reduction_factor",
                    str(self.channel_reduction_factor),
                ),
                maximum=self.hidden_size,
            )


class RfDiffusionPairwiseGeometryConfig(Config):
    r"""
    Configure the pairwise distance and orientation prediction head.

    Attributes:
        num_distance_bins: Number of pairwise distance bins.
        num_omega_bins: Number of omega angle bins.
        num_theta_bins: Number of theta angle bins.
        num_phi_bins: Number of phi angle bins.
    """

    num_distance_bins: int = 37
    num_omega_bins: int = 37
    num_theta_bins: int = 37
    num_phi_bins: int = 19

    def validate(self) -> None:
        r"""Validate pairwise geometry bin counts."""
        super().validate()
        for name in ("num_distance_bins", "num_omega_bins", "num_theta_bins", "num_phi_bins"):
            value = getattr(self, name)
            if value < 1:
                fail("value_invalid", RequestRef(name, str(value)), minimum=1)


class RfDiffusionDenoiserConfig(Config):
    r"""
    Configure the RFdiffusion denoiser architecture.

    Attributes:
        num_extra_blocks: Number of extra-MSA blocks.
        num_main_blocks: Number of main denoiser blocks.
        num_refinement_blocks: Number of structural refinement blocks.
        msa_size: Width of the clustered MSA representation.
        full_msa_size: Width of the full-MSA representation.
        pair_size: Width of the pair representation.
        template_size: Width of template representations.
        num_msa_attention_heads: Number of MSA attention heads.
        num_pair_attention_heads: Number of pair attention heads.
        num_template_attention_heads: Number of template attention heads.
        hidden_size: Width of projected structure features.
        template_hidden_size: Width of projected template features.
        dropout: Dropout probability in denoiser blocks.
        encoder_se3: SE(3)-Transformer used in the main encoder.
        refinement_se3: Wider SE(3)-Transformer used for structural refinement.
        freeze_track_motif: Whether motif residues remain fixed in the structure track.
        pairwise_geometry: Pairwise distance and orientation prediction head configuration.
        num_template_blocks: Number of template pair-update blocks.
        extra_msa_attention_head_size: Per-head width of extra-MSA column attention.
        refinement_neighbors: Number of nearest neighbors in the refinement structure update.
        torsion_hidden_size: Hidden width of the torsion prediction head.
        num_plddt_bins: Number of per-residue pLDDT bins.
    """

    num_extra_blocks: int = 4
    num_main_blocks: int = 32
    num_refinement_blocks: int = 4
    msa_size: int = 256
    full_msa_size: int = 64
    pair_size: int = 128
    template_size: int = 64
    num_msa_attention_heads: int = 8
    num_pair_attention_heads: int = 4
    num_template_attention_heads: int = 4
    hidden_size: int = 32
    template_hidden_size: int = 32
    dropout: float = 0.15
    encoder_se3: RfDiffusionSe3Config = RfDiffusionSe3Config()
    refinement_se3: RfDiffusionSe3Config = RfDiffusionSe3Config(
        {
            "input_scalar_size": 64,
            "output_scalar_size": 64,
            "edge_size": 64,
        }
    )
    freeze_track_motif: bool = False
    pairwise_geometry: RfDiffusionPairwiseGeometryConfig = RfDiffusionPairwiseGeometryConfig()
    num_template_blocks: int = 2
    extra_msa_attention_head_size: int = 8
    refinement_neighbors: int = 64
    torsion_hidden_size: int = 128
    num_plddt_bins: int = 50

    def validate(self) -> None:
        r"""Validate block counts, widths, attention heads, dropout, and nested heads."""
        super().validate()
        for name in ("num_extra_blocks", "num_main_blocks", "num_refinement_blocks", "num_template_blocks"):
            value = getattr(self, name)
            if value < 0:
                fail("value_invalid", RequestRef(name, str(value)), minimum=0)
        if self.num_extra_blocks + self.num_main_blocks + self.num_refinement_blocks == 0:
            fail("value_invalid", RequestRef("num_main_blocks", "0"), reason="no_encoder_blocks")
        for name in (
            "msa_size",
            "full_msa_size",
            "pair_size",
            "template_size",
            "num_msa_attention_heads",
            "num_pair_attention_heads",
            "num_template_attention_heads",
            "hidden_size",
            "template_hidden_size",
            "extra_msa_attention_head_size",
            "refinement_neighbors",
            "torsion_hidden_size",
            "num_plddt_bins",
        ):
            value = getattr(self, name)
            if value < 1:
                fail("value_invalid", RequestRef(name, str(value)), minimum=1)
        if not 0.0 <= self.dropout < 1.0:
            fail("value_invalid", RequestRef("dropout", str(self.dropout)))
        if not isinstance(self.encoder_se3, RfDiffusionSe3Config):
            self.encoder_se3 = RfDiffusionSe3Config(dict(self.encoder_se3))
        if not isinstance(self.refinement_se3, RfDiffusionSe3Config):
            self.refinement_se3 = RfDiffusionSe3Config(dict(self.refinement_se3))
        if not isinstance(self.pairwise_geometry, RfDiffusionPairwiseGeometryConfig):
            self.pairwise_geometry = RfDiffusionPairwiseGeometryConfig(dict(self.pairwise_geometry))
        self.encoder_se3.validate()
        self.refinement_se3.validate()
        self.pairwise_geometry.validate()


class RfDiffusionDiffuserConfig(Config):
    r"""
    Configure the RFdiffusion forward-diffusion process.

    Attributes:
        num_timesteps: Number of discrete diffusion timesteps.
        beta_initial: Initial translation variance.
        beta_final: Final translation variance.
        coordinate_scale: Scale applied to Cartesian coordinates.
        rotation_schedule_type: Rotation variance schedule, either ``"linear"`` or ``"exponential"``.
        min_rotation_beta: Minimum rotation beta.
        max_rotation_beta: Maximum rotation beta.
        min_rotation_sigma: Minimum rotation noise scale.
        max_rotation_sigma: Maximum rotation noise scale for the exponential
            schedule. The linear schedule derives its endpoint from the beta
            integral and does not consume this value.
        num_sigma: Number of log-spaced IGSO(3) noise levels in the lookup table.
        num_omega: Number of rotation-angle bins in the IGSO(3) lookup table.
    """

    num_timesteps: int = 50
    beta_initial: float = 1e-2
    beta_final: float = 7e-2
    coordinate_scale: float = 0.25
    rotation_schedule_type: Literal["linear", "exponential"] = "linear"
    min_rotation_beta: float = 1.5
    max_rotation_beta: float = 2.5
    min_rotation_sigma: float = 0.02
    max_rotation_sigma: float = 1.5
    num_sigma: int = _NUM_IGSO3_SIGMA
    num_omega: int = _NUM_IGSO3_OMEGA

    def validate(self) -> None:
        r"""Validate timestep count, noise scales, beta bounds, and rotation schedule."""
        super().validate()
        if self.num_timesteps < 15:
            fail("value_invalid", RequestRef("num_timesteps", str(self.num_timesteps)), minimum=15)
        for name in ("beta_initial", "beta_final", "coordinate_scale", "min_rotation_beta", "max_rotation_beta"):
            value = getattr(self, name)
            if value <= 0.0:
                fail("value_invalid", RequestRef(name, str(value)), minimum=0.0)
        for name in ("min_rotation_sigma", "max_rotation_sigma"):
            value = getattr(self, name)
            if value <= 0.0:
                fail("value_invalid", RequestRef(name, str(value)), minimum=0.0)
        for name in ("num_sigma", "num_omega"):
            value = getattr(self, name)
            if value < 1:
                fail("value_invalid", RequestRef(name, str(value)), minimum=1)
        if self.rotation_schedule_type not in ("linear", "exponential"):
            fail("value_invalid", RequestRef("rotation_schedule_type", str(self.rotation_schedule_type)))
        if self.rotation_schedule_type == "linear" and self.max_rotation_beta < self.min_rotation_beta:
            fail(
                "value_invalid",
                RequestRef("max_rotation_beta", str(self.max_rotation_beta)),
                minimum=self.min_rotation_beta,
            )


class RfDiffusionPreprocessConfig(Config):
    r"""
    Configure the denoiser input feature schema.

    Attributes:
        sidechain_input: Whether to include general sidechain coordinates.
        motif_sidechain_input: Whether to include motif sidechain coordinates.
        template_single_feature_size: Width of per-token template features on the canonical token axis.
        template_pair_feature_size: Width of pairwise template features.
        structure_self_conditioning: Whether preprocessing exposes self-conditioned structure features.
        pair_distance_min: Minimum backbone distance in angstroms for template distance bins.
        pair_distance_max: Maximum backbone distance in angstroms for template distance bins.
        pair_distance_bins: Number of template distance bins before the overflow bin.
    """

    sidechain_input: bool = False
    motif_sidechain_input: bool = True
    template_single_feature_size: int = _BASE_TEMPLATE_SINGLE_FEATURES
    template_pair_feature_size: int = _BASE_TEMPLATE_PAIR_FEATURES
    structure_self_conditioning: bool = False
    pair_distance_min: float = 2.0
    pair_distance_max: float = 20.0
    pair_distance_bins: int = 36

    def validate(self) -> None:
        r"""Validate the template feature schema against its compatibility widths."""
        super().validate()
        if self.pair_distance_min <= 0.0:
            fail(
                "value_invalid",
                RequestRef("pair_distance_min", str(self.pair_distance_min)),
                minimum=0.0,
            )
        if self.pair_distance_max <= self.pair_distance_min:
            fail(
                "value_invalid",
                RequestRef("pair_distance_max", str(self.pair_distance_max)),
                minimum=self.pair_distance_min,
            )
        if self.pair_distance_bins < 1:
            fail(
                "value_invalid",
                RequestRef("pair_distance_bins", str(self.pair_distance_bins)),
                minimum=1,
            )
        extra_single = self.template_single_feature_size - _BASE_TEMPLATE_SINGLE_FEATURES
        if extra_single not in (0, _HOTSPOT_FEATURES, _HOTSPOT_FEATURES + _SECONDARY_STRUCTURE_FEATURES):
            fail(
                "value_invalid",
                RequestRef("template_single_feature_size", str(self.template_single_feature_size)),
                expected=(
                    _BASE_TEMPLATE_SINGLE_FEATURES,
                    _BASE_TEMPLATE_SINGLE_FEATURES + _HOTSPOT_FEATURES,
                    _BASE_TEMPLATE_SINGLE_FEATURES + _HOTSPOT_FEATURES + _SECONDARY_STRUCTURE_FEATURES,
                ),
            )
        extra_pair = self.template_pair_feature_size - _BASE_TEMPLATE_PAIR_FEATURES
        if extra_pair not in (0, _BLOCK_ADJACENCY_FEATURES):
            fail(
                "value_invalid",
                RequestRef("template_pair_feature_size", str(self.template_pair_feature_size)),
                expected=(_BASE_TEMPLATE_PAIR_FEATURES, _BASE_TEMPLATE_PAIR_FEATURES + _BLOCK_ADJACENCY_FEATURES),
            )


class RfDiffusionProcessorConfig(Config):
    r"""
    Configure RFdiffusion input preparation.

    Attributes:
        preprocess: Input feature schema that this processor supports.
        timestep: Default diffusion timestep stored on prepared features.
    """

    preprocess: RfDiffusionPreprocessConfig = RfDiffusionPreprocessConfig()
    timestep: int = 50

    def validate(self) -> None:
        r"""Validate the input feature schema and default diffusion timestep."""
        super().validate()
        if not isinstance(self.preprocess, RfDiffusionPreprocessConfig):
            self.preprocess = RfDiffusionPreprocessConfig(dict(self.preprocess))
        self.preprocess.validate()
        if self.timestep < 1:
            fail("value_invalid", RequestRef("timestep", str(self.timestep)), minimum=1)


class RfDiffusionConfig(Config):
    r"""
    Configure the [`RfDiffusionModel`][ofoldx.models.rfdiffusion.RfDiffusionModel] graph.

    Attributes:
        denoiser: RFdiffusion denoiser architecture.
        diffuser: Forward-diffusion process.
        preprocess: Denoiser input feature schema.

    Examples:
        >>> from ofoldx.models.rfdiffusion import RfDiffusionConfig
        >>> config = RfDiffusionConfig()
        >>> config.diffuser.num_timesteps
        50
    """

    denoiser: RfDiffusionDenoiserConfig = RfDiffusionDenoiserConfig()
    diffuser: RfDiffusionDiffuserConfig = RfDiffusionDiffuserConfig()
    preprocess: RfDiffusionPreprocessConfig = RfDiffusionPreprocessConfig()

    def validate(self) -> None:
        r"""Validate the denoiser, diffuser, and input preprocessing schema."""
        if not isinstance(self.denoiser, RfDiffusionDenoiserConfig):
            self.denoiser = RfDiffusionDenoiserConfig(dict(self.denoiser))
        if not isinstance(self.diffuser, RfDiffusionDiffuserConfig):
            self.diffuser = RfDiffusionDiffuserConfig(dict(self.diffuser))
        if not isinstance(self.preprocess, RfDiffusionPreprocessConfig):
            self.preprocess = RfDiffusionPreprocessConfig(dict(self.preprocess))
        super().validate()
        self.denoiser.validate()
        self.diffuser.validate()
        self.preprocess.validate()
