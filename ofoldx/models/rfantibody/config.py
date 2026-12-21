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

r"""Configuration for RFantibody."""

from __future__ import annotations

from typing import Literal

from chanfig import Config

from ...data.tokenization import TOKENS
from ...errors import RequestRef, fail
from ..proteinmpnn import ProteinMpnnConfig


class RfAntibodySe3Config(Config):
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
        r"""Validate SE(3)-Transformer widths, heads, and representation ranges."""
        super().validate()
        for name in (
            "num_blocks",
            "hidden_size",
            "num_degrees",
            "num_attention_heads",
            "channel_reduction_factor",
            "input_scalar_size",
            "output_scalar_size",
            "edge_size",
        ):
            if getattr(self, name) < 1:
                fail("value_invalid", RequestRef(name, str(getattr(self, name))), minimum=1)
        for name in ("input_vector_size", "output_vector_size"):
            if getattr(self, name) < 0:
                fail("value_invalid", RequestRef(name, str(getattr(self, name))), minimum=0)
        if self.hidden_size // self.channel_reduction_factor < 1:
            fail(
                "value_invalid",
                RequestRef("channel_reduction_factor", str(self.channel_reduction_factor)),
                maximum=self.hidden_size,
            )


class RfAntibodyRf2Se3Config(RfAntibodySe3Config):
    r"""
    Configure one RF2 antibody-predictor SE(3)-Transformer stack.

    RF2 uses wider invariant channels, 32 scalar state channels in the trunk and 64 in the final
    top-k structure refinement, and two l1 input vectors (CA-N and CA-C) rather than three.

    Attributes:
        hidden_size: Number of channels per irreducible representation.
        input_scalar_size: Number of scalar input features.
        output_scalar_size: Number of scalar output features.
        input_vector_size: Number of vector input features.
        output_vector_size: Number of vector output features.
        edge_size: Width of edge features.
    """

    hidden_size: int = 48
    input_scalar_size: int = 32
    output_scalar_size: int = 32
    input_vector_size: int = 2
    output_vector_size: int = 2
    edge_size: int = 32


class RfAntibodyPairwiseGeometryConfig(Config):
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
            if getattr(self, name) < 1:
                fail("value_invalid", RequestRef(name, str(getattr(self, name))), minimum=1)


class RfAntibodyDenoiserConfig(Config):
    r"""
    Configure the antibody-conditioned RoseTTAFold denoiser architecture.

    Attributes:
        num_extra_blocks: Number of extra-MSA blocks.
        num_main_blocks: Number of main RoseTTAFold blocks.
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
        trunk_se3: SE(3)-Transformer used in the main trunk.
        refinement_se3: Wider SE(3)-Transformer used for structural refinement.
        freeze_track_motif: Whether motif residues remain fixed in the structure track.
        pairwise_geometry: Pairwise distance and orientation prediction head configuration.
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
    trunk_se3: RfAntibodySe3Config = RfAntibodySe3Config()
    refinement_se3: RfAntibodySe3Config = RfAntibodySe3Config(
        {
            "input_scalar_size": 64,
            "output_scalar_size": 64,
            "edge_size": 64,
        }
    )
    freeze_track_motif: bool = False
    pairwise_geometry: RfAntibodyPairwiseGeometryConfig = RfAntibodyPairwiseGeometryConfig()

    def validate(self) -> None:
        r"""Validate denoiser block counts, widths, dropout, and nested configuration graphs."""
        super().validate()
        for name in (
            "num_extra_blocks",
            "num_main_blocks",
            "num_refinement_blocks",
        ):
            if getattr(self, name) < 0:
                fail("value_invalid", RequestRef(name, str(getattr(self, name))), minimum=0)
        if self.num_extra_blocks + self.num_main_blocks + self.num_refinement_blocks < 1:
            fail("value_invalid", RequestRef("num_main_blocks", str(self.num_main_blocks)), minimum=1)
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
        ):
            if getattr(self, name) < 1:
                fail("value_invalid", RequestRef(name, str(getattr(self, name))), minimum=1)
        if not 0.0 <= self.dropout < 1.0:
            fail("value_invalid", RequestRef("dropout", str(self.dropout)))
        if not isinstance(self.trunk_se3, RfAntibodySe3Config):
            self.trunk_se3 = RfAntibodySe3Config(dict(self.trunk_se3))
        if not isinstance(self.refinement_se3, RfAntibodySe3Config):
            self.refinement_se3 = RfAntibodySe3Config(dict(self.refinement_se3))
        if not isinstance(self.pairwise_geometry, RfAntibodyPairwiseGeometryConfig):
            self.pairwise_geometry = RfAntibodyPairwiseGeometryConfig(dict(self.pairwise_geometry))
        self.trunk_se3.validate()
        self.refinement_se3.validate()
        self.pairwise_geometry.validate()


class RfAntibodyRf2Config(Config):
    r"""
    Configure the antibody-conditioned RF2 structure predictor.

    Defaults follow ``src/rfantibody/rf2/config/base.yaml`` and the ``RF2_ab.pt`` checkpoint.

    Attributes:
        num_extra_blocks: Number of extra-MSA track blocks.
        num_main_blocks: Number of main RoseTTAFold track blocks.
        num_refinement_blocks: Number of final top-k refinement blocks.
        msa_size: Width of the latent MSA track.
        full_msa_size: Width of the extra/full MSA track.
        pair_size: Width of pair features.
        template_size: Width of template features.
        num_msa_attention_heads: Number of MSA attention heads.
        num_pair_attention_heads: Number of pair attention heads.
        num_template_attention_heads: Number of template attention heads.
        hidden_size: Width of projected structure features.
        template_hidden_size: Width of projected template features.
        dropout: Dropout probability.
        template_single_feature_size: Width of canonical per-token template features.
        template_pair_feature_size: Width of pairwise template features.
        template_torsion_size: Width of template torsion features.
        num_template_blocks: Number of template pair-stack blocks.
        trunk_se3: SE(3)-Transformer used by extra and main track blocks.
        refinement_se3: Wider top-k SE(3)-Transformer used by the final refiner.
        pair_attention_binder: Whether to use the pair-attention binder head instead of
            the legacy PAE-average binder head.
        num_recycles: Number of recycling passes at inference.
        num_plddt_bins: Number of LDDT bin logits.
        num_pae_bins: Number of PAE bin logits.
        rbf_size: Number of radial basis channels.
        template_rbf_size: Number of template radial basis channels.
    """

    num_extra_blocks: int = 4
    num_main_blocks: int = 36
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
    dropout: float = 0.0
    template_single_feature_size: int = len(TOKENS) + 2
    template_pair_feature_size: int = 44
    template_torsion_size: int = 30
    num_template_blocks: int = 2
    trunk_se3: RfAntibodyRf2Se3Config = RfAntibodyRf2Se3Config()
    refinement_se3: RfAntibodyRf2Se3Config = RfAntibodyRf2Se3Config(
        {
            "hidden_size": 128,
            "input_scalar_size": 64,
            "output_scalar_size": 64,
            "edge_size": 64,
        }
    )
    pair_attention_binder: bool = True
    num_recycles: int = 10
    num_plddt_bins: int = 50
    num_pae_bins: int = 64
    rbf_size: int = 64
    template_rbf_size: int = 64

    def validate(self) -> None:
        r"""Validate RF2 block counts, feature widths, dropout, and nested configurations."""
        super().validate()
        for name in ("num_extra_blocks", "num_main_blocks", "num_refinement_blocks", "num_template_blocks"):
            if getattr(self, name) < 0:
                fail("value_invalid", RequestRef(name, str(getattr(self, name))), minimum=0)
        if self.num_extra_blocks + self.num_main_blocks + self.num_refinement_blocks < 1:
            fail("value_invalid", RequestRef("num_main_blocks", str(self.num_main_blocks)), minimum=1)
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
            "template_single_feature_size",
            "template_pair_feature_size",
            "template_torsion_size",
            "num_plddt_bins",
            "num_pae_bins",
            "rbf_size",
            "template_rbf_size",
        ):
            if getattr(self, name) < 1:
                fail("value_invalid", RequestRef(name, str(getattr(self, name))), minimum=1)
        if not 0.0 <= self.dropout < 1.0:
            fail("value_invalid", RequestRef("dropout", str(self.dropout)))
        if self.num_recycles < 0:
            fail("value_invalid", RequestRef("num_recycles", str(self.num_recycles)), minimum=0)
        if not isinstance(self.trunk_se3, RfAntibodyRf2Se3Config):
            self.trunk_se3 = RfAntibodyRf2Se3Config(dict(self.trunk_se3))
        if not isinstance(self.refinement_se3, RfAntibodyRf2Se3Config):
            self.refinement_se3 = RfAntibodyRf2Se3Config(dict(self.refinement_se3))
        self.trunk_se3.validate()
        self.refinement_se3.validate()


class RfAntibodyDiffuserConfig(Config):
    r"""
    Configure the RFdiffusion forward-diffusion process.

    Attributes:
        num_timesteps: Number of discrete diffusion timesteps.
        beta_initial: Initial translation variance.
        beta_final: Final translation variance.
        coordinate_scale: Scale applied to Cartesian coordinates.
        rotation_schedule_type: Rotation variance schedule.
        min_rotation_beta: Minimum rotation beta.
        max_rotation_beta: Maximum rotation beta.
        min_rotation_sigma: Minimum rotation noise scale.
        max_rotation_sigma: Maximum rotation noise scale for the exponential
            schedule. The linear schedule derives its endpoint from the beta
            integral and does not consume this value.
        amino_acid_decode_steps: Number of sequence-decoding steps (checkpoint metadata).
        partial_timesteps: Optional partial-diffusion timestep count.
    """

    num_timesteps: int = 50
    beta_initial: float = 1e-2
    beta_final: float = 7e-2
    coordinate_scale: float = 0.0667
    rotation_schedule_type: Literal["linear", "exponential"] = "linear"
    min_rotation_beta: float = 1.5
    max_rotation_beta: float = 2.5
    min_rotation_sigma: float = 0.02
    max_rotation_sigma: float = 1.5
    amino_acid_decode_steps: int = 40
    partial_timesteps: int | None = None

    def validate(self) -> None:
        r"""Validate diffusion timestep count, noise parameters, and schedules."""
        super().validate()
        if self.num_timesteps < 1:
            fail("value_invalid", RequestRef("num_timesteps", str(self.num_timesteps)), minimum=1)
        for name in (
            "beta_initial",
            "beta_final",
            "coordinate_scale",
            "min_rotation_beta",
            "max_rotation_beta",
            "min_rotation_sigma",
            "max_rotation_sigma",
        ):
            if getattr(self, name) <= 0.0:
                fail("value_invalid", RequestRef(name, str(getattr(self, name))), minimum=0.0)
        if self.rotation_schedule_type not in {"linear", "exponential"}:
            fail("value_invalid", RequestRef("rotation_schedule_type", str(self.rotation_schedule_type)))
        if self.max_rotation_beta < self.min_rotation_beta:
            fail("value_invalid", RequestRef("max_rotation_beta", str(self.max_rotation_beta)))
        if self.max_rotation_sigma < self.min_rotation_sigma:
            fail("value_invalid", RequestRef("max_rotation_sigma", str(self.max_rotation_sigma)))
        if self.amino_acid_decode_steps < 0:
            fail(
                "value_invalid",
                RequestRef("amino_acid_decode_steps", str(self.amino_acid_decode_steps)),
                minimum=0,
            )
        if self.partial_timesteps is not None and not 1 <= self.partial_timesteps <= self.num_timesteps:
            fail("value_invalid", RequestRef("partial_timesteps", str(self.partial_timesteps)))


class RfAntibodyPreprocessConfig(Config):
    r"""
    Configure the denoiser input feature schema.

    Attributes:
        sidechain_input: Whether to include general sidechain coordinates.
        motif_sidechain_input: Whether to include motif sidechain coordinates.
        template_single_feature_size: Width of per-token template features on the canonical token axis.
        template_pair_feature_size: Width of pairwise template features.
        structure_self_conditioning: Whether preprocessing exposes self-conditioned structure features.
        hotspot_feature: Whether the template single-feature layout carries the antibody hotspot plane.
        hotspot_dim: One-indexed template single-feature column holding the antibody hotspot plane.
        sequence_decode: Checkpoint metadata flag.
        self_conditioning_probability: Checkpoint self-conditioning probability.
        selfcondition_msaprev: Whether previous-pass MSA self-conditioning is used.
        msaprev_bugfix: Whether to use the corrected previous-MSA conditioning path.
        use_selfcond_emb: Whether self-conditioning uses the learned embedding.
        seq_self_cond: Whether sequence self-conditioning is enabled.
        predict_previous: Whether previous-step sequence prediction is enabled.
        new_self_cond: Whether the updated self-conditioning path is used.
        provide_ss: Whether secondary-structure features are provided.
        provide_disulphides: Whether disulphide features are provided.
        selfcondition_pairprev: Whether previous-pair self-conditioning is used.
        selfcondition_stateprev: Whether previous-state self-conditioning is used.
        softmax_t: Temperature used for sequence sampling.
    """

    sidechain_input: bool = False
    motif_sidechain_input: bool = True
    template_single_feature_size: int = len(TOKENS) + 2
    template_pair_feature_size: int = 44
    structure_self_conditioning: bool = False
    hotspot_feature: bool = True
    hotspot_dim: int = 23
    sequence_decode: bool = True
    self_conditioning_probability: float = 0.0
    selfcondition_msaprev: bool = False
    msaprev_bugfix: bool = False
    use_selfcond_emb: bool = False
    seq_self_cond: bool = False
    predict_previous: bool = False
    new_self_cond: bool = False
    provide_ss: bool = False
    provide_disulphides: bool = False
    selfcondition_pairprev: bool = False
    selfcondition_stateprev: bool = False
    softmax_t: float = 1e-5

    def validate(self) -> None:
        r"""Validate template feature widths, hotspot column, and probability fields."""
        super().validate()
        for name in ("template_single_feature_size", "template_pair_feature_size", "hotspot_dim"):
            if getattr(self, name) < 1:
                fail("value_invalid", RequestRef(name, str(getattr(self, name))), minimum=1)
        if self.hotspot_feature and self.hotspot_dim > self.template_single_feature_size:
            fail(
                "value_invalid",
                RequestRef("hotspot_dim", str(self.hotspot_dim)),
                maximum=self.template_single_feature_size,
            )
        if not 0.0 <= self.self_conditioning_probability <= 1.0:
            fail("value_invalid", RequestRef("self_conditioning_probability", str(self.self_conditioning_probability)))
        if self.softmax_t <= 0.0:
            fail("value_invalid", RequestRef("softmax_t", str(self.softmax_t)), minimum=0.0)


class RfAntibodyMpnnConfig(ProteinMpnnConfig):
    r"""
    Configure the ProteinMPNN interface sequence model.

    The released ``ProteinMPNN_v48_noise_0.2.pt`` weights use 128 hidden channels, three encoder and
    three decoder layers, 48 neighbors, and full-backbone N/CA/C/O features.

    Attributes:
        hidden_size: Hidden channel width of the ProteinMPNN model.
        num_encoder_blocks: Number of encoder blocks.
        num_decoder_blocks: Number of decoder blocks.
        num_neighbors: Number of backbone neighbours per residue.
        num_rbf: Number of radial basis channels.
        positional_embedding_size: Width of positional embeddings.
        expansion: Expansion factor of feed-forward blocks.
        scale: Logit scale factor.
        dropout: Dropout probability.
        ca_only: Whether the model uses CA-only coordinates.
        temperature: Default sampling temperature.
        num_sequences: Default sequences per backbone.
        omit_aas: Amino acids omitted from sampling.
        noise_level: Training noise level of the released checkpoint.
        fixed_chain_design: Whether target/framework chains stay fixed when designing antibodies.
    """

    hidden_size: int = 128
    num_encoder_blocks: int = 3
    num_decoder_blocks: int = 3
    num_neighbors: int = 48
    num_rbf: int = 16
    positional_embedding_size: int = 16
    expansion: int = 4
    scale: float = 30.0
    dropout: float = 0.1
    ca_only: bool = False
    temperature: float = 0.2
    num_sequences: int = 4
    omit_aas: str = "CX"
    noise_level: float = 0.2
    fixed_chain_design: bool = True

    def validate(self) -> None:
        r"""Validate ProteinMPNN widths, block counts, and sampling defaults."""
        super().validate()
        for name in (
            "hidden_size",
            "num_encoder_blocks",
            "num_decoder_blocks",
            "num_neighbors",
            "num_rbf",
            "positional_embedding_size",
            "expansion",
            "num_sequences",
        ):
            if getattr(self, name) < 1:
                fail("value_invalid", RequestRef(name, str(getattr(self, name))), minimum=1)
        if not 0.0 <= self.dropout < 1.0:
            fail("value_invalid", RequestRef("dropout", str(self.dropout)))
        if self.temperature <= 0.0:
            fail("value_invalid", RequestRef("temperature", str(self.temperature)), minimum=0.0)


class RfAntibodyAntibodyConfig(Config):
    r"""
    Configure antibody numbering, framework/CDR masks, and design defaults.

    Chothia CDR ranges (inclusive) and framework crops follow the upstream ``chothia2HLT.py``
    and antibody inference conventions.

    Attributes:
        numbering_scheme: Antibody numbering scheme.
        heavy_chain: Heavy-chain identifier.
        light_chain: Light-chain identifier.
        target_chain: Antigen/target chain identifier.
        hlt_order: Canonical chain ordering.
        cdr_ranges: Inclusive residue-number ranges for each CDR.
        framework_ranges: Inclusive residue-number ranges retained for each antibody chain.
        fv_ranges: Inclusive Fv residue-number ranges for each antibody chain.
        default_design_loops: Default CDR loop-length directives.
        framework_pdb: Optional framework scaffold path.
        target_pdb: Optional target antigen path.
        hotspot_termination_threshold: Max iterations without a hotspot contact.
        hotspot_failures_permitted: Consecutive termination failures permitted.
        nanobody: Whether the design uses a single heavy-chain nanobody.
        t_scheme: Antibody RFdiffusion templating scheme (``single_T``, ``fixed_dock``, ``no_T``,
            ``single_T_better_confidence``, ``single_T_correct_selfcond``,
            ``noSeq_single_T_correct_selfcond``, ``noSeq_onlyT`` or ``selfcond_emb``).
        no_bugfix_template_single_mask: Whether to omit the upstream template mask-plane correction.
        mask_target_sidechains: Whether target side-chain coordinates are masked in the template.
        mask_ab_sidechains: Whether antibody side-chain coordinates are masked in the template.
        provide_framework: Whether framework residues retain sequence identity during design.
        correct_selfcond: Whether the corrected self-conditioning path is used.
        terminate_bad_targeting: Optional early-termination mode for bad targeting.
    """

    numbering_scheme: str = "chothia"
    heavy_chain: str = "H"
    light_chain: str = "L"
    target_chain: str = "T"
    hlt_order: tuple[str, ...] = ("H", "L", "T")
    cdr_ranges: dict[str, tuple[int, int]] = {
        "H1": (26, 32),
        "H2": (52, 56),
        "H3": (95, 102),
        "L1": (24, 34),
        "L2": (50, 56),
        "L3": (89, 97),
    }
    framework_ranges: dict[str, tuple[int, int]] = {"H": (1, 115), "L": (1, 110)}
    fv_ranges: dict[str, tuple[int, int]] = {"H": (1, 102), "L": (1, 97)}
    default_design_loops: tuple[str, ...] = ("H1:", "H2:", "H3:", "L1:", "L2:", "L3:")
    framework_pdb: str | None = None
    target_pdb: str | None = None
    hotspot_termination_threshold: int = 10
    hotspot_failures_permitted: int = 20
    nanobody: bool = False
    t_scheme: str = "single_T"
    no_bugfix_template_single_mask: bool = True
    mask_target_sidechains: bool = False
    mask_ab_sidechains: bool = False
    provide_framework: bool = True
    correct_selfcond: bool = False
    terminate_bad_targeting: bool | None = None

    def validate(self) -> None:
        r"""Validate chain identifiers, numbering ranges, and antibody templating options."""
        super().validate()
        allowed_schemes = {"chothia", "kabat", "imgt", "martin", "aho"}
        if self.numbering_scheme not in allowed_schemes:
            fail("value_invalid", RequestRef("numbering_scheme", str(self.numbering_scheme)))
        allowed_t_schemes = {
            "single_T",
            "fixed_dock",
            "no_T",
            "single_T_better_confidence",
            "single_T_correct_selfcond",
            "noSeq_single_T_correct_selfcond",
            "noSeq_onlyT",
            "selfcond_emb",
        }
        if self.t_scheme not in allowed_t_schemes:
            fail("value_invalid", RequestRef("t_scheme", str(self.t_scheme)))
        for name in ("heavy_chain", "light_chain", "target_chain"):
            if not str(getattr(self, name)):
                fail("value_invalid", RequestRef(name, str(getattr(self, name))))
        for name in ("hotspot_termination_threshold", "hotspot_failures_permitted"):
            if getattr(self, name) < 0:
                fail("value_invalid", RequestRef(name, str(getattr(self, name))), minimum=0)
        for group_name in ("cdr_ranges", "framework_ranges", "fv_ranges"):
            for label, bounds in getattr(self, group_name).items():
                if len(bounds) != 2 or bounds[0] > bounds[1] or bounds[0] < 0:
                    fail("value_invalid", RequestRef(f"{group_name}.{label}", str(bounds)))


class RfAntibodyDesignConfig(Config):
    r"""
    Configure design, scoring, and candidate-filtering defaults.

    Attributes:
        num_designs: Default number of antibody candidates.
        num_sampling_steps: Reverse-diffusion steps (``None`` uses the diffuser length).
        num_recycles: RF2 recycling passes.
        num_sequences: ProteinMPNN sequences per candidate.
        temperature: ProteinMPNN sampling temperature.
        omit_aas: Omitted amino acids.
        min_plddt: Minimum mean RF2 pLDDT for filtering.
        max_pae: Maximum mean interface PAE for filtering.
        min_binder_probability: Minimum RF2 binder probability for filtering.
        max_binding_energy: Reserved binding-energy filter threshold.
    """

    num_designs: int = 10
    num_sampling_steps: int | None = None
    num_recycles: int = 10
    num_sequences: int = 4
    temperature: float = 0.2
    omit_aas: str = "CX"
    min_plddt: float = 0.0
    max_pae: float = 32.0
    min_binder_probability: float = 0.0
    max_binding_energy: float | None = None

    def validate(self) -> None:
        r"""Validate design candidate counts, sampling steps, and filter thresholds."""
        super().validate()
        if self.num_designs < 1:
            fail("value_invalid", RequestRef("num_designs", str(self.num_designs)), minimum=1)
        if self.num_sampling_steps is not None and self.num_sampling_steps < 1:
            fail("value_invalid", RequestRef("num_sampling_steps", str(self.num_sampling_steps)), minimum=1)
        if self.num_recycles < 0:
            fail("value_invalid", RequestRef("num_recycles", str(self.num_recycles)), minimum=0)
        for name in ("num_sequences",):
            if getattr(self, name) < 1:
                fail("value_invalid", RequestRef(name, str(getattr(self, name))), minimum=1)
        if self.temperature <= 0.0:
            fail("value_invalid", RequestRef("temperature", str(self.temperature)), minimum=0.0)
        if not 0.0 <= self.min_binder_probability <= 1.0:
            fail("value_invalid", RequestRef("min_binder_probability", str(self.min_binder_probability)))
        if self.max_pae <= 0.0:
            fail("value_invalid", RequestRef("max_pae", str(self.max_pae)), minimum=0.0)


class RfAntibodyConfig(Config):
    r"""
    Configure the [`RfAntibodyModel`][ofoldx.models.rfantibody.RfAntibodyModel] composite graph.

    Attributes:
        denoiser: RoseTTAFold antibody-conditioned denoiser architecture.
        diffuser: Forward-diffusion process.
        preprocess: Denoiser input feature schema.
        rf2: Antibody RF2 structure predictor configuration.
        mpnn: ProteinMPNN interface sequence-model configuration.
        antibody: Antibody numbering, framework/CDR masks, and chain conventions.
        design: Design, scoring, and candidate-filtering defaults.

    Examples:
        >>> from ofoldx.models.rfantibody import RfAntibodyConfig
        >>> config = RfAntibodyConfig()
        >>> config.diffuser.num_timesteps
        50
    """

    denoiser: RfAntibodyDenoiserConfig = RfAntibodyDenoiserConfig()
    diffuser: RfAntibodyDiffuserConfig = RfAntibodyDiffuserConfig()
    preprocess: RfAntibodyPreprocessConfig = RfAntibodyPreprocessConfig()
    rf2: RfAntibodyRf2Config = RfAntibodyRf2Config()
    mpnn: RfAntibodyMpnnConfig = RfAntibodyMpnnConfig()
    antibody: RfAntibodyAntibodyConfig = RfAntibodyAntibodyConfig()
    design: RfAntibodyDesignConfig = RfAntibodyDesignConfig()

    def validate(self) -> None:
        r"""Validate every nested RFantibody configuration node."""
        if not isinstance(self.denoiser, RfAntibodyDenoiserConfig):
            self.denoiser = RfAntibodyDenoiserConfig(dict(self.denoiser))
        if not isinstance(self.diffuser, RfAntibodyDiffuserConfig):
            self.diffuser = RfAntibodyDiffuserConfig(dict(self.diffuser))
        if not isinstance(self.preprocess, RfAntibodyPreprocessConfig):
            self.preprocess = RfAntibodyPreprocessConfig(dict(self.preprocess))
        if not isinstance(self.rf2, RfAntibodyRf2Config):
            self.rf2 = RfAntibodyRf2Config(dict(self.rf2))
        if not isinstance(self.mpnn, RfAntibodyMpnnConfig):
            self.mpnn = RfAntibodyMpnnConfig(dict(self.mpnn))
        if not isinstance(self.antibody, RfAntibodyAntibodyConfig):
            self.antibody = RfAntibodyAntibodyConfig(dict(self.antibody))
        if not isinstance(self.design, RfAntibodyDesignConfig):
            self.design = RfAntibodyDesignConfig(dict(self.design))
        super().validate()
        self.denoiser.validate()
        self.diffuser.validate()
        self.preprocess.validate()
        self.rf2.validate()
        self.mpnn.validate()
        self.antibody.validate()
        self.design.validate()
