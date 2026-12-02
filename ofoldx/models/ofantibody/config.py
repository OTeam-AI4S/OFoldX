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

r"""Configuration for OFAntibody."""

from __future__ import annotations

from typing import Literal

from chanfig import Config

from ...data.molecular import ELEMENTS
from ...data.tokenization import TOKENS
from ...errors import RequestRef, fail
from ..config import DistogramConfig, InputEmbeddingsConfig

OFAntibodyHeadName = Literal["crystal", "distill", "crystal_pdb"]
OFAntibodyTemplateMode = Literal["rigid", "flex"]


class OFAntibodyConstraintEmbeddingsConfig(Config):
    r"""
    Configure the OFAntibody constraint embedder.

    Attributes:
        hidden_size: Width of the constraint pair representation.
        num_blocks: Number of constraint pair-update blocks.
        num_distogram_bins: Number of constraint distance bins.
        min_distance: Lower distance-bin edge, in angstroms.
        max_distance: Upper distance-bin edge, in angstroms.
        dropout: Dropout probability in the constraint pair-update stack.
    """

    hidden_size: int = 64
    num_blocks: int = 2
    num_distogram_bins: int = 39
    min_distance: float = 3.25
    max_distance: float = 50.75
    dropout: float = 0.25

    def validate(self) -> None:
        super().validate()
        if self.hidden_size < 1:
            fail("value_invalid", RequestRef("hidden_size", str(self.hidden_size)), minimum=1)
        if self.num_blocks < 1:
            fail("value_invalid", RequestRef("num_blocks", str(self.num_blocks)), minimum=1)
        if self.num_distogram_bins < 2:
            fail("value_invalid", RequestRef("num_distogram_bins", str(self.num_distogram_bins)), minimum=2)
        if self.max_distance <= self.min_distance:
            fail("value_invalid", RequestRef("max_distance", str(self.max_distance)), minimum=self.min_distance)
        if not 0.0 <= self.dropout < 1.0:
            fail("value_invalid", RequestRef("dropout", str(self.dropout)), minimum=0.0, maximum=1.0)


class OFAntibodyTrunkConfig(Config):
    r"""
    Configure the OFAntibody MSA and Pairformer trunk.

    Attributes:
        num_pairformer_blocks: Number of Pairformer blocks.
        num_pair_attention_heads: Number of attention heads in Pairformer single attention.
        trunk_triangle_multiplication_hidden_size: Hidden width of Pairformer triangle multiplication.
        trunk_triangle_attention_head_size: Per-head width of Pairformer triangle attention.
        num_trunk_triangle_attention_heads: Number of heads in Pairformer triangle attention.
        trunk_expansion: Feed-forward expansion factor in Pairformer blocks.
        trunk_pair_dropout: Pair-track dropout inside Pairformer blocks.
        checkpoint_group_size: Number of Pairformer blocks grouped per activation checkpoint.
        msa_size: Width of the MSA representation.
        num_msa_stages: Number of MSA stages, including the final pair-only update.
        msa_outer_product_hidden_size: Hidden width of MSA outer-product mean.
        num_msa_attention_heads: Number of heads in MSA pair-weighted averaging.
        msa_attention_head_size: Optional per-head width in MSA pair-weighted averaging.
        msa_triangle_multiplication_hidden_size: Hidden width of MSA triangle multiplication.
        msa_triangle_attention_head_size: Per-head width of MSA triangle attention.
        num_msa_triangle_attention_heads: Number of heads in MSA triangle attention.
        msa_expansion: Feed-forward expansion factor inside the MSA module.
        msa_dropout: Rowwise MSA dropout probability.
        msa_pair_dropout: Pair-track dropout inside the MSA module.
    """

    num_pairformer_blocks: int = 48
    num_pair_attention_heads: int = 16
    trunk_triangle_multiplication_hidden_size: int = 128
    trunk_triangle_attention_head_size: int = 32
    num_trunk_triangle_attention_heads: int = 4
    trunk_expansion: int = 4
    trunk_pair_dropout: float = 0.25
    checkpoint_group_size: int = 1
    msa_size: int = 64
    num_msa_stages: int = 4
    msa_outer_product_hidden_size: int = 32
    num_msa_attention_heads: int = 8
    msa_attention_head_size: int | None = None
    msa_triangle_multiplication_hidden_size: int = 128
    msa_triangle_attention_head_size: int = 32
    num_msa_triangle_attention_heads: int = 4
    msa_expansion: int = 4
    msa_dropout: float = 0.15
    msa_pair_dropout: float = 0.25

    def validate(self) -> None:
        super().validate()
        if self.num_pairformer_blocks < 1:
            fail("value_invalid", RequestRef("num_pairformer_blocks", str(self.num_pairformer_blocks)), minimum=1)
        if self.num_pair_attention_heads < 1:
            fail("value_invalid", RequestRef("num_pair_attention_heads", str(self.num_pair_attention_heads)), minimum=1)
        if self.trunk_triangle_multiplication_hidden_size < 1:
            fail(
                "value_invalid",
                RequestRef(
                    "trunk_triangle_multiplication_hidden_size", str(self.trunk_triangle_multiplication_hidden_size)
                ),
                minimum=1,
            )
        if self.trunk_triangle_attention_head_size < 1:
            fail(
                "value_invalid",
                RequestRef("trunk_triangle_attention_head_size", str(self.trunk_triangle_attention_head_size)),
                minimum=1,
            )
        if self.num_trunk_triangle_attention_heads < 1:
            fail(
                "value_invalid",
                RequestRef("num_trunk_triangle_attention_heads", str(self.num_trunk_triangle_attention_heads)),
                minimum=1,
            )
        if self.trunk_expansion < 1:
            fail("value_invalid", RequestRef("trunk_expansion", str(self.trunk_expansion)), minimum=1)
        if not 0.0 <= self.trunk_pair_dropout < 1.0:
            fail(
                "value_invalid",
                RequestRef("trunk_pair_dropout", str(self.trunk_pair_dropout)),
                minimum=0.0,
                maximum=1.0,
            )
        if self.checkpoint_group_size < 1:
            fail("value_invalid", RequestRef("checkpoint_group_size", str(self.checkpoint_group_size)), minimum=1)
        if self.msa_size < 1:
            fail("value_invalid", RequestRef("msa_size", str(self.msa_size)), minimum=1)
        if self.num_msa_stages < 1:
            fail("value_invalid", RequestRef("num_msa_stages", str(self.num_msa_stages)), minimum=1)
        if self.msa_outer_product_hidden_size < 1:
            fail(
                "value_invalid",
                RequestRef("msa_outer_product_hidden_size", str(self.msa_outer_product_hidden_size)),
                minimum=1,
            )
        if self.num_msa_attention_heads < 1:
            fail("value_invalid", RequestRef("num_msa_attention_heads", str(self.num_msa_attention_heads)), minimum=1)
        if self.msa_attention_head_size is not None and self.msa_attention_head_size < 1:
            fail("value_invalid", RequestRef("msa_attention_head_size", str(self.msa_attention_head_size)), minimum=1)
        if self.msa_triangle_multiplication_hidden_size < 1:
            fail(
                "value_invalid",
                RequestRef(
                    "msa_triangle_multiplication_hidden_size", str(self.msa_triangle_multiplication_hidden_size)
                ),
                minimum=1,
            )
        if self.msa_triangle_attention_head_size < 1:
            fail(
                "value_invalid",
                RequestRef("msa_triangle_attention_head_size", str(self.msa_triangle_attention_head_size)),
                minimum=1,
            )
        if self.num_msa_triangle_attention_heads < 1:
            fail(
                "value_invalid",
                RequestRef("num_msa_triangle_attention_heads", str(self.num_msa_triangle_attention_heads)),
                minimum=1,
            )
        if self.msa_expansion < 1:
            fail("value_invalid", RequestRef("msa_expansion", str(self.msa_expansion)), minimum=1)
        if not 0.0 <= self.msa_dropout < 1.0:
            fail("value_invalid", RequestRef("msa_dropout", str(self.msa_dropout)), minimum=0.0, maximum=1.0)
        if not 0.0 <= self.msa_pair_dropout < 1.0:
            fail("value_invalid", RequestRef("msa_pair_dropout", str(self.msa_pair_dropout)), minimum=0.0, maximum=1.0)


class OFAntibodyDenoiserConfig(Config):
    r"""
    Configure the OFAntibody multi-head coordinate denoiser.

    Attributes:
        num_common_blocks: Shared token-transformer blocks executed before the active head.
        num_head_blocks: Head-specific token-transformer blocks per head.
        num_token_encoder_attention_heads: Number of token encoder attention heads.
        heads: Registered multi-head decoder branch names.
        default_head: Default diffusion branch when no head is specified.
        sigma_data: Data noise scale used by EDM preconditioning, in angstroms.
        atom_hidden_size: Width of atom single features.
        atom_pair_hidden_size: Width of atom pair features.
        token_hidden_size: Width of denoiser token features.
        num_atom_encoder_blocks: Number of atom encoder blocks.
        num_atom_encoder_attention_heads: Number of atom encoder attention heads.
        num_atom_decoder_blocks: Number of atom decoder blocks.
        num_atom_decoder_attention_heads: Number of atom decoder attention heads.
        num_query_atoms: Query-window size for local atom attention.
        num_key_atoms: Key-window size for local atom attention.
    """

    num_common_blocks: int = 8
    num_head_blocks: int = 16
    num_token_encoder_attention_heads: int = 16
    heads: tuple[str, ...] = ("crystal", "distill", "crystal_pdb")
    default_head: OFAntibodyHeadName = "crystal"
    sigma_data: float = 16.0
    atom_hidden_size: int = 128
    atom_pair_hidden_size: int = 16
    token_hidden_size: int = 768
    num_atom_encoder_blocks: int = 3
    num_atom_encoder_attention_heads: int = 4
    num_atom_decoder_blocks: int = 3
    num_atom_decoder_attention_heads: int = 4
    num_query_atoms: int = 32
    num_key_atoms: int = 128

    def validate(self) -> None:
        super().validate()
        if not self.heads:
            fail("value_invalid", RequestRef("heads", "()"), minimum=1)
        if len(set(self.heads)) != len(self.heads):
            fail("value_invalid", RequestRef("heads", str(self.heads)), invariant="unique")
        if self.default_head not in self.heads:
            fail("value_invalid", RequestRef("default_head", str(self.default_head)), expected=self.heads)
        if self.num_common_blocks < 0:
            fail("value_invalid", RequestRef("num_common_blocks", str(self.num_common_blocks)), minimum=0)
        if self.num_head_blocks < 1:
            fail("value_invalid", RequestRef("num_head_blocks", str(self.num_head_blocks)), minimum=1)
        if self.num_token_encoder_attention_heads < 1:
            fail(
                "value_invalid",
                RequestRef("num_token_encoder_attention_heads", str(self.num_token_encoder_attention_heads)),
                minimum=1,
            )
        if self.sigma_data <= 0.0:
            fail("value_invalid", RequestRef("sigma_data", str(self.sigma_data)), minimum=0.0)
        if self.atom_hidden_size < 1 or self.atom_pair_hidden_size < 1 or self.token_hidden_size < 1:
            fail("value_invalid", RequestRef("token_hidden_size", str(self.token_hidden_size)), minimum=1)
        if self.token_hidden_size % self.num_token_encoder_attention_heads != 0:
            fail(
                "value_invalid",
                RequestRef("num_token_encoder_attention_heads", str(self.num_token_encoder_attention_heads)),
            )
        if self.num_atom_encoder_blocks < 1 or self.num_atom_decoder_blocks < 1:
            fail("value_invalid", RequestRef("num_atom_encoder_blocks", str(self.num_atom_encoder_blocks)), minimum=1)
        if self.num_atom_encoder_attention_heads < 1 or self.num_atom_decoder_attention_heads < 1:
            fail(
                "value_invalid",
                RequestRef("num_atom_encoder_attention_heads", str(self.num_atom_encoder_attention_heads)),
                minimum=1,
            )
        if self.num_query_atoms < 1 or self.num_key_atoms < 1:
            fail("value_invalid", RequestRef("num_query_atoms", str(self.num_query_atoms)), minimum=1)


class OFAntibodySamplerConfig(Config):
    r"""
    Configure the OFAntibody EDM coordinate sampler.

    Attributes:
        num_sampling_steps: Default reverse-diffusion step count.
        churn_rate: Extra-noise fraction while ``sigma_next > min_churn_noise_level``.
        min_churn_noise_level: Lower noise threshold in angstroms for stochastic churn.
        noise_scale: Churn noise standard-deviation multiplier.
        high_noise_step_scale: Euler step scale when ``sigma_next >= step_scale_threshold``.
        low_noise_step_scale: Euler step scale when ``sigma_next < step_scale_threshold``.
        step_scale_threshold: Noise-level threshold in angstroms switching step scales.
        max_noise_level: Highest noise level in the EDM schedule, in angstroms.
        min_noise_level: Lowest non-zero noise level in the EDM schedule, in angstroms.
        rho: Exponent shaping noise-level spacing.
    """

    num_sampling_steps: int = 200
    churn_rate: float = 0.8
    min_churn_noise_level: float = 1.0
    noise_scale: float = 1.003
    high_noise_step_scale: float = 2.0
    low_noise_step_scale: float = 1.0
    step_scale_threshold: float = 0.65
    max_noise_level: float = 160.0
    min_noise_level: float = 4e-4
    rho: float = 7.0

    def validate(self) -> None:
        super().validate()
        if self.num_sampling_steps < 1:
            fail("value_invalid", RequestRef("num_sampling_steps", str(self.num_sampling_steps)), minimum=1)
        if self.churn_rate < 0.0 or self.noise_scale <= 0.0:
            fail("value_invalid", RequestRef("churn_rate", str(self.churn_rate)), minimum=0.0)
        if self.high_noise_step_scale <= 0.0 or self.low_noise_step_scale <= 0.0:
            fail("value_invalid", RequestRef("high_noise_step_scale", str(self.high_noise_step_scale)), minimum=0.0)
        if self.step_scale_threshold <= 0.0:
            fail("value_invalid", RequestRef("step_scale_threshold", str(self.step_scale_threshold)), minimum=0.0)
        if self.max_noise_level <= self.min_noise_level or self.min_noise_level <= 0.0:
            fail(
                "value_invalid", RequestRef("max_noise_level", str(self.max_noise_level)), minimum=self.min_noise_level
            )
        if self.rho <= 0.0:
            fail("value_invalid", RequestRef("rho", str(self.rho)), minimum=0.0)


class OFAntibodyConfidenceConfig(Config):
    r"""
    Configure the OFAntibody confidence head.

    Attributes:
        num_plddt_bins: Number of pLDDT bins.
        num_resolved_bins: Number of atom-resolved classification bins.
        num_pae_bins: Number of PAE bins.
        num_pde_bins: Number of PDE bins.
        distance_bin_start: Lower distance-bin edge in angstroms.
        distance_bin_end: Upper distance-bin edge in angstroms.
        distance_bin_step: Distance-bin step width in angstroms.
        max_atoms_per_token: Maximum intra-token atom index table size.
        single_max_abs: Optional clamp on the absolute value of single-representation features.
        num_pairformer_blocks: Number of confidence Pairformer blocks.
        num_pair_attention_heads: Number of attention heads used for pair-biased attention.
        triangle_multiplication_hidden_size: Hidden width of the triangle-multiplication update.
        triangle_attention_head_size: Per-head hidden width of triangle attention.
        num_triangle_attention_heads: Number of triangle-attention heads.
        expansion: Feed-forward expansion factor inside the Pairformer transition.
        pair_dropout: Dropout probability applied inside the confidence Pairformer.
        checkpoint_group_size: Number of confidence Pairformer blocks grouped per activation checkpoint.
    """

    num_plddt_bins: int = 50
    num_resolved_bins: int = 2
    num_pae_bins: int = 64
    num_pde_bins: int = 64
    distance_bin_start: float = 3.25
    distance_bin_end: float = 52.0
    distance_bin_step: float = 1.25
    max_atoms_per_token: int = 24
    single_max_abs: float | None = None
    num_pairformer_blocks: int = 4
    num_pair_attention_heads: int = 16
    triangle_multiplication_hidden_size: int = 128
    triangle_attention_head_size: int = 32
    num_triangle_attention_heads: int = 4
    expansion: int = 4
    pair_dropout: float = 0.0
    checkpoint_group_size: int = 1

    def validate(self) -> None:
        super().validate()
        if self.num_plddt_bins < 1 or self.num_pae_bins < 1 or self.num_pde_bins < 1:
            fail("value_invalid", RequestRef("num_plddt_bins", str(self.num_plddt_bins)), minimum=1)
        if self.num_resolved_bins < 2:
            fail("value_invalid", RequestRef("num_resolved_bins", str(self.num_resolved_bins)), minimum=2)
        if self.distance_bin_step <= 0.0 or self.distance_bin_end <= self.distance_bin_start:
            fail(
                "value_invalid",
                RequestRef("distance_bin_end", str(self.distance_bin_end)),
                minimum=self.distance_bin_start,
            )
        if self.max_atoms_per_token < 1:
            fail("value_invalid", RequestRef("max_atoms_per_token", str(self.max_atoms_per_token)), minimum=1)
        if self.single_max_abs is not None and self.single_max_abs <= 0.0:
            fail("value_invalid", RequestRef("single_max_abs", str(self.single_max_abs)), minimum=0.0)
        if self.num_pairformer_blocks < 1 or self.num_pair_attention_heads < 1:
            fail("value_invalid", RequestRef("num_pairformer_blocks", str(self.num_pairformer_blocks)), minimum=1)
        if self.triangle_multiplication_hidden_size < 1 or self.triangle_attention_head_size < 1:
            fail(
                "value_invalid",
                RequestRef("triangle_attention_head_size", str(self.triangle_attention_head_size)),
                minimum=1,
            )
        if self.num_triangle_attention_heads < 1 or self.expansion < 1:
            fail("value_invalid", RequestRef("expansion", str(self.expansion)), minimum=1)
        if not 0.0 <= self.pair_dropout < 1.0:
            fail("value_invalid", RequestRef("pair_dropout", str(self.pair_dropout)), minimum=0.0, maximum=1.0)
        if self.checkpoint_group_size < 1:
            fail("value_invalid", RequestRef("checkpoint_group_size", str(self.checkpoint_group_size)), minimum=1)


class OFAntibodyAtomFeaturesConfig(Config):
    r"""
    Configure the reference atom feature layout.

    Attributes:
        element_vocab_size: Number of element categories.
        atom_name_vocab_size: Number of categories per atom-name character.
    """

    element_vocab_size: int = 128
    atom_name_vocab_size: int = 64

    def validate(self) -> None:
        super().validate()
        num_elements = len(ELEMENTS) - 1
        if self.element_vocab_size < num_elements:
            fail("value_invalid", RequestRef("element_vocab_size", str(self.element_vocab_size)), minimum=num_elements)
        if self.atom_name_vocab_size < 64:
            fail("value_invalid", RequestRef("atom_name_vocab_size", str(self.atom_name_vocab_size)), minimum=64)

    @property
    def size(self) -> int:
        r"""Width of reference availability, element, and four atom-name characters."""
        return 1 + self.element_vocab_size + 4 * self.atom_name_vocab_size


class OFAntibodyConfig(Config):
    r"""
    Configure the [`OFAntibodyModel`][ofoldx.models.ofantibody.OFAntibodyModel] graph.

    Attributes:
        single_size: Width of the token representation.
        pair_size: Width of the pair representation.
        max_relative_residue: Largest unclipped residue or token offset.
        max_relative_chain: Largest unclipped symmetry-copy offset.
        num_recycles: Number of trunk passes, including the initial pass.
        multiclass: Whether to include the arm-routing feature.
        atom_features: Reference atom feature layout.
        input_embeddings: Atom-to-token input embedding configuration.
        constraint_embeddings: Constraint embedding configuration.
        trunk: MSA and Pairformer trunk configuration.
        denoiser: Multi-head coordinate denoiser configuration.
        sampler: EDM coordinate sampler configuration.
        distogram: Token-pair distogram head configuration.
        confidence: Confidence head configuration.

    Examples:
        >>> from ofoldx.models.ofantibody import OFAntibodyConfig
        >>> config = OFAntibodyConfig(distogram={"num_distogram_bins": 32})
        >>> config.distogram.num_distogram_bins
        32
    """

    single_size: int = 384
    pair_size: int = 128
    max_relative_residue: int = 32
    max_relative_chain: int = 2
    num_recycles: int = 10
    multiclass: bool = False
    atom_features: OFAntibodyAtomFeaturesConfig = OFAntibodyAtomFeaturesConfig()
    input_embeddings: InputEmbeddingsConfig = InputEmbeddingsConfig()
    constraint_embeddings: OFAntibodyConstraintEmbeddingsConfig = OFAntibodyConstraintEmbeddingsConfig()
    trunk: OFAntibodyTrunkConfig = OFAntibodyTrunkConfig()
    denoiser: OFAntibodyDenoiserConfig = OFAntibodyDenoiserConfig()
    sampler: OFAntibodySamplerConfig = OFAntibodySamplerConfig()
    distogram: DistogramConfig = DistogramConfig()
    confidence: OFAntibodyConfidenceConfig = OFAntibodyConfidenceConfig()

    @property
    def atom_feature_size(self) -> int:
        r"""Width of reference atom features."""
        return self.atom_features.size

    @property
    def design_feature_size(self) -> int:
        r"""Width of the generated-position indicator."""
        return 1

    @property
    def token_feature_size(self) -> int:
        r"""Width of token identity, MSA profile, deletion mean, hotspot, and optional arm-routing features."""
        return 2 * len(TOKENS) + 2 + self.multiclass

    def validate(self) -> None:
        super().validate()
        self.atom_features.validate()
        self.constraint_embeddings.validate()
        self.trunk.validate()
        self.denoiser.validate()
        self.sampler.validate()
        self.confidence.validate()
        if self.single_size < 1 or self.pair_size < 1:
            fail("value_invalid", RequestRef("pair_size", str(self.pair_size)), minimum=1)
        if self.max_relative_residue < 0 or self.max_relative_chain < 0:
            fail("value_invalid", RequestRef("max_relative_residue", str(self.max_relative_residue)), minimum=0)
        if self.num_recycles < 1:
            fail("value_invalid", RequestRef("num_recycles", str(self.num_recycles)), minimum=1)
        if self.distogram.num_distogram_bins < 2:
            fail(
                "value_invalid",
                RequestRef("distogram.num_distogram_bins", str(self.distogram.num_distogram_bins)),
                minimum=2,
            )


class OFAntibodyProcessorConfig(Config):
    r"""
    Configure OFAntibody input processing.

    Attributes:
        atom_features: Reference atom feature layout.
        template: Intra-group framework distogram mode (``"rigid"`` or ``"flex"``).
        multiclass: Whether to include the arm-routing feature.
        augment_reference_positions: Whether per-residue reference conformers receive
            random rigid augmentation during preparation.
        seed: Seed used to embed missing reference conformers.
    """

    atom_features: OFAntibodyAtomFeaturesConfig = OFAntibodyAtomFeaturesConfig()
    template: OFAntibodyTemplateMode = "rigid"
    multiclass: bool = False
    augment_reference_positions: bool = True
    seed: int = 1016

    def validate(self) -> None:
        super().validate()
        self.atom_features.validate()
        if self.template not in ("rigid", "flex"):
            fail("value_invalid", RequestRef("template", str(self.template)), expected=("rigid", "flex"))
