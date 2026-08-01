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

r"""Configuration for Boltz-1."""

from __future__ import annotations

from chanfig import Config

from ...data.molecular import ELEMENTS
from ...errors import RequestRef, fail


def _check_positive_int(name: str, value: int) -> None:
    if value < 1:
        fail("value_invalid", RequestRef(name, str(value)), minimum=1)


def _check_nonnegative_int(name: str, value: int) -> None:
    if value < 0:
        fail("value_invalid", RequestRef(name, str(value)), minimum=0)


def _check_positive_float(name: str, value: float) -> None:
    if not (value > 0):
        fail("value_invalid", RequestRef(name, str(value)))


def _check_dropout(name: str, value: float) -> None:
    if not (0.0 <= value < 1.0):
        fail("value_invalid", RequestRef(name, str(value)))


def _check_divisible(name: str, size: int, divisor_name: str, divisor: int) -> None:
    if size % divisor != 0:
        fail("value_invalid", RequestRef(name, str(size)), **{divisor_name: divisor})


class Boltz1InputEmbeddingsConfig(Config):
    r"""
    Configure the Boltz-1 input embedder.

    Attributes:
        num_atom_encoder_blocks: Number of atom encoder blocks.
        num_atom_encoder_attention_heads: Number of atom encoder attention heads.
        use_atom_encoder: Whether to encode atom features into token states.
    """

    num_atom_encoder_blocks: int = 3
    num_atom_encoder_attention_heads: int = 4
    use_atom_encoder: bool = True

    def validate(self) -> None:
        super().validate()
        _check_nonnegative_int("num_atom_encoder_blocks", self.num_atom_encoder_blocks)
        _check_positive_int("num_atom_encoder_attention_heads", self.num_atom_encoder_attention_heads)


class Boltz1TrunkConfig(Config):
    r"""
    Configure the Boltz-1 MSA and Pairformer trunk.

    Attributes:
        num_pairformer_blocks: Number of Pairformer blocks in the trunk.
        num_pair_attention_heads: Number of heads in pair-biased attention.
        num_msa_blocks: Number of MSA blocks.
        msa_size: Width of the projected MSA representation.
        msa_attention_head_size: Per-head width of MSA attention.
        num_msa_attention_heads: Number of heads in MSA pair-weighted averaging.
        msa_outer_product_hidden_size: Hidden width of the MSA outer-product mean.
        msa_triangle_attention_head_size: Per-head width of MSA-path triangle attention.
        num_msa_triangle_attention_heads: Number of MSA-path triangle-attention heads.
        trunk_triangle_attention_head_size: Per-head width of trunk triangle attention.
        num_trunk_triangle_attention_heads: Number of trunk triangle-attention heads.
        use_paired_feature: Whether to use the MSA pairing feature.
        trunk_pair_dropout: Dropout applied to the Pairformer pair track.
        msa_dropout: Dropout applied inside the MSA trunk.
        msa_pair_dropout: Pair-track dropout applied inside the MSA trunk.
        update_single: Whether the Pairformer trunk updates the single track.
        checkpoint_group_size: Number of Pairformer blocks grouped into one activation-checkpoint segment.
    """

    num_pairformer_blocks: int = 48
    num_pair_attention_heads: int = 16
    num_msa_blocks: int = 4
    msa_size: int = 64
    msa_attention_head_size: int = 32
    num_msa_attention_heads: int = 8
    msa_outer_product_hidden_size: int = 32
    msa_triangle_attention_head_size: int = 32
    num_msa_triangle_attention_heads: int = 4
    trunk_triangle_attention_head_size: int = 32
    num_trunk_triangle_attention_heads: int = 4
    use_paired_feature: bool = False
    trunk_pair_dropout: float = 0.25
    msa_dropout: float = 0.15
    msa_pair_dropout: float = 0.25
    update_single: bool = True
    checkpoint_group_size: int = 1

    def validate(self) -> None:
        super().validate()
        _check_nonnegative_int("num_pairformer_blocks", self.num_pairformer_blocks)
        _check_positive_int("num_pair_attention_heads", self.num_pair_attention_heads)
        _check_nonnegative_int("num_msa_blocks", self.num_msa_blocks)
        _check_positive_int("msa_size", self.msa_size)
        _check_positive_int("msa_attention_head_size", self.msa_attention_head_size)
        _check_positive_int("num_msa_attention_heads", self.num_msa_attention_heads)
        _check_positive_int("msa_outer_product_hidden_size", self.msa_outer_product_hidden_size)
        _check_positive_int("msa_triangle_attention_head_size", self.msa_triangle_attention_head_size)
        _check_positive_int("num_msa_triangle_attention_heads", self.num_msa_triangle_attention_heads)
        _check_positive_int("trunk_triangle_attention_head_size", self.trunk_triangle_attention_head_size)
        _check_positive_int("num_trunk_triangle_attention_heads", self.num_trunk_triangle_attention_heads)
        _check_dropout("trunk_pair_dropout", self.trunk_pair_dropout)
        _check_dropout("msa_dropout", self.msa_dropout)
        _check_dropout("msa_pair_dropout", self.msa_pair_dropout)
        _check_positive_int("checkpoint_group_size", self.checkpoint_group_size)


class Boltz1DenoiserConfig(Config):
    r"""
    Configure the Boltz-1 learned coordinate denoiser.

    Attributes:
        sigma_data: EDM data standard deviation used by the preconditioner and noise schedule.
        atom_hidden_size: Width of the atom single representation.
        atom_pair_hidden_size: Width of the windowed atom-pair representation.
        num_token_encoder_blocks: Number of conditioned token-encoder blocks in the score model.
        num_token_encoder_attention_heads: Head count for the token encoder.
        num_atom_encoder_blocks: Number of atom-attention encoder blocks in the denoiser.
        num_atom_decoder_blocks: Number of atom-attention decoder blocks in the denoiser.
        num_atom_attention_heads: Head count shared by the denoiser atom encoder and decoder.
        num_query_atoms: Query-window size for the local atom attention.
        num_key_atoms: Key-window size for the local atom attention.
        num_conditioning_transitions: Number of transitions in each diffusion conditioner.
        align_reverse_diffusion: Whether to use weighted rigid alignment to the denoised coordinates at each step.
    """

    sigma_data: float = 16.0
    atom_hidden_size: int = 128
    atom_pair_hidden_size: int = 16
    num_token_encoder_blocks: int = 24
    num_token_encoder_attention_heads: int = 16
    num_atom_encoder_blocks: int = 3
    num_atom_decoder_blocks: int = 3
    num_atom_attention_heads: int = 4
    num_query_atoms: int = 32
    num_key_atoms: int = 128
    num_conditioning_transitions: int = 2
    align_reverse_diffusion: bool = True

    def validate(self) -> None:
        super().validate()
        _check_positive_float("sigma_data", self.sigma_data)
        _check_positive_int("atom_hidden_size", self.atom_hidden_size)
        _check_positive_int("atom_pair_hidden_size", self.atom_pair_hidden_size)
        _check_nonnegative_int("num_token_encoder_blocks", self.num_token_encoder_blocks)
        _check_positive_int("num_token_encoder_attention_heads", self.num_token_encoder_attention_heads)
        _check_nonnegative_int("num_atom_encoder_blocks", self.num_atom_encoder_blocks)
        _check_nonnegative_int("num_atom_decoder_blocks", self.num_atom_decoder_blocks)
        _check_positive_int("num_atom_attention_heads", self.num_atom_attention_heads)
        _check_divisible(
            "atom_hidden_size",
            self.atom_hidden_size,
            "num_atom_attention_heads",
            self.num_atom_attention_heads,
        )
        _check_positive_int("num_query_atoms", self.num_query_atoms)
        _check_positive_int("num_key_atoms", self.num_key_atoms)
        _check_nonnegative_int("num_conditioning_transitions", self.num_conditioning_transitions)


class Boltz1SamplerConfig(Config):
    r"""
    Configure the Boltz-1 EDM reverse-diffusion schedule.

    Attributes:
        num_sampling_steps: Number of reverse-diffusion steps.
        rho: Exponent controlling the spacing of the noise schedule.
        max_noise_level: Highest noise level in units of ``sigma_data``.
        min_noise_level: Lowest nonzero noise level in units of ``sigma_data``.
        churn_rate: Stochastic-churn factor added above ``min_churn_noise_level``.
        min_churn_noise_level: Noise level above which churn is applied.
        noise_scale: Multiplier on the churn-injected noise.
        step_scale: Multiplier on the Euler update step.
    """

    num_sampling_steps: int = 200
    rho: float = 8.0
    max_noise_level: float = 160.0
    min_noise_level: float = 4e-4
    churn_rate: float = 0.605
    min_churn_noise_level: float = 1.107
    noise_scale: float = 0.901
    step_scale: float = 1.638

    def validate(self) -> None:
        super().validate()
        _check_positive_int("num_sampling_steps", self.num_sampling_steps)
        _check_positive_float("rho", self.rho)
        _check_positive_float("min_noise_level", self.min_noise_level)
        if not (self.max_noise_level > self.min_noise_level):
            fail(
                "value_invalid",
                RequestRef("max_noise_level", str(self.max_noise_level)),
                min_noise_level=self.min_noise_level,
            )


class Boltz1ConfidenceConfig(Config):
    r"""
    Configure the Boltz-1 confidence head.

    Attributes:
        enabled: Whether to build and run the confidence/ranking head at all.
        imitate_trunk: Whether the confidence head re-runs a full trunk-like stack instead of reusing trunk outputs.
        compute_pae: Whether to emit PAE logits and pTM/ipTM ranking metrics.
        num_pairformer_blocks: Number of Pairformer blocks in the confidence head.
        num_pair_attention_heads: Number of pair-biased attention heads in the confidence head.
        triangle_attention_head_size: Per-head width of the confidence triangle attention.
        num_triangle_attention_heads: Confidence triangle-attention head count.
        num_distogram_bins: Number of bins for the confidence distance embedding.
        max_distance: Upper edge of the confidence distogram binning range, in angstroms.
        num_plddt_bins: Number of pLDDT output bins.
        num_pae_bins: Number of predicted-aligned-error output bins.
        num_pde_bins: Number of predicted-distance-error output bins.
        add_single_to_pair_product: Whether to add the single-input outer product into the pair track.
        add_single_input_to_single: Whether to inject the single-input representation into the single track.
        add_pair_input_to_pair: Whether to inject relative-position and bond features into the pair track.
        use_single_diffusion: Whether to condition on the accumulated final diffusion token representation.
        pair_dropout: Pair-track dropout in the confidence head. Applies when the head reuses trunk outputs.
        update_single: Whether a trunk-reuse confidence head updates the single track.
        ranking_plddt_weight: Weight on complex pLDDT when forming the combined ranking score.
        ranking_ptm_weight: Weight on pTM/ipTM when forming the combined ranking score.
        checkpoint_group_size: Number of Pairformer blocks grouped into one activation-checkpoint segment.
    """

    enabled: bool = True
    imitate_trunk: bool = True
    compute_pae: bool = True
    num_pairformer_blocks: int = 48
    num_pair_attention_heads: int = 16
    triangle_attention_head_size: int = 32
    num_triangle_attention_heads: int = 4
    num_distogram_bins: int = 64
    max_distance: float = 22.0
    num_plddt_bins: int = 50
    num_pae_bins: int = 64
    num_pde_bins: int = 64
    add_single_to_pair_product: bool = True
    add_single_input_to_single: bool = True
    add_pair_input_to_pair: bool = True
    use_single_diffusion: bool = True
    pair_dropout: float = 0.25
    update_single: bool = True
    ranking_plddt_weight: float = 4.0
    ranking_ptm_weight: float = 1.0
    checkpoint_group_size: int = 1

    def validate(self) -> None:
        super().validate()
        _check_nonnegative_int("num_pairformer_blocks", self.num_pairformer_blocks)
        _check_positive_int("num_pair_attention_heads", self.num_pair_attention_heads)
        _check_positive_int("triangle_attention_head_size", self.triangle_attention_head_size)
        _check_positive_int("num_triangle_attention_heads", self.num_triangle_attention_heads)
        if self.num_distogram_bins < 2:
            fail("value_invalid", RequestRef("num_distogram_bins", str(self.num_distogram_bins)), minimum=2)
        if not (self.max_distance > 2.0):
            fail("value_invalid", RequestRef("max_distance", str(self.max_distance)), minimum=2.0)
        _check_positive_int("num_plddt_bins", self.num_plddt_bins)
        _check_positive_int("num_pae_bins", self.num_pae_bins)
        _check_positive_int("num_pde_bins", self.num_pde_bins)
        _check_dropout("pair_dropout", self.pair_dropout)
        _check_positive_int("checkpoint_group_size", self.checkpoint_group_size)


class Boltz1AtomFeaturesConfig(Config):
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
        if self.element_vocab_size < len(ELEMENTS):
            fail("value_invalid", RequestRef("element_vocab_size", str(self.element_vocab_size)), minimum=len(ELEMENTS))
        if self.atom_name_vocab_size < 64:
            fail("value_invalid", RequestRef("atom_name_vocab_size", str(self.atom_name_vocab_size)), minimum=64)

    @property
    def element_slice(self) -> slice:
        r"""Element channels after position, charge, and reference availability."""
        return slice(5, 5 + self.element_vocab_size)

    @property
    def size(self) -> int:
        r"""Width of reference atom features."""
        return self.element_slice.stop + 4 * self.atom_name_vocab_size


class Boltz1Config(Config):
    r"""
    Configure the [`Boltz1Model`][ofoldx.models.boltz1.Boltz1Model] graph.

    Attributes:
        single_size: Width of the single (token) representation.
        pair_size: Width of the pair representation.
        atom_hidden_size: Width of the atom single representation.
        atom_pair_hidden_size: Width of the windowed atom-pair representation.
        num_distogram_bins: Number of bins for the trunk distogram head.
        fourier_embedding_size: Width of the Fourier noise-level embedding.
        max_relative_residue: Largest unclipped residue or token offset.
        max_relative_chain: Largest unclipped symmetry-copy offset.
        num_recycles: Number of trunk passes, including the initial pass.
        use_msa: Whether to build and run the MSA trunk.
        atom_features: Reference atom feature layout.
        input_embeddings: Input-embeddings configuration.
        trunk: MSA and Pairformer trunk configuration.
        denoiser: Coordinate denoiser configuration.
        sampler: Reverse-diffusion sampler configuration.
        confidence: Confidence head configuration.

    Examples:
        >>> from ofoldx.models.boltz1 import Boltz1Config
        >>> config = Boltz1Config(num_recycles=2)
        >>> config.num_recycles
        2
    """

    single_size: int = 384
    pair_size: int = 128
    atom_hidden_size: int = 128
    atom_pair_hidden_size: int = 16
    num_distogram_bins: int = 64
    fourier_embedding_size: int = 256
    max_relative_residue: int = 32
    max_relative_chain: int = 2
    num_recycles: int = 4
    use_msa: bool = True
    atom_features: Boltz1AtomFeaturesConfig = Boltz1AtomFeaturesConfig()
    input_embeddings: Boltz1InputEmbeddingsConfig = Boltz1InputEmbeddingsConfig()
    trunk: Boltz1TrunkConfig = Boltz1TrunkConfig()
    denoiser: Boltz1DenoiserConfig = Boltz1DenoiserConfig()
    sampler: Boltz1SamplerConfig = Boltz1SamplerConfig()
    confidence: Boltz1ConfidenceConfig = Boltz1ConfidenceConfig()

    def validate(self) -> None:
        super().validate()
        _check_positive_int("single_size", self.single_size)
        _check_positive_int("pair_size", self.pair_size)
        _check_positive_int("atom_hidden_size", self.atom_hidden_size)
        _check_positive_int("atom_pair_hidden_size", self.atom_pair_hidden_size)
        _check_positive_int("num_distogram_bins", self.num_distogram_bins)
        _check_positive_int("fourier_embedding_size", self.fourier_embedding_size)
        _check_divisible("fourier_embedding_size", self.fourier_embedding_size, "even", 2)
        _check_nonnegative_int("max_relative_residue", self.max_relative_residue)
        _check_nonnegative_int("max_relative_chain", self.max_relative_chain)
        _check_positive_int("num_recycles", self.num_recycles)
        _check_divisible(
            "atom_hidden_size",
            self.atom_hidden_size,
            "num_atom_encoder_attention_heads",
            self.input_embeddings.num_atom_encoder_attention_heads,
        )
        _check_divisible(
            "single_size",
            self.single_size,
            "num_pair_attention_heads",
            self.trunk.num_pair_attention_heads,
        )
        _check_divisible(
            "token_hidden_size",
            2 * self.single_size,
            "num_token_encoder_attention_heads",
            self.denoiser.num_token_encoder_attention_heads,
        )
        if self.confidence.enabled and not self.confidence.imitate_trunk:
            _check_divisible(
                "single_size",
                self.single_size,
                "confidence_num_pair_attention_heads",
                self.confidence.num_pair_attention_heads,
            )

    @property
    def atom_feature_size(self) -> int:
        r"""Width of reference atom features."""
        return self.atom_features.size

    @property
    def relative_position_size(self) -> int:
        r"""Width of the residue, token, entity and chain position features."""
        residue_size = 2 * (self.max_relative_residue + 1)
        chain_size = 2 * (self.max_relative_chain + 1)
        return 2 * residue_size + 1 + chain_size


class Boltz1ProcessorConfig(Config):
    r"""
    Configure Boltz-1 input processing.

    Attributes:
        atom_features: Reference atom feature layout.
        max_msa_depth: Maximum number of input MSA rows, including the query.
        seed: Seed used to embed missing reference conformers.
    """

    atom_features: Boltz1AtomFeaturesConfig = Boltz1AtomFeaturesConfig()
    max_msa_depth: int = 8192
    seed: int = 1016

    def validate(self) -> None:
        super().validate()
        _check_positive_int("max_msa_depth", self.max_msa_depth)
