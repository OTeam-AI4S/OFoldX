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

r"""Configuration for AlphaFold 3."""

from __future__ import annotations

from chanfig import Config

from ...data.molecular import ELEMENTS
from ...data.tokenization import TOKENS
from ...errors import RequestRef, fail
from ..config import (
    DenoiserConfig,
    DistogramConfig,
    InputEmbeddingsConfig,
    SamplerConfig,
)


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
    if divisor < 1 or size % divisor != 0:
        fail("value_invalid", RequestRef(name, str(size)), **{divisor_name: divisor})


class AlphaFold3TemplateConfig(Config):
    r"""
    Configure the AlphaFold 3 template embedder.

    Attributes:
        hidden_size: Width of the template pair representation.
        num_blocks: Number of template pair-update blocks.
        num_distogram_bins: Number of template distance bins.
        triangle_attention_head_size: Per-head width of template triangle attention.
        num_triangle_attention_heads: Number of template triangle-attention heads.
        expansion: Feed-forward expansion factor.
    """

    hidden_size: int = 64
    num_blocks: int = 2
    num_distogram_bins: int = 39
    triangle_attention_head_size: int = 16
    num_triangle_attention_heads: int = 4
    expansion: int = 2

    def validate(self) -> None:
        super().validate()
        _check_positive_int("hidden_size", self.hidden_size)
        _check_nonnegative_int("num_blocks", self.num_blocks)
        if self.num_distogram_bins < 2:
            fail("value_invalid", RequestRef("num_distogram_bins", str(self.num_distogram_bins)), minimum=2)
        _check_positive_int("triangle_attention_head_size", self.triangle_attention_head_size)
        _check_positive_int("num_triangle_attention_heads", self.num_triangle_attention_heads)
        _check_positive_int("expansion", self.expansion)


class AlphaFold3TemplateDistogramConfig(DistogramConfig):
    r"""
    Configure template distance features.

    Attributes:
        num_distogram_bins: Number of template distance bins.
        min_distance: First bin's lower edge in angstroms.
        max_distance: Last bin's lower edge in angstroms.
    """

    num_distogram_bins: int = 39
    min_distance: float = 3.25
    max_distance: float = 50.75

    def validate(self) -> None:
        super().validate()
        if self.num_distogram_bins < 2:
            fail("value_invalid", RequestRef("num_distogram_bins", str(self.num_distogram_bins)), minimum=2)
        if not (0.0 < self.min_distance < self.max_distance):
            fail(
                "value_invalid",
                RequestRef("max_distance", str(self.max_distance)),
                min_distance=self.min_distance,
            )


class AlphaFold3TrunkConfig(Config):
    r"""
    Configure the AlphaFold 3 MSA and Pairformer trunk.

    Attributes:
        num_pairformer_blocks: Number of Pairformer blocks in the trunk.
        num_pair_attention_heads: Number of heads in pair-biased attention.
        trunk_triangle_multiplication_hidden_size: Hidden width of Pairformer triangle multiplication.
        trunk_triangle_attention_head_size: Per-head width of trunk triangle attention.
        num_trunk_triangle_attention_heads: Number of trunk triangle-attention heads.
        trunk_expansion: Feed-forward expansion factor inside Pairformer blocks.
        trunk_pair_dropout: Structured pair dropout probability in the trunk Pairformer stack.
        checkpoint_group_size: Number of Pairformer blocks grouped per activation checkpoint.
        msa_size: Width of the projected MSA representation.
        num_msa_stages: Number of MSA stages, including the final pair-only update.
        msa_outer_product_hidden_size: Hidden width of the MSA outer-product mean.
        num_msa_attention_heads: Number of heads in MSA pair-weighted averaging.
        msa_triangle_multiplication_hidden_size: Hidden width of MSA-path triangle multiplication.
        msa_triangle_attention_head_size: Per-head width of MSA-path triangle attention.
        num_msa_triangle_attention_heads: Number of MSA-path triangle-attention heads.
        msa_expansion: Feed-forward expansion factor inside the MSA stack.
        msa_dropout: Structured MSA row dropout probability inside the MSA stack.
        msa_pair_dropout: Structured pair dropout probability inside the MSA stack.
    """

    num_pairformer_blocks: int = 48
    num_pair_attention_heads: int = 16
    trunk_triangle_multiplication_hidden_size: int = 128
    trunk_triangle_attention_head_size: int = 32
    num_trunk_triangle_attention_heads: int = 4
    trunk_expansion: int = 4
    trunk_pair_dropout: float = 0.0
    checkpoint_group_size: int = 1
    msa_size: int = 64
    num_msa_stages: int = 4
    msa_outer_product_hidden_size: int = 32
    num_msa_attention_heads: int = 8
    msa_triangle_multiplication_hidden_size: int = 128
    msa_triangle_attention_head_size: int = 32
    num_msa_triangle_attention_heads: int = 4
    msa_expansion: int = 4
    msa_dropout: float = 0.0
    msa_pair_dropout: float = 0.0

    def validate(self) -> None:
        super().validate()
        _check_nonnegative_int("num_pairformer_blocks", self.num_pairformer_blocks)
        _check_positive_int("num_pair_attention_heads", self.num_pair_attention_heads)
        _check_positive_int("trunk_triangle_multiplication_hidden_size", self.trunk_triangle_multiplication_hidden_size)
        _check_positive_int("trunk_triangle_attention_head_size", self.trunk_triangle_attention_head_size)
        _check_positive_int("num_trunk_triangle_attention_heads", self.num_trunk_triangle_attention_heads)
        _check_positive_int("trunk_expansion", self.trunk_expansion)
        _check_dropout("trunk_pair_dropout", self.trunk_pair_dropout)
        _check_positive_int("checkpoint_group_size", self.checkpoint_group_size)
        _check_positive_int("msa_size", self.msa_size)
        _check_positive_int("num_msa_stages", self.num_msa_stages)
        _check_positive_int("msa_outer_product_hidden_size", self.msa_outer_product_hidden_size)
        _check_positive_int("num_msa_attention_heads", self.num_msa_attention_heads)
        _check_positive_int("msa_triangle_multiplication_hidden_size", self.msa_triangle_multiplication_hidden_size)
        _check_positive_int("msa_triangle_attention_head_size", self.msa_triangle_attention_head_size)
        _check_positive_int("num_msa_triangle_attention_heads", self.num_msa_triangle_attention_heads)
        _check_positive_int("msa_expansion", self.msa_expansion)
        _check_dropout("msa_dropout", self.msa_dropout)
        _check_dropout("msa_pair_dropout", self.msa_pair_dropout)


class AlphaFold3ConfidenceConfig(Config):
    r"""
    Configure the AlphaFold 3 confidence head.

    Attributes:
        num_plddt_bins: Number of pLDDT confidence bins.
        num_resolved_bins: Number of resolved-atom bins.
        num_pae_bins: Number of predicted-aligned-error bins.
        num_pde_bins: Number of predicted-distance-error bins.
        distance_bin_start: Lower edge of the confidence distance grid, in angstroms.
        distance_bin_end: Upper edge of the confidence distance grid, in angstroms.
        distance_bin_step: Spacing between confidence distance bins, in angstroms.
        max_atoms_per_token: Maximum number of atoms represented for a single token.
        single_max_abs: Optional clamp on the absolute value of single-representation features.
            ``None`` disables the clamp.
        num_pairformer_blocks: Number of Pairformer blocks in the confidence trunk.
        num_pair_attention_heads: Number of attention heads used for pair-biased attention.
        triangle_multiplication_hidden_size: Hidden width of the triangle-multiplication update.
        triangle_attention_head_size: Per-head hidden width of triangle attention.
        num_triangle_attention_heads: Number of triangle-attention heads.
        expansion: Feed-forward expansion factor inside the Pairformer transition.
        pair_dropout: Structured pair dropout probability in the confidence Pairformer stack.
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
        _check_positive_int("num_plddt_bins", self.num_plddt_bins)
        _check_positive_int("num_resolved_bins", self.num_resolved_bins)
        _check_positive_int("num_pae_bins", self.num_pae_bins)
        _check_positive_int("num_pde_bins", self.num_pde_bins)
        _check_positive_float("distance_bin_step", self.distance_bin_step)
        if not (0.0 < self.distance_bin_start < self.distance_bin_end):
            fail(
                "value_invalid",
                RequestRef("distance_bin_end", str(self.distance_bin_end)),
                distance_bin_start=self.distance_bin_start,
            )
        _check_positive_int("max_atoms_per_token", self.max_atoms_per_token)
        if self.single_max_abs is not None and not (self.single_max_abs > 0):
            fail("value_invalid", RequestRef("single_max_abs", str(self.single_max_abs)))
        _check_nonnegative_int("num_pairformer_blocks", self.num_pairformer_blocks)
        _check_positive_int("num_pair_attention_heads", self.num_pair_attention_heads)
        _check_positive_int("triangle_multiplication_hidden_size", self.triangle_multiplication_hidden_size)
        _check_positive_int("triangle_attention_head_size", self.triangle_attention_head_size)
        _check_positive_int("num_triangle_attention_heads", self.num_triangle_attention_heads)
        _check_positive_int("expansion", self.expansion)
        _check_dropout("pair_dropout", self.pair_dropout)
        _check_positive_int("checkpoint_group_size", self.checkpoint_group_size)


class AlphaFold3DistogramConfig(DistogramConfig):
    r"""Configure the distance-category breaks used by AlphaFold3 contact scoring."""

    first_break: float = 2.3125
    last_break: float = 21.6875

    def validate(self) -> None:
        super().validate()
        if self.num_distogram_bins < 2:
            fail("value_invalid", RequestRef("num_distogram_bins", str(self.num_distogram_bins)), minimum=2)
        if not (0.0 <= self.first_break < self.last_break):
            fail(
                "value_invalid",
                RequestRef("last_break", str(self.last_break)),
                first_break=self.first_break,
            )


class AlphaFold3AtomFeaturesConfig(Config):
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
    def size(self) -> int:
        r"""Width of reference availability, element, and four atom-name characters."""
        return 1 + self.element_vocab_size + 4 * self.atom_name_vocab_size


class AlphaFold3Config(Config):
    r"""
    Configure the [`AlphaFold3Model`][ofoldx.models.alphafold3.AlphaFold3Model] graph.

    Attributes:
        single_size: Width of the token representation.
        pair_size: Width of the pair representation.
        max_relative_residue: Largest unclipped residue or token offset.
        max_relative_chain: Largest unclipped symmetry-copy offset.
        num_recycles: Number of trunk passes, including the initial pass.
        msa_max_depth: Maximum MSA depth realized independently for each trunk pass.
        rank_metric_eps: Denominator epsilon for the contact-weighted PAE ranking metric.
        atom_features: Reference atom feature layout.
        input_embeddings: Atom-to-token input embedding configuration.
        template: Template embedder configuration.
        trunk: Pairformer trunk configuration.
        denoiser: Coordinate denoiser configuration.
        sampler: Reverse-diffusion sampler configuration.
        distogram: Distogram head configuration.
        confidence: Confidence head configuration.

    Examples:
        >>> from ofoldx.models.alphafold3 import AlphaFold3Config
        >>> config = AlphaFold3Config(num_recycles=3)
        >>> config.num_recycles
        3
    """

    single_size: int = 384
    pair_size: int = 128
    max_relative_residue: int = 32
    max_relative_chain: int = 2
    num_recycles: int = 11
    msa_max_depth: int = 1024
    rank_metric_eps: float = 1e-6
    atom_features: AlphaFold3AtomFeaturesConfig = AlphaFold3AtomFeaturesConfig()
    input_embeddings: InputEmbeddingsConfig = InputEmbeddingsConfig()
    template: AlphaFold3TemplateConfig = AlphaFold3TemplateConfig()
    trunk: AlphaFold3TrunkConfig = AlphaFold3TrunkConfig()
    denoiser: DenoiserConfig = DenoiserConfig()
    sampler: SamplerConfig = SamplerConfig()
    distogram: AlphaFold3DistogramConfig = AlphaFold3DistogramConfig()
    confidence: AlphaFold3ConfidenceConfig = AlphaFold3ConfidenceConfig()

    @property
    def atom_feature_size(self) -> int:
        r"""Width of reference atom features."""
        return self.atom_features.size

    @property
    def relative_position_size(self) -> int:
        r"""Width of the residue, token, entity, and chain position features."""
        residue_size = 2 * (self.max_relative_residue + 1)
        chain_size = 2 * (self.max_relative_chain + 1)
        return 2 * residue_size + 1 + chain_size

    @property
    def token_feature_size(self) -> int:
        r"""Width of token identity, MSA profile, and deletion mean features."""
        return 2 * len(TOKENS) + 1

    @property
    def token_embedding_size(self) -> int:
        r"""Width of the atom encoding followed by token identity, MSA profile, and deletion mean."""
        return self.single_size + self.token_feature_size

    def validate(self) -> None:
        super().validate()
        _check_positive_int("single_size", self.single_size)
        _check_positive_int("pair_size", self.pair_size)
        _check_nonnegative_int("max_relative_residue", self.max_relative_residue)
        _check_nonnegative_int("max_relative_chain", self.max_relative_chain)
        _check_positive_int("num_recycles", self.num_recycles)
        self.atom_features.validate()
        self.input_embeddings.validate()
        _check_positive_int("input_embeddings.atom_hidden_size", self.input_embeddings.atom_hidden_size)
        _check_positive_int("input_embeddings.atom_pair_hidden_size", self.input_embeddings.atom_pair_hidden_size)
        _check_nonnegative_int(
            "input_embeddings.num_atom_encoder_blocks", self.input_embeddings.num_atom_encoder_blocks
        )
        _check_positive_int(
            "input_embeddings.num_atom_encoder_attention_heads",
            self.input_embeddings.num_atom_encoder_attention_heads,
        )
        _check_divisible(
            "input_embeddings.atom_hidden_size",
            self.input_embeddings.atom_hidden_size,
            "input_embeddings.num_atom_encoder_attention_heads",
            self.input_embeddings.num_atom_encoder_attention_heads,
        )
        _check_positive_int("input_embeddings.num_query_atoms", self.input_embeddings.num_query_atoms)
        _check_positive_int("input_embeddings.num_key_atoms", self.input_embeddings.num_key_atoms)
        if self.template is not None:
            self.template.validate()
        self.trunk.validate()
        self.denoiser.validate()
        self.sampler.validate()
        self.distogram.validate()
        self.confidence.validate()
        _check_positive_int("token_hidden_size", self.denoiser.token_hidden_size)
        _check_nonnegative_int("num_token_encoder_blocks", self.denoiser.num_token_encoder_blocks)
        _check_positive_int("num_token_encoder_attention_heads", self.denoiser.num_token_encoder_attention_heads)
        _check_divisible(
            "token_hidden_size",
            self.denoiser.token_hidden_size,
            "num_token_encoder_attention_heads",
            self.denoiser.num_token_encoder_attention_heads,
        )
        _check_nonnegative_int("num_atom_encoder_blocks", self.denoiser.num_atom_encoder_blocks)
        _check_nonnegative_int("num_atom_decoder_blocks", self.denoiser.num_atom_decoder_blocks)
        _check_positive_int("atom_hidden_size", self.denoiser.atom_hidden_size)
        _check_positive_int("num_atom_encoder_attention_heads", self.denoiser.num_atom_encoder_attention_heads)
        _check_positive_int("num_atom_decoder_attention_heads", self.denoiser.num_atom_decoder_attention_heads)
        _check_divisible(
            "atom_hidden_size",
            self.denoiser.atom_hidden_size,
            "num_atom_encoder_attention_heads",
            self.denoiser.num_atom_encoder_attention_heads,
        )
        _check_divisible(
            "atom_hidden_size",
            self.denoiser.atom_hidden_size,
            "num_atom_decoder_attention_heads",
            self.denoiser.num_atom_decoder_attention_heads,
        )
        _check_positive_int("num_query_atoms", self.denoiser.num_query_atoms)
        _check_positive_int("num_key_atoms", self.denoiser.num_key_atoms)
        _check_positive_float("sigma_data", self.denoiser.sigma_data)
        _check_positive_int("num_sampling_steps", self.sampler.num_sampling_steps)
        _check_positive_float("rho", self.sampler.rho)
        _check_positive_float("min_noise_level", self.sampler.min_noise_level)
        if not (self.sampler.max_noise_level > self.sampler.min_noise_level):
            fail(
                "value_invalid",
                RequestRef("max_noise_level", str(self.sampler.max_noise_level)),
                min_noise_level=self.sampler.min_noise_level,
            )
        if self.sampler.solver not in {"euler", "heun"}:
            fail("value_invalid", RequestRef("solver", str(self.sampler.solver)))
        if self.distogram.num_distogram_bins < 2:
            fail(
                "value_invalid",
                RequestRef("distogram.num_distogram_bins", str(self.distogram.num_distogram_bins)),
                minimum=2,
            )
        _check_divisible(
            "single_size",
            self.single_size,
            "num_pair_attention_heads",
            self.trunk.num_pair_attention_heads,
        )


class AlphaFold3ProcessorConfig(Config):
    r"""
    Configure AlphaFold 3 input processing.

    Attributes:
        atom_features: Reference atom feature layout.
        max_msa_depth: Maximum number of input MSA rows, including the query.
        max_templates: Maximum number of templates per chain. Zero disables templates.
        template_distogram: Distance bins used for template features.
        seed: Seed used to embed missing reference conformers.
    """

    atom_features: AlphaFold3AtomFeaturesConfig = AlphaFold3AtomFeaturesConfig()
    max_msa_depth: int = 16384
    max_templates: int = 4
    template_distogram: AlphaFold3TemplateDistogramConfig = AlphaFold3TemplateDistogramConfig()
    seed: int = 1016

    def validate(self) -> None:
        super().validate()
        self.atom_features.validate()
        _check_positive_int("max_msa_depth", self.max_msa_depth)
        _check_nonnegative_int("max_templates", self.max_templates)
        if self.template_distogram is not None:
            self.template_distogram.validate()
