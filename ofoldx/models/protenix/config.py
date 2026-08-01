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

r"""Configuration for Protenix."""

from __future__ import annotations

from typing import Literal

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


class ProtenixTemplateConfig(Config):
    r"""
    Configure the Protenix template embedder.

    Attributes:
        hidden_size: Width of the template pair representation.
        num_blocks: Number of template pair-update blocks.
        num_distogram_bins: Number of template distance bins.
        triangle_multiplication_hidden_size: Hidden width of template triangle multiplication.
        triangle_attention_head_size: Per-head width of template triangle attention.
        num_triangle_attention_heads: Number of template triangle-attention heads.
        expansion: Feed-forward expansion factor.
        dropout: Dropout probability in the template pair-update stack.

    Examples:
        >>> from ofoldx.models.protenix import ProtenixTemplateConfig
        >>> ProtenixTemplateConfig(num_distogram_bins=16).num_distogram_bins
        16
    """

    #: Number of padded template slots used by the released embedder.
    num_template_slots = 4

    hidden_size: int = 64
    num_blocks: int = 2
    num_distogram_bins: int = 39
    triangle_multiplication_hidden_size: int = 128
    triangle_attention_head_size: int = 32
    num_triangle_attention_heads: int = 4
    expansion: int = 2
    dropout: float = 0.25


class ProtenixTemplateDistogramConfig(DistogramConfig):
    r"""
    Configure template distance features.

    Attributes:
        num_bins: Number of template distance bins.
        min_distance: First bin's lower edge in angstroms.
        max_distance: Last bin's lower edge in angstroms.
    """

    num_bins: int = 39
    min_distance: float = 3.25
    max_distance: float = 50.75


class ProtenixTrunkConfig(Config):
    r"""
    Configure the Protenix MSA and Pairformer trunk.

    Attributes:
        num_pairformer_blocks: Number of Pairformer blocks in the trunk.
        num_pair_attention_heads: Number of heads in pair-biased attention.
        trunk_triangle_multiplication_hidden_size: Hidden width of Pairformer triangle multiplication.
        trunk_triangle_attention_head_size: Per-head width of trunk triangle attention.
        num_trunk_triangle_attention_heads: Number of trunk triangle-attention heads.
        trunk_expansion: Feed-forward expansion factor inside Pairformer blocks.
        trunk_pair_dropout: Dropout probability on the trunk pair-update path.
        checkpoint_group_size: Number of Pairformer blocks grouped per activation checkpoint.
        msa_size: Width of the projected MSA representation.
        num_msa_stages: Number of MSA stages, including the final pair-only update.
        msa_outer_product_hidden_size: Hidden width of the MSA outer-product mean.
        num_msa_attention_heads: Number of heads in MSA pair-weighted averaging.
        msa_attention_head_size: Per-head value width in MSA pair-weighted averaging. ``None`` derives it from
            ``msa_size`` and ``num_msa_attention_heads``.
        msa_triangle_multiplication_hidden_size: Hidden width of MSA-path triangle multiplication.
        msa_triangle_attention_head_size: Per-head width of MSA-path triangle attention.
        num_msa_triangle_attention_heads: Number of MSA-path triangle-attention heads.
        msa_expansion: Feed-forward expansion factor inside the MSA stack.
        msa_dropout: Dropout probability applied along the MSA path.
        msa_pair_dropout: Dropout probability on the MSA pair-update path.
    """

    num_pairformer_blocks: int = 48
    num_pair_attention_heads: int = 16
    trunk_triangle_multiplication_hidden_size: int = 128
    trunk_triangle_attention_head_size: int = 32
    num_trunk_triangle_attention_heads: int = 4
    trunk_expansion: int = 4
    trunk_pair_dropout: float = 0.25
    checkpoint_group_size: int = 4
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


class ProtenixEsmConfig(Config):
    r"""
    Configure the frozen ESM2 t36/3B encoder used by mini ESM and mini ISM.

    ESM and ISM use this same graph and differ only in packaged weights.
    """

    hidden_size: int = 2560
    num_hidden_layers: int = 36
    num_attention_heads: int = 40
    intermediate_size: int = 10240
    max_position_embeddings: int = 1026
    rope_theta: float = 10000.0
    layer_norm_eps: float = 1e-5
    hidden_dropout: float = 0.0
    attention_dropout: float = 0.0
    position_embedding_type: Literal["rotary"] = "rotary"
    emb_layer_norm_before: bool = False
    token_dropout: bool = True


class ProtenixConfidenceConfig(Config):
    r"""
    Configure the Protenix confidence head.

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
    single_max_abs: float | None = 512.0
    num_pairformer_blocks: int = 4
    num_pair_attention_heads: int = 16
    triangle_multiplication_hidden_size: int = 128
    triangle_attention_head_size: int = 32
    num_triangle_attention_heads: int = 4
    expansion: int = 4
    pair_dropout: float = 0.0
    checkpoint_group_size: int = 1


class ProtenixAtomFeaturesConfig(Config):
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


class ProtenixConfig(Config):
    r"""
    Configure the [`ProtenixModel`][ofoldx.models.protenix.ProtenixModel] graph.

    Attributes:
        single_size: Width of the token representation.
        pair_size: Width of the pair representation.
        max_relative_residue: Largest unclipped residue or token offset.
        max_relative_chain: Largest unclipped symmetry-copy offset.
        num_recycles: Number of trunk passes, including the initial pass.
        atom_features: Reference atom feature layout.
        input_embeddings: Atom-to-token input embedding configuration.
        template: Optional family-local template graph.
        trunk: Pairformer trunk configuration.
        esm: Optional frozen ESM2 encoder graph.
        denoiser: Coordinate denoiser configuration.
        sampler: Reverse-diffusion sampler configuration.
        distogram: Distogram head configuration.
        confidence: Confidence head configuration.

    Examples:
        >>> from ofoldx.models.protenix import ProtenixConfig
        >>> config = ProtenixConfig(num_recycles=3)
        >>> config.num_recycles
        3
    """

    single_size: int = 384
    pair_size: int = 128
    max_relative_residue: int = 32
    max_relative_chain: int = 2
    num_recycles: int = 10
    atom_features: ProtenixAtomFeaturesConfig = ProtenixAtomFeaturesConfig()
    input_embeddings: InputEmbeddingsConfig = InputEmbeddingsConfig()
    template: ProtenixTemplateConfig | None = None
    trunk: ProtenixTrunkConfig = ProtenixTrunkConfig()
    esm: ProtenixEsmConfig | None = None
    denoiser: DenoiserConfig = DenoiserConfig()
    sampler: SamplerConfig = SamplerConfig()
    distogram: DistogramConfig = DistogramConfig()
    confidence: ProtenixConfidenceConfig = ProtenixConfidenceConfig()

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


class ProtenixStructureConditionConfig(ProtenixConfig):
    r"""
    Configure the released structure-conditioned Protenix mini graph.

    The graph adds a noisy-structure pair update on every recycling pass.

    Attributes:
        atom_features: Reference atom feature layout.
        template: Fixed to ``None``.

    Examples:
        >>> from ofoldx.models.protenix import ProtenixStructureConditionConfig
        >>> config = ProtenixStructureConditionConfig()
        >>> config.num_recycles, config.trunk.num_pairformer_blocks
        (4, 16)
    """

    single_size: int
    pair_size: int
    max_relative_residue: int
    max_relative_chain: int
    num_recycles: int = 4
    atom_features: ProtenixAtomFeaturesConfig
    input_embeddings: InputEmbeddingsConfig
    template: Literal[None] = None
    trunk: ProtenixTrunkConfig = ProtenixTrunkConfig(
        num_pairformer_blocks=16,
        num_msa_stages=1,
    )
    esm: ProtenixEsmConfig | None
    denoiser: DenoiserConfig = DenoiserConfig(
        num_token_encoder_blocks=8,
        num_atom_encoder_blocks=1,
        num_atom_decoder_blocks=1,
    )
    sampler: SamplerConfig = SamplerConfig(
        num_sampling_steps=5,
        churn_rate=0.0,
        step_scale=1.0,
    )
    distogram: DistogramConfig
    confidence: ProtenixConfidenceConfig


class ProtenixConstraintConfig(ProtenixConfig):
    r"""
    Configure the four-branch Protenix constraint graph.

    Attributes:
        atom_features: Reference atom feature layout.
        template: Fixed to ``None``.

    Examples:
        >>> from ofoldx.models.protenix import ProtenixConstraintConfig
        >>> config = ProtenixConstraintConfig()
        >>> config.template is None
        True
    """

    single_size: int
    pair_size: int
    max_relative_residue: int
    max_relative_chain: int
    num_recycles: int
    atom_features: ProtenixAtomFeaturesConfig
    input_embeddings: InputEmbeddingsConfig
    template: Literal[None] = None
    trunk: ProtenixTrunkConfig
    esm: ProtenixEsmConfig | None
    denoiser: DenoiserConfig
    sampler: SamplerConfig
    distogram: DistogramConfig
    confidence: ProtenixConfidenceConfig


class ProtenixProcessorConfig(Config):
    r"""
    Configure Protenix input processing.

    Attributes:
        atom_features: Reference atom feature layout.
        augment_reference_positions: Whether to randomly rotate and translate reference coordinates.
        max_msa_depth: Maximum number of input MSA rows, including the query.
        max_templates: Maximum number of templates per chain, from zero to four. Remaining slots are padded to four.
        template_distogram: Distance bins used for template features. ``None`` disables template preparation.
        seed: Seed used to embed missing reference conformers.
    """

    atom_features: ProtenixAtomFeaturesConfig = ProtenixAtomFeaturesConfig()
    augment_reference_positions: bool = True
    max_msa_depth: int = 16384
    max_templates: int = ProtenixTemplateConfig.num_template_slots
    template_distogram: ProtenixTemplateDistogramConfig | None = None
    seed: int = 1016
