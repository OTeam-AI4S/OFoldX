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

r"""Configuration for OpenDDE v2."""

from __future__ import annotations

from chanfig import Config

from ...data.molecular import ELEMENTS
from ...data.tokenization import TOKENS
from ...errors import RequestRef, fail
from ..config import DenoiserConfig, DistogramConfig, InputEmbeddingsConfig, SamplerConfig


class OpenDDE2TemplateConfig(Config):
    r"""
    Configure the OpenDDE v2 template embedder.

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
        >>> from ofoldx.models.opendde2 import OpenDDE2TemplateConfig
        >>> OpenDDE2TemplateConfig(num_distogram_bins=16).num_distogram_bins
        16
    """

    #: Number of padded template slots used by the released embedder.
    num_template_slots = 4

    hidden_size: int = 64
    num_blocks: int = 2
    num_distogram_bins: int = 39
    triangle_multiplication_hidden_size: int = 64
    triangle_attention_head_size: int = 32
    num_triangle_attention_heads: int = 2
    expansion: int = 2
    dropout: float = 0.25

    def validate(self) -> None:
        super().validate()
        if self.hidden_size < 1:
            fail("value_invalid", RequestRef("hidden_size", str(self.hidden_size)), minimum=1)
        if self.num_blocks < 1:
            fail("value_invalid", RequestRef("num_blocks", str(self.num_blocks)), minimum=1)
        if self.num_distogram_bins < 2:
            fail("value_invalid", RequestRef("num_distogram_bins", str(self.num_distogram_bins)), minimum=2)
        if self.triangle_multiplication_hidden_size < 1:
            fail(
                "value_invalid",
                RequestRef("triangle_multiplication_hidden_size", str(self.triangle_multiplication_hidden_size)),
                minimum=1,
            )
        if self.triangle_attention_head_size < 1:
            fail(
                "value_invalid",
                RequestRef("triangle_attention_head_size", str(self.triangle_attention_head_size)),
                minimum=1,
            )
        if self.num_triangle_attention_heads < 1:
            fail(
                "value_invalid",
                RequestRef("num_triangle_attention_heads", str(self.num_triangle_attention_heads)),
                minimum=1,
            )
        if self.expansion < 1:
            fail("value_invalid", RequestRef("expansion", str(self.expansion)), minimum=1)
        if not 0.0 <= self.dropout < 1.0:
            fail("value_invalid", RequestRef("dropout", str(self.dropout)), minimum=0.0, maximum=1.0)


class OpenDDE2TemplateDistogramConfig(DistogramConfig):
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
        if self.max_distance <= self.min_distance:
            fail("value_invalid", RequestRef("max_distance", str(self.max_distance)), minimum=self.min_distance)


class OpenDDE2TrunkConfig(Config):
    r"""
    Configure the OpenDDE v2 MSA and Pairformer trunk.

    Attributes:
        num_pairformer_blocks: Number of Pairformer blocks in the trunk.
        num_pair_attention_heads: Number of heads in pair-biased attention.
        triangle_attention_head_size: Per-head width of triangle attention.
        trunk_expansion: Feed-forward expansion factor inside Pairformer blocks.
        trunk_pair_dropout: Dropout probability on the trunk pair-update path.
        checkpoint_group_size: Number of Pairformer blocks grouped per activation checkpoint.
        msa_size: Width of the projected MSA representation.
        num_msa_stages: Number of MSA stages. Each stage updates the MSA before the outer-product mean.
        msa_outer_product_hidden_size: Hidden width of the MSA outer-product mean.
        num_msa_attention_heads: Number of heads in MSA pair-weighted averaging.
        msa_attention_head_size: Per-head value width in MSA pair-weighted averaging.
        msa_expansion: Feed-forward expansion factor inside the MSA stack.
        msa_dropout: Dropout probability applied along the MSA path.
        msa_pair_dropout: Dropout probability on the MSA pair-update path.
        msa_depth: Number of MSA rows kept each recycle after valid-first shuffle.
    """

    num_pairformer_blocks: int = 48
    num_pair_attention_heads: int = 16
    triangle_attention_head_size: int = 32
    trunk_expansion: int = 4
    trunk_pair_dropout: float = 0.25
    checkpoint_group_size: int = 1
    msa_size: int = 128
    num_msa_stages: int = 4
    msa_outer_product_hidden_size: int = 32
    num_msa_attention_heads: int = 8
    msa_attention_head_size: int = 8
    msa_expansion: int = 4
    msa_dropout: float = 0.15
    msa_pair_dropout: float = 0.25
    msa_depth: int = 1280

    def validate(self) -> None:
        super().validate()
        if self.num_pairformer_blocks < 1:
            fail("value_invalid", RequestRef("num_pairformer_blocks", str(self.num_pairformer_blocks)), minimum=1)
        if self.num_pair_attention_heads < 1:
            fail("value_invalid", RequestRef("num_pair_attention_heads", str(self.num_pair_attention_heads)), minimum=1)
        if self.triangle_attention_head_size < 1:
            fail(
                "value_invalid",
                RequestRef("triangle_attention_head_size", str(self.triangle_attention_head_size)),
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
        if self.msa_attention_head_size < 1:
            fail("value_invalid", RequestRef("msa_attention_head_size", str(self.msa_attention_head_size)), minimum=1)
        if self.msa_expansion < 1:
            fail("value_invalid", RequestRef("msa_expansion", str(self.msa_expansion)), minimum=1)
        if not 0.0 <= self.msa_dropout < 1.0:
            fail("value_invalid", RequestRef("msa_dropout", str(self.msa_dropout)), minimum=0.0, maximum=1.0)
        if not 0.0 <= self.msa_pair_dropout < 1.0:
            fail("value_invalid", RequestRef("msa_pair_dropout", str(self.msa_pair_dropout)), minimum=0.0, maximum=1.0)
        if self.msa_depth < 1:
            fail("value_invalid", RequestRef("msa_depth", str(self.msa_depth)), minimum=1)


class OpenDDE2StructuralTokenConfig(Config):
    r"""
    Configure structural-token activations and the refinement stack.

    Attributes:
        num_refiner_blocks: Number of Pairformer blocks in structural-token refinement.
        num_pair_attention_heads: Number of attention heads used for pair-biased attention.
        pair_expansion: Feed-forward expansion factor on the pair path.
        single_expansion: Feed-forward expansion factor on the single path.
        pair_chunk_size: Number of structural tokens handled at once during projection.
        role_init_std: Standard deviation for initializing the role embeddings.
        pair_feature_init_std: Standard deviation for initializing the pair projections.
        attention_bias_init: Initial scale for the learned attention bias.
        pair_dropout: Dropout probability on the pair-update path.
    """

    num_refiner_blocks: int = 4
    num_pair_attention_heads: int = 8
    pair_expansion: int = 2
    single_expansion: int = 4
    pair_chunk_size: int = 128
    role_init_std: float = 0.02
    pair_feature_init_std: float = 0.02
    attention_bias_init: float = 0.1
    pair_dropout: float = 0.0

    def validate(self) -> None:
        super().validate()
        if self.num_refiner_blocks < 1:
            fail("value_invalid", RequestRef("num_refiner_blocks", str(self.num_refiner_blocks)), minimum=1)
        if self.num_pair_attention_heads < 1:
            fail("value_invalid", RequestRef("num_pair_attention_heads", str(self.num_pair_attention_heads)), minimum=1)
        if self.pair_expansion < 1:
            fail("value_invalid", RequestRef("pair_expansion", str(self.pair_expansion)), minimum=1)
        if self.single_expansion < 1:
            fail("value_invalid", RequestRef("single_expansion", str(self.single_expansion)), minimum=1)
        if self.pair_chunk_size < 1:
            fail("value_invalid", RequestRef("pair_chunk_size", str(self.pair_chunk_size)), minimum=1)
        if self.role_init_std < 0.0:
            fail("value_invalid", RequestRef("role_init_std", str(self.role_init_std)), minimum=0.0)
        if self.pair_feature_init_std < 0.0:
            fail("value_invalid", RequestRef("pair_feature_init_std", str(self.pair_feature_init_std)), minimum=0.0)
        if not 0.0 <= self.pair_dropout < 1.0:
            fail("value_invalid", RequestRef("pair_dropout", str(self.pair_dropout)), minimum=0.0, maximum=1.0)


class OpenDDE2ConfidenceConfig(Config):
    r"""
    Configure the OpenDDE v2 confidence head.

    Attributes:
        num_plddt_bins: Number of pLDDT confidence bins.
        num_resolved_bins: Number of resolved-atom bins.
        num_pae_bins: Number of predicted-aligned-error bins.
        num_pde_bins: Number of predicted-distance-error bins.
        distance_bin_start: Lower edge of the confidence distance grid, in angstroms.
        distance_bin_end: Upper edge of the confidence distance grid, in angstroms.
        distance_bin_step: Spacing between confidence distance bins, in angstroms.
        max_atoms_per_token: Maximum number of atoms represented for a single token.
        num_pairformer_blocks: Number of Pairformer blocks in the confidence trunk.
        num_pair_attention_heads: Number of attention heads used for pair-biased attention.
        expansion: Feed-forward expansion factor inside the Pairformer transition.
        pair_dropout: Dropout probability applied inside the confidence Pairformer.
        checkpoint_group_size: Number of Pairformer blocks grouped per activation checkpoint.
    """

    num_plddt_bins: int = 50
    num_resolved_bins: int = 2
    num_pae_bins: int = 64
    num_pde_bins: int = 64
    distance_bin_start: float = 3.25
    distance_bin_end: float = 52.0
    distance_bin_step: float = 1.25
    max_atoms_per_token: int = 24
    num_pairformer_blocks: int = 4
    num_pair_attention_heads: int = 16
    expansion: int = 4
    pair_dropout: float = 0.0
    checkpoint_group_size: int = 1

    def validate(self) -> None:
        super().validate()
        if self.num_plddt_bins < 1:
            fail("value_invalid", RequestRef("num_plddt_bins", str(self.num_plddt_bins)), minimum=1)
        if self.num_resolved_bins < 2:
            fail("value_invalid", RequestRef("num_resolved_bins", str(self.num_resolved_bins)), minimum=2)
        if self.num_pae_bins < 1:
            fail("value_invalid", RequestRef("num_pae_bins", str(self.num_pae_bins)), minimum=1)
        if self.num_pde_bins < 1:
            fail("value_invalid", RequestRef("num_pde_bins", str(self.num_pde_bins)), minimum=1)
        if self.distance_bin_step <= 0.0:
            fail("value_invalid", RequestRef("distance_bin_step", str(self.distance_bin_step)), minimum=0.0)
        if self.distance_bin_end <= self.distance_bin_start:
            fail(
                "value_invalid",
                RequestRef("distance_bin_end", str(self.distance_bin_end)),
                minimum=self.distance_bin_start,
            )
        if self.max_atoms_per_token < 1:
            fail("value_invalid", RequestRef("max_atoms_per_token", str(self.max_atoms_per_token)), minimum=1)
        if self.num_pairformer_blocks < 1:
            fail("value_invalid", RequestRef("num_pairformer_blocks", str(self.num_pairformer_blocks)), minimum=1)
        if self.num_pair_attention_heads < 1:
            fail("value_invalid", RequestRef("num_pair_attention_heads", str(self.num_pair_attention_heads)), minimum=1)
        if self.expansion < 1:
            fail("value_invalid", RequestRef("expansion", str(self.expansion)), minimum=1)
        if not 0.0 <= self.pair_dropout < 1.0:
            fail("value_invalid", RequestRef("pair_dropout", str(self.pair_dropout)), minimum=0.0, maximum=1.0)
        if self.checkpoint_group_size < 1:
            fail("value_invalid", RequestRef("checkpoint_group_size", str(self.checkpoint_group_size)), minimum=1)


class OpenDDE2AtomFeaturesConfig(Config):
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


class OpenDDE2Config(Config):
    r"""
    Configure the [`OpenDDE2Model`][ofoldx.models.opendde2.OpenDDE2Model] graph.

    Attributes:
        single_size: Width of the token representation.
        pair_size: Width of the pair representation.
        constraint_feature_size: Number of distance-constraint features per token pair.
        max_constraint_distance: Maximum distance represented by a constraint, in angstroms.
        atom_token_size: Width of the pooled atom-token embedding.
        diffusion_pair_size: Width of the projected denoiser pair representation.
        max_relative_residue: Largest unclipped residue or token offset.
        max_relative_chain: Largest unclipped symmetry-copy offset.
        num_recycles: Number of trunk passes, including the initial pass.
        num_samples: Default number of coordinate samples.
        atom_features: Reference atom feature layout.
        input_embeddings: Atom-to-token input embedding configuration.
        template: Template embedder configuration.
        trunk: Pairformer trunk configuration.
        structural_tokens: Structural-token expansion and refinement configuration.
        denoiser: Coordinate denoiser configuration.
        sampler: Reverse-diffusion sampler configuration.
        distogram: Distogram head configuration.
        confidence: Confidence head configuration.

    Examples:
        >>> from ofoldx.models.opendde2 import OpenDDE2Config
        >>> config = OpenDDE2Config(num_recycles=3)
        >>> config.num_recycles
        3
    """

    single_size: int = 512
    pair_size: int = 512
    constraint_feature_size: int = 5
    max_constraint_distance: float = 32.0
    atom_token_size: int = 384
    diffusion_pair_size: int = 256
    max_relative_residue: int = 32
    max_relative_chain: int = 2
    num_recycles: int = 10
    num_samples: int = 5
    atom_features: OpenDDE2AtomFeaturesConfig = OpenDDE2AtomFeaturesConfig()
    input_embeddings: InputEmbeddingsConfig = InputEmbeddingsConfig()
    template: OpenDDE2TemplateConfig = OpenDDE2TemplateConfig()
    trunk: OpenDDE2TrunkConfig = OpenDDE2TrunkConfig()
    structural_tokens: OpenDDE2StructuralTokenConfig = OpenDDE2StructuralTokenConfig()
    denoiser: DenoiserConfig = DenoiserConfig()
    sampler: SamplerConfig = SamplerConfig()
    distogram: DistogramConfig = DistogramConfig(num_distogram_bins=96)
    confidence: OpenDDE2ConfidenceConfig = OpenDDE2ConfidenceConfig()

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
        return self.atom_token_size + self.token_feature_size

    def validate(self) -> None:
        super().validate()
        self.atom_features.validate()
        self.template.validate()
        self.trunk.validate()
        self.structural_tokens.validate()
        self.confidence.validate()
        if self.single_size < 1:
            fail("value_invalid", RequestRef("single_size", str(self.single_size)), minimum=1)
        if self.pair_size < 1:
            fail("value_invalid", RequestRef("pair_size", str(self.pair_size)), minimum=1)
        if self.atom_token_size < 1:
            fail("value_invalid", RequestRef("atom_token_size", str(self.atom_token_size)), minimum=1)
        if self.diffusion_pair_size < 1:
            fail("value_invalid", RequestRef("diffusion_pair_size", str(self.diffusion_pair_size)), minimum=1)
        if self.max_relative_residue < 0:
            fail("value_invalid", RequestRef("max_relative_residue", str(self.max_relative_residue)), minimum=0)
        if self.max_relative_chain < 0:
            fail("value_invalid", RequestRef("max_relative_chain", str(self.max_relative_chain)), minimum=0)
        if self.num_recycles < 1:
            fail("value_invalid", RequestRef("num_recycles", str(self.num_recycles)), minimum=1)
        if self.num_samples < 1:
            fail("value_invalid", RequestRef("num_samples", str(self.num_samples)), minimum=1)
        if self.distogram.num_distogram_bins < 2:
            fail(
                "value_invalid",
                RequestRef("distogram.num_distogram_bins", str(self.distogram.num_distogram_bins)),
                minimum=2,
            )
        if self.denoiser.sigma_data <= 0.0:
            fail("value_invalid", RequestRef("denoiser.sigma_data", str(self.denoiser.sigma_data)), minimum=0.0)
        if self.sampler.num_sampling_steps < 1:
            fail(
                "value_invalid",
                RequestRef("sampler.num_sampling_steps", str(self.sampler.num_sampling_steps)),
                minimum=1,
            )
        if self.sampler.max_noise_level <= self.sampler.min_noise_level:
            fail(
                "value_invalid",
                RequestRef("sampler.max_noise_level", str(self.sampler.max_noise_level)),
                minimum=self.sampler.min_noise_level,
            )


class OpenDDE2ProcessorConfig(Config):
    r"""
    Configure OpenDDE v2 input processing.

    The released model uses a fixed minimum of five residues for MSA and template evidence.

    Attributes:
        atom_features: Reference atom feature layout.
        augment_reference_positions: Whether to randomly rotate and translate reference coordinates.
        max_msa_depth: Maximum number of input MSA rows, including the query.
        max_templates: Maximum number of templates per chain, from zero to four. Remaining slots are padded to four.
        template_distogram: Distance bins used for template features.
        constraint_feature_size: Number of distance-constraint features per token pair.
        max_constraint_distance: Maximum distance represented by a constraint, in angstroms.
        seed: Seed used to embed missing reference conformers.
    """

    atom_features: OpenDDE2AtomFeaturesConfig = OpenDDE2AtomFeaturesConfig()
    augment_reference_positions: bool = True
    max_msa_depth: int = 16384
    max_templates: int = OpenDDE2TemplateConfig.num_template_slots
    template_distogram: OpenDDE2TemplateDistogramConfig = OpenDDE2TemplateDistogramConfig()
    constraint_feature_size: int = 5
    max_constraint_distance: float = 32.0
    seed: int = 1016

    def validate(self) -> None:
        super().validate()
        self.atom_features.validate()
        self.template_distogram.validate()
        if self.max_msa_depth < 1:
            fail("value_invalid", RequestRef("max_msa_depth", str(self.max_msa_depth)), minimum=1)
        if not 0 <= self.max_templates <= OpenDDE2TemplateConfig.num_template_slots:
            fail("value_invalid", RequestRef("max_templates", str(self.max_templates)), minimum=0, maximum=4)
        if self.constraint_feature_size < 1:
            fail("value_invalid", RequestRef("constraint_feature_size", str(self.constraint_feature_size)), minimum=1)
        if self.max_constraint_distance <= 0.0:
            fail("value_invalid", RequestRef("max_constraint_distance", str(self.max_constraint_distance)), minimum=0.0)
