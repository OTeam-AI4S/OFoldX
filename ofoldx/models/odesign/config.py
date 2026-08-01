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

r"""Configuration for ODesign."""

from __future__ import annotations

from typing import Literal

from chanfig import Config

from ...data.molecular import ELEMENTS, MonomerType
from ...data.tokenization import TOKENS
from ...errors import RequestRef, fail
from ..config import InputEmbeddingsConfig, SamplerConfig


class ODesignConstraintEmbeddingsConfig(Config):
    r"""
    Configure the ODesign constraint embedder.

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
        if self.hidden_size < 1 or self.num_blocks < 1:
            fail("value_invalid", RequestRef("hidden_size", str(self.hidden_size)), minimum=1)
        if self.num_distogram_bins < 2:
            fail("value_invalid", RequestRef("num_distogram_bins", str(self.num_distogram_bins)), minimum=2)
        if self.max_distance <= self.min_distance:
            fail("value_invalid", RequestRef("max_distance", str(self.max_distance)), minimum=self.min_distance)
        if not 0.0 <= self.dropout < 1.0:
            fail("value_invalid", RequestRef("dropout", str(self.dropout)), minimum=0.0, maximum=1.0)


class ODesignTrunkConfig(Config):
    r"""
    Configure the ODesign MSA and Pairformer trunk.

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
        if self.num_pairformer_blocks < 1 or self.num_pair_attention_heads < 1:
            fail("value_invalid", RequestRef("num_pairformer_blocks", str(self.num_pairformer_blocks)), minimum=1)
        if self.trunk_triangle_multiplication_hidden_size < 1 or self.trunk_triangle_attention_head_size < 1:
            fail(
                "value_invalid",
                RequestRef("trunk_triangle_attention_head_size", str(self.trunk_triangle_attention_head_size)),
                minimum=1,
            )
        if self.num_trunk_triangle_attention_heads < 1 or self.trunk_expansion < 1:
            fail(
                "value_invalid",
                RequestRef("num_trunk_triangle_attention_heads", str(self.num_trunk_triangle_attention_heads)),
                minimum=1,
            )
        if not 0.0 <= self.trunk_pair_dropout < 1.0:
            fail(
                "value_invalid",
                RequestRef("trunk_pair_dropout", str(self.trunk_pair_dropout)),
                minimum=0.0,
                maximum=1.0,
            )
        if self.checkpoint_group_size < 1:
            fail("value_invalid", RequestRef("checkpoint_group_size", str(self.checkpoint_group_size)), minimum=1)
        if self.msa_size < 1 or self.num_msa_stages < 1:
            fail("value_invalid", RequestRef("msa_size", str(self.msa_size)), minimum=1)
        if self.msa_outer_product_hidden_size < 1 or self.num_msa_attention_heads < 1:
            fail("value_invalid", RequestRef("num_msa_attention_heads", str(self.num_msa_attention_heads)), minimum=1)
        if self.msa_attention_head_size is not None and self.msa_attention_head_size < 1:
            fail("value_invalid", RequestRef("msa_attention_head_size", str(self.msa_attention_head_size)), minimum=1)
        if self.msa_triangle_multiplication_hidden_size < 1 or self.msa_triangle_attention_head_size < 1:
            fail(
                "value_invalid",
                RequestRef("msa_triangle_attention_head_size", str(self.msa_triangle_attention_head_size)),
                minimum=1,
            )
        if self.num_msa_triangle_attention_heads < 1 or self.msa_expansion < 1:
            fail(
                "value_invalid",
                RequestRef("num_msa_triangle_attention_heads", str(self.num_msa_triangle_attention_heads)),
                minimum=1,
            )
        if not 0.0 <= self.msa_dropout < 1.0:
            fail("value_invalid", RequestRef("msa_dropout", str(self.msa_dropout)), minimum=0.0, maximum=1.0)
        if not 0.0 <= self.msa_pair_dropout < 1.0:
            fail("value_invalid", RequestRef("msa_pair_dropout", str(self.msa_pair_dropout)), minimum=0.0, maximum=1.0)


class ODesignDenoiserConfig(Config):
    r"""
    Configure the ODesign coordinate denoiser.

    Attributes:
        sigma_data: Data noise scale used by EDM preconditioning, in angstroms.
        atom_hidden_size: Width of atom single features.
        atom_pair_hidden_size: Width of atom pair features.
        token_hidden_size: Width of denoiser token features.
        num_token_encoder_blocks: Number of token encoder blocks.
        num_token_encoder_attention_heads: Number of token encoder attention heads.
        num_atom_encoder_blocks: Number of atom encoder blocks.
        num_atom_encoder_attention_heads: Number of atom encoder attention heads.
        num_atom_decoder_blocks: Number of atom decoder blocks.
        num_atom_decoder_attention_heads: Number of atom decoder attention heads.
        num_query_atoms: Query-window size for local atom attention.
        num_key_atoms: Key-window size for local atom attention.
    """

    sigma_data: float = 16.0
    atom_hidden_size: int = 128
    atom_pair_hidden_size: int = 16
    token_hidden_size: int = 768
    num_token_encoder_blocks: int = 24
    num_token_encoder_attention_heads: int = 16
    num_atom_encoder_blocks: int = 3
    num_atom_encoder_attention_heads: int = 4
    num_atom_decoder_blocks: int = 3
    num_atom_decoder_attention_heads: int = 4
    num_query_atoms: int = 32
    num_key_atoms: int = 128

    def validate(self) -> None:
        super().validate()
        if self.sigma_data <= 0.0:
            fail("value_invalid", RequestRef("sigma_data", str(self.sigma_data)), minimum=0.0)
        if self.atom_hidden_size < 1 or self.atom_pair_hidden_size < 1 or self.token_hidden_size < 1:
            fail("value_invalid", RequestRef("token_hidden_size", str(self.token_hidden_size)), minimum=1)
        if self.num_token_encoder_attention_heads < 1:
            fail(
                "value_invalid",
                RequestRef("num_token_encoder_attention_heads", str(self.num_token_encoder_attention_heads)),
                minimum=1,
            )
        if self.token_hidden_size % self.num_token_encoder_attention_heads != 0:
            fail(
                "value_invalid",
                RequestRef("num_token_encoder_attention_heads", str(self.num_token_encoder_attention_heads)),
            )
        if self.num_token_encoder_blocks < 1 or self.num_atom_encoder_blocks < 1 or self.num_atom_decoder_blocks < 1:
            fail("value_invalid", RequestRef("num_token_encoder_blocks", str(self.num_token_encoder_blocks)), minimum=1)
        if self.num_atom_encoder_attention_heads < 1 or self.num_atom_decoder_attention_heads < 1:
            fail(
                "value_invalid",
                RequestRef("num_atom_encoder_attention_heads", str(self.num_atom_encoder_attention_heads)),
                minimum=1,
            )
        if self.num_query_atoms < 1 or self.num_key_atoms < 1:
            fail("value_invalid", RequestRef("num_query_atoms", str(self.num_query_atoms)), minimum=1)


class ODesignPairwiseConfig(Config):
    r"""
    Configure distogram and bond-reconstruction heads.

    Attributes:
        num_distogram_bins: Number of distogram output bins.
        bond_hidden_size: Width of bond-reconstruction hidden features.
        num_bond_classes: Number of bond-reconstruction output classes.
    """

    num_distogram_bins: int = 64
    bond_hidden_size: int = 128
    num_bond_classes: int = 2

    def validate(self) -> None:
        super().validate()
        if self.num_distogram_bins < 2:
            fail("value_invalid", RequestRef("num_distogram_bins", str(self.num_distogram_bins)), minimum=2)
        if self.bond_hidden_size < 1:
            fail("value_invalid", RequestRef("bond_hidden_size", str(self.bond_hidden_size)), minimum=1)
        if self.num_bond_classes < 1:
            fail("value_invalid", RequestRef("num_bond_classes", str(self.num_bond_classes)), minimum=1)


class ODesignAtomFeaturesConfig(Config):
    r"""
    Configure the reference atom feature layout.

    Attributes:
        element_vocab_size: Number of element categories, including a final unavailable-element category.
        atom_name_vocab_size: Number of categories per atom-name character.
    """

    element_vocab_size: int = 129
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


class ODesignConfig(Config):
    r"""
    Configure the [`ODesignModel`][ofoldx.models.odesign.ODesignModel] graph.

    The graph is shared by the rigid and flexible variants.

    Attributes:
        single_size: Width of the token representation.
        pair_size: Width of the pair representation.
        max_relative_residue: Largest unclipped residue or token offset.
        max_relative_chain: Largest unclipped symmetry-copy offset.
        num_recycles: Number of trunk passes, including the initial pass.
        atom_features: Reference atom feature layout.
        input_embeddings: Atom-to-token input embedding configuration.
        constraint_embeddings: Constraint embedding configuration.
        trunk: MSA and Pairformer trunk configuration.
        denoiser: Coordinate denoiser configuration.
        sampler: EDM coordinate sampler configuration.
        pairwise: Distogram and bond-reconstruction head configuration.

    Examples:
        >>> from ofoldx.models.odesign import ODesignConfig
        >>> config = ODesignConfig(single_size=256)
        >>> config.single_size
        256
    """

    single_size: int = 384
    pair_size: int = 128
    max_relative_residue: int = 32
    max_relative_chain: int = 2
    num_recycles: int = 10
    atom_features: ODesignAtomFeaturesConfig = ODesignAtomFeaturesConfig()
    input_embeddings: InputEmbeddingsConfig = InputEmbeddingsConfig()
    constraint_embeddings: ODesignConstraintEmbeddingsConfig = ODesignConstraintEmbeddingsConfig()
    trunk: ODesignTrunkConfig = ODesignTrunkConfig()
    denoiser: ODesignDenoiserConfig = ODesignDenoiserConfig()
    sampler: SamplerConfig = SamplerConfig()
    pairwise: ODesignPairwiseConfig = ODesignPairwiseConfig()

    @property
    def atom_feature_size(self) -> int:
        r"""Width of reference atom features."""
        return self.atom_features.size

    @property
    def design_feature_size(self) -> int:
        r"""Width of design-state features, one class per monomer type."""
        return len(MonomerType)

    @property
    def token_feature_size(self) -> int:
        r"""Width of token identity, MSA profile, deletion mean, and hotspot features."""
        return 2 * len(TOKENS) + 2

    def validate(self) -> None:
        super().validate()
        self.atom_features.validate()
        self.constraint_embeddings.validate()
        self.trunk.validate()
        self.denoiser.validate()
        self.pairwise.validate()
        if self.single_size < 1 or self.pair_size < 1:
            fail("value_invalid", RequestRef("pair_size", str(self.pair_size)), minimum=1)
        if self.max_relative_residue < 0 or self.max_relative_chain < 0:
            fail("value_invalid", RequestRef("max_relative_residue", str(self.max_relative_residue)), minimum=0)
        if self.num_recycles < 1:
            fail("value_invalid", RequestRef("num_recycles", str(self.num_recycles)), minimum=1)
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


class ODesignProcessorConfig(Config):
    r"""
    Configure ODesign input processing.

    Attributes:
        artifact: Released input-processing policy. This sets supported inputs and whether existing context is fixed.
            The nucleic-acid artifact supports both DNA and RNA.
        atom_features: Reference atom feature layout.
        seed: Seed used to embed missing reference conformers.
    """

    artifact: Literal[
        "protein_flex",
        "protein_rigid",
        "nucleic_acid_rigid",
    ] = "protein_flex"
    atom_features: ODesignAtomFeaturesConfig = ODesignAtomFeaturesConfig()
    seed: int = 1016

    def validate(self) -> None:
        super().validate()
        self.atom_features.validate()
        if self.artifact not in ("protein_flex", "protein_rigid", "nucleic_acid_rigid"):
            fail(
                "value_invalid",
                RequestRef("artifact", str(self.artifact)),
                expected=("protein_flex", "protein_rigid", "nucleic_acid_rigid"),
            )


class ODesignLigandProcessorConfig(Config):
    r"""
    Configure ODesign ligand input processing.

    Attributes:
        atom_features: Reference atom feature layout.
        seed: Seed used to embed missing reference conformers.
    """

    atom_features: ODesignAtomFeaturesConfig = ODesignAtomFeaturesConfig()
    seed: int = 1016

    def validate(self) -> None:
        super().validate()
        self.atom_features.validate()
