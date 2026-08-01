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

r"""Configuration for Boltz-2."""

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


class Boltz2InputEmbeddingsConfig(Config):
    r"""
    Configure the Boltz-2 input embedder.

    Attributes:
        num_atom_encoder_blocks: Number of atom encoder blocks.
        num_atom_encoder_attention_heads: Number of atom encoder attention heads.
        num_method_types: Number of experimental-method categories.
        num_molecule_types: Number of molecule-type categories.
        add_method_conditioning: Whether to embed experimental-method categories.
        add_modified_flag: Whether to embed modified-residue flags.
        add_cyclic_flag: Whether to project cyclic-position features.
        add_molecule_type_feature: Whether to embed molecule-type categories.
    """

    num_atom_encoder_blocks: int = 3
    num_atom_encoder_attention_heads: int = 4
    num_method_types: int = 12
    num_molecule_types: int = 4
    add_method_conditioning: bool = True
    add_modified_flag: bool = True
    add_cyclic_flag: bool = True
    add_molecule_type_feature: bool = True

    def validate(self) -> None:
        super().validate()
        _check_nonnegative_int("num_atom_encoder_blocks", self.num_atom_encoder_blocks)
        _check_positive_int("num_atom_encoder_attention_heads", self.num_atom_encoder_attention_heads)
        _check_positive_int("num_method_types", self.num_method_types)
        _check_positive_int("num_molecule_types", self.num_molecule_types)


class Boltz2TemplateConfig(Config):
    r"""
    Configure the Boltz-2 template embedder.

    Attributes:
        hidden_size: Width of the template pair representation.
        num_blocks: Number of template pair-update blocks.
        num_distogram_bins: Number of template distance bins.
        expansion: Feed-forward expansion factor.
        triangle_attention_head_size: Per-head width of template triangle attention.
        num_triangle_attention_heads: Number of template triangle-attention heads.
        dropout: Dropout probability in the template pair-update stack.
        min_distance: First template distance-bin lower edge in angstroms.
        max_distance: Last template distance-bin lower edge in angstroms.
    """

    hidden_size: int = 64
    num_blocks: int = 2
    num_distogram_bins: int = 38
    expansion: int = 4
    triangle_attention_head_size: int = 32
    num_triangle_attention_heads: int = 4
    dropout: float = 0.25
    min_distance: float = 3.25
    max_distance: float = 50.75

    def validate(self) -> None:
        super().validate()
        _check_positive_int("hidden_size", self.hidden_size)
        _check_nonnegative_int("num_blocks", self.num_blocks)
        if self.num_distogram_bins < 2:
            fail("value_invalid", RequestRef("num_distogram_bins", str(self.num_distogram_bins)), minimum=2)
        _check_positive_int("expansion", self.expansion)
        _check_positive_int("triangle_attention_head_size", self.triangle_attention_head_size)
        _check_positive_int("num_triangle_attention_heads", self.num_triangle_attention_heads)
        _check_dropout("dropout", self.dropout)
        if not (0.0 < self.min_distance < self.max_distance):
            fail(
                "value_invalid",
                RequestRef("max_distance", str(self.max_distance)),
                min_distance=self.min_distance,
            )


class Boltz2TrunkConfig(Config):
    r"""
    Configure the Boltz-2 MSA and Pairformer trunk.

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
        post_layer_norm: Whether each Pairformer block normalizes its updated single track.
        checkpoint_group_size: Number of Pairformer blocks grouped into one activation-checkpoint segment.
    """

    num_pairformer_blocks: int = 64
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
    use_paired_feature: bool = True
    trunk_pair_dropout: float = 0.25
    msa_dropout: float = 0.15
    msa_pair_dropout: float = 0.25
    post_layer_norm: bool = False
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


class Boltz2DenoiserConfig(Config):
    r"""
    Configure the Boltz-2 learned coordinate denoiser.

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
        post_layer_norm: Whether denoiser atom-encoder blocks apply post-layer normalization.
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
    post_layer_norm: bool = False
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


class Boltz2SamplerConfig(Config):
    r"""
    Configure the Boltz-2 EDM reverse-diffusion schedule.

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
    rho: float = 7.0
    max_noise_level: float = 160.0
    min_noise_level: float = 1e-4
    churn_rate: float = 0.8
    min_churn_noise_level: float = 1.0
    noise_scale: float = 1.003
    step_scale: float = 1.5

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


class Boltz2ConfidenceConfig(Config):
    r"""
    Configure the Boltz-2 confidence head.

    Attributes:
        num_pairformer_blocks: Number of Pairformer blocks in the confidence head.
        num_pair_attention_heads: Number of pair-biased attention heads in the confidence head.
        triangle_attention_head_size: Per-head width of the confidence triangle attention.
        num_triangle_attention_heads: Confidence triangle-attention head count.
        num_distogram_bins: Number of bins for the confidence distance embedding.
        max_distance: Upper edge of the confidence distogram binning range, in angstroms.
        num_plddt_bins: Number of pLDDT output bins.
        num_pae_bins: Number of predicted-aligned-error output bins.
        num_pde_bins: Number of predicted-distance-error output bins.
        pair_dropout: Pair-track dropout in the confidence head.
        post_layer_norm: Whether each confidence Pairformer block normalizes its updated single track.
        normalize_single_input: Whether to normalize the incoming trunk single representation.
        ranking_plddt_weight: Weight on complex pLDDT when forming the combined ranking score.
        ranking_ptm_weight: Weight on pTM/ipTM when forming the combined ranking score.
        checkpoint_group_size: Number of Pairformer blocks grouped into one activation-checkpoint segment.
    """

    num_pairformer_blocks: int = 8
    num_pair_attention_heads: int = 16
    triangle_attention_head_size: int = 32
    num_triangle_attention_heads: int = 4
    num_distogram_bins: int = 64
    max_distance: float = 22.0
    num_plddt_bins: int = 50
    num_pae_bins: int = 64
    num_pde_bins: int = 64
    pair_dropout: float = 0.25
    post_layer_norm: bool = False
    normalize_single_input: bool = True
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


class Boltz2AffinityHeadConfig(Config):
    r"""
    Configure one Boltz-2 masked-pair affinity head and its triangle pair updates.

    Attributes:
        num_pair_update_blocks: Number of triangle pair-update blocks in the affinity head.
        num_distogram_bins: Number of distogram bins used to condition the pair features.
        max_distance: Upper edge of the distogram binning range, in angstroms.
        num_conditioning_transitions: Number of transitions in the pairwise conditioner.
        expansion: Transition expansion factor in the pairwise conditioner.
        triangle_attention_head_size: Per-head width of the affinity triangle attention.
        num_triangle_attention_heads: Affinity triangle-attention head count.
        dropout: Dropout applied in the triangle pair-update stack.
    """

    num_pair_update_blocks: int = 4
    num_distogram_bins: int = 64
    max_distance: float = 22.0
    num_conditioning_transitions: int = 2
    expansion: int = 2
    triangle_attention_head_size: int = 32
    num_triangle_attention_heads: int = 4
    dropout: float = 0.25

    def validate(self) -> None:
        super().validate()
        _check_nonnegative_int("num_pair_update_blocks", self.num_pair_update_blocks)
        if self.num_distogram_bins < 2:
            fail("value_invalid", RequestRef("num_distogram_bins", str(self.num_distogram_bins)), minimum=2)
        if not (self.max_distance > 2.0):
            fail("value_invalid", RequestRef("max_distance", str(self.max_distance)), minimum=2.0)
        _check_nonnegative_int("num_conditioning_transitions", self.num_conditioning_transitions)
        _check_positive_int("expansion", self.expansion)
        _check_positive_int("triangle_attention_head_size", self.triangle_attention_head_size)
        _check_positive_int("num_triangle_attention_heads", self.num_triangle_attention_heads)
        _check_dropout("dropout", self.dropout)


class Boltz2AtomFeaturesConfig(Config):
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
        r"""Element channels after position and charge."""
        return slice(4, 4 + self.element_vocab_size)

    @property
    def size(self) -> int:
        r"""Width of reference atom features."""
        return self.element_slice.stop + 4 * self.atom_name_vocab_size


class Boltz2Config(Config):
    r"""
    Configure the [`Boltz2Model`][ofoldx.models.boltz2.Boltz2Model] graph.

    Attributes:
        single_size: Width of the single (token) representation.
        pair_size: Width of the pair representation.
        atom_hidden_size: Width of the atom single representation.
        atom_pair_hidden_size: Width of the windowed atom-pair representation.
        num_distogram_bins: Number of distogram / B-factor output bins.
        fourier_embedding_size: Width of the Fourier noise-level embedding.
        max_relative_residue: Largest unclipped residue or token offset.
        max_relative_chain: Largest unclipped symmetry-copy offset.
        num_bond_types: Number of token bond types.
        num_recycles: Number of trunk passes, including the initial pass.
        predict_b_factor: Whether the B-factor head is instantiated.
        num_contact_classes: Width of pairwise contact features.
        min_conditioning_cutoff: Lower distance cutoff for contact conditioning, in angstroms.
        max_conditioning_cutoff: Upper distance cutoff for contact conditioning, in angstroms.
        atom_features: Reference atom feature layout.
        input_embeddings: Input-embeddings configuration.
        template: Template-embedder sub-config, or ``None`` to disable templates.
        trunk: MSA and Pairformer trunk configuration.
        denoiser: Coordinate denoiser configuration.
        sampler: Reverse-diffusion sampler configuration.
        confidence: Confidence head configuration.

    Examples:
        >>> from ofoldx.models.boltz2 import Boltz2Config
        >>> config = Boltz2Config(num_recycles=2)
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
    num_bond_types: int = 7
    num_recycles: int = 4
    predict_b_factor: bool = True
    num_contact_classes: int = 5
    min_conditioning_cutoff: float = 4.0
    max_conditioning_cutoff: float = 20.0
    atom_features: Boltz2AtomFeaturesConfig = Boltz2AtomFeaturesConfig()
    input_embeddings: Boltz2InputEmbeddingsConfig = Boltz2InputEmbeddingsConfig()
    template: Boltz2TemplateConfig | None = Boltz2TemplateConfig()
    trunk: Boltz2TrunkConfig = Boltz2TrunkConfig()
    denoiser: Boltz2DenoiserConfig = Boltz2DenoiserConfig()
    sampler: Boltz2SamplerConfig = Boltz2SamplerConfig()
    confidence: Boltz2ConfidenceConfig = Boltz2ConfidenceConfig()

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
        _check_positive_int("num_bond_types", self.num_bond_types)
        _check_positive_int("num_recycles", self.num_recycles)
        if self.num_contact_classes < 2:
            fail("value_invalid", RequestRef("num_contact_classes", str(self.num_contact_classes)), minimum=2)
        if not (0.0 <= self.min_conditioning_cutoff < self.max_conditioning_cutoff):
            fail(
                "value_invalid",
                RequestRef("max_conditioning_cutoff", str(self.max_conditioning_cutoff)),
                min_conditioning_cutoff=self.min_conditioning_cutoff,
            )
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


class Boltz2AffinityConfig(Boltz2Config):
    r"""
    Configure affinity prediction by overriding the inherited Boltz-2 graph and adding two fixed heads.

    Attributes:
        num_recycles: Number of affinity trunk passes, including the initial pass. Defaults to six.
        predict_b_factor: Whether the B-factor head is instantiated. Defaults to ``False``.
        template: Template-embedder sub-config; disabled by default for affinity.
        affinity_heads: Two affinity-head configs in ensemble order.

    Examples:
        >>> from ofoldx.models.boltz2 import Boltz2AffinityConfig
        >>> config = Boltz2AffinityConfig()
        >>> config.num_recycles
        6
    """

    num_recycles: int = 6
    predict_b_factor: bool = False
    template: Boltz2TemplateConfig | None = None
    affinity_heads: tuple[Boltz2AffinityHeadConfig, Boltz2AffinityHeadConfig] = (
        Boltz2AffinityHeadConfig({"num_pair_update_blocks": 8}),
        Boltz2AffinityHeadConfig({"num_pair_update_blocks": 4}),
    )

    def validate(self) -> None:
        r"""Validate that the affinity graph has two heads."""
        super().validate()
        num_affinity_heads = len(self.affinity_heads)
        if num_affinity_heads != 2:
            fail("value_invalid", RequestRef("affinity_heads", str(num_affinity_heads)), expected=2)
        for head in self.affinity_heads:
            head.validate()


class Boltz2ProcessorConfig(Config):
    r"""
    Configure Boltz-2 input processing.

    Attributes:
        atom_features: Reference atom feature layout.
        num_contact_classes: Width of pairwise contact features.
        use_template_embedder: Whether to prepare inputs for the learned folding template embedder.
        max_msa_depth: Maximum number of input MSA rows, including the query.
        seed: Seed used to embed missing reference conformers.
    """

    atom_features: Boltz2AtomFeaturesConfig = Boltz2AtomFeaturesConfig()
    num_contact_classes: int = Boltz2Config.num_contact_classes
    use_template_embedder: bool = True
    max_msa_depth: int = 8192
    seed: int = 1016

    def validate(self) -> None:
        super().validate()
        if self.num_contact_classes < 2:
            fail("value_invalid", RequestRef("num_contact_classes", str(self.num_contact_classes)), minimum=2)
        _check_positive_int("max_msa_depth", self.max_msa_depth)


class Boltz2AffinityProcessorConfig(Config):
    r"""
    Configure Boltz-2 affinity input processing.

    Attributes:
        atom_features: Reference atom feature layout.
        num_contact_classes: Width of pairwise contact features.
        max_msa_depth: Maximum number of input MSA rows, including the query.
        max_tokens: Maximum number of tokens in the affinity crop.
        max_polymer_tokens: Maximum number of polymer tokens in the affinity crop.
        max_atoms: Maximum number of atoms in the affinity crop.
        max_ligand_heavy_atoms: Maximum number of heavy atoms in the scored ligand.
        neighborhood_size: Target number of nearby tokens from the same chain per crop step.
        seed: Seed used to embed missing reference conformers.
    """

    atom_features: Boltz2AtomFeaturesConfig = Boltz2AtomFeaturesConfig()
    num_contact_classes: int = Boltz2Config.num_contact_classes
    max_msa_depth: int = 8192
    max_tokens: int = 256
    max_polymer_tokens: int = 200
    max_atoms: int = 2048
    max_ligand_heavy_atoms: int = 128
    neighborhood_size: int = 10
    seed: int = 1016

    def validate(self) -> None:
        super().validate()
        if self.num_contact_classes < 2:
            fail("value_invalid", RequestRef("num_contact_classes", str(self.num_contact_classes)), minimum=2)
        _check_positive_int("max_msa_depth", self.max_msa_depth)
        _check_positive_int("max_tokens", self.max_tokens)
        _check_positive_int("max_polymer_tokens", self.max_polymer_tokens)
        _check_positive_int("max_atoms", self.max_atoms)
        _check_positive_int("max_ligand_heavy_atoms", self.max_ligand_heavy_atoms)
        _check_positive_int("neighborhood_size", self.neighborhood_size)
