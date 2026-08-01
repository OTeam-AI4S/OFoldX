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

r"""Configuration for BoltzGen."""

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


class BoltzGenInputEmbeddingsConfig(Config):
    r"""
    Configure the BoltzGen input embedder.

    Attributes:
        num_atom_encoder_blocks: Number of atom encoder blocks.
        num_atom_encoder_attention_heads: Number of atom encoder attention heads.
        num_method_types: Number of experimental-method categories.
        num_molecule_types: Number of molecule-type categories.
        num_binding_types: Number of binding-site categories.
        num_secondary_structure_types: Number of secondary-structure categories.
        add_method_conditioning: Whether to embed experimental-method categories.
        add_modified_flag: Whether to embed modified-residue flags.
        add_cyclic_flag: Whether to project cyclic-position features.
        add_molecule_type_feature: Whether to embed molecule-type categories.
        add_binding_specification: Whether to embed binding-site specifications.
        add_design_mask: Whether to embed structure-design masks.
        add_secondary_structure_specification: Whether to embed secondary-structure specifications.
    """

    num_atom_encoder_blocks: int = 3
    num_atom_encoder_attention_heads: int = 4
    num_method_types: int = 12
    num_molecule_types: int = 4
    num_binding_types: int = 3
    num_secondary_structure_types: int = 4
    add_method_conditioning: bool = True
    add_modified_flag: bool = True
    add_cyclic_flag: bool = True
    add_molecule_type_feature: bool = True
    add_binding_specification: bool = False
    add_design_mask: bool = False
    add_secondary_structure_specification: bool = False

    def validate(self) -> None:
        super().validate()
        _check_nonnegative_int("num_atom_encoder_blocks", self.num_atom_encoder_blocks)
        _check_positive_int("num_atom_encoder_attention_heads", self.num_atom_encoder_attention_heads)
        _check_positive_int("num_method_types", self.num_method_types)
        _check_positive_int("num_molecule_types", self.num_molecule_types)
        _check_positive_int("num_binding_types", self.num_binding_types)
        _check_positive_int("num_secondary_structure_types", self.num_secondary_structure_types)


class BoltzGenTemplateConfig(Config):
    r"""
    Configure geometry shared by template and token-distance conditioning.

    Attributes:
        num_distogram_bins: Number of distance bins.
        triangle_attention_head_size: Per-head width of triangle attention.
        num_triangle_attention_heads: Number of triangle-attention heads.
        min_distance: Lower distance bound, in angstroms.
        max_distance: Upper distance bound, in angstroms.
    """

    num_distogram_bins: int = 38
    triangle_attention_head_size: int = 32
    num_triangle_attention_heads: int = 4
    min_distance: float = 3.25
    max_distance: float = 50.75

    def validate(self) -> None:
        super().validate()
        if self.num_distogram_bins < 2:
            fail("value_invalid", RequestRef("num_distogram_bins", str(self.num_distogram_bins)), minimum=2)
        _check_positive_int("triangle_attention_head_size", self.triangle_attention_head_size)
        _check_positive_int("num_triangle_attention_heads", self.num_triangle_attention_heads)
        if not (0.0 < self.min_distance < self.max_distance):
            fail(
                "value_invalid",
                RequestRef("max_distance", str(self.max_distance)),
                min_distance=self.min_distance,
            )


class BoltzGenTrunkConfig(Config):
    r"""
    Configure the BoltzGen MSA and Pairformer trunk.

    Attributes:
        num_pairformer_blocks: Number of pair trunk blocks.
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
        trunk_pair_dropout: Dropout probability along the pair trunk.
        msa_dropout: Dropout probability inside the MSA trunk.
        msa_pair_dropout: Dropout probability along MSA pair updates.
        post_layer_norm: Whether each pair-trunk block normalizes its updated single track.
        use_single_to_pair: Whether Miniformer adds projected single states to its pair track.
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
    use_single_to_pair: bool = False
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


class BoltzGenDenoiserConfig(Config):
    r"""
    Configure the BoltzGen learned coordinate denoiser.

    Attributes:
        sigma_data: Data noise scale used by EDM preconditioning.
        atom_hidden_size: Width of atom single features.
        atom_pair_hidden_size: Width of atom pair features.
        token_hidden_size: Width of the diffusion Transformer. ``None`` uses twice
            the trunk single width.
        num_token_encoder_blocks: Number of token-encoder blocks.
        num_token_encoder_attention_heads: Number of token-encoder attention heads.
        num_atom_encoder_blocks: Number of atom encoder blocks.
        num_atom_decoder_blocks: Number of atom decoder blocks.
        num_atom_attention_heads: Number of atom attention heads.
        num_query_atoms: Query-window size for local atom attention.
        num_key_atoms: Key-window size for local atom attention.
        num_conditioning_transitions: Number of transitions in each diffusion conditioner.
        post_layer_norm: Whether denoiser atom-encoder blocks apply post-layer normalization.
        use_qk_norm: Whether denoiser attentions normalize projected query/key heads.
        num_coordinate_gaussians: Width of the frozen random 3D coordinate encoding.
        align_reverse_diffusion: Whether to rigid-align each reverse-diffusion step.
    """

    sigma_data: float = 16.0
    atom_hidden_size: int = 128
    atom_pair_hidden_size: int = 16
    token_hidden_size: int | None = None
    num_token_encoder_blocks: int = 24
    num_token_encoder_attention_heads: int = 16
    num_atom_encoder_blocks: int = 3
    num_atom_decoder_blocks: int = 3
    num_atom_attention_heads: int = 4
    num_query_atoms: int = 32
    num_key_atoms: int = 128
    num_conditioning_transitions: int = 2
    post_layer_norm: bool = False
    use_qk_norm: bool = False
    num_coordinate_gaussians: int = 0
    align_reverse_diffusion: bool = True

    def validate(self) -> None:
        super().validate()
        _check_positive_float("sigma_data", self.sigma_data)
        _check_positive_int("atom_hidden_size", self.atom_hidden_size)
        _check_positive_int("atom_pair_hidden_size", self.atom_pair_hidden_size)
        _check_nonnegative_int("num_token_encoder_blocks", self.num_token_encoder_blocks)
        _check_positive_int("num_token_encoder_attention_heads", self.num_token_encoder_attention_heads)
        if self.token_hidden_size is not None:
            _check_positive_int("token_hidden_size", self.token_hidden_size)
            _check_divisible(
                "token_hidden_size",
                self.token_hidden_size,
                "num_token_encoder_attention_heads",
                self.num_token_encoder_attention_heads,
            )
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
        _check_nonnegative_int("num_coordinate_gaussians", self.num_coordinate_gaussians)


class BoltzGenSamplerConfig(Config):
    r"""
    Configure the BoltzGen EDM reverse-diffusion schedule.

    Attributes:
        num_sampling_steps: Number of reverse-diffusion steps.
        rho: Exponent controlling the spacing of the noise schedule.
        max_noise_level: Highest noise level in units of ``sigma_data``.
        min_noise_level: Lowest nonzero noise level in units of ``sigma_data``.
        churn_rate: Stochastic-churn factor added above ``min_churn_noise_level``.
        min_churn_noise_level: Noise level above which churn is applied.
        noise_scale: Multiplier on the churn-injected noise.
        step_scale: Multiplier on the Euler update step.
        sampling_schedule: Noise-schedule shape, either ``"karras"`` for the plain rho-spaced ramp
            or ``"dilated"`` for that ramp with the configured interval dilated.
        step_scale_function: Constant or beta-CDF step-scale schedule.
        noise_scale_function: Constant or beta-CDF noise-scale schedule.
        min_step_scale: Minimum beta step scale.
        max_step_scale: Maximum beta step scale.
        step_scale_alpha: First step-scale beta parameter.
        step_scale_beta: Second step-scale beta parameter.
        min_noise_scale: Minimum beta noise scale.
        max_noise_scale: Maximum beta noise scale.
        noise_scale_alpha: First physical noise-scale beta parameter.
        noise_scale_beta: Second physical noise-scale beta parameter.
        step_scale_random: Step-scale choices for training-time sampling.
        time_dilation: Dilation factor applied inside the configured schedule interval.
        time_dilation_start: Start of the time-dilation interval.
        time_dilation_end: End of the time-dilation interval.
    """

    num_sampling_steps: int = 200
    rho: float = 7.0
    max_noise_level: float = 160.0
    min_noise_level: float = 4e-4
    churn_rate: float = 0.8
    min_churn_noise_level: float = 1.0
    noise_scale: float = 0.95
    step_scale: float = 1.8
    sampling_schedule: str = "dilated"
    step_scale_function: str = "constant"
    noise_scale_function: str = "constant"
    min_step_scale: float = 1.0
    max_step_scale: float = 1.0
    step_scale_alpha: float = 1.0
    step_scale_beta: float = 1.0
    min_noise_scale: float = 1.0
    max_noise_scale: float = 1.0
    noise_scale_alpha: float = 1.0
    noise_scale_beta: float = 1.0
    step_scale_random: tuple[float, ...] | None = None
    time_dilation: float = 2.667
    time_dilation_start: float = 0.6
    time_dilation_end: float = 0.8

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
        if self.sampling_schedule not in ("karras", "dilated"):
            fail("value_invalid", RequestRef("sampling_schedule", str(self.sampling_schedule)))
        if self.step_scale_function not in ("constant", "beta"):
            fail("value_invalid", RequestRef("step_scale_function", str(self.step_scale_function)))
        if self.noise_scale_function not in ("constant", "beta"):
            fail("value_invalid", RequestRef("noise_scale_function", str(self.noise_scale_function)))


class BoltzGenStructureDesignConfig(Config):
    r"""
    Configure structure-design template and token-distance modules.

    Attributes:
        template_size: Width of structure-design template features.
        num_template_blocks: Number of structure-design template blocks.
        template_dropout: Dropout probability in template pair updates.
        template_post_layer_norm: Whether Miniformer template blocks apply post-layer normalization.
        token_distance_size: Width of token-distance features.
        num_token_distance_blocks: Number of token-distance blocks.
        token_distance_dropout: Dropout probability in token-distance pair updates.
        token_distance_post_layer_norm: Whether Miniformer token-distance blocks apply post-layer normalization.
        num_distance_gaussians: Number of Gaussian distance features.
        use_token_distance: Whether to build token-distance conditioning.
        use_token_distance_features: Whether to add per-backbone-atom distance features to the distogram.
    """

    template_size: int = 64
    num_template_blocks: int = 2
    template_dropout: float = 0.25
    template_post_layer_norm: bool = False
    token_distance_size: int = 64
    num_token_distance_blocks: int = 2
    token_distance_dropout: float = 0.25
    token_distance_post_layer_norm: bool = False
    num_distance_gaussians: int = 32
    use_token_distance: bool = True
    use_token_distance_features: bool = True

    def validate(self) -> None:
        super().validate()
        _check_positive_int("template_size", self.template_size)
        _check_nonnegative_int("num_template_blocks", self.num_template_blocks)
        _check_dropout("template_dropout", self.template_dropout)
        _check_positive_int("token_distance_size", self.token_distance_size)
        _check_nonnegative_int("num_token_distance_blocks", self.num_token_distance_blocks)
        _check_dropout("token_distance_dropout", self.token_distance_dropout)
        if self.num_distance_gaussians < 2:
            fail("value_invalid", RequestRef("num_distance_gaussians", str(self.num_distance_gaussians)), minimum=2)


class BoltzGenConfidenceHeadConfig(Config):
    r"""
    Configure the distinct BoltzGen confidence equation.

    Attributes:
        num_pairformer_blocks: Number of full Pairformer blocks.
        num_pair_attention_heads: Number of pair-biased single-attention heads.
        triangle_attention_head_size: Per-head width of triangle attention.
        num_triangle_attention_heads: Number of triangle-attention heads.
        pair_dropout: Dropout probability along Pairformer pair updates.
        post_layer_norm: Whether Pairformer blocks normalize their updated single track.
        num_distogram_bins: Number of representative-atom distance-conditioning bins.
        max_distance: Upper distance-conditioning boundary, in angstroms.
        token_level_confidence: Whether pLDDT and resolved logits are token-level.
            ``False`` uses the released 23 atom-slot projections and realizes them
            on the input atom axis.
        add_single_input: Whether to add projected input singles to trunk singles.
        add_single_to_pair_product: Whether to add the multiplicative single-to-pair
            projection.
        use_separate_heads: Whether PAE and PDE use separate intra- and inter-chain
            projections.
        num_plddt_bins: Number of pLDDT output bins.
        num_pae_bins: Number of predicted-aligned-error output bins.
        num_pde_bins: Number of predicted-distance-error output bins.
        return_latent_features: Whether to retain confidence single and pair features
            in the typed output.
        checkpoint_group_size: Number of Pairformer blocks grouped into one activation-checkpoint segment.
    """

    num_pairformer_blocks: int = 8
    num_pair_attention_heads: int = 16
    triangle_attention_head_size: int = 32
    num_triangle_attention_heads: int = 4
    pair_dropout: float = 0.25
    post_layer_norm: bool = False
    num_distogram_bins: int = 64
    max_distance: float = 22.0
    token_level_confidence: bool = True
    add_single_input: bool = False
    add_single_to_pair_product: bool = False
    use_separate_heads: bool = False
    num_plddt_bins: int = 50
    num_pae_bins: int = 64
    num_pde_bins: int = 64
    return_latent_features: bool = False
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


class BoltzGenInverseFoldingModuleConfig(Config):
    r"""
    Configure the BoltzGen inverse-folding atom encoder and residue graph.

    Attributes:
        node_size: Width of projected node features.
        edge_size: Width of projected edge features.
        hidden_size: Width of graph hidden states.
        num_encoder_blocks: Number of graph encoder blocks.
        num_decoder_blocks: Number of sequence decoder blocks.
        num_attention_heads: Number of graph attention heads.
        num_neighbors: Number of nearest neighbors in each residue graph.
        max_relative_position: Maximum relative residue position represented in edge features.
        num_bond_types: Number of bond type classes, including the no-bond class.
        num_atom_encoder_blocks: Number of atom encoder blocks.
        num_atom_encoder_attention_heads: Number of atom encoder attention heads.
        num_query_atoms: Query-window size for local atom attention.
        num_key_atoms: Key-window size for local atom attention.
        dropout: Dropout probability in graph blocks.
        softmax_dropout: Probability of masking attention logits before destination-wise softmax.
        coordinate_noise: Training-time coordinate-noise standard deviation.
    """

    node_size: int = 128
    edge_size: int = 128
    hidden_size: int = 128
    num_encoder_blocks: int = 6
    num_decoder_blocks: int = 3
    num_attention_heads: int = 4
    num_neighbors: int = 30
    max_relative_position: int = 32
    num_bond_types: int = 7
    num_atom_encoder_blocks: int = 1
    num_atom_encoder_attention_heads: int = 4
    num_query_atoms: int = 32
    num_key_atoms: int = 128
    dropout: float = 0.1
    softmax_dropout: float = 0.2
    coordinate_noise: float = 0.2

    def validate(self) -> None:
        super().validate()
        _check_positive_int("node_size", self.node_size)
        _check_positive_int("edge_size", self.edge_size)
        _check_positive_int("hidden_size", self.hidden_size)
        _check_nonnegative_int("num_encoder_blocks", self.num_encoder_blocks)
        _check_nonnegative_int("num_decoder_blocks", self.num_decoder_blocks)
        _check_positive_int("num_attention_heads", self.num_attention_heads)
        _check_positive_int("num_neighbors", self.num_neighbors)
        _check_nonnegative_int("max_relative_position", self.max_relative_position)
        _check_positive_int("num_bond_types", self.num_bond_types)
        _check_nonnegative_int("num_atom_encoder_blocks", self.num_atom_encoder_blocks)
        _check_positive_int("num_atom_encoder_attention_heads", self.num_atom_encoder_attention_heads)
        _check_positive_int("num_query_atoms", self.num_query_atoms)
        _check_positive_int("num_key_atoms", self.num_key_atoms)
        _check_dropout("dropout", self.dropout)
        _check_dropout("softmax_dropout", self.softmax_dropout)
        if self.coordinate_noise < 0.0:
            fail("value_invalid", RequestRef("coordinate_noise", str(self.coordinate_noise)), minimum=0.0)


class BoltzGenAtomFeaturesConfig(Config):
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


class BoltzGenConfig(Config):
    r"""
    Configure the [`BoltzGenModel`][ofoldx.models.boltzgen.BoltzGenModel] graph.

    Attributes:
        single_size: Width of the single (token) representation.
        pair_size: Width of the pair representation.
        atom_hidden_size: Width of the atom single representation.
        atom_pair_hidden_size: Width of the windowed atom-pair representation.
        num_distogram_bins: Number of distogram output bins.
        fourier_embedding_size: Width of the Fourier noise-level embedding.
        max_relative_residue: Largest unclipped residue or token offset.
        max_relative_chain: Largest unclipped symmetry-copy offset.
        num_bond_types: Number of token bond types.
        num_recycles: Number of trunk passes, including the initial pass.
        num_contact_classes: Width of pairwise contact features.
        min_conditioning_cutoff: Lower distance cutoff for contact conditioning, in angstroms.
        max_conditioning_cutoff: Upper distance cutoff for contact conditioning, in angstroms.
        atom_features: Reference atom feature layout.
        input_embeddings: Input-embeddings configuration.
        template: Shared template and token-distance geometry configuration.
        trunk: MSA and Pairformer trunk configuration.
        denoiser: Coordinate denoiser configuration.
        sampler: Reverse-diffusion sampler configuration.
        design: Structure-design modules, including token-distance conditioning.

    Examples:
        >>> from ofoldx.models.boltzgen import BoltzGenConfig
        >>> config = BoltzGenConfig(num_recycles=2)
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
    num_contact_classes: int = 5
    min_conditioning_cutoff: float = 4.0
    max_conditioning_cutoff: float = 20.0
    atom_features: BoltzGenAtomFeaturesConfig = BoltzGenAtomFeaturesConfig()
    input_embeddings: BoltzGenInputEmbeddingsConfig = BoltzGenInputEmbeddingsConfig(
        {
            "add_binding_specification": True,
            "add_design_mask": True,
            "add_secondary_structure_specification": True,
        }
    )
    template: BoltzGenTemplateConfig = BoltzGenTemplateConfig()
    trunk: BoltzGenTrunkConfig = BoltzGenTrunkConfig()
    denoiser: BoltzGenDenoiserConfig = BoltzGenDenoiserConfig()
    sampler: BoltzGenSamplerConfig = BoltzGenSamplerConfig()
    design: BoltzGenStructureDesignConfig = BoltzGenStructureDesignConfig()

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
        token_hidden_size = (
            2 * self.single_size if self.denoiser.token_hidden_size is None else self.denoiser.token_hidden_size
        )
        _check_divisible(
            "token_hidden_size",
            token_hidden_size,
            "num_token_encoder_attention_heads",
            self.denoiser.num_token_encoder_attention_heads,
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

    @staticmethod
    def structure_trained_small() -> BoltzGenMiniformerConfig:
        r"""
        Return the reduced BoltzGen structure-design configuration.

        This variant preserves the single, pair, atom, and EDM dimensions while using a shallower graph:

        - Miniformer trunk (compact triangular pair updates) instead of the full Pairformer/MSA stack.
        - ``12`` Miniformer trunk blocks (vs ``64``) and ``3`` MSA blocks (vs ``4``).
        - Miniformer template pair updates.
        - ``8`` diffusion token-encoder blocks (vs ``24``).
        - No token-distance conditioning module.
        - No binding-specification / design-mask / secondary-structure input conditioning.

        The returned configuration has its own concrete model type because the
        Miniformer and Pairformer variants have different parameter graphs.

        Returns:
            Reduced structure-design configuration.
        """
        return BoltzGenMiniformerConfig()


class BoltzGenResidueTypeConfig(BoltzGenConfig):
    r"""
    Configure the Pairformer structure model with residue-type prediction.

    Examples:
        >>> config = BoltzGenResidueTypeConfig(num_recycles=2)
        >>> config.num_recycles
        2
    """


class BoltzGenMiniformerConfig(BoltzGenConfig):
    r"""
    Configure the reduced structure-trained Miniformer architecture.

    This is a distinct parameter graph, not a depth preset for
    [`BoltzGenConfig`][ofoldx.models.boltzgen.config.BoltzGenConfig].

    Attributes:
        input_embeddings: Input-embeddings configuration with binding, design, and secondary-structure
            conditioning disabled.
        trunk: Miniformer trunk configuration with 12 pairformer blocks and 3 MSA blocks.
        denoiser: Coordinate denoiser configuration with 8 token-encoder blocks.
        design: Structure-design configuration without token-distance conditioning.

    Examples:
        >>> config = BoltzGenMiniformerConfig(num_recycles=2)
        >>> config.trunk.num_pairformer_blocks
        12
    """

    input_embeddings: BoltzGenInputEmbeddingsConfig = BoltzGenInputEmbeddingsConfig(
        {
            "add_binding_specification": False,
            "add_design_mask": False,
            "add_secondary_structure_specification": False,
        }
    )
    trunk: BoltzGenTrunkConfig = BoltzGenTrunkConfig(
        {
            "num_pairformer_blocks": 12,
            "num_msa_blocks": 3,
        }
    )
    denoiser: BoltzGenDenoiserConfig = BoltzGenDenoiserConfig(
        {
            "num_token_encoder_blocks": 8,
        }
    )
    design: BoltzGenStructureDesignConfig = BoltzGenStructureDesignConfig(
        {
            "use_token_distance": False,
        }
    )

    def validate(self) -> None:
        super().validate()
        _check_divisible("pair_size", self.pair_size, "miniformer_chunks", 4)
        _check_divisible("design.template_size", self.design.template_size, "miniformer_chunks", 4)
        if self.design.use_token_distance:
            _check_divisible("design.token_distance_size", self.design.token_distance_size, "miniformer_chunks", 4)


class BoltzGenMiniformerResidueTypeConfig(BoltzGenMiniformerConfig, BoltzGenResidueTypeConfig):
    r"""
    Configure the reduced Miniformer architecture with residue-type prediction.

    Examples:
        >>> config = BoltzGenMiniformerResidueTypeConfig(num_recycles=2)
        >>> config.denoiser.num_token_encoder_blocks
        8
    """


class BoltzGenConfidenceConfig(BoltzGenConfig):
    r"""
    Configure the [`BoltzGenConfidenceModel`][ofoldx.models.boltzgen.BoltzGenConfidenceModel] graph.

    The confidence head is configured separately from the structure trunk and sampler.

    Attributes:
        confidence: Confidence head configuration.

    Examples:
        >>> from ofoldx.models.boltzgen import BoltzGenConfidenceConfig
        >>> config = BoltzGenConfidenceConfig({"confidence": {"num_pairformer_blocks": 2}})
        >>> restored = BoltzGenConfidenceConfig(config.dict())
        >>> restored.confidence.num_pairformer_blocks
        2
    """

    confidence: BoltzGenConfidenceHeadConfig = BoltzGenConfidenceHeadConfig()

    def validate(self) -> None:
        super().validate()
        _check_divisible(
            "single_size",
            self.single_size,
            "confidence_num_pair_attention_heads",
            self.confidence.num_pair_attention_heads,
        )


class BoltzGenInverseFoldingConfig(Config):
    r"""
    Configure the distinct BoltzGen inverse-folding architecture.

    Attributes:
        single_size: Width of the token representation.
        atom_hidden_size: Width of atom single features.
        atom_pair_hidden_size: Width of atom pair features.
        atom_features: Reference atom feature layout.
        input_embeddings: Atom and token input embedding configuration.
        inverse_folding: Inverse-folding atom encoder and residue graph configuration.

    Examples:
        >>> config = BoltzGenInverseFoldingConfig(single_size=256)
        >>> config.single_size
        256
    """

    single_size: int = 384
    atom_hidden_size: int = 128
    atom_pair_hidden_size: int = 16
    atom_features: BoltzGenAtomFeaturesConfig = BoltzGenAtomFeaturesConfig()
    input_embeddings: BoltzGenInputEmbeddingsConfig = BoltzGenInputEmbeddingsConfig()
    inverse_folding: BoltzGenInverseFoldingModuleConfig = BoltzGenInverseFoldingModuleConfig()

    def validate(self) -> None:
        super().validate()
        _check_positive_int("single_size", self.single_size)
        _check_positive_int("atom_hidden_size", self.atom_hidden_size)
        _check_positive_int("atom_pair_hidden_size", self.atom_pair_hidden_size)
        _check_divisible(
            "atom_hidden_size",
            self.atom_hidden_size,
            "num_atom_encoder_attention_heads",
            self.inverse_folding.num_atom_encoder_attention_heads,
        )

    @property
    def atom_feature_size(self) -> int:
        r"""Width of reference atom features."""
        return self.atom_features.size


class BoltzGenProcessorConfig(Config):
    r"""
    Configure BoltzGen structure and inverse-folding input processing.

    Attributes:
        atom_features: Reference atom feature layout.
        num_contact_classes: Width of pairwise contact features.
        max_msa_depth: Maximum number of input MSA rows, including the query.
        seed: Seed used to embed missing reference conformers.
    """

    atom_features: BoltzGenAtomFeaturesConfig = BoltzGenAtomFeaturesConfig()
    num_contact_classes: int = BoltzGenConfig.num_contact_classes
    max_msa_depth: int = 8192
    seed: int = 1016

    def validate(self) -> None:
        super().validate()
        if self.num_contact_classes < 2:
            fail("value_invalid", RequestRef("num_contact_classes", str(self.num_contact_classes)), minimum=2)
        _check_positive_int("max_msa_depth", self.max_msa_depth)
