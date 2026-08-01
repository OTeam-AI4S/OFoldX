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

r"""Configuration for ESMFold2."""

from __future__ import annotations

from chanfig import Config

from ...data.tokenization import TOKENS


class EsmFold2AtomEncoderConfig(Config):
    r"""
    Configure sliding-window atom attention with three-dimensional rotary features.

    Attributes:
        element_vocab_size: Number of reference-element categories.
        atom_name_vocab_size: Number of categories per reference atom-name character.
        atom_hidden_size: Width of atom single features.
        token_hidden_size: Token projection width; the atom encoder emits half this width.
        num_blocks: Number of atom attention blocks.
        num_attention_heads: Number of atom attention heads.
        sliding_window_size: Width of the local atom attention window.
        expansion: Feed-forward expansion factor.
        spatial_rope_base_frequency: Base frequency for Cartesian rotary features.
        num_spatial_rope_pairs_per_axis: Number of rotary feature pairs per Cartesian axis.
        num_reference_space_rope_pairs: Number of rotary pairs for reference-space identifiers.
        reference_space_rope_base_frequency: Base frequency for reference-space rotary features.
    """

    element_vocab_size: int = 128
    atom_name_vocab_size: int = 64
    atom_hidden_size: int = 128
    token_hidden_size: int = 768
    num_blocks: int = 3
    num_attention_heads: int = 4
    sliding_window_size: int = 128
    expansion: int = 2
    spatial_rope_base_frequency: float = 20.0
    num_spatial_rope_pairs_per_axis: int = 2
    num_reference_space_rope_pairs: int = 10
    reference_space_rope_base_frequency: float = 10000.0

    @property
    def atom_feature_size(self) -> int:
        r"""Width of Cartesian coordinates, charge, mask, element, and four atom-name characters."""
        return 3 + 1 + 1 + self.element_vocab_size + 4 * self.atom_name_vocab_size


class EsmFold2InputEmbeddingsConfig(Config):
    r"""
    Configure ESMFold2 token and atom input embeddings.

    Attributes:
        atom_encoder: Sliding-window atom encoder configuration.
    """

    atom_encoder: EsmFold2AtomEncoderConfig = EsmFold2AtomEncoderConfig()

    @property
    def input_size(self) -> int:
        r"""Width of the atom encoder output, residue and MSA-profile features, and deletion mean."""
        return self.atom_encoder.token_hidden_size // 2 + 2 * len(TOKENS) + 1


class EsmFold2EsmCConfig(Config):
    r"""
    Configure the ESMC child module.

    ESMC uses the standard MultiMolecule protein vocabulary.

    Attributes:
        hidden_size: Width of transformer hidden states.
        num_hidden_layers: Number of transformer blocks.
        num_attention_heads: Number of self-attention heads.
        intermediate_size: Width of feed-forward intermediate states.
        hidden_act: Feed-forward activation function.
        hidden_dropout: Dropout probability on hidden states.
        attention_dropout: Dropout probability on attention weights.
        max_position_embeddings: Maximum supported sequence length.
        initializer_range: Standard deviation used for parameter initialization.
        layer_norm_eps: Epsilon used by layer normalization.
        attention_bias: Whether attention projections include biases.
        feedforward_bias: Whether feed-forward projections include biases.
        attention_layer_norm_bias: Whether attention layer normalization includes a bias.
        qk_layer_norm: Whether to normalize query and key projections.
        qk_layer_norm_bias: Whether query/key layer normalization includes a bias.
        final_layer_norm_bias: Whether final layer normalization includes a bias.
        residue_scaling_factor: Optional residual scaling factor; ``None`` disables scaling.
    """

    hidden_size: int = 2560
    num_hidden_layers: int = 80
    num_attention_heads: int = 40
    intermediate_size: int = 6912
    hidden_act: str = "swiglu"
    hidden_dropout: float = 0.0
    attention_dropout: float = 0.0
    max_position_embeddings: int = 2048
    initializer_range: float = 0.02
    layer_norm_eps: float = 1.0e-5
    attention_bias: bool = False
    feedforward_bias: bool = False
    attention_layer_norm_bias: bool = True
    qk_layer_norm: bool = True
    qk_layer_norm_bias: bool = False
    final_layer_norm_bias: bool = False
    residue_scaling_factor: float | None = None


class EsmFold2LanguageModelEncoderConfig(Config):
    r"""
    Configure the pair encoder for projected ESMC representations.

    Attributes:
        enabled: Whether to run the language-model pair encoder.
        num_blocks: Number of pair encoder blocks.
        dropout: Dropout probability in pair encoder blocks.
        per_loop_dropout: Whether to redraw language-model dropout for each recycling loop.
    """

    enabled: bool = True
    num_blocks: int = 4
    dropout: float = 0.25
    per_loop_dropout: bool = True


class EsmFold2MsaEncoderConfig(Config):
    r"""
    Configure the single-sequence or MSA encoder in the folding head.

    Attributes:
        enabled: Whether to run the MSA encoder.
        msa_size: Width of MSA representations.
        hidden_size: Width of projected MSA features.
        num_stages: Number of MSA encoder stages, including the distinct final
            pair-only stage in the standard model.
        num_msa_attention_heads: Number of MSA attention heads.
        msa_attention_head_size: Per-head width of MSA attention.
    """

    enabled: bool = True
    msa_size: int = 128
    hidden_size: int = 32
    num_stages: int = 4
    num_msa_attention_heads: int = 8
    msa_attention_head_size: int = 16


class EsmFold2FoldingStackConfig(Config):
    r"""
    Configure a homogeneous stack of pair-only folding blocks.

    Attributes:
        num_blocks: Number of folding blocks.
        expansion: Feed-forward expansion factor.
    """

    num_blocks: int = 48
    expansion: int = 4


class EsmFold2ParcaeConfig(Config):
    r"""
    Configure the linear-recurrent trunk coda.

    Attributes:
        num_coda_blocks: Number of coda blocks applied after recurrent folding.
        expansion: Feed-forward expansion factor.
    """

    num_coda_blocks: int = 2
    expansion: int = 4


class EsmFold2DenoiserConfig(Config):
    r"""
    Configure the ESMFold2 diffusion score network.

    Attributes:
        sigma_data: Data noise scale used by EDM preconditioning.
        atom_hidden_size: Width of atom single features.
        token_hidden_size: Width of denoiser token features.
        pair_size: Width of denoiser pair features.
        fourier_embedding_size: Width of diffusion-noise Fourier features.
        layer_norm_eps: Epsilon used by diffusion conditioning layer normalization.
        num_atom_blocks: Number of atom attention blocks.
        num_atom_attention_heads: Number of atom attention heads.
        num_token_encoder_blocks: Number of token-encoder blocks.
        num_token_encoder_attention_heads: Number of token-encoder attention heads.
        expansion: Feed-forward expansion factor.
    """

    sigma_data: float = 16.0
    atom_hidden_size: int = 128
    token_hidden_size: int = 768
    pair_size: int = 256
    fourier_embedding_size: int = 256
    layer_norm_eps: float = 1e-5
    num_atom_blocks: int = 3
    num_atom_attention_heads: int = 4
    num_token_encoder_blocks: int = 12
    num_token_encoder_attention_heads: int = 16
    expansion: int = 2


class EsmFold2DiffusionStructureHeadConfig(Config):
    r"""
    Configure the diffusion structure head.

    Attributes:
        denoiser: Diffusion score-network configuration.
        num_distogram_bins: Number of structure-head distogram bins.
    """

    denoiser: EsmFold2DenoiserConfig = EsmFold2DenoiserConfig()
    num_distogram_bins: int = 64


class EsmFold2SamplerConfig(Config):
    r"""
    Configure the ESMFold2 reverse-diffusion sampler.

    Attributes:
        churn_rate: Stochastic churn added during sampling.
        min_churn_noise_level: Noise threshold below which churn is disabled.
        noise_scale: Multiplier on churn-injected noise.
        step_scale: Multiplier on each denoising step.
        max_noise_level: Highest noise level in the schedule.
        min_noise_level: Lowest non-zero noise level in the schedule.
        rho: Exponent shaping noise-level spacing.
        num_sampling_steps: Number of reverse-diffusion steps.
        max_inference_sigma: Absolute sampling cap. ``None`` keeps the full schedule.
    """

    churn_rate: float = 0.8
    min_churn_noise_level: float = 1.0
    noise_scale: float = 1.003
    step_scale: float = 1.5
    max_noise_level: float = 160.0
    min_noise_level: float = 4e-4
    rho: float = 7.0
    num_sampling_steps: int = 14
    max_inference_sigma: float | None = 256.0


class _EsmFold2ConfidenceHeadConfig(Config):
    r"""
    Configure the shared confidence projection and folding stack.

    Attributes:
        num_plddt_bins: Number of pLDDT output bins.
        num_pae_bins: Number of predicted-aligned-error output bins.
        max_atoms_per_token: Number of atom positions covered by per-atom projection weights.
        folding_stack: Pair stack used by the confidence head.
    """

    num_plddt_bins: int = 50
    num_pae_bins: int = 64
    max_atoms_per_token: int = 23
    folding_stack: EsmFold2FoldingStackConfig = EsmFold2FoldingStackConfig({"num_blocks": 4})


class EsmFold2ConfidenceHeadConfig(_EsmFold2ConfidenceHeadConfig):
    r"""
    Configure per-site and pairwise confidence heads.

    Attributes:
        num_pde_bins: Number of predicted-distance-error output bins.
        min_distance: Lower confidence distogram bound, in angstroms.
        max_distance: Upper confidence distogram bound, in angstroms.
        num_distogram_bins: Number of confidence distance bins.
    """

    num_plddt_bins: int
    num_pae_bins: int
    max_atoms_per_token: int
    folding_stack: EsmFold2FoldingStackConfig
    num_pde_bins: int = 64
    min_distance: float = 3.25
    max_distance: float = 50.75
    num_distogram_bins: int = 39


class EsmFold2ExperimentalConfidenceHeadConfig(_EsmFold2ConfidenceHeadConfig):
    r"""
    Configure the narrower pLDDT/PAE head of recurrent experimental ESMFold2 graphs.

    Attributes:
        enabled: Whether to build the confidence head and emit confidence outputs.
        min_distance: Lower confidence distogram bound, in angstroms.
        max_distance: Upper confidence distogram bound, in angstroms.
        num_distogram_bins: Number of coarse confidence distance bins.
    """

    num_plddt_bins: int
    num_pae_bins: int
    max_atoms_per_token: int
    folding_stack: EsmFold2FoldingStackConfig
    enabled: bool = True
    min_distance: float = 2.0
    max_distance: float = 52.0
    num_distogram_bins: int = 128


class EsmFold2Config(Config):
    r"""
    Configure the [`EsmFold2Model`][ofoldx.models.esmfold2.EsmFold2Model] graph.

    Attributes:
        single_size: Width of the token representation.
        pair_size: Width of the pair representation.
        max_relative_residue: Largest clipped within-chain residue offset.
        max_relative_chain: Largest clipped relative-chain offset.
        num_recycles: Number of trunk passes, including the initial pass.
        language_model_mask_probability: Default probability of masking non-special ESMC tokens.
        msa_encoder_overwrite: Whether MSA pair features replace rather than augment language-model pair features.
        input_embeddings: Token and sliding-window atom input embedding configuration.
        esmc: MultiMolecule ESMC language-model configuration.
        esmc_repository: Optional MM repository supplying the frozen ESMC weights.
        esmc_revision: Revision of the referenced MM repository.
        esmc_dtype: Floating dtype of a referenced ESMC trunk, recorded when saving.
        language_model_encoder: Per-loop language-model pair encoder configuration.
        msa_encoder: MSA encoder configuration.
        folding_stack: Pair folding stack configuration. Defaults to 48 blocks.
        parcae: Linear-recurrent trunk coda configuration.
        diffusion_structure_head: Diffusion score network and distogram configuration.
        sampler: Reverse-diffusion sampler configuration.
        confidence: pLDDT, PDE, and PAE heads with a four-block confidence trunk.

    Examples:
        >>> from ofoldx.models.esmfold2 import EsmFold2Config
        >>> config = EsmFold2Config({"num_recycles": 2, "folding_stack": {"num_blocks": 4}})
        >>> restored = EsmFold2Config(config.dict())
        >>> restored.num_recycles, restored.folding_stack.num_blocks
        (2, 4)
    """

    single_size: int = 384
    pair_size: int = 256
    max_relative_residue: int = 32
    max_relative_chain: int = 2
    num_recycles: int = 4
    language_model_mask_probability: float = 0.0
    msa_encoder_overwrite: bool = True

    input_embeddings: EsmFold2InputEmbeddingsConfig = EsmFold2InputEmbeddingsConfig()
    esmc: EsmFold2EsmCConfig = EsmFold2EsmCConfig()
    esmc_repository: str | None = None
    esmc_revision: str | None = None
    esmc_dtype: str | None = None
    language_model_encoder: EsmFold2LanguageModelEncoderConfig = EsmFold2LanguageModelEncoderConfig()
    msa_encoder: EsmFold2MsaEncoderConfig = EsmFold2MsaEncoderConfig()
    folding_stack: EsmFold2FoldingStackConfig = EsmFold2FoldingStackConfig()
    parcae: EsmFold2ParcaeConfig = EsmFold2ParcaeConfig()
    diffusion_structure_head: EsmFold2DiffusionStructureHeadConfig = EsmFold2DiffusionStructureHeadConfig()
    sampler: EsmFold2SamplerConfig = EsmFold2SamplerConfig()
    confidence: EsmFold2ConfidenceHeadConfig = EsmFold2ConfidenceHeadConfig()


class EsmFold2ExperimentalConfig(Config):
    r"""
    Configure the complete ESMC and experimental ESMFold2 folding graph.

    Attributes:
        single_size: Width of the token representation.
        pair_size: Width of the pair representation.
        max_relative_residue: Largest clipped within-chain residue offset.
        max_relative_chain: Largest clipped relative-chain offset.
        num_recycles: Number of trunk passes, including the initial pass.
        use_msa_features: Whether to use MSA features during sequence inversion.
        language_model_dropout: Dropout probability on language-model representations.
        force_language_model_dropout: Whether to apply language-model dropout outside training mode.
        input_embeddings: Token and sliding-window atom input embedding configuration.
        esmc: MultiMolecule ESMC language-model configuration.
        esmc_repository: Optional MM repository supplying the frozen ESMC and masked-language-model head.
        esmc_revision: Revision of the referenced MM repository.
        esmc_dtype: Floating dtype of a referenced ESMC trunk, recorded when saving.
        esmc_lm_head_dtype: Floating dtype of the referenced masked-language-model head, recorded when saving.
        msa_encoder: MSA encoder, disabled by default with a 32-wide attention head.
        folding_stack: Pair folding stack configuration. Defaults to 24 blocks.
        diffusion_structure_head: Diffusion head overridden to 128 distogram bins.
        sampler: Reverse-diffusion sampler configuration.
        confidence: Experimental pLDDT/PAE confidence-head configuration.

    Examples:
        >>> config = EsmFold2ExperimentalConfig({"use_msa_features": True})
        >>> config.use_msa_features
        True
    """

    single_size: int = 384
    pair_size: int = 256
    max_relative_residue: int = 32
    max_relative_chain: int = 2
    num_recycles: int = 4
    use_msa_features: bool = False
    language_model_dropout: float = 0.0
    force_language_model_dropout: bool = False

    input_embeddings: EsmFold2InputEmbeddingsConfig = EsmFold2InputEmbeddingsConfig()
    esmc: EsmFold2EsmCConfig = EsmFold2EsmCConfig()
    esmc_repository: str | None = None
    esmc_revision: str | None = None
    esmc_dtype: str | None = None
    esmc_lm_head_dtype: str | None = None
    msa_encoder: EsmFold2MsaEncoderConfig = EsmFold2MsaEncoderConfig({"enabled": False, "msa_attention_head_size": 32})
    folding_stack: EsmFold2FoldingStackConfig = EsmFold2FoldingStackConfig({"num_blocks": 24})
    diffusion_structure_head: EsmFold2DiffusionStructureHeadConfig = EsmFold2DiffusionStructureHeadConfig(
        {"num_distogram_bins": 128}
    )
    sampler: EsmFold2SamplerConfig = EsmFold2SamplerConfig()
    confidence: EsmFold2ExperimentalConfidenceHeadConfig = EsmFold2ExperimentalConfidenceHeadConfig()


class EsmFold2ProcessorConfig(Config):
    r"""
    Configure ESMFold2 input processing.

    Attributes:
        msa_conditioning: Whether the processor accepts MSA evidence.
        seed: Seed used to embed missing reference conformers.
    """

    msa_conditioning: bool = True
    seed: int = 1016


class EsmFold2ExperimentalProcessorConfig(EsmFold2ProcessorConfig):
    r"""
    Configure input processing for recurrent ESMFold2 binder design.

    Attributes:
        msa_conditioning: Whether the processor accepts MSA evidence.
        seed: Seed used to embed missing reference conformers.
    """

    msa_conditioning: bool = False
    seed: int = 1016
