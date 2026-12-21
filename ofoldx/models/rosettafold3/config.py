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

r"""Configuration for RoseTTAFold3."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from chanfig import Config

from ...data.molecular import ELEMENTS
from ...data.tokenization import TOKENS
from ...errors import RequestRef, fail
from ..config import DistogramConfig

#: Atom features consumed by the RF3 atom attention encoders, in concatenation order.
ROSETTAFOLD3_ATOM_1D_FEATURES = (
    "ref_pos",
    "ref_charge",
    "ref_mask",
    "ref_element",
    "ref_atom_name_chars",
    "ref_pos_ground_truth",
    "has_atom_level_embedding",
)

#: Default RF3 inference and training distogram bin edges (63 edges, 64 bins).
ROSETTAFOLD3_DEFAULT_DISTOGRAM_BINS = tuple(
    [round(1.0 + 0.1 * i, 1) for i in range(30)] + [4.0 + 0.5 * i for i in range(33)]
)


class RosettaFold3AtomFeaturesConfig(Config):
    r"""
    Configure the reference and ground-truth atom feature layout.

    Attributes:
        element_vocab_size: Number of element one-hot categories.
        atom_name_vocab_size: Number of one-hot categories per atom-name character.
        atom_name_character_count: Number of character positions encoded in an atom name.
        atom_name_character_offset: Printable-ASCII code subtracted before character indexing.
    """

    element_vocab_size: int = 128
    atom_name_vocab_size: int = 64
    atom_name_character_count: int = 4
    atom_name_character_offset: int = 32

    def validate(self) -> None:
        super().validate()
        num_elements = len(ELEMENTS) - 1
        if self.element_vocab_size < num_elements:
            fail("value_invalid", RequestRef("element_vocab_size", str(self.element_vocab_size)), minimum=num_elements)
        if self.atom_name_vocab_size < 64:
            fail("value_invalid", RequestRef("atom_name_vocab_size", str(self.atom_name_vocab_size)), minimum=64)
        if self.atom_name_character_count < 1:
            fail(
                "value_invalid",
                RequestRef("atom_name_character_count", str(self.atom_name_character_count)),
                minimum=1,
            )
        if self.atom_name_character_count > self.atom_name_vocab_size:
            fail(
                "value_invalid",
                RequestRef("atom_name_character_count", str(self.atom_name_character_count)),
                maximum=self.atom_name_vocab_size,
            )

    @property
    def feature_widths(self) -> dict[str, int]:
        r"""Width of every supported atom feature name."""
        return {
            "ref_pos": 3,
            "ref_charge": 1,
            "ref_mask": 1,
            "ref_element": self.element_vocab_size,
            "ref_atom_name_chars": self.atom_name_character_count * self.atom_name_vocab_size,
            "ref_pos_ground_truth": 3,
            "has_atom_level_embedding": 1,
        }

    @property
    def size(self) -> int:
        r"""Width of the concatenated atom 1-D features."""
        return sum(self.feature_widths.values())

    def slices(self, atom_features: Sequence[str]) -> dict[str, slice]:
        r"""Column slices of ``atom_features`` under this layout, in concatenation order."""
        widths = self.feature_widths
        offset = 0
        result: dict[str, slice] = {}
        for name in atom_features:
            if name not in widths:
                fail("value_invalid", RequestRef("atom_features", str(name)), supported=tuple(widths))
            width = widths[name]
            result[name] = slice(offset, offset + width)
            offset += width
        return result


class RosettaFold3RelativePositionEncodingConfig(Config):
    r"""
    Configure RF3 relative position encoding.

    Attributes:
        max_relative_residue: Largest unclipped residue or token offset.
        max_relative_chain: Largest unclipped symmetry-copy offset.
    """

    max_relative_residue: int = 32
    max_relative_chain: int = 2

    def validate(self) -> None:
        super().validate()
        if self.max_relative_residue < 0:
            fail("value_invalid", RequestRef("max_relative_residue", str(self.max_relative_residue)), minimum=0)
        if self.max_relative_chain < 0:
            fail("value_invalid", RequestRef("max_relative_chain", str(self.max_relative_chain)), minimum=0)


class RosettaFold3TriangleMultiplicationConfig(Config):
    r"""Configure a triangle multiplication block."""

    hidden_size: int = 128
    bias: bool = True

    def validate(self) -> None:
        super().validate()
        if self.hidden_size < 1:
            fail("value_invalid", RequestRef("hidden_size", str(self.hidden_size)), minimum=1)


class RosettaFold3TriangleAttentionConfig(Config):
    r"""Configure a triangle attention block."""

    num_attention_heads: int = 4
    head_size: int = 32

    def validate(self) -> None:
        super().validate()
        if self.num_attention_heads < 1:
            fail(
                "value_invalid",
                RequestRef("num_attention_heads", str(self.num_attention_heads)),
                minimum=1,
            )
        if self.head_size < 1:
            fail("value_invalid", RequestRef("head_size", str(self.head_size)), minimum=1)


class RosettaFold3AttentionPairBiasConfig(Config):
    r"""Configure pair-biased single attention inside a Pairformer block."""

    num_attention_heads: int = 16
    #: Whether query projections include a learned bias.
    query_bias: bool = False

    def validate(self) -> None:
        super().validate()
        if self.num_attention_heads < 1:
            fail(
                "value_invalid",
                RequestRef("num_attention_heads", str(self.num_attention_heads)),
                minimum=1,
            )


class RosettaFold3PairformerBlockConfig(Config):
    r"""
    Configure a Pairformer block.

    Attributes:
        dropout: Structured row/column dropout probability.
        triangle_multiplication: Triangle multiplicative update configuration.
        triangle_attention: Triangle attention configuration.
        attention_pair_bias: Pair-biased single attention configuration.
        expansion: Transition expansion factor.
    """

    dropout: float = 0.25
    triangle_multiplication: RosettaFold3TriangleMultiplicationConfig = RosettaFold3TriangleMultiplicationConfig()
    triangle_attention: RosettaFold3TriangleAttentionConfig = RosettaFold3TriangleAttentionConfig()
    attention_pair_bias: RosettaFold3AttentionPairBiasConfig = RosettaFold3AttentionPairBiasConfig()
    expansion: int = 4

    def validate(self) -> None:
        super().validate()
        if not 0.0 <= self.dropout <= 1.0:
            fail("value_invalid", RequestRef("dropout", str(self.dropout)), minimum=0.0, maximum=1.0)
        if self.expansion < 1:
            fail("value_invalid", RequestRef("expansion", str(self.expansion)), minimum=1)
        self.triangle_multiplication.validate()
        self.triangle_attention.validate()
        self.attention_pair_bias.validate()


class RosettaFold3DiffusionTransformerBlockConfig(Config):
    r"""
    Configure one diffusion transformer block.

    Attributes:
        num_attention_heads: Number of attention heads.
        separate_residual_connections: Whether attention and the conditioned transition
            own separate residual connections. ``False`` shares one residual path.
        query_key_normalization: Whether keys and queries are layer-normalized.
        query_bias: Whether query projections include a learned bias.
    """

    num_attention_heads: int = 4
    separate_residual_connections: bool = False
    query_key_normalization: bool = True
    query_bias: bool = False
    transition_expansion: int = 2

    def validate(self) -> None:
        super().validate()
        if self.num_attention_heads < 1:
            fail(
                "value_invalid",
                RequestRef("num_attention_heads", str(self.num_attention_heads)),
                minimum=1,
            )
        if self.transition_expansion < 1:
            fail(
                "value_invalid",
                RequestRef("transition_expansion", str(self.transition_expansion)),
                minimum=1,
            )


class RosettaFold3AtomDiffusionTransformerConfig(Config):
    r"""Configure the sequence-local atom transformer."""

    num_blocks: int = 3
    block: RosettaFold3DiffusionTransformerBlockConfig = RosettaFold3DiffusionTransformerBlockConfig()

    def validate(self) -> None:
        super().validate()
        if self.num_blocks < 1:
            fail("value_invalid", RequestRef("num_blocks", str(self.num_blocks)), minimum=1)
        self.block.validate()


class RosettaFold3AtomTransformerConfig(Config):
    r"""
    Configure the locally windowed atom transformer.

    Attributes:
        num_query_atoms: Query window size (32 in RF3).
        num_key_atoms: Key window size (128 in RF3).
        transformer: Atom transformer stack configuration.
    """

    num_query_atoms: int = 32
    num_key_atoms: int = 128
    transformer: RosettaFold3AtomDiffusionTransformerConfig = RosettaFold3AtomDiffusionTransformerConfig()

    def validate(self) -> None:
        super().validate()
        if self.num_query_atoms < 2 or self.num_query_atoms % 2:
            fail(
                "value_invalid",
                RequestRef("num_query_atoms", str(self.num_query_atoms)),
                reason="num_query_atoms must be a positive even integer",
            )
        if self.num_key_atoms < self.num_query_atoms or self.num_key_atoms % 2:
            fail(
                "value_invalid",
                RequestRef("num_key_atoms", str(self.num_key_atoms)),
                reason="num_key_atoms must be even and at least num_query_atoms",
            )
        self.transformer.validate()


class RosettaFold3TokenDiffusionTransformerConfig(Config):
    r"""Configure the token-level diffusion transformer."""

    num_blocks: int = 24
    block: RosettaFold3DiffusionTransformerBlockConfig = RosettaFold3DiffusionTransformerBlockConfig(
        num_attention_heads=16,
        separate_residual_connections=False,
        query_key_normalization=True,
    )

    def validate(self) -> None:
        super().validate()
        if self.num_blocks < 1:
            fail("value_invalid", RequestRef("num_blocks", str(self.num_blocks)), minimum=1)
        self.block.validate()


class RosettaFold3AtomAttentionEncoderPairformerConfig(Config):
    r"""
    Configure the atom attention encoder used by the input embeddings.

    Attributes:
        use_inverse_squared_distance: Whether inverse squared distances replace inverse distances.
        atom_features: Ordered atom feature names.
        atom_transformer: Locally windowed atom transformer configuration.
        use_atom_level_embedding: Whether conformer atom embeddings are added.
        atom_level_embedding_size: Width of each conformer atom embedding.
        atom_level_embedding_conformers: Number of conformer embedding slots.
    """

    use_inverse_squared_distance: bool = True
    atom_features: list[str] = list(ROSETTAFOLD3_ATOM_1D_FEATURES)
    atom_transformer: RosettaFold3AtomTransformerConfig = RosettaFold3AtomTransformerConfig()
    use_atom_level_embedding: bool = True
    atom_level_embedding_size: int = 384
    atom_level_embedding_conformers: int = 8

    def validate(self) -> None:
        super().validate()
        self.atom_transformer.validate()
        if self.atom_level_embedding_size < 1:
            fail(
                "value_invalid",
                RequestRef("atom_level_embedding_size", str(self.atom_level_embedding_size)),
                minimum=1,
            )
        if self.atom_level_embedding_conformers < 1:
            fail(
                "value_invalid",
                RequestRef("atom_level_embedding_conformers", str(self.atom_level_embedding_conformers)),
                minimum=1,
            )


class RosettaFold3AtomAttentionEncoderDiffusionConfig(Config):
    r"""
    Configure the atom attention encoder used by the diffusion module.

    Attributes:
        use_inverse_squared_distance: Whether inverse squared distances replace inverse distances.
        atom_features: Ordered atom feature names.
        atom_transformer: Locally windowed atom transformer configuration.
        use_chiral_features: Whether chiral dihedral gradients are encoded.
        stop_gradient_on_chiral_center: Whether the first chiral atom receives no gradient feature.
        use_atom_level_embedding: Whether conformer atom embeddings are added.
        atom_level_embedding_size: Width of each conformer atom embedding.
        atom_level_embedding_conformers: Number of conformer embedding slots.
    """

    use_inverse_squared_distance: bool = True
    atom_features: list[str] = list(ROSETTAFOLD3_ATOM_1D_FEATURES)
    atom_transformer: RosettaFold3AtomTransformerConfig = RosettaFold3AtomTransformerConfig()
    use_chiral_features: bool = True
    stop_gradient_on_chiral_center: bool = False
    use_atom_level_embedding: bool = True
    atom_level_embedding_size: int = 384
    atom_level_embedding_conformers: int = 8

    def validate(self) -> None:
        super().validate()
        self.atom_transformer.validate()
        if self.atom_level_embedding_size < 1:
            fail(
                "value_invalid",
                RequestRef("atom_level_embedding_size", str(self.atom_level_embedding_size)),
                minimum=1,
            )
        if self.atom_level_embedding_conformers < 1:
            fail(
                "value_invalid",
                RequestRef("atom_level_embedding_conformers", str(self.atom_level_embedding_conformers)),
                minimum=1,
            )


class RosettaFold3DiffusionConditioningConfig(Config):
    r"""
    Configure diffusion noise and trunk conditioning.

    Attributes:
        fourier_embedding_size: Fourier noise embedding width.
        num_transitions: Number of residual transition blocks in each conditioning pathway.
        expansion: Transition expansion factor.
    """

    fourier_embedding_size: int = 256
    num_transitions: int = 2
    expansion: int = 2

    def validate(self) -> None:
        super().validate()
        if self.fourier_embedding_size < 1:
            fail(
                "value_invalid",
                RequestRef("fourier_embedding_size", str(self.fourier_embedding_size)),
                minimum=1,
            )
        if self.num_transitions < 0:
            fail("value_invalid", RequestRef("num_transitions", str(self.num_transitions)), minimum=0)
        if self.expansion < 1:
            fail("value_invalid", RequestRef("expansion", str(self.expansion)), minimum=1)


class RosettaFold3AtomAttentionDecoderConfig(Config):
    r"""Configure the atom attention decoder."""

    atom_transformer: RosettaFold3AtomTransformerConfig = RosettaFold3AtomTransformerConfig()

    def validate(self) -> None:
        super().validate()
        self.atom_transformer.validate()


class RosettaFold3DiffusionModuleConfig(Config):
    r"""
    Configure the RF3 coordinate diffusion module.

    Attributes:
        sigma_data: EDM data standard deviation.
        token_hidden_size: Token-level diffusion transformer width.
        prediction_type: Prediction parameterization (``"edm"``, ``"noise_pred"``, or ``"unconditioned"``).
        conditioning: Noise and trunk conditioning configuration.
        atom_encoder: Diffusion atom encoder configuration.
        transformer: Token diffusion transformer configuration.
        atom_decoder: Diffusion atom decoder configuration.
    """

    sigma_data: float = 16.0
    token_hidden_size: int = 768
    prediction_type: str = "edm"
    conditioning: RosettaFold3DiffusionConditioningConfig = RosettaFold3DiffusionConditioningConfig()
    atom_encoder: RosettaFold3AtomAttentionEncoderDiffusionConfig = RosettaFold3AtomAttentionEncoderDiffusionConfig()
    transformer: RosettaFold3TokenDiffusionTransformerConfig = RosettaFold3TokenDiffusionTransformerConfig()
    atom_decoder: RosettaFold3AtomAttentionDecoderConfig = RosettaFold3AtomAttentionDecoderConfig()

    def validate(self) -> None:
        super().validate()
        if self.prediction_type not in {"edm", "noise_pred", "unconditioned"}:
            fail("value_invalid", RequestRef("prediction_type", str(self.prediction_type)))
        if self.sigma_data <= 0:
            fail("value_invalid", RequestRef("sigma_data", str(self.sigma_data)), minimum=0.0)
        if self.token_hidden_size < 1:
            fail(
                "value_invalid",
                RequestRef("token_hidden_size", str(self.token_hidden_size)),
                minimum=1,
            )
        self.conditioning.validate()
        self.atom_encoder.validate()
        self.transformer.validate()
        self.atom_decoder.validate()


class RosettaFold3MsaEmbedderConfig(Config):
    r"""Configure MSA embedding."""

    raw_msa_size: int = len(TOKENS) + 3

    def validate(self) -> None:
        super().validate()
        if self.raw_msa_size not in (len(TOKENS) + 2, len(TOKENS) + 3):
            fail(
                "value_invalid",
                RequestRef("raw_msa_size", str(self.raw_msa_size)),
                supported=(len(TOKENS) + 2, len(TOKENS) + 3),
            )


class RosettaFold3OuterProductConfig(Config):
    r"""Configure the outer product mean."""

    outer_product_size: int = 32

    def validate(self) -> None:
        super().validate()
        if self.outer_product_size < 1:
            fail(
                "value_invalid",
                RequestRef("outer_product_size", str(self.outer_product_size)),
                minimum=1,
            )


class RosettaFold3MsaPairWeightedAveragingConfig(Config):
    r"""Configure MSA pair-weighted averaging."""

    num_attention_heads: int = 8
    head_size: int = 32

    def validate(self) -> None:
        super().validate()
        if self.num_attention_heads < 1:
            fail(
                "value_invalid",
                RequestRef("num_attention_heads", str(self.num_attention_heads)),
                minimum=1,
            )
        if self.head_size < 1:
            fail("value_invalid", RequestRef("head_size", str(self.head_size)), minimum=1)


class RosettaFold3TransitionConfig(Config):
    r"""Configure a SwiGLU transition block."""

    expansion: int = 4

    def validate(self) -> None:
        super().validate()
        if self.expansion < 1:
            fail("value_invalid", RequestRef("expansion", str(self.expansion)), minimum=1)


class RosettaFold3MsaModuleConfig(Config):
    r"""
    Configure the RF3 MSA module.

    Attributes:
        num_blocks: Number of shared MSA/pair update blocks.
        msa_size: Width of the projected MSA representation.
        msa_dropout: Structured MSA row dropout probability.
        pair_dropout: Structured pair row/column dropout probability.
        msa_embedder: MSA token and single-input embedder configuration.
        outer_product: Outer product mean configuration.
        pair_weighted_averaging: MSA pair-weighted averaging configuration.
        msa_transition: MSA transition configuration.
        triangle_multiplication_outgoing: Outgoing triangle multiplication configuration.
        triangle_multiplication_incoming: Incoming triangle multiplication configuration.
        triangle_attention_starting: Starting-node triangle attention configuration.
        triangle_attention_ending: Ending-node triangle attention configuration.
        pair_transition: Pair transition configuration.
    """

    num_blocks: int = 4
    msa_size: int = 64
    msa_dropout: float = 0.15
    pair_dropout: float = 0.25
    msa_embedder: RosettaFold3MsaEmbedderConfig = RosettaFold3MsaEmbedderConfig()
    outer_product: RosettaFold3OuterProductConfig = RosettaFold3OuterProductConfig()
    pair_weighted_averaging: RosettaFold3MsaPairWeightedAveragingConfig = RosettaFold3MsaPairWeightedAveragingConfig()
    msa_transition: RosettaFold3TransitionConfig = RosettaFold3TransitionConfig(expansion=4)
    triangle_multiplication_outgoing: RosettaFold3TriangleMultiplicationConfig = (
        RosettaFold3TriangleMultiplicationConfig()
    )
    triangle_multiplication_incoming: RosettaFold3TriangleMultiplicationConfig = (
        RosettaFold3TriangleMultiplicationConfig()
    )
    triangle_attention_starting: RosettaFold3TriangleAttentionConfig = RosettaFold3TriangleAttentionConfig()
    triangle_attention_ending: RosettaFold3TriangleAttentionConfig = RosettaFold3TriangleAttentionConfig()
    pair_transition: RosettaFold3TransitionConfig = RosettaFold3TransitionConfig(expansion=4)

    def validate(self) -> None:
        super().validate()
        if self.num_blocks < 1:
            fail("value_invalid", RequestRef("num_blocks", str(self.num_blocks)), minimum=1)
        if self.msa_size < 1:
            fail("value_invalid", RequestRef("msa_size", str(self.msa_size)), minimum=1)
        if not 0.0 <= self.msa_dropout <= 1.0:
            fail("value_invalid", RequestRef("msa_dropout", str(self.msa_dropout)), minimum=0.0, maximum=1.0)
        if not 0.0 <= self.pair_dropout <= 1.0:
            fail("value_invalid", RequestRef("pair_dropout", str(self.pair_dropout)), minimum=0.0, maximum=1.0)
        self.msa_embedder.validate()
        self.outer_product.validate()
        self.pair_weighted_averaging.validate()
        self.msa_transition.validate()
        self.triangle_multiplication_outgoing.validate()
        self.triangle_multiplication_incoming.validate()
        self.triangle_attention_starting.validate()
        self.triangle_attention_ending.validate()
        self.pair_transition.validate()


class RosettaFold3TemplateEmbedderConfig(Config):
    r"""
    Configure the ground-truth distogram template embedder.

    Attributes:
        num_blocks: Number of template pair update blocks.
        raw_template_size: Width of ``[distogram, has_condition, joint_noise_level]``.
        hidden_size: Hidden template pair width.
        triangle_multiplication_hidden_size: Hidden width of template triangle multiplication.
        triangle_attention_head_size: Per-head width of template triangle attention.
        num_triangle_attention_heads: Number of template triangle-attention heads.
        expansion: Template transition expansion factor.
        dropout: Structured dropout probability.
    """

    num_blocks: int = 2
    raw_template_size: int = 66
    hidden_size: int = 64
    triangle_multiplication_hidden_size: int = 64
    triangle_attention_head_size: int = 64
    num_triangle_attention_heads: int = 4
    expansion: int = 4
    dropout: float = 0.25

    def validate(self) -> None:
        super().validate()
        if self.num_blocks < 1:
            fail("value_invalid", RequestRef("num_blocks", str(self.num_blocks)), minimum=1)
        for name in (
            "raw_template_size",
            "hidden_size",
            "triangle_multiplication_hidden_size",
            "triangle_attention_head_size",
            "num_triangle_attention_heads",
            "expansion",
        ):
            value = getattr(self, name)
            if value < 1:
                fail("value_invalid", RequestRef(name, str(value)), minimum=1)
        if not 0.0 <= self.dropout <= 1.0:
            fail("value_invalid", RequestRef("dropout", str(self.dropout)), minimum=0.0, maximum=1.0)


class RosettaFold3TrunkConfig(Config):
    r"""
    Configure the recycled trunk.

    Attributes:
        template_embedder: Template embedder configuration.
        msa_module: MSA module configuration.
        num_pairformer_blocks: Number of shared Pairformer blocks per recycle.
        pairformer_block: Pairformer block configuration.
    """

    template_embedder: RosettaFold3TemplateEmbedderConfig = RosettaFold3TemplateEmbedderConfig()
    msa_module: RosettaFold3MsaModuleConfig = RosettaFold3MsaModuleConfig()
    num_pairformer_blocks: int = 48
    pairformer_block: RosettaFold3PairformerBlockConfig = RosettaFold3PairformerBlockConfig()

    def validate(self) -> None:
        super().validate()
        if self.num_pairformer_blocks < 1:
            fail(
                "value_invalid",
                RequestRef("num_pairformer_blocks", str(self.num_pairformer_blocks)),
                minimum=1,
            )
        self.template_embedder.validate()
        self.msa_module.validate()
        self.pairformer_block.validate()


class RosettaFold3InputFeatureEmbedderConfig(Config):
    r"""
    Configure token feature assembly.

    Attributes:
        features: Ordered token feature names appended after atom-token aggregation.
        atom_attention_encoder: Atom attention encoder configuration.
    """

    features: list[str] = ["token_type", "profile", "deletion_mean"]
    atom_attention_encoder: RosettaFold3AtomAttentionEncoderPairformerConfig = (
        RosettaFold3AtomAttentionEncoderPairformerConfig()
    )

    def validate(self) -> None:
        super().validate()
        self.atom_attention_encoder.validate()


class RosettaFold3InputEmbeddingsConfig(Config):
    r"""
    Configure initial single and pair representation construction.

    Attributes:
        input_feature_embedder: Input feature embedder configuration.
    """

    input_feature_embedder: RosettaFold3InputFeatureEmbedderConfig = RosettaFold3InputFeatureEmbedderConfig()

    def validate(self) -> None:
        super().validate()
        self.input_feature_embedder.validate()


class RosettaFold3DistogramHeadConfig(Config):
    r"""Configure the distogram head."""

    num_distogram_bins: int = 65

    def validate(self) -> None:
        super().validate()
        if self.num_distogram_bins < 3:
            fail(
                "value_invalid",
                RequestRef("num_distogram_bins", str(self.num_distogram_bins)),
                minimum=3,
            )


class RosettaFold3SamplerConfig(Config):
    r"""
    Configure the RoseTTAFold3 diffusion sampler.

    Attributes:
        num_sampling_steps: Number of noise levels. Each adjacent pair defines one diffusion transition.
        min_time: Lower schedule time.
        max_time: Upper schedule time.
        sigma_data: EDM data standard deviation; must equal the denoiser value.
        max_noise_level: Maximum noise scale.
        min_noise_level: Minimum noise scale.
        schedule_exponent: Schedule exponent.
        churn_rate: Extra-noise fraction above ``min_churn_noise_level``.
        min_churn_noise_level: Noise scale below which no extra noise is added.
        noise_scale: Churn noise multiplier.
        step_scale: Solver step multiplier.
    """

    num_sampling_steps: int = 50
    min_time: float = 0.0
    max_time: float = 1.0
    sigma_data: float = 16.0
    max_noise_level: float = 160.0
    min_noise_level: float = 4e-4
    schedule_exponent: float = 7.0
    churn_rate: float = 0.8
    min_churn_noise_level: float = 1.0
    noise_scale: float = 1.003
    step_scale: float = 1.5

    def validate(self) -> None:
        super().validate()
        if self.num_sampling_steps < 1:
            fail("value_invalid", RequestRef("num_sampling_steps", str(self.num_sampling_steps)), minimum=1)
        if self.min_time >= self.max_time:
            fail("value_invalid", RequestRef("min_time", str(self.min_time)), maximum=self.max_time)
        if self.sigma_data <= 0:
            fail("value_invalid", RequestRef("sigma_data", str(self.sigma_data)), minimum=0.0)
        if self.min_noise_level <= 0 or self.max_noise_level <= self.min_noise_level:
            fail("value_invalid", RequestRef("min_noise_level", str(self.min_noise_level)), minimum=0.0)
        if self.schedule_exponent < 1:
            fail(
                "value_invalid",
                RequestRef("schedule_exponent", str(self.schedule_exponent)),
                minimum=1,
            )
        if not 0.0 <= self.churn_rate <= 1.0:
            fail("value_invalid", RequestRef("churn_rate", str(self.churn_rate)), minimum=0.0, maximum=1.0)
        if self.min_churn_noise_level < 0:
            fail(
                "value_invalid",
                RequestRef("min_churn_noise_level", str(self.min_churn_noise_level)),
                minimum=0.0,
            )
        if self.noise_scale <= 0:
            fail("value_invalid", RequestRef("noise_scale", str(self.noise_scale)), minimum=0.0)
        if self.step_scale <= 0:
            fail("value_invalid", RequestRef("step_scale", str(self.step_scale)), minimum=0.0)


class RosettaFold3DistanceBinsConfig(Config):
    r"""
    Configure equal-width distance bins with a catch-all final category.

    Attributes:
        num_distance_bins: Number of equal-width bins before the catch-all category.
        min_distance: Lower distance edge in angstroms.
        max_distance: Upper distance edge in angstroms.
    """

    num_distance_bins: int = 39
    min_distance: float = 3.25
    max_distance: float = 50.75

    def validate(self) -> None:
        super().validate()
        if self.num_distance_bins < 1:
            fail("value_invalid", RequestRef("num_distance_bins", str(self.num_distance_bins)), minimum=1)
        if self.max_distance <= self.min_distance:
            fail(
                "value_invalid",
                RequestRef("max_distance", str(self.max_distance)),
                min_distance=self.min_distance,
            )

    @property
    def num_categories(self) -> int:
        r"""Number of discrete categories including the catch-all bin."""
        return self.num_distance_bins + 1


class RosettaFold3ConfidenceConfig(Config):
    r"""
    Configure the RF3 confidence head.

    Attributes:
        num_pairformer_blocks: Number of confidence Pairformer blocks.
        pairformer: Confidence Pairformer block configuration.
        num_pae_bins: Number of PAE bins.
        num_pde_bins: Number of PDE bins.
        num_plddt_bins: Number of pLDDT bins per atom slot.
        num_resolved_bins: Number of experimentally-resolved bins per atom slot.
        max_atoms_per_token: Number of RF3 confidence atom slots per token (23, matching checkpoint NHEAVY).
        predicted_distance_bins: Predicted representative-atom distance bin configuration.
        c_beta_distance_bins: C-beta geometry distance bin configuration.
        use_c_beta_distances: Whether C-beta geometry distance features are added.
        symmetrize_c_beta_logits: Whether C-beta distance logits are symmetrized.
        use_af3_style_binning_and_final_layer_norms: Whether confidence head uses AF3 final norms and no residual.
        layer_norm_along_feature_dimension: Whether input layer norms normalize the feature axis only.
    """

    num_pairformer_blocks: int = 4
    pairformer: RosettaFold3PairformerBlockConfig = RosettaFold3PairformerBlockConfig()
    num_pae_bins: int = 64
    num_pde_bins: int = 64
    num_plddt_bins: int = 50
    num_resolved_bins: int = 2
    max_atoms_per_token: int = 23
    predicted_distance_bins: RosettaFold3DistanceBinsConfig = RosettaFold3DistanceBinsConfig()
    c_beta_distance_bins: RosettaFold3DistanceBinsConfig = RosettaFold3DistanceBinsConfig(
        num_distance_bins=24,
        min_distance=0.0001,
        max_distance=0.25,
    )
    use_c_beta_distances: bool = False
    symmetrize_c_beta_logits: bool = True
    use_af3_style_binning_and_final_layer_norms: bool = True
    layer_norm_along_feature_dimension: bool = False

    def validate(self) -> None:
        super().validate()
        if self.max_atoms_per_token < 1:
            fail(
                "value_invalid",
                RequestRef("max_atoms_per_token", str(self.max_atoms_per_token)),
                minimum=1,
            )
        for name in ("num_pairformer_blocks", "num_pae_bins", "num_pde_bins", "num_plddt_bins", "num_resolved_bins"):
            value = getattr(self, name)
            if value < 1:
                fail("value_invalid", RequestRef(name, str(value)), minimum=1)
        self.pairformer.validate()
        self.predicted_distance_bins.validate()
        self.c_beta_distance_bins.validate()


class RosettaFold3DistogramConfig(DistogramConfig):
    r"""
    Configure distance-category breaks used by RF3 contact scoring.

    Bins are uniformly spaced between ``first_break`` and ``last_break`` with an
    additional catch-all bin.
    """

    num_distogram_bins: int = 65
    first_break: float = 2.0
    last_break: float = 22.0

    @property
    def bin_tops(self) -> tuple[float, ...]:
        r"""Upper edges of the 65 RF3 distogram bins in angstroms."""
        if self.num_distogram_bins < 3:
            fail("value_invalid", RequestRef("distogram.num_distogram_bins", str(self.num_distogram_bins)))
        if self.last_break <= self.first_break:
            fail(
                "value_invalid",
                RequestRef("distogram.last_break", str(self.last_break)),
                first_break=self.first_break,
            )
        num_breaks = self.num_distogram_bins - 1
        step = (self.last_break - self.first_break) / (num_breaks - 1)
        breaks = [self.first_break + step * i for i in range(num_breaks)]
        return (*breaks, breaks[-1] + step)


class RosettaFold3ConditioningConfig(Config):
    r"""
    Configure RF3 noised ground-truth distogram conditioning.

    Attributes:
        inference: Whether noise scales are deterministic constants instead of wrapped log-normal samples.
        p_unconditional: Probability of discarding all conditioning for an example.
        template_noise_scales: Per-token-group noise scales in angstroms keyed by ``atomized`` and ``not_atomized``.
        allowed_chain_types_for_conditioning: Eligible chain-type names; ``None`` disables conditioning.
        p_condition_per_token: Probability of conditioning each eligible token.
        p_provide_inter_molecule_distances: Probability of retaining inter-molecule distances.
    """

    inference: bool = True
    p_unconditional: float = 1.0
    template_noise_scales: dict[str, float | None] = {"atomized": 1e-5, "not_atomized": 0.2}
    allowed_chain_types_for_conditioning: list[str] | None = None
    p_condition_per_token: float = 0.0
    p_provide_inter_molecule_distances: float = 0.0

    def validate(self) -> None:
        super().validate()
        for name in ("p_unconditional", "p_condition_per_token", "p_provide_inter_molecule_distances"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                fail("value_invalid", RequestRef(name, str(value)), minimum=0.0, maximum=1.0)
        if not isinstance(self.template_noise_scales, Mapping):
            fail("value_invalid", RequestRef("template_noise_scales", str(self.template_noise_scales)))
        for group, scale in self.template_noise_scales.items():
            if group not in {"atomized", "not_atomized"}:
                fail(
                    "value_invalid",
                    RequestRef("template_noise_scales", str(group)),
                    supported=("atomized", "not_atomized"),
                )
            if scale is not None and float(scale) <= 0.0:
                fail(
                    "value_invalid",
                    RequestRef(f"template_noise_scales.{group}", str(scale)),
                    minimum=0.0,
                )
        if self.allowed_chain_types_for_conditioning is not None and (
            not isinstance(self.allowed_chain_types_for_conditioning, Sequence)
            or isinstance(self.allowed_chain_types_for_conditioning, (str, bytes))
        ):
            fail(
                "value_invalid",
                RequestRef(
                    "allowed_chain_types_for_conditioning",
                    str(self.allowed_chain_types_for_conditioning),
                ),
            )


class RosettaFold3Config(Config):
    r"""
    Configure the [`RosettaFold3Model`][ofoldx.models.rosettafold3.RosettaFold3Model] graph.

    Attributes:
        single_size: Token single representation width.
        pair_size: Token pair representation width.
        atom_hidden_size: Atom single representation width.
        atom_pair_hidden_size: Atom pair representation width.
        num_recycles: Number of recycling passes including the initial pass.
        msa_max_depth: Maximum MSA depth realized per recycle.
        msa_stack_cycles: Number of independent MSA realizations constructed per model call.
        rank_metric_epsilon: Denominator epsilon for the contact-weighted PAE ranking metric.
        inference_augmentation: Whether to centre and randomly rotate/translate coordinates at each step.
        inference_augmentation_translation_scale: Standard deviation of per-step translation noise.
        atom_features: Atom feature layout.
        relative_position_encoding: Relative position encoding configuration.
        input_embeddings: Input embedding and feature initializer configuration.
        trunk: Recycled MSA and Pairformer trunk configuration.
        denoiser: Coordinate diffusion module configuration.
        distogram_head: Distogram head configuration.
        distogram: Distogram breaks used for contact scoring.
        sampler: Full-rollout inference sampler configuration.
        conditioning: Ground-truth distogram conditioning configuration.
        confidence: Confidence head configuration.

    Examples:
        >>> from ofoldx.models.rosettafold3 import RosettaFold3Config
        >>> config = RosettaFold3Config(num_recycles=3)
        >>> config.num_recycles
        3
    """

    single_size: int = 384
    pair_size: int = 128
    atom_hidden_size: int = 128
    atom_pair_hidden_size: int = 16
    num_recycles: int = 10
    msa_max_depth: int = 1024
    msa_stack_cycles: int = 4
    rank_metric_epsilon: float = 1e-6
    inference_augmentation: bool = True
    inference_augmentation_translation_scale: float = 1.0
    atom_features: RosettaFold3AtomFeaturesConfig = RosettaFold3AtomFeaturesConfig()
    relative_position_encoding: RosettaFold3RelativePositionEncodingConfig = (
        RosettaFold3RelativePositionEncodingConfig()
    )
    input_embeddings: RosettaFold3InputEmbeddingsConfig = RosettaFold3InputEmbeddingsConfig()
    trunk: RosettaFold3TrunkConfig = RosettaFold3TrunkConfig()
    denoiser: RosettaFold3DiffusionModuleConfig = RosettaFold3DiffusionModuleConfig()
    distogram_head: RosettaFold3DistogramHeadConfig = RosettaFold3DistogramHeadConfig()
    distogram: RosettaFold3DistogramConfig = RosettaFold3DistogramConfig()
    sampler: RosettaFold3SamplerConfig = RosettaFold3SamplerConfig()
    conditioning: RosettaFold3ConditioningConfig = RosettaFold3ConditioningConfig()
    confidence: RosettaFold3ConfidenceConfig = RosettaFold3ConfidenceConfig()

    def validate(self) -> None:
        super().validate()
        self.atom_features.validate()
        self.relative_position_encoding.validate()
        self.input_embeddings.validate()
        self.trunk.validate()
        self.conditioning.validate()
        self.denoiser.validate()
        self.distogram_head.validate()
        self.distogram.validate()
        self.sampler.validate()
        self.confidence.validate()
        self.confidence.predicted_distance_bins.validate()
        self.confidence.c_beta_distance_bins.validate()
        if self.num_recycles < 1:
            fail("value_invalid", RequestRef("num_recycles", str(self.num_recycles)), minimum=1)
        for name, width in (
            ("single_size", self.single_size),
            ("pair_size", self.pair_size),
            ("atom_hidden_size", self.atom_hidden_size),
            ("atom_pair_hidden_size", self.atom_pair_hidden_size),
            ("denoiser.token_hidden_size", self.denoiser.token_hidden_size),
            ("trunk.template_embedder.hidden_size", self.trunk.template_embedder.hidden_size),
            ("trunk.msa_module.msa_size", self.trunk.msa_module.msa_size),
        ):
            if width < 1:
                fail("value_invalid", RequestRef(name, str(width)), minimum=1)
        trunk_heads = self.trunk.pairformer_block.attention_pair_bias.num_attention_heads
        if trunk_heads < 1 or self.single_size % trunk_heads:
            fail("value_invalid", RequestRef("single_size", str(self.single_size)), divisor=trunk_heads)
        conf_heads = self.confidence.pairformer.attention_pair_bias.num_attention_heads
        if conf_heads < 1 or self.single_size % conf_heads:
            fail("value_invalid", RequestRef("single_size", str(self.single_size)), divisor=conf_heads)
        denoiser_heads = self.denoiser.transformer.block.num_attention_heads
        if denoiser_heads < 1 or self.denoiser.token_hidden_size % denoiser_heads:
            fail(
                "value_invalid",
                RequestRef("denoiser.token_hidden_size", str(self.denoiser.token_hidden_size)),
                divisor=denoiser_heads,
            )
        for prefix, atom_tf in (
            (
                "input_embeddings.input_feature_embedder.atom_attention_encoder.atom_transformer",
                self.input_embeddings.input_feature_embedder.atom_attention_encoder.atom_transformer,
            ),
            ("denoiser.atom_encoder.atom_transformer", self.denoiser.atom_encoder.atom_transformer),
            ("denoiser.atom_decoder.atom_transformer", self.denoiser.atom_decoder.atom_transformer),
        ):
            if atom_tf.num_query_atoms < 2 or atom_tf.num_query_atoms % 2:
                fail("value_invalid", RequestRef(f"{prefix}.num_query_atoms", str(atom_tf.num_query_atoms)))
            if atom_tf.num_key_atoms < atom_tf.num_query_atoms or atom_tf.num_key_atoms % 2:
                fail("value_invalid", RequestRef(f"{prefix}.num_key_atoms", str(atom_tf.num_key_atoms)))
            atom_heads = atom_tf.transformer.block.num_attention_heads
            if atom_heads < 1 or self.atom_hidden_size % atom_heads:
                fail("value_invalid", RequestRef("atom_hidden_size", str(self.atom_hidden_size)), divisor=atom_heads)
        if self.sampler.sigma_data != self.denoiser.sigma_data:
            fail(
                "value_invalid",
                RequestRef("sampler.sigma_data", str(self.sampler.sigma_data)),
                model_sigma_data=self.denoiser.sigma_data,
            )
        if self.sampler.sigma_data <= 0:
            fail("value_invalid", RequestRef("sampler.sigma_data", str(self.sampler.sigma_data)), minimum=0.0)
        feature_embedder = self.input_embeddings.input_feature_embedder
        atom_encoder = feature_embedder.atom_attention_encoder
        diffusion_encoder = self.denoiser.atom_encoder
        feature_names = list(atom_encoder.atom_features)
        if feature_names != list(diffusion_encoder.atom_features):
            fail(
                "value_invalid",
                RequestRef("denoiser.atom_encoder.atom_features", str(diffusion_encoder.atom_features)),
                model_atom_features=feature_names,
            )
        if feature_names != list(ROSETTAFOLD3_ATOM_1D_FEATURES):
            fail(
                "value_invalid",
                RequestRef("input_feature_embedder.atom_attention_encoder.atom_features", str(feature_names)),
                supported=list(ROSETTAFOLD3_ATOM_1D_FEATURES),
            )
        self.atom_features.slices(feature_names)
        expected_features = ["token_type", "profile", "deletion_mean"]
        if list(feature_embedder.features) != expected_features:
            fail(
                "value_invalid",
                RequestRef("input_feature_embedder.features", str(feature_embedder.features)),
                expected=expected_features,
            )
        for name, size in (
            (
                "input_feature_embedder.atom_attention_encoder.atom_level_embedding_size",
                atom_encoder.atom_level_embedding_size,
            ),
            ("denoiser.atom_encoder.atom_level_embedding_size", diffusion_encoder.atom_level_embedding_size),
        ):
            if size < 1:
                fail("value_invalid", RequestRef(name, str(size)), minimum=1)
        if atom_encoder.atom_level_embedding_size != diffusion_encoder.atom_level_embedding_size:
            fail(
                "value_invalid",
                RequestRef(
                    "denoiser.atom_encoder.atom_level_embedding_size", str(diffusion_encoder.atom_level_embedding_size)
                ),
                model_size=atom_encoder.atom_level_embedding_size,
            )
        if bool(atom_encoder.use_atom_level_embedding) != bool(diffusion_encoder.use_atom_level_embedding):
            fail(
                "value_invalid",
                RequestRef(
                    "denoiser.atom_encoder.use_atom_level_embedding",
                    str(diffusion_encoder.use_atom_level_embedding),
                ),
                model_use_atom_level_embedding=atom_encoder.use_atom_level_embedding,
            )
        if atom_encoder.atom_level_embedding_conformers != diffusion_encoder.atom_level_embedding_conformers:
            fail(
                "value_invalid",
                RequestRef(
                    "denoiser.atom_encoder.atom_level_embedding_conformers",
                    str(diffusion_encoder.atom_level_embedding_conformers),
                ),
                model_conformers=atom_encoder.atom_level_embedding_conformers,
            )
        if atom_encoder.atom_level_embedding_conformers < 1:
            fail(
                "value_invalid",
                RequestRef(
                    "input_feature_embedder.atom_attention_encoder.atom_level_embedding_conformers",
                    str(atom_encoder.atom_level_embedding_conformers),
                ),
                minimum=1,
            )
        if self.distogram_head.num_distogram_bins != self.distogram.num_distogram_bins:
            fail(
                "value_invalid",
                RequestRef("distogram_head.num_distogram_bins", str(self.distogram_head.num_distogram_bins)),
                distogram_num_bins=self.distogram.num_distogram_bins,
            )
        expected_template_size = len(ROSETTAFOLD3_DEFAULT_DISTOGRAM_BINS) + 3
        if self.trunk.template_embedder.raw_template_size != expected_template_size:
            fail(
                "value_invalid",
                RequestRef(
                    "trunk.template_embedder.raw_template_size",
                    str(self.trunk.template_embedder.raw_template_size),
                ),
                expected=expected_template_size,
            )
        raw_msa_size = self.trunk.msa_module.msa_embedder.raw_msa_size
        if raw_msa_size not in (len(TOKENS) + 2, len(TOKENS) + 3):
            fail(
                "value_invalid",
                RequestRef("trunk.msa_module.msa_embedder.raw_msa_size", str(raw_msa_size)),
                supported=(len(TOKENS) + 2, len(TOKENS) + 3),
            )

    @property
    def atom_feature_size(self) -> int:
        r"""Width of reference, ground-truth, and atom-level conditioning features."""
        return self.atom_features.size

    @property
    def token_feature_size(self) -> int:
        r"""Width of token identity, MSA profile, and deletion mean features."""
        return 2 * len(TOKENS) + 1

    @property
    def token_embedding_size(self) -> int:
        r"""Width of atom-token aggregation followed by token identity, profile, and deletion mean."""
        return self.single_size + self.token_feature_size

    @property
    def relative_position_size(self) -> int:
        r"""Width of RF3 relative position one-hot features."""
        max_relative_residue = self.relative_position_encoding.max_relative_residue
        max_relative_chain = self.relative_position_encoding.max_relative_chain
        return 2 * (2 * max_relative_residue + 2) + (2 * max_relative_chain + 2) + 1


class RosettaFold3ProcessorConfig(Config):
    r"""
    Configure RF3 input processing.

    Attributes:
        atom_features: Reference atom feature layout.
        augment_reference_positions: Whether to randomly rotate and translate reference coordinates per component.
        max_msa_depth: Maximum number of input MSA rows including the query.
        seed: Seed used to embed missing reference conformers and sample conditioning noise.
        conditioning: Ground-truth distogram conditioning configuration.
        num_distogram_bins: Number of distogram conditioning bins (edges plus catch-all).
        chirality: Whether to featurize chiral-center dihedral gradients.
        use_atom_level_embedding: Whether the model consumes conformer atom embeddings.
        atom_level_embedding_size: Width of supplied per-conformer atom embeddings.
        atom_level_embedding_conformers: Exact number of conformer embeddings expected when supplied.
        max_atoms_per_token: Number of RF3 confidence atom slots per token (23, matching checkpoint NHEAVY).
        sigma_data: EDM data standard deviation used to convert noise levels and scales.
    """

    atom_features: RosettaFold3AtomFeaturesConfig = RosettaFold3AtomFeaturesConfig()
    augment_reference_positions: bool = True
    max_msa_depth: int = 1024
    seed: int = 1016
    conditioning: RosettaFold3ConditioningConfig = RosettaFold3ConditioningConfig()
    num_distogram_bins: int = 64
    chirality: bool = True
    use_atom_level_embedding: bool = True
    atom_level_embedding_size: int = 384
    atom_level_embedding_conformers: int = 8
    max_atoms_per_token: int = 23
    sigma_data: float = 16.0

    def validate(self) -> None:
        super().validate()
        self.atom_features.validate()
        self.conditioning.validate()
        if self.max_atoms_per_token < 1:
            fail(
                "value_invalid",
                RequestRef("max_atoms_per_token", str(self.max_atoms_per_token)),
                minimum=1,
            )
        if self.sigma_data <= 0:
            fail("value_invalid", RequestRef("sigma_data", str(self.sigma_data)), minimum=0.0)
        if self.atom_level_embedding_conformers < 1:
            fail(
                "value_invalid",
                RequestRef("atom_level_embedding_conformers", str(self.atom_level_embedding_conformers)),
                minimum=1,
            )
        if self.atom_level_embedding_size < 1:
            fail(
                "value_invalid",
                RequestRef("atom_level_embedding_size", str(self.atom_level_embedding_size)),
                minimum=1,
            )
