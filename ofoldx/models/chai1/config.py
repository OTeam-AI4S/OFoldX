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

r"""Configuration for Chai-1."""

from __future__ import annotations

import torch
from chanfig import Config

from ...data.tokenization import TOKENS
from ...errors import RequestRef, fail
from ...functions.atom.window import check_window_sizes
from ..config import DenoiserConfig, DistogramConfig, EsmEncoderConfig, InputEmbeddingsConfig, SamplerConfig
from ..layout import DENSE_ATOM_SLOTS

#: Non-token input channels of the token feature projection: chain crop (1), distillation (2), deletion mean (1),
#: missing-chain contact (1), B-factor (3), and pLDDT (4).
TOKEN_INPUT_OTHER_DIM = 12
#: Non-token input channels of the MSA feature projection: paired (1), data source (6), deletion value (1), and
#: has-deletion (1).
MSA_INPUT_OTHER_DIM = 9
#: Default ESM embedding channel width of the model.
DEFAULT_ESM_DIM = 2560
#: Number of released Fourier noise-feature channels.
CHAI1_FOURIER_EMBEDDING_SIZE = 256
#: Maximum number of dense confidence atom slots shared by standard residues.
DENSE_ATOM_SLOT_COUNT = max(max(entry.values()) for entry in DENSE_ATOM_SLOTS.values()) + 1
#: Number of canonical pLDDT atom rows per token in the Chai-1 confidence head.
CHAI1_PLDDT_ATOM_TYPE_COUNT = 37
#: Released atom projection element vocabulary including its mask class.
CHAI1_ELEMENT_VOCAB_SIZE = 130


def _check_positive_int(name: str, value: object, minimum: int = 1) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        fail("value_invalid", RequestRef(name, str(value)), minimum=minimum)


def _check_nonnegative_int(name: str, value: object) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        fail("value_invalid", RequestRef(name, str(value)), minimum=0)


def _check_divisible(name: str, value: int, divisor: int) -> None:
    if divisor <= 0 or value % divisor != 0:
        fail("value_invalid", RequestRef(name, str(value)), divisor=divisor)


def _check_edges(name: str, edges: object) -> None:
    if not isinstance(edges, (tuple, list)) or len(edges) < 1:
        fail("value_invalid", RequestRef(name, str(edges)), minimum=1)
    try:
        values = tuple(float(edge) for edge in edges)
    except (TypeError, ValueError):
        fail("value_invalid", RequestRef(name, str(edges)), expected="number sequence")
    if any(left >= right for left, right in zip(values, values[1:])):
        fail("value_invalid", RequestRef(name, str(values)), invariant="increasing")


class Chai1TemplateDistogramConfig(DistogramConfig):
    r"""
    Configure the template distance-bin encoding.

    The released template embedder discretises pseudo-beta distances against 37 thresholds from
    ``linspace(3.25, 50.75, 38)[1:]`` and appends a same-chain mask class, giving 39 channels.
    """

    num_distogram_bins: int = 39
    min_distance: float = 3.25
    max_distance: float = 50.75

    @property
    def thresholds(self) -> tuple[float, ...]:
        r"""The 37 distance thresholds separating the released template classes."""
        values = torch.linspace(
            self.min_distance,
            self.max_distance,
            max(self.num_distogram_bins - 1, 1),
        )
        return tuple(float(v) for v in values[1:])

    @property
    def num_classes(self) -> int:
        r"""Number of template distogram channels including the same-chain mask class."""
        return self.num_distogram_bins

    def validate(self) -> None:
        super().validate()
        _check_positive_int("template_distogram.num_distogram_bins", self.num_distogram_bins, minimum=2)
        if self.min_distance <= 0 or self.max_distance <= self.min_distance:
            fail(
                "value_invalid",
                RequestRef("template_distogram", f"{self.min_distance}..{self.max_distance}"),
                invariant="increasing_distance_range",
            )


class Chai1AtomFeaturesConfig(Config):
    r"""
    Configure the reference atom feature layout.

    The released feature projection one-hot encodes four atom-name characters over 64 character
    classes plus a mask class (65 channels per character) and atomic numbers over 129 element classes
    plus an element mask class (130 channels). The default values reproduce that 395-wide reference
    layout.

    Attributes:
        element_vocab_size: Number of element categories including the mask class. A value below the
            released mask layout is rejected; larger values are zero-padded by conversion.
        atom_name_vocab_size: Number of character categories excluding the mask class.
    """

    element_vocab_size: int = CHAI1_ELEMENT_VOCAB_SIZE
    atom_name_vocab_size: int = 64

    @property
    def atom_name_classes(self) -> int:
        r"""Number of released atom-name character one-hot classes including the mask class."""
        return self.atom_name_vocab_size + 1

    @property
    def atom_name_feature_size(self) -> int:
        r"""Width of the four-character atom-name one-hot block."""
        return 4 * self.atom_name_classes

    @property
    def size(self) -> int:
        r"""Width of atom name, charge, element, mask, and reference-position channels."""
        return self.atom_name_feature_size + 1 + self.element_vocab_size + 1 + 3

    def validate(self) -> None:
        super().validate()
        if self.element_vocab_size < CHAI1_ELEMENT_VOCAB_SIZE:
            fail(
                "value_invalid",
                RequestRef("element_vocab_size", str(self.element_vocab_size)),
                minimum=CHAI1_ELEMENT_VOCAB_SIZE,
            )
        if self.atom_name_vocab_size < 64:
            fail(
                "value_invalid",
                RequestRef("atom_name_vocab_size", str(self.atom_name_vocab_size)),
                minimum=64,
            )


class Chai1TemplateConfig(Config):
    r"""
    Configure the Chai-1 template embedder.

    Attributes:
        hidden_size: Width of the internal template pair channel.
        num_blocks: Number of template pairformer blocks.
        num_distogram_bins: Number of released template distogram channels including the mask class.
        num_classes: Number of template residue-type classes.
        residue_embedding_size: Width of the template residue-type embedding.
        triangle_multiplication_hidden_size: Hidden width of template triangle multiplication.
        triangle_attention_head_size: Per-head width of template triangle attention.
        num_triangle_attention_heads: Number of template triangle-attention heads per direction.
        expansion: Feed-forward expansion factor of the template pair transition.
        eps: Layer-normalization epsilon.
    """

    hidden_size: int = 64
    num_blocks: int = 2
    num_distogram_bins: int = 39
    num_classes: int = len(TOKENS)
    residue_embedding_size: int = 32
    triangle_multiplication_hidden_size: int = 64
    triangle_attention_head_size: int = 32
    num_triangle_attention_heads: int = 4
    expansion: int = 2
    eps: float = 1e-5

    def validate(self) -> None:
        super().validate()
        for name in (
            "hidden_size",
            "num_distogram_bins",
            "num_classes",
            "residue_embedding_size",
            "triangle_multiplication_hidden_size",
            "triangle_attention_head_size",
            "num_triangle_attention_heads",
            "expansion",
        ):
            _check_positive_int(f"template.{name}", getattr(self, name))
        _check_nonnegative_int("template.num_blocks", self.num_blocks)
        if self.num_classes < len(TOKENS):
            fail(
                "value_invalid",
                RequestRef("template.num_classes", str(self.num_classes)),
                minimum=len(TOKENS),
            )
        if self.eps <= 0:
            fail("value_invalid", RequestRef("template.eps", str(self.eps)), minimum=0.0)


class Chai1TrunkConfig(Config):
    r"""
    Configure the Chai-1 MSA and Pairformer trunk.

    Attributes:
        num_pairformer_blocks: Number of Pairformer blocks in the trunk.
        num_pair_attention_heads: Number of heads in pair-biased single attention.
        trunk_triangle_multiplication_hidden_size: Hidden width of Pairformer triangle multiplication.
        trunk_triangle_attention_head_size: Per-head width of trunk triangle attention.
        num_trunk_triangle_attention_heads: Number of trunk triangle-attention heads per direction.
        trunk_expansion: Feed-forward expansion factor inside Pairformer blocks.
        trunk_pair_dropout: Structured pair-dropout probability in the trunk.
        checkpoint_group_size: Number of Pairformer blocks grouped per activation checkpoint.
        msa_size: Width of the projected MSA representation.
        num_msa_stages: Number of MSA stages, including the final pair-only update.
        msa_outer_product_hidden_size: Output width of the released head-triple outer-product mean.
        num_msa_attention_heads: Number of MSA pair-weighted-averaging heads.
        msa_attention_head_size: Per-head value width in MSA pair-weighted averaging.
        msa_triangle_multiplication_hidden_size: Hidden width of MSA-path triangle multiplication.
        msa_triangle_attention_head_size: Per-head width of MSA-path triangle attention.
        num_msa_triangle_attention_heads: Number of MSA-path triangle-attention heads per direction.
        msa_expansion: Feed-forward expansion factor inside the MSA stack.
        msa_dropout: Structured MSA row-dropout probability in the MSA stack.
        msa_pair_dropout: Structured pair-dropout probability inside the MSA stack.
        outer_product_eps: Normalization epsilon of the MSA outer-product output layer.
        eps: Normalization epsilon.
    """

    num_pairformer_blocks: int = 48
    num_pair_attention_heads: int = 16
    trunk_triangle_multiplication_hidden_size: int = 256
    trunk_triangle_attention_head_size: int = 64
    num_trunk_triangle_attention_heads: int = 4
    trunk_expansion: int = 2
    trunk_pair_dropout: float = 0.0
    checkpoint_group_size: int = 1
    msa_size: int = 64
    num_msa_stages: int = 4
    msa_outer_product_hidden_size: int = 512
    num_msa_attention_heads: int = 8
    msa_attention_head_size: int = 32
    msa_triangle_multiplication_hidden_size: int = 256
    msa_triangle_attention_head_size: int = 64
    num_msa_triangle_attention_heads: int = 4
    msa_expansion: int = 4
    msa_dropout: float = 0.0
    msa_pair_dropout: float = 0.0
    outer_product_eps: float = 0.1
    eps: float = 1e-5

    def validate(self) -> None:
        super().validate()
        for name in (
            "num_pairformer_blocks",
            "num_pair_attention_heads",
            "trunk_triangle_multiplication_hidden_size",
            "trunk_triangle_attention_head_size",
            "num_trunk_triangle_attention_heads",
            "trunk_expansion",
            "checkpoint_group_size",
            "msa_size",
            "num_msa_stages",
            "msa_outer_product_hidden_size",
            "num_msa_attention_heads",
            "msa_attention_head_size",
            "msa_triangle_multiplication_hidden_size",
            "msa_triangle_attention_head_size",
            "num_msa_triangle_attention_heads",
            "msa_expansion",
        ):
            _check_positive_int(f"trunk.{name}", getattr(self, name))
        if self.msa_outer_product_hidden_size != self.num_msa_attention_heads**3:
            fail(
                "value_invalid",
                RequestRef("trunk.msa_outer_product_hidden_size", str(self.msa_outer_product_hidden_size)),
                expected=self.num_msa_attention_heads**3,
            )
        if self.msa_size % 2 != 0:
            fail("value_invalid", RequestRef("trunk.msa_size", str(self.msa_size)), invariant="even")
        for name in ("trunk_pair_dropout", "msa_dropout", "msa_pair_dropout"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or value < 0 or value >= 1:
                fail("value_invalid", RequestRef(f"trunk.{name}", str(value)), expected="probability")
        if self.eps <= 0:
            fail("value_invalid", RequestRef("trunk.eps", str(self.eps)), minimum=0.0)
        if self.outer_product_eps <= 0:
            fail("value_invalid", RequestRef("trunk.outer_product_eps", str(self.outer_product_eps)), minimum=0.0)


class Chai1ConfidenceConfig(Config):
    r"""
    Configure the Chai-1 confidence head.

    Attributes:
        num_plddt_bins: Number of pLDDT bins.
        num_pae_bins: Number of predicted-aligned-error bins.
        num_pde_bins: Number of predicted-distance-error bins.
        num_atom_distance_bins: Number of representative-atom distance categories.
        distance_bin_start: First representative-atom distance bin center in angstroms.
        distance_bin_end: Last representative-atom distance bin center in angstroms.
        num_plddt_atom_types: Number of canonical per-token pLDDT atom rows; defaults to 37 and may be padded upward.
        max_atoms_per_token: Canonical maximum number of atom rows per token.
        num_pairformer_blocks: Number of confidence pairformer blocks.
        num_pair_attention_heads: Number of single-attention heads in confidence blocks.
        pair_attention_head_size: Per-head width of confidence single attention.
        num_triangle_attention_heads: Number of confidence triangle-attention heads.
        triangle_multiplication_hidden_size: Hidden width of confidence triangle multiplication.
        triangle_attention_head_size: Per-head width of confidence triangle attention.
        expansion: Feed-forward expansion factor.
        pair_dropout: Structured pair-dropout probability in confidence blocks.
        checkpoint_group_size: Number of confidence blocks grouped per activation checkpoint.
        single_max_abs: Optional clamp on the single representation before scoring.
        eps: Normalization epsilon.
    """

    num_plddt_bins: int = 50
    num_pae_bins: int = 64
    num_pde_bins: int = 64
    num_atom_distance_bins: int = 16
    distance_bin_start: float = 3.375
    distance_bin_end: float = 21.375
    num_plddt_atom_types: int = CHAI1_PLDDT_ATOM_TYPE_COUNT
    max_atoms_per_token: int = CHAI1_PLDDT_ATOM_TYPE_COUNT
    num_pairformer_blocks: int = 4
    num_pair_attention_heads: int = 16
    pair_attention_head_size: int = 24
    num_triangle_attention_heads: int = 4
    triangle_multiplication_hidden_size: int = 256
    triangle_attention_head_size: int = 64
    expansion: int = 2
    pair_dropout: float = 0.0
    checkpoint_group_size: int = 1
    single_max_abs: float | None = None
    eps: float = 1e-5

    def validate(self) -> None:
        super().validate()
        for name in (
            "num_plddt_bins",
            "num_pae_bins",
            "num_pde_bins",
            "num_atom_distance_bins",
            "max_atoms_per_token",
            "num_pairformer_blocks",
            "num_pair_attention_heads",
            "pair_attention_head_size",
            "num_triangle_attention_heads",
            "triangle_multiplication_hidden_size",
            "triangle_attention_head_size",
            "expansion",
            "checkpoint_group_size",
        ):
            _check_positive_int(f"confidence.{name}", getattr(self, name))
        _check_nonnegative_int("confidence.num_pairformer_blocks", self.num_pairformer_blocks)
        if self.num_plddt_atom_types < CHAI1_PLDDT_ATOM_TYPE_COUNT:
            fail(
                "value_invalid",
                RequestRef("confidence.num_plddt_atom_types", str(self.num_plddt_atom_types)),
                minimum=CHAI1_PLDDT_ATOM_TYPE_COUNT,
            )
        if self.max_atoms_per_token < self.num_plddt_atom_types:
            fail(
                "value_invalid",
                RequestRef("confidence.max_atoms_per_token", str(self.max_atoms_per_token)),
                minimum=self.num_plddt_atom_types,
            )
        if self.num_atom_distance_bins < 2:
            fail(
                "value_invalid",
                RequestRef("confidence.num_atom_distance_bins", str(self.num_atom_distance_bins)),
                minimum=2,
            )
        if self.distance_bin_start >= self.distance_bin_end or self.distance_bin_start < 0:
            fail(
                "value_invalid",
                RequestRef(
                    "confidence.distance_bin",
                    f"{self.distance_bin_start}..{self.distance_bin_end}",
                ),
                invariant="increasing_distance_range",
            )
        if not isinstance(self.pair_dropout, (int, float)) or self.pair_dropout < 0 or self.pair_dropout >= 1:
            fail("value_invalid", RequestRef("confidence.pair_dropout", str(self.pair_dropout)), expected="probability")
        if self.single_max_abs is not None and self.single_max_abs <= 0:
            fail("value_invalid", RequestRef("confidence.single_max_abs", str(self.single_max_abs)), minimum=0.0)
        if self.eps <= 0:
            fail("value_invalid", RequestRef("confidence.eps", str(self.eps)), minimum=0.0)


class Chai1EsmConfig(EsmEncoderConfig):
    r"""
    Configure the frozen MultiMolecule ESM-2 encoder for Chai-1.
    """


class Chai1Config(Config):
    r"""
    Configure the [`Chai1Model`][ofoldx.models.chai1.Chai1Model] graph.

    Attributes:
        single_size: Width of the token representation.
        pair_size: Width of the pair representation.
        max_relative_residue: Largest unclipped residue or token offset.
        max_relative_chain: Largest unclipped symmetry-copy offset.
        num_recycles: Number of trunk passes, including the initial pass.
        atom_features: Reference atom feature layout.
        input_embeddings: Atom-to-token input embedding configuration.
        template: Template embedder configuration.
        trunk: Pairformer and MSA trunk configuration.
        denoiser: Coordinate denoiser configuration.
        sampler: Reverse-diffusion sampler configuration.
        confidence: Confidence head configuration.
        esm: Frozen ESM-2 encoder configuration for checkpoints with protein language-model weights.
        esm_embedding_size: Width of the frozen ESM embedding channel.
        restraint_radii: Number of radial restraint basis centers.
        token_distance_restraint_width: Gaussian width of token distance restraints in angstroms.
        token_distance_restraint_min: First token distance restraint center in angstroms.
        token_distance_restraint_max: Last token distance restraint center in angstroms.
        pocket_restraint_width: Gaussian width of pocket restraints in angstroms.
        pocket_restraint_min: First pocket restraint center in angstroms.
        pocket_restraint_max: Last pocket restraint center in angstroms.
        atom_pair_distance_bin_edges: Edges for blocked atom-pair distance classes.

    Examples:
        >>> from ofoldx.models.chai1 import Chai1Config
        >>> config = Chai1Config(num_recycles=2)
        >>> config.num_recycles
        2
    """

    single_size: int = 384
    pair_size: int = 256
    max_relative_residue: int = 32
    max_relative_chain: int = 2
    num_recycles: int = 3
    atom_features: Chai1AtomFeaturesConfig = Chai1AtomFeaturesConfig()
    input_embeddings: InputEmbeddingsConfig = InputEmbeddingsConfig()
    template: Chai1TemplateConfig = Chai1TemplateConfig()
    trunk: Chai1TrunkConfig = Chai1TrunkConfig()
    denoiser: DenoiserConfig = DenoiserConfig(
        sigma_data=16.0,
        atom_hidden_size=128,
        atom_pair_hidden_size=16,
        token_hidden_size=768,
        num_token_encoder_blocks=16,
        num_token_encoder_attention_heads=16,
        num_atom_encoder_blocks=3,
        num_atom_encoder_attention_heads=4,
        num_atom_decoder_blocks=3,
        num_atom_decoder_attention_heads=4,
        num_query_atoms=32,
        num_key_atoms=128,
    )
    sampler: SamplerConfig = SamplerConfig(
        solver="heun",
        num_sampling_steps=199,
        churn_rate=80.0,
        min_churn_noise_level=4e-4,
        noise_scale=1.003,
        step_scale=1.0,
        max_noise_level=80.0,
        min_noise_level=4e-4,
        rho=7.0,
    )
    confidence: Chai1ConfidenceConfig = Chai1ConfidenceConfig()
    esm: Chai1EsmConfig | None = None
    esm_embedding_size: int = DEFAULT_ESM_DIM
    restraint_radii: int = 6
    token_distance_restraint_width: float = 4.8
    token_distance_restraint_min: float = 6.0
    token_distance_restraint_max: float = 30.0
    pocket_restraint_width: float = 2.8
    pocket_restraint_min: float = 6.0
    pocket_restraint_max: float = 20.0
    atom_pair_distance_bin_edges: tuple[float, ...] = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 12.0, 16.0)

    @property
    def template_distogram(self) -> Chai1TemplateDistogramConfig:
        r"""Template distance-bin encoding shared by preparation and postprocessing."""
        return Chai1TemplateDistogramConfig(num_distogram_bins=self.template.num_distogram_bins)

    @property
    def atom_feature_size(self) -> int:
        r"""Width of reference atom features."""
        return self.atom_features.size

    @property
    def num_atom_pair_distance_bins(self) -> int:
        r"""Number of blocked atom-pair distance classes including the mask class."""
        return len(self.atom_pair_distance_bin_edges) + 2

    @property
    def atom_pair_input_size(self) -> int:
        r"""Width of raw blocked atom-pair features: distance classes plus two distance features."""
        return self.num_atom_pair_distance_bins + 2

    @property
    def token_input_size(self) -> int:
        r"""Width of the raw token feature vector."""
        return 2 * len(TOKENS) + TOKEN_INPUT_OTHER_DIM + self.esm_embedding_size

    @property
    def token_pair_input_size(self) -> int:
        r"""Width of the raw token-pair feature vector."""
        return 6 + 6 + 3 + 67 + 67 + 2 * (self.restraint_radii + 1)

    @property
    def msa_input_size(self) -> int:
        r"""Width of the raw MSA feature vector."""
        return len(TOKENS) + MSA_INPUT_OTHER_DIM

    @property
    def template_input_size(self) -> int:
        r"""Width of the raw template feature vector."""
        return self.template.num_distogram_bins + 2 + self.template.residue_embedding_size + 3

    def validate(self) -> None:
        super().validate()
        self.atom_features.validate()
        self.template.validate()
        self.trunk.validate()
        self.confidence.validate()
        if self.esm is not None and self.esm.hidden_size != self.esm_embedding_size:
            fail(
                "value_invalid",
                RequestRef("esm.hidden_size", str(self.esm.hidden_size)),
                expected=self.esm_embedding_size,
            )
        for name in ("single_size", "pair_size", "max_relative_residue", "max_relative_chain", "num_recycles"):
            _check_positive_int(name, getattr(self, name))
        for name in ("esm_embedding_size", "restraint_radii"):
            _check_positive_int(name, getattr(self, name))
        _check_edges("atom_pair_distance_bin_edges", self.atom_pair_distance_bin_edges)
        for prefix, width, low, high in (
            (
                "token_distance_restraint",
                self.token_distance_restraint_width,
                self.token_distance_restraint_min,
                self.token_distance_restraint_max,
            ),
            (
                "pocket_restraint",
                self.pocket_restraint_width,
                self.pocket_restraint_min,
                self.pocket_restraint_max,
            ),
        ):
            if width <= 0 or low < 0 or high <= low:
                fail(
                    "value_invalid", RequestRef(prefix, f"{low}..{high}"), invariant="positive_increasing_radius_range"
                )
        feature = self.input_embeddings
        denoiser = self.denoiser
        trunk = self.trunk
        for name in (
            "atom_hidden_size",
            "atom_pair_hidden_size",
            "num_atom_encoder_blocks",
            "num_atom_encoder_attention_heads",
            "num_query_atoms",
            "num_key_atoms",
        ):
            _check_positive_int(f"input_embeddings.{name}", getattr(feature, name))
        if feature.num_key_atoms < feature.num_query_atoms:
            fail(
                "value_invalid",
                RequestRef("input_embeddings.num_key_atoms", str(feature.num_key_atoms)),
                minimum=feature.num_query_atoms,
            )
        _check_divisible(
            "input_embeddings.atom_hidden_size",
            feature.atom_hidden_size,
            feature.num_atom_encoder_attention_heads,
        )
        if feature.num_query_atoms != denoiser.num_query_atoms or feature.num_key_atoms != denoiser.num_key_atoms:
            fail(
                "value_invalid",
                RequestRef(
                    "input_embeddings.window",
                    f"{feature.num_query_atoms}/{feature.num_key_atoms}",
                ),
                denoiser=f"{denoiser.num_query_atoms}/{denoiser.num_key_atoms}",
            )
        if feature.atom_hidden_size != denoiser.atom_hidden_size:
            fail(
                "value_invalid",
                RequestRef("input_embeddings.atom_hidden_size", str(feature.atom_hidden_size)),
                denoiser=denoiser.atom_hidden_size,
            )
        if feature.atom_pair_hidden_size != denoiser.atom_pair_hidden_size:
            fail(
                "value_invalid",
                RequestRef("input_embeddings.atom_pair_hidden_size", str(feature.atom_pair_hidden_size)),
                denoiser=denoiser.atom_pair_hidden_size,
            )
        if self.template.hidden_size != self.pair_size // 4:
            fail(
                "value_invalid",
                RequestRef("template.hidden_size", str(self.template.hidden_size)),
                pair_size=self.pair_size // 4,
            )
        if denoiser.token_hidden_size != 2 * self.single_size:
            fail(
                "value_invalid",
                RequestRef("denoiser.token_hidden_size", str(denoiser.token_hidden_size)),
                expected=2 * self.single_size,
            )
        if trunk.msa_attention_head_size != trunk.msa_size // 2:
            fail(
                "value_invalid",
                RequestRef("trunk.msa_attention_head_size", str(trunk.msa_attention_head_size)),
                expected=trunk.msa_size // 2,
            )
        if trunk.trunk_triangle_attention_head_size * trunk.num_trunk_triangle_attention_heads != self.pair_size:
            fail(
                "value_invalid",
                RequestRef("trunk.trunk_triangle_attention_head_size", str(trunk.trunk_triangle_attention_head_size)),
                expected=self.pair_size // trunk.num_trunk_triangle_attention_heads,
            )
        if trunk.msa_triangle_attention_head_size * trunk.num_msa_triangle_attention_heads != self.pair_size:
            fail(
                "value_invalid",
                RequestRef("trunk.msa_triangle_attention_head_size", str(trunk.msa_triangle_attention_head_size)),
                expected=self.pair_size // trunk.num_msa_triangle_attention_heads,
            )
        if (
            self.template.triangle_attention_head_size * self.template.num_triangle_attention_heads
            != 2 * self.template.hidden_size
        ):
            fail(
                "value_invalid",
                RequestRef("template.triangle_attention_head_size", str(self.template.triangle_attention_head_size)),
                expected=(2 * self.template.hidden_size) // self.template.num_triangle_attention_heads,
            )
        if (
            self.confidence.pair_attention_head_size * self.confidence.num_pair_attention_heads != self.single_size
            or self.confidence.triangle_attention_head_size * self.confidence.num_triangle_attention_heads
            != self.pair_size
        ):
            fail("value_invalid", RequestRef("confidence", "attention_heads"), invariant="match_single_pair_widths")
        for name in (
            "num_token_encoder_blocks",
            "num_token_encoder_attention_heads",
            "num_atom_encoder_blocks",
            "num_atom_encoder_attention_heads",
            "num_atom_decoder_blocks",
            "num_atom_decoder_attention_heads",
            "num_query_atoms",
            "num_key_atoms",
        ):
            _check_positive_int(f"denoiser.{name}", getattr(denoiser, name))
        _check_divisible(
            "denoiser.token_hidden_size", denoiser.token_hidden_size, denoiser.num_token_encoder_attention_heads
        )
        _check_divisible(
            "denoiser.atom_hidden_size", denoiser.atom_hidden_size, denoiser.num_atom_encoder_attention_heads
        )
        _check_divisible(
            "denoiser.atom_hidden_size", denoiser.atom_hidden_size, denoiser.num_atom_decoder_attention_heads
        )
        if denoiser.num_key_atoms < denoiser.num_query_atoms:
            fail(
                "value_invalid",
                RequestRef("denoiser.num_key_atoms", str(denoiser.num_key_atoms)),
                minimum=denoiser.num_query_atoms,
            )
        if (
            denoiser.sigma_data <= 0
            or self.sampler.max_noise_level <= 0
            or self.sampler.min_noise_level <= 0
            or self.sampler.min_noise_level >= self.sampler.max_noise_level
            or self.sampler.rho <= 0
            or self.sampler.churn_rate < 0
            or self.sampler.min_churn_noise_level <= 0
            or self.sampler.noise_scale <= 0
            or self.sampler.step_scale <= 0
        ):
            fail("value_invalid", RequestRef("sampler", "schedule"), invariant="positive_noise_schedule")
        if self.sampler.solver not in {"euler", "heun"}:
            fail("value_invalid", RequestRef("sampler.solver", str(self.sampler.solver)), options=("euler", "heun"))


class Chai1ProcessorConfig(Config):
    r"""
    Configure Chai-1 input processing.

    Attributes:
        atom_features: Reference atom feature layout.
        augment_reference_positions: Whether to randomly rotate and translate nonstandard reference conformers.
        max_msa_depth: Maximum number of MSA rows including the query.
        single_sequence: Whether to ignore supplied MSA and fold the query alone.
        max_templates: Number of template slots; zero disables templates.
        max_tokens: Maximum number of tokens accepted by the processor.
        seed: Seed used to embed missing reference conformers.
        max_atoms_per_token: Maximum dense atom slots checked per token.
        esm_embedding_size: Width of the ESM embedding channel.
        template_distogram: Template distance-bin encoding. ``None`` disables template preparation.
        num_query_atoms: Number of query atoms per local window.
        num_key_atoms: Number of key atoms per local window.
        atom_pair_distance_bin_edges: Edge distances for blocked atom-pair distance classes.
    """

    atom_features: Chai1AtomFeaturesConfig = Chai1AtomFeaturesConfig()
    augment_reference_positions: bool = True
    max_msa_depth: int = 16384
    single_sequence: bool = False
    max_templates: int = 4
    max_tokens: int = 768
    seed: int = 1016
    max_atoms_per_token: int = DENSE_ATOM_SLOT_COUNT
    esm_embedding_size: int = DEFAULT_ESM_DIM
    template_distogram: Chai1TemplateDistogramConfig | None = Chai1TemplateDistogramConfig()
    num_query_atoms: int = InputEmbeddingsConfig.num_query_atoms
    num_key_atoms: int = InputEmbeddingsConfig.num_key_atoms
    atom_pair_distance_bin_edges: tuple[float, ...] = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 12.0, 16.0)

    def validate(self) -> None:
        super().validate()
        self.atom_features.validate()
        if self.template_distogram is not None:
            self.template_distogram.validate()
        if not isinstance(self.single_sequence, bool):
            fail("value_invalid", RequestRef("single_sequence", str(self.single_sequence)), expected="bool")
        if not isinstance(self.augment_reference_positions, bool):
            fail(
                "value_invalid",
                RequestRef("augment_reference_positions", str(self.augment_reference_positions)),
                expected="bool",
            )
        if not isinstance(self.seed, int) or isinstance(self.seed, bool) or self.seed < 0:
            fail("value_invalid", RequestRef("seed", str(self.seed)), expected="nonnegative int")
        _check_edges("atom_pair_distance_bin_edges", self.atom_pair_distance_bin_edges)
        _check_nonnegative_int("max_templates", self.max_templates)
        check_window_sizes(self.num_query_atoms, self.num_key_atoms)
        for name in ("max_msa_depth", "max_tokens", "max_atoms_per_token", "esm_embedding_size"):
            _check_positive_int(name, getattr(self, name))
