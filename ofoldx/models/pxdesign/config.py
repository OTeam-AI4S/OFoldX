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

r"""Configuration for PXDesign."""

from __future__ import annotations

from chanfig import Config

from ...data.molecular import ELEMENTS
from ...errors import RequestRef, fail
from ..config import DistogramConfig


class PxDesignConditionEmbeddingsConfig(Config):
    r"""
    Configure the PXDesign condition embedder.

    Attributes:
        atom_hidden_size: Width of atom single features.
        atom_pair_hidden_size: Width of atom pair features.
        token_hidden_size: Width of token condition features.
        num_atom_encoder_blocks: Number of atom encoder blocks.
        num_atom_encoder_attention_heads: Number of atom encoder attention heads.
        num_query_atoms: Query-window size for local atom attention.
        num_key_atoms: Key-window size for local atom attention.
    """

    atom_hidden_size: int = 128
    atom_pair_hidden_size: int = 16
    token_hidden_size: int = 384
    num_atom_encoder_blocks: int = 3
    num_atom_encoder_attention_heads: int = 4
    num_query_atoms: int = 32
    num_key_atoms: int = 128

    def validate(self) -> None:
        super().validate()
        if self.atom_hidden_size < 1 or self.atom_pair_hidden_size < 1 or self.token_hidden_size < 1:
            fail("value_invalid", RequestRef("token_hidden_size", str(self.token_hidden_size)), minimum=1)
        if self.num_atom_encoder_blocks < 1 or self.num_atom_encoder_attention_heads < 1:
            fail("value_invalid", RequestRef("num_atom_encoder_blocks", str(self.num_atom_encoder_blocks)), minimum=1)
        if self.num_query_atoms < 1 or self.num_key_atoms < 1:
            fail("value_invalid", RequestRef("num_query_atoms", str(self.num_query_atoms)), minimum=1)


class PxDesignTemplateDistogramConfig(DistogramConfig):
    r"""
    Configure the PXDesign template distance features.

    Attributes:
        num_distogram_bins: Number of template distance bins.
        min_distance: Lower distance-bin edge, in angstroms.
        max_distance: Upper distance-bin edge, in angstroms.
    """

    min_distance: float = 2.0
    max_distance: float = 22.0

    def validate(self) -> None:
        super().validate()
        if self.num_distogram_bins < 2:
            fail("value_invalid", RequestRef("num_distogram_bins", str(self.num_distogram_bins)), minimum=2)
        if self.max_distance <= self.min_distance:
            fail("value_invalid", RequestRef("max_distance", str(self.max_distance)), minimum=self.min_distance)


class PxDesignDenoiserConfig(Config):
    r"""
    Configure the PXDesign coordinate denoiser.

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
    num_token_encoder_blocks: int = 16
    num_token_encoder_attention_heads: int = 16
    num_atom_encoder_blocks: int = 4
    num_atom_encoder_attention_heads: int = 4
    num_atom_decoder_blocks: int = 4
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


class PxDesignSamplerConfig(Config):
    r"""
    Configure the PXDesign EDM coordinate sampler.

    Attributes:
        num_sampling_steps: Default reverse-diffusion step count.
        max_noise_level: Highest noise level in the EDM schedule, in angstroms.
        min_noise_level: Lowest non-zero noise level in the EDM schedule, in angstroms.
        rho: Exponent shaping noise-level spacing.
        churn_rate: Extra-noise fraction while ``sigma_next > min_churn_noise_level``.
        min_churn_noise_level: Lower noise threshold in angstroms for stochastic churn.
        noise_scale: Churn noise standard-deviation multiplier.
        min_step_scale: Minimum denoising-step multiplier.
        max_step_scale: Maximum denoising-step multiplier.
        step_scale_schedule: Schedule used to vary the denoising-step multiplier.
    """

    num_sampling_steps: int = 400
    max_noise_level: float = 160.0
    min_noise_level: float = 4e-4
    rho: float = 7.0
    churn_rate: float = 1.0
    min_churn_noise_level: float = 0.01
    noise_scale: float = 1.003
    min_step_scale: float = 1.0
    max_step_scale: float = 2.5
    step_scale_schedule: str = "piecewise_65"

    def validate(self) -> None:
        super().validate()
        if self.num_sampling_steps < 1:
            fail("value_invalid", RequestRef("num_sampling_steps", str(self.num_sampling_steps)), minimum=1)
        if self.min_noise_level <= 0.0 or self.max_noise_level <= self.min_noise_level:
            fail(
                "value_invalid", RequestRef("max_noise_level", str(self.max_noise_level)), minimum=self.min_noise_level
            )
        if self.rho <= 0.0 or self.noise_scale <= 0.0:
            fail("value_invalid", RequestRef("rho", str(self.rho)), minimum=0.0)
        if self.churn_rate < 0.0:
            fail("value_invalid", RequestRef("churn_rate", str(self.churn_rate)), minimum=0.0)
        if self.min_step_scale <= 0.0 or self.max_step_scale < self.min_step_scale:
            fail("value_invalid", RequestRef("max_step_scale", str(self.max_step_scale)), minimum=self.min_step_scale)
        if self.step_scale_schedule not in (
            "const",
            "linear",
            "poly",
            "cos",
            "piecewise",
            "piecewise_65",
            "piecewise_70",
        ):
            fail("value_invalid", RequestRef("step_scale_schedule", str(self.step_scale_schedule)))


class PxDesignAtomFeaturesConfig(Config):
    r"""
    Configure the reference atom feature layout.

    Attributes:
        element_vocab_size: Number of element categories, including a final unavailable-element category.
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


class PxDesignConfig(Config):
    r"""
    Configure the [`PxDesignModel`][ofoldx.models.pxdesign.PxDesignModel] graph.

    Attributes:
        single_size: Width of the token representation.
        pair_size: Width of the pair representation.
        token_feature_size: Width of projected token condition features.
        max_relative_residue: Largest unclipped residue or token offset.
        max_relative_chain: Largest unclipped symmetry-copy offset.
        num_distogram_bins: Number of template distance bins.
        atom_features: Reference atom feature layout.
        condition_embeddings: Design-condition embedding configuration.
        denoiser: Coordinate denoiser configuration.
        sampler: EDM coordinate sampler configuration.

    Examples:
        >>> from ofoldx.models.pxdesign import PxDesignConfig
        >>> config = PxDesignConfig()
        >>> config.single_size
        384
    """

    single_size: int = 384
    pair_size: int = 128
    token_feature_size: int = 449
    max_relative_residue: int = 32
    max_relative_chain: int = 2
    num_distogram_bins: int = PxDesignTemplateDistogramConfig.num_distogram_bins
    atom_features: PxDesignAtomFeaturesConfig = PxDesignAtomFeaturesConfig()
    condition_embeddings: PxDesignConditionEmbeddingsConfig = PxDesignConditionEmbeddingsConfig()
    denoiser: PxDesignDenoiserConfig = PxDesignDenoiserConfig()
    sampler: PxDesignSamplerConfig = PxDesignSamplerConfig()

    @property
    def atom_feature_size(self) -> int:
        r"""Width of reference atom features."""
        return self.atom_features.size

    @property
    def relative_position_size(self) -> int:
        r"""Width of the residue, token, entity, and chain position features."""
        return 4 * self.max_relative_residue + 2 * self.max_relative_chain + 7

    def validate(self) -> None:
        super().validate()
        self.atom_features.validate()
        self.condition_embeddings.validate()
        self.denoiser.validate()
        self.sampler.validate()
        if self.single_size < 1 or self.pair_size < 1 or self.token_feature_size < 1:
            fail("value_invalid", RequestRef("single_size", str(self.single_size)), minimum=1)
        if self.max_relative_residue < 0 or self.max_relative_chain < 0:
            fail("value_invalid", RequestRef("max_relative_residue", str(self.max_relative_residue)), minimum=0)
        if self.num_distogram_bins < 2:
            fail("value_invalid", RequestRef("num_distogram_bins", str(self.num_distogram_bins)), minimum=2)


class PxDesignProcessorConfig(Config):
    r"""
    Configure PXDesign input processing.

    Attributes:
        atom_features: Reference atom feature layout.
        template_distogram: Distance bins used for template features.
        seed: Seed used to embed missing reference conformers.
    """

    atom_features: PxDesignAtomFeaturesConfig = PxDesignAtomFeaturesConfig()
    template_distogram: PxDesignTemplateDistogramConfig = PxDesignTemplateDistogramConfig()
    seed: int = 1016

    def validate(self) -> None:
        super().validate()
        self.atom_features.validate()
        self.template_distogram.validate()
