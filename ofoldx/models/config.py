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

r"""Shared configuration blocks for diffusion structure models."""

from __future__ import annotations

from chanfig import Config

from ..errors import RequestRef, fail


def check_positive_int(name: str, value: int) -> None:
    r"""Require a positive count or dimension."""
    if value < 1:
        fail("value_invalid", RequestRef(name, str(value)), minimum=1)


def check_nonnegative_int(name: str, value: int) -> None:
    r"""Allow zero for an optional count or offset."""
    if value < 0:
        fail("value_invalid", RequestRef(name, str(value)), minimum=0)


def check_positive_float(name: str, value: float) -> None:
    r"""Require a positive scale."""
    if not (value > 0):
        fail("value_invalid", RequestRef(name, str(value)))


def check_dropout(name: str, value: float) -> None:
    r"""Require a dropout probability in ``[0, 1)``."""
    if not (0.0 <= value < 1.0):
        fail("value_invalid", RequestRef(name, str(value)))


def check_divisible(name: str, size: int, divisor_name: str, divisor: int) -> None:
    r"""Require an integral split across a positive number of groups."""
    check_positive_int(divisor_name, divisor)
    if size % divisor != 0:
        fail("value_invalid", RequestRef(name, str(size)), **{divisor_name: divisor})


class EsmEncoderConfig(Config):
    r"""
    Configure a frozen MultiMolecule ESM-2 encoder.

    Attributes:
        hidden_size: Width of the ESM hidden representation.
        num_layers: Number of ESM transformer layers.
        num_attention_heads: Number of ESM attention heads.
        intermediate_size: Width of the ESM feed-forward hidden layer.
        max_position_embeddings: Maximum supported ESM sequence length.
        rope_theta: Rotary-position-embedding frequency base.
        layer_norm_eps: Layer-norm epsilon.
        hidden_dropout: Dropout probability on hidden states.
        attention_dropout: Dropout probability in attention weights.
        token_dropout: Whether to apply ESM token dropout during training.
    """

    hidden_size: int = 2560
    num_layers: int = 36
    num_attention_heads: int = 40
    intermediate_size: int = 10240
    max_position_embeddings: int = 1026
    rope_theta: float = 10000.0
    layer_norm_eps: float = 1e-5
    hidden_dropout: float = 0.0
    attention_dropout: float = 0.0
    token_dropout: bool = True

    def validate(self) -> None:
        super().validate()
        check_positive_int("hidden_size", self.hidden_size)
        check_positive_int("num_layers", self.num_layers)
        check_positive_int("num_attention_heads", self.num_attention_heads)
        check_positive_int("intermediate_size", self.intermediate_size)
        check_positive_int("max_position_embeddings", self.max_position_embeddings)
        check_positive_float("rope_theta", self.rope_theta)
        check_positive_float("layer_norm_eps", self.layer_norm_eps)
        check_dropout("hidden_dropout", self.hidden_dropout)
        check_dropout("attention_dropout", self.attention_dropout)
        check_divisible(
            "hidden_size",
            self.hidden_size,
            "num_attention_heads",
            self.num_attention_heads,
        )


class DistogramConfig(Config):
    r"""Configure a binned inter-token distance head."""

    num_distogram_bins: int = 64

    def validate(self) -> None:
        super().validate()
        if self.num_distogram_bins < 2:
            fail("value_invalid", RequestRef("num_distogram_bins", str(self.num_distogram_bins)), minimum=2)


class InputEmbeddingsConfig(Config):
    r"""Configure local reference-atom encoding for token input embeddings."""

    atom_hidden_size: int = 128
    atom_pair_hidden_size: int = 16
    num_atom_encoder_blocks: int = 3
    num_atom_encoder_attention_heads: int = 4
    num_query_atoms: int = 32
    num_key_atoms: int = 128

    def validate(self) -> None:
        super().validate()
        check_positive_int("atom_hidden_size", self.atom_hidden_size)
        check_positive_int("atom_pair_hidden_size", self.atom_pair_hidden_size)
        check_nonnegative_int("num_atom_encoder_blocks", self.num_atom_encoder_blocks)
        check_divisible(
            "atom_hidden_size",
            self.atom_hidden_size,
            "num_atom_encoder_attention_heads",
            self.num_atom_encoder_attention_heads,
        )
        check_positive_int("num_query_atoms", self.num_query_atoms)
        check_positive_int("num_key_atoms", self.num_key_atoms)


class DenoiserConfig(Config):
    r"""Configure the atom and token stacks of a coordinate denoiser."""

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
        check_positive_int("token_hidden_size", self.token_hidden_size)
        check_nonnegative_int("num_token_encoder_blocks", self.num_token_encoder_blocks)
        check_divisible(
            "token_hidden_size",
            self.token_hidden_size,
            "num_token_encoder_attention_heads",
            self.num_token_encoder_attention_heads,
        )
        check_nonnegative_int("num_atom_encoder_blocks", self.num_atom_encoder_blocks)
        check_nonnegative_int("num_atom_decoder_blocks", self.num_atom_decoder_blocks)
        check_positive_int("atom_hidden_size", self.atom_hidden_size)
        check_divisible(
            "atom_hidden_size",
            self.atom_hidden_size,
            "num_atom_encoder_attention_heads",
            self.num_atom_encoder_attention_heads,
        )
        check_divisible(
            "atom_hidden_size",
            self.atom_hidden_size,
            "num_atom_decoder_attention_heads",
            self.num_atom_decoder_attention_heads,
        )
        check_positive_int("num_query_atoms", self.num_query_atoms)
        check_positive_int("num_key_atoms", self.num_key_atoms)
        check_positive_float("sigma_data", self.sigma_data)


class SamplerConfig(Config):
    r"""Configure the solver and noise schedule of EDM reverse diffusion."""

    solver: str = "euler"
    num_sampling_steps: int = 200
    churn_rate: float = 0.8
    min_churn_noise_level: float = 1.0
    noise_scale: float = 1.003
    step_scale: float = 1.5
    max_noise_level: float = 160.0
    min_noise_level: float = 4e-4
    rho: float = 7.0

    def validate(self) -> None:
        super().validate()
        check_positive_int("num_sampling_steps", self.num_sampling_steps)
        check_positive_float("rho", self.rho)
        check_positive_float("min_noise_level", self.min_noise_level)
        if not (self.max_noise_level > self.min_noise_level):
            fail(
                "value_invalid",
                RequestRef("max_noise_level", str(self.max_noise_level)),
                min_noise_level=self.min_noise_level,
            )
        if self.solver not in {"euler", "heun"}:
            fail("value_invalid", RequestRef("solver", str(self.solver)))
