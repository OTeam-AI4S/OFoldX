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

r"""Configuration for RFdiffusion3."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal, cast

from chanfig import Config

from ...data.tokenization import TOKENS
from ...errors import InvalidRequestError, RequestRef, fail


class _RfDiffusion3Config(Config):
    r"""Base configuration with strict declared-field validation."""

    def _validate_keys(self, prefix: str = "") -> None:
        r"""Reject keys outside the declared fields of each typed configuration node."""
        kind = type(self)
        declared: dict[str, object] = {}
        for base in reversed(kind.__mro__):
            if base is object:
                continue
            declared.update(getattr(base, "__annotations__", {}))
        for key, value in self.items():
            name = str(key)
            path = f"{prefix}.{name}" if prefix else name
            if name not in declared:
                fail(
                    "value_invalid",
                    RequestRef(path, "unknown config field"),
                    expected=tuple(sorted(declared)),
                )
            if not isinstance(value, Config):
                continue
            if type(value) is not Config:
                if isinstance(value, _RfDiffusion3Config):
                    value._validate_keys(path)
                else:
                    _RfDiffusion3Config._validate_keys(cast(_RfDiffusion3Config, value), path)
                continue
            default = kind.__dict__.get(name)
            nested = type(default) if isinstance(default, Config) else None
            if nested is None:
                continue
            nested_declared = getattr(nested, "__annotations__", {})
            for nested_key in value:
                nested_name = str(nested_key)
                if nested_name not in nested_declared:
                    fail(
                        "value_invalid",
                        RequestRef(f"{path}.{nested_name}", "unknown config field"),
                        expected=tuple(sorted(nested_declared)),
                    )
            try:
                nested(dict(value))
            except InvalidRequestError:
                raise
            except (TypeError, ValueError) as error:
                fail("value_invalid", RequestRef(path, str(error)))


class RfDiffusion3AttentionPairBiasConfig(_RfDiffusion3Config):
    r"""
    Configure pair-biased attention in RFdiffusion3.

    Attributes:
        num_attention_heads: Number of attention heads.
        query_key_norm: Whether queries and keys are RMS-normalized before attention.
        dense_attention_backend: Dense attention kernel backend.
    """

    num_attention_heads: int = 16
    query_key_norm: bool = True
    dense_attention_backend: str = "vanilla"

    def validate(self) -> None:
        self._validate_keys()
        super().validate()
        if self.num_attention_heads < 1:
            fail("value_invalid", RequestRef("num_attention_heads", str(self.num_attention_heads)), minimum=1)
        if self.dense_attention_backend not in {"auto", "vanilla", "eager", "sdpa", "oops"}:
            fail(
                "value_invalid",
                RequestRef("dense_attention_backend", str(self.dense_attention_backend)),
                expected=("auto", "vanilla", "eager", "sdpa", "oops"),
            )


class RfDiffusion3PairformerBlockConfig(_RfDiffusion3Config):
    r"""
    Configure one pairformer block without triangle operations.

    Attributes:
        attention_pair_bias: Pair-biased attention configuration.
        transition_expansion: Number of transition expansion channels.
    """

    attention_pair_bias: RfDiffusion3AttentionPairBiasConfig = RfDiffusion3AttentionPairBiasConfig()
    transition_expansion: int = 4
    dropout: float = 0.0
    use_triangle_attention: bool = False
    use_triangle_multiplication: bool = False

    def validate(self) -> None:
        self._validate_keys()
        super().validate()
        if self.use_triangle_attention or self.use_triangle_multiplication:
            fail(
                "model_capacity",
                RequestRef("pairformer_block", "triangle operations"),
                reason="triangle operations are not represented",
            )
        if not 0.0 <= self.dropout <= 1.0:
            fail("value_invalid", RequestRef("dropout", str(self.dropout)), minimum=0.0, maximum=1.0)
        if self.transition_expansion < 1:
            fail(
                "value_invalid",
                RequestRef("transition_expansion", str(self.transition_expansion)),
                minimum=1,
            )
        self.attention_pair_bias.validate()


class RfDiffusion3RelativePositionEncodingConfig(_RfDiffusion3Config):
    r"""
    Configure relative residue and chain position bins.

    Attributes:
        max_residue_offset: Maximum relative residue-index bin extent.
        max_chain_offset: Maximum relative chain-index bin extent.
    """

    max_residue_offset: int = 32
    max_chain_offset: int = 2

    def validate(self) -> None:
        self._validate_keys()
        super().validate()
        if self.max_residue_offset < 0:
            fail(
                "value_invalid",
                RequestRef("max_residue_offset", str(self.max_residue_offset)),
                minimum=0,
            )
        if self.max_chain_offset < 0:
            fail("value_invalid", RequestRef("max_chain_offset", str(self.max_chain_offset)), minimum=0)


class RfDiffusion3AtomTransformerBlockConfig(_RfDiffusion3Config):
    r"""
    Configure one structure-local atom or token transformer block.

    Attributes:
        num_attention_heads: Number of attention heads.
        query_key_norm: Whether queries and keys are RMS-normalized before attention.
        dropout: Dropout probability.
        num_attention_neighbours: Number of neighbouring sequence positions attended.
        num_attention_keys: Maximum number of attention keys per position.
        transition_expansion: Transition expansion factor.
        dense_attention_backend: Dense attention kernel backend.
    """

    num_attention_heads: int = 4
    query_key_norm: bool = True
    dropout: float = 0.0
    num_attention_neighbours: int = 2
    num_attention_keys: int = 128
    transition_expansion: int = 2
    omit_attention_transition_residual: bool = False
    dense_attention_backend: str = "vanilla"

    def validate(self) -> None:
        self._validate_keys()
        super().validate()
        if self.omit_attention_transition_residual:
            fail(
                "model_capacity",
                RequestRef("omit_attention_transition_residual", "True"),
                reason="missing attention-transition residual is not represented",
            )
        if self.num_attention_heads < 1:
            fail(
                "value_invalid",
                RequestRef("num_attention_heads", str(self.num_attention_heads)),
                minimum=1,
            )
        if not 0.0 <= self.dropout <= 1.0:
            fail("value_invalid", RequestRef("dropout", str(self.dropout)), minimum=0.0, maximum=1.0)
        if self.num_attention_neighbours < 0:
            fail(
                "value_invalid",
                RequestRef("num_attention_neighbours", str(self.num_attention_neighbours)),
                minimum=0,
            )
        if self.num_attention_keys < 1:
            fail(
                "value_invalid",
                RequestRef("num_attention_keys", str(self.num_attention_keys)),
                minimum=1,
            )
        if self.transition_expansion < 1:
            fail(
                "value_invalid",
                RequestRef("transition_expansion", str(self.transition_expansion)),
                minimum=1,
            )
        if self.dense_attention_backend not in {"auto", "vanilla", "eager", "sdpa", "oops"}:
            fail(
                "value_invalid",
                RequestRef("dense_attention_backend", str(self.dense_attention_backend)),
                expected=("auto", "vanilla", "eager", "sdpa", "oops"),
            )


class RfDiffusion3AtomTransformerConfig(_RfDiffusion3Config):
    r"""
    Configure the optional atom transformer in the token initializer.

    Attributes:
        num_blocks: Number of atom transformer blocks.
        atom_transformer_block: Configuration of each atom transformer block.
    """

    num_blocks: int = 0
    atom_transformer_block: RfDiffusion3AtomTransformerBlockConfig = RfDiffusion3AtomTransformerBlockConfig(
        {"num_attention_neighbours": 4, "num_attention_keys": 128}
    )

    def validate(self) -> None:
        self._validate_keys()
        super().validate()
        if self.num_blocks < 0:
            fail("value_invalid", RequestRef("num_blocks", str(self.num_blocks)), minimum=0)
        self.atom_transformer_block.validate()


class RfDiffusion3CrossAttentionBlockConfig(_RfDiffusion3Config):
    r"""
    Configure gated cross-attention in an upcast or downcast module.

    Attributes:
        num_attention_heads: Number of attention heads.
        model_size: Model channel width.
        dropout: Dropout probability.
        query_key_norm: Whether queries and keys are RMS-normalized before attention.
    """

    num_attention_heads: int = 4
    model_size: int = 128
    dropout: float = 0.0
    query_key_norm: bool = True

    def validate(self) -> None:
        self._validate_keys()
        super().validate()
        if self.num_attention_heads < 1:
            fail(
                "value_invalid",
                RequestRef("num_attention_heads", str(self.num_attention_heads)),
                minimum=1,
            )
        if self.model_size < 1:
            fail("value_invalid", RequestRef("model_size", str(self.model_size)), minimum=1)
        if self.model_size % self.num_attention_heads:
            fail(
                "value_invalid",
                RequestRef("model_size", str(self.model_size)),
                divisor=self.num_attention_heads,
            )
        if not 0.0 <= self.dropout <= 1.0:
            fail("value_invalid", RequestRef("dropout", str(self.dropout)), minimum=0.0, maximum=1.0)


class RfDiffusion3UpcastConfig(_RfDiffusion3Config):
    r"""
    Configure atom upcasting.

    Attributes:
        method: Upcasting method (``"broadcast"`` or ``"cross_attention"``).
        num_splits: Number of split atoms per token.
        cross_attention_block: Cross-attention block configuration.
    """

    method: Literal["broadcast", "cross_attention"] = "cross_attention"
    num_splits: int = 3
    cross_attention_block: RfDiffusion3CrossAttentionBlockConfig = RfDiffusion3CrossAttentionBlockConfig()

    def validate(self) -> None:
        self._validate_keys()
        super().validate()
        if self.method not in {"broadcast", "cross_attention"}:
            fail(
                "value_invalid",
                RequestRef("method", str(self.method)),
                expected=("broadcast", "cross_attention"),
            )
        if self.num_splits < 1:
            fail("value_invalid", RequestRef("num_splits", str(self.num_splits)), minimum=1)
        self.cross_attention_block.validate()


class RfDiffusion3DowncastConfig(_RfDiffusion3Config):
    r"""
    Configure token downcasting.

    Attributes:
        method: Downcasting method (``"mean"`` or ``"cross_attention"``).
        cross_attention_block: Cross-attention block configuration.
    """

    method: Literal["mean", "cross_attention"] = "cross_attention"
    cross_attention_block: RfDiffusion3CrossAttentionBlockConfig = RfDiffusion3CrossAttentionBlockConfig()

    def validate(self) -> None:
        self._validate_keys()
        super().validate()
        if self.method not in {"mean", "cross_attention"}:
            fail(
                "value_invalid",
                RequestRef("method", str(self.method)),
                expected=("mean", "cross_attention"),
            )
        self.cross_attention_block.validate()


class RfDiffusion3DiffusionTokenEncoderConfig(_RfDiffusion3Config):
    r"""
    Configure the diffusion token encoder.

    Attributes:
        use_distogram: Whether to condition on the pair distogram.
        use_self: Whether to condition on the self representation.
        use_sinusoidal_distogram_embedder: Whether to use sinusoidal distogram features.
        sigma_data: EDM data standard deviation.
        num_pairformer_blocks: Number of pairformer blocks.
        pairformer_block: Pairformer block configuration.
        transition_expansion: Transition expansion factor.
    """

    use_distogram: bool = True
    use_self: bool = True
    use_sinusoidal_distogram_embedder: bool = False
    sigma_data: float = 16.0
    num_pairformer_blocks: int = 2
    pairformer_block: RfDiffusion3PairformerBlockConfig = RfDiffusion3PairformerBlockConfig()
    transition_expansion: int = 2

    def validate(self) -> None:
        self._validate_keys()
        super().validate()
        if self.sigma_data <= 0:
            fail("value_invalid", RequestRef("sigma_data", str(self.sigma_data)), minimum=0.0)
        if self.num_pairformer_blocks < 0:
            fail(
                "value_invalid",
                RequestRef("num_pairformer_blocks", str(self.num_pairformer_blocks)),
                minimum=0,
            )
        if self.transition_expansion < 1:
            fail(
                "value_invalid",
                RequestRef("transition_expansion", str(self.transition_expansion)),
                minimum=1,
            )
        self.pairformer_block.validate()


class RfDiffusion3DiffusionTransformerConfig(_RfDiffusion3Config):
    r"""
    Configure the sequence-local token transformer.

    Attributes:
        num_blocks: Number of transformer blocks.
        num_registers: Number of register tokens; only ``0`` is supported.
        num_local_tokens: Number of local tokens attended.
        num_attention_keys: Maximum number of attention keys.
        transformer_block: Transformer block configuration.
    """

    num_blocks: int = 18
    num_registers: int = 0
    num_local_tokens: int = 8
    num_attention_keys: int = 32
    transformer_block: RfDiffusion3AtomTransformerBlockConfig = RfDiffusion3AtomTransformerBlockConfig(
        {"num_attention_heads": 16, "dropout": 0.10}
    )

    def validate(self) -> None:
        self._validate_keys()
        super().validate()
        if self.num_blocks < 0:
            fail("value_invalid", RequestRef("num_blocks", str(self.num_blocks)), minimum=0)
        if self.num_registers != 0:
            fail(
                "model_capacity",
                RequestRef("num_registers", str(self.num_registers)),
                reason="register tokens are not represented",
            )
        if self.num_local_tokens < 0:
            fail("value_invalid", RequestRef("num_local_tokens", str(self.num_local_tokens)), minimum=0)
        if self.num_attention_keys < 1:
            fail(
                "value_invalid",
                RequestRef("num_attention_keys", str(self.num_attention_keys)),
                minimum=1,
            )
        self.transformer_block.validate()


class RfDiffusion3DecoderConfig(_RfDiffusion3Config):
    r"""
    Configure the compact streaming atom decoder.

    Attributes:
        num_blocks: Number of decoder blocks.
        upcast: Atom upcast configuration.
        downcast: Token downcast configuration.
        atom_transformer_block: Atom transformer block configuration.
    """

    num_blocks: int = 3
    upcast: RfDiffusion3UpcastConfig = RfDiffusion3UpcastConfig()
    downcast: RfDiffusion3DowncastConfig = RfDiffusion3DowncastConfig()
    atom_transformer_block: RfDiffusion3AtomTransformerBlockConfig = RfDiffusion3AtomTransformerBlockConfig(
        {"num_attention_heads": 4, "dropout": 0.10}
    )

    def validate(self) -> None:
        self._validate_keys()
        super().validate()
        if self.num_blocks < 0:
            fail("value_invalid", RequestRef("num_blocks", str(self.num_blocks)), minimum=0)
        self.upcast.validate()
        self.downcast.validate()
        self.atom_transformer_block.validate()


class RfDiffusion3AtomEncoderConfig(_RfDiffusion3Config):
    r"""
    Configure the local atom encoder.

    Attributes:
        num_blocks: Number of encoder blocks.
        atom_transformer_block: Atom transformer block configuration.
    """

    num_blocks: int = 3
    atom_transformer_block: RfDiffusion3AtomTransformerBlockConfig = RfDiffusion3AtomTransformerBlockConfig(
        {"num_attention_heads": 4, "dropout": 0.0}
    )

    def validate(self) -> None:
        self._validate_keys()
        super().validate()
        if self.num_blocks < 0:
            fail("value_invalid", RequestRef("num_blocks", str(self.num_blocks)), minimum=0)
        self.atom_transformer_block.validate()


class RfDiffusion3DiffusionModuleConfig(_RfDiffusion3Config):
    r"""
    Configure the RFdiffusion3 denoising network.

    Attributes:
        token_size: Token representation width.
        time_embedding_size: Timestep embedding width.
        sigma_data: EDM data standard deviation.
        prediction_type: Denoising prediction parameterization.
        num_attention_neighbours: Number of neighbouring sequence positions attended.
        num_attention_keys: Maximum number of attention keys per position.
        num_recycles: Number of shared-weight denoising passes; ``0`` runs one non-recycled pass.
        num_distance_bins: Number of distance-embedding bins.
        min_distance: Lower distance bound in angstroms.
        max_distance: Upper distance bound in angstroms.
        downcast: Token downcast configuration.
        atom_attention_encoder: Atom attention encoder configuration.
        diffusion_token_encoder: Diffusion token encoder configuration.
        diffusion_transformer: Diffusion transformer configuration.
        upcast: Atom upcast configuration shared with the decoder.
        atom_attention_decoder: Atom attention decoder configuration.
    """

    token_size: int = 768
    time_embedding_size: int = 256
    sigma_data: float = 16.0
    prediction_type: Literal["edm", "unconditioned", "noise_pred"] = "edm"
    num_attention_neighbours: int = 2
    num_attention_keys: int = 128
    num_recycles: int = 2
    num_distance_bins: int = 65
    min_distance: float = 1.0
    max_distance: float = 30.0
    use_local_token_attention: bool = False
    upcast: RfDiffusion3UpcastConfig = RfDiffusion3UpcastConfig()
    downcast: RfDiffusion3DowncastConfig = RfDiffusion3DowncastConfig()
    atom_attention_encoder: RfDiffusion3AtomEncoderConfig = RfDiffusion3AtomEncoderConfig()
    diffusion_token_encoder: RfDiffusion3DiffusionTokenEncoderConfig = RfDiffusion3DiffusionTokenEncoderConfig()
    diffusion_transformer: RfDiffusion3DiffusionTransformerConfig = RfDiffusion3DiffusionTransformerConfig()
    atom_attention_decoder: RfDiffusion3DecoderConfig = RfDiffusion3DecoderConfig()

    def validate(self) -> None:
        self._validate_keys()
        super().validate()
        for name in ("token_size", "time_embedding_size"):
            value = getattr(self, name)
            if value < 1:
                fail("value_invalid", RequestRef(name, str(value)), minimum=1)
        if self.sigma_data <= 0:
            fail("value_invalid", RequestRef("sigma_data", str(self.sigma_data)), minimum=0.0)
        if self.prediction_type not in {"edm", "unconditioned", "noise_pred"}:
            fail(
                "value_invalid",
                RequestRef("prediction_type", str(self.prediction_type)),
                expected=("edm", "unconditioned", "noise_pred"),
            )
        if self.num_attention_neighbours < 0:
            fail(
                "value_invalid",
                RequestRef("num_attention_neighbours", str(self.num_attention_neighbours)),
                minimum=0,
            )
        if self.num_attention_keys < 1:
            fail(
                "value_invalid",
                RequestRef("num_attention_keys", str(self.num_attention_keys)),
                minimum=1,
            )
        if self.num_recycles < 0:
            fail("value_invalid", RequestRef("num_recycles", str(self.num_recycles)), minimum=0)
        if self.num_distance_bins < 2:
            fail("value_invalid", RequestRef("num_distance_bins", str(self.num_distance_bins)), minimum=2)
        if self.min_distance < 0 or self.max_distance <= self.min_distance:
            fail(
                "value_invalid",
                RequestRef("max_distance", str(self.max_distance)),
                minimum=self.min_distance,
            )
        self.upcast.validate()
        self.downcast.validate()
        self.atom_attention_encoder.validate()
        self.diffusion_token_encoder.validate()
        self.diffusion_transformer.validate()
        self.atom_attention_decoder.validate()


class RfDiffusion3TokenInitializerConfig(_RfDiffusion3Config):
    r"""
    Configure token and atom feature initialization.

    Attributes:
        relative_position_encoding: Relative position encoding configuration.
        num_pairformer_blocks: Number of pairformer blocks.
        pairformer_block: Pairformer block configuration.
        token_features: Token feature channels by feature name; ``residue_type_features`` uses the
            canonical token classes (``len(TOKENS)``).
        downcast: Token downcast configuration.
        atom_features: Atom feature channels by feature name.
        atom_transformer: Atom transformer configuration.
        transition_expansion: Transition expansion factor.
    """

    _TOKEN_FEATURES = {
        "reference_motif_token_type": 3,
        "residue_type_features": len(TOKENS),
        "reference_plddt": 1,
        "is_non_loopy": 1,
    }
    _ATOM_FEATURES = {
        "reference_atom_name_characters": 256,
        "reference_elements": 128,
        "reference_charges": 1,
        "reference_mask": 1,
        "is_motif_atom_with_fixed_coord": 1,
        "is_motif_atom_unindexed": 1,
        "has_zero_occupancy": 1,
        "reference_positions": 3,
        "reference_atomwise_rasa": 3,
        "active_donor": 1,
        "active_acceptor": 1,
        "is_atom_level_hotspot": 1,
    }
    relative_position_encoding: RfDiffusion3RelativePositionEncodingConfig = (
        RfDiffusion3RelativePositionEncodingConfig()
    )
    num_pairformer_blocks: int = 2
    pairformer_block: RfDiffusion3PairformerBlockConfig = RfDiffusion3PairformerBlockConfig()
    token_features: dict[str, int] = dict(_TOKEN_FEATURES)
    downcast: RfDiffusion3DowncastConfig = RfDiffusion3DowncastConfig()
    atom_features: dict[str, int] = dict(_ATOM_FEATURES)
    atom_transformer: RfDiffusion3AtomTransformerConfig = RfDiffusion3AtomTransformerConfig()
    transition_expansion: int = 2

    def validate(self) -> None:
        self._validate_keys()
        super().validate()
        if self.num_pairformer_blocks < 0:
            fail(
                "value_invalid",
                RequestRef("num_pairformer_blocks", str(self.num_pairformer_blocks)),
                minimum=0,
            )
        if self.transition_expansion < 1:
            fail(
                "value_invalid",
                RequestRef("transition_expansion", str(self.transition_expansion)),
                minimum=1,
            )
        if set(self.token_features) != set(RfDiffusion3TokenInitializerConfig._TOKEN_FEATURES):
            fail(
                "value_invalid",
                RequestRef("token_features", str(sorted(self.token_features))),
                expected=tuple(sorted(RfDiffusion3TokenInitializerConfig._TOKEN_FEATURES)),
            )
        if set(self.atom_features) != set(RfDiffusion3TokenInitializerConfig._ATOM_FEATURES):
            fail(
                "value_invalid",
                RequestRef("atom_features", str(sorted(self.atom_features))),
                expected=tuple(sorted(RfDiffusion3TokenInitializerConfig._ATOM_FEATURES)),
            )
        if self.token_features["residue_type_features"] != len(TOKENS):
            fail(
                "value_invalid",
                RequestRef("token_features.residue_type_features", str(self.token_features["residue_type_features"])),
                expected=len(TOKENS),
            )
        for name, channels in (*self.token_features.items(), *self.atom_features.items()):
            if channels < 1:
                fail("value_invalid", RequestRef(f"feature_channels.{name}", str(channels)), minimum=1)
        self.relative_position_encoding.validate()
        self.pairformer_block.validate()
        self.downcast.validate()
        self.atom_transformer.validate()


class RfDiffusion3SamplerConfig(_RfDiffusion3Config):
    r"""
    Configure the EDM/AF3 reverse-diffusion sampler and its motif controls.

    Attributes:
        kind: Sampler kind (``"default"`` or ``"symmetry"``).
        solver: Reverse-diffusion solver (``"af3"``).
        num_sampling_steps: Number of reverse-diffusion sampling steps.
        min_time: Minimum noise time.
        max_time: Maximum noise time.
        sigma_data: EDM data standard deviation.
        min_noise_level: Minimum noise level for the schedule.
        max_noise_level: Maximum noise level for the schedule.
        noise_schedule_exponent: Schedule exponent.
        initial_stochasticity: Initial stochasticity coefficient.
        stochasticity_min_noise_level: Noise level above which stochasticity is applied.
        noise_scale: Noise scale multiplier.
        step_scale: Step size multiplier.
        allow_realignment: Whether to allow motif realignment.
        insert_motif_at_end: Whether to insert the motif at the final step.
        center_option: Centering mode (``"all"``, ``"motif"``, or ``"diffuse"``).
        translation_noise_scale: Translation noise scale.
        origin_jitter_scale: Origin jitter scale.
        fraction_of_steps_to_fix_motif: Fraction of steps with a fixed motif.
        skip_few_diffusion_steps: Compatibility switch for skipping initial diffusion steps.
        use_classifier_free_guidance: Whether classifier-free guidance is enabled.
        guidance_scale: Classifier-free guidance scale.
        guidance_max_time: Maximum timestep for classifier-free guidance.
        guidance_features: Feature names dropped for classifier-free guidance.
        num_recycles: Optional override for the number of denoising passes.
        symmetry_step_fraction: Fraction of steps applying symmetry.
        gamma_min2: Secondary stochasticity threshold for symmetry sampling.
    """

    _GUIDANCE_FEATURES = frozenset(
        {
            "reference_motif_token_type",
            "residue_type_features",
            "reference_plddt",
            "is_non_loopy",
            "reference_atom_name_characters",
            "reference_elements",
            "reference_charges",
            "reference_mask",
            "is_motif_atom_with_fixed_coord",
            "is_motif_atom_unindexed",
            "has_zero_occupancy",
            "reference_positions",
            "reference_atomwise_rasa",
            "active_donor",
            "active_acceptor",
            "is_atom_level_hotspot",
            "atom_to_token",
            "reference_space_id",
            "reference_positions_ground_truth",
            "motif_positions",
            "is_backbone",
            "is_sidechain",
            "is_virtual",
            "is_central",
            "is_alpha_carbon",
            "is_motif_atom_with_fixed_seq",
            "symmetry_entity_id",
            "symmetry_transform_id",
            "symmetry_rotations",
            "symmetry_translations",
            "is_symmetry_asymmetric_unit",
            "residue_index",
            "token_index",
            "chain_index",
            "entity_id",
            "symmetry_copy_index",
            "is_protein",
            "is_rna",
            "is_dna",
            "is_ligand",
            "is_atomized",
            "terminus_type",
            "is_polar",
            "is_motif_token_unindexed",
            "is_motif_token_with_fully_fixed_coord",
            "token_bonds",
            "unindexing_pair_mask",
            "partial_t",
            "cyclic_asym_ids",
            "cyclic_asym_ids_mask",
            "atom_mask",
            "token_mask",
            "slot_valid",
            "representative_atom",
            "atom_slots",
            "atom_slot_inverse",
            "is_motif_atom_unindexed_motif_breakpoint",
        }
    )
    kind: Literal["default", "symmetry"] = "default"
    solver: Literal["af3"] = "af3"
    num_sampling_steps: int = 100
    min_time: float = 0.0
    max_time: float = 1.0
    sigma_data: float = 16.0
    min_noise_level: float = 4e-4
    max_noise_level: float = 160.0
    noise_schedule_exponent: int = 7
    initial_stochasticity: float = 0.8
    stochasticity_min_noise_level: float = 1.0
    noise_scale: float = 1.003
    step_scale: float = 1.5
    allow_realignment: bool = False
    insert_motif_at_end: bool = True
    center_option: Literal["all", "motif", "diffuse"] = "all"
    translation_noise_scale: float = 1.0
    origin_jitter_scale: float = 0.0
    fraction_of_steps_to_fix_motif: float = 0.0
    skip_few_diffusion_steps: bool = False
    use_classifier_free_guidance: bool = False
    guidance_scale: float = 1.5
    guidance_max_time: float | None = None
    guidance_features: list[str] = ["reference_atomwise_rasa", "active_donor", "active_acceptor"]
    num_recycles: int | None = None
    symmetry_step_fraction: float = 0.9
    gamma_min2: float = 0.0

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        explicit = set(kwargs)
        if args:
            first = args[0]
            if isinstance(first, Mapping):
                explicit.update(str(key) for key in first)
        super().__init__(*args, **kwargs)
        if self.kind == "symmetry":
            if "num_sampling_steps" not in explicit and "num_timesteps" not in explicit:
                self.set("num_sampling_steps", 200)
            if "initial_stochasticity" not in explicit and "gamma_0" not in explicit:
                self.set("initial_stochasticity", 0.6)

    def validate(self) -> None:
        self._validate_keys()
        super().validate()
        if self.kind not in {"default", "symmetry"}:
            fail("value_invalid", RequestRef("kind", str(self.kind)), expected=("default", "symmetry"))
        if self.kind == "symmetry" and self.use_classifier_free_guidance:
            fail(
                "value_invalid",
                RequestRef("use_classifier_free_guidance", "True"),
                reason="classifier-free guidance is not supported with symmetry sampling",
            )
        for feature_name in self.guidance_features:
            if feature_name not in RfDiffusion3SamplerConfig._GUIDANCE_FEATURES:
                fail(
                    "value_invalid",
                    RequestRef("guidance_features", str(feature_name)),
                    expected=tuple(sorted(RfDiffusion3SamplerConfig._GUIDANCE_FEATURES)),
                )
        if self.solver != "af3":
            fail("value_invalid", RequestRef("solver", str(self.solver)), expected=("af3",))
        if self.num_sampling_steps < 2:
            fail("value_invalid", RequestRef("num_sampling_steps", str(self.num_sampling_steps)), minimum=2)
        if self.min_time >= self.max_time:
            fail("value_invalid", RequestRef("min_time", str(self.min_time)), maximum=self.max_time)
        if self.sigma_data <= 0:
            fail("value_invalid", RequestRef("sigma_data", str(self.sigma_data)), minimum=0.0)
        if self.min_noise_level <= 0:
            fail("value_invalid", RequestRef("min_noise_level", str(self.min_noise_level)), minimum=0.0)
        if self.max_noise_level <= self.min_noise_level:
            fail(
                "value_invalid",
                RequestRef("max_noise_level", str(self.max_noise_level)),
                minimum=self.min_noise_level,
            )
        if self.noise_schedule_exponent < 1:
            fail(
                "value_invalid",
                RequestRef("noise_schedule_exponent", str(self.noise_schedule_exponent)),
                minimum=1,
            )
        if self.initial_stochasticity < 0:
            fail(
                "value_invalid",
                RequestRef("initial_stochasticity", str(self.initial_stochasticity)),
                minimum=0.0,
            )
        if self.stochasticity_min_noise_level < 0:
            fail(
                "value_invalid",
                RequestRef("stochasticity_min_noise_level", str(self.stochasticity_min_noise_level)),
                minimum=0.0,
            )
        if self.noise_scale <= 0:
            fail("value_invalid", RequestRef("noise_scale", str(self.noise_scale)), minimum=0.0)
        if self.step_scale <= 0:
            fail("value_invalid", RequestRef("step_scale", str(self.step_scale)), minimum=0.0)
        if self.translation_noise_scale < 0:
            fail(
                "value_invalid",
                RequestRef("translation_noise_scale", str(self.translation_noise_scale)),
                minimum=0.0,
            )
        if self.origin_jitter_scale < 0:
            fail(
                "value_invalid",
                RequestRef("origin_jitter_scale", str(self.origin_jitter_scale)),
                minimum=0.0,
            )
        if not 0.0 <= self.fraction_of_steps_to_fix_motif <= 1.0:
            fail(
                "value_invalid",
                RequestRef("fraction_of_steps_to_fix_motif", str(self.fraction_of_steps_to_fix_motif)),
                minimum=0.0,
                maximum=1.0,
            )
        if self.guidance_scale <= 0:
            fail("value_invalid", RequestRef("guidance_scale", str(self.guidance_scale)), minimum=0.0)
        if self.center_option not in {"all", "motif", "diffuse"}:
            fail(
                "value_invalid",
                RequestRef("center_option", str(self.center_option)),
                expected=("all", "motif", "diffuse"),
            )
        if not 0.0 <= self.symmetry_step_fraction <= 1.0:
            fail(
                "value_invalid",
                RequestRef("symmetry_step_fraction", str(self.symmetry_step_fraction)),
                minimum=0.0,
                maximum=1.0,
            )
        if self.num_recycles is not None and self.num_recycles < 0:
            fail("value_invalid", RequestRef("num_recycles", str(self.num_recycles)), minimum=0)
        if self.gamma_min2 < 0:
            fail("value_invalid", RequestRef("gamma_min2", str(self.gamma_min2)), minimum=0.0)
        if self.kind == "symmetry" and self.initial_stochasticity <= 0.5:
            fail(
                "value_invalid",
                RequestRef("initial_stochasticity", str(self.initial_stochasticity)),
                minimum=0.5,
            )


class RfDiffusion3Config(_RfDiffusion3Config):
    r"""
    Configure the RFdiffusion3 model family.

    Attributes:
        single_size: Single representation width.
        pair_size: Pair representation width.
        atom_size: Atom representation width.
        atom_pair_size: Atom pair representation width.
        token_initializer: Token and atom feature initializer configuration.
        diffusion_module: Denoising network configuration.
        sampler: Reverse-diffusion sampler configuration.

    Examples:
        >>> from ofoldx.models.rfdiffusion3 import RfDiffusion3Config
        >>> config = RfDiffusion3Config()
        >>> config.single_size
        384
    """

    single_size: int = 384
    pair_size: int = 128
    atom_size: int = 128
    atom_pair_size: int = 16
    token_initializer: RfDiffusion3TokenInitializerConfig = RfDiffusion3TokenInitializerConfig()
    diffusion_module: RfDiffusion3DiffusionModuleConfig = RfDiffusion3DiffusionModuleConfig()
    sampler: RfDiffusion3SamplerConfig = RfDiffusion3SamplerConfig()

    def validate(self) -> None:
        self._validate_keys()
        super().validate()
        diffusion = self.diffusion_module
        self.token_initializer.set("downcast", diffusion.downcast)
        self.diffusion_module.atom_attention_decoder.set("upcast", diffusion.upcast)
        self.diffusion_module.atom_attention_decoder.set("downcast", diffusion.downcast)
        self.diffusion_module.diffusion_token_encoder.set("sigma_data", diffusion.sigma_data)
        self.sampler.set("sigma_data", diffusion.sigma_data)
        for name in ("single_size", "pair_size", "atom_size", "atom_pair_size"):
            value = getattr(self, name)
            if value < 1:
                fail("value_invalid", RequestRef(name, str(value)), minimum=1)
        self.token_initializer.validate()
        self.diffusion_module.validate()
        self.sampler.validate()
        self._validate_head_divisibility()
        self._validate_feature_projections()
        self._validate_upcast()

    def _validate_head_divisibility(self) -> None:
        token_initializer = self.token_initializer
        diffusion_module = self.diffusion_module
        if token_initializer.num_pairformer_blocks > 0:
            heads = token_initializer.pairformer_block.attention_pair_bias.num_attention_heads
            if self.single_size % heads:
                fail("value_invalid", RequestRef("single_size", str(self.single_size)), divisor=heads)
        if diffusion_module.diffusion_token_encoder.num_pairformer_blocks > 0:
            heads = diffusion_module.diffusion_token_encoder.pairformer_block.attention_pair_bias.num_attention_heads
            if self.single_size % heads:
                fail("value_invalid", RequestRef("single_size", str(self.single_size)), divisor=heads)
        atom_head_groups: list[int] = []
        if token_initializer.atom_transformer.num_blocks > 0:
            atom_head_groups.append(token_initializer.atom_transformer.atom_transformer_block.num_attention_heads)
        if diffusion_module.atom_attention_encoder.num_blocks > 0:
            atom_head_groups.append(diffusion_module.atom_attention_encoder.atom_transformer_block.num_attention_heads)
        if diffusion_module.atom_attention_decoder.num_blocks > 0:
            atom_head_groups.append(diffusion_module.atom_attention_decoder.atom_transformer_block.num_attention_heads)
        for heads in atom_head_groups:
            if self.atom_size % heads:
                fail("value_invalid", RequestRef("atom_size", str(self.atom_size)), divisor=heads)
        if diffusion_module.diffusion_transformer.num_blocks > 0:
            heads = diffusion_module.diffusion_transformer.transformer_block.num_attention_heads
            if diffusion_module.token_size % heads:
                fail(
                    "value_invalid",
                    RequestRef("diffusion_module.token_size", str(diffusion_module.token_size)),
                    divisor=heads,
                )

    def _validate_feature_projections(self) -> None:
        atom_features = self.token_initializer.atom_features
        if atom_features["reference_atom_name_characters"] % 4:
            fail(
                "value_invalid",
                RequestRef("reference_atom_name_characters", str(atom_features["reference_atom_name_characters"])),
                divisor=4,
            )
        if atom_features["reference_elements"] < 1:
            fail("value_invalid", RequestRef("reference_elements", str(atom_features["reference_elements"])), minimum=1)
        if atom_features["reference_positions"] != 3:
            fail(
                "value_invalid",
                RequestRef("reference_positions", str(atom_features["reference_positions"])),
                expected=3,
            )
        fixed_atom_widths = {
            "reference_charges": 1,
            "reference_mask": 1,
            "is_motif_atom_with_fixed_coord": 1,
            "is_motif_atom_unindexed": 1,
            "has_zero_occupancy": 1,
            "active_donor": 1,
            "active_acceptor": 1,
            "is_atom_level_hotspot": 1,
        }
        for name, expected in fixed_atom_widths.items():
            if atom_features[name] != expected:
                fail(
                    "value_invalid",
                    RequestRef(f"atom_features.{name}", str(atom_features[name])),
                    expected=expected,
                )
        fixed_token_widths = {
            "reference_motif_token_type": 3,
            "reference_plddt": 1,
            "is_non_loopy": 1,
        }
        token_features = self.token_initializer.token_features
        for name, expected in fixed_token_widths.items():
            if token_features[name] != expected:
                fail(
                    "value_invalid",
                    RequestRef(f"token_features.{name}", str(token_features[name])),
                    expected=expected,
                )

    def _validate_upcast(self) -> None:
        decoder = self.diffusion_module.atom_attention_decoder
        upcast = self.diffusion_module.upcast
        if (
            decoder.num_blocks > 0
            and upcast.method == "cross_attention"
            and self.diffusion_module.token_size % upcast.num_splits
        ):
            fail(
                "value_invalid",
                RequestRef("diffusion_module.token_size", str(self.diffusion_module.token_size)),
                divisor=upcast.num_splits,
            )


class RfDiffusion3ProcessorConfig(_RfDiffusion3Config):
    r"""
    Configure RFdiffusion3 feature preparation.

    Attributes:
        atom_name_vocab_size: Atom-name character vocabulary size.
        element_vocab_size: Element one-hot vocabulary size.
        rasa_bins: Number of atomwise relative-SASA bins.
        timestep: Default diffusion timestep stored on prepared features.
        seed: Seed used to embed missing reference conformers.
    """

    atom_name_vocab_size: int = 64
    element_vocab_size: int = 128
    rasa_bins: int = 3
    timestep: float = 0.0
    seed: int = 0

    def validate(self) -> None:
        self._validate_keys()
        super().validate()
        for name in ("atom_name_vocab_size", "element_vocab_size", "rasa_bins"):
            value = getattr(self, name)
            if value < 1:
                fail("value_invalid", RequestRef(name, str(value)), minimum=1)
        if self.timestep < 0:
            fail("value_invalid", RequestRef("timestep", str(self.timestep)), minimum=0.0)
        if self.seed < 0:
            fail("value_invalid", RequestRef("seed", str(self.seed)), minimum=0)

    @property
    def atom_feature_widths(self) -> dict[str, int]:
        r"""Expected atom-feature channel widths for this processor configuration."""
        return {
            "reference_atom_name_characters": 4 * self.atom_name_vocab_size,
            "reference_elements": self.element_vocab_size,
            "reference_charges": 1,
            "reference_mask": 1,
            "is_motif_atom_with_fixed_coord": 1,
            "is_motif_atom_unindexed": 1,
            "has_zero_occupancy": 1,
            "reference_positions": 3,
            "reference_atomwise_rasa": self.rasa_bins,
            "active_donor": 1,
            "active_acceptor": 1,
            "is_atom_level_hotspot": 1,
        }

    @property
    def token_feature_widths(self) -> dict[str, int]:
        r"""Expected token-feature channel widths for this processor configuration."""
        return dict(RfDiffusion3TokenInitializerConfig._TOKEN_FEATURES)
