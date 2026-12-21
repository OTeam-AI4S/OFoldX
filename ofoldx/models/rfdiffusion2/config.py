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

r"""Configuration for RFdiffusion2."""

from __future__ import annotations

import math
from typing import Literal, cast

from chanfig import Config

from ...data.tokenization import TOKENS
from ...errors import InvalidRequestError, RequestRef, fail


class _RfDiffusion2Config(Config):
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
                if isinstance(value, _RfDiffusion2Config):
                    value._validate_keys(path)
                else:
                    cast(_RfDiffusion2Config, value)._validate_keys(path)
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


class RfDiffusion2Se3Config(_RfDiffusion2Config):
    r"""
    Configure one SE(3)-Transformer stack in the structure track.

    Attributes:
        num_blocks: Number of equivariant graph-attention layers.
        hidden_size: Hidden channels per irreducible representation.
        num_degrees: Maximum representation degree plus one.
        num_attention_heads: Number of equivariant attention heads.
        channel_reduction_factor: Channel reduction divisor for intermediate features.
        input_scalar_size: Number of scalar input features.
        output_scalar_size: Number of scalar output features.
        input_vector_size: Number of vector input features.
        output_vector_size: Number of vector output features.
        edge_size: Width of invariant edge features.
    """

    num_blocks: int = 1
    hidden_size: int = 32
    num_degrees: int = 2
    num_attention_heads: int = 4
    channel_reduction_factor: int = 4
    input_scalar_size: int = 64
    output_scalar_size: int = 64
    input_vector_size: int = 3
    output_vector_size: int = 2
    edge_size: int = 64

    def validate(self) -> None:
        r"""Validate SE(3)-Transformer widths and representation ranges."""
        self._validate_keys()
        super().validate()
        for name in (
            "num_blocks",
            "hidden_size",
            "num_degrees",
            "num_attention_heads",
            "channel_reduction_factor",
            "input_scalar_size",
            "output_scalar_size",
            "edge_size",
        ):
            if getattr(self, name) < 1:
                fail("value_invalid", RequestRef(name, str(getattr(self, name))), minimum=1)
        for name in ("input_vector_size", "output_vector_size"):
            if getattr(self, name) < 0:
                fail("value_invalid", RequestRef(name, str(getattr(self, name))), minimum=0)


class RfDiffusion2ModelConfig(_RfDiffusion2Config):
    r"""
    Configure the three-track trunk used by RFdiffusion2.

    Attributes:
        num_extra_blocks: Number of extra-MSA track blocks.
        num_main_blocks: Number of main MSA/pair/structure blocks.
        num_refinement_blocks: Number of all-atom refinement blocks.
        msa_size: Width of the clustered MSA representation.
        extra_msa_size: Width of the extra MSA representation.
        pair_size: Width of the pair representation.
        template_size: Width of template pair features.
        num_msa_attention_heads: Number of MSA attention heads.
        num_pair_attention_heads: Number of pair attention heads.
        num_template_attention_heads: Number of template attention heads.
        hidden_size: Hidden width of triangle and attention projections.
        template_hidden_size: Hidden width of template projections.
        dropout: Dropout probability.
        se3: Structure-track SE(3)-Transformer configuration.
        refiner_se3: Refinement SE(3)-Transformer configuration.
        recycling_type: Recycling module variant.
        refinement_top_k: Top-k neighbour count in refinement.
        lennard_jones_linear: Linear Lennard-Jones refinement mixing factor.
        use_chiral_gradients: Whether chirality gradients enter the vector track.
        use_lennard_jones_gradients: Whether Lennard-Jones gradients enter refinement.
        use_atom_frames: Whether ligand frame atoms define the vector track.
        use_same_chain: Whether relative-position embeddings use chain indicators.
        enable_same_chain: Whether chain indicators are passed to blocks.
        freeze_track_motif: Whether motif coordinates remain fixed in the structure track.
        get_quaternion: Whether the structure track returns quaternions.
        num_template_blocks: Number of template pair-update blocks.
        template_dropout: Dropout probability in template pair-update blocks.
        template_count: Number of template slots carried by the graph (must be two).
        extra_msa_hidden_size: Hidden width of extra-MSA attention projections.
        translation_noise_scale: Initial translation-noise standard deviation.
        symmetrize_repeats: Whether repeat symmetry is applied to template features.
        repeat_length: Repeat unit length when symmetrizing repeats.
        symmetry_subsample_k: Symmetry neighbour radius for subunit pairing.
        symmetry_method: Symmetry block reduction method (``"mean"`` or ``"max"``).
        main_repeat_block: Main repeat block index.
        copy_main_repeat_template: Whether the main template repeat block is copied across repeats.
        num_finetune_blocks: Legacy fine-tuning block count (must remain zero).
    """

    num_extra_blocks: int = 4
    num_main_blocks: int = 32
    num_refinement_blocks: int = 4
    msa_size: int = 256
    extra_msa_size: int = 64
    pair_size: int = 192
    template_size: int = 64
    num_msa_attention_heads: int = 8
    num_pair_attention_heads: int = 6
    num_template_attention_heads: int = 4
    hidden_size: int = 32
    template_hidden_size: int = 64
    dropout: float = 0.15
    se3: RfDiffusion2Se3Config = RfDiffusion2Se3Config()
    refiner_se3: RfDiffusion2Se3Config = RfDiffusion2Se3Config({"num_blocks": 2})
    recycling_type: Literal["msa_pair", "all"] = "all"
    refinement_top_k: int = 128
    lennard_jones_linear: float = 0.75
    use_chiral_gradients: bool = True
    use_lennard_jones_gradients: bool = True
    use_atom_frames: bool = True
    use_same_chain: bool = True
    enable_same_chain: bool = True
    freeze_track_motif: bool = True
    get_quaternion: bool = True
    num_template_blocks: int = 2
    template_dropout: float = 0.25
    template_count: int = 2
    extra_msa_hidden_size: int = 8
    translation_noise_scale: float = 10.0
    symmetrize_repeats: bool = False
    repeat_length: int | None = None
    symmetry_subsample_k: int | None = None
    symmetry_method: Literal["mean", "max"] = "mean"
    main_repeat_block: int | None = None
    copy_main_repeat_template: bool = False
    num_finetune_blocks: int = 0

    @property
    def template_single_channels(self) -> int:
        r"""Canonical template single-feature width (72 token classes + confidence + 34 extras)."""
        return len(TOKENS) + 1 + 34

    @property
    def template_pair_channels(self) -> int:
        r"""Canonical template pair-feature width."""
        return 68

    def validate(self) -> None:
        r"""Validate block counts, widths, ranges, and coupled chain options."""
        if not isinstance(self.se3, RfDiffusion2Se3Config):
            self.se3 = RfDiffusion2Se3Config(dict(self.se3))
        if not isinstance(self.refiner_se3, RfDiffusion2Se3Config):
            self.refiner_se3 = RfDiffusion2Se3Config(dict(self.refiner_se3))
        self._validate_keys()
        super().validate()
        for name in ("num_extra_blocks", "num_main_blocks", "num_refinement_blocks"):
            if getattr(self, name) < 0:
                fail("value_invalid", RequestRef(name, str(getattr(self, name))), minimum=0)
        if self.num_extra_blocks + self.num_main_blocks < 1:
            fail("value_invalid", RequestRef("num_main_blocks", str(self.num_main_blocks)), minimum=1)
        for name in (
            "msa_size",
            "extra_msa_size",
            "pair_size",
            "template_size",
            "num_msa_attention_heads",
            "num_pair_attention_heads",
            "num_template_attention_heads",
            "hidden_size",
            "template_hidden_size",
            "refinement_top_k",
            "num_template_blocks",
            "extra_msa_hidden_size",
        ):
            if getattr(self, name) < 1:
                fail("value_invalid", RequestRef(name, str(getattr(self, name))), minimum=1)
        if self.template_count != 2:
            fail(
                "value_invalid",
                RequestRef("template_count", str(self.template_count)),
                expected=2,
            )
        if not 0.0 <= self.dropout < 1.0:
            fail("value_invalid", RequestRef("dropout", str(self.dropout)))
        if not 0.0 <= self.template_dropout < 1.0:
            fail("value_invalid", RequestRef("template_dropout", str(self.template_dropout)))
        if self.translation_noise_scale <= 0.0:
            fail("value_invalid", RequestRef("translation_noise_scale", str(self.translation_noise_scale)))
        if self.recycling_type not in {"msa_pair", "all"}:
            fail("value_invalid", RequestRef("recycling_type", str(self.recycling_type)))
        if self.enable_same_chain and not self.use_same_chain:
            fail(
                "value_invalid",
                RequestRef("enable_same_chain", "True"),
                invariant="requires_use_same_chain",
            )
        if self.num_finetune_blocks != 0:
            fail("value_invalid", RequestRef("num_finetune_blocks", str(self.num_finetune_blocks)), expected=0)
        if self.symmetrize_repeats:
            fail(
                "model_capacity",
                RequestRef("symmetrize_repeats", str(self.symmetrize_repeats)),
                reason="repeat symmetry is not represented",
            )
        if self.repeat_length is not None and self.repeat_length < 1:
            fail("value_invalid", RequestRef("repeat_length", str(self.repeat_length)), minimum=1)
        if self.symmetry_subsample_k is not None and self.symmetry_subsample_k < 0:
            fail("value_invalid", RequestRef("symmetry_subsample_k", str(self.symmetry_subsample_k)), minimum=0)
        if self.main_repeat_block is not None and self.main_repeat_block < 0:
            fail("value_invalid", RequestRef("main_repeat_block", str(self.main_repeat_block)), minimum=0)
        if self.copy_main_repeat_template:
            fail(
                "model_capacity",
                RequestRef("copy_main_repeat_template", str(self.copy_main_repeat_template)),
                reason="repeat template copying is not represented",
            )
        if self.symmetry_method not in {"mean", "max"}:
            fail("value_invalid", RequestRef("symmetry_method", str(self.symmetry_method)))
        self.se3.validate()
        self.refiner_se3.validate()


class RfDiffusion2ScheduleConfig(_RfDiffusion2Config):
    r"""
    Configure one flow-matching interpolation schedule.

    Attributes:
        sampling_schedule: Schedule used for reverse integration (``linear``, ``exp`` or ``normed_exp``).
        rate: Exponential rate for ``exp`` and ``normed_exp`` schedules.
    """

    sampling_schedule: Literal["linear", "exp", "normed_exp"] = "linear"
    rate: float = 10.0

    def validate(self) -> None:
        r"""Validate the schedule kind and positive exponential rate."""
        self._validate_keys()
        super().validate()
        if self.sampling_schedule not in {"linear", "exp", "normed_exp"}:
            fail("value_invalid", RequestRef("sampling_schedule", str(self.sampling_schedule)))
        if self.rate <= 0.0:
            fail("value_invalid", RequestRef("rate", str(self.rate)), minimum=0)


class RfDiffusion2SamplingConfig(_RfDiffusion2Config):
    r"""
    Configure reverse flow-matching integration.

    Attributes:
        num_sampling_steps: Default number of reverse sampling steps.
    """

    num_sampling_steps: int = 100

    def validate(self) -> None:
        r"""Validate the positive reverse step count."""
        self._validate_keys()
        super().validate()
        if self.num_sampling_steps < 1:
            fail("value_invalid", RequestRef("num_sampling_steps", str(self.num_sampling_steps)), minimum=1)


class RfDiffusion2DiffuserConfig(_RfDiffusion2Config):
    r"""
    Configure the RFdiffusion2 flow-matching diffusion process.

    Attributes:
        translation_schedule: Translation interpolation schedule.
        rotation_schedule: Rotation interpolation schedule.
        sampler: Reverse integration configuration.
        center_noise_sample: Whether initial translation noise is centered per structure.
        diffuse_trans: Whether translation frames are diffused.
        diffuse_rot: Whether rotation frames are diffused.
        num_flow_steps: Number of discrete flow-matching training steps.
        type: Diffusion formulation (``flow_matching`` or ``diffusion``).
    """

    translation_schedule: RfDiffusion2ScheduleConfig = RfDiffusion2ScheduleConfig(
        {"sampling_schedule": "linear", "rate": 1.0}
    )
    rotation_schedule: RfDiffusion2ScheduleConfig = RfDiffusion2ScheduleConfig(
        {"sampling_schedule": "normed_exp", "rate": 10.0}
    )
    sampler: RfDiffusion2SamplingConfig = RfDiffusion2SamplingConfig()
    center_noise_sample: bool = True
    diffuse_trans: bool = True
    diffuse_rot: bool = True
    num_flow_steps: int = 200
    type: Literal["flow_matching", "diffusion"] = "flow_matching"

    def validate(self) -> None:
        r"""Validate both schedules, sampling defaults, and the flow-matching mode."""
        if not isinstance(self.translation_schedule, RfDiffusion2ScheduleConfig):
            self.translation_schedule = RfDiffusion2ScheduleConfig(dict(self.translation_schedule))
        if not isinstance(self.rotation_schedule, RfDiffusion2ScheduleConfig):
            self.rotation_schedule = RfDiffusion2ScheduleConfig(dict(self.rotation_schedule))
        if not isinstance(self.sampler, RfDiffusion2SamplingConfig):
            self.sampler = RfDiffusion2SamplingConfig(dict(self.sampler))
        self._validate_keys()
        super().validate()
        self.translation_schedule.validate()
        self.rotation_schedule.validate()
        self.sampler.validate()
        if self.num_flow_steps < 1:
            fail("value_invalid", RequestRef("num_flow_steps", str(self.num_flow_steps)), minimum=1)
        if self.type != "flow_matching":
            fail("value_invalid", RequestRef("type", str(self.type)), expected="flow_matching")
        if not self.diffuse_trans or not self.diffuse_rot:
            fail(
                "value_invalid",
                RequestRef("diffuse", f"trans={self.diffuse_trans}, rot={self.diffuse_rot}"),
                expected=(True, True),
            )


class RfDiffusion2ExtraFeatureParamsConfig(_RfDiffusion2Config):
    r"""
    Configure extra per-token geometry and time features.

    Attributes:
        radius_of_gyration_low: Lower radius-of-gyration bin edge in angstroms.
        radius_of_gyration_high: Upper radius-of-gyration bin edge in angstroms.
        radius_of_gyration_bins: Number of radius-of-gyration one-hot bins.
        relative_sasa_low: Lower relative-SASA bin edge.
        relative_sasa_high: Upper relative-SASA bin edge.
        relative_sasa_bins: Number of relative-SASA one-hot bins.
        timestep_embedding_dim: Width of the sinusoidal flow-time embedding.
        timestep_max_positions: Maximum sinusoidal positional scale.
    """

    radius_of_gyration_low: float = 10.0
    radius_of_gyration_high: float = 100.0
    radius_of_gyration_bins: int = 9
    relative_sasa_low: float = 0.0
    relative_sasa_high: float = 0.2
    relative_sasa_bins: int = 3
    timestep_embedding_dim: int = 20
    timestep_max_positions: int = 10000

    @property
    def channels(self) -> int:
        r"""Number of extra single-token feature channels contributed by this schema."""
        return self.radius_of_gyration_bins + 1 + self.relative_sasa_bins + 1 + self.timestep_embedding_dim

    def validate(self) -> None:
        r"""Validate bin edges, positive bin counts, and an even timestep width."""
        self._validate_keys()
        super().validate()
        for name in ("radius_of_gyration_bins", "relative_sasa_bins", "timestep_embedding_dim"):
            if getattr(self, name) < 1:
                fail("value_invalid", RequestRef(name, str(getattr(self, name))), minimum=1)
        if self.radius_of_gyration_low >= self.radius_of_gyration_high:
            fail("value_invalid", RequestRef("radius_of_gyration_high", str(self.radius_of_gyration_high)))
        if self.relative_sasa_low >= self.relative_sasa_high:
            fail("value_invalid", RequestRef("relative_sasa_high", str(self.relative_sasa_high)))
        if self.timestep_embedding_dim % 2:
            fail(
                "value_invalid",
                RequestRef("timestep_embedding_dim", str(self.timestep_embedding_dim)),
                invariant="even_channels",
            )
        if self.timestep_max_positions <= 1:
            fail("value_invalid", RequestRef("timestep_max_positions", str(self.timestep_max_positions)), minimum=2)


class RfDiffusion2RadiusOfGyrationConditionConfig(_RfDiffusion2Config):
    r"""
    Configure inference-time radius-of-gyration conditioning.

    Attributes:
        active: Whether protein chains receive the cached constant radius of gyration.
        rog: Constant radius of gyration used when ``active`` is true.
    """

    active: bool = False
    rog: float = -1.0

    def validate(self) -> None:
        r"""Validate the radius-of-gyration conditioning constant."""
        self._validate_keys()
        super().validate()
        if not math.isfinite(float(self.rog)):
            fail("value_invalid", RequestRef("rog", str(self.rog)))


class RfDiffusion2RelativeSasaConditionConfig(_RfDiffusion2Config):
    r"""
    Configure inference-time relative-SASA conditioning.

    Attributes:
        active: Whether small-molecule tokens receive the cached constant relative SASA.
        rasa: Constant relative solvent accessibility used when ``active`` is true.
    """

    active: bool = False
    rasa: float = -1.0

    def validate(self) -> None:
        r"""Validate the relative-SASA conditioning constant."""
        self._validate_keys()
        super().validate()
        if not math.isfinite(float(self.rasa)):
            fail("value_invalid", RequestRef("rasa", str(self.rasa)))


class RfDiffusion2ConditionsConfig(_RfDiffusion2Config):
    r"""
    Configure inference-time extra-feature conditions.

    Attributes:
        radius_of_gyration: Radius-of-gyration conditioning configuration.
        relative_sasa: Relative-SASA conditioning configuration.
    """

    radius_of_gyration: RfDiffusion2RadiusOfGyrationConditionConfig = RfDiffusion2RadiusOfGyrationConditionConfig()
    relative_sasa: RfDiffusion2RelativeSasaConditionConfig = RfDiffusion2RelativeSasaConditionConfig()

    def validate(self) -> None:
        r"""Validate nested extra-feature conditions."""
        if not isinstance(self.radius_of_gyration, RfDiffusion2RadiusOfGyrationConditionConfig):
            self.radius_of_gyration = RfDiffusion2RadiusOfGyrationConditionConfig(dict(self.radius_of_gyration))
        if not isinstance(self.relative_sasa, RfDiffusion2RelativeSasaConditionConfig):
            self.relative_sasa = RfDiffusion2RelativeSasaConditionConfig(dict(self.relative_sasa))
        self._validate_keys()
        super().validate()
        self.radius_of_gyration.validate()
        self.relative_sasa.validate()


class RfDiffusion2PreprocessConfig(_RfDiffusion2Config):
    r"""
    Configure the RFdiffusion2 input feature schema.

    Attributes:
        use_cbeta_pair_distance: Whether template pair distances use virtual C-beta.
        template_pair_channels: Width of template pair features (must be 68).
        structure_self_conditioning: Whether structure self-conditioning is enabled.
        extra_features: Extra per-token geometry and time feature schema.
        randomize_frames: Whether frame randomization is requested (unsupported when true).
        sidechain_input: Whether diffused side-chain torsion inputs are enabled (unsupported).
        seq_self_cond: Whether sequence self-conditioning is enabled (unsupported).
    """

    use_cbeta_pair_distance: bool = True
    template_pair_channels: int = 68
    structure_self_conditioning: bool = False
    extra_features: RfDiffusion2ExtraFeatureParamsConfig = RfDiffusion2ExtraFeatureParamsConfig()
    randomize_frames: bool = False
    sidechain_input: bool = False
    seq_self_cond: bool = False

    @property
    def template_token_classes(self) -> int:
        r"""Number of canonical template token classes."""
        return len(TOKENS)

    @property
    def single_feature_channels(self) -> int:
        r"""Number of template single channels: canonical token classes, confidence, and extras."""
        return self.template_token_classes + 1 + self.extra_features.channels

    @property
    def template_single_channels(self) -> int:
        r"""Total width of the template single-feature tensor."""
        return self.single_feature_channels

    def validate(self) -> None:
        r"""Validate fixed template feature widths and the extra-feature schema."""
        if not isinstance(self.extra_features, RfDiffusion2ExtraFeatureParamsConfig):
            self.extra_features = RfDiffusion2ExtraFeatureParamsConfig(dict(self.extra_features))
        self._validate_keys()
        super().validate()
        if self.template_pair_channels != 68:
            fail(
                "value_invalid",
                RequestRef("template_pair_channels", str(self.template_pair_channels)),
                expected=68,
            )
        if self.randomize_frames:
            fail(
                "model_capacity",
                RequestRef("randomize_frames", "True"),
                reason="frame randomization is not represented",
            )
        if self.sidechain_input:
            fail("model_capacity", RequestRef("sidechain_input", "True"), reason="sidechain input is not represented")
        if self.seq_self_cond:
            fail(
                "model_capacity",
                RequestRef("seq_self_cond", "True"),
                reason="sequence self-conditioning is not represented",
            )
        self.extra_features.validate()


class RfDiffusion2ProcessorConfig(_RfDiffusion2Config):
    r"""
    Configure RFdiffusion2 input preparation.

    Attributes:
        seed: Seed used to embed missing reference conformers.
        preprocess: Input feature schema realized by the processor.
        timestep: Default normalized flow time stored on prepared features.
    """

    seed: int = 0
    preprocess: RfDiffusion2PreprocessConfig = RfDiffusion2PreprocessConfig()
    timestep: float = 0.0

    def validate(self) -> None:
        r"""Validate the preprocessing schema, seed, and default normalized flow time."""
        if not isinstance(self.preprocess, RfDiffusion2PreprocessConfig):
            self.preprocess = RfDiffusion2PreprocessConfig(dict(self.preprocess))
        self._validate_keys()
        super().validate()
        self.preprocess.validate()
        if self.seed < 0:
            fail("value_invalid", RequestRef("seed", str(self.seed)), minimum=0)
        if not 0.0 <= self.timestep <= 1.0:
            fail(
                "value_invalid",
                RequestRef("timestep", str(self.timestep)),
                minimum=0.0,
                maximum=1.0,
            )


class RfDiffusion2InferenceConfig(_RfDiffusion2Config):
    r"""
    Configure RFdiffusion2 inference defaults.

    Attributes:
        num_recycles: Number of trunk recycling cycles.
        structure_self_conditioning: Whether predicted structures condition later sampling steps.
        conditions: Inference-time extra-feature conditioning constants.
    """

    num_recycles: int = 1
    structure_self_conditioning: bool = False
    conditions: RfDiffusion2ConditionsConfig = RfDiffusion2ConditionsConfig()

    def validate(self) -> None:
        r"""Validate the recycle count, self-conditioning flag, and feature conditions."""
        if not isinstance(self.conditions, RfDiffusion2ConditionsConfig):
            self.conditions = RfDiffusion2ConditionsConfig(dict(self.conditions))
        self._validate_keys()
        super().validate()
        if self.num_recycles < 1:
            fail("value_invalid", RequestRef("num_recycles", str(self.num_recycles)), minimum=1)
        self.conditions.validate()


class RfDiffusion2Config(_RfDiffusion2Config):
    r"""
    Configure the [`RfDiffusion2Model`][ofoldx.models.rfdiffusion2.RfDiffusion2Model] graph.

    Attributes:
        model: Three-track trunk architecture.
        diffuser: Flow-matching diffusion process.
        preprocess: Input feature schema.
        inference: Inference defaults.

    Examples:
        >>> from ofoldx.models.rfdiffusion2 import RfDiffusion2Config
        >>> config = RfDiffusion2Config()
        >>> config.preprocess.single_feature_channels
        107
    """

    model: RfDiffusion2ModelConfig = RfDiffusion2ModelConfig()
    diffuser: RfDiffusion2DiffuserConfig = RfDiffusion2DiffuserConfig()
    preprocess: RfDiffusion2PreprocessConfig = RfDiffusion2PreprocessConfig()
    inference: RfDiffusion2InferenceConfig = RfDiffusion2InferenceConfig()

    def validate(self) -> None:
        r"""Validate coupled architectural, feature, and diffusion settings."""
        if not isinstance(self.model, RfDiffusion2ModelConfig):
            self.model = RfDiffusion2ModelConfig(dict(self.model))
        if not isinstance(self.diffuser, RfDiffusion2DiffuserConfig):
            self.diffuser = RfDiffusion2DiffuserConfig(dict(self.diffuser))
        if not isinstance(self.preprocess, RfDiffusion2PreprocessConfig):
            self.preprocess = RfDiffusion2PreprocessConfig(dict(self.preprocess))
        if not isinstance(self.inference, RfDiffusion2InferenceConfig):
            self.inference = RfDiffusion2InferenceConfig(dict(self.inference))
        self._validate_keys()
        super().validate()
        self.model.validate()
        self.diffuser.validate()
        self.preprocess.validate()
        self.inference.validate()
        if self.preprocess.structure_self_conditioning or self.inference.structure_self_conditioning:
            self.preprocess.structure_self_conditioning = True
            self.inference.structure_self_conditioning = True
