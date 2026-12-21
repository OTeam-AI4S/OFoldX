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

r"""Configuration for RFdiffusion All-Atom."""

from __future__ import annotations

from typing import Literal

from chanfig import Config

from ...chemistry.payload import ChemistryProfile
from ...chemistry.profile import element_chemistry_row_start, element_class_count, get_chem_data
from ...data.tokenization import TOKENS
from ...errors import RequestRef, fail

#: Canonical chemistry element token names appended to the sequence vocabulary for ligand atom tokens.
_CHEMISTRY = get_chem_data(ChemistryProfile.ALL_ATOM_CIF_TRP)
_ELEMENT_ROW_START = element_chemistry_row_start()
_ELEMENT_ROW_NAMES = tuple(
    str(name).strip() for name in _CHEMISTRY.num2aa[_ELEMENT_ROW_START : _ELEMENT_ROW_START + element_class_count()]
)
RFDIFFUSIONAA_ELEMENT_TOKENS: tuple[str, ...] = tuple(f"<{name}>" for name in _ELEMENT_ROW_NAMES)
#: Combined embedding vocabulary: 72 canonical sequence classes followed by 47 element classes.
RFDIFFUSIONAA_EMBEDDING_TOKENS: tuple[str, ...] = (*TOKENS, *RFDIFFUSIONAA_ELEMENT_TOKENS)
#: Number of rows in the combined token/element embedding tables.
RFDIFFUSIONAA_EMBEDDING_TOKEN_CLASSES: int = len(RFDIFFUSIONAA_EMBEDDING_TOKENS)
#: Number of canonical sequence classes used by the sequence head and public outputs.
RFDIFFUSIONAA_SEQUENCE_TOKEN_CLASSES: int = len(TOKENS)
#: Sentinel element index marking non-element tokens in the per-token element-index field.
RFDIFFUSIONAA_NO_ELEMENT_TOKEN: int = len(RFDIFFUSIONAA_ELEMENT_TOKENS)
#: Offset of the first element row in the combined embedding vocabulary.
RFDIFFUSIONAA_ELEMENT_TOKEN_OFFSET: int = len(TOKENS)
#: Number of learned canonical element/token classes appended after ``TOKENS``.
RFDIFFUSIONAA_ELEMENT_TOKEN_COUNT: int = len(RFDIFFUSIONAA_ELEMENT_TOKENS)


class RfDiffusionAASe3Config(Config):
    r"""
    Configure one SE(3)-Transformer stack in the structure track.

    Attributes:
        num_blocks: Number of equivariant graph-attention layers.
        hidden_size: Channels per irreducible representation.
        num_degrees: Maximum representation degree plus one.
        num_attention_heads: Number of equivariant attention heads.
        channel_reduction_factor: Channel divisor for intermediate projections.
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
        r"""Validate SE(3)-Transformer widths and dynamic ranges."""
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


class RfDiffusionAAModelConfig(Config):
    r"""
    Configure the RFdiffusion All-Atom denoiser network.

    Attributes:
        symmetrize_repeats: Whether repeat symmetry is applied to template features.
        repeat_length: Repeat unit length when symmetrizing repeats.
        symmetry_subsample_k: Symmetry neighbour radius for subunit pairing.
        symmetry_method: Symmetry block reduction method (``"mean"`` or ``"max"``).
        main_repeat_block: Main repeat block index.
        copy_main_repeat_template: Whether the main template repeat block is copied across repeats.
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
        recycling_type: Recycling mode (``"msa_pair"`` or ``"all"``).
        lennard_jones_linear: Linear switching parameter of the Lennard-Jones potential.
        se3: Structure-track SE(3)-Transformer configuration.
        refiner_se3: Refinement SE(3)-Transformer configuration.
        use_chiral_gradients: Whether chirality gradients are supplied to the refiner.
        use_lennard_jones_gradients: Whether Lennard-Jones gradients are supplied to the refiner.
        use_atom_frames: Whether small-molecule atom frames replace backbone frames.
        use_same_chain: Whether pair features receive same-chain indicators.
        enable_same_chain: Whether same-chain masking is active.
        refinement_top_k: Number of graph neighbours for refinement.
        get_quaternion: Whether the encoder also returns per-block quaternions.
        freeze_track_motif: Whether the structure track keeps motif coordinates fixed.
        assert_single_sequence_input: Whether input shapes are asserted for single-sequence inference.
        fit: Whether symmetric fitting is enabled.
        translation_scale: Translation scale for symmetry fitting.
    """

    symmetrize_repeats: bool = False
    repeat_length: int | None = None
    symmetry_subsample_k: int | None = None
    symmetry_method: Literal["mean", "max"] = "mean"
    main_repeat_block: int | None = None
    copy_main_repeat_template: bool = False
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
    dropout: float = 0.0
    recycling_type: Literal["msa_pair", "all"] = "all"
    lennard_jones_linear: float = 0.75
    se3: RfDiffusionAASe3Config = RfDiffusionAASe3Config()
    refiner_se3: RfDiffusionAASe3Config = RfDiffusionAASe3Config({"num_blocks": 2})
    use_chiral_gradients: bool = True
    use_lennard_jones_gradients: bool = True
    use_atom_frames: bool = True
    use_same_chain: bool = True
    enable_same_chain: bool = True
    refinement_top_k: int = 64
    get_quaternion: bool = False
    freeze_track_motif: bool = False
    assert_single_sequence_input: bool = False
    fit: bool = False
    translation_scale: float = 1.0
    num_finetune_blocks: int = 0
    template_dropout: float = 0.25

    def validate(self) -> None:
        r"""Validate architectural widths, block counts, and symmetry options."""
        if not isinstance(self.se3, RfDiffusionAASe3Config):
            self.se3 = RfDiffusionAASe3Config(dict(self.se3))
        if not isinstance(self.refiner_se3, RfDiffusionAASe3Config):
            self.refiner_se3 = RfDiffusionAASe3Config(dict(self.refiner_se3))
        super().validate()
        for name in ("num_extra_blocks", "num_main_blocks", "num_refinement_blocks"):
            if getattr(self, name) < 0:
                fail("value_invalid", RequestRef(name, str(getattr(self, name))), minimum=0)
        if self.num_extra_blocks + self.num_main_blocks < 1:
            fail(
                "value_invalid",
                RequestRef("num_main_blocks", str(self.num_main_blocks)),
                required="at least one extra or main block",
            )
        for name in (
            "msa_size",
            "extra_msa_size",
            "pair_size",
            "template_size",
            "num_msa_attention_heads",
            "num_pair_attention_heads",
            "num_template_attention_heads",
            "template_hidden_size",
            "refinement_top_k",
        ):
            if getattr(self, name) < 1:
                fail("value_invalid", RequestRef(name, str(getattr(self, name))), minimum=1)
        if self.hidden_size < 2:
            fail("value_invalid", RequestRef("hidden_size", str(self.hidden_size)), minimum=2)
        if not 0.0 <= self.dropout < 1.0:
            fail("value_invalid", RequestRef("dropout", str(self.dropout)))
        if self.recycling_type not in {"msa_pair", "all"}:
            fail("value_invalid", RequestRef("recycling_type", str(self.recycling_type)))
        if self.symmetry_method not in {"mean", "max"}:
            fail("value_invalid", RequestRef("symmetry_method", str(self.symmetry_method)))
        if self.enable_same_chain and not self.use_same_chain:
            fail(
                "value_invalid",
                RequestRef("enable_same_chain", str(self.enable_same_chain)),
                invariant="requires_use_same_chain",
            )
        if self.symmetrize_repeats:
            if self.repeat_length is None or self.repeat_length < 1:
                fail("value_invalid", RequestRef("repeat_length", str(self.repeat_length)), minimum=1)
            if self.symmetry_subsample_k is None or self.symmetry_subsample_k < 0:
                fail("value_invalid", RequestRef("symmetry_subsample_k", str(self.symmetry_subsample_k)), minimum=0)
        elif self.repeat_length is not None and self.repeat_length < 1:
            fail("value_invalid", RequestRef("repeat_length", str(self.repeat_length)), minimum=1)
        if self.copy_main_repeat_template:
            if not self.symmetrize_repeats:
                fail("value_invalid", RequestRef("copy_main_repeat_template", str(self.copy_main_repeat_template)))
            if self.main_repeat_block is None or self.main_repeat_block < 0:
                fail(
                    "value_invalid",
                    RequestRef("main_repeat_block", str(self.main_repeat_block)),
                    minimum=0,
                )
        elif self.main_repeat_block is not None and self.main_repeat_block < 0:
            fail("value_invalid", RequestRef("main_repeat_block", str(self.main_repeat_block)), minimum=0)
        if self.translation_scale < 0.0:
            fail("value_invalid", RequestRef("translation_scale", str(self.translation_scale)), minimum=0.0)
        if self.num_finetune_blocks != 0:
            fail(
                "value_invalid",
                RequestRef("num_finetune_blocks", str(self.num_finetune_blocks)),
                expected=0,
            )
        if self.template_dropout != 0.25:
            fail(
                "value_invalid",
                RequestRef("template_dropout", str(self.template_dropout)),
                expected=0.25,
            )
        self.se3.validate()
        self.refiner_se3.validate()


class RfDiffusionAADiffuserConfig(Config):
    r"""
    Configure the forward and reverse diffusion processes.

    Attributes:
        num_timesteps: Number of discrete diffusion timesteps.
        beta_initial: Initial Euclidean variance.
        beta_final: Final Euclidean variance.
        translation_schedule_type: Euclidean variance schedule type.
        rotation_schedule_type: Rotation variance schedule type.
        so3_type: Rotation diffusion process (``"igso3"`` or ``"slerp"``).
        coordinate_scale: Coordinate scaling factor used during diffusion.
        amino_acid_decode_steps: Number of autoregressive sequence decoding steps.
        partial_t: Optional partial-diffusion initial timestep.
        min_rotation_beta: Minimum rotation schedule beta.
        max_rotation_beta: Maximum rotation schedule beta.
        min_rotation_sigma: Minimum rotation noise scale.
        max_rotation_sigma: Maximum rotation noise scale for exponential schedules.
        truncation_level: Fourier truncation level of the IGSO(3) density.
    """

    num_timesteps: int = 200
    beta_initial: float = 1e-2
    beta_final: float = 7e-2
    translation_schedule_type: Literal["linear"] = "linear"
    rotation_schedule_type: Literal["linear", "exponential"] = "linear"
    so3_type: Literal["igso3", "slerp"] = "igso3"
    chi_type: Literal["interp", "circular", "wrapped_normal"] = "interp"
    coordinate_scale: float = 0.25
    amino_acid_decode_steps: int = 0
    partial_t: int | None = None
    min_rotation_beta: float = 1.5
    max_rotation_beta: float = 2.5
    min_rotation_sigma: float = 0.02
    max_rotation_sigma: float = 1.5
    truncation_level: int = 2000

    def validate(self) -> None:
        r"""Validate diffusion schedule and coordinate scale values."""
        super().validate()
        if self.num_timesteps < 1:
            fail("value_invalid", RequestRef("num_timesteps", str(self.num_timesteps)), minimum=1)
        if self.beta_initial <= 0.0 or self.beta_final <= 0.0:
            fail("value_invalid", RequestRef("beta_initial", str(self.beta_initial)))
        if self.coordinate_scale <= 0.0:
            fail("value_invalid", RequestRef("coordinate_scale", str(self.coordinate_scale)))
        if self.amino_acid_decode_steps < 0:
            fail(
                "value_invalid",
                RequestRef("amino_acid_decode_steps", str(self.amino_acid_decode_steps)),
                minimum=0,
            )
        if self.min_rotation_sigma <= 0.0 or self.max_rotation_sigma <= 0.0:
            fail("value_invalid", RequestRef("min_rotation_sigma", str(self.min_rotation_sigma)))
        if self.min_rotation_sigma > self.max_rotation_sigma:
            fail("value_invalid", RequestRef("min_rotation_sigma", str(self.min_rotation_sigma)))
        if self.min_rotation_beta <= 0.0 or self.max_rotation_beta < self.min_rotation_beta:
            fail("value_invalid", RequestRef("max_rotation_beta", str(self.max_rotation_beta)))
        if self.translation_schedule_type != "linear":
            fail("value_invalid", RequestRef("translation_schedule_type", str(self.translation_schedule_type)))
        if self.rotation_schedule_type not in {"linear", "exponential"}:
            fail("value_invalid", RequestRef("rotation_schedule_type", str(self.rotation_schedule_type)))
        if self.so3_type not in {"igso3", "slerp"}:
            fail("value_invalid", RequestRef("so3_type", str(self.so3_type)))
        if self.partial_t is not None and not 1 <= self.partial_t <= self.num_timesteps:
            fail("value_invalid", RequestRef("partial_t", str(self.partial_t)))
        if self.chi_type not in {"interp", "circular", "wrapped_normal"}:
            fail("value_invalid", RequestRef("chi_type", str(self.chi_type)))
        if self.truncation_level < 1:
            fail("value_invalid", RequestRef("truncation_level", str(self.truncation_level)), minimum=1)


class RfDiffusionAASeqDiffuserConfig(Config):
    r"""
    Configure legacy sequence-diffusion metadata recovered during checkpoint conversion.

    Attributes:
        num_timesteps: Number of sequence-diffusion timesteps.
        beta_initial: Initial sequence-diffusion beta.
        beta_final: Final sequence-diffusion beta.
        schedule_type: Sequence-diffusion beta schedule name.
        loss_type: Sequence-diffusion loss name.
        seqdiff: Optional legacy sequence-diffusion process name (unsupported when not ``None``).
    """

    num_timesteps: int = 200
    beta_initial: float = 0.001
    beta_final: float = 0.1
    schedule_type: str = "cosine"
    loss_type: str = "l2_loss"
    seqdiff: str | None = None

    def validate(self) -> None:
        r"""Validate recovered legacy sequence-diffusion metadata."""
        super().validate()
        if self.num_timesteps < 1:
            fail("value_invalid", RequestRef("num_timesteps", str(self.num_timesteps)), minimum=1)
        if self.beta_initial <= 0.0 or self.beta_final <= 0.0:
            fail("value_invalid", RequestRef("beta_initial", str(self.beta_initial)))
        if self.seqdiff is not None:
            fail("value_invalid", RequestRef("seqdiff", str(self.seqdiff)), expected=None)


class RfDiffusionAAPreprocessConfig(Config):
    r"""
    Configure the denoiser input feature schema.

    Attributes:
        sidechain_input: Whether diffused side-chain torsion inputs are enabled.
        motif_sidechain_input: Whether fixed-motif side-chain coordinates are provided.
        sequence_decode: Whether residue identities are decoded autoregressively.
        prob_self_cond: Probability of structure self-conditioning during training.
        str_self_cond: Whether structure self-conditioning is enabled.
        seq_self_cond: Whether sequence self-conditioning is enabled.
        predict_previous: Whether previous-step prediction is enabled.
        template_single_channels: Number of template single features on the canonical token axis.
        template_pair_channels: Number of template pair features.
        additional_template_single_channels: Additional single-feature channels appended by downstream tasks.
    """

    sidechain_input: bool = False
    motif_sidechain_input: bool = True
    sequence_decode: bool = True
    prob_self_cond: float = 0.5
    str_self_cond: bool = True
    seq_self_cond: bool = False
    predict_previous: bool = False
    new_self_cond: bool = True
    template_single_channels: int = len(TOKENS) + 1
    template_pair_channels: int = 68
    additional_template_single_channels: int = 0

    @property
    def clustered_msa_channels(self) -> int:
        r"""Width of the clustered MSA input feature tensor on the canonical sequence axis."""
        return 2 * len(TOKENS) + 4

    @property
    def extra_msa_channels(self) -> int:
        r"""Width of the extra MSA input feature tensor on the canonical sequence axis."""
        return len(TOKENS) + 3

    @property
    def total_template_single_channels(self) -> int:
        r"""Total width of the template single-feature tensor."""
        return self.template_single_channels + self.additional_template_single_channels

    @property
    def template_torsion_channels(self) -> int:
        r"""Width of the flattened template torsion-and-mask feature tensor."""
        return 3 * get_chem_data(ChemistryProfile.ALL_ATOM_CIF_TRP).NTOTALDOFS

    def validate(self) -> None:
        r"""Validate template channel widths and self-conditioning range."""
        super().validate()
        if self.template_single_channels != len(TOKENS) + 1:
            fail(
                "value_invalid",
                RequestRef("template_single_channels", str(self.template_single_channels)),
                expected=len(TOKENS) + 1,
            )
        if self.template_pair_channels != 68:
            fail(
                "value_invalid",
                RequestRef("template_pair_channels", str(self.template_pair_channels)),
                expected=68,
            )
        if self.additional_template_single_channels < 0:
            fail(
                "value_invalid",
                RequestRef(
                    "additional_template_single_channels",
                    str(self.additional_template_single_channels),
                ),
                minimum=0,
            )
        if not 0.0 <= self.prob_self_cond <= 1.0:
            fail("value_invalid", RequestRef("prob_self_cond", str(self.prob_self_cond)))
        if self.sidechain_input:
            fail("model_capacity", RequestRef("sidechain_input", "True"), reason="sidechain input is not represented")
        if self.seq_self_cond:
            fail(
                "model_capacity",
                RequestRef("seq_self_cond", "True"),
                reason="sequence self-conditioning is not represented",
            )
        if self.predict_previous:
            fail(
                "model_capacity",
                RequestRef("predict_previous", "True"),
                reason="previous-step prediction is not represented",
            )
        if not self.new_self_cond:
            fail(
                "model_capacity",
                RequestRef("new_self_cond", "False"),
                reason="legacy self-conditioning is not represented",
            )


class RfDiffusionAAInferenceConfig(Config):
    r"""
    Configure inference-time sampling and sequence decoding.

    Attributes:
        num_recycles: Number of trunk recycling iterations.
        sampling_temperature: Temperature of residue sampling.
        align_motif: Whether each denoising step aligns the motif.
        structure_self_conditioning: Whether predicted structures self-condition later steps.
        final_step: Final reverse timestep.
        contig_as_guidepost: Whether termini are erased to match guidepost training.
        translation_noise_scale: Translation noise scale.
        rotation_noise_scale: Rotation noise scale.
    """

    num_recycles: int = 1
    sampling_temperature: float = 1e-5
    align_motif: bool = False
    structure_self_conditioning: bool = True
    final_step: int = 1
    contig_as_guidepost: bool = False
    translation_noise_scale: float = 1.0
    rotation_noise_scale: float = 1.0

    def validate(self) -> None:
        r"""Validate sampling and decoding defaults."""
        super().validate()
        if self.num_recycles < 1:
            fail("value_invalid", RequestRef("num_recycles", str(self.num_recycles)), minimum=1)
        if self.sampling_temperature <= 0.0:
            fail("value_invalid", RequestRef("sampling_temperature", str(self.sampling_temperature)))
        if self.final_step < 1:
            fail("value_invalid", RequestRef("final_step", str(self.final_step)), minimum=1)
        for name in ("translation_noise_scale", "rotation_noise_scale"):
            if getattr(self, name) < 0.0:
                fail("value_invalid", RequestRef(name, str(getattr(self, name))), minimum=0.0)


class RfDiffusionAAConfig(Config):
    r"""
    Configure the [`RfDiffusionAAModel`][ofoldx.models.rfdiffusionaa.RfDiffusionAAModel] graph.

    Attributes:
        model: RFdiffusion All-Atom denoiser architecture.
        diffuser: Forward and reverse diffusion process.
        seq_diffuser: Legacy sequence-diffusion metadata recovered from checkpoints.
        preprocess: Denoiser input feature schema.
        inference: Sampling and decoding defaults.

    Examples:
        >>> from ofoldx.models.rfdiffusionaa import RfDiffusionAAConfig
        >>> config = RfDiffusionAAConfig()
        >>> config.model.num_main_blocks
        32
    """

    model: RfDiffusionAAModelConfig = RfDiffusionAAModelConfig()
    diffuser: RfDiffusionAADiffuserConfig = RfDiffusionAADiffuserConfig()
    seq_diffuser: RfDiffusionAASeqDiffuserConfig = RfDiffusionAASeqDiffuserConfig()
    preprocess: RfDiffusionAAPreprocessConfig = RfDiffusionAAPreprocessConfig()
    inference: RfDiffusionAAInferenceConfig = RfDiffusionAAInferenceConfig()

    def validate(self) -> None:
        r"""Validate the complete configuration graph."""
        if not isinstance(self.model, RfDiffusionAAModelConfig):
            self.model = RfDiffusionAAModelConfig(dict(self.model))
        if not isinstance(self.diffuser, RfDiffusionAADiffuserConfig):
            self.diffuser = RfDiffusionAADiffuserConfig(dict(self.diffuser))
        if not isinstance(self.seq_diffuser, RfDiffusionAASeqDiffuserConfig):
            self.seq_diffuser = RfDiffusionAASeqDiffuserConfig(dict(self.seq_diffuser))
        if not isinstance(self.preprocess, RfDiffusionAAPreprocessConfig):
            self.preprocess = RfDiffusionAAPreprocessConfig(dict(self.preprocess))
        if not isinstance(self.inference, RfDiffusionAAInferenceConfig):
            self.inference = RfDiffusionAAInferenceConfig(dict(self.inference))
        super().validate()
        self.model.validate()
        self.diffuser.validate()
        self.seq_diffuser.validate()
        self.preprocess.validate()
        self.inference.validate()
        if self.inference.final_step > self.diffuser.num_timesteps:
            fail(
                "value_invalid",
                RequestRef("inference.final_step", str(self.inference.final_step)),
                maximum=self.diffuser.num_timesteps,
            )


class RfDiffusionAAProcessorConfig(Config):
    r"""
    Configure RFdiffusion All-Atom input processing.

    Attributes:
        seed: Seed used to embed missing reference conformers.
        preprocess: Denoiser input feature schema realized by the processor.
        num_timesteps: Total diffusion timesteps used to encode structure confidence.
    """

    seed: int = 0
    preprocess: RfDiffusionAAPreprocessConfig = RfDiffusionAAPreprocessConfig()
    num_timesteps: int = 200

    def validate(self) -> None:
        r"""Validate processor feature schema and timestep count."""
        if not isinstance(self.preprocess, RfDiffusionAAPreprocessConfig):
            self.preprocess = RfDiffusionAAPreprocessConfig(dict(self.preprocess))
        super().validate()
        self.preprocess.validate()
        if self.seed < 0:
            fail("value_invalid", RequestRef("seed", str(self.seed)), minimum=0)
        if self.num_timesteps < 1:
            fail("value_invalid", RequestRef("num_timesteps", str(self.num_timesteps)), minimum=1)
