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

r"""Checkpoint conversion for AlphaFold 2."""

from __future__ import annotations

import io
import re
import tarfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from os import PathLike
from pathlib import Path
from typing import Any, BinaryIO, cast

import numpy as np
import torch
from torch import Tensor

from ...data import residue_constants
from ...data.tokenization import TOKENS
from ...errors import RequestRef, SourceRef, fail
from ..convert import ConvertConfig, canonical_word_embeddings, save_repository
from .config import AlphaFold2Config, AlphaFold2InitialGuessConfig, AlphaFold2MsaConfig, AlphaFold2MultimerConfig
from .model import AlphaFold2InitialGuessModel, AlphaFold2Model, AlphaFold2MultimerModel
from .pipeline import (
    AlphaFold2Casp14Pipeline,
    AlphaFold2InitialGuessPipeline,
    AlphaFold2MultimerPipeline,
    AlphaFold2Pipeline,
)
from .processor import AlphaFold2InitialGuessProcessor, AlphaFold2MultimerProcessor, AlphaFold2Processor

_OPENFOLD_TEMPLATE_PREFIXES = (
    "template_angle_embedder.",
    "template_pair_embedder.",
    "template_pair_stack.",
    "template_pointwise_att.",
)


class AlphaFold2ConvertConfig(ConvertConfig):
    r"""Configuration for converting AlphaFold 2 checkpoints into OFoldX repositories."""

    source: str = "deepmind"
    model_name: str | None = None
    casp14: bool = False
    casp14_five_model: bool = False
    initial_guess: bool = False


def convert_alphafold2_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    source: str = "deepmind",
    model_name: str | None = None,
    casp14: bool = False,
    repo_id: str | None = None,
    push_to_hub: bool | None = None,
    token: str | None = None,
    private: bool = False,
) -> None:
    r"""
    Convert an AlphaFold 2 checkpoint and write an OFoldX repository.

    Args:
        checkpoint_path: Path to the source checkpoint.
        output_dir: Path to the local output repository.
        source: Source checkpoint format, ``"deepmind"`` or ``"openfold"``.
        model_name: Optional model name to select from a DeepMind checkpoint.
        casp14: Whether to use eight input ensembles for the monomer model.
        repo_id: Optional Hub repository to upload after writing locally.
        push_to_hub: Whether to upload the saved repository to ``repo_id``.
        token: Optional Hugging Face token.
        private: Whether a newly created Hub repository is private.

    Notes:
        The saved processor and pipeline match the monomer or multimer checkpoint architecture.
    """
    model = convert_alphafold2_model(
        checkpoint_path,
        source=source,
        model_name=model_name,
        casp14=casp14,
    )
    # The source converters reshape/transpose released tensors into views whose
    # storage safetensors cannot serialize directly.
    alphafold2_own_parameter_storage(model)

    pipeline: AlphaFold2Pipeline | AlphaFold2MultimerPipeline
    if isinstance(model, AlphaFold2MultimerModel):
        pipeline = AlphaFold2MultimerPipeline(
            model=model,
            processor=AlphaFold2MultimerProcessor.from_model(model),
        )
    else:
        pipeline = AlphaFold2Pipeline(
            model=model,
            processor=AlphaFold2Processor.from_model(model),
        )
    save_repository(
        pipeline,
        output_dir,
        repo_id=repo_id,
        push_to_hub=push_to_hub,
        token=token,
        private=private,
    )


def convert_alphafold2_casp14_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    repo_id: str | None = None,
    push_to_hub: bool | None = None,
    token: str | None = None,
    private: bool = False,
) -> None:
    r"""
    Convert the fixed five official CASP14 checkpoints into one repository.

    ``checkpoint_path`` must contain the official DeepMind ``model_1`` through
    ``model_5`` parameter members. Each Model retains the ordinary
    ``alphafold2`` architecture and persists the released eight-input-ensemble
    configuration. Child Pipelines occupy the matching ``model_1`` through
    ``model_5`` directories, each with its own Pipeline marker.

    Args:
        checkpoint_path: Official DeepMind parameter directory or tar containing
            ``model_1`` through ``model_5``.
        output_dir: Local composite repository.
        repo_id: Optional Hub repository to upload after the local write.
        push_to_hub: Whether to upload the saved repository to ``repo_id``.
        token: Optional Hugging Face token.
        private: Whether a newly created Hub repository is private.
    """
    models: list[AlphaFold2Model] = []
    for model_name in ("model_1", "model_2", "model_3", "model_4", "model_5"):
        model = convert_alphafold2_model(
            checkpoint_path,
            source="deepmind",
            model_name=model_name,
            casp14=True,
        )
        assert isinstance(model, AlphaFold2Model)
        alphafold2_own_parameter_storage(model)
        models.append(model)
    model_1, model_2, model_3, model_4, model_5 = models

    save_repository(
        AlphaFold2Casp14Pipeline(
            model_1=AlphaFold2Pipeline(
                model=model_1,
                processor=AlphaFold2Processor.from_model(model_1),
            ),
            model_2=AlphaFold2Pipeline(
                model=model_2,
                processor=AlphaFold2Processor.from_model(model_2),
            ),
            model_3=AlphaFold2Pipeline(
                model=model_3,
                processor=AlphaFold2Processor.from_model(model_3),
            ),
            model_4=AlphaFold2Pipeline(
                model=model_4,
                processor=AlphaFold2Processor.from_model(model_4),
            ),
            model_5=AlphaFold2Pipeline(
                model=model_5,
                processor=AlphaFold2Processor.from_model(model_5),
            ),
        ),
        output_dir,
        repo_id=repo_id,
        push_to_hub=push_to_hub,
        token=token,
        private=private,
    )


def convert_alphafold2_initial_guess_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    repo_id: str | None = None,
    push_to_hub: bool | None = None,
    token: str | None = None,
    private: bool = False,
) -> None:
    r"""
    Convert the released AF2-IG pTM checkpoint into its distinct repository pair.

    Args:
        checkpoint_path: Official DeepMind NPZ, params directory, or parameter tar.
        output_dir: Local output repository.
        repo_id: Optional Hub repository to upload after the local write.
        push_to_hub: Whether to upload the saved repository to ``repo_id``.
        token: Optional Hugging Face token.
        private: Whether a newly created Hub repository is private.
    """
    model = convert_alphafold2_initial_guess_model(
        checkpoint_path,
    )
    alphafold2_own_parameter_storage(model)
    save_repository(
        AlphaFold2InitialGuessPipeline(
            model=model,
            processor=AlphaFold2InitialGuessProcessor.from_model(model),
        ),
        output_dir,
        repo_id=repo_id,
        push_to_hub=push_to_hub,
        token=token,
        private=private,
    )


def convert_alphafold2_model(
    checkpoint_path: str | PathLike[str],
    *,
    source: str = "deepmind",
    model_name: str | None = None,
    casp14: bool = False,
    msa_config: AlphaFold2MsaConfig | None = None,
) -> AlphaFold2Model | AlphaFold2MultimerModel:
    r"""
    Convert an AlphaFold 2 checkpoint and return the loaded model.

    Args:
        checkpoint_path: Path to the source checkpoint.
        source: Source checkpoint format, ``"deepmind"`` or ``"openfold"``.
        model_name: Optional model name to select from a DeepMind checkpoint.
        casp14: Whether to use eight input ensembles for the monomer model.
        msa_config: Optional monomer MSA feature policy.

    Returns:
        The monomer or multimer model with strictly loaded weights.

    Notes:
        Source-specific conversion rules are implemented in this module.
    """
    source = source.lower()
    if source == "deepmind":
        model = _convert_deepmind_alphafold2_checkpoint(
            checkpoint_path,
            model_name=model_name,
            msa_config=msa_config,
        )
    elif source == "openfold":
        if model_name is not None:
            fail("value_invalid", RequestRef("model_name", model_name))
        model = _convert_openfold_checkpoint(checkpoint_path, msa_config=msa_config)
    else:
        fail("value_invalid", RequestRef("source", source))
    if casp14:
        if isinstance(model, AlphaFold2MultimerModel):
            fail("value_invalid", RequestRef("casp14", "multimer model"))
        model.config.num_ensembles = 8
    return model


def convert_alphafold2_initial_guess_model(
    checkpoint_path: str | PathLike[str],
) -> AlphaFold2InitialGuessModel:
    r"""
    Strict-load the released ``model_1_ptm`` weights into the initial-guess graph.

    The target module has the ordinary pTM parameter topology. Its distinct
    Config, Input, Processor, and Pipeline encode the first-recycle coordinate
    state and target--binder template-pair equation without adding a mode to
    [`AlphaFold2Model`][].

    Args:
        checkpoint_path: Official DeepMind NPZ, params directory, or parameter tar.

    Returns:
        The initial-guess model with strictly loaded weights.
    """
    source_model = _convert_deepmind_alphafold2_checkpoint(
        checkpoint_path,
        model_name="model_1_ptm",
    )
    with torch.device("meta"):
        model = AlphaFold2InitialGuessModel(AlphaFold2InitialGuessConfig())
    model.load_state_dict(source_model.state_dict(), strict=True, assign=True)
    return model


def translate_alphafold2_state(
    model: AlphaFold2Model | AlphaFold2InitialGuessModel | AlphaFold2MultimerModel,
    reference_state: Mapping[str, Tensor],
) -> dict[str, Tensor]:
    r"""
    Translate a DeepMind Haiku or OpenFold parameter mapping into a native AlphaFold 2 state dict.

    Args:
        model: Target AlphaFold 2 model instance defining monomer vs. multimer layout.
        reference_state: Source parameter mapping (official Haiku ``scope//name`` or OpenFold PyTorch keys).

    Returns:
        Native state dict matching ``model``.
    """
    if isinstance(model, AlphaFold2MultimerModel):
        return _convert_official_multimer_state_dict(reference_state)
    if not reference_state or any("//" in key for key in reference_state):
        return _convert_official_alphafold2_state_dict(reference_state)
    return _convert_openfold_alphafold2_state_dict(reference_state)


def alphafold2_own_parameter_storage(
    model: AlphaFold2Model | AlphaFold2InitialGuessModel | AlphaFold2MultimerModel,
) -> None:
    r"""Give every converted parameter independent contiguous storage for safetensors."""
    owned = {
        name: tensor.detach().clone(memory_format=torch.contiguous_format)
        for name, tensor in model.state_dict().items()
    }
    model.load_state_dict(owned, strict=True, assign=True)


def _as_openfold_tensor_state(value: object) -> Mapping[str, Tensor] | None:
    if not isinstance(value, Mapping) or not value:
        return None
    if all(isinstance(key, str) and isinstance(tensor, Tensor) for key, tensor in value.items()):
        return cast(Mapping[str, Tensor], value)
    return None


def _select_openfold_inference_state(checkpoint: object) -> Mapping[str, Tensor]:
    r"""Select the inference weights from one released or training OpenFold checkpoint."""
    if not isinstance(checkpoint, Mapping):
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="mapping"))

    ema = checkpoint.get("ema")
    if isinstance(ema, Mapping):
        for key in ("params", "state_dict"):
            state = _as_openfold_tensor_state(ema.get(key))
            if state is not None:
                return state
        state = _as_openfold_tensor_state(ema)
        if state is not None:
            return state

    for key in ("state_dict", "model_state_dict", "model", "params"):
        state = _as_openfold_tensor_state(checkpoint.get(key))
        if state is not None:
            return state
    state = _as_openfold_tensor_state(checkpoint)
    if state is not None:
        return state
    fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="state_dict"))


def _convert_openfold_checkpoint(
    checkpoint_path: str | PathLike[str],
    *,
    msa_config: AlphaFold2MsaConfig | None,
) -> AlphaFold2Model:
    checkpoint = torch.load(Path(checkpoint_path).expanduser(), map_location="cpu", weights_only=True)
    state = _select_openfold_inference_state(checkpoint)
    config = AlphaFold2Config(
        {
            "heads": {"predicted_aligned_error": {"enabled": any(key.startswith("aux_heads.tm.") for key in state)}},
            "template": {} if any(key.startswith(_OPENFOLD_TEMPLATE_PREFIXES) for key in state) else None,
        }
    )
    if msa_config is not None:
        config.msa = msa_config
    with torch.device("meta"):
        model = AlphaFold2Model(config)
    converted = translate_alphafold2_state(model, state)
    model.load_state_dict(converted, strict=True, assign=True)
    return model


# ---------------------------------------------------------------------------
# Official DeepMind AlphaFold 2 conversion.

# Official DeepMind AlphaFold 2 parameters are distributed as ``params_*.npz`` files in
# ``alphafold_params_2022-12-06.tar``. The archive keys follow the upstream Haiku
# flat-parameter convention ``scope//name``. Conversion finds the selected model, loads the
# NPZ without pickle, normalizes the flat Haiku names into OFoldX-style tensor keys, converts
# common Haiku dense/attention/outer-product layouts into PyTorch-style layouts, and strictly
# loads them into the PyTorch AlphaFold 2 model.

# Monomer and pTM parameters strict-load into ``AlphaFold2Model``. AF-Multimer checkpoints use
# their distinct feature/model graph below.


_SOURCE_RESIDUES = (*residue_constants.AMINO_ACID_ONE_LETTER_CODES, "X")


_SOURCE_TEMPLATE_ALPHABET = (*_SOURCE_RESIDUES, "-")


_SOURCE_MSA_ALPHABET = (*_SOURCE_RESIDUES, "-", "<mask>")


_SOURCE_TEMPLATE_ALIASES = {token: "X" for token in TOKENS if token not in _SOURCE_TEMPLATE_ALPHABET}


_MODEL_NAME_RE = re.compile(r"^model_[1-5](?:_ptm|_multimer(?:_v[23])?)?$")


_MONOMER_MSA_LIMITS = {
    "model_1": (508, 5120),
    "model_2": (508, 1024),
    "model_3": (512, 5120),
    "model_4": (512, 5120),
    "model_5": (512, 1024),
    "model_1_ptm": (508, 5120),
    "model_2_ptm": (508, 1024),
    "model_3_ptm": (512, 5120),
    "model_4_ptm": (512, 5120),
    "model_5_ptm": (512, 1024),
}


_PARAMETER_NAME_MAP = {
    "weights": ("weight",),
    "scale": ("weight",),
    "offset": ("bias",),
    "bias": ("bias",),
    "query_w": ("query_projection", "weight"),
    "key_w": ("key_projection", "weight"),
    "value_w": ("value_projection", "weight"),
    "gating_w": ("gate_projection", "weight"),
    "gating_b": ("gate_projection", "bias"),
    "output_w": ("output_projection", "weight"),
    "output_b": ("output_projection", "bias"),
}


_HEAD_SCOPE_MAP = {
    "distogram_head": "distogram_head",
    "experimentally_resolved_head": "experimentally_resolved_head",
    "masked_msa_head": "masked_msa_head",
    "predicted_aligned_error_head": "predicted_aligned_error_head",
    "predicted_lddt_head": "predicted_lddt_head",
}


_INPUT_EMBEDDING_SCOPE_MAP = {
    "preprocess_1d": "token_projection",
    "preprocess_msa": "msa_projection",
    "left_single": "pair_left_projection",
    "right_single": "pair_right_projection",
    "relpos_projection": "relative_position_projection",
    # Official AF2 has this typo in the Haiku module name.
    "pair_activiations": "relative_position_projection",
}


_TEMPLATE_PROJECTION_SCOPE_MAP = {
    "embedding2d": "template_pair_projection",
    "template_pair_embedding_0": "distogram_projection",
    "template_pair_embedding_1": "pseudo_beta_mask_projection",
    "template_pair_embedding_2": "column_residue_type_projection",
    "template_pair_embedding_3": "row_residue_type_projection",
    "template_pair_embedding_4": "unit_vector_x_projection",
    "template_pair_embedding_5": "unit_vector_y_projection",
    "template_pair_embedding_6": "unit_vector_z_projection",
    "template_pair_embedding_7": "backbone_pair_mask_projection",
    "template_pair_embedding_8": "query_pair_projection",
    "output_linear": "output_projection",
}


_STRUCTURE_PROJECTION_SCOPE_MAP = {
    "q_scalar": "query_scalar_projection",
    "kv_scalar": "key_value_scalar_projection",
    "q_point_local": "query_point_projection",
    "kv_point_local": "key_value_point_projection",
    "attention_2d": "pair_bias_projection",
    "q_scalar_projection": "query_scalar_projection",
    "k_scalar_projection": "key_scalar_projection",
    "v_scalar_projection": "value_scalar_projection",
    "q_point_projection": "query_point_projection",
    "k_point_projection": "key_point_projection",
    "v_point_projection": "value_point_projection",
}


_STRUCTURE_SCOPE_MAP = {
    "single_layer_norm": "single_norm",
    "pair_layer_norm": "pair_norm",
    "initial_projection": "input_projection",
    "attention_layer_norm": "attention_norm",
    "transition_layer_norm": "transition_norm",
}


_RECYCLING_SCOPE_MAP = {
    "prev_pos_linear": "previous_positions_projection",
    "prev_msa_first_row_norm": "previous_msa_first_row_norm",
    "prev_pair_norm": "previous_pair_norm",
}


_STACK_SCOPE_MAP = {
    "outer_product_mean": ("outer_product_mean",),
    "layer_norm_input": ("layer_norm_input",),
    "input_layer_norm": ("input_norm",),
    "output_layer_norm": ("output_norm",),
    "transition1": ("feed_forward", "input_projection"),
    "transition2": ("feed_forward", "output_projection"),
    "msa_row_attention_with_pair_bias": ("msa_stack", "msa_row_attention_with_pair_bias"),
    "msa_column_attention": ("msa_stack", "msa_column_attention"),
    "msa_column_global_attention": ("msa_stack", "msa_column_global_attention"),
    "msa_transition": ("msa_stack", "transition"),
    "triangle_multiplication_outgoing": ("pair_stack", "triangle_multiplication_outgoing"),
    "triangle_multiplication_incoming": ("pair_stack", "triangle_multiplication_incoming"),
    "triangle_attention_starting_node": ("pair_stack", "triangle_attention_starting_node"),
    "triangle_attention_ending_node": ("pair_stack", "triangle_attention_ending_node"),
    "pair_transition": ("pair_stack", "transition"),
    "query_norm": ("query_norm",),
    "feat_2d_norm": ("pair_norm",),
    "layer_norm": ("layer_norm",),
    "center_layer_norm": ("center_layer_norm",),
    "left_gate": ("left_gate",),
    "right_gate": ("right_gate",),
    "gating_linear": ("gating_linear",),
    "attention": ("attention", "projection"),
    "single_template_embedding": ("single_template_embedder",),
}


# Child-leaf renames for the unified ``TriangleMultiplication``: the shared bias-free module names its
# submodules ``input_norm``/``output_norm``/``left_gate_projection``/``right_gate_projection``/
# ``gate_projection`` (the official Haiku scope uses ``layer_norm_input``/``center_layer_norm``/
# ``left_gate``/``right_gate``/``gating_linear``). For the *incoming* update the shared module fixes the
# canonical einsum ``"...kih,...kjh->...ijh"`` (left owns row ``i``, right owns column ``j``), so the
# left/right value and gate projections must swap to reproduce DeepMind's own ``"...kjc,...kic->..."``
# incoming contraction. Outgoing loads straight through.
_TRIANGLE_MULTIPLICATION_CHILD_MAP = {
    "layer_norm_input": "input_norm",
    "center_layer_norm": "output_norm",
    "left_projection": "left_projection",
    "right_projection": "right_projection",
    "left_gate": "left_gate_projection",
    "right_gate": "right_gate_projection",
    "output_projection": "output_projection",
    "gating_linear": "gate_projection",
}


_TRIANGLE_MULTIPLICATION_CHILD_MAP_SWAPPED = {
    **_TRIANGLE_MULTIPLICATION_CHILD_MAP,
    "left_projection": "right_projection",
    "right_projection": "left_projection",
    "left_gate": "right_gate_projection",
    "right_gate": "left_gate_projection",
}


# Child renames for native attention state trees. Source modules reuse
# ``feat_2d_weights`` for different pair-bias projections, so parent scope owns the mapping.
_TRIANGLE_ATTENTION_PARENTS = frozenset({"triangle_attention_starting_node", "triangle_attention_ending_node"})


_TRIANGLE_ATTENTION_CHILD_MAP = {"query_norm": "pair_norm", "feat_2d_weights": "bias_projection"}


_MSA_ROW_ATTENTION_CHILD_MAP = {"feat_2d_weights": "pair_bias_projection"}


# Official DeepMind AlphaFold-Multimer checkpoint conversion.
#
# AF-Multimer parameters ship as ``params_model_{1..5}_multimer_v3.npz`` inside
# ``alphafold_params_2022-12-06.tar``. They share the flat Haiku ``scope//name``
# convention with the monomer parameters, so the multimer path reuses the monomer tensor
# layout conversion and stacked-tensor expansion and only overrides the scope
# normalization that differs on the multimer surface: the chain-relative input
# embedder (``position_activations``), the multimer template embedder, the source
# 22-class masked-MSA head, and the interface-TM head.
#
# VALIDATED: the official multimer Haiku module names for the chain-relative input
# embedder and the multimer template embedder are confirmed against the real
# ``params_model_1_multimer_v3`` release -- ``load_state_dict(strict=True, assign=True)``
# loads all 5062 native parameters from the 330 official tensors with zero missing,
# unexpected, or shape-mismatched keys, and the converted model reproduces the OpenFold
# >= 2.0 multimer forward to fp32 round-off (single / pair rel-L2 ~3e-7 at matched recycle
# count). ``load_state_dict(strict=True, assign=True)`` remains the sole key/shape authority.

_MULTIMER_INPUT_EMBEDDING_SCOPE_MAP = {
    "position_activations": "relative_position_projection",
    "preprocess_1d": "token_projection",
    "preprocess_msa": "msa_projection",
    "left_single": "pair_left_projection",
    "right_single": "pair_right_projection",
}


_MULTIMER_MSA_LIMITS = {
    "model_1_multimer": (252, 1152),
    "model_2_multimer": (252, 1152),
    "model_3_multimer": (252, 1152),
    "model_4_multimer": (252, 1152),
    "model_5_multimer": (252, 1152),
    "model_1_multimer_v2": (252, 1152),
    "model_2_multimer_v2": (252, 1152),
    "model_3_multimer_v2": (252, 1152),
    "model_4_multimer_v2": (252, 1152),
    "model_5_multimer_v2": (252, 1152),
    "model_1_multimer_v3": (508, 2048),
    "model_2_multimer_v3": (508, 2048),
    "model_3_multimer_v3": (508, 2048),
    "model_4_multimer_v3": (508, 1152),
    "model_5_multimer_v3": (508, 1152),
}


# AF-Multimer fuses the two operands of every ``TriangleMultiplication`` into a single
# ``projection`` (2c, in) and ``gate`` (2c, in) linear, whereas the native (monomer)
# ``TriangleMultiplication`` keeps unfused ``left_projection`` / ``right_projection`` and
# ``left_gate`` / ``right_gate`` (c, in). DeepMind's fused kernel splits the projected
# activation as ``proj[..., :c]`` (left/a operand) and ``proj[..., c:]`` (right/b operand)
# and applies the same layer norms and gating, so recovering the unfused native layout is a
# pure row split of the fused output dimension -- mathematically identical, no model change.
# The two LayerNorms are also renamed (``left_norm_input`` -> ``input_norm``, ``center_norm`` ->
# ``output_norm``, the shared module's names); the fused-operand ``gating_linear`` output gate was
# already renamed to the shared ``gate_projection`` by the monomer scope normalizer's
# triangle-multiplication post-pass, and ``output_projection`` shares its name. This applies uniformly
# to the Evoformer, extra-MSA, and multimer template pair stacks, all of which reuse the native module.
#
# The unified ``TriangleMultiplication`` fixes the operand order (left owns row ``i``, right owns
# column ``j``) with the canonical incoming einsum ``"...kih,...kjh->...ijh"``. DeepMind's fused
# ``projection``/``gate`` split ``proj[:c]`` = operand ``a`` and ``proj[c:]`` = operand ``b``; the
# outgoing update loads ``a``->left, ``b``->right, while the incoming update swaps ``a``->right,
# ``b``->left (value and gate together) to reproduce DeepMind's ``"...kjc,...kic->..."`` incoming
# contraction.
_TRIANGLE_MULTIPLICATION_SCOPES = (
    "triangle_multiplication_outgoing",
    "triangle_multiplication_incoming",
)


_TRIANGLE_RENAME = {"left_norm_input": "input_norm", "center_norm": "output_norm"}


_TRIANGLE_SPLIT_OUTGOING = {
    "projection": ("left_projection", "right_projection"),
    "gate": ("left_gate_projection", "right_gate_projection"),
}


_TRIANGLE_SPLIT_INCOMING = {
    "projection": ("right_projection", "left_projection"),
    "gate": ("right_gate_projection", "left_gate_projection"),
}


def _load_alphafold2_params(
    params_path: str | PathLike[str],
    *,
    model_name: str | None = None,
) -> dict[str, Tensor]:
    r"""
    Load one official AlphaFold 2 parameter file as PyTorch tensors.

    ``params_path`` may be a direct ``.npz`` file, a DeepMind download directory
    containing ``params/params_*.npz``, or the downloaded
    ``alphafold_params_2022-12-06.tar`` archive. When the path contains more than
    one model file, ``model_name`` selects the desired one.

    Args:
        params_path: Direct NPZ file, params directory, download root, or tar archive.
        model_name: Official model id such as ``"model_1"`` or ``"model_1_ptm"``.

    Returns:
        Mapping from official flat Haiku key to tensor.

    Raises:
        InvalidRequestError: ``value_invalid`` if the path/model selection does not identify exactly one
            official parameter file or the path is not an official AF2 params file.
    """
    params, _ = _load_official_alphafold2_params(params_path, model_name=model_name)
    return params


def _convert_deepmind_alphafold2_checkpoint(
    checkpoint_path: str | PathLike[str],
    *,
    model_name: str | None = None,
    msa_config: AlphaFold2MsaConfig | None = None,
) -> AlphaFold2Model | AlphaFold2MultimerModel:
    r"""
    Convert official AlphaFold 2 parameters into a strict-loaded native model.

    Args:
        checkpoint_path: Official AF2 NPZ, params directory/download root, or tar archive.
        model_name: Official model id when ``checkpoint_path`` contains multiple models.
        dtype: Optional dtype for floating-point converted tensors.
        msa_config: Optional monomer MSA feature policy applied before Model construction.

    Returns:
        The converted, strict-loaded model.
    """
    params, resolved_model_name = _load_official_alphafold2_params(checkpoint_path, model_name=model_name)
    if _model_family(resolved_model_name) == "multimer":
        if msa_config is not None:
            fail("value_invalid", RequestRef("msa_config", resolved_model_name))
        # AF-Multimer uses a separate registered model/processor pair with the shared trunk;
        # its converter builds AlphaFold2MultimerConfig/AlphaFold2MultimerModel and
        # applies the multimer key normalization.
        return _convert_deepmind_multimer_checkpoint(
            params,
            model_name=resolved_model_name,
        )
    converted = _convert_official_alphafold2_state_dict(params)

    model_config = AlphaFold2Config(_model_config_overrides(resolved_model_name))
    if msa_config is not None:
        model_config.msa = msa_config
    with torch.device("meta"):
        model = AlphaFold2Model(model_config)
    model.load_state_dict(converted, strict=True, assign=True)
    return model


def _convert_official_alphafold2_state_dict(
    params: Mapping[str, Tensor],
) -> dict[str, Tensor]:
    r"""
    Normalize official flat Haiku AF2 parameter names to OFoldX-style tensor keys.

    Haiku dense weights store input channels before output channels, and AF2's
    hand-written attention/outer-product modules use parameter names such as
    ``query_w`` and ``output_w``. The converter rewrites the known layouts into
    PyTorch-style ``out, in`` matrices where the target module shape is known.

    Args:
        params: Official ``scope//name`` tensor mapping.

    Returns:
        Converted state dict preserving all tensors under normalized keys.

    Raises:
        ContradictionError: ``checkpoint_invalid`` if a source key is malformed or two source keys collide after
            normalization.
    """
    converted: dict[str, Tensor] = {}
    for source_key, tensor in params.items():
        target_key = _normalize_official_param_key(source_key)
        target = _convert_official_tensor(source_key, tensor)
        expanded = _expand_stacked_tensor(source_key, target_key, tensor, target)
        for expanded_key, expanded_tensor in expanded.items():
            if expanded_key in converted:
                fail(
                    "checkpoint_invalid", SourceRef("checkpoint", 0, item=expanded_key)
                )  # several official tensors map to it
            converted[expanded_key] = expanded_tensor
    return _convert_alphafold2_input_state_dict(converted)


def _convert_official_tensor(key: str, tensor: Tensor) -> Tensor:
    r"""Convert one official tensor value to PyTorch layout where the mapping is known."""
    _, name = _split_official_param_key(key)
    is_global_column_attention = "msa_column_global_attention" in key
    if name in {"query_w", "gating_w"} and tensor.ndim == 4:
        return tensor.permute(0, 2, 3, 1).reshape(tensor.shape[0], tensor.shape[2] * tensor.shape[3], tensor.shape[1])
    if name in {"key_w", "value_w"} and tensor.ndim == 4:
        return tensor.permute(0, 2, 3, 1).reshape(tensor.shape[0], tensor.shape[2] * tensor.shape[3], tensor.shape[1])
    if is_global_column_attention and name in {"key_w", "value_w"} and tensor.ndim == 3:
        return tensor.transpose(-1, -2).contiguous()
    if name in {"query_w", "key_w", "value_w", "gating_w"} and tensor.ndim == 3:
        return tensor.permute(1, 2, 0).reshape(tensor.shape[1] * tensor.shape[2], tensor.shape[0]).contiguous()
    if name in {"query_w", "key_w", "value_w", "gating_w", "output_w"} and tensor.ndim == 2:
        return tensor.transpose(-1, -2).contiguous()
    if name == "output_w" and tensor.ndim == 4:
        return tensor.permute(0, 3, 1, 2).reshape(tensor.shape[0], tensor.shape[3], tensor.shape[1] * tensor.shape[2])
    if name == "output_w" and tensor.ndim == 3:
        return tensor.permute(2, 0, 1).reshape(tensor.shape[2], tensor.shape[0] * tensor.shape[1]).contiguous()
    if name in {"gating_b"} and tensor.ndim == 3:
        return tensor.reshape(tensor.shape[0], -1).contiguous()
    if name in {"gating_b"} and tensor.ndim == 2:
        return tensor.reshape(-1).contiguous()
    if name in {"feat_2d_weights"} and tensor.ndim == 3:
        return tensor.transpose(-1, -2).contiguous()
    if name in {"feat_2d_weights"} and tensor.ndim == 2:
        return tensor.transpose(-1, -2).contiguous()
    if name == "weights" and tensor.ndim >= 2:
        return tensor.transpose(-1, -2).contiguous()
    return tensor.contiguous()


def _normalize_official_param_key(key: str) -> str:
    r"""Return the normalized OFoldX-style key for one official AF2 flat Haiku key."""
    scope, name = _split_official_param_key(key)
    parts = [part for part in scope.split("/") if part]
    if parts[:2] == ["alphafold", "alphafold_iteration"]:
        parts = parts[2:]
    elif parts[:1] == ["alphafold"]:
        parts = parts[1:]
    normalized_parts = _normalize_scope_parts(parts)
    combined = _rename_attention_children([*normalized_parts, *_normalize_parameter_parts(name)])
    return ".".join(combined)


def _official_param_filename(model_name: str) -> str:
    r"""
    Return the official NPZ filename for an AlphaFold 2 model ID.

    Args:
        model_name: Official model ID such as ``"model_1"`` or ``"model_1_multimer_v3"``.

    Returns:
        Official parameter archive filename ``"params_<model_name>.npz"``.
    """
    _validate_model_name(model_name)
    return f"params_{model_name}.npz"


def _convert_deepmind_multimer_checkpoint(
    params: Mapping[str, Tensor],
    *,
    model_name: str,
) -> AlphaFold2MultimerModel:
    r"""
    Convert official AlphaFold-Multimer parameters into a strict-loaded native model.

    Args:
        params: Mapping from official flat Haiku parameter keys to tensors.
        model_name: Official multimer model ID setting MSA limits and template configuration.

    Returns:
        The converted, strict-loaded [`AlphaFold2MultimerModel`][].
    """
    converted = _convert_official_multimer_state_dict(params)
    model_config = AlphaFold2MultimerConfig(_multimer_config_overrides(model_name))
    with torch.device("meta"):
        model = AlphaFold2MultimerModel(model_config)
    model.load_state_dict(converted, strict=True, assign=True)
    return model


def _convert_official_multimer_state_dict(
    params: Mapping[str, Tensor],
) -> dict[str, Tensor]:
    r"""
    Normalize official flat Haiku AF-Multimer parameter names to native tensor keys.

    Args:
        params: Mapping from official flat Haiku parameter keys to tensors.

    Returns:
        Native [`AlphaFold2MultimerModel`][] state dictionary.
    """
    converted: dict[str, Tensor] = {}
    for source_key, tensor in params.items():
        target_key = _normalize_multimer_param_key(source_key)
        target = _convert_multimer_tensor(source_key, tensor)
        expanded = _expand_stacked_tensor(source_key, target_key, tensor, target)
        for expanded_key, expanded_tensor in expanded.items():
            for final_key, final_tensor in _split_multimer_tensor(expanded_key, expanded_tensor):
                if final_key in converted:
                    fail(
                        "checkpoint_invalid", SourceRef("checkpoint", 0, item=final_key)
                    )  # several official AF-Multimer tensors map to it
                converted[final_key] = final_tensor
    return _convert_alphafold2_input_state_dict(converted, multimer=True)


def _normalize_multimer_param_key(key: str) -> str:
    r"""
    Return the normalized native key for one official AF-Multimer flat Haiku key.

    Only the chain-relative input embedder needs multimer-specific handling here;
    every other scope reuses the monomer normalization, which already maps the
    template embedder, evoformer/extra-MSA stacks, structure module, and heads.

    Args:
        key: Official flat Haiku ``scope//name`` parameter key.

    Returns:
        Normalized native dotted parameter key prior to stacked/fused splitting.
    """
    scope, name = _split_official_param_key(key)
    parts = [part for part in scope.split("/") if part]
    if parts[:2] == ["alphafold", "alphafold_iteration"]:
        parts = parts[2:]
    elif parts[:1] == ["alphafold"]:
        parts = parts[1:]
    if len(parts) >= 2 and parts[0] == "evoformer":
        # The chain-relative positional encoder ships under a Haiku ``~_relative_encoding``
        # sub-scope (``evoformer/~_relative_encoding/position_activations``); the other
        # input-embedder linears sit directly under ``evoformer``.
        embedder_part = parts[2] if parts[1] == "~_relative_encoding" and len(parts) >= 3 else parts[1]
        mapped = _MULTIMER_INPUT_EMBEDDING_SCOPE_MAP.get(embedder_part)
        if mapped is not None:
            return ".".join(["input_embeddings", mapped, *_normalize_parameter_parts(name)])
    normalized = _normalize_official_param_key(key)
    # The multimer template embedder's per-iteration pair stack ships as a bare Haiku
    # ``hk.layer_stack`` (leading layer dimension, no ``__layer_stack_no_state`` scope marker), so
    # the shared normalizer maps it to ``template_embedding_iteration.pair_stack.*`` without a
    # ``blocks.stacked`` marker. Insert it so ``_expand_stacked_tensor`` unrolls
    # the two source blocks into native ``template_pair_stack.blocks.{0,1}.*`` keys.
    if ".template_embedding_iteration.pair_stack." in normalized:
        normalized = normalized.replace(
            ".template_embedding_iteration.pair_stack.",
            ".template_embedding_iteration.blocks.stacked.pair_stack.",
        )
    return normalized


def _convert_alphafold2_input_state_dict(
    state_dict: Mapping[str, Tensor], *, multimer: bool = False
) -> dict[str, Tensor]:
    r"""
    Regenerate the released target, MSA, and template vocabularies on the canonical classes.

    Args:
        state_dict: Native state dictionary before vocabulary-column remapping.
        multimer: Whether the checkpoint uses the 22-class AF-Multimer masked-MSA vocabulary.

    Returns:
        State dictionary with vocabulary-indexed projection weights remapped to canonical token order.
    """
    converted = dict(state_dict)
    msa_key = "input_embeddings.msa_projection.weight"
    extra_key = "extra_msa_projection.weight"
    msa, extra = converted[msa_key], converted[extra_key]
    width = len(_SOURCE_MSA_ALPHABET)
    converted[msa_key] = torch.cat(
        (
            _canonical_columns(msa[:, :width], _SOURCE_MSA_ALPHABET),
            msa[:, width : width + 2],
            _canonical_columns(msa[:, width + 2 : 2 * width + 2], _SOURCE_MSA_ALPHABET),
            msa[:, 2 * width + 2 :],
        ),
        dim=1,
    ).contiguous()
    converted[extra_key] = torch.cat(
        (_canonical_columns(extra[:, :width], _SOURCE_MSA_ALPHABET), extra[:, width:]), dim=1
    ).contiguous()
    for name in ("token_projection", "pair_left_projection", "pair_right_projection"):
        key = f"input_embeddings.{name}.weight"
        weight = converted[key]
        prefix = weight.shape[1] - len(_SOURCE_RESIDUES)  # the monomer's chain-break column; none in the multimer
        converted[key] = torch.cat(
            (weight[:, :prefix], _canonical_columns(weight[:, prefix:], _SOURCE_RESIDUES)), dim=1
        ).contiguous()
    _convert_template_columns(converted)
    vocabulary = _SOURCE_TEMPLATE_ALPHABET if multimer else _SOURCE_MSA_ALPHABET
    for key in ("masked_msa_head.weight", "masked_msa_head.bias"):
        if key in converted:
            (converted[key],) = canonical_word_embeddings(converted[key], vocabulary=vocabulary)
    return converted


def _canonical_columns(weight: Tensor, vocabulary: tuple[str, ...]) -> Tensor:
    return canonical_word_embeddings(weight, vocabulary=vocabulary, dim=1)[0]


def _convert_template_columns(state_dict: dict[str, Tensor]) -> None:
    r"""Regenerate the residue columns of the monomer and multimer template projections."""
    width = len(_SOURCE_TEMPLATE_ALPHABET)
    prefix = "template_embedder.single_template_embedder."
    pair_key = prefix + "template_pair_projection.weight"
    if pair_key in state_dict:
        weight = state_dict[pair_key]
        # A unit vector and backbone-presence flag follow the two residue blocks.
        end = weight.shape[1] - 4
        start = end - 2 * width
        left, right = canonical_word_embeddings(
            weight[:, start : start + width],
            weight[:, start + width : end],
            vocabulary=_SOURCE_TEMPLATE_ALPHABET,
            aliases=_SOURCE_TEMPLATE_ALIASES,
            dim=1,
        )
        state_dict[pair_key] = torch.cat((weight[:, :start], left, right, weight[:, end:]), dim=1)
    for key in (
        prefix + "column_residue_type_projection.weight",
        prefix + "row_residue_type_projection.weight",
        "template_msa_embedder.feed_forward.input_projection.weight",
    ):
        if key in state_dict:
            weight = state_dict[key]
            (residues,) = canonical_word_embeddings(
                weight[:, :width], vocabulary=_SOURCE_TEMPLATE_ALPHABET, aliases=_SOURCE_TEMPLATE_ALIASES, dim=1
            )
            state_dict[key] = torch.cat((residues, weight[:, width:]), dim=1)


def _expand_stacked_tensor(
    source_key: str,
    target_key: str,
    source_tensor: Tensor,
    converted_tensor: Tensor,
) -> dict[str, Tensor]:
    if not _is_stacked_tensor(source_key, target_key, source_tensor):
        return {target_key: converted_tensor}
    if ".template_pair_stack.stacked.pair_stack." in target_key:
        marker = ".template_pair_stack.stacked.pair_stack."
        replacement = ".template_pair_stack.blocks.{index}."
    elif ".template_embedding_iteration.blocks.stacked.pair_stack." in target_key:
        marker = ".template_embedding_iteration.blocks.stacked.pair_stack."
        replacement = ".template_pair_stack.blocks.{index}."
    elif ".blocks.stacked." in target_key:
        marker = ".blocks.stacked."
        replacement = ".blocks.{index}."
        target_key = target_key.replace(".msa_stack.", ".msa_block.").replace(".pair_stack.", ".pair_block.")
    elif ".layers.stacked." in target_key:
        marker = ".layers.stacked."
        replacement = ".layers.{index}."
    else:
        return {target_key: converted_tensor}
    return {
        target_key.replace(marker, replacement.format(index=index)): converted_tensor[index].contiguous()
        for index in range(converted_tensor.shape[0])
    }


def _is_stacked_tensor(source_key: str, target_key: str, tensor: Tensor) -> bool:
    if not any(
        marker in target_key
        for marker in (
            ".layers.stacked.",
            ".blocks.stacked.",
            ".template_pair_stack.stacked.pair_stack.",
            ".template_embedding_iteration.blocks.stacked.pair_stack.",
        )
    ):
        return False
    _, name = _split_official_param_key(source_key)
    if name in {"query_w", "gating_w", "output_w"}:
        return tensor.ndim == 4
    if name in {"key_w", "value_w"}:
        if "msa_column_global_attention" in source_key:
            return tensor.ndim == 3
        return tensor.ndim == 4
    if name in {"feat_2d_weights", "gating_b"}:
        return tensor.ndim == 3
    if name in {"output_b", "scale", "offset", "bias"}:
        return tensor.ndim == 2
    if name == "weights":
        return tensor.ndim >= 3
    return False


def _normalize_scope_parts(parts: list[str]) -> list[str]:
    if not parts:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="scope"))
    head_scope = _HEAD_SCOPE_MAP.get(parts[0])
    if head_scope is not None:
        return _normalize_head_scope([head_scope, *parts[1:]])
    if parts[0] == "evoformer":
        return _normalize_evoformer_scope(parts[1:])
    if parts[0] == "structure_module":
        return ["structure_module", *_normalize_structure_module_scope(parts[1:])]
    return parts


def _normalize_evoformer_scope(parts: list[str]) -> list[str]:
    if not parts:
        return ["evoformer_stack"]
    input_embeddings_scope = _INPUT_EMBEDDING_SCOPE_MAP.get(parts[0])
    if input_embeddings_scope is not None:
        return ["input_embeddings", input_embeddings_scope, *_normalize_stack_scope(parts[1:])]
    recycling_scope = _RECYCLING_SCOPE_MAP.get(parts[0])
    if recycling_scope is not None:
        return ["recycling_embeddings", recycling_scope, *_normalize_stack_scope(parts[1:])]
    if parts[0] in {"extra_msa_activations", "extra_msa_projection"}:
        return ["extra_msa_projection", *_normalize_stack_scope(parts[1:])]
    if parts[0] == "single_activations":
        return ["single_projection", *_normalize_stack_scope(parts[1:])]
    if parts[0] in {"template_single_embedding", "template_projection"}:
        projection = {
            "template_single_embedding": "input_projection",
            "template_projection": "output_projection",
        }[parts[0]]
        return ["template_msa_embedder", "feed_forward", projection, *_normalize_stack_scope(parts[1:])]
    if parts[0] == "template_embedding":
        return ["template_embedder", *_normalize_stack_scope(parts[1:])]
    if parts[0] == "evoformer_iteration":
        return ["evoformer_stack", "blocks", "stacked", *_normalize_evoformer_block_scope(parts[1:])]
    if parts[0] == "extra_msa_iteration":
        return ["extra_msa_stack", "blocks", "stacked", *_normalize_evoformer_block_scope(parts[1:])]
    if parts[0] == "extra_msa_stack":
        return ["extra_msa_stack", "blocks", "stacked", *_normalize_evoformer_block_scope(parts[1:])]
    return ["evoformer_stack", *_normalize_stack_scope(parts)]


def _normalize_evoformer_block_scope(parts: list[str]) -> list[str]:
    normalized: list[str] = []
    for part in parts:
        if part == "__layer_stack_no_state":
            continue
        mapped = _STACK_SCOPE_MAP.get(part)
        if mapped is None:
            normalized.append(part)
        else:
            normalized.extend(mapped)
    for index in range(len(normalized) - 2):
        if normalized[index : index + 3] == ["msa_column_global_attention", "attention", "projection"]:
            del normalized[index + 2]
            break
    return _rename_outer_product_mean_norm(normalized)


def _normalize_stack_scope(parts: list[str]) -> list[str]:
    normalized: list[str] = []
    for part in parts:
        if part == "__layer_stack_no_state":
            normalized.append("stacked")
            continue
        template_projection = _TEMPLATE_PROJECTION_SCOPE_MAP.get(part)
        if template_projection is not None:
            normalized.append(template_projection)
            continue
        mapped = _STACK_SCOPE_MAP.get(part)
        if mapped is None:
            normalized.append(part)
        else:
            normalized.extend(mapped)
    return _rename_outer_product_mean_norm(normalized)


def _rename_outer_product_mean_norm(normalized: list[str]) -> list[str]:
    # The outer-product mean now subclasses the shared ``OuterProductMean``, whose pre-LayerNorm is
    # registered as ``msa_norm``; the official Haiku scope names it ``layer_norm_input`` (the same
    # name the triangle-multiplication norm uses, which must keep its ``layer_norm_input`` target).
    for index in range(1, len(normalized)):
        if normalized[index] == "layer_norm_input" and normalized[index - 1] == "outer_product_mean":
            normalized[index] = "msa_norm"
    return _rename_triangle_multiplication_children(normalized)


def _rename_attention_children(parts: list[str]) -> list[str]:
    for index in range(1, len(parts)):
        parent = parts[index - 1]
        if parent in _TRIANGLE_ATTENTION_PARENTS:
            parts[index] = _TRIANGLE_ATTENTION_CHILD_MAP.get(parts[index], parts[index])
        elif parent == "msa_row_attention_with_pair_bias":
            parts[index] = _MSA_ROW_ATTENTION_CHILD_MAP.get(parts[index], parts[index])
    return parts


def _rename_triangle_multiplication_children(normalized: list[str]) -> list[str]:
    for index in range(len(normalized) - 1):
        parent = normalized[index]
        if parent == "triangle_multiplication_outgoing":
            child_map = _TRIANGLE_MULTIPLICATION_CHILD_MAP
        elif parent == "triangle_multiplication_incoming":
            child_map = _TRIANGLE_MULTIPLICATION_CHILD_MAP_SWAPPED
        else:
            continue
        normalized[index + 1] = child_map.get(normalized[index + 1], normalized[index + 1])
    return normalized


def _normalize_structure_module_scope(parts: list[str]) -> list[str]:
    normalized: list[str] = []
    for part in parts:
        structure_scope = _STRUCTURE_SCOPE_MAP.get(part)
        if structure_scope is not None:
            normalized.append(structure_scope)
            continue
        projection = _STRUCTURE_PROJECTION_SCOPE_MAP.get(part)
        if projection is not None:
            normalized.append(projection)
            continue
        if part == "fold_iteration":
            normalized.append("block")
            continue
        if part == "affine_update":
            normalized.append("backbone_update")
            continue
        if part == "quat_rigid":
            normalized.append("backbone_update")
            continue
        if part == "rigid" and normalized[-1:] == ["backbone_update"]:
            normalized.append("projection")
            continue
        if part == "rigid_sidechain":
            normalized.append("sidechain")
            continue

        if part == "unnormalized_angles" and "sidechain" in normalized:
            normalized.append("angle_projection")
            continue

        transition_index = _repeated_haiku_index(part, "transition")
        if transition_index is not None and "block" in normalized and "sidechain" not in normalized:
            transition_projection = (
                ("input_projection",)
                if transition_index == 0
                else (
                    ("output_projection",)
                    if transition_index == 2
                    else ("intermediate_projections", str(transition_index - 1))
                )
            )
            normalized.extend(("transition", *transition_projection))
            continue

        input_projection_index = _repeated_haiku_index(part, "input_projection")
        if input_projection_index is not None and "sidechain" in normalized:
            normalized.extend(("input_projections", str(input_projection_index)))
            continue

        resblock1_index = _repeated_haiku_index(part, "resblock1")
        if resblock1_index is not None and "sidechain" in normalized:
            normalized.extend(("blocks", str(resblock1_index), "feed_forward", "input_projection"))
            continue

        resblock2_index = _repeated_haiku_index(part, "resblock2")
        if resblock2_index is not None and "sidechain" in normalized:
            normalized.extend(("blocks", str(resblock2_index), "feed_forward", "output_projection"))
            continue

        normalized.append(part)
    return normalized


def _repeated_haiku_index(name: str, base: str) -> int | None:
    if name == base:
        return 0
    prefix = f"{base}_"
    if name.startswith(prefix):
        suffix = name[len(prefix) :]
        if suffix.isdecimal():
            return int(suffix)
    return None


def _normalize_head_scope(parts: list[str]) -> list[str]:
    if parts[:2] == ["distogram_head", "half_logits"]:
        return ["distogram_head", "projection"]
    if parts[0] in {"experimentally_resolved_head", "masked_msa_head", "predicted_aligned_error_head"} and parts[
        1:2
    ] == ["logits"]:
        return [parts[0], *parts[2:]]
    if parts[:2] == ["predicted_lddt_head", "act_0"]:
        return ["predicted_lddt_head", "feed_forward", "input_projection", *parts[2:]]
    if parts[:2] == ["predicted_lddt_head", "act_1"]:
        return ["predicted_lddt_head", "feed_forward", "intermediate_projections", "0", *parts[2:]]
    if parts[:2] == ["predicted_lddt_head", "input_layer_norm"]:
        return ["predicted_lddt_head", "input_norm", *parts[2:]]
    if parts[:2] == ["predicted_lddt_head", "logits"]:
        return ["predicted_lddt_head", "feed_forward", "output_projection", *parts[2:]]
    return parts


def _normalize_parameter_parts(name: str) -> tuple[str, ...]:
    if name == "feat_2d_weights":
        return ("feat_2d_weights", "weight")
    parameter_parts = _PARAMETER_NAME_MAP.get(name)
    if parameter_parts is not None:
        return parameter_parts
    return (name,)


def _load_official_alphafold2_params(
    params_path: str | PathLike[str],
    *,
    model_name: str | None,
) -> tuple[dict[str, Tensor], str]:
    source_path = Path(params_path).expanduser()
    with (
        _open_official_npz(source_path, model_name=model_name) as (handle, resolved_model_name),
        np.load(handle, allow_pickle=False) as npz,
    ):
        tensors = {_key: torch.from_numpy(npz[_key]) for _key in npz.files}
    return tensors, resolved_model_name


@contextmanager
def _open_official_npz(
    source_path: Path,
    *,
    model_name: str | None,
) -> Iterator[tuple[BinaryIO, str]]:
    if model_name is not None:
        _validate_model_name(model_name)
    if source_path.is_dir():
        param_file, resolved_model_name = _select_directory_param_file(source_path, model_name=model_name)
        with param_file.open("rb") as handle:
            yield handle, resolved_model_name
        return
    if source_path.suffix == ".npz":
        resolved_model_name = model_name or _model_name_from_param_filename(source_path.name)
        _validate_model_name(resolved_model_name)
        with source_path.open("rb") as handle:
            yield handle, resolved_model_name
        return
    if source_path.is_file() and tarfile.is_tarfile(source_path):
        with tarfile.open(source_path) as archive:
            member = _select_archive_member(archive, model_name=model_name)
            extracted = archive.extractfile(member)
            if extracted is None:
                fail("checkpoint_invalid", SourceRef(str(source_path), 0, item=member.name))
            payload = extracted.read()
        resolved_model_name = _model_name_from_param_filename(Path(member.name).name)
        yield io.BytesIO(payload), resolved_model_name
        return
    fail("value_invalid", RequestRef("checkpoint_path", str(source_path)))


def _select_directory_param_file(source_path: Path, *, model_name: str | None) -> tuple[Path, str]:
    search_roots = [source_path]
    params_dir = source_path / "params"
    if params_dir.is_dir():
        search_roots.append(params_dir)
    if model_name is not None:
        filename = _official_param_filename(model_name)
        matches = [root / filename for root in search_roots if (root / filename).is_file()]
    else:
        matches = sorted({candidate for root in search_roots for candidate in root.glob("params_*.npz")})
    if len(matches) != 1:
        fail("value_invalid", RequestRef("checkpoint_path", str(source_path)), parameter_files=len(matches))
    resolved_model_name = _model_name_from_param_filename(matches[0].name)
    _validate_model_name(resolved_model_name)
    return matches[0], resolved_model_name


def _select_archive_member(archive: tarfile.TarFile, *, model_name: str | None) -> tarfile.TarInfo:
    members = [
        member
        for member in archive.getmembers()
        if member.isfile() and Path(member.name).name.startswith("params_") and Path(member.name).suffix == ".npz"
    ]
    if model_name is not None:
        filename = _official_param_filename(model_name)
        members = [member for member in members if Path(member.name).name == filename]
    if len(members) != 1:
        archive_name = archive.name.decode() if isinstance(archive.name, bytes) else str(archive.name)
        fail("value_invalid", RequestRef("checkpoint_path", archive_name), parameter_files=len(members))
    return members[0]


def _model_name_from_param_filename(filename: str) -> str:
    if not filename.startswith("params_") or not filename.endswith(".npz"):
        fail("value_invalid", RequestRef("checkpoint_path", filename))
    return filename[len("params_") : -len(".npz")]


def _validate_model_name(model_name: str) -> None:
    if not _MODEL_NAME_RE.fullmatch(model_name):
        fail("value_invalid", RequestRef("model_name", model_name))


def _split_official_param_key(key: str) -> tuple[str, str]:
    if key.count("//") != 1:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=key))
    scope, name = key.split("//", 1)
    if not scope or not name:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=key))
    return scope, name


def _model_family(model_name: str) -> str:
    if "_multimer" in model_name:
        return "multimer"
    if model_name.endswith("_ptm"):
        return "monomer_ptm"
    return "monomer"


def _model_config_overrides(model_name: str) -> dict[str, object]:
    pae_enabled = _model_family(model_name) != "monomer"
    template_enabled = _model_index(model_name) <= 2
    max_msa_clusters, max_extra_msa = _MONOMER_MSA_LIMITS[model_name]
    return {
        "heads": {"predicted_aligned_error": {"enabled": pae_enabled}},
        "msa": {
            "max_msa_clusters": max_msa_clusters,
            "max_extra_msa": max_extra_msa,
        },
        "template": {} if template_enabled else None,
    }


def _model_index(model_name: str) -> int:
    parts = model_name.split("_")
    if len(parts) < 2 or not parts[1].isdecimal():
        fail("value_invalid", RequestRef("model_name", model_name))
    return int(parts[1])


def _split_multimer_tensor(key: str, tensor: Tensor) -> list[tuple[str, Tensor]]:
    r"""Expand one fused AF-Multimer triangle-multiplication tensor into native keys."""
    parts = key.split(".")
    if len(parts) < 3 or parts[-3] not in _TRIANGLE_MULTIPLICATION_SCOPES:
        return [(key, tensor)]
    module, param = parts[-2], parts[-1]  # e.g. ("projection", "weight")
    prefix = ".".join(parts[:-2])
    rename = _TRIANGLE_RENAME.get(module)
    if rename is not None:
        return [(f"{prefix}.{rename}.{param}", tensor)]
    split_map = _TRIANGLE_SPLIT_INCOMING if parts[-3].endswith("_incoming") else _TRIANGLE_SPLIT_OUTGOING
    split = split_map.get(module)
    if split is None:
        return [(key, tensor)]
    if tensor.shape[0] % 2 != 0:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=key))
    half = tensor.shape[0] // 2
    first, second = split
    return [
        (f"{prefix}.{first}.{param}", tensor[:half].contiguous()),
        (f"{prefix}.{second}.{param}", tensor[half:].contiguous()),
    ]


def _convert_multimer_tensor(source_key: str, tensor: Tensor) -> Tensor:
    r"""Convert one official multimer tensor, reshaping multimer IPA and single-input template projections."""
    _, name = _split_official_param_key(source_key)
    is_scalar_projection = source_key.endswith("_scalar_projection//weights")
    is_point_projection = "_point_projection/point_projection" in source_key
    if is_scalar_projection and tensor.ndim == 3:
        return tensor.reshape(tensor.shape[0], -1).transpose(0, 1).contiguous()
    if is_point_projection and name == "weights" and tensor.ndim == 3:
        return tensor.reshape(tensor.shape[0], -1).transpose(0, 1).contiguous()
    if is_point_projection and name == "bias" and tensor.ndim == 2:
        return tensor.reshape(-1).contiguous()
    # AF-Multimer's single-input template pair embedders (pseudo-beta mask, backbone unit
    # vector x/y/z, backbone-pair mask) store their weights with the singleton input axis
    # squeezed to shape ``(c_out,)``; restore the native ``Linear`` ``(c_out, 1)`` layout.
    if "template_pair_embedding_" in source_key and name == "weights" and tensor.ndim == 1:
        return tensor.reshape(-1, 1).contiguous()
    return _convert_official_tensor(source_key, tensor)


def _multimer_config_overrides(model_name: str) -> dict[str, object]:
    r"""Return the released MSA limits, template path, and interface-TM head."""
    max_msa_clusters, max_extra_msa = _MULTIMER_MSA_LIMITS[model_name]
    return {
        "heads": {"predicted_aligned_error": {"enabled": True}},
        "msa": {
            "max_msa_clusters": max_msa_clusters,
            "max_extra_msa": max_extra_msa,
        },
        "template": {},
    }


# ---------------------------------------------------------------------------
# OpenFold AlphaFold 2 conversion.

# OpenFold checkpoints are not a separate OFoldX architecture. They are another source format
# for the AlphaFold 2 architecture; this section owns the source-specific load and
# key-normalization path.


_BLOCK_KEY_RE = re.compile(r"^(evoformer|extra_msa_stack)\.blocks\.(\d+)\.(.+)$")
_TEMPLATE_BLOCK_KEY_RE = re.compile(r"^template_pair_stack\.blocks\.(\d+)\.(.+)$")
_ATTENTION_PROJECTION_MAP = {
    "linear_q": "query_projection",
    "linear_k": "key_projection",
    "linear_v": "value_projection",
    "linear_o": "output_projection",
    "linear_g": "gate_projection",
}
_TOP_LEVEL_PREFIX_MAP = {
    "input_embedder.linear_tf_m.": "input_embeddings.token_projection.",
    "input_embedder.linear_msa_m.": "input_embeddings.msa_projection.",
    "input_embedder.linear_tf_z_i.": "input_embeddings.pair_left_projection.",
    "input_embedder.linear_tf_z_j.": "input_embeddings.pair_right_projection.",
    "input_embedder.linear_relpos.": "input_embeddings.relative_position_projection.",
    "recycling_embedder.linear.": "recycling_embeddings.previous_positions_projection.",
    "recycling_embedder.layer_norm_m.": "recycling_embeddings.previous_msa_first_row_norm.",
    "recycling_embedder.layer_norm_z.": "recycling_embeddings.previous_pair_norm.",
    "extra_msa_embedder.linear.": "extra_msa_projection.",
    "evoformer.linear.": "single_projection.",
    "template_angle_embedder.linear_1.": "template_msa_embedder.feed_forward.input_projection.",
    "template_angle_embedder.linear_2.": "template_msa_embedder.feed_forward.output_projection.",
    "template_pair_embedder.linear.": "template_embedder.single_template_embedder.template_pair_projection.",
    "template_pair_stack.layer_norm.": "template_embedder.single_template_embedder.output_norm.",
    "aux_heads.distogram.linear.": "distogram_head.projection.",
    "aux_heads.masked_msa.linear.": "masked_msa_head.",
    "aux_heads.experimentally_resolved.linear.": "experimentally_resolved_head.",
    "aux_heads.tm.linear.": "predicted_aligned_error_head.",
    "aux_heads.plddt.layer_norm.": "predicted_lddt_head.input_norm.",
    "aux_heads.plddt.linear_1.": "predicted_lddt_head.feed_forward.input_projection.",
    "aux_heads.plddt.linear_2.": "predicted_lddt_head.feed_forward.intermediate_projections.0.",
    "aux_heads.plddt.linear_3.": "predicted_lddt_head.feed_forward.output_projection.",
}
_STRUCTURE_PREFIX_MAP = {
    "structure_module.layer_norm_s.": "structure_module.single_norm.",
    "structure_module.linear_in.": "structure_module.input_projection.",
    "structure_module.layer_norm_z.": "structure_module.pair_norm.",
    "structure_module.ipa.head_weights": ("structure_module.block.invariant_point_attention.trainable_point_weights"),
    "structure_module.ipa.linear_q.": "structure_module.block.invariant_point_attention.query_scalar_projection.",
    "structure_module.ipa.linear_kv.": "structure_module.block.invariant_point_attention.key_value_scalar_projection.",
    "structure_module.ipa.linear_q_points.": (
        "structure_module.block.invariant_point_attention.query_point_projection."
    ),
    "structure_module.ipa.linear_kv_points.": (
        "structure_module.block.invariant_point_attention.key_value_point_projection."
    ),
    "structure_module.ipa.linear_b.": "structure_module.block.invariant_point_attention.pair_bias_projection.",
    "structure_module.ipa.linear_out.": ("structure_module.block.invariant_point_attention.output_projection."),
    "structure_module.layer_norm_ipa.": "structure_module.block.attention_norm.",
    "structure_module.transition.layer_norm.": "structure_module.block.transition_norm.",
    "structure_module.bb_update.linear.": "structure_module.block.backbone_update.",
    "structure_module.angle_resnet.linear_in.": "structure_module.block.sidechain.input_projections.0.",
    "structure_module.angle_resnet.linear_initial.": "structure_module.block.sidechain.input_projections.1.",
    "structure_module.angle_resnet.linear_out.": "structure_module.block.sidechain.angle_projection.",
}


def _convert_openfold_alphafold2_checkpoint(
    checkpoint_path: str | PathLike[str],
) -> AlphaFold2Model:
    r"""Convert an OpenFold AlphaFold 2 checkpoint into a strict-loaded native model."""
    state = _load_openfold_checkpoint(checkpoint_path)
    converted = _convert_openfold_alphafold2_state_dict(state)

    model_config = AlphaFold2Config(
        {
            "heads": {"predicted_aligned_error": {"enabled": any(key.startswith("aux_heads.tm.") for key in state)}},
            "template": {} if _has_template_parameters(state) else None,
        }
    )
    with torch.device("meta"):
        model = AlphaFold2Model(model_config)
    model.load_state_dict(converted, strict=True, assign=True)
    return model


def _convert_openfold_alphafold2_state_dict(
    state_dict: Mapping[str, Tensor],
) -> dict[str, Tensor]:
    r"""
    Translate OpenFold PyTorch state-dict keys to OFoldX AlphaFold2Model keys.

    OpenFold tensors are already stored in PyTorch layout, so conversion is a
    deterministic module-name aliasing pass rather than a layout transpose.
    """
    converted: dict[str, Tensor] = {}
    for source_key, tensor in state_dict.items():
        if not isinstance(tensor, Tensor):
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
        target_key = _normalize_openfold_state_key(source_key)
        target = tensor.detach().cpu().contiguous()
        if target_key in converted:
            fail(
                "checkpoint_invalid", SourceRef("checkpoint", 0, item=target_key)
            )  # several OpenFold tensors map to it
        converted[target_key] = target
    return _convert_alphafold2_input_state_dict(converted)


def _normalize_openfold_state_key(key: str) -> str:
    r"""Return the OFoldX state-dict key corresponding to one OpenFold tensor key."""
    mapped = _replace_prefix(key, _TOP_LEVEL_PREFIX_MAP)
    if mapped is not None:
        return mapped

    structure_key = _normalize_structure_module_key(key)
    if structure_key is not None:
        return structure_key

    if key.startswith("template_pointwise_att.mha."):
        suffix = key.removeprefix("template_pointwise_att.mha.")
        return "template_embedder.attention.projection." + _normalize_attention_projection_key(suffix)

    template_match = _TEMPLATE_BLOCK_KEY_RE.fullmatch(key)
    if template_match is not None:
        block_index, rest = template_match.groups()
        return (
            "template_embedder.single_template_embedder.template_pair_stack.blocks."
            f"{block_index}.{_normalize_pair_stack_key(rest, transition_name='transition')}"
        )

    block_match = _BLOCK_KEY_RE.fullmatch(key)
    if block_match is not None:
        stack_name, block_index, rest = block_match.groups()
        return _normalize_evoformer_block_key(stack_name, block_index, rest)

    fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=key))


def _load_openfold_checkpoint(
    checkpoint_path: str | PathLike[str],
) -> Mapping[str, Tensor]:
    source_path = Path(checkpoint_path)
    checkpoint = torch.load(source_path, map_location="cpu", weights_only=True)
    return cast(Mapping[str, Tensor], _select_state_dict(checkpoint))


def _normalize_evoformer_block_key(stack_name: str, block_index: str, rest: str) -> str:
    stack_name = "evoformer_stack" if stack_name == "evoformer" else stack_name
    block_prefix = f"{stack_name}.blocks.{block_index}"
    if rest.startswith("msa_att_row."):
        return f"{block_prefix}.msa_block.msa_row_attention_with_pair_bias." + _normalize_msa_row_key(
            rest.removeprefix("msa_att_row.")
        )
    if rest.startswith("msa_att_col._msa_att."):
        return f"{block_prefix}.msa_block.msa_column_attention." + _normalize_msa_column_attention_key(
            rest.removeprefix("msa_att_col._msa_att.")
        )
    if rest.startswith("msa_att_col.layer_norm_m."):
        suffix = rest.removeprefix("msa_att_col.layer_norm_m.")
        return f"{block_prefix}.msa_block.msa_column_global_attention.query_norm.{suffix}"
    if rest.startswith("msa_att_col.global_attention."):
        suffix = rest.removeprefix("msa_att_col.global_attention.")
        return f"{block_prefix}.msa_block.msa_column_global_attention.attention." + _normalize_attention_projection_key(
            suffix
        )
    if rest.startswith("core.outer_product_mean."):
        return f"{block_prefix}.outer_product_mean." + _normalize_outer_product_mean_key(
            rest.removeprefix("core.outer_product_mean.")
        )
    if rest.startswith("core.msa_transition."):
        return f"{block_prefix}.msa_block.transition." + _normalize_transition_key(
            rest.removeprefix("core.msa_transition.")
        )
    if rest.startswith("core."):
        return f"{block_prefix}.pair_block.{_normalize_pair_stack_key(rest.removeprefix('core.'))}"
    fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=rest))


def _normalize_msa_row_key(rest: str) -> str:
    if rest.startswith("layer_norm_m."):
        return "query_norm." + rest.removeprefix("layer_norm_m.")
    if rest.startswith("layer_norm_z."):
        return "pair_norm." + rest.removeprefix("layer_norm_z.")
    if rest.startswith("linear_z."):
        return "pair_bias_projection." + rest.removeprefix("linear_z.")
    if rest.startswith("mha."):
        return "attention.projection." + _normalize_attention_projection_key(rest.removeprefix("mha."))
    fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=rest))


def _normalize_msa_column_attention_key(rest: str) -> str:
    if rest.startswith("layer_norm_m."):
        return "query_norm." + rest.removeprefix("layer_norm_m.")
    if rest.startswith("mha."):
        return "attention.projection." + _normalize_attention_projection_key(rest.removeprefix("mha."))
    fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=rest))


def _normalize_outer_product_mean_key(rest: str) -> str:
    return _replace_prefix_required(
        rest,
        {
            "layer_norm.": "msa_norm.",
            "linear_1.": "left_projection.",
            "linear_2.": "right_projection.",
            "linear_out.": "output_projection.",
        },
        source="OpenFold outer-product-mean key tail",
    )


def _normalize_pair_stack_key(rest: str, *, transition_name: str = "transition") -> str:
    if rest.startswith("tri_mul_out."):
        return "triangle_multiplication_outgoing." + _normalize_triangle_multiplication_key(
            rest.removeprefix("tri_mul_out."), outgoing=True
        )
    if rest.startswith("tri_mul_in."):
        return "triangle_multiplication_incoming." + _normalize_triangle_multiplication_key(
            rest.removeprefix("tri_mul_in."), outgoing=False
        )
    if rest.startswith("tri_att_start."):
        return "triangle_attention_starting_node." + _normalize_triangle_attention_key(
            rest.removeprefix("tri_att_start.")
        )
    if rest.startswith("tri_att_end."):
        return "triangle_attention_ending_node." + _normalize_triangle_attention_key(rest.removeprefix("tri_att_end."))
    if rest.startswith("pair_transition."):
        return transition_name + "." + _normalize_transition_key(rest.removeprefix("pair_transition."))
    fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=rest))


def _normalize_triangle_multiplication_key(rest: str, *, outgoing: bool) -> str:
    # The unified TriangleMultiplication fixes the operand order (left owns row ``i``, right owns
    # column ``j``) and uses the canonical incoming einsum ``"...kih,...kjh->...ijh"``. OpenFold's
    # ``a``/``b`` factors map straight through for the outgoing update, but the incoming update must
    # swap ``a`` (left) <-> ``b`` (right), value and gate together, so the canonical einsum
    # reproduces DeepMind's ``"...kjc,...kic->..."`` incoming contraction.
    if outgoing:
        left_value, right_value = "left_projection.", "right_projection."
        left_gate, right_gate = "left_gate_projection.", "right_gate_projection."
    else:
        left_value, right_value = "right_projection.", "left_projection."
        left_gate, right_gate = "right_gate_projection.", "left_gate_projection."
    return _replace_prefix_required(
        rest,
        {
            "linear_a_p.": left_value,
            "linear_b_p.": right_value,
            "linear_a_g.": left_gate,
            "linear_b_g.": right_gate,
            "linear_z.": "output_projection.",
            "linear_g.": "gate_projection.",
            "layer_norm_in.": "input_norm.",
            "layer_norm_out.": "output_norm.",
        },
        source="OpenFold triangle-multiplication key tail",
    )


def _normalize_triangle_attention_key(rest: str) -> str:
    # The unified TriangleAttention (shared bias-free module + the AlphaFold 2 subclass) registers its
    # pre-attention LayerNorm as ``pair_norm`` and its per-head triangle-bias projection as
    # ``bias_projection`` (the OpenFold names are ``layer_norm``/``linear``).
    if rest.startswith("layer_norm."):
        return "pair_norm." + rest.removeprefix("layer_norm.")
    if rest.startswith("linear."):
        return "bias_projection." + rest.removeprefix("linear.")
    if rest.startswith("mha."):
        return "attention.projection." + _normalize_attention_projection_key(rest.removeprefix("mha."))
    fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=rest))


def _normalize_transition_key(rest: str) -> str:
    return _replace_prefix_required(
        rest,
        {
            "layer_norm.": "input_norm.",
            "linear_1.": "feed_forward.input_projection.",
            "linear_2.": "feed_forward.output_projection.",
        },
        source="OpenFold transition key tail",
    )


def _normalize_attention_projection_key(rest: str) -> str:
    prefix, _, suffix = rest.partition(".")
    mapped = _ATTENTION_PROJECTION_MAP.get(prefix)
    if mapped is None or not suffix:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=rest))
    return f"{mapped}.{suffix}"


def _normalize_structure_module_key(key: str) -> str | None:
    mapped = _replace_prefix(key, _STRUCTURE_PREFIX_MAP)
    if mapped is not None:
        return mapped
    if key.startswith("structure_module.transition.layers.0.linear_"):
        rest = key.removeprefix("structure_module.transition.layers.0.linear_")
        linear_index, _, suffix = rest.partition(".")
        if linear_index in {"1", "2", "3"} and suffix:
            projection = {
                "1": "input_projection",
                "2": "intermediate_projections.0",
                "3": "output_projection",
            }[linear_index]
            return f"structure_module.block.transition.{projection}.{suffix}"
    angle_match = re.fullmatch(r"structure_module\.angle_resnet\.layers\.(\d+)\.linear_([12])\.(.+)", key)
    if angle_match is not None:
        block_index, linear_index, suffix = angle_match.groups()
        target_name = "input_projection" if linear_index == "1" else "output_projection"
        return f"structure_module.block.sidechain.blocks.{block_index}.feed_forward.{target_name}.{suffix}"
    return None


def _replace_prefix(key: str, mapping: Mapping[str, str]) -> str | None:
    for source_prefix, target_prefix in mapping.items():
        if key == source_prefix:
            return target_prefix
        if key.startswith(source_prefix):
            return target_prefix + key.removeprefix(source_prefix)
    return None


def _replace_prefix_required(rest: str, mapping: Mapping[str, str], *, source: str) -> str:
    mapped = _replace_prefix(rest, mapping)
    if mapped is None:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=rest))
    return mapped


def _has_template_parameters(state_dict: Mapping[str, Tensor]) -> bool:
    return any(
        key.startswith(
            (
                "template_angle_embedder.",
                "template_pair_embedder.",
                "template_pair_stack.",
                "template_pointwise_att.",
            )
        )
        for key in state_dict
    )


def _select_state_dict(checkpoint: Any) -> Mapping[str, Any]:
    if isinstance(checkpoint, Mapping):
        for key in ("state_dict", "model_state_dict", "model", "params"):
            value = checkpoint.get(key)
            if isinstance(value, Mapping):
                return value
        ema = checkpoint.get("ema")
        if isinstance(ema, Mapping):
            for key in ("params", "state_dict"):
                value = ema.get(key)
                if isinstance(value, Mapping):
                    return value
        if checkpoint and all(isinstance(key, str) and isinstance(value, Tensor) for key, value in checkpoint.items()):
            return checkpoint
    fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="state_dict"))


def main(argv: Sequence[str] | None = None) -> None:
    r"""Run AlphaFold 2 checkpoint conversion from the command line."""
    config = AlphaFold2ConvertConfig()
    config.parse(args=argv)
    if not config.checkpoint_path or not config.output_dir:
        raise ValueError("Both checkpoint_path and output_dir are required")
    if config.source not in {"deepmind", "openfold"}:
        raise ValueError(f"Unsupported source {config.source!r}; expected 'deepmind' or 'openfold'")
    if sum((config.casp14, config.casp14_five_model, config.initial_guess)) > 1:
        raise ValueError("Only one of casp14, casp14_five_model, or initial_guess may be enabled")
    if config.initial_guess:
        if config.source != "deepmind":
            raise ValueError("initial_guess requires source='deepmind'")
        if config.model_name is not None:
            raise ValueError("model_name is not valid with initial_guess")
        convert_alphafold2_initial_guess_checkpoint(
            config.checkpoint_path,
            config.output_dir,
            repo_id=config.repo_id,
            push_to_hub=config.push_to_hub,
            token=config.token,
            private=config.private,
        )
        return
    if config.casp14_five_model:
        if config.source != "deepmind":
            raise ValueError("casp14_five_model requires source='deepmind'")
        if config.model_name is not None:
            raise ValueError("model_name is not valid with casp14_five_model")
        convert_alphafold2_casp14_checkpoint(
            config.checkpoint_path,
            config.output_dir,
            repo_id=config.repo_id,
            push_to_hub=config.push_to_hub,
            token=config.token,
            private=config.private,
        )
        return
    convert_alphafold2_checkpoint(
        config.checkpoint_path,
        config.output_dir,
        source=config.source,
        model_name=config.model_name,
        casp14=config.casp14,
        repo_id=config.repo_id,
        push_to_hub=config.push_to_hub,
        token=config.token,
        private=config.private,
    )


if __name__ == "__main__":
    main()
