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

r"""Checkpoint conversion for RFdiffusion."""

from __future__ import annotations

import pickle
import re
from collections.abc import Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import cast

import numpy as np
import torch
from torch import Tensor

from ...data.tokenization import TOKENS
from ...errors import SourceRef, fail
from ..convert import (
    ConvertConfig,
    canonical_word_embeddings,
    save_repository,
)
from .config import RfDiffusionConfig
from .model import RfDiffusionModel
from .pipeline import RfDiffusionPipeline
from .processor import RfDiffusionProcessor

_TRANSLATION_SCHEDULE = "linear"


_ROTATION_DIFFUSER = "igso3"


_SOURCE_PROTEIN_TOKENS = (*"ARNDCQEGHILKMFPSTWYV", "X")


_SOURCE_TOKENS = (*_SOURCE_PROTEIN_TOKENS, "<mask>")


_DENOISER_RENAMES = {
    "n_extra_block": "num_extra_blocks",
    "n_main_block": "num_main_blocks",
    "n_ref_block": "num_refinement_blocks",
    "d_msa": "msa_size",
    "d_msa_full": "full_msa_size",
    "d_pair": "pair_size",
    "d_templ": "template_size",
    "n_head_msa": "num_msa_attention_heads",
    "n_head_pair": "num_pair_attention_heads",
    "n_head_templ": "num_template_attention_heads",
    "d_hidden": "hidden_size",
    "d_hidden_templ": "template_hidden_size",
    "p_drop": "dropout",
    "freeze_track_motif": "freeze_track_motif",
    "SE3_param_full": "encoder_se3",
    "SE3_param_topk": "refinement_se3",
}


_SE3_RENAMES = {
    "num_layers": "num_blocks",
    "num_channels": "hidden_size",
    "n_heads": "num_attention_heads",
    "div": "channel_reduction_factor",
    "l0_in_features": "input_scalar_size",
    "l0_out_features": "output_scalar_size",
    "l1_in_features": "input_vector_size",
    "l1_out_features": "output_vector_size",
    "num_edge_features": "edge_size",
}


_DIFFUSER_RENAMES = {
    "T": "num_timesteps",
    "b_0": "beta_initial",
    "b_T": "beta_final",
    "crd_scale": "coordinate_scale",
    "so3_schedule_type": "rotation_schedule_type",
    "min_b": "min_rotation_beta",
    "max_b": "max_rotation_beta",
    "min_sigma": "min_rotation_sigma",
    "max_sigma": "max_rotation_sigma",
}


_PREPROCESS_RENAMES = {
    "sidechain_input": "sidechain_input",
    "motif_sidechain_input": "motif_sidechain_input",
    "d_t1d": "template_single_feature_size",
    "d_t2d": "template_pair_feature_size",
    "str_self_cond": "structure_self_conditioning",
}


_DENOISER_ROOT_RENAMES = {
    "latent_emb": "msa_embeddings",
    "full_emb": "extra_msa_embeddings",
    "templ_emb": "template_embedder",
    "recycle": "recycling_embeddings",
    "simulator": "encoder",
    "trunk": "encoder",
    "c6d_pred": "pairwise_geometry_head",
    "aa_pred": "masked_token_head",
    "lddt_pred": "predicted_lddt_head",
    "exp_pred": "experimentally_resolved_head",
}


_DENOISER_STRUCTURE_RENAMES = (
    ("msa_embeddings.pos.emb.", "msa_embeddings.relative_position_embedding.embedding."),
    ("msa_embeddings.emb_state.", "msa_embeddings.state_embedding."),
    ("msa_embeddings.emb_right.", "msa_embeddings.pair_right_embedding."),
    ("msa_embeddings.emb_left.", "msa_embeddings.pair_left_embedding."),
    ("msa_embeddings.emb_q.", "msa_embeddings.query_embedding."),
    ("msa_embeddings.emb.", "msa_embeddings.msa_projection."),
    ("extra_msa_embeddings.emb_q.", "extra_msa_embeddings.query_embedding."),
    ("extra_msa_embeddings.emb.", "extra_msa_embeddings.msa_projection."),
    ("template_embedder.templ_stack.block.", "template_embedder.template_pair_stack.blocks."),
    ("template_embedder.templ_stack.", "template_embedder.template_pair_stack."),
    ("template_embedder.emb_t1d.", "template_embedder.single_feed_forward.input_projection."),
    ("template_embedder.proj_t1d.", "template_embedder.single_feed_forward.output_projection."),
    ("template_embedder.attn_tor.", "template_embedder.state_attention."),
    ("template_embedder.attn.", "template_embedder.pair_attention."),
    ("template_embedder.emb.", "template_embedder.pair_projection."),
    ("recycling_embeddings.proj_dist.", "recycling_embeddings.pair_projection."),
    ("encoder.proj_state2.", "encoder.state_output_projection."),
    ("encoder.proj_state.", "encoder.state_input_projection."),
    ("encoder.extra_block.", "encoder.extra_blocks."),
    ("encoder.main_block.", "encoder.main_blocks."),
    ("encoder.str_refiner.", "encoder.refinement_update."),
    ("pairwise_geometry_head.proj_asymm.", "pairwise_geometry_head.asymmetric_projection."),
    ("pairwise_geometry_head.proj_symm.", "pairwise_geometry_head.symmetric_projection."),
    ("masked_token_head.proj.", "masked_token_head.projection."),
    ("predicted_lddt_head.proj.", "predicted_lddt_head.projection."),
    ("experimentally_resolved_head.proj.", "experimentally_resolved_head.projection."),
    (".msa2msa.", ".msa_block."),
    (".msa2pair.", ".outer_product_mean."),
    (".pair2pair.", ".pair_block."),
    (".str2str.", ".structure_update."),
    (".sc_predictor.", ".torsion_head."),
    (".se3.se3.", ".se3_transformer."),
)


_DENOISER_LEAF_RENAMES = (
    (".template_pair_stack.norm.", ".template_pair_norm."),
    (".norm_msa.", ".msa_norm."),
    (".norm_pair.", ".pair_norm."),
    (".norm_state.", ".state_norm."),
    (".norm_bias.", ".bias_norm."),
    (".proj_pair.", ".pair_projection."),
    (".proj_state.", ".state_projection."),
    (".emb_rbf.", ".radial_feed_forward.input_projection."),
    (".proj_rbf.", ".radial_feed_forward.output_projection."),
    (".row_attn.", ".row_attention."),
    (".col_attn.", ".column_attention."),
    (".msa_block.column_attention.msa_norm.", ".msa_block.column_attention.query_norm."),
    (".seq_weight.", ".sequence_weighting."),
    (".ff.", ".transition."),
    (".transition.norm.", ".transition.input_norm."),
    (".transition.linear1.", ".transition.feed_forward.input_projection."),
    (".transition.linear2.", ".transition.feed_forward.output_projection."),
    (".outer_product_mean.norm.", ".outer_product_mean.msa_norm."),
    (".outer_product_mean.proj_left.", ".outer_product_mean.left_projection."),
    (".outer_product_mean.proj_right.", ".outer_product_mean.right_projection."),
    (".outer_product_mean.proj_out.", ".outer_product_mean.output_projection."),
    (".structure_update.embed_x.", ".structure_update.node_projection."),
    (".structure_update.norm_node.", ".structure_update.node_norm."),
    (".structure_update.embed_e1.", ".structure_update.pair_projection."),
    (".structure_update.norm_edge1.", ".structure_update.pair_edge_norm."),
    (".structure_update.embed_e2.", ".structure_update.geometry_projection."),
    (".structure_update.norm_edge2.", ".structure_update.geometry_norm."),
    (".refinement_update.embed_x.", ".refinement_update.node_projection."),
    (".refinement_update.norm_node.", ".refinement_update.node_norm."),
    (".refinement_update.embed_e1.", ".refinement_update.pair_projection."),
    (".refinement_update.norm_edge1.", ".refinement_update.pair_edge_norm."),
    (".refinement_update.embed_e2.", ".refinement_update.geometry_projection."),
    (".refinement_update.norm_edge2.", ".refinement_update.geometry_norm."),
    (".torsion_head.norm_s0.", ".torsion_head.msa_norm."),
    (".torsion_head.linear_s0.", ".torsion_head.msa_projection."),
    (".torsion_head.norm_si.", ".torsion_head.state_norm."),
    (".torsion_head.linear_si.", ".torsion_head.state_projection."),
    (".torsion_head.linear_1.", ".torsion_head.blocks.0.feed_forward.input_projection."),
    (".torsion_head.linear_2.", ".torsion_head.blocks.0.feed_forward.output_projection."),
    (".torsion_head.linear_3.", ".torsion_head.blocks.1.feed_forward.input_projection."),
    (".torsion_head.linear_4.", ".torsion_head.blocks.1.feed_forward.output_projection."),
    (".torsion_head.linear_out.", ".torsion_head.output_projection."),
    (".to_key_value.", ".key_value_projection."),
    (".to_query.", ".query_projection."),
    (".to_key.", ".key_projection."),
    (".to_q.", ".query_projection."),
    (".to_k.", ".key_projection."),
    (".to_v.", ".value_projection."),
    (".to_b.", ".bias_projection."),
    (".to_g.", ".gate_projection."),
    (".to_out.", ".output_projection."),
    (".project.", ".output_projection."),
    (".state_attention.query_projection.", ".state_attention.projection.query_projection."),
    (".state_attention.key_projection.", ".state_attention.projection.key_projection."),
    (".state_attention.value_projection.", ".state_attention.projection.value_projection."),
    (".state_attention.output_projection.", ".state_attention.projection.output_projection."),
    (".pair_attention.query_projection.", ".pair_attention.projection.query_projection."),
    (".pair_attention.key_projection.", ".pair_attention.projection.key_projection."),
    (".pair_attention.value_projection.", ".pair_attention.projection.value_projection."),
    (".pair_attention.output_projection.", ".pair_attention.projection.output_projection."),
    (".conv_in.", ".input_convolutions."),
    (".conv_out.", ".output_convolutions."),
    (".radial_func.", ".radial_profile."),
    (".net.0.", ".input_projection."),
    (".net.1.", ".input_norm."),
    (".net.3.", ".intermediate_projections.0."),
    (".net.4.", ".intermediate_norms.0."),
    (".net.6.", ".output_projection."),
    (".to_kernel_self.", ".self_interaction_weights."),
)


#: Checkpoint tensors whose rows use the source residue vocabulary.
_VOCABULARY_ROW_KEYS = (
    "denoiser.msa_embeddings.query_embedding.weight",
    "denoiser.msa_embeddings.pair_left_embedding.weight",
    "denoiser.msa_embeddings.pair_right_embedding.weight",
    "denoiser.msa_embeddings.state_embedding.weight",
    "denoiser.extra_msa_embeddings.query_embedding.weight",
)


class RfDiffusionConvertConfig(ConvertConfig):
    r"""Configuration for converting RFdiffusion checkpoints into OFoldX repositories."""

    schedule_source: str | None = None


def convert_rfdiffusion_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    config: RfDiffusionConfig | None = None,
    schedule_source: str | PathLike[str] | None = None,
    repo_id: str | None = None,
    push_to_hub: bool | None = None,
    token: str | None = None,
    private: bool = False,
) -> None:
    r"""
    Convert an RFdiffusion checkpoint and write an OFoldX repository.

    Args:
        checkpoint_path: Path to the source RFdiffusion checkpoint.
        output_dir: Path to the local output repository.
        config: Optional architecture override; defaults to the configuration stored in ``checkpoint_path``.
        schedule_source: Optional path to the released IGSO(3) schedule archive in ``.npz`` or original
            ``.pkl`` format.
        repo_id: Optional Hub repository to upload after writing locally.
        push_to_hub: Whether to upload the saved repository to ``repo_id``.
        token: Optional Hugging Face token.
        private: Whether a newly created Hub repository is private.
    """
    model = convert_rfdiffusion_model(
        checkpoint_path,
        config=config,
        schedule_source=schedule_source,
    )
    save_repository(
        RfDiffusionPipeline(model=model, processor=RfDiffusionProcessor.from_model(model)),
        output_dir,
        repo_id=repo_id,
        push_to_hub=push_to_hub,
        token=token,
        private=private,
    )


def convert_rfdiffusion_model(
    checkpoint_path: str | PathLike[str],
    *,
    config: RfDiffusionConfig | None = None,
    schedule_source: str | PathLike[str] | None = None,
) -> RfDiffusionModel:
    r"""
    Convert an RFdiffusion checkpoint and return the loaded model.

    Args:
        checkpoint_path: Path to the source RFdiffusion checkpoint.
        config: Optional architecture override; defaults to the configuration stored in ``checkpoint_path``.
        schedule_source: Optional path to the released IGSO(3) schedule archive in ``.npz`` or original
            ``.pkl`` format.

    Returns:
        The strict-loaded model.

    Notes:
        When ``schedule_source`` is supplied, the schedule is retained in persistent model buffers and saved with
        the model weights. Source schedule arrays are converted without casting: their dtypes and values are
        preserved exactly (the released lookup table remains float64). The released lookup table originated from
        ``schedules/T_50_omega_1000_min_sigma_0_02_min_b_1_5_max_b_2_5_schedule_linear.pkl`` at
        RosettaCommons/RFdiffusion revision ``2d0c003df46b9db41d119321f15403dec3716cd9``.
    """
    loaded = load_rfdiffusion_checkpoint(checkpoint_path)
    resolved_config = rfdiffusion_config_from_checkpoint(loaded) if config is None else config
    with torch.device("meta"):
        model = RfDiffusionModel(resolved_config)
    reference_state = loaded.get("model_state_dict")
    if not isinstance(reference_state, Mapping):
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="model_state_dict"))
    state = translate_rfdiffusion_state(
        model,
        cast(Mapping[str, Tensor], reference_state),
    )
    if schedule_source is not None:
        schedule = rfdiffusion_schedule(schedule_source)
        expected_keys = {"cdf", "score_norm", "exp_score_norms", "discrete_omega", "discrete_sigma"}
        if set(schedule) != expected_keys:
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item="schedule"),
                missing=sorted(expected_keys - set(schedule)),
                unexpected=sorted(set(schedule) - expected_keys),
            )
        num_sigma = resolved_config.diffuser.num_sigma
        num_omega = resolved_config.diffuser.num_omega
        state["igso3_cdf"] = _schedule_tensor(schedule, "cdf", (num_sigma, num_omega))
        state["igso3_score_norm"] = _schedule_tensor(schedule, "score_norm", (num_sigma, num_omega))
        state["igso3_exp_score_norms"] = _schedule_tensor(schedule, "exp_score_norms", (num_sigma,))
        state["igso3_discrete_omega"] = _schedule_tensor(schedule, "discrete_omega", (num_omega,))
        state["igso3_discrete_sigma"] = _schedule_tensor(schedule, "discrete_sigma", (num_sigma,))
        state["igso3_schedule_present"] = torch.tensor(True, dtype=torch.bool)
    model.load_state_dict(state, strict=True, assign=True)
    model.eval()
    return model


def _schedule_tensor(
    schedule: Mapping[str, np.ndarray],
    name: str,
    shape: tuple[int, ...],
) -> Tensor:
    r"""Validate one source IGSO(3) schedule array and preserve its source dtype and values."""
    value = torch.as_tensor(schedule[name]).clone().contiguous()
    if tuple(value.shape) != shape:
        fail(
            "checkpoint_invalid",
            SourceRef("checkpoint", 0, item=f"igso3_{name}"),
            expected_shape=shape,
            actual_shape=tuple(value.shape),
        )
    return value


def _model_buffer_copy(buffer: Tensor) -> Tensor:
    r"""Return a zero placeholder for a meta buffer or a detached copy of a materialized buffer."""
    if buffer.is_meta:
        return torch.zeros(buffer.shape, dtype=buffer.dtype)
    return buffer.detach().clone()


def _normalize_rfdiffusion_reference_state(reference_state: Mapping[str, Tensor]) -> dict[str, Tensor]:
    r"""Validate and normalize a source tensor mapping onto canonical model keys."""
    if not isinstance(reference_state, Mapping) or not reference_state:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="model_state_dict"))
    converted: dict[str, Tensor] = {}
    for raw_key, value in reference_state.items():
        if not isinstance(raw_key, str) or not isinstance(value, Tensor):
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=str(raw_key)))
        key = raw_key if raw_key.startswith("igso3_") else convert_rfdiffusion_state_dict_key(raw_key)
        if key in converted:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=key), reason="duplicate tensor")
        converted[key] = value
    return converted


def translate_rfdiffusion_state(
    model: RfDiffusionModel,
    reference_state: Mapping[str, Tensor],
) -> dict[str, Tensor]:
    r"""
    Return a strict-loadable native state dict, its residue axes regenerated onto the 72 canonical classes.

    Source tensor dtypes and values are preserved; conversion only remaps keys, regenerates vocabulary rows
    in their source dtype, and fills absent schedule entries from the model's existing buffer dtypes. Every
    source tensor must map to a model tensor, every non-schedule target tensor must be supplied, shapes must
    match, and non-floating tensors must already have the target dtype.

    Args:
        model: Target RFdiffusion model whose configuration sizes the template residue planes.
        reference_state: The source RFdiffusion parameter mapping (checkpoint ``model_state_dict``).
    """
    config = model.config
    converted = _normalize_rfdiffusion_reference_state(reference_state)
    target_state = model.state_dict()
    schedule_keys = {
        "igso3_cdf",
        "igso3_score_norm",
        "igso3_exp_score_norms",
        "igso3_discrete_omega",
        "igso3_discrete_sigma",
        "igso3_schedule_present",
    }
    missing = sorted(key for key in target_state if key not in converted and key not in schedule_keys)
    if missing:
        fail(
            "checkpoint_invalid",
            *(SourceRef("checkpoint", 0, item=key) for key in missing[:20]),
            missing=len(missing),
        )
    unexpected = sorted(set(converted) - set(target_state))
    if unexpected:
        fail(
            "checkpoint_invalid",
            *(SourceRef("checkpoint", 0, item=key) for key in unexpected[:20]),
            unconsumed=len(unexpected),
        )
    source_template_size = config.preprocess.template_single_feature_size - len(TOKENS) + len(_SOURCE_PROTEIN_TOKENS)
    _convert_vocabulary_axes(
        converted,
        source_template_single_feature_size=source_template_size,
        template_pair_feature_size=config.preprocess.template_pair_feature_size,
    )
    if "igso3_cdf" not in converted:
        converted["igso3_cdf"] = _model_buffer_copy(model.igso3_cdf)
    if "igso3_score_norm" not in converted:
        converted["igso3_score_norm"] = _model_buffer_copy(model.igso3_score_norm)
    if "igso3_exp_score_norms" not in converted:
        converted["igso3_exp_score_norms"] = _model_buffer_copy(model.igso3_exp_score_norms)
    if "igso3_discrete_omega" not in converted:
        converted["igso3_discrete_omega"] = _model_buffer_copy(model.igso3_discrete_omega)
    if "igso3_discrete_sigma" not in converted:
        converted["igso3_discrete_sigma"] = _model_buffer_copy(model.igso3_discrete_sigma)
    if "igso3_schedule_present" not in converted:
        converted["igso3_schedule_present"] = _model_buffer_copy(model.igso3_schedule_present)
    result: dict[str, Tensor] = {}
    for key, expected in target_state.items():
        value = converted[key]
        if tuple(value.shape) != tuple(expected.shape):
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item=key),
                expected_shape=tuple(expected.shape),
                actual_shape=tuple(value.shape),
            )
        if expected.is_floating_point():
            if not value.is_floating_point():
                fail(
                    "checkpoint_invalid",
                    SourceRef("checkpoint", 0, item=key),
                    expected_dtype=str(expected.dtype),
                    actual_dtype=str(value.dtype),
                )
        elif value.dtype != expected.dtype:
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item=key),
                expected_dtype=str(expected.dtype),
                actual_dtype=str(value.dtype),
            )
        # Floating tensors keep the exact source precision and values; loading with assign=True
        # adopts the source dtype rather than casting to the meta-model default.
        result[key] = value.contiguous()
    return result


_ALLOWED_PICKLE_GLOBALS = frozenset(
    {
        ("_codecs", "encode"),
        ("builtins", "slice"),
        ("collections", "OrderedDict"),
        ("numpy", "dtype"),
        ("numpy", "ndarray"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "scalar"),
        ("numpy._core.numeric", "_frombuffer"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "scalar"),
        ("numpy.core.numeric", "_frombuffer"),
    }
)


class _NumpyScheduleUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> object:
        if (module, name) not in _ALLOWED_PICKLE_GLOBALS:
            raise pickle.UnpicklingError(f"disallowed global in RFdiffusion schedule pickle: {module}.{name}")
        return super().find_class(module, name)


def rfdiffusion_schedule(source: str | PathLike[str]) -> dict[str, np.ndarray]:
    r"""
    Load the source IGSO(3) lookup table from an original or safely converted archive.

    Args:
        source: Path to a ``.pkl`` or ``.npz`` IGSO(3) lookup archive.

    Returns:
        Mapping of lookup array names to NumPy arrays with source dtypes and values unchanged.

    Notes:
        Loading never casts schedule arrays or changes their precision. The released source archive is
        ``schedules/T_50_omega_1000_min_sigma_0_02_min_b_1_5_max_b_2_5_schedule_linear.pkl`` at
        RosettaCommons/RFdiffusion revision ``2d0c003df46b9db41d119321f15403dec3716cd9`` with SHA-256
        ``cd79d3b77b3dc80d727ae0295f932b88cdfc0e5805e0ced29ce3c719518a1e23``; the value-preserving
        NPZ SHA-256 is ``89f97b26604e875e05907d465856d9b5ae5f9375482cc463dfa8d007d6e05db8``.
    """
    path = Path(source).expanduser()
    if path.suffix == ".pkl":
        with path.open("rb") as handle:
            values = _NumpyScheduleUnpickler(handle).load()
        if not isinstance(values, Mapping):
            raise TypeError("RFdiffusion schedule pickle must decode to a mapping")
        return {str(name): np.asarray(array) for name, array in values.items()}
    with np.load(path, allow_pickle=False) as values:
        return {name: values[name] for name in values.files}


def load_rfdiffusion_checkpoint(
    checkpoint_path: str | PathLike[str],
    *,
    map_location: str | torch.device = "cpu",
) -> dict[str, object]:
    r"""
    Load one official checkpoint with PyTorch's restricted loader.

    Args:
        checkpoint_path: Path to the source ``.pt`` checkpoint file.
        map_location: Device or location spec passed to ``torch.load``.

    Returns:
        Top-level checkpoint dictionary.
    """
    value = torch.load(
        Path(checkpoint_path).expanduser(),
        map_location=map_location,
        weights_only=True,
        mmap=True,
    )
    if not isinstance(value, Mapping):
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="checkpoint"))
    return dict(value)


def rfdiffusion_config_from_checkpoint(checkpoint: Mapping[str, object]) -> RfDiffusionConfig:
    r"""
    Recover persistent denoiser, diffusion, and preprocess architecture from a checkpoint.

    Args:
        checkpoint: Loaded RFdiffusion checkpoint dictionary containing ``config_dict``.

    Returns:
        An [`RfDiffusionConfig`][] populated from the checkpoint metadata.
    """
    source = cast(Mapping[str, object], checkpoint["config_dict"])
    diffuser = cast(Mapping[str, object], source["diffuser"])
    if diffuser["schedule_type"] != _TRANSLATION_SCHEDULE:
        fail("model_capacity", SourceRef("checkpoint", 0, item="schedule_type"), schedule=diffuser["schedule_type"])
    if diffuser["so3_type"] != _ROTATION_DIFFUSER:
        fail("model_capacity", SourceRef("checkpoint", 0, item="so3_type"), diffuser=diffuser["so3_type"])
    values = {}
    for source_name, target_name, renames in (
        ("model", "denoiser", _DENOISER_RENAMES),
        ("diffuser", "diffuser", _DIFFUSER_RENAMES),
        ("preprocess", "preprocess", _PREPROCESS_RENAMES),
    ):
        group = cast(Mapping[str, object], source[source_name])
        normalized = {target: group[key] for key, target in renames.items()}
        if target_name == "denoiser":
            for key in ("encoder_se3", "refinement_se3"):
                nested = cast(Mapping[object, object], normalized[key])
                normalized[key] = {
                    _SE3_RENAMES.get(str(item_key), str(item_key)): item for item_key, item in nested.items()
                }
        if target_name == "preprocess":
            size = cast(int, normalized["template_single_feature_size"])
            normalized["template_single_feature_size"] = size - len(_SOURCE_PROTEIN_TOKENS) + len(TOKENS)
        values[target_name] = normalized
    return RfDiffusionConfig(values)


def convert_rfdiffusion_state_dict_key(key: str) -> str:
    r"""
    Translate one official tensor name to the public Model module tree.

    Args:
        key: Parameter or buffer key from a source RFdiffusion checkpoint.

    Returns:
        Corresponding native OFoldX state-dictionary key.
    """
    key = key.removeprefix("module.")
    source_root, separator, remainder = key.partition(".")
    target_root = _DENOISER_ROOT_RENAMES.get(source_root, source_root)
    key = target_root + separator + remainder
    for source, target in _DENOISER_STRUCTURE_RENAMES:
        key = key.replace(source, target)
    key = _convert_rfdiffusion_se3_key(key)
    for source, target in _DENOISER_LEAF_RENAMES:
        key = key.replace(source, target)
    # Ordinary columns use gated MHA; extra-MSA columns use global-query attention.
    key = re.sub(
        r"^(encoder\.main_blocks\.\d+\.msa_block\.column_attention\.)"
        r"(query_projection|key_projection|value_projection|gate_projection|output_projection)\.",
        r"\1attention.projection.\2.",
        key,
    )
    key = re.sub(
        r"^(encoder\.extra_blocks\.\d+\.msa_block\.column_attention\.)"
        r"(query_projection|key_projection|value_projection|gate_projection|output_projection)\.",
        r"\1attention.\2.",
        key,
    )
    return f"denoiser.{key}"


def _convert_feature_blocks(
    tensor: Tensor, *, vocabulary: Sequence[str], blocks: int, block_size: int, offset: int, dim: int = -1
) -> Tensor:
    r"""Map repeated residue-vocabulary feature slices along ``dim`` onto the 72 canonical classes."""
    plane = len(vocabulary)
    converted = [tensor.narrow(dim, 0, offset)]
    for block in range(blocks):
        start = offset + block * block_size
        (residues,) = canonical_word_embeddings(tensor.narrow(dim, start, plane), vocabulary=vocabulary, dim=dim)
        converted += [residues, tensor.narrow(dim, start + plane, block_size - plane)]
    end = offset + blocks * block_size
    converted.append(tensor.narrow(dim, end, tensor.shape[dim] - end))
    return torch.cat(converted, dim=dim)


def _convert_vocabulary_axes(
    state_dict: dict[str, Tensor], *, source_template_single_feature_size: int, template_pair_feature_size: int
) -> None:
    r"""Map all source residue-vocabulary weight and bias axes in ``state_dict`` onto canonical tokens."""
    for key in _VOCABULARY_ROW_KEYS:
        if key in state_dict:
            (state_dict[key],) = canonical_word_embeddings(state_dict[key], vocabulary=_SOURCE_TOKENS, dim=0)
    planes = len(_SOURCE_TOKENS)
    for key, blocks in (
        ("denoiser.msa_embeddings.msa_projection.weight", 2),
        ("denoiser.extra_msa_embeddings.msa_projection.weight", 1),
    ):
        if key in state_dict:
            state_dict[key] = _convert_feature_blocks(
                state_dict[key], vocabulary=_SOURCE_TOKENS, blocks=blocks, block_size=planes, offset=0
            )
    for key, blocks, offset in (
        ("denoiser.template_embedder.pair_projection.weight", 2, template_pair_feature_size),
        ("denoiser.template_embedder.single_feed_forward.input_projection.weight", 1, 0),
    ):
        if key in state_dict:
            state_dict[key] = _convert_feature_blocks(
                state_dict[key],
                vocabulary=_SOURCE_PROTEIN_TOKENS,
                blocks=blocks,
                block_size=source_template_single_feature_size,
                offset=offset,
            )
    for key in ("denoiser.masked_token_head.projection.weight", "denoiser.masked_token_head.projection.bias"):
        if key in state_dict:
            (state_dict[key],) = canonical_word_embeddings(state_dict[key], vocabulary=_SOURCE_PROTEIN_TOKENS, dim=0)


def _convert_rfdiffusion_se3_key(key: str) -> str:
    r"""Translate the source interleaved SE(3) module list into named blocks and output."""
    marker = ".se3_transformer.graph_modules."
    prefix, separator, suffix = key.partition(marker)
    if not separator:
        return key
    module_index_text, _, remainder = suffix.partition(".")
    module_index = int(module_index_text)
    if remainder.startswith(("to_key_value.", "to_query.", "project.")):
        target = f".se3_transformer.blocks.{module_index // 2}."
    elif remainder.startswith("group_norm."):
        target = f".se3_transformer.blocks.{module_index // 2}.output_norm."
    else:
        target = ".se3_transformer.output_projection."
    return prefix + target + remainder


def main(argv: Sequence[str] | None = None) -> None:
    r"""Run RFdiffusion checkpoint conversion from the command line."""
    config = RfDiffusionConvertConfig()
    config.parse(args=argv)
    if not config.checkpoint_path or not config.output_dir:
        raise ValueError("Both checkpoint_path and output_dir are required")
    convert_rfdiffusion_checkpoint(
        config.checkpoint_path,
        config.output_dir,
        schedule_source=config.schedule_source,
        repo_id=config.repo_id,
        push_to_hub=config.push_to_hub,
        token=config.token,
        private=config.private,
    )


if __name__ == "__main__":
    main()
