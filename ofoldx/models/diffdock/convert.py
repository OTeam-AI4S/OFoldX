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

r"""
Checkpoint conversion for DiffDock-L.

Released upstream parameter names and YAML keys are translated explicitly into canonical OFoldX
configuration fields and state-dict keys. Token-indexed residue-name and ESM tables are regenerated
onto the canonical 72 classes of ``ofoldx.data.tokenization.TOKENS`` with
``canonical_word_embeddings``.
"""

from __future__ import annotations

import math
import pickle
import sys
import types
from collections.abc import Iterable, Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import Any, cast

import torch
from torch import Tensor

from ...data.tokenization import AMINO_ACID_ONE_TO_THREE, TOKENS
from ...errors import SourceRef, fail
from ..convert import ConvertConfig, canonical_word_embeddings, load_esm2_encoder_state, save_repository
from .config import (
    DiffDockConfidenceConfig,
    DiffDockConfig,
    DiffDockEsmConfig,
    DiffDockInferenceConfig,
    DiffDockProcessorConfig,
    DiffDockScoreConfig,
)
from .model import DiffDockModel
from .pipeline import DiffDockPipeline
from .processor import DiffDockProcessor
from .score_norm import build_so3_score_norms, build_torus_score_norms


class DiffDockConvertConfig(ConvertConfig):
    r"""CLI configuration for converting DiffDock-L checkpoints into OFoldX repositories."""

    confidence_checkpoint_path: str = ""
    model_parameters_path: str = ""
    confidence_model_parameters_path: str = ""
    inference_config_path: str = ""
    esm_checkpoint_path: str | None = None


def translate_diffdock_state(
    model: DiffDockModel,
    reference_state: Mapping[str, Any],
    confidence_state: Mapping[str, Any] | None = None,
) -> dict[str, Tensor]:
    r"""
    Translate a released DiffDock-L state mapping to canonical OFoldX model keys.

    Explicit upstream module names are translated to canonical OFoldX module names. Token-indexed
    residue embeddings and language-model token tensors are expanded onto the canonical 72 token
    classes; deterministic configuration-derived buffers are dropped rather than persisted.
    """
    if not isinstance(model, DiffDockModel):
        fail("checkpoint_invalid", _checkpoint_ref("model"), reason="a DiffDockModel target is required")

    parsed: list[tuple[str, str, str | None, Tensor]] = []

    def add_mapping(mapping: Mapping[str, Any], *, default_prefix: str | None) -> None:
        for raw_key, value in mapping.items():
            normalized = _strip_module_prefix(str(raw_key)) if isinstance(raw_key, str) else raw_key
            if not isinstance(normalized, str):
                fail("checkpoint_invalid", _checkpoint_ref(str(raw_key)), reason="checkpoint key is not a string")
            if _is_compiled_cache_key(normalized):
                continue
            key, explicit_prefix, tensor = _normalize_entry(raw_key, value)
            if _is_deterministic_source_key(_translate_upstream_key(key)):
                continue
            parsed.append((str(raw_key), key, explicit_prefix or default_prefix, tensor))

    if confidence_state is not None:
        add_mapping(reference_state, default_prefix=_CANONICAL_SECTION_PREFIX["score"])
        add_mapping(confidence_state, default_prefix=_CANONICAL_SECTION_PREFIX["confidence"])
    else:
        add_mapping(reference_state, default_prefix=None)

    if not parsed:
        fail("checkpoint_invalid", _checkpoint_ref("state_dict"), reason="no translatable checkpoint keys")

    untyped = [item for item in parsed if item[2] is None]
    typed = [item for item in parsed if item[2] is not None]
    if untyped and typed:
        fail(
            "checkpoint_invalid",
            _checkpoint_ref("state_dict"),
            reason="mixed prefixed and unprefixed checkpoint sections",
        )

    section_entries: dict[str, dict[str, Tensor]] = {}
    if typed:
        for raw_key, key, prefix, tensor in typed:
            section = cast(str, prefix)
            bucket = section_entries.setdefault(section, {})
            if key in bucket:
                fail("checkpoint_invalid", _checkpoint_ref(raw_key), reason="colliding checkpoint key")
            bucket[key] = tensor
    else:
        raw_entries = [(key, tensor) for _, key, _, tensor in parsed]
        if _entries_fit_section(raw_entries, model, _CANONICAL_SECTION_PREFIX["score"]):
            chosen = _CANONICAL_SECTION_PREFIX["score"]
        elif _entries_fit_section(raw_entries, model, _CANONICAL_SECTION_PREFIX["confidence"]):
            chosen = _CANONICAL_SECTION_PREFIX["confidence"]
        else:
            score_targets = _section_target_keys(model, _CANONICAL_SECTION_PREFIX["score"])
            confidence_targets = _section_target_keys(model, _CANONICAL_SECTION_PREFIX["confidence"])
            confidence_markers = any(
                _translate_upstream_key(key) in confidence_targets and _translate_upstream_key(key) not in score_targets
                for key, _ in raw_entries
            )
            chosen = _CANONICAL_SECTION_PREFIX["confidence"] if confidence_markers else ""
            if not chosen or not _entries_fit_section(raw_entries, model, chosen):
                fail(
                    "checkpoint_invalid",
                    _checkpoint_ref("state_dict"),
                    reason="checkpoint keys do not match the target score or confidence section",
                )
        untyped_bucket: dict[str, Tensor] = {}
        for raw_key, key, _, tensor in parsed:
            if key in untyped_bucket:
                fail("checkpoint_invalid", _checkpoint_ref(raw_key), reason="colliding checkpoint key")
            untyped_bucket[key] = tensor
        section_entries[chosen] = untyped_bucket

    converted: dict[str, Tensor] = {}
    for prefix, entries in section_entries.items():
        section_converted = _translate_section_entries(model, entries, prefix)
        overlap = set(converted) & set(section_converted)
        if overlap:
            fail("checkpoint_invalid", _checkpoint_ref(sorted(overlap)[0]), reason="colliding translated key")
        converted.update(section_converted)
    score_prefix = _CANONICAL_SECTION_PREFIX["score"]
    if score_prefix in section_entries:
        converted.setdefault(f"{score_prefix}so3_score_norms", build_so3_score_norms())
        converted.setdefault(f"{score_prefix}torus_score_norms", build_torus_score_norms())
    _complete_state(model, converted, tuple(section_entries))
    return converted


def convert_diffdock_model(
    checkpoint_path: str | PathLike[str] | None = None,
    confidence_checkpoint_path: str | PathLike[str] | None = None,
    *,
    model_parameters_path: str | PathLike[str] | None = None,
    confidence_model_parameters_path: str | PathLike[str] | None = None,
    inference_config_path: str | PathLike[str] | None = None,
    esm_checkpoint_path: str | PathLike[str] | None = None,
    config: DiffDockConfig | None = None,
) -> DiffDockModel:
    r"""Convert released DiffDock-L score and confidence checkpoints into one OFoldX model."""
    if checkpoint_path is None:
        fail("checkpoint_invalid", _checkpoint_ref("checkpoint_path"), reason="score checkpoint path is required")
    score_path = _resolve_checkpoint_path(checkpoint_path, role="score")
    confidence_path = _resolve_confidence_path(score_path, confidence_checkpoint_path)

    score_config_path = _resolve_config_path(
        model_parameters_path,
        score_path,
        _SCORE_CONFIG_NAMES,
        label="score",
    )
    confidence_config_path = _resolve_config_path(
        confidence_model_parameters_path,
        confidence_path,
        _CONFIDENCE_CONFIG_NAMES,
        label="confidence",
    )
    inference_path = _resolve_config_path(
        inference_config_path,
        score_path,
        _INFERENCE_CONFIG_NAMES,
        label="inference",
    )

    score_raw = _read_yaml_mapping(score_config_path) if score_config_path is not None else {}
    confidence_raw = _read_yaml_mapping(confidence_config_path) if confidence_config_path is not None else {}
    if (
        score_config_path is not None
        and confidence_config_path is not None
        and score_config_path.resolve() == confidence_config_path.resolve()
        and _looks_like_confidence_config(confidence_raw, score_raw)
    ):
        score_raw = {}
    elif (
        score_config_path is not None
        and confidence_config_path is not None
        and score_config_path.resolve() == confidence_config_path.resolve()
    ):
        confidence_raw = {}
    inference_raw = _read_yaml_mapping(inference_path) if inference_path is not None else {}

    if config is None:
        score_config = _score_config_from_mapping(score_raw)
        confidence_config = _confidence_config_from_mapping(confidence_raw)
        inference_config = _inference_config_from_mapping(inference_raw)
        processor_config = _processor_config_from_mappings(
            score_config,
            confidence_config,
            score_raw,
            confidence_raw,
        )
        model_config = DiffDockConfig(
            score=score_config,
            confidence=confidence_config,
            inference=inference_config,
            processor=processor_config,
        )
    else:
        model_config = config

    if esm_checkpoint_path is not None and model_config.esm is None:
        model_config = model_config.copy()
        model_config.esm = DiffDockEsmConfig()

    score_checkpoint = _load_checkpoint(score_path)
    confidence_checkpoint = _load_checkpoint(confidence_path)
    score_state = _extract_state_mapping(score_checkpoint, role="score")
    confidence_state = _extract_state_mapping(confidence_checkpoint, role="confidence")

    with torch.device("meta"):
        model = DiffDockModel(model_config)
    translated = translate_diffdock_state(model, score_state, confidence_state=confidence_state)
    if esm_checkpoint_path is not None:
        translated.update(load_esm2_encoder_state(esm_checkpoint_path))
    model.load_state_dict(translated, strict=True, assign=True)
    model.rebuild_deterministic_buffers()
    if any(buffer.is_meta for buffer in model.buffers()) or any(parameter.is_meta for parameter in model.parameters()):
        fail(
            "checkpoint_invalid",
            _checkpoint_ref("state_dict"),
            reason="converted model contains tensors on the meta device",
        )
    model.eval()
    return model


def convert_diffdock_checkpoint(
    checkpoint_path: str | PathLike[str] | None = None,
    output_dir: str | PathLike[str] = "",
    *,
    confidence_checkpoint_path: str | PathLike[str] | None = None,
    model_parameters_path: str | PathLike[str] | None = None,
    confidence_model_parameters_path: str | PathLike[str] | None = None,
    inference_config_path: str | PathLike[str] | None = None,
    esm_checkpoint_path: str | PathLike[str] | None = None,
    config: DiffDockConfig | None = None,
    repo_id: str | None = None,
    push_to_hub: bool | None = None,
    token: str | None = None,
    private: bool = False,
    license_files: Iterable[str | PathLike[str]] = (),
) -> None:
    r"""Convert released DiffDock-L checkpoints and write an OFoldX repository."""
    if not output_dir:
        fail("checkpoint_invalid", _checkpoint_ref("output_dir"), reason="output directory is required")
    model = convert_diffdock_model(
        checkpoint_path,
        confidence_checkpoint_path,
        model_parameters_path=model_parameters_path,
        confidence_model_parameters_path=confidence_model_parameters_path,
        inference_config_path=inference_config_path,
        esm_checkpoint_path=esm_checkpoint_path,
        config=config,
    )
    pipeline = DiffDockPipeline(
        model=model,
        processor=DiffDockProcessor.from_model(model),
    )
    save_repository(
        pipeline,
        output_dir,
        license_files=license_files,
        repo_id=repo_id,
        push_to_hub=push_to_hub,
        token=token,
        private=private,
    )


def _convert_diffdock_token_axis(*sources: Tensor, dim: int = 0) -> tuple[Tensor, ...]:
    r"""
    Regenerate tensors indexed by the upstream 38-category residue vocabulary onto the canonical
    72 token classes.
    """
    return canonical_word_embeddings(
        *sources,
        vocabulary=_SOURCE_RESIDUE_TOKENS,
        aliases=_SOURCE_RESIDUE_ALIASES,
        dim=dim,
    )


def _convert_diffdock_esm_token_axis(*sources: Tensor, dim: int = 0) -> tuple[Tensor, ...]:
    r"""
    Regenerate tensors indexed by the upstream ESM-2 vocabulary onto the canonical 72 token classes.
    """
    return canonical_word_embeddings(
        *sources,
        vocabulary=_ESM_SOURCE_TOKENS,
        aliases=_ESM_TOKEN_ALIASES,
        dim=dim,
    )


_SECTION_PREFIXES = ("score_model.", "confidence_model.", "score_module.", "confidence_module.")
_CANONICAL_SECTION_PREFIX = {"score": "score_module.", "confidence": "confidence_module."}
_COMPILED_CACHE_MARKERS = ("_compiled_main_left_right", "_w3j_")
_SCORE_CHECKPOINT_NAMES = ("best_ema_inference_epoch_model.pt", "best_model.pt")
_CONFIDENCE_CHECKPOINT_NAMES = ("best_model_epoch75.pt", "best_model.pt")
_SCORE_CONFIG_NAMES = ("model_parameters.yml", "model_parameters.yaml")
_CONFIDENCE_CONFIG_NAMES = ("model_parameters.yml", "model_parameters.yaml")
_INFERENCE_CONFIG_NAMES = ("default_inference_args.yaml", "default_inference_args.yml")
_STUBBED_MODULE_ROOTS = {
    "diffdock",
    "models",
    "datasets",
    "utils",
    "e3nn",
    "esm",
    "torch_geometric",
    "torch_scatter",
    "torch_cluster",
}

#: Converter-only upstream residue-name vocabulary and canonical equivalents.
_SOURCE_RESIDUE_NAMES = (
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
    "HIP",
    "HIE",
    "TPO",
    "HID",
    "LEV",
    "MEU",
    "PTR",
    "GLV",
    "CYT",
    "SEP",
    "HIZ",
    "CYM",
    "GLM",
    "ASQ",
    "TYS",
    "CYX",
    "GLZ",
    "misc",
)
_THREE_TO_ONE = {three: one for one, three in AMINO_ACID_ONE_TO_THREE.items()}
_SOURCE_RESIDUE_TOKENS = tuple(_THREE_TO_ONE.get(name, "X") for name in _SOURCE_RESIDUE_NAMES)
_SOURCE_STANDARD_RESIDUE_TOKENS = tuple(
    _THREE_TO_ONE[_SOURCE_RESIDUE_NAMES[index]] for index in range(len(AMINO_ACID_ONE_TO_THREE))
)
_SOURCE_RESIDUE_ALIASES = {"OTHER": "X"}
_ESM_SOURCE_TOKENS: tuple[str, ...] = (
    "<cls>",
    "<pad>",
    "<eos>",
    "<unk>",
    *"LAGVSERTIDPKQNFYMHWCXBUZO.-",
    "<null>",
    "<mask>",
)
_ESM_TOKEN_ALIASES = {token: "X" for token in TOKENS if token not in _ESM_SOURCE_TOKENS}

# Canonical state suffixes whose first/last vocabulary axis is token-indexed.
_RESIDUE_TOKEN_KEYS = frozenset(
    {
        "receptor_node_embedding.categorical_embeddings.0.weight",
        "receptor_atom_node_embedding.categorical_embeddings.0.weight",
    }
)
_ESM_TOKEN_KEYS = frozenset(
    {
        "language_model.embeddings.word_embeddings.weight",
        "language_model.embed_tokens.weight",
        "language_model.lm_head.weight",
        "language_model.lm_head.decoder.weight",
        "language_model.lm_head.bias",
        "language_model.lm_head.decoder.bias",
    }
)

# Upstream module segment -> canonical OFoldX module segment.
_UPSTREAM_SEGMENT_MAP = {
    "lig_node_embedding": "ligand_node_embedding",
    "rec_node_embedding": "receptor_node_embedding",
    "lig_edge_embedding": "ligand_edge_embedding",
    "rec_edge_embedding": "receptor_edge_embedding",
    "rec_sigma_embedding": "receptor_noise_embedding",
    "cross_edge_embedding": "ligand_receptor_edge_embedding",
    "rec_emb_layers": "receptor_embedding_layers",
    "lig_emb_layers": "ligand_embedding_layers",
    "conv_layers": "convolution_layers",
    "tr_final_layer": "translation_output",
    "rot_final_layer": "rotation_output",
    "tor_bond_conv": "torsion_convolution",
    "tor_final_layer": "torsion_output",
    "final_tp_tor": "torsion_tensor_product",
    "final_conv": "output_convolution",
    "final_edge_embedding": "torsion_edge_embedding",
    "sidechain_predictor": "sidechain_output",
    "lig_distance_expansion": "ligand_distance_embedding",
    "rec_distance_expansion": "receptor_distance_embedding",
    "cross_distance_expansion": "cross_distance_embedding",
    "center_distance_expansion": "center_distance_embedding",
    "atom_node_embedding": "receptor_atom_node_embedding",
    "atom_edge_embedding": "receptor_atom_edge_embedding",
    "lr_edge_embedding": "ligand_receptor_edge_embedding",
    "la_edge_embedding": "ligand_atom_edge_embedding",
    "ar_edge_embedding": "atom_receptor_edge_embedding",
    "confidence_predictor": "confidence_head",
    "affinity_predictor": "affinity_head",
    "atom_embedding_list": "categorical_embeddings",
    "additional_features_embedder": "feature_projection",
    "linear": "scalar_projection",
    "linear_2": "output_projection",
    "lm_embedding_layer": "language_model_projection",
}
_DETERMINISTIC_KEY_SUFFIXES = frozenset({"output_mask", "offset"})

# Upstream YAML key -> canonical field, with special value conversions handled below.
_SCORE_CONFIG_KEY_MAP = {
    "esm_hidden_size": "residue_feature_size",
    "ns": "hidden_size",
    "nv": "vector_channels",
    "num_conv_layers": "num_layers",
    "num_prot_emb_layers": "num_embedding_layers",
    "sh_lmax": "max_spherical_harmonics_degree",
    "sigma_embed_dim": "noise_embedding_size",
    "distance_embed_dim": "distance_embedding_size",
    "cross_distance_embed_dim": "cross_distance_embedding_size",
    "cross_max_distance": "max_cross_distance",
    "rec_max_radius": "receptor_max_radius",
    "center_max_distance": "max_center_distance",
    "tr_sigma_min": "translation_sigma_min",
    "tr_sigma_max": "translation_sigma_max",
    "rot_sigma_min": "rotation_sigma_min",
    "rot_sigma_max": "rotation_sigma_max",
    "tor_sigma_min": "torsion_sigma_min",
    "tor_sigma_max": "torsion_sigma_max",
    "in_lig_edge_features": "in_lig_edge_features",
    "use_second_order_repr": "use_second_order_representations",
    "reduce_pseudoscalars": "reduce_pseudoscalar_channels",
    "differentiate_convolutions": "separate_edge_convolutions",
    "dynamic_max_cross": "dynamic_cross_distance",
    "odd_parity": "odd_parity_only",
    "smooth_edges": "smooth_edge_weights",
    "scale_by_sigma": "scale_by_noise_level",
    "separate_noise_schedule": "separate_noise_schedules",
    "asyncronous_noise_schedule": "asynchronous_noise_schedule",
    "asynchronous_noise_schedule": "asynchronous_noise_schedule",
    "tp_weights_layers": "tensor_product_weight_layers",
    "dropout": "dropout",
    "crop_beyond": "receptor_crop_distance",
    "embedding_type": "noise_embedding_type",
    "embedding_scale": "noise_embedding_scale",
    "sidechain_pred": "predict_sidechain",
    "depthwise_convolution": "depthwise_convolutions",
    "confidence_dropout": "confidence_head_dropout",
    "affinity_prediction": "affinity_prediction",
    "parallel": "parallel_affinity_samples",
    "parallel_aggregators": "affinity_aggregators",
    "num_confidence_outputs": "num_confidence_outputs",
}
_CONFIDENCE_CONFIG_KEY_MAP = {
    **_SCORE_CONFIG_KEY_MAP,
}
_INFERENCE_CONFIG_KEY_MAP = {
    "samples_per_complex": "num_samples",
    "inference_steps": "num_sampling_steps",
    "actual_steps": "num_actual_steps",
    "sigma_schedule": "time_schedule",
    "inf_sched_alpha": "schedule_alpha",
    "inf_sched_beta": "schedule_beta",
    "initial_noise_std_proportion": "initial_noise_std_proportion",
    "temp_sampling_tr": "translation_temperature",
    "temp_sampling_rot": "rotation_temperature",
    "temp_sampling_tor": "torsion_temperature",
    "temp_psi_tr": "translation_damping",
    "temp_psi_rot": "rotation_damping",
    "temp_psi_tor": "torsion_damping",
    "temp_sigma_data_tr": "translation_data_scale",
    "temp_sigma_data_rot": "rotation_data_scale",
    "temp_sigma_data_tor": "torsion_data_scale",
    "ode": "ode",
    "batch_size": "batch_size",
}


_PROCESSOR_KEYS = frozenset(
    {
        "all_atoms",
        "receptor_radius",
        "c_alpha_max_neighbors",
        "atom_radius",
        "atom_max_neighbors",
        "remove_hs",
        "not_knn_only_graph",
        "knn_only_graph",
    }
)
_BEHAVIOR_BOOLS = {
    "old_score_model": False,
    "old_confidence_model": True,
    "tr_only_confidence": True,
    "different_schedules": False,
    "rmsd_prediction": False,
    "rot_sigmoid_schedule": False,
    "use_original_model_cache": False,
    "transfer_weights": False,
    "use_old_wrong_embedding_order": False,
    "not_fixed_knn_radius_graph": False,
    "pocket_mode_graph": False,
    "norm_by_sigma": False,
    "include_confidence_prediction": False,
    "inf_pocket_knowledge": False,
    "balance": False,
    "tp_attention": False,
    "no_model": False,
    "no_random_pocket": False,
    "resample_rdkit": False,
    "pocket_knowledge": False,
}
_LOSS_WEIGHT_DEFAULTS = {
    "tr_weight": 0.33,
    "rot_weight": 0.33,
    "tor_weight": 0.33,
    "confidence_weight": 0.33,
    "confidence_loss_weigth": 1.0,
}
_SIGMA_SCHEDULE_KEYS = ("sigma_schedule", "rot_sigma_schedule", "tor_sigma_schedule", "tr_sigma_schedule")
_SCORE_METADATA_KEYS = frozenset(
    {
        "add_bootstrapping_dataset",
        "batch_size",
        "bootstrap_alpha",
        "bootstrap_beta",
        "bootstrap_tmin",
        "bootstrapping_dataset_confidence_cutoff",
        "bootstrapping_dataset_iterations",
        "bootstrapping_dataset_max_per_complex",
        "bootstrapping_fixed_length",
        "bootstrapping_temperature",
        "cache_creation_id",
        "cache_ids_to_combine",
        "cache_path",
        "chain_cutoff",
        "combined_training",
        "confidence_dropout",
        "confidence_model_ckpt",
        "confidence_model_dir",
        "confidence_no_batchnorm",
        "config",
        "cudnn_benchmark",
        "dataloader_drop_last",
        "dataset",
        "double_val",
        "ema_rate",
        "enforce_timesplit",
        "freeze_params",
        "high_confidence_threshold",
        "inf_pocket_cutoff",
        "inf_sched_alpha",
        "inf_sched_beta",
        "inference_earlystop_goal",
        "inference_earlystop_metric",
        "inference_samples",
        "inference_secondary_metric",
        "inference_steps",
        "limit_complexes",
        "log_dir",
        "lr",
        "lr_start_factor",
        "matching_maxiter",
        "matching_popsize",
        "matching_tries",
        "max_lig_size",
        "max_receptor_size",
        "merge_clusters",
        "min_ligand_size",
        "moad_dir",
        "moad_esm_embeddings_path",
        "moad_esm_embeddings_sequences_path",
        "n_epochs",
        "not_full_dataset",
        "odd_parity",
        "num_conformers",
        "num_dataloader_workers",
        "num_inference_complexes",
        "num_workers",
        "original_model_ckpt",
        "original_model_dir",
        "pdbbind_dir",
        "pdbbind_esm_embeddings_path",
        "pdbsidechain_dir",
        "pdbsidechain_esm_embeddings_path",
        "pdbsidechain_esm_embeddings_sequences_path",
        "pin_memory",
        "pretrain_ckpt",
        "pretrain_dir",
        "project",
        "protein_file",
        "remove_promiscuous_targets",
        "remove_second_segment",
        "restart_ckpt",
        "restart_dir",
        "restart_lr",
        "rot_alpha",
        "rot_beta",
        "rot_inf_sched_alpha",
        "rot_inf_sched_beta",
        "run_name",
        "samples_per_complex",
        "sampling_alpha",
        "sampling_beta",
        "save_model_freq",
        "scheduler",
        "scheduler_patience",
        "split_test",
        "split_train",
        "split_val",
        "test_sigma_intervals",
        "tor_alpha",
        "tor_beta",
        "tor_inf_sched_alpha",
        "tor_inf_sched_beta",
        "torsional_data_dir",
        "torsional_split_path",
        "train_inference_freq",
        "train_multiplicity",
        "triple_training",
        "unroll_clusters",
        "use_ema",
        "use_full_size_protein_file",
        "val_inference_freq",
        "val_multiplicity",
        "vandermers_buffer_residue_num",
        "vandermers_max_dist",
        "vandermers_min_contacts",
        "w_decay",
        "wandb",
        "warmup_dur",
    }
)
_CONFIDENCE_METADATA_KEYS = frozenset(
    {
        "balance",
        "batch_size",
        "best_model_save_frequency",
        "cache_creation_id",
        "cache_ids_to_combine",
        "cache_path",
        "chain_cutoff",
        "ckpt",
        "config",
        "correct_torsion_sigmas",
        "data_dir",
        "dataloader_drop_last",
        "esm_embeddings_path",
        "high_confidence_threshold",
        "inf_sched_alpha",
        "inf_sched_beta",
        "inference_steps",
        "limit_complexes",
        "lm_embeddings_path",
        "log_dir",
        "lr",
        "main_metric",
        "main_metric_goal",
        "matching_maxiter",
        "matching_popsize",
        "max_lig_size",
        "model_save_frequency",
        "multiplicity",
        "n_epochs",
        "not_full_dataset",
        "odd_parity",
        "num_conformers",
        "num_workers",
        "original_model_dir",
        "project",
        "restart_dir",
        "rot_alpha",
        "rot_beta",
        "rot_inf_sched_alpha",
        "rot_inf_sched_beta",
        "run_name",
        "scale_by_sigma",
        "samples_per_complex",
        "sampling_alpha",
        "sampling_beta",
        "schedule_k",
        "schedule_m",
        "scheduler",
        "scheduler_patience",
        "split_test",
        "split_train",
        "split_val",
        "tor_alpha",
        "tor_beta",
        "tor_inf_sched_alpha",
        "tor_inf_sched_beta",
        "train_sampling",
        "w_decay",
        "wandb",
    }
)
_INFERENCE_METADATA_KEYS = frozenset(
    {
        "ckpt",
        "confidence_ckpt",
        "confidence_model_dir",
        "limit_failures",
        "model_dir",
        "old_filtering_model",
    }
)


class _IgnoredCheckpointObject:
    r"""Stub for unused upstream metadata classes while loading a DiffDock checkpoint."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._args = args
        self._kwargs = kwargs

    def __setstate__(self, state: Any) -> None:
        self._state = state


class _CheckpointUnpickler(pickle.Unpickler):
    r"""Unpickler that stubs unavailable upstream DiffDock/e3nn metadata objects."""

    def find_class(self, module: str, name: str) -> Any:
        try:
            return super().find_class(module, name)
        except (ModuleNotFoundError, AttributeError):
            if module.split(".", 1)[0] in _STUBBED_MODULE_ROOTS:
                return _IgnoredCheckpointObject
            raise


def _checkpoint_ref(item: str = "checkpoint") -> SourceRef:
    return SourceRef("checkpoint", 0, item=item)


def _load_checkpoint(path: Path) -> Any:
    r"""Load one upstream PyTorch checkpoint on CPU with optional-module stubs."""
    pickle_module = types.SimpleNamespace(
        __name__="pickle",
        Unpickler=_CheckpointUnpickler,
        load=pickle.load,
        UnpicklingError=pickle.UnpicklingError,
    )
    try:
        return torch.load(
            path,
            map_location="cpu",
            weights_only=False,
            pickle_module=pickle_module,
        )
    except Exception as error:
        fail(
            "checkpoint_invalid",
            _checkpoint_ref(str(path)),
            reason=f"unreadable checkpoint: {type(error).__name__}: {error}",
        )


def _resolve_checkpoint_path(path: str | PathLike[str], *, role: str) -> Path:
    r"""Resolve a checkpoint file or a directory containing one released checkpoint."""
    resolved = Path(path).expanduser()
    if not resolved.exists():
        fail("checkpoint_invalid", _checkpoint_ref(str(resolved)), reason=f"missing {role} checkpoint")
    if resolved.is_dir():
        preferred = _SCORE_CHECKPOINT_NAMES if role == "score" else _CONFIDENCE_CHECKPOINT_NAMES
        for name in preferred:
            candidate = resolved / name
            if candidate.is_file():
                return candidate
        candidates = sorted(
            candidate
            for pattern in ("*.pt", "*.pth", "*.bin")
            for candidate in resolved.glob(pattern)
            if candidate.is_file()
        )
        if len(candidates) == 1:
            return candidates[0]
        if not candidates:
            fail("checkpoint_invalid", _checkpoint_ref(str(resolved)), reason=f"no {role} checkpoint found")
        names = ", ".join(candidate.name for candidate in candidates)
        fail(
            "checkpoint_invalid",
            _checkpoint_ref(str(resolved)),
            reason=f"ambiguous {role} checkpoint directory ({names})",
        )
    if not resolved.is_file():
        fail("checkpoint_invalid", _checkpoint_ref(str(resolved)), reason=f"not a {role} checkpoint file")
    return resolved


def _find_sibling_config(path: Path, names: Sequence[str]) -> Path | None:
    r"""Find a released YAML config beside a checkpoint, checking the parent directory as fallback."""
    for directory in (path.parent, path.parent.parent):
        for name in names:
            candidate = directory / name
            if candidate.is_file():
                return candidate
    return None


def _resolve_config_path(
    explicit: str | PathLike[str] | None,
    checkpoint_path: Path,
    names: Sequence[str],
    *,
    label: str,
) -> Path | None:
    if explicit:
        path = Path(explicit).expanduser()
        if not path.is_file():
            fail("checkpoint_invalid", _checkpoint_ref(str(path)), reason=f"missing {label} configuration file")
        return path
    return _find_sibling_config(checkpoint_path, names)


def _read_yaml_mapping(path: Path) -> dict[str, Any]:
    r"""Read one released YAML configuration file as a plain dictionary."""
    try:
        import yaml

        text = path.read_text(encoding="utf-8")
        loaded = yaml.safe_load(text)
    except Exception as error:
        fail(
            "checkpoint_invalid",
            _checkpoint_ref(str(path)),
            reason=f"unreadable YAML configuration: {type(error).__name__}: {error}",
        )
    if loaded is None:
        return {}
    if not isinstance(loaded, Mapping):
        fail("checkpoint_invalid", _checkpoint_ref(str(path)), reason="configuration root is not a mapping")
    return {str(key): value for key, value in loaded.items()}


def _looks_like_confidence_config(raw: Mapping[str, Any], score_raw: Mapping[str, Any]) -> bool:
    r"""Disambiguate a shared ``model_parameters.yml`` fixture containing only one module's settings."""
    confidence = DiffDockConfidenceConfig()
    if raw.get("all_atoms") is True and score_raw.get("all_atoms") is not True:
        return True
    if "rmsd_classification_cutoff" in raw and "rmsd_classification_cutoff" not in score_raw:
        return True
    if "esm_embeddings_path" in raw and "esm_embeddings_path" not in score_raw:
        return True
    if raw.get("tr_sigma_max") == confidence.translation_sigma_max and score_raw.get("tr_sigma_max") != raw.get(
        "tr_sigma_max"
    ):
        return True
    if (
        raw.get("ns") == confidence.hidden_size
        and raw.get("all_atoms") is True
        and score_raw.get("ns") != raw.get("ns")
    ):
        return True
    return False


def _source_key(key: str, config_cls: type[Any]) -> SourceRef:
    return _checkpoint_ref(f"{config_cls.__name__}.{key}")


def _consume_flag_quirk(
    key: str,
    raw_value: Any,
    raw: Mapping[str, Any],
    config_cls: type[Any],
    allowed: set[str],
    values: dict[str, Any],
    consumed: set[str],
    fail_key: Any,
) -> bool:
    r"""Consume one upstream behavior, weight, or language-model configuration quirk."""
    if key in _BEHAVIOR_BOOLS:
        if bool(raw_value) != _BEHAVIOR_BOOLS[key]:
            fail_key(key, f"unsupported upstream behavior flag {key}={raw_value!r}")
        consumed.add(key)
        return True
    if key == "confidence_mode":
        if bool(raw_value) != (config_cls is DiffDockConfidenceConfig):
            fail_key(key, f"unsupported confidence_mode={raw_value!r} for {config_cls.__name__}")
        consumed.add(key)
        return True
    if key == "use_old_atom_encoder":
        if bool(raw_value) != (config_cls is DiffDockConfidenceConfig):
            fail_key(key, f"unsupported atom encoder selection {key}={raw_value!r} for {config_cls.__name__}")
        consumed.add(key)
        return True
    if key == "embed_also_ligand":
        if config_cls is DiffDockScoreConfig and not bool(raw_value):
            fail_key(key, "ligand embedding layers are required")
        consumed.add(key)
        return True
    if key == "lm_embedding_type":
        if raw_value is not None and str(raw_value).strip().lower() not in {"precompute", "precomputed"}:
            fail_key(key, f"unsupported language-model feature type {raw_value!r}; use precomputed residue features")
        consumed.add(key)
        return True
    if key in {
        "esm_num_hidden_layers",
        "esm_num_attention_heads",
        "esm_intermediate_size",
        "esm_max_position_embeddings",
    }:
        try:
            value = int(raw_value)
        except (TypeError, ValueError):
            fail_key(key, f"invalid language-model architecture value {raw_value!r}")
        else:
            if value < 1:
                fail_key(key, f"invalid language-model architecture value {raw_value!r}")
        consumed.add(key)
        return True
    if key in _LOSS_WEIGHT_DEFAULTS:
        try:
            weight_value = float(raw_value)
        except (TypeError, ValueError):
            fail_key(key, f"invalid loss weight {raw_value!r}")
        else:
            if not math.isclose(weight_value, _LOSS_WEIGHT_DEFAULTS[key], rel_tol=0.0, abs_tol=1.0e-9):
                fail_key(key, f"unsupported training loss weight {key}={raw_value!r}")
        consumed.add(key)
        return True
    if key in {"sidechain_loss_weight", "backbone_loss_weight"}:
        try:
            weight = float(raw_value)
        except (TypeError, ValueError):
            fail_key(key, f"invalid loss weight {raw_value!r}")
        else:
            if weight > 0.0:
                if config_cls is DiffDockScoreConfig and "predict_sidechain" in allowed:
                    values["predict_sidechain"] = True
                else:
                    fail_key(key, f"unsupported side-chain/backbone loss weight {key}={raw_value!r}")
        consumed.add(key)
        return True
    if key == "atom_confidence_loss_weight":
        try:
            weight = float(raw_value)
        except (TypeError, ValueError):
            fail_key(key, f"invalid loss weight {raw_value!r}")
        else:
            if weight > 0.0:
                fail_key(key, f"unsupported atom-confidence loss weight={raw_value!r}")
        consumed.add(key)
        return True
    if key == "esm_embeddings_model":
        consumed.add(key)
        if raw_value is not None:
            fail_key(
                key,
                "external language-model checkpoint selection is not supported; use precomputed residue features",
            )
        return True
    if key == "esm_vocab_size":
        consumed.add(key)
        if int(raw_value) != len(TOKENS):
            fail_key(key, f"expected canonical token vocabulary width {len(TOKENS)}, got {raw_value}")
        return True
    if key == "include_miscellaneous_atoms":
        consumed.add(key)
        if bool(raw_value):
            fail_key(key, "miscellaneous atoms are not supported")
        return True
    return False


def _consume_alias_quirk(
    key: str,
    raw_value: Any,
    raw: Mapping[str, Any],
    config_cls: type[Any],
    allowed: set[str],
    values: dict[str, Any],
    consumed: set[str],
    fail_key: Any,
) -> bool:
    r"""Consume one upstream boolean inversion, alias, or preparation configuration quirk."""
    if key in {"not_fixed_center_conv", "fixed_center_conv"}:
        if "not_fixed_center_conv" in consumed:
            return True
        flag = not bool(raw["not_fixed_center_conv"]) if "not_fixed_center_conv" in raw else bool(raw_value)
        if "center_uses_destination_features" in allowed:
            values["center_uses_destination_features"] = flag
        consumed.update(name for name in ("not_fixed_center_conv", "fixed_center_conv") if name in raw)
        return True
    if key in {
        "no_differentiate_convolutions",
        "no_torsion",
        "no_batch_norm",
        "no_aminoacid_identities",
        "no_final_step_noise",
        "no_random",
        "confidence_no_batchnorm",
    }:
        target, negate = {
            "no_differentiate_convolutions": ("separate_edge_convolutions", True),
            "no_torsion": ("predict_torsions", True),
            "no_batch_norm": ("batch_norm", True),
            "no_aminoacid_identities": ("use_amino_acid_identities", True),
            "no_final_step_noise": ("final_step_noise", True),
            "no_random": ("deterministic", False),
            "confidence_no_batchnorm": ("confidence_head_batch_norm", True),
        }[key]
        if target in allowed:
            values[target] = (not bool(raw_value)) if negate else bool(raw_value)
        consumed.add(key)
        return True
    if key == "max_radius":
        if "lig_max_radius" not in raw and "ligand_max_radius" in allowed:
            values["ligand_max_radius"] = raw_value
        consumed.add(key)
        return True
    if key == "lig_max_radius":
        if "ligand_max_radius" in allowed:
            values["ligand_max_radius"] = raw_value
        consumed.update(("max_radius", key))
        return True
    if key == "rmsd_classification_cutoff":
        if config_cls is not DiffDockConfidenceConfig:
            fail_key(key, "rmsd_classification_cutoff is only valid for the confidence configuration")
        cutoff = raw_value
        if "num_confidence_outputs" in allowed:
            values["num_confidence_outputs"] = len(cutoff) + 1 if isinstance(cutoff, (list, tuple)) else 1
        consumed.add(key)
        return True
    if key == "atom_rmsd_classification_cutoff":
        fail_key(key, "atom-level confidence outputs are not supported")
    if key == "all_atoms":
        expected = config_cls is DiffDockConfidenceConfig
        if bool(raw_value) != expected:
            fail_key(key, f"unsupported all_atoms={raw_value!r} for {config_cls.__name__}")
        consumed.add(key)
        return True
    if key in _PROCESSOR_KEYS:
        consumed.add(key)
        return True
    if key in _SIGMA_SCHEDULE_KEYS:
        consumed.add(key)
        if raw_value is not None and str(raw_value).strip().lower() != "expbeta":
            fail_key(key, f"unsupported upstream noise schedule {key}={raw_value!r}; only 'expbeta' is supported")
        return True
    return False


def _config_values(
    config_cls: type[Any],
    raw: Mapping[str, Any],
    key_map: Mapping[str, str],
    *,
    metadata_keys: frozenset[str],
) -> dict[str, Any]:
    r"""Translate released YAML keys one-to-one into canonical config fields."""
    defaults = config_cls()
    allowed = set(defaults.to_dict())
    values: dict[str, Any] = {}
    consumed: set[str] = set()

    def fail_key(key: str, reason: str) -> None:
        fail("checkpoint_invalid", _source_key(key, config_cls), reason=reason)

    for raw_key, raw_value in raw.items():
        key = str(raw_key)
        if key in consumed:
            continue
        if _consume_flag_quirk(key, raw_value, raw, config_cls, allowed, values, consumed, fail_key):
            continue
        if _consume_alias_quirk(key, raw_value, raw, config_cls, allowed, values, consumed, fail_key):
            continue
        mapped = key_map.get(key)
        if mapped is not None:
            if mapped in allowed:
                values[mapped] = raw_value
                continue
            if key in metadata_keys:
                consumed.add(key)
                continue
            fail_key(key, f"mapped configuration field {mapped!r} is unavailable on {config_cls.__name__}")
        if key in metadata_keys:
            consumed.add(key)
            continue
        fail_key(key, f"unknown or unmapped upstream YAML configuration key {key!r}")
    return values


def _config_mapping(
    config_cls: type[Any],
    raw: Mapping[str, Any],
    *,
    key_map: Mapping[str, str],
    metadata_keys: frozenset[str],
) -> Any:
    r"""Build one canonical config class from released YAML keys."""
    values = _config_values(config_cls, raw, key_map, metadata_keys=metadata_keys)
    return config_cls(**values)


def _score_config_from_mapping(raw: Mapping[str, Any]) -> DiffDockScoreConfig:
    r"""Build a score configuration from released ``model_parameters.yml`` arguments."""
    return cast(
        DiffDockScoreConfig,
        _config_mapping(
            DiffDockScoreConfig,
            raw,
            key_map=_SCORE_CONFIG_KEY_MAP,
            metadata_keys=_SCORE_METADATA_KEYS,
        ),
    )


def _confidence_config_from_mapping(raw: Mapping[str, Any]) -> DiffDockConfidenceConfig:
    r"""Build a confidence configuration from released ``model_parameters.yml`` arguments."""
    return cast(
        DiffDockConfidenceConfig,
        _config_mapping(
            DiffDockConfidenceConfig,
            raw,
            key_map=_CONFIDENCE_CONFIG_KEY_MAP,
            metadata_keys=_CONFIDENCE_METADATA_KEYS,
        ),
    )


def _inference_config_from_mapping(raw: Mapping[str, Any]) -> DiffDockInferenceConfig:
    r"""Build an inference configuration from released YAML arguments."""
    values = _config_values(
        DiffDockInferenceConfig,
        raw,
        {**_INFERENCE_CONFIG_KEY_MAP, "no_final_step_noise": "final_step_noise", "no_random": "deterministic"},
        metadata_keys=_INFERENCE_METADATA_KEYS,
    )
    return DiffDockInferenceConfig(**values)


def _processor_config_from_mappings(
    score_config: DiffDockScoreConfig,
    confidence_config: DiffDockConfidenceConfig,
    score_raw: Mapping[str, Any],
    confidence_raw: Mapping[str, Any],
) -> DiffDockProcessorConfig:
    r"""Build the processor configuration from canonical model configs and released layout arguments."""
    defaults = DiffDockProcessorConfig()
    lig_radius = score_raw.get("lig_max_radius", score_raw.get("max_radius", defaults.ligand_max_radius))
    if "not_knn_only_graph" in score_raw:
        use_knn_graph = not bool(score_raw["not_knn_only_graph"])
    elif "knn_only_graph" in score_raw:
        use_knn_graph = bool(score_raw["knn_only_graph"])
    elif "not_knn_only_graph" in confidence_raw:
        use_knn_graph = not bool(confidence_raw["not_knn_only_graph"])
    elif "knn_only_graph" in confidence_raw:
        use_knn_graph = bool(confidence_raw["knn_only_graph"])
    else:
        use_knn_graph = bool(defaults.use_knn_graph)
    return DiffDockProcessorConfig(
        receptor_radius=float(score_raw.get("receptor_radius", defaults.receptor_radius)),
        receptor_max_neighbors=int(score_raw.get("c_alpha_max_neighbors", defaults.receptor_max_neighbors)),
        ligand_max_radius=float(lig_radius),
        remove_hydrogens=bool(score_raw.get("remove_hs", defaults.remove_hydrogens)),
        receptor_atom_radius=float(score_raw.get("atom_radius", defaults.receptor_atom_radius)),
        receptor_atom_max_neighbors=int(score_raw.get("atom_max_neighbors", defaults.receptor_atom_max_neighbors)),
        use_knn_graph=use_knn_graph,
        residue_feature_size=int(score_config.residue_feature_size),
        confidence_residue_feature_size=int(confidence_config.residue_feature_size),
    )


def _translate_upstream_key(key: str) -> str:
    r"""Translate one section-relative upstream state key to its canonical OFoldX key."""
    if key.startswith("lm.lm."):
        key = "language_model." + key[len("lm.lm.") :]
    elif key.startswith("lm."):
        key = "language_model." + key[len("lm.") :]
    return ".".join(_UPSTREAM_SEGMENT_MAP.get(part, part) for part in key.split("."))


def _canonicalize_token_tensor(key: str, value: Tensor, target: Tensor) -> Tensor:
    r"""Expand one explicitly named token-indexed tensor onto the target token axis."""
    if key in _RESIDUE_TOKEN_KEYS:
        if value.ndim < 1:
            return value
        size = int(value.shape[0])
        if size == len(TOKENS):
            return value
        if size == len(_SOURCE_RESIDUE_TOKENS):
            (converted,) = _convert_diffdock_token_axis(value, dim=0)
            return converted.contiguous()
        if size == len(_SOURCE_STANDARD_RESIDUE_TOKENS):
            (converted,) = canonical_word_embeddings(
                value,
                vocabulary=_SOURCE_STANDARD_RESIDUE_TOKENS,
                aliases=_SOURCE_RESIDUE_ALIASES,
                dim=0,
            )
            return converted.contiguous()
        fail(
            "checkpoint_invalid",
            _checkpoint_ref(key),
            reason=f"unsupported residue token axis size {size}",
        )
    if key in _ESM_TOKEN_KEYS:
        if value.ndim < 1:
            return value
        if key.endswith((".bias", "lm_head.bias", "decoder.bias")) or int(target.shape[0]) == len(TOKENS):
            axis = 0
        elif target.ndim >= 2 and int(target.shape[-1]) == len(TOKENS):
            axis = target.ndim - 1
        else:
            axis = 0
        size = int(value.shape[axis])
        if size == len(TOKENS):
            return value
        if size != len(_ESM_SOURCE_TOKENS):
            fail(
                "checkpoint_invalid",
                _checkpoint_ref(key),
                reason=f"unsupported language-model token axis size {size}",
            )
        (converted,) = _convert_diffdock_esm_token_axis(value, dim=axis)
        return converted.contiguous()
    return value


def _extract_state_mapping(checkpoint: Any, *, role: str) -> dict[str, Tensor]:
    r"""Extract the tensor state mapping from a raw or wrapped upstream checkpoint."""
    if not isinstance(checkpoint, Mapping):
        fail("checkpoint_invalid", _checkpoint_ref(f"{role}_state_dict"), reason="checkpoint is not a mapping")

    def direct_tensors(mapping: Mapping[str, Any]) -> dict[str, Tensor] | None:
        if mapping and all(isinstance(key, str) and isinstance(value, Tensor) for key, value in mapping.items()):
            return dict(mapping)
        return None

    direct = direct_tensors(checkpoint)
    if direct is not None:
        return direct
    for key in ("state_dict", "model_state_dict", "model", "module", "net", "weights", "ema"):
        section = checkpoint.get(key)
        if isinstance(section, Mapping):
            tensors = direct_tensors(section)
            if tensors is not None:
                return tensors
            for nested_key in ("state_dict", "params", "model"):
                nested = section.get(nested_key)
                if isinstance(nested, Mapping):
                    tensors = direct_tensors(nested)
                    if tensors is not None:
                        return tensors
    tensors = {str(key): value for key, value in checkpoint.items() if isinstance(value, Tensor)}
    if tensors:
        return tensors
    fail("checkpoint_invalid", _checkpoint_ref(f"{role}_state_dict"), reason="checkpoint has no tensor state")


def _is_compiled_cache_key(key: str) -> bool:
    r"""Return whether an upstream key names a compiled e3nn Wigner-3j cache buffer."""
    return any(marker in key for marker in _COMPILED_CACHE_MARKERS)


def _strip_module_prefix(key: str) -> str:
    while key.startswith("module."):
        key = key.removeprefix("module.")
    return key


def _normalize_entry(raw_key: str, value: Any) -> tuple[str, str | None, Tensor]:
    r"""Normalize one source key, returning ``(section_relative_key, canonical_prefix, tensor)``."""
    if not isinstance(raw_key, str):
        fail("checkpoint_invalid", _checkpoint_ref(str(raw_key)), reason="checkpoint key is not a string")
    key = _strip_module_prefix(raw_key)
    explicit_prefix: str | None = None
    for prefix in _SECTION_PREFIXES:
        if key.startswith(prefix):
            section = "score" if prefix.startswith("score") else "confidence"
            explicit_prefix = _CANONICAL_SECTION_PREFIX[section]
            key = key[len(prefix) :]
            break
    if not isinstance(value, Tensor):
        fail(
            "checkpoint_invalid",
            _checkpoint_ref(raw_key),
            reason=f"checkpoint value is not a tensor ({type(value).__name__})",
        )
    return key, explicit_prefix, value


def _section_target_keys(model: DiffDockModel, prefix: str) -> dict[str, Tensor]:
    state = model.state_dict()
    return {key[len(prefix) :]: value for key, value in state.items() if key.startswith(prefix)}


def _is_deterministic_source_key(key: str) -> bool:
    suffix = key.rsplit(".", 1)[-1]
    return suffix in _DETERMINISTIC_KEY_SUFFIXES


def _convert_section_entry(
    key: str,
    value: Tensor,
    targets: Mapping[str, Tensor],
) -> tuple[bool, tuple[str, Tensor] | None]:
    canonical = _translate_upstream_key(key)
    if _is_deterministic_source_key(canonical):
        return True, None
    target = targets.get(canonical)
    if target is None:
        if value.numel() == 0:
            return True, None
        return False, None
    converted = _canonicalize_token_tensor(canonical, value, target)
    dtype_compatible = converted.dtype == target.dtype or (converted.is_floating_point() and target.is_floating_point())
    if tuple(converted.shape) != tuple(target.shape) or not dtype_compatible:
        return False, None
    return True, (canonical, converted)


def _entries_fit_section(
    entries: Sequence[tuple[str, Tensor]],
    model: DiffDockModel,
    prefix: str,
) -> bool:
    targets = _section_target_keys(model, prefix)
    if not entries:
        return False
    for key, value in entries:
        ok, _ = _convert_section_entry(key, value, targets)
        if not ok:
            return False
    return True


def _translate_section_entries(
    model: DiffDockModel,
    entries: Mapping[str, Tensor],
    prefix: str,
) -> dict[str, Tensor]:
    r"""Place normalized source entries in one state section, validating every key/shape/dtype."""
    targets = _section_target_keys(model, prefix)
    converted: dict[str, Tensor] = {}
    for key, value in entries.items():
        canonical = _translate_upstream_key(key)
        if _is_deterministic_source_key(canonical):
            continue
        target = targets.get(canonical)
        target_key = prefix + canonical
        if target is None:
            if value.numel() == 0:
                continue
            fail("checkpoint_invalid", _checkpoint_ref(target_key), reason="unmapped checkpoint key")
        source_value = _canonicalize_token_tensor(canonical, value, target)
        if tuple(source_value.shape) != tuple(target.shape):
            fail(
                "checkpoint_invalid",
                _checkpoint_ref(target_key),
                reason=f"shape mismatch: checkpoint {tuple(source_value.shape)} != model {tuple(target.shape)}",
            )
        if source_value.dtype != target.dtype and not (source_value.is_floating_point() and target.is_floating_point()):
            fail(
                "checkpoint_invalid",
                _checkpoint_ref(target_key),
                reason=f"dtype mismatch: checkpoint {source_value.dtype} != model {target.dtype}",
            )
        if target_key in converted:
            fail("checkpoint_invalid", _checkpoint_ref(target_key), reason="colliding translated checkpoint key")
        converted[target_key] = source_value
    return converted


def _complete_state(
    model: DiffDockModel,
    converted: dict[str, Tensor],
    prefixes: Sequence[str],
) -> None:
    r"""Reject any target key missing from the translated state."""
    target_state = model.state_dict()
    for target_key in target_state:
        if not any(target_key.startswith(prefix) for prefix in prefixes):
            continue
        if target_key not in converted:
            fail("checkpoint_invalid", _checkpoint_ref(target_key), reason="missing checkpoint key")


def _resolve_confidence_path(score_path: Path, confidence_path: str | PathLike[str] | None) -> Path:
    if confidence_path is not None:
        return _resolve_checkpoint_path(confidence_path, role="confidence")
    candidates: list[Path] = []
    if score_path.parent.name == "score_model":
        candidates.append(score_path.parent.parent / "confidence_model")
    candidates.append(score_path.parent / "confidence_model")
    candidates.append(score_path.parent.parent / "confidence_model")
    for candidate in candidates:
        if candidate.is_dir() and any((candidate / name).is_file() for name in _CONFIDENCE_CHECKPOINT_NAMES):
            return _resolve_checkpoint_path(candidate, role="confidence")
    fail(
        "checkpoint_invalid",
        _checkpoint_ref("confidence_checkpoint_path"),
        reason="confidence checkpoint path is required",
    )


def main(argv: Sequence[str] | None = None) -> None:
    r"""Run DiffDock-L checkpoint conversion from the command line."""
    raw_args = list(sys.argv[1:] if argv is None else argv)
    for alias, replacement in (
        ("--score_checkpoint_path", "--checkpoint_path"),
        ("--score_model_parameters_path", "--model_parameters_path"),
    ):
        if any(arg == alias or arg.startswith(f"{alias}=") for arg in raw_args):
            fail(
                "checkpoint_invalid",
                _checkpoint_ref(alias.lstrip("-")),
                reason=f"redundant alias; use {replacement}",
            )
    config = DiffDockConvertConfig()
    config.parse(args=argv)
    checkpoint_path = config.checkpoint_path
    if not checkpoint_path:
        fail("checkpoint_invalid", _checkpoint_ref("checkpoint_path"), reason="checkpoint_path is required")
    if not config.output_dir:
        fail("checkpoint_invalid", _checkpoint_ref("output_dir"), reason="output directory is required")
    convert_diffdock_checkpoint(
        checkpoint_path,
        config.output_dir,
        confidence_checkpoint_path=config.confidence_checkpoint_path or None,
        model_parameters_path=config.model_parameters_path or None,
        confidence_model_parameters_path=config.confidence_model_parameters_path or None,
        inference_config_path=config.inference_config_path or None,
        esm_checkpoint_path=config.esm_checkpoint_path,
        repo_id=config.repo_id,
        push_to_hub=config.push_to_hub,
        token=config.token,
        private=config.private,
    )


if __name__ == "__main__":
    main()
