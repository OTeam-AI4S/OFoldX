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

r"""Checkpoint conversion for OpenFold3."""

from __future__ import annotations

import re
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from ...data.tokenization import TOKENS
from ..convert import (
    ConvertConfig,
    canonical_word_embeddings,
    canonicalize_feature_projections,
    save_repository,
    source_vocabulary_projection,
)
from .config import OpenFold3Config
from .model import OpenFold3Model
from .pipeline import OpenFold3Pipeline
from .processor import OpenFold3Processor

#: Upstream model version stored in the ``version_tensor`` buffer.
_MODEL_VERSION = torch.tensor([2, 0, 0], dtype=torch.float32)

#: Released OpenFold3 token order, written in canonical spelling.
_SOURCE_TOKENS: tuple[str, ...] = (
    *"ARNDCQEGHILKMFPSTWYVX",
    *(f"RNA_{x}" for x in "AGCUN"),
    *(f"DNA_{x}" for x in "AGCTN"),
    "-",
)
#: Aliases used for canonical classes absent from the released vocabulary.
_SOURCE_ALIASES: dict[str, str] = {"OTHER": "X"}
_SOURCE_TOKEN_FEATURE_SIZE = 2 * len(_SOURCE_TOKENS) + 1
_COORDINATE_CONDITIONER_PREFIX = "coordinate_denoiser.conditioner."
_SINGLE_PROJECTION_PREFIX = _COORDINATE_CONDITIONER_PREFIX + "single_projection."


@dataclass(frozen=True)
class _OpenFold3CheckpointEntry:
    r"""Description of one released OpenFold3 parameter set."""

    file_name: str
    version_compatibility: str | None = None


#: Released OpenFold3 parameter sets and their upstream filenames.
_OPENFOLD3_CHECKPOINT_REGISTRY = {
    "openbind-2025-06-30-174k": _OpenFold3CheckpointEntry(
        file_name="of3-ob-2025-06-30-174k.pt",
        version_compatibility=">=0.5.0",
    ),
    "openfold3-p2-145k": _OpenFold3CheckpointEntry(
        file_name="of3-p2-145k.pt",
        version_compatibility=">=0.4,<0.4.4dev0",
    ),
    "openfold3-p2-155k": _OpenFold3CheckpointEntry(
        file_name="of3-p2-155k.pt",
        version_compatibility=">=0.4,<0.4.4dev0",
    ),
    "openfold3-p1": _OpenFold3CheckpointEntry(
        file_name="of3_ft3_v1.pt",
        version_compatibility="<0.4",
    ),
}
#: Default released checkpoint name.
_DEFAULT_CHECKPOINT_NAME = "openbind-2025-06-30-174k"
#: Deprecated parameter sets retained for reference.
_LEGACY_CHECKPOINTS = ["openfold3-p1", "openfold3-p2-145k", "openfold3-p2-155k"]


class OpenFold3ConvertConfig(ConvertConfig):
    r"""Configuration for converting OpenFold3 checkpoints into OFoldX repositories."""

    init_from_ema_weights: bool = True


def convert_openfold3_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    init_from_ema_weights: bool = True,
    repo_id: str | None = None,
    push_to_hub: bool | None = None,
    token: str | None = None,
    private: bool = False,
) -> None:
    r"""
    Convert an OpenFold3 checkpoint and write an OFoldX repository.

    Args:
        checkpoint_path: Path to a released OpenFold3 parameter file or DeepSpeed checkpoint directory.
        output_dir: Path to the local output repository.
        init_from_ema_weights: Whether to use EMA weights from a Lightning checkpoint.
        repo_id: Optional Hub repository to upload after writing locally.
        push_to_hub: Whether to upload the saved repository to ``repo_id``.
        token: Optional Hugging Face token.
        private: Whether a newly created Hub repository is private.
    """
    model = convert_openfold3_model(
        checkpoint_path,
        init_from_ema_weights=init_from_ema_weights,
    )
    save_repository(
        OpenFold3Pipeline(
            model=model,
            processor=OpenFold3Processor.from_model(model),
        ),
        output_dir,
        repo_id=repo_id,
        push_to_hub=push_to_hub,
        token=token,
        private=private,
    )


def convert_openfold3_model(
    checkpoint_path: str | PathLike[str],
    *,
    init_from_ema_weights: bool = True,
) -> OpenFold3Model:
    r"""
    Convert an OpenFold3 checkpoint and return the loaded model.

    Args:
        checkpoint_path: Path to a released OpenFold3 parameter file or DeepSpeed checkpoint directory.
        init_from_ema_weights: Whether to use EMA weights from a Lightning checkpoint.

    Returns:
        The model with strictly loaded weights.

    Notes:
        Plain pretrained parameter dictionaries, Lightning checkpoints, and DeepSpeed checkpoint
        directories follow the upstream loader's state-dict extraction and version validation.
    """
    checkpoint = _load_checkpoint(checkpoint_path)
    state_dict, _ = _get_state_dict_from_checkpoint(
        checkpoint,
        init_from_ema_weights=init_from_ema_weights,
    )
    with torch.device("meta"):
        model = OpenFold3Model(OpenFold3Config())
    converted = translate_openfold3_state(model, state_dict)
    _load_openfold3_state_with_version_validation(model, converted)
    return model.eval()


def _load_ds_checkpoint(checkpoint_dir: str | PathLike[str]) -> dict[str, Any]:
    r"""Load the latest DeepSpeed checkpoint state file from a checkpoint directory."""
    directory = Path(checkpoint_dir)
    latest_path = directory / "latest"
    if not latest_path.is_file():
        raise ValueError(f"Unable to find 'latest' file at {latest_path}")
    tag = latest_path.read_text().strip()
    try:
        from deepspeed.utils import zero_to_fp32
    except ImportError as error:
        raise ImportError("DeepSpeed is required to load DeepSpeed checkpoint directories") from error
    state_file = zero_to_fp32.get_model_state_file(str(directory / tag), 2)
    return torch.load(state_file, map_location="cpu", weights_only=False)


def _load_checkpoint(checkpoint_path: str | PathLike[str]) -> dict[str, Any]:
    r"""Load an OpenFold3 parameter file or DeepSpeed checkpoint directory."""
    path = Path(checkpoint_path).expanduser()
    if path.is_dir():
        return _load_ds_checkpoint(path)
    if path.is_file():
        return torch.load(path, map_location="cpu", weights_only=False)
    raise ValueError(f"Checkpoint path {path} is not a valid file or directory.")


def _get_state_dict_from_checkpoint(
    ckpt: Mapping[str, Any],
    init_from_ema_weights: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    r"""
    Extract the model state dict from a pretrained, Lightning, or DeepSpeed checkpoint.

    Args:
        ckpt: Loaded checkpoint mapping.
        init_from_ema_weights: Whether Lightning checkpoints should select ``ckpt["ema"]["params"]``.

    Returns:
        The state dict using the upstream ``model.`` key prefix and the EMA metadata mapping.
    """
    is_pretrained_model = "module" not in ckpt and "state_dict" not in ckpt
    if is_pretrained_model:
        state_dict = {"model." + key: value for key, value in ckpt.items()}
        ema = {"params": ckpt, "decay": 0.0}
        return state_dict, ema

    ema = ckpt["ema"]
    if init_from_ema_weights:
        state_dict = {"model." + key: value for key, value in ckpt["ema"]["params"].items()}
        return state_dict, ema
    if "module" in ckpt:
        return dict(ckpt["module"]), ema
    return dict(ckpt["state_dict"]), ema


def _load_openfold3_state_with_version_validation(
    model: torch.nn.Module,
    state_dict: Mapping[str, Tensor],
) -> None:
    r"""
    Validate and load a translated OpenFold3 state dict with upstream version rules.

    Missing only ``version_tensor`` warns and loads non-strictly. Any other missing or unexpected key
    raises ``ValueError``, and a present ``version_tensor`` must equal ``[2, 0, 0]``.
    """
    state = dict(state_dict)
    loaded_version = state.pop("version_tensor", None)
    if loaded_version is not None and not torch.equal(loaded_version, _MODEL_VERSION):
        raise ValueError(
            f"Loaded checkpoint model version ({loaded_version}) does not "
            f"match current model version ({_MODEL_VERSION}). "
            "Please verify your checkpoint selection."
        )
    model_keys = set(model.state_dict().keys())
    checkpoint_keys = set(state.keys())
    missing = model_keys - checkpoint_keys
    unexpected = checkpoint_keys - model_keys
    if missing or unexpected:
        raise ValueError(
            "Checkpoint state_dict keys do not match model state_dict keys. "
            f"Missing keys: {missing}, Unexpected keys: {unexpected}"
        )
    model.load_state_dict(state, strict=True, assign=True)


def translate_openfold3_state(
    model: torch.nn.Module,
    reference_state: Mapping[str, Tensor],
) -> dict[str, Tensor]:
    r"""
    Translate an OpenFold3 reference state dict into OFoldX keys.

    Args:
        model: Target OpenFold3 model whose state dict defines target keys, shapes, and dtypes.
        reference_state: Source OpenFold3 parameter mapping, with or without the upstream ``model.`` prefix.

    Returns:
        Mapping from OFoldX parameter names to contiguous tensors with target shapes and dtypes.

    Raises:
        ValueError: If source tensors are missing, unexpected, or have incompatible shapes or dtypes.
    """
    source = _normalize_source_state(reference_state)
    targets = model.state_dict()
    canonical_conditioner = _SINGLE_PROJECTION_PREFIX + "feature_sum" in targets
    if canonical_conditioner:
        projection_key = _SINGLE_PROJECTION_PREFIX + "weight"
        projection = targets[projection_key]
        source_width = projection.shape[-1] - 2 * (len(TOKENS) - len(_SOURCE_TOKENS))
        targets = {key: value for key, value in targets.items() if not key.startswith(_SINGLE_PROJECTION_PREFIX)}
        targets[_COORDINATE_CONDITIONER_PREFIX + "single_norm.weight"] = projection.new_empty((source_width,))
        targets[projection_key] = projection.new_empty((*projection.shape[:-1], source_width))
    translated: dict[str, Tensor] = {}
    used_sources: set[str] = set()
    if "version_tensor" in source:
        loaded_version = source["version_tensor"]
        if not torch.equal(loaded_version, _MODEL_VERSION):
            raise ValueError(
                f"Loaded checkpoint model version ({loaded_version}) does not "
                f"match current model version ({_MODEL_VERSION}). "
                "Please verify your checkpoint selection."
            )
        used_sources.add("version_tensor")
    else:
        warnings.warn(
            "No version_tensor found for this checkpoint. "
            "Assuming the user knows the given checkpoint parameters are compatible "
            "with the model, continuing...",
            UserWarning,
            stacklevel=2,
        )

    for target_key, target_tensor in targets.items():
        conversion = _resolve_openfold3_target(target_key)
        if conversion is None:
            raise ValueError(f"no OpenFold3 conversion mapping for target key {target_key!r}")
        absent = [key for key in conversion.keys if key not in source]
        if absent:
            raise ValueError(f"checkpoint is missing source tensor(s) {absent!r} required for {target_key!r}")
        used_sources.update(conversion.keys)
        converted = _apply_conversion(conversion, source, target_tensor)
        _validate_converted_tensor(target_key, converted, target_tensor)
        translated[target_key] = converted

    unexpected = sorted(key for key in source if key not in used_sources and not key.startswith("sample_diffusion."))
    if unexpected:
        raise ValueError(
            "checkpoint contains unexpected OpenFold3 tensors\n"
            + "\n".join(f"  {key}" for key in unexpected[:40])
            + (f"\n  ... and {len(unexpected) - 40} more" if len(unexpected) > 40 else "")
        )
    if canonical_conditioner:
        canonicalize_feature_projections(
            translated,
            normalization=_COORDINATE_CONDITIONER_PREFIX + "single_norm.",
            projections=(_SINGLE_PROJECTION_PREFIX,),
            target=_SINGLE_PROJECTION_PREFIX,
            feature_transform=_conditioner_transform(),
        )
    return translated


@dataclass(frozen=True)
class _OpenFold3TensorSource:
    r"""Source key tuple and transform used to produce one target tensor."""

    keys: tuple[str, ...]
    transform: str = "identity"


def _one(key: str, transform: str = "identity") -> _OpenFold3TensorSource:
    return _OpenFold3TensorSource((key,), transform)


def _many(keys: Sequence[str], transform: str) -> _OpenFold3TensorSource:
    return _OpenFold3TensorSource(tuple(keys), transform)


def _normalize_source_state(reference_state: Mapping[str, Tensor]) -> dict[str, Tensor]:
    r"""Normalize upstream checkpoint keys by removing a uniform ``model.`` prefix."""
    keys = list(reference_state)
    prefixed = [key.startswith("model.") for key in keys]
    if prefixed and all(prefixed):
        return {key.removeprefix("model."): value for key, value in reference_state.items()}
    if any(prefixed):
        raise ValueError("checkpoint mixes 'model.'-prefixed and unprefixed parameter keys")
    return dict(reference_state)


def _resolve_openfold3_target(target_key: str) -> _OpenFold3TensorSource | None:
    r"""Resolve an OFoldX OpenFold3 key to its upstream source key(s) and transform."""
    direct = _TOP_LEVEL_SOURCES.get(target_key)
    if direct is not None:
        return direct
    if target_key.startswith("template_embedder."):
        return _resolve_template(target_key)
    if target_key.startswith("pairformer_stack."):
        return _resolve_pairformer(target_key, "pairformer_stack.", "pairformer_stack.")
    if target_key.startswith("confidence_pairformer_stack."):
        return _resolve_pairformer(
            target_key,
            "confidence_pairformer_stack.",
            "aux_heads.pairformer_embedding.pairformer_stack.",
        )
    if target_key.startswith("msa_trunk."):
        return _resolve_msa(target_key)
    if target_key.startswith("confidence_head."):
        return _resolve_confidence(target_key)
    if target_key.startswith("input_embeddings."):
        return _resolve_input_embeddings(target_key)
    if target_key.startswith("coordinate_denoiser."):
        return _resolve_denoiser(target_key)
    return None


_TOP_LEVEL_SOURCES: dict[str, _OpenFold3TensorSource] = {
    "version_tensor": _one("version_tensor"),
    "single_init_projection.weight": _one("input_embedder.linear_s.weight", "token_feature_axis"),
    "pair_left_projection.weight": _one("input_embedder.linear_z_i.weight", "token_feature_axis"),
    "pair_right_projection.weight": _one("input_embedder.linear_z_j.weight", "token_feature_axis"),
    "relative_position_embedder.output_projection.weight": _one("input_embedder.linear_relpos.weight"),
    "token_bond_projection.weight": _one("input_embedder.linear_token_bonds.weight"),
    "pair_recycle_norm.weight": _one("layer_norm_z.weight"),
    "pair_recycle_norm.bias": _one("layer_norm_z.bias"),
    "pair_recycle_projection.weight": _one("linear_z.weight"),
    "single_recycle_norm.weight": _one("layer_norm_s.weight"),
    "single_recycle_norm.bias": _one("layer_norm_s.bias"),
    "single_recycle_projection.weight": _one("linear_s.weight"),
    "distogram_head.projection.weight": _one("aux_heads.distogram.linear.weight"),
}


def _resolve_template(target_key: str) -> _OpenFold3TensorSource | None:
    if target_key == "template_embedder.template_projection.weight":
        return _many(
            (
                "template_embedder.template_pair_embedder.dgram_linear.weight",
                "template_embedder.template_pair_embedder.pseudo_beta_mask_linear.weight",
                "template_embedder.template_pair_embedder.aatype_linear_1.weight",
                "template_embedder.template_pair_embedder.aatype_linear_2.weight",
                "template_embedder.template_pair_embedder.x_linear.weight",
                "template_embedder.template_pair_embedder.y_linear.weight",
                "template_embedder.template_pair_embedder.z_linear.weight",
                "template_embedder.template_pair_embedder.backbone_mask_linear.weight",
            ),
            "template_projection",
        )
    mapping = {
        "template_embedder.pair_norm.weight": "template_embedder.template_pair_embedder.layer_norm_z.weight",
        "template_embedder.pair_norm.bias": "template_embedder.template_pair_embedder.layer_norm_z.bias",
        "template_embedder.pair_projection.weight": "template_embedder.template_pair_embedder.linear_z.weight",
        "template_embedder.hidden_norm.weight": "template_embedder.template_pair_stack.layer_norm.weight",
        "template_embedder.hidden_norm.bias": "template_embedder.template_pair_stack.layer_norm.bias",
        "template_embedder.output_projection.weight": "template_embedder.linear_t.weight",
    }
    if target_key in mapping:
        return _one(mapping[target_key])
    prefix = "template_embedder.pair_update_stack.blocks."
    if target_key.startswith(prefix):
        match = _BLOCK_KEY.fullmatch(target_key.removeprefix(prefix))
        if match is not None:
            block, rest = match.groups()
            source_rest = _pair_block_source(rest)
            if source_rest is not None:
                return _one(f"template_embedder.template_pair_stack.blocks.{block}.{source_rest}")
    return None


def _resolve_pairformer(
    target_key: str,
    target_prefix: str,
    source_prefix: str,
) -> _OpenFold3TensorSource | None:
    rest = target_key.removeprefix(target_prefix)
    if not rest.startswith("blocks."):
        return None
    match = _BLOCK_KEY.fullmatch(rest.removeprefix("blocks."))
    if match is None:
        return None
    block, rest = match.groups()
    source_rest = _pairformer_block_source(rest)
    if source_rest is None:
        return None
    return _one(f"{source_prefix}blocks.{block}.{source_rest}")


def _pairformer_block_source(rest: str) -> str | None:
    if rest.startswith("pair_update."):
        inner = _pair_block_source(rest.removeprefix("pair_update."))
        return None if inner is None else f"pair_stack.{inner}"
    if rest.startswith("pair_attention."):
        inner = _PAIR_ATTENTION_SOURCES.get(rest.removeprefix("pair_attention."))
        return None if inner is None else f"attn_pair_bias.{inner}"
    if rest.startswith("single_transition."):
        inner = _transition_source(rest.removeprefix("single_transition."))
        return None if inner is None else f"single_transition.{inner}"
    return None


_PAIR_ATTENTION_SOURCES = {
    "hidden_norm.weight": "layer_norm_a.weight",
    "hidden_norm.bias": "layer_norm_a.bias",
    "pair_norm.weight": "layer_norm_z.weight",
    "pair_norm.bias": "layer_norm_z.bias",
    "bias_projection.weight": "linear_z.weight",
    "attention.projection.query_projection.weight": "mha.linear_q.weight",
    "attention.projection.query_projection.bias": "mha.linear_q.bias",
    "attention.projection.key_projection.weight": "mha.linear_k.weight",
    "attention.projection.value_projection.weight": "mha.linear_v.weight",
    "attention.projection.output_projection.weight": "mha.linear_o.weight",
    "attention.projection.gate_projection.weight": "mha.linear_g.weight",
}


def _pair_block_source(rest: str) -> str | None:
    module, _, leaf = rest.partition(".")
    if module in ("triangle_multiplication_outgoing", "triangle_multiplication_incoming"):
        mapped = _TRIANGLE_MULTIPLICATION_SOURCES.get(leaf)
        if mapped is None:
            return None
        source_module = "tri_mul_out" if module.endswith("outgoing") else "tri_mul_in"
        return f"{source_module}.{mapped}"
    if module in ("triangle_attention_starting_node", "triangle_attention_ending_node"):
        mapped = _TRIANGLE_ATTENTION_SOURCES.get(leaf)
        if mapped is None:
            return None
        source_module = "tri_att_start" if module.endswith("starting_node") else "tri_att_end"
        return f"{source_module}.{mapped}"
    if module == "transition":
        mapped = _transition_source(leaf)
        return None if mapped is None else f"pair_transition.{mapped}"
    return None


_TRIANGLE_MULTIPLICATION_SOURCES = {
    "input_norm.weight": "layer_norm_in.weight",
    "input_norm.bias": "layer_norm_in.bias",
    "output_norm.weight": "layer_norm_out.weight",
    "output_norm.bias": "layer_norm_out.bias",
    "left_projection.weight": "linear_a_p.weight",
    "left_gate_projection.weight": "linear_a_g.weight",
    "right_projection.weight": "linear_b_p.weight",
    "right_gate_projection.weight": "linear_b_g.weight",
    "gate_projection.weight": "linear_g.weight",
    "output_projection.weight": "linear_z.weight",
}

_TRIANGLE_ATTENTION_SOURCES = {
    "pair_norm.weight": "layer_norm.weight",
    "pair_norm.bias": "layer_norm.bias",
    "bias_projection.weight": "linear_z.weight",
    "attention.projection.query_projection.weight": "mha.linear_q.weight",
    "attention.projection.key_projection.weight": "mha.linear_k.weight",
    "attention.projection.value_projection.weight": "mha.linear_v.weight",
    "attention.projection.output_projection.weight": "mha.linear_o.weight",
    "attention.projection.gate_projection.weight": "mha.linear_g.weight",
}

_TRANSITION_SOURCES = {
    "input_norm.weight": "layer_norm.weight",
    "input_norm.bias": "layer_norm.bias",
    "feed_forward.gate_projection.weight": "swiglu.linear_a.weight",
    "feed_forward.value_projection.weight": "swiglu.linear_b.weight",
    "feed_forward.output_projection.weight": "linear_out.weight",
}


def _transition_source(rest: str) -> str | None:
    return _TRANSITION_SOURCES.get(rest)


def _resolve_msa(target_key: str) -> _OpenFold3TensorSource | None:
    if target_key == "msa_trunk.msa_projection.weight":
        return _one("msa_module_embedder.linear_m.weight", "msa_projection")
    if target_key == "msa_trunk.token_projection.weight":
        return _one("msa_module_embedder.linear_s_input.weight", "token_feature_axis")
    if target_key.startswith("msa_trunk.final_pair_update."):
        rest = target_key.removeprefix("msa_trunk.final_pair_update.")
        if rest.startswith("outer_product_mean."):
            mapped = _outer_product_mean_source(rest.removeprefix("outer_product_mean."))
            return None if mapped is None else _one(f"msa_module.blocks.3.outer_product_mean.{mapped}")
        if rest.startswith("triangle_pair_update."):
            mapped = _pair_block_source(rest.removeprefix("triangle_pair_update."))
            return None if mapped is None else _one(f"msa_module.blocks.3.pair_stack.{mapped}")
        return None
    if target_key.startswith("msa_trunk.blocks."):
        match = _BLOCK_KEY.fullmatch(target_key.removeprefix("msa_trunk.blocks."))
        if match is None:
            return None
        block, rest = match.groups()
        if rest.startswith("msa_update.msa_pair_weighted_averaging."):
            mapped = _MSA_ATTENTION_SOURCES.get(rest.removeprefix("msa_update.msa_pair_weighted_averaging."))
            if mapped is None:
                return None
            return _one(f"msa_module.blocks.{block}.msa_att_row.{mapped}")
        if rest.startswith("msa_update.transition."):
            mapped = _transition_source(rest.removeprefix("msa_update.transition."))
            return None if mapped is None else _one(f"msa_module.blocks.{block}.msa_transition.{mapped}")
        if rest.startswith("outer_product_mean."):
            mapped = _outer_product_mean_source(rest.removeprefix("outer_product_mean."))
            return None if mapped is None else _one(f"msa_module.blocks.{block}.outer_product_mean.{mapped}")
        if rest.startswith("triangle_pair_update."):
            mapped = _pair_block_source(rest.removeprefix("triangle_pair_update."))
            return None if mapped is None else _one(f"msa_module.blocks.{block}.pair_stack.{mapped}")
    return None


_MSA_ATTENTION_SOURCES = {
    "msa_norm.weight": "layer_norm_m.weight",
    "msa_norm.bias": "layer_norm_m.bias",
    "pair_norm.weight": "layer_norm_z.weight",
    "pair_norm.bias": "layer_norm_z.bias",
    "pair_projection.weight": "linear_z.weight",
    "value_projection.weight": "linear_v.weight",
    "output_projection.weight": "linear_o.weight",
    "gate_projection.weight": "linear_g.weight",
}

_OUTER_PRODUCT_MEAN_SOURCES = {
    "msa_norm.weight": "layer_norm.weight",
    "msa_norm.bias": "layer_norm.bias",
    "left_projection.weight": "linear_1.weight",
    "right_projection.weight": "linear_2.weight",
    "output_projection.weight": "linear_out.weight",
    "output_projection.bias": "linear_out.bias",
}


def _outer_product_mean_source(rest: str) -> str | None:
    return _OUTER_PRODUCT_MEAN_SOURCES.get(rest)


def _resolve_confidence(target_key: str) -> _OpenFold3TensorSource | None:
    return _CONFIDENCE_SOURCES.get(target_key)


_CONFIDENCE_SOURCES: dict[str, _OpenFold3TensorSource] = {
    "confidence_head.pair_embedder.pair_left_projection.weight": _one(
        "aux_heads.pairformer_embedding.linear_i.weight", "token_feature_axis"
    ),
    "confidence_head.pair_embedder.pair_right_projection.weight": _one(
        "aux_heads.pairformer_embedding.linear_j.weight", "token_feature_axis"
    ),
    "confidence_head.pair_embedder.distance_one_hot_projection.weight": _one(
        "aux_heads.pairformer_embedding.linear_distance.weight"
    ),
    "confidence_head.atom_projector.plddt_norm.weight": _one("aux_heads.plddt.layer_norm.weight"),
    "confidence_head.atom_projector.plddt_norm.bias": _one("aux_heads.plddt.layer_norm.bias"),
    "confidence_head.atom_projector.plddt_weight": _one("aux_heads.plddt.linear.weight", "confidence_weight"),
    "confidence_head.atom_projector.resolved_norm.weight": _one("aux_heads.experimentally_resolved.layer_norm.weight"),
    "confidence_head.atom_projector.resolved_norm.bias": _one("aux_heads.experimentally_resolved.layer_norm.bias"),
    "confidence_head.atom_projector.resolved_weight": _one(
        "aux_heads.experimentally_resolved.linear.weight", "confidence_weight"
    ),
    "confidence_head.pair_projector.pae_norm.weight": _one("aux_heads.pae.layer_norm.weight"),
    "confidence_head.pair_projector.pae_norm.bias": _one("aux_heads.pae.layer_norm.bias"),
    "confidence_head.pair_projector.pae_projection.weight": _one("aux_heads.pae.linear.weight"),
    "confidence_head.pair_projector.pde_norm.weight": _one("aux_heads.pde.layer_norm.weight"),
    "confidence_head.pair_projector.pde_norm.bias": _one("aux_heads.pde.layer_norm.bias"),
    "confidence_head.pair_projector.pde_projection.weight": _one("aux_heads.pde.linear.weight"),
}


def _resolve_input_embeddings(target_key: str) -> _OpenFold3TensorSource | None:
    rest = target_key.removeprefix("input_embeddings.")
    atom_prefix = "input_embedder.atom_attn_enc"
    if rest.startswith("atom_conditioner."):
        return _atom_conditioner_source(
            rest.removeprefix("atom_conditioner."), f"{atom_prefix}.ref_atom_feature_embedder"
        )
    if rest.startswith("atom_pair_encoder."):
        return _atom_pair_encoder_source(rest.removeprefix("atom_pair_encoder."), atom_prefix)
    if rest == "atom_encoder.token_projection.weight":
        return _one(f"{atom_prefix}.linear_q.0.weight")
    transformed = _resolve_atom_transformer(
        rest,
        target_device_prefix="atom_encoder.atom_transformer.transformer.blocks.",
        target_bias_prefix="atom_pair_bias_projection.bias_projections.",
        target_pair_norm_prefix="atom_pair_bias_projection.pair_norms.",
        upstream_stack=f"{atom_prefix}.atom_transformer",
        q_norm="layer_norm_a_q",
        k_norm="layer_norm_a_k",
    )
    return transformed


def _atom_conditioner_source(rest: str, upstream_prefix: str) -> _OpenFold3TensorSource | None:
    mapping = {
        "reference_position_projection.weight": "linear_ref_pos.weight",
        "reference_charge_projection.weight": "linear_ref_charge.weight",
    }
    if rest in mapping:
        return _one(f"{upstream_prefix}.{mapping[rest]}")
    if rest == "atom_feature_projection.weight":
        return _many(
            (
                f"{upstream_prefix}.linear_ref_mask.weight",
                f"{upstream_prefix}.linear_ref_element.weight",
                f"{upstream_prefix}.linear_ref_atom_chars.weight",
            ),
            "concat_dim1",
        )
    return None


def _atom_pair_encoder_source(rest: str, upstream_prefix: str) -> _OpenFold3TensorSource | None:
    feature_prefix = f"{upstream_prefix}.ref_atom_feature_embedder"
    mapping = {
        "distance_vector_projection.weight": f"{feature_prefix}.linear_ref_offset.weight",
        "inverse_distance_projection.weight": f"{feature_prefix}.linear_inv_sq_dists.weight",
        "distance_mask_projection.weight": f"{feature_prefix}.linear_valid_mask.weight",
        "left_atom_projection.weight": f"{upstream_prefix}.linear_l.weight",
        "right_atom_projection.weight": f"{upstream_prefix}.linear_m.weight",
        "feed_forward.input_projection.weight": f"{upstream_prefix}.pair_mlp.1.weight",
        "feed_forward.intermediate_projections.0.weight": f"{upstream_prefix}.pair_mlp.3.weight",
        "feed_forward.output_projection.weight": f"{upstream_prefix}.pair_mlp.5.weight",
    }
    source = mapping.get(rest)
    return None if source is None else _one(source)


def _resolve_atom_transformer(
    rest: str,
    *,
    target_device_prefix: str,
    target_bias_prefix: str | None,
    target_pair_norm_prefix: str | None,
    upstream_stack: str,
    q_norm: str,
    k_norm: str | None,
) -> _OpenFold3TensorSource | None:
    if rest.startswith(target_device_prefix):
        match = _BLOCK_KEY.fullmatch(rest.removeprefix(target_device_prefix))
        if match is None:
            return None
        block, leaf = match.groups()
        base = f"{upstream_stack}.blocks.{block}."
        return _conditioned_block_source(leaf, base, q_norm=q_norm, k_norm=k_norm)
    if target_pair_norm_prefix is not None and rest.startswith(target_pair_norm_prefix):
        match = _INDEXED_WEIGHT.fullmatch(rest.removeprefix(target_pair_norm_prefix))
        if match is None:
            return None
        return _one(f"{upstream_stack}.layer_norm_z.weight")
    if target_bias_prefix is not None and rest.startswith(target_bias_prefix):
        match = _INDEXED_WEIGHT.fullmatch(rest.removeprefix(target_bias_prefix))
        if match is None:
            return None
        (block,) = match.groups()
        return _one(f"{upstream_stack}.blocks.{block}.attention_pair_bias.linear_z.weight")
    return None


def _conditioned_block_source(
    rest: str,
    base: str,
    *,
    q_norm: str,
    k_norm: str | None,
) -> _OpenFold3TensorSource | None:
    if rest.startswith("conditioned_norm."):
        return _adaln_source(rest.removeprefix("conditioned_norm."), f"{base}attention_pair_bias.{q_norm}")
    if k_norm is not None and rest.startswith("key_value_norm."):
        return _adaln_source(rest.removeprefix("key_value_norm."), f"{base}attention_pair_bias.{k_norm}")
    if rest.startswith("attention.projection."):
        mapping = {
            "query_projection.weight": "mha.linear_q.weight",
            "query_projection.bias": "mha.linear_q.bias",
            "key_projection.weight": "mha.linear_k.weight",
            "value_projection.weight": "mha.linear_v.weight",
            "output_projection.weight": "mha.linear_o.weight",
            "gate_projection.weight": "mha.linear_g.weight",
        }
        mapped = mapping.get(rest.removeprefix("attention.projection."))
        return None if mapped is None else _one(f"{base}attention_pair_bias.{mapped}")
    if rest == "output_gate_projection.weight":
        return _one(f"{base}attention_pair_bias.linear_ada_out.weight")
    if rest == "output_gate_projection.bias":
        return _one(f"{base}attention_pair_bias.linear_ada_out.bias")
    if rest.startswith("transition."):
        transition = rest.removeprefix("transition.")
        if transition == "conditioning_gate_projection.weight":
            return _one(f"{base}conditioned_transition.linear_g.weight")
        if transition == "conditioning_gate_projection.bias":
            return _one(f"{base}conditioned_transition.linear_g.bias")
        if transition.startswith("conditioned_norm."):
            return _adaln_source(
                transition.removeprefix("conditioned_norm."),
                f"{base}conditioned_transition.layer_norm",
            )
        if transition.startswith("feed_forward."):
            mapping = {
                "gate_projection.weight": "swiglu.linear_a.weight",
                "value_projection.weight": "swiglu.linear_b.weight",
                "output_projection.weight": "linear_out.weight",
            }
            mapped = mapping.get(transition.removeprefix("feed_forward."))
            return None if mapped is None else _one(f"{base}conditioned_transition.{mapped}")
    return None


def _adaln_source(rest: str, upstream_prefix: str) -> _OpenFold3TensorSource | None:
    if rest == "conditioning_norm.weight":
        return _one(f"{upstream_prefix}.layer_norm_s.weight")
    if rest == "conditioning_scale_bias":
        return _one(f"{upstream_prefix}.linear_g.bias")
    if rest == "conditioning_projection.weight":
        return _many(
            (
                f"{upstream_prefix}.linear_g.weight",
                f"{upstream_prefix}.linear_s.weight",
            ),
            "concat_dim0",
        )
    return None


def _resolve_denoiser(target_key: str) -> _OpenFold3TensorSource | None:
    rest = target_key.removeprefix("coordinate_denoiser.")
    if rest.startswith("conditioner."):
        return _resolve_conditioner(rest.removeprefix("conditioner."))
    if rest.startswith("token_refiner."):
        return _resolve_token_refiner(rest.removeprefix("token_refiner."))
    if rest.startswith("trunk_conditioning."):
        mapping = {
            "single_norm.weight": "layer_norm_s.weight",
            "single_projection.weight": "linear_s.weight",
            "pair_norm.weight": "layer_norm_z.weight",
            "pair_projection.weight": "linear_z.weight",
        }
        mapped = mapping.get(rest.removeprefix("trunk_conditioning."))
        if mapped is None:
            return None
        return _one(f"diffusion_module.atom_attn_enc.noisy_position_embedder.{mapped}")
    if rest.startswith("atom_conditioner."):
        return _atom_conditioner_source(
            rest.removeprefix("atom_conditioner."),
            "diffusion_module.atom_attn_enc.ref_atom_feature_embedder",
        )
    if rest.startswith("atom_pair_encoder."):
        return _atom_pair_encoder_source(
            rest.removeprefix("atom_pair_encoder."),
            "diffusion_module.atom_attn_enc",
        )
    if rest.startswith("atom_encoder_pair_bias_projection."):
        return _resolve_atom_pair_bias_projection(
            rest.removeprefix("atom_encoder_pair_bias_projection."),
            "diffusion_module.atom_attn_enc.atom_transformer",
        )
    if rest.startswith("atom_decoder_pair_bias_projection."):
        return _resolve_atom_pair_bias_projection(
            rest.removeprefix("atom_decoder_pair_bias_projection."),
            "diffusion_module.atom_attn_dec.atom_transformer",
        )
    if rest.startswith("atom_encoder."):
        inner = rest.removeprefix("atom_encoder.")
        if inner == "token_projection.weight":
            return _one("diffusion_module.atom_attn_enc.linear_q.0.weight")
        if inner == "noisy_position_projection.weight":
            return _one("diffusion_module.atom_attn_enc.noisy_position_embedder.linear_r.weight")
        return _resolve_atom_transformer(
            inner,
            target_device_prefix="atom_transformer.transformer.blocks.",
            target_bias_prefix=None,
            target_pair_norm_prefix=None,
            upstream_stack="diffusion_module.atom_attn_enc.atom_transformer",
            q_norm="layer_norm_a_q",
            k_norm="layer_norm_a_k",
        )
    if rest.startswith("atom_decoder."):
        inner = rest.removeprefix("atom_decoder.")
        direct = {
            "token_projection.weight": "diffusion_module.atom_attn_dec.linear_q_in.weight",
            "position_norm.weight": "diffusion_module.atom_attn_dec.layer_norm.weight",
            "position_update_projection.weight": "diffusion_module.atom_attn_dec.linear_q_out.weight",
        }
        if inner in direct:
            return _one(direct[inner])
        return _resolve_atom_transformer(
            inner,
            target_device_prefix="atom_transformer.transformer.blocks.",
            target_bias_prefix=None,
            target_pair_norm_prefix=None,
            upstream_stack="diffusion_module.atom_attn_dec.atom_transformer",
            q_norm="layer_norm_a_q",
            k_norm="layer_norm_a_k",
        )
    return None


def _resolve_atom_pair_bias_projection(
    rest: str,
    upstream_stack: str,
) -> _OpenFold3TensorSource | None:
    if rest.startswith("pair_norms."):
        match = _INDEXED_WEIGHT.fullmatch(rest.removeprefix("pair_norms."))
        if match is None:
            return None
        return _one(f"{upstream_stack}.layer_norm_z.weight")
    if rest.startswith("bias_projections."):
        match = _INDEXED_WEIGHT.fullmatch(rest.removeprefix("bias_projections."))
        if match is None:
            return None
        (block,) = match.groups()
        return _one(f"{upstream_stack}.blocks.{block}.attention_pair_bias.linear_z.weight")
    return None


def _resolve_conditioner(rest: str) -> _OpenFold3TensorSource | None:
    mapping = {
        "single_norm.weight": "diffusion_module.diffusion_conditioning.layer_norm_s.weight",
        "single_projection.weight": "diffusion_module.diffusion_conditioning.linear_s.weight",
        "noise_embedding.projection.bias": "diffusion_module.diffusion_conditioning.fourier_emb.b",
        "noise_norm.weight": "diffusion_module.diffusion_conditioning.layer_norm_n.weight",
        "noise_projection.weight": "diffusion_module.diffusion_conditioning.linear_n.weight",
        "pair_input_norm.weight": "diffusion_module.diffusion_conditioning.layer_norm_z.weight",
        "pair_projection.weight": "diffusion_module.diffusion_conditioning.linear_z.weight",
    }
    if rest in mapping:
        return _one(mapping[rest])
    if rest == "noise_embedding.projection.weight":
        return _one("diffusion_module.diffusion_conditioning.fourier_emb.w", "unsqueeze_last")
    for target_prefix, source_prefix in (
        ("transitions.", "transition_s"),
        ("pair_transitions.", "transition_z"),
    ):
        if not rest.startswith(target_prefix):
            continue
        match = re.fullmatch(r"(\d+)\.(.+)", rest.removeprefix(target_prefix))
        if match is None:
            return None
        index, leaf = match.groups()
        mapped = _transition_source(leaf)
        if mapped is None:
            return None
        return _one(f"diffusion_module.diffusion_conditioning.{source_prefix}.{index}.{mapped}")
    return None


def _resolve_token_refiner(rest: str) -> _OpenFold3TensorSource | None:
    mapping = {
        "single_norm.weight": "diffusion_module.layer_norm_s.weight",
        "single_to_token_projection.weight": "diffusion_module.linear_s.weight",
        "token_norm.weight": "diffusion_module.layer_norm_a.weight",
    }
    if rest in mapping:
        return _one(mapping[rest])
    if rest.startswith("token_encoder."):
        inner = rest.removeprefix("token_encoder.")
        if inner.startswith("pair_norms."):
            match = _INDEXED_WEIGHT.fullmatch(inner.removeprefix("pair_norms."))
            if match is None:
                return None
            return _one("diffusion_module.diffusion_transformer.layer_norm_z.weight")
        if inner.startswith("bias_projections."):
            match = _INDEXED_WEIGHT.fullmatch(inner.removeprefix("bias_projections."))
            if match is None:
                return None
            (block,) = match.groups()
            return _one(f"diffusion_module.diffusion_transformer.blocks.{block}.attention_pair_bias.linear_z.weight")
        return _resolve_atom_transformer(
            inner,
            target_device_prefix="blocks.",
            target_bias_prefix=None,
            target_pair_norm_prefix=None,
            upstream_stack="diffusion_module.diffusion_transformer",
            q_norm="layer_norm_a",
            k_norm=None,
        )
    return None


def _apply_conversion(
    conversion: _OpenFold3TensorSource,
    source: Mapping[str, Tensor],
    target: Tensor,
) -> Tensor:
    tensors = [source[key] for key in conversion.keys]
    if conversion.transform == "identity":
        converted = tensors[0]
    elif conversion.transform == "concat_dim0":
        converted = torch.cat(tensors, dim=0)
    elif conversion.transform == "concat_dim1":
        converted = torch.cat(tensors, dim=1)
    elif conversion.transform == "msa_projection":
        if len(tensors) != 1 or tensors[0].ndim != 2 or tensors[0].shape[1] != len(_SOURCE_TOKENS) + 2:
            raise ValueError("OpenFold3 MSA projection conversion expects an (*, V+2) source tensor")
        source_tensor = tensors[0]
        (residue,) = canonical_word_embeddings(
            source_tensor[:, :-2], vocabulary=_SOURCE_TOKENS, aliases=_SOURCE_ALIASES, dim=1
        )
        converted = torch.cat((residue, source_tensor[:, -2:]), dim=1)
    elif conversion.transform == "token_feature_axis":
        if len(tensors) != 1:
            raise ValueError("OpenFold3 token-feature conversion expects one source tensor")
        converted = _convert_trailing_token_feature_axis(tensors[0], dim=-1)
    elif conversion.transform == "template_projection":
        if len(tensors) != 8:
            raise ValueError("OpenFold3 template projection conversion expects eight source tensors")
        residue_i, residue_j = canonical_word_embeddings(
            tensors[2], tensors[3], vocabulary=_SOURCE_TOKENS, aliases=_SOURCE_ALIASES, dim=1
        )
        converted = torch.cat((tensors[0], tensors[1], residue_i, residue_j, *tensors[4:]), dim=1)
    elif conversion.transform == "unsqueeze_last":
        converted = tensors[0].unsqueeze(-1)
    elif conversion.transform == "confidence_weight":
        source_tensor = tensors[0]
        if source_tensor.ndim != 2 or target.ndim != 3:
            raise ValueError(
                f"confidence weight conversion expects a 2-D source and 3-D target, got "
                f"{tuple(source_tensor.shape)} and {tuple(target.shape)}"
            )
        classes, _, bins = target.shape
        converted = source_tensor.reshape(classes, bins, source_tensor.shape[-1]).permute(0, 2, 1).contiguous()
    else:
        raise ValueError(f"unknown OpenFold3 tensor transform: {conversion.transform!r}")
    return converted.detach().clone(memory_format=torch.contiguous_format)


def _convert_trailing_token_feature_axis(source: Tensor, *, dim: int) -> Tensor:
    r"""Regenerate trailing token identity and MSA profile planes onto the canonical token axis."""
    dim %= source.ndim
    source = source.movedim(dim, -1)
    size = len(_SOURCE_TOKENS)
    tail = 2 * size + 1
    if source.shape[-1] < tail:
        raise ValueError(f"OpenFold3 token-feature width {source.shape[-1]} is smaller than {tail}")
    prefix, token_features = source[..., :-tail], source[..., -tail:]
    residue, profile = canonical_word_embeddings(
        token_features[..., :size],
        token_features[..., size : 2 * size],
        vocabulary=_SOURCE_TOKENS,
        aliases=_SOURCE_ALIASES,
        dim=-1,
    )
    converted = torch.cat((prefix, residue, profile, token_features[..., 2 * size :]), dim=-1)
    return converted.movedim(-1, dim).contiguous()


def _conditioner_transform() -> Tensor:
    r"""Map canonical token planes and deletion mean to the released conditioner axes."""
    index = {token: row for row, token in enumerate(_SOURCE_TOKENS)}
    vocabulary = source_vocabulary_projection(index, _SOURCE_ALIASES)
    return torch.block_diag(vocabulary, vocabulary, vocabulary.new_ones((1, 1)))


def _validate_converted_tensor(target_key: str, converted: Tensor, target: Tensor) -> None:
    if tuple(converted.shape) != tuple(target.shape):
        raise ValueError(
            f"converted tensor for {target_key!r} has shape {tuple(converted.shape)}, "
            f"expected {tuple(target.shape)}"
        )
    if not (converted.is_floating_point() and target.is_floating_point()) and converted.dtype != target.dtype:
        raise ValueError(
            f"converted tensor for {target_key!r} has dtype {converted.dtype}, " f"expected {target.dtype}"
        )


_BLOCK_KEY = re.compile(r"(\d+)\.(.+)")
_INDEXED_WEIGHT = re.compile(r"(\d+)\.weight")


def main(argv: Sequence[str] | None = None) -> None:
    r"""Run OpenFold3 checkpoint conversion from the command line."""
    config = OpenFold3ConvertConfig()
    config.parse(args=argv)
    if not config.checkpoint_path or not config.output_dir:
        raise ValueError("Both checkpoint_path and output_dir are required")
    convert_openfold3_checkpoint(
        config.checkpoint_path,
        config.output_dir,
        init_from_ema_weights=config.init_from_ema_weights,
        repo_id=config.repo_id,
        push_to_hub=config.push_to_hub,
        token=config.token,
        private=config.private,
    )


if __name__ == "__main__":
    main()
