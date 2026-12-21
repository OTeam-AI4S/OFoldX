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

r"""Checkpoint conversion for RFdiffusion2."""

from __future__ import annotations

import pickle
import types
from collections.abc import Mapping, Sequence
from contextlib import suppress
from os import PathLike
from pathlib import Path
from typing import Any, cast

import torch
from torch import Tensor

from ...chemistry.profile import element_class_count
from ...data.tokenization import TOKENS
from ...errors import SourceRef, fail
from ..convert import (
    ConvertConfig,
    canonical_word_embeddings,
    save_repository,
)
from .config import RfDiffusion2Config
from .model import RfDiffusion2Model
from .pipeline import RfDiffusion2Pipeline
from .processor import RfDiffusion2Processor

#: Released RFdiffusion2 token order, written in canonical spelling. Rows without a canonical
#: residue class are element/ATM geometry rows and are left unmapped.
_SOURCE_TOKENS: tuple[str | None, ...] = (
    *"ARNDCQEGHILKMFPSTWYV",
    "X",
    "<mask>",
    "DNA_A",
    "DNA_C",
    "DNA_G",
    "DNA_T",
    "DNA_X",
    "RNA_A",
    "RNA_C",
    "RNA_G",
    "RNA_U",
    "RNA_X",
    None,
    *([None] * 47),
)
#: The first 33 source token classes are residue/sequence classes; source rows 33..79 are 47 element atoms.
_SOURCE_SEQUENCE_WIDTH = 33
_SOURCE_ELEMENT_WIDTH = 47
_SOURCE_ALIASES: dict[str, str] = {"OTHER": "X"}
#: The source RFdiffusion2 template one-hot drops the chemical mask class and shifts classes above it.
_SOURCE_T1D_TOKENS: tuple[str | None, ...] = (*_SOURCE_TOKENS[:21], *_SOURCE_TOKENS[22:])
_SOURCE_T1D_TOKEN_WIDTH = 79
_SOURCE_T1D_WIDTH = 80
#: Element token columns inside the 79-class source template one-hot.
_SOURCE_T1D_ELEMENT_START = 32
_SOURCE_T1D_ELEMENT_STOP = 79
#: Canonical model token table width: 72 sequence classes followed by 47 element classes.
_MODEL_TOKEN_CLASSES = len(TOKENS) + element_class_count()
#: Fixed number of template single channels in the released checkpoint: 79 shifted token classes,
#: one per-token structure confidence channel, and 34 extra geometry/time channels.
_SOURCE_TEMPLATE_SINGLE_CHANNELS = 114
_CANONICAL_TEMPLATE_SINGLE_CHANNELS = len(TOKENS) + 1 + 34

#: Checkpoint dictionary keys that may carry the trained network state, in priority order.
_STATE_KEYS = ("model_state_dict", "final_state_dict", "state_dict", "model")
_WRAPPER_PREFIXES = ("module.", "model_state_dict.", "state_dict.", "model.")

#: Top-level released module names and their canonical OFoldX attribute names.
_TOP_LEVEL_MODULES = {
    "latent_emb": "msa_embeddings",
    "full_emb": "extra_msa_embeddings",
    "bond_emb": "bond_embeddings",
    "templ_emb": "template_embeddings",
    "recycle": "recycling",
    "simulator": "trunk",
    "c6d_pred": "distogram_head",
    "aa_pred": "sequence_head",
    "lddt_pred": "plddt_head",
    "pae_pred": "pae_head",
    "pde_pred": "pde_head",
    "bind_pred": "binder_head",
}
_TEMPLATE_MODULES = {
    "emb": "pair_projection",
    "templ_stack": "template_pair_stack",
    "attn": "pair_attention",
    "emb_t1d": "single_input_projection",
    "proj_t1d": "single_output_projection",
    "attn_tor": "torsion_attention",
}
_EMBEDDING_MODULES = {
    "emb": "msa_projection",
    "emb_q": "query_embedding",
    "emb_left": "pair_left_embedding",
    "emb_right": "pair_right_embedding",
    "emb_state": "state_embedding",
    "pos": "relative_position_embedding",
}
_POSITION_MODULES = {
    "emb_res": "residue_embedding",
    "emb_atom": "atom_embedding",
    "emb_chain": "chain_embedding",
}
_RECYCLING_MODULES = {
    "proj_dist": "distance_projection",
    "norm_pair": "pair_norm",
    "proj_sctors": "torsion_projection",
    "norm_msa": "msa_norm",
    "norm_state": "state_norm",
}
_TRUNK_BLOCKS = {"extra_block": "extra_blocks", "main_block": "main_blocks"}
_TRUNK_BLOCK_MODULES = {
    "pos": "relative_position_embedding",
    "msa2msa": "msa_update",
    "msa2pair": "msa_to_pair",
    "pair2pair": "pair_update",
    "str2str": "structure_update",
}
_MSA_UPDATE_MODULES = {
    "norm_pair": "pair_norm",
    "emb_rbf": "radial_projection",
    "norm_state": "state_norm",
    "proj_state": "state_projection",
    "row_attn": "row_attention",
    "col_attn": "column_attention",
    "ff": "transition",
}
_MSA_TO_PAIR_MODULES = {
    "norm": "msa_norm",
    "proj_left": "left_projection",
    "proj_right": "right_projection",
    "proj_out": "output_projection",
}
_PAIR_UPDATE_MODULES = {
    "norm_state": "state_norm",
    "proj_left": "left_projection",
    "proj_right": "right_projection",
    "to_gate": "gate_projection",
    "emb_rbf": "radial_projection",
    "tri_mul_out": "triangle_multiplication_outgoing",
    "tri_mul_in": "triangle_multiplication_incoming",
    "row_attn": "row_attention",
    "col_attn": "column_attention",
    "ff": "transition",
}
_STRUCTURE_UPDATE_MODULES = {
    "norm_msa": "msa_norm",
    "norm_pair": "pair_norm",
    "norm_state": "state_norm",
    "embed_node": "node_projection",
    "ff_node": "node_transition",
    "norm_node": "node_norm",
    "embed_edge": "edge_projection",
    "ff_edge": "edge_transition",
    "norm_edge": "edge_norm",
    "se3": "se3_transformer",
    "sc_predictor": "torsion_head",
}

#: Legacy checkpoint metadata keys mapped to canonical model configuration fields.
_MODEL_CONFIG_KEY_ALIASES = {
    "SE3_param": "se3",
    "SE3_param_full": "se3",
    "SE3_ref_param": "refiner_se3",
    "SE3_param_topk": "refiner_se3",
    "se3_param": "se3",
    "se3_ref_param": "refiner_se3",
    "n_extra_block": "num_extra_blocks",
    "n_main_block": "num_main_blocks",
    "n_ref_block": "num_refinement_blocks",
    "n_finetune_block": "num_finetune_blocks",
    "d_msa": "msa_size",
    "d_msa_full": "extra_msa_size",
    "d_pair": "pair_size",
    "d_templ": "template_size",
    "template_blocks": "num_template_blocks",
    "n_head_msa": "num_msa_attention_heads",
    "n_head_pair": "num_pair_attention_heads",
    "n_head_templ": "num_template_attention_heads",
    "d_hidden": "hidden_size",
    "d_hidden_templ": "template_hidden_size",
    "p_drop": "dropout",
    "refiner_topk": "refinement_top_k",
    "lj_lin": "lennard_jones_linear",
    "use_chiral_l1": "use_chiral_gradients",
    "use_lj_l1": "use_lennard_jones_gradients",
    "symmsub_k": "symmetry_subsample_k",
    "sym_method": "symmetry_method",
    "main_block": "main_repeat_block",
    "copy_main_block_template": "copy_main_repeat_template",
}
_SE3_CONFIG_KEY_ALIASES = {
    "num_layers": "num_blocks",
    "num_channels": "hidden_size",
    "n_heads": "num_attention_heads",
    "num_heads": "num_attention_heads",
    "div": "channel_reduction_factor",
    "channel_divisor": "channel_reduction_factor",
    "l0_in_features": "input_scalar_size",
    "l0_out_features": "output_scalar_size",
    "l1_in_features": "input_vector_size",
    "l1_out_features": "output_vector_size",
    "num_edge_features": "edge_size",
}
_PREPROCESS_CONFIG_KEY_ALIASES = {
    "use_cb_to_get_pair_dist": "use_cbeta_pair_distance",
    "d_t2d": "template_pair_channels",
    "str_self_cond": "structure_self_conditioning",
    "extra_feature_params": "extra_features",
    "extra_t1d_params": "extra_features",
}
_INFERENCE_CONFIG_KEY_ALIASES = {"str_self_cond": "structure_self_conditioning"}
_DIFFUSER_CONFIG_KEY_ALIASES = {
    "T": "num_flow_steps",
    "rots": "rotation_schedule",
    "trans": "translation_schedule",
    "sampling": "sampler",
}


class RfDiffusion2ConvertConfig(ConvertConfig):
    r"""CLI configuration for converting a released RFdiffusion2 checkpoint into an OFoldX repository."""


def convert_rfdiffusion2_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    config: RfDiffusion2Config | None = None,
    repo_id: str | None = None,
    push_to_hub: bool | None = None,
    token: str | None = None,
    private: bool = False,
) -> None:
    r"""
    Convert a released RFdiffusion2 checkpoint and write an OFoldX repository.

    Args:
        checkpoint_path: Path to the released RFdiffusion2 checkpoint (``RFD_140.pt`` or ``RFD_173.pt``).
        output_dir: Path to the local output repository.
        config: Explicit model and inference configuration. By default, checkpoint conversion uses
            the released architecture and public inference defaults.
        repo_id: Optional Hub repository to upload after writing locally.
        push_to_hub: Whether to upload to ``repo_id``. Defaults to uploading whenever ``repo_id`` is given.
        token: Optional Hugging Face token.
        private: Whether a newly created Hub repository is private.
    """
    model = convert_rfdiffusion2_model(checkpoint_path, config=config)
    pipeline = RfDiffusion2Pipeline(
        model=model,
        processor=RfDiffusion2Processor.from_model(model),
    )
    save_repository(
        pipeline,
        output_dir,
        repo_id=repo_id,
        push_to_hub=push_to_hub,
        token=token,
        private=private,
    )


def convert_rfdiffusion2_model(
    checkpoint_path: str | PathLike[str],
    *,
    config: RfDiffusion2Config | None = None,
) -> RfDiffusion2Model:
    r"""
    Convert a released RFdiffusion2 checkpoint and return the loaded model.

    Args:
        checkpoint_path: Path to the released RFdiffusion2 checkpoint.
        config: Explicit model and inference configuration. By default, the architecture is recovered
            from the checkpoint and the rotation schedule follows the published inference profiles.

    Returns:
        The model with strictly loaded weights in evaluation mode.
    """
    checkpoint = load_rfdiffusion2_checkpoint(checkpoint_path)
    resolved_config = rfdiffusion2_config_from_checkpoint(checkpoint) if config is None else config
    resolved_config.validate()
    reference_state = _reference_state_from_checkpoint(checkpoint)
    with torch.device("meta"):
        model = RfDiffusion2Model(resolved_config)
    translated = translate_rfdiffusion2_state(model, reference_state)
    model.load_state_dict(translated, strict=True, assign=True)
    model.eval()
    return model


def translate_rfdiffusion2_state(
    model: RfDiffusion2Model,
    reference_state: Mapping[str, Tensor],
) -> dict[str, Tensor]:
    r"""
    Translate the released RFdiffusion2 state and check that every source tensor participates.

    Released RFdiffusion2 keys are mapped onto the canonical OFoldX module tree. Token-dependent
    rows, columns, and linear blocks are regenerated onto the 72 canonical token classes. Every
    target parameter and buffer must be present, every source tensor must be consumed, and shapes
    and non-floating dtypes must be compatible. Floating tensors preserve their exact source
    precision and values; integer and boolean tensors must already match the model's expected dtype.

    Raises:
        InvalidRequestError: ``checkpoint_invalid`` for any missing, unexpected, duplicate,
            malformed, or mismatched source tensor.
    """
    target_state = model.state_dict()
    target_keys = tuple(target_state)
    target_shapes = {key: tuple(value.shape) for key, value in target_state.items()}
    translated: dict[str, Tensor] = {}
    for source_key, value in reference_state.items():
        key = convert_rfdiffusion2_state_dict_key(source_key)
        if key in translated:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=key))
        translated[key] = value
    canonical_single = int(model.template_embeddings.template_pair_stack.single_projection.in_features)
    if int(model.template_embeddings.single_input_projection.in_features) != canonical_single + 60:
        fail(
            "checkpoint_invalid",
            SourceRef("checkpoint", 0, item="template_single_channels"),
            reason="RFdiffusion2 template single and torsion feature widths disagree",
        )
    _expand_token_axes(translated, target_shapes=target_shapes)
    target = set(target_keys)
    missing = sorted(target.difference(translated))
    if missing:
        fail(
            "checkpoint_invalid",
            *(SourceRef("checkpoint", 0, item=key) for key in missing[:20]),
            missing=len(missing),
        )
    unconsumed = sorted(set(translated).difference(target))
    if unconsumed:
        fail(
            "checkpoint_invalid",
            *(SourceRef("checkpoint", 0, item=key) for key in unconsumed[:20]),
            unconsumed=len(unconsumed),
        )
    result: dict[str, Tensor] = {}
    for key in target_keys:
        value = translated[key]
        expected = target_state[key]
        if tuple(value.shape) != target_shapes[key]:
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item=key),
                expected_shape=target_shapes[key],
                actual_shape=tuple(value.shape),
            )
        if expected.is_floating_point() != value.is_floating_point():
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item=key),
                expected_dtype=str(expected.dtype),
                actual_dtype=str(value.dtype),
            )
        if not expected.is_floating_point() and expected.dtype != value.dtype:
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item=key),
                expected_dtype=str(expected.dtype),
                actual_dtype=str(value.dtype),
            )
        # Floating tensors keep the exact source precision and values; the model adopts them through
        # assign=True loading rather than silently casting to the meta-model default dtype.
        result[key] = value.contiguous()
    return result


def _convert_rows(
    tensor: Tensor,
    vocabulary: Sequence[str | None],
    *,
    target_rows: int | None = None,
) -> Tensor:
    r"""Regenerate checkpoint token rows onto canonical sequence plus element classes."""
    target = _MODEL_TOKEN_CLASSES if target_rows is None else target_rows
    if tensor.shape[0] == target:
        return tensor.contiguous()
    if target == len(TOKENS):
        (converted,) = canonical_word_embeddings(
            tensor,
            vocabulary=cast(Sequence[str], vocabulary),
            aliases=_SOURCE_ALIASES,
            dim=0,  # type: ignore
        )
        return converted.contiguous()
    if tensor.shape[0] == len(_SOURCE_TOKENS):
        sequence_rows = tensor[:_SOURCE_SEQUENCE_WIDTH]
        element_rows = tensor[_SOURCE_SEQUENCE_WIDTH:]
        (converted_sequence,) = canonical_word_embeddings(
            sequence_rows,
            vocabulary=cast(Sequence[str], vocabulary[:_SOURCE_SEQUENCE_WIDTH]),
            aliases=_SOURCE_ALIASES,
            dim=0,  # type: ignore
        )
        converted = torch.cat((converted_sequence, element_rows), dim=0)
        return converted.contiguous()
    (converted,) = canonical_word_embeddings(
        tensor,
        vocabulary=cast(Sequence[str], vocabulary),
        aliases=_SOURCE_ALIASES,
        dim=0,  # type: ignore
    )
    return converted.contiguous()


def _convert_linear_blocks(weight: Tensor, blocks: Sequence[tuple[int, int, Sequence[str | None]]]) -> Tensor:
    r"""Regenerate token-vocabulary input columns of one linear layer onto the canonical token classes."""
    pieces: list[Tensor] = []
    cursor = 0
    for start, width, vocabulary in blocks:
        if start > cursor:
            pieces.append(weight[..., cursor:start])
        (block,) = canonical_word_embeddings(
            weight[..., start : start + width],
            vocabulary=cast(Sequence[str], vocabulary),
            aliases=_SOURCE_ALIASES,
            dim=-1,  # type: ignore
        )
        pieces.append(block)
        cursor = start + width
    pieces.append(weight[..., cursor:])
    return torch.cat(pieces, dim=-1).contiguous()


def _expand_token_axes(
    state: dict[str, Tensor],
    *,
    target_shapes: Mapping[str, tuple[int, ...]],
) -> None:
    r"""
    Map source token-dependent tensors onto canonical sequence plus 47 element classes.

    Embedding tables preserve 47 element rows after the canonical sequence classes. Sequence-head
    rows use only the canonical sequence classes. Linear token inputs keep their canonical sequence
    widths and factor source element columns into companion ``element_projection`` parameters. Non-token columns
    (confidence, structural flags, torsions) keep their place.
    """
    for key in (
        "msa_embeddings.query_embedding.weight",
        "msa_embeddings.pair_left_embedding.weight",
        "msa_embeddings.pair_right_embedding.weight",
        "msa_embeddings.state_embedding.weight",
        "extra_msa_embeddings.query_embedding.weight",
    ):
        if key in state and state[key].shape[0] != _MODEL_TOKEN_CLASSES:
            state[key] = _convert_rows(state[key], _SOURCE_TOKENS)
    for key in ("sequence_head.projection.weight", "sequence_head.projection.bias"):
        if key in state and state[key].shape[0] != len(TOKENS):
            state[key] = _convert_rows(state[key], _SOURCE_TOKENS, target_rows=len(TOKENS))

    latent_key = "msa_embeddings.msa_projection.weight"
    if latent_key in state:
        weight = state[latent_key]
        if weight.ndim == 2 and weight.shape[-1] >= 2 * len(_SOURCE_TOKENS) + 4:
            element_weight = (
                weight[:, _SOURCE_SEQUENCE_WIDTH : _SOURCE_SEQUENCE_WIDTH + _SOURCE_ELEMENT_WIDTH]
                + weight[
                    :,
                    len(_SOURCE_TOKENS)
                    + _SOURCE_SEQUENCE_WIDTH : len(_SOURCE_TOKENS)
                    + _SOURCE_SEQUENCE_WIDTH
                    + _SOURCE_ELEMENT_WIDTH,
                ]
            )
            state["msa_embeddings.element_projection.weight"] = element_weight.contiguous()
            state[latent_key] = _convert_linear_blocks(
                weight,
                (
                    (0, len(_SOURCE_TOKENS), _SOURCE_TOKENS),
                    (len(_SOURCE_TOKENS), len(_SOURCE_TOKENS), _SOURCE_TOKENS),
                ),
            )

    full_key = "extra_msa_embeddings.msa_projection.weight"
    if full_key in state:
        weight = state[full_key]
        if weight.ndim == 2 and weight.shape[-1] >= len(_SOURCE_TOKENS) + 3:
            state["extra_msa_embeddings.element_projection.weight"] = weight[
                :, _SOURCE_SEQUENCE_WIDTH : _SOURCE_SEQUENCE_WIDTH + _SOURCE_ELEMENT_WIDTH
            ].contiguous()
            state[full_key] = _convert_linear_blocks(weight, ((0, len(_SOURCE_TOKENS), _SOURCE_TOKENS),))

    # Template single features hold 79 shifted token classes, one confidence channel, and extra
    # geometry/time channels. The target width is 72 classes + confidence + extras (107 at release).
    single_proj_key = "template_embeddings.template_pair_stack.single_projection.weight"
    source_t1d = (
        int(state[single_proj_key].shape[-1])
        if single_proj_key in state and state[single_proj_key].ndim == 2
        else _CANONICAL_TEMPLATE_SINGLE_CHANNELS
    )
    target_t1d = (
        int(target_shapes["template_embeddings.template_pair_stack.single_projection.weight"][-1])
        if "template_embeddings.template_pair_stack.single_projection.weight" in target_shapes
        else _CANONICAL_TEMPLATE_SINGLE_CHANNELS
    )
    legacy_t1d = source_t1d == _SOURCE_T1D_TOKEN_WIDTH + target_t1d - len(TOKENS)
    if single_proj_key in state and legacy_t1d:
        weight = state[single_proj_key]
        state["template_embeddings.template_pair_stack.element_projection.weight"] = weight[
            :, _SOURCE_T1D_ELEMENT_START:_SOURCE_T1D_ELEMENT_STOP
        ].contiguous()
        state[single_proj_key] = _convert_linear_blocks(weight, ((0, _SOURCE_T1D_TOKEN_WIDTH, _SOURCE_T1D_TOKENS),))
    single_input_key = "template_embeddings.single_input_projection.weight"
    if single_input_key in state and legacy_t1d:
        weight = state[single_input_key]
        state["template_embeddings.single_element_projection.weight"] = weight[
            :, _SOURCE_T1D_ELEMENT_START:_SOURCE_T1D_ELEMENT_STOP
        ].contiguous()
        state[single_input_key] = _convert_linear_blocks(weight, ((0, _SOURCE_T1D_TOKEN_WIDTH, _SOURCE_T1D_TOKENS),))
    pair_proj_key = "template_embeddings.pair_projection.weight"
    if pair_proj_key in state and state[pair_proj_key].ndim == 2 and legacy_t1d:
        weight = state[pair_proj_key]
        pair_channels = weight.shape[-1] - 2 * source_t1d
        if pair_channels >= 0:
            left_element_start = pair_channels + _SOURCE_T1D_ELEMENT_START
            right_element_start = pair_channels + source_t1d + _SOURCE_T1D_ELEMENT_START
            state["template_embeddings.element_left_projection.weight"] = weight[
                :, left_element_start : left_element_start + _SOURCE_ELEMENT_WIDTH
            ].contiguous()
            state["template_embeddings.element_right_projection.weight"] = weight[
                :, right_element_start : right_element_start + _SOURCE_ELEMENT_WIDTH
            ].contiguous()
            state[pair_proj_key] = _convert_linear_blocks(
                weight,
                (
                    (pair_channels, _SOURCE_T1D_TOKEN_WIDTH, _SOURCE_T1D_TOKENS),
                    (pair_channels + source_t1d, _SOURCE_T1D_TOKEN_WIDTH, _SOURCE_T1D_TOKENS),
                ),
            )
    # If the source checkpoint already used the canonical 107-channel layout, materialise empty
    # companion parameters so strict loading still sees every target key.
    for key in target_shapes:
        if (
            key.endswith("element_projection.weight")
            or key.endswith("element_left_projection.weight")
            or key.endswith("element_right_projection.weight")
        ) and key not in state:
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item=key),
                reason="source checkpoint has no released element columns to translate",
            )


class _IgnoredCheckpointObject:
    r"""Stub for unavailable released metadata classes while loading an RFdiffusion2 checkpoint."""

    def __new__(cls, *args: Any, **kwargs: Any) -> _IgnoredCheckpointObject:
        return cast("_IgnoredCheckpointObject", super().__new__(cls))

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def __setstate__(self, state: Any) -> None:
        self._state = state


class _CheckpointUnpickler(pickle.Unpickler):
    r"""Unpickler that stubs unavailable released metadata objects."""

    def find_class(self, module: str, name: str) -> Any:
        try:
            return super().find_class(module, name)
        except (ModuleNotFoundError, AttributeError):
            if module.split(".", 1)[0] in frozenset({"rf_diffusion", "omegaconf", "hydra"}):
                return type(name, (_IgnoredCheckpointObject,), {})
            raise


def load_rfdiffusion2_checkpoint(
    checkpoint_path: str | PathLike[str],
    *,
    map_location: str | torch.device = "cpu",
) -> dict[str, object]:
    r"""Load one released RFdiffusion2 checkpoint with PyTorch's restricted loader."""
    path = Path(checkpoint_path).expanduser()
    pickle_module = types.SimpleNamespace(
        __name__="pickle",
        Unpickler=_CheckpointUnpickler,
        load=pickle.load,
        UnpicklingError=pickle.UnpicklingError,
    )
    value = torch.load(
        path,
        map_location=map_location,
        weights_only=False,
        mmap=True,
        pickle_module=pickle_module,
    )
    if not isinstance(value, Mapping):
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="checkpoint"))
    return dict(value)


def _strip_wrapper_prefixes(key: str) -> str:
    changed = True
    while changed:
        changed = False
        for prefix in _WRAPPER_PREFIXES:
            if key.startswith(prefix):
                key = key[len(prefix) :]
                changed = True
    return key


def load_reference_state(checkpoint_path: str | PathLike[str]) -> dict[str, Tensor]:
    r"""Load a released RFdiffusion2 tensor state and unwrap its training-wrapper container."""
    return _reference_state_from_checkpoint(load_rfdiffusion2_checkpoint(checkpoint_path))


def _reference_state_from_checkpoint(checkpoint: Mapping[str, object]) -> dict[str, Tensor]:
    r"""Extract one unwrapped tensor state mapping from a loaded RFdiffusion2 checkpoint."""
    state: object = None
    for wrapper_key in _STATE_KEYS:
        candidate = checkpoint.get(wrapper_key)
        if isinstance(candidate, Mapping):
            state = candidate
            break
    if state is None:
        state = checkpoint
    mapping = cast(Mapping[object, object], state)
    reference_state: dict[str, Tensor] = {}
    for source_key, value in mapping.items():
        if not isinstance(source_key, str) or not isinstance(value, Tensor):
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=str(source_key)))
        key = _strip_wrapper_prefixes(source_key)
        if key in reference_state:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=key))
        reference_state[key] = value
    if not reference_state:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="model_state_dict"))
    return reference_state


def _plain_checkpoint_config(value: Any) -> Any:
    r"""Convert OmegaConf-like or mapping checkpoint metadata into plain Python containers."""
    if hasattr(value, "_val"):
        node_value = value._val
        if isinstance(node_value, (str, int, float, bool, type(None))):
            return node_value
        if node_value is not value:
            return _plain_checkpoint_config(node_value)
    if hasattr(value, "_content"):
        content = value._content
        if isinstance(content, Mapping):
            return {str(key): _plain_checkpoint_config(item) for key, item in content.items()}
        if isinstance(content, (list, tuple)):
            return [_plain_checkpoint_config(item) for item in content]
    if hasattr(value, "_state"):
        state = value._state
        if isinstance(state, Mapping):
            if "_content" in state:
                return _plain_checkpoint_config(state["_content"])
            if "_val" in state:
                return _plain_checkpoint_config(state["_val"])
    if isinstance(value, Mapping) or (hasattr(value, "items") and callable(value.items)):
        return {str(key): _plain_checkpoint_config(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_checkpoint_config(item) for item in value]
    return value


def _coerce_config_value(default: object, value: object, *, name: str) -> object:
    r"""Coerce one recovered metadata scalar to the canonical configuration field type."""
    if value is None:
        return None
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"none", "null"}:
            return None
        if isinstance(default, bool) and lowered in {"true", "1", "yes", "false", "0", "no"}:
            value = lowered in {"true", "1", "yes"}
        elif isinstance(default, (int, float)) and not isinstance(default, bool):
            with suppress(ValueError):
                value = int(value) if isinstance(default, int) else float(value)
    if isinstance(default, bool):
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)) and value in (0, 1):
            return bool(value)
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=name), reason="expected boolean configuration value")
    if isinstance(default, int) and not isinstance(default, bool):
        if isinstance(value, bool):
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item=name),
                reason="expected integer configuration value",
            )
        try:
            return int(cast(Any, value))
        except (TypeError, ValueError):
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item=name),
                reason="expected integer configuration value",
            )
    if isinstance(default, float):
        if isinstance(value, bool):
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item=name),
                reason="expected numeric configuration value",
            )
        try:
            return float(cast(Any, value))
        except (TypeError, ValueError):
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item=name),
                reason="expected numeric configuration value",
            )
    if isinstance(default, str):
        if not isinstance(value, str):
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item=name),
                reason="expected string configuration value",
            )
        return value
    if default is None:
        if isinstance(value, str):
            return value
        if isinstance(value, bool):
            return value
        try:
            return int(cast(Any, value))
        except (TypeError, ValueError):
            return value
    return value


def _normalize_conditions(
    values: Mapping[object, object],
    defaults: object,
) -> dict[str, object]:
    r"""Map released inference.conditions metadata onto canonical condition fields."""
    fields_by_name = {
        "radius_of_gyration": ("active", "rog"),
        "relative_sasa": ("active", "rasa"),
    }
    source_names = {
        "radius_of_gyration": "radius_of_gyration_v2",
        "relative_sasa": "relative_sasa_v2",
    }
    normalized: dict[str, object] = {}
    plain = _plain_checkpoint_config(values)
    mapping = plain if isinstance(plain, Mapping) else {}
    by_name = {str(key): value for key, value in mapping.items()}
    for name, fields in fields_by_name.items():
        default_condition = getattr(defaults, name)
        recovered = {field: getattr(default_condition, field) for field in fields}
        condition = by_name.get(source_names[name], by_name.get(name))
        if isinstance(condition, Mapping):
            condition_values = {str(key): value for key, value in condition.items()}
            for field in fields:
                if field in condition_values:
                    recovered[field] = _coerce_config_value(
                        getattr(default_condition, field),
                        condition_values[field],
                        name=f"conditions.{name}.{field}",
                    )
        normalized[name] = recovered
    return normalized


def _normalize_section(
    values: Mapping[object, object],
    defaults: object,
    aliases: Mapping[str, str],
    *,
    skip: Sequence[str] = (),
) -> dict[str, object]:
    r"""Map one metadata section onto recognized configuration fields with type coercion."""
    normalized: dict[str, object] = {}
    known = set(cast(Any, defaults))
    for name, value in values.items():
        source_name = str(name)
        if source_name in skip:
            continue
        canonical = aliases.get(source_name, source_name)
        if canonical not in known:
            continue
        default = getattr(defaults, canonical)
        if canonical in {"se3", "refiner_se3"}:
            if not isinstance(value, Mapping):
                continue
            nested_defaults = getattr(defaults, canonical)
            nested = _normalize_section(value, nested_defaults, _SE3_CONFIG_KEY_ALIASES)
            normalized[canonical] = {**dict(nested_defaults), **nested}
            continue
        if canonical in {"translation_schedule", "rotation_schedule"}:
            if not isinstance(value, Mapping):
                continue
            nested_defaults = getattr(defaults, canonical)
            nested_aliases = {"sample_schedule": "sampling_schedule", "exp_rate": "rate"}
            # Both published inference profiles (aa and aa_v2) override the training checkpoint's
            # rots.sample_schedule. Keep explicit inference and canonical configuration values.
            skip_training_schedule = source_name == "rots" and "train_schedule" in value
            nested = _normalize_section(
                value, nested_defaults, nested_aliases, skip=("sample_schedule",) if skip_training_schedule else ()
            )
            normalized[canonical] = {**dict(nested_defaults), **nested}
            continue
        if canonical == "sampler":
            if not isinstance(value, Mapping):
                continue
            nested_defaults = getattr(defaults, canonical)
            nested = _normalize_section(value, nested_defaults, {"num_timesteps": "num_sampling_steps"})
            normalized[canonical] = {**dict(nested_defaults), **nested}
            continue
        if canonical == "extra_features":
            if not isinstance(value, Mapping):
                continue
            normalized[canonical] = _recover_extra_feature_values(value, getattr(defaults, canonical))
            continue
        if canonical == "conditions":
            if not isinstance(value, Mapping):
                continue
            normalized[canonical] = _normalize_conditions(value, getattr(defaults, canonical))
            continue
        normalized[canonical] = _coerce_config_value(default, value, name=f"{canonical}")
    return normalized


_EXTRA_FEATURE_DEFAULTS: dict[str, dict[str, str]] = {
    "radius_of_gyration_v2": {
        "low": "radius_of_gyration_low",
        "high": "radius_of_gyration_high",
        "n_bins": "radius_of_gyration_bins",
    },
    "relative_sasa_v2": {
        "low": "relative_sasa_low",
        "high": "relative_sasa_high",
        "n_bins": "relative_sasa_bins",
    },
    "sinusoidal_timestep_embedding": {
        "embedding_dim": "timestep_embedding_dim",
        "max_positions": "timestep_max_positions",
    },
}


def _recover_extra_feature_values(
    params: Mapping[object, object],
    defaults_extra: object,
) -> dict[str, object]:
    r"""Recover flattened extra-feature parameters from canonical or legacy nested metadata."""
    recovered: dict[str, object] = {}
    # Also accept already-flat parameter names.
    flat_aliases = {
        "radius_of_gyration_low": "radius_of_gyration_low",
        "radius_of_gyration_high": "radius_of_gyration_high",
        "radius_of_gyration_bins": "radius_of_gyration_bins",
        "relative_sasa_low": "relative_sasa_low",
        "relative_sasa_high": "relative_sasa_high",
        "relative_sasa_bins": "relative_sasa_bins",
        "timestep_embedding_dim": "timestep_embedding_dim",
        "timestep_max_positions": "timestep_max_positions",
    }
    for name, value in params.items():
        source_name = str(name)
        if source_name in flat_aliases:
            canonical = flat_aliases[source_name]
            recovered[canonical] = _coerce_config_value(getattr(defaults_extra, canonical), value, name=canonical)
        elif source_name in _EXTRA_FEATURE_DEFAULTS:
            if not isinstance(value, Mapping):
                continue
            for nested_name, nested_value in value.items():
                nested_canonical = _EXTRA_FEATURE_DEFAULTS[source_name].get(str(nested_name))
                if nested_canonical is None:
                    continue
                recovered[nested_canonical] = _coerce_config_value(
                    getattr(defaults_extra, nested_canonical), nested_value, name=nested_canonical
                )
    return recovered


def _recover_extra_features(
    metadata: Mapping[str, object],
    defaults: RfDiffusion2Config,
) -> dict[str, object]:
    r"""Recover the released extra template feature parameter schema."""
    names_value = metadata.get("extra_tXd", metadata.get("extra_t1d"))
    params_value = metadata.get("extra_tXd_params", metadata.get("extra_t1d_params"))
    names = _plain_checkpoint_config(names_value) if names_value is not None else None
    if names is not None:
        expected_names = list(_EXTRA_FEATURE_DEFAULTS)
        if not isinstance(names, list) or [str(name) for name in names] != expected_names:
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item="extra_t1d"),
                reason="unsupported extra template feature list",
                expected=tuple(expected_names),
            )
    recovered: dict[str, object] = {}
    if params_value is not None:
        params = _plain_checkpoint_config(params_value)
        if isinstance(params, Mapping):
            recovered = _recover_extra_feature_values(params, defaults.preprocess.extra_features)
    return recovered


def rfdiffusion2_config_from_checkpoint(checkpoint: Mapping[str, object]) -> RfDiffusion2Config:
    r"""
    Recover the RFdiffusion2 configuration from checkpoint metadata.

    Released checkpoints store architecture fields under ``conf.rf.model`` plus top-level
    ``preprocess``, ``inference``, ``diffuser``, ``extra_t1d``, and ``extra_t1d_params`` mappings.
    Known alias keys are translated to canonical OFoldX fields, scalar values are type-coerced,
    unknown metadata keys are ignored, and the recovered configuration is validated. Template
    single and pair widths stay at the canonical 107 and 68 channels; legacy source widths
    (114 single channels) are translated at the checkpoint boundary.
    """
    defaults = RfDiffusion2Config()
    metadata: Mapping[str, object] | None = None
    for metadata_key in ("conf", "config_dict", "config"):
        candidate = checkpoint.get(metadata_key)
        if candidate is None:
            continue
        plain = _plain_checkpoint_config(candidate)
        if isinstance(plain, Mapping):
            metadata = plain
            break
    if metadata is None:
        return defaults

    rf_values = metadata.get("rf")
    rf_mapping = rf_values if isinstance(rf_values, Mapping) else metadata
    model_values = rf_mapping.get("model", metadata.get("model"))
    preprocess_values = metadata.get("preprocess", rf_mapping.get("preprocess"))
    inference_values = metadata.get("inference", rf_mapping.get("inference"))
    diffuser_values = metadata.get("diffuser", rf_mapping.get("diffuser"))

    model_update: dict[str, object] = {}
    preprocess_update: dict[str, object] = {}
    inference_update: dict[str, object] = {}
    diffuser_update: dict[str, object] = {}

    if isinstance(model_values, Mapping):
        for key in ("d_t1d", "d_t2d"):
            if key in model_values:
                try:
                    width = int(model_values[key])
                except (TypeError, ValueError):
                    width = -1
                expected = _SOURCE_TEMPLATE_SINGLE_CHANNELS if key == "d_t1d" else 68
                canonical_width = _CANONICAL_TEMPLATE_SINGLE_CHANNELS if key == "d_t1d" else 68
                if width not in {expected, canonical_width}:
                    fail(
                        "checkpoint_invalid",
                        SourceRef("checkpoint", 0, item=key),
                        expected=expected,
                        actual=model_values[key],
                    )
        model_update = _normalize_section(
            model_values,
            defaults.model,
            _MODEL_CONFIG_KEY_ALIASES,
            skip=("d_t1d", "d_t2d", "additional_dt1d"),
        )
    if isinstance(preprocess_values, Mapping):
        preprocess_update = _normalize_section(
            preprocess_values,
            defaults.preprocess,
            _PREPROCESS_CONFIG_KEY_ALIASES,
            skip=("d_t1d", "template_single_channels", "additional_template_single_channels"),
        )
        if "d_t1d" in preprocess_values:
            try:
                legacy_base = int(preprocess_values["d_t1d"])
            except (TypeError, ValueError):
                legacy_base = -1
            if legacy_base not in {
                22,
                len(TOKENS) + 1,
                _SOURCE_TEMPLATE_SINGLE_CHANNELS,
                _CANONICAL_TEMPLATE_SINGLE_CHANNELS,
            }:
                fail(
                    "checkpoint_invalid",
                    SourceRef("checkpoint", 0, item="preprocess.d_t1d"),
                    actual=preprocess_values["d_t1d"],
                )
        if "d_t2d" in preprocess_values:
            width = cast(int, _coerce_config_value(68, preprocess_values["d_t2d"], name="preprocess.d_t2d"))
            if width != 68:
                fail(
                    "checkpoint_invalid", SourceRef("checkpoint", 0, item="preprocess.d_t2d"), expected=68, actual=width
                )
    if isinstance(inference_values, Mapping):
        inference_update = _normalize_section(inference_values, defaults.inference, _INFERENCE_CONFIG_KEY_ALIASES)
        if "str_self_cond" in inference_values:
            preprocess_update.setdefault(
                "structure_self_conditioning",
                _coerce_config_value(
                    defaults.preprocess.structure_self_conditioning,
                    inference_values["str_self_cond"],
                    name="inference.str_self_cond",
                ),
            )
    if isinstance(diffuser_values, Mapping):
        diffuser_update = _normalize_section(diffuser_values, defaults.diffuser, _DIFFUSER_CONFIG_KEY_ALIASES)
        if "type" in diffuser_values and str(diffuser_values["type"]) != "flow_matching":
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item="diffuser.type"),
                reason="only flow-matching RFdiffusion2 checkpoints are supported",
            )

    extra_values = _recover_extra_features(metadata, defaults)
    if extra_values:
        base_extra = dict(defaults.preprocess.extra_features)
        extra_update = {
            **base_extra,
            **dict(cast(Mapping[str, object], preprocess_update.get("extra_features", {}))),
            **extra_values,
        }
        preprocess_update["extra_features"] = extra_update
    elif "extra_features" in preprocess_update:
        base_extra = dict(defaults.preprocess.extra_features)
        preprocess_update["extra_features"] = {
            **base_extra,
            **dict(cast(Mapping[str, object], preprocess_update["extra_features"])),
        }

    payload: dict[str, object] = {}
    if model_update:
        payload["model"] = {**dict(defaults.model), **model_update}
    if diffuser_update:
        payload["diffuser"] = {**dict(defaults.diffuser), **diffuser_update}
    if preprocess_update:
        payload["preprocess"] = {**dict(defaults.preprocess), **preprocess_update}
    if inference_update:
        payload["inference"] = {**dict(defaults.inference), **inference_update}
    if not payload:
        return defaults
    config = RfDiffusion2Config(payload)
    config.validate()
    return config


_LEAF_NAME_RENAMES = {
    "norm_msa": "msa_norm",
    "norm_pair": "pair_norm",
    "norm_state": "state_norm",
    "norm_bias": "bias_norm",
    "norm_out": "output_norm",
    "to_q": "query_projection",
    "to_k": "key_projection",
    "to_v": "value_projection",
    "to_b": "bias_projection",
    "to_g": "gate_projection",
    "to_out": "output_projection",
    "to_query": "query_projection",
    "to_key": "key_projection",
    "seq_weight": "sequence_weighting",
    "left_proj": "left_projection",
    "right_proj": "right_projection",
    "out_proj": "output_projection",
    "left_gate": "left_gate_projection",
    "right_gate": "right_gate_projection",
    "conv_in": "input_convolutions",
    "conv_out": "output_convolutions",
    "radial_func": "radial_profile",
    "to_kernel_self": "self_interaction_weights",
    "to_key_value": "key_value_projection",
    "project": "output_projection",
}

_FEED_FORWARD_RENAMES = {
    "norm": "input_norm",
    "linear1": "input_projection",
    "linear2": "output_projection",
}

_SIDECHAIN_RENAMES = {
    "norm_s0": ("msa_norm",),
    "linear_s0": ("msa_projection",),
    "norm_si": ("state_norm",),
    "linear_si": ("state_projection",),
    "linear_1": ("blocks", "0", "feed_forward", "input_projection"),
    "linear_2": ("blocks", "0", "feed_forward", "output_projection"),
    "linear_3": ("blocks", "1", "feed_forward", "input_projection"),
    "linear_4": ("blocks", "1", "feed_forward", "output_projection"),
    "linear_out": ("output_projection",),
}

_HEAD_CHILD_RENAMES = {
    "distogram_head": {"proj_symm": "symmetric_projection", "proj_asymm": "asymmetric_projection"},
    "plddt_head": {
        "norm": "input_norm",
        "linear_1": "input_projection",
        "linear_2": "hidden_projection",
        "proj": "projection",
    },
    "sequence_head": {"proj": "projection"},
    "pae_head": {"proj": "projection"},
    "pde_head": {"proj": "projection"},
    "binder_head": {"classify": "output_projection"},
}

_RADIAL_PROFILE_RENAMES = {
    "0": "input_projection",
    "1": "input_norm",
    "3": "intermediate_projections.0",
    "4": "intermediate_norms.0",
    "6": "output_projection",
}


def _translate_rfdiffusion2_se3_leaf(parts: list[str]) -> list[str] | None:
    r"""Translate the interleaved upstream SE(3) module list into named blocks and output."""
    marker = None
    for index in range(len(parts) - 2):
        if parts[index] == "se3" and parts[index + 1] == "graph_modules" and parts[index + 2].isdigit():
            marker = index
            break
    if marker is None:
        return None
    module_index = int(parts[marker + 2])
    remainder = parts[marker + 3 :]
    prefix = parts[:marker]
    if remainder[:1] == ["to_key_value"]:
        return prefix + ["blocks", str(module_index // 2), "key_value_projection", *remainder[1:]]
    if remainder[:1] == ["to_query"]:
        return prefix + ["blocks", str(module_index // 2), "query_projection", *remainder[1:]]
    if remainder[:1] == ["project"]:
        return prefix + ["blocks", str(module_index // 2), "output_projection", *remainder[1:]]
    if remainder[:1] == ["group_norm"]:
        return prefix + ["blocks", str(module_index // 2), "output_norm", *remainder]
    return prefix + ["output_projection", *remainder]


def _expand_radial_profile(parts: list[str]) -> list[str]:
    r"""Expand the legacy sequential radial MLP indices into named FeedForward projections."""
    if "radial_profile" not in parts:
        return parts
    index = parts.index("radial_profile")
    if index + 2 >= len(parts) or parts[index + 1] != "net" or parts[index + 2] not in _RADIAL_PROFILE_RENAMES:
        return parts
    replacement = _RADIAL_PROFILE_RENAMES[parts[index + 2]].split(".")
    return parts[: index + 1] + replacement + parts[index + 3 :]


def _translate_rfdiffusion2_leaf_names(key: str) -> str:
    r"""Translate legacy projection, normalization, head, and SE(3) leaf names to canonical names."""
    se3_parts = _translate_rfdiffusion2_se3_leaf(key.split("."))
    parts = se3_parts if se3_parts is not None else key.split(".")
    root = parts[0]
    head_map = _HEAD_CHILD_RENAMES.get(root)
    translated: list[str] = []
    index = 0
    while index < len(parts):
        part = parts[index]
        if index == 1 and head_map is not None:
            translated.append(head_map.get(part, part))
            index += 1
            continue
        if index + 1 < len(parts) and parts[index] == "torsion_head":
            translated.append(part)
            child = parts[index + 1]
            replacement = _SIDECHAIN_RENAMES.get(child)
            if replacement is not None:
                translated.extend(replacement)
                index += 2
            else:
                translated.append(child)
                index += 2
            continue
        if part in _LEAF_NAME_RENAMES:
            if part == "to_key_value":
                translated.extend(("key_value_projection", "convolution"))
            else:
                translated.append(_LEAF_NAME_RENAMES[part])
            index += 1
            continue
        translated.append(part)
        if index + 1 < len(parts) and part in {"feed_forward", "transition", "node_transition", "edge_transition"}:
            child = parts[index + 1]
            translated.append(_FEED_FORWARD_RENAMES.get(child, child))
            index += 2
            continue
        if index + 1 < len(parts) and (
            part
            in {
                "triangle_multiplication_outgoing",
                "triangle_multiplication_incoming",
            }
            or part.startswith("triangle_")
        ):
            child = parts[index + 1]
            triangle_names = {"norm": "input_norm", "gate": "gate_projection", "norm_out": "output_norm"}
            translated.append(triangle_names.get(child, _LEAF_NAME_RENAMES.get(child, child)))
            index += 2
            continue
        index += 1
    return ".".join(_expand_radial_profile(translated))


def convert_rfdiffusion2_state_dict_key(key: str) -> str:
    r"""
    Translate one released checkpoint tensor name to the public model module tree.

    Args:
        key: Parameter or buffer key from a released RFdiffusion2 checkpoint.

    Returns:
        Corresponding native OFoldX state-dictionary key.
    """
    key = _strip_wrapper_prefixes(key)
    parts = key.split(".")
    top_level = _TOP_LEVEL_MODULES.get(parts[0])
    if top_level is None:
        return key
    path = [top_level, *parts[1:]]
    module = parts[0]
    if module in {"latent_emb", "full_emb"}:
        if len(path) > 1 and path[1] in _EMBEDDING_MODULES:
            path[1] = _EMBEDDING_MODULES[path[1]]
        if len(path) > 2 and path[1] == "relative_position_embedding" and path[2] in _POSITION_MODULES:
            path[2] = _POSITION_MODULES[path[2]]
    elif module == "bond_emb":
        if len(path) > 1 and path[1] == "emb":
            path[1] = "projection"
    elif module == "templ_emb":
        if len(path) > 1 and path[1] in _TEMPLATE_MODULES:
            path[1] = _TEMPLATE_MODULES[path[1]]
        if len(path) > 2 and path[1] == "template_pair_stack":
            if path[2] == "proj_t1d":
                path[2] = "single_projection"
            elif path[2] == "block":
                path[2] = "blocks"
            elif path[2] == "norm":
                path[2] = "output_norm"
            if len(path) > 4 and path[2] == "blocks" and path[4] in _PAIR_UPDATE_MODULES:
                path[4] = _PAIR_UPDATE_MODULES[path[4]]
    elif module == "recycle":
        if len(path) > 1 and path[1] in _RECYCLING_MODULES:
            path[1] = _RECYCLING_MODULES[path[1]]
    elif module == "simulator":
        if len(path) > 1 and path[1] in _TRUNK_BLOCKS:
            path[1] = _TRUNK_BLOCKS[path[1]]
            if len(path) > 3 and path[3] in _TRUNK_BLOCK_MODULES:
                path[3] = _TRUNK_BLOCK_MODULES[path[3]]
                if path[3] == "relative_position_embedding" and len(path) > 4 and path[4] in _POSITION_MODULES:
                    path[4] = _POSITION_MODULES[path[4]]
                elif path[3] == "msa_update" and len(path) > 4 and path[4] in _MSA_UPDATE_MODULES:
                    path[4] = _MSA_UPDATE_MODULES[path[4]]
                elif path[3] == "msa_to_pair" and len(path) > 4 and path[4] in _MSA_TO_PAIR_MODULES:
                    path[4] = _MSA_TO_PAIR_MODULES[path[4]]
                elif path[3] == "pair_update" and len(path) > 4 and path[4] in _PAIR_UPDATE_MODULES:
                    path[4] = _PAIR_UPDATE_MODULES[path[4]]
                elif path[3] == "structure_update" and len(path) > 4 and path[4] in _STRUCTURE_UPDATE_MODULES:
                    path[4] = _STRUCTURE_UPDATE_MODULES[path[4]]
        elif len(path) > 1 and path[1] == "str_refiner":
            path[1] = "refiner"
            if len(path) > 2 and path[2] in _STRUCTURE_UPDATE_MODULES:
                path[2] = _STRUCTURE_UPDATE_MODULES[path[2]]
    return _translate_rfdiffusion2_leaf_names(".".join(path))


def main(argv: Sequence[str] | None = None) -> None:
    r"""Run RFdiffusion2 checkpoint conversion from the command line."""
    config = RfDiffusion2ConvertConfig()
    config.parse(args=argv)
    if not config.checkpoint_path or not config.output_dir:
        raise ValueError("Both --checkpoint_path and --output_dir are required")
    convert_rfdiffusion2_checkpoint(
        config.checkpoint_path,
        config.output_dir,
        repo_id=config.repo_id,
        push_to_hub=config.push_to_hub,
        token=config.token,
        private=config.private,
    )


if __name__ == "__main__":
    main()
