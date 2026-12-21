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

r"""Checkpoint conversion for RFdiffusion3."""

from __future__ import annotations

import pickle
import types
from collections.abc import Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import Any, cast

import torch
from torch import Tensor

from ...data.tokenization import TOKEN_INDEX, TOKENS
from ...errors import SourceRef, fail
from ..convert import ConvertConfig, canonical_word_embeddings, save_repository
from .config import RfDiffusion3Config
from .model import RfDiffusion3Model, canonical_sequence_mask
from .pipeline import RfDiffusion3Pipeline
from .processor import RfDiffusion3Processor

#: Checkpoint dictionary keys that may carry the trained network state, in priority order.
_STATE_KEYS = ("model_state_dict", "final_state_dict", "state_dict", "model", "module")

#: Wrapper prefixes removed repeatedly from parameter names.
_WRAPPER_PREFIXES = ("module.", "model.", "state_dict.", "net.")

#: Released RFdiffusion3 32-class AF3 sequence vocabulary, written in canonical spelling.
#: Upstream ``UNK`` (index 20) is the unknown amino acid and maps to target ``X``;
#: upstream ``<G>`` (index 31) is the alignment gap and maps to target ``<mask>``.
_SOURCE_TOKENS: tuple[str, ...] = (
    *"ARNDCQEGHILKMFPSTWYV",
    "X",  # upstream UNK -> canonical X
    *(f"RNA_{base}" for base in "ACGU"),
    "RNA_N",
    *(f"DNA_{base}" for base in "ACGT"),
    "DNA_N",
    "<mask>",  # upstream GAP <G> -> canonical <mask>
)
#: Source-to-canonical aliases made explicit for checkpoint inspection and documentation.
_SOURCE_TOKEN_ALIASES: dict[str, str] = {"UNK": "X", "<G>": "<mask>"}
#: Canonical classes absent from the source vocabulary follow the shared unknown conventions.
_SOURCE_ALIASES: dict[str, str] = {"OTHER": "X"}
_SEQUENCE_HEAD_WEIGHT_KEY = "diffusion_module.sequence_head.projection.weight"
_SEQUENCE_HEAD_BIAS_KEY = "diffusion_module.sequence_head.projection.bias"
_SEQUENCE_HEAD_MASK_SOURCE_KEY = "diffusion_module.sequence_head.valid_out_mask"
_RESIDUE_TYPE_WEIGHT_KEY = "token_initializer.token_feature_embedder.feature_projections.residue_type_features.weight"
_SEQUENCE_HEAD_MASK_KEY = "diffusion_module.sequence_head.valid_output_mask"
_FEATURE_RENAMES: dict[str, str] = {
    "ref_atom_name_chars": "reference_atom_name_characters",
    "ref_element": "reference_elements",
    "ref_charge": "reference_charges",
    "ref_mask": "reference_mask",
    "ref_is_motif_atom_with_fixed_coord": "is_motif_atom_with_fixed_coord",
    "ref_is_motif_atom_unindexed": "is_motif_atom_unindexed",
    "ref_pos": "reference_positions",
    "ref_atomwise_rasa": "reference_atomwise_rasa",
    "ref_motif_token_type": "reference_motif_token_type",
    "restype": "residue_type_features",
    "ref_plddt": "reference_plddt",
}


class RfDiffusion3ConvertConfig(ConvertConfig):
    r"""CLI configuration for converting a RFdiffusion3 checkpoint into an OFoldX repository."""


def convert_rfdiffusion3_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    config: RfDiffusion3Config | None = None,
    repo_id: str | None = None,
    push_to_hub: bool | None = None,
    token: str | None = None,
    private: bool = False,
) -> None:
    r"""
    Convert a RFdiffusion3 checkpoint and write an OFoldX repository.

    Args:
        checkpoint_path: Path to the RFdiffusion3 checkpoint.
        output_dir: Path to the local output repository.
        config: Optional architecture override; defaults to the configuration recovered from
            checkpoint metadata or the model defaults.
        repo_id: Optional Hub repository to upload after writing locally.
        push_to_hub: Whether to upload to ``repo_id``. Defaults to uploading whenever ``repo_id`` is given.
        token: Optional Hugging Face token.
        private: Whether a newly created Hub repository is private.
    """
    model = convert_rfdiffusion3_model(checkpoint_path, config=config)
    pipeline = RfDiffusion3Pipeline(
        model=model,
        processor=RfDiffusion3Processor.from_model(model),
    )
    save_repository(
        pipeline,
        output_dir,
        repo_id=repo_id,
        push_to_hub=push_to_hub,
        token=token,
        private=private,
    )


def convert_rfdiffusion3_model(
    checkpoint_path: str | PathLike[str],
    *,
    config: RfDiffusion3Config | None = None,
) -> RfDiffusion3Model:
    r"""
    Convert a RFdiffusion3 checkpoint and return the loaded model.

    Args:
        checkpoint_path: Path to the RFdiffusion3 checkpoint.
        config: Optional architecture override; defaults to the architecture stored in the
            checkpoint metadata when available and the RFdiffusion3 defaults otherwise.

    Returns:
        The model with strictly loaded weights in evaluation mode.
    """
    checkpoint = _load_rfdiffusion3_checkpoint(checkpoint_path)
    resolved_config = _rfdiffusion3_config_from_checkpoint(checkpoint) if config is None else config
    reference_state = _extract_state(checkpoint)
    with torch.device("meta"):
        model = RfDiffusion3Model(resolved_config)
    translated = translate_rfdiffusion3_state(model, reference_state)
    model.load_state_dict(translated, strict=True, assign=True)
    model.eval()
    return model


def translate_rfdiffusion3_state(
    model: torch.nn.Module,
    reference_state: Mapping[str, Tensor],
) -> dict[str, Tensor]:
    r"""
    Translate the RFdiffusion3 source state and check that every source tensor participates.

    Wrapper prefixes are stripped from the source mapping and source parameter names are translated
    onto the OFoldX module tree. Token-indexed sequence-head logits and the ``residue_type_features`` token feature
    projection are regenerated from the source 32-class AF3 sequence vocabulary onto the 72
    canonical token classes. Every target parameter must be present, every source tensor must be
    consumed, and shapes must match. Floating-point source tensors retain their exact dtype and values
    (the model adopts the checkpoint precision when loaded with ``assign=True``); integer and boolean
    tensors must match the target dtype exactly.

    Raises:
        InvalidRequestError: ``checkpoint_invalid`` for any missing, unexpected, duplicate,
            malformed, or mismatched source tensor.
    """
    source = _normalize_reference_state(reference_state)
    target_state = model.state_dict()
    target_keys = tuple(target_state)
    target = set(target_keys)
    if _SEQUENCE_HEAD_MASK_KEY not in source:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=_SEQUENCE_HEAD_MASK_KEY))
    converted_mask = _convert_sequence_head_mask(source.pop(_SEQUENCE_HEAD_MASK_KEY), _SEQUENCE_HEAD_MASK_KEY)
    expected_mask = _canonical_sequence_mask()
    if not torch.equal(converted_mask.detach().to(device="cpu", dtype=torch.bool), expected_mask):
        fail(
            "checkpoint_invalid",
            SourceRef("checkpoint", 0, item=_SEQUENCE_HEAD_MASK_KEY),
            reason="source sequence-head valid mask disagrees with the canonical token classes",
        )
    sequence_head = getattr(getattr(model, "diffusion_module", None), "sequence_head", None)
    model_mask = getattr(sequence_head, "valid_output_mask", None)
    if isinstance(model_mask, Tensor) and not model_mask.is_meta and not torch.equal(model_mask.cpu(), expected_mask):
        fail(
            "checkpoint_invalid",
            SourceRef("checkpoint", 0, item=_SEQUENCE_HEAD_MASK_KEY),
            reason="model sequence-head valid mask disagrees with canonical token classes",
        )
    missing = sorted(target.difference(source))
    if missing:
        fail(
            "checkpoint_invalid",
            *(SourceRef("checkpoint", 0, item=key) for key in missing[:20]),
            missing=len(missing),
        )
    unconsumed = sorted(set(source).difference(target))
    if unconsumed:
        fail(
            "checkpoint_invalid",
            *(SourceRef("checkpoint", 0, item=key) for key in unconsumed[:20]),
            unconsumed=len(unconsumed),
        )
    translated: dict[str, Tensor] = {}
    # Iterate in source order so converted state dictionaries preserve the
    # upstream hierarchy ordering rather than reordering by target declaration.
    for key in source:
        value = _convert_reference_value(key, source[key], target_state[key])
        expected = target_state[key]
        if tuple(value.shape) != tuple(expected.shape):
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item=key),
                expected_shape=tuple(expected.shape),
                actual_shape=tuple(value.shape),
            )
        if value.dtype == expected.dtype or (expected.is_floating_point() and value.is_floating_point()):
            # Preserve the checkpoint's exact floating precision and values; loading with
            # ``assign=True`` retains the source dtype instead of silently casting.
            converted = value
        else:
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item=key),
                expected_dtype=str(expected.dtype),
                actual_dtype=str(value.dtype),
            )
        translated[key] = converted.contiguous()
    return translated


def _convert_reference_value(key: str, value: Tensor, expected: Tensor) -> Tensor:
    r"""Apply checkpoint value conversions that do not depend on the parameter name alone."""
    if key in (_SEQUENCE_HEAD_WEIGHT_KEY, _SEQUENCE_HEAD_BIAS_KEY):
        return _convert_sequence_head_tensor(value, key)
    if key == _RESIDUE_TYPE_WEIGHT_KEY:
        return _convert_residue_type_weight(value, expected, key)
    if (
        key.startswith("diffusion_module.time_fourier_embeddings.")
        and key.endswith(".projection.weight")
        and tuple(value.shape) != tuple(expected.shape)
        and value.numel() == expected.numel()
        and expected.ndim == 2
        and expected.shape[1] == 1
    ):
        return value.reshape(expected.shape)
    return value


def _convert_sequence_head_tensor(source: Tensor, key: str) -> Tensor:
    r"""Regenerate a sequence-head weight or bias on the canonical 72-class token axis."""
    if source.ndim not in (1, 2) or source.shape[0] not in (len(_SOURCE_TOKENS), len(TOKENS)):
        fail(
            "checkpoint_invalid",
            SourceRef("checkpoint", 0, item=key),
            expected_shape_rows=len(TOKENS),
            actual_shape=tuple(source.shape),
        )
    if source.shape[0] == len(TOKENS):
        return source
    (converted,) = canonical_word_embeddings(
        source,
        vocabulary=_SOURCE_TOKENS,
        aliases=_SOURCE_ALIASES,
        dim=0,
    )
    return converted.contiguous()


def _canonical_sequence_mask() -> Tensor:
    r"""Boolean mask of canonical standard amino-acid, RNA, and DNA token classes.

    RFdiffusion3's upstream mask may allow the unknown nucleotide classes
    ``RNA_N`` and ``DNA_N``; OFoldX deliberately masks those unknown nucleotide
    classes out of sequence decoding. The checkpoint converter therefore maps
    their source mask entries to ``False`` rather than requiring equality with
    the upstream true set.
    """
    return canonical_sequence_mask()


def _convert_sequence_head_mask(source: Tensor, key: str) -> Tensor:
    r"""Translate a sequence-head valid mask onto the canonical 72-class token axis and validate it."""
    if source.ndim != 1 or source.shape[0] not in (len(_SOURCE_TOKENS), len(TOKENS)):
        fail(
            "checkpoint_invalid",
            SourceRef("checkpoint", 0, item=key),
            expected_shape=(len(TOKENS),),
            actual_shape=tuple(source.shape),
        )
    if source.dtype != torch.bool:
        fail(
            "checkpoint_invalid",
            SourceRef("checkpoint", 0, item=key),
            expected_dtype=str(torch.bool),
            actual_dtype=str(source.dtype),
        )
    if source.shape[0] == len(TOKENS):
        return source.contiguous()
    if source.is_meta:
        return _canonical_sequence_mask()
    mask = torch.zeros(len(TOKENS), dtype=torch.bool, device=source.device)
    # Upstream can mark RNA_N/DNA_N valid; canonical OFoldX masking excludes
    # both unknown nucleotide classes and maps those source entries to False.
    canonical_excluded = {"RNA_N", "DNA_N"}
    for index, token in enumerate(_SOURCE_TOKENS):
        if bool(source[index].item()) and token in TOKEN_INDEX and token not in canonical_excluded:
            mask[TOKEN_INDEX[token]] = True
    return mask


def _convert_residue_type_weight(
    source: Tensor,
    expected: Tensor,
    key: str,
) -> Tensor:
    r"""Expand the ``residue_type_features`` inputs of its token feature embedding onto the canonical classes."""
    if tuple(source.shape) == tuple(expected.shape):
        return source
    if (
        source.ndim != 2
        or expected.ndim != 2
        or source.shape[0] != expected.shape[0]
        or source.shape[1] != len(_SOURCE_TOKENS)
        or expected.shape[1] != len(TOKENS)
    ):
        fail(
            "checkpoint_invalid",
            SourceRef("checkpoint", 0, item=key),
            expected_shape=(expected.shape[0], len(_SOURCE_TOKENS)),
            actual_shape=tuple(source.shape),
        )
    (converted,) = canonical_word_embeddings(
        source,
        vocabulary=_SOURCE_TOKENS,
        aliases=_SOURCE_ALIASES,
        dim=1,
    )
    return converted.contiguous()


class _IgnoredCheckpointObject:
    r"""Stub for unavailable metadata classes while loading a RFdiffusion3 checkpoint."""

    def __new__(cls, *args: Any, **kwargs: Any) -> _IgnoredCheckpointObject:
        return cast("_IgnoredCheckpointObject", super().__new__(cls))

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def __setstate__(self, state: Any) -> None:
        self._state = state


class _CheckpointUnpickler(pickle.Unpickler):
    r"""Unpickler that stubs unavailable metadata objects."""

    def find_class(self, module: str, name: str) -> Any:
        try:
            return super().find_class(module, name)
        except (ModuleNotFoundError, AttributeError):
            if module.split(".", 1)[0] in frozenset({"omegaconf", "hydra"}):
                return type(name, (_IgnoredCheckpointObject,), {})
            raise


def _load_rfdiffusion3_checkpoint(
    checkpoint_path: str | PathLike[str],
    *,
    map_location: str | torch.device = "cpu",
) -> dict[str, object]:
    r"""Load one RFdiffusion3 checkpoint with a restricted unpickler for unavailable metadata classes."""
    path = Path(checkpoint_path).expanduser()
    if not path.is_file():
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=str(path)))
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


def _reference_state_from_checkpoint(checkpoint: Mapping[str, object]) -> dict[str, Tensor]:
    r"""Extract one unwrapped source-key tensor state mapping from a loaded checkpoint."""
    container: Mapping[str, Any] = checkpoint
    for _ in range(len(_STATE_KEYS)):
        nested_key = next(
            (
                key
                for key in _STATE_KEYS
                if key in container and isinstance(container[key], Mapping) and _looks_like_state(container[key])
            ),
            None,
        )
        if nested_key is None:
            break
        container = cast(Mapping[str, Any], container[nested_key])
    state: dict[str, Tensor] = {}
    for source_key, value in container.items():
        if not isinstance(source_key, str) or not isinstance(value, Tensor):
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=str(source_key)))
        key = source_key
        changed = True
        while changed:
            changed = False
            for prefix in _WRAPPER_PREFIXES:
                if key.startswith(prefix):
                    key = key[len(prefix) :]
                    changed = True
        if key in state:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=key))
        state[key] = value
    if not state:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="state_dict"))
    return state


def _load_reference_state(checkpoint_path: str | PathLike[str]) -> dict[str, Tensor]:
    r"""Load a released RFdiffusion3 source-key tensor state after unwrapping its checkpoint container."""
    return _reference_state_from_checkpoint(_load_rfdiffusion3_checkpoint(checkpoint_path))


def _extract_state(checkpoint: Mapping[str, Any]) -> dict[str, Tensor]:
    r"""Unwrap state_dict/model/module containers, strip wrappers and translate names."""
    container: Mapping[str, Any] = checkpoint
    for _ in range(len(_STATE_KEYS)):
        nested_key = next(
            (
                key
                for key in _STATE_KEYS
                if key in container and isinstance(container[key], Mapping) and _looks_like_state(container[key])
            ),
            None,
        )
        if nested_key is None:
            break
        container = cast(Mapping[str, Any], container[nested_key])
    reference_state: dict[str, Tensor] = {}
    for source_key, value in container.items():
        if not isinstance(source_key, str) or not isinstance(value, Tensor):
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=str(source_key)))
        if source_key.startswith("shadow.") or source_key.endswith(".use_rmsnorm") or source_key == "use_rmsnorm":
            continue
        key = convert_rfdiffusion3_state_dict_key(source_key)
        if not key:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
        if key in reference_state:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=key))
        reference_state[key] = value
    if not reference_state:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="state_dict"))
    return reference_state


def _looks_like_state(value: Mapping[Any, Any]) -> bool:
    r"""Whether a mapping looks like a tensor state dictionary rather than metadata."""
    if not value:
        return False
    return all(isinstance(key, str) for key in value) and any(isinstance(item, Tensor) for item in value.values())


def _normalize_reference_state(reference_state: Mapping[str, Tensor]) -> dict[str, Tensor]:
    r"""Normalize a reference mapping by unwrapping containers and stripping wrappers."""
    if not isinstance(reference_state, Mapping):
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="checkpoint"))
    if any(isinstance(value, Mapping) for value in reference_state.values()):
        return _extract_state(cast(Mapping[str, Any], reference_state))
    result: dict[str, Tensor] = {}
    for raw_key, value in reference_state.items():
        if not isinstance(raw_key, str) or not isinstance(value, Tensor):
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=str(raw_key)))
        if raw_key.startswith("shadow.") or raw_key.endswith(".use_rmsnorm") or raw_key == "use_rmsnorm":
            continue
        key = convert_rfdiffusion3_state_dict_key(raw_key)
        if not key:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=raw_key))
        if key in result:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=key))
        result[key] = value
    if not result:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="state_dict"))
    return result


def _plain_config(value: Any) -> Any:
    r"""Convert an OmegaConf or mapping config tree into plain Python containers."""
    if hasattr(value, "_state"):
        state = value._state
        if isinstance(state, Mapping):
            if "_content" in state:
                return _plain_config(state["_content"])
            if "_val" in state:
                return _plain_config(state["_val"])
    if isinstance(value, Mapping) or (hasattr(value, "items") and callable(value.items)):
        return {str(key): _plain_config(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_config(item) for item in value]
    return value


def _merge_known_config(base: Any, update: Mapping[str, Any]) -> Any:
    r"""Override known leaves of ``base`` with matching keys from ``update``."""
    if isinstance(base, Mapping) and isinstance(update, Mapping):
        merged = dict(base)
        for key, value in update.items():
            if key not in base or str(key).startswith("_"):
                continue
            if isinstance(base[key], Mapping):
                if isinstance(value, Mapping) or (hasattr(value, "items") and callable(value.items)):
                    merged[key] = _merge_known_config(base[key], _plain_config(value))
            elif isinstance(base[key], list):
                if isinstance(value, (list, tuple)):
                    merged[key] = _plain_config(value)
            elif isinstance(value, (str, int, float, bool)) or value is None:
                merged[key] = value
        return merged
    return base


def _reject_unsupported_config(value: Any) -> None:
    r"""Reject released metadata switches for unsupported triangle or residual behavior."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            name = str(key)
            if name in {"use_triangle_attn", "use_triangle_mult"} and bool(item):
                fail(
                    "checkpoint_invalid",
                    SourceRef("checkpoint", 0, item=name),
                    reason="triangle operations are unsupported",
                )
            if name == "no_residual_connection_between_attention_and_transition" and bool(item):
                fail(
                    "checkpoint_invalid",
                    SourceRef("checkpoint", 0, item=name),
                    reason="missing attention-transition residual is unsupported",
                )
            if name in {"n_registers", "num_registers"} and int(item) != 0:
                fail(
                    "checkpoint_invalid",
                    SourceRef("checkpoint", 0, item=name),
                    reason="register tokens are unsupported",
                )
            if name == "solver" and str(item) != "af3":
                fail(
                    "checkpoint_invalid",
                    SourceRef("checkpoint", 0, item=name),
                    reason="only the AF3 reverse-diffusion integrator is supported",
                )
            if name == "secondary_stochasticity_min_noise_level" and float(item) != 0.0:
                fail(
                    "checkpoint_invalid",
                    SourceRef("checkpoint", 0, item=name),
                    reason="secondary stochasticity thresholds are unsupported",
                )
            if name == "inference_noise_scaling_factor" and float(item) != 1.0:
                fail(
                    "checkpoint_invalid",
                    SourceRef("checkpoint", 0, item=name),
                    reason="inference noise scaling is unsupported",
                )
            _reject_unsupported_config(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _reject_unsupported_config(item)


def _translate_config_key(parent_path: tuple[str, ...], key: str) -> str:
    r"""Translate one source architecture-metadata field name to its canonical configuration name."""
    if not parent_path:
        return {
            "c_s": "single_size",
            "c_z": "pair_size",
            "c_atom": "atom_size",
            "c_atompair": "atom_pair_size",
            "inference_sampler": "sampler",
        }.get(key, key)
    parent = parent_path[-1]
    if parent == "token_initializer":
        return {
            "n_pairformer_blocks": "num_pairformer_blocks",
            "token_1d_features": "token_features",
            "atom_1d_features": "atom_features",
        }.get(key, key)
    if parent in {"token_features", "atom_features"}:
        return _FEATURE_RENAMES.get(key, key)
    if parent == "relative_position_encoding":
        return {"r_max": "max_residue_offset", "s_max": "max_chain_offset"}.get(key, key)
    if parent == "attention_pair_bias":
        return {"n_head": "num_attention_heads", "kq_norm": "query_key_norm"}.get(key, key)
    if parent == "pairformer_block":
        return {
            "p_drop": "dropout",
            "n_transition": "transition_expansion",
            "use_triangle_attn": "use_triangle_attention",
            "use_triangle_mult": "use_triangle_multiplication",
        }.get(key, key)
    if parent == "cross_attention_block":
        return {
            "n_head": "num_attention_heads",
            "c_model": "model_size",
            "kq_norm": "query_key_norm",
        }.get(key, key)
    if parent in {"atom_transformer_block", "transformer_block"}:
        return {
            "n_head": "num_attention_heads",
            "kq_norm": "query_key_norm",
            "no_residual_connection_between_attention_and_transition": "omit_attention_transition_residual",
            "n_attn_seq_neighbours": "num_attention_neighbours",
            "n_attn_keys": "num_attention_keys",
        }.get(key, key)
    if parent == "atom_transformer":
        return {"n_blocks": "num_blocks"}.get(key, key)
    if parent in {"atom_attention_encoder", "atom_attention_decoder"}:
        return {"n_blocks": "num_blocks"}.get(key, key)
    if parent == "diffusion_token_encoder":
        return {"n_pairformer_blocks": "num_pairformer_blocks"}.get(key, key)
    if parent == "diffusion_transformer":
        return {
            "n_block": "num_blocks",
            "n_registers": "num_registers",
            "n_local_tokens": "num_local_tokens",
            "n_keys": "num_attention_keys",
            "diffusion_transformer_block": "transformer_block",
        }.get(key, key)
    if parent == "upcast":
        return {"n_split": "num_splits"}.get(key, key)
    if parent == "diffusion_module":
        return {
            "c_token": "token_size",
            "c_t_embed": "time_embedding_size",
            "f_pred": "prediction_type",
            "n_attn_seq_neighbours": "num_attention_neighbours",
            "n_attn_keys": "num_attention_keys",
            "n_recycle": "num_recycles",
        }.get(key, key)
    if parent == "sampler":
        return {
            "num_timesteps": "num_sampling_steps",
            "min_t": "min_time",
            "max_t": "max_time",
            "s_min": "min_noise_level",
            "s_max": "max_noise_level",
            "p": "noise_schedule_exponent",
            "gamma_0": "initial_stochasticity",
            "gamma_min": "stochasticity_min_noise_level",
            "s_trans": "translation_noise_scale",
            "s_jitter_origin": "origin_jitter_scale",
            "cfg_scale": "guidance_scale",
            "cfg_t_max": "guidance_max_time",
            "cfg_features": "guidance_features",
            "n_recycle": "num_recycles",
            "sym_step_frac": "symmetry_step_fraction",
        }.get(key, key)
    if parent == "inference":
        return {"n_batches": "num_batches"}.get(key, key)
    return key


def _translate_config_tree(value: Any, path: tuple[str, ...] = ()) -> Any:
    r"""Translate source architecture metadata recursively onto canonical field names."""
    if isinstance(value, Mapping) or (hasattr(value, "items") and callable(value.items)):
        translated: dict[str, Any] = {}
        for key, item in value.items():
            name = str(key)
            if name == "_target_":
                continue
            translated_key = _translate_config_key(path, name)
            if translated_key == "guidance_features" and isinstance(item, (list, tuple)):
                translated[translated_key] = [_FEATURE_RENAMES.get(str(token), str(token)) for token in item]
            else:
                translated[translated_key] = _translate_config_tree(item, (*path, translated_key))
        return translated
    if isinstance(value, (list, tuple)):
        return [_translate_config_tree(item, path) for item in value]
    return value


def _canonicalize_config_mapping(values: Mapping[str, Any]) -> dict[str, Any]:
    r"""Keep the recovered ``residue_type_features`` token feature on the canonical 72-class width."""
    merged = dict(values)
    token_initializer = merged.get("token_initializer")
    if isinstance(token_initializer, Mapping):
        token_initializer = dict(token_initializer)
        token_features = token_initializer.get("token_features")
        if isinstance(token_features, Mapping):
            token_features = dict(token_features)
            if "residue_type_features" in token_features:
                token_features["residue_type_features"] = len(TOKENS)
            token_initializer["token_features"] = token_features
        merged["token_initializer"] = token_initializer
    return merged


def _rfdiffusion3_config_from_checkpoint(checkpoint: Mapping[str, object]) -> RfDiffusion3Config:
    r"""
    Recover the RFdiffusion3 architecture configuration from checkpoint metadata.

    Metadata stored under ``train_cfg`` (``model.net``), ``conf``, ``config_dict``, or ``config``
    may contain known architecture fields; recognized values override the defaults recursively
    after source field names are translated in this converter. The recovered configuration
    always uses the canonical ``len(TOKENS)`` residue-type feature width. When no architecture
    metadata is present, the default configuration is returned unchanged.
    """
    defaults = RfDiffusion3Config()
    for metadata_key in ("train_cfg", "conf", "config_dict", "config"):
        metadata = checkpoint.get(metadata_key)
        if (
            not isinstance(metadata, Mapping)
            and not (hasattr(metadata, "items") and callable(metadata.items))
            and not hasattr(metadata, "_state")
        ):
            continue
        values = _plain_config(metadata)
        if metadata_key == "train_cfg":
            values = values.get("model", {}).get("net", values)
        else:
            model_values = values.get("model")
            if isinstance(model_values, Mapping):
                values = model_values
        if isinstance(values, Mapping):
            _reject_unsupported_config(values)
            translated = _translate_config_tree(values)
            merged = _merge_known_config(defaults.to_dict(), translated)
            config = RfDiffusion3Config(_canonicalize_config_mapping(merged))
            config.validate()
            return config
    config = RfDiffusion3Config()
    config.validate()
    return config


class _UnknownKey(Exception):
    r"""Signal that a checkpoint key is not a source alias handled by the translator."""


def convert_rfdiffusion3_state_dict_key(key: str) -> str:
    r"""
    Translate one source checkpoint tensor name to the public model module tree.

    Args:
        key: Parameter or buffer key from a RFdiffusion3 checkpoint.

    Returns:
        Corresponding native OFoldX state-dictionary key, including the sequence-head valid-output
        mask checked against the canonical token classes during translation.
    """
    changed = True
    while changed:
        changed = False
        for prefix in _WRAPPER_PREFIXES:
            if key.startswith(prefix):
                key = key[len(prefix) :]
                changed = True
    if key == _SEQUENCE_HEAD_MASK_SOURCE_KEY:
        return _SEQUENCE_HEAD_MASK_KEY
    try:
        if key.startswith("token_initializer."):
            return "token_initializer." + _translate_token_initializer_key(key.split(".")[1:])
        if key.startswith("diffusion_module."):
            return "diffusion_module." + _translate_diffusion_module_key(key.split(".")[1:])
    except _UnknownKey:
        return key
    return key


def _translate_feature_embedder_tail(parts: list[str]) -> list[str]:
    if len(parts) < 3 or parts[0] != "embedders":
        raise _UnknownKey
    feature = _FEATURE_RENAMES.get(parts[1], parts[1])
    return ["feature_projections", feature, *parts[2:]]


def _translate_gated_attention_tail(parts: list[str]) -> list[str]:
    if not parts:
        raise _UnknownKey
    head, rest = parts[0], parts[1:]
    if head == "ln_q":
        return ["query_norm", *rest]
    if head == "ln_kv":
        return ["context_norm", *rest]
    if head == "to_q":
        return ["query_projection", *rest]
    if head == "to_k":
        return ["key_projection", *rest]
    if head == "to_v":
        return ["value_projection", *rest]
    if head == "k_norm":
        return ["key_rms_norm", *rest]
    if head == "q_norm":
        return ["query_rms_norm", *rest]
    if head == "to_g":
        if not rest or rest[0] != "0":
            raise _UnknownKey
        return ["gate_projection", *rest[1:]]
    if head == "to_out":
        if not rest or rest[0] != "0":
            raise _UnknownKey
        return ["output_projection", *rest[1:]]
    if head == "to_b":
        if not rest:
            raise _UnknownKey
        if rest[0] == "0":
            return ["pair_bias_norm", *rest[1:]]
        if rest[0] == "1":
            return ["pair_bias_projection", *rest[1:]]
        raise _UnknownKey
    raise _UnknownKey


def _translate_downcast_tail(parts: list[str]) -> list[str]:
    if not parts:
        raise _UnknownKey
    head, rest = parts[0], parts[1:]
    if head == "gca":
        return ["cross_attention", *_translate_gated_attention_tail(rest)]
    if head == "process_s":
        return ["conditioning_projection", *rest]
    if head == "project":
        return ["atom_projection", *rest]
    raise _UnknownKey


def _translate_upcast_tail(parts: list[str]) -> list[str]:
    if not parts:
        raise _UnknownKey
    head, rest = parts[0], parts[1:]
    if head == "gca":
        return ["cross_attention", *_translate_gated_attention_tail(rest)]
    if head == "project":
        return ["projection", *rest]
    raise _UnknownKey


def _translate_transition_tail(parts: list[str]) -> list[str]:
    leading: list[str] = []
    if parts and parts[0].isdigit():
        leading = [parts[0]]
        parts = parts[1:]
    if not parts:
        raise _UnknownKey
    head, rest = parts[0], parts[1:]
    if head == "layer_norm_1":
        return [*leading, "input_norm", *rest]
    if head == "linear_1":
        return [*leading, "feed_forward", "gate_projection", *rest]
    if head == "linear_2":
        return [*leading, "feed_forward", "value_projection", *rest]
    if head == "linear_3":
        return [*leading, "feed_forward", "output_projection", *rest]
    raise _UnknownKey


def _translate_adaptive_norm_tail(parts: list[str]) -> list[str]:
    if not parts:
        raise _UnknownKey
    head, rest = parts[0], parts[1:]
    if head == "ln_a":
        return ["hidden_norm", *rest]
    if head == "ln_s":
        return ["conditioning_norm", *rest]
    if head == "to_gain":
        if not rest or rest[0] != "0":
            raise _UnknownKey
        return ["gain_projection", *rest[1:]]
    if head == "to_bias":
        return ["shift_projection", *rest]
    raise _UnknownKey


def _translate_conditioned_transition_tail(parts: list[str]) -> list[str]:
    if not parts:
        raise _UnknownKey
    head, rest = parts[0], parts[1:]
    if head == "ada_ln":
        return ["adaptive_norm", *_translate_adaptive_norm_tail(rest)]
    if head == "linear_output_project":
        if not rest or rest[0] != "0":
            raise _UnknownKey
        return ["conditioning_gate_projection", *rest[1:]]
    return _translate_transition_tail(parts)


def _translate_local_transformer_block_tail(parts: list[str]) -> list[str]:
    if not parts:
        raise _UnknownKey
    head, rest = parts[0], parts[1:]
    if head == "attention_pair_bias":
        return ["attention", *_translate_attention_pair_bias_tail(rest)]
    if head == "transition_block":
        return ["transition", *_translate_conditioned_transition_tail(rest)]
    raise _UnknownKey


def _translate_attention_pair_bias_tail(parts: list[str]) -> list[str]:
    if not parts:
        raise _UnknownKey
    head, rest = parts[0], parts[1:]
    if head == "to_q":
        return ["query_projection", *rest]
    if head == "to_k":
        return ["key_projection", *rest]
    if head == "to_v":
        return ["value_projection", *rest]
    if head == "to_b":
        return ["pair_bias_projection", *rest]
    if head == "to_g":
        if not rest or rest[0] != "0":
            raise _UnknownKey
        return ["gate_projection", *rest[1:]]
    if head == "ln_q":
        return ["query_norm", *rest]
    if head == "ln_k":
        return ["key_norm", *rest]
    if head == "to_o":
        return ["output_projection", *rest]
    if head == "ada_ln_1":
        return ["adaptive_norm", *_translate_adaptive_norm_tail(rest)]
    if head == "linear_output_project":
        if not rest or rest[0] != "0":
            raise _UnknownKey
        return ["conditioning_gate_projection", *rest[1:]]
    if head == "ln_1":
        return ["input_norm", *rest]
    raise _UnknownKey


def _translate_pairformer_attention_tail(parts: list[str]) -> list[str]:
    if not parts:
        raise _UnknownKey
    head, rest = parts[0], parts[1:]
    if head == "to_q":
        return ["query_projection", *rest]
    if head == "to_k":
        if rest and rest[0] == "ln":
            return ["key_projection", "normalization", *rest[1:]]
        return ["key_projection", *rest]
    if head == "to_v":
        if rest and rest[0] == "ln":
            return ["value_projection", "normalization", *rest[1:]]
        return ["value_projection", *rest]
    if head == "to_b":
        return ["pair_bias_projection", *rest]
    if head == "to_g":
        if not rest or rest[0] != "0":
            raise _UnknownKey
        return ["gate_projection", *rest[1:]]
    if head == "to_a":
        return ["output_projection", *rest]
    if head == "ln_0":
        return ["pair_norm", *rest]
    if head == "ln_1":
        return ["single_norm", *rest]
    raise _UnknownKey


def _translate_pairformer_block_tail(parts: list[str]) -> list[str]:
    if not parts:
        raise _UnknownKey
    head, rest = parts[0], parts[1:]
    if head == "z_transition":
        return ["pair_transition", *_translate_transition_tail(rest)]
    if head == "s_transition":
        return ["single_transition", *_translate_transition_tail(rest)]
    if head == "attention_pair_bias":
        return ["pair_attention", *_translate_pairformer_attention_tail(rest)]
    raise _UnknownKey


def _translate_blocks_tail(parts: list[str]) -> list[str]:
    if len(parts) < 3 or parts[0] != "blocks":
        raise _UnknownKey
    return ["blocks", parts[1], *_translate_local_transformer_block_tail(parts[2:])]


def _translate_pair_distance_tail(parts: list[str]) -> list[str]:
    if not parts:
        raise _UnknownKey
    head, rest = parts[0], parts[1:]
    if head == "process_inverse_dist":
        return ["inverse_distance_projection", *rest]
    if head == "process_valid_mask":
        return ["mask_projection", *rest]
    if head == "process_d":
        return ["displacement_projection", *rest]
    raise _UnknownKey


def _translate_sinusoidal_distance_tail(parts: list[str]) -> list[str]:
    if not parts:
        raise _UnknownKey
    head, rest = parts[0], parts[1:]
    if head == "output_proj":
        return ["distance_projection", *rest]
    if head == "process_valid_mask":
        return ["mask_projection", *rest]
    raise _UnknownKey


_TOKEN_INITIALIZER_SIMPLE_RENAMES = {
    "process_s_init": "single_projection",
    "to_z_init_i": "pair_left_projection",
    "to_z_init_j": "pair_right_projection",
    "process_token_bonds": "token_bond_projection",
    "process_z_init": "pair_merge_projection",
    "process_s_trunk": "single_to_atom_projection",
    "process_single_l": "atom_pair_left_projection",
    "process_single_m": "atom_pair_right_projection",
    "process_z": "pair_to_atom_pair_projection",
    "pair_mlp": "atom_pair_feed_forward",
    "process_pll": "atom_pair_projection",
    "project_pll": "atom_pair_to_pair_projection",
}


def _translate_token_initializer_key(parts: list[str]) -> str:
    if not parts:
        raise _UnknownKey
    head, rest = parts[0], parts[1:]
    if head in _TOKEN_INITIALIZER_SIMPLE_RENAMES:
        return ".".join([_TOKEN_INITIALIZER_SIMPLE_RENAMES[head], *rest])
    if head == "atom_1d_embedder_1":
        return ".".join(["atom_feature_embedder", *_translate_feature_embedder_tail(rest)])
    if head == "atom_1d_embedder_2":
        return ".".join(["atom_state_embedder", *_translate_feature_embedder_tail(rest)])
    if head == "token_1d_embedder":
        return ".".join(["token_feature_embedder", *_translate_feature_embedder_tail(rest)])
    if head == "downcast_atom":
        return ".".join(["atom_to_token", *_translate_downcast_tail(rest)])
    if head == "transition_post_token":
        return ".".join(["token_transition", *_translate_transition_tail(rest)])
    if head == "transition_post_atom":
        return ".".join(["atom_transition", *_translate_transition_tail(rest)])
    if head == "relative_position_encoding":
        if not rest or rest[0] != "linear":
            raise _UnknownKey
        return ".".join(["relative_position_embedding", "output_projection", *rest[1:]])
    if head == "relative_position_encoding2":
        if not rest or rest[0] != "linear":
            raise _UnknownKey
        return ".".join(["relative_position_embedding_refine", "output_projection", *rest[1:]])
    if head == "transition_1":
        return ".".join(["pair_transitions", *_translate_transition_tail(rest)])
    if head == "ref_pos_embedder_tok":
        return ".".join(["reference_frame_pair_embedder", *_translate_pair_distance_tail(rest)])
    if head == "transformer_stack":
        if len(rest) < 3 or not rest[0].isdigit():
            raise _UnknownKey
        return ".".join(["pairformer_blocks", rest[0], *_translate_pairformer_block_tail(rest[1:])])
    if head == "motif_pos_embedder":
        return ".".join(["motif_distance_embedder", *_translate_sinusoidal_distance_tail(rest)])
    if head == "ref_pos_embedder":
        return ".".join(["reference_distance_embedder", *_translate_pair_distance_tail(rest)])
    if head == "atom_transformer":
        return ".".join(["atom_transformer", *_translate_blocks_tail(rest)])
    raise _UnknownKey


def _translate_token_encoder_key(parts: list[str]) -> list[str]:
    if not parts:
        raise _UnknownKey
    head, rest = parts[0], parts[1:]
    if head == "transition_1":
        return ["single_transitions", *_translate_transition_tail(rest)]
    if head == "dist_embedder":
        return ["distance_embedder", *_translate_sinusoidal_distance_tail(rest)]
    if head == "process_z":
        return ["pair_projection", *rest]
    if head == "transition_2":
        return ["pair_transitions", *_translate_transition_tail(rest)]
    if head == "pairformer_stack":
        if not rest or not rest[0].isdigit() or len(rest) < 2:
            raise _UnknownKey
        return ["pairformer_blocks", rest[0], *_translate_pairformer_block_tail(rest[1:])]
    raise _UnknownKey


def _translate_decoder_key(parts: list[str]) -> list[str]:
    if not parts:
        raise _UnknownKey
    head, rest = parts[0], parts[1:]
    if head == "upcast":
        if not rest or not rest[0].isdigit():
            raise _UnknownKey
        return ["upcast", rest[0], *_translate_upcast_tail(rest[1:])]
    if head == "atom_transformer":
        if not rest or not rest[0].isdigit():
            raise _UnknownKey
        return ["atom_transformer", rest[0], *_translate_local_transformer_block_tail(rest[1:])]
    if head == "downcast":
        return ["downcast", *_translate_downcast_tail(rest)]
    raise _UnknownKey


def _translate_diffusion_module_key(parts: list[str]) -> str:
    if not parts:
        raise _UnknownKey
    head, rest = parts[0], parts[1:]
    if head == "process_r":
        return ".".join(["noisy_position_projection", *rest])
    if head == "to_r_update":
        return ".".join(["coordinate_update_projection", *rest])
    if head == "sequence_head":
        if len(rest) < 1:
            raise _UnknownKey
        if rest[0] == "linear":
            return ".".join(["sequence_head", "projection", *rest[1:]])
        if rest[0] == "valid_out_mask":
            return ".".join(["sequence_head", "valid_output_mask", *rest[1:]])
        raise _UnknownKey
    if head == "fourier_embedding":
        if len(rest) < 2 or rest[1] not in {"w", "b"}:
            raise _UnknownKey
        suffix = "weight" if rest[1] == "w" else "bias"
        return ".".join(["time_fourier_embeddings", rest[0], "projection", suffix, *rest[2:]])
    if head == "process_n":
        return ".".join(["time_projections", *rest])
    if head == "downcast_c":
        return ".".join(["atom_to_single", *_translate_downcast_tail(rest)])
    if head == "downcast_q":
        return ".".join(["atom_to_token", *_translate_downcast_tail(rest)])
    if head == "process_a":
        if not rest or rest[0] != "linear":
            raise _UnknownKey
        return ".".join(["coordinate_pooler", "projection", *rest[1:]])
    if head == "process_c":
        return ".".join(["atom_conditioning_projection", *rest])
    if head == "encoder":
        return ".".join(["atom_encoder", *_translate_blocks_tail(rest)])
    if head == "diffusion_token_encoder":
        return ".".join(["token_encoder", *_translate_token_encoder_key(rest)])
    if head == "diffusion_transformer":
        return ".".join(["token_transformer", *_translate_blocks_tail(rest)])
    if head == "decoder":
        return ".".join(["decoder", *_translate_decoder_key(rest)])
    raise _UnknownKey


def main(argv: Sequence[str] | None = None) -> None:
    r"""Run RFdiffusion3 checkpoint conversion from the command line."""
    config = RfDiffusion3ConvertConfig()
    config.parse(args=argv)
    if not config.checkpoint_path or not config.output_dir:
        raise ValueError("Both --checkpoint_path and --output_dir are required")
    convert_rfdiffusion3_checkpoint(
        config.checkpoint_path,
        config.output_dir,
        repo_id=config.repo_id,
        push_to_hub=config.push_to_hub,
        token=config.token,
        private=config.private,
    )


if __name__ == "__main__":
    main()
