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

r"""Checkpoint conversion for BioEmu2."""

from __future__ import annotations

import tempfile
from collections.abc import Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import Any, cast

import torch
import yaml
from torch import Tensor

from ...errors import RequestRef, SourceRef, fail
from ..convert import (
    ConvertConfig,
    canonical_word_embeddings,
    canonicalize_feature_projections,
    save_repository,
    source_vocabulary_projection,
)
from .config import (
    BioEmu2Config,
    BioEmu2EdmConfig,
    BioEmu2SequenceEmbedderConfig,
)
from .model import BioEmu2Model
from .pipeline import BioEmu2Pipeline
from .processor import BioEmu2Processor

#: Released BioEmu2 token order (``bioemu2.data_interface.const.Token``): PAD, GAP, the 20
#: standard amino acids, UNK_PROT, RNA A/G/C/U/UNK, and DNA A/G/C/T/UNK.
_SOURCE_TOKENS: tuple[str, ...] = (
    "<pad>",
    "-",
    *"ARNDCQEGHILKMFPSTWYVX",
    *(f"RNA_{token}" for token in "AGCUX"),
    *(f"DNA_{token}" for token in "AGCTX"),
)
_SOURCE_ALIASES: dict[str, str] = {"OTHER": "X"}
_SOURCE_INDEX: dict[str, int] = {token: row for row, token in enumerate(_SOURCE_TOKENS)}

_UPSTREAM_LICENSE = """MIT License

    Copyright (c) Microsoft Corporation.

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
"""

_SINGLE_CONDITIONER_PREFIX = "structure_module.single_conditioner."
_SINGLE_EMBED_PREFIX = _SINGLE_CONDITIONER_PREFIX + "single_embed."
_CANONICAL_EMBED_SUFFIXES = (
    "feature_sum",
    "feature_gram",
    "feature_origin",
    "normalization_width",
    "weight",
    "bias",
)
_COMPUTED_BUFFERS = (
    ("structure_module.single_conditioner.dt_embed.taus", "structure_module.single_conditioner.dt_embed.taus"),
    (
        "structure_module.single_conditioner.dt_embed.quality_factors",
        "structure_module.single_conditioner.dt_embed.quality_factors",
    ),
    (
        "structure_module.atom_feature_embedder.time_gate_embedding.taus",
        "structure_module.atom_feature_embedder.dt_gate_embed.taus",
    ),
)


class BioEmu2ConvertConfig(ConvertConfig):
    r"""
    CLI configuration for converting a BioEmu2 checkpoint into an OFoldX repository.

    Attributes:
        config_path: Path to the upstream ``config.yaml`` accompanying the checkpoint.
    """

    config_path: str = ""


def _load_reference_state(checkpoint_path: str | PathLike[str]) -> dict[str, Tensor]:
    r"""
    Load a released BioEmu2 checkpoint state on CPU with safe tensor-only decoding.

    Args:
        checkpoint_path: Path to the released ``checkpoint.ckpt`` file.

    Returns:
        Tensor state keyed by upstream parameter names after wrapper-prefix removal.

    Raises:
        InvalidRequestError: ``checkpoint_invalid`` when the file is missing or is not a
            valid tensor mapping.
    """
    path = Path(checkpoint_path).expanduser()
    if not path.is_file():
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=str(path)), reason="file not found")
    try:
        loaded = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except Exception as error:
        fail(
            "checkpoint_invalid",
            SourceRef("checkpoint", 0, item=str(path)),
            reason=type(error).__name__,
        )
    selected = _select_state_mapping(loaded)
    state: dict[str, Tensor] = {}
    metadata_keys = {"model_fingerprint", "epoch", "global_step", "step", "n_averaged"}
    for source_key, value in selected.items():
        if not isinstance(source_key, str):
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=str(source_key)))
        cleaned = _strip_wrapper_prefixes(source_key)
        if cleaned == "n_averaged" or cleaned in metadata_keys:
            if isinstance(value, Tensor):
                continue
            if cleaned == "n_averaged":
                continue
            continue
        if not isinstance(value, Tensor):
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
        if cleaned in state:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
        state[cleaned] = value
    if not state:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="state"), reason="empty state")
    return state


def translate_bioemu2_state(
    model: BioEmu2Model,
    reference_state: Mapping[str, Tensor],
) -> dict[str, Tensor]:
    r"""
    Translate a released BioEmu2 state dictionary to OFoldX parameter keys.

    Token-dependent projections are expanded from the released 33-class vocabulary to the
    canonical 72-class ``TOKENS`` axis. Plain linear input projections and MSA projection
    columns use ``canonical_word_embeddings``; the normalized single conditioner uses
    ``canonicalize_feature_projections`` with the source vocabulary projection so its
    LayerNorm moments and affine projection are evaluated directly on canonical features.
    Shared OFoldX module parameters (attention projections, relative-position embeddings,
    contact conditioning, PairMixer transitions/MSA blocks, and triangle multiplication)
    are mapped to their OFoldX state keys.

    Args:
        model: Target model whose state dict defines accepted keys, shapes, and dtypes.
        reference_state: Released parameter mapping returned by :func:`_load_reference_state`.

    Returns:
        Mapping from OFoldX parameter names to validated, contiguous tensors.

    Raises:
        InvalidRequestError: ``checkpoint_invalid`` for missing, unexpected, duplicate, or
            malformed tensors.
    """
    config = model.config
    targets = model.state_dict()
    source = _SourceState(reference_state)
    buffers = dict(model.named_buffers())
    for target_key, source_key in _COMPUTED_BUFFERS:
        value = _take(source, source_key)
        expected = buffers[target_key]
        if value.shape != expected.shape or not torch.allclose(value.to(expected), expected, rtol=1e-6, atol=1e-6):
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item=source_key),
                reason="computed buffer disagrees with configuration",
            )
    converted: dict[str, Tensor] = {}
    for target_key in targets:
        if _is_canonical_embed_key(target_key):
            continue
        value = _resolve_target_tensor(target_key, targets[target_key], source, config)
        _validate_tensor(target_key, value, targets[target_key])
        converted[target_key] = value
    canonical_raw = {}
    for suffix in ("norm_single.weight", "norm_single.bias", "single_embed.weight", "single_embed.bias"):
        key = _SINGLE_CONDITIONER_PREFIX + suffix
        canonical_raw[key] = source.take(key)
    converted.update(canonical_raw)
    canonicalize_feature_projections(
        converted,
        normalization=_SINGLE_CONDITIONER_PREFIX + "norm_single.",
        projections=(_SINGLE_EMBED_PREFIX,),
        target=_SINGLE_EMBED_PREFIX,
        feature_transform=_feature_transform(config),
    )
    unexpected = source.remaining()
    if unexpected:
        fail(
            "checkpoint_invalid",
            *(SourceRef("checkpoint", 0, item=key) for key in unexpected[:20]),
            unexpected=len(unexpected),
        )
    missing = sorted(key for key in targets if key not in converted)
    if missing:
        fail(
            "checkpoint_invalid",
            *(SourceRef("checkpoint", 0, item=key) for key in missing[:20]),
            missing=len(missing),
        )
    extra = sorted(set(converted).difference(targets))
    if extra:
        fail(
            "checkpoint_invalid",
            *(SourceRef("checkpoint", 0, item=key) for key in extra[:20]),
            unexpected=len(extra),
        )
    translated: dict[str, Tensor] = {}
    for target_key, target_tensor in targets.items():
        value = converted[target_key]
        _validate_tensor(target_key, value, target_tensor)
        translated[target_key] = value.contiguous()
    return translated


def _parse_bioemu2_config(raw: Mapping[str, Any] | None) -> BioEmu2Config:
    r"""
    Parse an upstream BioEmu2 configuration mapping into an OFoldX configuration.

    The released configuration carries the 33-class upstream vocabulary widths
    (``num_token_types=33``, ``num_msa_tokens=33``, ``s_input_dim=455``). Those upstream
    values are validated and translated into the canonical derived properties of
    :class:`BioEmu2Config`, whose token axes always use ``len(TOKENS) == 72`` and whose
    ``input_size`` is derived from the canonical token width.

    Args:
        raw: Decoded YAML mapping containing the upstream ``score_model`` section, or a
            score-model mapping directly.

    Returns:
        Complete OFoldX BioEmu2 configuration.

    Raises:
        InvalidRequestError: ``value_invalid`` for unsupported configuration keys or widths
            inconsistent with the released 33-class checkpoint layout.
    """
    if raw is None:
        values: Mapping[str, Any] = {}
    elif isinstance(raw, Mapping):
        values = dict(raw)
    else:
        fail("value_invalid", RequestRef("config", type(raw).__name__), expected="mapping")
    score_raw = values.get("score_model", values)
    if not isinstance(score_raw, Mapping):
        fail("value_invalid", RequestRef("score_model", type(score_raw).__name__), expected="mapping")
    score = dict(score_raw)
    config = BioEmu2Config()
    source_size = len(_SOURCE_TOKENS)
    single_size = _int_value(score, "token_s", config.single_size, "score_model.token_s")
    pair_size = _int_value(score, "token_z", config.pair_size, "score_model.token_z")
    num_pocket = _int_value(score, "num_pocket_classes", config.num_pocket_classes, "score_model.num_pocket_classes")
    if "num_token_types" in score and int(score["num_token_types"]) != source_size:
        fail(
            "value_invalid",
            RequestRef("score_model.num_token_types", str(score["num_token_types"])),
            expected=source_size,
        )
    if "num_msa_tokens" in score and int(score["num_msa_tokens"]) != source_size:
        fail(
            "value_invalid",
            RequestRef("score_model.num_msa_tokens", str(score["num_msa_tokens"])),
            expected=source_size,
        )
    expected_source_input = single_size + 2 * source_size + 1 + num_pocket
    if "s_input_dim" in score and int(score["s_input_dim"]) != expected_source_input:
        fail(
            "value_invalid",
            RequestRef("score_model.s_input_dim", str(score["s_input_dim"])),
            expected=expected_source_input,
        )
    config.single_size = single_size
    config.pair_size = pair_size
    config.num_pocket_classes = num_pocket
    for source_name, target_name in (
        ("atom_s", "atom_size"),
        ("atom_z", "atom_pair_size"),
        ("atoms_per_window_queries", "num_query_atoms"),
        ("atoms_per_window_keys", "num_key_atoms"),
        ("atom_attention_heads", "num_atom_attention_heads"),
        ("token_attention_heads", "num_token_attention_heads"),
        ("atom_encoder_depth", "num_atom_encoder_blocks"),
        ("atom_encoder_heads", "num_atom_encoder_attention_heads"),
        ("dim_fourier", "fourier_embedding_size"),
        ("diffusion_transformer_depth", "num_diffusion_blocks"),
        ("conditioning_transition_layers", "num_conditioning_transitions"),
        ("num_bins_distogram", "num_distogram_bins"),
    ):
        if source_name in score:
            setattr(
                config,
                target_name,
                _int_value(score, source_name, getattr(config, target_name), f"score_model.{source_name}"),
            )
    for name in ("use_lns", "use_dynamics_conditioning", "downscale_condition_contrib"):
        if name in score:
            setattr(config, name, bool(score[name]))
    if "a_s" in score:
        config.diffusion_single_size = None if score["a_s"] is None else int(score["a_s"])
    if "a_z" in score:
        config.diffusion_pair_size = None if score["a_z"] is None else int(score["a_z"])
    if "max_atoms" in score:
        config.max_atoms = None if score["max_atoms"] is None else int(score["max_atoms"])
    if "dt_embed_num_timescales" in score:
        config.num_dt_timescales = int(score["dt_embed_num_timescales"])
    if "edm_schedule" in score and score["edm_schedule"] is not None:
        config.edm_schedule = _parse_edm(score["edm_schedule"])
    relpos = score.get("relpos_cfg")
    seq_raw = score.get("sequence_embedder", {})
    if not isinstance(seq_raw, Mapping):
        fail("value_invalid", RequestRef("score_model.sequence_embedder", type(seq_raw).__name__), expected="mapping")
    sequence = dict(seq_raw)
    if "token_s" in sequence and int(sequence["token_s"]) != config.single_size:
        fail(
            "value_invalid",
            RequestRef("score_model.sequence_embedder.token_s", str(sequence["token_s"])),
            expected=config.single_size,
        )
    if "token_z" in sequence and int(sequence["token_z"]) != config.pair_size:
        fail(
            "value_invalid",
            RequestRef("score_model.sequence_embedder.token_z", str(sequence["token_z"])),
            expected=config.pair_size,
        )
    if "s_input_dim" in sequence and int(sequence["s_input_dim"]) != expected_source_input:
        fail(
            "value_invalid",
            RequestRef("score_model.sequence_embedder.s_input_dim", str(sequence["s_input_dim"])),
            expected=expected_source_input,
        )
    embedder = BioEmu2SequenceEmbedderConfig()
    for source_name, target_name in (
        ("msa_s", "msa_size"),
        ("msa_blocks", "num_msa_blocks"),
        ("num_blocks", "num_blocks"),
    ):
        if source_name in sequence:
            setattr(embedder, target_name, int(sequence[source_name]))
    for name in ("msa_dropout", "z_dropout", "dropout"):
        if name in sequence:
            setattr(embedder, name, float(sequence[name]))
    for name in (
        "use_contact_conditioning",
        "use_method_conditioning",
        "embed_method_into_pairs",
        "use_paired_feature",
        "use_unconditional_branch",
    ):
        if name in sequence:
            setattr(embedder, name, bool(sequence[name]))
    embedder.single_size = config.single_size
    embedder.pair_size = config.pair_size
    seq_relpos = sequence.get("relpos_cfg")
    for candidate in (relpos, seq_relpos):
        if isinstance(candidate, Mapping):
            if "r_max" in candidate:
                config.max_relative_residue = int(candidate["r_max"])
            if "s_max" in candidate:
                config.max_relative_chain = int(candidate["s_max"])
    config.sequence_embedder = embedder
    return config


def _load_bioemu2_config(config_path: str | PathLike[str]) -> BioEmu2Config:
    r"""Read and parse an upstream BioEmu2 ``config.yaml`` file."""
    path = Path(config_path).expanduser()
    if not path.is_file():
        fail("value_invalid", RequestRef("config_path", str(path)), reason="file not found")
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, Mapping):
        fail("value_invalid", RequestRef("config_path", str(path)), expected="mapping")
    return _parse_bioemu2_config(cast(Mapping[str, Any], loaded))


def convert_bioemu2_model(
    checkpoint_path: str | PathLike[str],
    *,
    config: BioEmu2Config | None = None,
    config_path: str | PathLike[str] | None = None,
) -> BioEmu2Model:
    r"""
    Convert a released BioEmu2 checkpoint and return the loaded model.

    Args:
        checkpoint_path: Path to the released BioEmu2 ``checkpoint.ckpt``.
        config: Optional explicit model configuration overriding YAML parsing.
        config_path: Optional path to the upstream ``config.yaml``.

    Returns:
        The BioEmu2 model with strictly loaded weights in evaluation mode.
    """
    if config is None:
        selected_path = config_path
        config = BioEmu2Config() if selected_path is None else _load_bioemu2_config(selected_path)
    elif config_path is not None:
        fail("value_invalid", RequestRef("config", "explicit and path both supplied"), invariant="one_config_source")
    reference_state = _load_reference_state(checkpoint_path)
    from accelerate import init_empty_weights

    with init_empty_weights(include_buffers=False):
        model = BioEmu2Model(config)
    translated = translate_bioemu2_state(model, reference_state)
    model.load_state_dict(translated, strict=True, assign=True)
    model.eval()
    return model


def convert_bioemu2_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    config: BioEmu2Config | None = None,
    config_path: str | PathLike[str] | None = None,
    repo_id: str | None = None,
    push_to_hub: bool | None = None,
    token: str | None = None,
    private: bool = False,
) -> None:
    r"""
    Convert a released BioEmu2 checkpoint and write an OFoldX repository.

    Args:
        checkpoint_path: Path to the released BioEmu2 ``checkpoint.ckpt``.
        output_dir: Path to the local output repository.
        config: Optional explicit model configuration overriding YAML parsing.
        config_path: Optional path to the accompanying upstream ``config.yaml``.
        repo_id: Optional Hub repository to upload after writing locally.
        push_to_hub: Whether to upload to ``repo_id``. Defaults to uploading when ``repo_id`` is given.
        token: Optional Hugging Face token.
        private: Whether a newly created Hub repository is private.
    """
    model = convert_bioemu2_model(
        checkpoint_path,
        config=config,
        config_path=config_path,
    )
    pipeline = BioEmu2Pipeline(
        model=model,
        processor=BioEmu2Processor.from_model(model),
    )
    with tempfile.TemporaryDirectory(prefix="ofoldx-bioemu2-license-") as temporary:
        license_path = Path(temporary) / "LICENSE"
        license_path.write_text(_UPSTREAM_LICENSE, encoding="utf-8")
        save_repository(
            pipeline,
            output_dir,
            family="bioemu2",
            license_files=(license_path,),
            repo_id=repo_id,
            push_to_hub=push_to_hub,
            token=token,
            private=private,
        )


def main(argv: Sequence[str] | None = None) -> None:
    r"""Run BioEmu2 checkpoint conversion from the command line."""
    config = BioEmu2ConvertConfig()
    config.parse(args=argv)
    if not config.checkpoint_path:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="checkpoint_path"), reason="required")
    if not config.output_dir:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="output_dir"), reason="required")
    convert_bioemu2_checkpoint(
        config.checkpoint_path,
        config.output_dir,
        config_path=config.config_path or None,
        repo_id=config.repo_id,
        push_to_hub=config.push_to_hub,
        token=config.token,
        private=config.private,
    )


def _select_state_mapping(loaded: object) -> Mapping[object, object]:
    r"""Unwrap common checkpoint containers until a tensor state mapping is reached."""
    candidate = loaded
    for _ in range(4):
        if not isinstance(candidate, Mapping):
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="state_dict"))
        mapping = cast(Mapping[object, object], candidate)
        if any(isinstance(value, Tensor) for value in mapping.values()):
            return mapping
        nested = None
        for key in ("model_ema", "state_dict", "model_state_dict", "model", "weights", "state"):
            value = mapping.get(key)
            if isinstance(value, Mapping):
                nested = value
                break
        if nested is None:
            return mapping
        candidate = nested
    if not isinstance(candidate, Mapping):
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="state_dict"))
    return cast(Mapping[object, object], candidate)


def _strip_wrapper_prefixes(key: str) -> str:
    r"""Remove distributed, compiled, and wrapper module prefixes from a checkpoint key."""
    cleaned = key
    changed = True
    prefixes = ("module.", "_orig_mod.", "model.")
    while changed:
        changed = False
        for prefix in prefixes:
            if cleaned.startswith(prefix):
                cleaned = cleaned[len(prefix) :]
                changed = True
    return cleaned


def _is_canonical_embed_key(target_key: str) -> bool:
    r"""Return whether ``target_key`` is generated by the canonical single-conditioner fold."""
    if not target_key.startswith(_SINGLE_EMBED_PREFIX):
        return False
    return target_key[len(_SINGLE_EMBED_PREFIX) :] in _CANONICAL_EMBED_SUFFIXES


def _feature_transform(config: BioEmu2Config) -> Tensor:
    r"""Map canonical token planes and deletion/pocket planes to the released conditioner axes."""
    vocabulary = source_vocabulary_projection(_SOURCE_INDEX, _SOURCE_ALIASES)
    scalar = torch.eye(1 + config.num_pocket_classes).to(dtype=vocabulary.dtype)
    return torch.block_diag(vocabulary, vocabulary, scalar)


def _resolve_target_tensor(
    target_key: str,
    target: Tensor,
    source: _SourceState,
    config: BioEmu2Config,
) -> Tensor:
    r"""Convert the source tensor(s) for one non-canonicalized target parameter."""
    for target_segment, source_segment in (
        ("sequence_embedder.msa_module.blocks.", "sequence_embedder.msa_module.layers."),
        ("sequence_embedder.pairmixer_module.blocks.", "sequence_embedder.pairmixer_module.layers."),
        ("structure_module.blocks.", "structure_module.layers."),
        (
            "input_embedder.atom_attention_encoder.atom_encoder_blocks.",
            "input_embedder.atom_attention_encoder.atom_encoder_layers.",
        ),
        (
            "structure_module.atom_feature_embedder.atom_encoder_blocks.",
            "structure_module.atom_feature_embedder.atom_encoder_layers.",
        ),
        (".transformer_block.", ".transformer_layer."),
    ):
        target_key = target_key.replace(target_segment, source_segment)
    if target_key in (
        "sequence_embedder.s_init.weight",
        "sequence_embedder.z_init_1.weight",
        "sequence_embedder.z_init_2.weight",
    ):
        value = _take(source, target_key)
        return _expand_input_projection(value, target_key, config)
    if target_key == "sequence_embedder.msa_module.single_projection.weight":
        value = _take(source, "sequence_embedder.msa_module.s_proj.weight")
        return _expand_input_projection(value, target_key, config)
    if target_key == "sequence_embedder.msa_module.msa_projection.weight":
        value = _take(source, "sequence_embedder.msa_module.msa_proj.weight")
        return _expand_msa_projection(value, target_key)
    if target_key.endswith("rel_pos.output_projection.weight"):
        return _combine_relative_position(source, target_key)
    if target_key.startswith("sequence_embedder.contact_conditioning."):
        return _map_contact_conditioning(source, target_key)
    if "pair_bias_attn." in target_key:
        return _map_attention(source, target_key, target)
    if ".triangle_multiplication_outgoing." in target_key or ".triangle_multiplication_incoming." in target_key:
        return _map_tri_mul(source, target_key, target)
    if ".outer_product_mean." in target_key:
        return _map_outer_product_mean(source, target_key, target)
    if ".pair_weighted_averaging." in target_key:
        return _map_pair_weighted_averaging(source, target_key)
    if target_key.endswith(".fourier_embed.projection.weight") or target_key.endswith(".fourier_embed.projection.bias"):
        source_key = target_key.replace(".fourier_embed.projection.", ".fourier_embed.proj.")
        return _take(source, source_key)
    if target_key.endswith(".input_norm.weight") or target_key.endswith(".input_norm.bias"):
        suffix = ".input_norm.weight" if target_key.endswith(".input_norm.weight") else ".input_norm.bias"
        source_key = target_key[: -len(suffix)] + suffix.replace(".input_norm.", ".norm.")
        return _take(source, source_key)
    for target_suffix, source_suffix in (
        (".feed_forward.gate_projection.weight", ".fc1.weight"),
        (".feed_forward.value_projection.weight", ".fc2.weight"),
        (".feed_forward.output_projection.weight", ".fc3.weight"),
        (".gate_projection.weight", ".fc1.weight"),
        (".value_projection.weight", ".fc2.weight"),
        (".output_projection.weight", ".fc3.weight"),
    ):
        if target_key.endswith(target_suffix):
            source_key = target_key[: -len(target_suffix)] + source_suffix
            if source_key in source.data:
                return _take(source, source_key)
    if target_key.startswith("structure_module.readout.output_projection."):
        return _take(
            source,
            target_key.replace("structure_module.readout.output_projection.", "structure_module.readout.to_out.", 1),
        )
    renamed_key = target_key
    for target_name, source_name in (
        ("atom_continuous_projection", "proj_atom_continuous"),
        ("element_embedding", "embed_element"),
        ("atom_name_char_embeddings", "embed_atom_name_chars"),
        ("atom_pair_reference_position_embedding", "embed_atompair_ref_pos"),
        ("atom_pair_reference_distance_embedding", "embed_atompair_ref_dist"),
        ("atom_pair_mask_embedding", "embed_atompair_mask"),
        ("fourier_norm", "norm_fourier"),
        ("pairwise_initial_projection", "dim_pairwise_init_proj"),
        ("time_gate_embedding", "dt_gate_embed"),
        ("time_gate_log_weight", "dt_gate_log_w"),
    ):
        renamed_key = renamed_key.replace(f".{target_name}.", f".{source_name}.")
        if renamed_key.endswith(f".{target_name}"):
            renamed_key = renamed_key[: -len(target_name)] + source_name
    if renamed_key != target_key and renamed_key in source.data:
        return _take(source, renamed_key)
    if renamed_key in source.data:
        return _take(source, renamed_key)
    if target_key in source.data:
        return _take(source, target_key)
    fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=target_key), reason="unresolved target key")


class _SourceState:
    r"""Track referenced checkpoint tensors while allowing one source to feed several targets."""

    def __init__(self, mapping: Mapping[str, Tensor]) -> None:
        self.data: dict[str, Tensor] = dict(mapping)
        self.used: set[str] = set()

    def take(self, key: str) -> Tensor:
        r"""Return one referenced source tensor, rejecting a missing or non-tensor value."""
        if key not in self.data:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=key), reason="missing source tensor")
        value = self.data[key]
        if not isinstance(value, Tensor):
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=key), reason="non-tensor value")
        self.used.add(key)
        return value

    def remaining(self) -> list[str]:
        r"""Return source keys never referenced by a target."""
        return sorted(set(self.data) - self.used)


def _take(source: _SourceState, key: str) -> Tensor:
    r"""Take one referenced source tensor."""
    return source.take(key)


def _validate_tensor(key: str, value: Tensor, target: Tensor) -> None:
    r"""Require a converted tensor to match the target shape and non-floating dtype."""
    if tuple(value.shape) != tuple(target.shape):
        fail(
            "checkpoint_invalid",
            SourceRef("checkpoint", 0, item=key),
            reason="shape mismatch",
            shape=tuple(value.shape),
            expected=tuple(target.shape),
        )
    if value.dtype != target.dtype and not (value.is_floating_point() and target.is_floating_point()):
        fail(
            "checkpoint_invalid",
            SourceRef("checkpoint", 0, item=key),
            reason="dtype mismatch",
            dtype=str(value.dtype),
            expected=str(target.dtype),
        )


def _expand_input_projection(value: Tensor, key: str, config: BioEmu2Config) -> Tensor:
    r"""Expand a linear projection over ``[atom | residue | profile | deletion | pocket]`` inputs."""
    if value.ndim != 2:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=key), reason="rank")
    size = len(_SOURCE_TOKENS)
    prefix = config.single_size
    scalar = 1 + config.num_pocket_classes
    expected = prefix + 2 * size + scalar
    if value.shape[1] != expected:
        fail(
            "checkpoint_invalid",
            SourceRef("checkpoint", 0, item=key),
            reason="token feature width mismatch",
            shape=tuple(value.shape),
            expected=expected,
        )
    atom_part = value[:, :prefix]
    residue = value[:, prefix : prefix + size]
    profile = value[:, prefix + size : prefix + 2 * size]
    tail = value[:, prefix + 2 * size :]
    residue_c, profile_c = canonical_word_embeddings(
        residue,
        profile,
        vocabulary=_SOURCE_TOKENS,
        aliases=_SOURCE_ALIASES,
        dim=-1,
    )
    return torch.cat((atom_part, residue_c, profile_c, tail), dim=1).contiguous()


def _expand_msa_projection(value: Tensor, key: str) -> Tensor:
    r"""Expand the MSA projection's one-hot token block onto canonical classes."""
    if value.ndim != 2:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=key), reason="rank")
    size = len(_SOURCE_TOKENS)
    tail_size = value.shape[1] - size
    if tail_size not in (2, 3):
        fail(
            "checkpoint_invalid",
            SourceRef("checkpoint", 0, item=key),
            reason="MSA feature width mismatch",
            shape=tuple(value.shape),
        )
    token_block = value[:, :size]
    tail = value[:, size:]
    (token_c,) = canonical_word_embeddings(
        token_block,
        vocabulary=_SOURCE_TOKENS,
        aliases=_SOURCE_ALIASES,
        dim=-1,
    )
    return torch.cat((token_c, tail), dim=1).contiguous()


def _combine_relative_position(source: _SourceState, target_key: str) -> Tensor:
    r"""Fold the four FusedRelativePositionEncoder tables into RelativePositionEmbedder weight."""
    prefix = target_key[: -len("output_projection.weight")]
    rel_pos = _take(source, prefix + "embed_rel_pos.weight")
    rel_token = _take(source, prefix + "embed_rel_token.weight")
    same_entity = _take(source, prefix + "embed_same_entity.weight")
    rel_chain = _take(source, prefix + "embed_rel_chain.weight")
    if rel_pos.ndim != 2 or rel_token.ndim != 2 or rel_chain.ndim != 2 or same_entity.ndim != 2:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=target_key), reason="relative position rank")
    if same_entity.shape[1] != 1 or rel_pos.shape != rel_token.shape or rel_pos.shape[1] != rel_chain.shape[1]:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=target_key), reason="relative position shape")
    return torch.cat(
        (
            rel_pos.t(),
            rel_token.t(),
            same_entity.reshape(-1, 1),
            rel_chain.t(),
        ),
        dim=1,
    ).contiguous()


def _map_contact_conditioning(source: _SourceState, target_key: str) -> Tensor:
    r"""Map released ContactConditioning keys to the shared OFoldX module keys."""
    prefix = "sequence_embedder.contact_conditioning."
    rest = target_key[len(prefix) :]
    mapping = {
        "threshold_fourier.projection.weight": "fourier_embedding.proj.weight",
        "threshold_fourier.projection.bias": "fourier_embedding.proj.bias",
        "constraint_encoder.weight": "encoder.weight",
        "constraint_encoder.bias": "encoder.bias",
        "unspecified_bias": "encoding_unspecified",
        "unselected_bias": "encoding_unselected",
    }
    if rest not in mapping:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=target_key), reason="contact conditioning key")
    return _take(source, prefix + mapping[rest])


def _map_attention(source: _SourceState, target_key: str, target: Tensor) -> Tensor:
    r"""Split/rename released AttentionPairBias keys to GatedMultiheadAttentionProjection keys."""
    marker = "pair_bias_attn."
    index = target_key.index(marker)
    prefix = target_key[: index + len(marker)]
    rest = target_key[index + len(marker) :]
    if rest == "projection.query_projection.weight":
        weight = _take(source, prefix + "proj_qkv.weight")
        width = int(target.shape[0])
        if weight.ndim != 2 or weight.shape[0] != 3 * width or weight.shape[1] != width:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=target_key), reason="attention qkv shape")
        return weight[:width].contiguous()
    if rest == "projection.key_projection.weight":
        weight = _take(source, prefix + "proj_qkv.weight")
        width = int(target.shape[0])
        if weight.ndim != 2 or weight.shape[0] != 3 * width or weight.shape[1] != width:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=target_key), reason="attention qkv shape")
        return weight[width : 2 * width].contiguous()
    if rest == "projection.value_projection.weight":
        weight = _take(source, prefix + "proj_qkv.weight")
        width = int(target.shape[0])
        if weight.ndim != 2 or weight.shape[0] != 3 * width or weight.shape[1] != width:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=target_key), reason="attention qkv shape")
        return weight[2 * width :].contiguous()
    if rest == "projection.query_projection.bias":
        return _take(source, prefix + "proj_q_bias")
    if rest == "projection.gate_projection.weight":
        return _take(source, prefix + "proj_g.weight")
    if rest == "projection.output_projection.weight":
        return _take(source, prefix + "proj_o.weight")
    if rest == "single_norm.weight":
        return _take(source, prefix + "norm_s.weight")
    if rest == "pair_norm.weight":
        return _take(source, prefix + "norm_z.weight")
    if rest == "bias_projection.weight":
        return _take(source, prefix + "proj_z.weight")
    fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=target_key), reason="attention key")


def _map_tri_mul(source: _SourceState, target_key: str, target: Tensor) -> Tensor:
    r"""Map released TriangleMultiplication keys to the shared OFoldX module keys."""
    if ".triangle_multiplication_outgoing." in target_key:
        target_marker = ".triangle_multiplication_outgoing."
        source_marker = ".tri_mul_out."
    elif ".triangle_multiplication_incoming." in target_key:
        target_marker = ".triangle_multiplication_incoming."
        source_marker = ".tri_mul_in."
    else:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=target_key), reason="triangle multiplication key")
    index = target_key.index(target_marker)
    prefix = target_key[:index] + source_marker
    rest = target_key[index + len(target_marker) :]
    if rest in ("input_norm.weight", "input_norm.bias"):
        return _take(source, prefix + rest.replace("input_norm.", "norm_in."))
    if rest in ("output_norm.weight", "output_norm.bias"):
        return _take(source, prefix + rest.replace("output_norm.", "norm_out."))
    if rest in (
        "left_projection.weight",
        "right_projection.weight",
        "left_gate_projection.weight",
        "right_gate_projection.weight",
    ):
        width = int(target.shape[0])
        source_name = "p_in.weight" if "projection" in rest and "gate" not in rest else "g_in.weight"
        weight = _take(source, prefix + source_name)
        if weight.ndim != 2 or weight.shape[0] != 2 * width:
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item=target_key),
                reason="triangle multiplication split",
            )
        if rest.startswith("left_"):
            return weight[:width].contiguous()
        return weight[width:].contiguous()
    if rest == "output_projection.weight":
        return _take(source, prefix + "p_out.weight")
    if rest == "gate_projection.weight":
        return _take(source, prefix + "g_out.weight")
    fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=target_key), reason="triangle multiplication key")


def _map_outer_product_mean(source: _SourceState, target_key: str, target: Tensor) -> Tensor:
    r"""Map released OuterProductMean keys to the shared OFoldX module keys."""
    prefix = target_key[: target_key.index(".outer_product_mean.") + len(".outer_product_mean.")]
    rest = target_key[len(prefix) :]
    if rest in ("msa_norm.weight", "msa_norm.bias"):
        return _take(source, prefix + rest.replace("msa_norm.", "norm."))
    if rest in ("output_projection.weight", "output_projection.bias"):
        return _take(source, prefix + rest.replace("output_projection.", "proj_o."))
    if rest in ("left_projection.weight", "right_projection.weight"):
        hidden = int(target.shape[0])
        weight = _take(source, prefix + "proj_ab.weight")
        if weight.ndim != 2 or weight.shape[0] != 2 * hidden:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=target_key), reason="outer product split")
        if rest.startswith("left_"):
            return weight[:hidden].contiguous()
        return weight[hidden:].contiguous()
    fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=target_key), reason="outer product mean key")


def _map_pair_weighted_averaging(source: _SourceState, target_key: str) -> Tensor:
    r"""Map released PairWeightedAveraging keys to the shared OFoldX module keys."""
    prefix = target_key[: target_key.index(".pair_weighted_averaging.") + len(".pair_weighted_averaging.")]
    rest = target_key[len(prefix) :]
    mapping = {
        "msa_norm.weight": "norm_m.weight",
        "msa_norm.bias": "norm_m.bias",
        "pair_norm.weight": "norm_z.weight",
        "pair_norm.bias": "norm_z.bias",
        "value_projection.weight": "proj_m.weight",
        "gate_projection.weight": "proj_g.weight",
        "pair_projection.weight": "proj_z.weight",
        "output_projection.weight": "proj_o.weight",
    }
    if rest not in mapping:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=target_key), reason="pair weighted averaging key")
    return _take(source, prefix + mapping[rest])


def _parse_edm(raw: object) -> BioEmu2EdmConfig:
    r"""Parse the released EDM schedule mapping."""
    if not isinstance(raw, Mapping):
        fail("value_invalid", RequestRef("score_model.edm_schedule", type(raw).__name__), expected="mapping")
    config = BioEmu2EdmConfig()
    allowed = {"sigma_min", "sigma_max", "sigma_data"}
    for key, value in raw.items():
        if key == "_target_":
            continue
        if key not in allowed:
            fail(
                "value_invalid", RequestRef(f"score_model.edm_schedule.{key}", str(value)), invariant="known_config_key"
            )
        setattr(config, key, float(value))
    return config


def _int_value(score: Mapping[str, Any], name: str, default: int, location: str) -> int:
    r"""Read one integer score-model field with a contextual error."""
    if name not in score:
        return default
    value = score[name]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        fail("value_invalid", RequestRef(location, str(value)), expected="integer")
    return int(value)


if __name__ == "__main__":
    main()
