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

r"""Checkpoint conversion for RhoFold+, regenerating source token vocabularies onto the canonical 72-class axis."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from os import PathLike
from pathlib import Path

import torch
from torch import Tensor

from ...data.tokenization import TOKENS
from ...errors import SourceRef, fail
from ..convert import ConvertConfig, canonical_word_embeddings, save_repository
from .config import RhoFoldConfig
from .model import RhoFoldModel
from .pipeline import RhoFoldPipeline
from .processor import RhoFoldProcessor

#: Source RhoFold MSA alphabet rows in canonical spelling. The seven unused ``<null_i>`` padding
#: slots between ``-`` and ``<mask>`` are dropped; ``<null_1>`` represents canonical ``<null>``.
_RHO_SOURCE_TOKENS: tuple[str, ...] = (
    "<cls>",
    "<pad>",
    "<eos>",
    "<unk>",
    "RNA_A",
    "RNA_U",
    "RNA_G",
    "RNA_C",
    "-",
    "<null>",
    "<mask>",
)
_RHO_SOURCE_ROWS: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 16)
_RHO_SOURCE_ALIASES: dict[str, str] = {"OTHER": "X"}

#: Source RNA-FM encoder alphabet rows in canonical spelling. Rows 4-18 hold the fifteen RNA
#: alphabet symbols and row 19 is the gap symbol; the three unused ``<null_i>`` padding slots after
#: ``<null_1>`` are dropped, with ``<null_1>`` representing canonical ``<null>``.
_RHO_RNA_FM_SOURCE_TOKENS: tuple[str, ...] = (
    "<cls>",
    "<pad>",
    "<eos>",
    "<unk>",
    *(f"RNA_{letter}" for letter in "ACGURYKMSWBDHVN"),
    "-",
    "<null>",
    "<mask>",
)
_RHO_RNA_FM_SOURCE_ROWS: tuple[int, ...] = (*range(21), 24)

_RHO_TOKEN_EMBEDDING_KEYS = frozenset(
    {
        "msa_embedder.msa_embedding.token_embedding.weight",
        "msa_embedder.pair_embedding.token_embedding.weight",
        "structure_module.refiner.token_embedding.weight",
    }
)
_RHO_RNA_FM_TOKEN_KEYS = frozenset(
    {
        "msa_embedder.rna_fm.token_embedding.weight",
    }
)
_RHO_POSITION_EMBEDDING_KEYS = frozenset(
    {
        "msa_embedder.msa_embedding.position_embedding.weight",
        "msa_embedder.rna_fm.position_embedding.weight",
        "structure_module.refiner.position_embedding.weight",
    }
)

#: Source checkpoint tensors that are deterministic or belong to training-only heads outside the
#: RhoFold+ inference graph. The pair positional frequencies are rebuilt from configuration, and the
#: RNA-FM language-model and contact heads are not consumed by the folded RNA representation.
_RHO_IGNORED_SOURCE_KEYS = frozenset(
    {
        "msa_embedder.pair_emb.pair_emb.pos.div_term",
        "msa_embedder.rna_fm.contact_head.regression.weight",
        "msa_embedder.rna_fm.contact_head.regression.bias",
        "msa_embedder.rna_fm.lm_head.weight",
        "msa_embedder.rna_fm.lm_head.bias",
        "msa_embedder.rna_fm.lm_head.dense.weight",
        "msa_embedder.rna_fm.lm_head.dense.bias",
        "msa_embedder.rna_fm.lm_head.layer_norm.weight",
        "msa_embedder.rna_fm.lm_head.layer_norm.bias",
    }
)

_RHO_RNA_FM_LAYER_KEY = re.compile(r"^msa_embedder\.rna_fm\.layers\.(\d+)\.(.+)$")
_RHO_TRUNK_BLOCK_KEY = re.compile(r"^e2eformer\.blocks\.(\d+)\.(.+)$")
_RHO_REFINER_LAYER_KEY = re.compile(
    r"^structure_module\.refinenet\.refine_layer(\d+)\.layers\.(\d+)\.(edge_mlp|node_mlp|coors_mlp|coors_norm)\.(.+)$"
)


class RhoFoldConvertConfig(ConvertConfig):
    r"""CLI configuration for converting a RhoFold+ checkpoint into an OFoldX repository."""


def convert_rhofold_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    repo_id: str | None = None,
    push_to_hub: bool | None = None,
    token: str | None = None,
    private: bool = False,
) -> None:
    r"""
    Convert a source RhoFold+ checkpoint and write an OFoldX repository.

    Args:
        checkpoint_path: Path to the source RhoFold+ checkpoint (``rhofold_pretrained_params.pt``).
        output_dir: Path to the local output repository.
        repo_id: Optional Hub repository to upload after writing locally.
        push_to_hub: Whether to upload to ``repo_id``. Defaults to uploading whenever ``repo_id`` is given.
        token: Optional Hugging Face token.
        private: Whether a newly created Hub repository is private.
    """
    model = convert_rhofold_model(checkpoint_path)
    pipeline = RhoFoldPipeline(
        model=model,
        processor=RhoFoldProcessor.from_model(model),
    )
    save_repository(
        pipeline,
        output_dir,
        repo_id=repo_id,
        push_to_hub=push_to_hub,
        token=token,
        private=private,
    )


def convert_rhofold_model(
    checkpoint_path: str | PathLike[str],
) -> RhoFoldModel:
    r"""
    Convert a source RhoFold+ checkpoint and return the loaded model.

    Args:
        checkpoint_path: Path to the source RhoFold+ checkpoint.

    Returns:
        The model with strictly loaded weights in evaluation mode.
    """
    from accelerate import init_empty_weights

    reference_state = load_reference_state(checkpoint_path)
    with init_empty_weights(include_buffers=False):
        model = RhoFoldModel(RhoFoldConfig())
    translated = translate_rhofold_state(model, reference_state)
    model.load_state_dict(translated, strict=True, assign=True)
    model.eval()
    return model


def translate_rhofold_state(
    model: torch.nn.Module,
    reference_state: Mapping[str, Tensor],
) -> dict[str, Tensor]:
    r"""
    Translate a source RhoFold+ state and check that every input tensor is consumed.

    The converter maps the source checkpoint hierarchy onto the canonical OFoldX module hierarchy,
    drops the deterministic pair-position buffer and training-only RNA-FM heads, regenerates the
    17-row RNA MSA and 25-row RNA-FM token embeddings onto the 72 canonical classes, and re-indexes
    positional embeddings for the canonical ``<pad>`` class (index 0). A state already using the
    canonical OFoldX keys is accepted and validated as well.

    Raises:
        InvalidRequestError: ``checkpoint_invalid`` for any missing, unexpected, duplicate, or
            malformed source key or tensor.
    """
    target_state = model.state_dict()
    target_keys = tuple(target_state)
    target = set(target_keys)
    translated: dict[str, Tensor] = {}
    consumed: set[str] = set()

    for source_key, value in reference_state.items():
        if not isinstance(source_key, str) or not isinstance(value, Tensor):
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=str(source_key)))
        if source_key in _RHO_IGNORED_SOURCE_KEYS:
            continue
        target_key = source_key if source_key in target else _convert_name(source_key)
        if target_key is None or target_key not in target:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
        if target_key in consumed:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=target_key))
        consumed.add(target_key)
        if target_key in _RHO_TOKEN_EMBEDDING_KEYS:
            value = _convert_token_embeddings(value, source_key)
        elif target_key in _RHO_RNA_FM_TOKEN_KEYS:
            value = _convert_rna_fm_token_embeddings(value, source_key)
        elif target_key in _RHO_POSITION_EMBEDDING_KEYS:
            value = _convert_position_embeddings(value, target_state[target_key], source_key)
        expected = target_state[target_key]
        if tuple(value.shape) != tuple(expected.shape):
            fail(
                "checkpoint_invalid",
                SourceRef("checkpoint", 0, item=source_key),
                expected_shape=tuple(expected.shape),
                actual_shape=tuple(value.shape),
            )
        translated[target_key] = value

    missing = sorted(target.difference(translated))
    if missing:
        fail(
            "checkpoint_invalid",
            *(SourceRef("checkpoint", 0, item=key) for key in missing[:20]),
            missing=len(missing),
        )
    ordered = {
        key: translated[key] if translated[key].is_contiguous() else translated[key].contiguous() for key in target_keys
    }
    return ordered


def _convert_name(source_key: str) -> str | None:
    r"""Map one source RhoFold+ key to the canonical OFoldX module hierarchy."""
    if source_key.startswith("msa_embedder."):
        return _convert_msa_embedder_name(source_key)
    if source_key.startswith("recycle_embnet."):
        suffix = source_key.removeprefix("recycle_embnet.")
        replacements = {
            "linear.": "distogram_projection.",
            "layer_norm_m.": "msa_norm.",
            "layer_norm_z.": "pair_norm.",
        }
        for old, new in replacements.items():
            if suffix.startswith(old):
                return "recycling_embedder." + new + suffix.removeprefix(old)
        return None
    if source_key.startswith("e2eformer."):
        return _convert_encoder_name(source_key)
    if source_key.startswith("structure_module."):
        return _convert_structure_module_name(source_key)
    if source_key.startswith("dist_head."):
        return _convert_distance_head_name(source_key)
    if source_key.startswith("ss_head."):
        return _convert_secondary_structure_head_name(source_key)
    if source_key.startswith("plddt_head."):
        return _convert_plddt_head_name(source_key)
    return None


def _convert_msa_embedder_name(source_key: str) -> str | None:
    r"""Map source MSA, pair, and RNA-FM embedder keys."""
    if source_key.startswith("msa_embedder.msa_emb."):
        suffix = source_key.removeprefix("msa_embedder.msa_emb.")
        replacements = {
            "embed_tokens.": "token_embedding.",
            "embed_positions.": "position_embedding.",
        }
        for old, new in replacements.items():
            if suffix.startswith(old):
                return "msa_embedder.msa_embedding." + new + suffix.removeprefix(old)
        return None
    if source_key.startswith("msa_embedder.pair_emb.pair_emb."):
        suffix = source_key.removeprefix("msa_embedder.pair_emb.pair_emb.")
        if suffix == "pos.div_term":
            return None
        replacements = {
            "emb.": "token_embedding.",
            "projection.": "projection.",
        }
        for old, new in replacements.items():
            if suffix.startswith(old):
                return "msa_embedder.pair_embedding." + new + suffix.removeprefix(old)
        return None
    if source_key.startswith("msa_embedder.rna_fm."):
        suffix = source_key.removeprefix("msa_embedder.rna_fm.")
        if suffix.startswith(("lm_head.", "contact_head.")):
            return None
        replacements = {
            "embed_tokens.": "token_embedding.",
            "embed_positions.": "position_embedding.",
            "emb_layer_norm_before.": "embed_norm_before.",
            "emb_layer_norm_after.": "embed_norm_after.",
        }
        for old, new in replacements.items():
            if suffix.startswith(old):
                return "msa_embedder.rna_fm." + new + suffix.removeprefix(old)
        match = _RHO_RNA_FM_LAYER_KEY.match(source_key)
        if match is not None:
            layer_index, layer_key = match.groups()
            layer_replacements = {
                "self_attn.k_proj.": "self_attention.key_projection.",
                "self_attn.v_proj.": "self_attention.value_projection.",
                "self_attn.q_proj.": "self_attention.query_projection.",
                "self_attn.out_proj.": "self_attention.output_projection.",
                "self_attn_layer_norm.": "attention_norm.",
                "fc1.": "intermediate_projection.",
                "fc2.": "output_projection.",
                "final_layer_norm.": "output_norm.",
            }
            for old, new in layer_replacements.items():
                if layer_key.startswith(old):
                    return f"msa_embedder.rna_fm.blocks.{layer_index}." + new + layer_key.removeprefix(old)
        return None
    if source_key.startswith("msa_embedder.rna_fm_reduction."):
        return "msa_embedder.rna_fm_projection." + source_key.removeprefix("msa_embedder.rna_fm_reduction.")
    return None


def _convert_encoder_name(source_key: str) -> str | None:
    r"""Map source E2Eformer trunk keys onto canonical OFoldX encoder blocks."""
    if source_key.startswith("e2eformer.linear."):
        return "encoder.single_projection." + source_key.removeprefix("e2eformer.linear.")
    match = _RHO_TRUNK_BLOCK_KEY.match(source_key)
    if match is None:
        return None
    block_index, suffix = match.groups()
    prefix = f"encoder.blocks.{block_index}."
    if suffix.startswith("msa_att_row."):
        row_suffix = suffix.removeprefix("msa_att_row.")
        replacements = {
            "layer_norm_m.": "msa_norm.",
            "layer_norm_z.": "pair_norm.",
            "linear_z.": "pair_bias_projection.",
            "mha.linear_q.": "attention.projection.query_projection.",
            "mha.linear_k.": "attention.projection.key_projection.",
            "mha.linear_v.": "attention.projection.value_projection.",
            "mha.linear_o.": "attention.projection.output_projection.",
            "mha.linear_g.": "attention.projection.gate_projection.",
        }
        for old, new in replacements.items():
            if row_suffix.startswith(old):
                return prefix + "msa_row_attention." + new + row_suffix.removeprefix(old)
        return None
    if suffix.startswith("msa_att_col._msa_att."):
        column_suffix = suffix.removeprefix("msa_att_col._msa_att.")
        replacements = {
            "layer_norm_m.": "msa_norm.",
            "mha.linear_q.": "attention.projection.query_projection.",
            "mha.linear_k.": "attention.projection.key_projection.",
            "mha.linear_v.": "attention.projection.value_projection.",
            "mha.linear_o.": "attention.projection.output_projection.",
            "mha.linear_g.": "attention.projection.gate_projection.",
        }
        for old, new in replacements.items():
            if column_suffix.startswith(old):
                return prefix + "msa_column_attention." + new + column_suffix.removeprefix(old)
        return None
    if suffix.startswith("core."):
        core_suffix = suffix.removeprefix("core.")
        if core_suffix.startswith("msa_transition."):
            transition_suffix = core_suffix.removeprefix("msa_transition.")
            replacements = {
                "layer_norm.": "input_norm.",
                "linear_1.": "feed_forward.input_projection.",
                "linear_2.": "feed_forward.output_projection.",
            }
            for old, new in replacements.items():
                if transition_suffix.startswith(old):
                    return prefix + "msa_transition." + new + transition_suffix.removeprefix(old)
            return None
        if core_suffix.startswith("outer_product_mean."):
            opm_suffix = core_suffix.removeprefix("outer_product_mean.")
            replacements = {
                "layer_norm.": "msa_norm.",
                "linear_1.": "left_projection.",
                "linear_2.": "right_projection.",
                "linear_out.": "output_projection.",
            }
            for old, new in replacements.items():
                if opm_suffix.startswith(old):
                    return prefix + "outer_product_mean." + new + opm_suffix.removeprefix(old)
            return None
        triangle_replacements = {
            "linear_a_p.": "left_projection.",
            "linear_a_g.": "left_gate_projection.",
            "linear_b_p.": "right_projection.",
            "linear_b_g.": "right_gate_projection.",
            "linear_g.": "gate_projection.",
            "linear_z.": "output_projection.",
            "layer_norm_in.": "input_norm.",
            "layer_norm_out.": "output_norm.",
        }
        for old_prefix, target_prefix in (
            ("tri_mul_out.", "triangle_multiplication_outgoing."),
            ("tri_mul_in.", "triangle_multiplication_incoming."),
        ):
            if core_suffix.startswith(old_prefix):
                triangle_suffix = core_suffix.removeprefix(old_prefix)
                for old, new in triangle_replacements.items():
                    if triangle_suffix.startswith(old):
                        return prefix + target_prefix + new + triangle_suffix.removeprefix(old)
                return None
        for old_prefix, target_prefix in (
            ("tri_att_start.", "triangle_attention_starting_node."),
            ("tri_att_end.", "triangle_attention_ending_node."),
        ):
            if core_suffix.startswith(old_prefix):
                attention_suffix = core_suffix.removeprefix(old_prefix)
                attention_replacements = {
                    "layer_norm.": "pair_norm.",
                    "linear.": "bias_projection.",
                    "mha.linear_q.": "attention.projection.query_projection.",
                    "mha.linear_k.": "attention.projection.key_projection.",
                    "mha.linear_v.": "attention.projection.value_projection.",
                    "mha.linear_o.": "attention.projection.output_projection.",
                    "mha.linear_g.": "attention.projection.gate_projection.",
                }
                for old, new in attention_replacements.items():
                    if attention_suffix.startswith(old):
                        return prefix + target_prefix + new + attention_suffix.removeprefix(old)
                return None
        if core_suffix.startswith("pair_transition."):
            transition_suffix = core_suffix.removeprefix("pair_transition.")
            replacements = {
                "layer_norm.": "input_norm.",
                "linear_1.": "feed_forward.input_projection.",
                "linear_2.": "feed_forward.output_projection.",
            }
            for old, new in replacements.items():
                if transition_suffix.startswith(old):
                    return prefix + "pair_transition." + new + transition_suffix.removeprefix(old)
            return None
    return None


def _convert_structure_module_name(source_key: str) -> str | None:
    r"""Map source structure-module, invariant-point-attention, and refiner keys."""
    suffix = source_key.removeprefix("structure_module.")
    simple_replacements = {
        "layer_norm_s.": "single_norm.",
        "layer_norm_z.": "pair_norm.",
        "linear_in.": "single_projection.",
        "ipa.head_weights": "block.invariant_point_attention.head_weights",
        "ipa.linear_q.": "block.invariant_point_attention.query_projection.",
        "ipa.linear_kv.": "block.invariant_point_attention.key_value_projection.",
        "ipa.linear_q_points.": "block.invariant_point_attention.query_point_projection.",
        "ipa.linear_kv_points.": "block.invariant_point_attention.key_value_point_projection.",
        "ipa.linear_b.": "block.invariant_point_attention.pair_bias_projection.",
        "ipa.linear_out.": "block.invariant_point_attention.output_projection.",
        "layer_norm_ipa.": "block.ipa_norm.",
        "bb_update.linear.": "block.backbone_update.projection.",
        "angle_resnet.linear_in.": "block.torsion_angle_resnet.input_projection.",
        "angle_resnet.linear_initial.": "block.torsion_angle_resnet.initial_projection.",
        "angle_resnet.linear_out.": "block.torsion_angle_resnet.output_projection.",
        "refinenet.embed_tokens.": "refiner.token_embedding.",
        "refinenet.embed_positions.": "refiner.position_embedding.",
    }
    for old, new in simple_replacements.items():
        if not old.endswith(".") and suffix == old:
            return "structure_module." + new
        if old.endswith(".") and suffix.startswith(old):
            return "structure_module." + new + suffix.removeprefix(old)
    if suffix.startswith("transition.layers."):
        match = re.match(r"^transition\.layers\.(\d+)\.linear_(1|2|3)\.(.+)$", suffix)
        if match is not None:
            layer_index, projection_index, tail = match.groups()
            projection = {"1": "input_projection", "2": "hidden_projection", "3": "output_projection"}[projection_index]
            return f"structure_module.block.transition.blocks.{layer_index}.{projection}.{tail}"
    if suffix.startswith("transition.layer_norm."):
        return "structure_module.block." + suffix
    if suffix.startswith("angle_resnet.layers."):
        match = re.match(r"^angle_resnet\.layers\.(\d+)\.linear_(1|2)\.(.+)$", suffix)
        if match is not None:
            layer_index, projection_index, tail = match.groups()
            projection = {"1": "input_projection", "2": "output_projection"}[projection_index]
            return f"structure_module.block.torsion_angle_resnet.blocks.{layer_index}.{projection}.{tail}"
    match = _RHO_REFINER_LAYER_KEY.match(source_key)
    if match is not None:
        stage_index, layer_index, mlp_name, tail = match.groups()
        base = f"structure_module.refiner.stages.{stage_index}.blocks.{layer_index}."
        if mlp_name == "coors_norm":
            if tail.startswith("fn."):
                return base + "coordinate_norm.layer_norm." + tail.removeprefix("fn.")
            return None
        modules = {
            "edge_mlp": ("edge_input_projection", "edge_output_projection"),
            "node_mlp": ("node_input_projection", "node_output_projection"),
            "coors_mlp": ("coordinate_input_projection", "coordinate_output_projection"),
        }
        input_name, output_name = modules[mlp_name]
        component, *rest = tail.split(".", 1)
        if component not in {"0", "2"} or not rest:
            return None
        return base + (input_name if component == "0" else output_name) + "." + rest[0]
    return None


def _convert_distance_head_name(source_key: str) -> str | None:
    suffix = source_key.removeprefix("dist_head.")
    if suffix in {"norm.a_2", "norm.b_2"}:
        return "distance_head.norm." + ("weight" if suffix == "norm.a_2" else "bias")
    if suffix.startswith("proj."):
        return "distance_head.projection." + suffix.removeprefix("proj.")
    match = re.match(r"^resnet_dist_(\d+)\.linear(1|2)\.(.+)$", suffix)
    if match is not None:
        branch, projection_index, tail = match.groups()
        projection = "input_projection" if projection_index == "1" else "output_projection"
        return f"distance_head.branches.{branch}.{projection}.{tail}"
    return None


def _convert_secondary_structure_head_name(source_key: str) -> str | None:
    suffix = source_key.removeprefix("ss_head.")
    if suffix in {"norm.a_2", "norm.b_2"}:
        return "secondary_structure_head.norm." + ("weight" if suffix == "norm.a_2" else "bias")
    if suffix.startswith("proj."):
        return "secondary_structure_head.projection." + suffix.removeprefix("proj.")
    match = re.match(r"^ffn\.linear(1|2)\.(.+)$", suffix)
    if match is not None:
        projection_index, tail = match.groups()
        projection = "input_projection" if projection_index == "1" else "output_projection"
        return f"secondary_structure_head.prediction.{projection}.{tail}"
    return None


def _convert_plddt_head_name(source_key: str) -> str | None:
    suffix = source_key.removeprefix("plddt_head.net_lddt.")
    replacements = {
        "0.": "norm.",
        "1.": "input_projection.",
        "3.": "hidden_projection.",
        "5.": "output_projection.",
    }
    for old, new in replacements.items():
        if suffix.startswith(old):
            return "plddt_head." + new + suffix.removeprefix(old)
    return None


def _convert_token_embeddings(source: Tensor, key: str) -> Tensor:
    r"""Regenerate a source RNA MSA token embedding table onto the canonical 72-class axis."""
    if source.ndim != 2 or source.shape[0] not in (17, len(_RHO_SOURCE_ROWS), len(TOKENS)):
        fail(
            "checkpoint_invalid",
            SourceRef("checkpoint", 0, item=key),
            expected_shape_rows=len(TOKENS),
            actual_shape=tuple(source.shape),
        )
    if source.shape[0] == len(TOKENS):
        return source
    if source.shape[0] == 17:
        rows = torch.tensor(_RHO_SOURCE_ROWS, dtype=torch.long, device=source.device)
        source = source.index_select(0, rows)
    (converted,) = canonical_word_embeddings(
        source,
        vocabulary=_RHO_SOURCE_TOKENS,
        aliases=_RHO_SOURCE_ALIASES,
        dim=0,
    )
    return converted.contiguous()


def _convert_rna_fm_token_embeddings(source: Tensor, key: str) -> Tensor:
    r"""Regenerate a source RNA-FM token embedding tensor onto the canonical 72-class axis."""
    if source.ndim == 0 or source.shape[0] not in (25, len(_RHO_RNA_FM_SOURCE_ROWS), len(TOKENS)):
        fail(
            "checkpoint_invalid",
            SourceRef("checkpoint", 0, item=key),
            expected_shape_rows=len(TOKENS),
            actual_shape=tuple(source.shape),
        )
    if source.shape[0] == len(TOKENS):
        return source
    if source.shape[0] == 25:
        rows = torch.tensor(_RHO_RNA_FM_SOURCE_ROWS, dtype=torch.long, device=source.device)
        source = source.index_select(0, rows)
    (converted,) = canonical_word_embeddings(
        source,
        vocabulary=_RHO_RNA_FM_SOURCE_TOKENS,
        aliases=_RHO_SOURCE_ALIASES,
        dim=0,
    )
    return converted.contiguous()


def _convert_position_embeddings(source: Tensor, expected: Tensor, key: str) -> Tensor:
    r"""Re-index source positional embeddings for the canonical ``<pad>`` class (index 0)."""
    if tuple(source.shape) == tuple(expected.shape):
        return source
    if (
        source.ndim == expected.ndim
        and source.ndim >= 1
        and source.shape[0] == expected.shape[0] + 1
        and tuple(source.shape[1:]) == tuple(expected.shape[1:])
    ):
        return source[1:].contiguous()
    fail(
        "checkpoint_invalid",
        SourceRef("checkpoint", 0, item=key),
        expected_shape=tuple(expected.shape),
        actual_shape=tuple(source.shape),
    )


def load_reference_state(checkpoint_path: str | PathLike[str]) -> dict[str, Tensor]:
    r"""Load a RhoFold+ tensor state or unwrap its distributed-training model state."""
    checkpoint = torch.load(Path(checkpoint_path).expanduser(), map_location="cpu", weights_only=True, mmap=True)
    state = checkpoint.get("model", checkpoint) if isinstance(checkpoint, Mapping) else checkpoint
    if not isinstance(state, Mapping):
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="model"))
    reference_state: dict[str, Tensor] = {}
    for source_key, value in state.items():
        if not isinstance(source_key, str) or not isinstance(value, Tensor):
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=str(source_key)))
        key = source_key.removeprefix("module.")
        if key in reference_state:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=key))
        reference_state[key] = value
    return reference_state


def main(argv: Sequence[str] | None = None) -> None:
    r"""Run RhoFold+ checkpoint conversion from the command line."""
    config = RhoFoldConvertConfig()
    config.parse(args=argv)
    if not config.checkpoint_path or not config.output_dir:
        raise ValueError("Both --checkpoint_path and --output_dir are required")
    convert_rhofold_checkpoint(
        config.checkpoint_path,
        config.output_dir,
        repo_id=config.repo_id,
        push_to_hub=config.push_to_hub,
        token=config.token,
        private=config.private,
    )


if __name__ == "__main__":
    main()
