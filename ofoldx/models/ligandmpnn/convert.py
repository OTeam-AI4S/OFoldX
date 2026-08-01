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

r"""Checkpoint conversion for LigandMPNN."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from os import PathLike
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from ...conversion import add_hub_arguments, save_repository
from ...errors import RequestRef, fail
from ..convert import canonical_word_embeddings, cast_floating_state, validate_floating_dtype
from .config import LigandMpnnConfig, LigandMpnnProcessorConfig
from .model import LigandMpnnModel
from .pipeline import LigandMpnnPipeline
from .processor import LigandMpnnProcessor

_FLOATING_DTYPES: dict[str, torch.dtype] = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "float64": torch.float64,
}


def convert_ligandmpnn_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    dtype: torch.dtype | None = None,
    repo_id: str | None = None,
    token: str | None = None,
    private: bool = False,
) -> None:
    r"""
    Convert a released LigandMPNN checkpoint and save the OFoldX repository.

    Args:
        checkpoint_path: Path to a released LigandMPNN checkpoint. A leading ``~`` is expanded.
        output_dir: Local directory for the converted pipeline repository.
        dtype: Optional floating-point dtype for converted weights.
        repo_id: Optional destination Hub model repository. ``None`` saves locally.
        token: Optional Hub token used only for an explicitly requested upload.
        private: Whether a newly created destination Hub repository is private.

    Notes:
        The four released sequence checkpoints, ``ligandmpnn_v_32_{005,010,020,030}_25.pt``, share the same
        architecture and vary in training coordinate noise. The conversion stores the context atom count in the
        processor configuration.
    """
    checkpoint = _load_ligandmpnn_checkpoint(checkpoint_path)
    model = _build_ligandmpnn_model(checkpoint, dtype=dtype)
    processor = LigandMpnnProcessor(LigandMpnnProcessorConfig(num_context_atoms=checkpoint["atom_context_num"]))
    save_repository(
        LigandMpnnPipeline(model=model, processor=processor),
        output_dir,
        sources={"checkpoint": checkpoint_path},
        converter="ofoldx.models.ligandmpnn.convert.convert_ligandmpnn_checkpoint",
        repo_id=repo_id,
        token=token,
        private=private,
    )


def convert_ligandmpnn_model(
    checkpoint_path: str | PathLike[str],
    *,
    dtype: torch.dtype | None = None,
) -> LigandMpnnModel:
    r"""
    Load a released LigandMPNN checkpoint as an OFoldX model.

    Args:
        checkpoint_path: Path to a released LigandMPNN checkpoint. A leading ``~`` is expanded.
        dtype: Optional floating-point dtype for converted weights.

    Returns:
        The converted OFoldX model.
    """
    validate_floating_dtype(dtype)
    checkpoint = _load_ligandmpnn_checkpoint(checkpoint_path)
    return _build_ligandmpnn_model(checkpoint, dtype=dtype)


def translate_ligandmpnn_state(
    model: LigandMpnnModel,
    reference_state: Mapping[str, Tensor],
    *,
    dtype: torch.dtype | None = None,
) -> dict[str, Tensor]:
    r"""
    Translate a released LigandMPNN state dict to OFoldX tensor names.

    The token embedding and output projection are converted to canonical token order.

    Args:
        model: Target OFoldX LigandMPNN model.
        reference_state: State dict from the released checkpoint.
        dtype: Optional floating-point dtype for converted weights.

    Returns:
        State dict keyed by OFoldX tensor names.

    Raises:
        InvalidRequestError: ``value_invalid`` if a checkpoint tensor name is not recognized.
    """
    validate_floating_dtype(dtype)
    converted = {_convert_ligandmpnn_key(key): value for key, value in reference_state.items()}
    source_vocabulary = tuple("ACDEFGHIKLMNPQRSTVWYX")
    (converted["token_embedding.weight"],) = canonical_word_embeddings(
        converted["token_embedding.weight"], vocabulary=source_vocabulary
    )
    converted["output_projection.weight"], converted["output_projection.bias"] = canonical_word_embeddings(
        converted["output_projection.weight"], converted["output_projection.bias"], vocabulary=source_vocabulary
    )
    ordered = {key: converted[key] for key in model.state_dict() if key in converted}
    ordered.update(converted)
    return cast_floating_state(ordered, dtype)


def _load_ligandmpnn_checkpoint(checkpoint_path: str | PathLike[str]) -> dict[str, Any]:
    r"""Load a released LigandMPNN checkpoint on CPU."""
    return torch.load(
        Path(checkpoint_path).expanduser(),
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )


def _build_ligandmpnn_model(
    checkpoint: Mapping[str, Any],
    *,
    dtype: torch.dtype | None = None,
) -> LigandMpnnModel:
    r"""Instantiate and populate an OFoldX LigandMPNN model from a loaded checkpoint."""
    validate_floating_dtype(dtype)
    state_dict = checkpoint["model_state_dict"]
    config = LigandMpnnConfig(
        hidden_size=state_dict["W_s.weight"].shape[1],
        num_encoder_blocks=len({int(key.split(".", 2)[1]) for key in state_dict if key.startswith("encoder_layers.")}),
        num_decoder_blocks=len({int(key.split(".", 2)[1]) for key in state_dict if key.startswith("decoder_layers.")}),
        num_neighbors=checkpoint["num_edges"],
    )
    model = LigandMpnnModel(config)
    converted = translate_ligandmpnn_state(model, state_dict, dtype=dtype)
    model.load_state_dict(converted, strict=True, assign=True)
    if dtype is not None:
        model.to(dtype=dtype)
    model.eval()
    return model


def _convert_ligandmpnn_key(key: str) -> str:
    r"""Translate one released LigandMPNN tensor name to its native OFoldX name."""
    feature_replacements = {
        "features.embeddings.linear.weight": "feature_encoder.relative_position.projection.weight",
        "features.embeddings.linear.bias": "feature_encoder.relative_position.projection.bias",
        "features.edge_embedding.weight": "feature_encoder.edge_projection.weight",
        "features.norm_edges.weight": "feature_encoder.edge_norm.weight",
        "features.norm_edges.bias": "feature_encoder.edge_norm.bias",
        "features.node_project_down.weight": "feature_encoder.atom_projection.weight",
        "features.node_project_down.bias": "feature_encoder.atom_projection.bias",
        "features.norm_nodes.weight": "feature_encoder.atom_norm.weight",
        "features.norm_nodes.bias": "feature_encoder.atom_norm.bias",
        "features.type_linear.weight": "feature_encoder.element_projection.weight",
        "features.type_linear.bias": "feature_encoder.element_projection.bias",
        "features.y_nodes.weight": "feature_encoder.context_node_projection.weight",
        "features.y_edges.weight": "feature_encoder.context_edge_projection.weight",
        "features.norm_y_edges.weight": "feature_encoder.context_edge_norm.weight",
        "features.norm_y_edges.bias": "feature_encoder.context_edge_norm.bias",
        "features.norm_y_nodes.weight": "feature_encoder.context_node_norm.weight",
        "features.norm_y_nodes.bias": "feature_encoder.context_node_norm.bias",
    }
    if key in feature_replacements:
        return feature_replacements[key]
    top_level_replacements = {
        "W_e.weight": "edge_embedding.weight",
        "W_e.bias": "edge_embedding.bias",
        "W_s.weight": "token_embedding.weight",
        "W_v.weight": "atom_context_embedding.weight",
        "W_v.bias": "atom_context_embedding.bias",
        "W_c.weight": "residue_context_input.weight",
        "W_c.bias": "residue_context_input.bias",
        "W_nodes_y.weight": "atom_node_embedding.weight",
        "W_nodes_y.bias": "atom_node_embedding.bias",
        "W_edges_y.weight": "atom_edge_embedding.weight",
        "W_edges_y.bias": "atom_edge_embedding.bias",
        "V_C.weight": "context_output.weight",
        "V_C_norm.weight": "context_norm.weight",
        "V_C_norm.bias": "context_norm.bias",
        "W_out.weight": "output_projection.weight",
        "W_out.bias": "output_projection.bias",
    }
    if key in top_level_replacements:
        return top_level_replacements[key]
    if key.startswith("encoder_layers."):
        return _convert_encoder_key(key)
    if key.startswith("decoder_layers."):
        return _convert_decoder_key(key, "decoder_blocks")
    if key.startswith("context_encoder_layers."):
        return _convert_decoder_key(key, "context_blocks")
    if key.startswith("y_context_encoder_layers."):
        return _convert_decoder_key(key, "atom_context_blocks")
    fail("value_invalid", RequestRef("checkpoint", key))


def _convert_encoder_key(key: str) -> str:
    r"""Translate one official ``encoder_layers.<i>.*`` tensor name to its native name."""
    parts = key.split(".")
    if len(parts) < 4:
        fail("value_invalid", RequestRef("checkpoint", key))
    block_index = parts[1]
    suffix = ".".join(parts[2:])
    replacements = {
        "norm1.weight": "node_norm.weight",
        "norm1.bias": "node_norm.bias",
        "norm2.weight": "feed_forward_norm.weight",
        "norm2.bias": "feed_forward_norm.bias",
        "norm3.weight": "edge_norm.weight",
        "norm3.bias": "edge_norm.bias",
        "W1.weight": "node_message.input_projection.weight",
        "W1.bias": "node_message.input_projection.bias",
        "W2.weight": "node_message.intermediate_projections.0.weight",
        "W2.bias": "node_message.intermediate_projections.0.bias",
        "W3.weight": "node_message.output_projection.weight",
        "W3.bias": "node_message.output_projection.bias",
        "W11.weight": "edge_message.input_projection.weight",
        "W11.bias": "edge_message.input_projection.bias",
        "W12.weight": "edge_message.intermediate_projections.0.weight",
        "W12.bias": "edge_message.intermediate_projections.0.bias",
        "W13.weight": "edge_message.output_projection.weight",
        "W13.bias": "edge_message.output_projection.bias",
        "dense.W_in.weight": "feed_forward.input_projection.weight",
        "dense.W_in.bias": "feed_forward.input_projection.bias",
        "dense.W_out.weight": "feed_forward.output_projection.weight",
        "dense.W_out.bias": "feed_forward.output_projection.bias",
    }
    if suffix not in replacements:
        fail("value_invalid", RequestRef("checkpoint", key))
    return f"encoder_blocks.{block_index}.{replacements[suffix]}"


def _convert_decoder_key(key: str, target_prefix: str) -> str:
    r"""Translate one official decoder-style ``*_layers.<i>.*`` tensor name to its native name."""
    parts = key.split(".")
    if len(parts) < 4:
        fail("value_invalid", RequestRef("checkpoint", key))
    block_index = parts[1]
    suffix = ".".join(parts[2:])
    replacements = {
        "norm1.weight": "message_norm.weight",
        "norm1.bias": "message_norm.bias",
        "norm2.weight": "feed_forward_norm.weight",
        "norm2.bias": "feed_forward_norm.bias",
        "W1.weight": "message.input_projection.weight",
        "W1.bias": "message.input_projection.bias",
        "W2.weight": "message.intermediate_projections.0.weight",
        "W2.bias": "message.intermediate_projections.0.bias",
        "W3.weight": "message.output_projection.weight",
        "W3.bias": "message.output_projection.bias",
        "dense.W_in.weight": "feed_forward.input_projection.weight",
        "dense.W_in.bias": "feed_forward.input_projection.bias",
        "dense.W_out.weight": "feed_forward.output_projection.weight",
        "dense.W_out.bias": "feed_forward.output_projection.bias",
    }
    if suffix not in replacements:
        fail("value_invalid", RequestRef("checkpoint", key))
    return f"{target_prefix}.{block_index}.{replacements[suffix]}"


def main(argv: list[str] | None = None) -> None:
    r"""Run LigandMPNN checkpoint conversion from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Path to the source checkpoint.")
    parser.add_argument("output_dir", type=Path, help="Path to the local output repository.")
    parser.add_argument(
        "--dtype",
        choices=tuple(_FLOATING_DTYPES),
        default=None,
        help="Optional floating-point dtype for converted weights.",
    )
    add_hub_arguments(parser)
    args = parser.parse_args(argv)
    convert_ligandmpnn_checkpoint(
        args.checkpoint,
        args.output_dir,
        dtype=None if args.dtype is None else _FLOATING_DTYPES[args.dtype],
        repo_id=args.repo_id,
        token=args.token,
        private=args.private,
    )


if __name__ == "__main__":
    main()
