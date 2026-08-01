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

r"""Checkpoint conversion for MembraneMPNN."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from ...errors import RequestRef, fail
from ..convert import ConvertConfig, canonical_word_embeddings, save_repository
from .config import MembraneLabelMode, MembraneMpnnConfig
from .model import MembraneMpnnModel
from .pipeline import MembraneMpnnPipeline
from .processor import MembraneMpnnProcessor


class MembraneMpnnConvertConfig(ConvertConfig):
    r"""CLI configuration for converting MembraneMPNN checkpoints into OFoldX repositories."""

    label_mode: str = ""


def convert_membranempnn_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    label_mode: MembraneLabelMode,
    repo_id: str | None = None,
    push_to_hub: bool | None = None,
    token: str | None = None,
    private: bool = False,
) -> None:
    r"""
    Convert a released MembraneMPNN checkpoint and save the OFoldX repository.

    Args:
        checkpoint_path: Path to a released MembraneMPNN checkpoint. A leading ``~`` is expanded.
        output_dir: Local directory for the converted pipeline repository.
        label_mode: Global or per-residue label mode of the checkpoint.
        repo_id: Optional destination Hub model repository. ``None`` saves locally.
        push_to_hub: Whether to upload to ``repo_id``. Defaults to uploading whenever ``repo_id`` is given.
        token: Optional Hub token used only for an explicitly requested upload.
        private: Whether a newly created destination Hub repository is private.

    Notes:
        Released files are ``global_label_membrane_mpnn_v_48_020.pt`` and
        ``per_residue_label_membrane_mpnn_v_48_020.pt``. Global conditioning uses soluble and transmembrane
        labels. Per-residue conditioning uses exposed or other, interface, and buried labels.
    """
    model = convert_membranempnn_model(checkpoint_path, label_mode=label_mode)
    pipeline = MembraneMpnnPipeline(model=model, processor=MembraneMpnnProcessor.from_model(model))
    save_repository(
        pipeline,
        output_dir,
        repo_id=repo_id,
        push_to_hub=push_to_hub,
        token=token,
        private=private,
    )


def convert_membranempnn_model(
    checkpoint_path: str | PathLike[str],
    *,
    label_mode: MembraneLabelMode,
) -> MembraneMpnnModel:
    r"""
    Load a released MembraneMPNN checkpoint as an OFoldX model.

    Args:
        checkpoint_path: Path to a released MembraneMPNN checkpoint. A leading ``~`` is expanded.
        label_mode: Global or per-residue label mode of the checkpoint.

    Returns:
        The converted OFoldX model.

    Notes:
        The paired processor uses the ``label_mode`` setting from the converted model configuration.
    """
    if label_mode not in ("global", "per_residue"):
        fail("value_invalid", RequestRef("label_mode", str(label_mode)))
    checkpoint: dict[str, Any] = torch.load(
        Path(checkpoint_path).expanduser(), map_location="cpu", weights_only=True, mmap=True
    )
    state = checkpoint["model_state_dict"]
    config = MembraneMpnnConfig(
        label_mode=label_mode,
        hidden_size=state["W_s.weight"].shape[1],
        num_encoder_blocks=len({key.split(".")[1] for key in state if key.startswith("encoder_layers.")}),
        num_decoder_blocks=len({key.split(".")[1] for key in state if key.startswith("decoder_layers.")}),
        num_neighbors=checkpoint["num_edges"],
    )
    model = MembraneMpnnModel(config)
    model.load_state_dict(translate_membranempnn_state(model, state), strict=True, assign=True)
    model.eval()
    return model


def translate_membranempnn_state(
    model: MembraneMpnnModel,
    reference_state: Mapping[str, Tensor],
) -> dict[str, Tensor]:
    r"""
    Translate a released MembraneMPNN state dict to OFoldX tensor names.

    The token embedding and output projection are converted to canonical token order.
    All learned node-conditioning tensors are retained.

    Args:
        model: Target OFoldX MembraneMPNN model.
        reference_state: State dict from the released checkpoint.

    Returns:
        State dict keyed by OFoldX tensor names.
    """
    top_level = {
        "features.embeddings.linear.weight": "feature_encoder.relative_position.projection.weight",
        "features.embeddings.linear.bias": "feature_encoder.relative_position.projection.bias",
        "features.edge_embedding.weight": "feature_encoder.edge_projection.weight",
        "features.norm_edges.weight": "feature_encoder.edge_norm.weight",
        "features.norm_edges.bias": "feature_encoder.edge_norm.bias",
        "features.node_embedding.weight": "node_embedding.weight",
        "features.norm_nodes.weight": "node_norm.weight",
        "features.norm_nodes.bias": "node_norm.bias",
        "W_e.weight": "edge_embedding.weight",
        "W_e.bias": "edge_embedding.bias",
        "W_v.weight": "node_projection.weight",
        "W_v.bias": "node_projection.bias",
        "W_s.weight": "token_embedding.weight",
        "W_out.weight": "output_projection.weight",
        "W_out.bias": "output_projection.bias",
    }
    encoder_sublayers = {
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
    decoder_sublayers = {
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

    converted: dict[str, Tensor] = {}
    for key, value in reference_state.items():
        target = top_level.get(key)
        if target is None:
            if key.startswith("encoder_layers."):
                block_index, _, sublayer = key.removeprefix("encoder_layers.").partition(".")
                target = f"encoder_blocks.{block_index}.{encoder_sublayers[sublayer]}"
            elif key.startswith("decoder_layers."):
                block_index, _, sublayer = key.removeprefix("decoder_layers.").partition(".")
                target = f"decoder_blocks.{block_index}.{decoder_sublayers[sublayer]}"
            else:
                fail("value_invalid", RequestRef("checkpoint", key))
        converted[target] = value
    source_vocabulary = tuple("ACDEFGHIKLMNPQRSTVWYX")
    (converted["token_embedding.weight"],) = canonical_word_embeddings(
        converted["token_embedding.weight"], vocabulary=source_vocabulary
    )
    converted["output_projection.weight"], converted["output_projection.bias"] = canonical_word_embeddings(
        converted["output_projection.weight"], converted["output_projection.bias"], vocabulary=source_vocabulary
    )
    ordered = {key: converted[key] for key in model.state_dict() if key in converted}
    ordered.update(converted)
    return ordered


def main(argv: Sequence[str] | None = None) -> None:
    r"""Run MembraneMPNN checkpoint conversion from the command line."""
    config = MembraneMpnnConvertConfig()
    config.parse(args=argv)
    if not config.checkpoint_path or not config.output_dir:
        raise ValueError("checkpoint_path and output_dir are required")
    label_mode: MembraneLabelMode
    if config.label_mode == "global":
        label_mode = "global"
    elif config.label_mode == "per_residue":
        label_mode = "per_residue"
    else:
        raise ValueError(f"Unsupported label_mode {config.label_mode!r}; expected 'global' or 'per_residue'")
    convert_membranempnn_checkpoint(
        config.checkpoint_path,
        config.output_dir,
        label_mode=label_mode,
        repo_id=config.repo_id,
        push_to_hub=config.push_to_hub,
        token=config.token,
        private=config.private,
    )


if __name__ == "__main__":
    main()
