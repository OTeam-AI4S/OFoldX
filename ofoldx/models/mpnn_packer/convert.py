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

r"""Checkpoint conversion for MPNN Packer."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from os import PathLike
from pathlib import Path

import torch
from torch import Tensor

from ...conversion import add_hub_arguments, save_repository
from ...errors import RequestRef, fail
from ..convert import canonical_word_embeddings, cast_floating_state, validate_floating_dtype
from .config import MpnnPackerConfig
from .model import MpnnPackerModel
from .pipeline import MpnnPackerPipeline
from .processor import MpnnPackerProcessor

_PACKER_TOP_LEVEL = {
    "W_e": "edge_embedding",
    "W_v": "node_embedding",
    "W_f": "decode_edge_embedding",
    "W_v_sc": "sidechain_node_embedding",
    "linear_down": "decoder_node_projection",
    "W_torsions": "torsion_projection",
    "W_c": "residue_context_input",
    "W_e_context": "context_edge_embedding",
    "W_nodes_y": "atom_node_embedding",
    "W_edges_y": "atom_edge_embedding",
    "V_C": "context_output",
    "V_C_norm": "context_norm",
    "features.enc_edge_embedding": "feature_encoder.edge_projection",
    "features.enc_norm_edges": "feature_encoder.edge_norm",
    "features.enc_node_embedding": "feature_encoder.node_projection",
    "features.enc_norm_nodes": "feature_encoder.node_norm",
    "features.W_XY_project_down1": "feature_encoder.context_down_projection",
    "features.dec_edge_embedding1": "feature_encoder.decode_edge_projection",
    "features.dec_norm_edges1": "feature_encoder.decode_edge_norm",
    "features.dec_node_embedding1": "feature_encoder.decode_node_projection",
    "features.dec_norm_nodes1": "feature_encoder.decode_node_norm",
    "features.node_project_down": "feature_encoder.context_node_projection",
    "features.norm_nodes": "feature_encoder.context_node_norm",
    "features.type_linear": "feature_encoder.element_projection",
    "features.y_nodes": "feature_encoder.atom_node_projection",
    "features.y_edges": "feature_encoder.atom_edge_projection",
    "features.norm_y_edges": "feature_encoder.atom_edge_norm",
    "features.norm_y_nodes": "feature_encoder.atom_node_norm",
    "features.positional_embeddings.linear": "feature_encoder.relative_position.projection",
}
_PACKER_ENCODER_SUBLAYER = {
    "norm1": "node_norm",
    "norm2": "feed_forward_norm",
    "norm3": "edge_norm",
    "W1": "node_message.input_projection",
    "W2": "node_message.intermediate_projections.0",
    "W3": "node_message.output_projection",
    "W11": "edge_message.input_projection",
    "W12": "edge_message.intermediate_projections.0",
    "W13": "edge_message.output_projection",
    "dense.W_in": "feed_forward.input_projection",
    "dense.W_out": "feed_forward.output_projection",
}
_PACKER_DECODER_SUBLAYER = {
    "norm1": "message_norm",
    "norm2": "feed_forward_norm",
    "W1": "message.input_projection",
    "W2": "message.intermediate_projections.0",
    "W3": "message.output_projection",
    "dense.W_in": "feed_forward.input_projection",
    "dense.W_out": "feed_forward.output_projection",
}
_PACKER_BLOCK_GROUPS = {
    "encoder_layers": ("encoder_blocks", _PACKER_ENCODER_SUBLAYER),
    "decoder_layers": ("decoder_blocks", _PACKER_DECODER_SUBLAYER),
    "context_encoder_layers": ("context_blocks", _PACKER_DECODER_SUBLAYER),
    "y_context_encoder_layers": ("atom_context_blocks", _PACKER_DECODER_SUBLAYER),
}
_FLOATING_DTYPES: dict[str, torch.dtype] = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "float64": torch.float64,
}


def convert_mpnn_packer_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    dtype: torch.dtype | None = None,
    repo_id: str | None = None,
    token: str | None = None,
    private: bool = False,
) -> None:
    r"""
    Convert a released MPNN Packer checkpoint and save the OFoldX repository.

    Args:
        checkpoint_path: Path to a released MPNN Packer checkpoint. A leading ``~`` is expanded.
        output_dir: Local directory for the converted pipeline repository.
        dtype: Optional floating-point dtype for converted weights.
        repo_id: Optional destination Hub model repository. ``None`` saves locally.
        token: Optional Hub token used only for an explicitly requested upload.
        private: Whether a newly created destination Hub repository is private.

    Notes:
        The released side-chain checkpoints use the ``ligandmpnn_sc_v_*.pt`` filenames.
    """
    model = convert_mpnn_packer_model(checkpoint_path, dtype=dtype)
    processor = MpnnPackerProcessor.from_model(model)
    save_repository(
        MpnnPackerPipeline(model=model, processor=processor),
        output_dir,
        sources={"checkpoint": checkpoint_path},
        converter="ofoldx.models.mpnn_packer.convert.convert_mpnn_packer_checkpoint",
        repo_id=repo_id,
        token=token,
        private=private,
    )


def convert_mpnn_packer_model(
    checkpoint_path: str | PathLike[str],
    *,
    dtype: torch.dtype | None = None,
) -> MpnnPackerModel:
    r"""
    Load a released MPNN Packer checkpoint as an OFoldX model.

    Args:
        checkpoint_path: Path to a released MPNN Packer checkpoint. A leading ``~`` is expanded.
        dtype: Optional floating-point dtype for converted weights.

    Returns:
        The converted OFoldX model.
    """
    validate_floating_dtype(dtype)
    checkpoint = torch.load(
        Path(checkpoint_path).expanduser(),
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    config = MpnnPackerConfig(
        num_neighbors=checkpoint["num_edges"],
        num_context_atoms=checkpoint["atom_context_num"],
    )
    model = MpnnPackerModel(config)
    state_dict = translate_mpnn_packer_state(model, checkpoint["model_state_dict"], dtype=dtype)
    model.load_state_dict(state_dict, strict=True, assign=True)
    if dtype is not None:
        model.to(dtype=dtype)
    model.eval()
    return model


def translate_mpnn_packer_state(
    model: MpnnPackerModel,
    reference_state: Mapping[str, Tensor],
    *,
    dtype: torch.dtype | None = None,
) -> dict[str, Tensor]:
    r"""
    Translate a released MPNN Packer state dict to OFoldX tensor names.

    Residue one-hot input projections are converted to canonical token order.

    Args:
        model: Target OFoldX MPNN Packer model.
        reference_state: State dict from the released checkpoint.
        dtype: Optional floating-point dtype for converted weights.

    Returns:
        State dict keyed by OFoldX tensor names.
    """
    validate_floating_dtype(dtype)
    converted = {_convert_packer_key(key): value for key, value in reference_state.items()}
    source_vocabulary = tuple("ACDEFGHIKLMNPQRSTVWYX")
    node = "feature_encoder.node_projection.weight"
    (converted[node],) = canonical_word_embeddings(converted[node], vocabulary=source_vocabulary, dim=-1)
    edge = "feature_encoder.decode_edge_projection.weight"
    size = len(source_vocabulary)
    tensor = converted[edge]
    own, neighbour = canonical_word_embeddings(
        tensor[..., -2 * size : -size], tensor[..., -size:], vocabulary=source_vocabulary, dim=-1
    )
    converted[edge] = torch.cat((tensor[..., : -2 * size], own, neighbour), dim=-1)
    ordered = {key: converted[key] for key in model.state_dict() if key in converted}
    ordered.update(converted)
    return cast_floating_state(ordered, dtype)


def _convert_packer_key(key: str) -> str:
    r"""Translate one released MPNN Packer tensor name to its native OFoldX name."""
    for prefix, (target, sublayer) in _PACKER_BLOCK_GROUPS.items():
        if key.startswith(prefix + "."):
            parts = key.split(".")
            remainder = ".".join(parts[2:])
            for original, replacement in sublayer.items():
                if remainder.startswith(original + "."):
                    return f"{target}.{parts[1]}.{replacement}{remainder[len(original):]}"
            fail("value_invalid", RequestRef("checkpoint", key))
    for original, replacement in _PACKER_TOP_LEVEL.items():
        if key in (f"{original}.weight", f"{original}.bias"):
            return replacement + key[len(original) :]
    fail("value_invalid", RequestRef("checkpoint", key))


def main(argv: list[str] | None = None) -> None:
    r"""Run MPNN Packer checkpoint conversion from the command line."""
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
    convert_mpnn_packer_checkpoint(
        args.checkpoint,
        args.output_dir,
        dtype=None if args.dtype is None else _FLOATING_DTYPES[args.dtype],
        repo_id=args.repo_id,
        token=args.token,
        private=args.private,
    )


if __name__ == "__main__":
    main()
