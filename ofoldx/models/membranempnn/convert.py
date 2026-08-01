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

import argparse
from collections.abc import Mapping
from os import PathLike
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from ...conversion import add_hub_arguments, save_repository
from ...errors import RequestRef, fail
from ..convert import cast_floating_state, validate_floating_dtype
from ..proteinmpnn.convert import translate_proteinmpnn_state
from .config import MembraneLabelMode, MembraneMpnnConfig
from .model import MembraneMpnnModel
from .pipeline import MembraneMpnnPipeline
from .processor import MembraneMpnnProcessor

_FLOATING_DTYPES: dict[str, torch.dtype] = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "float64": torch.float64,
}


def convert_membranempnn_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    label_mode: MembraneLabelMode,
    dtype: torch.dtype | None = None,
    repo_id: str | None = None,
    token: str | None = None,
    private: bool = False,
) -> None:
    r"""
    Convert a released MembraneMPNN checkpoint and save the OFoldX repository.

    Args:
        checkpoint_path: Path to a released MembraneMPNN checkpoint. A leading ``~`` is expanded.
        output_dir: Local directory for the converted pipeline repository.
        label_mode: Global or per-residue label mode of the checkpoint.
        dtype: Optional floating-point dtype for converted weights.
        repo_id: Optional destination Hub model repository. ``None`` saves locally.
        token: Optional Hub token used only for an explicitly requested upload.
        private: Whether a newly created destination Hub repository is private.

    Notes:
        Released files are ``global_label_membrane_mpnn_v_48_020.pt`` and
        ``per_residue_label_membrane_mpnn_v_48_020.pt``. Global conditioning uses soluble and transmembrane
        labels. Per-residue conditioning uses exposed or other, interface, and buried labels.
    """
    model = convert_membranempnn_model(checkpoint_path, label_mode=label_mode, dtype=dtype)
    save_repository(
        MembraneMpnnPipeline(model=model, processor=MembraneMpnnProcessor.from_model(model)),
        output_dir,
        sources={"checkpoint": checkpoint_path},
        converter="ofoldx.models.membranempnn.convert.convert_membranempnn_checkpoint",
        options={"label_mode": label_mode},
        repo_id=repo_id,
        token=token,
        private=private,
    )


def convert_membranempnn_model(
    checkpoint_path: str | PathLike[str],
    *,
    label_mode: MembraneLabelMode,
    dtype: torch.dtype | None = None,
) -> MembraneMpnnModel:
    r"""
    Load a released MembraneMPNN checkpoint as an OFoldX model.

    Args:
        checkpoint_path: Path to a released MembraneMPNN checkpoint. A leading ``~`` is expanded.
        label_mode: Global or per-residue label mode of the checkpoint.
        dtype: Optional floating-point dtype for converted weights.

    Returns:
        The converted OFoldX model.

    Notes:
        The paired processor uses the ``label_mode`` setting from the converted model configuration.
    """
    if label_mode not in ("global", "per_residue"):
        fail("value_invalid", RequestRef("label_mode", str(label_mode)))
    validate_floating_dtype(dtype)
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
    model.load_state_dict(translate_membranempnn_state(model, state, dtype=dtype), strict=True, assign=True)
    if dtype is not None:
        model.to(dtype=dtype)
    model.eval()
    return model


def translate_membranempnn_state(
    model: MembraneMpnnModel,
    reference_state: Mapping[str, Tensor],
    *,
    dtype: torch.dtype | None = None,
) -> dict[str, Tensor]:
    r"""
    Translate a released MembraneMPNN state dict to OFoldX tensor names.

    The token embedding and output projection are converted to canonical token order.
    All learned node-conditioning tensors are retained.

    Args:
        model: Target OFoldX MembraneMPNN model.
        reference_state: State dict from the released checkpoint.
        dtype: Optional floating-point dtype for converted weights.

    Returns:
        State dict keyed by OFoldX tensor names.
    """
    validate_floating_dtype(dtype)
    node_names = {
        "features.node_embedding.weight": "node_embedding.weight",
        "features.norm_nodes.weight": "node_norm.weight",
        "features.norm_nodes.bias": "node_norm.bias",
        "W_v.weight": "node_projection.weight",
        "W_v.bias": "node_projection.bias",
    }
    converted = translate_proteinmpnn_state(
        model,
        {key: value for key, value in reference_state.items() if key not in node_names},
        dtype=dtype,
    )
    converted.update({target: reference_state[source] for source, target in node_names.items()})
    ordered = {key: converted[key] for key in model.state_dict() if key in converted}
    ordered.update(converted)
    return cast_floating_state(ordered, dtype)


def main(argv: list[str] | None = None) -> None:
    r"""Run MembraneMPNN checkpoint conversion from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Path to the source checkpoint.")
    parser.add_argument("output_dir", type=Path, help="Path to the local output repository.")
    parser.add_argument("--label-mode", required=True, choices=("global", "per_residue"))
    parser.add_argument(
        "--dtype",
        choices=tuple(_FLOATING_DTYPES),
        default=None,
        help="Optional floating-point dtype for converted weights.",
    )
    add_hub_arguments(parser)
    args = parser.parse_args(argv)
    convert_membranempnn_checkpoint(
        args.checkpoint,
        args.output_dir,
        label_mode=args.label_mode,
        dtype=None if args.dtype is None else _FLOATING_DTYPES[args.dtype],
        repo_id=args.repo_id,
        token=args.token,
        private=args.private,
    )


if __name__ == "__main__":
    main()
