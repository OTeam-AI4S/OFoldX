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

r"""Checkpoint conversion for OFold."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from os import PathLike
from pathlib import Path
from typing import cast

import torch
from accelerate import init_empty_weights
from torch import Tensor
from torch.distributed.checkpoint import FileSystemReader, load

from ...conversion import add_hub_arguments, save_repository
from ...processor import validate_floating_dtype
from ..convert import (
    canonical_word_embeddings,
    canonicalize_feature_projections,
    cast_floating_state,
    source_vocabulary_projection,
)
from .config import OFoldConfig, OFoldTemplateConfig
from .model import OFoldModel
from .pipeline import OFoldPipeline
from .processor import OFoldProcessor

_DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}

_SOURCE_TOKENS = (*"ARNDCQEGHILKMFPSTWYVX", *(f"RNA_{x}" for x in "AGCUN"), *(f"DNA_{x}" for x in "AGCTN"), "-")
_SOURCE_ALIASES = {"OTHER": "X"}


def convert_ofold_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    medium: bool = False,
    ema: bool = True,
    dtype: torch.dtype | None = None,
    repo_id: str | None = None,
    token: str | None = None,
    private: bool = False,
) -> None:
    r"""Convert an OFold checkpoint into an OFoldX model repository."""
    model = convert_ofold_model(checkpoint_path, medium=medium, ema=ema, dtype=dtype)
    save_repository(
        OFoldPipeline(model=model, processor=OFoldProcessor.from_model(model, dtype=dtype)),
        output_dir,
        sources={"checkpoint": checkpoint_path},
        converter="ofoldx.models.ofold.convert.convert_ofold_checkpoint",
        options={"medium": medium, "ema": ema, "dtype": None if dtype is None else str(dtype)},
        repo_id=repo_id,
        token=token,
        private=private,
    )


def convert_ofold_model(
    checkpoint_path: str | PathLike[str],
    *,
    medium: bool = False,
    ema: bool = True,
    dtype: torch.dtype | None = None,
) -> OFoldModel:
    r"""Load and convert the Base or Medium parameters."""
    validate_floating_dtype(dtype)
    state = load_reference_state(checkpoint_path, ema=ema)
    with init_empty_weights(include_buffers=False):
        model = OFoldModel(OFoldConfig(moe={} if medium else None))
    state = translate_ofold_state(model, state, dtype=dtype)
    model.load_state_dict(state, strict=True, assign=True)
    if dtype is not None:
        model.to(dtype=dtype)
    return model.eval()


def translate_ofold_state(
    model: OFoldModel,
    reference_state: Mapping[str, Tensor],
    *,
    dtype: torch.dtype | None = None,
) -> dict[str, Tensor]:
    r"""Regenerate trained 32-class feature axes onto the shared OFoldX vocabulary."""
    validate_floating_dtype(dtype)
    config = model.config
    state = dict(reference_state)
    for key in (
        "single_init_projection.weight",
        "msa_trunk.token_projection.weight",
        "confidence_head.pair_embedder.pair_left_projection.weight",
        "confidence_head.pair_embedder.pair_right_projection.weight",
    ):
        state[key] = _convert_token_feature_axis(state[key], config.single_size)
    key = "msa_trunk.msa_projection.weight"
    (tokens,) = convert_ofold_token_axis(state[key][:, :-2], dim=-1)
    state[key] = torch.cat((tokens, state[key][:, -2:]), dim=-1)
    key = "template_embedder.template_projection.weight"
    source = state[key]
    start = cast(OFoldTemplateConfig, config.template).num_distogram_bins + 1
    first, second = convert_ofold_token_axis(
        source[:, start : start + len(_SOURCE_TOKENS)],
        source[:, start + len(_SOURCE_TOKENS) : start + 2 * len(_SOURCE_TOKENS)],
        dim=-1,
    )
    state[key] = torch.cat((source[:, :start], first, second, source[:, start + 2 * len(_SOURCE_TOKENS) :]), dim=-1)
    prefix = "coordinate_denoiser.conditioner."
    canonicalize_feature_projections(
        state,
        normalization=prefix + "single_norm.",
        projections=(prefix + "single_projection.",),
        target=prefix + "single_projection.",
        feature_transform=_conditioner_transform(),
    )
    return cast_floating_state(state, dtype)


def load_reference_state(checkpoint_path: str | PathLike[str], *, ema: bool = True) -> dict[str, Tensor]:
    r"""Read an exported model or the model and EMA tensors from a training checkpoint."""
    path = Path(checkpoint_path).expanduser()
    if path.is_file():
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        return dict(checkpoint.get("model", checkpoint))
    metadata = FileSystemReader(path).read_metadata().state_dict_metadata
    model_prefix = "model.adapter.core."
    ema_prefix = "ema.shadows.adapter.core."
    model_names = [name for name in metadata if name.startswith(model_prefix) and hasattr(metadata[name], "size")]
    selected = {
        name.removeprefix(model_prefix): (
            ema_prefix + name.removeprefix(model_prefix)
            if ema and ema_prefix + name.removeprefix(model_prefix) in metadata
            else name
        )
        for name in model_names
    }
    state = {
        name: torch.empty(metadata[name].size, dtype=metadata[name].properties.dtype) for name in selected.values()
    }
    load(state, storage_reader=FileSystemReader(path))
    return {name: state[source] for name, source in selected.items()}


def convert_ofold_token_axis(*sources: Tensor, dim: int) -> tuple[Tensor, ...]:
    r"""Map the OFold training vocabulary onto the canonical token axis."""
    return canonical_word_embeddings(*sources, vocabulary=_SOURCE_TOKENS, aliases=_SOURCE_ALIASES, dim=dim)


def _conditioner_transform() -> Tensor:
    r"""Map the two canonical token planes and deletion mean to the checkpoint's feature axes."""
    index = {token: row for row, token in enumerate(_SOURCE_TOKENS)}
    vocabulary = source_vocabulary_projection(index, _SOURCE_ALIASES)
    return torch.block_diag(vocabulary, vocabulary, vocabulary.new_ones((1, 1)))


def _convert_token_feature_axis(source: Tensor, single_size: int) -> Tensor:
    r"""Map token identity and profile planes onto the canonical vocabulary."""
    profile_start = single_size + len(_SOURCE_TOKENS)
    deletion_start = profile_start + len(_SOURCE_TOKENS)
    identity, profile = convert_ofold_token_axis(
        source[..., single_size:profile_start], source[..., profile_start:deletion_start], dim=-1
    )
    return torch.cat((source[..., :single_size], identity, profile, source[..., deletion_start:]), dim=-1)


def main(argv: list[str] | None = None) -> None:
    r"""Run OFold checkpoint conversion from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Path to the source checkpoint.")
    parser.add_argument("output_dir", type=Path, help="Path to the local output repository.")
    parser.add_argument("--medium", action="store_true", help="Convert an OFold-Medium checkpoint.")
    parser.add_argument("--online", action="store_true", help="Use online weights from a training checkpoint.")
    parser.add_argument("--dtype", choices=_DTYPES)
    add_hub_arguments(parser)
    args = parser.parse_args(argv)
    convert_ofold_checkpoint(
        args.checkpoint,
        args.output_dir,
        medium=args.medium,
        ema=not args.online,
        dtype=None if args.dtype is None else _DTYPES[args.dtype],
        repo_id=args.repo_id,
        token=args.token,
        private=args.private,
    )


if __name__ == "__main__":
    main()
