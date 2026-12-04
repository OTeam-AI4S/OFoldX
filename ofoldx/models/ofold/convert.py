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

from collections.abc import Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import cast

import torch
from accelerate import init_empty_weights
from torch import Tensor
from torch.distributed.checkpoint import FileSystemReader, load
from torch.distributed.checkpoint.metadata import TensorStorageMetadata

from ...modules.moe import MoeExperts
from ..convert import (
    ConvertConfig,
    canonical_word_embeddings,
    canonicalize_feature_projections,
    save_repository,
    source_vocabulary_projection,
)
from .config import OFoldConfig, OFoldTemplateConfig
from .model import OFoldModel
from .pipeline import OFoldPipeline
from .processor import OFoldProcessor

_SOURCE_TOKENS = (*"ARNDCQEGHILKMFPSTWYVX", *(f"RNA_{x}" for x in "AGCUN"), *(f"DNA_{x}" for x in "AGCTN"), "-")
_SOURCE_ALIASES = {"OTHER": "X"}


class OFoldConvertConfig(ConvertConfig):
    r"""CLI configuration for converting an OFold checkpoint into an OFoldX repository."""

    medium: bool = False
    online: bool = False


def convert_ofold_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    medium: bool = False,
    ema: bool = True,
    repo_id: str | None = None,
    push_to_hub: bool | None = None,
    token: str | None = None,
    private: bool = False,
) -> None:
    r"""Convert an OFold checkpoint into an OFoldX model repository."""
    model = convert_ofold_model(
        checkpoint_path,
        medium=medium,
        ema=ema,
    )
    pipeline = OFoldPipeline(model=model, processor=OFoldProcessor.from_model(model))
    save_repository(
        pipeline,
        output_dir,
        repo_id=repo_id,
        push_to_hub=push_to_hub,
        token=token,
        private=private,
    )


def convert_ofold_model(
    checkpoint_path: str | PathLike[str],
    *,
    medium: bool = False,
    ema: bool = True,
) -> OFoldModel:
    r"""Load and convert the dense or mixture-of-experts parameters."""
    config = _config_from_variant(medium=medium)
    with init_empty_weights(include_buffers=False):
        model = OFoldModel(config)
    state = translate_ofold_state(model, _load_reference_state(checkpoint_path, ema=ema))
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval()


def translate_ofold_state(
    model: OFoldModel,
    reference_state: Mapping[str, Tensor],
) -> dict[str, Tensor]:
    r"""Map OFold token features to the shared vocabulary and pack routed expert projections."""
    config = model.config
    state = dict(reference_state)
    del reference_state  # Let the converter release individual expert tensors as it packs them.
    for key in (
        "single_init_projection.weight",
        "msa_trunk.token_projection.weight",
        "confidence_head.pair_embedder.pair_left_projection.weight",
        "confidence_head.pair_embedder.pair_right_projection.weight",
    ):
        state[key] = _convert_token_feature_axis(state[key], config.single_size)
    key = "msa_trunk.msa_projection.weight"
    (tokens,) = _convert_ofold_token_axis(state[key][:, :-2], dim=-1)
    state[key] = torch.cat((tokens, state[key][:, -2:]), dim=-1)
    key = "template_embedder.template_projection.weight"
    source = state[key]
    start = cast(OFoldTemplateConfig, config.template).num_distogram_bins + 1
    first, second = _convert_ofold_token_axis(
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
    for path, module in model.named_modules():
        if not isinstance(module, MoeExperts):
            continue
        for name, weight in module.named_parameters(recurse=False):
            projection = name.removesuffix("_weight")
            state[f"{path}.{name}"] = torch.stack(
                [state.pop(f"{path}.experts.{i}.{projection}_projection.weight") for i in range(weight.shape[0])]
            )
    return state


def _load_reference_state(checkpoint_path: str | PathLike[str], *, ema: bool = True) -> dict[str, Tensor]:
    r"""Read an exported model or the model and EMA tensors from a training checkpoint."""
    path = Path(checkpoint_path).expanduser()
    if path.is_file():
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if isinstance(checkpoint, Mapping) and "model" in checkpoint and isinstance(checkpoint["model"], Mapping):
            return dict(checkpoint["model"])
        return dict(checkpoint)
    metadata = FileSystemReader(path).read_metadata().state_dict_metadata
    model_prefix = "model.adapter.core."
    ema_prefix = "ema.shadows.adapter.core."
    ema_buffer_prefix = "ema.buffer_shadows.adapter.core."
    model_names = [
        name for name in metadata if name.startswith(model_prefix) and isinstance(metadata[name], TensorStorageMetadata)
    ]
    selected: dict[str, str] = {}
    for name in model_names:
        suffix = name.removeprefix(model_prefix)
        if ema and ema_prefix + suffix in metadata:
            selected[suffix] = ema_prefix + suffix
        elif ema and ema_buffer_prefix + suffix in metadata:
            selected[suffix] = ema_buffer_prefix + suffix
        else:
            selected[suffix] = name
    state: dict[str, Tensor] = {}
    for source_name in selected.values():
        entry = metadata[source_name]
        if not isinstance(entry, TensorStorageMetadata):
            continue
        state[source_name] = torch.empty(entry.size, dtype=entry.properties.dtype)
    load(state, storage_reader=FileSystemReader(path))
    return {name: state[source] for name, source in selected.items()}


def _convert_ofold_token_axis(*sources: Tensor, dim: int) -> tuple[Tensor, ...]:
    r"""Map the OFold training vocabulary onto the canonical token axis."""
    return canonical_word_embeddings(*sources, vocabulary=_SOURCE_TOKENS, aliases=_SOURCE_ALIASES, dim=dim)


def _config_from_variant(*, medium: bool) -> OFoldConfig:
    r"""Build the deterministic OFold configuration for the dense or mixture-of-experts variant."""
    if not medium:
        return OFoldConfig()
    return OFoldConfig(
        moe={},
        trunk={"msa_row_gate": {}},
        diffusion_loop={},
    )


def _conditioner_transform() -> Tensor:
    r"""Map the two canonical token planes and deletion mean to the checkpoint's feature axes."""
    index = {token: row for row, token in enumerate(_SOURCE_TOKENS)}
    vocabulary = source_vocabulary_projection(index, _SOURCE_ALIASES)
    return torch.block_diag(vocabulary, vocabulary, vocabulary.new_ones((1, 1)))


def _convert_token_feature_axis(source: Tensor, single_size: int) -> Tensor:
    r"""Map token identity and profile planes onto the canonical vocabulary."""
    profile_start = single_size + len(_SOURCE_TOKENS)
    deletion_start = profile_start + len(_SOURCE_TOKENS)
    identity, profile = _convert_ofold_token_axis(
        source[..., single_size:profile_start], source[..., profile_start:deletion_start], dim=-1
    )
    return torch.cat((source[..., :single_size], identity, profile, source[..., deletion_start:]), dim=-1)


def main(argv: Sequence[str] | None = None) -> None:
    r"""Run OFold checkpoint conversion from the command line."""
    config = OFoldConvertConfig()
    config.parse(args=argv)
    if not config.checkpoint_path or not config.output_dir:
        raise ValueError("Both --checkpoint_path and --output_dir are required")
    convert_ofold_checkpoint(
        config.checkpoint_path,
        config.output_dir,
        medium=config.medium,
        ema=not config.online,
        repo_id=config.repo_id,
        push_to_hub=config.push_to_hub,
        token=config.token,
        private=config.private,
    )


if __name__ == "__main__":
    main()
