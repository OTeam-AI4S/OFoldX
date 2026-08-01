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

r"""Checkpoint conversion for gRNAde."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from os import PathLike
from pathlib import Path
from typing import Literal, TypeAlias, cast

import torch
from torch import Tensor

from ...conversion import add_hub_arguments, save_repository
from ...errors import RequestRef, fail
from ..convert import canonical_word_embeddings, cast_floating_state
from .config import GrnadeConfig, GrnadeProcessorConfig, GrnadeV032ProcessorConfig
from .model import GrnadeModel
from .pipeline import GrnadePipeline, GrnadeV032Pipeline
from .processor import GrnadeProcessor, GrnadeV032Processor

_DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}

_CHECKPOINT_OUTPUT_TOKENS = ("RNA_A", "RNA_G", "RNA_C", "RNA_U")
_CHECKPOINT_INPUT_TOKENS = (*_CHECKPOINT_OUTPUT_TOKENS, "RNA_X")

GrnadeArtifact: TypeAlias = Literal[
    "odesign-grnade-v1",
    "gRNAde_drop3d@0.75_maxlen@500",
    "gRNAde_ARv1_1state_all",
    "gRNAde_ARv1_1state_das",
    "gRNAde_ARv1_1state_multi",
    "gRNAde_ARv1_2state_all",
    "gRNAde_ARv1_3state_all",
    "gRNAde_ARv1_3state_das",
    "gRNAde_ARv1_3state_multi",
    "gRNAde_ARv1_5state_all",
    "gRNAde_ARv1_5state_das",
    "gRNAde_ARv1_5state_multi",
]

_ARTIFACTS: dict[GrnadeArtifact, int | None] = {
    "odesign-grnade-v1": None,
    "gRNAde_drop3d@0.75_maxlen@500": None,
    "gRNAde_ARv1_1state_all": 1,
    "gRNAde_ARv1_1state_das": 1,
    "gRNAde_ARv1_1state_multi": 1,
    "gRNAde_ARv1_2state_all": 2,
    "gRNAde_ARv1_3state_all": 3,
    "gRNAde_ARv1_3state_das": 3,
    "gRNAde_ARv1_3state_multi": 3,
    "gRNAde_ARv1_5state_all": 5,
    "gRNAde_ARv1_5state_das": 5,
    "gRNAde_ARv1_5state_multi": 5,
}

_PLACEHOLDER_KEYS = frozenset(
    {
        "W_v.1.dummy_param",
        "W_e.1.dummy_param",
        "W_out.dummy_param",
    }
).union(
    {
        f"{family}.{block}.{path}.dummy_param"
        for family in ("encoder_layers", "decoder_layers")
        for block in range(4)
        for path in (
            "conv.message_func.0",
            "conv.message_func.1",
            "conv.message_func.2",
            "dropout.0.vdropout",
            "dropout.1.vdropout",
            "ff_func.0",
            "ff_func.1",
        )
    }
)

# Both released autoregressive graphs bypass the first message normalization.
# Its affine tensors are serialized by the common GVPConvLayer constructor but unused.
_UNUSED_DECODER_NORM_SUFFIXES = frozenset({"norm.0.scalar_norm.weight", "norm.0.scalar_norm.bias"})


def convert_grnade_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    artifact: GrnadeArtifact,
    dtype: torch.dtype | None = None,
    repo_id: str | None = None,
    token: str | None = None,
    private: bool = False,
) -> None:
    r"""
    Convert a gRNAde checkpoint and save its model and processor.

    Args:
        checkpoint_path: Path to a released gRNAde checkpoint. A leading ``~`` is expanded.
        output_dir: Local directory for the converted pipeline repository.
        artifact: Identifier of the released checkpoint.
        dtype: Optional floating-point dtype for converted weights.
        repo_id: Optional destination Hub model repository. ``None`` saves locally.
        token: Optional Hub token used only for an explicitly requested upload.
        private: Whether a newly created destination Hub repository is private.

    Notes:
        Explicit artifact IDs distinguish the independent v1 checkpoint, the ODesign artifact, and the
        ten v0.3.2 autoregressive checkpoints. Each v0.3.2 processor retains the released conformation count
        of one, two, three, or five.

        The source revisions are ``2453b18778a1981ac25f314790e5395f1e9ab218`` for gRNAde v1.0.0 and
        ``e473636bef037be1e1b2516cf00af71e3334bd4f`` for gRNAde v0.3.2.
    """
    model = convert_grnade_model(checkpoint_path, artifact=artifact, dtype=dtype)
    num_conformations = _ARTIFACTS[artifact]
    pipeline = (
        GrnadePipeline(
            model=model,
            processor=GrnadeProcessor.from_model(model, dtype=dtype),
        )
        if num_conformations is None
        else GrnadeV032Pipeline(
            model=model,
            processor=GrnadeV032Processor.from_model(
                model,
                config=GrnadeV032ProcessorConfig(num_conformations=num_conformations),
                dtype=dtype,
            ),
        )
    )
    save_repository(
        pipeline,
        output_dir,
        sources={"checkpoint": checkpoint_path},
        converter="ofoldx.models.grnade.convert.convert_grnade_checkpoint",
        options={"artifact": artifact, "dtype": None if dtype is None else str(dtype)},
        repo_id=repo_id,
        token=token,
        private=private,
    )


def convert_grnade_model(
    checkpoint_path: str | PathLike[str],
    *,
    artifact: GrnadeArtifact | None = None,
    dtype: torch.dtype | None = None,
) -> GrnadeModel:
    r"""
    Load a released gRNAde checkpoint as an OFoldX model.

    Args:
        checkpoint_path: Path to a released gRNAde checkpoint. A leading ``~`` is expanded.
        artifact: Optional identifier of the released checkpoint. When omitted, the edge width is read from the
            source edge normalization tensor.
        dtype: Optional floating-point dtype for converted weights.

    Returns:
        The converted OFoldX model.
    """
    reference_state = _load_reference_state(checkpoint_path)
    if artifact is None:
        if "W_e.0.scalar_norm.weight" not in reference_state:
            fail("value_invalid", RequestRef("checkpoint", "W_e.0.scalar_norm.weight"))
        edge_scalar_size = int(reference_state["W_e.0.scalar_norm.weight"].shape[0])
    else:
        num_conformations = _ARTIFACTS[artifact]
        edge_scalar_size = (
            GrnadeProcessorConfig().edge_scalar_size
            if num_conformations is None
            else GrnadeV032ProcessorConfig(num_conformations=num_conformations).edge_scalar_size
        )
    model = GrnadeModel(GrnadeConfig(edge_scalar_size=edge_scalar_size))
    translated = translate_grnade_state(model, reference_state, dtype=dtype)
    model.load_state_dict(translated, strict=True, assign=True)
    if dtype is not None:
        model.to(dtype=dtype)
    model.eval()
    return model


def translate_grnade_state(
    model: GrnadeModel,
    reference_state: Mapping[str, Tensor],
    *,
    dtype: torch.dtype | None = None,
) -> dict[str, Tensor]:
    r"""
    Translate a released gRNAde state dict to OFoldX tensor names.

    Inactive decoder norms and GVP placeholders are omitted, and token embeddings and output projections
    are converted to canonical token order.

    Args:
        model: Target OFoldX gRNAde model.
        reference_state: State dict from the released checkpoint.
        dtype: Optional floating-point dtype for converted weights.

    Returns:
        State dict keyed by OFoldX tensor names.

    Raises:
        InvalidRequestError: The token embedding has an unsupported number of source rows, or keys do not match
            ``model``.
    """
    converted: dict[str, Tensor] = {}
    for source_key, value in reference_state.items():
        if source_key in _PLACEHOLDER_KEYS:
            continue
        if source_key.startswith("decoder_layers."):
            block, separator, suffix = source_key.removeprefix("decoder_layers.").partition(".")
            if separator and block.isdecimal() and suffix in _UNUSED_DECODER_NORM_SUFFIXES:
                continue
        converted[_convert_key(source_key)] = value
    if "token_embedding.weight" not in converted:
        fail("value_invalid", RequestRef("checkpoint", "token_embedding.weight"))
    embedding = converted["token_embedding.weight"]
    num_input_tokens = embedding.shape[0]
    expected_input_sizes = (len(_CHECKPOINT_OUTPUT_TOKENS), len(_CHECKPOINT_INPUT_TOKENS))
    if num_input_tokens not in expected_input_sizes:
        fail(
            "value_invalid",
            RequestRef("checkpoint", "token_embedding.weight"),
            rows=num_input_tokens,
            expected=expected_input_sizes,
        )
    (converted["token_embedding.weight"],) = canonical_word_embeddings(
        embedding, vocabulary=_CHECKPOINT_INPUT_TOKENS[:num_input_tokens]
    )
    weight, bias = "output_projection.scalar_projection.weight", "output_projection.scalar_projection.bias"
    if weight not in converted or bias not in converted:
        fail("value_invalid", RequestRef("checkpoint", weight))
    converted[weight], converted[bias] = canonical_word_embeddings(
        converted[weight], converted[bias], vocabulary=_CHECKPOINT_OUTPUT_TOKENS
    )
    target = model.state_dict()
    target_keys = set(target)
    unexpected = set(converted) - target_keys
    missing = target_keys - set(converted)
    if unexpected:
        fail("value_invalid", RequestRef("checkpoint", "unrecognized tensors"), keys=sorted(unexpected))
    if missing:
        fail("value_invalid", RequestRef("checkpoint", "missing live tensors"), keys=sorted(missing))
    ordered = {key: converted[key] for key in target}
    return cast_floating_state(ordered, dtype)


def _load_reference_state(checkpoint_path: str | PathLike[str]) -> Mapping[str, Tensor]:
    r"""Load a released gRNAde state dict on CPU."""
    return cast(
        Mapping[str, Tensor],
        torch.load(
            Path(checkpoint_path).expanduser(),
            map_location="cpu",
            weights_only=True,
            mmap=True,
        ),
    )


def _convert_key(key: str) -> str:
    r"""Translate one released gRNAde tensor name to its native OFoldX name."""
    top_level = {
        "W_v.": "node_embedding.",
        "W_e.": "edge_embedding.",
        "encoder_layers.": "encoder_blocks.",
        "W_s.": "token_embedding.",
        "decoder_layers.": "decoder_blocks.",
        "W_out.": "output_projection.",
    }
    for source, target in top_level.items():
        if key.startswith(source):
            key = target + key.removeprefix(source)
            break
    else:
        fail("value_invalid", RequestRef("checkpoint", key))

    for source, target in (
        (".conv.message_func.", ".message_passing.message."),
        (".norm.0.", ".message_norm."),
        (".norm.1.", ".transition.input_norm."),
        (".ff_func.", ".transition.feed_forward."),
        (".wh.", ".hidden_vector_projection."),
        (".ws.", ".scalar_projection."),
        (".wv.", ".output_vector_projection."),
        (".wsv.", ".vector_gate_projection."),
    ):
        key = key.replace(source, target)
    return key


def main(argv: list[str] | None = None) -> None:
    r"""Run gRNAde checkpoint conversion from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", choices=tuple(_ARTIFACTS))
    parser.add_argument("checkpoint", type=Path, help="Path to the source checkpoint.")
    parser.add_argument("output_dir", type=Path, help="Path to the local output repository.")
    parser.add_argument(
        "--dtype", choices=("keep", *_DTYPES), default="keep", help="Floating-point dtype for converted weights."
    )
    add_hub_arguments(parser)
    args = parser.parse_args(argv)
    dtype = None if args.dtype == "keep" else _DTYPES[args.dtype]
    convert_grnade_checkpoint(
        args.checkpoint,
        args.output_dir,
        artifact=args.artifact,
        dtype=dtype,
        repo_id=args.repo_id,
        token=args.token,
        private=args.private,
    )


if __name__ == "__main__":
    main()
