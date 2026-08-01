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

r"""Checkpoint conversion for AlphaFold 2."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from os import PathLike
from pathlib import Path
from typing import cast

import torch
from torch import Tensor

from ...conversion import SourceCheckpoint, add_hub_arguments, save_repository
from ...errors import RequestRef, SourceRef, fail
from ...processor import validate_floating_dtype
from .config import AlphaFold2Config, AlphaFold2InitialGuessConfig, AlphaFold2MsaConfig
from .converters import deepmind, openfold
from .model import AlphaFold2InitialGuessModel, AlphaFold2Model, AlphaFold2MultimerModel
from .pipeline import (
    AlphaFold2Casp14Pipeline,
    AlphaFold2InitialGuessPipeline,
    AlphaFold2MultimerPipeline,
    AlphaFold2Pipeline,
)
from .processor import AlphaFold2InitialGuessProcessor, AlphaFold2MultimerProcessor, AlphaFold2Processor

_DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}

_OPENFOLD_TEMPLATE_PREFIXES = (
    "template_angle_embedder.",
    "template_pair_embedder.",
    "template_pair_stack.",
    "template_pointwise_att.",
)


def convert_alphafold2_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    source: str = "deepmind",
    model_name: str | None = None,
    casp14: bool = False,
    dtype: torch.dtype | None = None,
    repo_id: str | None = None,
    token: str | None = None,
    private: bool = False,
) -> None:
    r"""
    Convert an AlphaFold 2 checkpoint and write an OFoldX repository.

    Args:
        checkpoint_path: Path to the source checkpoint.
        output_dir: Path to the local output repository.
        source: Source checkpoint format, ``"deepmind"`` or ``"openfold"``.
        model_name: Optional model name to select from a DeepMind checkpoint.
        casp14: Whether to use eight input ensembles for the monomer model.
        dtype: Optional floating-point dtype for converted weights.
        repo_id: Optional Hub repository to upload after writing locally.
        token: Optional Hugging Face token.
        private: Whether a newly created Hub repository is private.

    Notes:
        The saved processor and pipeline match the monomer or multimer checkpoint architecture.
    """
    model, checkpoint, resolved_model_name = _convert_alphafold2_model(
        checkpoint_path,
        source=source,
        model_name=model_name,
        dtype=dtype,
        casp14=casp14,
    )
    # The source converters reshape/transpose released tensors into views whose
    # storage safetensors cannot serialize directly.
    alphafold2_own_parameter_storage(model)

    pipeline: AlphaFold2Pipeline | AlphaFold2MultimerPipeline
    if isinstance(model, AlphaFold2MultimerModel):
        pipeline = AlphaFold2MultimerPipeline(
            model=model,
            processor=AlphaFold2MultimerProcessor(dtype=dtype),
        )
    else:
        pipeline = AlphaFold2Pipeline(
            model=model,
            processor=AlphaFold2Processor(dtype=dtype),
        )
    save_repository(
        pipeline,
        output_dir,
        sources={"checkpoint": checkpoint},
        converter="ofoldx.models.alphafold2.convert.convert_alphafold2_checkpoint",
        options={
            "source_format": source.lower(),
            "model_name": resolved_model_name,
            "casp14": casp14,
            "dtype": None if dtype is None else str(dtype),
        },
        repo_id=repo_id,
        token=token,
        private=private,
    )


def convert_alphafold2_casp14_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    dtype: torch.dtype | None = None,
    repo_id: str | None = None,
    token: str | None = None,
    private: bool = False,
) -> None:
    r"""
    Convert the fixed five official CASP14 checkpoints into one repository.

    ``checkpoint_path`` must contain the official DeepMind ``model_1`` through
    ``model_5`` parameter members. Each Model retains the ordinary
    ``alphafold2`` architecture and persists the released eight-input-ensemble
    configuration. Child Pipelines occupy the matching ``model_1`` through
    ``model_5`` directories, each with its own Pipeline marker.

    Args:
        checkpoint_path: Official DeepMind parameter directory or tar containing
            ``model_1`` through ``model_5``.
        output_dir: Local composite repository.
        dtype: Optional floating-point dtype for converted weights.
        repo_id: Optional Hub repository to upload after the local write.
        token: Optional Hugging Face token.
        private: Whether a newly created Hub repository is private.
    """
    models = []
    model_names = ("model_1", "model_2", "model_3", "model_4", "model_5")
    sources: dict[str, SourceCheckpoint] = {}
    for model_name in model_names:
        model, checkpoint, _ = _convert_alphafold2_model(
            checkpoint_path,
            source="deepmind",
            model_name=model_name,
            dtype=dtype,
            casp14=True,
        )
        assert isinstance(model, AlphaFold2Model)
        alphafold2_own_parameter_storage(model)
        models.append(model)
        sources[model_name] = checkpoint
    model_1, model_2, model_3, model_4, model_5 = models

    first = sources[model_names[0]]
    if all(checkpoint.path == first.path for checkpoint in sources.values()):
        members = tuple(member for checkpoint in sources.values() for member in checkpoint.members)
        sources = {"checkpoint": SourceCheckpoint(first.path, members=members)}

    save_repository(
        AlphaFold2Casp14Pipeline(
            model_1=AlphaFold2Pipeline(
                model=model_1,
                processor=AlphaFold2Processor(dtype=dtype),
            ),
            model_2=AlphaFold2Pipeline(
                model=model_2,
                processor=AlphaFold2Processor(dtype=dtype),
            ),
            model_3=AlphaFold2Pipeline(
                model=model_3,
                processor=AlphaFold2Processor(dtype=dtype),
            ),
            model_4=AlphaFold2Pipeline(
                model=model_4,
                processor=AlphaFold2Processor(dtype=dtype),
            ),
            model_5=AlphaFold2Pipeline(
                model=model_5,
                processor=AlphaFold2Processor(dtype=dtype),
            ),
        ),
        output_dir,
        sources=sources,
        converter="ofoldx.models.alphafold2.convert.convert_alphafold2_casp14_checkpoint",
        options={
            "model_names": list(model_names),
            "casp14": True,
            "dtype": None if dtype is None else str(dtype),
        },
        repo_id=repo_id,
        token=token,
        private=private,
    )


def convert_alphafold2_initial_guess_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    dtype: torch.dtype | None = None,
    repo_id: str | None = None,
    token: str | None = None,
    private: bool = False,
) -> None:
    r"""
    Convert the released AF2-IG pTM checkpoint into its distinct repository pair.

    Args:
        checkpoint_path: Official DeepMind NPZ, params directory, or parameter tar.
        output_dir: Local output repository.
        dtype: Optional floating-point dtype for converted weights.
        repo_id: Optional Hub repository to upload after the local write.
        token: Optional Hugging Face token.
        private: Whether a newly created Hub repository is private.
    """
    model, checkpoint = _convert_alphafold2_initial_guess_model(
        checkpoint_path,
        dtype=dtype,
    )
    alphafold2_own_parameter_storage(model)
    save_repository(
        AlphaFold2InitialGuessPipeline(
            model=model,
            processor=AlphaFold2InitialGuessProcessor(dtype=dtype),
        ),
        output_dir,
        sources={"checkpoint": checkpoint},
        converter="ofoldx.models.alphafold2.convert.convert_alphafold2_initial_guess_checkpoint",
        options={"model_name": "model_1_ptm", "dtype": None if dtype is None else str(dtype)},
        repo_id=repo_id,
        token=token,
        private=private,
    )


def convert_alphafold2_model(
    checkpoint_path: str | PathLike[str],
    *,
    source: str = "deepmind",
    model_name: str | None = None,
    casp14: bool = False,
    msa_config: AlphaFold2MsaConfig | None = None,
    dtype: torch.dtype | None = None,
) -> AlphaFold2Model | AlphaFold2MultimerModel:
    r"""
    Convert an AlphaFold 2 checkpoint and return the loaded model.

    Args:
        checkpoint_path: Path to the source checkpoint.
        source: Source checkpoint format, ``"deepmind"`` or ``"openfold"``.
        model_name: Optional model name to select from a DeepMind checkpoint.
        casp14: Whether to use eight input ensembles for the monomer model.
        msa_config: Optional monomer MSA feature policy.
        dtype: Optional floating-point dtype for converted weights.

    Returns:
        The monomer or multimer model with strictly loaded weights.

    Notes:
        Source-specific conversion rules live in ``ofoldx.models.alphafold2.converters``.
    """
    model, _, _ = _convert_alphafold2_model(
        checkpoint_path, source=source, model_name=model_name, dtype=dtype, casp14=casp14, msa_config=msa_config
    )
    return model


def convert_alphafold2_initial_guess_model(
    checkpoint_path: str | PathLike[str],
    *,
    dtype: torch.dtype | None = None,
) -> AlphaFold2InitialGuessModel:
    r"""
    Strict-load the released ``model_1_ptm`` weights into the initial-guess graph.

    The target module has the ordinary pTM parameter topology. Its distinct
    Config, Input, Processor, and Pipeline encode the first-recycle coordinate
    state and target--binder template-pair equation without adding a mode to
    [`AlphaFold2Model`][].

    Args:
        checkpoint_path: Official DeepMind NPZ, params directory, or parameter tar.
        dtype: Optional floating-point dtype for converted weights.

    Returns:
        The initial-guess model with strictly loaded weights.
    """
    model, _ = _convert_alphafold2_initial_guess_model(checkpoint_path, dtype=dtype)
    return model


def translate_alphafold2_state(
    model: AlphaFold2Model | AlphaFold2InitialGuessModel | AlphaFold2MultimerModel,
    reference_state: Mapping[str, Tensor],
    *,
    dtype: torch.dtype | None = None,
) -> dict[str, Tensor]:
    r"""
    Translate a DeepMind Haiku or OpenFold parameter mapping into a native AlphaFold 2 state dict.

    Args:
        model: Target AlphaFold 2 model instance defining monomer vs. multimer layout.
        reference_state: Source parameter mapping (official Haiku ``scope//name`` or OpenFold PyTorch keys).
        dtype: Optional floating-point dtype for converted weights.

    Returns:
        Native state dict matching ``model``.
    """
    validate_floating_dtype(dtype)
    if isinstance(model, AlphaFold2MultimerModel):
        return deepmind.convert_official_multimer_state_dict(reference_state, dtype=dtype)
    if not reference_state or any("//" in key for key in reference_state):
        return deepmind.convert_official_alphafold2_state_dict(reference_state, dtype=dtype)
    return openfold.convert_openfold_alphafold2_state_dict(reference_state, dtype=dtype)


def alphafold2_own_parameter_storage(model: AlphaFold2Model | AlphaFold2MultimerModel) -> None:
    r"""Give every converted parameter independent contiguous storage for safetensors."""
    owned = {
        name: tensor.detach().clone(memory_format=torch.contiguous_format)
        for name, tensor in model.state_dict().items()
    }
    model.load_state_dict(owned, strict=True, assign=True)


def _as_openfold_tensor_state(value: object) -> Mapping[str, Tensor] | None:
    if not isinstance(value, Mapping) or not value:
        return None
    if all(isinstance(key, str) and isinstance(tensor, Tensor) for key, tensor in value.items()):
        return cast(Mapping[str, Tensor], value)
    return None


def _select_openfold_inference_state(checkpoint: object) -> Mapping[str, Tensor]:
    r"""Select the inference weights from one released or training OpenFold checkpoint."""
    if not isinstance(checkpoint, Mapping):
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="mapping"))

    ema = checkpoint.get("ema")
    if isinstance(ema, Mapping):
        for key in ("params", "state_dict"):
            state = _as_openfold_tensor_state(ema.get(key))
            if state is not None:
                return state
        state = _as_openfold_tensor_state(ema)
        if state is not None:
            return state

    for key in ("state_dict", "model_state_dict", "model", "params"):
        state = _as_openfold_tensor_state(checkpoint.get(key))
        if state is not None:
            return state
    state = _as_openfold_tensor_state(checkpoint)
    if state is not None:
        return state
    fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="state_dict"))


def _convert_openfold_checkpoint(
    checkpoint_path: str | PathLike[str],
    *,
    dtype: torch.dtype | None,
    msa_config: AlphaFold2MsaConfig | None,
) -> AlphaFold2Model:
    checkpoint = torch.load(Path(checkpoint_path).expanduser(), map_location="cpu", weights_only=True)
    state = _select_openfold_inference_state(checkpoint)
    config = AlphaFold2Config(
        {
            "heads": {"predicted_aligned_error": {"enabled": any(key.startswith("aux_heads.tm.") for key in state)}},
            "template": {} if any(key.startswith(_OPENFOLD_TEMPLATE_PREFIXES) for key in state) else None,
        }
    )
    if msa_config is not None:
        config.msa = msa_config
    with torch.device("meta"):
        model = AlphaFold2Model(config)
    converted = translate_alphafold2_state(model, state, dtype=dtype)
    model.load_state_dict(converted, strict=True, assign=True)
    if dtype is not None:
        model.to(dtype=dtype)
    return model


def _convert_alphafold2_model(
    checkpoint_path: str | PathLike[str],
    *,
    source: str,
    model_name: str | None,
    dtype: torch.dtype | None,
    casp14: bool,
    msa_config: AlphaFold2MsaConfig | None = None,
) -> tuple[AlphaFold2Model | AlphaFold2MultimerModel, SourceCheckpoint, str | None]:
    validate_floating_dtype(dtype)
    source = source.lower()
    if source == "deepmind":
        model, checkpoint, resolved_model_name = deepmind.convert_deepmind_checkpoint_with_source(
            checkpoint_path,
            model_name=model_name,
            dtype=dtype,
            msa_config=msa_config,
        )
    elif source == "openfold":
        if model_name is not None:
            fail("value_invalid", RequestRef("model_name", model_name))
        model = _convert_openfold_checkpoint(checkpoint_path, dtype=dtype, msa_config=msa_config)
        checkpoint = SourceCheckpoint(checkpoint_path)
        resolved_model_name = None
    else:
        fail("value_invalid", RequestRef("source", source))
    if casp14:
        if isinstance(model, AlphaFold2MultimerModel):
            fail("value_invalid", RequestRef("casp14", "multimer model"))
        model.config.num_ensembles = 8
    return model, checkpoint, resolved_model_name


def _convert_alphafold2_initial_guess_model(
    checkpoint_path: str | PathLike[str], *, dtype: torch.dtype | None
) -> tuple[AlphaFold2InitialGuessModel, SourceCheckpoint]:
    validate_floating_dtype(dtype)
    source_model, checkpoint, _ = deepmind.convert_deepmind_checkpoint_with_source(
        checkpoint_path,
        model_name="model_1_ptm",
        dtype=dtype,
    )
    with torch.device("meta"):
        model = AlphaFold2InitialGuessModel(AlphaFold2InitialGuessConfig())
    model.load_state_dict(source_model.state_dict(), strict=True, assign=True)
    if dtype is not None:
        model.to(dtype=dtype)
    return model, checkpoint


def main(argv: list[str] | None = None) -> None:
    r"""Run AlphaFold 2 checkpoint conversion from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Path to the source checkpoint (DeepMind NPZ/tar or OpenFold).")
    parser.add_argument("output_dir", type=Path, help="Path to the local output repository.")
    parser.add_argument("--source", choices=("deepmind", "openfold"), default="deepmind")
    parser.add_argument(
        "--model-name",
        default=None,
        help="DeepMind model identifier (e.g. model_1, model_1_multimer_v3)",
    )
    route = parser.add_mutually_exclusive_group()
    route.add_argument(
        "--casp14",
        action="store_true",
        help="persist the released eight-input-ensemble monomer configuration",
    )
    route.add_argument(
        "--casp14-five-model",
        action="store_true",
        help="convert the fixed official model_1 through model_5 CASP14 composite",
    )
    route.add_argument(
        "--initial-guess",
        action="store_true",
        help="convert the fixed model_1_ptm initial-guess pair",
    )
    parser.add_argument(
        "--dtype", choices=("keep", *_DTYPES), default="keep", help="Floating-point dtype for converted weights."
    )
    add_hub_arguments(parser)
    args = parser.parse_args(argv)
    if args.initial_guess:
        if args.source != "deepmind":
            parser.error("--initial-guess requires --source deepmind")
        if args.model_name is not None:
            parser.error("--model-name is not valid with --initial-guess")
        convert_alphafold2_initial_guess_checkpoint(
            args.checkpoint,
            args.output_dir,
            dtype=None if args.dtype == "keep" else _DTYPES[args.dtype],
            repo_id=args.repo_id,
            token=args.token,
            private=args.private,
        )
        return
    if args.casp14_five_model:
        if args.source != "deepmind":
            parser.error("--casp14-five-model requires --source deepmind")
        if args.model_name is not None:
            parser.error("--model-name is not valid with --casp14-five-model")
        convert_alphafold2_casp14_checkpoint(
            args.checkpoint,
            args.output_dir,
            dtype=None if args.dtype == "keep" else _DTYPES[args.dtype],
            repo_id=args.repo_id,
            token=args.token,
            private=args.private,
        )
        return
    convert_alphafold2_checkpoint(
        args.checkpoint,
        args.output_dir,
        source=args.source,
        model_name=args.model_name,
        dtype=None if args.dtype == "keep" else _DTYPES[args.dtype],
        casp14=args.casp14,
        repo_id=args.repo_id,
        token=args.token,
        private=args.private,
    )


if __name__ == "__main__":
    main()
