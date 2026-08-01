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

from collections.abc import Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import cast

import torch
from torch import Tensor

from ...errors import RequestRef, SourceRef, fail
from ..convert import ConvertConfig, save_repository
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

_OPENFOLD_TEMPLATE_PREFIXES = (
    "template_angle_embedder.",
    "template_pair_embedder.",
    "template_pair_stack.",
    "template_pointwise_att.",
)


class AlphaFold2ConvertConfig(ConvertConfig):
    r"""Configuration for converting AlphaFold 2 checkpoints into OFoldX repositories."""

    source: str = "deepmind"
    model_name: str | None = None
    casp14: bool = False
    casp14_five_model: bool = False
    initial_guess: bool = False


def convert_alphafold2_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    source: str = "deepmind",
    model_name: str | None = None,
    casp14: bool = False,
    repo_id: str | None = None,
    push_to_hub: bool | None = None,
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
        repo_id: Optional Hub repository to upload after writing locally.
        push_to_hub: Whether to upload the saved repository to ``repo_id``.
        token: Optional Hugging Face token.
        private: Whether a newly created Hub repository is private.

    Notes:
        The saved processor and pipeline match the monomer or multimer checkpoint architecture.
    """
    model = convert_alphafold2_model(
        checkpoint_path,
        source=source,
        model_name=model_name,
        casp14=casp14,
    )
    # The source converters reshape/transpose released tensors into views whose
    # storage safetensors cannot serialize directly.
    alphafold2_own_parameter_storage(model)

    pipeline: AlphaFold2Pipeline | AlphaFold2MultimerPipeline
    if isinstance(model, AlphaFold2MultimerModel):
        pipeline = AlphaFold2MultimerPipeline(
            model=model,
            processor=AlphaFold2MultimerProcessor.from_model(model),
        )
    else:
        pipeline = AlphaFold2Pipeline(
            model=model,
            processor=AlphaFold2Processor.from_model(model),
        )
    save_repository(
        pipeline,
        output_dir,
        repo_id=repo_id,
        push_to_hub=push_to_hub,
        token=token,
        private=private,
    )


def convert_alphafold2_casp14_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    repo_id: str | None = None,
    push_to_hub: bool | None = None,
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
        repo_id: Optional Hub repository to upload after the local write.
        push_to_hub: Whether to upload the saved repository to ``repo_id``.
        token: Optional Hugging Face token.
        private: Whether a newly created Hub repository is private.
    """
    models: list[AlphaFold2Model] = []
    for model_name in ("model_1", "model_2", "model_3", "model_4", "model_5"):
        model = convert_alphafold2_model(
            checkpoint_path,
            source="deepmind",
            model_name=model_name,
            casp14=True,
        )
        assert isinstance(model, AlphaFold2Model)
        alphafold2_own_parameter_storage(model)
        models.append(model)
    model_1, model_2, model_3, model_4, model_5 = models

    save_repository(
        AlphaFold2Casp14Pipeline(
            model_1=AlphaFold2Pipeline(
                model=model_1,
                processor=AlphaFold2Processor.from_model(model_1),
            ),
            model_2=AlphaFold2Pipeline(
                model=model_2,
                processor=AlphaFold2Processor.from_model(model_2),
            ),
            model_3=AlphaFold2Pipeline(
                model=model_3,
                processor=AlphaFold2Processor.from_model(model_3),
            ),
            model_4=AlphaFold2Pipeline(
                model=model_4,
                processor=AlphaFold2Processor.from_model(model_4),
            ),
            model_5=AlphaFold2Pipeline(
                model=model_5,
                processor=AlphaFold2Processor.from_model(model_5),
            ),
        ),
        output_dir,
        repo_id=repo_id,
        push_to_hub=push_to_hub,
        token=token,
        private=private,
    )


def convert_alphafold2_initial_guess_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    repo_id: str | None = None,
    push_to_hub: bool | None = None,
    token: str | None = None,
    private: bool = False,
) -> None:
    r"""
    Convert the released AF2-IG pTM checkpoint into its distinct repository pair.

    Args:
        checkpoint_path: Official DeepMind NPZ, params directory, or parameter tar.
        output_dir: Local output repository.
        repo_id: Optional Hub repository to upload after the local write.
        push_to_hub: Whether to upload the saved repository to ``repo_id``.
        token: Optional Hugging Face token.
        private: Whether a newly created Hub repository is private.
    """
    model = convert_alphafold2_initial_guess_model(
        checkpoint_path,
    )
    alphafold2_own_parameter_storage(model)
    save_repository(
        AlphaFold2InitialGuessPipeline(
            model=model,
            processor=AlphaFold2InitialGuessProcessor.from_model(model),
        ),
        output_dir,
        repo_id=repo_id,
        push_to_hub=push_to_hub,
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
) -> AlphaFold2Model | AlphaFold2MultimerModel:
    r"""
    Convert an AlphaFold 2 checkpoint and return the loaded model.

    Args:
        checkpoint_path: Path to the source checkpoint.
        source: Source checkpoint format, ``"deepmind"`` or ``"openfold"``.
        model_name: Optional model name to select from a DeepMind checkpoint.
        casp14: Whether to use eight input ensembles for the monomer model.
        msa_config: Optional monomer MSA feature policy.

    Returns:
        The monomer or multimer model with strictly loaded weights.

    Notes:
        Source-specific conversion rules live in ``ofoldx.models.alphafold2.converters``.
    """
    source = source.lower()
    if source == "deepmind":
        model = deepmind.convert_deepmind_alphafold2_checkpoint(
            checkpoint_path,
            model_name=model_name,
            msa_config=msa_config,
        )
    elif source == "openfold":
        if model_name is not None:
            fail("value_invalid", RequestRef("model_name", model_name))
        model = _convert_openfold_checkpoint(checkpoint_path, msa_config=msa_config)
    else:
        fail("value_invalid", RequestRef("source", source))
    if casp14:
        if isinstance(model, AlphaFold2MultimerModel):
            fail("value_invalid", RequestRef("casp14", "multimer model"))
        model.config.num_ensembles = 8
    return model


def convert_alphafold2_initial_guess_model(
    checkpoint_path: str | PathLike[str],
) -> AlphaFold2InitialGuessModel:
    r"""
    Strict-load the released ``model_1_ptm`` weights into the initial-guess graph.

    The target module has the ordinary pTM parameter topology. Its distinct
    Config, Input, Processor, and Pipeline encode the first-recycle coordinate
    state and target--binder template-pair equation without adding a mode to
    [`AlphaFold2Model`][].

    Args:
        checkpoint_path: Official DeepMind NPZ, params directory, or parameter tar.

    Returns:
        The initial-guess model with strictly loaded weights.
    """
    source_model = deepmind.convert_deepmind_alphafold2_checkpoint(
        checkpoint_path,
        model_name="model_1_ptm",
    )
    with torch.device("meta"):
        model = AlphaFold2InitialGuessModel(AlphaFold2InitialGuessConfig())
    model.load_state_dict(source_model.state_dict(), strict=True, assign=True)
    return model


def translate_alphafold2_state(
    model: AlphaFold2Model | AlphaFold2InitialGuessModel | AlphaFold2MultimerModel,
    reference_state: Mapping[str, Tensor],
) -> dict[str, Tensor]:
    r"""
    Translate a DeepMind Haiku or OpenFold parameter mapping into a native AlphaFold 2 state dict.

    Args:
        model: Target AlphaFold 2 model instance defining monomer vs. multimer layout.
        reference_state: Source parameter mapping (official Haiku ``scope//name`` or OpenFold PyTorch keys).

    Returns:
        Native state dict matching ``model``.
    """
    if isinstance(model, AlphaFold2MultimerModel):
        return deepmind.convert_official_multimer_state_dict(reference_state)
    if not reference_state or any("//" in key for key in reference_state):
        return deepmind.convert_official_alphafold2_state_dict(reference_state)
    return openfold.convert_openfold_alphafold2_state_dict(reference_state)


def alphafold2_own_parameter_storage(
    model: AlphaFold2Model | AlphaFold2InitialGuessModel | AlphaFold2MultimerModel,
) -> None:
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
    converted = translate_alphafold2_state(model, state)
    model.load_state_dict(converted, strict=True, assign=True)
    return model


def main(argv: Sequence[str] | None = None) -> None:
    r"""Run AlphaFold 2 checkpoint conversion from the command line."""
    config = AlphaFold2ConvertConfig()
    config.parse(args=argv)
    if not config.checkpoint_path or not config.output_dir:
        raise ValueError("Both checkpoint_path and output_dir are required")
    if config.source not in {"deepmind", "openfold"}:
        raise ValueError(f"Unsupported source {config.source!r}; expected 'deepmind' or 'openfold'")
    if sum((config.casp14, config.casp14_five_model, config.initial_guess)) > 1:
        raise ValueError("Only one of casp14, casp14_five_model, or initial_guess may be enabled")
    if config.initial_guess:
        if config.source != "deepmind":
            raise ValueError("initial_guess requires source='deepmind'")
        if config.model_name is not None:
            raise ValueError("model_name is not valid with initial_guess")
        convert_alphafold2_initial_guess_checkpoint(
            config.checkpoint_path,
            config.output_dir,
            repo_id=config.repo_id,
            push_to_hub=config.push_to_hub,
            token=config.token,
            private=config.private,
        )
        return
    if config.casp14_five_model:
        if config.source != "deepmind":
            raise ValueError("casp14_five_model requires source='deepmind'")
        if config.model_name is not None:
            raise ValueError("model_name is not valid with casp14_five_model")
        convert_alphafold2_casp14_checkpoint(
            config.checkpoint_path,
            config.output_dir,
            repo_id=config.repo_id,
            push_to_hub=config.push_to_hub,
            token=config.token,
            private=config.private,
        )
        return
    convert_alphafold2_checkpoint(
        config.checkpoint_path,
        config.output_dir,
        source=config.source,
        model_name=config.model_name,
        casp14=config.casp14,
        repo_id=config.repo_id,
        push_to_hub=config.push_to_hub,
        token=config.token,
        private=config.private,
    )


if __name__ == "__main__":
    main()
