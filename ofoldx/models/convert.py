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

r"""
Checkpoint tensor transforms, ``ConvertConfig``, and repository saving shared by model converters.

OFoldX sequence features and learned token axes use the 72 canonical classes of ``ofoldx.data.tokenization.TOKENS``.
Weights trained on an upstream vocabulary are regenerated onto that axis at conversion with MultiMolecule's
``convert_word_embeddings``: classes the checkpoint knows are copied, new classes drawn from N(0, 0.02), and
ambiguity codes and unknown tokens are the mean of their member rows. Whole-vector normalizations over raw canonical
feature planes fold their checkpoint normalization and linear projections while preserving the upstream feature moments.

Attributes:
    VOCAB_MAPPING: Per canonical class with members, its member classes (MultiMolecule's protein, RNA and DNA tables
        in canonical spelling).
"""

from __future__ import annotations

import shutil
from argparse import Namespace
from collections.abc import Callable, Iterable, Mapping, Sequence
from importlib.resources import files
from os import PathLike
from pathlib import Path
from typing import cast

import chanfig
import torch
from multimolecule.models.esm2.convert_checkpoint import ORIGINAL_VOCAB_LIST, convert_esm2_encoder_state
from multimolecule.tokenisers.dna.utils import VOCAB_MAPPING as DNA_VOCAB_MAPPING
from multimolecule.tokenisers.protein.utils import VOCAB_MAPPING as PROTEIN_VOCAB_MAPPING
from multimolecule.tokenisers.rna.utils import VOCAB_MAPPING as RNA_VOCAB_MAPPING
from multimolecule.tokenisers.utils import convert_word_embeddings
from torch import Tensor

from ..data.tokenization import TOKEN_INDEX, TOKENS
from ..errors import SourceRef, fail
from ..hub import repository_staging, upload_repository
from ..pipelines import Pipeline

VOCAB_MAPPING: Mapping[str, tuple[str, ...]] = {
    **{token: tuple(members) for token, members in PROTEIN_VOCAB_MAPPING.items()},
    **{
        f"{prefix}{token}": tuple(f"{prefix}{member}" for member in members)
        for prefix, table in (("RNA_", RNA_VOCAB_MAPPING), ("DNA_", DNA_VOCAB_MAPPING))
        for token, members in table.items()
        if f"{prefix}{token}" in TOKEN_INDEX
    },
}


#: ESM-2 residue classes in canonical spelling. Classes outside the source alphabet share the unknown residue.
ESM2_VOCABULARY = tuple("<null>" if token == "<null_1>" else token for token in ORIGINAL_VOCAB_LIST)
ESM2_ALIASES = {token: "X" for token in TOKENS if token not in ESM2_VOCABULARY}


class ConvertConfig(chanfig.Config):
    r"""Base configuration for converting upstream checkpoints into OFoldX model repositories."""

    checkpoint_path: str = ""
    output_dir: str = ""
    push_to_hub: bool = False
    repo_id: str | None = None
    token: str | None = None
    private: bool = False


def canonical_word_embeddings(
    *embeddings: Tensor,
    vocabulary: Sequence[str | None],
    aliases: Mapping[str, str] | None = None,
    dim: int = 0,
) -> tuple[Tensor, ...]:
    r"""
    Regenerate checkpoint tensors indexed by ``vocabulary`` along ``dim`` onto the 72 canonical classes.

    ``vocabulary`` names each checkpoint row in canonical spelling. Rows marked None are omitted. Named rows are
    copied, new classes are drawn from N(0, 0.02) (biases zero), and ambiguity codes and unknown tokens are the mean
    of their member rows (MultiMolecule ``convert_word_embeddings``, seed 1016). Each alias copies the row of its
    mapped canonical token. Dtypes are kept.
    """
    moved = [embedding.movedim(dim, 0) for embedding in embeddings]
    converted = convert_word_embeddings(
        *moved, old_vocab=cast(list[str], list(vocabulary)), new_vocab=list(TOKENS), vocab_mapping=VOCAB_MAPPING
    )
    result = tuple(
        new.to(old.dtype).movedim(0, dim).contiguous() for new, old in zip(converted, embeddings, strict=True)
    )
    if aliases is not None:
        for tensor in result:
            for alias, token in aliases.items():
                tensor.select(dim, TOKEN_INDEX[alias]).copy_(tensor.select(dim, TOKEN_INDEX[token]))
    return result


def source_vocabulary_projection(
    source_index: Mapping[str, int],
    aliases: Mapping[str, str] | None = None,
) -> Tensor:
    r"""Express each canonical category as coefficients on a checkpoint's vocabulary."""
    mapping = torch.zeros(len(source_index), len(TOKENS))
    for column, token in enumerate(TOKENS):
        if aliases is not None:
            token = aliases.get(token, token)
        members = (token,) if token in source_index else VOCAB_MAPPING.get(token, ())
        if members and all(member in source_index for member in members):
            mapping[[source_index[member] for member in members], column] = 1 / len(members)
    return mapping


def canonicalize_feature_projections(
    state: dict[str, Tensor],
    *,
    normalization: str,
    projections: tuple[str, ...],
    target: str,
    feature_transform: Tensor,
) -> None:
    r"""
    Fold a checkpoint's feature transform, LayerNorm and subsequent linear projections into canonical state.

    The feature transform maps a canonical suffix into the checkpoint's feature basis. The prefix is the
    identity. The converted state stores the suffix's normalization moments on canonical axes. The new
    projection emits the original linear outputs concatenated in the supplied order.
    """
    norm_key = normalization + "weight"
    norm_bias_key = normalization + "bias"
    weight_keys = tuple(prefix + "weight" for prefix in projections)
    bias_keys = tuple(prefix + "bias" for prefix in projections)
    scale = state[norm_key]
    weights = tuple(state[key] for key in weight_keys)
    norm_bias = state.get(norm_bias_key)
    biases = tuple(state.get(key) for key in bias_keys)
    ref = SourceRef("checkpoint", 0, item=norm_key)
    if not weights:
        fail("checkpoint_invalid", ref, reason="at least one projection is required")
    if feature_transform.ndim != 2 or not all(feature_transform.shape):
        fail("checkpoint_invalid", ref, reason="the feature transform must have nonempty source and canonical axes")
    old_feature_size = feature_transform.shape[0]
    width = scale.numel()
    if scale.ndim != 1 or width < old_feature_size or any(w.ndim != 2 or w.shape[-1] != width for w in weights):
        fail(
            "checkpoint_invalid",
            ref,
            reason="conditioner normalization and projection widths do not match the feature transform",
        )
    if norm_bias is not None and norm_bias.shape != scale.shape:
        fail("checkpoint_invalid", ref, reason="conditioner normalization bias must match its weight")
    if any(bias is not None and bias.shape != (weight.shape[0],) for weight, bias in zip(weights, biases, strict=True)):
        fail("checkpoint_invalid", ref, reason="conditioner projection biases must match their output widths")
    identity_size = width - old_feature_size

    transform = feature_transform.to(device="cpu", dtype=torch.float64)
    ones = transform.new_ones(old_feature_size)
    origin = torch.linalg.lstsq(transform, ones, driver="gelsd").solution
    if not torch.allclose(transform @ origin, ones, rtol=1e-10, atol=1e-10):
        fail("checkpoint_invalid", ref, reason="the feature transform cannot represent a common normalization mean")

    first = weights[0]
    calculation_weight = torch.cat(tuple(weight.to(transform) for weight in weights), dim=0)
    scaled_weight = calculation_weight * scale.to(calculation_weight)
    canonical_weight = torch.cat(
        (scaled_weight[:, :identity_size], scaled_weight[:, identity_size:] @ transform), dim=-1
    )
    moment_dtype = torch.float64 if first.dtype == torch.float64 else torch.float32
    # Keep the fused projection in FP32 when the checkpoint stored BF16/FP16 tensors.
    # Upstream loads those tensors into FP32 Parameters before LN+Linear; writing the
    # fold back with `.to(first)` would requantize and diverge from that compute.
    weight_dtype = torch.float32 if first.dtype in (torch.float16, torch.bfloat16) else first.dtype
    converted = {
        target + "feature_sum": transform.sum(dim=0).to(device=first.device, dtype=moment_dtype),
        target + "feature_gram": (transform.T @ transform).to(device=first.device, dtype=moment_dtype),
        target + "feature_origin": origin.to(device=first.device, dtype=moment_dtype),
        target + "normalization_width": torch.tensor(width, dtype=torch.int64, device=first.device),
        target + "weight": canonical_weight.to(device=first.device, dtype=weight_dtype),
    }
    if norm_bias is not None or any(bias is not None for bias in biases):
        bias = torch.cat(
            tuple(
                calculation_weight.new_zeros(weight.shape[0]) if bias is None else bias.to(calculation_weight)
                for weight, bias in zip(weights, biases, strict=True)
            ),
            dim=0,
        )
        if norm_bias is not None:
            bias = bias + calculation_weight @ norm_bias.to(calculation_weight)
        converted[target + "bias"] = bias.to(device=first.device, dtype=weight_dtype)

    for key in (norm_key, norm_bias_key, *weight_keys, *bias_keys):
        state.pop(key, None)
    state.update(converted)


def translate_target_state(
    model: torch.nn.Module,
    reference_state: Mapping[str, Tensor],
    key_fn: Callable[[str], str | tuple[str, ...]],
    lookup: Callable[[Mapping[str, Tensor], str | tuple[str, ...]], Tensor | tuple[Tensor, ...]],
    transform: Callable[[str, Tensor | tuple[Tensor, ...]], Tensor],
    *,
    expected_state: Iterable[str] | None = None,
) -> dict[str, Tensor]:
    r"""Translate target keys, using registration order unless an intermediate state is specified."""
    model_keys = model.state_dict() if expected_state is None else expected_state
    translated = {}
    for model_key in model_keys:
        reference_key = key_fn(model_key)
        reference_value = lookup(reference_state, reference_key)
        translated[model_key] = transform(model_key, reference_value)
    return translated


def load_esm2_encoder_state(
    checkpoint_path: str | PathLike[str],
    *,
    prefix: str = "esm_encoder.",
) -> dict[str, Tensor]:
    r"""Load a fair-esm ESM-2 companion into the canonical vocabulary under the target encoder prefix."""
    with torch.serialization.safe_globals([Namespace]):
        checkpoint = torch.load(Path(checkpoint_path).expanduser(), map_location="cpu", weights_only=True)
    state = checkpoint.get("model") if isinstance(checkpoint, Mapping) else None
    if not isinstance(state, Mapping):
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="model"))
    tensors: dict[str, Tensor] = {}
    for source_key, value in state.items():
        if not torch.is_tensor(value):
            continue
        key = source_key.removeprefix("module.")
        if key in tensors:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=key))
        tensors[key] = value

    try:
        encoder = convert_esm2_encoder_state(tensors, vocabulary=TOKENS, aliases=ESM2_ALIASES)
    except (KeyError, ValueError) as error:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=str(error)))
    return {prefix + key: value for key, value in encoder.items()}


def save_repository(
    pipeline: Pipeline,
    output: ConvertConfig | str | PathLike[str],
    *,
    family: str | None = None,
    license_files: Iterable[str | PathLike[str]] = (),
    repo_id: str | None = None,
    push_to_hub: bool | None = None,
    token: str | None = None,
    private: bool = False,
) -> None:
    r"""
    Save a converted pipeline repository with its family model card and license files.

    Args:
        pipeline: Concrete model or composite workflow to save.
        output: A ``ConvertConfig`` or local destination repository directory.
        family: Optional ``ofoldx.models.<family>`` package name for locating ``README.md``.
            Inferred from ``type(pipeline).__module__`` when defined under ``ofoldx.models.<family>``.
        license_files: Optional additional upstream license or notice files copied under ``licenses/``.
        repo_id: Optional destination Hub model repository. ``None`` saves locally.
        push_to_hub: Override the configuration's upload flag. With a directory, a supplied ``repo_id``
            requests upload unless explicitly disabled.
        token: Optional Hub token used only for an explicitly requested upload.
        private: Whether a newly created destination Hub repository is private.
    """
    if isinstance(output, ConvertConfig):
        if not output.output_dir:
            raise ValueError("ConvertConfig.output_dir must be non-empty")
        directory: str | PathLike[str] = output.output_dir
        repo_id = output.repo_id if repo_id is None else repo_id
        token = output.token if token is None else token
        private = output.private or private
        if push_to_hub is None:
            push_to_hub = output.push_to_hub
    else:
        directory = output
        if push_to_hub is None:
            push_to_hub = repo_id is not None

    if push_to_hub and repo_id is None:
        raise ValueError("repo_id is required when push_to_hub is True")

    notices = [Path(notice).expanduser().resolve(strict=True) for notice in license_files]
    card = _read_family_card(pipeline, family)
    destination = Path(directory).expanduser().resolve()
    with repository_staging(destination) as staging:
        pipeline.save(staging)
        resource = files("ofoldx").joinpath("licenses")
        for name in ("license.md", "license-faq.md"):
            target = staging / name
            if not (destination / name).exists() and not target.exists():
                target.write_bytes(resource.joinpath(name).read_bytes())
        for source_notice in notices:
            relative = Path("licenses", source_notice.name)
            target = staging / relative
            if not (destination / relative).exists() and not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source_notice, target)
        if card is not None:
            (staging / "README.md").write_bytes(card)
    if push_to_hub and repo_id is not None:
        upload_repository(destination, repo_id, token=token, private=private)


def _read_family_card(pipeline: Pipeline, family: str | None) -> bytes | None:
    if family is not None:
        return files("ofoldx").joinpath("models", family, "README.md").read_bytes()
    parts = type(pipeline).__module__.split(".")
    if len(parts) >= 3 and parts[0] == "ofoldx" and parts[1] == "models":
        candidate = files("ofoldx").joinpath("models", parts[2], "README.md")
        if candidate.is_file():
            return candidate.read_bytes()
    return None
