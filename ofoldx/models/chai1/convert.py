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

r"""Checkpoint conversion for Chai-1."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import cast

import torch
from multimolecule.models.esm2.convert_checkpoint import convert_esm2_encoder_state
from torch import Tensor

from ...data.tokenization import AMINO_ACID_ONE_TO_THREE, TOKEN_INDEX, TOKENS
from ...errors import SourceRef, fail
from ..convert import ESM2_ALIASES, ConvertConfig, canonical_word_embeddings, save_repository
from ..layout import DENSE_ATOM_SLOTS
from .config import (
    CHAI1_PLDDT_ATOM_TYPE_COUNT,
    MSA_INPUT_OTHER_DIM,
    TOKEN_INPUT_OTHER_DIM,
    Chai1Config,
    Chai1EsmConfig,
)
from .model import (
    CHAI1_PLDDT_ATOM_NAMES,
    CHAI1_PLDDT_ATOM_ROWS,
    CHAI1_PLDDT_DEFAULT_ATOM_ROW,
    Chai1Model,
)
from .pipeline import Chai1Pipeline
from .processor import Chai1Processor

#: Released Chai-1 checkpoint files in deterministic component order.
CHAI1_CHECKPOINT_FILES = (
    "feature_embedding.pt",
    "token_embedder.pt",
    "trunk.pt",
    "diffusion_module.pt",
    "confidence_head.pt",
    "bond_loss_input_proj.pt",
)

#: Released Chai-1 token order in canonical spelling: the 20 standard amino acids, ``X``, the five RNA
#: classes (including ``RNA_X``), the five DNA classes (including ``DNA_X``), the alignment gap, and the
#: non-existent/padding class ``:`` represented by the canonical ``<pad>`` class.
_SOURCE_TOKENS: tuple[str, ...] = (
    *"ARNDCQEGHILKMFPSTWYVX",
    *(f"RNA_{x}" for x in "ACGUX"),
    *(f"DNA_{x}" for x in "ACGTX"),
    "-",
    "<pad>",
)
#: Aliases used for canonical classes absent from the released vocabulary.
_SOURCE_ALIASES: dict[str, str] = {"OTHER": "X"}

#: Per-residue pLDDT atom-row order in the released Chai-1 confidence head.
_RELEASED_PLDDT_ATOM_ORDER: dict[str, tuple[str, ...]] = {
    "protein": (
        "N",
        "CA",
        "C",
        "CB",
        "O",
        "CG",
        "CG1",
        "CG2",
        "OG",
        "OG1",
        "SG",
        "CD",
        "CD1",
        "CD2",
        "ND1",
        "ND2",
        "OD1",
        "OD2",
        "SD",
        "CE",
        "CE1",
        "CE2",
        "CE3",
        "NE",
        "NE1",
        "NE2",
        "OE1",
        "OE2",
        "CH2",
        "NH1",
        "NH2",
        "OH",
        "CZ",
        "CZ2",
        "CZ3",
        "NZ",
        "OXT",
    ),
    "A": (
        "O4'",
        "C1'",
        "C2'",
        "OP1",
        "P",
        "OP2",
        "O5'",
        "C5'",
        "C4'",
        "C3'",
        "O3'",
        "O2'",
        "N1",
        "C2",
        "N3",
        "C4",
        "C5",
        "C6",
        "N6",
        "N7",
        "C8",
        "N9",
    ),
    "C": (
        "O4'",
        "C1'",
        "C2'",
        "OP1",
        "P",
        "OP2",
        "O5'",
        "C5'",
        "C4'",
        "C3'",
        "O3'",
        "O2'",
        "N1",
        "C2",
        "O2",
        "N3",
        "C4",
        "N4",
        "C5",
        "C6",
    ),
    "G": (
        "O4'",
        "C1'",
        "C2'",
        "OP1",
        "P",
        "OP2",
        "O5'",
        "C5'",
        "C4'",
        "C3'",
        "O3'",
        "O2'",
        "N1",
        "C2",
        "N2",
        "N3",
        "C4",
        "C5",
        "C6",
        "O6",
        "N7",
        "C8",
        "N9",
    ),
    "U": (
        "O4'",
        "C1'",
        "C2'",
        "OP1",
        "P",
        "OP2",
        "O5'",
        "C5'",
        "C4'",
        "C3'",
        "O3'",
        "O2'",
        "N1",
        "C2",
        "O2",
        "N3",
        "C4",
        "O4",
        "C5",
        "C6",
    ),
    "DA": (
        "O4'",
        "C1'",
        "C2'",
        "OP1",
        "P",
        "OP2",
        "O5'",
        "C5'",
        "C4'",
        "C3'",
        "O3'",
        "N9",
        "C4",
        "N3",
        "C2",
        "N1",
        "C6",
        "C5",
        "N7",
        "C8",
        "N6",
    ),
    "DC": (
        "O4'",
        "C1'",
        "C2'",
        "OP1",
        "P",
        "OP2",
        "O5'",
        "C5'",
        "C4'",
        "C3'",
        "O3'",
        "N1",
        "C2",
        "O2",
        "N3",
        "C4",
        "N4",
        "C5",
        "C6",
    ),
    "DG": (
        "O4'",
        "C1'",
        "C2'",
        "OP1",
        "P",
        "OP2",
        "O5'",
        "C5'",
        "C4'",
        "C3'",
        "O3'",
        "N9",
        "C4",
        "N3",
        "C2",
        "N1",
        "C6",
        "C5",
        "N7",
        "C8",
        "N2",
        "O6",
    ),
    "DT": (
        "O4'",
        "C1'",
        "C2'",
        "OP1",
        "P",
        "OP2",
        "O5'",
        "C5'",
        "C4'",
        "C3'",
        "O3'",
        "N1",
        "C2",
        "O2",
        "N3",
        "C4",
        "O4",
        "C5",
        "C7",
        "C6",
    ),
}

if len(_RELEASED_PLDDT_ATOM_ORDER["protein"]) != CHAI1_PLDDT_ATOM_TYPE_COUNT:
    raise ValueError("protein pLDDT atom-row table does not match CHAI1_PLDDT_ATOM_TYPE_COUNT")


_STATE_KEYS = ("state_dict", "model", "model_state_dict")
_COMPONENT_ROOTS = {
    "feature_embedding": frozenset({"feature_embeddings", "input_projs"}),
    "token_embedder": frozenset(
        {
            "token_single_input_emb",
            "token_single_proj_in_trunk",
            "token_single_proj_in_structure",
            "token_pair_proj_in_trunk",
            "token_single_to_token_pair_outer_sum_proj",
        }
    ),
    "trunk": frozenset(
        {
            "template_embedder",
            "msa_module",
            "pairformer_stack",
            "token_single_recycle_proj",
            "token_pair_recycle_proj",
        }
    ),
    "diffusion_module": frozenset(
        {
            "atom_attention_decoder",
            "atom_attention_encoder",
            "diffusion_conditioning",
            "diffusion_transformer",
            "post_atom_cond_layernorm",
            "post_attn_layernorm",
            "structure_cond_to_token_structure_proj",
        }
    ),
    "confidence_head": frozenset(
        {
            "atom_distance_bins_projection",
            "atom_distance_v_bins",
            "blocks",
            "pae_projection",
            "pde_projection",
            "plddt_projection",
            "single_to_pair_proj",
        }
    ),
    "bond_loss_input_proj": frozenset({"weight"}),
}
_COMPONENTS = tuple(name.removesuffix(".pt") for name in CHAI1_CHECKPOINT_FILES)

#: Source-only deterministic constants validated against the converted architecture.
_IGNORED_CONSTANTS = frozenset(
    {
        "feature_embeddings.TOKEN_PAIR.TokenDistanceRestraint.radii",
        "feature_embeddings.TOKEN_PAIR.TokenPairPocketRestraint.radii",
        "feature_embeddings.TEMPLATES.TemplateResType.offsets",
        "atom_distance_v_bins",
    }
)

_Instruction = tuple[str, Callable[[Tensor], Tensor] | None]
_TRANSFORM = Callable[[Tensor], Tensor]


class Chai1ConvertConfig(ConvertConfig):
    r"""CLI configuration for converting a Chai-1 checkpoint directory into an OFoldX repository."""

    esm_checkpoint_path: str | None = None


def convert_chai1_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    config: Chai1Config | None = None,
    esm_checkpoint_path: str | PathLike[str] | None = None,
    repo_id: str | None = None,
    push_to_hub: bool | None = None,
    token: str | None = None,
    private: bool = False,
) -> None:
    r"""
    Convert a released Chai-1 checkpoint directory and write an OFoldX repository.

    Args:
        checkpoint_path: Directory containing the six released Chai-1 component checkpoints.
        output_dir: Path to the local output repository.
        config: Optional architecture override.
        esm_checkpoint_path: Released ESM-2 TorchScript companion for automatic protein embeddings.
        repo_id: Optional Hub repository to upload after writing locally.
        push_to_hub: Whether to upload to ``repo_id``. Defaults to uploading whenever ``repo_id`` is given.
        token: Optional Hugging Face token.
        private: Whether a newly created Hub repository is private.
    """
    model = convert_chai1_model(checkpoint_path, config=config, esm_checkpoint_path=esm_checkpoint_path)
    pipeline = Chai1Pipeline(
        model=model,
        processor=Chai1Processor.from_model(model),
    )
    save_repository(
        pipeline,
        output_dir,
        repo_id=repo_id,
        push_to_hub=push_to_hub,
        token=token,
        private=private,
    )


def convert_chai1_model(
    checkpoint_path: str | PathLike[str],
    *,
    config: Chai1Config | None = None,
    esm_checkpoint_path: str | PathLike[str] | None = None,
) -> Chai1Model:
    r"""
    Convert a released Chai-1 checkpoint directory and return the loaded model.

    Args:
        checkpoint_path: Directory containing the six released Chai-1 component checkpoints.
        config: Optional architecture override.
        esm_checkpoint_path: Released ESM-2 TorchScript companion for automatic protein embeddings.

    Returns:
        The model with strictly validated weights in evaluation mode.
    """
    reference_state = load_chai1_reference_state(checkpoint_path)
    resolved_config = Chai1Config() if config is None else config
    if esm_checkpoint_path is not None:
        if resolved_config.esm is None:
            resolved_config = resolved_config.copy()
            resolved_config.esm = Chai1EsmConfig()
        esm_state = convert_esm2_encoder_state(
            _load_component_state(Path(esm_checkpoint_path)), vocabulary=TOKENS, aliases=ESM2_ALIASES
        )
        reference_state.update({f"esm_encoder.{key}": value for key, value in esm_state.items()})
    with torch.device("meta"):
        model = Chai1Model(resolved_config)
    translated = translate_chai1_state(model, reference_state)
    model.load_state_dict(translated, strict=True, assign=True)
    model.rebuild_deterministic_buffers()
    if any(parameter.is_meta for parameter in model.parameters()) or any(buffer.is_meta for buffer in model.buffers()):
        fail(
            "checkpoint_invalid",
            SourceRef("checkpoint", 0, item="state_dict"),
            reason="converted model contains tensors on the meta device",
        )
    model.eval()
    return model


def translate_chai1_state(
    model: torch.nn.Module,
    reference_state: Mapping[str, Tensor],
) -> dict[str, Tensor]:
    r"""
    Translate released Chai-1 component tensors and check that every source tensor participates.

    Released Chai-1 checkpoints store the six network components in separate TorchScript archives
    whose state-dictionary keys omit the component name. Tensors are routed from the released
    component-local names onto the canonical OFoldX module tree, accepting source keys with or
    without component prefixes and ``module.`` or ``chai.`` wrappers. Fused projections are split
    into their canonical shared-module parameters and shared projections are expanded onto both
    triangle directions. Token-dependent tensors are regenerated from the released 33-class
    vocabulary onto the ``len(TOKENS)`` canonical classes: the token input projection's profile
    and residue-type blocks, the MSA one-hot block, and the template residue-type embedding table.
    The atom input projection is resized onto the configured atom-name and element vocabularies,
    preserving the released mask class at the final target column and rejecting truncation;
    the pLDDT projection rows are permuted from the per-residue released slot order into canonical
    row order, validated against ``plddt_bins``, and zero-padded to the configured
    ``num_plddt_atom_types``. Preparation obtains canonical pLDDT atom-row indices from the
    model-local canonical pLDDT row layout.
    The ``bond_loss_input_proj`` weight projects explicit inter-component covalent token bonds
    into both trunk and structure token-pair initial representations.

    Args:
        model: Model whose parameter names and shapes define the target state.
        reference_state: Flat tensor mapping from the released component checkpoints.

    Raises:
        InvalidRequestError: ``checkpoint_invalid`` for any missing, duplicate, or unexpected key,
            or for an incompatible token-dependent tensor shape.
    """
    target_state = model.state_dict()
    target_keys = tuple(target_state)
    target = set(target_keys)
    entries: list[tuple[str, str, Tensor]] = []
    seen_bare: set[str] = set()
    for source_key, value in reference_state.items():
        if not isinstance(source_key, str) or not isinstance(value, Tensor):
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=str(source_key)))
        key = _strip_wrappers(source_key)
        for component in _COMPONENTS:
            prefix = component + "."
            if key.startswith(prefix):
                key = key[len(prefix) :]
                break
        if key in seen_bare:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key), reason="duplicate key")
        seen_bare.add(key)
        entries.append((source_key, key, value))
    out_scalers = {bare[: -len(".out_scalers")]: value for _, bare, value in entries if bare.endswith(".out_scalers")}

    translated: dict[str, Tensor] = {}
    for source_key, bare, value in entries:
        if bare.startswith("esm_encoder."):
            if bare not in target or value.shape != target_state[bare].shape:
                fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
            translated[bare] = value
            continue
        if bare in _IGNORED_CONSTANTS:
            _validate_ignored_constant(bare, value, source_key, model=model)
            continue
        component_owner = _source_component(source_key, bare)
        if bare == "weight" and tuple(value.shape) == (512, 1):
            if component_owner != "bond_loss_input_proj":
                fail(
                    "checkpoint_invalid",
                    SourceRef("checkpoint", 0, item=source_key),
                    reason="unexpected scalar bond-loss projection tensor",
                )
            bond_target = "input_embeddings.atom_encoder.token_embedding.token_bond_projection.weight"
            if bond_target not in target or value.shape != target_state[bond_target].shape:
                fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
            translated[bond_target] = value
            continue
        try:
            instructions = _translate_source_key(bare, value, target_state, out_scalers)
        except Exception as error:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key), reason=str(error))
        if instructions is None:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
        for target_key, transform in instructions:
            if target_key not in target:
                fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
            try:
                converted = value if transform is None else transform(value)
                if target_key == "input_embeddings.atom_conditioner.atom_projection.weight":
                    config = getattr(model, "config", None)
                    if config is None:
                        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
                    atom_features = config.atom_features
                    converted = _convert_atom_input_projection(
                        converted,
                        source_key=source_key,
                        target_name_vocab=int(atom_features.atom_name_classes),
                        target_element_vocab=int(atom_features.element_vocab_size),
                    )
                else:
                    token_transform = _TOKEN_TENSOR_TRANSFORMS.get(target_key)
                    if token_transform is not None:
                        converted = token_transform(converted, source_key=source_key)
                    elif target_key == "confidence_head.plddt_projection.weight":
                        config = getattr(model, "config", None)
                        if config is None:
                            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
                        converted = _convert_plddt_projection(
                            converted,
                            source_key=source_key,
                            target_atom_types=int(config.confidence.num_plddt_atom_types),
                            target_bins=int(config.confidence.num_plddt_bins),
                        )
            except Exception as error:
                fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key), reason=str(error))
            if target_key in translated:
                fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=target_key))
            if tuple(converted.shape) != tuple(target_state[target_key].shape):
                fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
            # Split and duplicated projections become independently saved parameters.
            translated[target_key] = converted.clone() if len(instructions) > 1 else converted

    missing = sorted(target.difference(translated))
    if missing:
        fail(
            "checkpoint_invalid",
            *(SourceRef("checkpoint", 0, item=key) for key in missing[:20]),
            missing=len(missing),
        )
    return {key: translated[key] for key in target_keys if key in translated}


def load_chai1_reference_state(checkpoint_path: str | PathLike[str]) -> dict[str, Tensor]:
    r"""Load the six released Chai-1 component archives into one validated flat tensor mapping."""
    root = Path(checkpoint_path).expanduser()
    if not root.is_dir():
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="checkpoint_path"))
    reference_state: dict[str, Tensor] = {}
    for filename in CHAI1_CHECKPOINT_FILES:
        path = root / filename
        if not path.is_file():
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=filename))
        component = filename.removesuffix(".pt")
        state = _load_component_state(path)
        if not state:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=filename))
        for source_key, value in state.items():
            bare = source_key.removeprefix(component + ".")
            root_name = bare.split(".", 1)[0]
            if root_name not in _COMPONENT_ROOTS[component]:
                fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
            if source_key in reference_state:
                fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
            reference_state[source_key] = value
    if not reference_state:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="state_dict"))
    return reference_state


def _build_plddt_row_permutation() -> tuple[tuple[int, ...], tuple[int, ...]]:
    r"""Map the released pLDDT rows to canonical rows and validate the canonical table."""
    protein_order = _RELEASED_PLDDT_ATOM_ORDER["protein"]
    source_to_canonical = [CHAI1_PLDDT_ATOM_NAMES.index(name) for name in protein_order]
    if len(set(source_to_canonical)) != CHAI1_PLDDT_ATOM_TYPE_COUNT:
        raise ValueError("released protein pLDDT row order does not cover canonical pLDDT rows")
    token_by_component: dict[str, str] = {component: token for token, component in AMINO_ACID_ONE_TO_THREE.items()}
    for token in TOKENS:
        if token.startswith("RNA_"):
            base = token.removeprefix("RNA_")
            if base in "ACGU":
                token_by_component[base] = token
        elif token.startswith("DNA_"):
            base = token.removeprefix("DNA_")
            if base in "ACGT":
                token_by_component["D" + base] = token
    for component, order in _RELEASED_PLDDT_ATOM_ORDER.items():
        if component == "protein":
            continue
        token = token_by_component[component]
        dense = DENSE_ATOM_SLOTS[component]
        row_by_name = dict(dense)
        for source_row, name in enumerate(order):
            slot = row_by_name.get(name)
            if slot is None:
                continue
            canonical_row = CHAI1_PLDDT_ATOM_ROWS[TOKEN_INDEX[token]][slot]
            if canonical_row != source_to_canonical[source_row]:
                raise ValueError(
                    f"released pLDDT row {source_row} for {component} {name} disagrees with canonical layout"
                )
    canonical_to_source = tuple(
        source_to_canonical.index(canonical_row) for canonical_row in range(CHAI1_PLDDT_ATOM_TYPE_COUNT)
    )
    if canonical_to_source[CHAI1_PLDDT_DEFAULT_ATOM_ROW] != 0:
        raise ValueError("canonical pLDDT default row must map to released source row zero")
    return canonical_to_source, tuple(source_to_canonical)


#: Canonical-to-source and source-to-canonical row permutations for the released pLDDT table.
_PLDDT_CANONICAL_TO_SOURCE, _PLDDT_SOURCE_TO_CANONICAL = _build_plddt_row_permutation()


def _source_component(source_key: str, bare: str) -> str | None:
    r"""Return the released component owning a source key, if identifiable."""
    for component in _COMPONENTS:
        if source_key.startswith(component + "."):
            return component
    root = bare.split(".", 1)[0]
    for component, roots in _COMPONENT_ROOTS.items():
        if root in roots:
            return component
    return None


def _validate_ignored_constant(bare: str, value: Tensor, source_key: str, *, model: object | None = None) -> None:
    r"""Validate a deterministic source constant rebuilt from the model configuration."""
    config = None if model is None else getattr(model, "config", None)
    if config is None:
        fail(
            "checkpoint_invalid",
            SourceRef("checkpoint", 0, item=source_key),
            reason="deterministic source constant requires model configuration",
        )
    expected: Tensor | None = None
    if bare.endswith(".radii"):
        if bare.endswith("TokenDistanceRestraint.radii"):
            low = float(config.token_distance_restraint_min)
            high = float(config.token_distance_restraint_max)
        else:
            low = float(config.pocket_restraint_min)
            high = float(config.pocket_restraint_max)
        count = int(config.restraint_radii)
        comparison_dtype = torch.promote_types(value.dtype, torch.float32)
        expected = torch.linspace(low, high, count, dtype=comparison_dtype)[None]
        valid = tuple(value.shape) == tuple(expected.shape)
    elif bare.endswith(".offsets"):
        expected = torch.zeros(1, dtype=value.dtype)
        valid = tuple(value.shape) == (1,)
    else:
        bins = int(config.confidence.num_atom_distance_bins)
        comparison_dtype = torch.promote_types(value.dtype, torch.float32)
        expected = torch.linspace(
            float(config.confidence.distance_bin_start),
            float(config.confidence.distance_bin_end),
            max(bins - 1, 1),
            dtype=comparison_dtype,
        )
        valid = bins > 1 and tuple(value.shape) == tuple(expected.shape)
    if not valid:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
    if expected is not None and not torch.allclose(
        value.to(device=expected.device, dtype=expected.dtype),
        expected,
        rtol=1e-6,
        atol=1e-6,
    ):
        fail(
            "checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key), reason="deterministic constant mismatch"
        )


def _translate_source_key(
    bare: str,
    value: Tensor,
    target_state: Mapping[str, Tensor],
    out_scalers: Mapping[str, Tensor],
) -> list[_Instruction] | None:
    r"""Translate one released component key into canonical target instructions."""
    if bare in _FLAT_KEYS:
        return [_FLAT_KEYS[bare]]
    if bare.startswith("input_projs."):
        return _map_projection_key(bare[len("input_projs.") :])
    if bare.startswith("token_single_input_emb.atom_encoder."):
        return _map_atom_transformer_key(
            "input_embeddings.atom_encoder.local_atom_encoder",
            bare[len("token_single_input_emb.atom_encoder.") :],
            blocked_bias_prefix="input_embeddings.atom_pair_bias_projection",
        )
    if bare.startswith("template_embedder.pairformer.blocks."):
        return _map_indexed_block(
            bare,
            "template_embedder.pairformer.blocks.",
            "template_embedder.blocks.",
            target_state,
            out_scalers,
            confidence=False,
        )
    if bare == "msa_module.linear_s2m.weight":
        return [("msa_trunk.single_projection.weight", None)]
    if bare.startswith("msa_module."):
        return _map_msa_key(bare[len("msa_module.") :], value, target_state, out_scalers)
    if bare.startswith("pairformer_stack.blocks."):
        return _map_indexed_block(
            bare,
            "pairformer_stack.blocks.",
            "pairformer_stack.blocks.",
            target_state,
            out_scalers,
            confidence=False,
        )
    if bare.startswith("diffusion_conditioning."):
        return _map_diffusion_conditioning_key(bare[len("diffusion_conditioning.") :])
    if bare.startswith("diffusion_transformer.blocks."):
        return _map_indexed_diffusion_block(
            bare,
            "diffusion_transformer.blocks.",
            "coordinate_denoiser.transformer.blocks.",
        )
    if bare.startswith("atom_attention_encoder."):
        return _map_atom_transformer_key(
            "coordinate_denoiser.atom_encoder",
            bare[len("atom_attention_encoder.") :],
            diffusion_encoder=True,
        )
    if bare.startswith("atom_attention_decoder."):
        return _map_atom_transformer_key(
            "coordinate_denoiser.atom_decoder",
            bare[len("atom_attention_decoder.") :],
            diffusion_decoder=True,
        )
    if bare.startswith("blocks."):
        return _map_indexed_block(
            bare,
            "blocks.",
            "confidence_pairformer_stack.blocks.",
            target_state,
            out_scalers,
            confidence=True,
        )
    return None


_FLAT_KEYS: dict[str, tuple[str, _TRANSFORM | None]] = {
    "feature_embeddings.TEMPLATES.TemplateResType.embedding.weight": (
        "template_embedder.template_residue_type.embedding.weight",
        None,
    ),
    "token_single_proj_in_trunk.weight": ("input_embeddings.atom_encoder.single_trunk_projection.weight", None),
    "token_single_proj_in_structure.weight": (
        "input_embeddings.atom_encoder.single_structure_projection.weight",
        None,
    ),
    "token_pair_proj_in_trunk.weight": ("input_embeddings.atom_encoder.pair_trunk_projection.weight", None),
    "token_single_to_token_pair_outer_sum_proj.weight": (
        "input_embeddings.atom_encoder.single_to_pair_outer_sum_projection.weight",
        None,
    ),
    "template_embedder.proj_in.0.weight": ("template_embedder.pair_norm.weight", None),
    "template_embedder.proj_in.0.bias": ("template_embedder.pair_norm.bias", None),
    "template_embedder.proj_in.1.weight": ("template_embedder.pair_projection.weight", None),
    "template_embedder.template_layernorm.weight": ("template_embedder.template_norm.weight", None),
    "template_embedder.template_layernorm.bias": ("template_embedder.template_norm.bias", None),
    "template_embedder.proj_out.1.weight": ("template_embedder.output_projection.weight", None),
    "token_single_recycle_proj.0.weight": ("single_recycle_norm.weight", None),
    "token_single_recycle_proj.0.bias": ("single_recycle_norm.bias", None),
    "token_single_recycle_proj.1.weight": ("single_recycle_projection.weight", None),
    "token_pair_recycle_proj.0.weight": ("pair_recycle_norm.weight", None),
    "token_pair_recycle_proj.0.bias": ("pair_recycle_norm.bias", None),
    "token_pair_recycle_proj.1.weight": ("pair_recycle_projection.weight", None),
    "structure_cond_to_token_structure_proj.weight": (
        "coordinate_denoiser.structure_to_token_projection.weight",
        None,
    ),
    "post_attn_layernorm.weight": ("coordinate_denoiser.token_norm.weight", None),
    "post_attn_layernorm.bias": ("coordinate_denoiser.token_norm.bias", None),
    "post_atom_cond_layernorm.weight": ("coordinate_denoiser.atom_conditioning_norm.weight", None),
    "post_atom_cond_layernorm.bias": ("coordinate_denoiser.atom_conditioning_norm.bias", None),
    "single_to_pair_proj.weight": ("confidence_head.single_to_pair_projection.weight", None),
    "atom_distance_bins_projection.weight": ("confidence_head.atom_distance_projection.weight", None),
    "plddt_projection.weight": ("confidence_head.plddt_projection.weight", None),
    "pae_projection.weight": ("confidence_head.pae_projection.weight", None),
    "pde_projection.weight": ("confidence_head.pde_projection.weight", None),
}


def _map_projection_key(suffix: str) -> list[_Instruction] | None:
    names = {
        "ATOM": "input_embeddings.atom_conditioner.atom_projection",
        "ATOM_PAIR": "input_embeddings.atom_pair_encoder.atom_pair_projection",
        "TOKEN": "input_embeddings.atom_encoder.token_embedding.token_projection",
        "TOKEN_PAIR": "input_embeddings.atom_encoder.token_embedding.token_pair_projection",
        "MSA": "msa_trunk.msa_projection",
        "TEMPLATES": "template_embedder.template_projection",
    }
    parts = suffix.split(".")
    if len(parts) == 3 and parts[0] in names and parts[1] == "0" and parts[2] in {"weight", "bias"}:
        return [(f"{names[parts[0]]}.{parts[2]}", None)]
    return None


def _map_indexed_block(
    bare: str,
    source_root: str,
    target_root: str,
    target_state: Mapping[str, Tensor],
    out_scalers: Mapping[str, Tensor],
    *,
    confidence: bool,
) -> list[_Instruction] | None:
    rest = bare[len(source_root) :]
    index, _, suffix = rest.partition(".")
    if not index.isdigit():
        return None
    source_prefix = f"{source_root.rstrip('.')}.{index}"
    target_prefix = f"{target_root.rstrip('.')}.{index}"
    if not any(key.startswith(target_prefix + ".") for key in target_state):
        return None
    return _map_block_key(
        source_prefix,
        target_prefix,
        suffix,
        target_state,
        out_scalers,
        confidence=confidence,
    )


def _map_block_key(
    source_prefix: str,
    target_prefix: str,
    suffix: str,
    target_state: Mapping[str, Tensor],
    out_scalers: Mapping[str, Tensor],
    *,
    confidence: bool,
) -> list[_Instruction] | None:
    if suffix.startswith("triangle_multiplication."):
        return _map_triangle_multiplication_key(
            f"{target_prefix}.triangle_multiplication",
            suffix[len("triangle_multiplication.") :],
        )
    if suffix.startswith("transition_pair."):
        return _map_transition_key(f"{target_prefix}.pair_transition", suffix[len("transition_pair.") :])
    if suffix.startswith("transition_single."):
        return _map_transition_key(f"{target_prefix}.single_transition", suffix[len("transition_single.") :])
    if suffix.startswith("attention_pair_bias."):
        return _map_pair_attention_key(f"{target_prefix}.pair_attention", suffix[len("attention_pair_bias.") :])
    if suffix.startswith("triangle_attention."):
        leaf = suffix[len("triangle_attention.") :]
        if confidence:
            return _map_confidence_triangle_attention_key(f"{target_prefix}.triangle_attention", leaf)
        return _map_triangle_attention_key(
            f"{source_prefix}.triangle_attention",
            f"{target_prefix}.triangle_attention",
            leaf,
            target_state,
            out_scalers,
        )
    return None


def _map_triangle_multiplication_key(target_prefix: str, suffix: str) -> list[_Instruction] | None:
    if suffix in {"layernorm_z_in.weight", "layernorm_z_in.bias"}:
        leaf = suffix.replace("layernorm_z_in", "input_norm")
        return [
            (f"{target_prefix}.outgoing.{leaf}", None),
            (f"{target_prefix}.incoming.{leaf}", None),
        ]
    if suffix == "merged_linear_p.weight":
        return [
            (f"{target_prefix}.outgoing.left_projection.weight", _slice_channels(0)),
            (f"{target_prefix}.outgoing.right_projection.weight", _slice_channels(1)),
            (f"{target_prefix}.incoming.left_projection.weight", _slice_channels(2)),
            (f"{target_prefix}.incoming.right_projection.weight", _slice_channels(3)),
        ]
    if suffix == "merged_linear_g.weight":
        return [
            (f"{target_prefix}.outgoing.left_gate_projection.weight", _slice_channels(0, chunks=5)),
            (f"{target_prefix}.outgoing.right_gate_projection.weight", _slice_channels(1, chunks=5)),
            (f"{target_prefix}.incoming.left_gate_projection.weight", _slice_channels(2, chunks=5)),
            (f"{target_prefix}.incoming.right_gate_projection.weight", _slice_channels(3, chunks=5)),
            (f"{target_prefix}.outgoing.gate_projection.weight", _slice_channels(4, chunks=5)),
            (f"{target_prefix}.incoming.gate_projection.weight", _slice_channels(4, chunks=5)),
        ]
    if suffix == "linear_z_out.weight":
        return [
            (f"{target_prefix}.outgoing.output_projection.weight", None),
            (f"{target_prefix}.incoming.output_projection.weight", None),
        ]
    return None


def _slice_channels(index: int, *, chunks: int = 4) -> _TRANSFORM:
    def transform(source: Tensor) -> Tensor:
        if source.ndim != 2 or source.shape[0] % chunks != 0 or source.shape[0] == 0:
            raise ValueError("fused projection rows are not divisible by channel chunks")
        size = source.shape[0] // chunks
        return source[index * size : (index + 1) * size].contiguous()

    return transform


def _map_triangle_attention_key(
    source_prefix: str,
    target_prefix: str,
    suffix: str,
    target_state: Mapping[str, Tensor],
    out_scalers: Mapping[str, Tensor],
) -> list[_Instruction] | None:
    if suffix == "out_scalers":
        return []
    if suffix == "pair2b.weight":
        heads_key = f"{target_prefix}.starting_node.bias_projection.weight"
        num_attention_heads = target_state[heads_key].shape[0]
        return [
            (f"{target_prefix}.starting_node.bias_projection.weight", _slice_rows(0, num_attention_heads)),
            (
                f"{target_prefix}.ending_node.bias_projection.weight",
                _slice_rows(num_attention_heads, 2 * num_attention_heads),
            ),
        ]
    if suffix in {"pair2qkvg1.weight", "pair2qkvg2.weight"}:
        direction = "starting_node" if suffix.startswith("pair2qkvg1") else "ending_node"
        num_attention_heads = target_state[f"{target_prefix}.{direction}.bias_projection.weight"].shape[0]
        inner = target_state[f"{target_prefix}.{direction}.attention.projection.query_projection.weight"].shape[0]
        head_size = inner // num_attention_heads
        return [
            (
                f"{target_prefix}.{direction}.attention.projection.query_projection.weight",
                _split_qkvg(num_attention_heads, head_size, 0),
            ),
            (
                f"{target_prefix}.{direction}.attention.projection.key_projection.weight",
                _split_qkvg(num_attention_heads, head_size, 1),
            ),
            (
                f"{target_prefix}.{direction}.attention.projection.value_projection.weight",
                _split_qkvg(num_attention_heads, head_size, 2),
            ),
            (
                f"{target_prefix}.{direction}.attention.projection.gate_projection.weight",
                _split_qkvg(num_attention_heads, head_size, 3),
            ),
        ]
    if suffix == "linear_out.weight":
        scalers = out_scalers.get(source_prefix)
        if scalers is None:
            return None
        return [
            (
                f"{target_prefix}.starting_node.attention.projection.output_projection.weight",
                _scale_columns_slice(scalers, 0),
            ),
            (
                f"{target_prefix}.ending_node.attention.projection.output_projection.weight",
                _scale_columns_slice(scalers, 1),
            ),
        ]
    return None


def _split_qkvg(num_attention_heads: int, head_size: int, branch: int) -> _TRANSFORM:
    def transform(source: Tensor) -> Tensor:
        if source.ndim != 2 or source.shape[0] != num_attention_heads * 4 * head_size:
            raise ValueError("triangle-attention projection does not match its head layout")
        reshaped = source.reshape(num_attention_heads, 4, head_size, source.shape[-1])
        return reshaped[:, branch].reshape(num_attention_heads * head_size, source.shape[-1]).contiguous()

    return transform


def _scale_columns_slice(scalers: Tensor, half: int) -> _TRANSFORM:
    def transform(source: Tensor) -> Tensor:
        if source.ndim != 2 or source.shape[1] % 2 != 0 or source.shape[0] != scalers.shape[0]:
            raise ValueError("triangle-attention output projection is not divisible across directions")
        size = source.shape[1] // 2
        sliced = source[:, half * size : (half + 1) * size]
        return (scalers[:, None] * sliced).contiguous()

    return transform


def _slice_rows(start: int, stop: int | None) -> _TRANSFORM:
    def transform(source: Tensor) -> Tensor:
        if source.ndim < 1:
            raise ValueError("row-sliced parameter must be at least rank one")
        end = source.shape[0] if stop is None else stop
        if start < 0 or end <= start or end > source.shape[0]:
            raise ValueError("row slice lies outside the source parameter")
        return source[start:end].contiguous()

    return transform


def _split_first_half(source: Tensor) -> Tensor:
    if source.ndim != 2 or source.shape[0] % 2 != 0 or source.shape[0] == 0:
        raise ValueError("fused projection rows must be rank-two and even")
    return source[: source.shape[0] // 2].contiguous()


def _split_second_half(source: Tensor) -> Tensor:
    if source.ndim != 2 or source.shape[0] % 2 != 0 or source.shape[0] == 0:
        raise ValueError("fused projection rows must be rank-two and even")
    return source[source.shape[0] // 2 :].contiguous()


def _column(source: Tensor) -> Tensor:
    r"""Reshape one vector source parameter into a single-input linear column."""
    if source.ndim != 1 or source.numel() == 0:
        raise ValueError("Fourier projection weights must be a nonempty rank-one parameter")
    return source.unsqueeze(-1).contiguous()


def _map_transition_key(target_prefix: str, suffix: str) -> list[_Instruction] | None:
    if suffix in {"layer_norm.weight", "layer_norm.bias"}:
        return [(f"{target_prefix}.input_norm.{suffix.rsplit('.', 1)[1]}", None)]
    if suffix == "linear_no_bias_ab.weight":
        return [
            (f"{target_prefix}.feed_forward.gate_projection.weight", _split_first_half),
            (f"{target_prefix}.feed_forward.value_projection.weight", _split_second_half),
        ]
    if suffix == "linear_out.weight":
        return [(f"{target_prefix}.feed_forward.output_projection.weight", None)]
    return None


def _map_pair_attention_key(target_prefix: str, suffix: str) -> list[_Instruction] | None:
    if suffix in {"single_layer_norm.weight", "single_layer_norm.bias"}:
        return [(f"{target_prefix}.hidden_norm.{suffix.rsplit('.', 1)[1]}", None)]
    if suffix in {"pair_layer_norm.weight", "pair_layer_norm.bias"}:
        return [(f"{target_prefix}.pair_norm.{suffix.rsplit('.', 1)[1]}", None)]
    if suffix == "pair_linear.weight":
        return [(f"{target_prefix}.bias_projection.weight", None)]
    if suffix == "attention.query_bias":
        return [(f"{target_prefix}.attention.projection.query_projection.bias", _flatten)]
    if suffix == "attention.input2qkvg.weight":
        return [
            (f"{target_prefix}.attention.projection.query_projection.weight", _qkvg_branch(0)),
            (f"{target_prefix}.attention.projection.key_projection.weight", _qkvg_branch(1)),
            (f"{target_prefix}.attention.projection.value_projection.weight", _qkvg_branch(2)),
            (f"{target_prefix}.attention.projection.gate_projection.weight", _qkvg_branch(3)),
        ]
    if suffix == "attention.output_proj.weight":
        return [(f"{target_prefix}.attention.projection.output_projection.weight", _output_proj_weight)]
    return None


def _flatten(source: Tensor) -> Tensor:
    if source.ndim == 0:
        raise ValueError("cannot flatten a scalar parameter")
    return source.reshape(-1).contiguous()


def _qkvg_branch(branch: int) -> _TRANSFORM:
    def transform(source: Tensor) -> Tensor:
        if source.ndim != 4:
            raise ValueError("fused attention projection must be rank four")
        permuted = source.permute(1, 2, 3, 0)
        return permuted[branch].reshape(-1, permuted.shape[-1]).contiguous()

    return transform


def _output_proj_weight(source: Tensor) -> Tensor:
    if source.ndim != 3:
        raise ValueError("fused attention output projection must be rank three")
    return source.permute(2, 0, 1).contiguous().reshape(source.shape[2], -1)


def _map_confidence_triangle_attention_key(target_prefix: str, suffix: str) -> list[_Instruction] | None:
    mapping = {
        "pair_layer_norm.weight": "pair_norm.weight",
        "pair_layer_norm.bias": "pair_norm.bias",
        "pair2qkvgb.weight": "qkvg_projection.weight",
        "linear_out.weight": "output_projection.weight",
    }
    if suffix in mapping:
        return [(f"{target_prefix}.{mapping[suffix]}", None)]
    return None


def _map_msa_key(
    suffix: str,
    value: Tensor,
    target_state: Mapping[str, Tensor],
    out_scalers: Mapping[str, Tensor],
) -> list[_Instruction] | None:
    if suffix.startswith("outer_product_mean."):
        index, _, leaf = suffix[len("outer_product_mean.") :].partition(".")
        target_prefix = f"msa_trunk.outer_product_mean.{index}"
        mapping = {
            "weight_ab": "weight_ab",
            "ln_out.weight": "output_norm.weight",
            "ln_out.bias": "output_norm.bias",
            "linear_out.weight": "output_projection.weight",
            "linear_out.bias": "output_projection.bias",
        }
        if leaf in mapping:
            return [(f"{target_prefix}.{mapping[leaf]}", None)]
        return None
    if suffix.startswith("msa_pair_weighted_averaging."):
        index, _, leaf = suffix[len("msa_pair_weighted_averaging.") :].partition(".")
        return _map_msa_pair_weighted_key(
            f"msa_trunk.msa_pair_weighted_averaging.{index}",
            leaf,
            value,
        )
    if suffix.startswith("msa_transition."):
        index, _, leaf = suffix[len("msa_transition.") :].partition(".")
        return _map_transition_key(f"msa_trunk.msa_transitions.{index}", leaf)
    if suffix.startswith("pair_transition."):
        index, _, leaf = suffix[len("pair_transition.") :].partition(".")
        return _map_transition_key(f"msa_trunk.pair_transitions.{index}", leaf)
    if suffix.startswith("triangular_multiplication."):
        index, _, leaf = suffix[len("triangular_multiplication.") :].partition(".")
        return _map_triangle_multiplication_key(
            f"msa_trunk.triangle_multiplications.{index}",
            leaf,
        )
    if suffix.startswith("triangular_attention."):
        index, _, leaf = suffix[len("triangular_attention.") :].partition(".")
        return _map_triangle_attention_key(
            f"msa_module.triangular_attention.{index}",
            f"msa_trunk.triangle_attentions.{index}",
            leaf,
            target_state,
            out_scalers,
        )
    return None


def _map_msa_pair_weighted_key(target_prefix: str, leaf: str, value: Tensor) -> list[_Instruction] | None:
    if leaf in {"layernorm_msa.weight", "layernorm_msa.bias"}:
        return [(f"{target_prefix}.msa_norm.{leaf.rsplit('.', 1)[1]}", None)]
    if leaf in {"layernorm_pair.weight", "layernorm_pair.bias"}:
        return [(f"{target_prefix}.pair_norm.{leaf.rsplit('.', 1)[1]}", None)]
    if leaf == "linear_pair.weight":
        return [(f"{target_prefix}.pair_projection.weight", None)]
    if leaf == "linear_msa2vg.weight":
        if value.ndim != 2 or value.shape[0] % 2 != 0 or value.shape[0] == 0:
            raise ValueError("fused MSA value/gate projection is not evenly divisible")
        half = value.shape[0] // 2
        return [
            (f"{target_prefix}.value_projection.weight", _slice_rows(0, half)),
            (f"{target_prefix}.gate_projection.weight", _slice_rows(half, 2 * half)),
        ]
    if leaf == "linear_out_no_bias.weight":
        return [(f"{target_prefix}.output_projection.weight", None)]
    return None


def _map_atom_transformer_key(
    target_prefix: str,
    suffix: str,
    *,
    diffusion_encoder: bool = False,
    diffusion_decoder: bool = False,
    blocked_bias_prefix: str | None = None,
) -> list[_Instruction] | None:
    local_map = {
        "to_atom_cond.weight": "atom_conditioning_projection.weight",
        "pair_update_block.atom_single_to_atom_pair_proj_h.1.weight": "pair_update.left_projection.weight",
        "pair_update_block.atom_single_to_atom_pair_proj_w.1.weight": "pair_update.right_projection.weight",
        "pair_update_block.atom_pair_mlp.0.weight": "pair_update.mlp_input_projection.weight",
        "pair_update_block.atom_pair_mlp.2.weight": "pair_update.mlp_output_projection.weight",
    }
    if suffix in local_map:
        return [(f"{target_prefix}.{local_map[suffix]}", None)]
    if suffix.startswith("atom_transformer.local_diffn_transformer."):
        rest = suffix[len("atom_transformer.local_diffn_transformer.") :]
        return _map_local_transformer_key(
            f"{target_prefix}.atom_transformer",
            rest,
            blocked_bias_prefix=blocked_bias_prefix,
        )
    if diffusion_decoder:
        if suffix == "token_to_atom.weight":
            return [(f"{target_prefix}.token_projection.weight", None)]
        if suffix in {"to_pos_updates.0.weight", "to_pos_updates.0.bias"}:
            return [(f"{target_prefix}.position_norm.{suffix.rsplit('.', 1)[1]}", None)]
        if suffix == "to_pos_updates.1.weight":
            return [(f"{target_prefix}.position_projection.weight", None)]
        return None
    if diffusion_encoder:
        encoder_map = {
            "token_to_atom_single.0.weight": "token_norm.weight",
            "token_to_atom_single.0.bias": "token_norm.bias",
            "token_to_atom_single.1.weight": "token_projection.weight",
            "prev_pos_embed.weight": "position_projection.weight",
            "to_token_single.0.weight": "token_output_projection.weight",
            "token_pair_to_atom_pair.0.weight": "pair_norm.weight",
            "token_pair_to_atom_pair.0.bias": "pair_norm.bias",
            "token_pair_to_atom_pair.1.weight": "pair_projection.weight",
        }
        if suffix in encoder_map:
            return [(f"{target_prefix}.{encoder_map[suffix]}", None)]
        return None
    if suffix == "to_token_single.0.weight":
        return [(f"{target_prefix}.token_projection.weight", None)]
    return None


def _map_local_transformer_key(
    target_prefix: str,
    suffix: str,
    *,
    blocked_bias_prefix: str | None = None,
) -> list[_Instruction] | None:
    if suffix.startswith("transitions."):
        index, _, leaf = suffix[len("transitions.") :].partition(".")
        return _map_conditioned_transition_key(
            f"{target_prefix}.local_attention.transformer.blocks.{index}.transition", leaf
        )
    if suffix.startswith("local_attentions."):
        index, _, leaf = suffix[len("local_attentions.") :].partition(".")
        return _map_local_attention_key(f"{target_prefix}.local_attention.transformer.blocks.{index}.attention", leaf)
    bias_prefix = f"{target_prefix}.pair_bias_projection" if blocked_bias_prefix is None else blocked_bias_prefix
    if suffix == "blocked_pairs2blocked_bias.0.weight":
        return [(f"{bias_prefix}.norm.weight", None)]
    if suffix == "blocked_pairs2blocked_bias.0.bias":
        return [(f"{bias_prefix}.norm.bias", None)]
    if suffix == "blocked_pairs2blocked_bias.1.weight":
        return [(f"{bias_prefix}.weights", None)]
    return None


def _map_conditioned_transition_key(target_prefix: str, leaf: str) -> list[_Instruction] | None:
    mapping = {
        "ada_ln.lin_s_merged.weight": "modulation.projection.weight",
        "linear_b_nobias.weight": "feed_forward.output_projection.weight",
        "linear_s_biasinit_m2.weight": "conditioning_gate_projection.weight",
        "linear_s_biasinit_m2.bias": "conditioning_gate_projection.bias",
    }
    if leaf in mapping:
        return [(f"{target_prefix}.{mapping[leaf]}", None)]
    if leaf == "linear_a_nobias_double.weight":
        return [
            (f"{target_prefix}.feed_forward.gate_projection.weight", _split_first_half),
            (f"{target_prefix}.feed_forward.value_projection.weight", _split_second_half),
        ]
    return None


def _map_local_attention_key(target_prefix: str, leaf: str) -> list[_Instruction] | None:
    mapping = {
        "q_bias": "query_bias",
        "single_layer_norm.lin_s_merged.weight": "modulation.projection.weight",
        "to_qkv.weight": "qkv_weight",
        "out_proj.weight": "gate_projection.weight",
        "out_proj.bias": "gate_projection.bias",
    }
    if leaf in mapping:
        return [(f"{target_prefix}.{mapping[leaf]}", None)]
    return None


def _map_diffusion_conditioning_key(suffix: str) -> list[_Instruction] | None:
    direct = {
        "token_pair_proj.0.weight": ("pair_input_norm.weight", None),
        "token_pair_proj.0.bias": ("pair_input_norm.bias", None),
        "token_pair_proj.1.weight": ("pair_input_projection.weight", None),
        "token_in_proj.0.weight": ("single_input_norm.weight", None),
        "token_in_proj.0.bias": ("single_input_norm.bias", None),
        "token_in_proj.1.weight": ("single_input_projection.weight", None),
        "fourier_embedding.weights": ("fourier_embedding.projection.weight", _column),
        "fourier_embedding.bias": ("fourier_embedding.projection.bias", None),
        "fourier_proj.0.weight": ("fourier_norm.weight", None),
        "fourier_proj.0.bias": ("fourier_norm.bias", None),
        "fourier_proj.1.weight": ("fourier_projection.weight", None),
        "single_ln.weight": ("single_norm.weight", None),
        "single_ln.bias": ("single_norm.bias", None),
        "pair_ln.weight": ("pair_norm.weight", None),
        "pair_ln.bias": ("pair_norm.bias", None),
    }
    if suffix in direct:
        leaf, transform = direct[suffix]
        return [(f"coordinate_denoiser.conditioning.{leaf}", transform)]
    for source_name, target_prefix in (
        ("single_trans1", "coordinate_denoiser.conditioning.single_transitions.0"),
        ("single_trans2", "coordinate_denoiser.conditioning.single_transitions.1"),
        ("pair_trans1", "coordinate_denoiser.conditioning.pair_transitions.0"),
        ("pair_trans2", "coordinate_denoiser.conditioning.pair_transitions.1"),
    ):
        if suffix.startswith(source_name + "."):
            return _map_transition_key(target_prefix, suffix[len(source_name) + 1 :])
    return None


def _map_indexed_diffusion_block(bare: str, source_root: str, target_root: str) -> list[_Instruction] | None:
    index, _, suffix = bare[len(source_root) :].partition(".")
    if not index.isdigit():
        return None
    return _map_diffusion_block_key(f"{target_root.rstrip('.')}.{index}", suffix)


def _map_diffusion_block_key(target_prefix: str, suffix: str) -> list[_Instruction] | None:
    if suffix == "q_bias":
        return [(f"{target_prefix}.query_bias", None)]
    if suffix.startswith("transition."):
        return _map_conditioned_transition_key(f"{target_prefix}.transition", suffix[len("transition.") :])
    direct = {
        "norm_in.lin_s_merged.weight": "adaptive_modulation.projection.weight",
        "to_qkv.weight": "qkv_projection.weight",
        "gate_proj.0.weight": "gate_projection.weight",
        "gate_proj.0.bias": "gate_projection.bias",
        "pair_layer_norm.weight": "pair_norm.weight",
        "pair_layer_norm.bias": "pair_norm.bias",
        "pair_linear.weight": "pair_bias_projection.weight",
        "to_out.weight": "output_projection.weight",
    }
    if suffix in direct:
        return [(f"{target_prefix}.{direct[suffix]}", None)]
    return None


def _convert_token_input_projection(source: Tensor, *, source_key: str) -> Tensor:
    r"""
    Expand the token input projection onto the canonical token axis.

    The released input layout is ``[crop | ESM | distillation | deletion_mean | profile |
    missing_contact | residue_type | B_factor | pLDDT]`` with profile and residue type one-hot over
    the 33 released classes. Both 33-wide blocks are converted onto ``len(TOKENS)``; every other
    channel keeps its position.
    """
    if source.ndim != 2:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
    size = len(_SOURCE_TOKENS)
    source_width = int(source.shape[-1])
    esm_embedding_size = source_width - (2 * size + TOKEN_INPUT_OTHER_DIM)
    if esm_embedding_size < 0:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
    profile_start = 1 + esm_embedding_size + 2 + 1
    profile_end = profile_start + size
    missing_contact_end = profile_end + 1
    residue_type_end = missing_contact_end + size
    if residue_type_end > source_width:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
    profile, residue_type = canonical_word_embeddings(
        source[:, profile_start:profile_end],
        source[:, missing_contact_end:residue_type_end],
        vocabulary=_SOURCE_TOKENS,
        aliases=_SOURCE_ALIASES,
        dim=-1,
    )
    converted = torch.cat(
        (
            source[:, :profile_start],
            profile,
            source[:, profile_end:missing_contact_end],
            residue_type,
            source[:, residue_type_end:],
        ),
        dim=-1,
    )
    if int(converted.shape[-1]) != source_width + 2 * (len(TOKENS) - size):
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
    return converted.contiguous()


def _convert_msa_input_projection(source: Tensor, *, source_key: str) -> Tensor:
    r"""
    Expand the MSA input projection's one-hot token block onto the canonical token axis.

    The released input layout is ``[paired | data_source | deletion_value | has_deletion |
    msa_one_hot]``; only the trailing 33-class one-hot block is converted, keeping any prefix and
    suffix channels in place.
    """
    if source.ndim != 2:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
    start = MSA_INPUT_OTHER_DIM
    end = start + len(_SOURCE_TOKENS)
    if int(source.shape[-1]) < end:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
    (one_hot,) = canonical_word_embeddings(
        source[:, start:end],
        vocabulary=_SOURCE_TOKENS,
        aliases=_SOURCE_ALIASES,
        dim=-1,
    )
    converted = torch.cat((source[:, :start], one_hot, source[:, end:]), dim=-1)
    if int(converted.shape[-1]) != int(source.shape[-1]) + len(TOKENS) - len(_SOURCE_TOKENS):
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
    return converted.contiguous()


def _convert_template_residue_embedding(source: Tensor, *, source_key: str) -> Tensor:
    r"""Expand the template residue-type embedding table from the released 33 rows to ``len(TOKENS)``."""
    if source.ndim != 2 or int(source.shape[0]) != len(_SOURCE_TOKENS):
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
    (embedding,) = canonical_word_embeddings(
        source,
        vocabulary=_SOURCE_TOKENS,
        aliases=_SOURCE_ALIASES,
        dim=0,
    )
    if int(embedding.shape[0]) != len(TOKENS):
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
    return embedding.contiguous()


def _convert_plddt_projection(
    source: Tensor,
    *,
    source_key: str,
    target_atom_types: int,
    target_bins: int,
) -> Tensor:
    r"""
    Permute the released pLDDT projection rows into canonical row order and zero-pad.

    The released projection stores one ``target_bins``-wide block per 37-row atom slot;
    the module-local canonical row layout defines the target order.
    """
    if (
        source.ndim != 2
        or source.shape[1] == 0
        or target_bins < 1
        or target_atom_types < CHAI1_PLDDT_ATOM_TYPE_COUNT
        or source.shape[0] != CHAI1_PLDDT_ATOM_TYPE_COUNT * target_bins
    ):
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
    permutation = torch.tensor(_PLDDT_CANONICAL_TO_SOURCE, dtype=torch.long, device=source.device)
    permuted = source.reshape(CHAI1_PLDDT_ATOM_TYPE_COUNT, target_bins, source.shape[1])
    converted = permuted.index_select(0, permutation).reshape(-1, source.shape[1]).contiguous()
    if target_atom_types == CHAI1_PLDDT_ATOM_TYPE_COUNT:
        return converted
    pad = (target_atom_types - CHAI1_PLDDT_ATOM_TYPE_COUNT) * target_bins
    return torch.cat((converted, converted.new_zeros((pad, converted.shape[1]))), dim=0).contiguous()


_TOKEN_TENSOR_TRANSFORMS = {
    "input_embeddings.atom_encoder.token_embedding.token_projection.weight": _convert_token_input_projection,
    "msa_trunk.msa_projection.weight": _convert_msa_input_projection,
    "template_embedder.template_residue_type.embedding.weight": _convert_template_residue_embedding,
}


_SOURCE_ATOM_NAME_VOCAB = 65
_SOURCE_ATOM_ELEMENT_VOCAB = 130


def _resize_vocab_with_mask(block: Tensor, target: int, *, source_key: str) -> Tensor:
    r"""Resize a one-hot vocabulary whose last source class is the mask class."""
    if block.ndim < 1 or block.shape[-1] < 2:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
    source = int(block.shape[-1])
    if target < source:
        fail(
            "checkpoint_invalid",
            SourceRef("checkpoint", 0, item=source_key),
            reason="configured vocabulary truncates released classes",
        )
    if target == source:
        return block
    classes = block[..., :-1]
    mask = block[..., -1:]
    padding = block.new_zeros((*block.shape[:-1], target - source))
    return torch.cat((classes, padding, mask), dim=-1).contiguous()


def _convert_atom_input_projection(
    source: Tensor,
    *,
    source_key: str,
    target_name_vocab: int = 65,
    target_element_vocab: int = 130,
) -> Tensor:
    r"""Canonicalize atom feature projection columns onto the configured source layout."""
    if source.ndim != 2 or source.shape[1] != 4 * 65 + 1 + 130 + 1 + 3 or source.shape[0] == 0:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
    if target_name_vocab < _SOURCE_ATOM_NAME_VOCAB or target_element_vocab < _SOURCE_ATOM_ELEMENT_VOCAB:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
    rows = source.shape[0]
    names = source[:, : 4 * _SOURCE_ATOM_NAME_VOCAB].reshape(rows, 4, _SOURCE_ATOM_NAME_VOCAB)
    names = _resize_vocab_with_mask(names, target_name_vocab, source_key=source_key)
    name = names.reshape(rows, 4 * target_name_vocab)
    charge_start = 4 * _SOURCE_ATOM_NAME_VOCAB
    charge = source[:, charge_start : charge_start + 1]
    element_start = charge_start + 1
    element = _resize_vocab_with_mask(
        source[:, element_start : element_start + _SOURCE_ATOM_ELEMENT_VOCAB],
        target_element_vocab,
        source_key=source_key,
    )
    mask = source[:, element_start + _SOURCE_ATOM_ELEMENT_VOCAB : element_start + _SOURCE_ATOM_ELEMENT_VOCAB + 1]
    position = source[:, element_start + _SOURCE_ATOM_ELEMENT_VOCAB + 1 :]
    converted = torch.cat((name, charge, element, mask, position), dim=-1).contiguous()
    if converted.shape[1] != 4 * target_name_vocab + 1 + target_element_vocab + 1 + 3:
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=source_key))
    return converted


def _load_component_state(checkpoint_path: Path) -> dict[str, Tensor]:
    r"""Read one trusted local TorchScript component archive and return its flat tensor mapping."""
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    state: object = None
    if hasattr(checkpoint, "state_dict"):
        state_dict = checkpoint.state_dict
        if callable(state_dict):
            state = state_dict()
    if state is None and isinstance(checkpoint, Mapping):
        state = checkpoint
        for wrapper_key in _STATE_KEYS:
            candidate = checkpoint.get(wrapper_key)
            if isinstance(candidate, Mapping):
                state = candidate
                break
    if not isinstance(state, Mapping):
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=checkpoint_path.name))
    mapping = cast(Mapping[object, object], state)
    component_state: dict[str, Tensor] = {}
    for source_key, value in mapping.items():
        if not isinstance(source_key, str) or not isinstance(value, Tensor):
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=str(source_key)))
        key = _strip_wrappers(source_key)
        if key in component_state:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=key))
        component_state[key] = value
    return component_state


def _strip_wrappers(key: str) -> str:
    r"""Remove distributed-training and package wrappers from a checkpoint key."""
    while True:
        for prefix in ("module.", "chai."):
            if key.startswith(prefix):
                key = key[len(prefix) :]
                break
        else:
            return key


def main(argv: Sequence[str] | None = None) -> None:
    r"""Run Chai-1 checkpoint conversion from the command line."""
    config = Chai1ConvertConfig()
    config.parse(args=argv)
    if not config.checkpoint_path or not config.output_dir:
        raise ValueError("Both --checkpoint_path and --output_dir are required")
    convert_chai1_checkpoint(
        config.checkpoint_path,
        config.output_dir,
        esm_checkpoint_path=config.esm_checkpoint_path,
        repo_id=config.repo_id,
        push_to_hub=config.push_to_hub,
        token=config.token,
        private=config.private,
    )


if __name__ == "__main__":
    main()
