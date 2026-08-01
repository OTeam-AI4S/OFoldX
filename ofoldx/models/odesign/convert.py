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

r"""Checkpoint conversion for ODesign."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypeAlias, cast

import torch
from torch import Tensor

from ...conversion import add_hub_arguments, save_repository
from ...errors import RequestRef, fail
from ...pipelines.loading import load_pipeline
from ..convert import (
    canonical_word_embeddings,
    canonicalize_feature_projections,
    cast_floating_state,
    source_vocabulary_projection,
    translate_target_state,
)
from .model import ODesignModel
from .pipeline import (
    ODesignBackboneComponent,
    ODesignDnaPipeline,
    ODesignLigandCoordinateComponent,
    ODesignLigandPipeline,
    ODesignOInvFoldProteinPipeline,
    ODesignOInvFoldRnaPipeline,
    ODesignProteinPipeline,
    ODesignRnaPipeline,
)
from .processor import ODesignLigandProcessor, ODesignProcessor

if TYPE_CHECKING:
    from ..grnade import GrnadePipeline
    from ..ligandmpnn import LigandMpnnPipeline
    from ..oinvfold import OInvFoldLigandPipeline, OInvFoldPolymerPipeline
    from ..proteinmpnn import ProteinMpnnPipeline

_ReferenceKey: TypeAlias = str | tuple[str, ...]
_ReferenceValue: TypeAlias = Tensor | tuple[Tensor, ...]


_DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}

_SOURCE_TOKENS = (
    *"ARNDCQEGHILKMFPSTWYVX",
    *(f"RNA_{base}" for base in "AGCUN"),
    *(f"DNA_{base}" for base in "AGCTN"),
    "-",
)
_SOURCE_TOKEN_INDEX = {token: index for index, token in enumerate(_SOURCE_TOKENS)}
_SOURCE_TOKEN_ALIASES = {"OTHER": "X", "RNA_X": "RNA_N", "DNA_X": "DNA_N"}
_CONDITIONER_PREFIX = "coordinate_denoiser.conditioner."
_UNUSED_REFERENCE_KEYS = frozenset(
    {
        "template_embedder.linear_no_bias_z.weight",
        "template_embedder.layernorm_z.weight",
        "template_embedder.layernorm_z.bias",
        "template_embedder.linear_no_bias_a.weight",
        "template_embedder.layernorm_v.weight",
        "template_embedder.layernorm_v.bias",
        "template_embedder.linear_no_bias_u.weight",
        "confidence_head.lower_bins",
        "confidence_head.upper_bins",
        "confidence_head.plddt_weight",
        "confidence_head.resolved_weight",
        "confidence_head.linear_no_bias_s1.weight",
        "confidence_head.linear_no_bias_s2.weight",
        "confidence_head.linear_no_bias_d.weight",
        "confidence_head.linear_no_bias_d_wo_onehot.weight",
        "confidence_head.linear_no_bias_pae.weight",
        "confidence_head.linear_no_bias_pde.weight",
        "confidence_head.input_strunk_ln.weight",
        "confidence_head.input_strunk_ln.bias",
        "confidence_head.pae_ln.weight",
        "confidence_head.pae_ln.bias",
        "confidence_head.pde_ln.weight",
        "confidence_head.pde_ln.bias",
        "confidence_head.plddt_ln.weight",
        "confidence_head.plddt_ln.bias",
        "confidence_head.resolved_ln.weight",
        "confidence_head.resolved_ln.bias",
    }
).union(
    f"confidence_head.pairformer_stack.blocks.{block}.{suffix}"
    for block in range(4)
    for suffix in (
        "tri_mul_out.linear_g.weight",
        "tri_mul_out.linear_z.weight",
        "tri_mul_out.layer_norm_in.weight",
        "tri_mul_out.layer_norm_in.bias",
        "tri_mul_out.layer_norm_out.weight",
        "tri_mul_out.layer_norm_out.bias",
        "tri_mul_out.linear_a_p.weight",
        "tri_mul_out.linear_a_g.weight",
        "tri_mul_out.linear_b_p.weight",
        "tri_mul_out.linear_b_g.weight",
        "tri_mul_in.linear_g.weight",
        "tri_mul_in.linear_z.weight",
        "tri_mul_in.layer_norm_in.weight",
        "tri_mul_in.layer_norm_in.bias",
        "tri_mul_in.layer_norm_out.weight",
        "tri_mul_in.layer_norm_out.bias",
        "tri_mul_in.linear_a_p.weight",
        "tri_mul_in.linear_a_g.weight",
        "tri_mul_in.linear_b_p.weight",
        "tri_mul_in.linear_b_g.weight",
        "tri_att_start.layer_norm.weight",
        "tri_att_start.layer_norm.bias",
        "tri_att_start.linear.weight",
        "tri_att_start.mha.linear_q.weight",
        "tri_att_start.mha.linear_k.weight",
        "tri_att_start.mha.linear_v.weight",
        "tri_att_start.mha.linear_o.weight",
        "tri_att_start.mha.linear_g.weight",
        "tri_att_end.layer_norm.weight",
        "tri_att_end.layer_norm.bias",
        "tri_att_end.linear.weight",
        "tri_att_end.mha.linear_q.weight",
        "tri_att_end.mha.linear_k.weight",
        "tri_att_end.mha.linear_v.weight",
        "tri_att_end.mha.linear_o.weight",
        "tri_att_end.mha.linear_g.weight",
        "pair_transition.layernorm1.weight",
        "pair_transition.layernorm1.bias",
        "pair_transition.linear_no_bias_a.weight",
        "pair_transition.linear_no_bias_b.weight",
        "pair_transition.linear_no_bias.weight",
        "attention_pair_bias.layernorm_a.weight",
        "attention_pair_bias.layernorm_a.bias",
        "attention_pair_bias.attention.linear_q.weight",
        "attention_pair_bias.attention.linear_q.bias",
        "attention_pair_bias.attention.linear_k.weight",
        "attention_pair_bias.attention.linear_v.weight",
        "attention_pair_bias.attention.linear_o.weight",
        "attention_pair_bias.attention.linear_g.weight",
        "attention_pair_bias.layernorm_z.weight",
        "attention_pair_bias.layernorm_z.bias",
        "attention_pair_bias.linear_nobias_z.weight",
        "single_transition.layernorm1.weight",
        "single_transition.layernorm1.bias",
        "single_transition.linear_no_bias_a.weight",
        "single_transition.linear_no_bias_b.weight",
        "single_transition.linear_no_bias.weight",
    )
)

_TOKEN_FEATURE_INPUT_KEYS = frozenset(
    {
        "single_init_projection.weight",
        "msa_trunk.token_projection.weight",
    }
)

# The Protenix atom attention encoder or decoder that holds each local-atom child of the input embeddings
# and the coordinate denoiser. The children split one Protenix module by concern; the prefixes they keep
# resolve in ``_atom_stack_reference_key`` and ``_replace_atom_key``.
_ATOM_MODULE_PREFIXES = (
    ("input_embeddings.atom_encoder.", "input_embedder.atom_attention_encoder."),
    ("input_embeddings.", "input_embedder.atom_attention_encoder."),
    ("coordinate_denoiser.atom_conditioner.", "diffusion_module.atom_attention_encoder.atom_conditioner."),
    ("coordinate_denoiser.trunk_conditioning.", "diffusion_module.atom_attention_encoder.trunk_conditioning."),
    ("coordinate_denoiser.atom_pair_encoder.", "diffusion_module.atom_attention_encoder.atom_pair_encoder."),
    (
        "coordinate_denoiser.atom_encoder_pair_bias_projection.",
        "diffusion_module.atom_attention_encoder.atom_pair_bias_projection.",
    ),
    ("coordinate_denoiser.atom_encoder.", "diffusion_module.atom_attention_encoder."),
    (
        "coordinate_denoiser.atom_decoder_pair_bias_projection.",
        "diffusion_module.atom_attention_decoder.atom_pair_bias_projection.",
    ),
    ("coordinate_denoiser.atom_decoder.", "diffusion_module.atom_attention_decoder."),
)


def convert_odesign_protein_flex_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    protein_designer: str | PathLike[str],
    ligand_designer: str | PathLike[str],
    dtype: torch.dtype | None = None,
    repo_id: str | None = None,
    token: str | None = None,
    private: bool = False,
) -> None:
    r"""Convert the released protein-flex artifact with both released MPNN children."""
    _convert_odesign_protein_checkpoint(
        checkpoint_path,
        output_dir,
        protein_designer=protein_designer,
        ligand_designer=ligand_designer,
        artifact="protein_flex",
        dtype=dtype,
        repo_id=repo_id,
        token=token,
        private=private,
    )


def convert_odesign_protein_rigid_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    protein_designer: str | PathLike[str],
    ligand_designer: str | PathLike[str],
    dtype: torch.dtype | None = None,
    repo_id: str | None = None,
    token: str | None = None,
    private: bool = False,
) -> None:
    r"""Convert the released protein-rigid artifact with both released MPNN children."""
    _convert_odesign_protein_checkpoint(
        checkpoint_path,
        output_dir,
        protein_designer=protein_designer,
        ligand_designer=ligand_designer,
        artifact="protein_rigid",
        dtype=dtype,
        repo_id=repo_id,
        token=token,
        private=private,
    )


def convert_odesign_dna_rigid_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    sequence_designer: str | PathLike[str],
    dtype: torch.dtype | None = None,
    repo_id: str | None = None,
    token: str | None = None,
    private: bool = False,
) -> None:
    r"""Convert the DNA route of the released nucleic-acid-rigid artifact."""
    designer = _load_oinvfold_polymer_designer(
        sequence_designer,
        modality="dna",
        dtype=dtype,
        token=token,
    )
    model = convert_odesign_model(checkpoint_path, dtype=dtype)
    processor = ODesignProcessor.from_model(model, dtype=dtype)
    processor.config.artifact = "nucleic_acid_rigid"
    save_repository(
        ODesignDnaPipeline(
            backbone=ODesignBackboneComponent(model=model, processor=processor),
            inverse_folder=designer,
        ),
        output_dir,
        sources={"checkpoint": checkpoint_path},
        converter="ofoldx.models.odesign.convert.convert_odesign_dna_rigid_checkpoint",
        options={"artifact": "nucleic_acid_rigid", "modality": "dna", "dtype": None if dtype is None else str(dtype)},
        repo_id=repo_id,
        token=token,
        private=private,
    )


def convert_odesign_rna_rigid_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    sequence_designer: str | PathLike[str],
    dtype: torch.dtype | None = None,
    repo_id: str | None = None,
    token: str | None = None,
    private: bool = False,
) -> None:
    r"""Convert the RNA route of the released nucleic-acid-rigid artifact with gRNAde."""
    designer = _load_grnade_designer(
        sequence_designer,
        dtype=dtype,
        token=token,
    )
    model = convert_odesign_model(checkpoint_path, dtype=dtype)
    processor = ODesignProcessor.from_model(model, dtype=dtype)
    processor.config.artifact = "nucleic_acid_rigid"
    save_repository(
        ODesignRnaPipeline(
            backbone=ODesignBackboneComponent(model=model, processor=processor),
            inverse_folder=designer,
        ),
        output_dir,
        sources={"checkpoint": checkpoint_path},
        converter="ofoldx.models.odesign.convert.convert_odesign_rna_rigid_checkpoint",
        options={"artifact": "nucleic_acid_rigid", "modality": "rna", "dtype": None if dtype is None else str(dtype)},
        repo_id=repo_id,
        token=token,
        private=private,
    )


def convert_odesign_ligand_rigid_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    element_designer: str | PathLike[str],
    dtype: torch.dtype | None = None,
    repo_id: str | None = None,
    token: str | None = None,
    private: bool = False,
) -> None:
    r"""Convert the released ligand-rigid artifact with its ligand OInvFold child."""
    designer = _load_ligand_element_designer(
        element_designer,
        dtype=dtype,
        token=token,
    )
    model = convert_odesign_model(checkpoint_path, dtype=dtype)
    save_repository(
        ODesignLigandPipeline(
            coordinate_generator=ODesignLigandCoordinateComponent(
                model=model,
                processor=ODesignLigandProcessor.from_model(model, dtype=dtype),
            ),
            inverse_folder=designer,
        ),
        output_dir,
        sources={"checkpoint": checkpoint_path},
        converter="ofoldx.models.odesign.convert.convert_odesign_ligand_rigid_checkpoint",
        options={"artifact": "ligand_rigid", "dtype": None if dtype is None else str(dtype)},
        repo_id=repo_id,
        token=token,
        private=private,
    )


def convert_odesign_oinvfold_protein_flex_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    sequence_designer: str | PathLike[str],
    dtype: torch.dtype | None = None,
    repo_id: str | None = None,
    token: str | None = None,
    private: bool = False,
) -> None:
    r"""Convert the explicit protein-flex OInvFold alternative."""
    _convert_odesign_oinvfold_protein_checkpoint(
        checkpoint_path,
        output_dir,
        sequence_designer=sequence_designer,
        artifact="protein_flex",
        dtype=dtype,
        repo_id=repo_id,
        token=token,
        private=private,
    )


def convert_odesign_oinvfold_protein_rigid_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    sequence_designer: str | PathLike[str],
    dtype: torch.dtype | None = None,
    repo_id: str | None = None,
    token: str | None = None,
    private: bool = False,
) -> None:
    r"""Convert the explicit protein-rigid OInvFold alternative."""
    _convert_odesign_oinvfold_protein_checkpoint(
        checkpoint_path,
        output_dir,
        sequence_designer=sequence_designer,
        artifact="protein_rigid",
        dtype=dtype,
        repo_id=repo_id,
        token=token,
        private=private,
    )


def convert_odesign_oinvfold_rna_rigid_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    sequence_designer: str | PathLike[str],
    dtype: torch.dtype | None = None,
    repo_id: str | None = None,
    token: str | None = None,
    private: bool = False,
) -> None:
    r"""Convert the explicit RNA-rigid OInvFold alternative."""
    designer = _load_oinvfold_polymer_designer(
        sequence_designer,
        modality="rna",
        dtype=dtype,
        token=token,
    )
    model = convert_odesign_model(checkpoint_path, dtype=dtype)
    processor = ODesignProcessor.from_model(model, dtype=dtype)
    processor.config.artifact = "nucleic_acid_rigid"
    save_repository(
        ODesignOInvFoldRnaPipeline(
            backbone=ODesignBackboneComponent(model=model, processor=processor),
            inverse_folder=designer,
        ),
        output_dir,
        sources={"checkpoint": checkpoint_path},
        converter="ofoldx.models.odesign.convert.convert_odesign_oinvfold_rna_rigid_checkpoint",
        options={
            "artifact": "nucleic_acid_rigid",
            "modality": "rna",
            "designer": "oinvfold",
            "dtype": None if dtype is None else str(dtype),
        },
        repo_id=repo_id,
        token=token,
        private=private,
    )


def convert_odesign_model(
    checkpoint_path: str | PathLike[str],
    *,
    dtype: torch.dtype | None = None,
) -> ODesignModel:
    r"""
    Convert an ODesign checkpoint and return the loaded model.

    Args:
        checkpoint_path: Path to the released ODesign backbone checkpoint.
        dtype: Optional floating-point dtype for converted weights.

    Returns:
        The model with strictly loaded weights.
    """
    model = ODesignModel()
    translated = translate_odesign_state(model, load_reference_state(checkpoint_path), dtype=dtype)
    model.load_state_dict(translated, strict=True, assign=True)
    if dtype is not None:
        model.to(dtype=dtype)
    model.eval()
    return model


def translate_odesign_state(
    model: ODesignModel,
    reference_state: Mapping[str, Tensor],
    *,
    dtype: torch.dtype | None = None,
) -> dict[str, Tensor]:
    r"""Translate every parameter of one ODesign graph from released key names."""
    msa_final_block = len(model.msa_trunk.blocks)
    expected_state = [
        key for key in model.state_dict() if not key.startswith(_CONDITIONER_PREFIX + "single_projection.")
    ]
    expected_state.extend(_CONDITIONER_PREFIX + key for key in ("single_norm.weight", "single_projection.weight"))

    def reference_key(model_key: str) -> _ReferenceKey:
        return odesign_reference_key(model_key, msa_final_block=msa_final_block)

    used_reference_keys: set[str] = set()
    for model_key in expected_state:
        source_key = reference_key(model_key)
        if isinstance(source_key, tuple):
            used_reference_keys.update(source_key)
        else:
            used_reference_keys.add(source_key)
    unexpected = set(reference_state) - used_reference_keys - _UNUSED_REFERENCE_KEYS
    if unexpected:
        lines = ["checkpoint contains unexpected ODesign tensors"]
        lines.extend(f"  {key}" for key in sorted(unexpected)[:20])
        raise RuntimeError("\n".join(lines))
    translated = translate_target_state(
        model,
        reference_state,
        reference_key,
        _lookup_reference_value,
        _transform_reference_value,
        expected_state=expected_state,
    )
    _convert_conditioner(translated)
    return cast_floating_state(translated, dtype)


def load_reference_state(
    checkpoint_path: str | PathLike[str],
    *,
    map_location: str | torch.device = "cpu",
) -> dict[str, Tensor]:
    r"""Load tensor weights from a released ODesign checkpoint without executing pickle code."""
    state = torch.load(Path(checkpoint_path).expanduser(), map_location=map_location, weights_only=True)["model"]
    return {key.removeprefix("module."): value for key, value in state.items()}


def odesign_reference_key(model_key: str, *, msa_final_block: int) -> _ReferenceKey:
    r"""
    Return the released-checkpoint key for one OFoldX ODesign state key.

    Args:
        model_key: Native ODesign state-dict key.
        msa_final_block: Source block index corresponding to the target trunk's final pair update.
    """
    if model_key.startswith("msa_trunk.final_pair_update."):
        model_key = f"msa_trunk.blocks.{msa_final_block}." + model_key.removeprefix("msa_trunk.final_pair_update.")
    return _reference_key(
        model_key,
        model_rules=(_bond_head_key, _constraint_embeddings_key),
    )


def _convert_odesign_protein_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    protein_designer: str | PathLike[str],
    ligand_designer: str | PathLike[str],
    artifact: Literal["protein_flex", "protein_rigid"],
    dtype: torch.dtype | None,
    repo_id: str | None,
    token: str | None,
    private: bool,
) -> None:
    protein = _load_protein_designer(
        protein_designer,
        dtype=dtype,
        token=token,
    )
    ligand = _load_ligandmpnn_designer(
        ligand_designer,
        dtype=dtype,
        token=token,
    )
    model = convert_odesign_model(checkpoint_path, dtype=dtype)
    processor = ODesignProcessor.from_model(model, dtype=dtype)
    processor.config.artifact = artifact
    save_repository(
        ODesignProteinPipeline(
            backbone=ODesignBackboneComponent(model=model, processor=processor),
            protein_inverse_folder=protein,
            ligand_inverse_folder=ligand,
        ),
        output_dir,
        sources={"checkpoint": checkpoint_path},
        converter=f"ofoldx.models.odesign.convert.convert_odesign_{artifact}_checkpoint",
        options={"artifact": artifact, "dtype": None if dtype is None else str(dtype)},
        repo_id=repo_id,
        token=token,
        private=private,
    )


def _convert_odesign_oinvfold_protein_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    sequence_designer: str | PathLike[str],
    artifact: Literal["protein_flex", "protein_rigid"],
    dtype: torch.dtype | None,
    repo_id: str | None,
    token: str | None,
    private: bool,
) -> None:
    designer = _load_oinvfold_polymer_designer(
        sequence_designer,
        modality="protein",
        dtype=dtype,
        token=token,
    )
    model = convert_odesign_model(checkpoint_path, dtype=dtype)
    processor = ODesignProcessor.from_model(model, dtype=dtype)
    processor.config.artifact = artifact
    save_repository(
        ODesignOInvFoldProteinPipeline(
            backbone=ODesignBackboneComponent(model=model, processor=processor),
            inverse_folder=designer,
        ),
        output_dir,
        sources={"checkpoint": checkpoint_path},
        converter=f"ofoldx.models.odesign.convert.convert_odesign_oinvfold_{artifact}_checkpoint",
        options={"artifact": artifact, "designer": "oinvfold", "dtype": None if dtype is None else str(dtype)},
        repo_id=repo_id,
        token=token,
        private=private,
    )


def _load_oinvfold_polymer_designer(
    repository: str | PathLike[str],
    *,
    modality: Literal["protein", "dna", "rna"],
    dtype: torch.dtype | None,
    token: str | None,
) -> OInvFoldPolymerPipeline:
    designer = cast(
        "OInvFoldPolymerPipeline",
        load_pipeline(
            repository,
            task="design",
            token=token,
            dtype=dtype,
        ),
    )
    if designer.processor.config.modality != modality:
        fail("value_invalid", RequestRef("modality", modality), child=designer.processor.config.modality)
    return designer


def _load_protein_designer(
    repository: str | PathLike[str],
    *,
    dtype: torch.dtype | None,
    token: str | None,
) -> ProteinMpnnPipeline:
    return cast(
        "ProteinMpnnPipeline",
        load_pipeline(
            repository,
            task="design",
            token=token,
            dtype=dtype,
        ),
    )


def _load_ligandmpnn_designer(
    repository: str | PathLike[str],
    *,
    dtype: torch.dtype | None,
    token: str | None,
) -> LigandMpnnPipeline:
    return cast(
        "LigandMpnnPipeline",
        load_pipeline(
            repository,
            task="design",
            token=token,
            dtype=dtype,
        ),
    )


def _load_grnade_designer(
    repository: str | PathLike[str],
    *,
    dtype: torch.dtype | None,
    token: str | None,
) -> GrnadePipeline:
    return cast(
        "GrnadePipeline",
        load_pipeline(
            repository,
            task="design",
            token=token,
            dtype=dtype,
        ),
    )


def _load_ligand_element_designer(
    repository: str | PathLike[str],
    *,
    dtype: torch.dtype | None,
    token: str | None,
) -> OInvFoldLigandPipeline:
    return cast(
        "OInvFoldLigandPipeline",
        load_pipeline(
            repository,
            task="design",
            token=token,
            dtype=dtype,
        ),
    )


def _bond_head_key(key: str) -> str:
    prefix = "token_bond_head"
    if key == prefix or key.startswith(prefix + "."):
        key = "bond_type_predictor" + key[len(prefix) :]
        return key.replace(".input_projection.", ".classifier.0.").replace(
            ".output_projection.",
            ".classifier.1.",
        )
    return key


def _constraint_embeddings_key(key: str) -> str:
    if not key.startswith("constraint_embeddings."):
        return key
    key = "constraint_distogram_embedder." + key.removeprefix("constraint_embeddings.")
    if key.startswith("constraint_distogram_embedder.pair_update_stack."):
        return key.replace(
            "constraint_distogram_embedder.pair_update_stack.",
            "constraint_distogram_embedder.pairformer_stack.",
            1,
        ).replace(".transition.", ".pair_transition.")
    for current, reference in {
        ".pair_norm.": ".layernorm_z.",
        ".pair_projection.": ".linear_no_bias_z.",
        ".distogram_projection.": ".linear_no_bias_a.",
        ".hidden_norm.": ".layernorm_v.",
        ".output_projection.": ".linear_no_bias_u.",
    }.items():
        key = key.replace(current, reference)
    return key


def _reference_key(model_key: str, *, model_rules: tuple[Callable[[str], str], ...] = ()) -> _ReferenceKey:
    r"""Return the released ODesign checkpoint key for an OFoldX model key."""
    key = _replace_atom_module_key(model_key)
    key = _replace_top_level(key)
    for rule in model_rules:
        key = rule(key)
    key = _replace_token_stack_key(key)
    key = _replace_denoiser_key(key)
    key = _atom_stack_reference_key(key)
    key = _replace_atom_key(key)
    key = _replace_pairformer_key(key)
    key = _attention_reference_key(key)
    key = _attention_projection_reference_key(key)
    key = _replace_transition_key(key)
    return _conditioned_norm_reference_key(key)


def _lookup_reference_value(reference_state: Mapping[str, Tensor], _reference_key: _ReferenceKey) -> _ReferenceValue:
    r"""Read the source tensor or tensors named by one target key."""
    if isinstance(_reference_key, tuple):
        return tuple(reference_state[key] for key in _reference_key)
    return reference_state[_reference_key]


def _transform_reference_value(model_key: str, reference_value: _ReferenceValue) -> Tensor:
    r"""Apply tensor transforms required by the released ODesign format."""
    if isinstance(reference_value, tuple):
        if model_key.endswith(".conditioning_projection.weight"):
            return torch.cat(reference_value, dim=0)
        raise RuntimeError(f"unexpected multi-tensor reference mapping for {model_key}")

    if model_key == "msa_trunk.msa_projection.weight":
        residue, deletion = reference_value[:, :-2], reference_value[:, -2:]
        (canonical,) = _canonical_axis(residue, dim=1)
        return torch.cat([canonical, deletion], dim=1)
    if model_key in _TOKEN_FEATURE_INPUT_KEYS:
        return _convert_token_feature_axis(reference_value, dim=-1)
    if model_key.endswith(".noise_embedding.projection.weight") and reference_value.dim() == 1:
        return reference_value.unsqueeze(-1)
    return reference_value


def _convert_conditioner(state: dict[str, Tensor]) -> None:
    r"""Convert the ODesign checkpoint conditioner onto canonical feature axes in place."""
    scalar_size = 2
    generated_channels = ((0, "X"), (1, "RNA_N"), (1, "DNA_N"), (2, "X"))
    vocabulary = source_vocabulary_projection(_SOURCE_TOKEN_INDEX, _SOURCE_TOKEN_ALIASES)
    source_size, canonical_size = vocabulary.shape
    source_profile_start = source_size + 3
    source_scalars_start = source_profile_start + source_size
    canonical_design_start = 2 * canonical_size + scalar_size
    transform = torch.zeros(source_scalars_start + scalar_size, canonical_design_start + len(generated_channels))
    transform[:source_size, :canonical_size] = vocabulary
    transform[source_profile_start:source_scalars_start, canonical_size : 2 * canonical_size] = vocabulary
    transform[source_scalars_start:, 2 * canonical_size : canonical_design_start] = torch.eye(scalar_size)
    for index, (channel, hidden_identity) in enumerate(generated_channels, canonical_design_start):
        transform[source_size + channel, index] = 1
        transform[_SOURCE_TOKEN_INDEX[hidden_identity], index] = -1
    canonicalize_feature_projections(
        state,
        normalization=_CONDITIONER_PREFIX + "single_norm.",
        projections=(_CONDITIONER_PREFIX + "single_projection.",),
        target=_CONDITIONER_PREFIX + "single_projection.",
        feature_transform=transform,
    )


def _canonical_axis(*tensors: Tensor, dim: int) -> tuple[Tensor, ...]:
    r"""Map checkpoint embeddings and aliases onto the canonical vocabulary."""
    return canonical_word_embeddings(*tensors, vocabulary=_SOURCE_TOKENS, aliases=_SOURCE_TOKEN_ALIASES, dim=dim)


def _convert_token_feature_axis(source: Tensor, *, dim: int) -> Tensor:
    r"""
    One token-feature input weight on the canonical axes: ``[prefix | residue | profile | scalars | design]``.

    The upstream residue block holds the alphabet's 32 classes and the three generated channels; a generated
    position's hidden class stays in the canonical residue plane as the alphabet's unknown class of its monomer type
    (``X``, ``RNA_N``, or ``DNA_N``). The canonical aliases ``OTHER``, ``RNA_X``, and ``DNA_X`` copy those rows.
    Each design channel keeps the generated weight minus the corresponding unknown class's weight.
    """
    size = len(_SOURCE_TOKEN_INDEX)
    source = source.movedim(dim, -1)
    prefix, residue = source[..., : -(2 * size + 5)], source[..., -(2 * size + 5) : -(size + 2)]
    profile, scalars = source[..., -(size + 2) : -2], source[..., -2:]
    canonical_residue, canonical_profile = _canonical_axis(residue[..., :size], profile, dim=-1)
    design = torch.stack(
        (
            residue[..., size] - residue[..., _SOURCE_TOKEN_INDEX["X"]],
            residue[..., size + 1] - residue[..., _SOURCE_TOKEN_INDEX["RNA_N"]],
            residue[..., size + 1] - residue[..., _SOURCE_TOKEN_INDEX["DNA_N"]],
            residue[..., size + 2] - residue[..., _SOURCE_TOKEN_INDEX["X"]],
        ),
        dim=-1,
    )
    converted = torch.cat([prefix, canonical_residue, canonical_profile, scalars, design], dim=-1)
    return converted.movedim(-1, dim).contiguous()


def _replace_top_level(key: str) -> str:
    replacements = {
        "relative_position_embedder": "relative_position_encoding",
        "single_init_projection": "linear_no_bias_sinit",
        "pair_left_projection": "linear_no_bias_zinit1",
        "pair_right_projection": "linear_no_bias_zinit2",
        "token_bond_projection": "linear_no_bias_token_bond",
        "pair_recycle_projection": "linear_no_bias_z_cycle",
        "single_recycle_projection": "linear_no_bias_s",
        "pair_recycle_norm": "layernorm_z_cycle",
        "single_recycle_norm": "layernorm_s",
        "distogram_head.projection": "distogram_head.linear",
        "msa_trunk": "msa_module",
        "coordinate_denoiser": "diffusion_module",
    }
    for source, target in replacements.items():
        if key == source or key.startswith(source + "."):
            return target + key[len(source) :]
    return key


def _replace_token_stack_key(key: str) -> str:
    if ".token_encoder." not in key:
        return key
    key = key.replace(".token_refiner.token_encoder.", ".diffusion_transformer.")
    return _token_transformer_reference_key(key)


def _token_transformer_reference_key(key: str) -> str:
    marker = ".diffusion_transformer."
    if marker not in key:
        return key
    prefix, tail = key.split(marker, 1)
    for source, target in (
        ("pair_norms.", "layernorm_z."),
        ("bias_projections.", "linear_nobias_z."),
    ):
        if tail.startswith(source):
            block, separator, rest = tail.removeprefix(source).partition(".")
            if separator and block.isdecimal():
                return f"{prefix}{marker}blocks.{block}.attention_pair_bias.{target}{rest}"
    if tail.startswith("blocks."):
        block, separator, rest = tail.removeprefix("blocks.").partition(".")
        if separator and block.isdecimal():
            if rest.startswith("transition."):
                return f"{prefix}{marker}blocks.{block}.conditioned_transition_block.{rest.removeprefix('transition.')}"
            for source, target in (
                ("conditioned_norm.", "layernorm_a."),
                ("key_value_norm.", "layernorm_kv."),
                ("attention.", "attention."),
                ("output_gate_projection.", "linear_a_last."),
            ):
                if rest.startswith(source):
                    return f"{prefix}{marker}blocks.{block}.attention_pair_bias.{target}{rest.removeprefix(source)}"
    return key


def _atom_stack_reference_key(key: str) -> str:
    if ".atom_pair_bias_projection." in key:
        key = key.replace(".atom_pair_bias_projection.", ".atom_transformer.diffusion_transformer.")
        return _token_transformer_reference_key(key)
    if ".atom_transformer.transformer." in key:
        key = key.replace(".atom_transformer.transformer.", ".atom_transformer.diffusion_transformer.")
        return _token_transformer_reference_key(key)
    return key


def _attention_reference_key(key: str) -> str:
    return _replace_many(
        key,
        {
            "relative_position_encoding.output_projection.": "relative_position_encoding.linear_no_bias.",
            "msa_module.msa_projection.": "msa_module.linear_no_bias_m.",
            "msa_module.token_projection.": "msa_module.linear_no_bias_s.",
            ".outer_product_mean.msa_norm.": ".outer_product_mean_msa.layer_norm.",
            ".outer_product_mean.left_projection.": ".outer_product_mean_msa.linear_1.",
            ".outer_product_mean.right_projection.": ".outer_product_mean_msa.linear_2.",
            ".outer_product_mean.output_projection.": ".outer_product_mean_msa.linear_out.",
            ".msa_pair_weighted_averaging.msa_norm.": ".msa_pair_weighted_averaging.layernorm_m.",
            ".msa_pair_weighted_averaging.value_projection.": ".msa_pair_weighted_averaging.linear_no_bias_mv.",
            ".msa_pair_weighted_averaging.pair_norm.": ".msa_pair_weighted_averaging.layernorm_z.",
            ".msa_pair_weighted_averaging.pair_projection.": ".msa_pair_weighted_averaging.linear_no_bias_z.",
            ".msa_pair_weighted_averaging.gate_projection.": ".msa_pair_weighted_averaging.linear_no_bias_mg.",
            ".msa_pair_weighted_averaging.output_projection.": ".msa_pair_weighted_averaging.linear_no_bias_out.",
            ".msa_stack.transition.": ".msa_stack.transition_m.",
            ".pair_stack.transition.": ".pair_stack.pair_transition.",
            ".attention_pair_bias.hidden_norm.": ".attention_pair_bias.layernorm_a.",
            ".attention_pair_bias.pair_norm.": ".attention_pair_bias.layernorm_z.",
            ".attention_pair_bias.bias_projection.": ".attention_pair_bias.linear_nobias_z.",
            ".attention_pair_bias.attention.projection.": ".attention_pair_bias.attention.",
        },
    )


def _attention_projection_reference_key(key: str) -> str:
    for owner in (".attention.", ".mha."):
        if owner in key:
            key = _replace_many(
                key,
                {
                    f"{owner}query_projection.": f"{owner}linear_q.",
                    f"{owner}key_projection.": f"{owner}linear_k.",
                    f"{owner}value_projection.": f"{owner}linear_v.",
                    f"{owner}output_projection.": f"{owner}linear_o.",
                    f"{owner}gate_projection.": f"{owner}linear_g.",
                },
            )
    return key


def _conditioned_norm_reference_key(key: str) -> _ReferenceKey:
    if key.endswith(".conditioning_projection.weight"):
        prefix = key.removesuffix(".conditioning_projection.weight")
        return f"{prefix}.linear_s.weight", f"{prefix}.linear_nobias_s.weight"
    return _replace_many(
        key,
        {
            ".conditioning_scale_bias": ".linear_s.bias",
            ".conditioning_norm.": ".layernorm_s.",
        },
    )


def _replace_denoiser_key(key: str) -> str:
    if not key.startswith("diffusion_module."):
        return key
    return _replace_many(
        key,
        {
            ".conditioner.relative_position_embedder.": ".diffusion_conditioning.relpe.",
            ".diffusion_conditioning.relpe.output_projection.": ".diffusion_conditioning.relpe.linear_no_bias.",
            ".conditioner.pair_input_norm.": ".diffusion_conditioning.layernorm_z.",
            ".conditioner.pair_projection.": ".diffusion_conditioning.linear_no_bias_z.",
            ".conditioner.pair_transitions.0.": ".diffusion_conditioning.transition_z1.",
            ".conditioner.pair_transitions.1.": ".diffusion_conditioning.transition_z2.",
            ".conditioner.single_norm.": ".diffusion_conditioning.layernorm_s.",
            ".conditioner.single_projection.": ".diffusion_conditioning.linear_no_bias_s.",
            ".conditioner.noise_embedding.projection.weight": ".diffusion_conditioning.fourier_embedding.w",
            ".conditioner.noise_embedding.projection.bias": ".diffusion_conditioning.fourier_embedding.b",
            ".conditioner.noise_norm.": ".diffusion_conditioning.layernorm_n.",
            ".conditioner.noise_projection.": ".diffusion_conditioning.linear_no_bias_n.",
            ".conditioner.transitions.0.": ".diffusion_conditioning.transition_s1.",
            ".conditioner.transitions.1.": ".diffusion_conditioning.transition_s2.",
            ".token_refiner.single_norm.": ".layernorm_s.",
            ".token_refiner.single_to_token_projection.": ".linear_no_bias_s.",
            ".token_refiner.token_encoder.": ".diffusion_transformer.",
            ".token_refiner.token_norm.": ".layernorm_a.",
        },
    )


def _replace_atom_module_key(key: str) -> str:
    for source, target in _ATOM_MODULE_PREFIXES:
        if key.startswith(source):
            return target + key.removeprefix(source)
    return key


def _replace_atom_key(key: str) -> str:
    return _replace_many(
        key,
        {
            ".atom_conditioner.reference_position_projection.": ".linear_no_bias_ref_pos.",
            ".atom_conditioner.reference_charge_projection.": ".linear_no_bias_ref_charge.",
            ".atom_conditioner.atom_feature_projection.": ".linear_no_bias_f.",
            ".atom_pair_encoder.distance_vector_projection.": ".linear_no_bias_d.",
            ".atom_pair_encoder.inverse_distance_projection.": ".linear_no_bias_invd.",
            ".atom_pair_encoder.distance_mask_projection.": ".linear_no_bias_v.",
            ".atom_pair_encoder.left_atom_projection.": ".linear_no_bias_cl.",
            ".atom_pair_encoder.right_atom_projection.": ".linear_no_bias_cm.",
            ".atom_pair_encoder.feed_forward.input_projection.": ".small_mlp.1.",
            ".atom_pair_encoder.feed_forward.intermediate_projections.0.": ".small_mlp.3.",
            ".atom_pair_encoder.feed_forward.output_projection.": ".small_mlp.5.",
            ".trunk_conditioning.single_norm.": ".layernorm_s.",
            ".trunk_conditioning.single_projection.": ".linear_no_bias_s.",
            ".trunk_conditioning.pair_norm.": ".layernorm_z.",
            ".trunk_conditioning.pair_projection.": ".linear_no_bias_z.",
            ".atom_attention_encoder.noisy_position_projection.": ".atom_attention_encoder.linear_no_bias_r.",
            ".atom_attention_encoder.token_projection.": ".atom_attention_encoder.linear_no_bias_q.",
            ".atom_attention_decoder.token_projection.": ".atom_attention_decoder.linear_no_bias_a.",
            ".atom_attention_decoder.position_norm.": ".atom_attention_decoder.layernorm_q.",
            ".atom_attention_decoder.position_update_projection.": ".atom_attention_decoder.linear_no_bias_out.",
        },
    )


def _replace_pairformer_key(key: str) -> str:
    return _replace_many(
        key,
        {
            ".pair_update.transition.": ".pair_transition.",
            ".pair_update.": ".",
            ".msa_update.": ".msa_stack.",
            ".triangle_pair_update.": ".pair_stack.",
            ".triangle_multiplication_outgoing.": ".tri_mul_out.",
            ".triangle_multiplication_incoming.": ".tri_mul_in.",
            ".triangle_attention_starting_node.": ".tri_att_start.",
            ".triangle_attention_ending_node.": ".tri_att_end.",
            ".pair_attention.": ".attention_pair_bias.",
            ".tri_mul_out.input_norm.": ".tri_mul_out.layer_norm_in.",
            ".tri_mul_in.input_norm.": ".tri_mul_in.layer_norm_in.",
            ".tri_mul_out.output_norm.": ".tri_mul_out.layer_norm_out.",
            ".tri_mul_in.output_norm.": ".tri_mul_in.layer_norm_out.",
            ".tri_mul_out.left_projection.": ".tri_mul_out.linear_a_p.",
            ".tri_mul_in.left_projection.": ".tri_mul_in.linear_a_p.",
            ".tri_mul_out.left_gate_projection.": ".tri_mul_out.linear_a_g.",
            ".tri_mul_in.left_gate_projection.": ".tri_mul_in.linear_a_g.",
            ".tri_mul_out.right_projection.": ".tri_mul_out.linear_b_p.",
            ".tri_mul_in.right_projection.": ".tri_mul_in.linear_b_p.",
            ".tri_mul_out.right_gate_projection.": ".tri_mul_out.linear_b_g.",
            ".tri_mul_in.right_gate_projection.": ".tri_mul_in.linear_b_g.",
            ".tri_mul_out.output_projection.": ".tri_mul_out.linear_z.",
            ".tri_mul_in.output_projection.": ".tri_mul_in.linear_z.",
            ".tri_mul_out.gate_projection.": ".tri_mul_out.linear_g.",
            ".tri_mul_in.gate_projection.": ".tri_mul_in.linear_g.",
            ".tri_att_start.pair_norm.": ".tri_att_start.layer_norm.",
            ".tri_att_end.pair_norm.": ".tri_att_end.layer_norm.",
            ".tri_att_start.bias_projection.": ".tri_att_start.linear.",
            ".tri_att_end.bias_projection.": ".tri_att_end.linear.",
            ".tri_att_start.attention.projection.": ".tri_att_start.mha.",
            ".tri_att_end.attention.projection.": ".tri_att_end.mha.",
        },
    )


def _replace_transition_key(key: str) -> str:
    return _replace_many(
        key,
        {
            ".input_norm.": ".layernorm1.",
            ".conditioned_norm.": ".adaln.",
            (
                ".conditioned_transition_block.feed_forward.gate_projection."
            ): ".conditioned_transition_block.linear_nobias_a1.",
            (
                ".conditioned_transition_block.feed_forward.value_projection."
            ): ".conditioned_transition_block.linear_nobias_a2.",
            (
                ".conditioned_transition_block.feed_forward.output_projection."
            ): ".conditioned_transition_block.linear_nobias_b.",
            ".conditioned_transition_block.conditioning_gate_projection.": ".conditioned_transition_block.linear_s.",
            ".pair_transition.feed_forward.gate_projection.": ".pair_transition.linear_no_bias_a.",
            ".pair_transition.feed_forward.value_projection.": ".pair_transition.linear_no_bias_b.",
            ".pair_transition.feed_forward.output_projection.": ".pair_transition.linear_no_bias.",
            ".single_transition.feed_forward.gate_projection.": ".single_transition.linear_no_bias_a.",
            ".single_transition.feed_forward.value_projection.": ".single_transition.linear_no_bias_b.",
            ".single_transition.feed_forward.output_projection.": ".single_transition.linear_no_bias.",
            ".transition_m.feed_forward.gate_projection.": ".transition_m.linear_no_bias_a.",
            ".transition_m.feed_forward.value_projection.": ".transition_m.linear_no_bias_b.",
            ".transition_m.feed_forward.output_projection.": ".transition_m.linear_no_bias.",
            ".transition_z1.feed_forward.gate_projection.": ".transition_z1.linear_no_bias_a.",
            ".transition_z1.feed_forward.value_projection.": ".transition_z1.linear_no_bias_b.",
            ".transition_z1.feed_forward.output_projection.": ".transition_z1.linear_no_bias.",
            ".transition_z2.feed_forward.gate_projection.": ".transition_z2.linear_no_bias_a.",
            ".transition_z2.feed_forward.value_projection.": ".transition_z2.linear_no_bias_b.",
            ".transition_z2.feed_forward.output_projection.": ".transition_z2.linear_no_bias.",
            ".transition_s1.feed_forward.gate_projection.": ".transition_s1.linear_no_bias_a.",
            ".transition_s1.feed_forward.value_projection.": ".transition_s1.linear_no_bias_b.",
            ".transition_s1.feed_forward.output_projection.": ".transition_s1.linear_no_bias.",
            ".transition_s2.feed_forward.gate_projection.": ".transition_s2.linear_no_bias_a.",
            ".transition_s2.feed_forward.value_projection.": ".transition_s2.linear_no_bias_b.",
            ".transition_s2.feed_forward.output_projection.": ".transition_s2.linear_no_bias.",
        },
    )


def _replace_many(key: str, replacements: Mapping[str, str]) -> str:
    for source, target in replacements.items():
        key = key.replace(source, target)
    return key


def main(argv: list[str] | None = None) -> None:
    r"""
    Run ODesign checkpoint conversion from the command line.

    Each converted repository pairs the generation component with its inverse-folding components.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    artifact_parsers = parser.add_subparsers(
        dest="artifact",
        required=True,
    )
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("checkpoint", type=Path, help="Path to the source backbone checkpoint.")
    common.add_argument("output_dir", type=Path, help="Path to the local output repository.")
    common.add_argument(
        "--dtype", choices=("keep", *_DTYPES), default="keep", help="Floating-point dtype for converted weights."
    )
    add_hub_arguments(common, token_help="Optional Hugging Face token for child repositories and --repo-id.")

    protein_flex = artifact_parsers.add_parser(
        "protein-flex",
        parents=(common,),
        help="convert the protein-flex artifact",
    )
    protein_rigid = artifact_parsers.add_parser(
        "protein-rigid",
        parents=(common,),
        help="convert the protein-rigid artifact",
    )
    for artifact_parser in (protein_flex, protein_rigid):
        artifact_parser.add_argument(
            "--protein-designer",
            required=True,
            help="converted ProteinMPNN repository",
        )
        artifact_parser.add_argument(
            "--ligand-designer",
            required=True,
            help="converted LigandMPNN repository",
        )

    oinvfold_protein_flex = artifact_parsers.add_parser(
        "oinvfold-protein-flex",
        parents=(common,),
        help="convert the explicit protein-flex OInvFold alternative",
    )
    oinvfold_protein_rigid = artifact_parsers.add_parser(
        "oinvfold-protein-rigid",
        parents=(common,),
        help="convert the explicit protein-rigid OInvFold alternative",
    )
    for artifact_parser in (oinvfold_protein_flex, oinvfold_protein_rigid):
        artifact_parser.add_argument(
            "--sequence-designer",
            required=True,
            help="converted protein OInvFold repository",
        )

    dna_rigid = artifact_parsers.add_parser(
        "dna-rigid",
        parents=(common,),
        help="convert the DNA route of the nucleic-acid-rigid artifact",
    )
    dna_rigid.add_argument(
        "--sequence-designer",
        required=True,
        help="converted DNA OInvFold repository",
    )

    rna_rigid = artifact_parsers.add_parser(
        "rna-rigid",
        parents=(common,),
        help="convert the RNA route of the nucleic-acid-rigid artifact",
    )
    rna_rigid.add_argument(
        "--sequence-designer",
        required=True,
        help="converted gRNAde repository",
    )

    oinvfold_rna_rigid = artifact_parsers.add_parser(
        "oinvfold-rna-rigid",
        parents=(common,),
        help="convert the explicit RNA-rigid OInvFold alternative",
    )
    oinvfold_rna_rigid.add_argument(
        "--sequence-designer",
        required=True,
        help="converted RNA OInvFold repository",
    )

    ligand_rigid = artifact_parsers.add_parser(
        "ligand-rigid",
        parents=(common,),
        help="convert the ligand-rigid artifact",
    )
    ligand_rigid.add_argument(
        "--element-designer",
        required=True,
        help="converted ligand OInvFold repository",
    )

    args = parser.parse_args(argv)
    dtype = None if args.dtype == "keep" else _DTYPES[args.dtype]
    if args.artifact == "protein-flex":
        convert_odesign_protein_flex_checkpoint(
            args.checkpoint,
            args.output_dir,
            protein_designer=args.protein_designer,
            ligand_designer=args.ligand_designer,
            dtype=dtype,
            repo_id=args.repo_id,
            token=args.token,
            private=args.private,
        )
    elif args.artifact == "protein-rigid":
        convert_odesign_protein_rigid_checkpoint(
            args.checkpoint,
            args.output_dir,
            protein_designer=args.protein_designer,
            ligand_designer=args.ligand_designer,
            dtype=dtype,
            repo_id=args.repo_id,
            token=args.token,
            private=args.private,
        )
    elif args.artifact == "oinvfold-protein-flex":
        convert_odesign_oinvfold_protein_flex_checkpoint(
            args.checkpoint,
            args.output_dir,
            sequence_designer=args.sequence_designer,
            dtype=dtype,
            repo_id=args.repo_id,
            token=args.token,
            private=args.private,
        )
    elif args.artifact == "oinvfold-protein-rigid":
        convert_odesign_oinvfold_protein_rigid_checkpoint(
            args.checkpoint,
            args.output_dir,
            sequence_designer=args.sequence_designer,
            dtype=dtype,
            repo_id=args.repo_id,
            token=args.token,
            private=args.private,
        )
    elif args.artifact == "dna-rigid":
        convert_odesign_dna_rigid_checkpoint(
            args.checkpoint,
            args.output_dir,
            sequence_designer=args.sequence_designer,
            dtype=dtype,
            repo_id=args.repo_id,
            token=args.token,
            private=args.private,
        )
    elif args.artifact == "rna-rigid":
        convert_odesign_rna_rigid_checkpoint(
            args.checkpoint,
            args.output_dir,
            sequence_designer=args.sequence_designer,
            dtype=dtype,
            repo_id=args.repo_id,
            token=args.token,
            private=args.private,
        )
    elif args.artifact == "oinvfold-rna-rigid":
        convert_odesign_oinvfold_rna_rigid_checkpoint(
            args.checkpoint,
            args.output_dir,
            sequence_designer=args.sequence_designer,
            dtype=dtype,
            repo_id=args.repo_id,
            token=args.token,
            private=args.private,
        )
    else:
        convert_odesign_ligand_rigid_checkpoint(
            args.checkpoint,
            args.output_dir,
            element_designer=args.element_designer,
            dtype=dtype,
            repo_id=args.repo_id,
            token=args.token,
            private=args.private,
        )


if __name__ == "__main__":
    main()
