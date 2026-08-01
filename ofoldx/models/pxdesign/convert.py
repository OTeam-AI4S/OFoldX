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

r"""Checkpoint conversion for PXDesign."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import Any, TypeAlias, cast

import torch
from torch import Tensor, nn

from ...data.tokenization import TOKEN_INDEX
from ...errors import RequestRef, SourceRef, fail
from ..alphafold2 import (
    AlphaFold2InitialGuessPipeline,
    AlphaFold2InitialGuessProcessor,
    AlphaFold2Model,
    AlphaFold2MsaConfig,
    AlphaFold2Pipeline,
    AlphaFold2Processor,
    convert_alphafold2_initial_guess_model,
    convert_alphafold2_model,
)
from ..convert import (
    ConvertConfig,
    canonical_word_embeddings,
    save_repository,
    translate_target_state,
)
from ..proteinmpnn import ProteinMpnnPipeline, ProteinMpnnProcessor, convert_proteinmpnn_model
from ..protenix import (
    ProtenixModel,
    ProtenixPipeline,
    ProtenixProcessor,
    ProtenixStructureConditionModel,
    ProtenixStructureConditionPipeline,
    ProtenixStructureConditionProcessor,
    convert_protenix_model,
)
from .config import PxDesignConfig
from .model import PxDesignModel
from .pipeline import PxDesignBackbonePipeline, PxDesignPipeline
from .processor import PxDesignProcessor

_ReferenceKey: TypeAlias = str | tuple[str, ...]
_ReferenceValue: TypeAlias = Tensor | tuple[Tensor, ...]

#: The official residue plane's rows, in canonical spelling: 21 protein classes, the five RNA and five DNA standard
#: bases, then the gap. The official plane carries four more columns after them; the design flag is the first.
_SOURCE_TOKENS: tuple[str, ...] = (
    *"ARNDCQEGHILKMFPSTWYVX",
    *(f"RNA_{base}" for base in "AGCUN"),
    *(f"DNA_{base}" for base in "AGCTN"),
    "-",
)
#: Width of the official residue plane (its 32 rows and the four columns after them, the design flag first), and of
#: the token columns that follow it (pLDDT, hotspot and the two added condition one-hots).
_SOURCE_RESIDUE_SIZE = 36
_SOURCE_ADDITIONAL_CONDITION_SIZE = 4
_SUFFIX_SIZE = 2 + 2 * _SOURCE_ADDITIONAL_CONDITION_SIZE

_CONDITION_ATOM_PREFIXES = tuple(
    f"condition_embeddings.{child}."
    for child in ("atom_conditioner", "atom_pair_encoder", "atom_pair_bias_projection", "atom_encoder")
)

# The Protenix atom attention encoder or decoder that holds each local-atom child of the input embeddings
# and the coordinate denoiser. The children split one Protenix module by concern; the prefixes they keep
# resolve in ``atom_stack_reference_key`` and ``_replace_atom_key``.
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


class PxDesignConvertConfig(ConvertConfig):
    r"""Configuration for converting released PXDesign checkpoints into OFoldX repositories."""

    proteinmpnn_checkpoint_path: str | None = None
    alphafold2_checkpoint_path: str | None = None
    protenix_checkpoint_path: str | None = None
    protenix_structure_checkpoint_path: str | None = None


def convert_pxdesign_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    proteinmpnn_checkpoint_path: str | PathLike[str] | None = None,
    alphafold2_checkpoint_path: str | PathLike[str] | None = None,
    protenix_checkpoint_path: str | PathLike[str] | None = None,
    protenix_structure_checkpoint_path: str | PathLike[str] | None = None,
    map_location: str | torch.device = "cpu",
    repo_id: str | None = None,
    push_to_hub: bool | None = None,
    token: str | None = None,
    private: bool = False,
) -> None:
    r"""
    Convert a PXDesign checkpoint and write either the standalone backbone repository or the
    complete six-component PXDesign repository.

    Args:
        checkpoint_path: Released PXDesign-d checkpoint.
        output_dir: Destination local repository.
        proteinmpnn_checkpoint_path: Released ProteinMPNN ``v_48_020`` checkpoint. Omit all
            companion checkpoints to convert only ``PxDesignBackbonePipeline``.
        alphafold2_checkpoint_path: Official AlphaFold parameters containing ``model_1_ptm``.
        protenix_checkpoint_path: ``protenix_base_default_v0.5.0`` checkpoint.
        protenix_structure_checkpoint_path: ``protenix_mini_tmpl_v0.5.0`` checkpoint.
        map_location: Device mapping used to load the PXDesign-d checkpoint.
        repo_id: Optional destination Hub repository.
        push_to_hub: Whether to upload to ``repo_id``. Defaults to uploading whenever ``repo_id`` is given.
        token: Optional Hub token for destination upload.
        private: Whether a newly created destination repository is private.
    """
    companions = {
        "proteinmpnn_checkpoint_path": proteinmpnn_checkpoint_path,
        "alphafold2_checkpoint_path": alphafold2_checkpoint_path,
        "protenix_checkpoint_path": protenix_checkpoint_path,
        "protenix_structure_checkpoint_path": protenix_structure_checkpoint_path,
    }
    if all(path is None for path in companions.values()):
        backbone_model = convert_pxdesign_model(checkpoint_path, map_location=map_location)
        save_repository(
            PxDesignBackbonePipeline(
                model=backbone_model,
                processor=PxDesignProcessor.from_model(backbone_model),
            ),
            output_dir,
            repo_id=repo_id,
            push_to_hub=push_to_hub,
            token=token,
            private=private,
        )
        return
    for name, path in companions.items():
        if path is None:
            fail("value_invalid", RequestRef(name, "None"))
    assert proteinmpnn_checkpoint_path is not None
    assert alphafold2_checkpoint_path is not None
    assert protenix_checkpoint_path is not None
    assert protenix_structure_checkpoint_path is not None

    backbone_model = convert_pxdesign_model(
        checkpoint_path,
        map_location=map_location,
    )
    proteinmpnn_model = convert_proteinmpnn_model(
        proteinmpnn_checkpoint_path,
        expected_noise_level=0.2,
    )
    af2_complex_model = convert_alphafold2_initial_guess_model(
        alphafold2_checkpoint_path,
    )
    af2_binder_model = cast(
        AlphaFold2Model,
        convert_alphafold2_model(
            alphafold2_checkpoint_path,
            model_name="model_1_ptm",
            msa_config=AlphaFold2MsaConfig(
                {
                    "max_msa_clusters": 1,
                    "max_extra_msa": 0,
                    "resample_msa_in_recycling": False,
                    "masked_msa_enabled": False,
                }
            ),
        ),
    )
    _own_parameter_storage(af2_complex_model)
    _own_parameter_storage(af2_binder_model)
    protenix_model = cast(
        ProtenixModel,
        convert_protenix_model(
            Path(protenix_checkpoint_path),
            variant="protenix_base_default_v0.5.0",
        ),
    )
    protenix_model.config.mc_dropout_apply_rate = 0.0
    protenix_structure_model = cast(
        ProtenixStructureConditionModel,
        convert_protenix_model(
            Path(protenix_structure_checkpoint_path),
            variant="protenix_mini_tmpl_v0.5.0",
        ),
    )
    save_repository(
        PxDesignPipeline(
            backbone=PxDesignBackbonePipeline(
                model=backbone_model,
                processor=PxDesignProcessor.from_model(backbone_model),
            ),
            inverse_folder=ProteinMpnnPipeline(
                model=proteinmpnn_model,
                processor=ProteinMpnnProcessor.from_model(proteinmpnn_model),
            ),
            complex_folder=AlphaFold2InitialGuessPipeline(
                model=af2_complex_model,
                processor=AlphaFold2InitialGuessProcessor.from_model(af2_complex_model),
            ),
            binder_folder=AlphaFold2Pipeline(
                model=af2_binder_model,
                processor=AlphaFold2Processor.from_model(af2_binder_model),
            ),
            protenix_folder=ProtenixPipeline(
                model=protenix_model,
                processor=ProtenixProcessor.from_model(protenix_model),
            ),
            structure_conditioned_folder=ProtenixStructureConditionPipeline(
                model=protenix_structure_model,
                processor=ProtenixStructureConditionProcessor.from_model(protenix_structure_model),
            ),
        ),
        output_dir,
        repo_id=repo_id,
        push_to_hub=push_to_hub,
        token=token,
        private=private,
    )


def convert_pxdesign_model(
    checkpoint_path: str | PathLike[str],
    *,
    config: PxDesignConfig | None = None,
    map_location: str | torch.device = "cpu",
) -> PxDesignModel:
    r"""Build a PXDesign model and load an official v0.1 checkpoint."""
    checkpoint = torch.load(Path(checkpoint_path).expanduser(), map_location=map_location, weights_only=True)
    config = PxDesignConfig() if config is None else config
    with torch.device("meta"):
        model = PxDesignModel(config)
    state_dict = translate_pxdesign_state(model, checkpoint)
    model.load_state_dict(state_dict, strict=True, assign=True)
    model.eval()
    return model


def translate_pxdesign_state(
    model: nn.Module,
    reference_state: Mapping[str, Any],
) -> dict[str, Tensor]:
    r"""Translate every official tensor to one exact native model tensor."""
    extracted = _extract_reference_state(reference_state)
    converted = translate_target_state(
        model, extracted, _pxdesign_reference_key, _lookup_reference_value, _transform_reference_value
    )

    expected_reference_keys: set[str] = set()
    for model_key in model.state_dict():
        reference_key = _pxdesign_reference_key(model_key)
        expected_reference_keys.update(reference_key if isinstance(reference_key, tuple) else (reference_key,))
    unexpected = sorted(set(extracted) - expected_reference_keys)
    if unexpected:
        raise RuntimeError(
            "checkpoint translation failed\n"
            f"unexpected: {len(unexpected)}\n" + "\n".join(f"  unexpected {key}" for key in unexpected[:20])
        )
    return converted


def _extract_reference_state(checkpoint_or_state_dict: Mapping[str, Any]) -> dict[str, Tensor]:
    state = checkpoint_or_state_dict.get("model", checkpoint_or_state_dict)
    if not isinstance(state, Mapping):
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="model"))
    normalized = {}
    for key, value in state.items():
        normalized_key = key.removeprefix("module.")
        if normalized_key in normalized:
            fail(
                "checkpoint_invalid", SourceRef("checkpoint", 0, item=normalized_key)
            )  # keys collide after removing the module. prefix
        normalized[normalized_key] = value
    return normalized


def _pxdesign_reference_key(model_key: str) -> _ReferenceKey:
    if model_key.startswith("condition_embeddings.input_projection."):
        parameter = model_key.removeprefix("condition_embeddings.input_projection.")
        prefix = "design_condition_embedder.input_embedder.input_map."
        if parameter == "bias":
            return prefix + "bias", prefix + "weight"
        return prefix + parameter
    if model_key.startswith("condition_embeddings.template_embedder.embedding."):
        return "design_condition_embedder.condition_template_embedder.embedder." + model_key.removeprefix(
            "condition_embeddings.template_embedder.embedding."
        )
    if model_key.startswith(_CONDITION_ATOM_PREFIXES):
        # The local-atom condition stack mirrors the Protenix input embeddings under the design embedder.
        reference_key = _reference_key("input_embeddings." + model_key.removeprefix("condition_embeddings."))
        source = "input_embedder.atom_attention_encoder."
        target = "design_condition_embedder.input_embedder.atom_attention_encoder."
        if isinstance(reference_key, tuple):
            return tuple(target + key[len(source) :] if key.startswith(source) else key for key in reference_key)
        return target + reference_key[len(source) :] if reference_key.startswith(source) else reference_key
    if model_key.startswith("coordinate_denoiser."):
        return _reference_key(model_key)
    return model_key


def _reference_key(model_key: str) -> _ReferenceKey:
    r"""Return the released PxDesign checkpoint key for an OFoldX model key."""
    key = _replace_atom_module_key(model_key)
    key = _replace_top_level(key)
    key = _replace_token_stack_key(key)
    key = _replace_denoiser_key(key)
    key = _atom_stack_reference_key(key)
    key = _replace_atom_key(key)
    key = _replace_attention_key(key)
    key = _replace_attention_projection_key(key)
    key = _replace_transition_key(key)
    return _conditioned_norm_reference_key(key)


def _lookup_reference_value(reference_state: Mapping[str, Tensor], reference_key: _ReferenceKey) -> _ReferenceValue:
    r"""Read the source tensor or tensors named by one target key."""
    if isinstance(reference_key, tuple):
        return tuple(reference_state[key] for key in reference_key)
    return reference_state[reference_key]


def _transform_reference_value(model_key: str, reference_value: _ReferenceValue) -> Tensor:
    r"""Apply tensor transforms required by the released PxDesign format."""
    if isinstance(reference_value, tuple):
        if model_key == "condition_embeddings.input_projection.bias":
            bias, weight = reference_value
            first = weight[..., -2 * _SOURCE_ADDITIONAL_CONDITION_SIZE]
            second = weight[..., -_SOURCE_ADDITIONAL_CONDITION_SIZE]
            return torch.stack((bias, first, second)).sum(dim=0)
        if model_key.endswith(".conditioning_projection.weight"):
            return torch.cat(reference_value, dim=0)
        raise RuntimeError(f"unexpected multi-tensor reference mapping for {model_key}")

    if model_key == "condition_embeddings.input_projection.weight":
        return _convert_condition_input_axis(reference_value)
    if model_key.endswith(".noise_embedding.projection.weight") and reference_value.dim() == 1:
        return reference_value.unsqueeze(-1)
    return reference_value


def _convert_condition_input_axis(source: Tensor) -> Tensor:
    r"""
    Regenerate the condition projection's residue columns from the official plane onto the 72 canonical classes,
    keeping its design column: the official plane states a generated token as its unknown protein
    class and the flag together, where the native features state the flag alone.
    The two fixed condition vectors contribute to the converted bias.
    """
    plane = _SOURCE_RESIDUE_SIZE + _SUFFIX_SIZE
    prefix, residue, suffix = source[..., :-plane], source[..., -plane:-_SUFFIX_SIZE], source[..., -_SUFFIX_SIZE:]
    size = len(_SOURCE_TOKENS)
    (classes,) = canonical_word_embeddings(residue[..., :size], vocabulary=_SOURCE_TOKENS, dim=-1)
    unknown = _SOURCE_TOKENS.index("X")
    classes[..., TOKEN_INDEX["OTHER"]] = classes[..., TOKEN_INDEX["X"]]
    design = residue[..., size : size + 1] - residue[..., unknown : unknown + 1]
    return torch.cat((prefix, classes, design, suffix[..., :2]), dim=-1)


def _own_parameter_storage(model: nn.Module) -> None:
    r"""Give every converted parameter independent contiguous storage for safetensors."""
    owned = {
        name: tensor.detach().clone(memory_format=torch.contiguous_format)
        for name, tensor in model.state_dict().items()
    }
    model.load_state_dict(owned, strict=True, assign=True)


def _token_transformer_reference_key(key: str) -> str:
    r"""Map a pair-biased token encoder to its released block parameter names."""
    rules = (
        (r"\.pair_norms\.(\d+)\.", r".blocks.\1.attention_pair_bias.layernorm_z."),
        (r"\.bias_projections\.(\d+)\.", r".blocks.\1.attention_pair_bias.linear_nobias_z."),
        (r"\.blocks\.(\d+)\.transition\.", r".blocks.\1.conditioned_transition_block."),
        (r"\.blocks\.(\d+)\.conditioned_norm\.", r".blocks.\1.attention_pair_bias.layernorm_a."),
        (r"\.blocks\.(\d+)\.attention\.", r".blocks.\1.attention_pair_bias.attention."),
        (r"\.blocks\.(\d+)\.output_gate_projection\.", r".blocks.\1.attention_pair_bias.linear_a_last."),
    )
    for pattern, replacement in rules:
        key = re.sub(pattern, replacement, key)
    return key


def _atom_stack_reference_key(key: str) -> str:
    r"""Rewrite an OFoldX atom-stack key to the released checkpoint layout."""
    block = r".atom_transformer.diffusion_transformer.blocks.\1"
    block_path = r"\.atom_transformer\.transformer\.blocks\.(\d+)\."
    rules = [
        (r"\.atom_pair_bias_projection\.pair_norms\.(\d+)\.", block + r".attention_pair_bias.layernorm_z."),
        (
            r"\.atom_pair_bias_projection\.bias_projections\.(\d+)\.",
            block + r".attention_pair_bias.linear_nobias_z.",
        ),
        (block_path + r"transition\.", block + r".conditioned_transition_block."),
        (block_path + r"conditioned_norm\.", block + r".attention_pair_bias.layernorm_a."),
        (block_path + r"key_value_norm\.", block + r".attention_pair_bias.layernorm_kv."),
        (block_path + r"attention\.", block + r".attention_pair_bias.attention."),
        (block_path + r"output_gate_projection\.", block + r".attention_pair_bias.linear_a_last."),
    ]
    for pattern, replacement in rules:
        key = re.sub(pattern, replacement, key)
    return key


def _conditioned_norm_reference_key(key: str) -> str | tuple[str, ...]:
    r"""Rewrite an OFoldX conditioned-normalization key, splitting fused projections into reference tensors."""
    if key.endswith(".conditioning_projection.weight"):
        base = key[: -len("conditioning_projection.weight")]
        return (base + "linear_s.weight", base + "linear_nobias_s.weight")
    if key.endswith(".conditioning_scale_bias"):
        base = key[: -len("conditioning_scale_bias")]
        return base + "linear_s.bias"
    for source, target in {
        ".hidden_norm.": ".layernorm_a.",
        ".conditioning_norm.": ".layernorm_s.",
        ".gate_projection.": ".linear_s.",
        ".shift_projection.": ".linear_nobias_s.",
    }.items():
        key = key.replace(source, target)
    return key


def _replace_top_level(key: str) -> str:
    replacements = {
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


def _replace_attention_key(key: str) -> str:
    return _replace_many(
        key,
        {
            ".pair_attention.": ".attention_pair_bias.",
            ".hidden_norm.": ".layernorm_a.",
            ".atom_norm.": ".layernorm_a.",
            ".key_value_norm.": ".layernorm_kv.",
            ".attention_pair_bias.pair_norm.": ".attention_pair_bias.layernorm_z.",
            ".attention_pair_bias.bias_projection.": ".attention_pair_bias.linear_nobias_z.",
            ".attention_pair_bias.conditioning_gate_projection.": ".attention_pair_bias.linear_a_last.",
        },
    )


def _replace_attention_projection_key(key: str) -> str:
    return _replace_many(
        key,
        {
            "relative_position_encoding.output_projection.": "relative_position_encoding.linear_no_bias.",
            ".diffusion_conditioning.relpe.output_projection.": ".diffusion_conditioning.relpe.linear_no_bias.",
            ".fourier_embedding.frequency": ".fourier_embedding.w",
            ".fourier_embedding.phase": ".fourier_embedding.b",
            ".attention.projection.query_projection.": ".attention.linear_q.",
            ".attention.projection.key_projection.": ".attention.linear_k.",
            ".attention.projection.value_projection.": ".attention.linear_v.",
            ".attention.projection.output_projection.": ".attention.linear_o.",
            ".attention.projection.gate_projection.": ".attention.linear_g.",
            ".mha.query_projection.": ".mha.linear_q.",
            ".mha.key_projection.": ".mha.linear_k.",
            ".mha.value_projection.": ".mha.linear_v.",
            ".mha.output_projection.": ".mha.linear_o.",
            ".mha.gate_projection.": ".mha.linear_g.",
            ".relative_position_encoding.output_projection.": ".relative_position_encoding.linear_no_bias.",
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


def main(argv: Sequence[str] | None = None) -> None:
    r"""
    Run PXDesign checkpoint conversion from the command line.

    Omit companion checkpoints to convert only the standalone ``PxDesignBackbonePipeline`` repository.
    """
    config = PxDesignConvertConfig()
    config.parse(args=argv)
    if not config.checkpoint_path or not config.output_dir:
        raise ValueError("Both --checkpoint_path and --output_dir are required")
    convert_pxdesign_checkpoint(
        config.checkpoint_path,
        config.output_dir,
        proteinmpnn_checkpoint_path=config.proteinmpnn_checkpoint_path or None,
        alphafold2_checkpoint_path=config.alphafold2_checkpoint_path or None,
        protenix_checkpoint_path=config.protenix_checkpoint_path or None,
        protenix_structure_checkpoint_path=config.protenix_structure_checkpoint_path or None,
        repo_id=config.repo_id,
        push_to_hub=config.push_to_hub,
        token=config.token,
        private=config.private,
    )


if __name__ == "__main__":
    main()
