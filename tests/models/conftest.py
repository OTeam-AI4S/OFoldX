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

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
import torch

from ofoldx import AutoModel, AutoProcessor, save_model
from ofoldx.data.structure import CoordinateEvidence, Structure, replace_coordinates


@pytest.fixture(scope="class", params=[torch.float32, torch.float64])
def floating_dtype(request: pytest.FixtureRequest) -> torch.dtype:
    return request.param


@pytest.fixture
def boltz2_config():
    from ofoldx.models.boltz2 import Boltz2Config  # a family still to migrate must not break collection

    def make_config():
        return Boltz2Config(
            {
                "single_size": 8,
                "pair_size": 8,
                "atom_hidden_size": 8,
                "atom_pair_hidden_size": 4,
                "fourier_embedding_size": 8,
                "num_distogram_bins": 4,
                "num_recycles": 1,
                "input_embeddings": {"num_atom_encoder_blocks": 1, "num_atom_encoder_attention_heads": 1},
                "trunk": {
                    "num_pairformer_blocks": 1,
                    "num_pair_attention_heads": 1,
                    "num_msa_blocks": 1,
                    "msa_size": 8,
                    "msa_attention_head_size": 4,
                    "num_msa_attention_heads": 1,
                    "msa_outer_product_hidden_size": 4,
                    "msa_triangle_attention_head_size": 4,
                    "num_msa_triangle_attention_heads": 1,
                    "trunk_triangle_attention_head_size": 4,
                    "num_trunk_triangle_attention_heads": 1,
                    "trunk_pair_dropout": 0,
                    "msa_dropout": 0,
                    "msa_pair_dropout": 0,
                },
                "template": {
                    "hidden_size": 8,
                    "num_blocks": 1,
                    "num_distogram_bins": 4,
                    "triangle_attention_head_size": 4,
                    "num_triangle_attention_heads": 1,
                    "dropout": 0,
                },
                "denoiser": {
                    "atom_hidden_size": 8,
                    "atom_pair_hidden_size": 4,
                    "num_query_atoms": 4,
                    "num_key_atoms": 4,
                    "num_atom_encoder_blocks": 1,
                    "num_atom_decoder_blocks": 1,
                    "num_token_encoder_blocks": 1,
                    "num_atom_attention_heads": 1,
                    "num_token_encoder_attention_heads": 1,
                    "num_conditioning_transitions": 2,
                },
                "confidence": {
                    "num_pairformer_blocks": 1,
                    "num_pair_attention_heads": 1,
                    "triangle_attention_head_size": 4,
                    "num_triangle_attention_heads": 1,
                    "num_distogram_bins": 4,
                    "num_plddt_bins": 4,
                    "num_pae_bins": 4,
                    "num_pde_bins": 4,
                    "pair_dropout": 0,
                },
            }
        )

    return make_config


@pytest.fixture
def esm_config():
    from ofoldx.models.esmfold2 import EsmFold2Config, EsmFold2ExperimentalConfig

    def make_config(experimental):
        config_type = EsmFold2ExperimentalConfig if experimental else EsmFold2Config
        return config_type(
            {
                "single_size": 16,
                "pair_size": 16,
                "num_recycles": 1,
                "input_embeddings": {
                    "atom_encoder": {
                        "atom_hidden_size": 8,
                        "token_hidden_size": 16,
                        "num_blocks": 1,
                        "num_attention_heads": 1,
                        "sliding_window_size": 8,
                        "num_spatial_rope_pairs_per_axis": 1,
                        "num_reference_space_rope_pairs": 1,
                    },
                },
                "esmc": {
                    "hidden_size": 8,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 1,
                    "intermediate_size": 16,
                    "max_position_embeddings": 16,
                },
                "language_model_encoder": {"enabled": False, "dropout": 0},
                "language_model_dropout": 0,
                "force_language_model_dropout": False,
                "use_msa_features": False,
                "msa_encoder": {"enabled": False},
                "folding_stack": {"num_blocks": 1},
                "parcae": {"num_coda_blocks": 0},
                "diffusion_structure_head": {
                    "num_distogram_bins": 4,
                    "denoiser": {
                        "atom_hidden_size": 8,
                        "token_hidden_size": 8,
                        "pair_size": 16,
                        "fourier_embedding_size": 8,
                        "num_atom_blocks": 1,
                        "num_atom_attention_heads": 1,
                        "num_token_encoder_blocks": 1,
                        "num_token_encoder_attention_heads": 1,
                    },
                },
                "confidence": {
                    "num_plddt_bins": 4,
                    "num_pae_bins": 4,
                    "num_pde_bins": 4,
                    "num_distogram_bins": 4,
                    "folding_stack": {"num_blocks": 1},
                },
            }
        )

    return make_config


@pytest.fixture
def mpnn_packer():
    from ofoldx.models.mpnn_packer import (
        MpnnPackerConfig,
        MpnnPackerModel,
        MpnnPackerPipeline,
        MpnnPackerProcessor,
        MpnnPackerProcessorConfig,
    )

    values = {
        "hidden_size": 8,
        "edge_size": 8,
        "num_encoder_blocks": 1,
        "num_decoder_blocks": 1,
        "num_neighbors": 3,
        "num_context_atoms": 1,
    }
    return MpnnPackerPipeline(
        model=MpnnPackerModel(MpnnPackerConfig(values)).cuda().eval(),
        processor=MpnnPackerProcessor(MpnnPackerProcessorConfig(num_context_atoms=1), device="cuda"),
    )


@pytest.fixture
def placed() -> Callable[..., Structure]:
    """``placed(system)``: every atom at its reference coordinates shifted 4 Å per component, evidence OBSERVED."""

    def build(system) -> Structure:
        reference, _ = system.reference_coordinates()
        owner = np.repeat(np.arange(len(system.component_symbol)), np.diff(system.component_atom_ptr))
        coordinates = reference + 4.0 * owner[:, None] * np.array([1.0, 0.0, 0.0])
        every = np.ones(len(owner), dtype=bool)
        structure, _ = replace_coordinates(
            Structure.unobserved(system),
            np.arange(len(owner)),
            coordinates,
            scope=every,
            evidence=CoordinateEvidence.OBSERVED,
        )
        return structure

    return build


@pytest.fixture
def native_repository_roundtrip():
    def roundtrip(model, processor, directory):
        save_model(directory, model=model, processor=processor)
        loaded = AutoModel.from_pretrained(directory, device="cpu", dtype=torch.float64, backend="eager")
        loaded_processor = AutoProcessor.from_pretrained(directory, device="cpu", dtype=torch.float64)
        return loaded, loaded_processor

    return roundtrip
