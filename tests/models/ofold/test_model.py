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

r"""Behavior of ofoldx.models.ofold.model."""

from __future__ import annotations

import pytest
import torch

from ofoldx.models.ofold import OFoldModel, OFoldProcessor, OFoldTfgGuidance
from ofoldx.models.training import coordinate_batch
from tests.modules import require_oops


class TestOFoldModel:
    @pytest.mark.parametrize(
        ("moe", "msa_row_gate", "diffusion_loop"),
        [
            (None, None, None),
            (
                {"num_experts": 4, "top_k": 2, "hidden_divisor": 2},
                {"hidden_size": 8, "uniform_floor": 0.1},
                {"sigma_threshold": 16.0, "eval_passes": 2, "train_min_passes": 1, "train_max_passes": 3},
            ),
        ],
        ids=["base", "medium"],
    )
    @pytest.mark.parametrize(
        ("device", "backend"),
        [
            ("cpu", "eager"),
            pytest.param(
                "cuda", "oops", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
            ),
        ],
    )
    def test_ragged_training(self, peptide, ofold_config, moe, msa_row_gate, diffusion_loop, device, backend):
        if backend == "oops":
            require_oops("routed_swiglu", "moe_dispatch", "moe_combine", "grouped_mm")
        config = ofold_config(
            moe=moe,
            diffusion_loop=diffusion_loop,
            trunk={"num_pairformer_blocks": 1, "num_msa_stages": 2, "msa_row_gate": msa_row_gate},
        )
        model = OFoldModel(config).to(device).train().set_backend(backend)
        model.gradient_checkpointing_enable()
        processor = OFoldProcessor.from_model(model, device=device)
        structures = (peptide("ALA", "GLY"), peptide("ALA", "GLY", "SER"))
        samples = []
        for structure in structures:
            prepared, target = processor.prepare(structure, target=structure)
            samples.append((prepared.features, target))
        batch = coordinate_batch(samples)
        generator = torch.Generator(device=device).manual_seed(1016)
        result = model(**batch["input"], compute_auxiliary_heads=False, generator=generator)
        assert torch.isfinite(result.coordinates).all()
        result.coordinates.sum().backward()

    @pytest.mark.parametrize("moe", [None, {"num_experts": 2, "top_k": 1, "hidden_divisor": 2}])
    def test_tfg_sampling(self, peptide, ofold_config, moe):
        config = ofold_config(moe=moe, trunk={"num_pairformer_blocks": 1, "num_msa_stages": 1})
        model = OFoldModel(config).eval().set_backend("eager")
        features = OFoldProcessor.from_model(model).prepare_input(peptide("ALA", "GLY"), tfg_guidance=True).features
        guidance = OFoldTfgGuidance(
            rho=0.025,
            num_inner_steps=1,
            num_projection_inner_steps=1,
            num_projection_outer_steps=1,
        )
        output = model.sample(
            features,
            num_samples=1,
            num_sampling_steps=1,
            tfg_guidance=guidance,
            generator=torch.Generator().manual_seed(1016),
        )
        assert torch.isfinite(output.coordinates).all()

    @torch.inference_mode()
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
    def test_multi_dtype_sampling(self, peptide, ofold_config, dtype):
        config = ofold_config(
            moe={"num_experts": 2, "top_k": 1, "hidden_divisor": 2},
            trunk={"num_pairformer_blocks": 1, "num_msa_stages": 1},
            sampler={"max_noise_level": 1.0},
        )
        model = OFoldModel(config).to(dtype).eval().set_backend("eager")
        features = OFoldProcessor.from_model(model, dtype=dtype).prepare_input(peptide("ALA", "GLY")).features
        output = model.sample(
            features,
            num_samples=1,
            num_sampling_steps=1,
            generator=torch.Generator().manual_seed(1016),
        )
        assert output.coordinates.dtype == dtype
        assert torch.isfinite(output.coordinates).all()
        assert torch.isfinite(output.plddt_logits).all()
