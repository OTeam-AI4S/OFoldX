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

r"""Behavior of ofoldx.models.ofoldna.model."""

from __future__ import annotations

import pytest
import torch

from ofoldx.models.ofoldna import OFoldNAModel, OFoldNAProcessor, OFoldNATfgGuidance


class TestOFoldNAModel:
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
    @pytest.mark.parametrize("use_tfg", [False, True])
    def test_multi_dtype_sampling(self, peptide, ofoldna_config, dtype, use_tfg):
        config = ofoldna_config(sampler={"max_noise_level": 1.0})
        model = OFoldNAModel(config).to(dtype).eval().set_backend("eager")
        processor = OFoldNAProcessor.from_model(model, dtype=dtype)
        features = processor.prepare_input(peptide("ALA", "GLY"), tfg_guidance=use_tfg).features
        guidance = (
            OFoldNATfgGuidance(
                rho=0.025,
                num_inner_steps=1,
                num_projection_inner_steps=1,
                num_projection_outer_steps=1,
            )
            if use_tfg
            else None
        )
        output = model.sample(
            features,
            num_samples=1,
            num_sampling_steps=1,
            tfg_guidance=guidance,
            generator=torch.Generator().manual_seed(1016),
        )
        for tensor in (output.coordinates, output.plddt_logits, output.secondary_structure_logits):
            assert tensor.dtype == dtype
            assert torch.isfinite(tensor).all()
