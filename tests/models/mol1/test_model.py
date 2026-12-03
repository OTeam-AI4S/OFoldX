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

r"""Behavior of ofoldx.models.mol1.model."""

from __future__ import annotations

import pytest
import torch

from ofoldx.models.mol1 import Mol1Model, Mol1Processor


class TestMol1Model:
    @torch.inference_mode()
    def test_repository_roundtrip(self, mol1_config, native_repository_roundtrip, peptide, tmp_path):
        model = Mol1Model(mol1_config).double().eval().set_backend("eager")
        processor = Mol1Processor.from_model(model, dtype=torch.float64)
        loaded, loaded_processor = native_repository_roundtrip(model, processor, tmp_path / "mol1")
        assert isinstance(loaded, Mol1Model)
        assert isinstance(loaded_processor, Mol1Processor)

        features = loaded_processor.prepare_input(peptide("GLY", "ALA")).features
        expected = model.sample(
            features, num_samples=1, num_sampling_steps=1, generator=torch.Generator().manual_seed(1016)
        )
        actual = loaded.sample(
            features, num_samples=1, num_sampling_steps=1, generator=torch.Generator().manual_seed(1016)
        )
        torch.testing.assert_close(actual.coordinates, expected.coordinates)
        torch.testing.assert_close(actual.plddt_logits, expected.plddt_logits)

    @torch.inference_mode()
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
    def test_multi_dtype_sampling(self, mol1_config, peptide, dtype):
        mol1_config.sampler.max_noise_level = 1.0
        model = Mol1Model(mol1_config).to(dtype).eval().set_backend("eager")
        features = Mol1Processor.from_model(model, dtype=dtype).prepare_input(peptide("GLY", "ALA")).features
        output = model.sample(
            features,
            num_samples=1,
            num_sampling_steps=1,
            generator=torch.Generator().manual_seed(1016),
        )
        assert output.coordinates.dtype == dtype
        assert output.plddt_logits.dtype == dtype
        assert torch.isfinite(output.coordinates).all()
        assert torch.isfinite(output.plddt_logits).all()
