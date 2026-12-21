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

r"""Rotation updates for all-atom diffusion samplers."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from ofoldx.models.rfdiffusionaa.diffusion import Igso3, Slerp
from ofoldx.reference.igso3 import calculate_igso3


@pytest.fixture
def diffuser(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Igso3:
    table = calculate_igso3(num_sigma=8, num_omega=32, min_sigma=0.3, max_sigma=3.0, num_terms=32)
    artifact = tmp_path / "igso3.safetensors"
    save_file({name: torch.from_numpy(array).float() for name, array in table.items()}, artifact)
    monkeypatch.setenv("OFOLDX_IGSO3_ARTIFACT", str(artifact))
    return Igso3(
        num_timesteps=10,
        min_rotation_sigma=0.02,
        max_rotation_sigma=1.5,
        min_rotation_beta=1.5,
        max_rotation_beta=2.5,
    )


class TestIgso3:
    def test_inference_coefficient(self, diffuser: Igso3) -> None:
        time = torch.tensor([0.2, 0.8], dtype=torch.float64, requires_grad=True)
        variance = (0.02 + 1.5 * time + 0.5 * time.square()).square()
        expected = torch.autograd.grad(variance.sum(), time)[0].sqrt()
        with torch.inference_mode():
            torch.testing.assert_close(diffuser.diffusion_coefficient(time), expected)

    def test_single_vector_per_step(self, diffuser: Igso3) -> None:
        vectors = torch.tensor([[0.2, 0.0, 0.0], [0.0, 0.3, 0.0]], dtype=torch.float64)
        expected = torch.zeros_like(vectors)
        expected[0, 0] = diffuser.score_norm(2, 0.2)
        expected[1, 1] = diffuser.score_norm(5, 0.3)
        torch.testing.assert_close(diffuser.score_vec([2, 5], vectors), expected)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
    def test_masked_frames(self, diffuser: Igso3, dtype: torch.dtype) -> None:
        coordinates = torch.tensor([[[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]], dtype=dtype)
        perturbed, rotations = diffuser.diffuse_frames(
            coordinates, timesteps=[5], diffusion_mask=torch.tensor([True]), generator=torch.Generator().manual_seed(42)
        )
        torch.testing.assert_close(perturbed, coordinates[:, None])
        assert rotations.dtype == dtype

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
    def test_masked_rotations(self, diffuser: Igso3, dtype: torch.dtype) -> None:
        rotations = torch.eye(3, dtype=dtype).repeat(3, 1, 1)
        mask = torch.tensor([True, False, True])
        expected = diffuser.reverse_sample(rotations, rotations, 5, generator=torch.Generator().manual_seed(42))
        expected[mask] = rotations[mask]
        actual = diffuser.reverse_sample(
            rotations, rotations, 5, mask=mask, generator=torch.Generator().manual_seed(42)
        )
        torch.testing.assert_close(actual, expected.to(dtype))


class TestSlerp:
    def test_omitted_mask(self) -> None:
        coordinates = torch.tensor([[[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]], dtype=torch.float64)
        diffuser = Slerp(num_timesteps=2)
        expected = diffuser.diffuse_frames(
            coordinates, diffusion_mask=torch.tensor([False]), generator=torch.Generator().manual_seed(42)
        )
        actual = diffuser.diffuse_frames(coordinates, generator=torch.Generator().manual_seed(42))
        torch.testing.assert_close(actual, expected)
