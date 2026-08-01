# OFoldX
# Copyright (C) 2026-Present  Valhalla Technology

# This file is part of OFoldX.

# OFoldX is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

# OFoldX is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.

# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

# For additional terms and clarifications, please refer to our License FAQ at:
# <https://ofoldx.valtech.ai/about/license-faq/>.

from __future__ import annotations

import pytest
import torch

from ofoldx.modules.diffusion.embedding import GaussianFourierProjection, get_timestep_embedding


class TestDiffusionEmbedding:
    def test_fourier_projection_shape_and_gradients(self) -> None:
        torch.manual_seed(1016)
        module = GaussianFourierProjection(embedding_size=8, scale=2.0)
        noise = torch.tensor([0.0, 0.5, 1.0], requires_grad=True)
        output = module(noise)
        assert output.shape == (3, 8)
        assert not module.W.requires_grad
        grad = torch.autograd.grad(output.sum(), noise)[0]
        assert torch.isfinite(grad).all()

    def test_timestep_embedding_dispatch(self) -> None:
        noise = torch.tensor([0.0, 1.0])
        assert get_timestep_embedding("sinusoidal", 8)(noise).shape == (2, 8)
        assert get_timestep_embedding("fourier", 8)(noise).shape == (2, 8)
        with pytest.raises(NotImplementedError):
            get_timestep_embedding("unknown", 8)
