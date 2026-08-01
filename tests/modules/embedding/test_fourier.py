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

r"""Behaviour of ofoldx.modules.embedding.fourier: frozen periodic Fourier feature embeddings."""

from __future__ import annotations

import pytest
import torch

from ofoldx.modules.embedding.fourier import FrozenFourierEmbedding

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


class TestFrozenFourierEmbedding:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_bounded_features_and_gradients(self, dtype: torch.dtype) -> None:
        embedding = FrozenFourierEmbedding(6).to(dtype=dtype)
        assert not embedding.projection.weight.requires_grad
        assert not embedding.projection.bias.requires_grad

        times = torch.linspace(-1.0, 2.0, 4, dtype=dtype, requires_grad=True)
        output = embedding(times)
        assert output.shape == (4, 6) and output.dtype == dtype
        assert bool((output.abs() <= 1.0).all())

        grad = torch.autograd.grad(output.float().sum(), times)[0]
        assert torch.isfinite(grad).all()
