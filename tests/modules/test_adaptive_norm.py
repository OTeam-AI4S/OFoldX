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
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

# For additional terms and clarifications, please refer to our License FAQ at:
# <https://ofoldx.valtech.ai/about/license-faq/>.

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from ofoldx.modules.adaptive_norm import AdaptiveLayerNorm


class TestAdaptiveLayerNorm:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("conditioning_shape", [(2, 5, 3), (5, 3), (2, 1, 3)])
    def test_forward_and_gradients(self, dtype: torch.dtype, conditioning_shape: tuple[int, ...]) -> None:
        torch.manual_seed(1016)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tol = 1e-10 if dtype == torch.float64 else 1e-3
        module = AdaptiveLayerNorm(4, 3).to(device=device, dtype=dtype)
        hidden = torch.randn(2, 5, 4, device=device, dtype=dtype, requires_grad=True)
        conditioning = torch.randn(*conditioning_shape, device=device, dtype=dtype, requires_grad=True)

        actual = module(hidden, conditioning)
        normalized_hidden = F.layer_norm(hidden, (4,))
        normalized_conditioning = F.layer_norm(
            conditioning,
            (3,),
            module.conditioning_norm.weight,
            eps=module.conditioning_norm.eps,
        )
        scale, shift = F.linear(normalized_conditioning, module.conditioning_projection.weight).chunk(2, dim=-1)
        expected = torch.sigmoid(scale + module.conditioning_scale_bias) * normalized_hidden + shift
        torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)

        operands = (hidden, conditioning, *module.parameters())
        cotangent = torch.randn_like(actual)
        torch.testing.assert_close(
            torch.autograd.grad(actual, operands, cotangent),
            torch.autograd.grad(expected, operands, cotangent),
            rtol=tol,
            atol=tol,
        )
