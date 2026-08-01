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

import pytest
import torch
import torch.nn.functional as F

from ofoldx.modules.adaptive_norm import AdaptiveLayerNorm


class TestAdaptiveLayerNorm:
    @pytest.mark.parametrize(
        ("backend", "dtype", "conditioning_shape"),
        [
            ("eager", torch.float32, (2, 5, 3)),
            ("auto", torch.float64, (2, 5, 3)),
            ("auto", torch.float32, (5, 3)),
            ("auto", torch.float32, (2, 1, 3)),
        ],
    )
    def test_forward_and_gradients(self, backend: str, dtype: torch.dtype, conditioning_shape: tuple[int, ...]) -> None:
        torch.manual_seed(1016)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        module = AdaptiveLayerNorm(4, 3, backend=backend).to(device=device, dtype=dtype)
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
        torch.testing.assert_close(actual, expected)

        operands = (hidden, conditioning, *module.parameters())
        cotangent = torch.randn_like(actual)
        torch.testing.assert_close(
            torch.autograd.grad(actual, operands, cotangent), torch.autograd.grad(expected, operands, cotangent)
        )

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    @pytest.mark.parametrize("amp_dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("input_dtype", [None, torch.float32], ids=["amp-input", "fp32-input"])
    def test_autocast_preserves_normalization(self, amp_dtype: torch.dtype, input_dtype: torch.dtype | None) -> None:
        if amp_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            pytest.skip("CUDA device does not support BF16")
        dtype = amp_dtype if input_dtype is None else input_dtype
        module = AdaptiveLayerNorm(16, 16, backend="auto").cuda()
        eager_module = AdaptiveLayerNorm(16, 16, backend="eager").cuda()
        with torch.no_grad():
            module.conditioning_projection.weight.zero_()
        eager_module.load_state_dict(module.state_dict())

        # Large common mean where naive half-precision second moments suffer catastrophic cancellation.
        hidden = torch.tensor([[100.0, 101.0] * 8], device="cuda", dtype=dtype, requires_grad=True)
        eager_hidden = hidden.detach().clone().requires_grad_()
        conditioning = torch.ones(1, 16, device="cuda", dtype=dtype, requires_grad=True)
        eager_conditioning = conditioning.detach().clone().requires_grad_()

        with torch.autocast("cuda", dtype=amp_dtype):
            actual = module(hidden, conditioning)
            eager = eager_module(eager_hidden, eager_conditioning)
        assert actual.dtype == eager.dtype == amp_dtype
        expected = (0.5 * F.layer_norm(hidden.to(amp_dtype).float(), (16,))).to(amp_dtype)
        tol = 2e-2 if amp_dtype == torch.bfloat16 else 5e-3
        torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)
        torch.testing.assert_close(actual, eager, rtol=tol, atol=tol)
        cotangent = torch.randn_like(actual)
        actual_grads = torch.autograd.grad(actual, (hidden, conditioning, *module.parameters()), cotangent)
        eager_grads = torch.autograd.grad(
            eager, (eager_hidden, eager_conditioning, *eager_module.parameters()), cotangent
        )
        assert actual_grads[0].dtype == dtype and actual_grads[2].dtype == torch.float32
        torch.testing.assert_close(actual_grads, eager_grads, rtol=tol, atol=tol)
