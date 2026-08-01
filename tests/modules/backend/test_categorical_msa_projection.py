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

r"""Behaviour of ofoldx.modules.backend.categorical_msa_projection: categorical plus continuous MSA projection."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from ofoldx.modules.backend.categorical_msa_projection import categorical_msa_projection

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


class TestCategoricalMsaProjection:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_projection_and_gradients(self, dtype: torch.dtype) -> None:
        torch.manual_seed(1016)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tol = {torch.float64: 1e-12, torch.float32: 1e-4, torch.float16: 5e-3, torch.bfloat16: 3e-2}[dtype]
        tokens = torch.tensor([[[0, 2, 4], [3, 1, 0], [4, 3, 2]]], device=device)
        continuous = torch.randn(1, 3, 3, 2, device=device, dtype=dtype, requires_grad=True)
        weight = torch.randn(4, 7, device=device, dtype=dtype, requires_grad=True)

        ref_cont = continuous.detach().clone().requires_grad_()
        ref_weight = weight.detach().clone().requires_grad_()
        features = torch.cat((F.one_hot(tokens, num_classes=5).to(dtype), ref_cont), dim=-1)

        actual = categorical_msa_projection(tokens, continuous, weight, backend="auto")
        expected = F.linear(features, ref_weight)
        assert actual.dtype == dtype
        torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)

        actual.float().square().sum().backward()
        expected.float().square().sum().backward()
        torch.testing.assert_close(continuous.grad, ref_cont.grad, rtol=tol, atol=tol)
        torch.testing.assert_close(weight.grad, ref_weight.grad, rtol=tol, atol=tol)

    def test_rejects_mismatched_shape(self) -> None:
        with pytest.raises(ValueError, match="continuous_features must have shape"):
            categorical_msa_projection(
                torch.zeros(2, 3, dtype=torch.long),
                torch.zeros(1, 2, 3, 2),
                torch.zeros(4, 7),
                backend="eager",
            )
