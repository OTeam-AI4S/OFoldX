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

r"""Behaviour of ofoldx.modules.diffusion.conditioning: single and pairwise diffusion conditioning."""

from __future__ import annotations

import pytest
import torch

from ofoldx.modules.diffusion.conditioning import (
    PairwiseConditioning,
    SingleConditioning,
    condition_pair,
)
from ofoldx.modules.embedding import NormalizedFeatureProjection

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


class TestSingleConditioning:
    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("bias", [False, True])
    def test_forward_matches_prepared_noise(self, dtype: torch.dtype, bias: bool) -> None:
        torch.manual_seed(1016)
        module = SingleConditioning(
            5,
            4,
            fourier_embedding_size=4,
            num_transitions=1,
            norm_bias=bias,
            single_projection_bias=bias,
            backend="eager",
        ).to(dtype=dtype)
        trunk = torch.randn(2, 6, 3, dtype=dtype, requires_grad=True)
        inputs = torch.randn(2, 6, 2, dtype=dtype, requires_grad=True)
        noise = torch.randn(2, 3, dtype=dtype, requires_grad=True)

        actual = module(noise, trunk, inputs)
        prepared = module.condition_noise(noise.detach(), module.prepare(trunk.detach(), inputs.detach()))
        assert actual.shape == (2, 3, 6, 4) and actual.dtype == dtype
        torch.testing.assert_close(actual, prepared)

        grads = torch.autograd.grad(actual.float().square().sum(), (trunk, inputs, noise))
        assert all(torch.isfinite(g).all() for g in grads)

    @pytest.mark.parametrize("bias", [False, True])
    def test_normalized_feature_projection(self, bias: bool) -> None:
        module = SingleConditioning(
            5,
            4,
            fourier_embedding_size=4,
            num_transitions=0,
            single_projection_bias=bias,
            normalized_feature_size=2,
            backend="eager",
        )
        assert module.single_norm is None
        assert isinstance(module.single_projection, NormalizedFeatureProjection)
        assert (module.single_projection.bias is not None) is bias

        trunk = torch.randn(2, 6, 3, requires_grad=True)
        inputs = torch.randn(2, 6, 2, requires_grad=True)
        prepared = module.prepare(trunk, inputs)
        torch.testing.assert_close(prepared, module.single_projection(torch.cat((trunk, inputs), dim=-1)))
        grads = torch.autograd.grad(prepared.sum(), (trunk, inputs))
        assert all(torch.isfinite(g).all() for g in grads)


class TestPairwiseConditioning:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_conditions_pair_representation(self, dtype: torch.dtype) -> None:
        torch.manual_seed(1016)
        module = PairwiseConditioning(pair_size=8, relative_position_size=6, num_transitions=1, backend="eager").to(
            dtype=dtype
        )
        pair = torch.randn(2, 4, 4, 8, dtype=dtype, requires_grad=True)
        rel = torch.randn(2, 4, 4, 6, dtype=dtype, requires_grad=True)

        actual = module(pair, rel)
        checkpointed = condition_pair(
            pair.detach(),
            rel.detach(),
            norm=module.input_norm,
            projection=module.input_projection,
            transitions=module.transitions,
            checkpoint=lambda fn, *args: fn(*args),
        )
        assert actual.shape == (2, 4, 4, 8) and actual.dtype == dtype
        torch.testing.assert_close(actual, checkpointed)

        grads = torch.autograd.grad(actual.float().square().sum(), (pair, rel))
        assert all(torch.isfinite(g).all() for g in grads)
