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

from functools import partial

import pytest
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ofoldx.modules.diffusion.conditioning import (
    PairwiseConditioning,
    SingleConditioning,
    condition_pair,
)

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

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("bias", [False, True])
    def test_normalized_feature_projection(self, dtype: torch.dtype, bias: bool) -> None:
        torch.manual_seed(1016)
        module = SingleConditioning(
            5,
            4,
            fourier_embedding_size=4,
            num_transitions=0,
            single_projection_bias=bias,
            normalized_feature_size=2,
            backend="eager",
        ).to(dtype)
        # The checkpoint counted the final feature twice when computing its moments.
        state = module.state_dict()
        state["single_projection.feature_sum"] = torch.tensor([1.0, 2.0])
        state["single_projection.feature_gram"] = torch.diag(torch.tensor([1.0, 2.0]))
        state["single_projection.normalization_width"] = torch.tensor(6)
        module.load_state_dict(state)
        trunk = torch.randn(2, 6, 3, dtype=dtype, requires_grad=True)
        inputs = torch.randn(2, 6, 2, dtype=dtype, requires_grad=True)
        features = torch.cat((trunk, inputs, inputs[..., -1:]), dim=-1)
        expected = F.linear(
            F.layer_norm(features, (6,))[..., :5],
            state["single_projection.weight"],
            state["single_projection.bias"] if bias else None,
        )
        actual = module.prepare(trunk, inputs)
        torch.testing.assert_close(actual, expected)
        direction = torch.randn_like(actual)
        torch.testing.assert_close(
            torch.autograd.grad(actual, (trunk, inputs), direction),
            torch.autograd.grad(expected, (trunk, inputs), direction),
        )


class TestPairwiseConditioning:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_conditions_pair_representation(self, dtype: torch.dtype) -> None:
        torch.manual_seed(1016)
        module = PairwiseConditioning(pair_size=8, relative_position_size=6, num_transitions=1, backend="eager").to(
            dtype=dtype
        )
        pair = torch.randn(2, 4, 4, 8, dtype=dtype, requires_grad=True)
        rel = torch.randn(2, 4, 4, 6, dtype=dtype, requires_grad=True)

        features = torch.cat((pair, rel), dim=-1)
        norm = module.input_norm
        projected = F.linear(
            F.layer_norm(features, (14,), norm.weight, norm.bias, norm.eps), module.input_projection.weight
        )
        transition = module.transitions[0]
        norm = transition.input_norm
        hidden = F.layer_norm(projected, (8,), norm.weight, norm.bias, norm.eps)
        ffn = transition.feed_forward
        gated = F.silu(F.linear(hidden, ffn.gate_projection.weight)) * F.linear(hidden, ffn.value_projection.weight)
        expected = projected + F.linear(gated, ffn.output_projection.weight)
        direction = torch.randn_like(expected)
        gradients = torch.autograd.grad(expected, (pair, rel), direction)

        checkpointed = condition_pair(
            pair,
            rel,
            norm=module.input_norm,
            projection=module.input_projection,
            transitions=module.transitions,
            checkpoint=partial(checkpoint, use_reentrant=False),
        )
        for actual in (module(pair, rel), checkpointed):
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(torch.autograd.grad(actual, (pair, rel), direction), gradients)
