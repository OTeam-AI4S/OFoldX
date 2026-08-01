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

from ofoldx.modules.diffusion.conditioning import PairwiseConditioning, SingleConditioning, condition_pair

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


class TestSingleConditioning:
    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("bias", [False, True])
    def test_prepared_conditioning(self, dtype: torch.dtype, bias: bool) -> None:
        torch.manual_seed(1016)
        module = SingleConditioning(
            5,
            4,
            fourier_embedding_size=4,
            num_transitions=1,
            norm_bias=bias,
            single_projection_bias=bias,
        ).to(dtype=dtype)
        single_trunk = torch.randn(2, 6, 3, dtype=dtype, requires_grad=True)
        single_inputs = torch.randn(2, 6, 2, dtype=dtype, requires_grad=True)
        noise_level = torch.randn(2, 3, dtype=dtype, requires_grad=True)

        actual = module(noise_level, single_trunk, single_inputs)
        prepared = module.condition_noise(
            noise_level.detach(), module.prepare(single_trunk.detach(), single_inputs.detach())
        )
        assert actual.shape == (2, 3, 6, 4) and actual.dtype == dtype
        torch.testing.assert_close(actual, prepared)

        gradients = torch.autograd.grad(actual.float().square().sum(), (single_trunk, single_inputs, noise_level))
        assert all(torch.isfinite(g).all() for g in gradients)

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
        ).to(dtype)
        state = module.state_dict()
        state["single_projection.feature_sum"] = torch.tensor([1.0, 2.0])
        state["single_projection.feature_gram"] = torch.diag(torch.tensor([1.0, 2.0]))
        state["single_projection.normalization_width"] = torch.tensor(6)
        module.load_state_dict(state)
        single_trunk = torch.randn(2, 6, 3, dtype=dtype, requires_grad=True)
        single_inputs = torch.randn(2, 6, 2, dtype=dtype, requires_grad=True)
        features = torch.cat((single_trunk, single_inputs, single_inputs[..., -1:]), dim=-1)
        expected = F.linear(
            F.layer_norm(features, (6,))[..., :5],
            state["single_projection.weight"],
            state["single_projection.bias"] if bias else None,
        )
        actual = module.prepare(single_trunk, single_inputs)
        torch.testing.assert_close(actual, expected)
        direction = torch.randn_like(actual)
        torch.testing.assert_close(
            torch.autograd.grad(actual, (single_trunk, single_inputs), direction),
            torch.autograd.grad(expected, (single_trunk, single_inputs), direction),
        )


class TestPairwiseConditioning:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_conditions_pair_representation(self, dtype: torch.dtype) -> None:
        torch.manual_seed(1016)
        module = PairwiseConditioning(pair_size=8, relative_position_size=6, num_transitions=1).to(dtype=dtype)
        pair_trunk = torch.randn(2, 4, 4, 8, dtype=dtype, requires_grad=True)
        relative_position_encoding = torch.randn(2, 4, 4, 6, dtype=dtype, requires_grad=True)

        features = torch.cat((pair_trunk, relative_position_encoding), dim=-1)
        norm = module.input_norm
        projected = F.linear(
            F.layer_norm(features, (14,), norm.weight, norm.bias, norm.eps), module.input_projection.weight
        )
        transition = module.transitions[0]
        norm = transition.input_norm
        hidden = F.layer_norm(projected, (8,), norm.weight, norm.bias, norm.eps)
        feed_forward = transition.feed_forward
        gated = F.silu(F.linear(hidden, feed_forward.gate_projection.weight)) * F.linear(
            hidden, feed_forward.value_projection.weight
        )
        expected = projected + F.linear(gated, feed_forward.output_projection.weight)
        direction = torch.randn_like(expected)
        gradients = torch.autograd.grad(expected, (pair_trunk, relative_position_encoding), direction)

        checkpointed = condition_pair(
            pair_trunk,
            relative_position_encoding,
            norm=module.input_norm,
            projection=module.input_projection,
            transitions=module.transitions,
            checkpoint=partial(checkpoint, use_reentrant=False),
        )
        for actual in (module(pair_trunk, relative_position_encoding), checkpointed):
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(
                torch.autograd.grad(actual, (pair_trunk, relative_position_encoding), direction), gradients
            )
