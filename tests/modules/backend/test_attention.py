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

"""Behavior of ofoldx.modules.backend.attention."""

from __future__ import annotations

import pytest
import torch
from danling.tensors import NestedTensor

from ofoldx.modules.attention.multihead import MultiheadAttentionProjection
from ofoldx.modules.backend.attention import projected_attention, triangle_attention
from tests.modules import require_oops


@pytest.fixture(
    params=[
        pytest.param(("cpu", "sdpa"), id="cpu"),
        pytest.param(
            ("cuda", "oops"),
            id="cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for OOps attention"),
        ),
    ]
)
def device_backend(request):
    return request.param


@pytest.mark.parametrize("query_specific", [False, True], ids=["key-mask", "pair-mask"])
def test_projected_sample_masks(device_backend, query_specific):
    device, backend = device_backend
    if backend == "oops":
        require_oops("pair_bias_attention")
    torch.manual_seed(1016)
    query = torch.randn(2, 3, 2, 3, 16, dtype=torch.float32, device=device)
    key = torch.randn(2, 3, 2, 5, 16, dtype=torch.float32, device=device)
    value = torch.randn_like(key)
    mask = torch.ones(2, 3, 3 if query_specific else 1, 5, dtype=torch.bool, device=device)
    mask[0, 0, 0, -1] = False
    mask[1, 2, -1, 0] = False

    actual = projected_attention(query, key, value, attention_mask=mask, backend=backend)
    expected = projected_attention(query, key, value, attention_mask=mask, backend="eager")
    assert actual.shape == query.shape
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("backend", ["eager", "sdpa"])
def test_nested_key_mask_matches_dense(backend):
    queries = [torch.randn(2, count, 3, dtype=torch.float64, requires_grad=True) for count in (2, 3)]
    keys = [torch.randn(2, count, 3, dtype=torch.float64, requires_grad=True) for count in (4, 2)]
    values = [torch.randn_like(key, requires_grad=True) for key in keys]
    masks = [torch.tensor([True, False, True, False]), torch.tensor([False, False])]
    output = projected_attention(
        NestedTensor(queries, ragged_dims=(1,)),
        NestedTensor(keys, ragged_dims=(1,)),
        NestedTensor(values, ragged_dims=(1,)),
        attention_mask=NestedTensor(masks, ragged_dims=(0,)),
        backend=backend,
    )
    expected = [
        projected_attention(q, k, v, attention_mask=mask, backend=backend)
        for q, k, v, mask in zip(queries, keys, values, masks, strict=True)
    ]
    for actual, reference in zip(output.unbind(0), expected, strict=True):
        torch.testing.assert_close(actual, reference)
    inputs = (*queries, *keys, *values)
    actual_gradients = torch.autograd.grad(output.values().square().sum(), inputs, retain_graph=True)
    expected_gradients = torch.autograd.grad(sum(part.square().sum() for part in expected), inputs)
    for actual, reference in zip(actual_gradients, expected_gradients, strict=True):
        torch.testing.assert_close(actual, reference)


def test_triangle_sample_axes(device_backend):
    device, backend = device_backend
    if backend == "oops":
        require_oops("triangle_attention")
    torch.manual_seed(1016)
    projection = MultiheadAttentionProjection(hidden_size=32, num_attention_heads=2, head_size=16).to(
        device=device, dtype=torch.float32
    )
    pair = torch.randn(2, 3, 4, 4, 32, dtype=torch.float32, device=device)
    bias = torch.randn(2, 3, 1, 2, 4, 4, dtype=torch.float32, device=device)
    mask = torch.ones(2, 3, 4, 4, dtype=torch.bool, device=device)
    mask[0, 0, 0, -1] = False
    mask[1, 2, 1, 0] = False

    actual = triangle_attention(pair, bias, mask, projection=projection, backend=backend)
    expected = triangle_attention(pair, bias, mask, projection=projection, backend="eager")
    assert actual.shape == pair.shape
    torch.testing.assert_close(actual, expected)
