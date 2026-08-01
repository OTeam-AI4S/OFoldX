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
from danling.tensors import NestedTensor

from ofoldx.functions.batch import flatten_batch, insert_sample_axis, repeat_batch, unflatten_batch


class TestBatchAxes:
    @pytest.mark.parametrize("nested", [False, True])
    def test_insert_and_repeat(self, nested: bool) -> None:
        expanded = insert_sample_axis(torch.ones(2, 4, 3), 5)
        assert expanded.shape == (2, 4, 5, 3)

        parts = [torch.randn(n, 3, requires_grad=True) for n in ((2, 5) if nested else (3, 3))]
        source = NestedTensor(parts, ragged_dims=(0,)) if nested else torch.stack(parts)
        actual = repeat_batch(source, 3)
        for idx in range(6):
            torch.testing.assert_close(actual[idx], parts[idx // 3])
        for grad, part in zip(torch.autograd.grad(actual.square().sum(), parts), parts, strict=True):
            torch.testing.assert_close(grad, 6 * part)

    def test_flatten_and_unflatten_dense(self) -> None:
        source = torch.arange(24).reshape(4, 3, 2)
        grouped = unflatten_batch(source, (2, 2))
        torch.testing.assert_close(grouped, torch.stack((source[:2], source[2:])))
        torch.testing.assert_close(flatten_batch(grouped), source)

    @pytest.mark.parametrize("pair", [False, True])
    def test_flatten_and_unflatten_nested(self, pair: bool) -> None:
        parts = [torch.randn(n, *((n,) if pair else ()), 3, requires_grad=True) for n in (2, 5) for _ in range(2)]
        source = NestedTensor(parts, ragged_dims=(0, 1) if pair else (0,))
        grouped = unflatten_batch(source, (2, 2))
        for idx in range(2):
            torch.testing.assert_close(grouped[idx], torch.stack(parts[2 * idx : 2 * idx + 2]))
        torch.testing.assert_close(flatten_batch(grouped).unbind(0), tuple(parts))
        for grad, part in zip(torch.autograd.grad(grouped.square().sum(), parts), parts, strict=True):
            torch.testing.assert_close(grad, 2 * part)
