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

from ofoldx.modules.batch import flatten_batch, insert_sample_axis, repeat_batch, unflatten_batch


class TestBatchAxes:
    @pytest.mark.parametrize(("nested", "compiled"), [(False, False), (True, False), (True, True)])
    def test_insert_and_repeat(self, nested: bool, compiled: bool) -> None:
        expanded = insert_sample_axis(torch.ones(2, 4, 3), 5)
        assert expanded.shape == (2, 4, 5, 3)

        parts = [torch.randn(n, 3, requires_grad=True) for n in ((2, 5) if nested else (3, 3))]
        source = NestedTensor(parts, ragged_dims=(0,)) if nested else torch.stack(parts)
        op = lambda value: repeat_batch(value, 3)  # noqa: E731
        if compiled:
            op = torch.compile(op, backend="aot_eager", fullgraph=True, dynamic=True)
        actual = op(source)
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
    @pytest.mark.parametrize("lengths", [(2, 5), (0, 3)])
    def test_flatten_and_unflatten_nested(self, pair: bool, lengths: tuple[int, int]) -> None:
        parts = [torch.randn(n, *((n,) if pair else ()), 3, requires_grad=True) for n in lengths for copy in range(2)]
        source = NestedTensor(parts, ragged_dims=(0, 1) if pair else (0,))
        grouped = unflatten_batch(source, (2, 2))
        for idx in range(2):
            torch.testing.assert_close(grouped[idx], torch.stack(parts[2 * idx : 2 * idx + 2]))
        torch.testing.assert_close(flatten_batch(grouped).unbind(0), tuple(parts))
        for grad, part in zip(torch.autograd.grad(grouped.square().sum(), parts), parts, strict=True):
            torch.testing.assert_close(grad, 2 * part)

    @pytest.mark.parametrize("static", [False, True])
    def test_dynamic_fullgraph_compile(self, static: bool) -> None:
        compiled = torch.compile(
            lambda x: unflatten_batch(flatten_batch(x), (2, 2)),
            backend="aot_eager",
            fullgraph=True,
            dynamic=True,
        )
        for lengths in ((2, 5), (4, 1)):
            parts = [torch.randn(2, n, 3, requires_grad=True) for n in lengths]
            source = NestedTensor(parts, ragged_dims=(1,) if static else (0, 1))
            actual = compiled(source)
            torch.testing.assert_close(actual.unbind(0), tuple(parts))
            for grad, part in zip(torch.autograd.grad(actual.square().sum(), parts), parts, strict=True):
                torch.testing.assert_close(grad, 2 * part)
