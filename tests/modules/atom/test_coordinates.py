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

r"""Behaviour of ofoldx.modules.atom.coordinates: finite projection and masked coordinate gathers."""

from __future__ import annotations

import pytest
import torch
from danling.tensors import NestedTensor

from ofoldx.modules.atom.coordinates import (
    gather_atoms_by_index,
    gather_observed_coordinates,
    project_coordinates,
)

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


class TestProjectCoordinates:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_ignores_unobserved_nonfinite_payload(self, dtype: torch.dtype) -> None:
        values = torch.tensor(
            [[[1.0, 2.0, 3.0], [float("nan"), float("inf"), -float("inf")]]],
            dtype=torch.float32,
            requires_grad=True,
        )
        observed = torch.tensor([[True, False]])
        result = project_coordinates(values, observed, dtype=dtype)

        assert result.dtype == dtype
        torch.testing.assert_close(result, torch.tensor([[[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]], dtype=dtype))
        gradient = torch.autograd.grad(result.float().sum(), values)[0]
        torch.testing.assert_close(gradient, observed.unsqueeze(-1).expand_as(values).float())

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_nested_coordinates_and_gradients(self, dtype: torch.dtype) -> None:
        parts = [
            torch.tensor([[1.0, 2.0, 3.0], [float("nan"), 0.0, 0.0]], dtype=dtype, requires_grad=True),
            torch.empty(0, 3, dtype=dtype, requires_grad=True),
        ]
        values = NestedTensor(parts, ragged_dims=(0,))
        observed = NestedTensor([torch.tensor([True, False]), torch.empty(0, dtype=torch.bool)], ragged_dims=(0,))
        result = project_coordinates(values, observed, dtype=dtype)
        gradients = torch.autograd.grad(result.values().float().sum(), parts)

        torch.testing.assert_close(result.element_sizes(), values.element_sizes())
        torch.testing.assert_close(gradients[0], torch.tensor([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]], dtype=dtype))
        torch.testing.assert_close(gradients[1], torch.empty(0, 3, dtype=dtype))

    def test_rejects_nonfinite_or_overflow(self) -> None:
        with pytest.raises(ValueError, match="finite"):
            project_coordinates(torch.tensor([[float("nan"), 0.0, 0.0]]), torch.tensor([True]))
        with pytest.raises(OverflowError, match="dtype range"):
            project_coordinates(
                torch.tensor([[1e100, 0.0, 0.0]], dtype=torch.float64),
                torch.tensor([True]),
                dtype=torch.float32,
            )


class TestGatherObservedCoordinates:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_gathers_valid_correspondences(self, dtype: torch.dtype) -> None:
        source = torch.tensor(
            [[[1.0, 2.0, 3.0], [float("nan"), 0.0, 0.0], [4.0, 5.0, 6.0]]],
            dtype=dtype,
            requires_grad=True,
        )
        source_mask = torch.tensor([[True, False, True]])
        atom_index = torch.tensor([[2, 1, -1, 0]])
        atom_mask = torch.tensor([[True, True, True, False]])

        indexed = gather_atoms_by_index(source.detach(), torch.tensor([[2, 0]]))
        torch.testing.assert_close(indexed, torch.tensor([[[4.0, 5.0, 6.0], [1.0, 2.0, 3.0]]], dtype=dtype))

        gathered, observed = gather_observed_coordinates(source, source_mask, atom_index, atom_mask)
        assert torch.equal(observed, torch.tensor([[True, False, False, False]]))
        torch.testing.assert_close(
            gathered,
            torch.tensor([[[4.0, 5.0, 6.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]], dtype=dtype),
        )
        gradient = torch.autograd.grad(gathered.float().sum(), source)[0]
        torch.testing.assert_close(
            gradient,
            torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]], dtype=dtype),
        )

    def test_empty_source_and_bounds(self) -> None:
        coordinates = torch.empty(1, 0, 3, requires_grad=True)
        mask = torch.empty(1, 0, dtype=torch.bool)
        result, observed = gather_observed_coordinates(
            coordinates,
            mask,
            torch.tensor([[-1, -1]]),
            torch.ones(1, 2, dtype=torch.bool),
        )
        assert not observed.any()
        torch.testing.assert_close(result, torch.zeros(1, 2, 3))
        assert torch.autograd.grad(result.sum(), coordinates)[0].shape == coordinates.shape
        with pytest.raises(ValueError, match="source rows"):
            gather_observed_coordinates(coordinates, mask, torch.tensor([[0]]), torch.zeros(1, 1, dtype=torch.bool))
