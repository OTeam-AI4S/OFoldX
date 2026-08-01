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

r"""Behaviour of ofoldx.functions.atom.coordinates: finite projection and masked coordinate gathers."""

from __future__ import annotations

import pytest
import torch

from ofoldx.functions.atom.coordinates import (
    atom_frame_coordinates,
    gather_atoms_by_index,
    gather_observed_coordinates,
    project_coordinates,
    template_frame_coordinates,
)


class TestProjectCoordinates:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_masks_unobserved_coordinates(self, dtype: torch.dtype) -> None:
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
    def test_gathers_valid_correspondences(self) -> None:
        source = torch.tensor(
            [[[1.0, 2.0, 3.0], [float("nan"), 0.0, 0.0], [4.0, 5.0, 6.0]]],
            dtype=torch.float32,
            requires_grad=True,
        )
        source_mask = torch.tensor([[True, False, True]])
        atom_index = torch.tensor([[2, 1, -1, 0]])
        atom_mask = torch.tensor([[True, True, True, False]])

        indexed = gather_atoms_by_index(source.detach(), torch.tensor([[2, 0]]))
        torch.testing.assert_close(indexed, torch.tensor([[[4.0, 5.0, 6.0], [1.0, 2.0, 3.0]]]))

        gathered, observed = gather_observed_coordinates(source, source_mask, atom_index, atom_mask)
        assert torch.equal(observed, torch.tensor([[True, False, False, False]]))
        torch.testing.assert_close(
            gathered,
            torch.tensor([[[4.0, 5.0, 6.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]),
        )
        gradient = torch.autograd.grad(gathered.sum(), source)[0]
        torch.testing.assert_close(gradient, torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]]))


class TestFrameCoordinates:
    def test_shared_template_frames(self) -> None:
        coordinates = torch.arange(2 * 3 * 4 * 3, dtype=torch.float64).reshape(2, 3, 4, 3)
        mask = torch.tensor([True, False, True])
        frames = torch.tensor([[[0, 0], [1, 1], [0, 2]], [[-1, 0], [0, 1], [-1, 2]]])
        expected = coordinates.clone()
        expected[:, 0, 1] = coordinates[:, 2, 1]
        expected[:, 2, 0] = coordinates[:, 0, 0]
        expected[:, 2, 2] = coordinates[:, 0, 2]
        torch.testing.assert_close(template_frame_coordinates(coordinates[None], mask, frames)[0], expected)
        torch.testing.assert_close(
            atom_frame_coordinates(coordinates, mask.expand(2, -1), frames.expand(2, -1, -1, -1)), expected
        )
