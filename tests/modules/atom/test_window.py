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

r"""Behaviour of ofoldx.modules.atom.window: centred and clamped local atom windows and reference geometry."""

from __future__ import annotations

import pytest
import torch

from ofoldx.functions.atom.window import gather_atom_windows
from ofoldx.modules.atom.window import ClampedLocalAtomWindowing, LocalAtomWindowing

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


class TestLocalAtomWindowing:
    @pytest.mark.parametrize("window_cls", [LocalAtomWindowing, ClampedLocalAtomWindowing])
    def test_unavailable_reference_gradients(self, window_cls: type[LocalAtomWindowing]) -> None:
        positions = torch.tensor([[[1.0, 2.0, 3.0], [float("nan"), float("inf"), 0.0]]], requires_grad=True)
        geometry = window_cls(2, 4)(
            positions,
            torch.zeros(1, 2, dtype=torch.long),
            torch.ones(1, 2, dtype=torch.bool),
            torch.tensor([[True, False]]),
        )
        assert torch.isfinite(geometry.distance_vectors).all()
        gradient = torch.autograd.grad(geometry.distance_vectors.square().sum(), positions)[0]
        assert torch.isfinite(gradient).all()
        torch.testing.assert_close(gradient[:, 1], torch.zeros(1, 3))

    def test_centred_mask(self) -> None:
        info = LocalAtomWindowing(2, 4).window_info(torch.tensor([[True, False, True, True, True]]))
        assert torch.equal(
            info.attention_mask[0],
            torch.tensor(
                [[[0, 1, 0, 1], [0, 0, 0, 0]], [[0, 1, 1, 1], [0, 1, 1, 1]], [[1, 1, 0, 0], [0, 0, 0, 0]]],
                dtype=torch.bool,
            ),
        )

    def test_clamped_key_indices(self) -> None:
        tensor = torch.arange(16, dtype=torch.float32).reshape(2, 8, 1)
        atom_mask = torch.tensor([[True] * 8, [True, True, True, True, True, False, False, False]])
        info = ClampedLocalAtomWindowing(2, 4).window_info(atom_mask)
        _, key = gather_atom_windows(tensor, info)

        assert info.key_index is not None and info.valid_extent is None
        assert torch.equal(info.key_index[0, :, 0], torch.tensor([0, 1, 3, 4]))
        assert torch.equal(info.key_index[1, :, 0], torch.tensor([0, 1, 1, 1]))
        assert torch.equal(key[0, -1, :, 0], tensor[0, 4:8, 0])
        assert torch.equal(key[1, -1, :, 0], tensor[1, 1:5, 0])

    @pytest.mark.parametrize(("num_query_atoms", "num_key_atoms"), [(4, 2), (3, 4), (2, 5), (0, 4)])
    def test_invalid_window_sizes(self, num_query_atoms: int, num_key_atoms: int) -> None:
        with pytest.raises(ValueError, match="must be even"):
            LocalAtomWindowing(num_query_atoms=num_query_atoms, num_key_atoms=num_key_atoms)


class TestLocalAtomGeometry:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_displacements_and_space_mask(self, dtype: torch.dtype) -> None:
        positions = torch.tensor(
            [[[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [3.0, 0.0, 0.0], [0.0, 0.0, 4.0], [5.0, 0.0, 0.0]]],
            dtype=dtype,
        )
        spaces = torch.tensor([[0, 0, 1, 1, 1]])
        geometry = LocalAtomWindowing(2, 4)(positions, spaces, torch.ones(1, 5, dtype=torch.bool))

        assert geometry.distance_vectors.shape == (1, 3, 2, 4, 3)
        assert geometry.distance_vectors.dtype == dtype
        torch.testing.assert_close(geometry.distance_vectors[0, 0, 0, 2], torch.tensor([1.0, -2.0, 0.0], dtype=dtype))
        assert geometry.distance_mask[0, 0, :, :, 0].tolist() == [[0.0, 1.0, 1.0, 0.0], [0.0, 1.0, 1.0, 0.0]]

    def test_masked_atoms_zero_displacements(self) -> None:
        positions = torch.randn(1, 5, 3)
        positions[:, 1] = torch.nan
        positions[:, 2] = torch.inf
        geometry = LocalAtomWindowing(2, 4)(
            positions,
            torch.zeros(1, 5, dtype=torch.long),
            torch.tensor([[True, False, True, True, True]]),
            torch.tensor([[True, True, False, True, True]]),
        )
        assert torch.isfinite(geometry.distance_vectors).all()
        assert (geometry.distance_vectors[~geometry.distance_mask.squeeze(-1).bool()] == 0).all()

    @pytest.mark.parametrize("window_cls", [LocalAtomWindowing, ClampedLocalAtomWindowing])
    def test_shared_prefix_broadcasts(self, window_cls: type[LocalAtomWindowing]) -> None:
        windowing = window_cls(2, 4)
        positions = torch.randn(2, 3, 5, 3)
        spaces = torch.tensor([[0, 0, 1, 1, 1], [0, 1, 1, 1, 1]])
        atom_mask = torch.tensor([[True, True, True, False, False], [True] * 5])

        geometry = windowing(positions, spaces, atom_mask)
        expanded = windowing(positions, spaces.unsqueeze(1).expand(-1, 3, -1), atom_mask.unsqueeze(1).expand(-1, 3, -1))
        torch.testing.assert_close(geometry.distance_vectors, expanded.distance_vectors)
        torch.testing.assert_close(geometry.distance_mask, expanded.distance_mask)
