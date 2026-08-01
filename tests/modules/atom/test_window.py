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
from danling.tensors import NestedTensor

from ofoldx.modules.atom.window import (
    ClampedLocalAtomWindowing,
    LocalAtomWindowing,
    gather_key_windows,
)

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


def pack_nested(parts: tuple[torch.Tensor, ...]) -> NestedTensor:
    reference = NestedTensor([torch.empty(1, *part.shape[1:], dtype=part.dtype) for part in parts], ragged_dims=(0,))
    lengths = torch.tensor(tuple(part.shape[0] for part in parts), dtype=torch.int64)
    return reference.packed_with_lengths(torch.cat(parts), lengths)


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

    def test_centred_padding_and_mask(self) -> None:
        tensor = torch.arange(10, dtype=torch.float32).reshape(1, 5, 2)
        info = LocalAtomWindowing(2, 4).window_info(torch.tensor([[True, False, True, True, True]]))
        query, key = info.gather(tensor)

        assert query.shape == (1, 3, 2, 2) and key.shape == (1, 3, 4, 2)
        assert info.key_index is None and info.valid_extent is None
        assert torch.equal(key, gather_key_windows(tensor, 2, 4))
        assert torch.equal(query[0, 2], torch.tensor([[8.0, 9.0], [0.0, 0.0]]))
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
        _, key = info.gather(tensor)

        assert info.key_index is not None and info.valid_extent is None
        assert torch.equal(info.key_index[0, :, 0], torch.tensor([0, 1, 3, 4]))
        assert torch.equal(info.key_index[1, :, 0], torch.tensor([0, 1, 1, 1]))
        assert torch.equal(key[0, -1, :, 0], tensor[0, 4:8, 0])
        assert torch.equal(key[1, -1, :, 0], tensor[1, 1:5, 0])

        short = ClampedLocalAtomWindowing(2, 4).window_info(torch.tensor([[True, False, True, False, False, False]]))
        assert short.key_index is not None
        assert torch.equal(short.key_index[0], torch.tensor([[0, -1, 2, -1]]).expand(3, -1))

    @pytest.mark.parametrize(("num_query_atoms", "num_key_atoms"), [(4, 2), (3, 4), (2, 5)])
    def test_invalid_window_sizes(self, num_query_atoms: int, num_key_atoms: int) -> None:
        with pytest.raises(ValueError, match="must be even"):
            LocalAtomWindowing(num_query_atoms=num_query_atoms, num_key_atoms=num_key_atoms)

    @pytest.mark.parametrize("window_cls", [LocalAtomWindowing, ClampedLocalAtomWindowing])
    @pytest.mark.parametrize(
        "masks",
        [
            (torch.ones(9, dtype=torch.bool), torch.ones(5, dtype=torch.bool)),
            (
                torch.tensor([True, False, True]),
                torch.tensor([True, True, False, True, True, False, False, False, False]),
            ),
            (torch.zeros(1, dtype=torch.bool), torch.zeros(6, dtype=torch.bool)),
        ],
        ids=["all-true", "holes", "all-false"],
    )
    def test_nested_matches_dense_rows(
        self,
        window_cls: type[LocalAtomWindowing],
        masks: tuple[torch.Tensor, torch.Tensor],
    ) -> None:
        windowing = window_cls(num_query_atoms=2, num_key_atoms=4)
        values = tuple(torch.randn(mask.shape[0], 3) for mask in masks)
        nested_values = pack_nested(values)
        info = windowing.window_info(pack_nested(masks))
        query, key = info.gather(nested_values)
        expected = tuple(windowing.window_info(mask.unsqueeze(0)) for mask in masks)
        expected_windows = tuple(r.gather(v.unsqueeze(0)) for r, v in zip(expected, values, strict=True))
        expected_mask = torch.cat(tuple(r.attention_mask.squeeze(0) for r in expected))
        expected_key = torch.cat(tuple(w[1].squeeze(0) for w in expected_windows))

        assert torch.equal(query, torch.cat(tuple(w[0].squeeze(0) for w in expected_windows)))
        assert torch.equal(info.attention_mask, expected_mask)
        assert torch.equal(info.values(info.pack_like(nested_values, query)), query)
        if window_cls is ClampedLocalAtomWindowing or all(bool(m.all()) for m in masks):
            assert torch.equal(key, expected_key)
        else:
            valid_key = expected_mask.any(dim=-2)
            assert torch.equal(key[valid_key], expected_key[valid_key])

    def test_nested_rejects_empty_element(self) -> None:
        masks = pack_nested((torch.empty(0, dtype=torch.bool), torch.ones(3, dtype=torch.bool)))
        with pytest.raises(ValueError, match="at least one atom"):
            LocalAtomWindowing(2, 4).window_info(masks)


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
        unsampled = torch.randn(2, 5, 4)
        _, keys = expanded.window_info.gather(unsampled)
        expected_shape = (2, 3, 3, 4, 4) if window_cls is ClampedLocalAtomWindowing else (2, 3, 4, 4)
        assert keys.shape == expected_shape

    @pytest.mark.parametrize("window_cls", [LocalAtomWindowing, ClampedLocalAtomWindowing])
    def test_nested_dynamic_compile(self, window_cls: type[LocalAtomWindowing]) -> None:
        windowing = window_cls(2, 4)
        compiled = torch.compile(
            lambda pos, sp, mask: windowing(pos, sp, mask).distance_vectors,
            backend="aot_eager",
            fullgraph=True,
            dynamic=True,
        )
        for lengths in ((3, 9), (5, 7)):
            positions = pack_nested(tuple(torch.randn(n, 3) for n in lengths))
            spaces = pack_nested(tuple(torch.arange(n) // 3 for n in lengths))
            masks = pack_nested(tuple(torch.arange(n) % 4 != 1 for n in lengths))
            output = compiled(positions, spaces, masks)
            assert output.shape == (sum((n + 1) // 2 for n in lengths), 2, 4, 3) and torch.isfinite(output).all()
