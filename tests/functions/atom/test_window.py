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

r"""Behaviour of ofoldx.functions.atom.window: atom-token pooling and window gathers."""

from __future__ import annotations

import pytest
import torch

from ofoldx.functions.atom.window import (
    atom_to_token_mean,
    centred_atom_windows,
    gather_atom_windows,
    token_pair_to_atom_window_gather,
    token_to_atom_broadcast,
)


class TestAtomWindow:
    def test_gather_atom_windows(self) -> None:
        values = torch.tensor([[1.0], [2.0], [3.0]], dtype=torch.float64, requires_grad=True)
        atom_mask = torch.ones(3, dtype=torch.bool)
        query, key = gather_atom_windows(values, centred_atom_windows(atom_mask, 2, 4))

        torch.testing.assert_close(query[..., 0], values.new_tensor([[1, 2], [3, 0]]))
        torch.testing.assert_close(key[..., 0], values.new_tensor([[0, 1, 2, 3], [2, 3, 0, 0]]))
        (gradient,) = torch.autograd.grad(query.sum() + key.sum(), values)
        torch.testing.assert_close(gradient, values.new_tensor([[2], [3], [3]]))

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_masked_token_mean(self, dtype: torch.dtype, device: str) -> None:
        atom = torch.tensor(
            [[[1.0, 2.0], [torch.nan, 6.0], [6.0, 10.0], [10.0, 14.0]]],
            device=device,
            dtype=dtype,
            requires_grad=True,
        )
        mapping = torch.tensor([[0, 0, 1, 1]], device=device)
        mask = torch.tensor([[True, False, True, True]], device=device)
        ref = torch.empty(1, 3, 1, device=device, dtype=dtype)

        actual = atom_to_token_mean(atom, mapping, token_reference=ref, atom_mask=mask, backend="auto")
        expected = atom.new_tensor([[[1.0, 2.0], [8.0, 12.0], [0.0, 0.0]]])
        torch.testing.assert_close(actual, expected)

        grad = torch.autograd.grad(actual.sum(), atom)[0]
        torch.testing.assert_close(grad, atom.new_tensor([[[1.0, 1.0], [0.0, 0.0], [0.5, 0.5], [0.5, 0.5]]]))

    def test_weighted_token_mean(self) -> None:
        atom = torch.tensor([[2.0], [6.0]], dtype=torch.float64)
        weights = torch.tensor([0.25, 0.75], dtype=torch.float64)
        actual = atom_to_token_mean(
            atom, torch.tensor([0, 0]), token_reference=torch.empty(1, 1), atom_mask=weights, backend="auto"
        )
        torch.testing.assert_close(actual, torch.tensor([[5.0]], dtype=torch.float64))

    def test_token_to_atom_broadcast(self, device: str) -> None:
        token = torch.arange(24, device=device, dtype=torch.float32).reshape(2, 3, 4).requires_grad_()
        mapping = torch.tensor([[2, 0, 1, 1], [0, 2, 2, 1]], device=device)

        actual = token_to_atom_broadcast(token, mapping, backend="auto")
        expected = torch.stack([sample.index_select(0, idx) for sample, idx in zip(token, mapping, strict=True)])
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual.square().sum(), token)[0],
            torch.autograd.grad(expected.square().sum(), token)[0],
        )

    def test_pair_window_gather(self, device: str) -> None:
        pair = torch.randn(2, 3, 3, 2, device=device, dtype=torch.float32, requires_grad=True)
        mapping = torch.tensor([[0, 1, 2, 0], [2, 0, 1, 2]], device=device)

        actual = token_pair_to_atom_window_gather(pair, mapping, num_query_atoms=2, num_key_atoms=2)
        expected = torch.stack(
            [sample[idx.reshape(2, 2, 1), idx.reshape(2, 1, 2)] for sample, idx in zip(pair, mapping, strict=True)]
        )
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual.square().sum(), pair, retain_graph=True)[0],
            torch.autograd.grad(expected.square().sum(), pair)[0],
        )
