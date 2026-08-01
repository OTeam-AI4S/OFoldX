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

r"""Behaviour of ofoldx.modules.atom.transfer: pooling and broadcasting between atoms and tokens."""

from __future__ import annotations

import pytest
import torch
from danling.tensors import NestedTensor

from ofoldx.modules.atom.transfer import (
    AtomToTokenMean,
    TokenPairToLocalAtomPairBroadcast,
    TokenToAtomBroadcast,
)
from ofoldx.modules.atom.window import ClampedLocalAtomWindowing, LocalAtomWindowing

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


class TestAtomToTokenMean:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_masked_mean_and_gradients(self, dtype: torch.dtype) -> None:
        atom_hidden = (
            torch.tensor([[[1.0, 2.0], [3.0, 6.0], [5.0, 10.0], [7.0, 14.0]]], dtype=dtype)
            .unsqueeze(1)
            .repeat(1, 2, 1, 1)
            .requires_grad_()
        )
        atom_to_token = torch.tensor([[0, 0, 1, 1]])
        atom_mask = torch.tensor([[True, False, True, True]])
        token_reference = torch.empty(1, 3, 1, dtype=dtype)
        expected = torch.tensor([[[[1.0, 2.0], [6.0, 12.0], [0.0, 0.0]]]], dtype=dtype).repeat(1, 2, 1, 1)

        token_hidden = AtomToTokenMean()(atom_hidden, atom_to_token, token_reference, atom_mask)
        assert token_hidden.dtype == dtype
        torch.testing.assert_close(token_hidden, expected)

        token_hidden.sum().backward()
        expected_grad = torch.tensor([[[[1.0, 1.0], [0.0, 0.0], [0.5, 0.5], [0.5, 0.5]]]], dtype=dtype).repeat(
            1, 2, 1, 1
        )
        torch.testing.assert_close(atom_hidden.grad, expected_grad)

    def test_nested_compiled_pooling(self) -> None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        atom_lengths, token_lengths = (3, 5), (2, 4)
        atom = NestedTensor([torch.randn(atoms, 4, device=device) for atoms in atom_lengths])
        atom_values = atom.values().detach().requires_grad_()
        mapping = NestedTensor(
            [torch.arange(a, device=device) % t for a, t in zip(atom_lengths, token_lengths, strict=True)]
        )
        token_reference = NestedTensor([torch.empty(tokens, 2, device=device) for tokens in token_lengths])
        mask = NestedTensor([torch.arange(atoms, device=device) != 1 for atoms in atom_lengths])
        pool = AtomToTokenMean(backend="auto")
        compiled = torch.compile(
            lambda x, m, ref, valid: pool(x, m, ref, valid).values(),
            backend="aot_eager",
            fullgraph=True,
            dynamic=True,
        )

        output = compiled(atom.packed_like(atom_values), mapping, token_reference, mask)
        assert output.shape == (6, 4) and torch.isfinite(output).all()
        gradient = torch.autograd.grad(output.square().sum(), atom_values)[0]
        assert torch.isfinite(gradient).all()


class TestTokenToAtomBroadcast:
    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("extra_prefix", [(), (2,)])
    def test_gathers_token_rows(self, dtype: torch.dtype, extra_prefix: tuple[int, ...]) -> None:
        base = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]], dtype=dtype)
        token_hidden = base.reshape(1, *((1,) * len(extra_prefix)), 3, 2).expand(1, *extra_prefix, 3, 2)
        token_hidden = token_hidden.clone().requires_grad_()
        atom_to_token = torch.tensor([[2, 0, 1, 1]])

        atom_hidden = TokenToAtomBroadcast()(token_hidden, atom_to_token)
        expected = (
            torch.tensor([[[5.0, 6.0], [1.0, 2.0], [3.0, 4.0], [3.0, 4.0]]], dtype=dtype)
            .reshape(1, *((1,) * len(extra_prefix)), 4, 2)
            .expand(1, *extra_prefix, 4, 2)
        )
        assert torch.equal(atom_hidden, expected)
        atom_hidden.sum().backward()
        assert token_hidden.grad is not None and torch.isfinite(token_hidden.grad).all()

    @pytest.mark.parametrize("num_samples", [1, 3])
    def test_ragged_broadcast_and_gradients(self, num_samples: int) -> None:
        token_parts = [torch.randn(num_samples, length, 2) for length in (3, 5)]
        token = NestedTensor(token_parts, ragged_dims=(1,))
        values = token.values().detach().requires_grad_()
        token = token.packed_like(values)
        indices = [torch.tensor([2, 0, 1, 1, 2]), torch.tensor([4, 0, 1, 1, 3, 2, 4])]
        atom_to_token = NestedTensor(indices, ragged_dims=(0,))

        actual = TokenToAtomBroadcast(backend="eager")(token, atom_to_token)
        expected = [part[:, index] for part, index in zip(torch.unbind(token), indices, strict=True)]
        for part, reference in zip(torch.unbind(actual), expected, strict=True):
            torch.testing.assert_close(part, reference)

        actual_loss = sum(part.square().sum() for part in torch.unbind(actual))
        expected_loss = sum(part.square().sum() for part in expected)
        actual_grad = torch.autograd.grad(actual_loss, values, retain_graph=True)[0]
        expected_grad = torch.autograd.grad(expected_loss, values)[0]
        torch.testing.assert_close(actual_grad, expected_grad)


class TestTokenPairToLocalAtomPairBroadcast:
    @pytest.mark.parametrize(
        ("atom_to_token", "second_batch"),
        [
            (
                torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]]),
                [
                    [[100.0, 100.0, 101.0, 102.0], [110.0, 110.0, 111.0, 112.0]],
                    [[121.0, 122.0, 123.0, 120.0], [131.0, 132.0, 133.0, 130.0]],
                ],
            ),
            (
                torch.tensor([[0, 1, 2, 3], [3, 2, 1, 0]]),
                [
                    [[130.0, 133.0, 132.0, 131.0], [120.0, 123.0, 122.0, 121.0]],
                    [[112.0, 111.0, 110.0, 110.0], [102.0, 101.0, 100.0, 100.0]],
                ],
            ),
        ],
        ids=["shared", "per-batch"],
    )
    def test_centred_window_gather(self, atom_to_token: torch.Tensor, second_batch: list) -> None:
        rows = torch.arange(4).view(4, 1)
        cols = torch.arange(4).view(1, 4)
        token_pair = torch.stack([(10 * rows + cols).float(), (100 + 10 * rows + cols).float()]).unsqueeze(-1)
        window_info = LocalAtomWindowing(2, 4).window_info(torch.ones(2, 4, dtype=torch.bool))

        atom_pair = TokenPairToLocalAtomPairBroadcast()(token_pair, atom_to_token, window_info)
        first_batch = [
            [[0.0, 0.0, 1.0, 2.0], [10.0, 10.0, 11.0, 12.0]],
            [[21.0, 22.0, 23.0, 20.0], [31.0, 32.0, 33.0, 30.0]],
        ]
        expected = torch.tensor([first_batch, second_batch]).unsqueeze(-1)
        torch.testing.assert_close(atom_pair, expected)

    def test_clamped_window_gather(self) -> None:
        token_pair = torch.randn(2, 3, 3, 2)
        atom_to_token = torch.tensor([[0, 0, 1, 1, 2, 2], [0, 1, 1, 2, 2, 2]])
        atom_mask = torch.tensor([[True] * 6, [True, True, False, True, False, False]])
        window_info = ClampedLocalAtomWindowing(2, 4).window_info(atom_mask)
        assert window_info.key_index is not None

        atom_pair = TokenPairToLocalAtomPairBroadcast()(token_pair, atom_to_token, window_info)
        key_index = window_info.key_index
        key_token = atom_to_token.unsqueeze(-2).expand(-1, key_index.shape[-2], -1).gather(-1, key_index.clamp_min(0))
        key_token = torch.where(key_index >= 0, key_token, 0)
        query_token = atom_to_token.reshape(2, 3, 2)
        expected = token_pair[torch.arange(2).view(2, 1, 1, 1), query_token[..., :, None], key_token[..., None, :]]
        torch.testing.assert_close(atom_pair, expected, atol=0, rtol=0)

    @pytest.mark.parametrize(
        "device",
        ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
    )
    def test_compiled_ragged_windows(self, device: str) -> None:
        atom_lengths, token_lengths = (3, 8), (2, 4)
        pair = NestedTensor([torch.randn(t, t, 1, device=device) for t in token_lengths], ragged_dims=(0, 1))
        pair_values = pair.values().detach().requires_grad_()
        mapping = NestedTensor(
            [torch.arange(a, device=device) % t for a, t in zip(atom_lengths, token_lengths, strict=True)]
        )
        mask = NestedTensor([torch.arange(a, device=device) < a - 2 for a in atom_lengths])
        windowing = ClampedLocalAtomWindowing(2, 4)
        broadcast = TokenPairToLocalAtomPairBroadcast()
        compiled = torch.compile(
            lambda p, m, valid: broadcast(p, m, windowing.window_info(valid)).values(),
            backend="aot_eager",
            fullgraph=True,
            dynamic=True,
        )

        output = compiled(pair.packed_like(pair_values), mapping, mask)
        assert output.shape == (6, 2, 4, 1) and torch.isfinite(output).all()
        gradient = torch.autograd.grad(output.square().sum(), pair_values)[0]
        assert torch.isfinite(gradient).all()
