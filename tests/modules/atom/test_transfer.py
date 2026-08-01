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

from typing import TYPE_CHECKING

import pytest
import torch
from danling.tensors import NestedTensor

from ofoldx.modules.atom import (
    AtomToTokenMean,
    ClampedLocalAtomWindowing,
    LocalAtomWindowing,
    TokenPairToLocalAtomPairBroadcast,
    TokenToAtomBroadcast,
)

if TYPE_CHECKING:
    from torch import Tensor


def test_atom_to_token_mean() -> None:
    # Masked-out atom 1 drops from both sum and count; every token takes the exact mean of its valid atoms.
    atom_hidden = (
        torch.tensor(
            [[[1.0, 2.0], [3.0, 6.0], [5.0, 10.0], [7.0, 14.0]]],
        )
        .unsqueeze(1)
        .repeat(1, 2, 1, 1)
        .requires_grad_()
    )
    atom_to_token = torch.tensor([[0, 0, 1, 1]])
    atom_mask = torch.tensor([[True, False, True, True]])
    token_reference = torch.empty(1, 3, 1)

    expected = torch.tensor([[[[1.0, 2.0], [6.0, 12.0], [0.0, 0.0]]]]).repeat(1, 2, 1, 1)

    token_hidden = AtomToTokenMean()(
        atom_hidden,
        atom_to_token,
        token_reference,
        atom_mask,
    )
    torch.testing.assert_close(token_hidden, expected)
    token_hidden.sum().backward()
    torch.testing.assert_close(
        atom_hidden.grad,
        torch.tensor([[[[1.0, 1.0], [0.0, 0.0], [0.5, 0.5], [0.5, 0.5]]]]).repeat(1, 2, 1, 1),
    )


def test_atom_to_token_mean_fp16_empty_token_is_finite() -> None:
    atom = torch.tensor([[[2.0], [4.0]]], dtype=torch.float16)
    mapping = torch.tensor([[0, 0]])
    mask = torch.tensor([[True, False]])
    token_reference = torch.empty(1, 2, 1, dtype=torch.float16)

    output = AtomToTokenMean()(atom, mapping, token_reference, mask)

    torch.testing.assert_close(output, torch.tensor([[[2.0], [0.0]]], dtype=torch.float16))
    assert torch.isfinite(output).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="OOps NestedTensor kernels require CUDA")
def test_compiled_atom_to_token_mean() -> None:
    pytest.importorskip("oops")
    device = torch.device("cuda")
    atom_lengths = (3, 5)
    token_lengths = (2, 4)
    atom = NestedTensor([torch.randn(atoms, 4, device=device) for atoms in atom_lengths])
    atom_values = atom.values().detach().requires_grad_()
    mapping = NestedTensor(
        [torch.arange(atoms, device=device) % tokens for atoms, tokens in zip(atom_lengths, token_lengths, strict=True)]
    )
    token_reference = NestedTensor([torch.empty(tokens, 2, device=device) for tokens in token_lengths])
    mask = NestedTensor([torch.arange(atoms, device=device) != 1 for atoms in atom_lengths])
    pool = AtomToTokenMean(backend="oops")
    compiled = torch.compile(
        lambda atom, mapping, token_reference, mask: pool(atom, mapping, token_reference, mask).values(),
        backend="aot_eager",
        fullgraph=True,
        dynamic=True,
    )

    output = compiled(atom.packed_like(atom_values), mapping, token_reference, mask)

    assert output.shape == (6, 4)
    assert torch.isfinite(output).all()
    gradient = torch.autograd.grad(output.square().sum(), atom_values)[0]
    assert torch.isfinite(gradient).all()


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
def test_compiled_pair_windows(device: str) -> None:
    atom_lengths = (3, 8)
    token_lengths = (2, 4)
    pair = NestedTensor([torch.randn(tokens, tokens, 1, device=device) for tokens in token_lengths], ragged_dims=(0, 1))
    pair_values = pair.values().detach().requires_grad_()
    mapping = NestedTensor(
        [torch.arange(atoms, device=device) % tokens for atoms, tokens in zip(atom_lengths, token_lengths, strict=True)]
    )
    mask = NestedTensor([torch.arange(atoms, device=device) < atoms - 2 for atoms in atom_lengths])
    windowing = ClampedLocalAtomWindowing(num_query_atoms=2, num_key_atoms=4)
    broadcast = TokenPairToLocalAtomPairBroadcast()
    compiled = torch.compile(
        lambda pair, mapping, mask: broadcast(pair, mapping, windowing.window_info(mask)).values(),
        backend="aot_eager",
        fullgraph=True,
        dynamic=True,
    )

    output = compiled(pair.packed_like(pair_values), mapping, mask)

    assert output.shape == (6, 2, 4, 1)
    assert torch.isfinite(output).all()
    gradient = torch.autograd.grad(output.square().sum(), pair_values)[0]
    assert torch.isfinite(gradient).all()


@pytest.mark.parametrize("extra_prefix", [(), (1,)])
def test_token_to_atom_broadcast(extra_prefix: tuple[int, ...]) -> None:
    # token -> atom broadcast gathers each atom's token row, here through an arbitrary leading dim
    token_hidden = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]]).reshape(1, *extra_prefix, 3, 2)
    atom_to_token = torch.tensor([[2, 0, 1, 1]])
    atom_hidden = TokenToAtomBroadcast()(token_hidden, atom_to_token)
    broadcast_expected = torch.tensor([[[5.0, 6.0], [1.0, 2.0], [3.0, 4.0], [3.0, 4.0]]]).reshape(
        1, *extra_prefix, 4, 2
    )
    assert torch.equal(atom_hidden, broadcast_expected)


@pytest.mark.parametrize("num_samples", [1, 3])
def test_token_to_atom_broadcast_ragged_lengths_and_gradients(num_samples: int) -> None:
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
    actual_gradient = torch.autograd.grad(actual_loss, values, retain_graph=True)[0]
    expected_gradient = torch.autograd.grad(expected_loss, values)[0]
    torch.testing.assert_close(actual_gradient, expected_gradient)


@pytest.mark.parametrize(
    ("atom_to_token", "expected"),
    [
        # Shared-across-batch layout. q=2,k=4 over 4 atoms gives 2 windows; the centred key offset
        # is (4-2)//2=1, so window w spans atoms [2w-1 .. 2w+2] with token id 0 in padded slots.
        (
            torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]]),
            torch.tensor(
                [
                    [
                        [[0.0, 0.0, 1.0, 2.0], [10.0, 10.0, 11.0, 12.0]],
                        [[21.0, 22.0, 23.0, 20.0], [31.0, 32.0, 33.0, 30.0]],
                    ],
                    [
                        [[100.0, 100.0, 101.0, 102.0], [110.0, 110.0, 111.0, 112.0]],
                        [[121.0, 122.0, 123.0, 120.0], [131.0, 132.0, 133.0, 130.0]],
                    ],
                ]
            ),
        ),
        # Distinct per-batch layout; batch 1 reverses its assignment to tokens [3, 2, 1, 0], using the
        # same centred window geometry over different gathered ids.
        (
            torch.tensor([[0, 1, 2, 3], [3, 2, 1, 0]]),
            torch.tensor(
                [
                    [
                        [[0.0, 0.0, 1.0, 2.0], [10.0, 10.0, 11.0, 12.0]],
                        [[21.0, 22.0, 23.0, 20.0], [31.0, 32.0, 33.0, 30.0]],
                    ],
                    [
                        [[130.0, 133.0, 132.0, 131.0], [120.0, 123.0, 122.0, 121.0]],
                        [[112.0, 111.0, 110.0, 110.0], [102.0, 101.0, 100.0, 100.0]],
                    ],
                ]
            ),
        ),
    ],
    ids=["shared-layout", "per-batch-layout"],
)
def test_local_pair_broadcast(atom_to_token: Tensor, expected: Tensor) -> None:
    # token_pair[b, i, j] = 100*b + 10*i + j uniquely encodes each (row, col) token pair, so a gathered value
    # reads back directly as the (query_token, key_token) the window selected (expected traced in parametrize).
    num_tokens = 4
    token_pair = torch.zeros(2, num_tokens, num_tokens, 1)
    rows = torch.arange(num_tokens).view(num_tokens, 1)
    cols = torch.arange(num_tokens).view(1, num_tokens)
    token_pair[0, :, :, 0] = (10 * rows + cols).float()
    token_pair[1, :, :, 0] = (100 + 10 * rows + cols).float()
    window_info = LocalAtomWindowing(num_query_atoms=2, num_key_atoms=4).window_info(torch.ones(2, 4, dtype=torch.bool))

    atom_pair = TokenPairToLocalAtomPairBroadcast()(token_pair, atom_to_token, window_info)

    assert atom_pair.shape == (2, 2, 2, 4, 1)
    torch.testing.assert_close(atom_pair, expected.unsqueeze(-1))


def test_local_pair_broadcast_follows_clamped_key_index() -> None:
    token_pair = torch.randn(2, 3, 3, 2)
    atom_to_token = torch.tensor([[0, 0, 1, 1, 2, 2], [0, 1, 1, 2, 2, 2]])
    atom_mask = torch.tensor([[True] * 6, [True, True, False, True, False, False]])
    window_info = ClampedLocalAtomWindowing(num_query_atoms=2, num_key_atoms=4).window_info(atom_mask)
    assert window_info.key_index is not None

    atom_pair = TokenPairToLocalAtomPairBroadcast()(token_pair, atom_to_token, window_info)

    # Query slots read their atom's token; key slots read the token of their key_index atom, and token
    # zero where the slot holds no valid atom.
    key_index = window_info.key_index
    key_token = atom_to_token.unsqueeze(-2).expand(-1, key_index.shape[-2], -1).gather(-1, key_index.clamp_min(0))
    key_token = torch.where(key_index >= 0, key_token, 0)
    query_token = atom_to_token.reshape(2, 3, 2)
    batch = torch.arange(2).view(2, 1, 1, 1)
    expected = token_pair[batch, query_token[..., :, None], key_token[..., None, :]]
    assert torch.equal(key_index[1], torch.tensor([[0, 1, -1, 3]]).expand(3, -1))
    torch.testing.assert_close(atom_pair, expected, atol=0, rtol=0)
