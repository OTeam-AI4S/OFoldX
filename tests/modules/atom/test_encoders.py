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

r"""Behaviour of ofoldx.modules.atom.encoders: atom conditioning, local attention, and token encoders/decoders."""

from __future__ import annotations

import pytest
import torch
from danling.tensors import NestedTensor

from ofoldx.modules.atom.encoders import (
    AtomConditioner,
    AtomPairEncoder,
    AtomToTokenEncoder,
    CoordinateAtomToTokenEncoder,
    LocalAtomAttention,
    TokenToAtomDecoder,
    TrunkToAtomConditioning,
)
from ofoldx.modules.atom.window import ClampedLocalAtomWindowing, LocalAtomWindowing
from ofoldx.modules.transformer import (
    AtomCrossAttentionTransformerEncoderBlock,
    ConditionedTransformerEncoderBlock,
)

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]
WINDOWINGS = [LocalAtomWindowing, ClampedLocalAtomWindowing]


@pytest.fixture
def atom_layout():
    mask = torch.tensor([[True, True, True, True, False], [True] * 5])
    mapping = torch.tensor([[0, 0, 1, 2, 2], [0, 1, 1, 2, 2]])
    return mask, mapping, LocalAtomWindowing(2, 4).window_info(mask)


class TestAtomConditioner:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_masks_unobserved_atoms(self, dtype: torch.dtype) -> None:
        model = AtomConditioner(atom_feature_size=4, atom_hidden_size=8).to(dtype=dtype)
        features = torch.randn(1, 3, 4, dtype=dtype, requires_grad=True)
        positions = torch.tensor(
            [[[1.0, 2.0, 3.0], [float("nan"), float("inf"), 0.0], [-1.0, 0.5, 2.0]]],
            dtype=dtype,
            requires_grad=True,
        )
        charges = torch.tensor([[[1.0], [float("nan")], [-2.0]]], dtype=dtype, requires_grad=True)
        mask = torch.tensor([[True, False, True]])

        output = model(features, reference_positions=positions, reference_charges=charges, reference_mask=mask)
        assert output.shape == (1, 3, 8) and output.dtype == dtype and torch.isfinite(output).all()
        assert torch.count_nonzero(output[:, 1]) == 0
        output.float().square().sum().backward()
        assert all(
            leaf.grad is not None and torch.count_nonzero(leaf.grad[:, 1]) == 0
            for leaf in (features, positions, charges)
        )

    @pytest.mark.parametrize("samples", [None, 1, 2])
    def test_nested_matches_dense_rows(self, samples: int | None) -> None:
        torch.manual_seed(1016)
        model = AtomConditioner(atom_feature_size=4, atom_hidden_size=8)
        prefix = () if samples is None else (samples,)
        ragged = (0,) if samples is None else (1,)
        features = [torch.randn(*prefix, n, 4) for n in (3, 5)]
        positions = [torch.randn(*prefix, n, 3) for n in (3, 5)]
        charges = [torch.randn(*prefix, n, 1) for n in (3, 5)]
        masks = [(torch.arange(n) != 1).expand(*prefix, n) for n in (3, 5)]
        actual = model(
            NestedTensor(features, ragged_dims=ragged),
            reference_positions=NestedTensor(positions, ragged_dims=ragged),
            reference_charges=NestedTensor(charges, ragged_dims=ragged),
            reference_mask=NestedTensor(masks, ragged_dims=ragged),
        )
        expected = [
            model(f[None], reference_positions=p[None], reference_charges=c[None], reference_mask=m[None])[0]
            for f, p, c, m in zip(features, positions, charges, masks, strict=True)
        ]
        if samples is not None:
            expected = [row.transpose(0, 1) for row in expected]
        torch.testing.assert_close(actual.values(), torch.cat(expected))


class TestAtomPairEncoder:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_broadcasts_samples_and_pair(self, dtype: torch.dtype) -> None:
        torch.manual_seed(1016)
        encoder = AtomPairEncoder(atom_hidden_size=8, atom_pair_hidden_size=4).to(dtype=dtype)
        geometry = LocalAtomWindowing(2, 4)(
            torch.randn(2, 5, 3, dtype=dtype),
            torch.zeros(2, 5, dtype=torch.long),
            torch.tensor([[True, True, False, True, True], [True] * 5]),
        )
        states = torch.randn(2, 2, 5, 8, dtype=dtype, requires_grad=True)
        pair = torch.randn(2, 2, 3, 2, 4, 4, dtype=dtype, requires_grad=True)

        output = encoder(states, geometry, pair)
        assert output.shape == (2, 2, 3, 2, 4, 4) and output.dtype == dtype
        torch.testing.assert_close(output[:, 0], encoder(states[:, 0], geometry, pair[:, 0]), rtol=1e-2, atol=1e-2)
        output.float().square().mean().backward()
        assert states.grad is not None and torch.isfinite(states.grad).all()
        assert pair.grad is not None and torch.isfinite(pair.grad).all()

    def test_nested_matches_dense_rows(self) -> None:
        torch.manual_seed(1016)
        encoder, windowing = AtomPairEncoder(6, 4), ClampedLocalAtomWindowing(2, 4)
        positions, spaces = [torch.randn(n, 3) for n in (3, 5)], [torch.arange(n) // 2 for n in (3, 5)]
        masks, states = [torch.arange(n) != 1 for n in (3, 5)], [torch.randn(n, 6) for n in (3, 5)]
        geometry = windowing(NestedTensor(positions), NestedTensor(spaces), NestedTensor(masks))
        actual = encoder(NestedTensor(states), geometry)
        expected = [
            encoder(s[None], windowing(p[None], sp[None], m[None]))[0]
            for s, p, sp, m in zip(states, positions, spaces, masks, strict=True)
        ]
        torch.testing.assert_close(actual.values(), torch.cat(expected))


class TestTrunkToAtomConditioning:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_sampled_trunk_conditioning(self, dtype: torch.dtype, atom_layout) -> None:
        torch.manual_seed(1016)
        _, mapping, window_info = atom_layout
        module = TrunkToAtomConditioning(6, 5, 8, 4, backend="eager").to(dtype=dtype)
        atom_states = torch.randn(2, 5, 8, dtype=dtype, requires_grad=True)
        single = torch.randn(2, 2, 3, 6, dtype=dtype, requires_grad=True)
        pair = torch.randn(2, 3, 3, 5, dtype=dtype, requires_grad=True)

        atom_cond, local_pair = module(atom_states, single, pair, mapping, window_info)
        assert atom_cond.shape == (2, 2, 5, 8) and local_pair.shape == (2, 3, 2, 4, 4)
        expected_cond, _ = module(atom_states, single[:, 0], pair, mapping, window_info)
        torch.testing.assert_close(atom_cond[:, 0], expected_cond, rtol=1e-2, atol=1e-2)
        (atom_cond.float().sum() + local_pair.float().sum()).backward()
        assert all(leaf.grad is not None and torch.isfinite(leaf.grad).all() for leaf in (atom_states, single, pair))


class TestLocalAtomAttention:
    @pytest.mark.parametrize("window_cls", WINDOWINGS)
    @pytest.mark.parametrize("block", [ConditionedTransformerEncoderBlock, AtomCrossAttentionTransformerEncoderBlock])
    def test_mask_invariance_and_samples(self, window_cls: type[LocalAtomWindowing], block: type) -> None:
        torch.manual_seed(1016)
        attention = LocalAtomAttention(1, 2, 8, 8, block=block, backend="eager")
        mask = torch.tensor([[True, True, False, True, True]])
        window_info = window_cls(2, 4).window_info(mask)
        hidden = torch.randn(1, 2, 5, 8, requires_grad=True)
        cond = torch.randn(1, 5, 8, requires_grad=True)
        bias = torch.randn(1, 3, 2, 4, 2, requires_grad=True)

        output = attention(hidden, cond, bias, mask, window_info)
        torch.testing.assert_close(
            output[:, 0], attention(hidden[:, 0], cond, bias, mask, window_info), rtol=1e-5, atol=1e-5
        )

        perturbed = hidden.detach().clone()
        perturbed[:, :, 2] = torch.randn(1, 2, 8)
        torch.testing.assert_close(
            output[:, :, mask[0]], attention(perturbed, cond.detach(), bias.detach(), mask, window_info)[:, :, mask[0]]
        )
        output.square().mean().backward()
        assert all(leaf.grad is not None and torch.isfinite(leaf.grad).all() for leaf in (hidden, cond, bias))

    @pytest.mark.parametrize("window_cls", WINDOWINGS)
    def test_nested_matches_dense_rows(self, window_cls: type[LocalAtomWindowing]) -> None:
        torch.manual_seed(1016)
        attention = LocalAtomAttention(1, 2, 8, 6, block=ConditionedTransformerEncoderBlock, backend="eager")
        hidden = [torch.randn(n, 8, requires_grad=True) for n in (5, 7)]
        cond = [torch.randn(n, 6, requires_grad=True) for n in (5, 7)]
        biases = [torch.randn(2, 4, 4, 2, requires_grad=True) for _ in (5, 7)]
        masks = [torch.arange(n) != 2 for n in (5, 7)]
        packed_mask = NestedTensor(masks)

        actual = attention(
            NestedTensor(hidden),
            NestedTensor(cond),
            NestedTensor(biases),
            packed_mask,
            window_cls(4, 4).window_info(packed_mask),
        )
        expected = [
            attention(h[None], c[None], b[None], m[None], window_cls(4, 4).window_info(m[None]))[0]
            for h, c, b, m in zip(hidden, cond, biases, masks, strict=True)
        ]
        valid = packed_mask.values()
        torch.testing.assert_close(actual.values()[valid], torch.cat(expected)[valid], rtol=1e-5, atol=1e-5)
        actual.values()[valid].square().sum().backward()
        assert all(leaf.grad is not None and torch.isfinite(leaf.grad).all() for leaf in (*hidden, *cond))


class TestAtomToTokenEncoder:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_pools_masked_atoms(self, dtype: torch.dtype, atom_layout) -> None:
        torch.manual_seed(1016)
        mask, mapping, window_info = atom_layout
        encoder = AtomToTokenEncoder(8, 6, 1, 2, block=AtomCrossAttentionTransformerEncoderBlock, backend="eager").to(
            dtype=dtype
        )
        states = torch.randn(2, 5, 8, dtype=dtype, requires_grad=True)
        bias = torch.randn(2, 3, 2, 4, 2, dtype=dtype, requires_grad=True)
        ref = torch.empty(2, 3, 1, dtype=dtype)

        token = encoder(states, bias, mask, mapping, ref, window_info)
        assert token.shape == (2, 3, 6) and token.dtype == dtype
        perturbed = states.detach().clone()
        perturbed[0, 4] = torch.randn(8, dtype=dtype)
        torch.testing.assert_close(
            encoder(perturbed, bias.detach(), mask, mapping, ref, window_info), token.detach(), rtol=1e-2, atol=1e-2
        )
        token.float().square().mean().backward()
        assert states.grad is not None and torch.isfinite(states.grad).all()


class TestCoordinateAtomToTokenEncoder:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_encodes_noisy_samples(self, dtype: torch.dtype, atom_layout) -> None:
        torch.manual_seed(1016)
        mask, mapping, window_info = atom_layout
        encoder = CoordinateAtomToTokenEncoder(
            8, 6, 1, 2, block=AtomCrossAttentionTransformerEncoderBlock, backend="eager"
        ).to(dtype=dtype)
        cond = torch.randn(2, 5, 8, dtype=dtype, requires_grad=True)
        bias = torch.randn(2, 3, 2, 4, 2, dtype=dtype, requires_grad=True)
        noisy = torch.randn(2, 2, 5, 3, dtype=dtype, requires_grad=True)
        ref = torch.empty(2, 3, 1, dtype=dtype)

        token, atom_query = encoder(noisy, cond, cond, bias, mask, mapping, ref, window_info)
        assert token.shape == (2, 2, 3, 6) and atom_query.shape == (2, 2, 5, 8)
        sample_token, _ = encoder(noisy[:, :1], cond, cond, bias, mask, mapping, ref, window_info)
        torch.testing.assert_close(sample_token[:, 0], token[:, 0], rtol=1e-2, atol=1e-2)
        token.float().square().mean().backward()
        assert all(leaf.grad is not None and torch.isfinite(leaf.grad).all() for leaf in (noisy, cond, bias))


class TestTokenToAtomDecoder:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_decodes_coordinate_updates(self, dtype: torch.dtype, atom_layout) -> None:
        torch.manual_seed(1016)
        mask, mapping, window_info = atom_layout
        decoder = TokenToAtomDecoder(
            6, 8, 1, 2, block=AtomCrossAttentionTransformerEncoderBlock, bias=False, backend="eager"
        ).to(dtype=dtype)
        token = torch.randn(2, 2, 3, 6, dtype=dtype, requires_grad=True)
        query = torch.randn(2, 2, 5, 8, dtype=dtype, requires_grad=True)
        cond = torch.randn(2, 1, 5, 8, dtype=dtype, requires_grad=True)
        bias = torch.randn(2, 1, 3, 2, 4, 2, dtype=dtype, requires_grad=True)

        updates = decoder(token, query, cond, bias, mask, mapping, window_info)
        assert updates.shape == (2, 2, 5, 3) and updates.dtype == dtype
        updates.float().square().mean().backward()
        assert all(leaf.grad is not None and torch.isfinite(leaf.grad).all() for leaf in (token, query, cond, bias))
