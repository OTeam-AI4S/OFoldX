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

r"""Behaviour of ofoldx.modules.head.confidence: atom, token, and pair confidence heads."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from ofoldx.modules.head.confidence import (
    AtomConfidenceProjector,
    ConfidenceHead,
    ConfidencePairEmbedder,
    PairConfidenceProjector,
    TokenConfidenceOutputHead,
)

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


class IdentityPairformer(nn.Module):
    def forward(
        self,
        single: torch.Tensor,
        pair: torch.Tensor,
        *,
        pair_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del pair_mask
        return single, pair


class TestConfidencePairEmbedder:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_distance_bins_and_gradients(self, dtype: torch.dtype) -> None:
        embedder = ConfidencePairEmbedder(token_feature_size=2, pair_size=2).to(dtype=dtype)
        with torch.no_grad():
            embedder.distance_one_hot_projection.weight.copy_(torch.arange(1, 79, dtype=dtype).reshape(2, 39))

        distance = torch.tensor([3.25, 3.26, 4.50, 4.51, 100.0], dtype=dtype)
        pair = torch.zeros(5, 2, dtype=dtype, requires_grad=True)
        actual = embedder.embed_distance(pair, distance)
        weight = embedder.distance_one_hot_projection.weight.detach()
        expected = torch.stack([torch.zeros(2, dtype=dtype), weight[:, 0], weight[:, 0], weight[:, 1], weight[:, 38]])
        torch.testing.assert_close(actual, expected)

        grads = torch.autograd.grad(actual.sum(), (pair, embedder.distance_one_hot_projection.weight))
        assert all(torch.isfinite(g).all() for g in grads)

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_embeds_pair_and_coordinates(self, dtype: torch.dtype) -> None:
        embedder = ConfidencePairEmbedder(token_feature_size=4, pair_size=6).to(dtype=dtype)
        pair = torch.randn(1, 3, 3, 6, dtype=dtype, requires_grad=True)
        tokens = torch.randn(1, 3, 4, dtype=dtype, requires_grad=True)
        coords = torch.tensor([[[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [10.0, 0.0, 0.0]]], dtype=dtype)

        out = embedder(pair, tokens, coords)
        assert out.shape == (1, 3, 3, 6) and out.dtype == dtype
        grads = torch.autograd.grad(out.float().sum(), (pair, tokens))
        assert all(torch.isfinite(g).all() for g in grads)


class TestAtomConfidenceProjector:
    def test_rejects_exceeding_atom_limit(self) -> None:
        projector = AtomConfidenceProjector(single_size=4, max_atoms_per_token=2)
        with pytest.raises(ValueError, match="max_atoms_per_token=2"):
            projector(torch.randn(1, 1, 4), torch.zeros(1, 1, dtype=torch.long), torch.tensor([[2]]))

    def test_dynamic_fullgraph_compile(self) -> None:
        projector = AtomConfidenceProjector(single_size=4, max_atoms_per_token=3)
        with torch.no_grad():
            projector.plddt_weight.normal_()
            projector.resolved_weight.normal_()
        compiled = torch.compile(projector, backend="eager", fullgraph=True, dynamic=True)
        single = torch.randn(1, 3, 4)

        for atom_to_token, atom_token_index in (
            (torch.tensor([[0, 0, 1, 2]]), torch.tensor([[0, 1, 0, 0]])),
            (torch.tensor([[1, 1]]), torch.tensor([[0, 1]])),
        ):
            torch.testing.assert_close(
                compiled(single, atom_to_token, atom_token_index),
                projector(single, atom_to_token, atom_token_index),
            )


class TestTokenAndPairConfidenceHeads:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_token_and_pair_readouts(self, dtype: torch.dtype) -> None:
        token_head = TokenConfidenceOutputHead(
            single_size=6, pair_size=4, num_plddt_bins=8, num_pae_bins=5, num_pde_bins=7
        ).to(dtype=dtype)
        single = torch.randn(1, 3, 6, dtype=dtype, requires_grad=True)
        pair = torch.randn(1, 3, 3, 4, dtype=dtype, requires_grad=True)

        readout = token_head(single, pair)
        assert set(readout) == {"pde_logits", "plddt_logits", "resolved_logits", "pae_logits"}
        torch.testing.assert_close(readout["pde_logits"], readout["pde_logits"].transpose(-2, -3))

        pair_proj = PairConfidenceProjector(pair_size=4, num_pae_bins=5, num_pde_bins=7).to(dtype=dtype)
        pae, pde = pair_proj(pair)
        assert pae.shape == (1, 3, 3, 5) and pde.shape == (1, 3, 3, 7)
        assert pae.dtype == pde.dtype == dtype
        torch.testing.assert_close(pde, pde.transpose(-2, -3))

        loss = readout["plddt_logits"].float().sum() + pae.float().sum() + pde.float().sum()
        grads = torch.autograd.grad(loss, (single, pair))
        assert all(torch.isfinite(g).all() for g in grads)

    @pytest.mark.parametrize("amp", [False, True], ids=["eager", "autocast"])
    def test_mixed_precision_readouts(self, amp: bool) -> None:
        atom_projector = AtomConfidenceProjector(single_size=4, max_atoms_per_token=2)
        pair_projector = PairConfidenceProjector(pair_size=4, num_pae_bins=5, num_pde_bins=7)
        with torch.no_grad():
            atom_projector.plddt_weight.normal_()
            atom_projector.resolved_weight.normal_()
        single = torch.randn(1, 2, 4, dtype=torch.bfloat16)
        pair = torch.randn(1, 2, 2, 4, dtype=torch.bfloat16)
        atom_to_token = torch.tensor([[0, 1, 1]])
        atom_token_index = torch.tensor([[0, 0, 1]])

        expected_atom = atom_projector(single.float(), atom_to_token, atom_token_index)
        expected_pair = pair_projector(pair.float())
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=amp):
            actual_atom = atom_projector(single, atom_to_token, atom_token_index)
            actual_pair = pair_projector(pair)

        torch.testing.assert_close(actual_atom, expected_atom)
        torch.testing.assert_close(actual_pair, expected_pair)

    def test_full_confidence_head(self) -> None:
        head = ConfidenceHead(
            token_feature_size=4,
            single_size=6,
            pair_size=8,
            num_plddt_bins=10,
            num_pae_bins=12,
            num_pde_bins=12,
            max_atoms_per_token=3,
            single_max_abs=2.0,
        )
        with torch.no_grad():
            head.atom_projector.plddt_weight.normal_()
            head.atom_projector.resolved_weight.normal_()

        single = torch.full((1, 2, 6), 10.0, requires_grad=True)
        pair = torch.randn(1, 2, 2, 8, requires_grad=True)
        token_emb = torch.randn(1, 2, 4)
        coords = torch.randn(1, 2, 3, 3)
        plddt, pae, pde, resolved = head(
            single,
            pair,
            token_emb,
            coords,
            token_representative_atom_index=torch.tensor([[0, 2]]),
            atom_to_token=torch.tensor([[0, 0, 1]]),
            atom_token_index=torch.tensor([[0, 1, 0]]),
            pairformer_stack=IdentityPairformer(),
        )
        assert plddt.shape == (1, 2, 3, 10) and resolved.shape == (1, 2, 3, 2)
        assert pae.shape == pde.shape == (1, 2, 2, 2, 12)
        grad_pair = torch.autograd.grad((plddt.sum() + pae.sum() + pde.sum() + resolved.sum()), pair)[0]
        assert torch.isfinite(grad_pair).all()
