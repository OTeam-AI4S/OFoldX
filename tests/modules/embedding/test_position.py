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

r"""Behaviour of ofoldx.modules.embedding.position: relative-position buckets and chunked pair embedding."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from ofoldx.functions.embedding.position import RelativePositionBuckets, generate_relative_position_features
from ofoldx.modules.embedding.position import RelativePositionEmbedder

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


def make_buckets(
    residue_index: torch.Tensor,
    *,
    chain_index: torch.Tensor | None = None,
    entity_index: torch.Tensor | None = None,
    symmetry_index: torch.Tensor | None = None,
    cyclic_period: torch.Tensor | None = None,
    chain_gate: str = "same_entity",
    dtype: torch.dtype = torch.float32,
) -> RelativePositionBuckets:
    zeros = torch.zeros_like(residue_index)
    return generate_relative_position_features(
        residue_index=residue_index,
        chain_index=zeros if chain_index is None else chain_index,
        entity_index=zeros if entity_index is None else entity_index,
        symmetry_index=zeros if symmetry_index is None else symmetry_index,
        token_index=residue_index,
        cyclic_period=cyclic_period,
        chain_gate=chain_gate,  # type: ignore[arg-type]
        dtype=dtype,
    )


class TestGenerateRelativePositionFeatures:
    def test_metadata_buckets(self) -> None:
        idx = torch.tensor([[0, 1, 0, 1]])
        chain = torch.tensor([[0, 0, 1, 1]])
        buckets = make_buckets(idx, chain_index=chain, entity_index=chain, symmetry_index=chain)

        assert torch.equal(
            buckets.residue_bucket,
            torch.tensor([[[32, 31, 65, 65], [33, 32, 65, 65], [65, 65, 32, 31], [65, 65, 33, 32]]]),
        )
        assert torch.equal(
            buckets.token_bucket,
            torch.tensor([[[32, 65, 65, 65], [65, 32, 65, 65], [65, 65, 32, 65], [65, 65, 65, 32]]]),
        )
        assert torch.equal(
            buckets.chain_bucket,
            torch.tensor([[[2, 2, 5, 5], [2, 2, 5, 5], [5, 5, 2, 2], [5, 5, 2, 2]]]),
        )
        assert torch.equal(buckets.same_entity, chain[..., :, None] == chain[..., None, :])

    @pytest.mark.parametrize("period", [None, 0.0, 5.0])
    def test_cyclic_period(self, period: float | None) -> None:
        cyclic = None if period is None else torch.full((1, 2), period)
        buckets = make_buckets(torch.tensor([[0, 5]]), cyclic_period=cyclic)
        expected = torch.tensor([[[32, 32], [32, 32]]]) if period else torch.tensor([[[32, 27], [37, 32]]])
        assert torch.equal(buckets.residue_bucket, expected)

    def test_per_token_periods(self) -> None:
        buckets = make_buckets(torch.tensor([[0, 5]]), cyclic_period=torch.tensor([[0.0, 5.0]]))
        assert torch.equal(buckets.residue_bucket, torch.tensor([[[32, 32], [37, 32]]]))

    def test_chain_gate_modes(self) -> None:
        buckets = make_buckets(
            torch.tensor([[0, 1, 0, 0]]),
            chain_index=torch.tensor([[0, 0, 1, 2]]),
            entity_index=torch.tensor([[0, 0, 0, 1]]),
            symmetry_index=torch.tensor([[0, 0, 1, 2]]),
            chain_gate="not_same_chain",
        )
        assert torch.equal(
            buckets.chain_bucket,
            torch.tensor([[[5, 5, 1, 0], [5, 5, 1, 0], [3, 3, 5, 1], [4, 4, 3, 5]]]),
        )


class TestRelativePositionEmbedder:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_matches_dense_one_hot(self, dtype: torch.dtype) -> None:
        torch.manual_seed(1016)
        embedder = RelativePositionEmbedder(pair_size=8).to(dtype)
        buckets = make_buckets(torch.tensor([[0, 1, 2]]), dtype=dtype)

        output = embedder(buckets)
        dense = torch.cat(
            [
                F.one_hot(buckets.residue_bucket, buckets.residue_size),
                F.one_hot(buckets.token_bucket, buckets.residue_size),
                buckets.same_entity.unsqueeze(-1).long(),
                F.one_hot(buckets.chain_bucket, buckets.chain_size),
            ],
            dim=-1,
        ).to(dtype)

        assert output.dtype == dtype
        tol = 8 * torch.finfo(dtype).eps
        torch.testing.assert_close(output, embedder.output_projection(dense), atol=tol, rtol=tol)

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_chunked_inference_parity(self, dtype: torch.dtype) -> None:
        torch.manual_seed(1016)
        embedder = RelativePositionEmbedder(pair_size=12).eval()
        buckets = make_buckets(
            torch.tensor([[0, 1, 2, 0, 1, 0, 1]]),
            chain_index=torch.tensor([[0, 0, 0, 1, 1, 2, 2]]),
            entity_index=torch.tensor([[0, 0, 0, 0, 0, 1, 1]]),
            symmetry_index=torch.tensor([[0, 0, 0, 1, 1, 0, 0]]),
        )
        buckets = replace(buckets, dtype=dtype)

        with torch.no_grad():
            embedder.inference_pair_chunk_size = None
            unchunked = embedder(buckets)
            embedder.inference_pair_chunk_size = 14
            chunked = embedder(buckets)

        assert chunked.dtype == dtype and chunked.shape == (1, 7, 7, 12)
        torch.testing.assert_close(chunked, unchunked)
