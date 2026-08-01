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

import pytest
import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor

from ofoldx.modules.mpnn import MpnnProteinFeatureEncoder, MpnnSequenceLoss, validate_decoding_ranks

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


class TestMpnnSequenceLoss:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("label_smoothing", [0.0, 0.1])
    def test_ragged_and_masked_gradients(self, dtype: torch.dtype, label_smoothing: float) -> None:
        values = torch.tensor(
            [
                [1.0, -1.0, 0.5],
                [torch.nan, torch.inf, -torch.inf],
                [torch.nan, torch.nan, torch.nan],
                [0.0, 1.0, -1.0],
                [2.0, 0.0, 1.0],
            ],
            dtype=dtype,
            requires_grad=True,
        )
        layout = NestedTensor([torch.empty(2, 3), torch.empty(3, 3)], ragged_dims=(0,))
        tokens = NestedTensor([torch.tensor([0, -1]), torch.tensor([-1, 2, 1])], ragged_dims=(0,))
        mask = NestedTensor([torch.tensor([True, False]), torch.tensor([False, True, True])], ragged_dims=(0,))

        actual = MpnnSequenceLoss(label_smoothing=label_smoothing)(layout.packed_like(values), tokens, mask)
        expected = F.cross_entropy(
            values[mask.values()],
            tokens.values()[mask.values()],
            label_smoothing=label_smoothing / (1.0 + label_smoothing),
        )
        torch.testing.assert_close(actual, expected)
        actual_grad = torch.autograd.grad(actual, values, retain_graph=True)[0]
        torch.testing.assert_close(actual_grad, torch.autograd.grad(expected, values)[0])
        assert not actual_grad[~mask.values()].any()

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_overflow_safe_dtypes(self, dtype: torch.dtype) -> None:
        logits = torch.tensor([[[-32768.0, 0.0]] * 3], dtype=dtype, requires_grad=True)
        loss = MpnnSequenceLoss(label_smoothing=0.0)(
            logits, torch.zeros(1, 3, dtype=torch.long), torch.ones(1, 3, dtype=torch.bool)
        )
        assert loss.dtype == dtype
        torch.testing.assert_close(loss, logits.new_tensor(32768.0))
        torch.testing.assert_close(torch.autograd.grad(loss, logits)[0], logits.new_tensor([[[-1 / 3, 1 / 3]] * 3]))

    def test_invalid_inputs_rejected(self) -> None:
        with pytest.raises(TypeError, match="boolean scored-residue availability"):
            MpnnSequenceLoss()(torch.zeros(1, 1, 2), torch.zeros(1, 1, dtype=torch.long), torch.zeros(1, 1))
        with pytest.raises(ValueError, match="positive target mass"):
            MpnnSequenceLoss()(torch.tensor([[[0.0, -torch.inf]]]), torch.tensor([[0]]), torch.tensor([[True]]))


class TestMpnnProteinFeatureEncoder:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_unavailable_backbone_gradients(self, dtype: torch.dtype) -> None:
        encoder = MpnnProteinFeatureEncoder(edge_size=8, num_neighbors=2, num_rbf=3, backend="eager").to(dtype)
        coordinates = torch.randn(1, 3, 4, 3, dtype=dtype)
        coordinates[:, 1] = float("nan")
        coordinates.requires_grad_()

        edges, neighbors, valid = encoder(
            coordinates,
            torch.tensor([[True, False, True]]),
            torch.arange(3).unsqueeze(0),
            torch.zeros(1, 3, dtype=torch.long),
        )
        assert edges.shape == (1, 3, 2, 8) and neighbors.shape == (1, 3, 2) and valid.shape == (1, 3, 2)
        assert edges.dtype == dtype and torch.isfinite(edges).all()
        grad = torch.autograd.grad(edges.float().square().sum(), coordinates)[0]
        assert torch.isfinite(grad).all() and torch.count_nonzero(grad[:, 1]) == 0


class TestDecodingRanks:
    @pytest.mark.parametrize(
        ("ranks", "groups"),
        [
            ([[-5, 12, -5, 3]], [[2, 0, 2, 1]]),
            ([[8, 8, -2], [-3, 14, 14]], [[0, 0, 1], [2, 1, 1]]),
            ([[]], [[]]),
        ],
    )
    def test_valid_tied_groups(self, ranks: list[list[int]], groups: list[list[int]]) -> None:
        rank_tensor = torch.tensor(ranks, dtype=torch.long)
        validate_decoding_ranks(rank_tensor, torch.tensor(groups, dtype=torch.long))

    @pytest.mark.parametrize(
        ("ranks", "groups", "error", "message"),
        [
            ([[0, 1]], [[0]], ValueError, "wrong exact shape"),
            ([[0.0, 1.0]], [[0, 1]], TypeError, "dtype torch.long"),
            ([[0, 1]], [[0, 0]], AssertionError, "equal decoding ranks"),
            ([[4, 4]], [[0, 1]], AssertionError, "distinct decoding ranks"),
        ],
    )
    def test_invalid_ranks_rejected(self, ranks: list, groups: list, error: type[Exception], message: str) -> None:
        with pytest.raises(error, match=message):
            validate_decoding_ranks(torch.tensor(ranks), torch.tensor(groups))
