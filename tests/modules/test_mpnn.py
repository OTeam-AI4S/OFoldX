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
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

# For additional terms and clarifications, please refer to our License FAQ at:
# <https://ofoldx.valtech.ai/about/license-faq/>.

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from ofoldx.modules.mpnn import MpnnProteinFeatureEncoder, MpnnSequenceLoss

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


class TestMpnnSequenceLoss:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("label_smoothing", [0.0, 0.1])
    def test_masked_loss_and_gradients(self, dtype: torch.dtype, label_smoothing: float) -> None:
        logits = torch.tensor(
            [
                [[1.0, -1.0, 0.5], [torch.nan, torch.inf, -torch.inf], [0.5, 0.2, -0.3]],
                [[torch.nan, torch.nan, torch.nan], [0.0, 1.0, -1.0], [2.0, 0.0, 1.0]],
            ],
            dtype=dtype,
            requires_grad=True,
        )
        tokens = torch.tensor([[0, -1, 1], [-1, 2, 1]])
        mask = torch.tensor([[True, False, False], [False, True, True]])

        actual = MpnnSequenceLoss(label_smoothing=label_smoothing)(logits, tokens, mask)
        expected = F.cross_entropy(
            logits[mask],
            tokens[mask],
            label_smoothing=label_smoothing / (1.0 + label_smoothing),
        )
        torch.testing.assert_close(actual, expected)
        actual_grad = torch.autograd.grad(actual, logits, retain_graph=True)[0]
        torch.testing.assert_close(actual_grad, torch.autograd.grad(expected, logits)[0])
        assert not actual_grad[~mask].any()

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
        encoder = MpnnProteinFeatureEncoder(edge_size=8, num_neighbors=2, num_rbf=3).to(dtype)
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
