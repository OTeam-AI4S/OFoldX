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

r"""Class-last categorical cross entropy values and gradients."""

from __future__ import annotations

import pytest
import torch

from ofoldx.functions.losses.cross_entropy import cross_entropy


class TestCrossEntropy:
    @pytest.mark.parametrize("shape", [(), (2, 3)])
    @pytest.mark.parametrize("label_smoothing", [0.0, 0.2])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_values_and_gradients(
        self, shape: tuple[int, ...], label_smoothing: float, dtype: torch.dtype, device: str
    ) -> None:
        torch.manual_seed(1016)
        logits = torch.randn(*shape, 5, dtype=dtype, device=device, requires_grad=True)
        labels = torch.randint(5, shape, dtype=torch.int32, device=device)
        log_probs = logits.double().log_softmax(-1)
        nll = -log_probs.gather(-1, labels.long().unsqueeze(-1)).squeeze(-1)
        expected = (1 - label_smoothing) * nll - label_smoothing * log_probs.mean(-1)

        actual = cross_entropy(logits, labels, label_smoothing=label_smoothing)
        torch.testing.assert_close(actual, expected.to(dtype))
        grad = torch.randn_like(actual)
        torch.testing.assert_close(
            torch.autograd.grad(actual, logits, grad)[0],
            torch.autograd.grad(expected, logits, grad.double())[0].to(dtype),
        )

    def test_input_validation(self) -> None:
        with pytest.raises(ValueError, match="label_smoothing"):
            cross_entropy(torch.ones(2), torch.tensor(0), label_smoothing=-0.1)
        with pytest.raises(TypeError, match="integer class indices"):
            cross_entropy(torch.ones(2), torch.tensor(0.5))
