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

r"""Class-last categorical cross entropy values, gradients, and provider requests."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor

from ofoldx.errors import InvalidRequestError
from ofoldx.modules.backend import cross_entropy
from ofoldx.modules.backend.oops import OOpsUnsupportedError
from tests.modules import require_oops


class TestCrossEntropy:
    @pytest.mark.parametrize("shape", [(), (2, 3)])
    @pytest.mark.parametrize("label_smoothing", [0.0, 0.2, 1.0])
    @pytest.mark.parametrize(
        ("backend", "dtype"),
        [("auto", torch.float64), ("oops", torch.float16), ("oops", torch.bfloat16), ("oops", torch.float32)],
    )
    def test_integer_targets(
        self, shape: tuple[int, ...], label_smoothing: float, backend: str, dtype: torch.dtype
    ) -> None:
        device = "cpu" if backend == "auto" else "cuda"
        if backend == "oops":
            if not torch.cuda.is_available():
                pytest.skip("OOps cross entropy requires CUDA")
            require_oops("cross_entropy")
        torch.manual_seed(1016)
        logits = torch.randn(*shape, 5, dtype=dtype, device=device, requires_grad=True)
        labels = torch.randint(5, shape, dtype=torch.int32, device=device)
        log_probs = logits.double().log_softmax(-1)
        nll = -log_probs.gather(-1, labels.long().unsqueeze(-1)).squeeze(-1)
        expected = (1 - label_smoothing) * nll - label_smoothing * log_probs.mean(-1)

        actual = cross_entropy(logits, labels, label_smoothing=label_smoothing, backend=backend)
        torch.testing.assert_close(actual, expected.to(dtype))
        grad = torch.randn_like(actual)
        torch.testing.assert_close(
            torch.autograd.grad(actual, logits, grad)[0], torch.autograd.grad(expected, logits, grad.double())[0]
        )

    @pytest.mark.parametrize("label_smoothing", [-0.1, 1.1, float("nan")])
    def test_invalid_smoothing(self, label_smoothing: float) -> None:
        with pytest.raises(ValueError, match="label_smoothing"):
            cross_entropy(torch.ones(2), torch.tensor(0), label_smoothing=label_smoothing, backend="eager")

    @pytest.mark.parametrize("labels", [torch.tensor(True), torch.tensor(0.5), torch.tensor([0.5, 0.5])])
    def test_requires_integer_targets(self, labels: torch.Tensor) -> None:
        with pytest.raises(TypeError, match="integer class indices"):
            cross_entropy(torch.ones(2), labels, backend="eager")

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_nested_targets(self, dtype: torch.dtype) -> None:
        logits = [torch.randn(n, 4, dtype=dtype, requires_grad=True) for n in (3, 1)]
        labels = [torch.randint(4, (n,), dtype=torch.int32) for n in (3, 1)]
        nested_logits = NestedTensor(logits, ragged_dims=(0,))
        nested_labels = NestedTensor(labels, ragged_dims=(0,))
        actual = cross_entropy(nested_logits, nested_labels, label_smoothing=0.25, backend="auto")
        expected = [
            F.cross_entropy(x, y.long(), reduction="none", label_smoothing=0.25)
            for x, y in zip(logits, labels, strict=True)
        ]
        for loss, reference in zip(actual, expected, strict=True):
            torch.testing.assert_close(loss, reference)
        torch.testing.assert_close(
            torch.autograd.grad(actual.values().sum(), logits), torch.autograd.grad(torch.cat(expected).sum(), logits)
        )

    def test_nested_backend_requests(self) -> None:
        logits = NestedTensor([torch.ones(2, 3), torch.ones(1, 3)], ragged_dims=(0,))
        labels = NestedTensor([torch.tensor([1, 2]), torch.tensor([0])], ragged_dims=(0,))
        with pytest.raises(ValueError, match="unsupported backend"):
            cross_entropy(logits, labels, backend="unknown")
        with pytest.raises((OOpsUnsupportedError, InvalidRequestError)):
            cross_entropy(logits, labels, backend="oops")
