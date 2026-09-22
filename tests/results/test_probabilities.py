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

r"""Behavior of ofoldx.results.probabilities."""

from __future__ import annotations

import pytest
import torch

from ofoldx.data.molecular import ComponentRef
from ofoldx.results.probabilities import bind_autoregressive_probabilities

TOLERANCES = {
    torch.float16: (5e-3, 5e-3),
    torch.bfloat16: (3e-2, 3e-2),
    torch.float32: (1e-6, 1e-6),
    torch.float64: (1e-12, 1e-12),
}


class TestAutoregressiveProbabilities:
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
    @pytest.mark.parametrize("rank_ndim", [2, 3])
    def test_binding_and_probabilities(self, peptide, rank_ndim: int, dtype: torch.dtype) -> None:
        atol, rtol = TOLERANCES[dtype]
        target = peptide("ALA", "GLY", "ALA")
        components = torch.tensor([[2, -1, 0, 1, 2]])
        tokens = torch.tensor([[4, 3, 2, 1, 0]])
        residue_mask = torch.tensor([[True, False, True, True, True]])
        design_mask = torch.tensor([[False, False, True, True, False]])
        generator = torch.Generator().manual_seed(19)
        logits = torch.randn(2, 5, 7, generator=generator).to(dtype).requires_grad_()
        ranks = torch.arange(2 * 5).reshape(2, 5) if rank_ndim == 2 else torch.arange(2 * 5 * 5).reshape(2, 5, 5)
        result = bind_autoregressive_probabilities(target, components, tokens, residue_mask, design_mask, logits, ranks)
        assert result.target is target
        torch.testing.assert_close(result.logits, logits)
        torch.testing.assert_close(result.decoding_ranks, ranks)
        assert result.component_references == (
            ComponentRef("A", 2),
            None,
            ComponentRef("A", 0),
            ComponentRef("A", 1),
            ComponentRef("A", 2),
        )
        for output, operand in (
            (result.sequence_tokens, tokens),
            (result.residue_mask, residue_mask),
            (result.design_mask, design_mask),
        ):
            torch.testing.assert_close(output, operand[0])
        masses = logits.detach().double().exp()
        probabilities = masses / masses.sum(-1, keepdim=True)
        first, second = probabilities.unbind()
        for actual, expected in (
            (result.probabilities, probabilities),
            (result.log_probabilities, probabilities.log()),
            (result.mean_probabilities, (first + second) / 2),
            (result.probability_standard_deviation, (first - second).abs() / 2),
        ):
            torch.testing.assert_close(actual, expected.to(dtype), atol=atol, rtol=rtol)
        cotangent = torch.arange(7, dtype=dtype).expand_as(logits)
        (grad,) = torch.autograd.grad(result.probabilities, logits, cotangent)
        expected_grad = probabilities * (cotangent - (probabilities * cotangent).sum(-1, keepdim=True))
        torch.testing.assert_close(grad, expected_grad.to(dtype), atol=atol, rtol=rtol)
