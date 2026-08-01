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

r"""Behaviour of ofoldx.modules.attention.msa: row, column, and global-column MSA attention."""

from __future__ import annotations

import pytest
import torch

from ofoldx.modules.attention.msa import (
    MsaColumnAttention,
    MsaColumnGlobalAttention,
    MsaRowAttentionWithPairBias,
)

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


class TestMsaRowAttentionWithPairBias:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_masked_row_updates(self, dtype: torch.dtype) -> None:
        torch.manual_seed(1016)
        module = MsaRowAttentionWithPairBias(msa_size=8, pair_size=4, num_attention_heads=2, backend="auto").to(
            dtype=dtype
        )
        msa = torch.randn(1, 3, 4, 8, dtype=dtype, requires_grad=True)
        pair = torch.randn(1, 4, 4, 4, dtype=dtype, requires_grad=True)
        mask = torch.tensor([[[True, True, True, False], [True, True, False, True], [True, True, True, True]]])

        output = module(msa, pair, msa_mask=mask)
        assert output.shape == msa.shape and output.dtype == dtype
        with torch.no_grad():
            masked = module(msa.masked_fill(~mask.unsqueeze(-1), 0), pair, msa_mask=mask)
        torch.testing.assert_close(output[mask], masked[mask])

        output[mask].float().square().sum().backward()
        assert msa.grad is not None and torch.isfinite(msa.grad).all()
        assert torch.count_nonzero(msa.grad[~mask]) == 0
        assert pair.grad is not None and torch.isfinite(pair.grad).all()


class TestMsaColumnAttention:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_masked_column_updates(self, dtype: torch.dtype) -> None:
        torch.manual_seed(1016)
        module = MsaColumnAttention(msa_size=8, num_attention_heads=2).to(dtype=dtype)
        msa = torch.randn(1, 3, 4, 8, dtype=dtype, requires_grad=True)
        mask = torch.tensor([[[True, True, True, True], [False, True, True, True], [True, False, True, True]]])

        output = module(msa, msa_mask=mask)
        assert output.shape == msa.shape and output.dtype == dtype
        with torch.no_grad():
            masked = module(msa.masked_fill(~mask.unsqueeze(-1), 0), msa_mask=mask)
        torch.testing.assert_close(output[mask], masked[mask])

        output[mask].float().square().sum().backward()
        assert msa.grad is not None and torch.isfinite(msa.grad).all()
        assert torch.count_nonzero(msa.grad[~mask]) == 0


class TestMsaColumnGlobalAttention:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_unavailable_payload_gradients(self, dtype: torch.dtype) -> None:
        torch.manual_seed(1016)
        module = MsaColumnGlobalAttention(msa_size=4, num_attention_heads=2).to(dtype=dtype)
        values = torch.randn(1, 2, 3, 4, dtype=dtype)
        mask = torch.tensor([[[True, True, True], [False, True, False]]])
        values[~mask] = torch.nan
        values.requires_grad_()

        output = module(values, msa_mask=mask)
        assert output.shape == values.shape and output.dtype == dtype
        assert torch.isfinite(output).all()

        gradients = torch.autograd.grad(output.float().square().sum(), (values, *module.parameters()))
        assert all(torch.isfinite(gradient).all() for gradient in gradients)
        assert torch.equal(gradients[0][~mask], torch.zeros_like(gradients[0][~mask]))
