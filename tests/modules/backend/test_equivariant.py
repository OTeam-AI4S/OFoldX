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

r"""Behaviour of ofoldx.modules.backend.equivariant: CSR segment reductions and SE(3) tensor operators."""

from __future__ import annotations

import math

import pytest
import torch

from ofoldx.errors import InvalidRequestError
from ofoldx.modules.backend.equivariant import (
    Se3Basis,
    SegmentSoftmaxCsr,
    SegmentSumCsr,
    WeightedTensorProduct,
)
from ofoldx.modules.backend.oops import OOpsUnsupportedError

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


class TestSegmentSumCsr:
    @pytest.mark.parametrize(("dtype", "length"), [(torch.bfloat16, 500), (torch.float16, 5000)])
    def test_long_segment(self, dtype: torch.dtype, length: int) -> None:
        values = torch.ones(length, dtype=dtype, requires_grad=True)
        result = SegmentSumCsr()(values, torch.tensor([0, length]), num_segments=2)
        torch.testing.assert_close(result, values.new_tensor([length, 0]), rtol=0, atol=0)
        torch.testing.assert_close(torch.autograd.grad(result[0], values)[0], torch.ones_like(values))

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_reduces_csr_segments(self, dtype: torch.dtype) -> None:
        values = torch.tensor(((1.0, 10.0), (2.0, 20.0), (3.0, 30.0), (4.0, 40.0)), dtype=dtype, requires_grad=True)
        row_offsets = torch.tensor((0, 2, 2, 4))

        output = SegmentSumCsr(backend="auto")(values, row_offsets, num_segments=4)
        expected = torch.tensor(((3.0, 30.0), (0.0, 0.0), (7.0, 70.0), (0.0, 0.0)), dtype=dtype)
        assert output.dtype == dtype
        torch.testing.assert_close(output, expected)
        output.float().sum().backward()
        assert values.grad is not None and torch.isfinite(values.grad).all()


class TestSegmentSoftmaxCsr:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_normalizes_csr_segments(self, dtype: torch.dtype) -> None:
        logits = torch.tensor((0.0, math.log(3.0), 2.0, 2.0), dtype=dtype, requires_grad=True)
        row_offsets = torch.tensor((0, 2, 4))

        output = SegmentSoftmaxCsr(backend="auto")(logits, row_offsets)
        tol = {torch.float64: 1e-12, torch.float32: 1e-6, torch.float16: 5e-3, torch.bfloat16: 2e-2}[dtype]
        assert output.dtype == dtype
        torch.testing.assert_close(output, torch.tensor((0.25, 0.75, 0.5, 0.5), dtype=dtype), rtol=tol, atol=tol)
        output.float().square().sum().backward()
        assert logits.grad is not None and torch.isfinite(logits.grad).all()


class TestWeightedTensorProduct:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_backend_parity_and_gradients(self, dtype: torch.dtype) -> None:
        torch.manual_seed(1016)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tol = {torch.float64: 1e-12, torch.float32: 1e-3, torch.float16: 5e-3, torch.bfloat16: 3e-2}[dtype]
        features = torch.randn(2, 3, 2, device=device, dtype=dtype, requires_grad=True)
        basis = torch.randn(2, 2, 4, 3, device=device, dtype=dtype, requires_grad=True)
        radial_weights = torch.randn(2, 5, 12, device=device, dtype=dtype, requires_grad=True)

        actual = WeightedTensorProduct(backend="auto")(features, basis, radial_weights)
        expected = WeightedTensorProduct(backend="eager")(features.detach(), basis.detach(), radial_weights.detach())
        assert actual.shape == (2, 5, 3) and actual.dtype == dtype
        torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)

        actual.float().square().mean().backward()
        assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in (features, basis, radial_weights))


class TestSe3Basis:
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_basis_precision(self, dtype: torch.dtype) -> None:
        positions = torch.tensor([[1.0, 2.0, 3.0]], device="cuda", dtype=dtype, requires_grad=True)
        actual = Se3Basis(1)(positions)["0,1"].reshape_as(positions)
        expected = positions / (positions.norm(dim=-1, keepdim=True) * math.sqrt(4 * math.pi))
        torch.testing.assert_close(actual, expected, rtol=1e-13 if dtype == torch.float64 else 1e-5, atol=1e-15)
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), positions)[0], torch.autograd.grad(expected.sum(), positions)[0]
        )
        if dtype == torch.float64:
            with pytest.raises((OOpsUnsupportedError, InvalidRequestError)):
                Se3Basis(1, backend="oops")(positions)

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_basis_degrees_and_gradients(self, dtype: torch.dtype) -> None:
        positions = torch.tensor(((1.0, 2.0, 3.0), (-2.0, 1.0, 0.5)), dtype=dtype, requires_grad=True)

        degree_zero = Se3Basis(0, backend="eager")(positions.detach())
        assert {k: v.shape for k, v in degree_zero.items()} == {
            "0,0": (2, 1, 1, 1),
            "out0_fused": (2, 1, 1, 1),
            "in0_fused": (2, 1, 1, 1),
        }

        degree_one = Se3Basis(1, backend="eager")(positions)
        assert {k: v.shape for k, v in degree_one.items()} == {
            "0,0": (2, 1, 1, 1),
            "0,1": (2, 1, 1, 3),
            "1,0": (2, 3, 1, 1),
            "1,1": (2, 3, 3, 3),
            "out0_fused": (2, 4, 2, 1),
            "out1_fused": (2, 4, 4, 3),
            "in0_fused": (2, 1, 2, 4),
            "in1_fused": (2, 3, 4, 4),
        }
        assert all(v.dtype == dtype and torch.isfinite(v).all() for v in degree_one.values())
        degree_one["1,1"].float().square().sum().backward()
        assert positions.grad is not None and torch.isfinite(positions.grad).all()

    def test_invalid_max_degree(self) -> None:
        with pytest.raises(ValueError, match="max_degree"):
            Se3Basis(2, backend="eager")(torch.ones(2, 3))
