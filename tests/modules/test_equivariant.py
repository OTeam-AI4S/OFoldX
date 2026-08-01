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

import math

import pytest
import torch

from ofoldx.functions.equivariant import clebsch_gordan, spherical_harmonics_up_to
from ofoldx.modules.equivariant import (
    ChunkedTensorProductConvLayer,
    FullTensorProduct,
    Linear,
    Se3Basis,
    SegmentSoftmaxCsr,
    SegmentSumCsr,
    SphericalHarmonics,
    TensorProductConvLayer,
    WeightedTensorProduct,
)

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

        output = SegmentSumCsr()(values, row_offsets, num_segments=4)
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

        output = SegmentSoftmaxCsr()(logits, row_offsets)
        tol = {torch.float64: 1e-12, torch.float32: 1e-6, torch.float16: 5e-3, torch.bfloat16: 2e-2}[dtype]
        assert output.dtype == dtype
        torch.testing.assert_close(output, torch.tensor((0.25, 0.75, 0.5, 0.5), dtype=dtype), rtol=tol, atol=tol)
        output.float().square().sum().backward()
        assert logits.grad is not None and torch.isfinite(logits.grad).all()


class TestWeightedTensorProduct:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_radial_channels(self, dtype: torch.dtype) -> None:
        torch.manual_seed(1016)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        features, basis, weights = (
            torch.randint(-1, 2, shape, device=device, dtype=dtype, requires_grad=True)
            for shape in ((2, 3, 2), (2, 2, 4, 3), (2, 5, 12))
        )
        actual = WeightedTensorProduct()(features, basis, weights)
        expected = torch.einsum("eci,eifd,eocf->eod", features, basis, weights.unflatten(-1, (3, 4)))
        torch.testing.assert_close(actual, expected)
        inputs = (features, basis, weights)
        grad = torch.randint_like(actual, -1, 2)
        torch.testing.assert_close(
            torch.autograd.grad(actual, inputs, grad), torch.autograd.grad(expected, inputs, grad)
        )


class TestSphericalHarmonics:
    @pytest.mark.parametrize("normalization", ("integral", "component", "norm"))
    @pytest.mark.parametrize("max_degree", (0, 1, 2, 4))
    def test_block_norms(self, normalization: str, max_degree: int) -> None:
        torch.manual_seed(2026)
        vectors = torch.randn(7, 3, dtype=torch.float64)
        output = SphericalHarmonics(max_degree, normalization=normalization)(vectors)
        assert output.shape == (7, (max_degree + 1) ** 2)
        expected = {
            "integral": lambda degree: (2 * degree + 1) / (4 * math.pi),
            "component": lambda degree: float(2 * degree + 1),
            "norm": lambda degree: 1.0,
        }[normalization]
        for degree in range(max_degree + 1):
            block = output[..., degree * degree : (degree + 1) * (degree + 1)]
            torch.testing.assert_close(
                block.square().sum(dim=-1), torch.full((7,), expected(degree), dtype=torch.float64)
            )

    def test_invalid_arguments(self) -> None:
        with pytest.raises(ValueError, match="max_degree"):
            SphericalHarmonics(-1)
        with pytest.raises(ValueError, match="normalization"):
            SphericalHarmonics(1, normalization="unknown")
        with pytest.raises(ValueError, match="eps"):
            SphericalHarmonics(1, eps=-1.0)


class TestFullTensorProduct:
    def test_scalar_projection(self) -> None:
        product = FullTensorProduct("1o", "1o", filter_ir_out=["0e"])
        x = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64, requires_grad=True)
        scalar = product(x, x)
        torch.testing.assert_close(scalar, x.square().sum(-1, keepdim=True) / math.sqrt(3), rtol=1e-14, atol=0)
        torch.testing.assert_close(torch.autograd.grad(scalar.sum(), x)[0], 2 * x / math.sqrt(3))


class TestLinear:
    def test_weight_views_exclude_bias(self) -> None:
        layer = Linear("0e", "0e", biases=True)
        (view,) = layer.weight_views()
        torch.testing.assert_close(view, layer.weight.reshape(1, 1))
        torch.testing.assert_close(layer.weight_view_for_instruction(0), view)
        with pytest.raises(ValueError, match="bias"):
            layer.weight_view_for_instruction(1)


class TestTensorProductConvolution:
    @pytest.mark.parametrize("layer", [TensorProductConvLayer, ChunkedTensorProductConvLayer], ids=["dense", "chunked"])
    def test_empty_edge_targets(self, layer: type[torch.nn.Module]) -> None:
        convolution = layer("1x0e", "1x0e", "1x0e", 4, residual=False, batch_norm=False).double()
        nodes = torch.ones(3, 1, dtype=torch.float64)
        result = convolution(
            nodes, torch.empty(2, 0, dtype=torch.long), nodes.new_empty(0, 4), nodes.new_empty(0, 1), out_nodes=2
        )
        torch.testing.assert_close(result, nodes.new_zeros(2, 1))


class TestSe3Basis:
    def test_autocast_preserves_input_precision(self) -> None:
        positions = torch.randn(4, 3, dtype=torch.float32)
        expected = Se3Basis(1)(positions)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            actual = Se3Basis(1)(positions)
        for name, value in expected.items():
            assert actual[name].dtype == torch.float32
            torch.testing.assert_close(actual[name], value)

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_basis_degrees_and_gradients(self, dtype: torch.dtype) -> None:
        positions = torch.tensor(((1.0, 2.0, 3.0), (-2.0, 1.0, 0.5)), dtype=dtype, requires_grad=True)

        degree_zero = Se3Basis(0)(positions.detach())
        assert {k: v.shape for k, v in degree_zero.items()} == {
            "0,0": (2, 1, 1, 1),
            "out0_fused": (2, 1, 1, 1),
            "in0_fused": (2, 1, 1, 1),
        }

        degree_one = Se3Basis(1)(positions)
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

    @pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
    @pytest.mark.parametrize("use_pad_trick", (False, True))
    @pytest.mark.parametrize("fully_fused", (False, True))
    def test_packed_layouts(self, dtype: torch.dtype, use_pad_trick: bool, fully_fused: bool) -> None:
        max_degree = 2
        width = (max_degree + 1) ** 2
        positions = torch.tensor(((1.0, 2.0, 3.0), (-2.0, 1.0, 0.5)), dtype=dtype)
        basis = Se3Basis(max_degree, use_pad_trick=use_pad_trick, fully_fused=fully_fused)(positions)

        padding = int(use_pad_trick)
        for incoming in range(max_degree + 1):
            for outgoing in range(max_degree + 1):
                frequencies = 2 * min(incoming, outgoing) + 1
                key = f"{incoming},{outgoing}"
                assert basis[key].shape == (2, 2 * incoming + 1, frequencies, 2 * outgoing + 1 + padding)
                if use_pad_trick:
                    assert torch.equal(basis[key][..., -1], torch.zeros_like(basis[key][..., -1]))
        for outgoing in range(max_degree + 1):
            out_frequencies = sum(2 * min(incoming, outgoing) + 1 for incoming in range(max_degree + 1))
            assert basis[f"out{outgoing}_fused"].shape == (2, width, out_frequencies, 2 * outgoing + 1 + padding)
        for incoming in range(max_degree + 1):
            in_frequencies = sum(2 * min(incoming, outgoing) + 1 for outgoing in range(max_degree + 1))
            assert basis[f"in{incoming}_fused"].shape == (2, 2 * incoming + 1, in_frequencies, width)
        if fully_fused:
            frequencies = sum(
                2 * min(incoming, outgoing) + 1
                for incoming in range(max_degree + 1)
                for outgoing in range(max_degree + 1)
            )
            assert basis["fully_fused"].shape == (2, width, frequencies, width)
        else:
            assert "fully_fused" not in basis

    def test_matches_harmonics_and_coupling(self) -> None:
        max_degree = 2
        positions = torch.tensor(((1.0, 2.0, 3.0), (-2.0, 1.0, 0.5)), dtype=torch.float64)
        basis = Se3Basis(max_degree)(positions)
        harmonics = spherical_harmonics_up_to(positions, 2 * max_degree)
        for incoming in range(max_degree + 1):
            for outgoing in range(max_degree + 1):
                factors = []
                for harmonic_degree in range(abs(incoming - outgoing), incoming + outgoing + 1):
                    block = harmonics[..., harmonic_degree * harmonic_degree : (harmonic_degree + 1) ** 2]
                    coupling = clebsch_gordan(harmonic_degree, incoming, outgoing, dtype=positions.dtype)
                    factor = torch.matmul(block, coupling.reshape(2 * harmonic_degree + 1, -1))
                    factors.append(factor.reshape(2, 2 * incoming + 1, 2 * outgoing + 1))
                torch.testing.assert_close(basis[f"{incoming},{outgoing}"], torch.stack(factors, dim=-2))
