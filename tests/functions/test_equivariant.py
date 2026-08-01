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

import math

import pytest
import torch

from ofoldx.functions.equivariant import clebsch_gordan, spherical_harmonics, spherical_harmonics_up_to, tensor_product


class TestSphericalHarmonics:
    def test_selected_degrees(self) -> None:
        vectors = torch.tensor([[1.0, -2.0, 3.0]], dtype=torch.float64)
        first = math.sqrt(3.0) * vectors
        actual = spherical_harmonics([1, 0, 1], vectors, normalize=False, normalization="component")
        torch.testing.assert_close(actual, torch.cat((first, torch.ones_like(first[:, :1]), first), dim=-1))

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_component_convention_and_gradients(self, dtype: torch.dtype) -> None:
        vectors = torch.tensor(((1.0, 2.0, 3.0), (-2.0, 1.0, 0.5)), dtype=dtype, requires_grad=True)
        output = spherical_harmonics_up_to(vectors, 2, normalize=False, normalization="component")
        x, y, z = vectors.unbind(dim=-1)
        degree_one = torch.stack((math.sqrt(3.0) * x, math.sqrt(3.0) * y, math.sqrt(3.0) * z), dim=-1)
        degree_two = torch.stack(
            (
                math.sqrt(15.0) * x * z,
                math.sqrt(15.0) * x * y,
                math.sqrt(5.0) * (y * y - 0.5 * (x * x + z * z)),
                math.sqrt(15.0) * y * z,
                0.5 * math.sqrt(15.0) * (z * z - x * x),
            ),
            dim=-1,
        )
        expected = torch.cat((torch.ones_like(x)[..., None], degree_one, degree_two), dim=-1)
        assert output.dtype == dtype
        torch.testing.assert_close(output, expected)
        torch.testing.assert_close(
            torch.autograd.grad(output.square().sum(), vectors)[0],
            torch.autograd.grad(expected.square().sum(), vectors)[0],
        )

    def test_zero_vector_gradients(self) -> None:
        vectors = torch.zeros(2, 3, dtype=torch.float64, requires_grad=True)
        output = spherical_harmonics_up_to(vectors, 2, normalization="norm", eps=1.0)
        assert torch.isfinite(output).all()
        gradient = torch.autograd.grad(output.sum(), vectors)[0]
        assert torch.isfinite(gradient).all()


class TestClebschGordan:
    @pytest.mark.parametrize(("degree_in1", "degree_in2", "degree_out"), ((0, 0, 0), (1, 1, 0), (1, 1, 1), (1, 1, 2)))
    def test_shapes_and_normalization(self, degree_in1: int, degree_in2: int, degree_out: int) -> None:
        coupling = clebsch_gordan(degree_in1, degree_in2, degree_out, dtype=torch.float64)
        assert coupling.shape == (2 * degree_in1 + 1, 2 * degree_in2 + 1, 2 * degree_out + 1)
        assert coupling.dtype == torch.float64
        torch.testing.assert_close(coupling.norm(), torch.tensor(1.0, dtype=torch.float64))

    def test_parity_selection_rules(self) -> None:
        forbidden = clebsch_gordan(1, 1, 1, parity=(-1, -1, -1), dtype=torch.float64)
        torch.testing.assert_close(forbidden, torch.zeros(3, 3, 3, dtype=torch.float64))
        allowed = clebsch_gordan(1, 1, 1, parity=(-1, -1, 1), dtype=torch.float64)
        torch.testing.assert_close(allowed, clebsch_gordan(1, 1, 1, dtype=torch.float64))

    def test_invalid_degrees(self) -> None:
        with pytest.raises(ValueError, match="Clebsch-Gordan"):
            clebsch_gordan(0, 0, 1)


class TestTensorProduct:
    @pytest.mark.parametrize("mode", ("uvw", "uvu", "uvv", "uuw", "uuu", "uvuv"))
    def test_connection_modes_and_gradients(self, mode: str) -> None:
        torch.manual_seed(1016)
        u, v, w = 2, 3, 4
        first = torch.randn(2, u, 3, requires_grad=True)
        second = torch.randn(2, v if mode not in ("uuw", "uuu") else u, 3, requires_grad=True)
        coefficients = clebsch_gordan(1, 1, 2, dtype=first.dtype)
        shapes = {"uvw": (u, v, w), "uvu": (u, v), "uvv": (u, v), "uuw": (u, w), "uuu": (u,), "uvuv": (u, v)}
        weights = None if mode == "uvuv" else torch.randn(2, *shapes[mode], requires_grad=True)
        output = tensor_product(first, second, coefficients, connection_mode=mode, weights=weights)
        assert output.dtype == first.dtype and torch.isfinite(output).all()
        inputs = (first, second) if weights is None else (first, second, weights)
        assert all(torch.isfinite(g).all() for g in torch.autograd.grad(output.square().sum(), inputs))
