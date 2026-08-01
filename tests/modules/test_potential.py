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

from ofoldx.modules.potential import (
    chain_center_separation,
    flat_bottom_radial_potential,
    indexed_distance,
    indexed_distance_with_gradient,
    indexed_signed_dihedral,
    indexed_signed_dihedral_with_gradient,
    linear_flat_bottom_derivative,
    linear_flat_bottom_energy,
    smooth_coordination_potential,
    substrate_interaction_potential,
)

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


class TestIndexedDistance:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_values_minimum_and_gradients(self, dtype: torch.dtype) -> None:
        coordinates = torch.tensor([[0.0, 0.0, 0.0], [3.0, 4.0, 0.0], [0.0, 0.0, 0.0]], dtype=dtype, requires_grad=True)
        index = torch.tensor([[0, 0, 0], [1, 1, 2]])

        distance = indexed_distance(coordinates, index, minimum=6.0)
        torch.testing.assert_close(distance, coordinates.new_tensor([6.0, 6.0, 6.0]))

        unclamped, analytic = indexed_distance_with_gradient(coordinates, torch.tensor([[0, 0], [1, 2]]))
        torch.testing.assert_close(unclamped, coordinates.new_tensor([5.0, 0.0]))
        expected_grad = torch.autograd.grad(unclamped[0], coordinates)[0][:2]
        torch.testing.assert_close(analytic[:, 0], expected_grad)
        assert torch.count_nonzero(analytic[:, 1]) == 0


class TestIndexedSignedDihedral:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_values_dtypes_and_inference(self, dtype: torch.dtype) -> None:
        coordinates = torch.tensor(
            [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 1.0]],
            dtype=dtype,
            requires_grad=True,
        )
        index = torch.arange(4).reshape(4, 1)
        expected = indexed_signed_dihedral(coordinates, index)
        expected_grad = torch.autograd.grad(expected.sum(), coordinates)[0]
        torch.testing.assert_close(expected, coordinates.new_tensor([-math.pi / 2]), rtol=1e-2, atol=1e-2)

        with torch.inference_mode():
            actual, gradient = indexed_signed_dihedral_with_gradient(coordinates, index)
        assert actual.dtype == dtype and gradient.dtype == dtype
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(gradient[:, 0], expected_grad)

        _, undefined_grad = indexed_signed_dihedral_with_gradient(torch.zeros(4, 3, dtype=dtype), index)
        assert torch.isnan(undefined_grad).all()

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("central_length", [1.0, 1e-3])
    @pytest.mark.parametrize("eps", [0.0, 1e-6, 1e-4])
    def test_stabilized_short_axis_gradients(self, dtype: torch.dtype, central_length: float, eps: float) -> None:
        coordinates = torch.tensor(
            [[0.6, 0.3, 0.2], [0.0, 0.0, 0.0], [0.0, central_length, 0.0], [0.5, central_length + 0.1, 0.7]],
            dtype=dtype,
            requires_grad=True,
        )
        index = torch.arange(4).reshape(4, 1)
        actual, gradient = indexed_signed_dihedral_with_gradient(coordinates, index, eps=eps)
        expected = indexed_signed_dihedral(coordinates, index, eps=eps)
        expected_grad = torch.autograd.grad(expected.sum(), coordinates)[0]
        tol = 2e-8 if dtype == torch.float64 else 2e-3
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(gradient[:, 0], expected_grad, rtol=tol, atol=tol)


class TestLinearFlatBottom:
    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize(
        ("lower", "upper", "expected"),
        [
            (0.0, 2.0, [2.0, 0.0, 0.0, 0.0, 2.0]),
            (1.0, math.inf, [4.0, 2.0, 0.0, 0.0, 0.0]),
            (-math.inf, 2.0, [0.0, 0.0, 0.0, 0.0, 2.0]),
        ],
    )
    def test_intervals_broadcast_and_derivatives(
        self, dtype: torch.dtype, lower: float, upper: float, expected: list[float]
    ) -> None:
        value = torch.tensor([-1.0, 0.0, 1.0, 2.0, 3.0], dtype=dtype, requires_grad=True)
        slope = torch.tensor([[2.0], [3.0]], dtype=dtype, requires_grad=True)
        lower_t = torch.tensor(lower, dtype=dtype, requires_grad=True)
        upper_t = torch.tensor(upper, dtype=dtype, requires_grad=True)

        energy = linear_flat_bottom_energy(value, slope, lower_t, upper_t)
        derivative = linear_flat_bottom_derivative(value, slope, lower_t, upper_t)
        base = value.new_tensor(expected)
        torch.testing.assert_close(energy, torch.stack((base, 1.5 * base)))

        value_vjp, slope_vjp, lower_vjp, upper_vjp = torch.autograd.grad(energy.sum(), (value, slope, lower_t, upper_t))
        torch.testing.assert_close(derivative.sum(dim=0), value_vjp)
        assert all(torch.isfinite(g).all() for g in (slope_vjp, lower_vjp, upper_vjp))


class TestChainCenterSeparation:
    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("prefix", [(), (2, 3)])
    def test_batched_energy_and_gradients(self, dtype: torch.dtype, prefix: tuple[int, ...]) -> None:
        atom_chain = torch.tensor([3, 3, 0, 0, 0, 5, 5, 9])
        atom_mask = torch.tensor([True] * 7 + [False])
        chain_pairs = torch.tensor([[3, 0], [0, 5]])
        coordinates = torch.zeros(*prefix, 8, 3, dtype=dtype)
        coordinates[..., :7, 0] = torch.tensor([0, 2, 3, 5, 7, 8, 10], dtype=dtype)
        coordinates[..., 7, :] = torch.tensor([torch.nan, torch.inf, -torch.inf], dtype=dtype)
        coordinates.requires_grad_()
        lower_bound = torch.tensor([6.0, 7.0], dtype=dtype, requires_grad=True)
        slope = torch.tensor([1.0, 2.0], dtype=dtype, requires_grad=True)

        energy = chain_center_separation(
            coordinates, atom_chain, atom_mask, 10, chain_pairs, lower_bound, slope, compute_gradient=False
        )
        with_grad, manual_grad = chain_center_separation(
            coordinates, atom_chain, atom_mask, 10, chain_pairs, lower_bound, slope, compute_gradient=True
        )
        coord_vjp, bound_vjp, slope_vjp = torch.autograd.grad(energy.sum(), (coordinates, lower_bound, slope))

        assert energy.shape == prefix and manual_grad.shape == coordinates.shape and energy.dtype == dtype
        torch.testing.assert_close(energy, with_grad)
        torch.testing.assert_close(manual_grad, coord_vjp)
        assert torch.count_nonzero(manual_grad[..., 7, :]) == 0
        assert torch.isfinite(bound_vjp).all() and torch.isfinite(slope_vjp).all()

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_coincident_and_empty_pairs(self, dtype: torch.dtype) -> None:
        coordinates = torch.zeros(3, 4, 3, dtype=dtype)
        coordinates[:, 2:, 0] = torch.tensor([[0.0], [2.0], [4.0]], dtype=dtype)
        coordinates.requires_grad_()
        energy, gradient = chain_center_separation(
            coordinates,
            torch.tensor([0, 0, 1, 1]),
            torch.ones(4, dtype=torch.bool),
            2,
            torch.tensor([[0], [1]]),
            torch.tensor(4.0, dtype=dtype),
            torch.tensor(2.0, dtype=dtype),
            compute_gradient=True,
        )
        torch.testing.assert_close(energy, torch.tensor([8.0, 4.0, 0.0], dtype=dtype))
        assert torch.count_nonzero(gradient[0]) == 0 and torch.count_nonzero(gradient[2]) == 0

        empty_energy, empty_grad = chain_center_separation(
            coordinates,
            torch.tensor([0, 0, 9, 9]),
            torch.tensor([True, True, False, False]),
            1,
            torch.empty(2, 0, dtype=torch.long),
            torch.tensor(4.0, dtype=dtype),
            torch.tensor(2.0, dtype=dtype),
            compute_gradient=True,
        )
        assert torch.count_nonzero(empty_energy) == 0 and torch.count_nonzero(empty_grad) == 0


class TestInteractionPotentials:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_coordination_and_radial(self, dtype: torch.dtype) -> None:
        torch.testing.assert_close(
            smooth_coordination_potential(torch.tensor([2.0, 10.0], dtype=dtype)),
            torch.tensor(1.5, dtype=dtype),
        )
        coordinates = torch.tensor([[-1.0, 0.0], [1.0, 0.0]], dtype=dtype)
        torch.testing.assert_close(flat_bottom_radial_potential(coordinates), torch.tensor(15.0, dtype=dtype))
        torch.testing.assert_close(
            flat_bottom_radial_potential(coordinates, radius_threshold=0.5),
            torch.tensor(1.0, dtype=dtype),
        )

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_substrate_nearest_vs_all(self, dtype: torch.dtype) -> None:
        residue = torch.tensor([[0.0, 0.0]], dtype=dtype, requires_grad=True)
        substrate = torch.tensor([[2.0, 0.0], [4.0, 0.0]], dtype=dtype)
        nearest = substrate_interaction_potential(residue, substrate)
        all_pairs = substrate_interaction_potential(residue, substrate, nearest_only_repulsion=False)
        torch.testing.assert_close(
            nearest - all_pairs,
            torch.tensor(4.0 / (1.5 * 5.0**0.5), dtype=dtype),
        )
        nearest.backward()
        assert residue.grad is not None and torch.isfinite(residue.grad).all()
