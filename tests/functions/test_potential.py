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

from ofoldx.functions.potential import (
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


class TestIndexedGeometryPotentials:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_distance_and_analytic_gradient(self, dtype: torch.dtype) -> None:
        coordinates = torch.tensor([[0.0, 0.0, 0.0], [3.0, 4.0, 0.0], [0.0, 0.0, 0.0]], dtype=dtype, requires_grad=True)
        distance = indexed_distance(coordinates, torch.tensor([[0, 0], [1, 2]]), minimum=6.0)
        torch.testing.assert_close(distance, coordinates.new_tensor([6.0, 6.0]))

        unclamped, analytic = indexed_distance_with_gradient(coordinates, torch.tensor([[0, 0], [1, 2]]))
        torch.testing.assert_close(unclamped, coordinates.new_tensor([5.0, 0.0]))
        expected_grad = torch.autograd.grad(unclamped[0], coordinates)[0][:2]
        torch.testing.assert_close(analytic[:, 0], expected_grad)
        assert torch.count_nonzero(analytic[:, 1]) == 0

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_dihedral_and_analytic_gradient(self, dtype: torch.dtype) -> None:
        coordinates = torch.tensor(
            [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 1.0]],
            dtype=dtype,
            requires_grad=True,
        )
        index = torch.arange(4).reshape(4, 1)
        expected = indexed_signed_dihedral(coordinates, index)
        expected_grad = torch.autograd.grad(expected.sum(), coordinates)[0]
        torch.testing.assert_close(expected, coordinates.new_tensor([-math.pi / 2]))

        with torch.inference_mode():
            actual, gradient = indexed_signed_dihedral_with_gradient(coordinates, index)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(gradient[:, 0], expected_grad)


class TestFlatBottomAndSeparation:
    def test_linear_flat_bottom(self) -> None:
        value = torch.tensor([-1.0, 0.0, 1.0, 2.0, 3.0], dtype=torch.float64, requires_grad=True)
        slope = torch.tensor([[2.0], [3.0]], dtype=torch.float64)
        lower = torch.tensor(0.0, dtype=torch.float64)
        upper = torch.tensor(2.0, dtype=torch.float64)

        energy = linear_flat_bottom_energy(value, slope, lower, upper)
        derivative = linear_flat_bottom_derivative(value, slope, lower, upper)
        base = value.new_tensor([2.0, 0.0, 0.0, 0.0, 2.0])
        torch.testing.assert_close(energy, torch.stack((base, 1.5 * base)))
        torch.testing.assert_close(derivative.sum(dim=0), torch.autograd.grad(energy.sum(), value)[0])

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_chain_center_separation(self, dtype: torch.dtype) -> None:
        atom_chain = torch.tensor([3, 3, 0, 0, 0, 5, 5, 9])
        atom_mask = torch.tensor([True] * 7 + [False])
        chain_pairs = torch.tensor([[3, 0], [0, 5]])
        coordinates = torch.zeros(2, 8, 3, dtype=dtype)
        coordinates[..., :7, 0] = torch.tensor([0, 2, 3, 5, 7, 8, 10], dtype=dtype)
        coordinates[..., 7, :] = torch.tensor([torch.nan, torch.inf, -torch.inf], dtype=dtype)
        coordinates.requires_grad_()
        lower_bound = torch.tensor([6.0, 7.0], dtype=dtype)
        slope = torch.tensor([1.0, 2.0], dtype=dtype)

        energy = chain_center_separation(
            coordinates, atom_chain, atom_mask, 10, chain_pairs, lower_bound, slope, compute_gradient=False
        )
        with_grad, manual_grad = chain_center_separation(
            coordinates, atom_chain, atom_mask, 10, chain_pairs, lower_bound, slope, compute_gradient=True
        )
        torch.testing.assert_close(energy, with_grad)
        torch.testing.assert_close(manual_grad, torch.autograd.grad(energy.sum(), coordinates)[0])
        assert torch.count_nonzero(manual_grad[..., 7, :]) == 0


class TestInteractionPotentials:
    def test_coordination_radial_and_substrate(self) -> None:
        torch.testing.assert_close(smooth_coordination_potential(torch.tensor([2.0, 10.0])), torch.tensor(1.5))
        coordinates = torch.tensor([[-1.0, 0.0], [1.0, 0.0]])
        torch.testing.assert_close(flat_bottom_radial_potential(coordinates), torch.tensor(15.0))
        torch.testing.assert_close(flat_bottom_radial_potential(coordinates, radius_threshold=0.5), torch.tensor(1.0))

        residue = torch.tensor([[0.0, 0.0]], dtype=torch.float64, requires_grad=True)
        substrate = torch.tensor([[2.0, 0.0], [4.0, 0.0]], dtype=torch.float64)
        nearest = substrate_interaction_potential(residue, substrate)
        all_pairs = substrate_interaction_potential(residue, substrate, nearest_only_repulsion=False)
        torch.testing.assert_close(nearest - all_pairs, torch.tensor(4.0 / (1.5 * 5.0**0.5), dtype=torch.float64))
        nearest.backward()
        assert residue.grad is not None and torch.isfinite(residue.grad).all()
