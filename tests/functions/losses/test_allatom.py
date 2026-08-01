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

r"""Dtype and gradient contracts of the unreduced loss functions."""

from __future__ import annotations

import pytest
import torch

from ofoldx.functions.losses import chiral_gradient, chiral_loss, lennard_jones_energy, lennard_jones_gradient


class TestLennardJonesEnergy:
    @pytest.mark.parametrize("by_clashes", [False, True], ids=["atoms", "clashes"])
    def test_batched_vjp(self, by_clashes: bool) -> None:
        coordinates = torch.zeros(5, 2, 3, 3, dtype=torch.float64)
        coordinates[:, 1, 1, 0] = torch.tensor([1.7, 2.5, 30.0, 2.5, 2.5], dtype=torch.float64)
        coordinates.requires_grad_()
        chemistry_rows = torch.zeros(2, dtype=torch.long)
        all_atom_mask = torch.zeros(1, 3, dtype=torch.bool)
        all_atom_mask[:, 1] = True
        bond_features = torch.zeros(5, 2, 2, dtype=torch.long)
        distance_matrix = torch.full((5, 2, 2), 4.0)
        bond_features[3, 0, 1] = 6
        distance_matrix[4, 0, 1] = 3
        lj_parameters = coordinates.new_ones(1, 3, 2)
        lj_correction_parameters = torch.zeros(1, 3, 4, dtype=torch.bool)
        num_bonds = torch.tensor([[[0, 2, 2], [2, 0, 2], [2, 2, 0]]])

        def energy(values):
            return lennard_jones_energy(
                chemistry_rows,
                values,
                all_atom_mask,
                bond_features,
                distance_matrix,
                lj_parameters,
                lj_correction_parameters,
                num_bonds,
                normalize_by_clashes=by_clashes,
            )

        # Only the first two samples contribute. Only the first has a clash.
        distance = (coordinates[:2, 1, 1, 0].square() + 1e-8).sqrt()
        ratio = (2 / distance) ** 6
        reference = (1 + 1e-8) ** 0.5 * ratio * (ratio - 2)
        reference = reference / (reference.new_tensor([2, 1]) if by_clashes else 2)
        expected = torch.cat((reference, coordinates.new_zeros(3)))
        actual = energy(coordinates)
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
        torch.autograd.gradcheck(energy, (coordinates,), fast_mode=True)


class TestLennardJonesGradient:
    @pytest.mark.parametrize("normalize", [False, True], ids=["atoms", "atoms_squared"])
    def test_independent_rows(self, normalize: bool) -> None:
        coordinates = torch.zeros(3, 2, 3, 3, dtype=torch.float64)
        coordinates[:, 1, 1, 0] = 2.5
        rows = torch.tensor([[0, 0], [0, 0], [1, 1]])
        parameters = coordinates.new_ones(2, 3, 2)
        parameters[1, :, 1] = 2
        actual = lennard_jones_gradient(
            rows,
            coordinates,
            torch.zeros_like(coordinates),
            lambda rows, xyz, angles: (None, xyz + angles),
            torch.zeros(1, 2, 2, dtype=torch.long),
            torch.full((1, 2, 2), 4.0),
            torch.tensor([[False, True, False]]).expand(2, -1),
            parameters,
            torch.zeros(2, 3, 4, dtype=torch.bool),
            torch.tensor([[[0, 2, 2], [2, 0, 2], [2, 2, 0]]]).expand(2, -1, -1),
            normalize_gradients=normalize,
        )
        # The two occupied slots lie beyond the linear cutoff. Differentiate their pair energy directly.
        coordinates.requires_grad_()
        squared = (coordinates[:, 1, 1] - coordinates[:, 0, 1]).square().sum(-1)
        ratio = (4 / (squared + 1e-8)) ** 3
        epsilon = (coordinates.new_tensor([1.0, 1.0, 4.0]) + 1e-8).sqrt()
        energy = epsilon * ratio * (ratio - 2) / (4 if normalize else 2)
        expected = torch.autograd.grad(energy.sum(), coordinates)[0]
        torch.testing.assert_close(actual, (expected, expected), atol=1e-12, rtol=1e-12)


class TestChiralLoss:
    def test_independent_constraints(self) -> None:
        coordinates = torch.randn(2, 5, 2, 3, dtype=torch.float64, requires_grad=True)
        constraints = coordinates.new_tensor([[[0, 1, 2, 3, 0.0]], [[1, 2, 3, 4, 0.5]]])
        expected = torch.stack([chiral_loss(coordinates[i : i + 1], constraints[i]) for i in range(2)]).mean()
        torch.testing.assert_close(chiral_loss(coordinates, constraints), expected)
        torch.testing.assert_close(
            chiral_gradient(coordinates, constraints), torch.autograd.grad(expected, coordinates)[0]
        )

    def test_empty_gradient(self) -> None:
        coordinates = torch.ones(1, 2, 3, 3, dtype=torch.float64, requires_grad=True)
        chiral_constraints = coordinates.new_empty(1, 0, 5)
        loss = chiral_loss(coordinates, chiral_constraints)
        torch.testing.assert_close(loss, coordinates.new_zeros(()))
        torch.testing.assert_close(torch.autograd.grad(loss, coordinates)[0], torch.zeros_like(coordinates))
        torch.testing.assert_close(chiral_gradient(coordinates, chiral_constraints), torch.zeros_like(coordinates))
