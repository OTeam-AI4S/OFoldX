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

import torch

from ofoldx.modules.potential import PiecewiseStepSchedule, physical_guidance_potentials


class TestPhysicalGuidancePotentials:
    def test_energies_and_analytic_gradients(self, guidance_coordinates: torch.Tensor) -> None:
        features = _steering_features()
        coordinates = guidance_coordinates.unsqueeze(0)
        for potential in physical_guidance_potentials(True):
            parameters = potential.compute_parameters(0.5)
            lowering = potential.lower(features, 0)
            arguments = potential.resolve_parameters(lowering, parameters, dtype=torch.float64)
            arguments = potential.cast_arguments(arguments, device=torch.device("cpu"), dtype=torch.float64)
            energy = potential.evaluate(coordinates, arguments)
            analytic = potential.evaluate_gradient(coordinates, arguments)
            assert energy.shape == (1,) and analytic.shape == coordinates.shape
            direction = torch.linspace(-1.0, 1.0, coordinates.numel(), dtype=torch.float64).reshape(coordinates.shape)
            step = 1e-6
            plus = potential.evaluate(coordinates + step * direction, arguments)
            minus = potential.evaluate(coordinates - step * direction, arguments)
            numeric = ((plus - minus) / (2 * step)).sum()
            torch.testing.assert_close((analytic * direction).sum(), numeric, rtol=1e-5, atol=1e-5)

    def test_piecewise_boundary(self) -> None:
        schedule = PiecewiseStepSchedule(thresholds=[0.5], values=[2.0, 3.0])
        assert schedule(0.5) == 2.0
        assert schedule(0.6) == 3.0


def _steering_features() -> dict[str, torch.Tensor]:
    elements = torch.zeros(1, 8, 10, dtype=torch.float64)
    for atom in range(8):
        elements[0, atom, 6 if atom % 2 == 0 else 8] = 1.0
    return {
        "atom_to_token": torch.tensor([[0, 0, 1, 1, 2, 2, 3, 3]]),
        "chain_index": torch.tensor([[0, 0, 1, 1]]),
        "atom_mask": torch.ones(1, 8, dtype=torch.bool),
        "reference_elements": elements,
        "geometry_pair_index": torch.tensor([[[0, 1, 2, 4, 0, 2], [1, 2, 3, 5, 2, 6]]]),
        "geometry_bond_mask": torch.tensor([[1, 1, 1, 1, 0, 0]], dtype=torch.bool),
        "geometry_angle_mask": torch.tensor([[0, 0, 0, 0, 1, 1]], dtype=torch.bool),
        "geometry_upper_bounds": torch.full((1, 6), 2.4, dtype=torch.float64),
        "geometry_lower_bounds": torch.full((1, 6), 1.1, dtype=torch.float64),
        "chiral_atom_index": torch.tensor([[[0], [1], [2], [3]]]),
        "chiral_atom_positive": torch.tensor([[True]]),
        "stereobond_index": torch.tensor([[[4], [5], [6], [7]]]),
        "stereobond_trans": torch.tensor([[True]]),
        "planar_bond_index": torch.tensor([[[0], [1], [2], [3], [4], [5]]]),
        "connected_chain_index": torch.tensor([[[0], [1]]]),
        "connected_atom_index": torch.tensor([[[3], [4]]]),
        "symmetric_chain_index": torch.tensor([[[0], [1]]]),
    }
