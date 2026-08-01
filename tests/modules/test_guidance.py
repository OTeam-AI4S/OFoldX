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

from dataclasses import replace
from types import SimpleNamespace

import torch

from ofoldx.modules.guidance import (
    TfgGuidance,
    TfgPotential,
    contact_guidance_active,
    contact_guidance_contexts,
    tfg_monte_carlo_noise,
)


class TestContactGuidance:
    def test_contact_unions(self) -> None:
        inputs = SimpleNamespace(
            atom_mask=torch.ones(1, 3, dtype=torch.bool),
            contact_pair_index=torch.tensor([[[0, 0, 1], [1, 2, 2]]]),
            contact_thresholds=torch.tensor([[1.0, 2.0, 3.0]]),
            contact_union_index=torch.tensor([[2, 1, 2]]),
            template_force=None,
            token_representative_atom_index=torch.arange(3)[None],
            atom_to_token=torch.arange(3)[None],
        )
        contexts = contact_guidance_contexts(inputs, device=torch.device("cpu"), dtype=torch.float64)
        assert contact_guidance_active(contexts)
        torch.testing.assert_close(
            contexts[0].contact_union_masks,
            (torch.tensor([False, True, False]), torch.tensor([True, False, True])),
        )
        torch.testing.assert_close(contexts[0].contact_threshold, inputs.contact_thresholds[0].double())


class TestTfgPotential:
    def test_energy_gradient_and_projection(self, guidance_coordinates: torch.Tensor) -> None:
        guidance = TfgGuidance()
        guidance = replace(guidance, chiral_atom=replace(guidance.chiral_atom, weight=0.15))
        potential = TfgPotential(_tfg_features(), guidance)
        coordinates = guidance_coordinates.requires_grad_(True)
        energy = potential(coordinates, time=0.5, step_index=0)
        expected_energy, gradient = potential.energy_and_gradient(coordinates.detach(), time=0.5, step_index=0)
        torch.testing.assert_close(energy, expected_energy)
        automatic = torch.autograd.grad(energy.sum(), coordinates)[0]
        torch.testing.assert_close(gradient, automatic, rtol=1e-10, atol=1e-12)
        projection = potential.project(coordinates.detach(), time=0.5, step_index=0)
        assert projection.shape == coordinates.shape and torch.isfinite(projection).all()
        noise = tfg_monte_carlo_noise(guidance, coordinates.detach(), generator=None)
        log_probability = potential.log_probability(coordinates.detach(), noise, time=0.5, step_index=0)
        assert log_probability.shape == coordinates.shape[:-2] and torch.isfinite(log_probability).all()


def _tfg_features():
    class Features:
        atom_chain = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
        atom_vdw_radius = torch.full((8,), 1.7, dtype=torch.float64)
        interchain_bond_index = torch.tensor([[3], [4]])
        pairwise_distance_index = torch.tensor([[0, 1, 2, 3, 4, 5, 0, 2], [1, 2, 3, 4, 5, 6, 2, 7]])
        pairwise_distance_lower_bound = torch.full((8,), 1.1, dtype=torch.float64)
        pairwise_distance_upper_bound = torch.full((8,), 2.4, dtype=torch.float64)
        pairwise_distance_is_bond = torch.tensor([1, 1, 0, 1, 1, 0, 0, 1], dtype=torch.bool)
        pairwise_distance_is_angle = torch.tensor([0, 0, 1, 0, 0, 1, 1, 0], dtype=torch.bool)
        experimental_torsion_index = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]]).T.contiguous()
        experimental_torsion_force_constant = torch.tensor(
            [[0.1, 0.2, 0.3, 0.1, 0.05, 0.02], [0.2, 0.1, 0.05, 0.03, 0.02, 0.01]], dtype=torch.float64
        )
        experimental_torsion_sign = torch.tensor([[1, -1, 1, 1, 1, 1], [1, 1, -1, 1, 1, 1]], dtype=torch.float64)
        linear_bond_index = torch.tensor([[0], [1], [2]])
        chiral_index = torch.tensor([[0], [1], [2], [3]])
        chiral_orientation = torch.tensor([1.0], dtype=torch.float64)
        stereobond_index = torch.tensor([[4], [5], [6], [7]])
        stereobond_orientation = torch.tensor([1.0], dtype=torch.float64)
        planar_improper_index = torch.tensor([[1], [2], [3], [4]])

    return Features()
