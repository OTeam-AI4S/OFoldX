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

import torch

from ofoldx.data.guidance import ContactGuidanceContext
from ofoldx.functions.guidance import (
    contact_guidance_energy,
    contact_guidance_gradient,
    template_guidance_energy,
    template_guidance_gradient,
)


class TestContactGuidance:
    def test_context_energy_and_gradient(self) -> None:
        context = ContactGuidanceContext(
            contact_pair_index=torch.tensor([[0, 1], [1, 2]]),
            contact_threshold=torch.tensor([2.0, 3.0], dtype=torch.float64),
            contact_union_masks=(torch.tensor([True, True]),),
            template_reference=None,
            template_reference_mask=None,
            template_frame_index=None,
            template_threshold=None,
            token_representative_atom_index=torch.arange(3),
            atom_to_token=torch.arange(3),
        )
        contexts = (context,)
        coordinates = torch.tensor(
            [
                [[0.0, 0.0, 0.0], [2.25, 0.0, 0.0], [2.25, 3.5, 0.0]],
                [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [3.0, 4.0, 0.0]],
            ],
            dtype=torch.float64,
            requires_grad=True,
        )
        energy = contact_guidance_energy(coordinates, contexts, num_samples=2, t=0.5)
        gradient = contact_guidance_gradient(coordinates, contexts, num_samples=2, t=0.5)
        assert energy.shape == (2,) and gradient.shape == coordinates.shape
        torch.testing.assert_close(gradient, torch.autograd.grad(energy.sum(), coordinates)[0])
        template_energy = template_guidance_energy(coordinates, contexts, num_samples=2)
        template_gradient = template_guidance_gradient(coordinates, contexts, num_samples=2)
        assert template_energy.shape == (2,) and torch.isfinite(template_energy).all()
        assert torch.equal(template_gradient, torch.zeros_like(template_gradient))
