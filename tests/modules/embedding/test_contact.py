# OFoldX
# Copyright (C) 2026-Present  Valhalla Technology

# This file is part of OFoldX.

# OFoldX is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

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

from ofoldx.modules.embedding.contact import ContactConditioning


class TestContactConditioning:
    def test_active_and_special_class_branches(self) -> None:
        torch.manual_seed(1016)
        module = ContactConditioning(8, min_cutoff=2.0, max_cutoff=22.0)
        contact_class = torch.zeros(1, 3, 3, 5)
        contact_class[..., 2] = 1.0
        contact_class[0, 0, 0] = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0])
        contact_class[0, 0, 1] = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0])
        threshold = torch.full((1, 3, 3), 12.0, requires_grad=True)
        output = module(contact_class, threshold)
        assert output.shape == (1, 3, 3, 8)
        torch.testing.assert_close(output[0, 0, 0], module.unspecified_bias)
        torch.testing.assert_close(output[0, 0, 1], module.unselected_bias)
        assert torch.isfinite(output).all()
        grad = torch.autograd.grad(output.sum(), threshold)[0]
        assert torch.isfinite(grad).all()
