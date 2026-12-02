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

r"""Behavior of ofoldx.metrics.distances."""

from __future__ import annotations

import torch

from ofoldx.metrics.distances import strict_contacts, strict_distance_error_counts


class TestStrictDistances:
    def test_strict_boundary(self) -> None:
        source = torch.tensor([[0.0, 0.0, 0.0]])
        target = torch.tensor([[5.0, 0.0, 0.0], [4.99, 0.0, 0.0]])
        distance = torch.linalg.vector_norm(source[:, None] - target[None, :], dim=-1)
        assert strict_contacts(source, target, distance, 5.0).tolist() == [[False, True]]

    def test_error_threshold_counts(self) -> None:
        ref_source = torch.tensor([[0.0, 0.0, 0.0]])
        ref_target = torch.tensor([[4.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
        pred_source = torch.tensor([[0.0, 0.0, 0.0]])
        pred_target = torch.tensor([[4.5, 0.0, 0.0], [4.75, 0.0, 0.0]])
        ref_dist = torch.tensor([[4.0, 4.0]])
        pred_dist = torch.tensor([[4.5, 4.75]])
        contacts = torch.ones((1, 2), dtype=torch.bool)
        counts = strict_distance_error_counts(
            pred_source, ref_source, pred_target, ref_target, pred_dist, ref_dist, contacts
        )
        assert counts.tolist() == [[3, 3]]
