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

import pytest
import torch

from ofoldx.functions.projection import project_categories, project_counts, project_features


class TestProjections:
    def test_categories_mask_and_bounds(self) -> None:
        values = torch.tensor([[2.0, float("nan")]], dtype=torch.float32)
        result = project_categories(values, torch.tensor([[True, False]]), num_classes=3)
        assert result.dtype == torch.int64 and result.tolist() == [[2, 0]]
        with pytest.raises(ValueError, match="vocabulary indices"):
            project_categories(torch.tensor([3]), torch.tensor([True]), num_classes=3)
        with pytest.raises(ValueError):
            project_categories(values, torch.ones_like(values, dtype=torch.bool), num_classes=3)

    def test_counts_validation(self) -> None:
        counts = torch.tensor([[12.0, float("nan")]], dtype=torch.float32, requires_grad=True)
        selected = project_counts(counts, torch.tensor([[True, False]]))
        grad = torch.autograd.grad(torch.atan(selected / 3).sum(), counts)[0]
        assert selected.dtype == torch.float32 and torch.isfinite(grad).all() and grad[0, 1] == 0
        with pytest.raises(ValueError):
            project_counts(torch.tensor([-1.0]), torch.tensor([True]))

    def test_masked_features(self) -> None:
        source = torch.tensor([[1.0, 2.0], [float("nan"), float("inf")]], requires_grad=True)
        mask = torch.tensor([[True], [False]])
        output = project_features(source, mask, dtype=torch.float64)
        torch.testing.assert_close(output, torch.tensor([[1.0, 2.0], [0.0, 0.0]], dtype=torch.float64))
        gradient = torch.autograd.grad(output.sum(), source)[0]
        torch.testing.assert_close(gradient, torch.tensor([[1.0, 1.0], [0.0, 0.0]]))
