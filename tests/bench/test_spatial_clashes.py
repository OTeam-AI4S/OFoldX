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

import numpy as np
import pytest
import torch

from ofoldx.bench import spatial_clashes
from ofoldx.bench.geometry_targets import _CLASH_RADII
from ofoldx.bench.lddt_parity import _close_pairs
from ofoldx.bench.spatial_clashes import spatial_clash_pairs


@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
@pytest.mark.parametrize("pair_batch", (10, 500_000))
def test_spatial_clash_pairs_matches_dense_for_missing_atoms_bonds_and_boundaries(dtype, pair_batch, monkeypatch):
    monkeypatch.setattr(spatial_clashes, "_MAX_PAIR_BATCH", pair_batch)
    # The first pair straddles all three cell boundaries and is close in both frames.
    # The next pair is on the carbon cutoff. The remaining coordinates check a
    # covalent exclusion, the sulfur override, and an element without a radius.
    first = torch.tensor(
        [
            [-2.15, -2.15, -2.15],
            [-2.1, -2.1, -2.1],
            [0.0, 0.0, 0.0],
            [0.0, 1.9, 0.0],
            [6.0, 0.0, 0.0],
            [6.05, 0.0, 0.0],
            [9.0, 0.0, 0.0],
            [10.05, 0.0, 0.0],
            [0.0, 0.0, 0.01],
        ],
        dtype=dtype,
    )
    elements = np.array([6, 6, 6, 6, 6, 6, 16, 16, 2])
    radii = torch.tensor([_CLASH_RADII.get(int(element), 0.0) for element in elements], dtype=dtype)
    first[3, 1] = radii[2] + radii[3] - 1.5
    second = first.clone()
    second[1] = torch.nan
    second[7, 0] = 9.9
    coordinates = torch.stack((first, second))
    thiol = elements == 16
    bonds = [(4, 5)]
    expected = _close_pairs(coordinates, bonds, elements, thiol)
    actual = spatial_clash_pairs(
        coordinates, bonds, radii, torch.as_tensor(thiol), required_overlap=1.5, thiol_cutoff=1.03
    )
    assert actual is not None
    assert torch.equal(actual[0], expected[0])
    assert torch.equal(actual[1], expected[1])
    assert actual[0].tolist() == [[0, 1], [6, 7]]


def test_spatial_clash_pairs_declines_unsafe_voxel_coordinates():
    coordinates = torch.tensor([[[1e18, 1e18, 1e18], [0.0, 0.0, 0.0]]], dtype=torch.float64)
    result = spatial_clash_pairs(
        coordinates,
        [],
        torch.ones(2, dtype=torch.float64),
        torch.zeros(2, dtype=torch.bool),
        required_overlap=1.5,
        thiol_cutoff=1.03,
    )
    assert result is None
