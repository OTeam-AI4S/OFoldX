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

import pytest
import torch

from ofoldx.metrics.stereochemistry import StereochemistryResult, stereochemistry


def _check(
    coordinates: torch.Tensor, residue: list[int], backbone: list[bool], *, compiled: bool = False, **parameters
) -> StereochemistryResult:
    empty = torch.empty(0, dtype=coordinates.dtype)
    defaults = {
        "bond_indices": torch.empty((0, 2), dtype=torch.long),
        "bond_mean": empty,
        "bond_std": empty,
        "angle_indices": torch.empty((0, 3), dtype=torch.long),
        "angle_mean": empty,
        "angle_std": empty,
        "clash_indices": torch.empty((0, 2), dtype=torch.long),
        "clash_cutoff": 0.0,
    }
    evaluate = torch.compile(stereochemistry, fullgraph=True, backend="eager") if compiled else stereochemistry
    return evaluate(coordinates, torch.tensor(residue), torch.tensor(backbone), **(defaults | parameters))


def test_bond_violations_remove_sidechain_or_entire_residue_for_each_sample() -> None:
    coordinates = torch.tensor([[0.0, 0, 0], [0, 1, 0], [4, 0, 0], [6, 0, 0], [0, 5, 0]], dtype=torch.float64)
    backbone_violation = coordinates.clone()
    backbone_violation[1, 1] = 3
    result = _check(
        torch.stack((coordinates, backbone_violation)),
        [5, 5, 5, 5, 20],
        [True, True, False, False, True],
        bond_indices=torch.tensor([[2, 3], [0, 1]]),
        bond_mean=torch.tensor([1.0, 0.875]),
        bond_std=torch.tensor([0.125, 0.125]),
        bond_tolerance=1.0,
    )
    torch.testing.assert_close(result.bad_bonds, torch.tensor([[True, False], [True, True]]))
    torch.testing.assert_close(result.keep, torch.tensor([[True, True, False, False, True], [False] * 4 + [True]]))


@pytest.mark.parametrize("compiled", [False, True])
def test_angle_uses_degrees_and_marks_all_three_participating_atoms(compiled: bool) -> None:
    coordinates = torch.tensor([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [2, 0, 0]], dtype=torch.float64)
    result = _check(
        coordinates.repeat(2, 1, 1),
        [2, 7, 12, 7],
        [True, False, True, True],
        compiled=compiled,
        angle_indices=torch.tensor([[0, 1, 2]]),
        angle_mean=torch.tensor([[85.0], [180.0]]),
        angle_std=torch.tensor([5.0]),
        angle_tolerance=1.0,
    )
    torch.testing.assert_close(result.bad_angles, torch.tensor([[False], [True]]))
    torch.testing.assert_close(result.keep, torch.tensor([[True] * 4, [False, False, False, True]]))


def test_clash_cutoffs_are_strict_and_only_prepared_present_pairs_are_scored() -> None:
    coordinates = torch.tensor([[0.0, 0, 0], [1, 0, 0], [0, 0.5, 0], [0, 2, 0], [1, 2, 0]])
    result = _check(
        torch.stack((coordinates, coordinates)),
        [3, 4, 4, 20, 3],
        [True, True, False, False, False],
        clash_indices=torch.tensor([[0, 1], [0, 2], [0, 3]]),
        clash_cutoff=torch.tensor([1.0, 0.6, 2.1]),
        atom_mask=torch.tensor([[True, True, True, False, True], [True, True, False, False, True]]),
    )
    torch.testing.assert_close(result.clashes, torch.tensor([[False, True, False], [False, False, False]]))
    torch.testing.assert_close(
        result.keep, torch.tensor([[False, True, False, False, False], [True, True, False, False, True]])
    )


def test_incomplete_or_undefined_geometry_does_not_create_evidence() -> None:
    coordinates = torch.tensor([[0.0, 0, 0], [0, 0, 0], [1, 0, 0], [torch.nan, 0, 0]])
    result = _check(
        coordinates,
        [3] * 4,
        [True] * 4,
        bond_indices=torch.tensor([[0, 3], [1, 2]]),
        bond_mean=torch.tensor([0.0, torch.nan]),
        bond_std=torch.tensor([0.0, 1.0]),
        angle_indices=torch.tensor([[0, 1, 2]]),
        angle_mean=torch.tensor([180.0]),
        angle_std=torch.tensor([0.0]),
        clash_indices=torch.tensor([[0, 3]]),
        clash_cutoff=10.0,
    )
    assert not result.bad_bonds.any()
    assert not result.bad_angles.any()
    assert not result.clashes.any()
    torch.testing.assert_close(result.keep, torch.tensor([True, True, True, False]))
