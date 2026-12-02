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

r"""Behavior of ofoldx.metrics.stereochemistry."""

from __future__ import annotations

import pytest
import torch

from ofoldx.metrics.stereochemistry import measure_restraints, spatial_clash_pairs, stereochemistry


class TestStereochemistry:
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
    def test_bond_and_angle_restraints(self, dtype: torch.dtype) -> None:
        coords = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [2.0, 1.0, 0.0]], dtype=dtype)
        bond_idx = torch.tensor([[0, 1], [1, 2]])
        angle_idx = torch.tensor([[0, 1, 2]])
        bonds = measure_restraints(coords, bond_idx)
        angles = measure_restraints(coords, angle_idx)
        assert bonds.dtype == dtype and angles.dtype == dtype
        tol = 2e-2 if dtype is torch.bfloat16 else (2e-3 if dtype is torch.float16 else 1e-6)
        torch.testing.assert_close(bonds, torch.tensor([2.0**0.5, 1.0], dtype=dtype), rtol=tol, atol=tol)
        torch.testing.assert_close(angles, torch.tensor([135.0], dtype=dtype), rtol=tol, atol=tol)

        kwargs = {
            "residue_index": torch.tensor([0, 0, 1]),
            "backbone_mask": torch.tensor([True, False, True]),
            "bond_indices": bond_idx,
            "bond_mean": torch.tensor([2.0**0.5 - 1.3e-4, 1.0]),
            "bond_std": torch.tensor([1e-5, 0.02]),
            "angle_indices": angle_idx,
            "angle_mean": torch.tensor([135.0]),
            "angle_std": torch.tensor([0.5]),
            "clash_indices": torch.empty((0, 2), dtype=torch.long),
            "clash_cutoff": 0.5,
        }
        direct = stereochemistry(coords, **kwargs)
        reused = stereochemistry(coords, restraint_measurements=(bonds, angles), **kwargs)
        assert torch.equal(direct.keep, reused.keep)
        assert torch.equal(direct.bad_bonds, reused.bad_bonds)
        assert torch.equal(direct.bad_angles, reused.bad_angles)

    def test_violation_masks_atoms(self) -> None:
        coords = torch.tensor([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [3.0, 1.5, 0.0]])
        result = stereochemistry(
            coords,
            residue_index=torch.tensor([0, 0, 1]),
            backbone_mask=torch.tensor([True, False, True]),
            bond_indices=torch.tensor([[0, 1]]),
            bond_mean=torch.tensor([1.5]),
            bond_std=torch.tensor([0.02]),
            angle_indices=torch.empty((0, 3), dtype=torch.long),
            angle_mean=torch.empty(0),
            angle_std=torch.empty(0),
            clash_indices=torch.empty((0, 2), dtype=torch.long),
            clash_cutoff=1.5,
        )
        assert result.bad_bonds.tolist() == [True]
        assert result.keep[1].item() is False

    def test_spatial_clash_pairs(self) -> None:
        coords = torch.tensor([[[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [5.0, 0.0, 0.0]]])
        radii = torch.tensor([1.7, 1.7, 1.7])
        thiol = torch.zeros(3, dtype=torch.bool)
        unbonded = spatial_clash_pairs(coords, (), radii, thiol, required_overlap=1.5, thiol_cutoff=1.5)
        bonded = spatial_clash_pairs(coords, ((0, 1),), radii, thiol, required_overlap=1.5, thiol_cutoff=1.5)
        assert unbonded is not None and unbonded[0].tolist() == [[0, 1]]
        assert bonded is not None and len(bonded[0]) == 0
