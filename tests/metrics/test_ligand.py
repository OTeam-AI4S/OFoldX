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

r"""Behavior of ofoldx.metrics.ligand."""

from __future__ import annotations

import pytest
import torch
from torch import Tensor

from ofoldx.metrics import (
    lddt_lp,
    lddt_pli,
    ligand_pocket_mask,
    ligand_rmsd,
    prepare_ligand_reference_contacts,
)


class TestLigandMetrics:
    def test_pocket_residue_mask(self) -> None:
        receptor = torch.tensor([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [9.0, 0.0, 0.0]])
        ligand = torch.tensor([[2.5, 0.0, 0.0]])
        mask = ligand_pocket_mask(receptor, ligand, torch.tensor([0, 0, 1]), cutoff=4.0)
        assert mask.tolist() == [True, True, False]

    def test_pose_rmsd_permutations(self, rigid_transform: tuple[Tensor, Tensor]) -> None:
        rotation, translation = rigid_transform
        pocket = torch.tensor([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 4.0, 0.0]], dtype=torch.float64)
        ligand = torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, -1.0]], dtype=torch.float64)
        pred_pocket = pocket @ rotation.T + translation
        pred_ligand = (ligand[[1, 0]]) @ rotation.T + translation

        assert ligand_rmsd(pred_pocket, pred_ligand, pocket, ligand).item() > 1.0
        perms = torch.tensor([[0, 1], [1, 0]])
        rmsd, scale = ligand_rmsd(pred_pocket, pred_ligand, pocket, ligand, permutations=perms, return_scale=True)
        assert rmsd.item() == pytest.approx(0.0, abs=1e-12)
        assert scale.item() > 0.0

    def test_pose_rmsd_precision(self) -> None:
        pocket = torch.tensor([[0, 0, 0], [3, 0, 0], [0, 3, 0]])
        ligand = torch.tensor([[1, 1, 0]])
        prediction = ligand + torch.tensor([0, 0, 1])

        rmsd, scale = ligand_rmsd(pocket, prediction, pocket, ligand, return_scale=True)

        torch.testing.assert_close(rmsd, torch.tensor(1.0, dtype=torch.float32))
        torch.testing.assert_close(scale, torch.tensor(5.0, dtype=torch.float64).sqrt())

    @pytest.mark.parametrize("empty", ["pocket", "ligand"])
    def test_pose_rmsd_empty_scale(self, empty: str) -> None:
        pocket = torch.tensor([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 4.0, 0.0]], dtype=torch.float64)
        ligand = torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, -1.0]], dtype=torch.float64)
        if empty == "pocket":
            pocket = pocket[:0]
        else:
            ligand = ligand[:0]

        predicted_pocket = pocket.unsqueeze(0).expand(2, -1, -1)
        rmsd, scale = ligand_rmsd(predicted_pocket, ligand, pocket, ligand, return_scale=True)
        undefined = torch.full((2,), torch.nan, dtype=torch.float64)
        torch.testing.assert_close(rmsd, undefined, equal_nan=True)
        torch.testing.assert_close(scale, undefined, equal_nan=True)

    def test_lddt_pli_overloads(self) -> None:
        receptor = torch.tensor([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 3.0, 0.0]])
        ligand = torch.tensor([[1.0, 1.0, 0.0], [2.0, 1.0, 0.0]])
        direct = lddt_pli(receptor + 2.0, ligand + 2.0, receptor, ligand)
        prepared = prepare_ligand_reference_contacts(receptor, ligand)
        cached = lddt_pli(receptor + 2.0, ligand + 2.0, prepared)
        assert direct.item() == pytest.approx(1.0)
        assert cached.item() == pytest.approx(1.0)
        swapped = receptor[[1, 0, 2]]
        natural = torch.tensor([10, 10, 20])
        pairs = torch.tensor([[0, 1]])
        scored = lddt_pli(swapped, ligand, receptor, ligand, receptor_residue_index=natural, symmetry_pairs=pairs)
        assert scored.item() == pytest.approx(1.0)
        for bad_pairs in (torch.tensor([[-1, 0]]), torch.tensor([[0, 9]])):
            with pytest.raises(RuntimeError, match="symmetry pairs must index within"):
                lddt_pli(swapped, ligand, receptor, ligand, receptor_residue_index=natural, symmetry_pairs=bad_pairs)

    def test_lddt_lp(self) -> None:
        receptor = torch.tensor([[0.0, 0.0, 0.0], [3.5, 0.0, 0.0], [7.0, 0.0, 0.0]])
        residues = torch.tensor([0, 1, 2])
        assert lddt_lp(receptor + 1.0, receptor, residues).item() == pytest.approx(1.0)
        for bad_pairs in (torch.tensor([[-1, 0]]), torch.tensor([[0, 9]])):
            with pytest.raises(RuntimeError, match="symmetry pairs must index within"):
                lddt_lp(receptor + 1.0, receptor, residues, symmetry_pairs=bad_pairs)
