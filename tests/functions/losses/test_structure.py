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

r"""Batched selection and class-first scores."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ofoldx.data.tokenization import TOKEN_INDEX
from ofoldx.functions.losses import (
    backbone_bond_geometry_gradient,
    backbone_bond_geometry_loss,
    c6d_loss,
    resolve_equiv_natives,
    resolve_symmetry,
)


class TestResolveSymmetry:
    def test_independent_labels(self) -> None:
        target = torch.zeros(2, 3, 3, dtype=torch.float64)
        target[..., 0] = torch.tensor([[0, 1, 0.5], [3, 5, 4]])
        alternate = target[:, [1, 0, 2]]
        predicted = torch.stack((alternate[0], target[1]))
        rotations = torch.eye(3, dtype=torch.float64).repeat(2, 1, 1)
        alternate_rotations = rotations.clone()
        alternate_rotations[:, :2] *= -1
        mask = torch.ones(2, 3, dtype=torch.bool)
        selected = resolve_symmetry(predicted, rotations, target, alternate_rotations, alternate, mask)
        expected = torch.stack((alternate_rotations[0], rotations[1]))
        torch.testing.assert_close(selected, (expected, predicted))


class TestResolveEquivNatives:
    def test_independent_batch_selection(self) -> None:
        predicted_coordinates = torch.zeros(2, 2, 2, 3)
        target_candidates = torch.zeros(2, 2, 2, 2, 3)
        target_candidates[:, :, 1, 1, 0] = torch.tensor([[1.0, 3.0], [2.0, 0.0]])
        target_masks = torch.eye(2, dtype=torch.bool).expand(2, -1, -1)

        selected, selected_mask = resolve_equiv_natives(predicted_coordinates, target_candidates, target_masks)

        torch.testing.assert_close(selected, torch.stack((target_candidates[0, 0], target_candidates[1, 1])))
        torch.testing.assert_close(selected_mask, torch.eye(2, dtype=torch.bool))


class TestC6dLoss:
    def test_masked_class_axis(self) -> None:
        logits = torch.randn(1, 3, 2, 2, dtype=torch.float64, requires_grad=True)
        labels = torch.tensor([[[2, -100], [0, 1]]])
        pair_mask = torch.tensor([[[True, True], [False, True]]])
        result = c6d_loss([logits], labels.unsqueeze(-1), pair_mask)
        reference = F.cross_entropy(logits, labels, reduction="none")
        expected = (reference * pair_mask).sum() / (pair_mask.sum() + 1e-5)

        torch.testing.assert_close(result[0], expected)
        torch.testing.assert_close(torch.autograd.grad(result.sum(), logits), torch.autograd.grad(expected, logits))


class TestBackboneBondGeometryLoss:
    def test_batched_mixed_modalities(self) -> None:
        def build(_tokens, backbone, torsions):
            return None, torch.cat((backbone, F.pad(torsions, (0, 1))), dim=-2)

        generator = torch.Generator().manual_seed(0)
        ala, dna_a = TOKEN_INDEX["A"], TOKEN_INDEX["DNA_A"]
        tokens = torch.tensor([[ala, ala, ala], [dna_a, dna_a, dna_a]])
        residue_index = torch.tensor([[0, 1, 2], [0, 1, 2]])
        backbone = torch.randn(2, 3, 3, 3, generator=generator, dtype=torch.float64, requires_grad=True)
        torsions = torch.randn(2, 3, 6, 2, generator=generator, dtype=torch.float64, requires_grad=True)
        _, coords = build(tokens, backbone, torsions)

        protein = backbone_bond_geometry_loss(tokens[0], residue_index[:1], coords[:1])
        nucleic = backbone_bond_geometry_loss(tokens[1], residue_index[1:], coords[1:])
        torch.testing.assert_close(backbone_bond_geometry_loss(tokens, residue_index, coords), protein + nucleic)

        expected = torch.autograd.grad(protein + nucleic, (backbone, torsions))
        actual = backbone_bond_geometry_gradient(tokens, residue_index, backbone, torsions, build, eps=1e-6)
        torch.testing.assert_close(actual, expected)

    def test_packed_boundaries(self) -> None:
        tokens = torch.full((1, 5), TOKEN_INDEX["A"])
        index = torch.arange(5)[None]
        coords = torch.randn(1, 5, 9, 3, dtype=torch.double, requires_grad=True)
        expected = backbone_bond_geometry_loss(tokens[:, :2], index[:, :2], coords[:, :2])
        expected = expected + backbone_bond_geometry_loss(tokens[:, 2:], index[:, 2:], coords[:, 2:])
        actual = backbone_bond_geometry_loss(tokens, index, coords, token_offsets=torch.tensor([0, 2, 5]))
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, coords), torch.autograd.grad(expected, coords))
