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

r"""Behavior of ofoldx.metrics.lddt.residue."""

from __future__ import annotations

import pytest
import torch

from ofoldx.metrics import interchain_lddt, residue_lddt


class TestResidueLddt:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_rounded_contact_boundary(self, dtype: torch.dtype) -> None:
        reference = torch.tensor([[torch.finfo(dtype).eps / 8, 0, 0], [2, 5, 14]], dtype=dtype)
        labels = torch.arange(2)
        # The computed distance rounds to 15 even though the coordinates are slightly closer.
        assert residue_lddt(reference, reference, labels, cutoff=15.0).isnan()
        assert residue_lddt(reference, reference, labels, cutoff=15.5).item() == 1.0

    def test_unbounded_shared_reference(self) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        reference = torch.zeros(512, 3, device=device)
        reference[::2, 0] = 20
        predicted = reference.repeat(2, 1, 1)
        predicted[1, ::2, 0] += 1
        residues = torch.arange(512, device=device) % 2

        scores = residue_lddt(predicted, reference, residues, cutoff=torch.inf)
        torch.testing.assert_close(scores, reference.new_tensor([1.0, 0.75]))

    def test_symmetry_swap(self) -> None:
        reference = torch.tensor(
            [
                [0.0, 1.0, 0.0],
                [3.0, 1.0, 0.0],
                [3.0, -2.0, 0.0],
            ],
            dtype=torch.float64,
        )
        swapped = reference[[0, 2, 1]]
        residues = torch.tensor([0, 1, 1])
        assert residue_lddt(swapped, reference, residues).item() < 1.0
        score, resolved = residue_lddt(
            swapped,
            reference,
            residues,
            symmetry_pairs=torch.tensor([[1, 2]]),
            return_correspondence=True,
        )
        assert score.item() == pytest.approx(1.0)
        torch.testing.assert_close(resolved, reference)

    @pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
    def test_masked_correspondence(self, compiled: bool) -> None:
        reference = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
        predicted = torch.tensor([[0.0, 0.0, 0.0], [50.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
        residues = torch.tensor([0, 1, 2])
        score_lddt = torch.compile(residue_lddt, backend="eager", fullgraph=True) if compiled else residue_lddt
        shared_mask = torch.tensor([True, False, True])
        expanded_mask = shared_mask.expand(2, -1)
        for mask in (shared_mask, expanded_mask, expanded_mask.clone()):
            score, resolved = score_lddt(predicted, reference, residues, atom_mask=mask, return_correspondence=True)
            torch.testing.assert_close(score, torch.ones(mask.shape[:-1]))
            torch.testing.assert_close(resolved, predicted.expand(*mask.shape[:-1], 3, 3))

    def test_interchain_contacts(self) -> None:
        coords = torch.tensor([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [4.0, 0.0, 0.0], [5.5, 0.0, 0.0]])
        residues = torch.tensor([0, 0, 1, 1])
        chains = torch.tensor([0, 0, 1, 1])
        result = interchain_lddt(coords + 2.0, coords, residues, chains)
        assert result.score.item() == pytest.approx(1.0)
        assert int(result.reference_pairs.item()) == 4
        assert int(result.matched_pairs.item()) == 4
