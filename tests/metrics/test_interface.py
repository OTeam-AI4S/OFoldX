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

from collections.abc import Callable
from math import dist

import pytest
import torch
from torch import Tensor

from ofoldx.metrics.interface import dockq, inter_chain_clash_count


def _interface() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    coords = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [3.0, 0.0, 0.0], [3.0, 1.0, 0.0], [3.0, 0.0, 1.0]],
        dtype=torch.float64,
    )
    return coords, torch.tensor([3, 3, 3, 7, 7, 7]), torch.full((6,), 4), torch.ones(6, dtype=torch.bool)


def test_dockq_batched_rigid_alignment_and_ligand_displacement() -> None:
    reference, chain, residue, backbone = _interface()
    rotation = torch.tensor([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=reference.dtype)
    rigid = reference @ rotation + torch.tensor([30.0, -5.0, 12.0])
    displaced = reference.clone()
    displaced[chain == 7, 0] += 3.0
    result = dockq(
        reference, torch.stack((rigid, displaced)), residue, chain, backbone, receptor_chain=3, ligand_chain=7
    )
    torch.testing.assert_close(result.fnat, reference.new_tensor([1.0, 0.0]))
    torch.testing.assert_close(result.irmsd, reference.new_tensor([0.0, 1.5]), atol=1e-12, rtol=0)
    torch.testing.assert_close(result.lrmsd, reference.new_tensor([0.0, 3.0]), atol=1e-12, rtol=0)
    torch.testing.assert_close(result.dockq, reference.new_tensor([1.0, (0.5 + 1 / (1 + (3.0 / 8.5) ** 2)) / 3]))


def test_dockq_fnat_counts_residue_pairs_and_penalizes_missing_model_contacts() -> None:
    coordinates, chain, residue, backbone = _interface()
    extra = coordinates[-1:] + coordinates.new_tensor([0.9, 0.0, 0.0])
    reference = torch.cat((coordinates, extra), dim=0)
    predicted = reference.clone()
    predicted[-1] = torch.nan
    chain = torch.cat((chain, chain.new_tensor([7])))
    residue = torch.cat((residue, residue.new_tensor([2])))
    backbone = torch.cat((backbone, backbone.new_tensor([False])))
    result = dockq(reference, predicted, residue, chain, backbone, receptor_chain=3, ligand_chain=7)
    assert result.fnat.item() == 0.5
    assert result.irmsd.item() == pytest.approx(0.0, abs=1e-12)
    assert result.lrmsd.item() == pytest.approx(0.0, abs=1e-12)
    assert result.dockq.item() == pytest.approx(5 / 6)


def test_dockq_strict_contact_and_separate_interface_atom_scope() -> None:
    reference, chain, residue, backbone = _interface()
    result = dockq(reference, reference, residue, chain, backbone, receptor_chain=3, ligand_chain=7, contact_cutoff=3.0)
    assert torch.isnan(result.fnat) and torch.isnan(result.dockq)
    assert result.irmsd.item() == pytest.approx(0.0, abs=1e-12)

    result = dockq(
        reference,
        reference,
        residue,
        chain,
        backbone,
        receptor_chain=3,
        ligand_chain=7,
        interface_mask=~backbone,
    )
    assert result.fnat.item() == 1.0
    assert torch.isnan(result.irmsd) and torch.isnan(result.dockq)


def test_dockq_missing_chain_has_undefined_rmsds() -> None:
    reference, chain, residue, backbone = _interface()
    predicted = reference.clone()
    predicted[chain == 7] = torch.nan
    result = dockq(reference, predicted, residue, chain, backbone, receptor_chain=3, ligand_chain=7)
    assert result.fnat.item() == 0.0
    assert torch.isnan(result.irmsd) and torch.isnan(result.lrmsd) and torch.isnan(result.dockq)


def test_inter_chain_clash_count_respects_thresholds_and_masks() -> None:
    coordinates = torch.tensor([[0.0, 0.0, 0.0], [0.0, 2.0, 0.0], [1.0, 0.0, 0.0], [1.0, 2.0, 0.0]])
    chain = torch.tensor([8, 8, 2, 2])
    assert inter_chain_clash_count(coordinates, chain, receptor_chain=8, ligand_chain=2).item() == 0

    missing = coordinates.clone()
    missing[-1] = torch.nan
    cutoff = torch.tensor([[1.01, 10.0], [0.0, torch.inf]])
    allowed = torch.tensor([[True, False], [True, True]])
    result = inter_chain_clash_count(
        torch.stack((coordinates, missing)), chain, receptor_chain=8, ligand_chain=2, cutoff=cutoff, pair_mask=allowed
    )
    torch.testing.assert_close(result, torch.tensor([2, 1]))


def _residue_contacts(coordinates: Tensor, residues: Tensor, receptor: Tensor, cutoff: float) -> set[tuple[int, int]]:
    return {
        (int(residues[i]), int(residues[j]))
        for i, j in zip(*torch.where(receptor[:, None] & ~receptor[None, :]), strict=True)
        if dist(coordinates[i].tolist(), coordinates[j].tolist()) < cutoff
    }


def _dockq_reference(
    reference: Tensor,
    predicted: Tensor,
    residues: Tensor,
    receptor: Tensor,
    backbone: Tensor,
    reference_rmsd: Callable[[Tensor, Tensor, Tensor, Tensor], Tensor],
) -> Tensor:
    native = _residue_contacts(reference, residues, receptor, 5.0)
    predicted_contacts = _residue_contacts(predicted, residues, receptor, 5.0)
    fnat = len(native & predicted_contacts) / len(native)
    pairs = _residue_contacts(reference, residues, receptor, 10.0)
    receptor_interface, ligand_interface = map(set, zip(*pairs, strict=True))
    interface = torch.tensor(
        [
            int(r) in (receptor_interface if is_receptor else ligand_interface)
            for r, is_receptor in zip(residues, receptor, strict=True)
        ]
    )
    common = backbone & torch.isfinite(reference).all(dim=-1) & torch.isfinite(predicted).all(dim=-1)
    scope, rec_fit, lig_measure = interface & common, receptor & common, ~receptor & common
    irmsd = reference_rmsd(reference[scope], predicted[scope], reference[scope], predicted[scope])
    lrmsd = reference_rmsd(reference[rec_fit], predicted[rec_fit], reference[lig_measure], predicted[lig_measure])
    score = (fnat + 1 / (1 + (irmsd / 1.5).square()) + 1 / (1 + (lrmsd / 8.5).square())) / 3
    return torch.stack((score, irmsd, lrmsd, irmsd.new_tensor(fnat)))


def test_dockq_components_match_independent_contact_counts_and_fits(
    autocast_cpu: bool,
    rigid_motion: Callable[[Tensor], Tensor],
    reference_rmsd: Callable[[Tensor, Tensor, Tensor, Tensor], Tensor],
) -> None:
    reference = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.5, -0.5],
            [-0.5, 1.2, 0.5],
            [0.1, -0.5, 1.0],
            [3.2, 0.2, 0.6],
            [4.1, 1.3, 0.0],
            [4.3, -0.7, 0.2],
            [2.4, 0.6, 1.3],
        ],
        dtype=torch.float32,
    )
    receptor = torch.arange(len(reference)) < 4
    chains = torch.where(receptor, 3, 9)
    residues = torch.tensor([11, 11, 12, 12, 11, 11, 11, 15])
    backbone = torch.ones(len(reference), dtype=torch.bool)
    displaced = reference.clone()
    displaced[~receptor] += reference.new_tensor([2.1, -0.2, 0.3])
    displaced[-1] = torch.nan
    predicted = torch.stack((reference, displaced))
    expected = torch.stack(
        [_dockq_reference(reference, pose, residues, receptor, backbone, reference_rmsd) for pose in predicted], dim=-1
    )

    moved = rigid_motion(predicted)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast_cpu):
        result = dockq(reference[None, None], moved, residues, chains, backbone, receptor_chain=3, ligand_chain=9)
    observed = torch.stack(result)
    torch.testing.assert_close(observed, expected[:, None].to(reference), rtol=0, atol=8e-5)


def test_compiled_dockq_matches_eager_across_layouts(paired_coordinates: Tensor) -> None:
    reference = paired_coordinates.double()
    predicted = reference.repeat(2, 1, 1)
    predicted[1, -1] = torch.nan
    # Identical residue labels on opposite chains must remain distinct.
    residues = torch.tensor([7, -3, 7, 7, 10, 7])
    chains = torch.tensor([2, 2, 2, 5, 5, 5])
    backbone = torch.ones_like(chains, dtype=torch.bool)
    contact = torch.tensor([True, False, True, True, True, True])

    def score(ref: Tensor, pred: Tensor, labels: Tensor) -> Tensor:
        return torch.stack(
            dockq(ref, pred, residues, labels, backbone, receptor_chain=2, ligand_chain=5, contact_mask=contact)
        )

    compiled = torch.compile(score, fullgraph=True, backend="aot_eager")
    for labels in (chains, chains.roll(1), torch.full_like(chains, 2)):
        torch.testing.assert_close(
            compiled(reference[None, None], predicted, labels),
            score(reference[None, None], predicted, labels),
            equal_nan=True,
        )
