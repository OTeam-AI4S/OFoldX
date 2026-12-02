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

from collections.abc import Callable
from itertools import combinations
from math import dist, isfinite

import pytest
import torch
from torch import Tensor

from ofoldx.metrics.ligand import (
    lddt_lp_from_coordinates,
    lddt_pli_from_coordinates,
    ligand_pocket_mask,
    ligand_rmsd_from_coordinates,
)


def test_pli_keeps_reference_contacts_when_model_atoms_are_missing():
    receptor = torch.tensor([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]])
    ligand = torch.tensor([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    predicted_receptor = torch.tensor([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    missing_atom = ligand.clone()
    missing_atom[1] = float("nan")
    predicted_ligands = torch.stack((ligand, missing_atom))

    result = lddt_pli_from_coordinates(receptor, predicted_receptor, ligand, predicted_ligands)

    torch.testing.assert_close(result, torch.tensor([1.0, 0.5]))
    assert torch.isnan(lddt_pli_from_coordinates(receptor, receptor, ligand + 100.0, ligand))


def test_pocket_mask_selects_whole_residues_and_lp_scores_inter_residue_pairs():
    receptor = torch.tensor([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [3.0, 0.0, 0.0], [30.0, 0.0, 0.0]])
    ligand = torch.zeros((1, 3))
    residue = torch.tensor([0, 0, 1, 2])
    pocket = ligand_pocket_mask(receptor, ligand, residue)
    assert pocket.tolist() == [True, True, True, False]

    missing_atom = receptor.clone()
    # The remaining pocket atoms are both in residue zero and cannot give credit.
    missing_atom[2] = float("nan")
    predicted = torch.stack((receptor, missing_atom))
    result = lddt_lp_from_coordinates(receptor, predicted, residue, pocket_mask=pocket)

    torch.testing.assert_close(result, torch.tensor([1.0, 0.0]))


def test_lddt_lp_uses_inclusive_errors_for_broadcast_and_prepacked_pockets():
    reference = torch.tensor([[0.0, 0, 0], [1.0, 0, 0], [20.0, 0, 0]], dtype=torch.float64)
    predicted = reference.repeat(1, 4, 1, 1)
    predicted[0, :, 1, 0] += reference.new_tensor([0.5, 1.0, 2.0, 4.0])
    pocket = torch.tensor([[[True, True, False]], [[True, False, True]]])
    residues = torch.arange(3)

    scored = lddt_lp_from_coordinates(reference, predicted, residues, pocket_mask=pocket)
    packed = lddt_lp_from_coordinates(reference[:2], predicted[0, :, :2], residues[:2])

    torch.testing.assert_close(packed, reference.new_tensor([1.0, 0.75, 0.5, 0.25]), rtol=0, atol=0)
    torch.testing.assert_close(scored[0], packed, rtol=0, atol=0)
    assert scored[1].isnan().all()


def test_pli_uses_only_supplied_ligand_permutations():
    receptor = torch.tensor([[0.0, 0.0, 0.0], [0.0, 3.0, 0.0]])
    ligand = torch.tensor([[1.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
    swapped = ligand.flip(0)
    permutations = torch.tensor([[0, 1], [1, 0]])

    assert lddt_pli_from_coordinates(receptor, receptor, ligand, swapped).item() < 1.0
    assert lddt_pli_from_coordinates(receptor, receptor, ligand, swapped, permutations=permutations).item() == 1.0
    with pytest.raises(ValueError, match="each ligand atom index once"):
        lddt_pli_from_coordinates(receptor, receptor, ligand, swapped, permutations=torch.tensor([[0, 0]]))


def test_pli_broadcasts_permutations_with_receptor_symmetry():
    receptor = torch.tensor([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 4.0, 0.0]])
    ligand = torch.tensor([[1.0, 0.0, 0.0], [2.0, 3.0, 0.0]])
    pred_receptor = torch.stack((receptor, receptor[[1, 0, 2]]))[:, None]
    missing = ligand.clone()
    missing[0] = torch.nan
    pred_ligand = torch.stack((ligand, ligand.flip(0), missing))[None]
    permutations = torch.tensor([[0, 1], [1, 0]])
    symmetry_pairs = torch.tensor([[0, 1]])
    residue_index = torch.tensor([0, 0, 1])

    def score(pose, mappings=None):
        return lddt_pli_from_coordinates(
            receptor,
            pred_receptor,
            ligand,
            pose,
            permutations=mappings,
            symmetry_pairs=symmetry_pairs,
            receptor_residue_index=residue_index,
        )

    expected = torch.stack([score(pred_ligand[..., permutation, :]) for permutation in permutations]).amax(dim=0)
    result = score(pred_ligand, permutations)
    assert result.shape == (2, 3)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_ligand_rmsd_fits_pocket_and_then_measures_unaligned_ligand_pose():
    dtype = torch.float64
    pocket = torch.tensor([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 4.0, 0.0], [2.0, 2.0, 3.0]], dtype=dtype)
    ligand = torch.tensor([[0.0, 0.0, 2.0], [0.0, 3.0, 2.0]], dtype=dtype)
    rotation = torch.tensor([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=dtype)
    translation = torch.tensor([3.0, -2.0, 8.0], dtype=dtype)
    predicted_pocket = pocket @ rotation + translation
    predicted_pocket[-1] += 100.0
    predicted_ligand = ligand @ rotation + translation
    wrong_pose = predicted_ligand + torch.tensor([0.0, 0.0, 2.0], dtype=dtype)
    align_mask = torch.tensor([True, True, True, False])

    scores = ligand_rmsd_from_coordinates(
        pocket,
        predicted_pocket,
        ligand,
        torch.stack((predicted_ligand, wrong_pose)),
        align_mask=align_mask,
    )
    torch.testing.assert_close(scores, torch.tensor([0.0, 2.0], dtype=dtype), atol=1e-10, rtol=0)

    swapped = predicted_ligand.flip(0)
    assert ligand_rmsd_from_coordinates(pocket, predicted_pocket, ligand, swapped, align_mask=align_mask).item() == (
        pytest.approx(3.0)
    )
    assert ligand_rmsd_from_coordinates(
        pocket,
        predicted_pocket,
        ligand,
        swapped,
        align_mask=align_mask,
        permutations=torch.tensor([[0, 1], [1, 0]]),
    ).item() == pytest.approx(0.0, abs=1e-10)


def test_ligand_rmsd_missing_reference_and_model_points():
    pocket = torch.tensor([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 4.0, 0.0]])
    ligand = torch.tensor([[0.0, 0.0, 2.0], [0.0, 3.0, 2.0]])
    predicted_ligand = ligand.clone()
    predicted_ligand[1] = float("nan")
    assert torch.isnan(ligand_rmsd_from_coordinates(pocket, pocket, ligand, predicted_ligand))

    missing_reference = predicted_ligand.clone()
    assert ligand_rmsd_from_coordinates(pocket, pocket, missing_reference, predicted_ligand).item() == pytest.approx(
        0.0, abs=1e-6
    )
    assert torch.isnan(ligand_rmsd_from_coordinates(pocket[:2], pocket[:2], ligand, ligand))


def test_pli_flips_symmetric_receptor_pairs_together_per_residue():
    ligand = torch.zeros((1, 3))
    ref = torch.tensor([[1.0, 0.0, 0.0], [4.0, 0.0, 0.0], [1.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
    pred = ref[[1, 0, 2, 3]]
    pairs = torch.tensor([[0, 1], [2, 3]])

    scores = lddt_pli_from_coordinates(
        ref,
        torch.stack((pred, ref[[1, 0, 3, 2]])),
        ligand,
        ligand,
        symmetry_pairs=pairs,
        receptor_residue_index=torch.tensor([0, 0, 0, 0]),
    )
    torch.testing.assert_close(scores, torch.tensor([0.625, 1.0]))

    independent = lddt_pli_from_coordinates(
        ref, pred, ligand, ligand, symmetry_pairs=pairs, receptor_residue_index=torch.tensor([0, 0, 1, 1])
    )
    assert independent.item() == 1.0


@pytest.fixture(
    params=["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"))]
)
def score_device(request: pytest.FixtureRequest) -> str:
    return request.param


def _lddt_lp_reference(reference: Tensor, predicted: Tensor, residues: Tensor, cutoff: float) -> float:
    pairs = list(zip(reference.tolist(), predicted.tolist(), residues.tolist(), strict=True))
    total, preserved = 0, 0
    for (left_ref, left_pred, left_residue), (right_ref, right_pred, right_residue) in combinations(pairs, 2):
        reference_distance = dist(left_ref, right_ref)
        if left_residue == right_residue or not reference_distance < cutoff:
            continue
        total += 4
        error = abs(dist(left_pred, right_pred) - reference_distance)
        if isfinite(error):
            preserved += sum(error <= threshold for threshold in (0.5, 1, 2, 4))
    return preserved / total if total else float("nan")


def test_ligand_rmsd_cutoff_classification_is_invariant_under_pose_and_autocast(
    autocast_cpu: bool, rigid_motion: Callable[[Tensor], Tensor]
) -> None:
    pocket = torch.tensor([[0.1, 0.3, -0.5], [4.2, 0.1, 1.3], [-1.5, 3.0, -0.7], [0.8, -0.6, 2.1]], dtype=torch.float32)
    ligand = pocket.new_tensor([[2.1, 1.1, 0.6], [2.1, -0.5, 1.1], [4.0, 1.5, 0.2]])
    displacement = pocket.new_tensor([1.997, 2.003])
    predicted = ligand.expand(2, -1, -1).clone()
    predicted[..., 2] += displacement[:, None]
    moved_pocket, moved_ligand = rigid_motion(pocket), rigid_motion(predicted)

    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast_cpu):
        score = ligand_rmsd_from_coordinates(pocket, moved_pocket, ligand, moved_ligand)
    torch.testing.assert_close(score, displacement, rtol=0, atol=8e-5)
    torch.testing.assert_close(score < 2.0, torch.tensor([True, False]))


def test_lddt_lp_mask_equivalent_to_crop_with_symmetry_outside_pocket(score_device: str) -> None:
    reference = torch.tensor([[0.0, 0, 0], [6.0, 0, 0], [7.0, 0, 0]], device=score_device)
    predicted = reference.flip(0)[[1, 2, 0]]
    residues = torch.tensor([0, 0, 1])
    pocket = torch.tensor([True, False, True])
    symmetry_pairs = torch.tensor([[0, 1]])
    packed_reference, packed_predicted = reference[pocket], predicted[pocket]

    masked = lddt_lp_from_coordinates(reference, predicted, residues, pocket_mask=pocket, symmetry_pairs=symmetry_pairs)
    packed = lddt_lp_from_coordinates(packed_reference, packed_predicted, residues[pocket])
    expected = reference.new_tensor(
        _lddt_lp_reference(packed_reference.cpu(), packed_predicted.cpu(), residues[pocket], 15.0)
    )
    torch.testing.assert_close(masked, expected, rtol=0, atol=0)
    torch.testing.assert_close(packed, expected, rtol=0, atol=0)


def test_lddt_lp_reference_denominator_and_singleton_broadcast(score_device: str) -> None:
    observed = torch.tensor([[0.0, 0, 0], [1.0, 0, 0], [5.0, 0, 0]])
    poses = observed.repeat(5, 1, 1)
    poses[:4, 1, 0] += torch.tensor([0.5, 1, 2, 4])
    poses[-1, 1, 0] += 0.5
    poses[-1, 2] = torch.nan
    expected = torch.tensor([_lddt_lp_reference(observed, pose, torch.arange(3), 5.0) for pose in poses])
    # Include enough CUDA atoms to exercise the tiled path, without enlarging
    # the independent three-atom reference contact domain.
    size = 512 if score_device == "cuda" else 3
    reference = torch.full((size, 3), torch.nan, device=score_device)
    predicted = torch.full((len(poses), size, 3), torch.nan, device=score_device)
    reference[:3], predicted[:, :3] = observed.to(reference), poses.to(predicted)
    residue = torch.arange(size)
    pocket = torch.zeros(size, dtype=torch.bool)
    pocket[[0, 2]] = True  # The only reference distance is exactly the cutoff.

    base = lddt_lp_from_coordinates(reference, predicted, residue, cutoff=5.0)
    broadcast = lddt_lp_from_coordinates(reference[None, None], predicted, residue, cutoff=5.0)
    empty = lddt_lp_from_coordinates(reference[None, None], predicted, residue, pocket_mask=pocket, cutoff=5.0)
    torch.testing.assert_close(base, expected.to(reference), rtol=0, atol=0)
    torch.testing.assert_close(broadcast, expected[None].to(reference), rtol=0, atol=0)
    torch.testing.assert_close(empty, reference.new_full(broadcast.shape, torch.nan), equal_nan=True)
