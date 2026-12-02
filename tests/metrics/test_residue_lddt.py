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

from ofoldx.metrics import residue_lddt_from_coordinates


@pytest.mark.parametrize("scale", (1.0, 1e160))
def test_residue_lddt_resolves_symmetry_for_each_candidate(scale):
    reference = torch.tensor([[0.0, 0, 0], [6.0, 0, 0], [1.0, 0, 0]], dtype=torch.float64) * scale
    swapped = reference[[1, 0, 2]]
    missing = reference.clone()
    missing[0] = torch.nan
    predictions = torch.stack((reference, swapped, missing))
    residues = torch.tensor([3, 3, 20])
    swaps = torch.tensor([[0, 1]])
    baseline = residue_lddt_from_coordinates(reference, predictions, residues, cutoff=15.0 * scale)
    assert baseline[1] < 1
    result = residue_lddt_from_coordinates(reference, predictions, residues, symmetry_pairs=swaps, cutoff=15.0 * scale)
    torch.testing.assert_close(result, reference.new_tensor([1.0, 1.0, 0.5]))


def test_residue_lddt_resolves_partially_observed_symmetry_without_dropping_contacts():
    reference = torch.tensor([[0.0, 0, 0], [6.0, 0, 0], [7.0, 0, 0]], dtype=torch.float64)
    predicted = reference[[1, 0, 2]]
    predicted[1] = torch.nan
    residues = torch.tensor([0, 0, 1])
    swaps = torch.tensor([[0, 1]])
    assert residue_lddt_from_coordinates(reference, predicted, residues).item() == 0.0
    expected = residue_lddt_from_coordinates(reference, predicted[[1, 0, 2]], residues)
    assert expected.item() == 0.5
    result = residue_lddt_from_coordinates(reference, predicted, residues, symmetry_pairs=swaps)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_residue_lddt_uses_strict_reference_radius_and_inclusive_error_threshold():
    reference = torch.tensor([[0.0, 0, 0], [1.0, 0, 0], [15.0, 0, 0]], dtype=torch.float64)
    predicted = torch.tensor([[0.0, 0, 0], [1.5, 0, 0], [28.0, 0, 0]], dtype=torch.float64)
    residues = torch.tensor([0, 1, 1])
    score = residue_lddt_from_coordinates(reference, predicted, residues)
    torch.testing.assert_close(score, reference.new_tensor(1.0))


def test_residue_lddt_empty_axes_preserve_score_dtype():
    reference = torch.empty(0, 3, dtype=torch.int64)
    residues = torch.empty(0, dtype=torch.int64)
    predicted = reference.expand(2, -1, -1)
    score = residue_lddt_from_coordinates(reference, predicted, residues)
    torch.testing.assert_close(score, torch.full((2,), torch.nan, dtype=torch.float32), equal_nan=True)
    score = residue_lddt_from_coordinates(reference, predicted.double(), residues)
    torch.testing.assert_close(score, torch.full((2,), torch.nan, dtype=torch.float64), equal_nan=True)

    reference = torch.zeros(3, 3, dtype=torch.float16)
    score = residue_lddt_from_coordinates(reference, reference.expand(0, -1, -1), torch.arange(3))
    torch.testing.assert_close(score, torch.empty(0, dtype=torch.float32))


def test_residue_lddt_batched_boundary_and_missing_scores():
    reference = torch.tensor([[0.0, 0, 0], [1.0, 0, 0], [15.0, 0, 0], [torch.nan, 0, 0]], dtype=torch.float64)
    predicted = reference.repeat(2, 3, 1, 1)
    predicted[..., 1, 0] += reference.new_tensor([[0.0, 0.5, 1.0], [2.0, 4.0, torch.nan]])
    residues = torch.tensor([0, 1, 1, 2])

    scores = residue_lddt_from_coordinates(reference, predicted, residues)
    expected = reference.new_tensor([[1.0, 1.0, 0.75], [0.5, 0.25, 0.0]])
    torch.testing.assert_close(scores, expected, atol=0, rtol=0)
    assert torch.isnan(residue_lddt_from_coordinates(reference, predicted, residues, cutoff=0.25)).all()


@pytest.mark.parametrize(
    ("dtype", "distance"),
    ((torch.float32, 1e20), (torch.float32, 1e-25), (torch.float64, 1e160), (torch.float64, 1e-170)),
)
def test_residue_lddt_extreme_distances(dtype, distance):
    points = torch.tensor([[0.0, 0, 0], [distance, 0, 0]], dtype=dtype)
    residues = torch.arange(2)
    score = residue_lddt_from_coordinates(points, points, residues, cutoff=2 * distance)
    torch.testing.assert_close(score, points.new_tensor(1.0))
    score = residue_lddt_from_coordinates(points, points, residues, cutoff=distance / 2)
    assert torch.isnan(score)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_residue_lddt_cuda_preserves_boundaries_and_batch_axes(dtype):
    reference = torch.full((517, 3), torch.nan, dtype=dtype)
    reference[:3] = reference.new_tensor([[0.0, 0, 0], [1.0, 0, 0], [15.0, 0, 0]])
    predicted = reference.repeat(3, 2, 1, 1).transpose(0, 1)
    boundary = reference.new_tensor(1.5)
    above = torch.nextafter(boundary, reference.new_tensor(torch.inf))
    predicted[..., 1, 0] = torch.stack(
        (
            reference.new_tensor(1.0),
            boundary,
            above,
            reference.new_tensor(3.0),
            reference.new_tensor(5.0),
            reference.new_tensor(torch.nan),
        )
    ).reshape(2, 3)
    residues = torch.full((len(reference),), 100, dtype=torch.long)
    residues[0] = -5
    expected = residue_lddt_from_coordinates(reference, predicted, residues)

    scores = residue_lddt_from_coordinates(reference.cuda(), predicted.cuda(), residues.cuda())
    torch.testing.assert_close(scores.cpu(), expected, atol=0, rtol=0)
    torch.testing.assert_close(expected, reference.new_tensor([[1.0, 1.0, 0.75], [0.5, 0.25, 0.0]]))
    no_contacts = residue_lddt_from_coordinates(reference.cuda(), predicted.cuda(), residues.cuda(), cutoff=0.25)
    assert torch.isnan(no_contacts).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_residue_lddt_matches_cuda_distance_rounding():
    reference = torch.full((512, 3), torch.nan, dtype=torch.float64, device="cuda")
    reference[0] = 0
    reference[1] = reference.new_tensor([1.0, 0, 0])
    labels = torch.arange(len(reference), device=reference.device)
    predicted = reference.repeat(2, 1, 1)
    predicted[1, 1] = reference.new_tensor([-0.8709235282696942, -0.47501002349700366, -1.125103411017691])
    # The second pose is within one ULP of the threshold. Use distances rounded on this device.
    reference_pair, predicted_pair = reference[:2], predicted[:, :2]
    target_distance = torch.cdist(reference_pair, reference_pair, compute_mode="donot_use_mm_for_euclid_dist")[0, 1]
    pose_distances = torch.cdist(predicted_pair, predicted_pair, compute_mode="donot_use_mm_for_euclid_dist")[:, 0, 1]
    error = (pose_distances - target_distance).abs()
    expected = (error[:, None] <= reference.new_tensor([0.5, 1.0, 2.0, 4.0])).to(reference.dtype).mean(dim=-1)
    torch.testing.assert_close(residue_lddt_from_coordinates(reference, predicted, labels), expected, atol=0, rtol=0)

    reference[1, 0] = 10
    predicted = reference.expand(2, -1, -1)
    assert torch.isnan(residue_lddt_from_coordinates(reference, predicted, labels, cutoff=10.0)).all()
    score = residue_lddt_from_coordinates(reference, predicted, labels, cutoff=10.0 + 1e-9)
    torch.testing.assert_close(score, reference.new_ones(2), atol=0, rtol=0)
