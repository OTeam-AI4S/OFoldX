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

import numpy as np
import pytest
import torch
from torch import Tensor

from ofoldx.metrics import (
    aligned_rmsd,
    aligned_rmsd_from_coordinates,
    backbone_secondary_structure,
    binding_site_adherence,
    binding_site_adherence_curve,
    lddt,
    lddt_from_coordinates,
    lddt_from_distances,
    secondary_structure_agreement,
    secondary_structure_fractions,
    structure_tm_scores,
)


def test_tm_rigid_motion() -> None:
    # A nondegenerate protein-like helix with one C-alpha position per residue.
    angle = np.arange(40) * (2 * np.pi / 3.6)
    coordinates = np.column_stack((2.3 * np.cos(angle), 2.3 * np.sin(angle), 1.5 * np.arange(40)))
    moved = coordinates @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]) + [5, 7, -2]
    rmsd_score, homology_score = structure_tm_scores(coordinates, moved)
    assert rmsd_score == pytest.approx(1.0, abs=1e-4)
    assert homology_score == pytest.approx(1.0, abs=1e-4)


def test_cross_chain_beta_contacts(secondary_backbones) -> None:
    backbone = secondary_backbones["beta"]
    edges = np.array([[0, 2], [1, 3]])
    np.testing.assert_array_equal(backbone_secondary_structure(backbone, edges, np.ones(4, bool)), list("LELE"))
    np.testing.assert_array_equal(
        backbone_secondary_structure(backbone, edges, np.array([True, False, True, True])), list("LLLL")
    )


def test_helix_uses_peptide_edges(secondary_backbones) -> None:
    backbone = secondary_backbones["helix"]
    edges = np.stack((np.arange(6), np.arange(1, 7)))
    np.testing.assert_array_equal(backbone_secondary_structure(backbone, edges, np.ones(7, bool)), list("LHHHHLL"))
    np.testing.assert_array_equal(
        backbone_secondary_structure(backbone, edges[:, [0, 1, 2, 4, 5]], np.ones(7, bool)), list("LLLLLLL")
    )


@pytest.mark.parametrize("circular", [False, True])
def test_storage_permutation(circular, secondary_backbones) -> None:
    backbone = secondary_backbones["helix"]
    edges = np.stack((np.arange(6), np.arange(1, 7)))
    if circular:
        edges = np.concatenate((edges, [[6], [0]]), axis=1)
    labels = backbone_secondary_structure(backbone, edges, np.ones(7, bool))
    permutation = np.array([6, 2, 0, 4, 1, 5, 3])
    inverse = np.argsort(permutation)
    np.testing.assert_array_equal(
        backbone_secondary_structure(backbone[permutation], inverse[edges], np.ones(7, bool)), labels[permutation]
    )


def test_secondary_structure_empty_observations() -> None:
    np.testing.assert_array_equal(
        backbone_secondary_structure(np.empty((0, 4, 3)), np.empty((2, 0), dtype=int), np.empty(0, dtype=bool)),
        np.empty(0, dtype="U1"),
    )


def test_secondary_structure_fractions_uses_values_and_empty_scopes() -> None:
    assert secondary_structure_fractions({("A", 0): "L", ("B", 0): "H", ("B", 1): "H", ("B", 2): "E"}) == {
        "loop": 0.25,
        "helix": 0.5,
        "sheet": 0.25,
    }
    assert secondary_structure_fractions(("L", "H", "H", "E")) == {"loop": 0.25, "helix": 0.5, "sheet": 0.25}
    assert all(np.isnan(value) for value in secondary_structure_fractions(()).values())


@pytest.mark.parametrize("conditioned", [("L", 2, 3, "E", None), (1, 2, 3, 3, 0)])
def test_secondary_structure_agreement_scopes_jaccard_and_accuracy(conditioned) -> None:
    observed = secondary_structure_agreement(("L", "H", "H", "E", "H"), conditioned)
    assert observed == {
        "precision_loop": 1.0,
        "recall_loop": 1.0,
        "jaccard_loop": 1.0,
        "precision_helix": 0.5,
        "recall_helix": 1.0,
        "jaccard_helix": 0.5,
        "precision_sheet": 1.0,
        "recall_sheet": 0.5,
        "jaccard_sheet": 0.5,
        "accuracy_overall": 0.75,
    }
    empty = secondary_structure_agreement(("L", "H"), (None, None))
    assert all(np.isnan(value) for value in empty.values())


def test_binding_site_adherence_uses_nearest_centers_and_strict_thresholds() -> None:
    binding_sites = np.array([[0.0, 0, 0], [3.0, 4.0, 0], [10.0, 0, 0]])
    design = np.array([[0.0, 0, 0]])
    observed = binding_site_adherence_curve(binding_sites, design, thresholds=(0.0, 5.0, 5.1, 10.0, 11.0))
    assert observed == {0.0: 0.0, 5.0: 1 / 3, 5.1: 2 / 3, 10.0: 2 / 3, 11.0: 1.0}
    assert binding_site_adherence(binding_sites, design, distance_threshold=5.0) == 1 / 3
    assert binding_site_adherence(binding_sites, np.empty((0, 3))) == 0.0
    assert np.isnan(binding_site_adherence(np.empty((0, 3)), design))


def test_lddt_from_distances_broadcasts_batch_mask() -> None:
    distances = torch.tensor([[0.0, 4.0], [1.0, 1.0]])
    masks = torch.tensor([[[True, False], [False, False]], [[False, True], [True, False]]])
    score = lddt_from_distances(distances, torch.zeros_like(distances), masks)
    torch.testing.assert_close(score, torch.tensor([1.0, 0.25]))


def test_lddt_from_distances_integer_subtraction_does_not_wrap() -> None:
    unsigned = torch.tensor([[0, 255], [255, 0]], dtype=torch.uint8)
    score = lddt_from_distances(unsigned, unsigned.flip(-1), torch.ones_like(unsigned, dtype=torch.bool), dim=-1)
    torch.testing.assert_close(score, torch.zeros(2))

    info = torch.iinfo(torch.int64)
    predicted = torch.tensor([[info.min], [info.max - 1], [info.max]], dtype=torch.int64)
    reference = torch.full_like(predicted, info.max)
    score = lddt_from_distances(predicted, reference, torch.ones_like(predicted, dtype=torch.bool), dim=-1)
    torch.testing.assert_close(score, torch.tensor([0.0, 0.5, 1.0]))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_lddt_from_distances_accumulates_large_low_precision_domains(dtype: torch.dtype) -> None:
    distances = torch.zeros((300, 300), dtype=dtype)
    mask = torch.ones_like(distances, dtype=torch.bool)
    score = lddt_from_distances(distances, distances, mask)
    torch.testing.assert_close(score, distances.new_tensor(1.0))


def test_lddt_from_coordinates_matches_numpy() -> None:
    reference = np.array([[0.0, 0, 0], [1.0, 2, 3], [3.0, 2, 1], [12.0, 2, 3], [26.0, 2, 3]])
    predicted = reference + [[0.0, 0, 0], [0.5, -1, 0], [1.0, -1, 0.5], [1.0, 0, 0], [-2.0, 1, 0]]
    expected = lddt(reference, predicted)
    assert 0 < expected < 1

    reference = torch.from_numpy(reference)
    predicted = torch.from_numpy(predicted)
    torch.testing.assert_close(lddt_from_coordinates(reference, predicted), reference.new_tensor(expected))


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_lddt_broadcasts_coordinates_asymmetric_pair_mask_and_cutoff(device: str) -> None:
    reference = torch.zeros(2, 1, 3, 3, dtype=torch.float64)
    reference[:, 0, :, 0] = reference.new_tensor([[0, 1, 3], [0, 2, 6]])
    predicted = torch.zeros(2, 3, 3, dtype=torch.float64)
    predicted[:, :, 0] = predicted.new_tensor([[0, 1, 5], [0, 2, 6]])
    pair_mask = torch.tensor(
        [[[1, 1, 0], [1, 1, 1], [0, 0, 1]], [[1, 0, 1], [0, 1, 0], [0, 0, 1]]],
        dtype=torch.bool,
    )
    cutoff = reference.new_tensor([15, 5]).reshape(2, 1, 1)
    score = lddt_from_coordinates(reference.to(device), predicted.to(device), pair_mask=pair_mask, cutoff=cutoff)

    expected = score.new_tensor([[0.75, 0.25], [2 / 3, float("nan")]])
    torch.testing.assert_close(score, expected, equal_nan=True)


def test_lddt_excludes_self_pairs_and_uses_strict_cutoff_and_thresholds() -> None:
    reference = torch.tensor([[0.0, 0, 0], [1.0, 0, 0]])
    predicted = reference.repeat(4, 1, 1)
    predicted[:, 1, 0] += torch.tensor([0.5, 1.0, 2.0, 4.0])

    observed = lddt_from_coordinates(reference, predicted)
    torch.testing.assert_close(observed, torch.tensor([0.75, 0.5, 0.25, 0.0]))
    assert torch.isnan(lddt_from_coordinates(reference, reference, cutoff=1.0))
    assert torch.isnan(lddt_from_coordinates(reference[:1], reference[:1]))
    assert torch.isnan(lddt_from_coordinates(reference[:0], reference[:0]))
    assert lddt(reference.numpy(), reference.numpy(), cutoff=1.0) == 1.0


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_lddt_low_precision_coordinates_compute_in_float32(dtype: torch.dtype) -> None:
    reference = torch.tensor([[0.0, 0, 0], [1.0, 0, 0]], dtype=dtype)
    predicted = torch.tensor([[0.0, 0, 0], [1.5, 0, 0]], dtype=dtype)

    torch.testing.assert_close(lddt_from_coordinates(reference, predicted), torch.tensor(0.75, dtype=torch.float32))


def test_lddt_from_coordinates_batches_pair_masks_for_shared_coordinates() -> None:
    reference = torch.tensor([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    masks = torch.tensor([[[False, True], [False, False]], [[False, False], [False, False]]])
    score = lddt_from_coordinates(reference, reference, pair_mask=masks)
    torch.testing.assert_close(score, torch.tensor([1.0, float("nan")]), equal_nan=True)


def test_legacy_aligned_rmsd_ignores_missing_coordinates_outside_selection() -> None:
    reference = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [np.nan, 0.0, 0.0]])
    predicted = reference + np.array([2.0, -1.0, 3.0])
    mask = np.array([True, True, True, False])
    assert aligned_rmsd(reference, predicted, align_mask=mask, measure_mask=mask) == pytest.approx(0.0, abs=1e-12)


def test_aligned_rmsd_batches_rigid_and_mirrored_coordinates() -> None:
    reference = torch.tensor([[0.0, 0, 0], [1.0, 0, 0], [0.0, 2, 0], [0.0, 0, 3]], dtype=torch.float64)
    rotation = reference.new_tensor([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    rigid = reference @ rotation.mT + reference.new_tensor([5, 7, -2])
    mirrored = rigid * reference.new_tensor([-1, 1, 1])
    observed = aligned_rmsd_from_coordinates(reference, torch.stack((rigid, mirrored)))
    mirror_rmsd = aligned_rmsd(reference.numpy(), mirrored.numpy())

    assert mirror_rmsd > 0
    torch.testing.assert_close(observed, reference.new_tensor([0, mirror_rmsd]), atol=1e-12, rtol=1e-12)


def test_aligned_rmsd_fits_and_measures_distinct_subsets() -> None:
    reference = torch.tensor(
        [[0.0, 0, 0], [1.0, 0, 0], [0.0, 2, 0], [0.0, 0, 3], [1.0, 2, 3], [float("nan"), 0, 0]],
        dtype=torch.float32,
    )
    predicted = reference + reference.new_tensor([5, 7, -2])
    predicted[4] += reference.new_tensor([3, 4, 0])
    align_mask = torch.tensor([True, True, True, True, False, False])
    measure_mask = torch.tensor([[False, False, False, False, True, False], [False, False, False, False, True, True]])
    observed = aligned_rmsd_from_coordinates(reference, predicted, align_mask=align_mask, measure_mask=measure_mask)

    torch.testing.assert_close(observed, reference.new_tensor([5, float("nan")]), equal_nan=True)
    assert torch.isnan(aligned_rmsd_from_coordinates(reference, predicted, measure_mask=measure_mask[0]))


def test_aligned_rmsd_reports_undefined_empty_selections() -> None:
    reference = torch.tensor([[0.0, 0, 0]])
    selected = torch.tensor([True])
    empty = torch.tensor([False])

    assert torch.isnan(aligned_rmsd_from_coordinates(reference, reference, align_mask=empty, measure_mask=selected))
    assert torch.isnan(aligned_rmsd_from_coordinates(reference, reference, align_mask=selected, measure_mask=empty))
    assert torch.isnan(aligned_rmsd_from_coordinates(reference[:0], reference[:0]))
    torch.testing.assert_close(aligned_rmsd_from_coordinates(reference, reference + 1), reference.new_zeros(()))


def test_mapped_rmsd_matches_independent_fit_across_pose_and_autocast(
    autocast_cpu: bool,
    rigid_motion: Callable[[Tensor], Tensor],
    reference_rmsd: Callable[[Tensor, Tensor, Tensor, Tensor], Tensor],
) -> None:
    reference = torch.tensor(
        [[0.1, 0.3, -0.5], [4.2, 0.1, 1.3], [-1.5, 3.0, -0.7], [0.8, -0.6, 2.1], [2.5, 1.5, 3.0], [3.0, 0.9, 2.0]],
        dtype=torch.float32,
    )
    fit = torch.tensor([True, True, True, True, False, False])
    measure = torch.tensor([False, False, False, True, True, False])
    displaced = reference.clone()
    displaced[fit] += reference.new_tensor([[0.2, -0.1, 0.0], [-0.2, 0.1, 0.0], [0.1, 0.1, -0.2], [0.0, -0.2, 0.0]])
    displaced[4] += reference.new_tensor([1.2, -0.4, 0.2])
    predicted = torch.stack((reference, displaced, displaced))
    predicted[:, -1] = torch.nan  # Outside both scopes.
    predicted[-1, 4] = torch.nan  # A measured atom is absent.
    expected = torch.stack(
        [reference_rmsd(reference[fit], pose[fit], reference[measure], pose[measure]) for pose in predicted[:2]]
    )
    expected = torch.cat((expected, expected.new_full((1,), torch.nan))).to(reference)

    moved = rigid_motion(predicted)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast_cpu):
        aligned = aligned_rmsd_from_coordinates(reference, moved, align_mask=fit, measure_mask=measure)
    torch.testing.assert_close(aligned, expected, rtol=0, atol=8e-5, equal_nan=True)
