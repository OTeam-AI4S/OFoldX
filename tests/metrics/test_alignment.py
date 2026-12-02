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

from ofoldx.metrics import gdt_ts_from_coordinates, tm_score_from_coordinates, tm_score_with_realign


@pytest.fixture
def reference() -> torch.Tensor:
    return torch.tensor(
        [[0.0, 0, 0], [0.0, 2, 0], [5.0, 0, 0], [2.0, 2, 3], [0.0, 0, 10], [8.0, 2, 4]],
        dtype=torch.float64,
    )


@pytest.mark.parametrize("metric", [gdt_ts_from_coordinates, tm_score_from_coordinates])
def test_alignment_score_normalizes_by_observed_reference(metric, reference) -> None:
    rotation = reference.new_tensor([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    rigid = reference @ rotation.mT + reference.new_tensor([5, 7, -2])
    incomplete = rigid.clone()
    incomplete[-1] = float("nan")
    predictions = torch.stack((rigid, incomplete))
    observed = metric(reference, predictions)
    expected = reference.new_tensor([1.0, 5 / 6])
    torch.testing.assert_close(observed, expected)

    mask = torch.tensor([[True] * 6, [True] * 5 + [False]])
    torch.testing.assert_close(metric(reference, incomplete, atom_mask=mask), expected.flip(0))


def test_gdt_and_tm_find_local_fit_instead_of_only_full_trace(reference) -> None:
    deformed = reference.clone()
    deformed[-1, 0] += 100
    torch.testing.assert_close(gdt_ts_from_coordinates(reference, deformed), reference.new_tensor(5 / 6))

    # The five intact points can be superimposed exactly. An optimized fit must
    # do at least as well as that identity fit, including the sixth TM term.
    identity_score = (5 + 1 / 40001) / 6
    observed = tm_score_from_coordinates(reference, deformed)
    assert identity_score <= observed < 0.834


@pytest.mark.parametrize("metric", [gdt_ts_from_coordinates, tm_score_from_coordinates])
def test_alignment_score_handles_no_observations(metric, reference) -> None:
    observed = metric(
        reference,
        torch.full_like(reference, float("nan")),
        atom_mask=torch.tensor([[True] * 6, [False] * 6]),
    )
    expected = reference.new_tensor([0.0, float("nan")])

    torch.testing.assert_close(observed, expected, equal_nan=True)
    assert torch.isnan(metric(reference[:0], reference[:0]))


def test_gdt_thresholds_are_optimized_independently() -> None:
    reference = torch.tensor([[0.0, 0, 0], [1.0, 0, 0]])
    predicted = torch.tensor([[0.0, 0, 0], [4.0, 0, 0]])
    # The best rigid fit can place both atoms less than 2 angstrom away
    # but only one atom less than 1 angstrom away.
    torch.testing.assert_close(gdt_ts_from_coordinates(reference, predicted), torch.tensor(0.875))


def test_nucleic_tm_length_scale_changes_deformed_short_trace(reference):
    deformed = reference.clone()
    deformed[-1, 0] += 2.0
    protein_score = tm_score_from_coordinates(reference, deformed)
    nucleic_score = tm_score_from_coordinates(reference, deformed, nucleic_acid=True)
    assert 0.0 < nucleic_score < protein_score < 1.0


def test_gdt_seven_position_windows_match_openstructure_2_8() -> None:
    rng = np.random.default_rng(1016)
    reference = rng.normal(size=(19, 3)) * 4
    predicted = reference + rng.normal(size=(19, 3)) * 2
    reference_tensor = torch.from_numpy(reference)
    predicted_tensor = torch.from_numpy(predicted)

    # Counts from OST 2.8.0 using all contiguous windows of length seven.
    expected = 43 / (4 * 19)
    torch.testing.assert_close(
        gdt_ts_from_coordinates(reference_tensor, predicted_tensor),
        reference_tensor.new_tensor(expected),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_gdt_broadcasts_masks() -> None:
    generator = torch.Generator().manual_seed(1016)
    reference = torch.randn((2, 1, 31, 3), generator=generator, dtype=torch.float64) * 8
    predicted = reference[:1] + torch.randn((1, 3, 31, 3), generator=generator, dtype=torch.float64) * 2
    predicted[0, 0, 5::4] = torch.nan
    mask = torch.ones((2, 3, 31), dtype=torch.bool)
    mask[0, 1, 9:24] = False
    mask[1, 2, 4:] = False
    expected = gdt_ts_from_coordinates(reference, predicted, atom_mask=mask)
    actual = gdt_ts_from_coordinates(reference.cuda(), predicted.cuda(), atom_mask=mask.cuda())
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_gdt_at_cutoffs() -> None:
    axes = torch.eye(3, dtype=torch.float64)
    isotropic = torch.cat((axes, -axes, axes.new_zeros((1, 3))))
    line = isotropic.clone()
    line[:, 0] = torch.arange(7, device=line.device)
    line[:, 1:] = 0
    reference = torch.stack((isotropic, isotropic, isotropic, isotropic, line, isotropic + 2**24))
    predicted = torch.stack((2 * isotropic, 3 * isotropic, 5 * isotropic, 9 * isotropic, line, 2 * isotropic + 2**24))
    predicted[4, -1, 1] += 3
    expected = gdt_ts_from_coordinates(reference, predicted)
    actual = gdt_ts_from_coordinates(reference.cuda(), predicted.cuda())
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


def test_tm_score_realigns_over_unmatched_and_padded_prediction_positions(reference):
    outlier = reference.new_tensor([[90, -40, 20]])
    padding = reference.new_full((1, 3), float("nan"))
    predicted = torch.cat((reference[:3], outlier, reference[3:], padding))
    model_batch = torch.stack((predicted, predicted + reference.new_tensor([10, 3, -2])))
    initial = torch.tensor([0, 1, 2, 3, 5, 6])

    fixed = tm_score_from_coordinates(reference, model_batch[:, initial])
    realigned = tm_score_with_realign(reference, model_batch, initial_mapping=initial)
    assert torch.all(fixed < 0.9)
    torch.testing.assert_close(realigned, reference.new_ones(2))


def test_tm_realign_extends_gaps():
    reference = torch.tensor(
        [[-2, 2, -4], [-3, -1, 2], [1, 2, 2], [0, 0, 3], [3, -4, -3], [0, 3, 3]], dtype=torch.float64
    )
    predicted = reference.new_tensor([[-4, 0, 2], [0, -1, -3], [4, 2, -3], [-3, -3, -3], [2, 1, -4]])
    initial = torch.tensor([0, 1, 2, 3, 4, -1])
    aligned = torch.full_like(reference, torch.nan)
    aligned[:4] = predicted[[0, 1, 2, 4]]

    expected = tm_score_from_coordinates(reference, aligned)
    actual = tm_score_with_realign(reference, predicted, initial_mapping=initial)

    torch.testing.assert_close(actual, expected)


def test_tm_realign_ignores_global_default_dtype_for_gap_penalty(reference):
    reference = reference.float()
    predicted = torch.cat((reference[:3], reference.new_tensor([[90, -40, 20]]), reference[3:]))
    initial = torch.tensor([0, 1, 2, 3, 5, 6])
    expected = tm_score_with_realign(reference, predicted, initial_mapping=initial)

    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        actual = tm_score_with_realign(reference, predicted, initial_mapping=initial)
    finally:
        torch.set_default_dtype(previous_dtype)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("device", "amp_dtype"),
    (
        ("cpu", torch.bfloat16),
        pytest.param(
            "cuda", torch.float16, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
        ),
    ),
)
def test_alignment_scores_preserve_fit_precision_under_autocast(device, amp_dtype) -> None:
    generator = torch.Generator().manual_seed(1016)
    reference = torch.randn((19, 3), generator=generator) * 4
    rotation = reference.new_tensor([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    predicted = reference @ rotation.mT + reference.new_tensor([5, 7, -2])
    predicted = torch.stack((predicted, predicted + torch.randn(predicted.shape, generator=generator) * 3))
    reference, predicted = reference.to(device), predicted.to(device)
    mapping = torch.arange(len(reference), device=device)

    def scores() -> torch.Tensor:
        return torch.stack(
            (
                tm_score_from_coordinates(reference, predicted),
                tm_score_with_realign(reference, predicted, initial_mapping=mapping),
                gdt_ts_from_coordinates(reference, predicted),
            )
        )

    expected = scores()
    with torch.autocast(device, dtype=amp_dtype):
        actual = scores()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_tm_realign_reuses_the_initial_fit_at_a_fixed_point(reference, monkeypatch):
    from ofoldx.metrics import alignment

    search = alignment._tm_search
    alignment_fits = 0

    def count_alignment_fits(*args, **kwargs):
        nonlocal alignment_fits
        if kwargs.get("search_cutoff") is not None:
            alignment_fits += 1
        return search(*args, **kwargs)

    monkeypatch.setattr(alignment, "_tm_search", count_alignment_fits)
    predicted = reference + reference.new_tensor([3, -5, 2])
    score = tm_score_with_realign(reference, predicted, initial_mapping=torch.arange(len(reference)))
    torch.testing.assert_close(score, reference.new_tensor(1.0))
    assert alignment_fits == 1


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Two CUDA devices required")
def test_tm_realign_uses_input_cuda_device():
    generator = torch.Generator().manual_seed(1016)
    reference = torch.randn((20, 3), dtype=torch.float64, generator=generator).to("cuda:1")
    mapping = torch.arange(len(reference), device=reference.device)
    with torch.cuda.device(0):
        score = tm_score_with_realign(reference, reference, initial_mapping=mapping)
        assert torch.cuda.current_device() == 0
    torch.testing.assert_close(score, reference.new_tensor(1.0), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_tm_sensitive_fits():
    generator = torch.Generator().manual_seed(1016)
    normal = torch.randn(37, 3, dtype=torch.float64, generator=generator)
    large = normal + 2**24
    collinear = torch.zeros_like(normal)
    collinear[:, 0] = torch.arange(len(normal), dtype=normal.dtype)
    reference = torch.stack((normal, large, collinear))
    predicted = reference + torch.randn(reference.shape, dtype=torch.float64, generator=generator)
    predicted[0, 4::5] = torch.nan
    expected = tm_score_from_coordinates(reference, predicted)
    actual = tm_score_from_coordinates(reference.cuda(), predicted.cuda())
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=1e-9)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_tm_realigns_degenerate_fits():
    generator = torch.Generator().manual_seed(1016)
    points = torch.randn((32, 3), generator=generator, dtype=torch.float64) * 8
    noisy = points + torch.randn(points.shape, generator=generator, dtype=points.dtype) * 2
    axes = torch.eye(3, dtype=points.dtype).repeat(5, 1)
    symmetric = torch.cat((axes, -axes, points.new_zeros((2, 3))))
    line = torch.arange(len(points), dtype=points.dtype)[:, None] * points.new_tensor([1, 0, 0])
    reference = torch.stack((points, symmetric, line, points)).reshape(2, 2, -1, 3)
    predicted = torch.stack((noisy, 1.5 * symmetric, line.flip(0), noisy)).reshape_as(reference)
    predicted[0, 0, 4::5] = torch.nan
    predicted[1, 1, 3:] = torch.nan
    mapping = torch.arange(len(points))

    expected = tm_score_with_realign(reference, predicted, initial_mapping=mapping)
    actual = tm_score_with_realign(reference.cuda(), predicted.cuda(), initial_mapping=mapping.cuda())
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=1e-9)
