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

import math

import pytest
import torch
from danling.tensors import NestedTensor

from ofoldx.metrics import (
    categorical_entropy_from_logits,
    categorical_expectation,
    categorical_mean,
    categorical_probability_below,
    interface_confidence_weights,
    minimum_confidence_error,
    plddt_from_logits,
    resolved_probability_from_logits,
)
from ofoldx.modules.functional import weighted_mean


def test_categorical_probability_strict_cutoff_and_vjp() -> None:
    logits = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64, requires_grad=True)
    probability = categorical_probability_below(logits, logits.new_tensor([7.0, 8.0, 9.0]), 8.0)
    torch.testing.assert_close(probability, logits.new_tensor(1 / 3))
    torch.testing.assert_close(torch.autograd.grad(probability, logits)[0], logits.new_tensor([2 / 9, -1 / 9, -1 / 9]))


@pytest.mark.parametrize("weights", [(2.0, 1.0, 0.0), (20.0, 10.0, 1.0)])
def test_invalid_partner_cannot_create_interface(weights) -> None:
    chain = torch.tensor([[1, 1, 0]])
    valid = torch.tensor([[True, True, False]])
    ligand = torch.zeros_like(valid)
    scores = torch.tensor([[20.0, 80.0, float("nan")]], dtype=torch.float64, requires_grad=True)
    for invalid_distance in (0.0, 100.0):
        distances = scores.new_tensor([[[0, 20, invalid_distance], [20, 0, 100], [invalid_distance, 100, 0]]])
        observed = interface_confidence_weights(
            distances,
            chain,
            ligand,
            valid,
            ligand_weight=weights[0],
            interface_weight=weights[1],
            background_weight=weights[2],
        )
        torch.testing.assert_close(observed, scores.new_tensor([[weights[2], weights[2], 0.0]]))
        result = weighted_mean(scores, observed)
        if weights[2] == 0:
            assert torch.isnan(result).all()
            expected_gradient = torch.zeros_like(scores)
        else:
            torch.testing.assert_close(result, scores.new_tensor([50.0]))
            expected_gradient = scores.new_tensor([[0.5, 0.5, 0.0]])
        torch.testing.assert_close(torch.autograd.grad(result.sum(), scores, retain_graph=True)[0], expected_gradient)


def test_interface_ligand_and_contact_weights_keep_their_scientific_scopes() -> None:
    distances = torch.tensor([[[0, 7, 8], [7, 0, 2], [8, 2, 0]]], dtype=torch.float64)
    weights = interface_confidence_weights(
        distances,
        torch.tensor([[0, 1, 2]]),
        torch.tensor([[False, True, False]]),
        torch.tensor([[True, True, False]]),
        ligand_weight=2.5,
        interface_weight=1.1,
    )
    torch.testing.assert_close(weights, distances.new_tensor([[1.1, 2.5, 0.0]]), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_minimum_error_missing_values(dtype) -> None:
    values = torch.tensor([[[4.0, 1.0], [2.0, 3.0]], [[2.0, 8.0], [6.0, 1.0]]], dtype=dtype, requires_grad=True)
    mask = torch.tensor([[[False, True], [False, False]], [[False, False], [False, False]]])
    result = minimum_confidence_error(values, mask)
    assert result.dtype == dtype
    assert result[0] == 1.0
    assert result[1].isnan()
    expected = torch.zeros_like(values)
    expected[0, 0, 1] = 1.0
    torch.testing.assert_close(torch.autograd.grad(result.sum(), values)[0], expected)
    empty = torch.empty(2, 0, 0, dtype=dtype, requires_grad=True)
    result = minimum_confidence_error(empty, torch.empty(2, 0, 0, dtype=torch.bool))
    assert result.shape == (2,) and torch.isnan(result).all()
    torch.testing.assert_close(torch.autograd.grad(result.sum(), empty)[0], torch.zeros_like(empty))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_minimum_error_only_shares_gradient_among_selected_ties(dtype) -> None:
    values = torch.tensor(
        [[torch.inf, torch.inf, torch.nan], [4.0, 4.0, 0.0], [-torch.inf, -torch.inf, 0.0], [1.0, 2.0, 3.0]],
        dtype=dtype,
        requires_grad=True,
    )
    mask = torch.tensor([[True, False, False], [True, True, False], [True, True, False], [False, False, False]])
    result = minimum_confidence_error(values, mask, dim=(-1,))
    expected = values.new_tensor([torch.inf, 4.0, -torch.inf, torch.nan])
    torch.testing.assert_close(result, expected, equal_nan=True)
    weights = values.new_tensor([[1.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.5, 0.0], [0.0, 0.0, 0.0]])
    torch.testing.assert_close(torch.autograd.grad(result.sum(), values)[0], weights)


def test_minimum_error_large_half_precision_infinite_tie() -> None:
    values = torch.full((70000,), torch.inf, dtype=torch.float16, requires_grad=True)
    mask = torch.ones_like(values, dtype=torch.bool)
    mask[-1] = False
    gradient = torch.autograd.grad(minimum_confidence_error(values, mask, dim=()), values)[0]
    expected = torch.full_like(values, 1.0 / 69999)
    expected[-1] = 0.0
    torch.testing.assert_close(gradient, expected, rtol=0, atol=0)


def test_minimum_error_uses_true_ragged_observation_counts() -> None:
    values = [torch.full((n, n), torch.inf, requires_grad=True) for n in (2, 3)]
    masks = [torch.eye(n, dtype=torch.bool) for n in (2, 3)]
    result = minimum_confidence_error(NestedTensor(values, ragged_dims=(0, 1)), NestedTensor(masks, ragged_dims=(0, 1)))
    torch.testing.assert_close(result, torch.full((2,), torch.inf))
    gradients = torch.autograd.grad(result.sum(), values)
    for gradient, mask in zip(gradients, masks, strict=True):
        torch.testing.assert_close(gradient, mask.to(gradient) / len(mask))


@pytest.mark.parametrize("batch_first", [True, False])
@pytest.mark.parametrize("inference", [True, False])
def test_minimum_error_allows_empty_samples_in_a_ragged_batch(batch_first: bool, inference: bool) -> None:
    values = [torch.empty(0, 0, requires_grad=True), torch.full((2, 2), torch.inf, requires_grad=True)]
    masks = [torch.empty(0, 0, dtype=torch.bool), torch.eye(2, dtype=torch.bool)]
    inputs = NestedTensor(values, batch_first=batch_first, ragged_dims=(0, 1))
    eligible = NestedTensor(masks, batch_first=batch_first, ragged_dims=(0, 1))
    with torch.inference_mode(inference):
        result = minimum_confidence_error(inputs, eligible, dim=(-2, -1) if batch_first else (0, -1))
    torch.testing.assert_close(result, torch.tensor([torch.nan, torch.inf]), equal_nan=True)
    if not inference:
        empty, observed = torch.autograd.grad(result.nansum(), values)
        assert empty.shape == (0, 0)
        torch.testing.assert_close(observed, torch.eye(2) / 2)


@pytest.mark.parametrize("batch_first", [True, False])
@pytest.mark.parametrize("compiled", [True, False])
def test_minimum_error_keeps_ragged_samples_when_reducing_one_axis(batch_first: bool, compiled: bool) -> None:
    values = [
        torch.empty(2, 0, requires_grad=True),
        torch.tensor([[torch.inf, torch.inf], [0.0, 1.0], [3.0, 4.0]], requires_grad=True),
    ]
    inputs = NestedTensor(values, batch_first=batch_first, ragged_dims=(0, 1))
    reduce = (
        torch.compile(minimum_confidence_error, fullgraph=True, backend="aot_eager")
        if compiled
        else minimum_confidence_error
    )
    result = reduce(inputs, torch.ones_like(inputs, dtype=torch.bool), dim=(-1,))
    assert isinstance(result, NestedTensor) and result.batch_first == batch_first
    empty, observed = result.unbind(int(not batch_first))
    torch.testing.assert_close(empty, torch.full((2,), torch.nan), equal_nan=True)
    torch.testing.assert_close(observed, torch.tensor([torch.inf, 0.0, 3.0]))
    empty_gradient, gradient = torch.autograd.grad(empty.nansum() + observed.sum(), values)
    assert empty_gradient.shape == (2, 0)
    torch.testing.assert_close(gradient, torch.tensor([[0.5, 0.5], [1.0, 0.0], [1.0, 0.0]]))


def test_minimum_error_vmap_and_forward_mode() -> None:
    values = torch.tensor([[torch.inf, torch.inf, torch.inf], [1.0, 4.0, 0.0], [torch.nan, 1.0, 2.0]])
    mask = torch.tensor([[True, False, True], [True, True, False], [False, False, False]])
    tangent = torch.tensor([[2.0, torch.nan, 6.0], [3.0, 5.0, 2.0], [0.0, 1.0, 0.0]])

    def reduce_rows(rows):
        return torch.vmap(lambda value, selected: minimum_confidence_error(value, selected, dim=(-1,)))(rows, mask)

    result, derivative = torch.func.jvp(reduce_rows, (values,), (tangent,))
    torch.testing.assert_close(result, values.new_tensor([torch.inf, 1.0, torch.nan]), equal_nan=True)
    torch.testing.assert_close(derivative, values.new_tensor([4.0, 3.0, 0.0]))


def test_resolved_probability_uses_canonical_positive_class() -> None:
    logits = torch.tensor([[0.0, torch.log(torch.tensor(3.0)).item()]], dtype=torch.float64)
    torch.testing.assert_close(resolved_probability_from_logits(logits), logits.new_tensor([0.75]))


def test_categorical_expectation_explicit_values_and_probability_vjp() -> None:
    probabilities = torch.tensor([[0.2, 0.8], [0.7, 0.3]], dtype=torch.float64, requires_grad=True)
    centers = torch.tensor([1.0, 4.0], dtype=torch.float64, requires_grad=True)
    mean = categorical_expectation(probabilities, centers)
    torch.testing.assert_close(mean, probabilities.new_tensor([3.4, 1.9]))
    probability_gradient, center_gradient = torch.autograd.grad(mean.sum(), (probabilities, centers))
    torch.testing.assert_close(probability_gradient, centers.expand(2, 2))
    torch.testing.assert_close(center_gradient, centers.new_tensor([0.9, 1.1]))


@pytest.mark.parametrize(("start", "end"), [(0.0, 1.0), (0.0, 32.0), (0.0, 100.0), (-8.0, 8.0)])
def test_categorical_mean_units_and_gradient(start: float, end: float) -> None:
    logits = torch.tensor([0.0, 1.0, -1.0], dtype=torch.float64, requires_grad=True)
    probability = torch.tensor([1.0, torch.e, 1.0 / torch.e], dtype=torch.float64)
    probability = probability / probability.sum()
    midpoints = torch.tensor(
        [start + (end - start) * fraction for fraction in (1 / 6, 1 / 2, 5 / 6)], dtype=torch.float64
    )
    expected = (probability * midpoints).sum()
    actual = categorical_mean(logits, start=start, end=end)
    gradient = torch.autograd.grad(actual, logits)[0]

    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(gradient, probability * (midpoints - expected))


def test_plddt_from_logits_equation() -> None:
    logits = torch.tensor([[0.0, 1.0, -1.0]])
    probability = logits.softmax(dim=-1)
    expected = (
        probability[..., 0] * (0.5 * 100.0 / 3.0)
        + probability[..., 1] * (1.5 * 100.0 / 3.0)
        + probability[..., 2] * (2.5 * 100.0 / 3.0)
    )

    torch.testing.assert_close(plddt_from_logits(logits), expected)


@pytest.mark.parametrize(("dtype", "bins", "index"), [(torch.bfloat16, 512, 257), (torch.float16, 4096, 2049)])
def test_categorical_mean_preserves_low_precision_midpoints(dtype, bins, index) -> None:
    logits = torch.full((bins,), -torch.inf, dtype=dtype)
    logits[index] = 0.0
    expected = logits.new_tensor((index + 0.5) / bins)
    torch.testing.assert_close(categorical_mean(logits), expected, atol=0, rtol=0)


def test_categorical_mean_empty_bin_axis_has_zero_gradients() -> None:
    logits = torch.empty(2, 0, dtype=torch.float64, requires_grad=True)
    result = categorical_mean(logits)
    assert result.shape == (2,) and result.isnan().all()
    torch.testing.assert_close(torch.autograd.grad(result.sum(), logits)[0], torch.zeros_like(logits))


def test_categorical_entropy_missing_categories_have_zero_terms_and_gradients() -> None:
    logits = torch.tensor([0.0, -torch.inf, math.log(3.0)], dtype=torch.float64, requires_grad=True)
    actual = categorical_entropy_from_logits(logits)
    probability = logits.new_tensor([0.25, 0.75])
    expected = -(probability * probability.log()).sum()
    expected_gradient = logits.new_zeros(3)
    expected_gradient[[0, 2]] = -probability * (probability.log() + expected)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, logits)[0], expected_gradient)


@pytest.mark.parametrize("num_bins", [0, 3])
def test_categorical_entropy_absent_support_is_undefined_with_zero_gradients(num_bins) -> None:
    logits = torch.full((2, num_bins), -torch.inf, dtype=torch.float64, requires_grad=True)
    actual = categorical_entropy_from_logits(logits)
    assert actual.shape == (2,) and torch.isnan(actual).all()
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), logits)[0], torch.zeros_like(logits))


@pytest.mark.parametrize("invalid", [torch.nan, torch.inf])
def test_categorical_entropy_does_not_repair_invalid_selected_logits(invalid) -> None:
    logits = torch.tensor([0.0, invalid, -torch.inf], dtype=torch.float64)
    assert torch.isnan(categorical_entropy_from_logits(logits))
