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

r"""Confidence expectations and reductions over categorical logits."""

from __future__ import annotations

import torch
from danling.tensors import NestedTensor
from torch import Tensor

from ...functions.reduction import packed_reduction
from ..distances import strict_contacts


def confidence_bin_centers(
    tensor: Tensor,
    minimum: float,
    maximum: float,
    num_bins: int,
) -> Tensor:
    r"""Return the evenly spaced confidence-bin centers."""
    width = (maximum - minimum) / num_bins
    return (
        torch.linspace(
            minimum,
            maximum - width,
            num_bins,
            device=tensor.device,
            dtype=tensor.dtype,
        )
        + 0.5 * width
    )


def categorical_expectation(probabilities: Tensor, bin_values: Tensor) -> Tensor:
    r"""
    Return the probability-weighted bin values, reducing the final bin axis.

    ``bin_values`` broadcasts against ``probabilities``. Inputs retain ordinary
    PyTorch dtype promotion; callers prepare values in the metric's units.
    """
    return (probabilities * bin_values).sum(dim=-1)


def categorical_mean(logits: Tensor, *, start: float = 0.0, end: float = 1.0) -> Tensor:
    r"""
    Return the softmax expectation over uniform bin midpoints in ``[start, end]``.

    Args:
        logits: Categorical logits with shape ``(..., num_bins)``.
        start: Lower edge of the first bin, in the caller's units.
        end: Upper edge of the last bin, in the caller's units.

    Returns:
        Expected values with shape ``(...)``, in the logits' dtype. An empty
        bin axis reports NaN with zero input gradients.

    Examples:
        >>> import torch
        >>> from ofoldx.metrics.confidence import categorical_mean
        >>> categorical_mean(torch.zeros(4), start=0.0, end=100.0).item()
        50.0
    """
    _check_logits(logits)
    probabilities = logits.softmax(dim=-1, dtype=confidence_accumulation_dtype(logits.dtype))
    return _categorical_mean_from_probabilities(probabilities, start=start, end=end).to(logits.dtype)


def categorical_entropy_from_logits(logits: Tensor) -> Tensor:
    r"""
    Return categorical entropy in nat over the final logit axis.

    Normalize in log space. Negative-infinity logits denote missing categories,
    whose zero-probability terms and gradients are zero. Empty categories or an
    all-missing support report NaN with zero input gradients. NaN and positive
    infinity remain invalid logits; dtype and device follow ordinary PyTorch.
    """
    _check_logits(logits)
    missing = logits == -torch.inf
    present = (~missing).any(dim=-1, keepdim=True)
    # An absent support has no log-normalizer. Its zero-gradient identity is
    # evaluated on zeros before selecting the undefined entropy below.
    normalized_logits = torch.where(present, logits, torch.zeros_like(logits))
    log_probabilities = normalized_logits.log_softmax(dim=-1, dtype=confidence_accumulation_dtype(logits.dtype))
    probabilities = log_probabilities.exp().masked_fill(missing, 0.0)
    log_probabilities = log_probabilities.masked_fill(missing | (log_probabilities == -torch.inf), 0.0)
    entropy = -(probabilities * log_probabilities).sum(dim=-1).to(logits.dtype)
    return torch.where(present.squeeze(-1), entropy, entropy.new_full((), float("nan")))


def plddt_from_logits(logits: Tensor) -> Tensor:
    r"""
    Return expected pLDDT on the 0--100 scale from confidence-bin logits.

    Examples:
        >>> import torch
        >>> from ofoldx.metrics.confidence import plddt_from_logits
        >>> round(plddt_from_logits(torch.zeros((2, 50))).mean().item(), 2)
        50.0
    """
    return categorical_mean(logits, end=100.0)


def categorical_probability_below(logits: Tensor, bin_values: Tensor, cutoff: float) -> Tensor:
    r"""
    Return categorical probability for bin values strictly below ``cutoff``.

    Bin values broadcast against the final categorical axis. The caller owns
    their scientific units and the definition of the distance bins.

    Examples:
        >>> import torch
        >>> from ofoldx.metrics.confidence import categorical_probability_below
        >>> categorical_probability_below(torch.zeros(4), torch.tensor([1.0, 3.0, 5.0, 7.0]), 4.0).item()
        0.5
    """
    _check_logits(logits)
    return (logits.softmax(dim=-1) * strict_contacts(bin_values, cutoff)).sum(dim=-1)


def confidence_contact_probability(
    distogram_logits: Tensor,
    *,
    minimum: float = 2.3125,
    maximum: float = 21.6875,
    threshold: float = 8.0,
) -> Tensor:
    r"""Decode the probability of distance below a threshold from distogram logits."""
    centers = confidence_bin_centers(distogram_logits, minimum, maximum, distogram_logits.shape[-1])
    return categorical_probability_below(distogram_logits, centers, threshold)


def resolved_probability_from_logits(logits: Tensor) -> Tensor:
    r"""Return resolved probability from canonical ``[unresolved, resolved]`` logits."""
    _check_logits(logits)
    if logits.shape[-1] != 2:
        raise ValueError("Resolved confidence requires two logits per observation")
    return logits.softmax(dim=-1)[..., 1]


def interface_confidence_weights(
    distances: Tensor,
    chain_index: Tensor,
    is_ligand: Tensor,
    valid: Tensor,
    *,
    ligand_weight: float = 2.0,
    interface_weight: float = 1.0,
    background_weight: float = 0.0,
    cutoff: float = 8.0,
) -> Tensor:
    r"""
    Weight confidence observations by valid inter-chain contact membership.

    Both endpoints must be valid before a pair can create an interface. Ligand
    observations take their own weight; nonligands use interface or background
    weight. Distances have trailing source/target axes, with metadata broadcasting
    over their shared observation axis. Output weights retain distance dtype.
    """
    if distances.ndim < 2:
        raise ValueError("Interface distances require source and target axes")
    chain_index = chain_index.to(device=distances.device)
    selected = valid.to(device=distances.device, dtype=torch.bool)
    ligand = is_ligand.to(device=distances.device, dtype=torch.bool)
    different_chain = chain_index.unsqueeze(-1) != chain_index.unsqueeze(-2)
    contacts = (
        strict_contacts(distances, cutoff) & different_chain & selected.unsqueeze(-1) & selected.unsqueeze(-2)
    ).any(dim=-1)
    weight = torch.where(contacts, distances.new_tensor(interface_weight), distances.new_tensor(background_weight))
    weight = torch.where(ligand, distances.new_tensor(ligand_weight), weight)
    return weight.masked_fill(~selected, 0.0)


def minimum_confidence_error(values: Tensor, mask: Tensor, *, dim: tuple[int, ...] = (-2, -1)) -> Tensor:
    r"""
    Return the smallest selected error, or NaN for an empty selection.

    Real floating-point values and a boolean observation mask broadcast to a
    common shape. The mask may be on the CPU. Gradients are shared equally
    among selected minima, including infinite ties. Excluded values and empty
    selections have zero input gradients.
    """
    if not values.is_floating_point():
        raise TypeError(f"Confidence errors require a real floating-point dtype, got {values.dtype}")
    values, selected = torch.broadcast_tensors(values, mask.to(device=values.device, dtype=torch.bool))
    rank = values.ndim
    if any(axis < -rank or axis >= rank for axis in dim):
        raise IndexError(f"Confidence reduction axis is out of range for {rank} dimensions")
    axes = tuple(axis % rank for axis in dim) if dim else tuple(range(rank))
    if len(set(axes)) != len(axes):
        raise ValueError("A confidence reduction axis appears more than once")
    if isinstance(values, NestedTensor) and isinstance(selected, NestedTensor):
        if selected.packed_dim_order != values.packed_dim_order:
            selected = selected.expand_as(values)
        return _nested_minimum(values, selected, axes)
    return _masked_minimum(values, selected, axes)


def confidence_accumulation_dtype(dtype: torch.dtype) -> torch.dtype:
    r"""Promote half-precision floating-point dtypes to ``float32`` for confidence reductions."""
    return torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype


def _check_logits(logits: Tensor) -> None:
    if not logits.is_floating_point():
        raise TypeError(f"Confidence logits require a real floating-point dtype, got {logits.dtype}")
    if logits.ndim == 0:
        raise ValueError("Confidence logits require a category axis")


def _categorical_mean_from_probabilities(probabilities: Tensor, *, start: float = 0.0, end: float = 1.0) -> Tensor:
    r"""Average uniform bin midpoints for an already normalized distribution."""
    bins = probabilities.shape[-1]
    if bins == 0:
        return probabilities.sum(dim=-1) + float("nan")
    dtype = confidence_accumulation_dtype(probabilities.dtype)
    centers = start + (torch.arange(bins, device=probabilities.device, dtype=dtype) + 0.5) * ((end - start) / bins)
    return categorical_expectation(probabilities.to(dtype), centers).to(probabilities.dtype)


def _selected_minimum(minimum: Tensor, count: Tensor, observations: Tensor | int) -> Tensor:
    # At +inf, the reduction splits the derivative over all observations,
    # including the mask sentinels. Restrict the split to selected entries.
    correction = observations / count.clamp_min(1)
    minimum = minimum * torch.where(minimum.isposinf(), correction, 1.0)
    return torch.where(count > 0, minimum, float("nan"))


def _packed_minimum(values: Tensor, selected: Tensor, lengths: Tensor) -> Tensor:
    dtype = confidence_accumulation_dtype(values.dtype)
    # Lengths are derived from the packed layout, so zero-length segments can
    # use the reduction identity without a data-dependent check or padding.
    minimum = torch.segment_reduce(
        values.to(dtype).masked_fill(~selected, torch.inf), "min", lengths=lengths, initial=torch.inf, unsafe=True
    )
    count = torch.segment_reduce(selected.to(dtype), "sum", lengths=lengths, unsafe=True)
    observations = lengths.to(dtype).reshape(lengths.shape[0], *([1] * (minimum.ndim - 1)))
    return _selected_minimum(minimum, count, observations).to(values.dtype)


def _masked_minimum(values: Tensor, selected: Tensor, dim: tuple[int, ...]) -> Tensor:
    scope = 1
    for axis in dim:
        scope *= values.shape[axis]
    if scope == 0:
        return values.sum(dim=dim) + float("nan")
    if not torch.compiler.is_compiling() and torch.is_inference_mode_enabled():
        minimum = values.masked_fill(~selected, torch.inf).amin(dim=dim)
        return torch.where(selected.any(dim=dim), minimum, float("nan"))
    dtype = confidence_accumulation_dtype(values.dtype)
    minimum = values.to(dtype).masked_fill(~selected, torch.inf).amin(dim=dim)
    count = selected.sum(dim=dim, dtype=dtype)
    observations = (
        torch.ones_like(values, dtype=torch.bool).sum(dim=dim, dtype=dtype)
        if isinstance(values, NestedTensor)
        else scope
    )
    return _selected_minimum(minimum, count, observations).to(values.dtype)


def _nested_minimum(values: NestedTensor, selected: NestedTensor, dim: tuple[int, ...]) -> Tensor:
    batch_axis = 0 if values.batch_first else min(1, values.ndim - 1)
    if batch_axis in dim:
        return _masked_minimum(values, selected, dim)

    sample_axes = tuple(axis - int(axis > batch_axis) for axis in dim)
    if len(sample_axes) == values.ndim - 1:
        lengths = values.element_sizes(device=values.device).prod(dim=1)
        return _packed_minimum(values.values().flatten(), selected.values().flatten(), lengths)
    if set(sample_axes) == set(values.ragged_dims):
        # Each sample is one segment. Keep its independent static axes,
        # including the prediction axis of a batch of pairwise errors.
        lengths = values.packed_offsets(device=values.device).diff()
        minima = _packed_minimum(values.values(), selected.values(), lengths)
        retained = values.packed_dim_order[len(sample_axes) :]
        order = [1 + retained.index(axis) for axis in sorted(retained)]
        order.insert(batch_axis, 0)
        return minima.permute(order)
    if sample_axes == (1,) and values.ragged_dims == values.packed_dim_order == (0, 1):
        # A packed segment per row preserves empty rows and their output
        # layout, without unbinding the batch or guarding on each row's size.
        lengths = values.ragged_level_offsets(-1, device=values.device).diff()
        minima = _packed_minimum(values.values(), selected.values(), lengths)
        return values.packed_with_lengths(minima, values.element_sizes()[:, 0])

    def minimum_by_row(groups: Tensor, lengths: Tensor) -> Tensor:
        order = groups.argsort()
        return _packed_minimum(values.values().flatten()[order], selected.values().flatten()[order], lengths)

    return packed_reduction(values, dim, minimum_by_row)
