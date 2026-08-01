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

r"""Functional tensor helpers for modules."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from torch import Tensor

from .backend.mask import pair_mask_from_msa_mask, pair_mask_from_token_mask
from .backend.nested import nested_like
from .backend.reduction import (
    grouped_softmax,
    indexed_sum,
    indexed_weighted_mean,
    weighted_mean,
)

__all__ = [
    "banded_pair_mask",
    "coordinate_distogram",
    "gaussian_radial_basis",
    "grouped_softmax",
    "indexed_sum",
    "indexed_weighted_mean",
    "nested_like",
    "pair_mask_from_msa_mask",
    "pair_mask_from_token_mask",
    "pairwise_distance",
    "project_categories",
    "project_counts",
    "radial_basis",
    "weighted_mean",
]


def project_categories(values: Tensor, available: Tensor, *, num_classes: int) -> Tensor:
    r"""
    Select available categorical IDs before validating or converting them.

    The Boolean mask broadcasts to the existing value axes. Excluded payload
    has safe ID zero; this fill asserts no observed class. Available IDs must
    be finite exact integers in ``[0, num_classes)``. The result is int64.
    """
    if num_classes <= 0:
        raise ValueError("a categorical vocabulary must be nonempty")
    if available.dtype != torch.bool or available.device != values.device:
        raise TypeError("categorical availability must be Boolean on the value device")
    if values.is_complex():
        raise TypeError("categorical IDs must be real integers")
    try:
        shape = torch.broadcast_shapes(values.shape, available.shape)
    except RuntimeError as error:
        raise ValueError("categorical availability must match the value axes") from error
    if shape != values.shape:
        raise ValueError("categorical availability cannot introduce value axes")
    selected = torch.where(available, values, 0)
    indices = selected.long()
    ids = indices.values() if isinstance(indices, NestedTensor) else indices
    valid = ((ids >= 0) & (ids < num_classes)).all()
    if selected.is_floating_point():
        raw = selected.values() if isinstance(selected, NestedTensor) else selected
        valid = valid & torch.isfinite(raw).all() & (raw == raw.trunc()).all()
    if torch.compiler.is_compiling():
        torch._assert_async(valid, "available categorical IDs must be exact vocabulary indices")
    elif not bool(valid):
        raise ValueError("available categorical IDs must be exact vocabulary indices")
    return indices


def project_counts(values: Tensor, available: Tensor) -> Tensor:
    r"""
    Select raw nonnegative integer counts without narrowing their dtype.

    Float carriers must contain finite exact integers on available rows. This
    does not apply to transformed deletion features or continuous averages.
    """
    if available.dtype != torch.bool or available.device != values.device:
        raise TypeError("count availability must be Boolean on the value device")
    if values.is_complex():
        raise TypeError("counts must be real nonnegative integers")
    try:
        shape = torch.broadcast_shapes(values.shape, available.shape)
    except RuntimeError as error:
        raise ValueError("count availability must match the value axes") from error
    if shape != values.shape:
        raise ValueError("count availability cannot introduce value axes")
    selected = torch.where(available, values, 0)
    raw = selected.values() if isinstance(selected, NestedTensor) else selected
    valid = (raw >= 0).all()
    if raw.is_floating_point():
        valid = valid & torch.isfinite(raw).all() & (raw == raw.trunc()).all()
    if torch.compiler.is_compiling():
        torch._assert_async(valid, "available counts must be finite nonnegative integers")
    elif not bool(valid):
        raise ValueError("available counts must be finite nonnegative integers")
    return selected


def banded_pair_mask(axis: Tensor | NestedTensor, half_window: int) -> Tensor | NestedTensor:
    r"""
    Build a pair mask keeping positions within ``half_window`` of each other along one axis.

    A pair ``(i, j)`` is kept when ``abs(i - j) <= half_window``, where ``i`` and ``j`` count
    positions inside their own batch element. The diagonal is always kept, so a window of ``0``
    leaves every position attending only to itself. ``axis`` supplies the axis topology and its
    values are not read: for a dense tensor every row is a real position, and for a
    ``NestedTensor`` each element's own length bounds its band.

    Args:
        axis: `[..., N]` tensor, or a nested tensor with canonical ``(N_i,)`` elements, whose
            trailing axis is the banded one.
        half_window: Largest kept separation in positions; must not be negative.

    Returns:
        `[..., N, N]` boolean pair mask, nested when ``axis`` is nested.

    Raises:
        ValueError: If ``half_window`` is negative, or a nested ``axis`` is not canonically packed.
    """
    if half_window < 0:
        raise ValueError(f"half_window must not be negative, got {half_window}")

    if isinstance(axis, NestedTensor):
        if not axis.batch_first or axis.dim() != 2 or axis.ragged_dims != (0,) or axis.packed_dim_order != (0,):
            raise ValueError("nested axis elements must use explicit canonical (N_i,) packing")
        cpu_offsets = axis.packed_offsets(dtype=torch.int64)
        lengths = cpu_offsets[1:] - cpu_offsets[:-1]
        device = axis.values().device
        pair_values = _packed_banded_mask(
            axis.packed_offsets(device=device, dtype=torch.int64),
            half_window,
        )
        return axis.packed_with_square_lengths(pair_values, lengths)

    positions = torch.arange(axis.shape[-1], device=axis.device)
    mask = (positions[:, None] - positions[None, :]).abs() <= half_window
    return mask.expand(*axis.shape[:-1], *mask.shape)


def pairwise_distance(coordinates: Tensor, other: Tensor | None = None) -> Tensor:
    r"""
    Return Euclidean distances over dense coordinate axes ``[..., N, D]``.

    The output is ``[..., N, M]``; omitted ``other`` compares the same axis.
    Float32/float64 use native ``cdist`` on coordinate differences, avoiding
    cancellation between squared terms under a common translation. Lower
    precision uses native vector norms without coordinate conversion.
    Coincident points have the ordinary norm zero subgradient.
    """
    if other is None:
        other = coordinates
    if coordinates.dtype in (torch.float16, torch.bfloat16):
        return torch.linalg.vector_norm(coordinates.unsqueeze(-2) - other.unsqueeze(-3), dim=-1)
    return torch.cdist(coordinates, other, compute_mode="donot_use_mm_for_euclid_dist")


def coordinate_distogram(
    positions: Tensor,
    *,
    min_distance: float,
    max_distance: float,
    num_bins: int,
) -> Tensor:
    r"""
    Encode pairwise coordinate distances in strict-open distance intervals.

    Lower edges are ``num_bins`` evenly spaced distances from ``min_distance`` to
    ``max_distance``, inclusive. Each upper edge is the next lower edge, except
    the last squared upper edge, which is ``1e8``. Distances equal to an edge or
    containing NaN belong to no interval.

    Args:
        positions: Coordinates ``[..., N, 3]``, in Angstrom.
        min_distance: First distance-bin lower edge, in Angstrom.
        max_distance: Last distance-bin lower edge, in Angstrom.
        num_bins: Number of distance intervals.

    Returns:
        Binary features ``[..., N, N, num_bins]`` in ``positions``' dtype and device.
    """
    work = positions.float() if positions.dtype in (torch.float16, torch.bfloat16) else positions
    squared_distances = (work.unsqueeze(-2) - work.unsqueeze(-3)).square().sum(dim=-1, keepdim=True)
    lower = torch.linspace(
        min_distance,
        max_distance,
        num_bins,
        device=positions.device,
        dtype=work.dtype,
    ).square()
    upper = torch.cat((lower[1:], lower.new_tensor([1e8])))
    return ((squared_distances > lower) & (squared_distances < upper)).to(dtype=positions.dtype)


def gaussian_radial_basis(distances: Tensor, centers: Tensor, width: float | Tensor) -> Tensor:
    r"""
    Expand scalar distances as ``exp(-((distance - center) / width)**2)``.

    Centers occupy the output feature axis; width broadcasts with that axis.
    Coordinates, centers and width retain ordinary PyTorch dtype promotion.
    """
    return torch.exp(-(((distances.unsqueeze(-1) - centers) / width) ** 2))


def radial_basis(
    distances: Tensor,
    num_bins: int = 16,
    lower_bound: float = 2.0,
    upper_bound: float = 22.0,
    *,
    width: float | None = None,
) -> Tensor:
    r"""
    Expand distances over evenly spaced Gaussian radial-basis centers.

    Centers are ``num_bins`` points spanning ``[lower_bound, upper_bound]`` inclusive, and the shared
    default width is ``(upper_bound - lower_bound) / num_bins``. This is the range divided by
    the bin count, not the spacing between centers. An explicit ``width`` selects another
    Gaussian scale without changing the centers.

    Args:
        distances: Distances of any shape `[...]`, in Angstrom.
        num_bins: Number of radial-basis centers.
        lower_bound: First center, in Angstrom.
        upper_bound: Last center, in Angstrom.
        width: Gaussian width, in Angstrom. ``None`` uses the range divided by the bin count.

    Returns:
        Radial-basis features `[..., num_bins]`.

    Examples:
        >>> import torch
        >>> from ofoldx.modules.functional import radial_basis
        >>> radial_basis(torch.tensor([2.0]), num_bins=4, lower_bound=2.0, upper_bound=10.0).shape
        torch.Size([1, 4])
        >>> float(radial_basis(torch.tensor([2.0]), num_bins=4, lower_bound=2.0, upper_bound=10.0)[0, 0])
        1.0
    """
    centers = torch.linspace(
        lower_bound,
        upper_bound,
        num_bins,
        device=distances.device,
        dtype=distances.dtype,
    )
    if width is None:
        width = (upper_bound - lower_bound) / num_bins
    return gaussian_radial_basis(distances, centers, width)


@torch.library.custom_op("ofoldx::_packed_banded_mask", mutates_args=())
def _packed_banded_mask(offsets: Tensor, half_window: int) -> Tensor:
    r"""Build packed square band values from device row splits."""
    lengths = offsets[1:] - offsets[:-1]
    batch_indices = torch.arange(lengths.shape[0], device=offsets.device, dtype=torch.long)
    pair_lengths = lengths.square()
    pair_batch_indices = torch.repeat_interleave(batch_indices, pair_lengths)
    pair_offsets = F.pad(pair_lengths.cumsum(0), (1, 0))
    positions = torch.arange(pair_batch_indices.shape[0], device=offsets.device, dtype=torch.long)
    local_positions = positions - pair_offsets.index_select(0, pair_batch_indices)
    pair_token_counts = lengths.index_select(0, pair_batch_indices)
    rows = torch.div(local_positions, pair_token_counts, rounding_mode="floor")
    columns = torch.remainder(local_positions, pair_token_counts)
    return (rows - columns).abs() <= half_window


@torch.library.register_fake(_packed_banded_mask)
def _packed_banded_mask_fake(offsets: Tensor, half_window: int) -> Tensor:
    del half_window
    output_size = torch.library.get_ctx().new_dynamic_size(min=0)
    return offsets.new_empty((output_size,), dtype=torch.bool)
