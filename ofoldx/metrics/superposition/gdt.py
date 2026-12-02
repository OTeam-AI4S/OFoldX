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

r"""Global Distance Test Total Score (GDT-TS) over corresponding coordinates."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext

import torch
from torch import Tensor

from ...modules.backend import gdt_paths
from ...modules.geometry import rigid_alignment_transform
from .rigid import (
    MAX_ALIGNMENT_FIT_POINTS,
    alignment_windows,
    normalize_alignment_score,
    prepare_alignment_inputs,
    relative_trace,
    window_masks,
)

_GDT_CUTOFFS = (1, 2, 4, 8)
_GDT_EXHAUSTIVE_POSITIONS = 4_096
_GDT_ALL_WIDTHS_POSITIONS = 32
_GDT_MAX_WINDOWS = 1_000
_GDT_WINDOW_WIDTHS = (3, 4, 5, 6, 7, 9, 10, 12, 24, 48)
_GDT_MINIMAX_SUBSETS = 4
_GDT_MINIMAX_STEPS = 8
_GDT_LONG_SEED_POSITIONS = 24
_GDT_LONG_MINIMAX_SUBSETS = 16
_GDT_LONG_MINIMAX_STEPS = 32
_GDT_LONG_MINIMAX_WIDTHS = 4
_GDT_MINIMAX_POINTS = 32 * MAX_ALIGNMENT_FIT_POINTS
_RigidFit = tuple[Tensor, Tensor, Tensor]


@torch.no_grad()
def gdt_ts(
    predicted: Tensor, reference: Tensor, *, atom_mask: Tensor | None = None, orderings: Sequence[Tensor] = ()
) -> Tensor:
    r"""
    Estimate GDT-TS in ``[0, 1]`` from already corresponding atom coordinates.

    Inputs have shape ``[..., N, 3]`` and broadcast with the optional reference
    selection mask ``[..., N]``. Finite selected reference coordinates determine
    the denominator. A corresponding missing prediction contributes zero.
    Empty reference selections return ``NaN``.

    Each of the strict 1, 2, 4, and 8 angstrom thresholds keeps its best inlier
    count from a bounded search of windows, triplets, and rigid refinements.
    Each optional ordering is a permutation of the shared atom axis. Its window
    seeds contribute to the same per-threshold search without changing the
    correspondence or denominator. A paired atom can always be superposed exactly.
    The distance test runs in ``float64`` for ``float64`` inputs and ``float32``
    otherwise, excluding residuals indistinguishable from the cutoff at the
    working precision, and returns scores in the promoted coordinate dtype.

    OOps can accelerate ``float64`` seed refinement on supported CUDA devices.
    Ambiguous rotations and distances near a cutoff use the SVD search.

    Examples:
        >>> import torch
        >>> from ofoldx.metrics import gdt_ts
        >>> coords = torch.tensor([[0.0, 0.0, 0.0], [3.8, 0.0, 0.0], [0.0, 3.8, 0.0]])
        >>> gdt_ts(coords + 10.0, coords).item()
        1.0
    """
    predicted, reference, paired, observed, dtype = prepare_alignment_inputs(predicted, reference, atom_mask)
    atoms = paired.shape[-1]
    for order in orderings:
        if order.ndim != 1 or order.shape[0] != atoms or order.dtype != torch.long:
            raise ValueError("Each GDT ordering must be a torch.long vector of length N")
    length = observed.sum(dim=-1)
    if not atoms:
        return reference.new_full(length.shape, float("nan"), dtype=dtype)

    work_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    predicted, reference = predicted.to(work_dtype), reference.to(work_dtype)
    with (
        torch.cuda.device(reference.device) if reference.is_cuda else nullcontext(),
        torch.autocast(reference.device.type, enabled=False),
    ):
        device_orders = tuple(order.to(device=reference.device) for order in orderings)
        if device_orders:
            expected = torch.arange(atoms, device=reference.device)
            orders_valid = (torch.stack(device_orders).sort(dim=-1).values == expected).all()
            valid_orders, observed_counts = torch.stack((orders_valid, (length < atoms).any())).tolist()
            if not valid_orders:
                raise ValueError("Each GDT ordering must contain each atom index once")
        else:
            observed_counts = bool((length < atoms).any())
        best = _gdt_counts_for_order(reference, predicted, paired, observed, observed_counts)
        for order in device_orders:
            counts = _gdt_counts_for_order(
                reference.index_select(-2, order),
                predicted.index_select(-2, order),
                paired.index_select(-1, order),
                observed.index_select(-1, order),
                observed_counts,
            )
            best = torch.maximum(best, counts)
    return normalize_alignment_score(best.mean(dim=-1), length).to(dtype)


def _gdt_residuals(source: Tensor, target: Tensor, fit: _RigidFit) -> tuple[Tensor, Tensor]:
    r"""Return centered residuals and their roundoff allowance."""
    rotation, source_center, target_center = fit
    source_centered, target_centered = source - source_center, target - target_center
    residual = source_centered @ rotation.mT - target_centered
    scale = source_centered.abs().amax(dim=-1) + target_centered.abs().amax(dim=-1)
    return residual, (32 * torch.finfo(residual.dtype).eps) * scale


def _gdt_distances(source: Tensor, target: Tensor, fit: _RigidFit) -> Tensor:
    r"""Measure centered residuals with a roundoff allowance for strict cutoffs."""
    residual, allowance = _gdt_residuals(source, target, fit)
    return torch.linalg.vector_norm(residual, dim=-1) + allowance


def _gdt_refine_paths(
    source: Tensor, target: Tensor, paired: Tensor, weights: Tensor, cutoff: Tensor, iterations: int
) -> Tensor:
    r"""Iteratively refit the strictly supported inliers of each seed."""
    best = source.new_zeros(())
    for _ in range(iterations):
        fit = rigid_alignment_transform(source=source, target=target, weight=weights.to(source.dtype), svd_driver=None)
        inliers = paired & (_gdt_distances(source, target, fit) < cutoff)
        populations = inliers.sum(dim=-1)
        best = torch.maximum(best, populations.to(best.dtype))
        # A minimal Kabsch refinement needs at least three points.
        updated = torch.where(populations[..., None] >= 3, inliers, weights)
        if torch.equal(updated, weights):
            break
        weights = updated
    return best


def _gdt_inlier_counts(
    reference: Tensor, predicted: Tensor, paired: Tensor, count: int, *, width: int = 7, iterations: int = 100
) -> Tensor:
    available = paired.sum(dim=-1, keepdim=True)
    window_width = torch.where(available >= width, width, 3)
    source, target = predicted[..., None, None, :, :], reference[..., None, None, :, :]
    cutoff = reference.new_tensor(_GDT_CUTOFFS).reshape(4, 1, 1)
    best = reference.new_zeros((*paired.shape[:-1], 4))
    domain = paired[..., None, None, :]
    for seeds in alignment_windows(paired, window_width, count, groups=4, evenly_spaced=True):
        counts = _gdt_refine_paths(source, target, domain, seeds.unsqueeze(-3), cutoff, iterations)
        best = torch.maximum(best, counts.amax(dim=-1))
    return best


def _gdt_pair_counts(reference: Tensor, predicted: Tensor, paired: Tensor) -> Tensor:
    r"""A two-point fit divides the difference in segment lengths equally."""
    first, second = torch.triu_indices(paired.shape[-1], paired.shape[-1], offset=1, device=paired.device)
    native = torch.linalg.vector_norm(reference[..., first, :] - reference[..., second, :], dim=-1)
    model = torch.linalg.vector_norm(predicted[..., first, :] - predicted[..., second, :], dim=-1)
    error = (model - native).abs() + (8 * torch.finfo(model.dtype).eps) * (model + native)
    valid = paired[..., first] & paired[..., second]
    diameter = 2 * reference.new_tensor(_GDT_CUTOFFS).unsqueeze(-1)
    return 2 * ((error.unsqueeze(-2) < diameter) & valid.unsqueeze(-2)).any(dim=-1).to(reference)


def _gdt_triplet_counts(
    reference: Tensor, predicted: Tensor, paired: Tensor, incumbent: Tensor | None = None
) -> Tensor:
    r"""Test short-trace triplets or uniformly spaced seed positions for longer traces."""
    if paired.shape[-1] <= _GDT_ALL_WIDTHS_POSITIONS:
        indices = torch.combinations(torch.arange(paired.shape[-1], device=paired.device), r=3)
        eligible = paired[..., indices].all(dim=-1)
        indices = indices.expand(*paired.shape[:-1], *indices.shape)
        best = _gdt_score_triplets(reference, predicted, paired, indices, eligible, recenter=True)
        if incumbent is not None:
            best = torch.maximum(best, incumbent)
        return _gdt_minimax_counts(reference, predicted, paired, indices, eligible, best)

    indices, eligible = _gdt_stride_triplets(paired)
    return _gdt_score_triplets(reference, predicted, paired, indices, eligible)


def _gdt_stride_triplets(paired: Tensor) -> tuple[Tensor, Tensor]:
    r"""Select triplets at four strides along the paired positions."""
    atoms = paired.shape[-1]
    positions = torch.arange(atoms, device=paired.device)
    order = torch.argsort(torch.where(paired, positions, positions + atoms), dim=-1)
    strides = positions.new_tensor([stride for stride in (1, 2, 4, 8) if 2 * stride < atoms])
    widths = 2 * strides + 1
    available = paired.sum(dim=-1, keepdim=True)
    last = (available - widths).clamp_min(0).unsqueeze(-1)
    starts = (last * positions[:8] // last.clamp(1, 7)).minimum(last)
    offsets = strides[:, None] * positions[:3]
    seeds = (starts[..., None] + offsets[:, None, :]).flatten(-3, -2)
    indices = order.unsqueeze(-2).take_along_dim(seeds, dim=-1)
    eligible = (available >= widths).unsqueeze(-1).expand_as(starts).flatten(-2)
    return indices, eligible


def _gdt_long_minimax(reference: Tensor, predicted: Tensor, paired: Tensor, best: Tensor) -> Tensor:
    r"""Refine longer traces from triplets in a fixed set of paired positions."""
    indices, eligible = _gdt_stride_triplets(paired)
    positions = torch.arange(paired.shape[-1], device=paired.device)
    ordered = torch.argsort(torch.where(paired, positions, positions + len(positions)), dim=-1)
    count = paired.sum(dim=-1, keepdim=True)
    ranks = torch.arange(_GDT_LONG_SEED_POSITIONS, device=paired.device)
    sample = ordered.gather(-1, ranks * (count - 1) // (_GDT_LONG_SEED_POSITIONS - 1))
    triplets = torch.combinations(ranks, r=3)
    seeds = sample[..., triplets]
    return _gdt_minimax_counts(
        reference,
        predicted,
        paired,
        torch.cat((seeds, indices), dim=-2),
        torch.cat((torch.ones_like(seeds[..., 0], dtype=torch.bool), eligible), dim=-1),
        best,
        long=True,
    )


def _gdt_triplet_residuals(
    reference: Tensor, predicted: Tensor, index: Tensor, weight: Tensor
) -> tuple[Tensor, Tensor]:
    r"""Measure all paired residuals under the seed triplets' rigid fits."""
    source = predicted.unsqueeze(-3).take_along_dim(index[..., None], dim=-2)
    target = reference.unsqueeze(-3).take_along_dim(index[..., None], dim=-2)
    transform = rigid_alignment_transform(source=source, target=target, weight=weight, svd_driver=None)
    return _gdt_residuals(predicted.unsqueeze(-3), reference.unsqueeze(-3), transform)


def _gdt_score_triplets(
    reference: Tensor, predicted: Tensor, paired: Tensor, indices: Tensor, eligible: Tensor, *, recenter: bool = False
) -> Tensor:
    r"""Score the original rigid triplet fits and optional recenterings."""
    cutoff = reference.new_tensor(_GDT_CUTOFFS).reshape(4, 1, 1)
    weight = reference.new_ones(3)
    best = reference.new_zeros((*paired.shape[:-1], 4))
    centers = min(8, paired.shape[-1]) if recenter else 1
    chunk = max(1, MAX_ALIGNMENT_FIT_POINTS // (paired.numel() * centers))
    for index, valid in zip(indices.split(chunk, dim=-2), eligible.split(chunk, dim=-1), strict=True):
        residual, allowance = _gdt_triplet_residuals(reference, predicted, index, weight)
        distances = torch.linalg.vector_norm(residual, dim=-1) + allowance
        domain = paired[..., None, None, :] & valid[..., None, :, None]
        inliers = (distances.unsqueeze(-3) < cutoff) & domain
        best = torch.maximum(best, inliers.sum(dim=-1).amax(dim=-1).to(best))
        if recenter:
            shifted = _gdt_recenter_distances(residual, distances, allowance, paired[..., None, :], centers)
            inliers = (shifted.unsqueeze(-4) < cutoff.unsqueeze(-1)) & domain.unsqueeze(-2)
            best = torch.maximum(best, inliers.sum(dim=-1).amax(dim=(-2, -1)).to(best))
    return best


def _gdt_recenter_distances(
    residual: Tensor, distances: Tensor, allowance: Tensor, paired: Tensor, centers: int
) -> Tensor:
    r"""Center the diameter of each nearest subset to reduce its largest residual."""
    nearest = distances.masked_fill(~paired, torch.inf).argsort(dim=-1, stable=True)[..., :centers]
    offsets = residual.take_along_dim(nearest[..., None], dim=-2)
    first, second = torch.triu_indices(centers, centers, offset=1, device=residual.device)
    span = (offsets[..., first, :] - offsets[..., second, :]).square().sum(dim=-1)
    width = torch.arange(2, centers + 1, device=residual.device)
    present = paired.expand_as(distances).gather(-1, nearest)
    present_pairs = present[..., first] & present[..., second]
    allowed = (second < width[:, None]) & present_pairs.unsqueeze(-2)
    diameter = span.unsqueeze(-2).masked_fill(~allowed, -torch.inf).argmax(dim=-1)
    shift = 0.5 * (offsets[..., first, :] + offsets[..., second, :])
    shift = shift.take_along_dim(diameter[..., None], dim=-2)
    residual = residual.unsqueeze(-3) - shift.unsqueeze(-2)
    shift_error = (8 * torch.finfo(residual.dtype).eps) * shift.abs().amax(dim=-1, keepdim=True)
    return torch.linalg.vector_norm(residual, dim=-1) + allowance.unsqueeze(-2) + shift_error


def _gdt_rank_subsets(codes: Tensor, radii: Tensor, budget: int) -> tuple[Tensor, Tensor]:
    r"""Keep the closest distinct inlier sets, with deterministic ties."""
    order = radii.argsort(dim=-1, stable=True)
    for word in reversed(codes.unbind(-1)):
        by_membership = word.gather(-1, order).argsort(dim=-1, stable=True)
        order = order.gather(-1, by_membership)
    membership = codes.take_along_dim(order[..., None], dim=-2)
    radii = radii.gather(-1, order)
    duplicate = (membership[..., 1:, :] == membership[..., :-1, :]).all(dim=-1)
    duplicate = torch.nn.functional.pad(duplicate, (1, 0))
    radii = radii.masked_fill(duplicate, torch.inf)
    best = radii.argsort(dim=-1, stable=True)[..., :budget]
    return membership.take_along_dim(best[..., None], dim=-2), radii.gather(-1, best)


def _gdt_minimax_counts(
    reference: Tensor,
    predicted: Tensor,
    paired: Tensor,
    indices: Tensor,
    eligible: Tensor,
    best: Tensor,
    *,
    long: bool = False,
) -> Tensor:
    r"""Try nearby inlier-set sizes using a bounded shortlist of seed fits."""
    widths = _GDT_LONG_MINIMAX_WIDTHS if long else 1
    budget = _GDT_LONG_MINIMAX_SUBSETS if long else _GDT_MINIMAX_SUBSETS
    steps = _GDT_LONG_MINIMAX_STEPS if long else _GDT_MINIMAX_STEPS
    increments = torch.arange(1, widths + 1, device=paired.device)
    size = (best.to(torch.int64)[..., None] + increments).flatten(-2)
    active = (size >= 3) & (size <= paired.sum(dim=-1, keepdim=True))
    if not bool(active.any()):
        return best

    atoms = paired.shape[-1]
    positions = torch.arange(atoms, device=paired.device)
    words = positions // 63
    bits = 1 << (positions % 63)
    n_words = (atoms + 62) // 63
    counts = size.clamp_max(atoms)
    prefix = positions < counts.unsqueeze(-1)
    shape = (*size.shape, 0)
    codes = torch.empty((*shape, n_words), dtype=torch.int64, device=paired.device)
    radii = reference.new_empty(shape)
    weight = reference.new_ones(3)
    chunk = max(1, _GDT_MINIMAX_POINTS // (paired.numel() * size.shape[-1]))
    cutoffs = reference.new_tensor(_GDT_CUTOFFS)
    for index, valid in zip(indices.split(chunk, dim=-2), eligible.split(chunk, dim=-1), strict=True):
        residual, allowance = _gdt_triplet_residuals(reference, predicted, index, weight)
        distances = torch.linalg.vector_norm(residual, dim=-1) + allowance
        ordered, order = distances.masked_fill(~paired.unsqueeze(-2), torch.inf).sort(dim=-1, stable=True)
        kth = ordered.unsqueeze(-3).take_along_dim((counts - 1)[..., None, None], dim=-1).squeeze(-1)
        kth = kth.masked_fill(~(active.unsqueeze(-1) & valid.unsqueeze(-2)), torch.inf)
        membership = bits[order].unsqueeze(-3) * prefix.unsqueeze(-2)
        if n_words == 1:
            members = membership.sum(dim=-1, keepdim=True)
        else:
            member_words = words[order].unsqueeze(-3).expand_as(membership)
            members = membership.new_zeros((*membership.shape[:-1], n_words)).scatter_add_(-1, member_words, membership)
        codes, radii = _gdt_rank_subsets(torch.cat((codes, members), dim=-2), torch.cat((radii, kth), dim=-1), budget)
        if long:
            inliers = (distances.unsqueeze(-3) < cutoffs[:, None, None]) & paired[..., None, None, :]
            inliers &= valid.unsqueeze(-2).unsqueeze(-1)
            best = torch.maximum(best, inliers.sum(dim=-1).amax(dim=-1).to(best))

    rows, groups, slots = radii.isfinite().nonzero(as_tuple=True)
    if not rows.numel():
        return best
    selected = codes[rows, groups, slots]
    thresholds = groups // widths
    flat_best = best.flatten()
    cutoff = cutoffs[thresholds, None]
    evaluated = (
        torch.arange(len(_GDT_CUTOFFS), device=rows.device).expand(len(rows), -1) if long else thresholds[:, None]
    )
    paths = rows[:, None] * len(_GDT_CUTOFFS) + evaluated
    chunk = max(1, MAX_ALIGNMENT_FIT_POINTS // atoms)
    for row, path, membership, threshold, scored in zip(
        rows.split(chunk),
        paths.split(chunk),
        selected.split(chunk),
        cutoff.split(chunk),
        cutoffs[evaluated].split(chunk),
        strict=True,
    ):
        fit_mask = (membership[..., words] & bits) != 0
        found = _gdt_refine_minimax(
            predicted[row],
            reference[row],
            paired[row],
            fit_mask,
            threshold,
            scored,
            steps=steps,
        )
        flat_best.scatter_reduce_(0, path.flatten(), found.flatten(), reduce="amax")
    return flat_best.reshape_as(best)


def _gdt_refine_minimax(
    source: Tensor,
    target: Tensor,
    paired: Tensor,
    selected: Tensor,
    cutoff: Tensor,
    scoring_cutoffs: Tensor,
    *,
    steps: int,
) -> Tensor:
    r"""Reweight rigid fits toward the largest squared errors in each selected set."""
    weights = torch.zeros_like(selected, dtype=source.dtype).masked_fill(~selected, -torch.inf)
    best = torch.zeros_like(scoring_cutoffs)
    for _ in range(steps):
        fit = rigid_alignment_transform(source=source, target=target, weight=weights.exp(), svd_driver=None)
        distance = _gdt_distances(source, target, fit)
        inliers = (distance.unsqueeze(-2) < scoring_cutoffs.unsqueeze(-1)) & paired.unsqueeze(-2)
        best = torch.maximum(best, inliers.sum(dim=-1).to(best))
        squared = distance.square().masked_fill(~selected, 0)
        outer = squared.amax(dim=-1, keepdim=True)
        # Update the dual weights by favoring large residuals, with a dimensionless step.
        weights = weights + (squared - outer) / torch.maximum(outer, cutoff.square())
        weights = weights - weights.amax(dim=-1, keepdim=True)
    return best


def _gdt_recheck_paths(
    reference: Tensor, predicted: Tensor, paired: Tensor, best: Tensor, uncertain: Tensor, width: int, iterations: int
) -> None:
    atoms, count = paired.shape[-1], uncertain.shape[-1]
    available = paired.sum(dim=-1)
    # An uncertain path cannot improve a threshold that already includes every pair.
    candidates = (uncertain & (best < available.unsqueeze(-1)).unsqueeze(-1)).reshape(-1, 4, count)
    paths = candidates.nonzero()
    if not paths.numel():
        return

    cutoff = reference.new_tensor(_GDT_CUTOFFS)
    reference, predicted = reference.reshape(-1, atoms, 3), predicted.reshape(-1, atoms, 3)
    paired, best = paired.reshape(-1, atoms), best.view(-1)
    for chunk in paths.split(max(1, MAX_ALIGNMENT_FIT_POINTS // atoms)):
        rows, thresholds, seeds = chunk.unbind(-1)
        last = (available.reshape(-1)[rows, None] - width).clamp_min(0)
        valid = paired[rows]
        positions = valid.cumsum(dim=-1) - 1
        weights = window_masks(valid, positions, last, seeds[:, None], width, count, evenly_spaced=True).squeeze(-2)
        counts = _gdt_refine_paths(
            predicted[rows], reference[rows], valid, weights, cutoff[thresholds, None], iterations
        )
        best.scatter_reduce_(0, rows * 4 + thresholds, counts, reduce="amax")


def _oops_gdt_inlier_counts(
    reference: Tensor, predicted: Tensor, paired: Tensor, count: int, *, width: int = 7, iterations: int = 100
) -> Tensor | None:
    atoms = paired.shape[-1]
    if not reference.is_cuda or reference.dtype != torch.float64 or atoms < width or not paired.numel():
        return None
    result = gdt_paths(predicted, reference, paired, count, width=width, iterations=iterations)
    if result is None:
        return None
    paths, uncertain = result
    best = paths.masked_fill_(uncertain, 0).amax(dim=-1).to(reference)
    _gdt_recheck_paths(reference, predicted, paired, best, uncertain, width, iterations)
    return best


def _gdt_window_counts(
    reference: Tensor, predicted: Tensor, paired: Tensor, width: int, iterations: int, *, minimum: int = 1
) -> Tensor:
    atoms = paired.shape[-1]
    count = max(minimum, atoms - width + 1)
    if atoms > _GDT_EXHAUSTIVE_POSITIONS:
        count = min(count, _GDT_MAX_WINDOWS)
    best = _oops_gdt_inlier_counts(reference, predicted, paired, count, width=width, iterations=iterations)
    if best is None:
        best = _gdt_inlier_counts(reference, predicted, paired, count, width=width, iterations=iterations)
    return best


def _gdt_short_pairs(reference: Tensor, predicted: Tensor, paired: Tensor, width: int) -> tuple[Tensor, Tensor, Tensor]:
    r"""Keep the paired positions in order and omit excess unpaired positions."""
    atoms = paired.shape[-1]
    if atoms <= width:
        return reference, predicted, paired
    positions = torch.where(paired, torch.arange(atoms, device=paired.device), atoms)
    indices = positions.topk(width, dim=-1, largest=False).indices
    return (
        reference.take_along_dim(indices[..., None], dim=-2),
        predicted.take_along_dim(indices[..., None], dim=-2),
        paired.gather(-1, indices),
    )


def _gdt_counts(reference: Tensor, predicted: Tensor, paired: Tensor) -> Tensor:
    available = paired.sum(dim=-1).reshape(-1)
    if not bool(available.any()):
        return reference.new_zeros((*paired.shape[:-1], 4))

    atoms = paired.shape[-1]
    reference_rows, predicted_rows = reference.reshape(-1, atoms, 3), predicted.reshape(-1, atoms, 3)
    pair_rows = paired.reshape(-1, atoms)
    initial_width = 7 if atoms >= 7 else 3
    best = _gdt_window_counts(reference, predicted, paired, initial_width, 100, minimum=max(1, min(4, atoms - 2)))
    if 2 <= atoms <= _GDT_ALL_WIDTHS_POSITIONS:
        best = torch.maximum(best, _gdt_pair_counts(reference, predicted, paired))
    elif atoms > _GDT_ALL_WIDTHS_POSITIONS:
        rows = ((available >= 2) & (available <= _GDT_ALL_WIDTHS_POSITIONS)).nonzero().flatten()
        if rows.numel():
            counts = _gdt_pair_counts(
                *_gdt_short_pairs(
                    reference_rows[rows], predicted_rows[rows], pair_rows[rows], _GDT_ALL_WIDTHS_POSITIONS
                )
            )
            flat_best = best.reshape(-1, 4)
            flat_best[rows] = torch.maximum(flat_best[rows], counts)
    if atoms > _GDT_ALL_WIDTHS_POSITIONS:
        best = torch.maximum(best, _gdt_triplet_counts(reference, predicted, paired))
    widths = range(3, atoms + 1) if atoms <= _GDT_ALL_WIDTHS_POSITIONS else _GDT_WINDOW_WIDTHS
    flat_best = best.reshape(-1, 4)
    for width in widths:
        if width == initial_width or width > atoms:
            continue
        rows = ((available >= width) & (flat_best < available.unsqueeze(-1)).any(dim=-1)).nonzero().flatten()
        if rows.numel():
            counts = _gdt_window_counts(
                reference_rows[rows],
                predicted_rows[rows],
                pair_rows[rows],
                width,
                16,
            )
            flat_best[rows] = torch.maximum(flat_best[rows], counts)
    short = (available >= 3) & (available <= _GDT_ALL_WIDTHS_POSITIONS)
    rows = (short & (flat_best < available.unsqueeze(-1)).any(dim=-1)).nonzero().flatten()
    if rows.numel():
        width = int(available[rows].max())
        counts = _gdt_triplet_counts(
            *_gdt_short_pairs(reference_rows[rows], predicted_rows[rows], pair_rows[rows], width),
            incumbent=flat_best[rows],
        )
        flat_best[rows] = torch.maximum(flat_best[rows], counts)
    long = available > _GDT_ALL_WIDTHS_POSITIONS
    rows = (long & (flat_best < available.unsqueeze(-1)).any(dim=-1)).nonzero().flatten()
    if rows.numel():
        width = int(available[rows].max())
        groups = len(_GDT_CUTOFFS) * _GDT_LONG_MINIMAX_WIDTHS
        chunk_size = max(1, MAX_ALIGNMENT_FIT_POINTS // (width * groups))
        for chunk in rows.split(chunk_size):
            chunk_width = int(available[chunk].max())
            counts = _gdt_long_minimax(
                *_gdt_short_pairs(reference_rows[chunk], predicted_rows[chunk], pair_rows[chunk], chunk_width),
                flat_best[chunk],
            )
            flat_best[chunk] = torch.maximum(flat_best[chunk], counts)
    return torch.maximum(flat_best.reshape_as(best), paired.any(dim=-1, keepdim=True).to(best))


def _gdt_observed_counts(reference: Tensor, predicted: Tensor, paired: Tensor, observed: Tensor) -> Tensor:
    atoms = paired.shape[-1]
    batch = paired.shape[:-1]
    observed = observed.expand_as(paired).reshape(-1, atoms)
    lengths = observed.sum(dim=-1)
    reference, predicted = reference.reshape(-1, atoms, 3), predicted.reshape(-1, atoms, 3)
    paired = paired.reshape(-1, atoms)
    best = reference.new_zeros((lengths.numel(), 4))
    for length in lengths.unique().tolist():
        if length == 0:
            continue
        rows = (lengths == length).nonzero().flatten()
        positions = (~observed[rows]).to(torch.int8).argsort(dim=-1, stable=True)[:, :length]
        best[rows] = _gdt_counts(
            reference[rows[:, None], positions], predicted[rows[:, None], positions], paired[rows[:, None], positions]
        )
    return best.reshape(*batch, 4)


def _gdt_counts_for_order(
    reference: Tensor, predicted: Tensor, paired: Tensor, observed: Tensor, observed_counts: bool
) -> Tensor:
    r"""Score the selected trace in one atom order."""
    # Use a shared paired index as the coordinate origin in each structure.
    reference = relative_trace(reference, paired).masked_fill(~paired[..., None], 0)
    predicted = relative_trace(predicted, paired).masked_fill(~paired[..., None], 0)
    if observed_counts:
        return _gdt_observed_counts(reference, predicted, paired, observed)
    return _gdt_counts(reference, predicted, paired)
