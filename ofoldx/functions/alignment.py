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

r"""Backend-dispatched structural alignment and superposition search operators."""

from __future__ import annotations

from collections.abc import Iterator
from math import isfinite, prod
from typing import NamedTuple, cast

import torch
from torch import Tensor

from .backend.oops import OOpsUnsupportedError, oops_kernel
from .backend.resolve import resolve_tensor_backend
from .geometry import pairwise_distance, rigid_alignment_transform, weighted_rigid_align

_oops_inter_residue_lddt_counts = oops_kernel("inter_residue_lddt_counts")
_oops_gdt_paths = oops_kernel("gdt_paths")
_oops_affine_gap_alignment = oops_kernel("affine_gap_alignment")
_oops_tm_fit_weights = oops_kernel("tm_fit_weights")
_oops_tm_search = oops_kernel("tm_search")

SUPPORTED_BACKENDS = ("oops", "eager")
MAX_ALIGNMENT_FIT_POINTS = 262_144
MAX_DISTANCE_PAIRS = 1_000_000
LDDT_THRESHOLDS = (0.5, 1.0, 2.0, 4.0)
GDT_CUTOFFS = (1, 2, 4, 8)
_RigidFit = tuple[Tensor, Tensor, Tensor]


class RigidFitMoments(NamedTuple):
    r"""Precomputed centered coordinates and pairwise products for fast fragment SVD fits."""

    predicted: Tensor
    reference: Tensor
    points: Tensor
    extent_squared: Tensor
    large_coordinates: Tensor

    @classmethod
    def from_coordinates(cls, predicted: Tensor, reference: Tensor, paired: Tensor) -> RigidFitMoments:
        r"""Prepare pairwise products once for these finite ``float64`` traces."""
        unpaired = ~paired.unsqueeze(-1)
        count = paired.sum(dim=-1, keepdim=True).clamp_min(1).unsqueeze(-1)
        predicted = predicted.masked_fill(unpaired, 0)
        reference = reference.masked_fill(unpaired, 0)
        large = torch.maximum(predicted.abs().amax(dim=(-2, -1)), reference.abs().amax(dim=(-2, -1))) > 100_000
        predicted = predicted.masked_fill(large[..., None, None], 0)
        reference = reference.masked_fill(large[..., None, None], 0)
        predicted = (predicted - predicted.sum(dim=-2, keepdim=True) / count).masked_fill(unpaired, 0)
        reference = (reference - reference.sum(dim=-2, keepdim=True) / count).masked_fill(unpaired, 0)
        extent = torch.maximum(predicted.abs().amax(dim=(-2, -1)), reference.abs().amax(dim=(-2, -1)))
        products = (reference.unsqueeze(-1) * predicted.unsqueeze(-2)).flatten(-2)
        return cls(predicted, reference, torch.cat((predicted, reference, products), dim=-1), extent.square(), large)

    def squared_distances(self, weights: Tensor) -> tuple[Tensor, Tensor]:
        r"""Fit broadcast fragment weights and flag numerically sensitive rotations."""
        with torch.autocast(device_type=self.points.device.type, enabled=False):
            count = weights.sum(dim=-1, keepdim=True).clamp_min(1)
            averages = (weights.to(self.points) @ self.points) / count
            predicted_center, reference_center, products = averages.split((3, 3, 9), dim=-1)
            covariance = products.unflatten(-1, (3, 3)) - reference_center.unsqueeze(-1) * predicted_center.unsqueeze(
                -2
            )
            left, singular, right = torch.linalg.svd(covariance)
            sign = _orientation(left) * _orientation(right)
            corrected = torch.cat((right[..., :2, :], right[..., 2:, :] * sign[..., None, None]), dim=-2)
            rotation = left @ corrected
            centered = self.predicted.unsqueeze(-3) - predicted_center.unsqueeze(-2)
            aligned = centered @ rotation.mT + reference_center.unsqueeze(-2)
            squared = (aligned - self.reference.unsqueeze(-3)).square().sum(dim=-1)

            # Moment subtraction is ill-conditioned when the fitted points have
            # little spread relative to the complete trace. The rotation is also
            # non-unique at a rank-one covariance or a tied reflection correction.
            tolerance = 1e-10 * self.extent_squared.unsqueeze(-1)
            uncertain = (singular[..., 1] <= tolerance) | (
                (sign < 0) & (singular[..., 1] - singular[..., 2] <= tolerance)
            )
            return squared, uncertain


def alignment_windows(
    paired: Tensor,
    width: Tensor | int,
    count: int,
    *,
    groups: int = 1,
    evenly_spaced: bool = False,
) -> Iterator[Tensor]:
    r"""Yield batches of contiguous windows over paired positions."""
    positions = paired.cumsum(dim=-1) - 1
    available = paired.sum(dim=-1, keepdim=True)
    last = (available - width).clamp_min(0)
    chunk = max(1, MAX_ALIGNMENT_FIT_POINTS // max(1, paired.numel() * groups))
    for begin in range(0, count, chunk):
        indices = torch.arange(begin, min(count, begin + chunk), device=paired.device)
        yield window_masks(paired, positions, last, indices, width, count, evenly_spaced=evenly_spaced)


def window_masks(
    paired: Tensor,
    positions: Tensor,
    last: Tensor,
    indices: Tensor,
    width: Tensor | int,
    count: int,
    *,
    evenly_spaced: bool,
) -> Tensor:
    r"""Select the paired positions of the indexed contiguous windows."""
    starts = indices.minimum(last)
    if evenly_spaced and count > 1:
        starts = torch.where(last >= count, indices * last // (count - 1), starts)
    ends = starts + width
    positions = positions.unsqueeze(-2)
    return (positions >= starts.unsqueeze(-1)) & (positions < ends.unsqueeze(-1)) & paired.unsqueeze(-2)


def inter_residue_lddt_counts(
    predicted: Tensor,
    reference: Tensor,
    residue_index: Tensor,
    *,
    cutoff: float = 15.0,
    backend: str = "auto",
) -> tuple[Tensor, Tensor]:
    r"""
    Count preserved lDDT thresholds and unordered inter-residue reference contacts.

    Examples:
        >>> reference = torch.tensor([[0., 0., 0.], [2., 0., 0.]])
        >>> predicted = reference.repeat(2, 1, 1)
        >>> predicted[1, 1, 0] += 1
        >>> inter_residue_lddt_counts(predicted, reference, torch.tensor([0, 1]))
        (tensor([4, 3]), tensor(1))
    """
    resolved = resolve_tensor_backend(
        backend,
        tensors=(predicted, reference, residue_index),
        supported=SUPPORTED_BACKENDS,
        public_default="eager",
        oops=_oops_inter_residue_lddt_counts,
    )
    if resolved == "oops" and (
        backend != "auto"
        or (
            reference.ndim == 2
            and predicted.dtype == reference.dtype
            and residue_index.dtype in (torch.int32, torch.int64)
            and isfinite(cutoff)
        )
    ):
        try:
            return cast(
                tuple[Tensor, Tensor],
                _oops_inter_residue_lddt_counts(
                    predicted,
                    reference,
                    residue_index,
                    cutoff=cutoff,
                ),
            )
        except OOpsUnsupportedError:
            if backend != "auto":
                raise
    return _torch_inter_residue_lddt_counts(predicted, reference, residue_index, cutoff=cutoff)


def gdt_paths(
    predicted: Tensor,
    reference: Tensor,
    paired: Tensor,
    seeds: int = 32,
    *,
    width: int = 7,
    iterations: int = 16,
    backend: str = "auto",
) -> tuple[Tensor, Tensor]:
    r"""Refine contiguous GDT fragment superpositions across the 1, 2, 4, and 8 Å cutoffs."""
    resolved = resolve_tensor_backend(
        backend,
        tensors=(predicted, reference, paired),
        supported=SUPPORTED_BACKENDS,
        public_default="eager",
        oops=_oops_gdt_paths,
    )
    if resolved == "oops" and (
        backend != "auto"
        or (
            predicted.dtype == torch.float64
            and reference.dtype == torch.float64
            and paired.shape[-1] >= width
            and paired.numel() > 0
        )
    ):
        try:
            return cast(
                tuple[Tensor, Tensor],
                _oops_gdt_paths(predicted, reference, paired, seeds, width=width, iterations=iterations),
            )
        except OOpsUnsupportedError:
            if backend != "auto":
                raise
    return _torch_gdt_paths(predicted, reference, paired, seeds, width=width, iterations=iterations)


def tm_search(
    predicted: Tensor,
    reference: Tensor,
    paired: Tensor,
    scale: Tensor,
    *,
    search_cutoff: Tensor | None = None,
    use_moments: bool = True,
    backend: str = "auto",
) -> tuple[Tensor, _RigidFit | None]:
    r"""Search multi-scale US-align fragment fits and return the best unnormalized TM sum and optional transform."""
    kernel = _oops_tm_search if search_cutoff is None else _oops_tm_fit_weights
    resolved = resolve_tensor_backend(
        backend,
        tensors=(predicted, reference, paired, scale, search_cutoff),
        supported=SUPPORTED_BACKENDS,
        public_default="eager",
        oops=kernel,
    )
    result: tuple[Tensor, Tensor] | None = None
    if resolved == "oops" and (backend != "auto" or (use_moments and reference.dtype == torch.float64)):
        try:
            result = cast(
                tuple[Tensor, Tensor],
                (
                    kernel(predicted, reference, paired, scale)
                    if search_cutoff is None
                    else kernel(predicted, reference, paired, scale, search_cutoff)
                ),
            )
        except OOpsUnsupportedError:
            if backend != "auto":
                raise
    if result is None:
        return _torch_tm_search(
            reference,
            predicted,
            paired,
            scale,
            search_cutoff=search_cutoff,
            use_moments=use_moments,
        )

    output, uncertain = result
    transform: _RigidFit | None = None
    if search_cutoff is None:
        score = output
    else:
        transform = rigid_alignment_transform(
            source=predicted,
            target=reference,
            weight=output.to(predicted),
            svd_driver=None,
        )
        squared = (_apply_fit(predicted, transform) - reference).square().sum(dim=-1)
        domain = paired & (squared <= search_cutoff[..., None].square())
        score = (1 + squared / scale[..., None].square()).reciprocal().masked_fill(~domain, 0).sum(dim=-1)
    if bool(uncertain.any()):
        replay, replay_fit = _torch_tm_search(
            reference[uncertain],
            predicted[uncertain],
            paired[uncertain],
            scale[uncertain],
            search_cutoff=None if search_cutoff is None else search_cutoff[uncertain],
        )
        score[uncertain] = replay
        if transform is not None and replay_fit is not None:
            for target, original in zip(transform, replay_fit, strict=True):
                target[uncertain] = original
    return score, transform


def affine_gap_alignment(
    similarity: Tensor,
    predicted_length: Tensor,
    reference_length: Tensor,
    gap: float,
    *,
    backend: str = "auto",
) -> Tensor:
    r"""Trace the optimal monotone correspondence for a match score and gap opening penalty."""
    resolved = resolve_tensor_backend(
        backend,
        tensors=(similarity, predicted_length, reference_length),
        supported=SUPPORTED_BACKENDS,
        public_default="eager",
        oops=_oops_affine_gap_alignment,
    )
    if resolved == "oops":
        try:
            return cast(
                Tensor,
                _oops_affine_gap_alignment(similarity, predicted_length, reference_length, gap),
            )
        except OOpsUnsupportedError:
            if backend != "auto":
                raise
    return _torch_affine_gap_alignment(similarity, predicted_length, reference_length, gap)


def _lddt_distances(source: Tensor, target: Tensor) -> Tensor:
    r"""Evaluate residue-level distances in FP32 for FP16 coordinates."""
    if source.dtype == torch.float16:
        return pairwise_distance(source.float(), target.float())
    return pairwise_distance(source, target)


def _torch_inter_residue_lddt_counts(
    predicted: Tensor,
    reference: Tensor,
    residue_index: Tensor,
    *,
    cutoff: float,
) -> tuple[Tensor, Tensor]:
    batch = torch.broadcast_shapes(predicted.shape[:-2], reference.shape[:-2])
    n_atoms = reference.shape[-2]
    frames = prod(batch)
    count = torch.zeros(batch, device=predicted.device, dtype=torch.int64)
    denominator = torch.zeros(reference.shape[:-2], device=predicted.device, dtype=torch.int64)
    if n_atoms <= 1 or not frames or cutoff <= 0:
        return count, denominator

    atom_indices = torch.arange(n_atoms, device=reference.device)
    block = max(1, MAX_DISTANCE_PAIRS // (n_atoms * frames))
    for start in range(0, n_atoms - 1, block):
        stop = min(start + block, n_atoms - 1)
        rows = slice(start, stop)
        cols = slice(start + 1, n_atoms)
        upper = atom_indices[rows, None] < atom_indices[None, cols]
        diff_residue = residue_index[rows, None] != residue_index[None, cols]
        target_distance = _lddt_distances(reference[..., rows, :], reference[..., cols, :])
        contacts = (target_distance < cutoff) & upper & diff_residue
        error = (_lddt_distances(predicted[..., rows, :], predicted[..., cols, :]) - target_distance).abs()
        for tolerance in LDDT_THRESHOLDS:
            count = count + ((error <= tolerance) & contacts).sum(dim=(-2, -1))
        denominator = denominator + contacts.sum(dim=(-2, -1))
    return count, denominator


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
    best = paired.new_zeros((), dtype=torch.int64)
    for _ in range(iterations):
        fit = rigid_alignment_transform(source=source, target=target, weight=weights.to(source.dtype), svd_driver=None)
        inliers = paired & (_gdt_distances(source, target, fit) < cutoff)
        populations = inliers.sum(dim=-1)
        best = torch.maximum(best, populations)
        # A minimal Kabsch refinement needs at least three points.
        updated = torch.where(populations[..., None] >= 3, inliers, weights)
        if torch.equal(updated, weights):
            break
        weights = updated
    return best


def _torch_gdt_paths(
    predicted: Tensor,
    reference: Tensor,
    paired: Tensor,
    seeds: int,
    *,
    width: int,
    iterations: int,
) -> tuple[Tensor, Tensor]:
    batch_shape = paired.shape[:-1]
    out_shape = (*batch_shape, 4, seeds)
    counts = torch.zeros(out_shape, device=paired.device, dtype=torch.int64)
    sensitive = torch.zeros(out_shape, device=paired.device, dtype=torch.bool)
    if paired.shape[-1] < width or not paired.numel():
        return counts, sensitive

    eligible = paired.sum(dim=-1) >= width
    if not bool(eligible.any()):
        return counts, sensitive

    source, target = predicted[..., None, None, :, :], reference[..., None, None, :, :]
    cutoff = reference.new_tensor(GDT_CUTOFFS).reshape(4, 1, 1)
    domain = paired[..., None, None, :]
    offset = 0
    for windows in alignment_windows(paired, width, seeds, groups=4, evenly_spaced=True):
        chunk = windows.shape[-2]
        best = _gdt_refine_paths(source, target, domain, windows.unsqueeze(-3), cutoff, iterations)
        counts[..., offset : offset + chunk] = best.masked_fill(~eligible[..., None, None], 0)
        offset += chunk
    return counts, sensitive


def _tm_fragments(paired: Tensor) -> Iterator[Tensor]:
    atoms = paired.shape[-1]
    available = paired.sum(dim=-1, keepdim=True)
    yield paired.unsqueeze(-2)
    if atoms <= 4:
        return
    for divisor in (2, 4, 8, 16):
        width = (available // divisor).clamp_min(4)
        yield from alignment_windows(paired, width, atoms - max(atoms // divisor, 4) + 1)
        if atoms // divisor <= 4:
            return
    yield from alignment_windows(paired, 4, atoms - 3)


def _fit_squared_distances(reference: Tensor, predicted: Tensor, weight: Tensor) -> Tensor:
    # PyTorch batches these 3x3 CUDA factorizations with its default driver.
    aligned = weighted_rigid_align(
        source=reference, target=predicted, weight=weight.to(reference.dtype), svd_driver=None
    )
    return (aligned - predicted).square().sum(dim=-1)


def _tm_inlier_cutoff(squared: Tensor, paired: Tensor, cutoff: Tensor) -> Tensor:
    if paired.shape[-1] >= 4:
        minimum = squared.masked_fill(~paired, float("inf")).kthvalue(3, dim=-1, keepdim=True).values.sqrt()
        # US-align relaxes the cutoff in steps of 0.5 Å until three pairs fit.
        expansion = (((minimum - cutoff) * 2).floor() + 1).clamp_min(0) * 0.5
        cutoff = cutoff + expansion.masked_fill(paired.sum(dim=-1, keepdim=True) <= 3, 0)
    return cutoff


def _apply_fit(positions: Tensor, transform: _RigidFit) -> Tensor:
    rotation, source_center, target_center = transform
    return (positions - source_center) @ rotation.mT + target_center


def _choose_fit(mask: Tensor, current: _RigidFit, previous: _RigidFit) -> _RigidFit:
    return cast(
        _RigidFit,
        tuple(torch.where(mask[..., None, None], new, old) for new, old in zip(current, previous, strict=True)),
    )


def _torch_tm_search(
    reference: Tensor,
    predicted: Tensor,
    paired: Tensor,
    scale: Tensor,
    *,
    search_cutoff: Tensor | None = None,
    use_moments: bool = True,
) -> tuple[Tensor, _RigidFit | None]:
    scale_squared = scale.square()[..., None, None]
    search_radius = scale.clamp(4.5, 8.0)[..., None, None]
    source, target = predicted.unsqueeze(-3), reference.unsqueeze(-3)
    pair_domain = paired.unsqueeze(-2)
    best = torch.full_like(scale, -1)
    best_fit: _RigidFit | None = None
    moments = None
    if (
        use_moments
        and search_cutoff is None
        and reference.is_cuda
        and reference.dtype == torch.float64
        and reference.shape[-2] > 4
    ):
        moments = RigidFitMoments.from_coordinates(predicted, reference, paired)
        uncertain = moments.large_coordinates.clone()

    for weights in _tm_fragments(paired):
        for step in range(21):
            if moments is not None:
                squared, ambiguous_rotation = moments.squared_distances(weights)
                uncertain |= ambiguous_rotation.any(dim=-1)
            elif search_cutoff is None:
                squared = _fit_squared_distances(source, target, weights)
            else:
                transform = rigid_alignment_transform(
                    source=source, target=target, weight=weights.to(source), svd_driver=None
                )
                squared = (_apply_fit(source, transform) - target).square().sum(dim=-1)
            domain = pair_domain
            if search_cutoff is not None:
                domain = domain & (squared <= search_cutoff[..., None, None].square())
            kernel = (1 + squared / scale_squared).reciprocal().masked_fill(~domain, 0)
            score, index = kernel.sum(dim=-1).max(dim=-1)
            improved = score > best
            best = torch.maximum(best, score)
            if search_cutoff is not None:
                selected = cast(
                    _RigidFit,
                    tuple(t.take_along_dim(index[..., None, None, None], dim=-3).squeeze(-3) for t in transform),
                )
                best_fit = selected if best_fit is None else _choose_fit(improved, selected, best_fit)

            cutoff = search_radius - 1 if step == 0 else search_radius + 1
            refined_cutoff = _tm_inlier_cutoff(squared, pair_domain, cutoff)
            threshold = refined_cutoff.square()
            updated = pair_domain & (squared < threshold)
            if moments is not None:
                near = (squared - threshold).abs() <= 1e-8 * threshold
                preceding = (refined_cutoff - 0.5).square()
                near |= (refined_cutoff > cutoff) & ((squared - preceding).abs() <= 1e-8 * preceding)
                uncertain |= (pair_domain & near).any(dim=(-2, -1))
            if step > 0 and torch.equal(updated, weights):
                break
            weights = updated
    if moments is not None and bool(uncertain.any()):
        fallback, _ = _torch_tm_search(
            reference[uncertain], predicted[uncertain], paired[uncertain], scale[uncertain], use_moments=False
        )
        best[uncertain] = fallback
    return best, best_fit


def _torch_affine_gap_alignment(
    similarity: Tensor,
    predicted_length: Tensor,
    reference_length: Tensor,
    gap: float,
) -> Tensor:
    model_count, ref_count = similarity.shape[-2:]
    cell_shape = (*similarity.shape[:-2], model_count + 1, ref_count + 1)
    matches = similarity.new_empty(cell_shape)
    gaps = similarity.new_empty(cell_shape)
    routes = torch.zeros(cell_shape, device=similarity.device, dtype=torch.uint8)
    rows = torch.arange(model_count + 1, device=similarity.device)
    matches[..., :, 0] = -float("inf")
    matches[..., 0, :] = -float("inf")
    gaps[..., :, 0] = rows.to(similarity) * gap
    gaps[..., 0, :] = torch.arange(ref_count + 1, device=similarity.device, dtype=similarity.dtype) * gap
    penalty = torch.full((), gap, device=similarity.device, dtype=similarity.dtype)

    for diagonal in range(2, model_count + ref_count + 1):
        i = rows[max(1, diagonal - ref_count) : min(model_count, diagonal - 1) + 1]
        j = diagonal - i
        previous = torch.maximum(matches[..., i - 1, j - 1], gaps[..., i - 1, j - 1])
        match = previous + similarity[..., i - 1, j - 1]
        open_left = matches[..., i, j - 1] + penalty
        open_up = matches[..., i - 1, j] + penalty
        extend_left = gaps[..., i, j - 1]
        extend_up = gaps[..., i - 1, j]
        left = torch.maximum(open_left, extend_left)
        up = torch.maximum(open_up, extend_up)
        gap_score = torch.maximum(left, up)
        gap_left = left >= up
        gap_opened = torch.where(gap_left, open_left >= extend_left, open_up >= extend_up)
        matches[..., i, j] = match
        gaps[..., i, j] = gap_score
        routes[..., i, j] = (match >= gap_score).byte() | (gap_left.byte() << 1) | (gap_opened.byte() << 2)

    steps = routes.flatten(-2)
    mapping = torch.full((*reference_length.shape, ref_count + 1), -1, dtype=torch.long, device=steps.device)
    i, j = predicted_length, reference_length
    best_state, match_state, gap_state = 0, 1, 2
    state = torch.zeros_like(i, dtype=torch.uint8)
    for _ in range(model_count + ref_count):
        route = steps.take_along_dim((i * (ref_count + 1) + j)[..., None], dim=-1).squeeze(-1)
        inside = (i > 0) & (j > 0)
        take_match = (state == match_state) | ((state == best_state) & ((route & 1) != 0))
        left = (route & 2) != 0
        slot = torch.where(inside & take_match, j, 0)
        mapping.scatter_(-1, slot[..., None], (i - 1)[..., None])
        i = i - (inside & (take_match | ~left)).to(i)
        j = j - (inside & (take_match | left)).to(j)
        state = torch.where(take_match, best_state, torch.where((route & 4) != 0, match_state, gap_state))
    return mapping[..., 1:]


def _orientation(matrix: Tensor) -> Tensor:
    return (torch.linalg.cross(matrix[..., 0, :], matrix[..., 1, :]) * matrix[..., 2, :]).sum(dim=-1).sign()
