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


r"""Structural alignment scores for coordinates with a known atom correspondence.

Rigid fitting retains the promoted coordinate dtype inside an autocast region.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import suppress
from typing import cast

import torch
from torch import Tensor

from .._oops import MissingOopsKernel, OOpsUnsupportedError, oops_kernel
from ..modules.geometry import rigid_alignment_transform, weighted_rigid_align
from ._alignment_fit import _RigidFitMoments
from ._coordinates import check_correspondence, prepare_coordinates
from .tm import tm_length_scale

_MAX_FIT_POINTS = 262_144
_GDT_MAX_WINDOWS = 1_000
_oops_distance_alignment = oops_kernel("distance_alignment")
_oops_gdt_paths = oops_kernel("gdt_paths")
_oops_tm_fit_weights = oops_kernel("tm_fit_weights")
_oops_tm_search = oops_kernel("tm_search")

_RigidFit = tuple[Tensor, Tensor, Tensor]


def _coordinate_inputs(
    reference: Tensor, predicted: Tensor, atom_mask: Tensor | None
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    reference, predicted = prepare_coordinates(reference, predicted)
    check_correspondence(reference, predicted)
    reference, predicted = torch.broadcast_tensors(reference, predicted)
    observed = torch.isfinite(reference).all(dim=-1)
    if atom_mask is not None:
        observed = observed & atom_mask.to(device=reference.device, dtype=torch.bool)
    paired = observed & torch.isfinite(predicted).all(dim=-1)
    return (
        reference.masked_fill(~paired.unsqueeze(-1), 0),
        predicted.masked_fill(~paired.unsqueeze(-1), 0),
        paired,
        observed.sum(dim=-1).to(reference.dtype),
    )


def _normalize_score(total: Tensor, reference_count: Tensor) -> Tensor:
    return torch.where(reference_count > 0, total / reference_count.clamp_min(1), float("nan"))


def _windows(
    paired: Tensor,
    width: Tensor | int,
    count: int,
    *,
    groups: int = 1,
    evenly_spaced: bool = False,
) -> Iterator[Tensor]:
    """Yield batches of contiguous windows over paired positions."""
    positions = (paired.cumsum(dim=-1) - 1).unsqueeze(-2)
    available = paired.sum(dim=-1, keepdim=True)
    last = (available - width).clamp_min(0)
    chunk = max(1, _MAX_FIT_POINTS // max(1, paired.numel() * groups))
    for begin in range(0, count, chunk):
        indices = torch.arange(begin, min(count, begin + chunk), device=paired.device)
        starts = indices.minimum(last)
        if evenly_spaced and count > 1:
            starts = torch.where(last >= count, indices * last // (count - 1), starts)
        ends = starts + width
        yield (positions >= starts.unsqueeze(-1)) & (positions < ends.unsqueeze(-1)) & paired.unsqueeze(-2)


def _fit_squared_distances(reference: Tensor, predicted: Tensor, weight: Tensor) -> Tensor:
    # PyTorch batches these 3x3 CUDA factorizations with its default driver.
    aligned = weighted_rigid_align(
        source=reference, target=predicted, weight=weight.to(reference.dtype), svd_driver=None
    )
    return (aligned - predicted).square().sum(dim=-1)


def _gdt_inlier_counts(reference: Tensor, predicted: Tensor, paired: Tensor, count: int) -> Tensor:
    available = paired.sum(dim=-1, keepdim=True)
    # OpenStructure requires seven pairs. Use up to four three-position
    # windows for shorter traces, plus the exact one-pair lower bound.
    width = torch.where(available >= 7, 7, 3)
    source, target = predicted[..., None, None, :, :], reference[..., None, None, :, :]
    cutoff_squared = reference.new_tensor([1, 4, 16, 64]).reshape(4, 1, 1)
    best = ((available > 0) & (available < 7)).to(reference)
    domain = paired[..., None, None, :]
    for seeds in _windows(paired, width, count, groups=4, evenly_spaced=True):
        weights = seeds.unsqueeze(-3)
        for _ in range(100):
            squared = _fit_squared_distances(source, target, weights)
            inliers = domain & (squared < cutoff_squared)
            populations = inliers.sum(dim=-1)
            best = torch.maximum(best, populations.amax(dim=-1).to(best.dtype))
            # A minimal Kabsch refinement needs at least three points.
            updated = torch.where(populations[..., None] >= 3, inliers, weights)
            if torch.equal(updated, weights):
                break
            weights = updated
    return best


def _oops_gdt_inlier_counts(reference: Tensor, predicted: Tensor, paired: Tensor, count: int) -> Tensor | None:
    atoms = paired.shape[-1]
    if not reference.is_cuda or reference.dtype != torch.float64 or atoms < 7 or not paired.numel():
        return None
    if isinstance(_oops_gdt_paths, MissingOopsKernel):
        return None

    available = paired.sum(dim=-1)
    extent = torch.maximum(reference.abs().amax(dim=(-2, -1)), predicted.abs().amax(dim=(-2, -1)))
    eligible = (available >= 7) & (extent <= 100_000)
    try:
        paths, uncertain = cast(
            tuple[Tensor, Tensor],
            _oops_gdt_paths(
                reference,
                predicted,
                paired,
                available.masked_fill(~eligible, 0),
                extent,
                count,
            ),
        )
    except OOpsUnsupportedError:
        return None
    best = paths.masked_fill_(uncertain, 0).amax(dim=-1).to(reference)
    # If a reliable fit already includes every pair at a threshold, an
    # uncertain path cannot improve it. Otherwise use the original SVD search
    # on that candidate, with the original seed count and distance thresholds.
    recheck = ~eligible | (uncertain.any(dim=-1) & (best < available.unsqueeze(-1))).any(dim=-1)
    rows = recheck.reshape(-1).nonzero().flatten()
    if rows.numel():
        reference_rows, predicted_rows = reference.reshape(-1, atoms, 3), predicted.reshape(-1, atoms, 3)
        with torch.cuda.device(reference.device):
            exact = _gdt_inlier_counts(
                reference_rows[rows],
                predicted_rows[rows],
                paired.reshape(-1, atoms)[rows],
                count,
            )
        best.reshape(-1, 4)[rows] = exact
    return best


@torch.no_grad()
def gdt_ts_from_coordinates(reference: Tensor, predicted: Tensor, *, atom_mask: Tensor | None = None) -> Tensor:
    r"""Estimate GDT-TS in [0, 1] from already corresponding atom coordinates.

    Inputs have shape [..., N, 3] and broadcast with the optional reference
    selection mask [..., N]. Finite selected reference coordinates determine
    the denominator. A corresponding missing prediction contributes zero.
    Empty reference selections return NaN.

    Each of the 1, 2, 4 and 8 angstrom thresholds has its own search.
    The initial length-seven windows and iterative inlier fits follow
    OpenStructure 2.8's GDT search when at least seven pairs are available.
    Smaller domains use shorter initial windows. The caller supplies the
    atom correspondence that determines the search domain.

    OOps can accelerate FP64 seed refinement on supported CUDA devices.
    Ambiguous rotations and distances near a cutoff use the SVD search.
    """
    reference, predicted, paired, length = _coordinate_inputs(reference, predicted, atom_mask)
    with torch.autocast(reference.device.type, enabled=False):
        atoms = paired.shape[-1]
        count = min(_GDT_MAX_WINDOWS, max(1, atoms - 6, min(4, atoms - 2)))
        best = _oops_gdt_inlier_counts(reference, predicted, paired, count)
        if best is None:
            best = _gdt_inlier_counts(reference, predicted, paired, count)

    return _normalize_score(best.mean(dim=-1), length)


def _tm_fragments(paired: Tensor) -> Iterator[Tensor]:
    """Enumerate the complete mapping and successively shorter US-align fragments."""
    atoms = paired.shape[-1]
    available = paired.sum(dim=-1, keepdim=True)
    yield paired.unsqueeze(-2)
    if atoms <= 4:
        return
    for divisor in (2, 4, 8, 16):
        width = (available // divisor).clamp_min(4)
        yield from _windows(paired, width, atoms - max(atoms // divisor, 4) + 1)
        if atoms // divisor <= 4:
            return
    yield from _windows(paired, 4, atoms - 3)


def _tm_inlier_cutoff(squared: Tensor, paired: Tensor, cutoff: Tensor) -> Tensor:
    if paired.shape[-1] >= 4:
        minimum = squared.masked_fill(~paired, float("inf")).kthvalue(3, dim=-1, keepdim=True).values.sqrt()
        # US-align relaxes the cutoff in steps of 0.5 Å until three pairs fit.
        expansion = (((minimum - cutoff) * 2).floor() + 1).clamp_min(0) * 0.5
        cutoff = cutoff + expansion.masked_fill(paired.sum(dim=-1, keepdim=True) <= 3, 0)
    return cutoff


@torch.no_grad()
def tm_score_from_coordinates(
    reference: Tensor, predicted: Tensor, *, atom_mask: Tensor | None = None, nucleic_acid: bool = False
) -> Tensor:
    r"""Estimate a length-normalized TM-score over supplied atom correspondences.

    Inputs have shape [..., N, 3] and broadcast with the optional reference
    selection mask [..., N]. Finite selected reference coordinates determine the
    normalization length. A corresponding missing prediction contributes zero.
    Empty reference selections return NaN.

    The protein length scale of Zhang and Skolnick (2004,
    doi:10.1002/prot.20264) is floored at 0.5 angstrom. For C3-prime anchors,
    nucleic_acid=True uses US-align's nucleic-acid length scale. The
    US-align final score search refines proper rigid fits over distance
    inliers from multiple fragments. It holds the supplied correspondence
    fixed, so the score can differ from a separate structural alignment.
    """
    reference, predicted, paired, length = _coordinate_inputs(reference, predicted, atom_mask)
    with torch.autocast(reference.device.type, enabled=False):
        best, _ = _tm_search(reference, predicted, paired, _tm_scale(length, nucleic_acid))
    return _normalize_score(best, length)


def _tm_scale(length: Tensor, nucleic_acid: bool) -> Tensor:
    if nucleic_acid:
        # US-align param_set.h, parameter_set4final_C3prime.
        short = 0.3 + 0.1 * torch.bucketize(length, length.new_tensor([11, 15, 19, 23]))
        long = 0.6 * (length - 0.5).clamp_min(0).sqrt() - 2.5
        scale = torch.where(length < 30, short, long)
    else:
        scale = torch.as_tensor(tm_length_scale(length), device=length.device).clamp_min(0.5)
    return scale


def _apply_fit(positions: Tensor, transform: _RigidFit) -> Tensor:
    rotation, source_center, target_center = transform
    return (positions - source_center) @ rotation.mT + target_center


def _choose_fit(mask: Tensor, current: _RigidFit, previous: _RigidFit) -> _RigidFit:
    return cast(
        _RigidFit,
        tuple(torch.where(mask[..., None, None], new, old) for new, old in zip(current, previous, strict=True)),
    )


def _tm_search(
    reference: Tensor,
    predicted: Tensor,
    paired: Tensor,
    scale: Tensor,
    *,
    search_cutoff: Tensor | None = None,
    use_moments: bool = True,
) -> tuple[Tensor, _RigidFit | None]:
    kernel = _oops_tm_search if search_cutoff is None else _oops_tm_fit_weights
    result = None
    if (
        use_moments
        and reference.is_cuda
        and reference.dtype == torch.float64
        and not isinstance(kernel, MissingOopsKernel)
    ):
        arguments = (reference, predicted, paired, scale)
        with suppress(OOpsUnsupportedError):
            result = cast(
                tuple[Tensor, Tensor],
                (kernel(*arguments) if search_cutoff is None else kernel(*arguments, search_cutoff)),
            )
    if result is None:
        return _tm_search_tensor(
            reference,
            predicted,
            paired,
            scale,
            search_cutoff=search_cutoff,
            use_moments=use_moments,
        )

    output, uncertain = result
    transform = None
    if search_cutoff is None:
        score = output
    else:
        # Compute the reference transform in Torch from the selected fragment.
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
        replay, replay_fit = _tm_search_tensor(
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


def _tm_search_tensor(
    reference: Tensor,
    predicted: Tensor,
    paired: Tensor,
    scale: Tensor,
    *,
    search_cutoff: Tensor | None = None,
    use_moments: bool = True,
) -> tuple[Tensor, _RigidFit | None]:
    """Search rigid fits on a fixed correspondence, recording the transform if needed for remapping."""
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
        moments = _RigidFitMoments.from_coordinates(predicted, reference, paired)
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
                # Fall back if rounding could change an inlier or a step of the
                # adaptive cutoff. The earlier cutoff is one half angstrom lower.
                near = (squared - threshold).abs() <= 1e-8 * threshold
                preceding = (refined_cutoff - 0.5).square()
                near |= (refined_cutoff > cutoff) & ((squared - preceding).abs() <= 1e-8 * preceding)
                uncertain |= (pair_domain & near).any(dim=(-2, -1))
            if step > 0 and torch.equal(updated, weights):
                break
            weights = updated
    if moments is not None and bool(uncertain.any()):
        fallback, _ = _tm_search_tensor(
            reference[uncertain], predicted[uncertain], paired[uncertain], scale[uncertain], use_moments=False
        )
        best[uncertain] = fallback
    return best, best_fit


def _compact_trace(coordinates: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    present = torch.isfinite(coordinates).all(dim=-1)
    index = torch.arange(coordinates.shape[-2], device=coordinates.device)
    order = torch.argsort(torch.where(present, index, index + len(index)), dim=-1)
    compact = coordinates.masked_fill(~present[..., None], 0).take_along_dim(order[..., None], dim=-2)
    return compact, order, present.sum(dim=-1)


def _distance_alignment(similarity: Tensor, model_length: Tensor, reference_length: Tensor, gap: float) -> Tensor:
    """Trace the optimal monotone correspondence for a match score and gap opening penalty."""
    if similarity.is_cuda and not isinstance(_oops_distance_alignment, MissingOopsKernel):
        with suppress(OOpsUnsupportedError):
            return cast(
                Tensor,
                _oops_distance_alignment(similarity, model_length, reference_length, gap),
            )
    return _torch_distance_alignment(similarity, model_length, reference_length, gap)


def _torch_distance_alignment(similarity: Tensor, model_length: Tensor, reference_length: Tensor, gap: float) -> Tensor:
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
    # Open-gap branches use the single-precision search penalty. Make that
    # precision explicit before promoting candidates to the score dtype.
    penalty = torch.full((), gap, device=similarity.device, dtype=torch.float32).to(similarity.dtype)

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
        # Record the winning state and the gap state's predecessor.
        routes[..., i, j] = (match >= gap_score).byte() | (gap_left.byte() << 1) | (gap_opened.byte() << 2)

    steps = routes.flatten(-2)
    mapping = torch.full((*reference_length.shape, ref_count + 1), -1, dtype=torch.long, device=steps.device)
    i, j = model_length, reference_length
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


def _mapped_coordinates(predicted: Tensor, mapping: Tensor, paired: Tensor) -> Tensor:
    coordinates = predicted.take_along_dim(mapping.clamp(0, predicted.shape[-2] - 1)[..., None], dim=-2)
    return coordinates.masked_fill(~paired[..., None], 0)


@torch.no_grad()
def tm_score_with_realign(
    reference: Tensor,
    predicted: Tensor,
    *,
    initial_mapping: Tensor,
    nucleic_acid: bool = False,
) -> Tensor:
    r"""Refine a supplied monomer correspondence by distance-based structural alignment.

    Reference and predicted traces have shapes [..., R, 3] and [..., P, 3]
    and retain their respective chain order. Nonfinite rows are omitted.
    The initial indices have shape [..., R] and select predicted positions
    before omitting rows, with -1 for an absent correspondence. Batch axes
    broadcast. The final score uses the observed reference length.

    Starting from the supplied mapping, alternate between distance-based
    alignment and fragment rigid fits. The alignment maximizes the sum of
    matched-pair similarities and gap penalties. Leading skips are penalized
    individually. After a match, opening a gap incurs a penalty and extending
    it is free. Geometry and dynamic-program state stay on the input device.
    """
    reference, predicted = prepare_coordinates(reference, predicted)
    if initial_mapping.dtype != torch.long or initial_mapping.shape[-1:] != reference.shape[-2:-1]:
        raise ValueError("Initial mapping requires one long index per reference position")
    initial_mapping = initial_mapping.to(reference.device)
    with torch.autocast(reference.device.type, enabled=False):
        return _refine_tm_correspondence(reference, predicted, initial_mapping, nucleic_acid)


def _refine_tm_correspondence(
    reference: Tensor, predicted: Tensor, initial_mapping: Tensor, nucleic_acid: bool
) -> Tensor:
    batch = torch.broadcast_shapes(reference.shape[:-2], predicted.shape[:-2], initial_mapping.shape[:-1])
    reference, ref_order, ref_count = _compact_trace(reference.expand(*batch, -1, -1))
    predicted, model_order, model_count = _compact_trace(predicted.expand(*batch, -1, -1))
    if not reference.shape[-2] or not predicted.shape[-2]:
        return torch.where(ref_count > 0, reference.new_zeros(batch), float("nan"))

    ref_valid = torch.arange(reference.shape[-2], device=reference.device) < ref_count[..., None]
    model_valid = torch.arange(predicted.shape[-2], device=predicted.device) < model_count[..., None]
    eligible = model_valid.unsqueeze(-1) & ref_valid.unsqueeze(-2)
    length = ref_count.to(reference.dtype)
    minimum = torch.minimum(ref_count, model_count).to(reference.dtype)
    cutoff = 1.5 * minimum.pow(0.3) + 3.5
    search_base = torch.as_tensor(tm_length_scale(minimum), device=reference.device)
    search_scale = torch.where(minimum <= 19, 0.168, search_base) + 0.8
    search_scale_squared = search_scale[..., None, None].square()
    mapping = initial_mapping.expand(*batch, -1).take_along_dim(ref_order, dim=-1)
    inverse = model_order.argsort(dim=-1)
    compact_index = inverse.take_along_dim(mapping.clamp(0, predicted.shape[-2] - 1), dim=-1)
    mapping = compact_index.masked_fill((mapping < 0) | (mapping >= predicted.shape[-2]), -1)

    def fit(indices: Tensor) -> tuple[Tensor, _RigidFit]:
        paired = ref_valid & (indices >= 0) & (indices < model_count[..., None])
        aligned = _mapped_coordinates(predicted, indices, paired)
        score, transform = _tm_search(reference, aligned, paired, search_scale, search_cutoff=cutoff)
        assert transform is not None
        return score, transform

    best, transform = fit(mapping)
    best_fit, best_mapping = transform, mapping
    fitted_mapping = mapping

    for gap in (-0.6, 0.0):
        active = (ref_count > 0) & (model_count > 0)
        previous = None
        for _ in range(20):
            projected = _apply_fit(predicted, transform)
            squared = (projected.unsqueeze(-2) - reference.unsqueeze(-3)).square().sum(dim=-1)
            similarity = (1 + squared / search_scale_squared).reciprocal()
            mapping = _distance_alignment(similarity.masked_fill(~eligible, -float("inf")), model_count, ref_count, gap)
            # The current transform and its score already came from this fit
            # wherever the correspondence has reached a fixed point.
            active = active & (mapping != fitted_mapping).any(dim=-1)
            if not bool(active.any()):
                break
            score, next_fit = fit(mapping)
            improved = active & (score > best)
            best = torch.where(improved, score, best)
            best_mapping = torch.where(improved[..., None], mapping, best_mapping)
            best_fit = _choose_fit(improved, next_fit, best_fit)
            transform = _choose_fit(active, next_fit, transform)
            fitted_mapping = torch.where(active[..., None], mapping, fitted_mapping)
            if previous is not None:
                active = active & ((score - previous).abs() > 1e-6)
                if not bool(active.any()):
                    break
            previous = score

    paired = ref_valid & (best_mapping >= 0) & (best_mapping < model_count[..., None])
    model_pairs = _mapped_coordinates(predicted, best_mapping, paired)
    squared = (_apply_fit(model_pairs, best_fit) - reference).square().sum(dim=-1)
    paired = paired & (squared <= cutoff[..., None].square())
    score, _ = _tm_search(reference, model_pairs, paired, _tm_scale(length, nucleic_acid))
    return _normalize_score(score, length)
