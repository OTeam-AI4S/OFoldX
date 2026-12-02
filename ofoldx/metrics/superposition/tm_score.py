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

r"""Coordinate TM-score search, structural realignment, and homology TM-scores."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import nullcontext, suppress
from typing import Any, NamedTuple, cast

import biotite.structure as struc
import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from ...modules.backend.oops import MissingOopsKernel, OOpsUnsupportedError, oops_kernel
from ...modules.geometry import rigid_alignment_transform, weighted_rigid_align
from ..confidence.tm import tm_length_scale
from ..coordinates import coordinate_dtype, numpy_coordinates, prepare_coordinates
from .rigid import (
    MAX_ALIGNMENT_FIT_POINTS,
    RigidFitMoments,
    alignment_windows,
    fit_is_resolved,
    fit_resolves_measurement,
    fitted_coordinates,
    normalize_alignment_score,
    prepare_alignment_inputs,
    relative_trace,
)

_oops_affine_gap_alignment = oops_kernel("affine_gap_alignment")
_oops_tm_fit_weights = oops_kernel("tm_fit_weights")
_oops_tm_search = oops_kernel("tm_search")
_RigidFit = tuple[Tensor, Tensor, Tensor]


class StructureTmResult(NamedTuple):
    r"""TM scores after a fixed least-squares fit and a structural homology alignment."""

    least_squares: float
    homology_aligned: float


@torch.no_grad()
def tm_score(
    predicted: Tensor, reference: Tensor, *, atom_mask: Tensor | None = None, nucleic_acid: bool = False
) -> Tensor:
    r"""
    Estimate a length-normalized TM-score over supplied atom correspondences.

    Inputs have shape ``[..., N, 3]`` and broadcast with the optional reference
    selection mask ``[..., N]``. Finite selected reference coordinates determine the
    normalization length. A corresponding missing prediction contributes zero.
    Empty reference selections return ``NaN``.

    The protein length scale of Zhang and Skolnick (2004,
    doi:10.1002/prot.20264) is floored at 0.5 angstrom. For C3-prime anchors,
    ``nucleic_acid=True`` uses US-align's nucleic-acid length scale. The search
    compares fragment-based rigid fits and fits refined with weights from
    the TM objective. The supplied correspondence stays fixed throughout.

    Examples:
        >>> import torch
        >>> from ofoldx.metrics import tm_score
        >>> coords = torch.arange(60, dtype=torch.float32).reshape(20, 3)
        >>> round(tm_score(coords + 3.0, coords).item(), 4)
        1.0
    """
    predicted, reference, paired, observed, dtype = prepare_alignment_inputs(predicted, reference, atom_mask)
    length = observed.sum(dim=-1).to(dtype)
    predicted = relative_trace(predicted, paired).masked_fill(~paired[..., None], 0).to(dtype)
    reference = relative_trace(reference, paired).masked_fill(~paired[..., None], 0).to(dtype)
    with (
        torch.cuda.device(reference.device) if reference.is_cuda else nullcontext(),
        torch.autocast(reference.device.type, enabled=False),
    ):
        best = _tm_score_search(reference, predicted, paired, _tm_scale(length, nucleic_acid))
    return normalize_alignment_score(best, length)


@torch.no_grad()
def tm_score_realigned(
    predicted: Tensor,
    reference: Tensor,
    *,
    initial_mapping: Tensor,
    nucleic_acid: bool = False,
) -> Tensor:
    r"""
    Refine a supplied monomer correspondence by distance-based structural alignment.

    Predicted and reference traces have shapes ``[..., P, 3]`` and ``[..., R, 3]``
    and retain their respective chain order. Nonfinite rows are omitted.
    The initial indices have shape ``[..., R]`` and select predicted positions
    before omitting rows, with ``-1`` for an absent correspondence. Matched
    positions must be strictly increasing after missing rows are omitted.
    Batch axes broadcast. The final score uses the observed reference length.

    Compare the supplied mapping with structural refinements of that mapping
    and multiple structural candidates from fitted gapless offsets. Retain
    the highest reference-normalized score. Refinement alternates
    distance-based alignment and fragment fits, with an additional proposal
    that alternates matching and weighted rigid fits under the final TM objective.
    Dynamic programming scores pair similarities and gaps under the current
    fit. Leading skips are penalized individually. After a match, opening a gap
    incurs a penalty and extending it is free. Geometry and dynamic-program
    state stay on the input device.

    Examples:
        >>> import torch
        >>> from ofoldx.metrics import tm_score_realigned
        >>> coords = torch.arange(60, dtype=torch.float32).reshape(20, 3)
        >>> mapping = torch.arange(20)
        >>> round(tm_score_realigned(coords + 2.0, coords, initial_mapping=mapping).item(), 4)
        1.0
    """
    dtype = coordinate_dtype(predicted, reference)
    predicted, reference = prepare_coordinates(predicted, reference)
    if initial_mapping.dtype != torch.long or initial_mapping.shape[-1:] != reference.shape[-2:-1]:
        raise ValueError("Initial mapping requires one long index per reference position")
    initial_mapping = initial_mapping.to(reference.device)
    with (
        torch.cuda.device(reference.device) if reference.is_cuda else nullcontext(),
        torch.autocast(reference.device.type, enabled=False),
    ):
        return _refine_tm_correspondence(reference, predicted, initial_mapping, nucleic_acid, dtype)


def structure_tm_scores(first: NDArray, second: NDArray, *, normalize_observations: bool = False) -> StructureTmResult:
    r"""
    Return TM scores from a fixed least-squares fit and a Biotite homology alignment.

    The fixed score fits jointly observed positions in input order and normalizes
    by the full trace length. It is undefined if there are no observed pairs or
    equally good least-squares fits give different per-position distances.
    Unequal-length observed traces score zero in that component.

    Homology alignment skips unobserved coordinates and the score normalizes by
    the shorter full trace length. If matching fails with unobserved positions,
    the homology score is ``NaN``. If either trace is unobserved, both scores are ``NaN``.

    Set ``normalize_observations`` to divide instead by the jointly observed
    count (fixed score) or the shorter observed trace (homology score). The
    length scale of the TM distance term still uses full trace lengths.

    Use ``tm_score`` for a search that optimizes TM directly under a supplied
    correspondence.
    """
    first, second = numpy_coordinates(first), numpy_coordinates(second)
    first_observed = np.isfinite(first).all(axis=-1)
    second_observed = np.isfinite(second).all(axis=-1)
    if not first_observed.any() or not second_observed.any():
        return StructureTmResult(float("nan"), float("nan"))

    first_atoms = _ca_atom_array(first)[first_observed]
    second_atoms = _ca_atom_array(second)[second_observed]
    homology_length = min(len(first), len(second))
    homology_score = 0.0 if first_observed.all() and second_observed.all() else float("nan")
    try:
        fixed: NDArray[np.integer[Any]]
        mobile: NDArray[np.integer[Any]]
        transform, fixed, mobile = struc.superimpose_structural_homologs(
            first_atoms,
            second_atoms,
            max_iterations=25,
        )
        homology_score = float(
            struc.tm_score(
                first_atoms,
                transform.apply(second_atoms),
                np.asarray(fixed, dtype=np.int64),
                np.asarray(mobile, dtype=np.int64),
                reference_length=homology_length,
            )
        )
        if normalize_observations:
            homology_score *= homology_length / min(len(first_atoms), len(second_atoms))
    except ValueError:
        pass

    fixed_score = 0.0
    if len(first) == len(second):
        paired = first_observed & second_observed
        fixed_score = _fixed_structure_tm_score(first[paired], second[paired], len(first))
        if normalize_observations and paired.any():
            fixed_score *= len(first) / np.count_nonzero(paired)
    return StructureTmResult(fixed_score, homology_score)


def _fit_squared_distances(reference: Tensor, predicted: Tensor, weight: Tensor) -> Tensor:
    # PyTorch batches these 3x3 CUDA factorizations with its default driver.
    aligned = weighted_rigid_align(
        source=reference, target=predicted, weight=weight.to(reference.dtype), svd_driver=None
    )
    return (aligned - predicted).square().sum(dim=-1)


def _tm_fragments(paired: Tensor) -> Iterator[Tensor]:
    r"""Enumerate the complete mapping and successively shorter US-align fragments."""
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


def _tm_inlier_cutoff(squared: Tensor, paired: Tensor, cutoff: Tensor) -> Tensor:
    if paired.shape[-1] >= 4:
        minimum = squared.masked_fill(~paired, float("inf")).kthvalue(3, dim=-1, keepdim=True).values.sqrt()
        # US-align relaxes the cutoff in steps of 0.5 Å until three pairs fit.
        expansion = (((minimum - cutoff) * 2).floor() + 1).clamp_min(0) * 0.5
        cutoff = cutoff + expansion.masked_fill(paired.sum(dim=-1, keepdim=True) <= 3, 0)
    return cutoff


def _tm_scale(length: Tensor, nucleic_acid: bool) -> Tensor:
    if nucleic_acid:
        # US-align param_set.h, parameter_set4final_C3prime.
        short = 0.3 + 0.1 * torch.bucketize(length, length.new_tensor([11, 15, 19, 23])).to(length)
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


def _tm_score_search(reference: Tensor, predicted: Tensor, paired: Tensor, scale: Tensor) -> Tensor:
    r"""Compare fragment fits with weighted fits of the full TM objective."""
    best, _ = _tm_search(reference, predicted, paired, scale)
    active = best < paired.sum(dim=-1)
    if not bool(active.any()):
        return best

    reference, predicted, paired, scale = reference[active], predicted[active], paired[active], scale[active]
    squared = _fit_squared_distances(predicted, reference, paired)
    terms = (1 + squared / scale[..., None].square()).reciprocal().masked_fill(~paired, 0)
    nearest = squared.masked_fill(~paired, torch.inf).argmin(dim=-1, keepdim=True)
    positions = torch.arange(paired.shape[-1], device=paired.device)
    point = paired & (positions == nearest)
    weights = torch.stack((terms.square(), point.to(reference)), dim=-2)
    refined = torch.maximum(best[active], terms.sum(dim=-1))

    # The TM term is convex in squared distance. Minimizing weighted squared
    # distances maximizes its tangent lower bound at the current transform.
    scale_squared = scale[..., None, None].square()
    for _ in range(32):
        squared = _fit_squared_distances(predicted.unsqueeze(-3), reference.unsqueeze(-3), weights)
        terms = (1 + squared / scale_squared).reciprocal().masked_fill(~paired.unsqueeze(-2), 0)
        refined = torch.maximum(refined, terms.sum(dim=-1).amax(dim=-1))
        weights = terms.square()
    best[active] = refined
    return best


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
        arguments = (predicted, reference, paired, scale)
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
    r"""Search rigid fits on a fixed correspondence, recording the transform if needed for remapping."""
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


def _compact_trace(coordinates: Tensor, dtype: torch.dtype) -> tuple[Tensor, Tensor, Tensor]:
    present = torch.isfinite(coordinates).all(dim=-1)
    index = torch.arange(coordinates.shape[-2], device=coordinates.device)
    order = torch.argsort(torch.where(present, index, index + len(index)), dim=-1)
    relative = relative_trace(coordinates, present)
    compact = relative.masked_fill(~present[..., None], 0).take_along_dim(order[..., None], dim=-2)
    return compact.to(dtype), order, present.sum(dim=-1)


def _affine_gap_alignment(similarity: Tensor, predicted_length: Tensor, reference_length: Tensor, gap: float) -> Tensor:
    r"""Trace the optimal monotone correspondence for a match score and gap opening penalty."""
    if similarity.is_cuda and not isinstance(_oops_affine_gap_alignment, MissingOopsKernel):
        with suppress(OOpsUnsupportedError):
            return cast(
                Tensor,
                _oops_affine_gap_alignment(similarity, predicted_length, reference_length, gap),
            )
    return _torch_affine_gap_alignment(similarity, predicted_length, reference_length, gap)


def _torch_affine_gap_alignment(
    similarity: Tensor, predicted_length: Tensor, reference_length: Tensor, gap: float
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


def _mapped_coordinates(predicted: Tensor, mapping: Tensor, paired: Tensor) -> Tensor:
    coordinates = predicted.take_along_dim(mapping.clamp(0, predicted.shape[-2] - 1)[..., None], dim=-2)
    return coordinates.masked_fill(~paired[..., None], 0)


def _refine_tm_correspondence(
    reference: Tensor, predicted: Tensor, initial_mapping: Tensor, nucleic_acid: bool, dtype: torch.dtype
) -> Tensor:
    batch = torch.broadcast_shapes(reference.shape[:-2], predicted.shape[:-2], initial_mapping.shape[:-1])
    reference, ref_order, ref_count = _compact_trace(reference.expand(*batch, -1, -1), dtype)
    predicted, model_order, model_count = _compact_trace(predicted.expand(*batch, -1, -1), dtype)
    if not reference.shape[-2] or not predicted.shape[-2]:
        return torch.where(ref_count > 0, reference.new_zeros(batch), float("nan"))

    length = ref_count.to(reference.dtype)
    minimum = torch.minimum(ref_count, model_count).to(reference.dtype)
    cutoff = 1.5 * minimum.pow(0.3) + 3.5
    search_base = torch.as_tensor(tm_length_scale(minimum), device=reference.device)
    search_scale = torch.where(minimum <= 19, 0.168, search_base) + 0.8
    mapping = initial_mapping.expand(*batch, -1).take_along_dim(ref_order, dim=-1)
    inverse = model_order.argsort(dim=-1)
    compact_index = inverse.take_along_dim(mapping.clamp(0, predicted.shape[-2] - 1), dim=-1)
    ref_valid = torch.arange(reference.shape[-2], device=reference.device) < ref_count[..., None]
    invalid = (mapping < 0) | (compact_index >= model_count[..., None]) | ~ref_valid
    mapping = compact_index.masked_fill(invalid | (mapping >= predicted.shape[-2]), -1)
    previous = mapping.cummax(dim=-1).values[..., :-1]
    if bool(((mapping[..., 1:] >= 0) & (mapping[..., 1:] <= previous)).any()):
        raise ValueError("Initial mapping must match observed positions in strictly increasing order")
    score, correspondence = _refine_tm_seed(
        reference, predicted, mapping, ref_count, model_count, search_scale, cutoff, nucleic_acid
    )
    different = (mapping != correspondence).any(dim=-1)
    if bool(different.any()):
        fixed = _score_tm_mapping(
            reference[different], predicted[different], mapping[different], ref_count[different], nucleic_acid
        )
        score[different] = torch.maximum(score[different], fixed)

    # Every model anchor can contribute at most one term to the reference-normalized score.
    can_improve = (minimum >= 3) & (score * length < minimum - torch.finfo(reference.dtype).eps * minimum)
    if bool(can_improve.any()):
        ref, model = reference[can_improve], predicted[can_improve]
        ref_length, model_length = ref_count[can_improve], model_count[can_improve]
        scale, radius = search_scale[can_improve], cutoff[can_improve]
        initial = mapping[can_improve]
        seeds, valid = _gapless_tm_seeds(
            ref, model, ref_length, model_length, scale, radius, initial, correspondence[can_improve]
        )
        previous = score[can_improve]
        rows, offsets = valid[:, :2].nonzero(as_tuple=True)
        if rows.numel():
            gapless = seeds[rows, offsets]
            extra, _ = _refine_tm_seed(
                ref[rows],
                model[rows],
                gapless,
                ref_length[rows],
                model_length[rows],
                scale[rows],
                radius[rows],
                nucleic_acid,
            )
            fixed = _score_tm_mapping(ref[rows], model[rows], gapless, ref_length[rows], nucleic_acid)
            previous.scatter_reduce_(0, rows, torch.maximum(extra, fixed), reduce="amax")

        poses, usable, transforms = _pose_tm_seeds(
            ref, model, ref_length, model_length, scale, radius, initial, seeds, valid
        )
        rows, ranks = usable.nonzero(as_tuple=True)
        if rows.numel():
            pose = poses[rows, ranks]
            extra, _ = _refine_tm_seed(
                ref[rows],
                model[rows],
                pose,
                ref_length[rows],
                model_length[rows],
                scale[rows],
                radius[rows],
                nucleic_acid,
            )
            fixed = _score_tm_mapping(ref[rows], model[rows], pose, ref_length[rows], nucleic_acid)
            previous.scatter_reduce_(0, rows, torch.maximum(extra, fixed), reduce="amax")
        bound = torch.minimum(ref_length, model_length).to(ref.dtype)
        improvable = previous * ref_length < bound - torch.finfo(ref.dtype).eps * bound
        final_scale = _tm_scale(ref_length.to(ref.dtype), nucleic_acid)
        objective, proposed = _objective_tm_seeds(
            ref,
            model,
            ref_length,
            model_length,
            final_scale,
            initial,
            correspondence[can_improve],
            seeds[:, :2],
            valid[:, :2],
            poses,
            usable,
            transforms,
            valid & improvable[:, None],
        )
        rows, ranks = proposed.nonzero(as_tuple=True)
        if rows.numel():
            fit = cast(_RigidFit, tuple(x[rows, ranks] for x in transforms))
            extra = _refine_tm_objective(
                ref[rows],
                model[rows],
                objective[rows, ranks],
                ref_length[rows],
                model_length[rows],
                final_scale[rows],
                fit,
            )
            previous.scatter_reduce_(0, rows, extra, reduce="amax")
        score[can_improve] = previous
    return score


def _score_tm_mapping(
    reference: Tensor, predicted: Tensor, mapping: Tensor, ref_count: Tensor, nucleic_acid: bool
) -> Tensor:
    paired = mapping >= 0
    model = _mapped_coordinates(predicted, mapping, paired)
    length = ref_count.to(reference.dtype)
    score = _tm_score_search(reference, model, paired, _tm_scale(length, nucleic_acid))
    return normalize_alignment_score(score, length)


def _gapless_tm_seeds(
    reference: Tensor,
    predicted: Tensor,
    ref_count: Tensor,
    model_count: Tensor,
    scale: Tensor,
    cutoff: Tensor,
    initial: Tensor,
    correspondence: Tensor,
) -> tuple[Tensor, Tensor]:
    r"""Retain the four highest-ranked gapless offsets in ascending order at ties."""
    length = reference.shape[-2]
    positions = torch.arange(length, device=reference.device)
    minimum = torch.minimum(ref_count, model_count)
    overlap = torch.minimum(minimum, (minimum // 2).clamp_min(5))
    first, last = overlap - ref_count, model_count - overlap
    count = int((last - first).amax()) + 1
    best = scale.new_full((len(scale), 4), -torch.inf)
    selected = first[:, None].expand_as(best)
    chunk = max(1, MAX_ALIGNMENT_FIT_POINTS // (reference.shape[0] * length * 10))
    for begin in range(0, count, chunk):
        offsets = first[:, None] + torch.arange(begin, min(begin + chunk, count), device=reference.device)
        indices = positions + offsets[..., None]
        paired = (indices >= 0) & (indices < model_count[:, None, None]) & (positions < ref_count[:, None, None])
        source = _mapped_coordinates(predicted[:, None], indices, paired)
        scores, _, _ = _gapless_tm_fits(reference[:, None], source, paired, scale[:, None], cutoff[:, None])
        mapping = indices.masked_fill(~paired, -1)
        already_tried = (mapping == initial[:, None]).all(dim=-1) | (mapping == correspondence[:, None]).all(dim=-1)
        scores = scores.amax(dim=-1).masked_fill((offsets > last[:, None]) | already_tried, -torch.inf)
        candidates = torch.cat((best, scores), dim=-1)
        order = candidates.argsort(dim=-1, descending=True, stable=True)[:, :4]
        best = candidates.gather(-1, order)
        selected = torch.cat((selected, offsets), dim=-1).gather(-1, order)

    seeds = positions + selected[..., None]
    paired = (seeds >= 0) & (seeds < model_count[:, None, None]) & (positions < ref_count[:, None, None])
    return seeds.masked_fill(~paired, -1), best.isfinite()


def _gapless_tm_fits(
    reference: Tensor, predicted: Tensor, paired: Tensor, scale: Tensor, cutoff: Tensor
) -> tuple[Tensor, _RigidFit, _RigidFit]:
    r"""Score the full, terminal and central fragment fits of one offset."""
    source, target = predicted.unsqueeze(-3), reference.unsqueeze(-3)
    rank = paired.cumsum(dim=-1).unsqueeze(-2) - 1
    available = paired.sum(dim=-1, keepdim=True)
    offsets = torch.arange(3, device=paired.device)
    weights = [paired.unsqueeze(-2)]
    for divisor in (2, 4, 8):
        width = (available // divisor).clamp_min(4)
        starts = ((available - width).clamp_min(0) * offsets // 2).unsqueeze(-1)
        weights.append((rank >= starts) & (rank < starts + width.unsqueeze(-1)) & paired.unsqueeze(-2))
    initial = rigid_alignment_transform(
        source=source, target=target, weight=torch.cat(weights, dim=-2).to(source), svd_driver=None
    )
    squared = (_apply_fit(source, initial) - target).square().sum(dim=-1)
    radius = scale.clamp(4.5, 8.0)[..., None, None] + 1
    inliers = paired.unsqueeze(-2) & (squared < _tm_inlier_cutoff(squared, paired.unsqueeze(-2), radius).square())
    # A pose based on fewer than three anchors leaves its rotation about the fitted axis undetermined.
    inliers |= paired.unsqueeze(-2) & (available.unsqueeze(-2) == 3)
    refined = rigid_alignment_transform(source=source, target=target, weight=inliers.to(source), svd_driver=None)
    refitted = (_apply_fit(source, refined) - target).square().sum(dim=-1)
    squared = torch.stack((squared, refitted), dim=-2)
    domain = paired[..., None, None, :] & (squared <= cutoff[..., None, None, None].square())
    scores = (1 + squared / scale[..., None, None, None].square()).reciprocal().masked_fill(~domain, 0).sum(dim=-1)
    return scores.flatten(-2), initial, refined


def _pose_tm_seeds(
    reference: Tensor,
    predicted: Tensor,
    ref_count: Tensor,
    model_count: Tensor,
    scale: Tensor,
    cutoff: Tensor,
    initial: Tensor,
    seeds: Tensor,
    valid: Tensor,
) -> tuple[Tensor, Tensor, _RigidFit]:
    r"""Retain distinct gapped correspondences that tie at the screening optimum."""
    ref_size, model_size = reference.shape[-2], predicted.shape[-2]
    refs = torch.arange(ref_size, device=reference.device)
    models = torch.arange(model_size, device=reference.device)
    rows, ranks = valid.nonzero(as_tuple=True)
    proposals = initial.new_full((*valid.shape, 2, ref_size), -1)
    scores = reference.new_full((*valid.shape, 2), -torch.inf)
    rotations = reference.new_zeros((*valid.shape, 3, 3))
    source_centers = reference.new_zeros((*valid.shape, 1, 3))
    target_centers = reference.new_zeros((*valid.shape, 1, 3))
    chunk = max(1, MAX_ALIGNMENT_FIT_POINTS // max(10 * ref_size, model_size * ref_size))
    for batch, rank in zip(rows.split(chunk), ranks.split(chunk), strict=True):
        if not batch.numel():
            continue
        ref, model = reference[batch], predicted[batch]
        mapping = seeds[batch, rank]
        source = _mapped_coordinates(model, mapping, mapping >= 0)
        fit_scores, first, refined = _gapless_tm_fits(ref, source, mapping >= 0, scale[batch], cutoff[batch])
        best = fit_scores.argmax(dim=-1)
        index = (best // 2)[:, None, None, None]
        first = cast(_RigidFit, tuple(x.take_along_dim(index, dim=-3).squeeze(-3) for x in first))
        refined = cast(_RigidFit, tuple(x.take_along_dim(index, dim=-3).squeeze(-3) for x in refined))
        transform = _choose_fit(best % 2 == 0, first, refined)
        rotations[batch, rank], source_centers[batch, rank], target_centers[batch, rank] = transform
        squared = (_apply_fit(model, transform).unsqueeze(-2) - ref.unsqueeze(-3)).square().sum(dim=-1)
        eligible = (models < model_count[batch, None])[:, :, None] & (refs < ref_count[batch, None])[:, None, :]
        similarity = (1 + squared / scale[batch, None, None].square()).reciprocal()
        for j, gap in enumerate((-0.6, 0.0)):
            proposal = _affine_gap_alignment(
                similarity.masked_fill(~eligible, -torch.inf), model_count[batch], ref_count[batch], gap
            )
            index = proposal.clamp_min(0).unsqueeze(-2)
            distances = squared.gather(-2, index).squeeze(-2)
            terms = similarity.gather(-2, index).squeeze(-2)
            paired = (proposal >= 0) & (distances <= cutoff[batch, None].square())
            repeated = (proposal == initial[batch]).all(dim=-1)
            repeated |= ((proposal[:, None] == seeds[batch, :2]).all(dim=-1) & valid[batch, :2]).any(dim=-1)
            proposals[batch, rank, j] = proposal
            scores[batch, rank, j] = terms.masked_fill(~paired, 0).sum(dim=-1).masked_fill(repeated, -torch.inf)
    mappings = proposals.flatten(1, 2)
    return mappings, _tied_tm_mappings(scores.flatten(1), mappings), (rotations, source_centers, target_centers)


def _tied_tm_mappings(scores: Tensor, mappings: Tensor) -> Tensor:
    best = scores.amax(dim=-1, keepdim=True)
    tied = scores.isfinite() & (scores >= best - 1e-12 * best.abs().clamp_min(1))
    order = torch.arange(mappings.shape[1], device=mappings.device)
    same = (mappings[:, :, None] == mappings[:, None, :]).all(dim=-1)
    repeated = (same & tied[:, None, :] & (order[:, None] > order)).any(dim=-1)
    return tied & ~repeated


def _objective_tm_seeds(
    reference: Tensor,
    predicted: Tensor,
    ref_count: Tensor,
    model_count: Tensor,
    scale: Tensor,
    initial: Tensor,
    declared: Tensor,
    gapless: Tensor,
    gapless_valid: Tensor,
    poses: Tensor,
    pose_valid: Tensor,
    transforms: _RigidFit,
    valid: Tensor,
) -> tuple[Tensor, Tensor]:
    r"""Match the full TM objective under the four leading rigid fits."""
    ref_size, model_size = reference.shape[-2], predicted.shape[-2]
    refs = torch.arange(ref_size, device=reference.device)
    models = torch.arange(model_size, device=reference.device)
    rows, ranks = valid.nonzero(as_tuple=True)
    mappings = initial.new_full((*valid.shape, ref_size), -1)
    scores = reference.new_full(valid.shape, -torch.inf)
    chunk = max(1, MAX_ALIGNMENT_FIT_POINTS // (model_size * ref_size))
    for batch, rank in zip(rows.split(chunk), ranks.split(chunk), strict=True):
        if not batch.numel():
            continue
        transform = cast(_RigidFit, tuple(x[batch, rank] for x in transforms))
        projected = _apply_fit(predicted[batch], transform)
        squared = (projected.unsqueeze(-2) - reference[batch].unsqueeze(-3)).square().sum(dim=-1)
        similarity = (1 + squared / scale[batch, None, None].square()).reciprocal()
        eligible = (models < model_count[batch, None])[:, :, None] & (refs < ref_count[batch, None])[:, None, :]
        candidate = _affine_gap_alignment(
            similarity.masked_fill(~eligible, -torch.inf), model_count[batch], ref_count[batch], 0.0
        )
        terms = similarity.gather(-2, candidate.clamp_min(0).unsqueeze(-2)).squeeze(-2)
        repeated = (candidate == initial[batch]).all(dim=-1) | (candidate == declared[batch]).all(dim=-1)
        repeated |= ((candidate[:, None] == gapless[batch]).all(dim=-1) & gapless_valid[batch]).any(dim=-1)
        repeated |= ((candidate[:, None] == poses[batch]).all(dim=-1) & pose_valid[batch]).any(dim=-1)
        mappings[batch, rank] = candidate
        scores[batch, rank] = terms.masked_fill(candidate < 0, 0).sum(dim=-1).masked_fill(repeated, -torch.inf)
    return mappings, _tied_tm_mappings(scores, mappings)


def _refine_tm_objective(
    reference: Tensor,
    predicted: Tensor,
    mapping: Tensor,
    ref_count: Tensor,
    model_count: Tensor,
    scale: Tensor,
    fit: _RigidFit,
) -> Tensor:
    r"""Keep the best full score from two matching and weighted fitting alternations."""
    refs = torch.arange(reference.shape[-2], device=reference.device)
    models = torch.arange(predicted.shape[-2], device=reference.device)
    eligible = (models < model_count[:, None])[:, :, None] & (refs < ref_count[:, None])[:, None, :]
    active = torch.ones_like(ref_count, dtype=torch.bool)
    best = reference.new_zeros(ref_count.shape)
    for step in range(3):
        paired = mapping >= 0
        source = _mapped_coordinates(predicted, mapping, paired)
        score, fit = _weighted_tm_fit(reference, source, paired, scale, fit)
        best = torch.where(active, torch.maximum(best, score), best)
        if step == 2:
            break
        squared = (_apply_fit(predicted, fit).unsqueeze(-2) - reference.unsqueeze(-3)).square().sum(dim=-1)
        similarity = (1 + squared / scale[..., None, None].square()).reciprocal()
        candidate = _affine_gap_alignment(similarity.masked_fill(~eligible, -torch.inf), model_count, ref_count, 0.0)
        active &= (candidate != mapping).any(dim=-1)
        if not bool(active.any()):
            break
        mapping = torch.where(active[:, None], candidate, mapping)
    return normalize_alignment_score(best, ref_count.to(reference.dtype))


def _weighted_tm_fit(
    reference: Tensor, predicted: Tensor, paired: Tensor, scale: Tensor, fit: _RigidFit
) -> tuple[Tensor, _RigidFit]:
    best = torch.full_like(scale, -torch.inf)
    best_fit = fit
    active = torch.ones_like(scale, dtype=torch.bool)
    scale_squared = scale[:, None].square()
    for step in range(33):
        squared = (_apply_fit(predicted, fit) - reference).square().sum(dim=-1)
        terms = (1 + squared / scale_squared).reciprocal().masked_fill(~paired, 0)
        score = terms.sum(dim=-1)
        improved = active & (score > best)
        best_fit = _choose_fit(improved, fit, best_fit)
        if step:
            active &= score - best > 1e-12 * score.abs().clamp_min(1)
        best = torch.where(improved, score, best)
        if step == 32 or not bool(active.any()):
            break
        fit = rigid_alignment_transform(source=predicted, target=reference, weight=terms.square(), svd_driver=None)
    return best, best_fit


def _refine_tm_seed(
    reference: Tensor,
    predicted: Tensor,
    mapping: Tensor,
    ref_count: Tensor,
    model_count: Tensor,
    search_scale: Tensor,
    cutoff: Tensor,
    nucleic_acid: bool,
) -> tuple[Tensor, Tensor]:
    ref_valid = torch.arange(reference.shape[-2], device=reference.device) < ref_count[..., None]
    model_valid = torch.arange(predicted.shape[-2], device=predicted.device) < model_count[..., None]
    eligible = model_valid.unsqueeze(-1) & ref_valid.unsqueeze(-2)
    search_scale_squared = search_scale[..., None, None].square()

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
            mapping = _affine_gap_alignment(
                similarity.masked_fill(~eligible, -float("inf")), model_count, ref_count, gap
            )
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
    length = ref_count.to(reference.dtype)
    score = _tm_score_search(reference, model_pairs, paired, _tm_scale(length, nucleic_acid))
    return normalize_alignment_score(score, length), best_mapping.masked_fill(~paired, -1)


def _fixed_structure_tm_score(first: NDArray, second: NDArray, length: int) -> float:
    r"""Compute TM on fixed pairs whose distances are identifiable from the fitted geometry."""
    if not len(first):
        return float("nan")
    reference = torch.as_tensor(first, dtype=torch.float64)
    predicted = torch.as_tensor(second, dtype=torch.float64)
    fit = torch.ones(len(first), dtype=torch.bool, device=reference.device)
    if not fit_is_resolved(predicted, reference, fit) and not fit_resolves_measurement(
        predicted, reference, fit, fit, pointwise=True
    ):
        return float("nan")
    aligned, centered = fitted_coordinates(predicted, reference, fit)
    positions = np.arange(len(first), dtype=np.int64)
    return float(
        struc.tm_score(_ca_atom_array(centered.numpy()), _ca_atom_array(aligned.numpy()), positions, positions, length)
    )


def _ca_atom_array(coordinates: NDArray) -> struc.AtomArray:
    atom_array: struc.AtomArray = struc.AtomArray(len(coordinates))
    atom_array.coord = np.asarray(coordinates)
    atom_array.element = np.full(len(coordinates), "C")
    atom_array.atom_name = np.full(len(coordinates), "CA")
    atom_array.res_name = np.full(len(coordinates), "ALA")
    atom_array.chain_id = np.full(len(coordinates), "A")
    atom_array.res_id = np.arange(1, len(coordinates) + 1)
    return atom_array
