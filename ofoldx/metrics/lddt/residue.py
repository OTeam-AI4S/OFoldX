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

r"""Residue-aware, symmetry-aware, and inter-chain coordinate lDDT."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from contextlib import suppress
from itertools import product
from math import prod
from typing import Literal, NamedTuple, cast, overload

import torch
from torch import Tensor

from ...modules.backend.oops import MissingOopsKernel, OOpsUnsupportedError, oops_kernel
from ...modules.functional import pairwise_distance
from ..coordinates import check_correspondence, compact_labels, coordinate_dtype, prepare_coordinates
from ..distances import LDDT_THRESHOLDS, move_vmap_batch, strict_contacts

_MAX_COUPLED_TIES = 12
_MAX_DISTANCE_PAIRS = 1_000_000
_oops_inter_residue_lddt_counts = oops_kernel("inter_residue_lddt_counts")


class InterchainLddtResult(NamedTuple):
    r"""Interchain lDDT and integer counts of native and matched atom pairs."""

    score: Tensor
    reference_pairs: Tensor
    matched_pairs: Tensor


@overload
def residue_lddt(
    predicted: Tensor,
    reference: Tensor,
    residue_index: Tensor,
    *,
    atom_mask: Tensor | None = None,
    symmetry_pairs: Tensor | None = None,
    cutoff: float = 15.0,
    return_correspondence: Literal[False] = False,
) -> Tensor: ...


@overload
def residue_lddt(
    predicted: Tensor,
    reference: Tensor,
    residue_index: Tensor,
    *,
    atom_mask: Tensor | None = None,
    symmetry_pairs: Tensor | None = None,
    cutoff: float = 15.0,
    return_correspondence: Literal[True],
) -> tuple[Tensor, Tensor]: ...


def residue_lddt(
    predicted: Tensor,
    reference: Tensor,
    residue_index: Tensor,
    *,
    atom_mask: Tensor | None = None,
    symmetry_pairs: Tensor | None = None,
    cutoff: float = 15.0,
    return_correspondence: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    r"""
    Calculate batched reference-only lDDT across different residues on the inputs' device.

    Coordinates have matching atom axes ``[..., N, 3]`` with broadcastable leading
    dimensions. An optional atom mask broadcasts across the atom and batch axes;
    a pair of atoms enters the reference scope only when both are selected.
    Nonfinite reference atoms do not enter the denominator. Missing prediction
    atoms contribute no preserved contacts. Reference distances must be strictly
    below the cutoff. Near-cutoff contacts are resolved using exact coordinate
    comparisons. Distance errors at 0.5, 1, 2, and 4 Å are included at equality.
    The residue index is an integer label per atom.

    Optional disjoint pairs ``[S, 2]`` can be swapped together within a residue by
    maximizing preserved contacts to atoms with fixed names, even when only one
    side of a pair is observed. Ties are resolved using all reference contacts,
    with exact search for up to twelve interacting tied residues and a
    label-invariant local search for larger groups. The coupled swap must
    preserve the atom mask. When ``return_correspondence`` is set, also return
    predicted coordinates in reference atom order, with the full atom axis and
    the same batch dimensions as the score. Coordinates excluded by the mask
    retain their input values.

    Large CUDA batches that share a reference may use OOps with exact contact
    classification.

    Examples:
        >>> import torch
        >>> from ofoldx.metrics import residue_lddt
        >>> coords = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
        >>> residues = torch.tensor([0, 0, 1])
        >>> residue_lddt(coords + 2.0, coords, residues).item()
        1.0
    """
    dtype = coordinate_dtype(predicted, reference)
    predicted, reference, residue_index, batch = _prepare_lddt_inputs(
        predicted,
        reference,
        residue_index,
        atom_mask=atom_mask,
        symmetry_pairs=symmetry_pairs,
        cutoff=cutoff,
        keep_atom_axis=return_correspondence,
    )
    count, denominator, _ = _count_lddt_contacts(predicted, reference, residue_index, cutoff, batch)
    score = _lddt_score(count, denominator, reference.dtype).to(dtype)
    if return_correspondence:
        return score, predicted.expand(*batch, predicted.shape[-2], 3)
    return score


def interchain_lddt(
    predicted: Tensor,
    reference: Tensor,
    residue_index: Tensor,
    chain_index: Tensor,
    *,
    cutoff: float = 15.0,
) -> InterchainLddtResult:
    r"""
    Score native contacts between different chains under a fixed atom mapping.

    Supply one integer chain label per atom and residue labels unique across
    chains. Each unordered native pair is counted once. A pair is matched when
    both predicted positions are finite. An empty reference contact set yields
    ``NaN`` and zero counts. Cutoffs follow ``residue_lddt``.

    Examples:
        >>> import torch
        >>> from ofoldx.metrics import interchain_lddt
        >>> coords = torch.tensor([[0.0, 0.0, 0.0], [3.5, 0.0, 0.0]])
        >>> result = interchain_lddt(coords + 1.0, coords, torch.tensor([0, 1]), torch.tensor([0, 1]))
        >>> result.score.item(), int(result.reference_pairs.item())
        (1.0, 1)
    """
    if chain_index.shape != (reference.shape[-2],) or chain_index.is_floating_point() or chain_index.is_complex():
        raise ValueError("Interchain lDDT requires one integer chain index per atom")
    dtype = coordinate_dtype(predicted, reference)
    predicted, reference, residue_index, batch = _prepare_lddt_inputs(
        predicted,
        reference,
        residue_index,
        atom_mask=None,
        symmetry_pairs=None,
        cutoff=cutoff,
    )
    count, denominator, matched = _count_lddt_contacts(
        predicted, reference, residue_index, cutoff, batch, chain_index.to(device=reference.device)
    )
    assert matched is not None
    score = _lddt_score(count, denominator, reference.dtype).to(dtype)
    return InterchainLddtResult(score, denominator.expand(batch), matched)


def _lddt_distances(source: Tensor, target: Tensor, cutoff: float) -> Tensor:
    r"""Use scaled norms for cutoffs near the limits of squared distances."""
    band, shift = (500, 600) if source.dtype == torch.float64 else (60, 96)
    if not (cutoff < 2.0**-band or cutoff > 2.0**band):
        return pairwise_distance(source, target)

    # Rescale each norm when squaring could change contact membership.
    delta = source.unsqueeze(-2) - target.unsqueeze(-3)
    magnitude = delta.abs().amax(dim=-1)
    small = (magnitude > 0) & (magnitude < 2.0**-band)
    large = (magnitude > 2.0**band) & torch.isfinite(magnitude)
    up, down = (magnitude.new_tensor(2.0**exponent) for exponent in (shift, -shift))
    scale = torch.where(small, up, torch.where(large, down, 1.0))
    dx, dy, dz = (delta * scale.unsqueeze(-1)).unbind(dim=-1)
    distance = ((dx.square() + dz.square()) + dy.square()).sqrt()
    return distance * torch.where(small, down, torch.where(large, up, 1.0))


def _reference_distance_tiles(
    source: Tensor, target: Tensor, cutoff: float, block: int
) -> Iterator[tuple[slice, Tensor, Tensor]]:
    r"""Refine larger reference tiles once and yield views sized for prediction batches."""
    reference_pairs_per_row = target.shape[-2] * prod(target.shape[:-2])
    rows = block * max(1, _MAX_DISTANCE_PAIRS // (reference_pairs_per_row * block))
    for start in range(0, source.shape[-2], rows):
        end = min(start + rows, source.shape[-2])
        selected = source[..., start:end, :]
        distances = _lddt_distances(selected, target, cutoff)
        contacts = strict_contacts(selected, target, distances, cutoff)
        for offset in range(0, end - start, block):
            stop = min(offset + block, end - start)
            yield slice(start + offset, start + stop), distances[..., offset:stop, :], contacts[..., offset:stop, :]


def _preserved(error: Tensor, contacts: Tensor) -> Tensor:
    r"""Count satisfied thresholds for each source atom."""
    count = error.new_zeros(error.shape[:-1], dtype=torch.int64)
    for tolerance in LDDT_THRESHOLDS:
        count += ((error <= tolerance) & contacts).sum(dim=-1)
    return count


def _shared_observations(value: Tensor, observation_dims: int) -> Tensor | None:
    r"""Return one observation when every batch axis shares it."""
    batch_dims = value.ndim - observation_dims
    if batch_dims < 0 or any(
        value.size(axis) == 0 or (value.size(axis) != 1 and value.stride(axis) != 0) for axis in range(batch_dims)
    ):
        return None
    return value[(0,) * batch_dims]


def _scoped_swaps(scope: Tensor, residue_index: Tensor, pairs: Tensor) -> Tensor:
    r"""Select visible swaps from coupled permutations that preserve the scope."""
    selected = scope[..., pairs]
    inside = selected.all(dim=-1)
    crossing = (selected.any(dim=-1) & ~inside).long()
    groups = compact_labels(residue_index[pairs[:, 0]]).expand_as(crossing)
    blocked = torch.zeros_like(crossing).scatter_add_(-1, groups, crossing)
    return inside & (blocked.gather(-1, groups) == 0)


def _crop_scope(
    predicted: Tensor, reference: Tensor, residue_index: Tensor, scope: Tensor, pairs: Tensor | None
) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
    r"""Compact an atom scope and the symmetry pairs it preserves."""
    selected = scope.nonzero(as_tuple=True)[0]
    if pairs is not None:
        positions = torch.full((scope.numel(),), -1, dtype=torch.long, device=scope.device)
        positions[selected] = torch.arange(selected.numel(), device=scope.device)
        pairs = positions[pairs[_scoped_swaps(scope, residue_index, pairs)]]
    return (
        predicted.index_select(-2, selected),
        reference.index_select(-2, selected),
        residue_index.index_select(0, selected),
        pairs,
    )


def _contact_counts(distance: Tensor, target_distance: Tensor) -> Tensor:
    r"""Count the satisfied lDDT thresholds for each distance."""
    error = (distance - target_distance).abs()
    return sum((error <= tolerance).to(torch.int8) for tolerance in LDDT_THRESHOLDS)


def _field_direction(field: dict[int, tuple[int, int]]) -> int:
    r"""Choose the sign of total preserved thresholds, then the first affected residue pair."""
    vote = sum(hits for hits, _ in field.values())
    if not vote:
        for neighbor in sorted(field):
            hits, matched = field[neighbor]
            vote = hits or matched
            if vote:
                break
    return (vote > 0) - (vote < 0)


def _approximate_tied_swaps(residues: list[int], by_residue: dict[int, list[tuple[int, bool, int, int]]]) -> list[int]:
    r"""Choose a label-invariant starting orientation and improve it by local flips."""
    fields: dict[int, dict[int, tuple[int, int]]] = {residue: {} for residue in residues}
    couplings: dict[int, dict[int, tuple[int, int]]] = {residue: {} for residue in residues}

    def add(field: dict[int, tuple[int, int]], other: int, hits: int, matched: int) -> None:
        before_hits, before_matched = field.get(other, (0, 0))
        field[other] = (before_hits + hits, before_matched + matched)

    # Writing each flip as (1 + sign) / 2 gives unary fields and pair couplings.
    # A relabeling negates that residue's field and each incident coupling.
    for left in residues:
        for right, coupled, hits, matched in by_residue.get(left, ()):
            if coupled:
                add(fields[left], right, hits, matched)
                add(fields[right], left, hits, matched)
                couplings[left][right] = couplings[right][left] = (hits, matched)
            else:
                add(fields[left], right, 2 * hits, 2 * matched)
    root, sign = next(
        ((residue, vote) for residue in residues if (vote := _field_direction(fields[residue]))),
        (residues[0], 1),
    )
    # If every field is zero, reversing all signs leaves every residue-pair count unchanged.
    orientation = {root: sign}
    frontier = [root]
    for residue in frontier:
        for neighbor, (hits, matched) in sorted(couplings[residue].items()):
            if neighbor not in orientation:
                orientation[neighbor] = orientation[residue] * (1 if (hits or matched) > 0 else -1)
                frontier.append(neighbor)
    for _ in range(4):
        changed = False
        for residue in residues:
            field = fields[residue].copy()
            for neighbor, (hits, matched) in couplings[residue].items():
                direction = orientation[neighbor]
                add(field, neighbor, direction * hits, direction * matched)
            vote = _field_direction(field)
            if vote and vote != orientation[residue]:
                orientation[residue] = vote
                changed = True
        if not changed:
            break
    return [residue for residue in residues if orientation[residue] > 0]


def _best_tied_swaps(terms: dict[tuple[int, int, bool], tuple[int, int]]) -> list[int]:
    r"""Maximize preserved contacts separately in each interacting residue component."""
    adjacency: dict[int, set[int]] = defaultdict(set)
    by_residue = defaultdict(list)
    for (left, right, coupled), (preserved, matched) in terms.items():
        if preserved or matched:
            by_residue[left].append((right, coupled, preserved, matched))
            adjacency.setdefault(left, set())
            if coupled:
                adjacency[left].add(right)
                adjacency[right].add(left)

    selected = []
    remaining = set(adjacency)
    while remaining:
        component = {remaining.pop()}
        frontier = list(component)
        for residue in frontier:
            neighbors = adjacency[residue] & remaining
            remaining -= neighbors
            component.update(neighbors)
            frontier.extend(neighbors)
        residues = sorted(component)
        if len(residues) > _MAX_COUPLED_TIES:
            selected.extend(_approximate_tied_swaps(residues, by_residue))
            continue
        variables = {residue: index for index, residue in enumerate(residues)}
        interactions = [
            (
                (min(left, right), max(left, right)),
                variables[left],
                variables[right] if coupled else None,
                hits,
                matched,
            )
            for left in residues
            for right, coupled, hits, matched in by_residue.get(left, ())
        ]
        pairs = {pair: index for index, pair in enumerate(sorted({row[0] for row in interactions}))}
        indexed = [(pairs[pair], left, right, hits, matched) for pair, left, right, hits, matched in interactions]
        best = (0, [0] * (2 * len(pairs)))
        choice = (False,) * len(residues)
        for flags in product((False, True), repeat=len(residues)):
            contributions = [0] * (2 * len(pairs))
            for pair, left, partner, hits, matched in indexed:
                if flags[left] and (partner is None or flags[partner]):
                    contributions[2 * pair] += hits
                    contributions[2 * pair + 1] += matched
            score = (sum(contributions[::2]), contributions)
            if score > best:
                best, choice = score, flags
        selected.extend(residue for residue, flip in zip(residues, choice, strict=True) if flip)
    return selected


@torch.library.custom_op("ofoldx::_resolve_lddt_ties", mutates_args=(), tags=(torch.Tag.cudagraph_unsafe,))
def _resolve_lddt_ties(
    reference: Tensor,
    predicted: Tensor,
    residue_index: Tensor,
    pairs: Tensor,
    tied: Tensor,
    cutoff: float,
) -> Tensor:
    r"""Resolve fixed-name ties with legal residue flips and whole-assembly contact counts."""
    result = torch.zeros_like(tied)
    atoms, frames = reference.shape[-2], prod(tied.shape[:-1])
    if not frames:
        return result
    sites = pairs.flatten()
    active = tied.reshape(frames, -1).any(dim=0).nonzero(as_tuple=True)[0]
    if not active.numel():
        return result
    selected = sites[active]
    batch = tied.shape[:-1]
    alternate = predicted.clone()
    alternate[..., sites, :] = torch.where(
        tied.unsqueeze(-1), predicted[..., pairs.flip(-1).flatten(), :], predicted[..., sites, :]
    )
    observation = predicted.isfinite().all(dim=-1).expand(*batch, atoms)
    alternate_observation = alternate.isfinite().all(dim=-1).expand(*batch, atoms)
    unresolved = torch.zeros_like(observation)
    unresolved[..., sites] = tied
    terms: list[dict[tuple[int, int, bool], tuple[int, int]]] = [{} for _ in range(frames)]
    block = max(1, _MAX_DISTANCE_PAIRS // (frames * atoms))
    tiles = _reference_distance_tiles(reference[..., selected, :], reference, cutoff, block)
    for rows, target_distance, contacts in tiles:
        left = selected[rows]
        groups = residue_index[left, None]
        contacts = contacts & (groups != residue_index) & unresolved[..., left, None]
        coupled = contacts & unresolved.unsqueeze(-2) & (groups < residue_index)
        original, flipped = predicted[..., left, :], alternate[..., left, :]
        hit00 = _contact_counts(_lddt_distances(original, predicted, cutoff), target_distance)
        hit10 = _contact_counts(_lddt_distances(flipped, predicted, cutoff), target_distance)
        match00 = observation[..., left, None] & observation.unsqueeze(-2)
        match10 = alternate_observation[..., left, None] & observation.unsqueeze(-2)
        hits = hit10 - hit00
        matches = match10.to(torch.int8) - match00.to(torch.int8)
        contributions: tuple[tuple[bool, Tensor, Tensor, Tensor], ...]
        if coupled.any():
            hit01 = _contact_counts(_lddt_distances(original, alternate, cutoff), target_distance)
            hit11 = _contact_counts(_lddt_distances(flipped, alternate, cutoff), target_distance)
            # Interactions are the part of changing both residues that neither change explains alone.
            joint_hits = hit11 - hit01 - hits
            match_difference = alternate_observation.to(torch.int8) - observation.to(torch.int8)
            joint_matches = match_difference[..., left, None] * match_difference.unsqueeze(-2)
            contributions = ((False, contacts, hits, matches), (True, coupled, joint_hits, joint_matches))
        else:
            contributions = ((False, contacts, hits, matches),)
        for joint, mask, hits, matches in contributions:
            frame, row, column = (
                (mask & ((hits != 0) | (matches != 0))).reshape(frames, len(left), atoms).nonzero(as_tuple=True)
            )
            if frame.numel():
                entries = torch.stack(
                    (
                        frame,
                        residue_index[left[row]],
                        residue_index[column],
                        hits.reshape(frames, len(left), atoms)[frame, row, column],
                        matches.reshape(frames, len(left), atoms)[frame, row, column],
                    ),
                    dim=-1,
                )
                for frame_index, a, b, hits_now, matches_now in entries.tolist():
                    key = a, b, joint
                    before_hits, before_matches = terms[frame_index].get(key, (0, 0))
                    terms[frame_index][key] = (before_hits + hits_now, before_matches + matches_now)
    orientations = torch.zeros((frames, atoms), dtype=torch.bool)
    for row, frame_terms in enumerate(terms):
        orientations[row, _best_tied_swaps(frame_terms)] = True
    return orientations.to(device=tied.device)[:, residue_index[sites]].reshape_as(tied) & tied


@_resolve_lddt_ties.register_fake
def _fake_resolve_lddt_ties(
    reference: Tensor, predicted: Tensor, residue_index: Tensor, pairs: Tensor, tied: Tensor, cutoff: float
) -> Tensor:
    r"""Describe tie-resolution output for shape tracing."""
    return torch.empty_like(tied)


@_resolve_lddt_ties.register_vmap
def _vmap_resolve_lddt_ties(
    info: object,
    in_dims: tuple[int | None, ...],
    reference: Tensor,
    predicted: Tensor,
    residue_index: Tensor,
    pairs: Tensor,
    tied: Tensor,
    cutoff: float,
) -> tuple[Tensor, int]:
    r"""Apply tie resolution over the mapped batch axis."""
    if in_dims[2] is not None or in_dims[3] is not None:
        inputs = tuple(zip((reference, predicted, residue_index, pairs, tied), in_dims[:5], strict=True))
        size = next(value.size(axis) for value, axis in inputs if axis is not None)
        result = []
        for row in range(size):
            selected = tuple(value if axis is None else value.select(axis, row) for value, axis in inputs)
            result.append(_resolve_lddt_ties(*selected, cutoff))
        return torch.stack(result), 0
    ndim = tied.ndim + int(in_dims[4] is None)
    tied = move_vmap_batch(tied, in_dims[4], ndim)
    return (
        _resolve_lddt_ties(
            move_vmap_batch(reference, in_dims[0], ndim + 1),
            move_vmap_batch(predicted, in_dims[1], ndim + 1),
            residue_index,
            pairs,
            tied,
            cutoff,
        ),
        0,
    )


def _resolve_symmetry(
    reference: Tensor,
    predicted: Tensor,
    residue_index: Tensor,
    pairs: Tensor,
    cutoff: float,
    scope: Tensor | None,
) -> Tensor:
    r"""Choose atom swaps before counting the final contacts."""
    n_atoms = reference.shape[-2]
    batch = torch.broadcast_shapes(reference.shape[:-2], predicted.shape[:-2])
    # Each residue's competing orientation is evaluated only against atoms that have fixed names.
    unordered = pairs.flatten()
    if scope is None:
        symmetric = torch.zeros(n_atoms, dtype=torch.bool, device=reference.device)
        symmetric[unordered] = True
        eligible = None
    else:
        eligible = _scoped_swaps(scope, residue_index, pairs).repeat_interleave(2, dim=-1)
        symmetric = torch.zeros_like(scope)
        symmetric[..., unordered] = eligible
    opposite = pairs.flip(-1).flatten()
    advantage = torch.zeros((*batch, n_atoms), dtype=torch.int64, device=reference.device)
    pairs_per_block = max(1, _MAX_DISTANCE_PAIRS // (2 * n_atoms * prod(batch)))
    pair_coordinates = reference.index_select(-2, unordered)
    tiles = _reference_distance_tiles(pair_coordinates, reference, cutoff, 2 * pairs_per_block)
    for rows, target_distance, contacts in tiles:
        selected = unordered[rows]
        contacts = contacts & ~symmetric.unsqueeze(-2) & (residue_index[selected, None] != residue_index[None, :])
        distance = _lddt_distances(predicted.index_select(-2, selected), predicted, cutoff)
        switched_distance = distance.unflatten(-2, (len(selected) // 2, 2)).flip(-2).flatten(-3, -2)
        first = (distance - target_distance).abs()
        second = (switched_distance - target_distance).abs()
        change = _preserved(second, contacts) - _preserved(first, contacts)
        if eligible is not None:
            change = change.masked_fill(~eligible[..., rows], 0)
        groups = residue_index[selected].expand_as(change)
        advantage = advantage.scatter_add(-1, groups, change)
    # Missing model positions earn zero in either assignment, while their
    # observed partners can still determine which orientation is better.
    advantage = advantage[..., residue_index[unordered]]
    flip, tied = advantage > 0, advantage == 0
    if eligible is not None:
        flip = flip & eligible
        tied = tied & eligible
    original, swapped = predicted[..., unordered, :], predicted[..., opposite, :]
    result = predicted.expand(*batch, n_atoms, 3).index_copy(
        -2, unordered, torch.where(flip[..., None], swapped, original)
    )
    refine = _resolve_lddt_ties(reference.detach(), result.detach(), residue_index, pairs, tied, cutoff)
    final = torch.where((flip | refine)[..., None], swapped, original)
    return predicted.expand(*batch, n_atoms, 3).index_copy(-2, unordered, final)


def _prepare_lddt_inputs(
    predicted: Tensor,
    reference: Tensor,
    residue_index: Tensor,
    *,
    atom_mask: Tensor | None,
    symmetry_pairs: Tensor | None,
    cutoff: float,
    keep_atom_axis: bool = False,
) -> tuple[Tensor, Tensor, Tensor, torch.Size]:
    r"""Prepare coordinate axes, observed scope, and symmetry correspondence."""
    # Keep the requested batch axes without materializing copies of a shared
    # reference during dtype conversion.
    reference_batch = reference.shape[:-2]
    shared_reference = _shared_observations(reference, 2)
    if shared_reference is not None:
        reference = shared_reference
    predicted, reference = prepare_coordinates(predicted, reference)
    check_correspondence(predicted, reference)
    n_atoms = reference.shape[-2]
    if residue_index.shape != (n_atoms,) or residue_index.is_floating_point() or residue_index.is_complex():
        raise ValueError("lDDT requires one integer residue index per atom")
    mask_shape = () if atom_mask is None else atom_mask.shape[:-1]
    batch = torch.broadcast_shapes(predicted.shape[:-2], reference_batch, mask_shape)
    if atom_mask is not None:
        atom_mask = atom_mask.expand(*mask_shape, n_atoms)
    if not n_atoms or not prod(batch):
        return predicted, reference, residue_index, batch

    residue_index = residue_index.to(device=reference.device)
    if symmetry_pairs is not None and symmetry_pairs.numel():
        paired_indices = symmetry_pairs.ndim == 2 and symmetry_pairs.shape[-1] == 2
        if not paired_indices or symmetry_pairs.dtype not in (torch.int32, torch.int64):
            raise ValueError("lDDT symmetry pairs must be integer indices with shape [S, 2]")
        symmetry_pairs = symmetry_pairs.to(device=reference.device, dtype=torch.long)
    else:
        symmetry_pairs = None
    if atom_mask is not None:
        shared_scope = _shared_observations(atom_mask, 1)
        atom_mask = (atom_mask if shared_scope is None else shared_scope).to(device=reference.device, dtype=torch.bool)
        if shared_scope is not None and not keep_atom_axis and not torch.compiler.is_compiling():
            predicted, reference, residue_index, symmetry_pairs = _crop_scope(
                predicted, reference, residue_index, atom_mask, symmetry_pairs
            )
            atom_mask = None
        else:
            # A mask can describe the same observations without changing shapes.
            reference = reference.masked_fill(~atom_mask.unsqueeze(-1), torch.nan)
    if symmetry_pairs is not None and symmetry_pairs.numel():
        residue_index = compact_labels(residue_index)
        predicted = _resolve_symmetry(reference, predicted, residue_index, symmetry_pairs, cutoff, atom_mask)
    return predicted, reference, residue_index, batch


def _count_lddt_contacts(
    predicted: Tensor,
    reference: Tensor,
    residue_index: Tensor,
    cutoff: float,
    batch: torch.Size,
    chain_index: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor | None]:
    r"""Count native pairs and preserved thresholds in bounded distance tiles."""
    n_atoms = reference.shape[-2]
    frames = prod(batch)
    # Keep extreme cutoffs on the shared scaled-distance implementation.
    band = 500 if reference.dtype == torch.float64 else 60
    if (
        chain_index is None
        and reference.ndim == 2
        and reference.is_cuda
        and n_atoms >= 512
        and frames > 1
        and 2.0**-band <= cutoff <= 2.0**band
        and not torch.compiler.is_compiling()
        and not torch._C._are_functorch_transforms_active()
        and not isinstance(_oops_inter_residue_lddt_counts, MissingOopsKernel)
    ):
        with suppress(OOpsUnsupportedError):
            count, denominator = cast(
                tuple[Tensor, Tensor],
                _oops_inter_residue_lddt_counts(
                    predicted.expand(*batch, n_atoms, 3),
                    reference,
                    residue_index.long(),
                    cutoff=cutoff,
                ),
            )
            return count, denominator, None

    count = torch.zeros(batch, device=predicted.device, dtype=torch.int64)
    denominator = torch.zeros(reference.shape[:-2], device=predicted.device, dtype=torch.int64)
    matched = torch.zeros_like(count) if chain_index is not None else None
    if not n_atoms or not frames:
        return count, denominator, matched
    observed = predicted.isfinite().all(dim=-1) if chain_index is not None else None
    block = max(1, _MAX_DISTANCE_PAIRS // (n_atoms * frames))
    for rows, target_distance, contacts in _reference_distance_tiles(reference, reference, cutoff, block):
        contacts = contacts & (residue_index[rows, None] != residue_index[None, :])
        distance = _lddt_distances(predicted[..., rows, :], predicted, cutoff)
        if chain_index is not None:
            contacts &= chain_index[rows, None] < chain_index[None, :]
            assert matched is not None and observed is not None
            matched = matched + (contacts & observed[..., rows, None] & observed.unsqueeze(-2)).sum(dim=(-2, -1))
        count = count + _preserved((distance - target_distance).abs(), contacts).sum(dim=-1)
        denominator = denominator + contacts.sum(dim=(-2, -1))
    return count, denominator, matched


def _lddt_score(count: Tensor, denominator: Tensor, dtype: torch.dtype) -> Tensor:
    r"""Normalize threshold hits by the full native contact domain."""
    return count.to(dtype) / (len(LDDT_THRESHOLDS) * denominator)
