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

r"""Equivalent polymer chain assignment via contact and geometric tie-breaking."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from itertools import batched, combinations, islice, permutations
from math import factorial, prod
from typing import Any

import numpy as np
import torch
from torch import Tensor

from ...data.molecular import AtomSite, EntityType
from ...data.structure import Structure
from ...modules.functional import pairwise_distance
from ...provenance import known
from ..coordinates import coordinate_dtype
from ..superposition.rmsd import aligned_rmsd
from .contact_scores import build_chain_contact_scores, pair_contact_terms, qs_contact_weights, qs_terms
from .polymer import chain_rows, polymer_components_compatible

_DIRECT_EXHAUSTIVE_ASSIGNMENTS = 24
_EXHAUSTIVE_ASSIGNMENTS = 40320
_MAX_CONTACT_TERMS = 20_000
_MAX_GREEDY_CONTACT_BYTES = 8 * 1024**2
_MAX_EXACT_CONTACT_SCORES = 1_000_000
_GEOMETRY_TIE_ATOL = 1e-6
TieFit = Callable[[int, list[dict[str, str]]], tuple[Tensor, Tensor]]
_Signature = tuple[tuple[str, ...], tuple[int | None, ...]]
_ExtensionOption = tuple[str, str, dict[str, str]]


def select_rectangular_mapping(
    names: Sequence[str],
    candidates: dict[str, list[str]],
    required: int,
    scores: Callable[[Sequence[dict[str, str]]], Sequence[Any]],
    choose: Callable[[Sequence[dict[str, str]]], dict[str, str]],
    connected: Callable[[dict[str, str], str, str], bool],
    growth_scores: Callable[[dict[str, str], list[_ExtensionOption]], tuple[Any, Sequence[tuple[Any, ...]]]],
) -> dict[str, str]:
    r"""Select a maximum-cardinality compatible mapping by its structural score."""

    def matchings(index: int, used: set[str], current: dict[str, str]) -> Iterator[dict[str, str]]:
        remaining = required - len(current)
        if not remaining:
            yield current.copy()
            return
        if len(names) - index < remaining or not can_complete_mapping(
            (candidates[name] for name in names[index:]), used, remaining
        ):
            return
        name = names[index]
        for candidate in candidates[name]:
            if candidate not in used:
                current[name] = candidate
                used.add(candidate)
                yield from matchings(index + 1, used, current)
                used.remove(candidate)
                del current[name]
        yield from matchings(index + 1, used, current)

    choices = list(islice(matchings(0, set(), {}), _EXHAUSTIVE_ASSIGNMENTS + 1))
    if len(choices) <= _EXHAUSTIVE_ASSIGNMENTS:
        return choose(choices)
    return _greedy_chain_slots(names, candidates, required, scores, choose, connected, growth_scores)


def can_complete_mapping(options: Iterable[Collection[str]], used: set[str], required: int) -> bool:
    r"""Check if unmatched references can reach the required size without reusing assigned chains."""
    if required == 0:
        return True
    assigned: dict[str, Collection[str]] = {}

    def assign(choices: Collection[str], visited: set[str]) -> bool:
        for candidate in choices:
            if candidate in used or candidate in visited:
                continue
            visited.add(candidate)
            if candidate not in assigned or assign(assigned[candidate], visited):
                assigned[candidate] = choices
                return True
        return False

    return any(assign(choices, set()) and len(assigned) == required for choices in options)


def select_chain_mappings(
    reference: Structure,
    sites: list[AtomSite],
    names: np.ndarray,
    components: np.ndarray,
    nucleic: np.ndarray,
    coordinates: Tensor,
    *,
    model_structures: Sequence[Structure] | None = None,
    tie_fit: TieFit | None = None,
) -> list[dict[str, str]]:
    r"""Select a contact-scored bijection over identically declared polymer chains."""
    system = reference.system
    chain_names = np.array([site.instance for site in sites])
    anchor = np.where(nucleic, names == "C3'", names == "CA")
    groups: dict[tuple[bool, _Signature], list[str]] = defaultdict(list)
    signatures: dict[str, _Signature] = {}
    for chain in np.unique(chain_names):
        instance = system.instance_index([chain])[0]
        if instance < 0:
            continue
        entity = system.instance_entity[instance]
        if not known(system.entity_type_state[entity]) or system.entity_type[entity] != EntityType.POLYMER:
            continue
        rows = chain_names == chain
        signature = chain_signature(reference, str(chain))
        if signature is None:
            continue
        signatures[str(chain)] = signature
        groups[(bool(nucleic[rows][0]), signature)].append(str(chain))
    choices = [group for group in groups.values() if len(group) > 1]
    if not choices or len(coordinates) <= 1:
        return [{} for _ in coordinates[1:]]

    uses_nucleic = any(kind for kind, _ in groups)
    representatives = anchor if uses_nucleic else (names == "CB") | ((names == "CA") & (components == "GLY"))
    axis = {site: idx for idx, site in enumerate(sites)}
    options = {chain: group for group in groups.values() for chain in group}
    labels = sorted(options)
    label_index = {label: i for i, label in enumerate(labels)}
    permutable = [[label_index[label] for label in group] for group in choices]
    identity = [options[label].index(label) for label in labels]
    locked = np.zeros((len(coordinates) - 1, len(labels)), dtype=bool)
    if model_structures is not None:
        if len(model_structures) != len(locked):
            raise ValueError("One structure is required for each coordinate candidate")
        for i, model in enumerate(model_structures):
            for j, label in enumerate(labels):
                if len(options[label]) > 1:
                    locked[i, j] = not _compatible_model_chain(reference, model, label, signatures[label])

    ids = np.flatnonzero(representatives & np.isin(chain_names, labels))
    prefer_geometry = _prefer_geometry(coordinates, sites, chain_names, axis, labels, options, tie_fit)

    n_assignments = [
        prod(factorial(sum(not fixed[chain] for chain in group)) for group in permutable) for fixed in locked
    ]
    if prod(factorial(len(group)) for group in permutable) <= _DIRECT_EXHAUSTIVE_ASSIGNMENTS:
        assignment = _small_search(
            identity,
            permutable,
            labels,
            options,
            sites,
            axis,
            ids,
            chain_names,
            coordinates,
            locked,
            prefer_geometry,
            nucleic=uses_nucleic,
        )
    else:
        references, models = [], []
        for label in labels:
            rows = ids[chain_names[ids] == label]
            references.append(coordinates[0, rows])
            indices = [
                [axis.get(AtomSite(match, sites[i].component, sites[i].atom), -1) for i in rows]
                for match in options[label]
            ]
            index = torch.as_tensor(indices, dtype=torch.long, device=coordinates.device)
            models.append(coordinates[1:, index.clamp_min(0)].masked_fill(index[None, ..., None] < 0, torch.nan))
        number_of_options = [len(options[label]) for label in labels]
        contact_terms = sum(a * b for a, b in combinations(number_of_options, 2))
        if uses_nucleic:
            contact_terms += sum(number_of_options)
        direct = contact_terms > _MAX_CONTACT_TERMS
        exact = np.asarray([count <= _EXHAUSTIVE_ASSIGNMENTS for count in n_assignments])
        assignment = torch.empty((len(locked), len(identity)), dtype=torch.long, device=coordinates.device)
        # One lock pattern per exact batch avoids scoring impossible permutations and bounds the score matrix.
        batches: list[tuple[bool, np.ndarray]] = []
        for fixed in np.unique(locked[exact], axis=0):
            indices = np.flatnonzero(exact & (locked == fixed).all(axis=-1))
            size = max(1, _MAX_EXACT_CONTACT_SCORES // n_assignments[indices[0]])
            batches.extend((True, np.asarray(rows)) for rows in batched(indices, size))
        if (~exact).any():
            batches.append((False, np.flatnonzero(~exact)))

        for use_exact, indices in batches:
            selected = torch.as_tensor(indices, device=coordinates.device)
            selected_models = [model.index_select(0, selected) for model in models]
            selected_locked = locked[indices]

            def prefer_selected(row: int, choices: Tensor, rows: np.ndarray = indices) -> int:
                return prefer_geometry(int(rows[row]), choices)

            if use_exact:
                evaluator = _direct_contact_scores if direct else build_chain_contact_scores
                score = evaluator(selected_models, references, nucleic=uses_nucleic)
                result = _search(
                    identity,
                    permutable,
                    len(indices),
                    coordinates,
                    score,
                    prefer_selected,
                    direct=direct,
                    locked=selected_locked[0],
                )
            else:
                result = _greedy_search(
                    selected_models,
                    references,
                    identity,
                    permutable,
                    selected_locked,
                    prefer_selected,
                    nucleic=uses_nucleic,
                )
            assignment.index_copy_(0, selected, result)
    return [
        {
            label: options[label][choice]
            for label, choice in zip(labels, row, strict=True)
            if options[label][choice] != label
        }
        for row in assignment.tolist()
    ]


def model_contact_weight(coordinates: Tensor, chains: Tensor) -> Tensor:
    r"""Sum inter-chain QS contact weights for each frame in ``coordinates``."""
    acc_dtype = torch.promote_types(coordinates.dtype, torch.float32)
    total = coordinates.new_zeros(len(coordinates), dtype=acc_dtype)
    size = max(1, 1_000_000 // max(1, len(coordinates) * coordinates.shape[1]))
    for start in range(0, coordinates.shape[1], size):
        distance = pairwise_distance(coordinates[:, start : start + size], coordinates)
        same_chain = chains[start : start + size, None] == chains
        total += qs_contact_weights(distance).masked_fill(same_chain, 0).sum(dim=(-2, -1), dtype=acc_dtype)
    return total.to(coordinates.dtype)


def qs_components(
    predicted: Tensor, reference: Tensor, chains: Tensor, model_penalty: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    r"""Accumulate QS terms, including excluded model contacts when supplied."""
    acc_dtype = torch.promote_types(coordinate_dtype(predicted, reference), torch.float32)
    numerator = reference.new_zeros(len(predicted), dtype=acc_dtype)
    denominator = numerator.clone()
    size = max(1, 1_000_000 // max(1, len(predicted) * len(reference)))
    for start in range(0, len(reference), size):
        same = chains[start : start + size, None] == chains
        pred_distance = pairwise_distance(predicted[:, start : start + size], predicted).masked_fill(same, torch.inf)
        ref_distance = pairwise_distance(reference[start : start + size], reference).masked_fill(same, torch.inf)
        matched, total = qs_terms(pred_distance, ref_distance)
        numerator += matched
        denominator += total
    if model_penalty is not None:
        excluded = model_penalty.to(acc_dtype) - model_contact_weight(predicted, chains).to(acc_dtype)
        denominator += excluded.clamp_min(0)
    return numerator, denominator


def qs_score(predicted: Tensor, reference: Tensor, chains: Tensor, model_penalty: Tensor | None = None) -> Tensor:
    r"""Normalize the aggregate QS contact terms."""
    out_dtype = coordinate_dtype(predicted, reference)
    numerator, denominator = qs_components(predicted, reference, chains, model_penalty)
    return (numerator / denominator.clamp_min(torch.finfo(numerator.dtype).tiny)).to(out_dtype)


def mapping_lddt(predicted: Tensor, reference: Tensor) -> Tensor:
    r"""Score 30 Å nucleic anchor lDDT across a batch of candidate chain mappings."""
    out_dtype = coordinate_dtype(predicted, reference)
    acc_dtype = torch.promote_types(out_dtype, torch.float32)
    numerator, denominator = pair_contact_terms(
        predicted[:, None], predicted[:, None], reference, reference, within_chain=True, nucleic=True
    )
    return (numerator[:, 0].to(acc_dtype) / denominator.clamp_min(1).to(acc_dtype)).to(out_dtype)


def mapping_fit(predicted: Tensor, reference: Tensor) -> tuple[Tensor, Tensor]:
    r"""Return observed atom pair counts and aligned heavy-atom RMSDs for candidate chain mappings."""
    paired = predicted.isfinite().all(dim=-1)
    rmsd = aligned_rmsd(predicted, reference, align_mask=paired).nan_to_num(nan=torch.inf)
    return paired.sum(dim=-1), rmsd


def best_geometry_indices(count: Tensor, rmsd: Tensor) -> list[int]:
    r"""Keep the most observed pairs at the best resolved RMSD."""
    complete = count == count.max()
    best = rmsd.masked_fill(~complete, torch.inf).min()
    return (complete & (rmsd <= best + _GEOMETRY_TIE_ATOL)).nonzero(as_tuple=True)[0].tolist()


def chain_signature(structure: Structure, chain: str) -> _Signature | None:
    r"""Return a chain's component identifiers and optional sequence numbers, or ``None`` if absent."""
    system = structure.system
    i = system.instance_index([chain])[0]
    if i < 0:
        return None
    low, high = system.instance_component_ptr[i : i + 2]
    names = tuple(system.text("component", system.component_symbol[low:high]).tolist())
    positions = tuple(
        int(value) if present else None
        for value, present in zip(
            structure.component_sequence_number[low:high],
            known(structure.component_sequence_number_state[low:high]),
            strict=True,
        )
    )
    return names, positions


def _greedy_chain_slots(
    names: Sequence[str],
    candidates: dict[str, list[str]],
    required: int,
    scores: Callable[[Sequence[dict[str, str]]], Sequence[Any]],
    choose: Callable[[Sequence[dict[str, str]]], dict[str, str]],
    connected: Callable[[dict[str, str], str, str], bool],
    growth_scores: Callable[[dict[str, str], list[_ExtensionOption]], tuple[Any, Sequence[tuple[Any, ...]]]],
) -> dict[str, str]:
    r"""Extend each compatible starting pair and choose the best completed mapping."""

    def extensions(mapping: dict[str, str]) -> list[_ExtensionOption]:
        used = set(mapping.values())
        result: list[_ExtensionOption] = []
        for name in names:
            if name in mapping:
                continue
            for candidate in candidates[name]:
                if candidate not in used:
                    trial = {**mapping, name: candidate}
                    remaining = (candidates[other] for other in names if other not in trial)
                    if can_complete_mapping(remaining, used | {candidate}, required - len(trial)):
                        result.append((name, candidate, trial))
        return result

    def extend(mapping: dict[str, str]) -> dict[str, str]:
        while len(mapping) < required:
            options = [
                (name, candidate, trial)
                for name, candidate, trial in extensions(mapping)
                if connected(mapping, name, candidate)
            ]
            if not options:
                break
            old, values = growth_scores(mapping, options)
            index = max(range(len(options)), key=lambda i: values[i])
            if values[index][0] <= old:
                break
            mapping = options[index][2]
        return mapping

    starts = [trial for _, _, trial in extensions({})]
    if required == 1:
        return choose(starts)
    completed = []
    for start in starts:
        current = extend(start)
        while len(current) < required:
            trials = [extend(trial) for _, _, trial in extensions(current)]
            if not trials:
                break
            current = max(zip(trials, scores(trials), strict=True), key=lambda item: item[1])[0]
        if len(current) == required:
            completed.append(current)
    return choose(completed)


def _contact_stats(left: Tensor, right: Tensor) -> tuple[Tensor, Tensor]:
    shape = torch.broadcast_shapes(left.shape[:-2], right.shape[:-2])
    acc_dtype = torch.promote_types(torch.promote_types(left.dtype, right.dtype), torch.float32)
    weight = left.new_zeros(shape, dtype=acc_dtype)
    close = torch.zeros(shape, dtype=torch.int64, device=left.device)
    if not left.shape[-2] or not right.shape[-2]:
        return weight, close.bool()
    size = max(1, 1_000_000 // max(1, prod(shape)))
    width = min(right.shape[-2], max(1, size // max(1, left.shape[-2])))
    height = max(1, size // max(1, width))
    for start in range(0, left.shape[-2], height):
        for end in range(0, right.shape[-2], width):
            distance = pairwise_distance(left[..., start : start + height, :], right[..., end : end + width, :])
            weight += qs_contact_weights(distance).sum(dim=(-2, -1), dtype=acc_dtype)
            close += (distance <= 8).sum(dim=(-2, -1))
    return weight, close >= 3


class _GreedyContacts:
    def __init__(self, references: Sequence[Tensor], models: Sequence[Tensor], identity: list[int], *, nucleic: bool):
        self.nucleic = nucleic
        self.references = references
        self.models = models
        self.factors: dict[tuple[int, int], tuple[Tensor, ...]] = {}
        self.cached_bytes = 0
        self.pairs = [
            (left, right)
            for left in range(len(references))
            for right in range(left if nucleic else left + 1, len(references))
        ]
        acc_dtype = torch.promote_types(coordinate_dtype(*models, *references), torch.float32)
        self.reference_penalty = references[0].new_zeros((), dtype=acc_dtype)
        self.model_penalty = references[0].new_zeros(models[0].shape[0], dtype=acc_dtype)
        self.reference_contacts = references[0].new_zeros((), dtype=torch.int64)
        for left, right in self.pairs:
            factor = self.factor(left, right)
            if nucleic:
                self.reference_contacts += factor[1]
            else:
                self.reference_penalty += factor[2]
                self.model_penalty += factor[3][:, identity[left], identity[right]]

    def factor(self, left: int, right: int) -> tuple[Tensor, ...]:
        key = (left, right)
        if key in self.factors:
            return self.factors[key]
        reference, other = self.references[left], self.references[right]
        model, other_model = self.models[left], self.models[right]
        matched, total = pair_contact_terms(
            model, other_model, reference, other, within_chain=left == right, nucleic=self.nucleic
        )
        factor: tuple[Tensor, ...]
        if self.nucleic:
            factor = (matched, total)
        else:
            ref_weight, ref_adjacent = _contact_stats(reference, other)
            model_weight, model_adjacent = _contact_stats(model.unsqueeze(2), other_model.unsqueeze(1))
            factor = (matched, total, ref_weight, model_weight, ref_adjacent, model_adjacent)
        size = sum(value.nbytes for value in factor)
        # Greedy rounds revisit every pair. Eviction in that access pattern can discard each factor before its reuse.
        if self.cached_bytes + size <= _MAX_GREEDY_CONTACT_BYTES:
            self.factors[key] = factor
            self.cached_bytes += size
        return factor

    def score_batch(self, mapping: Tensor) -> tuple[Tensor, Tensor]:
        numerator = self.reference_penalty.new_zeros(mapping.shape[0])
        denominator = (
            self.reference_contacts.to(numerator.dtype).expand_as(numerator).clone()
            if self.nucleic
            else (self.reference_penalty + self.model_penalty[0]).expand_as(numerator).clone()
        )
        for left, right in self.pairs:
            factor = self.factor(left, right)
            active = (mapping[:, left] >= 0) & (mapping[:, right] >= 0)
            a, b = mapping[:, left].clamp_min(0), mapping[:, right].clamp_min(0)
            key = (0, a) if left == right else (0, a, b)
            numerator += factor[0][key].to(numerator.dtype).masked_fill(~active, 0)
            if not self.nucleic:
                difference = factor[1][key] - factor[2] - factor[3][key]
                denominator += difference.masked_fill(~active, 0)
        return numerator, denominator

    def extensions_batch(
        self, mapping: Tensor, chain: int, choices: Tensor, numerator: Tensor, denominator: Tensor
    ) -> tuple[Tensor, Tensor]:
        inter = numerator.new_zeros((mapping.shape[0], len(choices)))
        change = torch.zeros_like(inter)
        for other in range(mapping.shape[1]):
            if other == chain:
                continue
            left, right = sorted((chain, other))
            factor = self.factor(left, right)
            assigned = mapping[:, other]
            values = assigned.clamp_min(0)[:, None]
            key = (0, choices[None, :], values) if chain == left else (0, values, choices[None, :])
            matched = factor[0][key].to(numerator.dtype)
            active = assigned[:, None] >= 0
            if self.nucleic:
                inter += matched.masked_fill(~active, 0)
            else:
                connected = active & factor[4] & factor[5][key]
                inter += matched.masked_fill(~connected, 0)
                difference = factor[1][key] - factor[2] - factor[3][key]
                change += difference.masked_fill(~connected, 0)
        if self.nucleic:
            single = self.factor(chain, chain)[0][0, choices].to(numerator.dtype)
            return single[None, :] + inter, inter > 0
        new_score = (numerator[:, None] + inter) / (denominator[:, None] + change).clamp_min(
            torch.finfo(numerator.dtype).tiny
        )
        old_score = numerator / denominator.clamp_min(torch.finfo(numerator.dtype).tiny)
        return new_score, (inter > 0) & (new_score > old_score[:, None])


def _direct_contact_scores(
    models: Sequence[Tensor], references: Sequence[Tensor], *, nucleic: bool
) -> Callable[[Tensor], Tensor]:
    r"""Use bounded coordinate batches if storing the pair contributions would be too expensive."""
    reference = torch.cat(list(references), dim=0)
    chains = torch.repeat_interleave(
        torch.arange(len(references), device=reference.device),
        torch.as_tensor([len(chain) for chain in references], device=reference.device),
    )

    def score(assignments: Tensor) -> Tensor:
        batch = torch.arange(assignments.shape[0], device=reference.device)[:, None]
        coordinates = torch.cat([chain[batch, assignments[..., i]] for i, chain in enumerate(models)], dim=-2).flatten(
            0, 1
        )
        if nucleic:
            result = mapping_lddt(coordinates, reference)
        else:
            result = qs_score(coordinates, reference, chains)
        return result.reshape(assignments.shape[:2])

    return score


def _prefer_geometry(
    coordinates: Tensor,
    sites: list[AtomSite],
    chain_names: np.ndarray,
    axis: dict[AtomSite, int],
    labels: list[str],
    options: dict[str, list[str]],
    tie_fit: TieFit | None = None,
) -> Callable[[int, Tensor], int]:
    r"""Rank tied contacts by observed atom coverage and whole-complex heavy-atom RMSD."""
    device = coordinates.device
    polymer = torch.as_tensor(np.isin(chain_names, labels), device=device)
    fixed = (polymer & coordinates[0].isfinite().all(dim=-1)).nonzero(as_tuple=True)[0]
    reference = coordinates[0, fixed]
    full_size = len(fixed)
    projections: list[tuple[int, Tensor, Tensor]] = []

    def score(model: int, choices: Tensor) -> tuple[Tensor, Tensor]:
        if tie_fit is not None:
            mappings = [
                {label: options[label][choice] for label, choice in zip(labels, row, strict=True)}
                for row in choices.tolist()
            ]
            return tie_fit(model, mappings)
        indices = fixed.expand(len(choices), -1).clone()
        for i, rows, mapped in projections:
            indices[:, rows] = mapped[choices[:, i]]
        prediction = coordinates[model + 1, indices.clamp_min(0)].masked_fill(indices[..., None] < 0, torch.nan)
        return mapping_fit(prediction, reference)

    def choose(model: int, choices: Tensor) -> int:
        if not full_size:
            return 0
        if tie_fit is None and not projections:
            observed = fixed.cpu().numpy()
            for i, label in enumerate(labels):
                if len(options[label]) == 1:
                    continue
                rows = np.flatnonzero(chain_names[observed] == label)
                if not len(rows):
                    continue
                mapped = [
                    [axis.get(AtomSite(match, sites[j].component, sites[j].atom), -1) for j in observed[rows]]
                    for match in options[label]
                ]
                projections.append((i, torch.as_tensor(rows, device=device), torch.as_tensor(mapped, device=device)))
            if not projections:
                return 0
        assignment_keys = choices.tolist()
        canonical = min(range(len(assignment_keys)), key=assignment_keys.__getitem__)
        count, rmsd = score(model, choices[canonical : canonical + 1])
        if bool((count == full_size) & (rmsd <= _GEOMETRY_TIE_ATOL)):
            return canonical
        chunk_size = max(1, 1_000_000 // full_size)
        observations, distances = zip(*(score(model, chunk) for chunk in choices.split(chunk_size)), strict=True)
        count, rmsd = torch.cat(observations), torch.cat(distances)
        return min(best_geometry_indices(count, rmsd), key=assignment_keys.__getitem__)

    return choose


def _best_contact_mapping(
    assignments: Tensor,
    scores: Tensor,
    prefer_geometry: Callable[[int, Tensor], int],
) -> Tensor:
    r"""Choose by geometry only among globally tied contact scores."""
    index = scores.argmax(dim=-1)
    batch = torch.arange(len(scores), device=scores.device)
    best = assignments[batch, index]
    maximum = scores[batch, index]
    # Normalized contact scores also compare coordinates stored in single precision.
    tolerance = torch.finfo(torch.float32).eps
    tied = scores >= maximum[:, None] - tolerance
    tied[batch, index] = False
    for row in tied.any(dim=-1).nonzero(as_tuple=True)[0].tolist():
        alternatives = assignments[row, tied[row]]
        alternatives = alternatives[(alternatives != best[row]).any(dim=-1)]
        if len(alternatives):
            choices = torch.cat((best[row, None], alternatives))
            best[row] = choices[prefer_geometry(row, choices)]
    return best


def _exact_assignments(
    identity: list[int], groups: list[list[int]], locked: Sequence[bool] | None = None
) -> Iterator[list[int]]:
    assignment = identity.copy()

    def generate(index: int) -> Iterator[list[int]]:
        if index == len(groups):
            yield assignment.copy()
            return
        group = [chain for chain in groups[index] if locked is None or not locked[chain]]
        for order in permutations(identity[chain] for chain in group):
            for chain, option in zip(group, order, strict=True):
                assignment[chain] = option
            yield from generate(index + 1)

    yield from generate(0)


def _greedy_search(
    models: Sequence[Tensor],
    references: Sequence[Tensor],
    identity: list[int],
    groups: list[list[int]],
    locked: np.ndarray,
    prefer_geometry: Callable[[int, Tensor], int],
    *,
    nucleic: bool,
) -> Tensor:
    results = []
    for model_index, pinned in enumerate(locked):
        contacts = _GreedyContacts(
            references, [model[model_index : model_index + 1] for model in models], identity, nucleic=nucleic
        )
        results.append(_greedy_sample(contacts, identity, groups, pinned, model_index, prefer_geometry))
    return torch.stack(results)


def _greedy_sample(
    contacts: _GreedyContacts,
    identity: list[int],
    groups: list[list[int]],
    pinned: np.ndarray,
    model_index: int,
    prefer_geometry: Callable[[int, Tensor], int],
) -> Tensor:
    grouped = {chain for group in groups for chain in group}
    all_groups = [*groups, *([chain] for chain in range(len(identity)) if chain not in grouped)]
    group_by_chain = {chain: group for group in all_groups for chain in group}
    device = contacts.reference_penalty.device
    chains = torch.as_tensor([chain for group in all_groups for chain in group for _ in group], device=device)
    choices = torch.as_tensor(
        [option for group in all_groups for _ in group for option in range(len(group))], device=device
    )

    def available(mapping: Tensor, chain: int, options: Tensor) -> Tensor:
        group = group_by_chain[chain]
        used = (mapping[:, group, None] == options[None, None, :]).any(dim=1)
        reserved = [identity[index] for index in group if pinned[index] and index != chain]
        if reserved:
            used |= torch.isin(options, torch.as_tensor(reserved, device=device))[None, :]
        if pinned[chain]:
            used |= options[None, :] != identity[chain]
        return (mapping[:, chain, None] < 0) & ~used

    def seeds(mapping: Tensor) -> Tensor:
        return torch.cat(
            [
                available(mapping, chain, torch.arange(len(group_by_chain[chain]), device=device))
                for group in all_groups
                for chain in group
            ],
            dim=1,
        )

    def extend(mapping: Tensor) -> Tensor:
        while True:
            numerator, denominator = contacts.score_batch(mapping)
            scores = []
            for group in all_groups:
                options = torch.arange(len(group), device=device)
                for chain in group:
                    value, valid = contacts.extensions_batch(mapping, chain, options, numerator, denominator)
                    scores.append(value.masked_fill(~(valid & available(mapping, chain, options)), -torch.inf))
            values = torch.cat(scores, dim=1)
            selected = values.argmax(dim=1)
            active = torch.isfinite(values.gather(1, selected[:, None])[:, 0])
            if not bool(active.any()):
                return mapping
            rows = active.nonzero(as_tuple=True)[0]
            mapping[rows, chains[selected[rows]]] = choices[selected[rows]]

    initial = torch.full((1, len(identity)), -1, dtype=torch.long, device=device)
    valid = seeds(initial)[0]
    starts = initial.expand(int(valid.sum()), -1).clone()
    starts[torch.arange(len(starts), device=device), chains[valid]] = choices[valid]
    chunk = max(1, 1_000_000 // (len(chains) * len(identity)))
    complete = []
    final_scores = []
    for batch in starts.split(chunk):
        mapping = extend(batch)
        while bool((mapping < 0).any()):
            valid = seeds(mapping)
            if not bool(valid.any()):
                break
            rows, columns = valid.nonzero(as_tuple=True)
            trials = mapping[rows].clone()
            trials[torch.arange(len(trials), device=device), chains[columns]] = choices[columns]
            trials = extend(trials)
            numerator, denominator = contacts.score_batch(trials)
            trial_scores = numerator / denominator.clamp_min(1e-30)
            scores = numerator.new_full(valid.shape, -torch.inf)
            scores[rows, columns] = trial_scores
            selected = scores.argmax(dim=1)
            active = torch.isfinite(scores.gather(1, selected[:, None])[:, 0])
            index = torch.full(valid.shape, -1, dtype=torch.long, device=device)
            index[rows, columns] = torch.arange(len(trials), device=device)
            mapping[active] = trials[index[active, selected[active]]]
        numerator, denominator = contacts.score_batch(mapping)
        final_scores.append(numerator / denominator.clamp_min(1e-30))
        complete.append(mapping)
    best = _best_contact_mapping(
        torch.cat(complete).unsqueeze(0),
        torch.cat(final_scores).unsqueeze(0),
        lambda _, choices: prefer_geometry(model_index, choices),
    )
    return best[0]


def _search(
    identity: list[int],
    groups: list[list[int]],
    batch: int,
    like: Tensor,
    score: Callable[[Tensor], Tensor],
    prefer_geometry: Callable[[int, Tensor], int],
    *,
    direct: bool,
    locked: np.ndarray,
) -> Tensor:
    r"""Score all permutations for a batch sharing the same locked chains."""
    choices = torch.as_tensor(list(_exact_assignments(identity, groups, locked)), device=like.device)
    assignments = choices.expand(batch, -1, -1)
    chunk = 4 if direct else 128
    scores = torch.cat([score(variants) for variants in assignments.split(chunk, dim=1)], dim=1)
    return _best_contact_mapping(assignments, scores, prefer_geometry)


def _small_search(
    identity: list[int],
    groups: list[list[int]],
    labels: list[str],
    options: dict[str, list[str]],
    sites: list[AtomSite],
    axis: dict[AtomSite, int],
    ids: np.ndarray,
    chain_names: np.ndarray,
    coordinates: Tensor,
    locked: np.ndarray,
    prefer_geometry: Callable[[int, Tensor], int],
    *,
    nucleic: bool,
) -> Tensor:
    r"""Score small spaces in the original atom and summation order."""
    fixed = coordinates[0, ids]
    _, rep_chains = np.unique(chain_names[ids], return_inverse=True)
    chains = torch.as_tensor(rep_chains, device=coordinates.device)
    label_order = torch.as_tensor(identity, device=coordinates.device)
    pinned = torch.as_tensor(locked, device=coordinates.device)
    assignments = [
        assignment for mask in np.unique(locked, axis=0) for assignment in _exact_assignments(identity, groups, mask)
    ]
    scores = []
    for assignment in assignments:
        mapping = {label: options[label][choice] for label, choice in zip(labels, assignment, strict=True)}
        rows = [axis.get(AtomSite(mapping[sites[i].instance], sites[i].component, sites[i].atom), -1) for i in ids]
        index = torch.as_tensor(rows, device=coordinates.device)
        models = coordinates[1:, index.clamp_min(0)].masked_fill(index[None, :, None] < 0, torch.nan)
        if nucleic:
            score = mapping_lddt(models, fixed)
        else:
            score = qs_score(models, fixed, chains)
        choices = torch.as_tensor(assignment, device=coordinates.device)
        scores.append(score.masked_fill(~((choices == label_order) | ~pinned).all(dim=-1), -torch.inf))
    variants = torch.as_tensor(assignments, device=coordinates.device).expand(len(coordinates) - 1, -1, -1)
    return _best_contact_mapping(variants, torch.stack(scores, dim=-1), prefer_geometry)


def _compatible_model_chain(reference: Structure, model: Structure, label: str, expected: _Signature) -> bool:
    observed = chain_signature(model, label)
    if observed == expected:
        return True
    return (
        observed is not None
        and None not in expected[1]
        and observed[1] == expected[1]
        and polymer_components_compatible(model, chain_rows(model, label), reference, chain_rows(reference, label))
    )
