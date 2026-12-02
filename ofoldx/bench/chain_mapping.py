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

r"""Choose equivalent polymer chain mappings for native FoldBench scoring."""

from collections import OrderedDict, defaultdict
from collections.abc import Callable, Iterator, Sequence
from itertools import batched, combinations, islice, permutations
from math import factorial, prod

import numpy as np
import torch
from torch import Tensor

from ..data.molecular import AtomSite
from ..data.structure import Structure
from ..modules.functional import pairwise_distance
from ..provenance import known
from .chain_contact_scores import _pair_terms, _qs_terms, build_chain_contact_scores
from .geometry_targets import _chain_rows
from .polymer_matching import polymer_components_compatible

_DIRECT_EXHAUSTIVE_ASSIGNMENTS = 24
_EXHAUSTIVE_ASSIGNMENTS = 40320
_MAX_CONTACT_TERMS = 20_000


def select_rectangular_mapping(names, candidates, required, scores, connected, growth_scores):
    """Select a maximum-cardinality compatible mapping by its structural score."""

    def matchings(index, used, current):
        if len(current) + len(names) - index < required:
            return
        if index == len(names):
            if len(current) == required:
                yield current.copy()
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
        return max(zip(choices, scores(choices), strict=True), key=lambda item: item[1])[0]
    return _greedy_chain_slots(names, candidates, required, scores, connected, growth_scores)


def _greedy_chain_slots(names, candidates, required, scores, connected, growth_scores):
    """Extend each compatible starting pair and choose the best completed mapping."""

    def viable(mapping):
        assigned = {candidate: name for name, candidate in mapping.items()}
        fixed = set(assigned)

        def assign(name, visited):
            for candidate in candidates[name]:
                if candidate in fixed or candidate in visited:
                    continue
                visited.add(candidate)
                if candidate not in assigned or assign(assigned[candidate], visited):
                    assigned[candidate] = name
                    return True
            return False

        for name in names:
            if name not in mapping:
                assign(name, set())
        return len(assigned) >= required

    def extensions(mapping):
        used = set(mapping.values())
        result = []
        for name in names:
            if name in mapping:
                continue
            for candidate in candidates[name]:
                if candidate not in used:
                    trial = {**mapping, name: candidate}
                    if viable(trial):
                        result.append((name, candidate, trial))
        return result

    def extend(mapping):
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
        return max(zip(starts, scores(starts), strict=True), key=lambda item: item[1])[0]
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
    return max(zip(completed, scores(completed), strict=True), key=lambda item: item[1])[0]


def _model_contact_weight(coordinates: Tensor, chains: Tensor) -> Tensor:
    total = coordinates.new_zeros(len(coordinates))
    size = max(1, 1_000_000 // max(1, len(coordinates) * coordinates.shape[1]))
    for start in range(0, coordinates.shape[1], size):
        distance = pairwise_distance(coordinates[:, start : start + size], coordinates)
        contact = (distance < 12) & (chains[start : start + size, None] != chains)
        weight = (-2 * ((distance - 5).clamp_min(0) / 4.28).square()).exp()
        total += weight.masked_fill(~contact, 0).sum(dim=(-2, -1))
    return total


def _qs_components(reference: Tensor, models: Tensor, chains: Tensor, model_penalty: Tensor) -> tuple[Tensor, Tensor]:
    numerator = reference.new_zeros(len(models))
    denominator = numerator.clone()
    size = max(1, 1_000_000 // max(1, len(models) * len(reference)))
    for start in range(0, len(reference), size):
        same = chains[start : start + size, None] == chains
        ref_distance = pairwise_distance(reference[start : start + size], reference).masked_fill(same, torch.inf)
        model_distance = pairwise_distance(models[:, start : start + size], models).masked_fill(same, torch.inf)
        matched, total = _qs_terms(ref_distance, model_distance)
        numerator += matched
        denominator += total
    denominator += (model_penalty - _model_contact_weight(models, chains)).clamp_min(0)
    return numerator, denominator


def _qs_with_model_penalty(reference: Tensor, models: Tensor, chains: Tensor, model_penalty: Tensor) -> Tensor:
    numerator, denominator = _qs_components(reference, models, chains, model_penalty)
    return numerator / denominator.clamp_min(torch.finfo(numerator.dtype).tiny)


def _qs_score(reference: Tensor, models: Tensor, chains: Tensor) -> Tensor:
    numerator = reference.new_zeros(len(models))
    denominator = numerator.clone()
    block = max(1, 1_000_000 // (len(models) * len(reference)))
    for start in range(0, len(reference), block):
        end = start + block
        same_chain = chains[start:end, None] == chains
        ref_distance = pairwise_distance(reference[start:end], reference).masked_fill(same_chain, torch.inf)
        distance = pairwise_distance(models[:, start:end], models).masked_fill(same_chain, torch.inf)
        matched, total = _qs_terms(ref_distance, distance)
        numerator += matched
        denominator += total
    return numerator / denominator.clamp_min(torch.finfo(numerator.dtype).tiny)


def _mapping_lddt(reference: Tensor, models: Tensor) -> Tensor:
    numerator, denominator = _pair_terms(
        reference, reference, models[:, None], models[:, None], within_chain=True, nucleic=True
    )
    return numerator[:, 0].to(reference.dtype) / denominator.clamp_min(1)


def _contact_stats(left: Tensor, right: Tensor) -> tuple[Tensor, Tensor]:
    shape = torch.broadcast_shapes(left.shape[:-2], right.shape[:-2])
    weight = left.new_zeros(shape)
    close = torch.zeros(shape, dtype=torch.int64, device=left.device)
    size = max(1, 1_000_000 // max(1, prod(shape)))
    width = min(right.shape[-2], max(1, size // max(1, left.shape[-2])))
    height = max(1, size // max(1, width))
    for start in range(0, left.shape[-2], height):
        for end in range(0, right.shape[-2], width):
            distance = pairwise_distance(left[..., start : start + height, :], right[..., end : end + width, :])
            contact = distance < 12
            contribution = (-2 * ((distance - 5).clamp_min(0) / 4.28).square()).exp()
            weight += contribution.masked_fill(~contact, 0).sum(dim=(-2, -1))
            close += (distance <= 8).sum(dim=(-2, -1))
    return weight, close >= 3


class _GreedyContacts:
    def __init__(self, references: Sequence[Tensor], models: Sequence[Tensor], identity: list[int], *, nucleic: bool):
        self.nucleic = nucleic
        self.references = references
        self.models = models
        self.factors: OrderedDict[tuple[int, int], tuple[Tensor, ...]] = OrderedDict()
        self.cached_terms = 0
        self.pairs = [
            (left, right)
            for left in range(len(references))
            for right in range(left if nucleic else left + 1, len(references))
        ]
        self.reference_penalty = references[0].new_zeros(())
        self.model_penalty = references[0].new_zeros(models[0].shape[0])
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
            self.factors.move_to_end(key)
            return self.factors[key]
        reference, other = self.references[left], self.references[right]
        model, other_model = self.models[left], self.models[right]
        matched, total = _pair_terms(
            reference, other, model, other_model, within_chain=left == right, nucleic=self.nucleic
        )
        factor: tuple[Tensor, ...]
        if self.nucleic:
            factor = (matched, total)
        else:
            ref_weight, ref_adjacent = _contact_stats(reference, other)
            model_weight, model_adjacent = _contact_stats(model.unsqueeze(2), other_model.unsqueeze(1))
            factor = (matched, total, ref_weight, model_weight, ref_adjacent, model_adjacent)
        size = sum(value.numel() for value in factor)
        while self.factors and self.cached_terms + size > _MAX_CONTACT_TERMS:
            _, removed = self.factors.popitem(last=False)
            self.cached_terms -= sum(value.numel() for value in removed)
        if size <= _MAX_CONTACT_TERMS:
            self.factors[key] = factor
            self.cached_terms += size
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
    references: Sequence[Tensor], models: Sequence[Tensor], *, nucleic: bool
) -> Callable[[Tensor], Tensor]:
    """Use bounded coordinate batches if storing the pair contributions would be too expensive."""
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
            result = _mapping_lddt(reference, coordinates)
        else:
            result = _qs_score(reference, coordinates, chains)
        return result.reshape(assignments.shape[:2])

    return score


def _improve(
    best: Tensor,
    best_score: Tensor,
    assignments: Tensor,
    score: Callable[[Tensor], Tensor],
    tolerance: float,
) -> tuple[Tensor, Tensor]:
    scores = score(assignments)
    maximum = scores.amax(dim=1, keepdim=True)
    # Algebraically equivalent assignments can differ by rounding in the contact sums.
    index = (scores >= maximum - tolerance).to(torch.int64).argmax(dim=1)
    batch = torch.arange(len(best), device=best.device)
    preference = scores[batch, index]
    improved = preference > best_score + tolerance
    return torch.where(improved[:, None], assignments[batch, index], best), torch.where(
        improved, preference, best_score
    )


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
    references: Sequence[Tensor],
    models: Sequence[Tensor],
    identity: list[int],
    groups: list[list[int]],
    locked: np.ndarray,
    *,
    nucleic: bool,
) -> Tensor:
    results = []
    for model_index, pinned in enumerate(locked):
        contacts = _GreedyContacts(
            references, [model[model_index : model_index + 1] for model in models], identity, nucleic=nucleic
        )
        results.append(_greedy_sample(contacts, identity, groups, pinned))
    return torch.as_tensor(results, dtype=torch.long, device=references[0].device)


def _greedy_sample(
    contacts: _GreedyContacts, identity: list[int], groups: list[list[int]], pinned: np.ndarray
) -> list[int]:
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
    best_value = -1.0
    best_mapping = identity.copy()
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
        scores = numerator / denominator.clamp_min(1e-30)
        selected = int(scores.argmax())
        if float(scores[selected]) > best_value:
            best_value = float(scores[selected])
            best_mapping = mapping[selected].tolist()
    return best_mapping


def _search(
    identity: list[int],
    groups: list[list[int]],
    batch: int,
    like: Tensor,
    score: Callable[[Tensor], Tensor],
    *,
    direct: bool,
    locked: np.ndarray,
) -> Tensor:
    label_order = torch.as_tensor(identity, device=like.device)
    best = label_order.expand(batch, -1)
    pinned = torch.as_tensor(locked, device=like.device)

    def valid_scores(assignments: Tensor) -> Tensor:
        permitted = ((assignments == label_order) | ~pinned[:, None]).all(dim=-1)
        return score(assignments).masked_fill(~permitted, -torch.inf)

    best_score = valid_scores(best[:, None])[:, 0]
    chunk = 4 if direct else 128
    for fixed in np.unique(locked, axis=0):
        for group_batch in batched(_exact_assignments(identity, groups, fixed), chunk):
            variants = torch.as_tensor(group_batch, device=like.device).expand(batch, -1, -1)
            best, best_score = _improve(best, best_score, variants, valid_scores, 0.0)
    return best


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
    *,
    nucleic: bool,
) -> Tensor:
    """Score small spaces in the original atom and summation order."""
    fixed = coordinates[0, ids]
    _, rep_chains = np.unique(chain_names[ids], return_inverse=True)
    chains = torch.as_tensor(rep_chains, device=coordinates.device)
    label_order = torch.as_tensor(identity, device=coordinates.device)
    best = label_order.expand(len(coordinates) - 1, -1)
    pinned = torch.as_tensor(locked, device=coordinates.device)
    best_score = coordinates.new_full((len(best),), -torch.inf)
    assignments = (
        assignment for mask in np.unique(locked, axis=0) for assignment in _exact_assignments(identity, groups, mask)
    )
    for assignment in assignments:
        mapping = {label: options[label][choice] for label, choice in zip(labels, assignment, strict=True)}
        rows = [axis.get(AtomSite(mapping[sites[i].instance], sites[i].component, sites[i].atom), -1) for i in ids]
        index = torch.as_tensor(rows, device=coordinates.device)
        models = coordinates[1:, index.clamp_min(0)].masked_fill(index[None, :, None] < 0, torch.nan)
        if nucleic:
            score = _mapping_lddt(fixed, models)
        else:
            score = _qs_score(fixed, models, chains)
        choices = torch.as_tensor(assignment, device=coordinates.device)
        better = (score > best_score) & ((choices == label_order) | ~pinned).all(dim=-1)
        best = torch.where(better[:, None], choices, best)
        best_score = torch.where(better, score, best_score)
    return best


_Signature = tuple[tuple[str, ...], tuple[int | None, ...]]


def _chain_signature(structure: Structure, chain: str) -> _Signature | None:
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


def _compatible_model_chain(reference: Structure, model: Structure, label: str, expected: _Signature) -> bool:
    observed = _chain_signature(model, label)
    if observed == expected:
        return True
    return (
        observed is not None
        and None not in expected[1]
        and observed[1] == expected[1]
        and polymer_components_compatible(reference, _chain_rows(reference, label), model, _chain_rows(model, label))
    )


def select_chain_mappings(
    reference: Structure,
    sites: list[AtomSite],
    names: np.ndarray,
    components: np.ndarray,
    nucleic: np.ndarray,
    coordinates: Tensor,
    *,
    model_structures: Sequence[Structure] | None = None,
) -> tuple[Tensor, list[dict[str, str]]]:
    """Select a contact-scored bijection over identically declared polymer chains."""
    system = reference.system
    chain_names = np.array([site.instance for site in sites])
    anchor = np.where(nucleic, names == "C3'", names == "CA")
    observed = reference.coordinate_mask[system.atom_index(sites)]
    groups: dict[tuple[bool, _Signature], list[str]] = defaultdict(list)
    signatures: dict[str, _Signature] = {}
    for chain in np.unique(chain_names):
        rows = chain_names == chain
        if (anchor & rows & observed).sum() < 4:
            continue
        signature = _chain_signature(reference, str(chain))
        if signature is None:
            continue
        signatures[str(chain)] = signature
        groups[(bool(nucleic[rows][0]), signature)].append(str(chain))
    choices = [group for group in groups.values() if len(group) > 1]
    if not choices or len(coordinates) <= 1:
        return coordinates, [{} for _ in coordinates[1:]]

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
    if not len(ids):
        return coordinates, [{} for _ in coordinates[1:]]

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
        for use_exact in (True, False):
            indices = np.flatnonzero(exact == use_exact)
            if not len(indices):
                continue
            selected = torch.as_tensor(indices, device=coordinates.device)
            selected_models = [model.index_select(0, selected) for model in models]
            selected_locked = locked[indices]
            if use_exact:
                evaluator = _direct_contact_scores if direct else build_chain_contact_scores
                score = evaluator(references, selected_models, nucleic=uses_nucleic)
                result = _search(
                    identity, permutable, len(indices), coordinates, score, direct=direct, locked=selected_locked
                )
            else:
                result = _greedy_search(
                    references, selected_models, identity, permutable, selected_locked, nucleic=uses_nucleic
                )
            assignment.index_copy_(0, selected, result)
    mappings = [
        {
            label: options[label][choice]
            for label, choice in zip(labels, row, strict=True)
            if options[label][choice] != label
        }
        for row in assignment.tolist()
    ]
    index = torch.as_tensor(
        [
            [
                axis.get(AtomSite(mapping.get(site.instance, site.instance), site.component, site.atom), -1)
                for site in sites
            ]
            for mapping in mappings
        ],
        device=coordinates.device,
    )
    batch = torch.arange(len(index), device=coordinates.device)[:, None]
    mapped = coordinates[1:][batch, index.clamp_min(0)].masked_fill(index[..., None] < 0, torch.nan)
    return torch.cat((coordinates[:1], mapped), dim=0), mappings
