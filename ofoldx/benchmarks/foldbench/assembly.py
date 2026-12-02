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

r"""FoldBench monomer and whole-assembly lDDT and rigid-complex evaluation."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from contextlib import nullcontext
from itertools import batched
from typing import NamedTuple

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import Tensor

from ...data.molecular import AtomSite, EntityType
from ...data.structure import Structure
from ...metrics.correspondence.chains import (
    TieFit,
    best_geometry_indices,
    chain_signature,
    mapping_fit,
    mapping_lddt,
    model_contact_weight,
    qs_components,
    qs_score,
    select_chain_mappings,
    select_rectangular_mapping,
)
from ...metrics.correspondence.contact_scores import qs_contact_weights, qs_terms
from ...metrics.correspondence.polymer import (
    chain_rows,
    coordinates_on_axis,
    mapped_polymer_sites,
    observed_atom_mask,
    polymer_atom_indices,
    polymer_atoms,
    polymer_component_pairs,
)
from ...metrics.correspondence.symmetry import allowed_atom_swaps, symmetric_atom_pairs
from ...metrics.lddt import interchain_lddt, lddt, residue_lddt
from ...metrics.superposition import aligned_rmsd, gdt_ts, tm_score, tm_score_realigned
from ...metrics.superposition.rigid import centered_coordinates, cross_covariance, measured_rmsd, paired_observations
from ...modules.functional import pairwise_distance
from ...modules.geometry import proper_svd_rotation, rotate_vectors
from ...provenance import known
from .scope import GeometryScope
from .stereochemistry import evaluate_ensemble_stereochemistry

_RIGID_METRICS = ("rmsd", "gdt_ts", "tm_score")
_MAX_RIGID_SEARCH_POINTS = 8_000_000


class AssemblyGeometry(NamedTuple):
    r"""Whole-assembly polymer scores, stereochemistry violation counts, chain mappings, and interface lDDTs."""

    scores: list[dict[str, float]]
    stereo: dict[str, list[int]]
    mappings: list[dict[str, str]]
    interface_scores: dict[tuple[str, ...], list[dict[str, float | int]]]


@torch.inference_mode()
def score_monomer_coordinates(
    scope: GeometryScope,
    models: Tensor,
    reference: Tensor,
    *,
    monomer_alignment: tuple[Tensor, Tensor] | None = None,
) -> tuple[int, dict[str, Tensor]]:
    r"""Score monomer anchors in declared chain order."""
    anchors = np.flatnonzero(scope.anchors)
    positions = scope.reference.component_sequence_number[scope.residue[anchors]]
    order = np.argsort(positions, kind="stable")
    anchor = torch.as_tensor(anchors[order], device=models.device)
    model_anchor, reference_anchor = models[:, anchor], reference[anchor]
    if not len(reference_anchor):
        unavailable = models.new_full((len(models),), float("nan"))
        values = dict.fromkeys(("rmsd", "lddt_anchor", "gdt_ts", "tm_score"), unavailable)
        count = torch.zeros(len(models), dtype=torch.long, device=models.device)
        values["n_matched_anchor"] = count
        if scope.target.chain_types[0] == "protein":
            values.update(n_matched_ca=count, rmsd_ca=unavailable, lddt_ca=unavailable)
        return 0, values

    matched = torch.isfinite(model_anchor).all(dim=-1)
    count = matched.sum(dim=-1)
    rmsd = aligned_rmsd(model_anchor, reference_anchor, align_mask=matched)
    rmsd = rmsd.masked_fill(count < 3, float("nan"))
    nucleic = scope.target.chain_types[0] != "protein"
    if monomer_alignment is None:
        tm = tm_score(model_anchor, reference_anchor, nucleic_acid=nucleic)
    else:
        trace, mapping = monomer_alignment
        mapping_order = torch.as_tensor(order, device=mapping.device)
        tm = tm_score_realigned(
            trace,
            reference_anchor,
            initial_mapping=mapping[..., mapping_order],
            nucleic_acid=nucleic,
        )
    values = {
        "n_matched_anchor": count,
        "rmsd": rmsd,
        "lddt_anchor": lddt(model_anchor, reference_anchor),
        "gdt_ts": gdt_ts(model_anchor, reference_anchor),
        "tm_score": tm,
    }
    if scope.target.chain_types[0] == "protein":
        values.update(n_matched_ca=count, rmsd_ca=rmsd, lddt_ca=values["lddt_anchor"])
    return len(reference_anchor), values


@torch.inference_mode()
def evaluate_assembly_geometry(
    reference: Structure,
    models: Sequence[Structure],
    device: torch.device,
    stereo: dict | None,
    *,
    rigid: bool = False,
    interfaces: Sequence[tuple[str, ...]] = (),
    score_lddt: bool = True,
) -> AssemblyGeometry:
    r"""Match each assembly once and compute the requested polymer scores."""
    atoms, residue, names, nucleic, chains = polymer_atoms(reference)
    if not len(atoms):
        metrics: tuple[str, ...] = ("lddt",) if score_lddt else ()
        if rigid:
            metrics += _RIGID_METRICS
        return AssemblyGeometry([dict.fromkeys(metrics, float("nan")) for _ in models], {}, [{} for _ in models], {})

    system = reference.system
    refs = system.component_refs(residue)
    sites = [AtomSite(ref.instance, ref.component, name) for ref, name in zip(refs, names.tolist(), strict=True)]
    components = system.text("component", system.component_symbol[residue])
    elements = system.atomic_number[atoms]
    chain_names = system.text("instance", system.instance_symbol[np.unique(chains)]).tolist()
    selected = [
        _model_chain_slots(reference, model, chain_names, sites, atoms, residue, names, nucleic, chains, device)
        for model in models
    ]
    slots = [slot for slot, _ in selected]

    xyz = [coordinates_on_axis(reference, atoms, observed_only=True)]
    observed = np.isfinite(xyz[0]).all(axis=-1)
    projected = []
    for model, slot in zip(models, slots, strict=True):
        mapping = {name: slot.get(name, "") for name in chain_names}
        model_sites = mapped_polymer_sites(model, reference, sites, mapping)
        indices = polymer_atom_indices(model, model_sites, nucleic, elements, reference_observed=observed)
        projected.append(indices)
        xyz.append(coordinates_on_axis(model, indices, elements=elements))

    observations = np.stack(xyz)
    coordinates = torch.tensor(observations, device=device)
    symmetry = symmetric_atom_pairs(reference, atoms, residue)
    assignments: list[dict[str, str]] = [{} for _ in models]
    pending = [i for i, (_, optimized) in enumerate(selected) if not optimized]
    if pending:
        indices = torch.as_tensor([0, *(i + 1 for i in pending)], device=device)
        tie_fit = (
            _chemical_chain_tie_fit(
                reference,
                [models[i] for i in pending],
                [slots[i] for i in pending],
                sites,
                residue,
                elements,
                nucleic,
                observed,
                coordinates[0],
                symmetry,
            )
            if len(symmetry)
            else None
        )
        mappings = select_chain_mappings(
            reference, sites, names, components, nucleic, coordinates.index_select(0, indices), tie_fit=tie_fit
        )
        for i, mapping in zip(pending, mappings, strict=True):
            assignments[i] = mapping

    needs_coordinates = rigid or score_lddt or bool(interfaces) or stereo is not None
    mappings = []
    for i, (model, slot, assignment) in enumerate(zip(models, slots, assignments, strict=True)):
        mapping = {}
        for name in chain_names:
            actual = slot.get(assignment.get(name, name), "")
            if actual != name:
                mapping[name] = actual
        mappings.append(mapping)
        if assignment and needs_coordinates:
            model_sites = mapped_polymer_sites(model, reference, sites, mapping)
            projected[i] = polymer_atom_indices(model, model_sites, nucleic, elements, reference_observed=observed)
            coordinates[i + 1] = torch.as_tensor(
                coordinates_on_axis(model, projected[i], elements=elements), device=device
            )
    if not needs_coordinates:
        return AssemblyGeometry([{} for _ in models], {}, mappings, {})

    anchors = np.where(nucleic, names == "C3'", names == "CA")
    matched = _matched_model_chains(reference, models, mappings, assignments, observations, anchors, chains)
    mapped = torch.as_tensor(matched, device=device).index_select(1, torch.as_tensor(chains, device=device))
    scores = (
        _complex_rigid_scores(
            coordinates,
            mapped,
            anchors & np.isfinite(observations[0]).all(axis=-1),
            nucleic,
            chains,
            system.text("instance", system.instance_symbol[chains]),
            reference.component_sequence_number[residue],
        )
        if rigid
        else [{} for _ in models]
    )

    residues = _lddt_residue_index(reference, residue, chains, device)
    evidence: dict[str, list[int]] = {}
    if stereo is not None:
        coordinates, evidence = evaluate_ensemble_stereochemistry(
            reference,
            models,
            mappings,
            coordinates,
            observations,
            atoms,
            residue,
            names,
            nucleic,
            chains,
            elements,
            projected,
            stereo,
        )
    if not (score_lddt or interfaces):
        return AssemblyGeometry(scores, evidence, mappings, {})

    predicted = coordinates[1:].masked_fill(~mapped[..., None], torch.nan)
    allowed = np.asarray(
        [
            allowed_atom_swaps(model, indices[symmetry], residue[symmetry[:, 0]])
            for model, indices in zip(models, projected)
        ]
    )
    pairs = torch.as_tensor(symmetry, device=device)
    lddt_values, resolved = _lddt_by_swaps(
        predicted, coordinates[0], residues, pairs, allowed, keep_correspondence=bool(interfaces)
    )
    if score_lddt:
        for row, value in zip(scores, lddt_values.tolist(), strict=True):
            row["lddt"] = value

    interface_scores = {}
    if interfaces:
        assert resolved is not None
        chain_ids = torch.as_tensor(chains, device=device)
        for target in interfaces:
            selected_chains = torch.as_tensor(np.isin(chains, system.instance_index(target)), device=device)
            interface_scores[target] = _score_chain_pair_lddt(
                resolved, coordinates[0], residues, chain_ids, selected_chains
            )
    return AssemblyGeometry(scores, evidence, mappings, interface_scores)


def _model_chain_slots(
    reference: Structure,
    model: Structure,
    names: Sequence[str],
    sites: Sequence[AtomSite],
    atoms: np.ndarray,
    residue: np.ndarray,
    atom_names: np.ndarray,
    nucleic: np.ndarray,
    chains: np.ndarray,
    device: torch.device,
) -> tuple[dict[str, str], bool]:
    r"""Assign reference chains to chemically compatible model chains."""
    system = model.system
    entities = system.instance_entity
    polymer = known(system.entity_type_state[entities]) & (system.entity_type[entities] == EntityType.POLYMER)
    model_names = system.text("instance", system.instance_symbol[polymer]).tolist()
    names = sorted(names)
    model_names.sort()
    signatures = {name: chain_signature(reference, name) for name in names}
    model_signatures = {name: chain_signature(model, name) for name in model_names}
    candidates: dict[str, list[str]] = {}
    exact: set[tuple[str, str]] = set()
    candidate_signatures: dict[str, set[tuple | None]] = defaultdict(set)
    weights = np.zeros((len(names), len(model_names)), dtype=np.int64)
    scale = min(weights.shape) + 1
    for i, name in enumerate(names):
        expected = signatures[name]
        expected_rows = chain_rows(reference, name)
        candidates[name] = []
        for j, candidate in enumerate(model_names):
            complete = model_signatures[candidate] == expected
            if (
                not complete
                and polymer_component_pairs(model, chain_rows(model, candidate), reference, expected_rows) is None
            ):
                continue
            candidates[name].append(candidate)
            candidate_signatures[candidate].add(expected)
            if complete:
                exact.add((name, candidate))
            weights[i, j] = scale**2 + scale * complete + (name == candidate)

    ref_indices, model_indices = linear_sum_assignment(weights, maximize=True)
    slots = {names[i]: model_names[j] for i, j in zip(ref_indices, model_indices, strict=True) if weights[i, j]}
    if len(model_names) == len(slots) and all(len(group) == 1 for group in candidate_signatures.values()):
        return slots, False
    return (
        _select_chain_slots(
            reference,
            model,
            names,
            candidates,
            slots,
            exact,
            sites,
            atoms,
            residue,
            atom_names,
            nucleic,
            chains,
            device,
        ),
        True,
    )


def _select_chain_slots(
    reference: Structure,
    model: Structure,
    names: Sequence[str],
    candidates: dict[str, list[str]],
    baseline: dict[str, str],
    exact: set[tuple[str, str]],
    sites: Sequence[AtomSite],
    atoms: np.ndarray,
    residue: np.ndarray,
    atom_names: np.ndarray,
    nucleic: np.ndarray,
    chains: np.ndarray,
    device: torch.device,
) -> dict[str, str]:
    r"""Score all compatible one-to-one mappings, including extra model chains."""
    required = len(baseline)
    elements = reference.system.atomic_number[atoms]
    rows = {name: np.flatnonzero(np.asarray([site.instance == name for site in sites])) for name in names}
    symmetry = symmetric_atom_pairs(reference, atoms, residue)
    swap_rows = {name: np.flatnonzero(np.isin(symmetry[:, 0], selected)) for name, selected in rows.items()}
    swap_residue = residue[symmetry[:, 0]]
    projected = {}
    projected_swaps = {}
    ref_observed = observed_atom_mask(reference, atoms)
    for name in names:
        selected = rows[name]
        local_pairs = np.searchsorted(selected, symmetry[swap_rows[name]])
        for candidate in candidates[name]:
            model_sites = mapped_polymer_sites(model, reference, [sites[i] for i in selected], {name: candidate})
            indices = polymer_atom_indices(
                model, model_sites, nucleic[selected], elements[selected], reference_observed=ref_observed[selected]
            )
            projected[name, candidate] = coordinates_on_axis(model, indices, elements=elements[selected])
            projected_swaps[name, candidate] = indices[local_pairs]

    ref = torch.as_tensor(coordinates_on_axis(reference, atoms, observed_only=True), device=device)
    residue_index = _lddt_residue_index(reference, residue, chains, device)
    components = reference.system.text("component", reference.system.component_symbol[residue])
    symmetry_pairs = torch.as_tensor(symmetry, device=device)
    candidate_swaps = {}
    uses_nucleic = bool(nucleic.any())
    anchors = (atom_names == "CB") | ((atom_names == "CA") & (components == "GLY"))
    if uses_nucleic:
        anchors = np.where(nucleic, atom_names == "C3'", atom_names == "CA")
    anchor = torch.as_tensor(anchors, device=device)
    chain_index = torch.as_tensor(chains[anchors], device=device)
    ref_anchor = ref[anchor]

    model_penalty = ref.new_zeros(())
    if not uses_nucleic and len(names) > 1:
        model_atoms, model_residue, model_atom_names, _, model_chains = polymer_atoms(model)
        model_components = model.system.text("component", model.system.component_symbol[model_residue])
        model_anchor = (model_atom_names == "CB") | ((model_atom_names == "CA") & (model_components == "GLY"))
        model_xyz = torch.as_tensor(coordinates_on_axis(model, model_atoms[model_anchor]), device=device)
        model_chain = torch.as_tensor(model_chains[model_anchor], device=device)
        model_penalty = model_contact_weight(model_xyz[None], model_chain)[0]

    def exact_count(mapping: dict[str, str]) -> int:
        return sum(pair in exact for pair in mapping.items())

    def mapping_coordinates(batch: Sequence[dict[str, str]]) -> Tensor:
        values = np.full((len(batch), len(sites), 3), np.nan, dtype=np.float64)
        for i, choice in enumerate(batch):
            for name, candidate in choice.items():
                values[i, rows[name]] = projected[name, candidate]
        return torch.as_tensor(values, device=device)

    def mapping_swaps(batch: Sequence[dict[str, str]]) -> np.ndarray:
        allowed = np.ones((len(batch), len(symmetry)), dtype=bool)
        for frame, mapping in enumerate(batch):
            for pair in mapping.items():
                swaps = swap_rows[pair[0]]
                if not len(swaps):
                    continue
                if pair not in candidate_swaps:
                    candidate_swaps[pair] = allowed_atom_swaps(model, projected_swaps[pair], swap_residue[swaps])
                allowed[frame, swaps] = candidate_swaps[pair]
        return allowed

    def structural_scores(
        batch: Sequence[dict[str, str]], *, include_lddt: bool = True
    ) -> tuple[list[float], list[float]]:
        contacts: list[float] = []
        lddts: list[float] = []
        uses_lddt = not uses_nucleic and len(names) == 1
        for group in batched(batch, 16):
            predictions = mapping_coordinates(group)
            if include_lddt or uses_lddt:
                allowed = mapping_swaps(group)
                lddt_tensor, _ = _lddt_by_swaps(predictions, ref, residue_index, symmetry_pairs, allowed)
                lddt_scores = lddt_tensor.nan_to_num().tolist()
                if include_lddt:
                    lddts.extend(lddt_scores)
                if uses_lddt:
                    contacts.extend(lddt_scores)
                    continue
            if uses_nucleic:
                score = mapping_lddt(predictions[:, anchor], ref_anchor).tolist()
            else:
                score = qs_score(predictions[:, anchor], ref_anchor, chain_index, model_penalty).tolist()
            contacts.extend(score)
        return contacts, lddts

    def scores(batch: Sequence[dict[str, str]]) -> list[tuple[int, float, float]]:
        contacts, lddts = structural_scores(batch)
        return [
            (exact_count(mapping), contact, lddt_value)
            for mapping, contact, lddt_value in zip(batch, contacts, lddts, strict=True)
        ]

    has_observations = bool(ref.isfinite().all(dim=-1).any())

    def choose(batch: Sequence[dict[str, str]]) -> dict[str, str]:
        contacts, _ = structural_scores(batch, include_lddt=False)
        ranks = [(exact_count(mapping), contact) for mapping, contact in zip(batch, contacts, strict=True)]
        best_index = max(range(len(batch)), key=ranks.__getitem__)
        best = batch[best_index]
        exact_matches, contact = ranks[best_index]
        tolerance = torch.finfo(torch.float32).eps
        tied = [
            batch[i]
            for i, (count, score) in enumerate(ranks)
            if i != best_index and count == exact_matches and score >= contact - tolerance
        ]
        if not tied or not has_observations:
            return best
        choices = [best, *tied]
        counts, distances = zip(
            *(
                _mapping_fit_by_swaps(
                    mapping_coordinates(group), ref, residue_index, symmetry_pairs, mapping_swaps(group)
                )
                for group in batched(choices, 16)
            ),
            strict=True,
        )
        count, rmsd = torch.cat(counts), torch.cat(distances)
        eligible = best_geometry_indices(count, rmsd)
        return choices[min(eligible, key=lambda i: tuple(sorted(choices[i].items())))]

    anchor_rows = {name: rows[name][anchors[rows[name]]] for name in names}
    max_anchors = max((len(value) for value in anchor_rows.values()), default=0)

    def padded(value: Tensor) -> Tensor:
        result = ref.new_full((max_anchors, 3), torch.nan)
        result[: len(value)] = value
        return result

    ref_chains = {name: padded(ref[index]) for name, index in anchor_rows.items()}
    model_chains = {
        (name, candidate): padded(torch.as_tensor(projected[name, candidate][anchors[rows[name]]], device=device))
        for name in names
        for candidate in candidates[name]
    }

    def connected(mapping: dict[str, str], name: str, candidate: str) -> bool:
        if not uses_nucleic:
            return True
        for other, other_candidate in mapping.items():
            reference_distance = pairwise_distance(ref_chains[name], ref_chains[other])
            model_distance = pairwise_distance(model_chains[name, candidate], model_chains[other, other_candidate])
            if bool(((reference_distance < 30) & ((reference_distance - model_distance).abs() < 4)).any()):
                return True
        return False

    def growth_scores(
        mapping: dict[str, str], options: list[tuple[str, str, dict[str, str]]]
    ) -> tuple[float, list[tuple[float, float]]]:
        if uses_nucleic:
            old_list, _ = structural_scores([mapping], include_lddt=False)
            contacts, lddts = structural_scores([trial for _, _, trial in options])
            return old_list[0], list(zip(contacts, lddts, strict=True))
        values = np.full((1, len(sites), 3), np.nan, dtype=np.float64)
        for name, candidate in mapping.items():
            values[0, rows[name]] = projected[name, candidate]
        model_coordinates = torch.as_tensor(values, device=device)[:, anchor]
        old_numerator, old_denominator = qs_components(model_coordinates, ref_anchor, chain_index, model_penalty)
        old_score = old_numerator / old_denominator.clamp_min(torch.finfo(old_numerator.dtype).tiny)
        old: float | None = None
        other_names = list(mapping)
        result: list[tuple[float, float]] = []
        batch_size = max(1, 1_000_000 // max(1, len(mapping) * max_anchors**2))
        for group in batched(options, batch_size):
            reference_left = torch.stack([ref_chains[name] for name, _, _ in group])[:, None]
            model_left = torch.stack([model_chains[name, candidate] for name, candidate, _ in group])[:, None]
            reference_right = torch.stack([ref_chains[name] for name in other_names])[None]
            model_right = torch.stack([model_chains[name, mapping[name]] for name in other_names])[None]
            ref_distance = pairwise_distance(reference_left, reference_right)
            model_distance = pairwise_distance(model_left, model_right)
            adjacent = ((ref_distance <= 8).sum(dim=(-2, -1)) >= 3) & ((model_distance <= 8).sum(dim=(-2, -1)) >= 3)
            matched, total = qs_terms(model_distance, ref_distance)
            ref_penalty = qs_contact_weights(ref_distance).sum(dim=(-2, -1))
            model_penalty_pair = qs_contact_weights(model_distance).sum(dim=(-2, -1))
            increment = matched.masked_fill(~adjacent, 0).sum(dim=-1)
            change = (total - ref_penalty - model_penalty_pair).masked_fill(~adjacent, 0).sum(dim=-1)
            score = (old_numerator + 2 * increment) / (old_denominator + 2 * change).clamp_min(
                torch.finfo(old_numerator.dtype).tiny
            )
            score = score.masked_fill(increment <= 0, -torch.inf)
            if old is None:
                old, *step_values = torch.cat((old_score, score)).tolist()
            else:
                step_values = score.tolist()
            result.extend((value, 0.0) for value in step_values)
        assert old is not None
        return old, result

    mapping = select_rectangular_mapping(names, candidates, required, scores, choose, connected, growth_scores)
    if mapping == baseline:
        return mapping
    return choose((mapping, baseline))


def _matched_model_chains(
    reference: Structure,
    models: Sequence[Structure],
    mappings: Sequence[dict[str, str]],
    assignments: Sequence[dict[str, str]],
    observations: np.ndarray,
    anchors: np.ndarray,
    chains: np.ndarray,
) -> np.ndarray:
    r"""Include short polymer chains when their declared residue correspondence is known."""
    system = reference.system
    chain_names = system.text("instance", system.instance_symbol)
    active_chains = np.unique(chains)
    anchored = {
        chain_names[chain]: np.isfinite(observations[:, anchors & (chains == chain)]).all(axis=-1).sum(axis=-1) >= 4
        for chain in active_chains
    }
    matched = np.zeros((len(models), len(chain_names)), dtype=bool)
    for chain in active_chains:
        name = str(chain_names[chain])
        model_names = [mapping.get(name, name) for mapping in mappings]
        slots = [assignment.get(name, name) for assignment in assignments]
        matched[:, chain] = [anchored[name][0] and anchored[slot][i + 1] for i, slot in enumerate(slots)]
        if matched[:, chain].all():
            continue
        expected = chain_signature(reference, name)
        if expected is None or None in expected[1] or len(expected[1]) != len(set(expected[1])):
            continue
        for index in np.flatnonzero(~matched[:, chain]):
            model = models[index]
            model_name = model_names[index]
            actual = chain_signature(model, model_name)
            if actual is None:
                continue
            model_system = model.system
            entity = model_system.instance_entity[model_system.instance_index([model_name])[0]]
            if (
                not known(model_system.entity_type_state[entity])
                or model_system.entity_type[entity] != EntityType.POLYMER
            ):
                continue
            matched[index, chain] = (
                actual == expected
                or polymer_component_pairs(model, chain_rows(model, model_name), reference, chain_rows(reference, name))
                is not None
            )
    return matched


def _lddt_residue_index(reference: Structure, residue: np.ndarray, chains: np.ndarray, device: torch.device) -> Tensor:
    r"""Order residue-pair tie breakers by the declared reference identities."""
    system = reference.system
    pointer = system.instance_component_ptr
    order = np.argsort(system.text("instance", system.instance_symbol), kind="stable")
    sizes = np.diff(pointer)[order]
    starts = np.empty_like(sizes)
    starts[order] = sizes.cumsum() - sizes
    return torch.as_tensor(starts[chains] + (residue - pointer[chains]), device=device)


def _lddt_by_swaps(
    predicted: Tensor,
    reference: Tensor,
    residue: Tensor,
    pairs: Tensor,
    allowed: np.ndarray,
    *,
    keep_correspondence: bool = False,
) -> tuple[Tensor, Tensor | None]:
    r"""Score together predictions that share the same chemically allowed swaps."""
    if not len(pairs) or not len(predicted):
        score, coordinates = residue_lddt(
            predicted, reference, residue, symmetry_pairs=pairs, return_correspondence=True
        )
        return score, coordinates if keep_correspondence else None
    groups, assignment = np.unique(allowed, axis=0, return_inverse=True)
    scores = reference.new_empty(len(predicted))
    resolved = torch.empty_like(predicted) if keep_correspondence else None
    for group, mask in enumerate(groups):
        rows = torch.as_tensor(np.flatnonzero(assignment == group), device=predicted.device)
        swaps = pairs[torch.as_tensor(mask, device=pairs.device)]
        score, coordinates = residue_lddt(
            predicted[rows], reference, residue, symmetry_pairs=swaps, return_correspondence=True
        )
        scores.index_copy_(0, rows, score)
        if resolved is not None:
            resolved.index_copy_(0, rows, coordinates)
    return scores, resolved


def _mapping_fit_by_swaps(
    predicted: Tensor, reference: Tensor, residue: Tensor, pairs: Tensor, allowed: np.ndarray
) -> tuple[Tensor, Tensor]:
    r"""Refit the best supported whole-assembly correspondence for the seed geometry."""
    observed = reference.isfinite().all(dim=-1)
    if not allowed.any():
        return mapping_fit(predicted[:, observed], reference[observed])

    allowed_pairs = torch.as_tensor(allowed, device=predicted.device)
    matched = paired_observations(predicted, reference)
    direct_count = matched[:, pairs].sum(dim=-1)
    swapped_count = paired_observations(predicted[:, pairs.flip(-1)], reference[pairs]).sum(dim=-1)
    pair_gain = (swapped_count - direct_count).masked_fill(~allowed_pairs, 0)
    groups, inverse = torch.unique(residue[pairs[:, 0]], return_inverse=True)
    group_index = inverse.expand(len(predicted), -1)
    count_gain = direct_count.new_zeros((len(predicted), len(groups))).scatter_add_(1, group_index, pair_gain)
    coverage = matched.sum(dim=-1) + count_gain.clamp_min(0).sum(dim=-1)

    seed_reference = reference.expand_as(predicted).clone()
    seed_predicted = predicted.clone()
    # Complete pairs contribute their centroids twice. If both sides observe
    # one endpoint, use that point once when the residue's coverage fixes its match.
    for seed in (seed_reference, seed_predicted):
        points = seed[:, pairs]
        finite = points.isfinite().all(dim=-1, keepdim=True)
        centroids = points.masked_fill(~finite, torch.nan).nanmean(dim=-2, keepdim=True)
        seed[:, pairs] = torch.where(allowed_pairs[..., None, None], centroids, points)
    fit = paired_observations(seed_predicted, seed_reference)
    singleton_matches = (direct_count + swapped_count == 1) & (pair_gain * count_gain.gather(1, group_index) > 0)
    seed_pairs = ~allowed_pairs | (direct_count == 2)
    fit[:, pairs] &= torch.stack((seed_pairs | singleton_matches, seed_pairs), dim=-1)
    with (
        torch.cuda.device(reference.device) if reference.is_cuda else nullcontext(),
        torch.autocast(reference.device.type, enabled=False),
    ):
        weights = fit.to(reference)
        centered_reference = centered_coordinates(seed_reference, weights)
        centered_predicted = centered_coordinates(seed_predicted, weights)
        covariance = cross_covariance(centered_predicted, centered_reference, weights)
        u, singular, vh = torch.linalg.svd(covariance, driver="gesvd" if covariance.is_cuda else None)
        rotation, handedness = proper_svd_rotation(u, vh)
        aligned = rotate_vectors(centered_predicted + (predicted - seed_predicted), rotation.mT)
        target = centered_reference + (reference - seed_reference)

    largest, middle, smallest = singular.unbind(dim=-1)
    tolerance = 3 * torch.finfo(singular.dtype).eps * largest
    reflected_tie = (handedness < 0) & (smallest > tolerance) & (middle - smallest <= tolerance)
    resolved = (middle > tolerance) & ~reflected_tie
    free_roll = ((largest > 0) & (middle <= tolerance)) | (reflected_tie & (largest - middle > tolerance))
    axis = u[..., :, 0].unsqueeze(-2)

    rmsd = reference.new_full((len(predicted),), torch.inf)

    def score(rows: Tensor, oriented: Tensor) -> Tensor:
        points = oriented[:, pairs]
        orientations = torch.stack((points, points.flip(-2)), dim=1)
        targets = target[rows]
        target_pairs = targets[:, None, pairs]
        valid = paired_observations(orientations, target_pairs)
        loss = (orientations - target_pairs).square().sum(dim=-1).masked_fill(~valid, 0).sum(dim=-1)
        allowed_rows = allowed_pairs[rows]
        row_groups = group_index[rows]
        gain = count_gain[rows]
        loss_gain = loss.new_zeros(gain.shape).scatter_add_(
            1, row_groups, (loss[:, 0] - loss[:, 1]).masked_fill(~allowed_rows, 0)
        )
        flip = (gain > 0) | ((gain == 0) & (loss_gain > 0))
        swap = allowed_rows & flip.gather(1, row_groups)
        selected = predicted[rows].clone()
        selected[:, pairs] = torch.where(swap[..., None, None], selected[:, pairs.flip(-1)], selected[:, pairs])
        _, values = mapping_fit(selected[:, observed], reference[observed])

        ties = ((gain == 0) & (loss_gain == 0)).gather(1, row_groups)
        present = points.isfinite().all(dim=-1)
        different = (present[:, :, 0] ^ present[:, :, 1]) | (
            present.all(dim=-1) & (points[:, :, 0] != points[:, :, 1]).any(dim=-1)
        )
        available = valid.any(dim=(-3, -1))
        unresolved = (allowed_rows & ties & different & available).any(dim=-1)
        if unresolved.any():
            oriented[:, pairs] = torch.where(swap[..., None, None], points.flip(-2), points)
            paired = paired_observations(oriented, targets)
            direct = measured_rmsd(oriented, targets, paired, paired)
            values = torch.where(unresolved, direct.nan_to_num(nan=torch.inf), values)
        return values

    if resolved.all():
        return coverage, score(torch.arange(len(predicted), device=predicted.device), aligned)

    aligned_transverse = aligned - (aligned * axis).sum(dim=-1, keepdim=True) * axis
    target_transverse = target - (target * axis).sum(dim=-1, keepdim=True) * axis
    eps = 16 * torch.finfo(reference.dtype).eps

    def sensitive(points: Tensor, transverse: Tensor) -> Tensor:
        motion = torch.where(free_roll[:, None, None], transverse, points)
        radius = torch.linalg.vector_norm(points, dim=-1)
        return torch.linalg.vector_norm(motion, dim=-1) > eps * radius

    source_sensitive = sensitive(aligned, aligned_transverse)[:, pairs]
    target_sensitive = sensitive(target, target_transverse)[:, pairs]
    rotation_sensitive = source_sensitive.any(dim=-1) & target_sensitive.any(dim=-1)
    measurable = resolved | ~(allowed_pairs & rotation_sensitive).any(dim=-1)
    if measurable.any():
        rows = measurable.nonzero(as_tuple=True)[0]
        rmsd[rows] = score(rows, aligned[rows])

    def spin(rows: Tensor, first: Tensor, second: Tensor) -> tuple[Tensor, Tensor]:
        r"""Resolve roll by aligning two measured transverse directions."""
        roll_axis = axis[rows]
        cosine = (first * second).sum(dim=-1)
        sine = (torch.linalg.cross(first, second) * roll_axis[:, 0]).sum(dim=-1)
        norm = torch.hypot(cosine, sine)
        transverse = aligned_transverse[rows]
        spun = (cosine / norm)[:, None, None] * transverse + (sine / norm)[:, None, None] * torch.linalg.cross(
            roll_axis, transverse
        )
        return aligned[rows] - transverse, spun

    rolling = free_roll & ~measurable
    if rolling.any():
        source_pairs = aligned_transverse[:, pairs[:, 1]] - aligned_transverse[:, pairs[:, 0]]
        target_pairs = target_transverse[:, pairs[:, 1]] - target_transverse[:, pairs[:, 0]]
        source_length = torch.linalg.vector_norm(source_pairs, dim=-1)
        target_length = torch.linalg.vector_norm(target_pairs, dim=-1)
        raw_source_length = torch.linalg.vector_norm(aligned[:, pairs[:, 1]] - aligned[:, pairs[:, 0]], dim=-1)
        raw_target_length = torch.linalg.vector_norm(target[:, pairs[:, 1]] - target[:, pairs[:, 0]], dim=-1)
        anchors = allowed_pairs & (source_length > eps * raw_source_length) & (target_length > eps * raw_target_length)
        has_pair = anchors.any(dim=-1)
        rows = (rolling & has_pair).nonzero(as_tuple=True)[0]
        if len(rows):
            anchor = anchors[rows].to(torch.int32).argmax(dim=-1)
            first = source_pairs[rows, anchor] / source_length[rows, anchor, None]
            second = target_pairs[rows, anchor] / target_length[rows, anchor, None]
            axial, spun = spin(rows, first, second)
            rmsd[rows] = torch.minimum(score(rows, axial + spun), score(rows, axial - spun))

        point_anchors = allowed_pairs & rotation_sensitive
        rows = (rolling & ~has_pair & point_anchors.any(dim=-1)).nonzero(as_tuple=True)[0]
        if len(rows):
            anchor = point_anchors[rows].to(torch.int32).argmax(dim=-1)
            viable = source_sensitive[rows, anchor, :, None] & target_sensitive[rows, anchor, None, :]
            frames, source, destination = viable.nonzero(as_tuple=True)
            rows, anchor = rows[frames], anchor[frames]
            first = aligned_transverse[rows, pairs[anchor, source]]
            second = target_transverse[rows, pairs[anchor, destination]]
            axial, spun = spin(rows, first, second)
            rmsd.scatter_reduce_(0, rows, score(rows, axial + spun), "amin")
    return coverage, rmsd


def _chemical_chain_tie_fit(
    reference: Structure,
    models: Sequence[Structure],
    slots: Sequence[dict[str, str]],
    sites: Sequence[AtomSite],
    residue: np.ndarray,
    elements: np.ndarray,
    nucleic: np.ndarray,
    observed: np.ndarray,
    coordinates: Tensor,
    symmetry: np.ndarray,
) -> TieFit:
    r"""Fit the assembly with the final scorer's atom and chemical correspondences."""
    swap_residue = residue[symmetry[:, 0]]
    symmetry = symmetry[np.isin(swap_residue, swap_residue[observed[symmetry].any(axis=-1)])]
    scope = observed.copy()
    scope[symmetry] = True
    fit_rows = np.flatnonzero(scope)
    fit_sites = [sites[i] for i in fit_rows]
    fit_reference = coordinates[fit_rows]
    fit_residue = torch.as_tensor(residue[fit_rows], device=coordinates.device)
    fit_pairs = torch.as_tensor(np.searchsorted(fit_rows, symmetry), device=coordinates.device)
    site_chains = np.array([site.instance for site in sites])
    rows = {name: np.flatnonzero(site_chains[fit_rows] == name) for name in {site.instance for site in fit_sites}}
    swap_rows = {name: np.flatnonzero(site_chains[symmetry[:, 0]] == name) for name in rows}
    projected: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    current_model = -1

    def fit(index: int, choices: list[dict[str, str]]) -> tuple[Tensor, Tensor]:
        nonlocal current_model
        if current_model != index:
            projected.clear()
            current_model = index
        model, slot = models[index], slots[index]
        predictions = np.full((len(choices), len(fit_rows), 3), np.nan, dtype=np.float64)
        allowed = np.ones((len(choices), len(symmetry)), dtype=bool)
        for frame, mapping in enumerate(choices):
            for name, target_rows in rows.items():
                candidate = slot.get(mapping.get(name, name), "")
                if not candidate:
                    continue
                key = (name, candidate)
                swaps = swap_rows[name]
                if key not in projected:
                    reference_atoms = fit_rows[target_rows]
                    model_sites = mapped_polymer_sites(
                        model, reference, [sites[i] for i in reference_atoms], {name: candidate}
                    )
                    indices = polymer_atom_indices(
                        model,
                        model_sites,
                        nucleic[reference_atoms],
                        elements[reference_atoms],
                        reference_observed=observed[reference_atoms],
                    )
                    local_pairs = np.searchsorted(reference_atoms, symmetry[swaps])
                    projected[key] = (
                        coordinates_on_axis(model, indices, elements=elements[reference_atoms]),
                        allowed_atom_swaps(model, indices[local_pairs], residue[symmetry[swaps, 0]]),
                    )
                predictions[frame, target_rows], allowed[frame, swaps] = projected[key]
        predicted = torch.as_tensor(predictions, device=coordinates.device)
        return _mapping_fit_by_swaps(predicted, fit_reference, fit_residue, fit_pairs, allowed)

    return fit


def _score_chain_pair_lddt(
    predicted: Tensor,
    reference: Tensor,
    residue: Tensor,
    chain: Tensor,
    selected: Tensor,
) -> list[dict[str, float | int]]:
    r"""Measure native contacts across the specified chains in the assembly correspondence."""
    indices = selected.nonzero(as_tuple=True)[0]
    result = interchain_lddt(predicted[:, indices], reference[indices], residue[indices], chain[indices])
    return [
        {
            "interface_lddt": score,
            "n_reference_interface_pairs": reference_pairs,
            "n_matched_interface_pairs": matched,
        }
        for score, reference_pairs, matched in zip(
            result.score.tolist(), result.reference_pairs.tolist(), result.matched_pairs.tolist(), strict=True
        )
    ]


def _complex_rigid_scores(
    coordinates: Tensor,
    mapped: Tensor,
    observed_anchors: np.ndarray,
    nucleic: np.ndarray,
    chains: np.ndarray,
    chain_labels: np.ndarray,
    positions: np.ndarray,
) -> list[dict[str, float]]:
    r"""Rigidly fit all observed reference polymer anchors in one frame."""
    if observed_anchors.sum() < 3:
        return [dict.fromkeys(_RIGID_METRICS, float("nan")) for _ in coordinates[1:]]

    rows = np.flatnonzero(observed_anchors)
    rows = rows[np.lexsort((positions[rows], chains[rows]))]
    indices = torch.as_tensor(rows, device=coordinates.device)
    reference = coordinates[0].index_select(0, indices)
    models = coordinates[1:].index_select(1, indices)
    models.masked_fill_(~mapped.index_select(1, indices)[..., None], torch.nan)

    # Mixed assemblies use one global length scale selected by the dominant observed anchor type.
    anchor_types = nucleic[rows]
    use_nucleic_scale = 2 * np.count_nonzero(anchor_types) > len(indices)
    deposited = np.arange(len(rows))
    labelled = np.argsort(chain_labels[rows], kind="stable")
    distinct = [deposited]
    for order in (deposited, labelled):
        for candidate in (order, order[np.argsort(anchor_types[order], kind="stable")]):
            if not any(np.array_equal(candidate, previous) for previous in distinct):
                distinct.append(candidate)
    orders = tuple(torch.as_tensor(order, device=coordinates.device) for order in distinct[1:])

    batch_size = max(1, _MAX_RIGID_SEARCH_POINTS // (len(indices) * len(indices)))
    records: list[dict[str, float]] = []
    for batch in models.split(batch_size):
        paired = torch.isfinite(batch).all(dim=-1)
        insufficient = paired.sum(dim=-1) < 3
        gdt = gdt_ts(batch, reference, orderings=orders)
        tm = tm_score(batch, reference, nucleic_acid=use_nucleic_scale)
        for order in orders:
            grouped_tm = tm_score(batch[:, order], reference[order], nucleic_acid=use_nucleic_scale)
            tm = torch.maximum(tm, grouped_tm)
        scores = torch.stack(
            (
                aligned_rmsd(batch, reference, align_mask=paired),
                gdt,
                tm,
            ),
            dim=-1,
        ).masked_fill(insufficient[..., None], torch.nan)
        records.extend(dict(zip(_RIGID_METRICS, row, strict=True)) for row in scores.tolist())
    return records
