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

r"""FoldBench ligand pocket assignment, symmetry search, and pose scoring."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from itertools import batched
from typing import NamedTuple

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from torch import Tensor

from ...data.molecular import AtomSite, EntityType
from ...data.structure import Structure
from ...metrics.correspondence.chains import can_complete_mapping
from ...metrics.correspondence.ligand import (
    AttachmentMapping,
    LigandAtomMapping,
    LigandGraphError,
    LigandStereo,
    LigandTopology,
    ligand_atom_mappings,
    ligand_atom_permutations,
    ligand_attachment_mapping,
    ligand_stereo,
    ligand_stereo_partners,
    ligand_topology,
)
from ...metrics.correspondence.polymer import (
    LIGAND_CONTACT_CUTOFF,
    assembly_receptors,
    chain_rows,
    component_chain_signature,
    coordinates_on_axis,
    observed_atom_mask,
    placed_atom_mask,
    polymer_atom_indices,
    polymer_component_pairs,
)
from ...metrics.correspondence.symmetry import allowed_atom_swaps, symmetric_atom_pairs
from ...metrics.ligand import (
    LigandReferenceContacts,
    lddt_lp,
    lddt_pli,
    ligand_pocket_mask,
    ligand_rmsd,
    prepare_ligand_reference_contacts,
)
from ...provenance import known
from .scope import CandidateIdentityError, GeometryScope, TargetGeometryError

_ScoreWithPocket = tuple[float, float | None]
_PocketChoice = tuple[np.ndarray, np.ndarray]
_PocketGroup = tuple[str, np.ndarray, np.ndarray, dict[str, _PocketChoice]]
# FoldBench's OpenStructure 2.8 binding-site superposition uses this model-chain radius.
_MODEL_POCKET_RADIUS = 25.0
_MAX_POCKET_POSES = 100_000
_LIGAND_RMSD_THRESHOLD = 2.0
_LIGAND_PLI_THRESHOLD = 0.8


class LigandReference(NamedTuple):
    r"""Reference evidence shared by all predictions for a ligand pocket."""

    scope: GeometryScope
    name: str
    signature: tuple[str, ...]
    topology: LigandTopology
    stereo: LigandStereo
    atoms: np.ndarray
    sites: tuple[tuple[int, str], ...]
    coordinates: Tensor
    contacts: LigandReferenceContacts
    n_contacts: int
    permutations: Tensor | None
    receptor_swaps: np.ndarray


class LigandTargetScore(NamedTuple):
    r"""A score and any identity or geometry failure for one reference ligand."""

    metrics: dict[str, float | None] | None
    error: CandidateIdentityError | TargetGeometryError | None = None
    omitted: bool = False


def pocket_symmetry_pairs(scope: GeometryScope) -> np.ndarray:
    r"""Return chemically allowed reference swaps on the receptor-only atom axis."""
    receptors = scope.chains != scope.target.chain_types.index("ligand")
    return symmetric_atom_pairs(scope.reference, scope.atoms[receptors], scope.residue[receptors])


@torch.inference_mode()
def score_ligand_coordinates(
    scope: GeometryScope,
    models: Tensor,
    reference: Tensor,
    permutations: Tensor | None,
    *,
    pli_reference: LigandReferenceContacts,
    symmetry_pairs: Tensor | None = None,
) -> dict[str, Tensor]:
    r"""Score a batch of local receptor and ligand correspondences."""
    device = models.device
    ligand_index = scope.target.chain_types.index("ligand")
    receptors = scope.chains != ligand_index
    if not receptors.any():
        unavailable = models.new_full((len(models),), float("nan"))
        return dict.fromkeys(("ligand_rmsd", "lddt_pli", "lddt_lp", "ligand_success", "rmsd_resolution"), unavailable)

    is_ligand = torch.as_tensor(~receptors, device=device)
    residue = torch.as_tensor(scope.residue, device=device)
    ref_receptor, ref_ligand = reference[~is_ligand], reference[is_ligand]
    models_receptor, models_ligand = models[:, ~is_ligand], models[:, is_ligand]
    _, receptor_residue = torch.unique(residue[~is_ligand], return_inverse=True)
    pocket = ligand_pocket_mask(ref_receptor, ref_ligand, receptor_residue)
    anchors = torch.as_tensor(scope.anchors, device=device)[~is_ligand] & pocket
    backbone = torch.as_tensor(scope.backbone, device=device)[~is_ligand] & pocket
    if symmetry_pairs is None:
        symmetry_pairs = torch.as_tensor(pocket_symmetry_pairs(scope), device=device)

    rmsd, scale = ligand_rmsd(
        models_receptor,
        models_ligand,
        ref_receptor,
        ref_ligand,
        align_mask=anchors,
        fallback_align_mask=backbone,
        permutations=permutations,
        return_scale=True,
    )
    pli = lddt_pli(
        models_receptor,
        models_ligand,
        pli_reference,
        permutations=permutations,
        receptor_residue_index=receptor_residue,
        symmetry_pairs=symmetry_pairs,
    )
    lp = lddt_lp(
        models_receptor,
        ref_receptor,
        receptor_residue,
        pocket_mask=pocket,
        symmetry_pairs=symmetry_pairs,
    )
    # An exact boundary fit can land on either side after centering and SVD.
    resolution = (16 * torch.finfo(rmsd.dtype).eps) * scale.clamp_min(_LIGAND_RMSD_THRESHOLD)
    success = ((rmsd < _LIGAND_RMSD_THRESHOLD - resolution) & (pli > _LIGAND_PLI_THRESHOLD)).to(reference)
    return {
        "ligand_rmsd": rmsd,
        "lddt_pli": pli,
        "lddt_lp": lp,
        "ligand_success": success.masked_fill(~(torch.isfinite(rmsd) & torch.isfinite(pli)), float("nan")),
        "rmsd_resolution": resolution,
    }


def prepare_ligand_permutations(scope: GeometryScope, device: torch.device) -> Tensor | None:
    r"""Enumerate symmetric reference ligand atoms once for the pocket search."""
    ligand_index = scope.target.chain_types.index("ligand")
    atoms = scope.atoms[scope.chains == ligand_index]
    try:
        permutations = ligand_atom_permutations(
            scope.reference.system, atoms, observed_atoms=observed_atom_mask(scope.reference)
        )
    except LigandGraphError as error:
        raise TargetGeometryError(str(error)) from error
    return torch.as_tensor(permutations, device=device) if len(permutations) > 1 else None


def prepare_ligand_reference(scope: GeometryScope, device: torch.device) -> LigandReference:
    r"""Prepare the reference chemistry, symmetry, and PLI contact domain once."""
    ligand_index = scope.target.chain_types.index("ligand")
    name, _, signature = scope.signatures[ligand_index]
    rows = chain_rows(scope.reference, name)
    system = scope.reference.system
    topology = ligand_topology(system, rows, placed_atoms=observed_atom_mask(scope.reference))
    stereo = ligand_stereo(system, rows, partners={partner: partner for _, partner in topology.attachments})
    coordinates = torch.as_tensor(scope.coordinates, device=device)
    ligand = scope.chains == ligand_index
    atoms = np.flatnonzero(ligand)
    is_ligand = torch.as_tensor(ligand, device=device)
    contacts = prepare_ligand_reference_contacts(
        coordinates[~is_ligand], coordinates[is_ligand], cutoff=LIGAND_CONTACT_CUTOFF
    )
    return LigandReference(
        scope=scope,
        name=name,
        signature=signature,
        topology=topology,
        stereo=stereo,
        atoms=atoms,
        sites=tuple((scope.sites[i].component, scope.sites[i].atom) for i in atoms),
        coordinates=coordinates,
        contacts=contacts,
        n_contacts=int(contacts.pair_count),
        permutations=prepare_ligand_permutations(scope, device),
        receptor_swaps=pocket_symmetry_pairs(scope),
    )


def score_ligand_case(
    references: Sequence[LigandReference],
    models: Sequence[Structure],
    device: torch.device,
    *,
    allow_incomplete: bool = False,
) -> list[list[LigandTargetScore]]:
    r"""Score each model's distinct ligands and distinguish omitted from unknown identities."""
    scope_order = sorted(range(len(references)), key=lambda index: references[index].scope.target.chains)
    result = []
    for model in models:
        ligands = _ligand_instances(model, include_untyped=True)
        receptors = {label: (kind, chain_rows(model, label)) for label, kind in assembly_receptors(model, ())}
        local_chains = _ligand_neighborhoods(model, tuple(ligands), tuple(receptors))
        scores = []
        errors: dict[int, TargetGeometryError] = {}
        compatible = np.zeros((len(references), len(ligands)), dtype=bool)
        for index, scope_index in enumerate(scope_order):
            try:
                pairs, matched = _score_ligand_pairs(
                    references[scope_index], model, ligands, receptors, local_chains, device
                )
                compatible[index, list(matched)] = True
            except (TargetGeometryError, LigandGraphError) as error:
                geometry_error = error if isinstance(error, TargetGeometryError) else TargetGeometryError(str(error))
                if not allow_incomplete:
                    raise geometry_error from error
                errors[index] = geometry_error
                pairs = {}
            scores.append(pairs)

        rmsd = np.full(compatible.shape, np.nan)
        pocket = np.full_like(rmsd, np.nan)
        resolution = np.zeros_like(rmsd)
        pli = np.full_like(rmsd, np.nan)
        pli_pocket = np.full_like(rmsd, np.nan)
        success_rmsd = np.full_like(rmsd, np.nan)
        success_pli = np.full_like(rmsd, np.nan)
        success_resolution = np.zeros_like(rmsd)
        for i, pairs in enumerate(scores):
            for column, pair in pairs.items():
                rmsd[i, column] = pair.minimum_rmsd
                if pair.rmsd[1] is not None:
                    pocket[i, column] = pair.rmsd[1]
                resolution[i, column] = pair.resolution
                pli[i, column] = pair.pli[0]
                if pair.pli[1] is not None:
                    pli_pocket[i, column] = pair.pli[1]
                success_rmsd[i, column], success_pli[i, column], success_resolution[i, column] = pair.success_pose

        rmsd_assignment = _assign_rmsd(rmsd, pocket, resolution)
        pli_assignment = _assign_ligands(pli, pli_pocket)
        success_assignment = _assign_rmsd(success_rmsd, success_pli, success_resolution)
        omitted = set() if errors else _omitted_ligands(compatible, pli_assignment, references, model, ligands)
        values = [LigandTargetScore(None)] * len(references)
        for i, pairs in enumerate(scores):
            scope_index = scope_order[i]
            reference = references[scope_index]
            missing_contacts = i in omitted and reference.n_contacts > 0
            if not pairs:
                failure: CandidateIdentityError | TargetGeometryError | None = errors.get(i)
                if failure is None:
                    failure = CandidateIdentityError(
                        f"No matching ligand identity for reference chain {reference.name!r}"
                    )
                metrics = (
                    {"ligand_rmsd": None, "lddt_lp": None, "lddt_pli": 0.0, "ligand_success": None}
                    if missing_contacts
                    else None
                )
                values[scope_index] = LigandTargetScore(metrics, failure, missing_contacts)
                continue
            rmsd_value, lp = pairs[rmsd_assignment[i]].rmsd if i in rmsd_assignment else (None, None)
            pli_value, pli_lp = pairs[pli_assignment[i]].pli if i in pli_assignment else (None, None)
            metrics = {
                "ligand_rmsd": rmsd_value,
                "lddt_lp": lp if rmsd_value is not None else pli_lp,
                "lddt_pli": 0.0 if missing_contacts else pli_value,
                "ligand_success": float(i in success_assignment) if not np.isnan(success_rmsd[i]).all() else None,
            }
            values[scope_index] = LigandTargetScore(metrics, omitted=missing_contacts and rmsd_value is None)
        result.append(values)
    return result


def _omitted_ligands(
    compatible: np.ndarray,
    assignment: dict[int, int],
    references: Sequence[LigandReference],
    model: Structure,
    ligands: dict[str, tuple[str, ...]],
) -> set[int]:
    r"""Confirm omissions only when distinct reference ligands account for all submitted ligands."""
    targets = [index for index in range(compatible.shape[0]) if index not in assignment]
    if not targets:
        return set()
    used = set(assignment.values())
    available = [index for index in range(compatible.shape[1]) if index not in used]
    remaining = compatible[np.ix_(targets, available)]
    ligand_items = list(ligands.items())
    ancillary = _ancillary_ligand_matches(references, model, [ligand_items[index] for index in available])
    accounted = np.concatenate((remaining, ancillary))
    rows, columns = linear_sum_assignment(accounted, maximize=True)
    if np.count_nonzero(accounted[rows, columns]) != len(available):
        return set()
    return {index for index, row in zip(targets, remaining, strict=True) if not row.any()}


def _ancillary_ligand_matches(
    references: Sequence[LigandReference], model: Structure, candidates: Sequence[tuple[str, tuple[str, ...]]]
) -> np.ndarray:
    r"""Account for unscored reference molecules of distinct chemistry and with compatible declared identity."""
    scores = np.empty((0, len(candidates)), dtype=bool)
    if not candidates:
        return scores
    target_signatures = {tuple(sorted(target.signature)) for target in references}
    by_signature: dict[tuple[str, ...], list[int]] = {}
    for index, (_, signature) in enumerate(candidates):
        key = tuple(sorted(signature))
        if key and key not in target_signatures:
            by_signature.setdefault(key, []).append(index)
    if not by_signature:
        return scores

    reference = references[0].scope.reference
    reference_observed = observed_atom_mask(reference)
    model_placed = placed_atom_mask(model)
    prepared: dict[int, tuple[np.ndarray, LigandTopology]] = {}
    rows = []
    for label, signature in _ligand_instances(reference).items():
        columns = by_signature.get(tuple(sorted(signature)))
        if columns is None:
            continue
        reference_rows = chain_rows(reference, label)
        topology = ligand_topology(reference.system, reference_rows, placed_atoms=reference_observed)
        stereo = ligand_stereo(
            reference.system, reference_rows, partners={partner: partner for _, partner in topology.attachments}
        )
        matches = np.zeros(len(candidates), dtype=bool)
        for column in columns:
            model_label, model_signature = candidates[column]
            if column not in prepared:
                model_rows = chain_rows(model, model_label)
                prepared[column] = model_rows, ligand_topology(model.system, model_rows, placed_atoms=model_placed)
            model_rows, candidate = prepared[column]
            mapping = _component_map(signature, model_signature)
            identities = _ligand_identity_mappings(reference, topology, stereo, model, model_rows, candidate, mapping)
            matches[column] = next(identities, None) is not None
        rows.append(matches)
    return np.stack(rows) if rows else scores


def _ligand_instances(structure: Structure, *, include_untyped: bool = False) -> dict[str, tuple[str, ...]]:
    r"""List non-polymer, branched, and macrolide instance labels and component signatures."""
    system = structure.system
    entity = system.instance_entity
    ligand_types = (EntityType.NONPOLYMER, EntityType.BRANCHED, EntityType.MACROLIDE)
    typed = known(system.entity_type_state[entity])
    eligible = np.where(typed, np.isin(system.entity_type[entity], ligand_types), include_untyped)
    labels = system.text("instance", system.instance_symbol[eligible]).tolist()
    return {label: component_chain_signature(structure, label, "ligand") for label in labels}


def _ligand_neighborhoods(
    model: Structure, ligands: Sequence[str], receptors: Sequence[str]
) -> dict[str, frozenset[str]]:
    r"""Find model receptor chains with an observed heavy atom near each ligand."""
    system = model.system
    atom_ptr = system.component_atom_ptr[system.instance_component_ptr]
    placed = placed_atom_mask(model) & known(system.atomic_number_state) & (system.atomic_number > 1)
    placed &= np.isfinite(model.coordinates).all(axis=-1)
    labels = (*receptors, *ligands)
    coordinates = {}
    for label, instance in zip(labels, system.instance_index(labels), strict=True):
        start, stop = atom_ptr[instance : instance + 2]
        coordinates[label] = model.coordinates[start:stop][placed[start:stop]]
    trees = {label: cKDTree(coordinates[label]) for label in receptors if len(coordinates[label])}
    return {
        ligand: frozenset(
            chain
            for chain, tree in trees.items()
            if tree.query_ball_point(coordinates[ligand], _MODEL_POCKET_RADIUS, return_length=True).any()
        )
        for ligand in ligands
    }


def _score_ligand_pairs(
    reference: LigandReference,
    model: Structure,
    ligands: dict[str, tuple[str, ...]],
    receptors: dict[str, tuple[str, np.ndarray]],
    local_chains: dict[str, frozenset[str]],
    device: torch.device,
) -> tuple[dict[int, _LigandPairScores], set[int]]:
    r"""Enumerate compatible receptor-ligand poses and retain the best score per ligand instance."""
    scope = reference.scope
    expected = reference.signature
    ligand_elements = scope.elements[reference.atoms]
    model_placed = placed_atom_mask(model)
    choices: dict[int, list[tuple[np.ndarray, AttachmentMapping]]] = {}
    neighborhoods: dict[frozenset[str], list[int]] = {}
    for column, (label, signature) in enumerate(ligands.items()):
        if sorted(signature) != sorted(expected):
            continue
        model_rows = chain_rows(model, label)
        candidate = ligand_topology(model.system, model_rows, placed_atoms=model_placed)
        component_map = _component_map(expected, signature)
        variants = []
        for mapping, attachments in _ligand_identity_mappings(
            scope.reference, reference.topology, reference.stereo, model, model_rows, candidate, component_map
        ):
            atom_map = mapping.atoms
            if not all(site in atom_map for site in reference.sites):
                continue
            sites = [AtomSite(label, *atom_map[site]) for site in reference.sites]
            coordinates = coordinates_on_axis(model, model.system.atom_index(sites), elements=ligand_elements)
            variants.append((coordinates, attachments))
            if not reference.topology.attachments or not mapping.partners:
                break
        if variants:
            choices[column] = variants
            neighborhoods.setdefault(local_chains[label], []).append(column)
    if not choices:
        return {}, set()

    size = max(1, 8_000_000 // max(1, len(scope.sites) ** 2))
    relevant: frozenset[str] = frozenset().union(*neighborhoods)
    pairs = reference.receptor_swaps
    receptor_atoms = np.flatnonzero(scope.chains != scope.target.chain_types.index("ligand"))
    groups = _pocket_candidates(
        scope, model, {chain: value for chain, value in receptors.items() if chain in relevant}, receptor_atoms[pairs]
    )

    def poses() -> Iterator[tuple[int, np.ndarray, bytes]]:
        r"""Score all constrained maximum-cardinality poses for each ligand pair."""
        for chains, columns in neighborhoods.items():
            searches: dict[AttachmentMapping, _PocketSearch] = {}
            maximum = dict.fromkeys(columns, 0)
            for column in columns:
                variants = choices[column]
                seen: set[tuple[AttachmentMapping, bytes]] = set()
                for coordinates, attachments in variants:
                    if len(variants) > 1:
                        placement = np.where(coordinates == 0, 0.0, coordinates)
                        placement[np.isnan(placement)] = np.nan
                        fingerprint = attachments, placement.tobytes()
                        if fingerprint in seen:
                            continue
                        seen.add(fingerprint)
                    if attachments not in searches:
                        searches[attachments] = _pocket_coordinates(scope, groups, chains, len(pairs), attachments)
                    search = searches[attachments]
                    search.ligands.append((column, coordinates))
                    maximum[column] = max(maximum[column], search.matched)

            count = dict.fromkeys(columns, 0)
            for search in searches.values():
                active_ligands = [(column, xyz) for column, xyz in search.ligands if maximum[column] == search.matched]
                if not active_ligands:
                    continue
                for receptor, enabled in search.poses:
                    mask = enabled.tobytes()
                    for column, ligand_xyz in active_ligands:
                        if count[column] == _MAX_POCKET_POSES:
                            raise TargetGeometryError(
                                f"A ligand pair exceeds {_MAX_POCKET_POSES} compatible pocket poses"
                            )
                        count[column] += 1
                        coordinates = receptor.copy()
                        coordinates[reference.atoms] = ligand_xyz
                        yield column, coordinates, mask

    scored: dict[int, list[np.ndarray]] = {column: [] for column in choices}
    keys = ("ligand_rmsd", "lddt_pli", "lddt_lp", "ligand_success", "rmsd_resolution")
    for batch in batched(poses(), size):
        batch_columns, coordinates, masks = zip(*batch, strict=True)
        batch_indices = np.asarray(batch_columns)
        by_symmetry: dict[bytes, list[int]] = {}
        for i, mask in enumerate(masks):
            by_symmetry.setdefault(mask, []).append(i)
        for mask, rows in by_symmetry.items():
            enabled = pairs[np.frombuffer(mask, dtype=bool)]
            metrics = score_ligand_coordinates(
                scope,
                torch.as_tensor(np.stack([coordinates[i] for i in rows]), device=device),
                reference.coordinates,
                reference.permutations,
                pli_reference=reference.contacts,
                symmetry_pairs=torch.as_tensor(enabled, device=device),
            )
            values = torch.stack([metrics[key] for key in keys], dim=-1).cpu().numpy()
            columns = batch_indices[rows]
            for column in np.unique(columns):
                scored[column].append(values[columns == column])
    scores = {column: _best_pose_scores(np.concatenate(values)) for column, values in scored.items() if values}
    return scores, set(choices)


def _component_map(reference: tuple[str, ...], model: tuple[str, ...]) -> list[int]:
    r"""Pair the components of identical signatures in stable order by component name."""
    left = sorted(range(len(reference)), key=reference.__getitem__)
    right = sorted(range(len(model)), key=model.__getitem__)
    mapping = [0] * len(reference)
    for i, j in zip(left, right, strict=True):
        mapping[i] = j
    return mapping


def _ligand_identity_mappings(
    reference: Structure,
    topology: LigandTopology,
    stereo: LigandStereo,
    model: Structure,
    model_rows: np.ndarray,
    candidate: LigandTopology,
    component_map: Sequence[int],
) -> Iterator[tuple[LigandAtomMapping, AttachmentMapping]]:
    r"""Match declared ligand chemistry, stereochemistry, and assembly attachments."""
    for mapping in ligand_atom_mappings(candidate, topology, component_map):
        if stereo.absolute or stereo.relative:
            stereo_partners = ligand_stereo_partners(candidate, topology, mapping)
            model_stereo = ligand_stereo(
                model.system,
                model_rows,
                atom_map={b: a for a, b in mapping.atoms.items()},
                partners={b: a for a, b in stereo_partners.items()},
            )
            if stereo.conflicts_with(model_stereo):
                continue
        attachments = ligand_attachment_mapping(model, candidate, reference, topology, mapping)
        if attachments is not None and _compatible_attachments({}, attachments):
            yield mapping, attachments


def _best_pose_scores(values: np.ndarray) -> _LigandPairScores:
    r"""Resolve pocket ties against each pair's global minimum RMSD."""
    rmsd, pli, lp, success, resolution = values.T
    pocket = np.where(np.isfinite(lp), lp, -np.inf)
    rmsd_score: _ScoreWithPocket = (float("nan"), None)
    pli_score: _ScoreWithPocket = (float("nan"), None)
    minimum_rmsd = float("nan")
    uncertainty = 0.0
    if np.isfinite(rmsd).any():
        minimum, chosen = _lowest_rmsd_pose(rmsd, pocket, resolution)
        minimum_rmsd, uncertainty = float(rmsd[minimum]), float(resolution[minimum])
        rmsd_score = (float(rmsd[chosen]), float(lp[chosen]) if np.isfinite(lp[chosen]) else None)
    if np.isfinite(pli).any():
        tied = np.flatnonzero(pli == np.nanmax(pli))
        chosen = tied[np.argmax(pocket[tied])]
        pli_score = (float(pli[chosen]), float(lp[chosen]) if np.isfinite(lp[chosen]) else None)
    success_pose = (math.inf if np.isfinite(success).any() else math.nan, math.nan, 0.0)
    passed = success == 1
    if passed.any():
        minimum, chosen = _lowest_rmsd_pose(np.where(passed, rmsd, np.nan), pli, resolution)
        success_pose = (float(rmsd[minimum]), float(pli[chosen]), float(resolution[minimum]))
    return _LigandPairScores(rmsd_score, pli_score, success_pose, minimum_rmsd, uncertainty)


def _lowest_rmsd_pose(rmsd: np.ndarray, preference: np.ndarray, resolution: np.ndarray) -> tuple[int, int]:
    r"""Break numerical ties with the secondary score around the minimum fit."""
    minimum = int(np.nanargmin(rmsd))
    tied = np.flatnonzero(rmsd - rmsd[minimum] <= resolution[minimum] + resolution)
    chosen = tied[np.lexsort((rmsd[tied], -preference[tied]))[0]]
    return minimum, int(chosen)


def _pocket_candidates(
    scope: GeometryScope, model: Structure, receptors: dict[str, tuple[str, np.ndarray]], pairs: np.ndarray
) -> list[_PocketGroup]:
    r"""Project each compatible chain's coordinates and allowed atom swaps."""
    groups: list[_PocketGroup] = []
    for index, (label, kind, _) in enumerate(scope.signatures):
        atoms = np.flatnonzero(scope.chains == index)
        if kind == "ligand" or not len(atoms):
            continue
        pair_rows = np.flatnonzero(scope.chains[pairs[:, 0]] == index)
        local_pairs = np.searchsorted(atoms, pairs[pair_rows])
        residues = scope.residue[pairs[pair_rows, 0]]
        reference_rows = chain_rows(scope.reference, label)
        candidates = {}
        for candidate, (model_kind, model_rows) in receptors.items():
            if model_kind != kind:
                continue
            paired = polymer_component_pairs(model, model_rows, scope.reference, reference_rows)
            if paired is None:
                continue
            pred, ref = paired
            ordinals = dict(zip(ref - reference_rows[0], pred - model_rows[0], strict=True))
            sites = [
                AtomSite(candidate, int(ordinals.get(scope.sites[i].component, -1)), scope.sites[i].atom) for i in atoms
            ]
            nucleic = np.full(len(atoms), kind in ("dna", "rna", "hybrid"), dtype=bool)
            indices = polymer_atom_indices(model, sites, nucleic, scope.elements[atoms])
            coordinates = coordinates_on_axis(model, indices, elements=scope.elements[atoms])
            enabled = allowed_atom_swaps(model, indices[local_pairs], residues)
            candidates[candidate] = (coordinates, enabled)
        groups.append((label, atoms, pair_rows, candidates))
    return groups


def _pocket_coordinates(
    scope: GeometryScope,
    candidates: Sequence[_PocketGroup],
    chains: frozenset[str],
    pair_count: int,
    attachments: AttachmentMapping,
) -> _PocketSearch:
    r"""Search maximum-cardinality receptor mappings that preserve ligand attachments."""
    constrained = bool(attachments.reference or attachments.predicted)
    groups = [
        (
            label,
            atoms,
            pairs,
            {
                chain: choice
                for chain, choice in options.items()
                if chain in chains and (not constrained or _compatible_attachments({label: chain}, attachments))
            },
        )
        for label, atoms, pairs, options in candidates
    ]
    groups.sort(key=lambda group: len(group[3]))
    required = _maximum_pocket_matches(groups, attachments)
    coordinates = np.full_like(scope.coordinates, np.nan)
    enabled = np.ones(pair_count, dtype=bool)
    used: set[str] = set()
    mapping: dict[str, str] = {}

    def visit(index: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        r"""Extend a feasible receptor mapping and its matched chemical symmetries."""
        remaining = required - len(used)
        if not remaining:
            yield coordinates, enabled
            return
        if len(groups) - index < remaining or not can_complete_mapping(
            (options for _, _, _, options in groups[index:]), used, remaining
        ):
            return
        label, atoms, pairs, options = groups[index]
        for candidate, (values, swaps) in options.items():
            if candidate not in used:
                used.add(candidate)
                mapping[label] = candidate
                if not constrained or _compatible_attachments(mapping, attachments):
                    coordinates[atoms] = values
                    enabled[pairs] = swaps
                    yield from visit(index + 1)
                del mapping[label]
                used.remove(candidate)
        coordinates[atoms] = np.nan
        enabled[pairs] = True
        yield from visit(index + 1)

    return _PocketSearch(required, visit(0), [])


def _maximum_pocket_matches(groups: Sequence[_PocketGroup], attachments: AttachmentMapping) -> int:
    r"""Maximize pocket matches while reserving partners for every known attachment."""
    edges = {(label, chain): 1 for label, _, _, options in groups for chain in options}
    attachment_weight = len(groups) + 1
    for pair in attachments.pairs:
        label, chain = pair
        endpoints = int(label in attachments.reference) + int(chain in attachments.predicted)
        edges[pair] = edges.get(pair, 0) + attachment_weight * endpoints
    return _attachment_matching_weight(edges) % attachment_weight


def _compatible_attachments(mapping: dict[str, str], attachments: AttachmentMapping) -> bool:
    r"""Require each receptor mapping to respect (or extend to) the ligand's known attachments."""
    if not (attachments.reference or attachments.predicted):
        return True
    if any(
        (label in attachments.reference or chain in attachments.predicted) and (label, chain) not in attachments.pairs
        for label, chain in mapping.items()
    ):
        return False
    used = set(mapping.values())
    remaining = len(attachments.reference.difference(mapping)) + len(attachments.predicted.difference(used))
    if not remaining:
        return True
    edges = {
        (label, chain): int(label in attachments.reference) + int(chain in attachments.predicted)
        for label, chain in attachments.pairs
        if label not in mapping and chain not in used
    }
    return _attachment_matching_weight(edges) == remaining


def _attachment_matching_weight(edges: dict[tuple[str, str], int]) -> int:
    r"""Return the maximum weight over compatible one-to-one receptor matches."""
    sources = {label: i for i, label in enumerate(dict.fromkeys(label for label, _ in edges))}
    targets = {chain: i for i, chain in enumerate(dict.fromkeys(chain for _, chain in edges))}
    weights = np.zeros((len(sources), len(targets)), dtype=np.int64)
    for (label, chain), weight in edges.items():
        weights[sources[label], targets[chain]] = weight
    rows, columns = linear_sum_assignment(weights, maximize=True)
    return int(weights[rows, columns].sum())


def _assignment_costs(scores: np.ndarray, *, maximize: bool) -> np.ndarray:
    r"""Allow exactly as many unmatched targets as the available pairs require."""
    finite = np.isfinite(scores)
    rows, columns = linear_sum_assignment(finite, maximize=True)
    unmatched = len(scores) - np.count_nonzero(finite[rows, columns])
    costs = np.where(finite, -scores if maximize else scores, np.inf)
    return np.pad(costs, ((0, 0), (0, unmatched)))


def _assign_ligands(scores: np.ndarray, pocket: np.ndarray) -> dict[int, int]:
    r"""Optimize the summed score among maximum-cardinality ligand assignments."""
    if not np.isfinite(scores).any():
        return {}
    pocket = np.where(np.isfinite(scores), pocket, np.nan)
    order = np.lexsort(np.concatenate((-pocket[::-1], -scores[::-1])))
    rows, columns = linear_sum_assignment(_assignment_costs(scores[:, order], maximize=True))
    return {int(row): int(order[column]) for row, column in zip(rows, columns, strict=True) if column < len(order)}


def _assign_rmsd(rmsd: np.ndarray, pocket: np.ndarray, resolution: np.ndarray) -> dict[int, int]:
    r"""Use pocket lDDT as a secondary objective within the RMSD uncertainty."""
    if not np.isfinite(rmsd).any():
        return {}
    order = np.lexsort(np.concatenate((rmsd[::-1], -pocket[::-1])))
    costs = _assignment_costs(rmsd[:, order], maximize=False)
    costs -= costs.min(axis=1, keepdims=True)
    rows, minimum = linear_sum_assignment(costs)
    target = math.fsum(costs[rows, minimum])
    budget = 2.0 * math.fsum(resolution.max(axis=1))

    penalty = np.full_like(costs, 2.0)
    penalty[:, : len(order)] -= np.where(np.isfinite(pocket[:, order]), 1.0 + pocket[:, order], 0.0)
    limit = target + budget
    penalty[costs > limit] = np.inf
    _, preferred = linear_sum_assignment(penalty)
    if math.fsum(costs[rows, preferred]) > limit:
        _exclude_resolved_pairs(costs, penalty, minimum, limit)
        unused = costs.shape[1] - len(rows)
        if unused:
            optional = np.zeros(costs.shape[1])
            for column in minimum:
                remaining = np.delete(costs, column, axis=1)
                if _minimum_assignment_cost(remaining) > limit:
                    optional[column] = np.inf
            penalty = np.concatenate((penalty, np.broadcast_to(optional, (unused, len(optional)))))
        _, preferred = linear_sum_assignment(penalty)
        preferred = preferred[: len(rows)]
    if math.fsum(costs[rows, preferred]) > limit:
        if budget > 0.0:
            padded = np.pad(costs, ((0, len(penalty) - len(costs)), (0, 0)))
            perturbed = padded + (budget / (2.0 * len(rows))) * penalty
            _, preferred = linear_sum_assignment(perturbed)
            preferred = preferred[: len(rows)]
        if math.fsum(costs[rows, preferred]) > limit:
            preferred = minimum
    return {int(row): int(order[column]) for row, column in zip(rows, preferred, strict=True) if column < len(order)}


def _exclude_resolved_pairs(costs: np.ndarray, penalty: np.ndarray, optimum: np.ndarray, limit: float) -> None:
    r"""Exclude pairs that cannot occur in a fit within the global RMSD bound."""
    for row, column in zip(*np.nonzero(np.isfinite(penalty)), strict=True):
        if column == optimum[row]:
            continue
        remaining = np.delete(np.delete(costs, row, axis=0), column, axis=1)
        if _minimum_assignment_cost(remaining) + costs[row, column] > limit:
            penalty[row, column] = np.inf


def _minimum_assignment_cost(costs: np.ndarray) -> float:
    r"""Return the minimum full assignment cost, or infinity if none is feasible."""
    try:
        rows, columns = linear_sum_assignment(costs)
    except ValueError:
        return math.inf
    return math.fsum(costs[rows, columns])


class _PocketSearch(NamedTuple):
    r"""A shared receptor search and the ligand placements it can score."""

    matched: int
    poses: Iterator[tuple[np.ndarray, np.ndarray]]
    ligands: list[tuple[int, np.ndarray]]


class _LigandPairScores(NamedTuple):
    r"""Scores for one ligand pair and the uncertainty of its minimum fit."""

    rmsd: _ScoreWithPocket
    pli: _ScoreWithPocket
    success_pose: tuple[float, float, float]
    minimum_rmsd: float
    resolution: float
