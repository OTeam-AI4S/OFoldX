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

r"""FoldBench polymer interface DockQ evaluation and inter-chain clash gating."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from itertools import batched

import numpy as np
import torch
from torch import Tensor

from ...data.molecular import AtomFate, BondKind, MolecularSystem
from ...functions import pairwise_distance
from ...metrics.correspondence.polymer import PHOSPHATE_ALIASES, chain_rows, placed_atom_mask
from ...metrics.distances import strict_contacts
from ...metrics.interface import dockq
from ...metrics.stereochemistry import CLASH_OVERLAP, CLASH_RADII, THIOL_CLASH_CUTOFF
from ...provenance import known
from .scope import GeometryMatch, GeometryScope

_DOCKQ_CONTACT_CUTOFF = 5.0
_DOCKQ_SUCCESS_THRESHOLD = 0.23
_PHOSPHATE_OXYGENS = frozenset((*PHOSPHATE_ALIASES, *PHOSPHATE_ALIASES.values()))


@torch.inference_mode()
def has_native_contacts(scope: GeometryScope, reference: Tensor) -> bool:
    r"""Check for a DockQ contact between observed heavy atoms of the two reference chains."""
    left, right = (reference[torch.as_tensor(scope.chains == chain)] for chain in (0, 1))
    return any(
        strict_contacts(pairwise_distance(block, right), _DOCKQ_CONTACT_CUTOFF).any()
        for block in left.split(max(1, 1_000_000 // len(right)))
    )


@torch.inference_mode()
def score_interface_coordinates(
    scope: GeometryScope, reference: Tensor, candidates: Sequence[GeometryMatch]
) -> dict[str, Tensor]:
    r"""Include observed atoms from both structures in residue contacts and fit their common backbone."""
    if not candidates:
        return {}
    aligned = torch.as_tensor(np.stack([candidate.coordinates for candidate in candidates]), device=reference.device)
    groups: dict[tuple[tuple[int, int], ...], list[tuple[int, np.ndarray]]] = defaultdict(list)
    for index, candidate in enumerate(candidates):
        layout, extra = _interface_extra_atoms(scope, candidate)
        groups[layout].append((index, extra))
    if len(groups) == 1 and () in groups:
        return _interface(scope, aligned, reference)

    scores: dict[str, Tensor] = {}
    for layout, rows in groups.items():
        # Identical residue layouts can share a batch without padding unmatched atoms from other layouts.
        batch_size = max(1, 8_000_000 // (len(scope.sites) + len(layout)) ** 2)
        for batch in batched(rows, batch_size):
            indices, coordinates = zip(*batch, strict=True)
            index_tensor = torch.as_tensor(indices, device=aligned.device)
            models = aligned.index_select(0, index_tensor)
            if layout:
                extras = torch.as_tensor(np.stack(coordinates), dtype=aligned.dtype, device=aligned.device)
                models = torch.cat((models, extras), dim=1)
            for metric, values in _interface(scope, models, reference, layout).items():
                if metric not in scores:
                    scores[metric] = values.new_empty(len(candidates))
                scores[metric].index_copy_(0, index_tensor, values)
    return scores


@torch.inference_mode()
def interface_clashes(
    scope: GeometryScope,
    match: GeometryMatch,
    device: torch.device,
) -> tuple[int, bool]:
    r"""Count C/N/O/P/S clashes between the predicted chains and check coverage on the reference axis."""
    prediction = match.prediction
    system = prediction.system
    instances = match.instances
    if instances[0] == instances[1]:
        return 0, False

    radii = np.array([CLASH_RADII.get(int(element), 0.0) for element in system.atomic_number])
    elements_known = known(system.atomic_number_state)
    placed = placed_atom_mask(prediction)
    unknown = placed & ~elements_known
    placed = placed & elements_known & (radii > 0)
    starts = system.component_atom_ptr[system.instance_component_ptr]
    left, right = (np.flatnonzero(placed[starts[i] : starts[i + 1]]) + starts[i] for i in instances)
    if not len(left) or not len(right):
        return 0, False

    complete = not any(unknown[starts[i] : starts[i + 1]].any() for i in instances) and _clash_coverage_complete(
        scope, match, placed
    )
    atoms = np.concatenate((left, right))
    xyz = torch.as_tensor(prediction.coordinates[atoms], dtype=torch.float64, device=device)
    left_xyz, right_xyz = xyz.split((len(left), len(right)))
    left_radius, right_radius = xyz.new_tensor(radii[atoms]).split((len(left), len(right)))
    owners = np.searchsorted(system.component_atom_ptr[1:], atoms, side="right")
    components = system.text("component", system.component_symbol[owners])
    thiol = (system.atomic_number[atoms] == 16) & (components == "CYS") & (system.reference_atom_names()[atoms] == "SG")
    left_thiol, right_thiol = torch.as_tensor(thiol, device=device).split((len(left), len(right)))

    left_index = {int(atom): i for i, atom in enumerate(left)}
    right_index = {int(atom): i for i, atom in enumerate(right)}
    known_kind = known(system.bond_kind_state)
    covalent = known_kind & (system.bond_kind == BondKind.COVALENT)
    bonds = _interface_bonds(system.edge_index[:, covalent], left_index, right_index)
    ambiguous_bonds = np.empty((0, 2), dtype=np.int64)
    if not system.instance_connections_complete[instances].all():
        reference = scope.reference.system
        reference_covalent = known(reference.bond_kind_state) & (reference.bond_kind == BondKind.COVALENT)
        mapped = np.full(len(reference.atom_symbol), -1, dtype=np.int64)
        mapped[scope.atoms] = np.where(np.isfinite(match.coordinates).all(axis=-1), match.atom_indices, -1)
        ambiguous_bonds = _interface_bonds(mapped[reference.edge_index[:, reference_covalent]], left_index, right_index)
        if len(ambiguous_bonds):
            # An explicit model edge with a different kind rules out a missing covalent edge.
            noncovalent = _interface_bonds(system.edge_index[:, known_kind & ~covalent], left_index, right_index)
            if len(noncovalent):
                stated = {tuple(pair) for pair in noncovalent.tolist()}
                ambiguous_bonds = np.asarray(
                    [pair for pair in ambiguous_bonds.tolist() if tuple(pair) not in stated], dtype=np.int64
                ).reshape(-1, 2)

    count = torch.zeros((), dtype=torch.int64, device=device)
    block_size = max(1, 1_000_000 // len(right))
    for start in range(0, len(left), block_size):
        stop = min(start + block_size, len(left))
        cutoff = left_radius[start:stop, None] + right_radius - CLASH_OVERLAP
        cutoff.masked_fill_(left_thiol[start:stop, None] & right_thiol, THIOL_CLASH_CUTOFF)
        source = left_xyz[start:stop]
        clashes = strict_contacts(pairwise_distance(source, right_xyz), cutoff)
        selected_bonds = bonds[(start <= bonds[:, 0]) & (bonds[:, 0] < stop)]
        if len(selected_bonds):
            a, b = torch.as_tensor(selected_bonds, device=device).T
            clashes[a - start, b] = False
        ambiguous = ambiguous_bonds[(start <= ambiguous_bonds[:, 0]) & (ambiguous_bonds[:, 0] < stop)]
        if len(ambiguous):
            a, b = torch.as_tensor(ambiguous, device=device).T
            complete &= not bool(clashes[a - start, b].any())
            clashes[a - start, b] = False
        count += clashes.sum()
    return int(count), complete


def _interface(
    scope: GeometryScope, models: Tensor, reference: Tensor, extra_layout: tuple[tuple[int, int], ...] = ()
) -> dict[str, Tensor]:
    r"""Evaluate DockQ components and the FoldBench ``dockq >= 0.23`` success flag."""
    chain = torch.as_tensor(scope.chains)
    residue = torch.as_tensor(scope.residue)
    backbone = torch.as_tensor(scope.backbone)
    peptide = "peptide" in scope.target.chain_types
    bidirectional = False
    if peptide:
        ligand = scope.target.chain_types.index("peptide")
    else:
        sizes = [len(chain_rows(scope.reference, label)) for label in scope.target.chains]
        ligand = 1 - int(sizes[1] >= sizes[0])
        bidirectional = sizes[0] == sizes[1]
    receptor = 1 - ligand
    if extra_layout:
        extra_chain, extra_residue = torch.as_tensor(extra_layout).T
        chain = torch.cat((chain, extra_chain))
        residue = torch.cat((residue, extra_residue))
        backbone = torch.cat((backbone, backbone.new_zeros(len(extra_layout))))
        reference = torch.cat((reference, reference.new_full((len(extra_layout), 3), torch.nan)))
    result = dockq(
        models,
        reference,
        residue,
        chain,
        backbone,
        receptor_chain=receptor,
        ligand_chain=ligand,
        bidirectional=bidirectional,
        contact_cutoff=_DOCKQ_CONTACT_CUTOFF,
    )
    success = (
        (result.dockq >= _DOCKQ_SUCCESS_THRESHOLD)
        .to(reference)
        .masked_fill(~torch.isfinite(result.dockq), float("nan"))
    )
    return {
        "dockq": result.dockq,
        "irmsd": result.irmsd,
        "lrmsd": result.lrmsd,
        "fnat": result.fnat,
        "dockq_success": success,
    }


def _interface_extra_atoms(
    scope: GeometryScope, match: GeometryMatch
) -> tuple[tuple[tuple[int, int], ...], np.ndarray]:
    r"""Collect placed heavy atoms outside the reference atom axis at matched components."""
    model = match.prediction
    system = model.system
    placed = placed_atom_mask(model) & known(system.atomic_number_state) & (system.atomic_number > 1)
    matched = match.atom_indices
    present = matched >= 0
    present[present] &= system.atomic_number[matched[present]] == scope.elements[present]
    placed[matched[present]] = False
    layout = []
    atoms = []
    chains = zip(match.instances, match.component_pairs, strict=True)
    for index, (instance, (ref_paired, model_paired)) in enumerate(chains):
        scored = np.isin(ref_paired, scope.residue)
        first, last = system.instance_component_ptr[instance : instance + 2]
        ref_at = np.full(last - first, -1, dtype=np.int64)
        ref_at[model_paired[scored] - first] = ref_paired[scored]
        start, end = system.component_atom_ptr[[first, last]]
        indices = np.flatnonzero(placed[start:end]) + start
        owners = np.searchsorted(system.component_atom_ptr[first + 1 : last + 1], indices, side="right")
        residues = ref_at[owners]
        for atom, residue in zip(indices.tolist(), residues.tolist(), strict=True):
            if residue >= 0:
                layout.append((index, residue))
                atoms.append(atom)
    return tuple(layout), model.coordinates[atoms]


def _clash_coverage_complete(scope: GeometryScope, match: GeometryMatch, placed: np.ndarray) -> bool:
    r"""Verify heavy-atom coverage across matched residues, parent substitutions, and phosphate oxygens."""
    expected = np.isin(scope.elements, tuple(CLASH_RADII))
    if np.unique(scope.chains[expected]).size != 2:
        return False
    finite = np.isfinite(match.coordinates).all(axis=-1)
    missing = ~finite
    if not missing.any():
        return True

    reference = scope.reference.system
    model = match.prediction.system
    ref_names = reference.reference_atom_names()
    model_names = model.reference_atom_names()
    ref_components = reference.text("component", reference.component_symbol)
    model_components = model.text("component", model.component_symbol)
    paired = {
        int(r): int(m)
        for ref_rows, model_rows in match.component_pairs
        for r, m in zip(ref_rows.tolist(), model_rows.tolist(), strict=True)
    }
    ref_terminal_oxygens = _terminal_phosphate_oxygens(reference)
    mapped_phosphorus = {
        int(scope.atoms[idx]): int(match.atom_indices[idx])
        for idx in np.flatnonzero(expected & finite & (scope.elements == 15)).tolist()
    }
    checked_substitutions: set[int] = set()
    unmatched_phosphate: dict[int, int] = defaultdict(int)
    for idx in np.flatnonzero(missing).tolist():
        ref_atom = int(scope.atoms[idx])
        ref_row = int(scope.residue[idx])
        model_row = paired.get(ref_row, -1)
        # An out-of-scope atom can still have an in-scope replacement, e.g. MSE Se to MET S.
        if not expected[idx] and (model_row < 0 or ref_components[ref_row] == model_components[model_row]):
            continue
        if model_row < 0 or (ref_names[ref_atom] == "OXT" and scope.elements[idx] == 8):
            return False
        if ref_components[ref_row] != model_components[model_row]:
            r_start, r_stop = reference.component_atom_ptr[ref_row : ref_row + 2]
            m_start, m_stop = model.component_atom_ptr[model_row : model_row + 2]
            m_heavy = (
                (model.atom_fate[m_start:m_stop] == AtomFate.RETAINED)
                & known(model.atomic_number_state[m_start:m_stop])
                & np.isin(model.atomic_number[m_start:m_stop], tuple(CLASH_RADII))
                & (model_names[m_start:m_stop] != "OXT")
            )
            m_keys = {
                (str(model_names[m_start + j]), int(model.atomic_number[m_start + j])): m_start + j
                for j in np.flatnonzero(m_heavy).tolist()
            }
            if (str(ref_names[ref_atom]), int(scope.elements[idx])) in m_keys:
                return False
            if model_row not in checked_substitutions:
                r_heavy = known(reference.atomic_number_state[r_start:r_stop]) & (
                    reference.atomic_number[r_start:r_stop] > 1
                )
                r_keys = {
                    (str(ref_names[r_start + j]), int(reference.atomic_number[r_start + j]))
                    for j in np.flatnonzero(r_heavy).tolist()
                }
                replacement = [atom for key, atom in m_keys.items() if key not in r_keys]
                if not m_keys or not all(placed[atom] for atom in replacement):
                    return False
                checked_substitutions.add(model_row)
            continue
        phosphorus = ref_terminal_oxygens.get(ref_atom, -1)
        if phosphorus in mapped_phosphorus:
            unmatched_phosphate[mapped_phosphorus[phosphorus]] += 1
            continue
        return False

    if unmatched_phosphate:
        claimed = set(match.atom_indices[finite].tolist())
        available_phosphate: dict[int, int] = defaultdict(int)
        for atom, phosphorus in _terminal_phosphate_oxygens(model).items():
            if placed[atom] and atom not in claimed:
                available_phosphate[phosphorus] += 1
        if any(available_phosphate[p] < needed for p, needed in unmatched_phosphate.items()):
            return False
    return True


def _terminal_phosphate_oxygens(system: MolecularSystem) -> dict[int, int]:
    r"""Map each non-bridging or alias terminal oxygen on a phosphorus atom to that phosphorus atom."""
    covalent = known(system.bond_kind_state) & (system.bond_kind == BondKind.COVALENT)
    heavy = known(system.atomic_number_state) & (system.atomic_number > 1)
    first, second = system.edge_index[:, covalent]
    heavy_edges = heavy[first] & heavy[second]
    first, second = first[heavy_edges], second[heavy_edges]
    degree = np.bincount(np.concatenate((first, second)), minlength=len(heavy))
    oxygen_to_p = (system.atomic_number[first] == 8) & (degree[first] == 1) & (system.atomic_number[second] == 15)
    p_to_oxygen = (system.atomic_number[second] == 8) & (degree[second] == 1) & (system.atomic_number[first] == 15)
    oxygens = np.concatenate((first[oxygen_to_p], second[p_to_oxygen]))
    phosphorus = np.concatenate((second[oxygen_to_p], first[p_to_oxygen]))
    result = dict(zip(oxygens.tolist(), phosphorus.tolist(), strict=True))

    names = system.reference_atom_names()
    unbonded_aliases = np.flatnonzero(
        heavy & (system.atomic_number == 8) & (degree == 0) & np.isin(names, tuple(_PHOSPHATE_OXYGENS))
    )
    if len(unbonded_aliases):
        owners = np.searchsorted(system.component_atom_ptr[1:], unbonded_aliases, side="right")
        for atom, component in zip(unbonded_aliases.tolist(), owners.tolist(), strict=True):
            start, stop = system.component_atom_ptr[component : component + 2]
            p_atoms = [
                idx
                for idx in range(start, stop)
                if heavy[idx] and system.atomic_number[idx] == 15 and names[idx] == "P"
            ]
            if len(p_atoms) == 1:
                result[atom] = p_atoms[0]
    return result


def _interface_bonds(edges: np.ndarray, left: dict[int, int], right: dict[int, int]) -> np.ndarray:
    r"""Project covalent or noncovalent edges onto the local left-to-right interface axes."""
    return np.array(
        [(left[a], right[b]) for a, b in np.concatenate((edges, edges[::-1]), axis=1).T if a in left and b in right],
        dtype=np.int64,
    ).reshape(-1, 2)
