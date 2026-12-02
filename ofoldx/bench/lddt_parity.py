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

r"""Whole-complex lDDT atom domains and stereochemistry for FoldBench."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from itertools import batched, combinations
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from ..data.molecular import AtomSite, BondKind, ComponentRef, EntityType, MonomerType
from ..data.structure import Structure
from ..metrics.alignment import gdt_ts_from_coordinates, tm_score_from_coordinates
from ..metrics.residue_lddt import residue_lddt_from_coordinates
from ..metrics.stereochemistry import StereochemistryResult, stereochemistry
from ..metrics.structure import aligned_rmsd_from_coordinates
from ..modules.functional import pairwise_distance
from ..modules.geometry import dihedral_angle
from ..provenance import known
from .chain_contact_scores import _qs_terms
from .chain_mapping import (
    _chain_signature,
    _mapping_lddt,
    _model_contact_weight,
    _qs_components,
    _qs_with_model_penalty,
    select_chain_mappings,
    select_rectangular_mapping,
)
from .geometry_targets import _CLASH_RADII, _NUCLEIC_BACKBONE, _PROTEIN_BACKBONE, _chain_rows
from .polymer_matching import coordinates_on_axis, polymer_components_compatible
from .spatial_clashes import spatial_clash_pairs

_SYMMETRY = {
    "ASP": (("OD1", "OD2"),),
    "GLU": (("OE1", "OE2"),),
    "LEU": (("CD1", "CD2"),),
    "VAL": (("CG1", "CG2"),),
    "ARG": (("NH1", "NH2"),),
    "PHE": (("CD1", "CD2"), ("CE1", "CE2")),
    "TYR": (("CD1", "CD2"), ("CE1", "CE2")),
    **{name: (("OP1", "OP2"),) for name in ("A", "C", "G", "U", "DA", "DC", "DG", "DT")},
}
# Polymer link means/deviations used by the historical OST 2.8 protocol.
# Peptide values are from CCP4 standard_geometry.cif; nucleotide values use geostd.
_BOND_LINK = {
    "NA": {"O3'_P": (1.607, 0.015)},
    "PEPTIDE": {"C_N": (1.336, 0.023), "SG_SG": (2.033, 0.016)},
    "GLY": {"C_N": (1.326, 0.018)},
    "PRO_TRANS": {"C_N": (1.338, 0.019)},
    "PRO_CIS": {"C_N": (1.338, 0.019)},
}
_ANGLE_LINK = {
    "NA": {"O3'_P_O5'": (104.0, 1.5), "O3'_P_OP1": (108.0, 3.0), "O3'_P_OP2": (108.0, 3.0), "C3'_O3'_P": (120.2, 1.5)},
    "PEPTIDE": {"CA_C_N": (117.2, 2.2), "O_C_N": (122.7, 1.6), "C_N_CA": (121.7, 2.5)},
    "GLY": {"CA_C_N": (116.2, 2.0), "O_C_N": (123.2, 1.7), "C_N_CA": (122.3, 2.1)},
    "PRO_TRANS": {"CA_C_N": (117.1, 2.8), "O_C_N": (121.1, 1.9), "C_N_CA": (119.3, 1.5), "C_N_CD": (128.4, 2.1)},
    "PRO_CIS": {"CA_C_N": (117.1, 2.8), "O_C_N": (121.1, 1.9), "C_N_CA": (127.0, 2.4), "C_N_CD": (120.6, 2.2)},
}


def symmetric_atom_pairs(names: Sequence[str], components: Sequence[str], residue_index: Sequence[int]) -> np.ndarray:
    """Return disjoint swap pairs in the historical lDDT residue symmetry groups."""
    available: dict[int, dict[str, int]] = defaultdict(dict)
    kinds = {}
    for i, (atom, name, residue) in enumerate(zip(names, components, residue_index, strict=True)):
        available[residue][atom] = i
        kinds[residue] = name
    swaps = [
        (atoms[first], atoms[second])
        for residue, atoms in available.items()
        for first, second in _SYMMETRY.get(kinds[residue], ())
        if first in atoms and second in atoms
    ]
    return np.asarray(swaps, dtype=np.int64).reshape(-1, 2)


def stereo_input(suite: Path, config: dict) -> Path | None:
    """Resolve the optional stereochemistry parameter table."""
    base = suite.parent / (config.get("base_dir") or ".")
    if config.get("stereo_data"):
        return (base / config["stereo_data"]).resolve(strict=True)
    local = suite.parent / "stereo_data.json"
    if local.is_file():
        return local
    return None


def _polymer_atoms(reference: Structure) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    system = reference.system
    owner = np.repeat(np.arange(len(system.component_symbol)), np.diff(system.component_atom_ptr))
    chains = np.repeat(np.arange(len(system.instance_symbol)), np.diff(system.instance_component_ptr))[owner]
    entities = system.instance_entity[chains]
    polymer = known(system.entity_type_state[entities]) & (system.entity_type[entities] == EntityType.POLYMER)
    polymers = system.text("polymer_type", system.entity_polymer_type[entities])
    monomer = system.component_monomer_type[owner]
    nucleic = np.isin(
        polymers, ("polyribonucleotide", "polydeoxyribonucleotide", "polydeoxyribonucleotide/polyribonucleotide hybrid")
    ) | np.isin(monomer, (MonomerType.DNA, MonomerType.RNA))
    peptide = np.char.startswith(polymers.astype(str), "polypeptide") | (monomer == MonomerType.PROTEIN)
    names = system.text("atom", system.atom_symbol)
    heavy = (
        polymer
        & (nucleic | peptide)
        & known(system.atomic_number_state)
        & (system.atomic_number > 1)
        & (names != "OXT")
    )
    atoms = np.flatnonzero(heavy)
    return atoms, owner[atoms], names[atoms], nucleic[atoms], chains[atoms]


def _component_positions(reference: Structure, model: Structure, name: str, candidate: str):
    """Pair components at their uniquely declared positions when one chain is a subset of the other."""
    reference_rows, model_rows = _chain_rows(reference, name), _chain_rows(model, candidate)
    ref_known = known(reference.component_sequence_number_state[reference_rows])
    model_known = known(model.component_sequence_number_state[model_rows])
    if not ref_known.all() or not model_known.all():
        return None
    ref_positions = reference.component_sequence_number[reference_rows].tolist()
    model_positions = model.component_sequence_number[model_rows].tolist()
    ref_lookup = {number: index for index, number in enumerate(ref_positions)}
    model_lookup = {number: index for index, number in enumerate(model_positions)}
    if len(ref_lookup) != len(ref_positions) or len(model_lookup) != len(model_positions):
        return None
    shared = ref_lookup.keys() & model_lookup.keys()
    if not shared or not (ref_lookup.keys() <= model_lookup.keys() or model_lookup.keys() <= ref_lookup.keys()):
        return None
    positions = sorted(shared)
    return reference_rows[[ref_lookup[p] for p in positions]], model_rows[[model_lookup[p] for p in positions]]


def _mapped_sites(reference: Structure, model: Structure, sites: Sequence[AtomSite], mapping: dict[str, str]):
    ordinals: dict[str, dict[int, int] | None] = {}
    for name in {site.instance for site in sites}:
        candidate = mapping.get(name, name)
        if not candidate or model.system.instance_index([candidate])[0] < 0:
            ordinals[name] = {}
            continue
        paired = _component_positions(reference, model, name, candidate)
        if paired is None:
            ordinals[name] = None
            continue
        ref_rows, model_rows = paired
        ref_start = reference.system.instance_component_ptr[reference.system.instance_index([name])[0]]
        model_start = model.system.instance_component_ptr[model.system.instance_index([candidate])[0]]
        ordinals[name] = {int(a - ref_start): int(b - model_start) for a, b in zip(ref_rows, model_rows, strict=True)}
    result = []
    for site in sites:
        candidate = mapping.get(site.instance, site.instance)
        positions = ordinals[site.instance]
        ordinal = site.component if positions is None else positions.get(site.component, -1)
        result.append(AtomSite(candidate, ordinal, site.atom))
    return result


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
    """Assign reference chains to chemically compatible model chains."""
    system = model.system
    entities = system.instance_entity
    polymer = known(system.entity_type_state[entities]) & (system.entity_type[entities] == EntityType.POLYMER)
    model_names = system.text("instance", system.instance_symbol[polymer]).tolist()
    signatures = {name: _chain_signature(model, name) for name in model_names}
    candidates: dict[str, list[str]] = {}
    for name in names:
        expected = _chain_signature(reference, name)
        if expected is None:
            candidates[name] = []
            continue
        compatible = []
        for model_name in model_names:
            actual = signatures[model_name]
            paired = _component_positions(reference, model, name, model_name)
            if actual == expected or (
                paired is not None and polymer_components_compatible(reference, paired[0], model, paired[1])
            ):
                compatible.append(model_name)
        candidates[name] = sorted(compatible, key=lambda value: (signatures[value] != expected, value != name, value))

    assigned: dict[str, str] = {}

    def assign(name: str, visited: set[str]) -> bool:
        for candidate in candidates[name]:
            if candidate not in assigned:
                assigned[candidate] = name
                return True
        for candidate in candidates[name]:
            if candidate in visited:
                continue
            visited.add(candidate)
            if assign(assigned[candidate], visited):
                assigned[candidate] = name
                return True
        return False

    for name in names:
        assign(name, set())
    slots = {name: candidate for candidate, name in assigned.items()}
    if len(model_names) <= len(slots):
        return slots, False
    return (
        _select_chain_slots(
            reference, model, names, candidates, slots, sites, atoms, residue, atom_names, nucleic, chains, device
        ),
        True,
    )


def _select_chain_slots(
    reference: Structure,
    model: Structure,
    names: Sequence[str],
    candidates: dict[str, list[str]],
    baseline: dict[str, str],
    sites: Sequence[AtomSite],
    atoms: np.ndarray,
    residue: np.ndarray,
    atom_names: np.ndarray,
    nucleic: np.ndarray,
    chains: np.ndarray,
    device: torch.device,
) -> dict[str, str]:
    """Score all compatible one-to-one mappings, including extra model chains."""
    required = len(baseline)

    elements = reference.system.atomic_number[atoms]
    rows = {name: np.flatnonzero(np.asarray([site.instance == name for site in sites])) for name in names}
    projected = {}
    for name in names:
        selected = rows[name]
        for candidate in candidates[name]:
            model_sites = _mapped_sites(reference, model, [sites[i] for i in selected], {name: candidate})
            projected[name, candidate] = coordinates_on_axis(
                model, model.system.atom_index(model_sites), elements=elements[selected]
            )

    ref = torch.as_tensor(coordinates_on_axis(reference, atoms), device=device)
    residue_index = torch.as_tensor(residue, device=device)
    components = reference.system.text("component", reference.system.component_symbol[residue])
    symmetry = torch.as_tensor(
        symmetric_atom_pairs(atom_names.tolist(), components.tolist(), residue.tolist()), device=device
    )
    anchors = (atom_names == "CB") | ((atom_names == "CA") & (components == "GLY"))
    if nucleic.any():
        anchors = np.where(nucleic, atom_names == "C3'", atom_names == "CA")
    anchor = torch.as_tensor(anchors, device=device)
    chain_index = torch.as_tensor(chains[anchors], device=device)
    ref_anchor = ref[anchor]

    model_penalty = ref.new_zeros(())
    if not nucleic.any() and len(names) > 1:
        model_atoms, model_residue, model_atom_names, _, model_chains = _polymer_atoms(model)
        model_components = model.system.text("component", model.system.component_symbol[model_residue])
        model_anchor = (model_atom_names == "CB") | ((model_atom_names == "CA") & (model_components == "GLY"))
        model_xyz = torch.as_tensor(coordinates_on_axis(model, model_atoms[model_anchor]), device=device)
        model_chain = torch.as_tensor(model_chains[model_anchor], device=device)
        model_penalty = _model_contact_weight(model_xyz[None], model_chain)[0]

    def scores(batch: Sequence[dict[str, str]]) -> list[tuple[float, float]]:
        result: list[tuple[float, float]] = []
        for group in batched(batch, 16):
            values = np.full((len(group), len(sites), 3), np.nan, dtype=np.float64)
            for i, choice in enumerate(group):
                for name, candidate in choice.items():
                    values[i, rows[name]] = projected[name, candidate]
            predictions = torch.as_tensor(values, device=device)
            lddt = residue_lddt_from_coordinates(ref, predictions, residue_index, symmetry_pairs=symmetry).nan_to_num()
            if nucleic.any():
                score = _mapping_lddt(ref_anchor, predictions[:, anchor])
            elif len(names) == 1:
                score = lddt
            else:
                score = _qs_with_model_penalty(ref_anchor, predictions[:, anchor], chain_index, model_penalty)
            result.extend(zip(score.tolist(), lddt.tolist(), strict=True))
        return result

    anchor_rows = {name: rows[name][anchors[rows[name]]] for name in names}
    max_anchors = max((len(value) for value in anchor_rows.values()), default=0)

    def padded(value):
        result = ref.new_full((max_anchors, 3), torch.nan)
        result[: len(value)] = value
        return result

    ref_chains = {name: padded(ref[index]) for name, index in anchor_rows.items()}
    model_chains = {
        (name, candidate): padded(torch.as_tensor(projected[name, candidate][anchors[rows[name]]], device=device))
        for name in names
        for candidate in candidates[name]
    }

    def connected(mapping, name, candidate):
        # Protein connectivity is evaluated for all options together in growth_scores.
        if not nucleic.any():
            return True
        for other, other_candidate in mapping.items():
            reference_distance = pairwise_distance(ref_chains[name], ref_chains[other])
            model_distance = pairwise_distance(model_chains[name, candidate], model_chains[other, other_candidate])
            if bool(((reference_distance < 30) & ((reference_distance - model_distance).abs() < 4)).any()):
                return True
        return False

    def growth_scores(mapping, options):
        if nucleic.any():
            old = scores([mapping])[0][0]
            return old, scores([trial for _, _, trial in options])
        values = np.full((1, len(sites), 3), np.nan, dtype=np.float64)
        for name, candidate in mapping.items():
            values[0, rows[name]] = projected[name, candidate]
        model_coordinates = torch.as_tensor(values, device=device)[:, anchor]
        old_numerator, old_denominator = _qs_components(ref_anchor, model_coordinates, chain_index, model_penalty)
        old_score = old_numerator / old_denominator.clamp_min(torch.finfo(old_numerator.dtype).tiny)
        old = None
        other_names = list(mapping)
        result = []
        batch_size = max(1, 1_000_000 // max(1, len(mapping) * max_anchors**2))
        for group in batched(options, batch_size):
            reference_left = torch.stack([ref_chains[name] for name, _, _ in group])[:, None]
            model_left = torch.stack([model_chains[name, candidate] for name, candidate, _ in group])[:, None]
            reference_right = torch.stack([ref_chains[name] for name in other_names])[None]
            model_right = torch.stack([model_chains[name, mapping[name]] for name in other_names])[None]
            ref_distance = pairwise_distance(reference_left, reference_right)
            model_distance = pairwise_distance(model_left, model_right)
            adjacent = ((ref_distance <= 8).sum(dim=(-2, -1)) >= 3) & ((model_distance <= 8).sum(dim=(-2, -1)) >= 3)
            matched, total = _qs_terms(ref_distance, model_distance)
            ref_weight = (-2 * ((ref_distance - 5).clamp_min(0) / 4.28).square()).exp()
            model_weight = (-2 * ((model_distance - 5).clamp_min(0) / 4.28).square()).exp()
            ref_penalty = ref_weight.masked_fill(~(ref_distance < 12), 0).sum(dim=(-2, -1))
            model_penalty_pair = model_weight.masked_fill(~(model_distance < 12), 0).sum(dim=(-2, -1))
            increment = matched.masked_fill(~adjacent, 0).sum(dim=-1)
            change = (total - ref_penalty - model_penalty_pair).masked_fill(~adjacent, 0).sum(dim=-1)
            score = (old_numerator + 2 * increment) / (old_denominator + 2 * change).clamp_min(
                torch.finfo(old_numerator.dtype).tiny
            )
            score = score.masked_fill(increment <= 0, -torch.inf)
            if old is None:
                old, *values = torch.cat((old_score, score)).tolist()
            else:
                values = score.tolist()
            result.extend((value, 0.0) for value in values)
        return old, result

    return select_rectangular_mapping(names, candidates, required, scores, connected, growth_scores)


def _matched_model_chains(
    reference: Structure,
    models: Sequence[Structure],
    mappings: Sequence[dict[str, str]],
    assignments: Sequence[dict[str, str]],
    observations: np.ndarray,
    anchors: np.ndarray,
    chains: np.ndarray,
) -> np.ndarray:
    """Include short polymer chains when their declared residue correspondence is known."""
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
        expected = _chain_signature(reference, name)
        if expected is None or None in expected[1] or len(expected[1]) != len(set(expected[1])):
            continue
        for index in np.flatnonzero(~matched[:, chain]):
            model = models[index]
            model_name = model_names[index]
            actual = _chain_signature(model, model_name)
            paired = _component_positions(reference, model, name, model_name) if actual is not None else None
            if actual is None or (actual != expected and paired is None):
                continue
            model_system = model.system
            entity = model_system.instance_entity[model_system.instance_index([model_name])[0]]
            if (
                not known(model_system.entity_type_state[entity])
                or model_system.entity_type[entity] != EntityType.POLYMER
            ):
                continue
            matched[index, chain] = actual == expected or (
                paired is not None and polymer_components_compatible(reference, paired[0], model, paired[1])
            )
    return matched


def _parameter_tensors(
    candidates: Sequence[tuple[int, ...]],
    table: dict,
    links: dict,
    names: np.ndarray,
    components: np.ndarray,
    residue: np.ndarray,
    nucleic: np.ndarray,
    coordinates: Tensor,
    width: int,
) -> tuple[Tensor, Tensor, Tensor]:
    selection: list[tuple[int, ...]] = []
    means, stds, pro_rows, omegas, cis = [], [], [], [], []
    atom_at = {(int(r), str(n)): i for i, (r, n) in enumerate(zip(residue, names, strict=True))}
    for indices in candidates:
        rs = sorted({int(residue[i]) for i in indices})
        pro = False
        if len(rs) == 1:
            values = table.get(str(components[indices[0]]), {})
        elif all(nucleic[i] for i in indices):
            values = links["NA"]
        elif not any(nucleic[i] for i in indices) and len(rs) == 2:
            later = next(str(components[i]) for i in indices if residue[i] == rs[-1])
            pro = later == "PRO"
            values = links["PRO_TRANS" if pro else "GLY" if later == "GLY" else "PEPTIDE"]
        else:
            continue
        key = "_".join(names[i] for i in indices)
        reverse = "_".join(names[i] for i in reversed(indices))
        params = values.get(key, values.get(reverse))
        if params is None:
            continue
        if pro:
            omega = tuple(atom_at.get(rn, -1) for rn in ((rs[0], "CA"), (rs[0], "C"), (rs[1], "N"), (rs[1], "CA")))
            alt = links["PRO_CIS"].get(key, links["PRO_CIS"].get(reverse))
            if -1 in omega or alt is None:
                continue
            pro_rows.append(len(selection))
            omegas.append(omega)
            cis.append(alt)
        selection.append(indices)
        means.append(params[0])
        stds.append(params[1])
    device = coordinates.device
    row_indices = torch.as_tensor(selection, dtype=torch.long, device=device).reshape(-1, width)
    mean = coordinates.new_tensor(means)
    deviation = coordinates.new_tensor(stds)
    if pro_rows:
        probes = coordinates[:, torch.as_tensor(omegas, device=device), :]
        finite = torch.isfinite(probes).all(dim=(-2, -1))
        is_cis = dihedral_angle(*probes.unbind(dim=-2), backend="eager").abs() < 1.57
        rows = torch.as_tensor(pro_rows, device=device)
        alt_mean, alt_std = coordinates.new_tensor(cis).unbind(dim=-1)
        mean = mean.expand(len(coordinates), -1).clone()
        deviation = deviation.expand(len(coordinates), -1).clone()
        mean[:, rows] = torch.where(is_cis, alt_mean, mean[:, rows]).masked_fill(~finite, torch.nan)
        deviation[:, rows] = torch.where(is_cis, alt_std, deviation[:, rows])
    return row_indices, mean, deviation


def _close_pairs(
    coordinates: Tensor,
    bonds: Sequence[tuple[int, int]],
    elements: np.ndarray,
    thiol: np.ndarray,
) -> tuple[Tensor, Tensor]:
    n = coordinates.shape[-2]
    radii = coordinates.new_tensor([_CLASH_RADII.get(int(z), 0.0) for z in elements])
    sulfurs = torch.as_tensor(thiol, device=coordinates.device)
    required_overlap, thiol_cutoff = 1.5, 1.03
    if coordinates.is_cuda and n >= 512:
        spatial_pairs = spatial_clash_pairs(
            coordinates, bonds, radii, sulfurs, required_overlap=required_overlap, thiol_cutoff=thiol_cutoff
        )
        if spatial_pairs is not None:
            return spatial_pairs
    axis = torch.arange(n, device=coordinates.device)
    edges = torch.as_tensor(bonds, dtype=torch.long, device=coordinates.device).reshape(-1, 2)
    pairs, thresholds = [], []
    block = max(1, 1_000_000 // (len(coordinates) * n))
    for start in range(0, n, block):
        end = min(n, start + block)
        cutoff = radii[start:end, None] + radii[None, :] - required_overlap
        cutoff = torch.where(sulfurs[start:end, None] & sulfurs[None, :], thiol_cutoff, cutoff)
        eligible = (axis[start:end, None] < axis[None, :]) & (radii[start:end, None] > 0) & (radii[None, :] > 0)
        eb = edges[(edges[:, 0] >= start) & (edges[:, 0] < end)]
        eligible[eb[:, 0] - start, eb[:, 1]] = False
        distance = pairwise_distance(coordinates[:, start:end], coordinates)
        i, j = ((distance < cutoff).any(dim=0) & eligible).nonzero(as_tuple=True)
        pairs.append(torch.stack((i + start, j), dim=-1))
        thresholds.append(cutoff[i, j])
    return torch.cat(pairs), torch.cat(thresholds)


def _check_stereochemistry(
    structure: Structure,
    coordinates: Tensor,
    atoms: np.ndarray,
    residue: np.ndarray,
    names: np.ndarray,
    nucleic: np.ndarray,
    stereo: dict,
    *,
    backbone_links: np.ndarray | None = None,
) -> StereochemistryResult:
    system = structure.system
    device = coordinates.device
    components = system.text("component", system.component_symbol[residue])
    backbone = torch.as_tensor(
        np.where(nucleic, np.isin(names, _NUCLEIC_BACKBONE), np.isin(names, _PROTEIN_BACKBONE)), device=device
    )
    local = {int(atom): idx for idx, atom in enumerate(atoms)}
    bonds = [
        (min(local[a], local[b]), max(local[a], local[b]))
        for a, b in system.edge_index.T.tolist()
        if a in local and b in local and a != b
    ]
    if backbone_links is not None:
        already_bonded = set(bonds)
        for a, b in backbone_links.tolist():
            if a in local and b in local:
                edge = (min(local[a], local[b]), max(local[a], local[b]))
                if edge not in already_bonded:
                    bonds.append(edge)
                    already_bonded.add(edge)
    neighbors: dict[int, list[int]] = defaultdict(list)
    for a, b in bonds:
        neighbors[a].append(b)
        neighbors[b].append(a)
    angles = [(a, middle, b) for middle, others in neighbors.items() for a, b in combinations(others, 2)]
    bond_ids, bond_mean, bond_std = _parameter_tensors(
        bonds, stereo["bond_data"], _BOND_LINK, names, components, residue, nucleic, coordinates, 2
    )
    angle_ids, angle_mean, angle_std = _parameter_tensors(
        angles, stereo["angle_data"], _ANGLE_LINK, names, components, residue, nucleic, coordinates, 3
    )
    clash_ids, cutoff = _close_pairs(
        coordinates, bonds, system.atomic_number[atoms], (components == "CYS") & (names == "SG")
    )
    return stereochemistry(
        coordinates,
        torch.as_tensor(residue, device=device),
        backbone,
        bond_indices=bond_ids,
        bond_mean=bond_mean,
        bond_std=bond_std,
        angle_indices=angle_ids,
        angle_mean=angle_mean,
        angle_std=angle_std,
        clash_indices=clash_ids,
        clash_cutoff=cutoff,
    )


def _different_chemistry_axes(
    reference: Structure,
    models: Sequence[Structure],
    mappings: Sequence[dict[str, str]],
    residue: np.ndarray,
    sites: list[AtomSite],
) -> dict[int, np.ndarray]:
    """Collect atom projections of the model frames needing their own restraints."""
    system = reference.system
    residues = np.unique(residue)
    refs = system.component_refs(residues)
    names = system.text("component", system.component_symbol[residues])
    different = {}
    for frame, (model, mapping) in enumerate(zip(models, mappings, strict=True), start=1):
        model_system = model.system
        component_sites = [AtomSite(ref.instance, ref.component, "") for ref in refs]
        model_refs = [
            ComponentRef(site.instance, site.component)
            for site in _mapped_sites(reference, model, component_sites, mapping)
        ]
        rows = model_system.component_index(model_refs)
        present = rows >= 0
        actual = model_system.text("component", model_system.component_symbol[rows[present]])
        if (actual != names[present]).any():
            model_sites = _mapped_sites(reference, model, sites, mapping)
            different[frame] = model_system.atom_index(model_sites)
    return different


def _standard_backbone_links(
    reference: Structure, atoms: np.ndarray, residue: np.ndarray, names: np.ndarray, chains: np.ndarray
) -> np.ndarray:
    """Find reference bonds between consecutive standard polymer backbone atoms."""
    system = reference.system
    local = np.full(len(system.atom_symbol), -1, dtype=np.int64)
    local[atoms] = np.arange(len(atoms))
    covalent = known(system.bond_kind_state) & (system.bond_kind == BondKind.COVALENT)
    pairs = local[system.edge_index[:, covalent].T]
    pairs = pairs[(pairs >= 0).all(axis=-1)]
    positions = reference.component_sequence_number[residue]
    placed = known(reference.component_sequence_number_state[residue])
    pairs = pairs[(chains[pairs[:, 0]] == chains[pairs[:, 1]]) & placed[pairs].all(axis=-1)]
    pairs = np.where((positions[pairs[:, 0]] <= positions[pairs[:, 1]])[:, None], pairs, pairs[:, ::-1])
    previous, following = pairs.T
    steps = positions[following] - positions[previous] == 1
    peptide = (names[previous] == "C") & (names[following] == "N")
    nucleotide = (names[previous] == "O3'") & (names[following] == "P")
    return pairs[steps & (peptide | nucleotide)]


def _project_backbone_links(
    model: Structure, indices: np.ndarray, links: np.ndarray, positions: np.ndarray, elements: np.ndarray
) -> np.ndarray:
    """Use standard reference links only at equivalent declared model endpoints."""
    system = model.system
    endpoints = indices[links]
    present = (endpoints >= 0).all(axis=-1)
    endpoints, links = endpoints[present], links[present]
    same_element = known(system.atomic_number_state[endpoints]) & (system.atomic_number[endpoints] == elements[links])
    owners = np.searchsorted(system.component_atom_ptr, endpoints, side="right") - 1
    same_position = known(model.component_sequence_number_state[owners]) & (
        model.component_sequence_number[owners] == positions[links]
    )
    return endpoints[(same_element & same_position).all(axis=-1)]


_RIGID_METRICS = ("rmsd", "gdt_ts", "tm_score")
_MAX_RIGID_SEARCH_POINTS = 8_000_000


class _CaseGeometry(NamedTuple):
    scores: list[dict[str, float]]
    stereo: dict[str, list[int]]
    mappings: list[dict[str, str]]


def _complex_rigid_scores(
    coordinates: Tensor, mapped: Tensor, observed_anchors: np.ndarray, nucleic: np.ndarray
) -> list[dict[str, float]]:
    """Rigidly fit all observed reference polymer anchors in one frame."""
    if observed_anchors.sum() < 3:
        return [dict.fromkeys(_RIGID_METRICS, float("nan")) for _ in coordinates[1:]]
    indices = torch.as_tensor(np.flatnonzero(observed_anchors), device=coordinates.device)
    reference = coordinates[0].index_select(0, indices)
    models = coordinates[1:].index_select(1, indices)
    models.masked_fill_(~mapped.index_select(1, indices)[..., None], torch.nan)
    # Mixed assemblies use one global length scale. Select the scale by the
    # dominant observed anchor type, with protein at a tie.
    use_nucleic_scale = 2 * np.count_nonzero(nucleic[observed_anchors]) > len(indices)
    # The number of starting windows grows with the trace length. Limit the
    # number of candidate-window pairs to keep long traces in smaller batches.
    batch_size = max(1, _MAX_RIGID_SEARCH_POINTS // (len(indices) * len(indices)))
    records: list[dict[str, float]] = []
    for batch in models.split(batch_size):
        paired = torch.isfinite(batch).all(dim=-1)
        insufficient = paired.sum(dim=-1) < 3
        scores = torch.stack(
            (
                aligned_rmsd_from_coordinates(reference, batch, align_mask=paired),
                gdt_ts_from_coordinates(reference, batch),
                tm_score_from_coordinates(reference, batch, nucleic_acid=use_nucleic_scale),
            ),
            dim=-1,
        ).masked_fill(insufficient[..., None], torch.nan)
        records.extend(dict(zip(_RIGID_METRICS, row, strict=True)) for row in scores.tolist())
    return records


@torch.inference_mode()
def case_geometry(
    reference: Structure,
    models: Sequence[Structure],
    device: torch.device,
    stereo: dict | None,
    *,
    rigid: bool,
) -> _CaseGeometry:
    """Compute assembly-wide metrics once per prediction across all polymer targets."""
    atoms, residue, names, nucleic, chains = _polymer_atoms(reference)
    if not len(atoms):
        metrics = ("lddt", *_RIGID_METRICS) if rigid else ("lddt",)
        return _CaseGeometry([dict.fromkeys(metrics, float("nan")) for _ in models], {}, [{} for _ in models])
    system = reference.system
    refs = system.component_refs(residue)
    sites = [AtomSite(ref.instance, ref.component, name) for ref, name in zip(refs, names.tolist(), strict=True)]
    components = system.text("component", system.component_symbol[residue])
    # Place chemically compatible model chains on the declared reference axis.
    elements = system.atomic_number[atoms]
    chain_names = system.text("instance", system.instance_symbol[np.unique(chains)]).tolist()
    selected = [
        _model_chain_slots(reference, model, chain_names, sites, atoms, residue, names, nucleic, chains, device)
        for model in models
    ]
    slots = [slot for slot, _ in selected]
    xyz = [coordinates_on_axis(reference, atoms)]
    for model, slot in zip(models, slots, strict=True):
        mapping = {name: slot.get(name, "") for name in chain_names}
        model_sites = _mapped_sites(reference, model, sites, mapping)
        xyz.append(coordinates_on_axis(model, model.system.atom_index(model_sites), elements=elements))
    observations = np.stack(xyz)
    # Chain eligibility still reads the observations in their original order.
    coordinates = torch.tensor(observations, device=device)
    assignments: list[dict[str, str]] = [{} for _ in models]
    pending = [i for i, (_, optimized) in enumerate(selected) if not optimized]
    if pending:
        indices = torch.as_tensor([0, *(i + 1 for i in pending)], device=device)
        reordered, mappings = select_chain_mappings(
            reference, sites, names, components, nucleic, coordinates.index_select(0, indices)
        )
        coordinates.index_copy_(0, indices, reordered)
        for i, mapping in zip(pending, mappings, strict=True):
            assignments[i] = mapping
    mappings = []
    for slot, assignment in zip(slots, assignments, strict=True):
        mapping = {}
        for name in chain_names:
            actual = slot.get(assignment.get(name, name))
            if actual is None and name not in slot.values():
                continue
            if actual != name:
                mapping[name] = actual or ""
        mappings.append(mapping)
    anchors = np.where(nucleic, names == "C3'", names == "CA")
    matched = _matched_model_chains(reference, models, mappings, assignments, observations, anchors, chains)
    mapped = torch.as_tensor(matched, device=device).index_select(1, torch.as_tensor(chains, device=device))
    scores = (
        _complex_rigid_scores(coordinates, mapped, anchors & np.isfinite(observations[0]).all(axis=-1), nucleic)
        if rigid
        else [{} for _ in models]
    )
    residues = torch.as_tensor(residue, device=device)
    evidence: dict[str, list[int]] = {}
    if stereo is not None:
        different = _different_chemistry_axes(reference, models, mappings, residue, sites)
        shared = [frame for frame in range(len(coordinates)) if frame not in different]
        shared_index = shared if different else slice(None)
        shared_xyz = coordinates[shared_index]
        result = _check_stereochemistry(reference, shared_xyz, atoms, residue, names, nucleic, stereo)
        coordinates[shared_index] = shared_xyz.masked_fill(~result.keep[..., None], torch.nan)
        for key in ("bad_bonds", "bad_angles", "clashes"):
            values = evidence[key] = [0] * len(coordinates)
            for frame, count in zip(shared, getattr(result, key).sum(dim=-1).tolist(), strict=True):
                values[frame] = count
        if different:
            links = _standard_backbone_links(reference, atoms, residue, names, chains)
            positions = reference.component_sequence_number[residue]
        for frame, indices in different.items():
            model = models[frame - 1]
            model_atoms, model_residue, model_names, model_nucleic, _ = _polymer_atoms(model)
            if not len(model_atoms):
                continue
            model_xyz = torch.as_tensor(coordinates_on_axis(model, model_atoms), device=device)[None, ...]
            # Some prediction CIFs omit polymer junction declarations.
            # Retain corresponding standard links between mapped endpoints.
            backbone_links = _project_backbone_links(model, indices, links, positions, elements)
            result = _check_stereochemistry(
                model,
                model_xyz,
                model_atoms,
                model_residue,
                model_names,
                model_nucleic,
                stereo,
                backbone_links=backbone_links,
            )
            keep = torch.zeros(len(model.system.atom_symbol) + 1, dtype=torch.bool, device=device)
            keep[model_atoms] = result.keep[0]
            # Missing atoms index the trailing false sentinel.
            coordinates[frame].masked_fill_(~keep[indices, None], torch.nan)
            for key, values in evidence.items():
                values[frame] = int(getattr(result, key).sum())
    symmetry = torch.as_tensor(
        symmetric_atom_pairs(names.tolist(), components.tolist(), residue.tolist()), device=device
    )
    predicted = coordinates[1:].masked_fill(~mapped[..., None], torch.nan)
    lddt = residue_lddt_from_coordinates(coordinates[0], predicted, residues, symmetry_pairs=symmetry)
    for row, value in zip(scores, lddt.tolist(), strict=True):
        row["lddt"] = value
    return _CaseGeometry(scores, evidence, mappings)


def case_lddt(
    reference: Structure, models: Sequence[Structure], device: torch.device, stereo: dict | None
) -> tuple[list[float], dict[str, list[int]], list[dict[str, str]]]:
    """Compute full-complex lDDT once for all polymer-target rows in a FoldBench case."""
    scores, evidence, mappings = case_geometry(reference, models, device, stereo, rigid=False)
    return [row["lddt"] for row in scores], evidence, mappings
