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

r"""FoldBench polymer restraint parameterization, ensemble filtering, and reference validation."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from itertools import combinations
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor

from ...data.molecular import AtomSite, BondKind, BondOrigin, ComponentRef, MonomerType, NstdLinkage
from ...data.structure import CopyKind, Structure
from ...metrics.correspondence.polymer import (
    NUCLEIC_BACKBONE,
    PHOSPHATE_ALIASES,
    PROTEIN_BACKBONE,
    coordinates_on_axis,
    mapped_polymer_sites,
    observed_atom_mask,
    placed_atom_mask,
    polymer_atoms,
)
from ...metrics.stereochemistry import (
    CLASH_RADII,
    StereochemistryResult,
    close_clash_pairs,
    measure_restraints,
    outside_restraint_tolerance,
    stereochemistry,
)
from ...modules.geometry import dihedral_angle
from ...provenance import Record, SubjectKind, known

if TYPE_CHECKING:
    from ...io.report import ReadReport

# Polymer link means and deviations used by the OpenStructure 2.8 FoldBench protocol.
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
_BOND_TOLERANCE = 12.0


def can_score_reference(reference: Structure, report: ReadReport) -> bool:
    r"""Accept conflicts confined to hydrogen or CCD oxygen naming on an observed phosphodiester."""
    ambiguous = report.records.where(code="ambiguous_connection")
    if any(ambiguous[i].detail["covalent"] for i in range(len(ambiguous))):
        return False

    conflicts = report.conflicts()
    system = reference.system
    for i in range(len(conflicts)):
        conflict = conflicts[i]
        if conflict.code not in {"observed_leaving_atom", "placed_leaving_atom"}:
            return False
        atom = conflict.detail["atom"]
        if not isinstance(atom, int) or atom < 0 or atom >= len(system.atomic_number):
            return False
        if not known(system.atomic_number_state[atom]):
            return False
        if system.atomic_number[atom] == 1:
            continue
        if conflict.code != "observed_leaving_atom" or not _observed_phosphodiester(reference, conflict, atom):
            return False
    return True


def check_structure_stereochemistry(
    structure: Structure,
    coordinates: Tensor,
    atoms: np.ndarray,
    residue: np.ndarray,
    names: np.ndarray,
    nucleic: np.ndarray,
    stereo: dict,
    *,
    backbone_links: np.ndarray | None = None,
    fragment_seams: set[tuple[int, int]] | None = None,
) -> StereochemistryResult:
    r"""Evaluate FoldBench polymer bond, angle, and clash restraints on a structure's atom axis."""
    system = structure.system
    device = coordinates.device
    components = system.text("component", system.component_symbol[residue])
    canonical = np.asarray(
        [
            PHOSPHATE_ALIASES.get(name, name) if is_nucleic else name
            for name, is_nucleic in zip(names, nucleic, strict=True)
        ]
    )
    backbone = torch.as_tensor(
        np.where(nucleic, np.isin(canonical, NUCLEIC_BACKBONE), np.isin(names, PROTEIN_BACKBONE)), device=device
    )

    bonds, clash_bonds = _stereochemistry_bonds(
        structure, atoms, residue, names, nucleic, backbone_links=backbone_links, fragment_seams=fragment_seams
    )
    neighbors: dict[int, list[int]] = defaultdict(list)
    for a, b in bonds:
        neighbors[a].append(b)
        neighbors[b].append(a)
    angles = [(a, middle, b) for middle, others in neighbors.items() for a, b in combinations(others, 2)]

    proline_like = _proline_like_residues(structure, atoms, residue, names)
    covalent = set(bonds)
    bond_ids, bond_mean, bond_std, bond_values = _parameter_tensors(
        bonds,
        stereo["bond_data"],
        _BOND_LINK,
        canonical,
        components,
        residue,
        nucleic,
        coordinates,
        2,
        proline_like,
        covalent,
    )
    angle_ids, angle_mean, angle_std, angle_values = _parameter_tensors(
        angles,
        stereo["angle_data"],
        _ANGLE_LINK,
        canonical,
        components,
        residue,
        nucleic,
        coordinates,
        3,
        proline_like,
        covalent,
    )
    clash_ids, cutoff = close_clash_pairs(
        coordinates, clash_bonds, system.atomic_number[atoms], (components == "CYS") & (names == "SG")
    )
    return stereochemistry(
        coordinates,
        torch.as_tensor(residue, device=device),
        backbone,
        bond_indices=bond_ids,
        bond_mean=bond_mean,
        bond_std=bond_std,
        bond_tolerance=_BOND_TOLERANCE,
        angle_indices=angle_ids,
        angle_mean=angle_mean,
        angle_std=angle_std,
        restraint_measurements=(bond_values, angle_values),
        clash_indices=clash_ids,
        clash_cutoff=cutoff,
    )


@torch.inference_mode()
def evaluate_ensemble_stereochemistry(
    reference: Structure,
    models: Sequence[Structure],
    mappings: Sequence[dict[str, str]],
    coordinates: Tensor,
    observations: np.ndarray,
    atoms: np.ndarray,
    residue: np.ndarray,
    names: np.ndarray,
    nucleic: np.ndarray,
    chains: np.ndarray,
    elements: np.ndarray,
    projected: Sequence[np.ndarray],
    stereo: dict,
) -> tuple[Tensor, dict[str, list[int]]]:
    r"""Filter violating polymer atoms across reference and candidate frames without mutating ``coordinates``."""
    device = coordinates.device
    filtered = coordinates.clone()
    fragment_seams = _reference_fragment_seams(reference, atoms, residue, observations[0])
    phosphate_seams = _occupied_phosphate_seams(reference, atoms)
    reference_seams = fragment_seams | phosphate_seams
    different = _different_chemistry_axes(
        reference, models, mappings, atoms, residue, names, nucleic, projected, phosphate_seams
    )
    shared = [frame for frame in range(len(filtered)) if frame not in different]
    batches = [(shared, reference_seams)]
    if fragment_seams:
        batches = [(shared[:1], reference_seams), (shared[1:], phosphate_seams)]

    evidence = {key: [0] * len(filtered) for key in ("bad_bonds", "bad_angles", "clashes")}
    for frames, seams in batches:
        if not frames:
            continue
        index = slice(None) if len(frames) == len(filtered) else frames
        xyz = filtered[index]
        result = check_structure_stereochemistry(
            reference, xyz, atoms, residue, names, nucleic, stereo, fragment_seams=seams
        )
        filtered[index] = xyz.masked_fill(~result.keep[..., None], torch.nan)
        for key, values in evidence.items():
            for frame, count in zip(frames, getattr(result, key).sum(dim=-1).tolist(), strict=True):
                values[frame] = count

    if different:
        links = _standard_backbone_links(reference, atoms, residue, names, chains)
        peptide_seams = links[:0]
        if reference_seams:
            keep = np.asarray([tuple(sorted(pair)) not in reference_seams for pair in links.tolist()], dtype=bool)
            removed = links[~keep]
            peptide_seams = removed[(names[removed] == ("C", "N")).all(axis=-1)]
            links = links[keep]
        positions = reference.component_sequence_number[residue]

    for frame, indices in different.items():
        model = models[frame - 1]
        model_atoms, model_residue, model_names, model_nucleic, _ = polymer_atoms(model)
        if not len(model_atoms):
            continue
        model_xyz = torch.as_tensor(coordinates_on_axis(model, model_atoms), device=device)[None, ...]
        backbone_links = _project_backbone_links(model, indices, links, positions, elements)
        if len(peptide_seams):
            measured = _project_backbone_links(
                model, indices, peptide_seams, positions, elements, measured_peptide=True
            )
            backbone_links = np.concatenate((backbone_links, measured))
        result = check_structure_stereochemistry(
            model,
            model_xyz,
            model_atoms,
            model_residue,
            model_names,
            model_nucleic,
            stereo,
            backbone_links=backbone_links,
            fragment_seams=_occupied_phosphate_seams(model, model_atoms),
        )
        keep = torch.zeros(len(model.system.atom_symbol) + 1, dtype=torch.bool, device=device)
        keep[model_atoms] = result.keep[0]
        filtered[frame].masked_fill_(~keep[indices, None], torch.nan)
        for key, values in evidence.items():
            values[frame] = int(getattr(result, key).sum())
    return filtered, evidence


def _observed_phosphodiester(reference: Structure, conflict: Record, leaving: int) -> bool:
    r"""Check the observed heavy-atom subgraph while leaving its CCD chemistry unresolved."""
    system = reference.system
    observations = observed_atom_mask(reference)
    subject, phosphorus = conflict.subject
    if (
        subject != SubjectKind.ATOM
        or not 0 <= phosphorus < len(system.atomic_number)
        or system.atomic_number[phosphorus] != 15
        or not known(system.atomic_number_state[phosphorus])
        or not observations[phosphorus]
        or system.atomic_number[leaving] != 8
        or not observations[leaving]
        or not conflict.sources
        or any(source.category != "atom_site" for source in conflict.sources)
    ):
        return False

    edges = system.edge_index
    incident = np.flatnonzero((edges == phosphorus).any(axis=0))
    adjacent = edges[:, incident].sum(axis=0) - phosphorus
    elements = system.atomic_number[adjacent]
    kind = system.bond_kind[incident]
    if not known(system.bond_kind_state[incident]).all() or not known(system.atomic_number_state[adjacent]).all():
        return False
    heavy = (elements != 1) & (kind == BondKind.COVALENT)
    neighbours, bonds = adjacent[heavy], incident[heavy]
    occupied = observations[neighbours]
    observed, unplaced = neighbours[occupied], neighbours[~occupied]
    if len(observed) != 4 or len(set(observed.tolist())) != 4 or len(unplaced) != 1 or leaving not in observed:
        return False
    missing = int(unplaced[0])
    if system.atomic_number[missing] != 8:
        return False

    # Each candidate terminal oxygen has phosphorus as its sole covalent heavy neighbour.
    for oxygen in (leaving, missing):
        oxy_edges = np.flatnonzero((edges == oxygen).any(axis=0))
        peers = edges[:, oxy_edges].sum(axis=0) - oxygen
        if not known(system.bond_kind_state[oxy_edges]).all() or not known(system.atomic_number_state[peers]).all():
            return False
        heavy_peers = peers[(system.bond_kind[oxy_edges] == BondKind.COVALENT) & (system.atomic_number[peers] != 1)]
        if heavy_peers.tolist() != [phosphorus]:
            return False

    junction = system.bond_origin[bonds[occupied]] == BondOrigin.JUNCTION
    if junction.sum() != 1:
        return False
    previous = int(observed[junction][0])
    atom_component = system.component_atom_ptr
    components = np.searchsorted(atom_component[1:], [previous, phosphorus, *observed, missing], side="right")
    first, current = components[:2]
    if first + 1 != current or current in system.instance_component_ptr:
        return False
    if (
        not (known(system.component_monomer_type_state[components[:2]])).all()
        or not np.isin(system.component_monomer_type[components[:2]], (MonomerType.RNA, MonomerType.DNA)).all()
    ):
        return False
    if not (components[2:-1][~junction] == current).all() or components[-1] != current:
        return False

    previous_name, phosphorus_name, leaving_name, missing_name = system.text(
        "atom", system.atom_symbol[[previous, phosphorus, leaving, missing]]
    )
    internal_names = system.text("atom", system.atom_symbol[observed[~junction]])
    if (
        previous_name != "O3'"
        or phosphorus_name != "P"
        or leaving_name in {"O3'", "O5'"}
        or missing_name in {"O3'", "O5'"}
        or "O5'" not in internal_names
    ):
        return False
    elements = system.atomic_number[observed]
    if not np.isin(elements, (8, 16)).all() or np.count_nonzero(elements == 16) > 1:
        return False
    distance = np.linalg.norm(reference.coordinates[observed] - reference.coordinates[phosphorus], axis=-1)
    return bool(
        ((distance >= np.where(elements == 8, 1.25, 1.65)) & (distance <= np.where(elements == 8, 1.90, 2.15))).all()
    )


def _proline_like_residues(structure: Structure, atoms: np.ndarray, residue: np.ndarray, names: np.ndarray) -> set[int]:
    r"""Identify residues forming a saturated five-membered pyrrolidine ring across N–CA–CB–CG–CD."""
    system = structure.system
    local = np.full(len(system.atom_symbol), -1, dtype=np.int64)
    local[atoms] = np.arange(len(atoms))
    covalent = known(system.bond_kind_state) & (system.bond_kind == BondKind.COVALENT)
    pairs = local[system.edge_index[:, covalent].T]
    mapped = (pairs >= 0).all(axis=-1)
    pairs = pairs[mapped]
    intra = residue[pairs[:, 0]] == residue[pairs[:, 1]]
    orders = system.bond_order[covalent][mapped][intra]

    neighbors: dict[int, set[int]] = defaultdict(set)
    nonsingle: set[tuple[int, int]] = set()
    for (first, second), order in zip(pairs[intra].tolist(), orders.tolist(), strict=True):
        neighbors[first].add(second)
        neighbors[second].add(first)
        if order != 1:
            nonsingle.add((min(first, second), max(first, second)))

    rows: dict[str, dict[int, int]] = {name: {} for name in ("N", "CA", "CB", "CG", "CD")}
    for atom, (component, name) in enumerate(zip(residue, names, strict=True)):
        if name in rows:
            rows[name][int(component)] = atom

    elements = system.atomic_number[atoms]
    result = set()
    for component in rows["N"].keys() & rows["CA"].keys() & rows["CB"].keys() & rows["CG"].keys() & rows["CD"].keys():
        nitrogen, alpha, beta, gamma, delta = (row[component] for row in rows.values())
        ring_bonds = ((nitrogen, alpha), (alpha, beta), (beta, gamma), (gamma, delta), (delta, nitrogen))
        if (
            elements[nitrogen] == 7
            and (elements[[alpha, beta, gamma, delta]] == 6).all()
            and neighbors[nitrogen] == {alpha, delta}
            and neighbors[delta] == {nitrogen, gamma}
            and not nonsingle.intersection((min(first, second), max(first, second)) for first, second in ring_bonds)
            and beta in neighbors[alpha]
            and gamma in neighbors[beta]
            and delta in neighbors[gamma]
        ):
            result.add(component)
    return result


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
    proline_like: set[int],
    bonds: set[tuple[int, int]],
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    r"""Resolve intra-residue and polymer-link restraint targets, choosing cis/trans proline by omega."""
    selection: list[tuple[int, ...]] = []
    means, stds, pro_rows, pro_groups, cis = [], [], [], [], []
    junctions: dict[tuple[int, ...], int] = {}
    atom_at = {(int(r), str(n)): i for i, (r, n) in enumerate(zip(residue, names, strict=True))}

    for indices in candidates:
        rs = sorted({int(residue[i]) for i in indices})
        pro = False
        if len(rs) == 1:
            values = table.get(str(components[indices[0]]), {})
        elif all(nucleic[i] for i in indices):
            values = links["NA"]
        elif not any(nucleic[i] for i in indices) and len(rs) == 2:
            for first, second in zip(indices, indices[1:]):
                if residue[first] != residue[second] and {names[first], names[second]} == {"C", "N"}:
                    carbon, nitrogen = (first, second) if names[first] == "C" else (second, first)
                    rs = [int(residue[carbon]), int(residue[nitrogen])]
                    for site, cap in ((carbon, "ACE"), (nitrogen, "NH2")):
                        alpha = atom_at.get((int(residue[site]), "CA"), -1)
                        if components[site] != cap and (min(site, alpha), max(site, alpha)) not in bonds:
                            rs = []
                            break
                    break
            if not rs:
                continue
            later = next(str(components[i]) for i in indices if residue[i] == rs[-1])
            pro = later == "PRO" or rs[-1] in proline_like
            values = links["PRO_TRANS" if pro else "GLY" if later == "GLY" else "PEPTIDE"]
        else:
            continue

        key = "_".join(names[i] for i in indices)
        reverse = "_".join(names[i] for i in reversed(indices))
        params = values.get(key, values.get(reverse))
        if params is None:
            continue
        if pro:
            alt = links["PRO_CIS"].get(key, links["PRO_CIS"].get(reverse))
            if alt is None:
                continue
            if alt != params:
                omega = tuple(atom_at.get(rn, -1) for rn in ((rs[0], "CA"), (rs[0], "C"), (rs[1], "N"), (rs[1], "CA")))
                pro_rows.append(len(selection))
                pro_groups.append(junctions.setdefault(omega, len(junctions)))
                cis.append(alt)
        selection.append(indices)
        means.append(params[0])
        stds.append(params[1])

    device = coordinates.device
    row_indices = torch.as_tensor(selection, dtype=torch.long, device=device).reshape(-1, width)
    measurements = measure_restraints(coordinates, row_indices)
    mean = coordinates.new_tensor(means)
    deviation = coordinates.new_tensor(stds)
    if pro_rows:
        omega_indices = torch.as_tensor(list(junctions), device=device)
        probes = coordinates[:, omega_indices.clamp_min(0), :]
        first, carbon, nitrogen, last = probes.unbind(dim=-2)
        axis = nitrogen - carbon
        omega_known = (omega_indices >= 0).all(dim=-1) & torch.isfinite(probes).all(dim=(-2, -1))
        omega_known &= torch.linalg.cross(first - carbon, axis).ne(0).any(dim=-1)
        omega_known &= torch.linalg.cross(axis, last - nitrogen).ne(0).any(dim=-1)
        omega = dihedral_angle(first, carbon, nitrogen, last, backend="eager")
        omega_known &= torch.isfinite(omega)
        use_cis = omega_known & (omega.abs() < 1.57)

        rows = torch.as_tensor(pro_rows, device=device)
        groups = torch.as_tensor(pro_groups, device=device)
        alt_mean, alt_std = coordinates.new_tensor(cis).unbind(dim=-1)
        frames, missing = (~omega_known[:, groups]).nonzero(as_tuple=True)
        if frames.numel():
            value = measurements[frames, rows[missing]]
            trans_bad = outside_restraint_tolerance(
                value, mean[rows[missing]], deviation[rows[missing]], _BOND_TOLERANCE
            )
            cis_bad = outside_restraint_tolerance(value, alt_mean[missing], alt_std[missing], _BOND_TOLERANCE)
            difference = trans_bad.int() - cis_bad.int()
            counts = torch.zeros_like(use_cis, dtype=difference.dtype)
            counts.index_put_((frames, groups[missing]), difference, accumulate=True)
            # Minimize violations over one phase per junction. Tied violations
            # touch the same backbone C and N and exclude the same residues.
            use_cis |= counts > 0

        mean = mean.expand(len(coordinates), -1).clone()
        deviation = deviation.expand(len(coordinates), -1).clone()
        mean[:, rows] = torch.where(use_cis[:, groups], alt_mean, mean[:, rows])
        deviation[:, rows] = torch.where(use_cis[:, groups], alt_std, deviation[:, rows])
    return row_indices, mean, deviation, measurements


def _covalent_pairs(structure: Structure, atoms: np.ndarray, *, include_order: bool = False) -> np.ndarray:
    r"""Extract sorted covalent atom pairs on a local atom axis."""
    system = structure.system
    local = np.full(len(system.atom_symbol), -1, dtype=np.int64)
    local[atoms] = np.arange(len(atoms))
    covalent = known(system.bond_kind_state) & (system.bond_kind == BondKind.COVALENT)
    pairs = np.sort(local[system.edge_index[:, covalent].T], axis=-1)
    valid = (pairs[:, 0] >= 0) & (pairs[:, 0] < pairs[:, 1])
    pairs = pairs[valid]
    order = np.lexsort((pairs[:, 1], pairs[:, 0]))
    if include_order:
        return np.column_stack((pairs[order], system.bond_order[covalent][valid][order]))
    return pairs[order]


def _reference_fragment_seams(
    reference: Structure, atoms: np.ndarray, residue: np.ndarray, coordinates: np.ndarray
) -> set[tuple[int, int]]:
    r"""Find inferred junctions spanning discontinuous author numbering and nonbonded distances."""
    system = reference.system
    implicit = (system.bond_origin == BondOrigin.JUNCTION) & (system.bond_connection_type < 0)
    local = np.full(len(system.atom_symbol), -1, dtype=np.int64)
    local[atoms] = np.arange(len(atoms))
    pairs = np.sort(local[system.edge_index[:, implicit].T], axis=-1)
    pairs = pairs[(pairs >= 0).all(axis=-1)]
    components = residue[pairs]
    numbered = known(reference.component_author_number_state[components]).all(axis=-1)
    author = reference.component_author_number[components]
    pairs = pairs[numbered & (np.abs(author[:, 1] - author[:, 0]) > 1)]
    if not len(pairs):
        return set()

    endpoints = atoms[pairs]
    elements = system.atomic_number[endpoints]
    limits = np.asarray([[CLASH_RADII.get(element, 0) for element in pair] for pair in elements])
    names = system.text("atom", system.atom_symbol[endpoints])
    peptide = ((names == ("C", "N")).all(axis=-1) & (elements == (6, 7)).all(axis=-1)) | (
        (names == ("N", "C")).all(axis=-1) & (elements == (7, 6)).all(axis=-1)
    )
    peptide &= (system.component_monomer_type[residue[pairs]] == MonomerType.PROTEIN).all(axis=-1)
    upper = limits.sum(axis=-1)
    mean, std = _BOND_LINK["PEPTIDE"]["C_N"]
    upper[peptide] = mean + _BOND_TOLERANCE * std
    distances = np.linalg.norm(coordinates[pairs[:, 0]] - coordinates[pairs[:, 1]], axis=-1)
    seams = pairs[(limits > 0).all(axis=-1) & (distances > upper)]
    return {(a, b) for a, b in seams.tolist()}


def _occupied_phosphate_seams(structure: Structure, atoms: np.ndarray) -> set[tuple[int, int]]:
    r"""Discard inferred O3'–P junctions when a declared bond occupies the phosphate."""
    system = structure.system
    covalent = known(system.bond_kind_state) & (system.bond_kind == BondKind.COVALENT)
    declared = covalent & (system.bond_connection_type >= 0)
    inferred = covalent & (system.bond_origin == BondOrigin.JUNCTION) & ~declared
    if not declared.any() or not inferred.any():
        return set()
    explicit = system.edge_index[:, declared].T
    owners = np.searchsorted(system.component_atom_ptr[1:], explicit, side="right")
    explicit = explicit[owners[:, 0] != owners[:, 1]]
    names = system.text("atom", system.atom_symbol)
    partners: dict[int, set[int]] = defaultdict(set)
    for first, second in explicit.tolist():
        if names[first] == "P":
            partners[first].add(second)
        if names[second] == "P":
            partners[second].add(first)
    if not partners:
        return set()

    local = np.full(len(names), -1, dtype=np.int64)
    local[atoms] = np.arange(len(atoms))
    seams: set[tuple[int, int]] = set()
    for first, second in system.edge_index[:, inferred].T.tolist():
        oxygen, phosphate = (first, second) if names[first] == "O3'" else (second, first)
        if (
            names[oxygen] == "O3'"
            and phosphate in partners
            and oxygen not in partners[phosphate]
            and system.atomic_number[oxygen] == 8
            and system.atomic_number[phosphate] == 15
            and local[oxygen] >= 0
            and local[phosphate] >= 0
        ):
            a, b = int(local[oxygen]), int(local[phosphate])
            seams.add((min(a, b), max(a, b)))
    return seams


def _nucleotide_three_prime_oxygen(
    atoms: dict[str, int], graph: dict[int, set[int]], element: np.ndarray
) -> int | None:
    r"""Identify the 3' hydroxyl from the component's heavy-atom graph."""
    oxygen = atoms.get("O3'")
    if oxygen is not None and element[oxygen] == 8 and len(graph[oxygen]) == 1:
        return oxygen

    # Follow the carbon path from the glycosidic carbon around the furanose ring.
    candidates: set[int] = set()
    for bridge in atoms.values():
        linked = graph[bridge]
        if element[bridge] != 8 or len(linked) != 2 or not all(element[atom] == 6 for atom in linked):
            continue
        for first in linked:
            if not any(element[atom] == 7 for atom in graph[first]):
                continue
            (fourth,) = linked - {first}
            for second in graph[first] - {fourth}:
                if element[second] != 6:
                    continue
                for third in (graph[second] & graph[fourth]) - {first}:
                    if element[third] == 6:
                        candidates.update(atom for atom in graph[third] if element[atom] == 8 and len(graph[atom]) == 1)
    return candidates.pop() if len(candidates) == 1 else None


def _furanose_carbon(carbon: int, graph: dict[int, set[int]], element: np.ndarray) -> bool:
    r"""Check whether the backbone carbon belongs to a five-membered C4O ring."""
    if element[carbon] != 6:
        return False
    for first, last in combinations(graph[carbon], 2):
        for second in graph[first] - {carbon, last}:
            for third in (graph[second] & graph[last]) - {carbon, first}:
                ring = (element[first], element[second], element[third], element[last])
                if ring.count(6) == 3 and ring.count(8) == 1:
                    return True
    return False


def _nucleotide_bond_repairs(
    structure: Structure,
    atoms: np.ndarray,
    residue: np.ndarray,
    names: np.ndarray,
    nucleic: np.ndarray,
    bonds: Sequence[tuple[int, int]],
    fragment_seams: set[tuple[int, int]] | None = None,
) -> tuple[set[tuple[int, int]], set[tuple[int, int]]]:
    r"""Recover CCD phosphate bonds and identify junctions with standard parameters."""
    if not nucleic.any():
        return set(), set()
    system = structure.system
    elements = system.atomic_number[atoms]
    by_residue: dict[int, dict[str, int]] = defaultdict(dict)
    for index in np.flatnonzero(nucleic).tolist():
        by_residue[int(residue[index])][str(names[index])] = index

    graph: dict[int, set[int]] = defaultdict(set)
    linked = {tuple(sorted((int(residue[a]), int(residue[b])))) for a, b in fragment_seams or ()}
    junctions: set[tuple[int, int]] = set()
    for first, second in bonds:
        if residue[first] == residue[second]:
            graph[first].add(second)
            graph[second].add(first)
        else:
            linked.add(tuple(sorted((int(residue[first]), int(residue[second])))))
            if nucleic[first] and nucleic[second]:
                if names[first] == "O3'" and names[second] == "P":
                    junctions.add((first, second))
                elif names[second] == "O3'" and names[first] == "P":
                    junctions.add((second, first))

    positions = structure.component_sequence_number
    placed = known(structure.component_sequence_number_state)
    chains = np.repeat(np.arange(len(system.instance_symbol)), np.diff(system.instance_component_ptr))
    known_bonds = set(bonds)
    recovered: set[tuple[int, int]] = set()
    placed_atoms = placed_atom_mask(structure, atoms)
    for row, sites in by_residue.items():
        phosphate = sites.get("P")
        if phosphate is None or elements[phosphate] != 15:
            continue
        attached = {str(names[index]) for index in graph[phosphate] if elements[index] == 8}
        for legacy, canonical in PHOSPHATE_ALIASES.items():
            pair = (legacy, canonical)
            if all(name in sites and placed_atoms[sites[name]] for name in pair):
                continue
            if legacy in attached or canonical in attached:
                for name in pair:
                    index = sites.get(name)
                    if index is not None and elements[index] == 8:
                        recovered.add((min(phosphate, index), max(phosphate, index)))
        previous = row - 1
        if (previous, row) in linked or previous not in by_residue or "O5'" not in attached:
            continue
        chain = chains[row]
        entity = system.instance_entity[chain]
        if not (
            chains[previous] == chain
            and not system.instance_connections_complete[chain]
            and structure.instance_copy_kind[chain] != CopyKind.RECIPE
            and system.entity_nstd_linkage[entity] != NstdLinkage.YES
            and placed[previous]
            and placed[row]
            and positions[row] == positions[previous] + 1
        ):
            continue
        oxygen = _nucleotide_three_prime_oxygen(by_residue[previous], graph, elements)
        if oxygen is not None:
            recovered.add((min(phosphate, oxygen), max(phosphate, oxygen)))
            if names[oxygen] == "O3'":
                junctions.add((oxygen, phosphate))

    standard: set[tuple[int, int]] = set()
    for oxygen, phosphate in junctions:
        o5 = by_residue[int(residue[phosphate])].get("O5'")
        if (
            elements[oxygen] != 8
            or elements[phosphate] != 15
            or len(graph[oxygen]) != 1
            or o5 is None
            or o5 not in graph[phosphate]
            or not all(elements[index] == 8 for index in graph[phosphate])
        ):
            continue
        (c3,) = graph[oxygen]
        c5 = graph[o5] - {phosphate}
        if len(c5) != 1:
            continue
        (c5_atom,) = c5
        c4 = graph[c5_atom] - {o5}
        if (
            elements[c5_atom] == 6
            and len(c4) == 1
            and _furanose_carbon(c3, graph, elements)
            and _furanose_carbon(next(iter(c4)), graph, elements)
        ):
            standard.add((min(oxygen, phosphate), max(oxygen, phosphate)))
    return recovered - known_bonds, standard


def _stereochemistry_bonds(
    structure: Structure,
    atoms: np.ndarray,
    residue: np.ndarray,
    names: np.ndarray,
    nucleic: np.ndarray,
    *,
    backbone_links: np.ndarray | None = None,
    fragment_seams: set[tuple[int, int]] | None = None,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    r"""Return bond restraints and clash exclusions from this occurrence's topology."""
    bonds = [
        (a, b)
        for a, b in _covalent_pairs(structure, atoms).tolist()
        if not fragment_seams or (a, b) not in fragment_seams
    ]
    if backbone_links is not None:
        local = {int(atom): idx for idx, atom in enumerate(atoms)}
        already_bonded = set(bonds)
        for a, b in backbone_links.tolist():
            if a in local and b in local:
                edge = (min(local[a], local[b]), max(local[a], local[b]))
                if edge not in already_bonded and (not fragment_seams or edge not in fragment_seams):
                    bonds.append(edge)
                    already_bonded.add(edge)
    recovered, standard = _nucleotide_bond_repairs(structure, atoms, residue, names, nucleic, bonds, fragment_seams)
    clash_bonds = [*bonds, *sorted(recovered)]
    bonds = [(a, b) for a, b in bonds if residue[a] == residue[b] or not (nucleic[a] and nucleic[b])]
    bonds.extend(sorted((a, b) for a, b in recovered if residue[a] == residue[b]))
    bonds.extend(sorted(standard))
    return bonds, clash_bonds


def _different_chemistry_axes(
    reference: Structure,
    models: Sequence[Structure],
    mappings: Sequence[dict[str, str]],
    atoms: np.ndarray,
    residue: np.ndarray,
    names: np.ndarray,
    nucleic: np.ndarray,
    projected: Sequence[np.ndarray],
    phosphate_seams: set[tuple[int, int]],
) -> dict[int, np.ndarray]:
    r"""Collect atom projections of the model frames needing their own restraints."""
    system = reference.system
    residues = np.unique(residue)
    refs = system.component_refs(residues)
    component_names = system.text("component", system.component_symbol[residues])
    bonds = _covalent_pairs(reference, atoms, include_order=True)
    elements = system.atomic_number[atoms]
    component_sites = [AtomSite(ref.instance, ref.component, "") for ref in refs]
    occurrence = np.searchsorted(residues, residue)
    phosphate_bonds = (
        _stereochemistry_bonds(reference, atoms, residue, names, nucleic, fragment_seams=phosphate_seams)
        if nucleic.any()
        else None
    )

    different = {}
    for frame, (model, mapping, indices) in enumerate(zip(models, mappings, projected, strict=True), start=1):
        model_system = model.system
        model_refs = [
            ComponentRef(site.instance, site.component)
            for site in mapped_polymer_sites(model, reference, component_sites, mapping)
        ]
        rows = model_system.component_index(model_refs)
        present = rows >= 0
        actual = model_system.text("component", model_system.component_symbol[rows[present]])
        model_atoms, model_residue, model_names, model_nucleic, _ = polymer_atoms(model)
        if (
            not present.all()
            or (actual != component_names[present]).any()
            or (np.diff(rows) <= 0).any()
            or not np.array_equal(np.sort(indices), model_atoms)
            or not np.array_equal(model_system.atomic_number[indices], elements)
            or not np.array_equal(_covalent_pairs(model, indices, include_order=True), bonds)
        ):
            different[frame] = indices
            continue
        order = np.searchsorted(model_atoms, indices)
        if (
            not np.array_equal(model_names[order], names)
            or not np.array_equal(model_nucleic[order], nucleic)
            or not np.array_equal(model_residue[order], rows[occurrence])
        ):
            different[frame] = indices
            continue
        if phosphate_bonds is not None:
            model_bonds = _stereochemistry_bonds(
                model,
                indices,
                model_residue[order],
                names,
                nucleic,
                fragment_seams=_occupied_phosphate_seams(model, indices),
            )
            if model_bonds != phosphate_bonds:
                different[frame] = indices
    return different


def _standard_backbone_links(
    reference: Structure, atoms: np.ndarray, residue: np.ndarray, names: np.ndarray, chains: np.ndarray
) -> np.ndarray:
    r"""Find reference bonds between consecutive standard polymer backbone atoms."""
    pairs = _covalent_pairs(reference, atoms)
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
    model: Structure,
    indices: np.ndarray,
    links: np.ndarray,
    positions: np.ndarray,
    elements: np.ndarray,
    *,
    measured_peptide: bool = False,
) -> np.ndarray:
    r"""Use standard reference links only at equivalent declared model endpoints."""
    system = model.system
    endpoints = indices[links]
    present = (endpoints >= 0).all(axis=-1)
    endpoints, links = endpoints[present], links[present]
    same_element = known(system.atomic_number_state[endpoints]) & (system.atomic_number[endpoints] == elements[links])
    owners = np.searchsorted(system.component_atom_ptr, endpoints, side="right") - 1
    instances = np.searchsorted(system.instance_component_ptr, owners, side="right") - 1
    same_position = known(model.component_sequence_number_state[owners]) & (
        model.component_sequence_number[owners] == positions[links]
    )
    matched = (same_element & same_position & ~system.instance_connections_complete[instances]).all(axis=-1)
    endpoints = endpoints[matched]
    if measured_peptide:
        owners = owners[matched]
        numbered = known(model.component_author_number_state[owners]).all(axis=-1)
        author = model.component_author_number[owners]
        xyz = coordinates_on_axis(model, endpoints.reshape(-1)).reshape(-1, 2, 3)
        length = np.linalg.norm(xyz[:, 1] - xyz[:, 0], axis=-1)
        mean, std = _BOND_LINK["PEPTIDE"]["C_N"]
        endpoints = endpoints[
            numbered & (author[:, 1] == author[:, 0] + 1) & (np.abs(length - mean) <= _BOND_TOLERANCE * std)
        ]
    return endpoints
