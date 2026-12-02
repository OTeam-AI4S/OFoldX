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

r"""Polymer component, chain, and atom correspondences across structures."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import Tensor

from ...data.molecular import AtomSite, EntityType, MonomerType
from ...data.structure import CoordinateEvidence, Structure
from ...data.tokenization import Encoding, token_classes
from ...provenance import known

PHOSPHATE_ALIASES = {"O1P": "OP1", "O2P": "OP2", "O3P": "OP3"}
PROTEIN_BACKBONE = ("N", "CA", "C", "O")
NUCLEIC_BACKBONE = ("P", "OP1", "OP2", "OP3", "O5'", "C5'", "C4'", "C3'", "C2'", "C1'", "O4'", "O3'", "O2'")
POLYMER_RECEPTORS = {
    "polypeptide(L)": "protein",
    "polypeptide(D)": "protein",
    "polydeoxyribonucleotide": "dna",
    "polyribonucleotide": "rna",
    "polydeoxyribonucleotide/polyribonucleotide hybrid": "hybrid",
}


def polymer_backbone_mask(names: np.ndarray, nucleic: np.ndarray) -> np.ndarray:
    r"""Select backbone atoms, recognizing both phosphate oxygen spellings in nucleic acids."""
    return np.where(nucleic, np.isin(names, (*NUCLEIC_BACKBONE, *PHOSPHATE_ALIASES)), np.isin(names, PROTEIN_BACKBONE))


def lddt_residue_index(
    reference: Structure, residue: np.ndarray, chains: np.ndarray, *, device: torch.device | str
) -> Tensor:
    r"""Number residues in stable reference-chain name order for lDDT tie breaking."""
    system = reference.system
    pointer = system.instance_component_ptr
    order = np.argsort(system.text("instance", system.instance_symbol), kind="stable")
    sizes = np.diff(pointer)[order]
    starts = np.empty_like(sizes)
    starts[order] = sizes.cumsum() - sizes
    return torch.as_tensor(starts[chains] + (residue - pointer[chains]), dtype=torch.long, device=device)


def polymer_atom_indices(
    prediction: Structure,
    sites: Sequence[AtomSite],
    nucleic: np.ndarray,
    elements: np.ndarray,
    *,
    reference_observed: np.ndarray | None = None,
) -> np.ndarray:
    r"""Resolve reference names before alternate phosphate names without reusing an observed atom."""
    system = prediction.system
    indices = system.atom_index(sites, reference=True)
    aliases = PHOSPHATE_ALIASES | {canonical: legacy for legacy, canonical in PHOSPHATE_ALIASES.items()}
    eligible = np.flatnonzero(nucleic & (elements == 8)).tolist()
    rows = [i for i in eligible if sites[i].atom in aliases]
    if not rows:
        return indices
    exact = indices[rows]
    placed = exact >= 0
    placed[placed] &= (
        placed_atom_mask(prediction, exact[placed])
        & known(system.atomic_number_state[exact[placed]])
        & (system.atomic_number[exact[placed]] == 8)
    )
    observed = np.ones(len(rows), dtype=bool) if reference_observed is None else reference_observed[rows]
    claimed = set(exact[placed & observed].tolist())
    alternate = [row for row, present, required in zip(rows, placed, observed, strict=True) if required and not present]
    options = system.atom_index(
        [AtomSite(sites[i].instance, sites[i].component, aliases[sites[i].atom]) for i in alternate], reference=True
    )
    usable = options >= 0
    usable[usable] &= (
        placed_atom_mask(prediction, options[usable])
        & known(system.atomic_number_state[options[usable]])
        & (system.atomic_number[options[usable]] == 8)
    )
    for row, option in zip(np.asarray(alternate, dtype=np.int64)[usable], options[usable], strict=True):
        if option not in claimed:
            indices[indices == option] = -1
            indices[row] = option
            claimed.add(option)
    return indices


def polymer_components_compatible(
    predicted: Structure,
    predicted_rows: np.ndarray,
    reference: Structure,
    reference_rows: np.ndarray,
) -> bool:
    r"""
    Compare component identities on an already matched declared position axis.

    A differing component matches only when one side is the other side's
    canonical CCD parent. Distinct modifications of the same parent retain
    their separate identities.
    """
    if predicted_rows.shape != reference_rows.shape:
        return False
    pred, ref = predicted.system, reference.system
    different = pred.text("component", pred.component_symbol[predicted_rows]) != ref.text(
        "component", ref.component_symbol[reference_rows]
    )
    if not different.any():
        return True

    actual = predicted_rows[different]
    expected = reference_rows[different]
    pred_classes, ref_classes = token_classes(pred), token_classes(ref)
    pred_encoding = pred_classes.encoding[actual]
    ref_encoding = ref_classes.encoding[expected]
    parent_match = ((pred_encoding == Encoding.PARENT) & (ref_encoding == Encoding.EXACT)) | (
        (pred_encoding == Encoding.EXACT) & (ref_encoding == Encoding.PARENT)
    )
    return bool((parent_match & (pred_classes.token[actual] == ref_classes.token[expected])).all())


def polymer_component_pairs(
    predicted: Structure,
    predicted_rows: np.ndarray,
    reference: Structure,
    reference_rows: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    r"""
    Pair chemically compatible polymer components at uniquely declared positions.

    One chain may omit positions from the other or add a terminal sequence that shifts
    the label position origin. A terminal offset must give one unambiguous match.
    Returns ``(predicted_paired, reference_paired)`` component row arrays, or ``None``.
    """
    if not (
        known(predicted.component_sequence_number_state[predicted_rows]).all()
        and known(reference.component_sequence_number_state[reference_rows]).all()
    ):
        return None
    pred_positions = predicted.component_sequence_number[predicted_rows].tolist()
    ref_positions = reference.component_sequence_number[reference_rows].tolist()
    pred_lookup = dict(zip(pred_positions, predicted_rows, strict=True))
    ref_lookup = dict(zip(ref_positions, reference_rows, strict=True))
    if len(pred_lookup) != len(predicted_rows) or len(ref_lookup) != len(reference_rows):
        return None
    shared = pred_lookup.keys() & ref_lookup.keys()
    if shared and (pred_lookup.keys() <= ref_lookup.keys() or ref_lookup.keys() <= pred_lookup.keys()):
        positions = sorted(shared)
        pred_paired = np.asarray([pred_lookup[position] for position in positions])
        ref_paired = np.asarray([ref_lookup[position] for position in positions])
        if polymer_components_compatible(predicted, pred_paired, reference, ref_paired):
            return pred_paired, ref_paired

    short = min(len(pred_lookup), len(ref_lookup))
    if short < 4 or len(pred_lookup) == len(ref_lookup):
        return None
    pred_axis = np.asarray(sorted(pred_lookup))
    ref_axis = np.asarray(sorted(ref_lookup))
    matches = []
    for window in (slice(0, short), slice(-short, None)):
        pred_window = pred_axis if len(pred_axis) == short else pred_axis[window]
        ref_window = ref_axis if len(ref_axis) == short else ref_axis[window]
        if not np.array_equal(np.diff(pred_window), np.diff(ref_window)):
            continue
        pred_paired = np.asarray([pred_lookup[position] for position in pred_window])
        ref_paired = np.asarray([ref_lookup[position] for position in ref_window])
        if polymer_components_compatible(predicted, pred_paired, reference, ref_paired):
            matches.append((pred_paired, ref_paired))
    return matches[0] if len(matches) == 1 else None


def observed_atom_mask(structure: Structure, atoms: np.ndarray | None = None) -> np.ndarray:
    r"""Choose observed coordinates with positive or unspecified occupancy."""
    indices = slice(None) if atoms is None else atoms
    return (structure.coordinate_evidence[indices] == CoordinateEvidence.OBSERVED) & placed_atom_mask(structure, atoms)


def placed_atom_mask(structure: Structure, atoms: np.ndarray | None = None) -> np.ndarray:
    r"""Choose placed coordinates with positive or unspecified occupancy."""
    indices = slice(None) if atoms is None else atoms
    return structure.coordinate_mask[indices] & (
        ~known(structure.occupancy_state[indices]) | (structure.occupancy[indices] > 0)
    )


def coordinates_on_axis(
    structure: Structure, indices: np.ndarray, *, elements: np.ndarray | None = None, observed_only: bool = False
) -> np.ndarray:
    r"""
    Return coordinates on an atom axis, with ``NaN`` for absent atoms.

    Negative indices mark unmatched atom names. When reference elements are
    supplied, only known equal elements contribute coordinates. Use
    ``observed_only`` for an experimental reference axis.
    """
    present = indices >= 0
    selected = indices[present]
    available = observed_atom_mask(structure, selected) if observed_only else placed_atom_mask(structure, selected)
    if elements is not None:
        system = structure.system
        available &= known(system.atomic_number_state[selected]) & (system.atomic_number[selected] == elements[present])
    present[present] = available
    coordinates = np.full((len(indices), 3), np.nan, dtype=np.float64)
    coordinates[present] = structure.coordinates[indices[present]]
    return coordinates


def polymer_atoms(structure: Structure) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r"""Extract non-OXT heavy polymer atom indices, component owners, reference names, nucleic flags, and chains."""
    system = structure.system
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
    names = system.reference_atom_names()
    heavy = (
        polymer
        & (nucleic | peptide)
        & known(system.atomic_number_state)
        & (system.atomic_number > 1)
        & (names != "OXT")
    )
    atoms = np.flatnonzero(heavy)
    return atoms, owner[atoms], names[atoms], nucleic[atoms], chains[atoms]


def mapped_polymer_sites(
    predicted: Structure,
    reference: Structure,
    sites: Sequence[AtomSite],
    mapping: dict[str, str],
    *,
    component_pairs: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> list[AtomSite]:
    r"""Translate reference polymer sites to predicted chains and component ordinals.

    An explicit table supplies the selected (predicted, reference) rows per reference
    chain, including positional matches for redesigned sequences. Otherwise, infer
    the pairs from the declared identities. An empty chain label means unmatched.
    """
    ordinals: dict[str, dict[int, int] | None] = {}
    for name in {site.instance for site in sites}:
        candidate = mapping.get(name, name)
        if not candidate or predicted.system.instance_index([candidate])[0] < 0:
            ordinals[name] = {}
            continue
        if component_pairs is None:
            paired = polymer_component_pairs(
                predicted, chain_rows(predicted, candidate), reference, chain_rows(reference, name)
            )
        else:
            paired = component_pairs.get(name)
        if paired is None:
            ordinals[name] = None
            continue
        pred_rows, ref_rows = paired
        pred_start = predicted.system.instance_component_ptr[predicted.system.instance_index([candidate])[0]]
        ref_start = reference.system.instance_component_ptr[reference.system.instance_index([name])[0]]
        ordinals[name] = {int(a - ref_start): int(b - pred_start) for a, b in zip(ref_rows, pred_rows, strict=True)}
    result = []
    for site in sites:
        candidate = mapping.get(site.instance, site.instance)
        positions = ordinals[site.instance]
        ordinal = site.component if positions is None else positions.get(site.component, -1)
        result.append(AtomSite(candidate, ordinal, site.atom))
    return result


def chain_rows(structure: Structure, chain: str) -> np.ndarray:
    r"""Return component indices owned by a named molecular instance."""
    system = structure.system
    idx = system.instance_index([chain])[0]
    if idx < 0:
        raise ValueError(f"Missing structure label chain {chain!r}")
    return np.arange(*system.instance_component_ptr[idx : idx + 2])


def component_chain_signature(structure: Structure, chain: str, chain_type: str) -> tuple:
    r"""Return component chemistry and declared polymer sequence positions for a named chain."""
    rows = chain_rows(structure, chain)
    return component_signature(structure, chain, chain_type, rows)


def component_signature(structure: Structure, chain: str, chain_type: str, rows: np.ndarray) -> tuple:
    r"""Read the chemistry and declared positions of a chain's component rows."""
    system = structure.system
    names = tuple(system.text("component", system.component_symbol[rows]).tolist())
    if chain_type == "ligand":
        return names
    positions = structure.component_sequence_number[rows].tolist()
    if not known(structure.component_sequence_number_state[rows]).all() or len(set(positions)) != len(rows):
        raise ValueError(f"Chain {chain!r} needs unique declared polymer positions")
    return names, tuple(positions)


def assembly_receptors(structure: Structure, excluded: tuple[str, ...]) -> list[tuple[str, str]]:
    r"""List declared polymer receptor chain labels and their normalized receptor types."""
    system = structure.system
    entities = system.instance_entity
    declared = (
        known(system.entity_type_state[entities])
        & (system.entity_type[entities] == EntityType.POLYMER)
        & known(system.entity_polymer_type_state[entities])
    )
    names = system.text("instance", system.instance_symbol[declared])
    types = system.text("polymer_type", system.entity_polymer_type[entities[declared]])
    return [
        (label, POLYMER_RECEPTORS[polymer])
        for label, polymer in zip(names.tolist(), types.tolist(), strict=True)
        if label not in excluded and polymer in POLYMER_RECEPTORS
    ]
