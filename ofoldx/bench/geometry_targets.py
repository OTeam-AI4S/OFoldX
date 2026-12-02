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

r"""FoldBench target tables and canonical reference atom correspondences."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..data.molecular import AtomSite, EntityType
from ..data.structure import Structure
from ..metrics.ligand import ligand_pocket_mask
from ..provenance import known
from .polymer_matching import coordinates_on_axis, polymer_components_compatible

MONOMER_TYPES = ("monomer_protein", "monomer_dna", "monomer_rna")
INTERFACE_TYPES = (
    "interface_antibody_antigen",
    "interface_protein_protein",
    "interface_protein_peptide",
    "interface_protein_dna",
    "interface_protein_rna",
)
LIGAND_TYPE = "interface_protein_ligand"
LIGAND_CONTACT_CUTOFF = 6.0
TARGET_TYPES = (*MONOMER_TYPES, *INTERFACE_TYPES, LIGAND_TYPE)

_PROTEIN_BACKBONE = ("N", "CA", "C", "O")
_NUCLEIC_BACKBONE = ("P", "OP1", "OP2", "OP3", "O5'", "C5'", "C4'", "C3'", "C2'", "C1'", "O4'", "O3'", "O2'")
_POLYMER_RECEPTORS = {
    "polypeptide(L)": "protein",
    "polypeptide(D)": "protein",
    "polydeoxyribonucleotide": "dna",
    "polyribonucleotide": "rna",
    "polydeoxyribonucleotide/polyribonucleotide hybrid": "hybrid",
}
_CLASH_RADII = {6: 1.70, 7: 1.55, 8: 1.52, 15: 1.80, 16: 1.80}


@dataclass(frozen=True)
class Target:
    kind: str
    chains: tuple[str, ...]
    chain_types: tuple[str, ...]


class CandidateIdentityError(ValueError):
    """A prediction cannot be mapped to the specified FoldBench target."""


class TargetGeometryError(ValueError):
    """The reference lacks the required geometry for a FoldBench target."""


def load_targets(directory: Path, kinds: tuple[str, ...]) -> dict[str, list[Target]]:
    """Read requested FoldBench target rows in their declared order."""
    targets: dict[str, list[Target]] = {}
    for kind in kinds:
        if kind not in TARGET_TYPES:
            raise ValueError(f"Unknown FoldBench target type: {kind!r}")
        table = directory / f"{kind}.csv"
        with table.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                chains: tuple[str, ...]
                chain_types: tuple[str, ...]
                if kind in MONOMER_TYPES:
                    chains, chain_types = (row["chain_id"],), (kind.removeprefix("monomer_"),)
                else:
                    prefix = "native" if kind == LIGAND_TYPE else "interface"
                    chains = tuple(row[f"{prefix}_chain_id_{i}"] for i in (1, 2))
                    chain_types = tuple(row[f"{prefix}_chain_type_{i}"].lower() for i in (1, 2))
                case_id = row["pdb_id"]
                target = Target(kind, chains, chain_types)
                case_targets = targets.setdefault(case_id, [])
                if not case_id or not all(chains) or len(set(chains)) != len(chains) or target in case_targets:
                    raise ValueError(f"Invalid or duplicate FoldBench target {case_id!r}, {target}")
                if kind == LIGAND_TYPE and chain_types.count("ligand") != 1:
                    raise ValueError(f"Expected one ligand chain in FoldBench target {case_id!r}, {target}")
                case_targets.append(target)
    return targets


def _chain_rows(structure: Structure, chain: str) -> np.ndarray:
    system = structure.system
    idx = system.instance_index([chain])[0]
    if idx < 0:
        raise ValueError(f"Missing structure label chain {chain!r}")
    return np.arange(*system.instance_component_ptr[idx : idx + 2])


def _signature(structure: Structure, chain: str, chain_type: str) -> tuple:
    rows = _chain_rows(structure, chain)
    system = structure.system
    names = tuple(system.text("component", system.component_symbol[rows]).tolist())
    if chain_type == "ligand":
        return names
    positions = structure.component_sequence_number[rows].tolist()
    if not known(structure.component_sequence_number_state[rows]).all() or len(set(positions)) != len(rows):
        raise ValueError(f"Chain {chain!r} needs unique declared polymer positions")
    return names, tuple(positions)


def _assembly_receptors(reference: Structure, excluded: tuple[str, ...]) -> list[tuple[str, str]]:
    system = reference.system
    entities = system.instance_entity
    declared = (
        known(system.entity_type_state[entities])
        & (system.entity_type[entities] == EntityType.POLYMER)
        & known(system.entity_polymer_type_state[entities])
    )
    names = system.text("instance", system.instance_symbol[declared])
    types = system.text("polymer_type", system.entity_polymer_type[entities[declared]])
    return [
        (label, _POLYMER_RECEPTORS[polymer])
        for label, polymer in zip(names.tolist(), types.tolist(), strict=True)
        if label not in excluded and polymer in _POLYMER_RECEPTORS
    ]


def _ligand_contact_atoms(
    coordinates: np.ndarray, owners: np.ndarray, ligand: np.ndarray, device: torch.device | str
) -> np.ndarray:
    """Retain each receptor residue that can contribute to a ligand metric."""
    receptor = ~ligand
    _, residue = np.unique(owners[receptor], return_inverse=True)
    contact = ligand_pocket_mask(
        torch.as_tensor(coordinates[receptor], device=device),
        torch.as_tensor(coordinates[ligand], device=device),
        torch.as_tensor(residue, device=device),
        cutoff=LIGAND_CONTACT_CUTOFF,
    )
    selected = ligand.copy()
    selected[receptor] = contact.cpu().numpy()
    return selected


@dataclass(frozen=True)
class GeometryScope:
    reference: Structure
    target: Target
    coordinates: np.ndarray
    atoms: np.ndarray
    sites: tuple[AtomSite, ...]
    residue: np.ndarray
    chains: np.ndarray
    elements: np.ndarray
    components: np.ndarray
    backbone: np.ndarray
    anchors: np.ndarray
    signatures: tuple[tuple[str, str, tuple], ...]
    ligand_topology_complete: bool

    @classmethod
    def prepare(cls, reference: Structure, target: Target, *, device: torch.device | str = "cpu") -> GeometryScope:
        system = reference.system
        owner = np.repeat(np.arange(len(system.component_symbol)), np.diff(system.component_atom_ptr))
        names = system.text("atom", system.atom_symbol)
        heavy = known(system.atomic_number_state) & (system.atomic_number > 1)
        observed = reference.coordinate_mask
        chains_to_score = list(zip(target.chains, target.chain_types, strict=True))
        if target.kind == LIGAND_TYPE:
            chains_to_score.extend(_assembly_receptors(reference, target.chains))
        groups = []
        signatures = []
        ligand_topology_complete = False
        for index, (chain, chain_type) in enumerate(chains_to_score):
            required = index < len(target.chains)
            try:
                rows = _chain_rows(reference, chain)
                signature = _signature(reference, chain, chain_type)
            except ValueError as error:
                if required:
                    raise TargetGeometryError(str(error)) from error
                continue
            if len(rows):
                start, stop = system.component_atom_ptr[[rows[0], rows[-1] + 1]]
                selected = heavy[start:stop] & observed[start:stop]
                if chain_type != "ligand":
                    selected = selected & (names[start:stop] != "OXT")
                elif selected.any():
                    ligand_topology_complete = bool(
                        (system.component_heavy_atoms_complete[rows] & system.component_topology_complete[rows]).all()
                    )
                    if ligand_topology_complete:
                        # Keep CCD atom slots so a valid symmetry may exchange an observed and an unobserved atom.
                        selected = heavy[start:stop]
                atoms = np.flatnonzero(selected) + start
            else:
                atoms = np.empty(0, dtype=np.int64)
            if not len(atoms):
                if required:
                    raise TargetGeometryError(f"Reference chain {chain!r} has no observed heavy atoms")
                continue
            groups.append(atoms)
            signatures.append((chain, chain_type, signature))

        atoms = np.concatenate(groups)
        chains = np.repeat(np.arange(len(groups)), [len(group) for group in groups])
        coordinates = coordinates_on_axis(reference, atoms)
        if target.kind == LIGAND_TYPE:
            ligand = chains == target.chain_types.index("ligand")
            selected = _ligand_contact_atoms(coordinates, owner[atoms], ligand, device)
            atoms, chains = atoms[selected], chains[selected]
            coordinates = coordinates[selected]
        owners = owner[atoms]
        refs = system.component_refs(owners)
        atom_names = names[atoms]
        is_nucleic = np.isin([kind for _, kind, _ in signatures], ("dna", "rna", "hybrid"))[chains]
        sites = tuple(
            AtomSite(ref.instance, ref.component, str(name)) for ref, name in zip(refs, atom_names, strict=True)
        )
        return cls(
            reference,
            target,
            coordinates,
            atoms,
            sites,
            owners,
            chains,
            system.atomic_number[atoms],
            system.text("component", system.component_symbol[owners]),
            np.where(is_nucleic, np.isin(atom_names, _NUCLEIC_BACKBONE), np.isin(atom_names, _PROTEIN_BACKBONE)),
            atom_names == np.where(is_nucleic, "C3'", "CA"),
            tuple(signatures),
            ligand_topology_complete,
        )

    def coordinates_for(self, prediction: Structure, chain_mapping: dict[str, str]) -> np.ndarray:
        missing = []
        for index, (chain, kind, expected) in enumerate(self.signatures):
            required = index < len(self.target.chains)
            if not required and not (self.chains == index).any():
                continue
            label = chain_mapping.get(chain, chain)
            try:
                observed = _signature(prediction, label, kind)
            except ValueError as error:
                if required:
                    raise CandidateIdentityError(str(error)) from error
                missing.append(index)
                continue
            if observed == expected:
                continue
            if (
                kind == "ligand"
                or observed[1] != expected[1]
                or not polymer_components_compatible(
                    self.reference, _chain_rows(self.reference, chain), prediction, _chain_rows(prediction, label)
                )
            ):
                if required:
                    raise CandidateIdentityError(
                        f"FoldBench scoring requires matching residue or ligand identities on label chain {chain!r}"
                    )
                missing.append(index)
        sites = self.sites
        if chain_mapping:
            sites = tuple(
                AtomSite(chain_mapping.get(site.instance, site.instance), site.component, site.atom) for site in sites
            )
        indices = prediction.system.atom_index(sites)
        if missing:
            indices[np.isin(self.chains, missing)] = -1
        return coordinates_on_axis(prediction, indices, elements=self.elements)

    def model_anchor_trace(self, prediction: Structure, chain_mapping: dict[str, str]) -> np.ndarray:
        """Read the complete declared anchor axis for monomer structural realignment."""
        (chain,) = self.target.chains
        system = prediction.system
        rows = _chain_rows(prediction, chain_mapping.get(chain, chain))
        label = "CA" if self.target.kind == "monomer_protein" else "C3'"
        sites = [AtomSite(ref.instance, ref.component, label) for ref in system.component_refs(rows)]
        indices = system.atom_index(sites)
        return coordinates_on_axis(prediction, indices, elements=np.full(len(indices), 6))

    def anchor_mapping(self) -> np.ndarray:
        """Map observed reference anchors to their declared positions."""
        (chain,) = self.target.chains
        return self.residue[self.anchors] - _chain_rows(self.reference, chain)[0]

    def clash_domain(self, receptor: int, ligand: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Prepare reference-mapped pair thresholds and exclude covalently bonded pairs."""
        a, b = np.flatnonzero(self.chains == receptor), np.flatnonzero(self.chains == ligand)
        radii = np.array([_CLASH_RADII.get(int(element), 0.0) for element in self.elements])
        cutoff = radii[a, None] + radii[None, b] - 1.5
        eligible = (radii[a, None] > 0) & (radii[None, b] > 0)
        thiol = (self.components == "CYS") & np.array([site.atom == "SG" for site in self.sites])
        cutoff[thiol[a, None] & thiol[None, b]] = 1.03
        left = {int(atom): i for i, atom in enumerate(self.atoms[a])}
        right = {int(atom): i for i, atom in enumerate(self.atoms[b])}
        for first, second in self.reference.system.edge_index.T.tolist():
            if first in left and second in right:
                eligible[left[first], right[second]] = False
            elif second in left and first in right:
                eligible[left[second], right[first]] = False
        return torch.as_tensor(cutoff, device=device), torch.as_tensor(eligible, device=device)
