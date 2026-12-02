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

r"""FoldBench target scopes and resolved candidate atom correspondences."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ...data.molecular import AtomSite
from ...data.structure import Structure
from ...metrics.correspondence.polymer import (
    assembly_receptors,
    chain_rows,
    component_signature,
    coordinates_on_axis,
    observed_atom_mask,
    polymer_atom_indices,
    polymer_backbone_mask,
    polymer_component_pairs,
)
from ...metrics.correspondence.symmetry import symmetric_atom_pairs
from ...metrics.ligand import ligand_pocket_mask
from ...provenance import known

LIGAND_CONTACT_CUTOFF = 6.0


class CandidateIdentityError(ValueError):
    r"""A candidate structure lacks a chemically compatible correspondence for a scored target."""


class TargetGeometryError(ValueError):
    r"""A reference target lacks usable geometry or exceeds tractability limits."""


@dataclass(frozen=True)
class FoldBenchTarget:
    r"""A monomer, polymer-interface, or receptor-ligand FoldBench evaluation target."""

    kind: str
    chains: tuple[str, ...]
    chain_types: tuple[str, ...]


@dataclass(frozen=True)
class GeometryScope:
    r"""Prepared reference atom axis, chain signatures, and backbone/anchor selections for one target."""

    reference: Structure
    target: FoldBenchTarget
    coordinates: np.ndarray
    atoms: np.ndarray
    sites: tuple[AtomSite, ...]
    residue: np.ndarray
    chains: np.ndarray
    elements: np.ndarray
    backbone: np.ndarray
    anchors: np.ndarray
    signatures: tuple[tuple[str, str, tuple], ...]

    @classmethod
    def prepare(
        cls, reference: Structure, target: FoldBenchTarget, *, device: torch.device | str = "cpu"
    ) -> GeometryScope:
        r"""Select observed reference heavy atoms and pocket residues for ``target``."""
        system = reference.system
        owner = np.repeat(np.arange(len(system.component_symbol)), np.diff(system.component_atom_ptr))
        names = system.reference_atom_names()
        heavy = known(system.atomic_number_state) & (system.atomic_number > 1)
        observed = observed_atom_mask(reference)
        chains_to_score = list(zip(target.chains, target.chain_types, strict=True))
        if "ligand" in target.chain_types:
            chains_to_score.extend(assembly_receptors(reference, target.chains))

        groups = []
        signatures = []
        for index, (chain, chain_type) in enumerate(chains_to_score):
            required = index < len(target.chains)
            try:
                rows = chain_rows(reference, chain)
                signature = component_signature(reference, chain, chain_type, rows)
            except ValueError as error:
                if required:
                    raise TargetGeometryError(str(error)) from error
                continue
            if len(rows):
                start, stop = system.component_atom_ptr[[rows[0], rows[-1] + 1]]
                selected = heavy[start:stop] & observed[start:stop]
                if len(target.chains) == 1:
                    selected = selected & (names[start:stop] != "OXT")
                elif (
                    chain_type == "ligand"
                    and selected.any()
                    and (system.component_heavy_atoms_complete[rows] & system.component_topology_complete[rows]).all()
                ):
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
        coordinates = coordinates_on_axis(reference, atoms, observed_only=True)
        if "ligand" in target.chain_types:
            ligand = chains == target.chain_types.index("ligand")
            selected = _ligand_contact_atoms(coordinates, owner[atoms], ligand, device)
            receptor = selected & ~ligand
            receptor_chains = np.full(len(system.component_symbol), -1, dtype=np.int64)
            receptor_chains[owner[atoms[receptor]]] = chains[receptor]
            pocket_residues = receptor_chains >= 0
            symmetry_atoms = _unobserved_receptor_symmetry_atoms(reference, owner, heavy, observed, pocket_residues)
            atoms, chains = atoms[selected], chains[selected]
            coordinates = coordinates[selected]
            if len(symmetry_atoms):
                atoms = np.concatenate((atoms, symmetry_atoms))
                chains = np.concatenate((chains, receptor_chains[owner[symmetry_atoms]]))
                order = np.lexsort((atoms, chains))
                atoms, chains = atoms[order], chains[order]
                coordinates = coordinates_on_axis(reference, atoms, observed_only=True)

        owners = owner[atoms]
        refs = system.component_refs(owners)
        atom_names = names[atoms]
        if "ligand" in target.chain_types:
            ligand = chains == target.chain_types.index("ligand")
            atom_names[ligand] = system.text("atom", system.atom_symbol[atoms[ligand]])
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
            polymer_backbone_mask(atom_names, is_nucleic),
            atom_names == np.where(is_nucleic, "C3'", "CA"),
            tuple(signatures),
        )

    def match(self, prediction: Structure, chain_mapping: dict[str, str]) -> GeometryMatch:
        r"""Resolve a polymer candidate on the target's chain, component, and atom axes."""
        system = prediction.system
        labels = [chain_mapping.get(chain, chain) for chain, _, _ in self.signatures]
        instances = system.instance_index(labels)
        components: list[tuple[np.ndarray, np.ndarray]] = []
        ordinals: dict[str, np.ndarray] = {}
        candidates = zip(self.signatures, labels, instances, strict=True)
        for (chain, kind, expected), label, instance in candidates:
            if instance < 0:
                raise CandidateIdentityError(f"Missing structure label chain {label or chain!r}")
            ref_rows = chain_rows(self.reference, chain)
            model_rows = np.arange(*system.instance_component_ptr[instance : instance + 2])
            try:
                observed = component_signature(prediction, label, kind, model_rows)
            except ValueError as error:
                raise CandidateIdentityError(str(error)) from error
            if observed == expected:
                components.append((ref_rows, model_rows))
                continue
            paired = polymer_component_pairs(prediction, model_rows, self.reference, ref_rows)
            if paired is None:
                raise CandidateIdentityError(
                    f"Structure scoring requires matching residue identities on chain {chain!r}"
                )
            model_paired, ref_paired = paired
            components.append((ref_paired, model_paired))
            ordinals[chain] = np.full(len(ref_rows), -1, dtype=np.int64)
            ordinals[chain][ref_paired - ref_rows[0]] = model_paired - model_rows[0]

        sites = self.sites
        if chain_mapping or ordinals:
            sites = tuple(
                AtomSite(
                    chain_mapping.get(site.instance, site.instance),
                    int(ordinals[site.instance][site.component]) if site.instance in ordinals else site.component,
                    site.atom,
                )
                for site in sites
            )
        nucleic = np.isin([kind for _, kind, _ in self.signatures], ("dna", "rna", "hybrid"))[self.chains]
        indices = polymer_atom_indices(prediction, sites, nucleic, self.elements)
        coordinates = coordinates_on_axis(prediction, indices, elements=self.elements)
        return GeometryMatch(prediction, instances, tuple(components), indices, coordinates)

    def model_anchor_trace(self, match: GeometryMatch) -> tuple[np.ndarray, np.ndarray]:
        r"""Read the model trace in declared order and map observed reference anchors onto it."""
        prediction = match.prediction
        system = prediction.system
        instance = match.instances[0]
        rows = np.arange(*system.instance_component_ptr[instance : instance + 2])
        (chain,) = self.target.chains
        ref_rows = chain_rows(self.reference, chain)
        ref_paired, model_paired = match.component_pairs[0]
        order = (
            np.argsort(prediction.component_sequence_number[rows], kind="stable")
            if known(prediction.component_sequence_number_state[rows]).all()
            else np.arange(len(rows))
        )
        inverse_order = np.argsort(order)
        mapping = np.full(len(ref_rows), -1, dtype=np.int64)
        mapping[ref_paired - ref_rows[0]] = inverse_order[model_paired - rows[0]]
        label = "CA" if self.target.chain_types[0] == "protein" else "C3'"
        sites = [AtomSite(ref.instance, ref.component, label) for ref in system.component_refs(rows[order])]
        indices = system.atom_index(sites, reference=True)
        coordinates = coordinates_on_axis(prediction, indices, elements=np.full(len(indices), 6))
        return coordinates, mapping[self.residue[self.anchors] - ref_rows[0]]


@dataclass(frozen=True)
class GeometryMatch:
    r"""The selected candidate and its correspondence on one target's atom axis."""

    prediction: Structure
    instances: np.ndarray
    component_pairs: tuple[tuple[np.ndarray, np.ndarray], ...]
    atom_indices: np.ndarray
    coordinates: np.ndarray


def _ligand_contact_atoms(
    coordinates: np.ndarray, owners: np.ndarray, ligand: np.ndarray, device: torch.device | str
) -> np.ndarray:
    r"""Retain each receptor residue that can contribute to a ligand metric."""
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


def _unobserved_receptor_symmetry_atoms(
    reference: Structure, owner: np.ndarray, heavy: np.ndarray, observed: np.ndarray, pocket_residues: np.ndarray
) -> np.ndarray:
    r"""Keep unobserved slots in symmetry groups with an observed atom."""
    missing = heavy & ~observed & pocket_residues[owner]
    if not missing.any():
        return np.empty(0, dtype=np.int64)

    atoms = np.flatnonzero(heavy & np.isin(owner, owner[missing]))
    symmetry_atoms = atoms[symmetric_atom_pairs(reference, atoms, owner[atoms]).flatten()]
    active = owner[symmetry_atoms[observed[symmetry_atoms]]]
    return symmetry_atoms[~observed[symmetry_atoms] & np.isin(owner[symmetry_atoms], active)]
