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

r"""Tensor ligand geometry for already corresponding receptor and ligand atoms."""

from __future__ import annotations

from math import prod

import torch

from ..modules.functional import pairwise_distance
from ._coordinates import check_correspondence, prepare_coordinates
from ._rigid import align_coordinates, measured_rmsd, paired_observations
from .residue_lddt import residue_lddt_from_coordinates
from .structure import lddt_from_distances


def _permutation_indices(ligand: torch.Tensor, permutations: torch.Tensor) -> torch.Tensor:
    atoms = ligand.shape[-2]
    if permutations.ndim != 2 or permutations.shape[0] == 0 or permutations.shape[1] != atoms:
        raise ValueError("Ligand permutations must have shape [K, ligand_atoms] with K greater than zero")
    if permutations.dtype != torch.long:
        raise ValueError("Ligand permutations must use torch.long indices")
    identity = torch.arange(atoms, device=permutations.device)
    if not torch.equal(permutations.sort(dim=-1).values, identity.expand_as(permutations)):
        raise ValueError("Each ligand permutation must contain each ligand atom index once")
    return permutations.to(device=ligand.device)


def _check_residue_index(index: torch.Tensor, atoms: int) -> None:
    if index.ndim != 1 or len(index) != atoms or index.dtype != torch.long:
        raise ValueError("Supply one torch.long residue index per receptor atom")


def ligand_pocket_mask(
    reference_receptor: torch.Tensor,
    reference_ligand: torch.Tensor,
    receptor_residue_index: torch.Tensor,
    *,
    cutoff: float = 4.0,
) -> torch.Tensor:
    r"""Select all receptor atoms in residues that contact the reference ligand.

    Coordinates have shape [..., N, 3] with broadcastable leading axes. One
    compact nonnegative residue index per receptor atom defines membership.
    Each residue is selected if any observed atom lies strictly below the cutoff
    from an observed ligand atom. Use NaN for unobserved coordinates.
    """
    receptor, ligand = prepare_coordinates(reference_receptor, reference_ligand)
    _check_residue_index(receptor_residue_index, receptor.shape[-2])
    contacts = (pairwise_distance(receptor, ligand) < cutoff).any(dim=-1)
    residue = receptor_residue_index.to(device=receptor.device).expand_as(contacts)
    counts = torch.zeros_like(contacts, dtype=torch.int32)
    counts.scatter_add_(-1, residue, contacts.to(dtype=counts.dtype))
    return counts.gather(-1, residue) > 0


def lddt_lp_from_coordinates(
    reference_receptor: torch.Tensor,
    predicted_receptor: torch.Tensor,
    receptor_residue_index: torch.Tensor,
    *,
    pocket_mask: torch.Tensor | None = None,
    symmetry_pairs: torch.Tensor | None = None,
    cutoff: float = 15.0,
) -> torch.Tensor:
    r"""Score reference pocket inter-residue distances under a fixed mapping.

    The optional pocket mask selects the same scope as scoring a prepacked
    pocket on both atom axes. Symmetry pairs crossing the scope are omitted.
    Observed reference distances strictly below the
    cutoff between different residues count. Distance errors count at equality
    with the 0.5, 1, 2 and 4 Å thresholds. Missing predicted atoms contribute
    zero preserved distances and keep their reference contacts in the
    denominator. Optional supplied symmetry pairs can switch together within
    each residue to maximize preserved contacts to atoms with fixed names.
    """
    return residue_lddt_from_coordinates(
        reference_receptor,
        predicted_receptor,
        receptor_residue_index,
        atom_mask=pocket_mask,
        symmetry_pairs=symmetry_pairs,
        cutoff=cutoff,
    )


def _pli_with_receptor_symmetries(
    predicted_distance: torch.Tensor,
    reference_distance: torch.Tensor,
    contacts: torch.Tensor,
    symmetry_pairs: torch.Tensor | None,
    residue_index: torch.Tensor | None,
) -> torch.Tensor:
    score = lddt_from_distances(predicted_distance, reference_distance, contacts)
    if symmetry_pairs is None or not symmetry_pairs.numel():
        return score
    assert residue_index is not None
    pairs = symmetry_pairs.to(device=predicted_distance.device)
    reference_pairs = reference_distance[..., pairs, :]
    pair_contacts = contacts[..., pairs, :]
    possible = pair_contacts.sum(dim=(-1, -2)) * 4
    current = lddt_from_distances(predicted_distance[..., pairs, :], reference_pairs, pair_contacts)
    flipped = lddt_from_distances(predicted_distance[..., pairs.flip(-1), :], reference_pairs, pair_contacts)
    # Round back to conserved threshold counts before coupling pairs on a residue.
    gain = (flipped.nan_to_num() * possible).round().long() - (current.nan_to_num() * possible).round().long()
    groups = residue_index.to(device=predicted_distance.device)[pairs[:, 0]].expand_as(gain)
    gain_by_residue = gain.new_zeros((*gain.shape[:-1], predicted_distance.shape[-2]))
    gain_by_residue.scatter_add_(-1, groups, gain)
    gained_matches = gain_by_residue.clamp_min(0).sum(dim=-1)
    denominator = contacts.sum(dim=(-1, -2)) * 4
    return score + gained_matches.to(score) / denominator.clamp_min(1)


def lddt_pli_from_coordinates(
    reference_receptor: torch.Tensor,
    predicted_receptor: torch.Tensor,
    reference_ligand: torch.Tensor,
    predicted_ligand: torch.Tensor,
    *,
    cutoff: float = 6.0,
    permutations: torch.Tensor | None = None,
    receptor_residue_index: torch.Tensor | None = None,
    symmetry_pairs: torch.Tensor | None = None,
) -> torch.Tensor:
    r"""Score classic protein–ligand contact conservation under a supplied mapping.

    All observed reference receptor–ligand atom pairs strictly within the cutoff
    enter the denominator. Missing model atoms count as unpreserved contacts.
    Distances are evaluated at the shared 0.5, 1, 2 and 4 Å error thresholds.
    Additional model-only contacts do not contribute. An optional [K, L] table
    maps reference ligand atom slots to predicted slots for each supplied
    permutation and selects the highest score. Optional disjoint [S, 2]
    receptor atom pairs specify symmetric side chains. Each residue's pairs
    flip together when that preserves more reference contacts. Supply compact
    residue indices to group the pairs. An empty reference contact set yields
    NaN.
    """
    ref_receptor, pred_receptor, ref_ligand, pred_ligand = prepare_coordinates(
        reference_receptor, predicted_receptor, reference_ligand, predicted_ligand
    )
    check_correspondence(ref_receptor, pred_receptor)
    check_correspondence(ref_ligand, pred_ligand)
    if symmetry_pairs is not None:
        if symmetry_pairs.ndim != 2 or symmetry_pairs.shape[-1] != 2 or symmetry_pairs.dtype != torch.long:
            raise ValueError("Receptor symmetry pairs must have shape [S, 2] and torch.long dtype")
        if receptor_residue_index is None:
            raise ValueError("Supply receptor residue indices to group symmetry pairs")
        _check_residue_index(receptor_residue_index, ref_receptor.shape[-2])
    reference_distance = pairwise_distance(ref_receptor, ref_ligand)
    contacts = reference_distance < cutoff
    predicted_distance = pairwise_distance(pred_receptor, pred_ligand)
    if permutations is None:
        return _pli_with_receptor_symmetries(
            predicted_distance,
            reference_distance,
            contacts,
            symmetry_pairs,
            receptor_residue_index,
        )
    indices = _permutation_indices(pred_ligand, permutations)
    batch = torch.broadcast_shapes(reference_distance.shape[:-2], pred_receptor.shape[:-2], pred_ligand.shape[:-2])
    pairs_per_permutation = max(1, prod(batch) * ref_receptor.shape[-2] * ref_ligand.shape[-2])
    chunk_size = max(1, 1_000_000 // pairs_per_permutation)
    scores = []
    for chunk in indices.split(chunk_size):
        # A ligand permutation only reorders the columns of the distance matrix.
        permuted_distance = predicted_distance[..., chunk].transpose(-3, -2)
        scores.append(
            _pli_with_receptor_symmetries(
                permuted_distance,
                reference_distance.unsqueeze(-3),
                contacts.unsqueeze(-3),
                symmetry_pairs,
                receptor_residue_index,
            ).amax(dim=-1)
        )
    return torch.stack(scores, dim=-1).amax(dim=-1)


@torch.no_grad()
def ligand_rmsd_from_coordinates(
    reference_pocket: torch.Tensor,
    predicted_pocket: torch.Tensor,
    reference_ligand: torch.Tensor,
    predicted_ligand: torch.Tensor,
    *,
    align_mask: torch.Tensor | None = None,
    permutations: torch.Tensor | None = None,
) -> torch.Tensor:
    r"""Fit predicted pocket anchors to the reference and measure ligand RMSD.

    Use corresponding Cα or C3′ positions as pocket anchors. The caller can
    supply additional backbone points when the pocket has fewer anchors. A
    proper Kabsch transform uses only finite paired anchor coordinates selected
    by the optional mask. The result is in Å and requires three matched anchors
    and every observed reference ligand atom to have a finite predicted match.
    Missing reference ligand coordinates are outside the measurement domain.
    Computation keeps float64 if any coordinates are float64, and uses float32
    otherwise, even under autocast.

    An optional [K, L] table supplies complete ligand permutations, gathering
    the model atom for each reference atom slot. The smallest defined RMSD over
    these mappings is returned. This operation does not search alternative
    receptor sites, determine chemical automorphisms or assign ligands.
    """
    ref_pocket, pred_pocket, ref_ligand, pred_ligand = prepare_coordinates(
        reference_pocket, predicted_pocket, reference_ligand, predicted_ligand
    )
    check_correspondence(ref_pocket, pred_pocket)
    check_correspondence(ref_ligand, pred_ligand)
    fit = paired_observations(ref_pocket, pred_pocket)
    if align_mask is not None:
        fit = fit & align_mask.to(device=fit.device, dtype=torch.bool)
    aligned = align_coordinates(pred_pocket, ref_pocket, fit, coordinates=pred_ligand)
    if permutations is not None:
        aligned = aligned[..., _permutation_indices(aligned, permutations), :]
        ref_ligand = ref_ligand.unsqueeze(-3)
    observed = torch.isfinite(ref_ligand).all(dim=-1)
    rmsd = measured_rmsd(aligned, ref_ligand, observed, torch.isfinite(aligned).all(dim=-1))
    if permutations is not None:
        valid = ~rmsd.isnan()
        rmsd = rmsd.masked_fill(~valid, float("inf")).amin(dim=-1)
        rmsd = rmsd.masked_fill(~valid.any(dim=-1), float("nan"))
    return rmsd.masked_fill(fit.sum(dim=-1) < 3, float("nan"))
