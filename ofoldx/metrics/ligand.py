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

r"""Receptor pocket masks, ligand pose RMSD, lDDT-LP, and lDDT-PLI."""

from __future__ import annotations

from math import prod
from typing import Literal, NamedTuple, overload

import torch
from torch import Tensor

from ..modules.functional import pairwise_distance
from .coordinates import check_correspondence, coordinate_dtype, prepare_coordinates
from .distances import LDDT_THRESHOLDS, strict_contacts, strict_distance_error_counts
from .lddt.residue import residue_lddt
from .superposition.rigid import (
    coordinate_radius,
    fit_is_resolved,
    fitted_coordinates,
    measured_rmsd,
    paired_observations,
)


class LigandReferenceContacts(NamedTuple):
    r"""Reference coordinates, distances, and the observed lDDT-PLI contact domain."""

    receptor: Tensor
    ligand: Tensor
    distances: Tensor
    contacts: Tensor
    pair_count: Tensor


def ligand_pocket_mask(
    reference_receptor: Tensor,
    reference_ligand: Tensor,
    receptor_residue_index: Tensor,
    *,
    cutoff: float = 4.0,
) -> Tensor:
    r"""
    Select all receptor atoms in residues that contact the reference ligand.

    Coordinates have shape ``[..., N, 3]`` with broadcastable leading axes. One
    compact nonnegative residue index per receptor atom defines membership.
    Each residue is selected if any observed atom lies strictly below the cutoff
    from an observed ligand atom. Use ``NaN`` for unobserved coordinates.

    Examples:
        >>> import torch
        >>> from ofoldx.metrics import ligand_pocket_mask
        >>> receptor = torch.tensor([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [10.0, 0.0, 0.0]])
        >>> ligand = torch.tensor([[2.5, 0.0, 0.0]])
        >>> ligand_pocket_mask(receptor, ligand, torch.tensor([0, 0, 1])).tolist()
        [True, True, False]
    """
    receptor, ligand = prepare_coordinates(reference_receptor, reference_ligand)
    _check_residue_index(receptor_residue_index, receptor.shape[-2])
    contacts = strict_contacts(pairwise_distance(receptor, ligand), cutoff).any(dim=-1)
    residue = receptor_residue_index.to(device=receptor.device).expand_as(contacts)
    counts = torch.zeros_like(contacts, dtype=torch.int32)
    counts.scatter_add_(-1, residue, contacts.to(dtype=counts.dtype))
    return counts.gather(-1, residue) > 0


def lddt_lp(
    predicted_receptor: Tensor,
    reference_receptor: Tensor,
    receptor_residue_index: Tensor,
    *,
    pocket_mask: Tensor | None = None,
    symmetry_pairs: Tensor | None = None,
    cutoff: float = 15.0,
) -> Tensor:
    r"""
    Score reference pocket inter-residue distances under a fixed mapping.

    The optional pocket mask selects the same scope as scoring a prepacked
    pocket on both atom axes. A coupled residue swap must preserve the pocket mask.
    Observed reference distances strictly below the cutoff between different
    residues count. Distance errors count at equality with the 0.5, 1, 2, and
    4 Å thresholds. Missing predicted atoms contribute zero preserved distances
    and keep their reference contacts in the denominator. Optional supplied
    symmetry pairs indexing ``[0, N_receptor)`` can switch together within each
    residue to maximize preserved contacts to atoms with fixed names.
    """
    return residue_lddt(
        predicted_receptor,
        reference_receptor,
        receptor_residue_index,
        atom_mask=pocket_mask,
        symmetry_pairs=symmetry_pairs,
        cutoff=cutoff,
    )


def prepare_ligand_reference_contacts(
    reference_receptor: Tensor, reference_ligand: Tensor, *, cutoff: float = 6.0
) -> LigandReferenceContacts:
    r"""
    Prepare the reference distances and strict native contact mask once.

    Use these terms across candidate batches that share the same ordered
    reference receptor and ligand atom axes. The reference fixes the
    calculation precision for ``lddt_pli``.
    """
    receptor, ligand = prepare_coordinates(reference_receptor, reference_ligand)
    return _ligand_reference_contacts(receptor, ligand, cutoff)


@overload
def lddt_pli(
    predicted_receptor: Tensor,
    predicted_ligand: Tensor,
    reference: LigandReferenceContacts,
    /,
    *,
    permutations: Tensor | None = None,
    receptor_residue_index: Tensor | None = None,
    symmetry_pairs: Tensor | None = None,
) -> Tensor: ...


@overload
def lddt_pli(
    predicted_receptor: Tensor,
    predicted_ligand: Tensor,
    reference_receptor: Tensor,
    reference_ligand: Tensor,
    /,
    *,
    cutoff: float = 6.0,
    permutations: Tensor | None = None,
    receptor_residue_index: Tensor | None = None,
    symmetry_pairs: Tensor | None = None,
) -> Tensor: ...


def lddt_pli(
    predicted_receptor: Tensor,
    predicted_ligand: Tensor,
    reference: LigandReferenceContacts | Tensor,
    reference_ligand: Tensor | None = None,
    /,
    *,
    cutoff: float = 6.0,
    permutations: Tensor | None = None,
    receptor_residue_index: Tensor | None = None,
    symmetry_pairs: Tensor | None = None,
) -> Tensor:
    r"""
    Score protein–ligand contact conservation against coordinates or prepared contacts.

    Pass either ``(predicted_receptor, predicted_ligand, reference_receptor, reference_ligand)``
    with an optional ``cutoff`` (default ``6.0`` Å), or ``(predicted_receptor, predicted_ligand,
    reference_contacts)`` prepared via ``prepare_ligand_reference_contacts``.

    All observed reference receptor–ligand atom pairs strictly within the cutoff
    enter the denominator. Missing model atoms count as unpreserved contacts.
    Distance errors use the strict 0.5, 1, 2, and 4 Å thresholds. Optional
    ``[K, L]`` ligand atom permutations and disjoint ``[S, 2]`` receptor side-chain
    symmetry pairs indexing ``[0, N_receptor)`` are maximized per pose. An empty
    reference contact set yields ``NaN``.

    Examples:
        >>> import torch
        >>> from ofoldx.metrics import lddt_pli, prepare_ligand_reference_contacts
        >>> receptor = torch.tensor([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
        >>> ligand = torch.tensor([[0.0, 3.0, 0.0]])
        >>> contacts = prepare_ligand_reference_contacts(receptor, ligand)
        >>> lddt_pli(receptor + 1.0, ligand + 1.0, contacts).item()
        1.0
    """
    if isinstance(reference, LigandReferenceContacts):
        if reference_ligand is not None:
            raise TypeError("Prepared LigandReferenceContacts takes predicted_receptor and predicted_ligand only")
        pred_receptor, pred_ligand = prepare_coordinates(predicted_receptor, predicted_ligand)
        if pred_receptor.device != reference.receptor.device:
            raise ValueError("Coordinates must be on the same device")
        pred_receptor = pred_receptor.to(dtype=reference.receptor.dtype)
        pred_ligand = pred_ligand.to(dtype=reference.receptor.dtype)
        return _score_pli(pred_receptor, pred_ligand, reference, permutations, receptor_residue_index, symmetry_pairs)

    if reference_ligand is None:
        raise TypeError(
            "Coordinate lddt_pli requires predicted_receptor, predicted_ligand, "
            "reference_receptor, and reference_ligand"
        )
    dtype = coordinate_dtype(predicted_receptor, predicted_ligand, reference, reference_ligand)
    pred_receptor, pred_ligand, ref_receptor, ref_ligand = prepare_coordinates(
        predicted_receptor, predicted_ligand, reference, reference_ligand
    )
    return _score_pli(
        pred_receptor,
        pred_ligand,
        _ligand_reference_contacts(ref_receptor, ref_ligand, cutoff),
        permutations,
        receptor_residue_index,
        symmetry_pairs,
    ).to(dtype)


@overload
def ligand_rmsd(
    predicted_pocket: Tensor,
    predicted_ligand: Tensor,
    reference_pocket: Tensor,
    reference_ligand: Tensor,
    *,
    align_mask: Tensor | None = None,
    fallback_align_mask: Tensor | None = None,
    permutations: Tensor | None = None,
    return_scale: Literal[False] = False,
) -> Tensor: ...


@overload
def ligand_rmsd(
    predicted_pocket: Tensor,
    predicted_ligand: Tensor,
    reference_pocket: Tensor,
    reference_ligand: Tensor,
    *,
    align_mask: Tensor | None = None,
    fallback_align_mask: Tensor | None = None,
    permutations: Tensor | None = None,
    return_scale: Literal[True],
) -> tuple[Tensor, Tensor]: ...


@torch.no_grad()
def ligand_rmsd(
    predicted_pocket: Tensor,
    predicted_ligand: Tensor,
    reference_pocket: Tensor,
    reference_ligand: Tensor,
    *,
    align_mask: Tensor | None = None,
    fallback_align_mask: Tensor | None = None,
    permutations: Tensor | None = None,
    return_scale: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    r"""
    Fit predicted pocket anchors to the reference and measure ligand RMSD.

    Use corresponding Cα or C3′ positions as pocket anchors. The caller can
    supply a fallback mask over backbone atoms when the matched anchors cannot
    determine a rotation. A proper Kabsch transform uses only finite paired
    coordinates selected by the alignment mask. The result is in Å and
    requires a noncollinear fit and a finite predicted match for every observed
    reference ligand atom. Missing reference ligand coordinates are outside the
    measurement domain. The score uses the promoted floating coordinate dtype
    (``float32`` for integer-only coordinates), even under autocast. Integer
    coordinates are widened for fitting.

    An optional ``[K, L]`` table supplies complete ligand permutations, gathering
    the model atom for each reference atom slot. The smallest defined RMSD over
    these mappings is returned. When ``return_scale`` is set, also return the
    calculation-precision spatial scale of the fitted pocket anchors and ligand
    atoms about the selected fit centroids. Undefined scores have a ``NaN`` scale.

    Examples:
        >>> import torch
        >>> from ofoldx.metrics import ligand_rmsd
        >>> pocket = torch.tensor([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 3.0, 0.0]])
        >>> ligand = torch.tensor([[1.0, 1.0, 1.0], [2.0, 1.0, 1.0]])
        >>> round(abs(ligand_rmsd(pocket + 5.0, ligand + 5.0, pocket, ligand).item()), 6)
        0.0
    """
    dtype = coordinate_dtype(predicted_pocket, predicted_ligand, reference_pocket, reference_ligand)
    pred_pocket, pred_ligand, ref_pocket, ref_ligand = prepare_coordinates(
        predicted_pocket, predicted_ligand, reference_pocket, reference_ligand
    )
    calc_dtype = pred_pocket.dtype
    svd_dtype = torch.promote_types(calc_dtype, torch.float32)
    check_correspondence(pred_pocket, ref_pocket)
    check_correspondence(pred_ligand, ref_ligand)
    pred_pocket = pred_pocket.to(svd_dtype)
    pred_ligand = pred_ligand.to(svd_dtype)
    ref_pocket = ref_pocket.to(svd_dtype)
    ref_ligand = ref_ligand.to(svd_dtype)
    paired = paired_observations(pred_pocket, ref_pocket)
    fit = paired
    if align_mask is not None:
        fit = fit & align_mask.to(device=fit.device, dtype=torch.bool)
    resolved = fit_is_resolved(pred_pocket, ref_pocket, fit)
    if fallback_align_mask is not None:
        fallback = paired & fallback_align_mask.to(device=fit.device, dtype=torch.bool)
        fit = torch.where(resolved[..., None], fit, fallback)
        resolved = fit_is_resolved(pred_pocket, ref_pocket, fit)
    aligned, ref_ligand = fitted_coordinates(
        pred_pocket, ref_pocket, fit, predicted_points=pred_ligand, reference_points=ref_ligand
    )
    if permutations is not None:
        aligned = aligned[..., _permutation_indices(aligned, permutations), :]
        ref_ligand = ref_ligand.unsqueeze(-3)
    observed = torch.isfinite(ref_ligand).all(dim=-1)
    rmsd = measured_rmsd(aligned, ref_ligand, observed, torch.isfinite(aligned).all(dim=-1))

    scale = None
    if return_scale and pred_pocket.shape[-2] > 0 and pred_ligand.shape[-2] > 0:
        selected = fit.unsqueeze(-1)
        fit_scale = torch.maximum(
            coordinate_radius(pred_pocket.masked_fill(~selected, torch.nan)),
            coordinate_radius(ref_pocket.masked_fill(~selected, torch.nan)),
        )
        # The rotation error acts about the fit centroid on the measured atoms.
        measured_scale = torch.maximum(
            torch.linalg.vector_norm(aligned.masked_fill(~observed[..., None], 0), dim=-1).amax(dim=-1),
            torch.linalg.vector_norm(ref_ligand.masked_fill(~observed[..., None], 0), dim=-1).amax(dim=-1),
        )
        scale = torch.maximum(fit_scale if permutations is None else fit_scale.unsqueeze(-1), measured_scale)

    if permutations is not None:
        valid = ~rmsd.isnan()
        minimum = rmsd.masked_fill(~valid, torch.inf).amin(dim=-1, keepdim=True)
        if scale is not None:
            scale = scale.masked_fill(rmsd != minimum, torch.inf).amin(dim=-1)
        rmsd = minimum.squeeze(-1).masked_fill(~valid.any(dim=-1), torch.nan)
    rmsd = rmsd.masked_fill(~resolved, torch.nan)
    if return_scale:
        if scale is None:
            scale = torch.full_like(rmsd, torch.nan)
        else:
            scale = scale.masked_fill(~torch.isfinite(rmsd), torch.nan)
        return rmsd.to(dtype), scale.to(calc_dtype)
    return rmsd.to(dtype)


def _permutation_indices(ligand: Tensor, permutations: Tensor) -> Tensor:
    r"""Validate complete mappings of the ligand atom axis."""
    atoms = ligand.shape[-2]
    if permutations.ndim != 2 or permutations.shape[0] == 0 or permutations.shape[1] != atoms:
        raise ValueError("Ligand permutations must have shape [K, ligand_atoms] with K greater than zero")
    if permutations.dtype != torch.long:
        raise ValueError("Ligand permutations must use torch.long indices")
    identity = torch.arange(atoms, device=permutations.device)
    if not torch.equal(permutations.sort(dim=-1).values, identity.expand_as(permutations)):
        raise ValueError("Each ligand permutation must contain each ligand atom index once")
    return permutations.to(device=ligand.device)


def _check_residue_index(index: Tensor, atoms: int) -> None:
    r"""Validate the labels used to group receptor atoms."""
    if index.ndim != 1 or len(index) != atoms or index.dtype != torch.long:
        raise ValueError("Supply one torch.long residue index per receptor atom")


def _conserved_pli_thresholds(
    predicted_distance: Tensor,
    reference_distance: Tensor,
    contacts: Tensor,
    symmetry_pairs: Tensor | None,
    residue_index: Tensor | None,
) -> Tensor:
    r"""Count preserved thresholds after allowing supplied receptor swaps."""
    counts = strict_distance_error_counts(predicted_distance, reference_distance, contacts)
    conserved = counts.sum(dim=(-1, -2))
    if symmetry_pairs is not None and symmetry_pairs.numel():
        assert residue_index is not None
        pairs = symmetry_pairs.to(device=predicted_distance.device)
        swapped = pairs.flip(-1)
        flipped = strict_distance_error_counts(
            predicted_distance[..., swapped, :],
            reference_distance[..., pairs, :],
            contacts[..., pairs, :],
        )
        gain = flipped.sum(dim=(-1, -2)) - counts[..., pairs, :].sum(dim=(-1, -2))
        compact = torch.unique(residue_index.to(device=predicted_distance.device), return_inverse=True)[1]
        groups = compact[pairs[:, 0]].expand_as(gain)
        gain_by_residue = gain.new_zeros((*gain.shape[:-1], predicted_distance.shape[-2]))
        gain_by_residue.scatter_add_(-1, groups, gain)
        conserved = conserved + gain_by_residue.clamp_min(0).sum(dim=-1)
    return conserved


def _ligand_reference_contacts(receptor: Tensor, ligand: Tensor, cutoff: float) -> LigandReferenceContacts:
    r"""Measure prepared reference coordinates in their common precision."""
    distances = pairwise_distance(receptor, ligand)
    contacts = strict_contacts(distances, cutoff)
    return LigandReferenceContacts(receptor, ligand, distances, contacts, contacts.sum(dim=(-1, -2)))


def _score_pli(
    pred_receptor: Tensor,
    pred_ligand: Tensor,
    reference: LigandReferenceContacts,
    permutations: Tensor | None,
    receptor_residue_index: Tensor | None,
    symmetry_pairs: Tensor | None,
) -> Tensor:
    r"""Score prepared candidate coordinates on the native contact domain."""
    ref_receptor, ref_ligand, reference_distance, contacts, pair_count = reference
    check_correspondence(pred_receptor, ref_receptor)
    check_correspondence(pred_ligand, ref_ligand)
    if symmetry_pairs is not None:
        if symmetry_pairs.ndim != 2 or symmetry_pairs.shape[-1] != 2 or symmetry_pairs.dtype != torch.long:
            raise ValueError("Receptor symmetry pairs must have shape [S, 2] and torch.long dtype")
        if receptor_residue_index is None:
            raise ValueError("Supply receptor residue indices to group symmetry pairs")
        atoms = ref_receptor.shape[-2]
        _check_residue_index(receptor_residue_index, atoms)
        if symmetry_pairs.numel():
            torch._assert_async(
                ((symmetry_pairs >= 0) & (symmetry_pairs < atoms)).all(),
                "Receptor symmetry pairs must index within [0, N_receptor)",
            )
    predicted_distance = pairwise_distance(pred_receptor, pred_ligand)
    if permutations is None:
        conserved = _conserved_pli_thresholds(
            predicted_distance,
            reference_distance,
            contacts,
            symmetry_pairs,
            receptor_residue_index,
        )
    else:
        indices = _permutation_indices(pred_ligand, permutations)
        batch = torch.broadcast_shapes(reference_distance.shape[:-2], pred_receptor.shape[:-2], pred_ligand.shape[:-2])
        pairs_per_permutation = max(1, prod(batch) * ref_receptor.shape[-2] * ref_ligand.shape[-2])
        chunk_size = max(1, 1_000_000 // pairs_per_permutation)
        chunk_counts = []
        for chunk in indices.split(chunk_size):
            # A ligand permutation only reorders the columns of the distance matrix.
            permuted_distance = predicted_distance[..., chunk].transpose(-3, -2)
            chunk_counts.append(
                _conserved_pli_thresholds(
                    permuted_distance,
                    reference_distance.unsqueeze(-3),
                    contacts.unsqueeze(-3),
                    symmetry_pairs,
                    receptor_residue_index,
                ).amax(dim=-1)
            )
        conserved = torch.stack(chunk_counts, dim=-1).amax(dim=-1)
    accumulation_dtype = torch.promote_types(predicted_distance.dtype, torch.float32)
    denominator = pair_count * len(LDDT_THRESHOLDS)
    score = conserved.to(accumulation_dtype) / denominator.clamp_min(1).to(accumulation_dtype)
    return score.masked_fill(pair_count == 0, float("nan")).to(predicted_distance.dtype)
