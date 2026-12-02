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

r"""DockQ, iRMSD, LRMSD, native-contact recall, inter-chain clashes, and binding-site adherence."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from ..modules.functional import pairwise_distance
from .coordinates import check_correspondence, compact_labels, coordinate_dtype, numpy_coordinates, prepare_coordinates
from .distances import strict_contacts
from .superposition.rmsd import aligned_rmsd_prepared


class DockQResult(NamedTuple):
    r"""DockQ, interface RMSD and ligand RMSD in angstroms, and native-contact recall."""

    dockq: Tensor
    irmsd: Tensor
    lrmsd: Tensor
    fnat: Tensor


@torch.no_grad()
def dockq(
    predicted: Tensor,
    reference: Tensor,
    residue_index: Tensor,
    chain_index: Tensor,
    backbone_mask: Tensor,
    *,
    receptor_chain: int,
    ligand_chain: int,
    bidirectional: bool = False,
    contact_cutoff: float = 5.0,
    interface_cutoff: float = 10.0,
    contact_mask: Tensor | None = None,
    interface_mask: Tensor | None = None,
) -> DockQResult:
    r"""
    Compute the DockQ components for a supplied pair of mapped chains.

    Coordinates are in angstroms, have shape ``[..., N, 3]``, and broadcast over
    leading dimensions. The atom axis is shared and nonfinite coordinates mark
    unavailable atoms. One-dimensional residue and chain indices identify
    each atom's residue within its chain and its chain. Atom masks are on the
    same axis. ``contact_mask`` selects atoms for native-contact recall, usually
    all heavy atoms. ``interface_mask`` selects atoms for finding reference
    interface residues and defaults to the contact mask. Cutoffs are strict.

    Contact recall counts a residue pair once and retains native contacts in
    the denominator when a prediction is missing atoms. Interface RMSD fits
    and measures common backbone atoms of the reference interface residues.
    Interface RMSD requires at least three atoms across both sides. Ligand RMSD
    fits common receptor backbone atoms and measures common ligand backbone
    atoms, with at least one pair on each side. Its value must agree across
    all optimal proper rotations of the receptor fit. Undefined components,
    including recall for an empty native contact set, are ``NaN``. DockQ combines
    the three components with 1.5 and 8.5 angstrom scales for iRMSD and LRMSD.
    ``bidirectional`` uses the root mean square of both directional LRMSDs.

    This function scores the supplied mapping and scopes. Chain or residue
    alignment, symmetric atom assignment, and chemical filtering are external.
    To score a CAPRI peptide interface, use contact and interface cutoffs of
    4 and 8 angstroms and provide the interface C-beta mask (C-alpha for glycine).

    Examples:
        >>> import torch
        >>> from ofoldx.metrics import dockq
        >>> coords = torch.tensor([
        ...     [0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 1.5, 0.0],
        ...     [0.0, 0.0, 4.0], [1.5, 0.0, 4.0], [0.0, 1.5, 4.0],
        ... ])
        >>> residues = torch.tensor([0, 0, 1, 0, 0, 1])
        >>> chains = torch.tensor([0, 0, 0, 1, 1, 1])
        >>> result = dockq(
        ...     coords + 2.0, coords, residues, chains, torch.ones(6, dtype=torch.bool),
        ...     receptor_chain=0, ligand_chain=1,
        ... )
        >>> round(result.dockq.item(), 4), round(result.fnat.item(), 4)
        (1.0, 1.0)
    """
    dtype = coordinate_dtype(predicted, reference)
    predicted, reference = prepare_coordinates(predicted, reference)
    check_correspondence(predicted, reference)
    if not (0 < contact_cutoff < float("inf") and 0 < interface_cutoff < float("inf")):
        raise ValueError("Interface and contact cutoffs must be finite and positive")

    layout = _prepare_dockq_layout(reference, residue_index, chain_index, backbone_mask, receptor_chain, ligand_chain)
    contact_pairs = _cross_pair_mask(contact_mask, reference, layout)
    interface_pairs = contact_pairs if interface_mask is None else _cross_pair_mask(interface_mask, reference, layout)
    result = _score_dockq(
        predicted,
        reference,
        layout,
        contact_pairs,
        interface_pairs,
        contact_cutoff,
        interface_cutoff,
        bidirectional,
    )
    return DockQResult(*(value.to(dtype) for value in result))


@torch.no_grad()
def interchain_clash_count(
    coordinates: Tensor,
    chain_index: Tensor,
    *,
    receptor_chain: int,
    ligand_chain: int,
    cutoff: float | Tensor = 1.0,
    pair_mask: Tensor | None = None,
) -> Tensor:
    r"""
    Count placed inter-chain atom pairs strictly below the supplied distance threshold.

    Coordinates have shape ``[..., N, 3]`` in angstroms. The cutoff and the
    optional allowed-pair mask broadcast over the leading dimensions and
    the selected ``[receptor_atoms, ligand_atoms]`` axes in original axis
    order. A tensor cutoff can contain thresholds calculated from atom radii.
    Nonfinite coordinates and masked pairs are excluded. An empty pair domain
    returns zero.

    Examples:
        >>> import torch
        >>> from ofoldx.metrics import interchain_clash_count
        >>> coords = torch.tensor([[0.0, 0.0, 0.0], [0.8, 0.0, 0.0], [5.0, 0.0, 0.0]])
        >>> interchain_clash_count(coords, torch.tensor([0, 1, 1]), receptor_chain=0, ligand_chain=1).item()
        1
    """
    (coordinates,) = prepare_coordinates(coordinates)
    receptor, ligand = _chain_masks(coordinates, chain_index, receptor_chain, ligand_chain)
    receptor_indices = receptor.nonzero().flatten().to(coordinates.device)
    ligand_indices = ligand.nonzero().flatten().to(coordinates.device)

    finite = torch.isfinite(coordinates).all(dim=-1)
    geometry = _cross_chain_distances(coordinates, finite, receptor_indices, ligand_indices)
    clashes = strict_contacts(geometry.receptor, geometry.ligand, geometry.distances, cutoff)
    if pair_mask is not None:
        clashes = clashes & pair_mask.to(device=coordinates.device, dtype=torch.bool)
    return clashes.sum(dim=(-2, -1))


def binding_site_adherence(
    predicted_coordinates: NDArray,
    reference_coordinates: NDArray,
    *,
    cutoff: float = 8.0,
) -> float:
    r"""
    Return the fraction of reference binding-site centers within a strict distance of a predicted center.

    This is the shared ``bindsite_under_<cutoff>rmsd`` operation; despite the
    upstream metric name, it is a nearest-center distance fraction rather than
    an RMSD.

    Examples:
        >>> import numpy as np
        >>> from ofoldx.metrics import binding_site_adherence
        >>> binding_site_adherence(np.array([[0.0, 0.0, 3.0]]), np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 12.0]]))
        0.5
    """
    return binding_site_adherence_curve(
        predicted_coordinates,
        reference_coordinates,
        cutoffs=(cutoff,),
    )[cutoff]


def binding_site_adherence_curve(
    predicted_coordinates: NDArray,
    reference_coordinates: NDArray,
    *,
    cutoffs: Sequence[float] = (3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0),
) -> dict[float, float]:
    r"""
    Return reference binding-site coverage at each requested strict distance cutoff.

    Only finite Cartesian centers contribute. An empty prediction covers no
    binding sites; an empty reference binding-site domain yields ``NaN``.
    """
    predicted = numpy_coordinates(predicted_coordinates)
    reference = numpy_coordinates(reference_coordinates)
    predicted = predicted[np.isfinite(predicted).all(axis=1)]
    reference = reference[np.isfinite(reference).all(axis=1)]
    distances = np.linalg.norm(reference[:, None] - predicted[None, :], axis=-1)
    minimum_distance = np.min(distances, axis=1, initial=np.inf)
    return {
        threshold: float(np.mean(minimum_distance < threshold)) if len(minimum_distance) else float("nan")
        for threshold in cutoffs
    }


class _CrossChainDistances(NamedTuple):
    r"""Prepared distances and coordinates on the two chain axes."""

    distances: Tensor
    receptor: Tensor
    ligand: Tensor


class _DockQLayout(NamedTuple):
    r"""Bookkeeping for compact or fixed-capacity DockQ axes."""

    receptor: Tensor
    ligand: Tensor
    receptor_atoms: Tensor
    ligand_atoms: Tensor
    receptor_residue: Tensor
    ligand_residue: Tensor
    residue_shape: tuple[int, int]
    backbone: Tensor
    receptor_slots: Tensor | None = None
    ligand_slots: Tensor | None = None


def _chain_masks(
    coordinates: Tensor, chain_index: Tensor, receptor_chain: int, ligand_chain: int
) -> tuple[Tensor, Tensor]:
    r"""Identify atoms belonging to the two selected chains."""
    if chain_index.shape != (coordinates.shape[-2],):
        raise ValueError("chain_index must have one entry per atom")
    if receptor_chain == ligand_chain:
        raise ValueError("Receptor and ligand must be different chains")
    return chain_index == receptor_chain, chain_index == ligand_chain


def _atom_mask(mask: Tensor, coordinates: Tensor) -> Tensor:
    r"""Move a shared atom selection to the coordinates device."""
    if mask.shape != (coordinates.shape[-2],):
        raise ValueError("Atom masks must have one entry per atom")
    return mask.to(device=coordinates.device, dtype=torch.bool)


def _prepare_dockq_layout(
    reference: Tensor,
    residue_index: Tensor,
    chain_index: Tensor,
    backbone_mask: Tensor,
    receptor_chain: int,
    ligand_chain: int,
) -> _DockQLayout:
    r"""Prepare the residue and atom axes for cross-chain scoring."""
    # Derive sizes on the metadata's device so CPU layouts go to CUDA only after
    # nonzero and unique have determined the compact axes.
    if residue_index.device != chain_index.device:
        residue_index, chain_index = residue_index.to(reference.device), chain_index.to(reference.device)
    receptor, ligand = _chain_masks(reference, chain_index, receptor_chain, ligand_chain)
    if residue_index.shape != receptor.shape:
        raise ValueError("residue_index must have one entry per atom")
    device = reference.device
    backbone = _atom_mask(backbone_mask, reference)
    if torch.compiler.is_compiling():
        return _fixed_dockq_layout(residue_index.to(device), receptor.to(device), ligand.to(device), backbone)
    receptor_atoms, ligand_atoms = receptor.nonzero().flatten(), ligand.nonzero().flatten()
    receptor_ids, receptor_residue = torch.unique(residue_index[receptor_atoms], return_inverse=True)
    ligand_ids, ligand_residue = torch.unique(residue_index[ligand_atoms], return_inverse=True)
    return _DockQLayout(
        receptor.to(device),
        ligand.to(device),
        receptor_atoms.to(device),
        ligand_atoms.to(device),
        receptor_residue.to(device),
        ligand_residue.to(device),
        (receptor_ids.numel(), ligand_ids.numel()),
        backbone,
    )


def _fixed_dockq_layout(residue_index: Tensor, receptor: Tensor, ligand: Tensor, backbone: Tensor) -> _DockQLayout:
    r"""Retain fixed atom capacity for compiled chain selections."""
    # Fixed atom and residue capacities let the compiler trace changing chain
    # labels without reading the size of a nonzero or unique result.
    n_atoms = residue_index.shape[0]
    atoms = torch.arange(n_atoms, device=residue_index.device)
    residue = compact_labels(residue_index)
    return _DockQLayout(
        receptor, ligand, atoms, atoms, residue, residue, (n_atoms, n_atoms), backbone, receptor, ligand
    )


def _cross_pair_mask(mask: Tensor | None, reference: Tensor, layout: _DockQLayout) -> Tensor | None:
    r"""Select cross-chain pairs from a shared atom mask."""
    if mask is None:
        return None
    atoms = _atom_mask(mask, reference)
    return atoms[layout.receptor_atoms, None] & atoms[layout.ligand_atoms][None, :]


def _cross_chain_distances(
    coordinates: Tensor,
    finite: Tensor,
    receptor: Tensor,
    ligand: Tensor,
    receptor_slots: Tensor | None = None,
    ligand_slots: Tensor | None = None,
) -> _CrossChainDistances:
    r"""Measure pair distances and exclude unobserved endpoints."""
    receptor_coordinates = coordinates.index_select(-2, receptor)
    ligand_coordinates = coordinates.index_select(-2, ligand)
    distances = pairwise_distance(receptor_coordinates, ligand_coordinates)
    receptor_present = finite.index_select(-1, receptor)
    ligand_present = finite.index_select(-1, ligand)
    if receptor_slots is not None:
        receptor_present &= receptor_slots
    if ligand_slots is not None:
        ligand_present &= ligand_slots
    present = receptor_present.unsqueeze(-1) & ligand_present.unsqueeze(-2)
    distances.masked_fill_(~present, torch.inf)
    return _CrossChainDistances(distances, receptor_coordinates, ligand_coordinates)


def _residue_contacts(
    geometry: _CrossChainDistances, cutoff: float, mask: Tensor | None, pair_indices: Tensor, shape: tuple[int, int]
) -> Tensor:
    r"""Reduce strict atom contacts to distinct residue pairs."""
    contacts = strict_contacts(geometry.receptor, geometry.ligand, geometry.distances, cutoff)
    if mask is not None:
        contacts &= mask
    flat = contacts.flatten(-2)
    counts = flat.new_zeros((*flat.shape[:-1], shape[0] * shape[1]), dtype=torch.int32)
    counts.scatter_add_(-1, pair_indices.expand_as(flat), flat.to(counts.dtype))
    return (counts > 0).unflatten(-1, shape)


def _score_dockq(
    predicted: Tensor,
    reference: Tensor,
    layout: _DockQLayout,
    contact_pairs: Tensor | None,
    interface_pairs: Tensor | None,
    contact_cutoff: float,
    interface_cutoff: float,
    bidirectional: bool,
) -> DockQResult:
    r"""Measure native contacts and the two rigid-fit errors."""
    predicted_finite = torch.isfinite(predicted).all(dim=-1)
    reference_finite = torch.isfinite(reference).all(dim=-1)
    predicted_cross_chain = _cross_chain_distances(
        predicted,
        predicted_finite,
        layout.receptor_atoms,
        layout.ligand_atoms,
        layout.receptor_slots,
        layout.ligand_slots,
    )
    reference_cross_chain = _cross_chain_distances(
        reference,
        reference_finite,
        layout.receptor_atoms,
        layout.ligand_atoms,
        layout.receptor_slots,
        layout.ligand_slots,
    )

    shape = layout.residue_shape
    pair_indices = (layout.receptor_residue[:, None] * shape[1] + layout.ligand_residue[None, :]).flatten()
    native_contacts = _residue_contacts(reference_cross_chain, contact_cutoff, contact_pairs, pair_indices, shape)
    model_contacts = _residue_contacts(predicted_cross_chain, contact_cutoff, contact_pairs, pair_indices, shape)
    num_native = native_contacts.sum(dim=(-2, -1))
    num_preserved = (native_contacts & model_contacts).sum(dim=(-2, -1))
    fnat = torch.where(num_native > 0, num_preserved.to(reference.dtype) / num_native.clamp_min(1), float("nan"))

    interface = _residue_contacts(reference_cross_chain, interface_cutoff, interface_pairs, pair_indices, shape)
    receptor_interface = interface.any(dim=-1)[..., layout.receptor_residue]
    ligand_interface = interface.any(dim=-2)[..., layout.ligand_residue]
    if layout.receptor_slots is not None and layout.ligand_slots is not None:
        interface_backbone = (receptor_interface & layout.receptor_slots) | (ligand_interface & layout.ligand_slots)
    else:
        interface_backbone = torch.zeros_like(reference_finite)
        interface_backbone.index_copy_(-1, layout.receptor_atoms, receptor_interface)
        interface_backbone.index_copy_(-1, layout.ligand_atoms, ligand_interface)
    paired = predicted_finite & reference_finite
    common_backbone = layout.backbone & paired
    interface_backbone = interface_backbone & common_backbone
    enough_interface = (
        (interface_backbone.sum(dim=-1) >= 3)
        & (interface_backbone & layout.receptor).any(dim=-1)
        & (interface_backbone & layout.ligand).any(dim=-1)
    )
    irmsd = aligned_rmsd_prepared(predicted, reference, align_mask=interface_backbone, paired=paired)
    irmsd = torch.where(enough_interface, irmsd, float("nan"))

    receptor_backbone = common_backbone & layout.receptor
    ligand_backbone = common_backbone & layout.ligand
    lrmsd = aligned_rmsd_prepared(
        predicted, reference, align_mask=receptor_backbone, measure_mask=ligand_backbone, paired=paired
    )
    if bidirectional:
        reverse = aligned_rmsd_prepared(
            predicted, reference, align_mask=ligand_backbone, measure_mask=receptor_backbone, paired=paired
        )
        lrmsd = torch.hypot(lrmsd, reverse) / 2.0**0.5
    value = (fnat + (1.0 + (irmsd / 1.5).square()).reciprocal() + (1.0 + (lrmsd / 8.5).square()).reciprocal()) / 3.0
    return DockQResult(value, irmsd, lrmsd, fnat)
