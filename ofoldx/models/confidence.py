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

r"""Shared confidence decoding, PAE-based scoring, and confidence-head helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from multimolecule import graph
from numpy.typing import NDArray
from torch import Tensor, nn

from ..data.molecular import EntityType, MolecularSystem
from ..data.structure import Structure
from ..data.tokenization import TOKEN_INDEX, token_classes
from ..data.validation import pointer_to_index
from ..errors import RequestRef, StructureRef, fail
from ..functions import weighted_mean
from ..metrics import plddt_from_logits, predicted_tm_score, tm_weight_from_pae
from ..metrics.confidence import (
    categorical_expectation,
    categorical_mean,
    confidence_bin_centers,
    confidence_chain_gpde,
    confidence_chain_plddt,
    confidence_contact_probability,
    confidence_has_clash,
    confidence_tm_scores,
    protenix_ranking_score,
    resolved_probability_from_logits,
)
from ..modules.head import ConfidenceHead, ConfidencePairEmbedder, PairConfidenceProjector
from ..modules.normalization import LayerNorm
from ..provenance import known


def confidence_summary(
    output: Any,
    input: Any,
    coordinates: Tensor,
    *,
    contact_probability: Tensor | None = None,
    backend: str = "auto",
) -> dict[str, Tensor]:
    r"""
    Decode confidence predictions for one molecular assembly.

    Args:
        output: Raw predictions with an explicit sample axis.
        input: The corresponding processor output, with dense batch axis ``B = 1``.
        coordinates: Projected coordinates aligned to the output atom axis.
        contact_probability: Optional contact probabilities already aligned to
            the output token axes, with shape ``(B, N, N)`` or
            ``(B, S, N, N)``. ``None`` decodes the shared distogram.
        backend: Operator provider.

    Returns:
        Named tensors for pLDDT, PAE, PDE, resolved and contact probabilities,
            global and chain confidence summaries, clashes, and ranking.
            Sample-dependent values retain the leading sample axis.
            Ranking is ``0.8 * ipTM + 0.2 * pTM - 100 * has_clash``.
            The ipTM term contributes zero for a single chain.

    Raises:
        ValueError: If either dense batch axis is not ``B = 1``, or an explicit
            contact probability has incompatible axes.
    """
    if input.token_mask.shape[0] != 1 or coordinates.shape[0] != 1:
        fail("value_invalid", RequestRef("input", str(input.token_mask.shape[0])), invariant="batch_size_one")

    atom_selection = input.atom_mask[0].bool().nonzero(as_tuple=False).flatten()
    token_selection = input.token_mask[0].bool().nonzero(as_tuple=False).flatten()
    atom_output = atom_selection.to(output.plddt_logits.device)
    token_output = token_selection.to(output.pae_logits.device)
    plddt_logits = output.plddt_logits[0][:, atom_output]
    pae_logits = output.pae_logits[0][:, token_output][:, :, token_output]
    pde_tokens = token_selection.to(output.pde_logits.device)
    pde_logits = output.pde_logits[0][:, pde_tokens][:, :, pde_tokens]
    resolved_logits = output.resolved_logits[0][:, atom_selection.to(output.resolved_logits.device)]
    distogram_tokens = token_selection.to(output.distogram_logits.device)
    distogram_logits = output.distogram_logits[0][distogram_tokens][:, distogram_tokens]

    atom_plddt = plddt_from_logits(plddt_logits)
    pae_probability = pae_logits.softmax(dim=-1)
    pae = categorical_expectation(pae_probability, confidence_bin_centers(pae_logits, 0.0, 32.0, pae_logits.shape[-1]))
    pde = categorical_mean(pde_logits, end=32.0)
    resolved_probability = resolved_probability_from_logits(resolved_logits)
    if contact_probability is None:
        contact_probability = confidence_contact_probability(distogram_logits)
    elif contact_probability.ndim == 3 and contact_probability.shape[0] == 1:
        selected = token_selection.to(contact_probability.device)
        contact_probability = contact_probability[0][selected][:, selected]
    elif (
        contact_probability.ndim == 4
        and contact_probability.shape[0] == 1
        and contact_probability.shape[1] == coordinates.shape[1]
    ):
        selected = token_selection.to(contact_probability.device)
        contact_probability = contact_probability[0][:, selected][:, :, selected]
    else:
        fail("value_invalid", RequestRef("contact_probability", str(tuple(contact_probability.shape))))
    contact_probability = contact_probability.to(device=pde.device)
    token_has_frame = input.frame_mask[0][token_selection].to(torch.bool)
    token_chain = input.chain_index[0][token_selection].to(device=pae_logits.device, dtype=torch.long)
    compact_token_index = torch.full_like(input.token_mask[0], -1, dtype=torch.long)
    compact_token_index[token_selection] = torch.arange(token_selection.numel(), device=token_selection.device)
    atom_to_token = compact_token_index[input.atom_to_token[0][atom_selection].long()]
    if bool((atom_to_token < 0).any()):
        fail("value_invalid", RequestRef("input", "atom_to_token"), invariant="valid_atom_in_valid_token")
    atom_to_token = atom_to_token.to(device=pae_logits.device, dtype=torch.long)
    atom_is_polymer = input.atom_is_polymer[0][atom_selection].to(device=pae_logits.device, dtype=torch.bool)
    ptm, iptm, chain_ptm, chain_mean_partner_iptm, chain_pair_complex_iptm, chain_pair_mean_partner_iptm = (
        confidence_tm_scores(
            pae_probability,
            token_has_frame=token_has_frame,
            token_chain=token_chain,
            atom_to_token=atom_to_token,
            atom_is_polymer=atom_is_polymer,
            backend=backend,
        )
    )
    gpde = weighted_mean(pde.flatten(-2), contact_probability.flatten(-2), backend=backend)
    chain_gpde, chain_pair_gpde = confidence_chain_gpde(
        pde, contact_probability=contact_probability, token_chain=token_chain, backend=backend
    )
    chain_plddt, chain_pair_plddt = confidence_chain_plddt(
        atom_plddt,
        token_chain=token_chain,
        atom_to_token=atom_to_token,
    )
    has_clash = confidence_has_clash(
        coordinates[0][:, atom_selection.to(coordinates.device)],
        atom_to_token=atom_to_token,
        token_chain=token_chain,
        atom_is_polymer=atom_is_polymer,
    )
    ranking_iptm = None if chain_ptm.shape[-1] == 1 else iptm
    ranking_score = protenix_ranking_score(ptm, ranking_iptm, has_clash.to(ptm.dtype))
    return {
        "plddt": atom_plddt,
        "pae": pae,
        "pde": pde,
        "resolved_probability": resolved_probability,
        "contact_probability": contact_probability,
        "ptm": ptm,
        "iptm": iptm,
        "chain_ptm": chain_ptm,
        "chain_mean_partner_iptm": chain_mean_partner_iptm,
        "chain_pair_complex_iptm": chain_pair_complex_iptm,
        "chain_pair_mean_partner_iptm": chain_pair_mean_partner_iptm,
        "gpde": gpde,
        "chain_gpde": chain_gpde,
        "chain_pair_gpde": chain_pair_gpde,
        "chain_plddt": chain_plddt,
        "chain_pair_plddt": chain_pair_plddt,
        "has_clash": has_clash,
        "ranking_score": ranking_score,
    }


# ipTM contributes 0.8 and pTM contributes 0.2 to the combined score.
IPTM_WEIGHT = 0.8


def pae_bin_centers(num_pae_bins: int, max_error_bin: float = 31.0, *, device: torch.device | None = None) -> Tensor:
    r"""
    Return the PAE-bin center distances used to take the expected aligned error.

    The first ``num_pae_bins - 1`` centers evenly tile ``[0, max_error_bin]`` at
    half-step offsets; a final catch-all bin is appended one step beyond.

    Args:
        num_pae_bins: Number of PAE logit bins.
        max_error_bin: Upper edge of the resolved (non-catch-all) bins in angstroms.
        device: Optional device for the returned tensor.

    Returns:
        ``[num_pae_bins]`` bin-center distances in Angstrom.

    Raises:
        InvalidRequestError: If ``num_pae_bins`` is less than three.
    """
    if num_pae_bins < 3:
        fail("value_invalid", RequestRef("num_pae_bins", str(num_pae_bins)))
    breaks = torch.linspace(0.0, max_error_bin, num_pae_bins - 1, device=device)
    step = breaks[1] - breaks[0]
    centers = breaks + step / 2
    return torch.cat([centers, centers[-1:] + step], dim=0)


def tm_adjusted_pae(
    pae_logits: Tensor,
    *,
    token_mask: Tensor,
    chain_index: Tensor,
    interface: bool,
    max_error_bin: float = 31.0,
) -> Tensor:
    r"""
    Return the per-token-pair TM-adjusted PAE from PAE logits.

    Softmaxes the logits into a distance-error distribution, weights each bin by its TM-score term
    ``1 / (1 + (d / d0)^2)``, and sums over bins. The TM-score length scale ``d0`` uses the interface
    token count (both chains of the pair) when ``interface`` is set, else the global
    token count. Global and chain-union calibrations differ only in their actual
    token counts; selecting cross-chain scoring targets is a separate reduction.

    Args:
        pae_logits: ``[..., N_token, N_token, num_pae_bins]`` predicted-aligned-error logits.
        token_mask: ``[..., N_token]`` boolean mask of present tokens, including frameless points.
        chain_index: ``[..., N_token]`` chain index per token.
        interface: If ``True``, use the interface token count for ``d0``; else the global count.
        max_error_bin: Upper edge of the resolved PAE bins in angstroms.

    Returns:
        ``[..., N_token, N_token]`` TM-adjusted PAE.
    """
    num_pae_bins = pae_logits.shape[-1]
    centers = pae_bin_centers(num_pae_bins, max_error_bin, device=pae_logits.device).to(pae_logits.dtype)
    token_mask = token_mask.to(torch.bool)
    same_chain = chain_index.unsqueeze(-1) == chain_index.unsqueeze(-2)
    if interface:
        num_chain_tokens = (same_chain & token_mask.unsqueeze(-2)).sum(dim=-1)
        num_tokens = num_chain_tokens.unsqueeze(-1) + num_chain_tokens.unsqueeze(-2)
        num_tokens = num_tokens - torch.where(same_chain, num_chain_tokens.unsqueeze(-1), 0)
        num_tokens = num_tokens * (token_mask.unsqueeze(-1) & token_mask.unsqueeze(-2))
    else:
        num_tokens = token_mask.sum(dim=-1).unsqueeze(-1).unsqueeze(-1)
    return tm_weight_from_pae(pae_logits, num_tokens.to(pae_logits.dtype), bin_centers=centers)


def predicted_tm_score_from_pae(
    adjusted_pae: Tensor,
    *,
    pair_mask: Tensor,
    chain_index: Tensor,
    interface: bool,
    backend: str = "auto",
) -> Tensor:
    r"""
    Reduce a TM-adjusted PAE matrix to a scalar pTM or ipTM.

    Restricts to cross-chain pairs when ``interface`` is set, row-normalizes the mask, takes the masked
    per-row average of the adjusted PAE, and returns the best row. Returns ``NaN`` when the (interface)
    mask is empty; single-chain systems therefore have no ipTM.

    Args:
        adjusted_pae: ``[..., N_token, N_token]`` TM-adjusted PAE.
        pair_mask: ``[..., N_token, N_token]`` eligibility of source frames and target points.
        chain_index: ``[..., N_token]`` chain index per token.
        interface: If ``True``, compute ipTM over cross-chain pairs; else pTM over all pairs.
        backend: Operator provider.

    Returns:
        ``[...]`` pTM or ipTM score.
    """
    mask = pair_mask.to(adjusted_pae.dtype)
    if interface:
        mask = mask * (chain_index.unsqueeze(-1) != chain_index.unsqueeze(-2)).to(adjusted_pae.dtype)
    score = predicted_tm_score(adjusted_pae, pair_weights=mask, backend=backend)
    empty = mask.sum(dim=(-2, -1)) == 0
    return torch.where(empty, torch.full_like(score, float("nan")), score)


def confidence_tm_summary(
    pae_logits: Tensor,
    *,
    frame_mask: Tensor,
    token_mask: Tensor,
    chain_index: Tensor,
    max_error_bin: float = 31.0,
    backend: str = "auto",
) -> tuple[Tensor, Tensor, Tensor]:
    r"""
    Compute pTM, ipTM, and the ptm_iptm_average from PAE logits.

    The third element is ``0.8 * ipTM + 0.2 * pTM``, with pTM substituted for
    NaN ipTM on single-chain systems. The final ranking score additionally includes
    DSSP disorder and clash terms at the pipeline postprocess boundary.

    Args:
        pae_logits: ``[..., N_token, N_token, num_pae_bins]`` predicted-aligned-error logits.
        frame_mask: ``[..., N_token]`` boolean mask of tokens with a valid frame.
        token_mask: ``[..., N_token]`` boolean mask of present target points and counted tokens.
        chain_index: ``[..., N_token]`` chain index per token.
        max_error_bin: Upper edge of the resolved PAE bins in angstroms.
        backend: Operator provider.

    Returns:
        Scalar pTM / ipTM / ptm_iptm_average summaries broadcast over the leading batch/sample axes.
    """
    frame_mask = frame_mask.to(torch.bool)
    token_mask = token_mask.to(torch.bool)
    pair_mask = (frame_mask & token_mask).unsqueeze(-1) & token_mask.unsqueeze(-2)
    pae_logits = torch.where(pair_mask.unsqueeze(-1), pae_logits, 0)
    global_adjusted = tm_adjusted_pae(
        pae_logits, token_mask=token_mask, chain_index=chain_index, interface=False, max_error_bin=max_error_bin
    )
    ptm = predicted_tm_score_from_pae(
        global_adjusted, pair_mask=pair_mask, chain_index=chain_index, interface=False, backend=backend
    )
    iptm = predicted_tm_score_from_pae(
        global_adjusted, pair_mask=pair_mask, chain_index=chain_index, interface=True, backend=backend
    )
    ptm_iptm_average = torch.where(torch.isnan(iptm), ptm, IPTM_WEIGHT * iptm + (1.0 - IPTM_WEIGHT) * ptm)
    return ptm, iptm, ptm_iptm_average


#: Standard polymer chain types: protein, RNA and DNA chains.
STANDARD_POLYMER_CHAINS = ("polypeptide(L)", "polyribonucleotide", "polydeoxyribonucleotide")
ENTITY_CHAINS = {
    EntityType.NONPOLYMER: "non-polymer",
    EntityType.BRANCHED: "branched",
    EntityType.MACROLIDE: "macrolide",
    EntityType.WATER: "water",
}


def chain_types(system: MolecularSystem) -> NDArray[np.str_]:
    r"""
    Per instance, its chain type as upstream names it: the stated polymer type of a polymer entity, else the entity
    type (``non-polymer``, ``branched``, ``macrolide``, ``water``).

    An instance whose entity type, or whose polymer entity's polymer type, is not KNOWN has no chain type to featurise
    or score it by: ``InsufficientInformationError(prepare_unknown_feature)`` naming the instance.
    """
    s = system.arrays()
    entity = s["instance_entity"]
    stated = known(s["entity_type_state"])
    polymer = stated & (s["entity_type"] == EntityType.POLYMER)
    for column, missing in (
        ("entity_type", ~stated),
        ("entity_polymer_type", polymer & ~known(s["entity_polymer_type_state"])),
    ):
        if missing[entity].any():
            fail("prepare_unknown_feature", StructureRef(instance=int(np.argmax(missing[entity]))), column=column)
    polymer_type = system.text("polymer_type", np.where(polymer, s["entity_polymer_type"], -1)).tolist()
    kinds = s["entity_type"].tolist()
    names = [polymer_type[e] if polymer[e] else ENTITY_CHAINS[EntityType(k)] for e, k in enumerate(kinds)]
    return np.array(names, dtype=np.str_)[entity]


# Maximum accessible surface areas from Sander & Rost 1994
# (https://doi.org/10.1002/prot.340200303); any other class reads ALA.
MAX_ACCESSIBLE_SURFACE_AREA = {
    TOKEN_INDEX[letter]: area
    for letter, area in {
        "A": 106.0,
        "R": 248.0,
        "N": 157.0,
        "D": 163.0,
        "C": 135.0,
        "Q": 198.0,
        "E": 194.0,
        "G": 84.0,
        "H": 184.0,
        "I": 169.0,
        "L": 164.0,
        "K": 205.0,
        "M": 188.0,
        "F": 197.0,
        "P": 136.0,
        "S": 130.0,
        "T": 142.0,
        "W": 227.0,
        "Y": 222.0,
        "V": 142.0,
    }.items()
}


# Relative accessible surface area disorder threshold and mirrored window.
RASA_DISORDER_CUTOFF = 0.581
RASA_WINDOW = 25


def fraction_disordered(structure: Structure, *, rasa_disorder_cutoff: float = RASA_DISORDER_CUTOFF) -> float:
    r"""
    The fraction of protein residues whose windowed relative accessible surface area exceeds
    ``rasa_disorder_cutoff``.

    Each polypeptide(L) chain is scored in isolation with the DSSP 4.4.7 accessibility calculation over its residues
    with placed N, CA, C and O, each area divided by its canonical class's Sander--Rost maximum (ALA for a class
    without one), clipped to one and averaged over a mirrored window of 25 residues; chains with the same class
    sequence share the first one's values. The 0.581 operating point was fitted to CAID DisProt; it is a
    ranking descriptor, not a physical determination of disorder.

    Returns:
        The fraction in ``[0, 1]``; zero without a scored residue.
    """
    system = structure.system
    classes = token_classes(system).token
    pointer = system.instance_component_ptr
    rasa: list[float] = []
    seen: dict[tuple[int, ...], list[float]] = {}
    for instance in np.flatnonzero(chain_types(system) == "polypeptide(L)").tolist():
        key = tuple(classes[pointer[instance] : pointer[instance + 1]].tolist())
        if key not in seen:
            seen[key] = _windowed_solvent_accessible_area(structure, instance, classes)
        rasa.extend(seen[key])
    return float(np.mean(np.asarray(rasa) > rasa_disorder_cutoff)) if rasa else 0.0


# Query atoms per dense block of the clash search.
CLASH_BLOCK = 1024


def has_clash(
    structure: Structure,
    cutoff_radius: float = 1.1,
    min_clashes_for_overlap: int = 100,
    min_fraction_for_overlap: float = 0.5,
) -> bool:
    r"""
    Whether the structure has at least one clashing polymer chain.

    Over the placed atoms of polypeptide(L), RNA and DNA chains, an atom clashes when it lies within
    ``cutoff_radius`` angstrom of an atom of another chain or of a residue more than one position away; a chain
    overlaps when more than ``min_clashes_for_overlap`` of its atoms, or more than ``min_fraction_for_overlap`` of
    them, clash. Distances are in double precision, as upstream's ``cKDTree``, but the radius search is strict
    (``<``) where ``query_ball_point`` is inclusive. The search is dense, ``CLASH_BLOCK`` query atoms at a time
    against every placed polymer atom: quadratic time, memory bounded by the block.
    """
    system = structure.system
    atom_component = pointer_to_index(system.component_atom_ptr)
    pointer = system.instance_component_ptr
    atom_instance = pointer_to_index(pointer)[atom_component]
    polymer = np.isin(chain_types(system), STANDARD_POLYMER_CHAINS)[atom_instance]
    polymer &= structure.coordinate_mask
    atoms = np.flatnonzero(polymer)
    if not len(atoms):
        return False
    residue = atom_component[atoms] - pointer[atom_instance[atoms]]
    chain = atom_instance[atoms]
    points = torch.from_numpy(structure.coordinates[atoms])
    per_atom = np.zeros(len(atoms), dtype=bool)
    for start in range(0, len(atoms), CLASH_BLOCK):
        query, partner = graph.radius(
            points, points[start : start + CLASH_BLOCK], cutoff_radius, max_num_neighbors=len(atoms)
        )
        query = query.numpy() + start
        partner = partner.numpy()
        clashing = (np.abs(residue[query] - residue[partner]) > 1) | (chain[query] != chain[partner])
        per_atom[query[clashing]] = True
    totals = np.bincount(chain, minlength=len(pointer) - 1)
    clashes = np.bincount(chain[per_atom], minlength=len(pointer) - 1)
    overlap = (clashes > min_clashes_for_overlap) | (clashes > min_fraction_for_overlap * totals)
    return bool(overlap[totals > 0].any())


# DSSP and geometry terms evaluated after coordinates are decoded.
FRACTION_DISORDERED_WEIGHT = 0.5
CLASH_PENALIZATION_WEIGHT = 100.0


def ranking_score(ptm: float, iptm: float, fraction_disordered: float, has_clash: bool) -> float:
    r"""
    Return the ranking score for one sample.

    ``ptm_iptm_average + 0.5 * fraction_disordered - 100 * has_clash``, with pTM
    substituted for the ipTM term when ipTM is ``NaN``.

    Args:
        ptm: The predicted global TM score.
        iptm: The interface predicted TM score (``NaN`` for single-chain systems).
        fraction_disordered: The relative accessible surface area disorder fraction in ``[0, 1]``.
        has_clash: Whether the structure has at least one clashing chain.

    Returns:
        The scalar ranking score (higher is better).
    """
    if np.isnan(iptm):
        ptm_iptm_average = ptm
    else:
        ptm_iptm_average = IPTM_WEIGHT * iptm + (1.0 - IPTM_WEIGHT) * ptm
    return (
        ptm_iptm_average
        + FRACTION_DISORDERED_WEIGHT * fraction_disordered
        - CLASH_PENALIZATION_WEIGHT * float(has_clash)
    )


def _windowed_solvent_accessible_area(structure: Structure, instance: int, classes: np.ndarray) -> list[float]:
    r"""
    Windowed per-residue rASA for one protein chain: areas normalised by class, clipped to one,
    averaged over a reflect-padded window.
    """
    accessible = _dssp_accessible_area(structure, instance)
    if not accessible:
        return []
    rasa = [min(area / MAX_ACCESSIBLE_SURFACE_AREA.get(int(classes[c]), 106.0), 1.0) for c, area in accessible]
    half_window = (RASA_WINDOW - 1) // 2
    padded = np.pad(np.asarray(rasa, dtype=float), (half_window, half_window), "reflect")
    return (np.convolve(padded, np.ones(RASA_WINDOW), "valid") / RASA_WINDOW).tolist()


# DSSP 4.4.7 accessibility parameters.
_DSSP_ATOM_RADII = {"N": 1.65, "CA": 1.87, "C": 1.76, "O": 1.4}
_DSSP_SIDECHAIN_RADIUS = 1.8
_DSSP_WATER_RADIUS = 1.4
_NUM_DSSP_SURFACE_POINTS = 401


def _dssp_surface_dots() -> np.ndarray:
    r"""Return the 401-point Fibonacci sphere used by DSSP 4.4.7."""
    n = (_NUM_DSSP_SURFACE_POINTS - 1) // 2
    indices = np.arange(-n, n + 1, dtype=np.int32)
    golden_ratio = np.float32((1.0 + np.sqrt(np.float32(5.0))) / 2.0)
    latitude = np.arcsin(np.float32(2.0) * indices.astype(np.float32) / np.float32(_NUM_DSSP_SURFACE_POINTS))
    longitude = np.asarray(
        np.fmod(indices.astype(np.float64), np.float64(golden_ratio)) * 2.0 * np.pi / np.float64(golden_ratio),
        dtype=np.float32,
    )
    return np.stack(
        (
            np.sin(longitude) * np.cos(latitude),
            np.cos(longitude) * np.cos(latitude),
            np.sin(latitude),
        ),
        axis=-1,
    ).astype(np.float32)


_DSSP_SURFACE_DOTS = _dssp_surface_dots()
_DSSP_SURFACE_POINT_WEIGHT = np.float32(4.0 * np.pi / _NUM_DSSP_SURFACE_POINTS)


def _dssp_accessible_area(structure: Structure, instance: int) -> list[tuple[int, float]]:
    r"""
    ``(component, area)`` rows of one chain by the DSSP 4.4.7 accessibility calculation (its atom radii, 401-point
    Fibonacci sphere, water radius, overlap test and integer rounding, in single precision as DSSP).

    DSSP keeps the residues with placed N, CA, C and O and scores the chain in isolation over their placed heavy atoms.
    """
    system = structure.system
    names = system.reference_atom_names()
    heavy = system.atomic_number != 1
    placed = structure.coordinate_mask
    pointer = system.component_atom_ptr
    atom_coordinates: list[np.ndarray] = []
    atom_radii: list[float] = []
    atom_residue_indices: list[int] = []
    components: list[int] = []
    for component in range(
        int(system.instance_component_ptr[instance]), int(system.instance_component_ptr[instance + 1])
    ):
        atoms = np.arange(pointer[component], pointer[component + 1])
        by_name = {str(names[a]): a for a in atoms}
        if not all(name in by_name and placed[by_name[name]] for name in _DSSP_ATOM_RADII):
            continue
        sidechain = [a for a in atoms if heavy[a] and placed[a] and str(names[a]) not in _DSSP_ATOM_RADII]
        residue_index = len(components)
        components.append(component)
        for name, radius in _DSSP_ATOM_RADII.items():
            atom_coordinates.append(structure.coordinates[by_name[name]])
            atom_radii.append(radius)
            atom_residue_indices.append(residue_index)
        atom_coordinates.extend(structure.coordinates[sidechain])
        atom_radii.extend([_DSSP_SIDECHAIN_RADIUS] * len(sidechain))
        atom_residue_indices.extend([residue_index] * len(sidechain))
    if not components:
        return []

    coordinates = np.asarray(atom_coordinates, dtype=np.float32)
    scalar = coordinates.dtype.type
    radii = np.asarray(atom_radii, dtype=coordinates.dtype)
    residue_indices = np.asarray(atom_residue_indices, dtype=np.int64)
    atom_areas = np.empty(coordinates.shape[0], dtype=coordinates.dtype)
    surface_radii = radii + scalar(_DSSP_WATER_RADIUS)
    occlusion_radii = radii + scalar(_DSSP_WATER_RADIUS)

    for atom_index, (coordinate, surface_radius, occlusion_radius) in enumerate(
        zip(coordinates, surface_radii, occlusion_radii)
    ):
        relative = coordinates - coordinate
        center_distances_sq = np.sum(relative * relative, axis=-1)
        candidate_mask = (center_distances_sq > 0.0001) & (
            center_distances_sq < np.square(occlusion_radius + occlusion_radii)
        )
        candidates = relative[candidate_mask]
        candidate_radii_sq = np.square(occlusion_radii[candidate_mask])
        surface_points = _DSSP_SURFACE_DOTS.astype(coordinates.dtype, copy=False) * surface_radius
        if candidates.shape[0] == 0:
            free_count = _NUM_DSSP_SURFACE_POINTS
        else:
            point_distances_sq = np.sum(
                np.square(surface_points[:, None, :] - candidates[None, :, :]),
                axis=-1,
            )
            free_count = int(np.sum(np.all(candidate_radii_sq < point_distances_sq, axis=-1)))
        surface = scalar(0.0)
        for _ in range(free_count):
            surface = surface + scalar(_DSSP_SURFACE_POINT_WEIGHT)
        atom_areas[atom_index] = surface * surface_radius * surface_radius

    rows = []
    for residue_index, component in enumerate(components):
        area = scalar(0.0)
        for atom_area in atom_areas[residue_indices == residue_index]:
            area = area + atom_area
        rows.append((component, float(np.floor(area + scalar(0.5)))))
    return rows


class DistanceConfidencePairEmbedder(ConfidencePairEmbedder):
    r"""
    Confidence pair embedder adding an unbucketed representative-atom distance projection.

    Adds a linear projection of the unbucketed representative-atom distance alongside the shared
    one-hot binned projection.
    """

    def __init__(
        self,
        token_feature_size: int,
        pair_size: int = 128,
        distance_bin_start: float = 3.25,
        distance_bin_end: float = 52.0,
        distance_bin_step: float = 1.25,
    ) -> None:
        super().__init__(
            token_feature_size=token_feature_size,
            pair_size=pair_size,
            distance_bin_start=distance_bin_start,
            distance_bin_end=distance_bin_end,
            distance_bin_step=distance_bin_step,
        )
        self.distance_projection = nn.Linear(1, pair_size, bias=False)

    def embed_distance(self, pair: Tensor, distance: Tensor) -> Tensor:
        r"""
        Add the one-hot binned distance projection, then the unbucketed distance projection.

        Args:
            pair: Pair state already carrying the left and right token projections.
            distance: Representative-atom distances in Angstrom.

        Returns:
            The pair state with both distance contributions added.
        """
        pair = super().embed_distance(pair, distance)
        return pair + self.distance_projection(distance.unsqueeze(-1))


class SymmetrizedPairConfidenceProjector(PairConfidenceProjector):
    r"""
    Pair confidence projector symmetrizing the pair representation before projecting PDE logits.

    Symmetrizes the pair representation before normalizing and projecting it into PDE logits,
    rather than projecting per ordered pair and symmetrizing the logits afterward.
    """

    def project_pde(self, pair: Tensor) -> Tensor:
        r"""
        Symmetrize the pair representation, then normalize and project it.

        Args:
            pair: Pair representation cast to the PDE projection dtype.

        Returns:
            PDE logits.
        """
        return self.pde_projection(self.pde_norm(pair + pair.transpose(-2, -3)))


class NormalizedConfidenceHead(ConfidenceHead):
    r"""
    Confidence head layer-normalizing the clamped single representation before the Pairformer stack.

    Adds a learned affine layer the shared head has no equivalent for, and supplies configurable
    pair embedder and pair projector classes.

    Args:
        token_feature_size: Width of the incoming per-token feature vector.
        single_size: Width of the single (token) representation.
        pair_size: Width of the pair representation.
        distance_bin_start: Lower edge of the representative-distance one-hot bins in Angstrom.
        distance_bin_end: Upper edge of the representative-distance one-hot bins in Angstrom.
        distance_bin_step: Width of each representative-distance bin in Angstrom.
        num_plddt_bins: Number of pLDDT bins.
        num_resolved_bins: Number of resolved-classification bins.
        max_atoms_per_token: Maximum atoms per token, sizing the per-offset weight tables.
        num_pae_bins: Number of predicted-aligned-error bins.
        num_pde_bins: Number of predicted-distance-error bins.
        single_max_abs: Optional clamp on the single representation before scoring.
        backend: Public backend request forwarded to the atom projector and the single norm.
    """

    _pair_embedder_class: type[ConfidencePairEmbedder] = DistanceConfidencePairEmbedder
    _pair_projector_class: type[PairConfidenceProjector] = SymmetrizedPairConfidenceProjector

    def __init__(
        self,
        token_feature_size: int,
        single_size: int = 384,
        pair_size: int = 128,
        distance_bin_start: float = 3.25,
        distance_bin_end: float = 52.0,
        distance_bin_step: float = 1.25,
        num_plddt_bins: int = 50,
        num_resolved_bins: int = 2,
        max_atoms_per_token: int = 24,
        num_pae_bins: int = 64,
        num_pde_bins: int = 64,
        single_max_abs: float | None = 512.0,
        backend: str = "auto",
    ) -> None:
        super().__init__(
            token_feature_size=token_feature_size,
            single_size=single_size,
            pair_size=pair_size,
            distance_bin_start=distance_bin_start,
            distance_bin_end=distance_bin_end,
            distance_bin_step=distance_bin_step,
            num_plddt_bins=num_plddt_bins,
            num_resolved_bins=num_resolved_bins,
            max_atoms_per_token=max_atoms_per_token,
            num_pae_bins=num_pae_bins,
            num_pde_bins=num_pde_bins,
            single_max_abs=single_max_abs,
            backend=backend,
        )
        self.single_norm = LayerNorm(single_size, backend=backend)

    def build_pair_embedder(
        self,
        *,
        token_feature_size: int,
        pair_size: int,
        distance_bin_start: float,
        distance_bin_end: float,
        distance_bin_step: float,
    ) -> ConfidencePairEmbedder:
        r"""
        Returns:
            A confidence pair embedder of this head's class.
        """
        return self._pair_embedder_class(
            token_feature_size=token_feature_size,
            pair_size=pair_size,
            distance_bin_start=distance_bin_start,
            distance_bin_end=distance_bin_end,
            distance_bin_step=distance_bin_step,
        )

    def build_pair_projector(
        self, *, pair_size: int, num_pae_bins: int, num_pde_bins: int, backend: str = "auto"
    ) -> PairConfidenceProjector:
        r"""
        Returns:
            A pair confidence projector of this head's class.
        """
        return self._pair_projector_class(
            pair_size=pair_size,
            num_pae_bins=num_pae_bins,
            num_pde_bins=num_pde_bins,
            backend=backend,
        )

    def prepare_single(self, single: Tensor) -> Tensor:
        r"""
        Clamp the single representation, then layer-normalize it.

        Args:
            single: Trunk single representation.

        Returns:
            The clamped and normalized single representation.
        """
        return self.single_norm(super().prepare_single(single))
