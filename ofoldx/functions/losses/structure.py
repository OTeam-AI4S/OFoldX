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

r"""Differentiable geometry, Lennard-Jones, and hydrogen-bond terms for nucleic-acid models."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from ...chemistry.payload import ChemistryProfile
from ...chemistry.profile import chemistry_row_ids
from ...chemistry.scoring import HbHybType
from ..chemistry import is_nucleic_token
from ..geometry import pairwise_distance, stabilized_dihedral_angle
from ..residue.nucleic import rigid_from_3_points
from .allatom import _atom_pairs, _lennard_jones_pair, _lennard_jones_parameters
from .cross_entropy import cross_entropy


def c6d_loss(logits_by_head, labels: Tensor, pair_mask: Tensor, eps: float = 1e-5, *, backend: str = "auto") -> Tensor:
    r"""Cross-entropy loss over distance and orientation bins."""
    losses = []
    denominator = pair_mask.sum() + eps
    for head_index, logits in enumerate(logits_by_head):
        head_labels = labels[..., head_index]
        # The class-first PyTorch loss ignored -100, including it in the mask denominator.
        ignored = head_labels == -100
        loss = cross_entropy(logits.movedim(1, -1), head_labels.masked_fill(ignored, 0), backend=backend)
        losses.append((pair_mask * loss.masked_fill(ignored, 0)).sum() / denominator)
    return torch.stack(losses)


def get_t(frame_first: Tensor, frame_origin: Tensor, frame_third: Tensor, eps: float = 1e-5) -> Tensor:
    r"""Compute relative frame coordinates for all residue pairs."""
    num_predictions, batch_size, num_residues = frame_first.shape[:3]
    rotations, translations = rigid_from_3_points(
        frame_first.view(num_predictions * batch_size, num_residues, 3),
        frame_origin.view(num_predictions * batch_size, num_residues, 3),
        frame_third.view(num_predictions * batch_size, num_residues, 3),
        eps=eps,
    )
    rotations = rotations.view(num_predictions, batch_size, num_residues, 3, 3)
    translations = translations.view(num_predictions, batch_size, num_residues, 3)
    displacements = translations.unsqueeze(-2) - translations.unsqueeze(-3)
    return torch.einsum("iblkj,iblmk->iblmj", rotations, displacements)


def structure_loss(
    sequence_tokens: Tensor,
    predicted_coordinates: Tensor,
    target_coordinates: Tensor,
    pae_logits: Tensor,
    pair_mask: Tensor,
    same_chain: Tensor,
    is_negative: bool = False,
    intra_chain_clamp: float = 10.0,
    nucleic_pair_clamp: float = 30.0,
    inter_chain_clamp: float = 30.0,
    length_scale: float = 10.0,
    prediction_decay: float = 0.99,
    eps: float = 1e-6,
    *,
    backend: str = "auto",
) -> tuple[Tensor, Tensor, Tensor]:
    r"""Backbone frame-aligned point error over iterative structure predictions."""
    num_predictions = predicted_coordinates.shape[0]
    target_coordinates = target_coordinates.unsqueeze(0)
    target_displacements = get_t(
        target_coordinates[:, :, :, 0], target_coordinates[:, :, :, 1], target_coordinates[:, :, :, 2]
    )
    predicted_displacements = get_t(
        predicted_coordinates[:, :, :, 0], predicted_coordinates[:, :, :, 1], predicted_coordinates[:, :, :, 2]
    )
    difference = torch.sqrt(torch.square(target_displacements - predicted_displacements).sum(dim=-1) + eps)
    final_error = difference[-1].clone().detach()
    clamp = torch.zeros_like(difference)
    clamp[:, same_chain == 1] = intra_chain_clamp
    clamp[:, same_chain == 0] = inter_chain_clamp
    nucleic_mask = is_nucleic_token(sequence_tokens)
    nucleic_pair_mask = nucleic_mask[:, :, None] * nucleic_mask[:, None, :]
    clamp[:, nucleic_pair_mask] = nucleic_pair_clamp
    difference = torch.clamp(difference, max=clamp)
    loss = difference / length_scale
    scoring_mask = pair_mask * same_chain if is_negative else pair_mask
    loss = (loss[:, scoring_mask.bool()]).sum(dim=-1) / (scoring_mask.sum() + eps)
    prediction_weights = torch.pow(
        torch.full((num_predictions,), prediction_decay, device=predicted_coordinates.device, dtype=loss.dtype),
        torch.arange(num_predictions, device=predicted_coordinates.device),
    )
    prediction_weights = torch.flip(prediction_weights, (0,))
    prediction_weights = prediction_weights / prediction_weights.sum()
    total_loss = (prediction_weights * loss).sum()
    num_pae_bins = pae_logits.shape[1]
    bin_step = 0.5
    pae_bins = torch.linspace(
        bin_step, bin_step * (num_pae_bins - 1), num_pae_bins - 1, dtype=pae_logits.dtype, device=pae_logits.device
    )
    pae_labels = torch.bucketize(final_error, pae_bins, right=True).long()
    pae_loss = cross_entropy(pae_logits.movedim(1, -1), pae_labels, backend=backend)
    pae_loss = (pae_loss[scoring_mask.bool()]).sum() / (scoring_mask.sum() + eps)
    return total_loss, loss.detach(), pae_loss


def resolve_symmetry(
    predicted_coordinates, target_rotations, target_coordinates, alternate_rotations, alternate_coordinates, atom_mask
):
    r"""Select the closer labeling independently per residue, retaining the original on ties.

    Score only observed atoms against observed anchors common to both labelings.
    A swap in one residue must not change another residue's reference distances.
    """
    anchors = atom_mask & (target_coordinates == alternate_coordinates).all(dim=-1)

    def distances(coordinates: Tensor) -> Tensor:
        delta = coordinates[:, :, None, :] - coordinates[anchors]
        return torch.linalg.vector_norm(delta, dim=-1)

    predicted_distances = distances(predicted_coordinates)

    def error(coordinates: Tensor) -> Tensor:
        difference = (distances(coordinates) - predicted_distances).abs()
        return difference.masked_fill(~atom_mask[..., None], 0).sum(dim=(-1, -2))

    target_error = error(target_coordinates)
    alternate_error = error(alternate_coordinates)
    use_alternate = alternate_error < target_error
    selected_rotations = target_rotations.clone()
    selected_coordinates = target_coordinates.clone()
    selected_rotations[use_alternate, ...] = alternate_rotations[use_alternate, ...]
    selected_coordinates[use_alternate, ...] = alternate_coordinates[use_alternate, ...]
    return selected_rotations, selected_coordinates


def resolve_equiv_natives(predicted_coordinates, target_candidates, target_masks):
    r"""Select the native state with minimal inter-residue distance mismatch."""
    if len(target_candidates.shape) == 4:
        return target_candidates, target_masks
    if target_candidates.shape[1] == 1:
        return target_candidates[:, 0, ...], target_masks[:, 0, ...]
    predicted_distances = torch.norm(
        predicted_coordinates[:, None, :, None, 1, :] - predicted_coordinates[:, None, None, :, 1, :], dim=-1
    )
    target_distances = torch.norm(
        target_candidates[:, :, :, None, 1, :] - target_candidates[:, :, None, :, 1, :], dim=-1
    )
    distance_error = torch.sum(torch.abs(target_distances - predicted_distances), dim=(-2, -1))
    batch_indices = torch.arange(distance_error.shape[0], device=distance_error.device)
    candidate_indices = distance_error.argmin(dim=1)
    return target_candidates[batch_indices, candidate_indices], target_masks[batch_indices, candidate_indices]


def torsion_angle_loss(predicted_torsions, target_torsions, alternate_torsions, torsion_mask, planar_mask, eps=1e-8):
    r"""Normalized cosine/sine torsion target loss."""
    num_predictions = predicted_torsions.shape[0]
    torsion_norm = torch.sqrt(torch.sum(torch.square(predicted_torsions), dim=-1) + eps)
    unit_torsions = predicted_torsions / (torsion_norm[..., None])
    torsion_error = torch.min(
        torch.sum(torch.square(unit_torsions - target_torsions[None]), dim=-1),
        torch.sum(torch.square(unit_torsions - alternate_torsions[None]), dim=-1),
    )
    torsion_loss = torch.sum(torsion_error * torsion_mask[None]) / (torch.sum(torsion_mask) * num_predictions + eps)
    norm_loss = torch.sum(torch.abs(torsion_norm - 1.0) * torsion_mask[None]) / (
        torch.sum(torsion_mask) * num_predictions + eps
    )
    planar_loss = torch.sum(torch.abs(predicted_torsions[..., 0]) * planar_mask[None]) / (
        torch.sum(planar_mask) * num_predictions + eps
    )
    return torsion_loss + 0.02 * norm_loss + 0.02 * planar_loss


def fape_loss(
    predicted_rotations,
    predicted_translations,
    predicted_coordinates,
    target_rotations,
    target_translations,
    target_coordinates,
    length_scale=10.0,
    distance_clamp=10.0,
    eps=1e-4,
):
    r"""Single-frame generalized FAPE."""
    predicted_local = torch.einsum(
        "rji,rsj->rsi", predicted_rotations, predicted_coordinates[None, ...] - predicted_translations[:, None, ...]
    )
    target_local = torch.einsum(
        "rji,rsj->rsi", target_rotations, target_coordinates[None, ...] - target_translations[:, None, ...]
    )
    distance_error = torch.sqrt(torch.sum(torch.square(predicted_local - target_local), dim=-1) + eps)
    return (1.0 / length_scale) * (torch.clamp(distance_error, max=distance_clamp)).mean()


def general_fape_loss(
    predicted_coordinates,
    target_coordinates,
    atom_mask,
    frame_indices,
    frame_mask,
    length_scale=10.0,
    distance_clamp=10.0,
    eps=1e-4,
):
    r"""Generalized FAPE over arbitrary atom sets and residue frames."""
    num_predictions = predicted_coordinates.shape[0]
    predicted_first = torch.gather(predicted_coordinates, 2, frame_indices[..., 0:1].repeat(num_predictions, 1, 1, 3))
    predicted_origin = torch.gather(predicted_coordinates, 2, frame_indices[..., 1:2].repeat(num_predictions, 1, 1, 3))
    predicted_third = torch.gather(predicted_coordinates, 2, frame_indices[..., 2:3].repeat(num_predictions, 1, 1, 3))
    predicted_rotations, _predicted_translations = rigid_from_3_points(
        predicted_first, predicted_origin, predicted_third
    )
    target_first = torch.gather(target_coordinates, 2, frame_indices[..., 0:1].repeat(1, 1, 1, 3))
    target_origin = torch.gather(target_coordinates, 2, frame_indices[..., 1:2].repeat(1, 1, 1, 3))
    target_third = torch.gather(target_coordinates, 2, frame_indices[..., 2:3].repeat(1, 1, 1, 3))
    target_rotations, _target_translations = rigid_from_3_points(target_first, target_origin, target_third)
    predicted_local = torch.einsum(
        "brji,brsj->brsi",
        predicted_rotations[:, frame_mask[0]],
        predicted_coordinates[:, atom_mask[0]][:, None, ...] - predicted_origin[:, frame_mask[0]][:, :, None, ...],
    )
    target_local = torch.einsum(
        "rji,rsj->rsi",
        target_rotations[frame_mask],
        target_coordinates[atom_mask][None, ...] - target_origin[frame_mask][:, None, ...],
    )
    distance_error = torch.sqrt(torch.sum(torch.square(predicted_local - target_local[None, ...]), dim=-1) + eps)
    return (1.0 / length_scale) * (torch.clamp(distance_error, max=distance_clamp)).mean(dim=(1, 2))


def angle(a, b, c, eps=1e-6):
    r"""Cosine and sine of the angle between ``a - b`` and ``c - b``."""
    batch_size, num_residues = a.shape[:2]
    u1 = a - b
    u2 = c - b
    u1 = u1 / (torch.norm(u1, dim=-1, keepdim=True) + eps)
    u2 = u2 / (torch.norm(u2, dim=-1, keepdim=True) + eps)
    u1 = u1.reshape(batch_size * num_residues, 3)
    u2 = u2.reshape(batch_size * num_residues, 3)
    sin_theta = torch.norm(torch.cross(u1, u2, dim=1), dim=1, keepdim=True).reshape(batch_size, num_residues, 1)
    cos_theta = torch.matmul(u1[:, None, :], u2[:, :, None]).reshape(batch_size, num_residues, 1)
    return torch.cat([cos_theta, sin_theta], dim=-1)


def length(a, b):
    r"""Euclidean distance between paired points."""
    return torch.norm(a - b, dim=-1)


def torsion(a, b, c, d, eps=1e-6):
    r"""Cosine and sine of the dihedral angle between four point sets."""
    u1 = b - a
    u1 = u1 / (torch.norm(u1, dim=-1, keepdim=True) + eps)
    u2 = c - b
    u2 = u2 / (torch.norm(u2, dim=-1, keepdim=True) + eps)
    u3 = d - c
    u3 = u3 / (torch.norm(u3, dim=-1, keepdim=True) + eps)
    t1 = torch.cross(u1, u2, dim=-1)
    t2 = torch.cross(u2, u3, dim=-1)
    t1_norm = torch.norm(t1, dim=-1, keepdim=True)
    t2_norm = torch.norm(t2, dim=-1, keepdim=True)
    cos_angle = torch.matmul(t1[:, :, None, :], t2[:, :, :, None])[:, :, 0]
    sin_angle = torch.norm(u2, dim=-1, keepdim=True) * (torch.matmul(u1[:, :, None, :], t2[:, :, :, None])[:, :, 0])
    return torch.cat([cos_angle, sin_angle], dim=-1) / (t1_norm * t2_norm + eps)


def backbone_bond_geometry_loss(
    sequence_tokens,
    residue_index,
    predicted_coordinates,
    ideal_cn_length=1.329,
    ideal_ca_c_n_cosine=-0.4415,
    ideal_c_n_ca_cosine=-0.5255,
    ideal_op_length=1.607,
    ideal_o_p_o_cosine=-0.3106,
    ideal_c_o_p_cosine=-0.4970,
    length_tolerance=0.02,
    cosine_tolerance=0.05,
    eps=1e-6,
    *,
    token_offsets=None,
):
    r"""Backbone bond-length and bond-angle restraint for proteins and nucleic acids.

    With packed token offsets, adjacent pairs and reduction denominators are
    local to each sample. The result sums the independent sample losses.
    """

    left, right = predicted_coordinates[:, :-1], predicted_coordinates[:, 1:]
    bonded = (residue_index[:, 1:] - residue_index[:, :-1]) == 1
    is_nucleic = is_nucleic_token(sequence_tokens)[..., :-1]
    if token_offsets is not None:
        # Packed samples have independent neighbors and normalization domains.
        token_offsets = token_offsets.to(device=predicted_coordinates.device, dtype=torch.long)
        owners = torch.repeat_interleave(token_offsets.diff(), output_size=predicted_coordinates.shape[1])
        adjacent = torch.where(owners[:-1] == owners[1:])[0]
        groups = owners[adjacent]
        left, right = left[:, adjacent], right[:, adjacent]
        bonded, is_nucleic = bonded[:, adjacent], is_nucleic[..., adjacent]
    protein = bonded & ~is_nucleic
    nucleic = bonded & is_nucleic

    def mean(values, mask):
        if token_offsets is None:
            return (mask * values).sum() / (mask.sum() + eps)
        count = token_offsets.shape[0] - 1
        counts = groups.new_zeros(count).index_add(0, groups, mask.long().sum(dim=0))
        dtype = torch.promote_types(values.dtype, torch.float32)
        sums = values.new_zeros(count, dtype=dtype).index_add(0, groups, (mask * values).to(dtype).sum(dim=0))
        return (sums.to(values.dtype) / (counts + eps)).sum()

    cn_length = length(left[:, :, 2], right[:, :, 0])
    cn_loss = torch.clamp(torch.abs(cn_length - ideal_cn_length) - length_tolerance, min=0.0)
    cn_loss = mean(cn_loss, protein)
    op_length = length(left[:, :, 8], right[:, :, 1])
    op_loss = torch.clamp(torch.abs(op_length - ideal_op_length) - length_tolerance, min=0.0)
    op_loss = mean(op_loss, nucleic)
    length_loss = cn_loss + op_loss
    ca_c_n_cosine = _angle_cosine(left[:, :, 1], left[:, :, 2], right[:, :, 0], eps)
    c_n_ca_cosine = _angle_cosine(left[:, :, 2], right[:, :, 0], right[:, :, 1], eps)
    ca_c_n_loss = torch.clamp(torch.abs(ca_c_n_cosine - ideal_ca_c_n_cosine) - cosine_tolerance, min=0.0)
    ca_c_n_loss = mean(ca_c_n_loss, protein)
    c_n_ca_loss = torch.clamp(torch.abs(c_n_ca_cosine - ideal_c_n_ca_cosine) - cosine_tolerance, min=0.0)
    c_n_ca_loss = mean(c_n_ca_loss, protein)
    o1_p_o_cosine = _angle_cosine(left[:, :, 8], right[:, :, 1], right[:, :, 0], eps)
    o2_p_o_cosine = _angle_cosine(left[:, :, 8], right[:, :, 1], right[:, :, 2], eps)
    c_o_p_cosine = _angle_cosine(left[:, :, 7], left[:, :, 8], right[:, :, 1], eps)
    o1_p_o_loss = torch.clamp(torch.abs(o1_p_o_cosine - ideal_o_p_o_cosine) - cosine_tolerance, min=0.0)
    o1_p_o_loss = mean(o1_p_o_loss, nucleic)
    o2_p_o_loss = torch.clamp(torch.abs(o2_p_o_cosine - ideal_o_p_o_cosine) - cosine_tolerance, min=0.0)
    o2_p_o_loss = mean(o2_p_o_loss, nucleic)
    c_o_p_loss = torch.clamp(torch.abs(c_o_p_cosine - ideal_c_o_p_cosine) - cosine_tolerance, min=0.0)
    c_o_p_loss = mean(c_o_p_loss, nucleic)
    angle_loss = ca_c_n_loss + c_n_ca_loss + o1_p_o_loss + o2_p_o_loss + c_o_p_loss
    return length_loss + angle_loss


def lennard_jones_energy(
    sequence_tokens,
    coordinates,
    all_atom_mask,
    lj_parameters,
    lj_correction_parameters,
    num_bonds,
    linear_fraction=0.85,
    hydrogen_bond_distance=3.0,
    hydroxyl_donor_distance=2.6,
    hydrogen_acceptor_distance=1.75,
    *,
    eps=1e-8,
    training=True,
):
    r"""Rosetta-like attractive/repulsive Lennard-Jones energy."""
    chemistry_rows = chemistry_row_ids(sequence_tokens, ChemistryProfile.NUCLEIC_ACID)
    return _LennardJonesLoss.apply(
        coordinates,
        chemistry_rows,
        all_atom_mask,
        lj_parameters,
        lj_correction_parameters,
        num_bonds,
        linear_fraction,
        hydrogen_bond_distance,
        hydroxyl_donor_distance,
        hydrogen_acceptor_distance,
        eps,
        training,
    )


def hydrogen_bond_energy(
    sequence_tokens,
    coordinates,
    all_atom_mask,
    hydrogen_bond_types,
    hydrogen_bond_base_atoms,
    hydrogen_bond_polynomials,
    hb_sp2_range_span=1.6,
    hb_sp2_bah180_rise=0.75,
    hb_sp2_outer_width=0.357,
    hb_sp3_softmax_fade=2.5,
    *,
    eps=1e-8,
):
    r"""Hydrogen-bond energy from donor/acceptor geometry and angular polynomials."""
    chemistry_rows = chemistry_row_ids(sequence_tokens, ChemistryProfile.NUCLEIC_ACID)

    def evaluate_polynomial(values, input_range, output_range, coefficients):
        result = coefficients[..., 0]
        for i in range(1, 10):
            result = result * values + coefficients[..., i]
        below_minimum = values < input_range[..., 0]
        result[below_minimum] = output_range[below_minimum][..., 0]
        above_maximum = values > input_range[..., 1]
        result[above_maximum] = output_range[above_maximum][..., 1]
        return result

    bond_types = hydrogen_bond_types[chemistry_rows]
    base_atoms = hydrogen_bond_base_atoms[chemistry_rows]
    hydrogen_residue, hydrogen_atom = (bond_types[..., 0] >= 0).nonzero(as_tuple=True)
    acceptor_residue, acceptor_atom = (bond_types[..., 1] >= 0).nonzero(as_tuple=True)
    hydrogen = coordinates[hydrogen_residue, hydrogen_atom][:, None, :]
    acceptor = coordinates[acceptor_residue, acceptor_atom][None, :, :]
    base = coordinates[acceptor_residue, base_atoms[acceptor_residue, acceptor_atom, 0]][None, :, :]
    second_base = coordinates[acceptor_residue, base_atoms[acceptor_residue, acceptor_atom, 1]][None, :, :]
    hybridization = bond_types[acceptor_residue, acceptor_atom, 2]
    polynomials = hydrogen_bond_polynomials[
        bond_types[hydrogen_residue, hydrogen_atom, 0][:, None], bond_types[acceptor_residue, acceptor_atom, 1][None, :]
    ]
    acceptor_distance = torch.sqrt(torch.sum(torch.square(hydrogen - acceptor), dim=-1) + eps)
    base_angle = torch.acos(_angle_cosine(base, acceptor, hydrogen, eps))
    energies = polynomials[..., 0, 0] * evaluate_polynomial(
        acceptor_distance, polynomials[..., 0, 1:3], polynomials[..., 0, 3:5], polynomials[..., 0, 5:]
    )
    energies += polynomials[..., 1, 0] * evaluate_polynomial(
        base_angle, polynomials[..., 1, 1:3], polynomials[..., 1, 3:5], polynomials[..., 1, 5:]
    )
    base_midpoint = 0.5 * (second_base[:, hybridization == HbHybType.RING] + base[:, hybridization == HbHybType.RING])
    base_cosine = _angle_cosine(base_midpoint, acceptor[:, hybridization == HbHybType.RING], hydrogen, eps)
    energies[:, hybridization == HbHybType.RING] += polynomials[
        :, hybridization == HbHybType.RING, 2, 0
    ] * evaluate_polynomial(
        base_cosine,
        polynomials[:, hybridization == HbHybType.RING, 2, 1:3],
        polynomials[:, hybridization == HbHybType.RING, 2, 3:5],
        polynomials[:, hybridization == HbHybType.RING, 2, 5:],
    )
    first_cosine = _angle_cosine(
        base[:, hybridization == HbHybType.SP3], acceptor[:, hybridization == HbHybType.SP3], hydrogen, eps
    )
    second_cosine = _angle_cosine(
        second_base[:, hybridization == HbHybType.SP3], acceptor[:, hybridization == HbHybType.SP3], hydrogen, eps
    )
    first_energy = polynomials[:, hybridization == HbHybType.SP3, 2, 0] * evaluate_polynomial(
        first_cosine,
        polynomials[:, hybridization == HbHybType.SP3, 2, 1:3],
        polynomials[:, hybridization == HbHybType.SP3, 2, 3:5],
        polynomials[:, hybridization == HbHybType.SP3, 2, 5:],
    )
    second_energy = polynomials[:, hybridization == HbHybType.SP3, 2, 0] * evaluate_polynomial(
        second_cosine,
        polynomials[:, hybridization == HbHybType.SP3, 2, 1:3],
        polynomials[:, hybridization == HbHybType.SP3, 2, 3:5],
        polynomials[:, hybridization == HbHybType.SP3, 2, 5:],
    )
    energies[:, hybridization == HbHybType.SP3] += (
        torch.log(torch.exp(first_energy * hb_sp3_softmax_fade) + torch.exp(second_energy * hb_sp3_softmax_fade))
        / hb_sp3_softmax_fade
    )
    base_cosine = _angle_cosine(
        base[:, hybridization == HbHybType.SP2], acceptor[:, hybridization == HbHybType.SP2], hydrogen, eps
    )
    energies[:, hybridization == HbHybType.SP2] += polynomials[
        :, hybridization == HbHybType.SP2, 2, 0
    ] * evaluate_polynomial(
        base_cosine,
        polynomials[:, hybridization == HbHybType.SP2, 2, 1:3],
        polynomials[:, hybridization == HbHybType.SP2, 2, 3:5],
        polynomials[:, hybridization == HbHybType.SP2, 2, 5:],
    )
    sp2_angle = torch.acos(base_cosine)
    sp2_dihedral = stabilized_dihedral_angle(
        second_base[:, hybridization == HbHybType.SP2],
        base[:, hybridization == HbHybType.SP2],
        acceptor[:, hybridization == HbHybType.SP2],
        hydrogen,
    )
    rise, span, width = hb_sp2_bah180_rise, hb_sp2_range_span, hb_sp2_outer_width
    dihedral_energy = torch.full_like(sp2_dihedral, span - 0.5)
    inner_mask = sp2_angle > math.pi * 2.0 / 3.0
    dihedral_weight = 0.5 * (torch.cos(2 * sp2_dihedral) + 1)
    planar_energy = rise / 2 * torch.cos(3 * (math.pi - sp2_angle[inner_mask])) + rise / 2 - 0.5
    dihedral_energy[inner_mask] = (
        dihedral_weight[inner_mask] * planar_energy + (1 - dihedral_weight[inner_mask]) * rise - 0.5
    )
    outer_mask = sp2_angle > math.pi * (2.0 / 3.0 - width)
    outer_mask *= ~inner_mask
    outer_rise = torch.cos(math.pi - (math.pi * 2 / 3 - sp2_angle[outer_mask]) / width)
    planar_energy = span / 2 * outer_rise + span / 2 - 0.5
    orthogonal_energy = (span - rise) / 2 * outer_rise + (span - rise) / 2 + rise - 0.5
    dihedral_energy[outer_mask] = (
        dihedral_weight[outer_mask] * planar_energy + (1 - dihedral_weight[outer_mask]) * orthogonal_energy - 0.5
    )
    energies[:, hybridization == HbHybType.SP2] += (
        polynomials[:, hybridization == HbHybType.SP2, 2, 0] * dihedral_energy
    )
    smoothing_mask = torch.logical_and(energies > -0.1, energies < 0.1)
    energies[smoothing_mask] = -0.025 + 0.5 * energies[smoothing_mask] - 2.5 * torch.square(energies[smoothing_mask])
    energies[energies > 0.1] = 0.0
    return torch.sum(energies) / torch.sum(all_atom_mask[chemistry_rows])


@torch.inference_mode(False)
@torch.no_grad()
def backbone_bond_geometry_gradient(
    sequence_tokens,
    residue_index,
    backbone_coordinates,
    torsions,
    build_all_atom,
    ideal_cn_length=1.329,
    ideal_ca_c_n_cosine=-0.4415,
    ideal_c_n_ca_cosine=-0.5255,
    ideal_op_length=1.607,
    ideal_o_p_o_cosine=-0.3106,
    ideal_c_o_p_cosine=-0.4970,
    length_tolerance=0.02,
    cosine_tolerance=0.05,
    eps=1e-8,
    *,
    token_offsets=None,
):
    r"""Gradients of the backbone bond-geometry restraint with respect to frames/torsions."""

    def loss(frames, angles):
        _, atom_coordinates = build_all_atom(sequence_tokens, frames, angles)
        return backbone_bond_geometry_loss(
            sequence_tokens,
            residue_index,
            atom_coordinates,
            ideal_cn_length,
            ideal_ca_c_n_cosine,
            ideal_c_n_ca_cosine,
            ideal_op_length,
            ideal_o_p_o_cosine,
            ideal_c_o_p_cosine,
            length_tolerance,
            cosine_tolerance,
            eps,
            token_offsets=token_offsets,
        )

    if not torch.compiler.is_compiling():
        if sequence_tokens.is_inference():
            sequence_tokens = sequence_tokens.clone()
        if residue_index.is_inference():
            residue_index = residue_index.clone()
        if token_offsets is not None and token_offsets.is_inference():
            token_offsets = token_offsets.clone()
    return torch.func.grad(loss, argnums=(0, 1))(backbone_coordinates.detach().clone(), torsions.detach().clone())


@torch.inference_mode(False)
@torch.no_grad()
def lennard_jones_gradient(
    sequence_tokens,
    backbone_coordinates,
    torsions,
    build_all_atom,
    all_atom_mask,
    lj_parameters,
    lj_correction_parameters,
    num_bonds,
    linear_fraction=0.85,
    hydrogen_bond_distance=3.0,
    hydroxyl_donor_distance=2.6,
    hydrogen_acceptor_distance=1.75,
    *,
    eps=1e-8,
    training=True,
    token_offsets=None,
    pair_count=None,
):
    r"""Gradients of the Lennard-Jones energy with respect to frames and torsions.

    For packed tokens, each offset span has its own pair domain and atom
    count. Pass the total number of cells in the packed square matrices as
    ``pair_count`` when known to avoid computing the size from tensor data.
    """

    def positions(frames, angles):
        return build_all_atom(sequence_tokens, frames, angles)[1][0]

    if not torch.compiler.is_compiling():
        if sequence_tokens.is_inference():
            sequence_tokens = sequence_tokens.clone()
        if token_offsets is not None and token_offsets.is_inference():
            token_offsets = token_offsets.clone()
    atoms, pullback = torch.func.vjp(positions, backbone_coordinates.detach().clone(), torsions.detach().clone())
    chemistry_rows = chemistry_row_ids(sequence_tokens[0], ChemistryProfile.NUCLEIC_ACID)
    _, gradient = _LennardJonesLoss.evaluate(
        atoms,
        chemistry_rows,
        all_atom_mask,
        lj_parameters,
        lj_correction_parameters,
        num_bonds,
        linear_fraction,
        hydrogen_bond_distance,
        hydroxyl_donor_distance,
        hydrogen_acceptor_distance,
        eps,
        training,
        token_offsets=token_offsets,
        pair_count=pair_count,
    )
    return pullback(gradient.to(atoms.dtype))


@torch.enable_grad()
def hydrogen_bond_gradient(
    sequence_tokens,
    backbone_coordinates,
    torsions,
    build_all_atom,
    all_atom_mask,
    hydrogen_bond_types,
    hydrogen_bond_base_atoms,
    hydrogen_bond_polynomials,
    hb_sp2_range_span=1.6,
    hb_sp2_bah180_rise=0.75,
    hb_sp2_outer_width=0.357,
    hb_sp3_softmax_fade=2.5,
    *,
    eps=1e-8,
):
    r"""Gradients of the hydrogen-bond energy with respect to frames/torsions."""
    backbone_coordinates = backbone_coordinates.detach().requires_grad_(True)
    torsions = torsions.detach().requires_grad_(True)
    _, atom_coordinates = build_all_atom(sequence_tokens, backbone_coordinates, torsions)
    energy = hydrogen_bond_energy(
        sequence_tokens[0],
        atom_coordinates[0],
        all_atom_mask,
        hydrogen_bond_types,
        hydrogen_bond_base_atoms,
        hydrogen_bond_polynomials,
        hb_sp2_range_span,
        hb_sp2_bah180_rise,
        hb_sp2_outer_width,
        hb_sp3_softmax_fade,
        eps=eps,
    )
    return torch.autograd.grad(energy, (backbone_coordinates, torsions))


def lddt(
    predicted_ca,
    target_ca,
    coordinate_mask,
    pair_mask,
    same_chain,
    is_negative=False,
    interface_only=False,
    eps=1e-6,
):
    r"""Compute coordinate-based lDDT over backbone CA positions."""
    num_predictions, batch_size, num_residues = predicted_ca.shape[:3]
    predicted_ca = predicted_ca.contiguous()
    target_ca = target_ca.contiguous()
    predicted_distances = pairwise_distance(predicted_ca)
    target_distances = pairwise_distance(target_ca).unsqueeze(0)
    scoring_mask = torch.logical_and(target_distances > 0.0, target_distances < 15.0)
    scoring_mask *= pair_mask[None]
    if is_negative:
        scoring_mask *= same_chain.bool()[None]
    elif interface_only:
        scoring_mask *= ~same_chain.bool()[None]
    coordinate_mask = coordinate_mask * (scoring_mask[0].sum(dim=-1) != 0)
    distance_error = torch.abs(predicted_distances - target_distances)
    dtype = torch.promote_types(predicted_ca.dtype, target_ca.dtype)
    scores = torch.zeros((num_predictions, batch_size, num_residues), device=predicted_ca.device, dtype=dtype)
    for cutoff in [0.5, 1.0, 2.0, 4.0]:
        scores += (
            0.25
            * torch.sum((distance_error <= cutoff) * scoring_mask, dim=-1)
            / (torch.sum(scoring_mask, dim=-1) + eps)
        )
    scores = coordinate_mask * scores
    scores = scores.sum(dim=(1, 2)) / (coordinate_mask.sum() + eps)
    return scores


def allatom_lddt(predicted_coordinates, target_coordinates, residue_index, atom_mask, eps=1e-6):
    r"""Compute all-atom lDDT between predicted and reference coordinate sets."""
    distance_error, atom_pair_mask = _allatom_lddt_pairs(
        predicted_coordinates, target_coordinates, residue_index, atom_mask, eps
    )
    scores = torch.zeros(
        predicted_coordinates.shape[:-1], device=predicted_coordinates.device, dtype=atom_pair_mask.dtype
    )
    for cutoff in (0.5, 1.0, 2.0, 4.0):
        scores += (
            0.25
            * torch.sum((distance_error <= cutoff) * atom_pair_mask, dim=(2, 4))
            / (torch.sum(atom_pair_mask, dim=(2, 4)) + 1e-8)
        )
    return (scores * atom_mask).sum(dim=(1, 2)) / (atom_mask.sum() + eps)


def allatom_lddt_loss(
    predicted_coordinates,
    target_coordinates,
    lddt_logits,
    residue_index,
    atom_mask,
    *,
    same_chain,
    is_negative=False,
    eps=1e-6,
    backend: str = "auto",
):
    r"""Cross-entropy loss and all-atom lDDT metrics for predicted lDDT bins."""
    num_predictions, num_residues, num_atom_slots = predicted_coordinates.shape[:3]
    distance_error, atom_pair_mask = _allatom_lddt_pairs(
        predicted_coordinates, target_coordinates, residue_index, atom_mask, eps
    )
    if is_negative:
        atom_pair_mask *= same_chain.bool()[:, :, :, None, None]
    scores = torch.zeros(
        (num_predictions, num_residues, num_atom_slots),
        device=predicted_coordinates.device,
        dtype=atom_pair_mask.dtype,
    )
    for cutoff in (0.5, 1.0, 2.0, 4.0):
        scores += (
            0.25
            * torch.sum((distance_error <= cutoff) * atom_pair_mask, dim=(2, 4))
            / (torch.sum(atom_pair_mask, dim=(2, 4)) + eps)
        )
    residue_scores = torch.clamp((scores[-1] * atom_mask[0]).sum(-1) / (atom_mask.sum(-1) + eps), min=0.0, max=1.0)
    num_lddt_bins = lddt_logits.shape[1]
    bin_step = 1.0 / num_lddt_bins
    lddt_bins = torch.linspace(bin_step, 1.0, num_lddt_bins, dtype=lddt_logits.dtype, device=lddt_logits.device)
    lddt_labels = torch.bucketize(residue_scores[None, ...], lddt_bins).long()
    lddt_loss = cross_entropy(lddt_logits.movedim(1, -1), lddt_labels[-1], backend=backend)
    residue_mask = atom_mask.any(dim=-1)
    lddt_loss = (lddt_loss * residue_mask).sum() / (residue_mask.sum() + eps)
    atom_mask = atom_mask * (atom_pair_mask.sum(dim=(1, 3)) != 0)
    scores = (scores * atom_mask).sum(dim=(1, 2)) / (atom_mask.sum() + eps)
    return lddt_loss, scores


def _allatom_lddt_pairs(
    predicted_coordinates: Tensor, target_coordinates: Tensor, residue_index: Tensor, atom_mask: Tensor, eps: float
) -> tuple[Tensor, Tensor]:
    predicted_distances = torch.square(
        predicted_coordinates[:, :, None, :, None, :] - predicted_coordinates[:, None, :, None, :, :]
    )
    predicted_distances = torch.sqrt(predicted_distances.sum(dim=-1) + eps)
    target_distances = torch.square(
        target_coordinates[None, :, None, :, None, :] - target_coordinates[None, None, :, None, :, :]
    )
    target_distances = torch.sqrt(target_distances.sum(dim=-1) + eps)
    dtype = torch.promote_types(predicted_coordinates.dtype, target_coordinates.dtype)
    atom_pair_mask = torch.logical_and(target_distances > 0, target_distances < 15).to(dtype=dtype)
    atom_pair_mask *= (atom_mask[:, :, None, :, None] * atom_mask[:, None, :, None, :]).to(dtype=dtype)
    atom_pair_mask *= (residue_index[:, :, None, None, None] != residue_index[:, None, :, None, None]).to(dtype=dtype)
    return torch.abs(predicted_distances - target_distances + eps), atom_pair_mask


def _angle_cosine(a: Tensor, b: Tensor, c: Tensor, eps: float) -> Tensor:
    ba = a - b
    bc = c - b
    ba_norm = torch.sqrt(torch.sum(torch.square(ba), dim=-1) + eps)
    bc_norm = torch.sqrt(torch.sum(torch.square(bc), dim=-1) + eps)
    return torch.clamp(torch.sum(ba * bc, dim=-1) / (ba_norm * bc_norm), -0.999, 0.999)


class _LennardJonesLoss(torch.autograd.Function):
    r"""Straight-through single-structure potential using canonical sequence-token chemistry."""

    @staticmethod
    def forward(ctx, *args):
        energy, coordinate_gradient = _LennardJonesLoss.evaluate(*args)
        ctx.save_for_backward(coordinate_gradient)
        return energy

    @staticmethod
    def evaluate(
        coordinates,
        chemistry_rows,
        all_atom_mask,
        lj_parameters,
        lj_correction_parameters,
        num_bonds,
        linear_fraction,
        hydrogen_bond_distance,
        hydroxyl_donor_distance,
        hydrogen_acceptor_distance,
        eps,
        training,
        *,
        token_offsets=None,
        pair_count=None,
    ):
        num_residues, num_atom_slots = coordinates.shape[:2]
        if token_offsets is None:
            residue_pairs = torch.triu_indices(num_residues, num_residues, 0, device=coordinates.device)
            num_atoms = all_atom_mask[chemistry_rows].sum()
        else:
            # Row i of each local upper triangle spans i through the sample end.
            # The diagonal is counted once, so its packed size is (sum L² + sum L)/2.
            token_offsets = token_offsets.to(device=coordinates.device, dtype=torch.long)
            batch = torch.repeat_interleave(token_offsets.diff(), output_size=num_residues)
            residues = torch.arange(num_residues, device=coordinates.device)
            widths = token_offsets[batch + 1] - residues
            pairs = None if pair_count is None else (pair_count + num_residues) // 2
            left = residues.repeat_interleave(widths, output_size=pairs)
            starts = widths.cumsum(0) - widths
            right = torch.arange(left.numel(), device=coordinates.device) - starts[left] + left
            residue_pairs = torch.stack((left, right))
            num_atoms = token_offsets.new_zeros(token_offsets.shape[0] - 1)
            num_atoms.index_add_(0, batch, all_atom_mask[chemistry_rows].sum(-1).long())
        chunk_size = max(residue_pairs.shape[1], 1) if training else 65536
        dtype = torch.promote_types(coordinates.dtype, lj_parameters.dtype)
        energy = coordinates.new_zeros((), dtype=dtype)
        coordinate_gradient = coordinates.new_zeros(coordinates.shape, dtype=dtype)
        for start in range(0, residue_pairs.shape[1], chunk_size):
            left, right = residue_pairs[:, start : start + chunk_size]
            pair_index, atom_i, atom_j = _atom_pairs(
                left, right, chemistry_rows[left], chemistry_rows[right], all_atom_mask, num_bonds
            )
            residue_i, residue_j = left[pair_index], right[pair_index]
            deltas = coordinates[residue_i, atom_i] - coordinates[residue_j, atom_j]
            sigma, epsilon = _lennard_jones_parameters(
                chemistry_rows[residue_i],
                chemistry_rows[residue_j],
                atom_i,
                atom_j,
                lj_parameters,
                lj_correction_parameters,
                hydrogen_bond_distance,
                hydroxyl_donor_distance,
                hydrogen_acceptor_distance,
                eps,
            )
            distance = torch.sqrt(torch.sum(torch.square(deltas), dim=-1) + eps)
            pair_energy, radial_gradient_over_distance = _lennard_jones_pair(distance, sigma, epsilon, linear_fraction)
            if token_offsets is None:
                energy += pair_energy.sum() / num_atoms
                normalizer = num_atoms
            else:
                counts = num_atoms[batch[residue_i]]
                energy += (pair_energy / counts).sum()
                normalizer = counts[:, None]
            pair_gradient = (radial_gradient_over_distance[:, None] * deltas) / normalizer
            coordinate_gradient.view(-1, 3).index_add_(0, residue_i * num_atom_slots + atom_i, pair_gradient)
            coordinate_gradient.view(-1, 3).index_add_(0, residue_j * num_atom_slots + atom_j, pair_gradient, alpha=-1)
        return energy, coordinate_gradient

    @staticmethod
    def backward(ctx, grad_output):
        (coordinate_gradient,) = ctx.saved_tensors
        return (grad_output * coordinate_gradient,) + (None,) * 11
