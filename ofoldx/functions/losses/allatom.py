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

r"""Lennard-Jones and chirality refinement terms for all-atom models."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor

from ..geometry import stabilized_dihedral_angle


def lennard_jones_energy(
    chemistry_rows: Tensor,
    coordinates: Tensor,
    all_atom_mask: Tensor,
    bond_features: Tensor,
    distance_matrix: Tensor,
    lj_parameters: Tensor,
    lj_correction_parameters: Tensor,
    num_bonds: Tensor,
    linear_fraction: float = 0.75,
    hydrogen_bond_distance: float = 3.0,
    hydroxyl_donor_distance: float = 2.6,
    hydrogen_acceptor_distance: float = 1.75,
    *,
    eps: float = 1e-8,
    normalize_by_clashes: bool = False,
    include_hydrogens: bool = True,
    normalize_by_atoms_twice: bool = False,
) -> Tensor:
    r"""Evaluate the Rosetta-style Lennard-Jones potential.

    Each coordinate batch item has its own energy and normalization. Chemistry rows may be
    shared ``[N]`` or per example ``[B, N]``. Bond and distance matrices may have a singleton batch axis.

    Defaults preserve the shared all-atom convention (``include_hydrogens=True`` and
    ``normalize_by_clashes=False``).  Pass ``include_hydrogens=False`` and
    ``normalize_by_clashes=True`` for the protein-only harmonic-clash convention.
    """
    return _LennardJonesLoss.apply(
        coordinates,
        chemistry_rows,
        all_atom_mask,
        bond_features,
        distance_matrix,
        lj_parameters,
        lj_correction_parameters,
        num_bonds,
        linear_fraction,
        hydrogen_bond_distance,
        hydroxyl_donor_distance,
        hydrogen_acceptor_distance,
        eps,
        normalize_by_clashes,
        include_hydrogens,
        normalize_by_atoms_twice,
    )


def chiral_loss(coordinates: Tensor, chiral_constraints: Tensor) -> Tensor:
    r"""Mean squared angle error for coordinates ``[B, R, A, 3]`` and constraints ``[B, C, 5]`` or ``[C, 5]``."""
    if chiral_constraints.shape[-2] == 0:
        return coordinates[..., :0].sum()
    batch_indices = torch.arange(coordinates.shape[0], device=coordinates.device)[:, None, None]
    chiral_coordinates = coordinates[batch_indices, chiral_constraints[..., :-1].long(), 1]
    predicted_dihedrals = stabilized_dihedral_angle(
        chiral_coordinates[..., 0, :],
        chiral_coordinates[..., 1, :],
        chiral_coordinates[..., 2, :],
        chiral_coordinates[..., 3, :],
    )
    return torch.square(predicted_dihedrals - chiral_constraints[..., -1]).mean()


@torch.enable_grad()
def lennard_jones_gradient(
    chemistry_rows: Tensor,
    backbone_coordinates: Tensor,
    torsions: Tensor,
    build_all_atom: Callable[..., tuple[Tensor, Tensor]],
    bond_features: Tensor,
    distance_matrix: Tensor,
    all_atom_mask: Tensor,
    lj_parameters: Tensor,
    lj_correction_parameters: Tensor,
    num_bonds: Tensor,
    linear_fraction: float = 0.85,
    hydrogen_bond_distance: float = 3.0,
    hydroxyl_donor_distance: float = 2.6,
    hydrogen_acceptor_distance: float = 1.75,
    *,
    eps: float = 1e-8,
    normalize_gradients: bool = False,
) -> tuple[Tensor, Tensor]:
    r"""Differentiate the Lennard-Jones energy with respect to backbone coordinates and torsions.

    Each sample uses its own chemistry rows and atom count. Setting ``normalize_gradients``
    divides by the atom count a second time.
    """
    backbone_coordinates = backbone_coordinates.detach().requires_grad_(True)
    torsions = torsions.detach().requires_grad_(True)
    _, atom_coordinates = build_all_atom(chemistry_rows, backbone_coordinates, torsions)
    energy = lennard_jones_energy(
        chemistry_rows,
        atom_coordinates[..., :3],
        all_atom_mask,
        bond_features,
        distance_matrix,
        lj_parameters,
        lj_correction_parameters,
        num_bonds,
        linear_fraction,
        hydrogen_bond_distance,
        hydroxyl_donor_distance,
        hydrogen_acceptor_distance,
        eps=eps,
        normalize_by_atoms_twice=normalize_gradients,
    )
    backbone_gradient, torsion_gradient = torch.autograd.grad(energy.sum(), (backbone_coordinates, torsions))
    return backbone_gradient, torsion_gradient


@torch.enable_grad()
def chiral_gradient(coordinates: Tensor, chiral_constraints: Tensor) -> Tensor:
    r"""Differentiate the chirality penalty with respect to backbone coordinates."""
    coordinates = coordinates.detach().requires_grad_(True)
    loss = chiral_loss(coordinates, chiral_constraints)
    return torch.autograd.grad(loss, coordinates)[0]


def _atom_pairs(
    residue_i: Tensor,
    residue_j: Tensor,
    row_i: Tensor,
    row_j: Tensor,
    all_atom_mask: Tensor,
    num_bonds: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    r"""Enumerate occupied atom pairs and apply exclusions within and between residues."""
    pair_index, atom_i, atom_j = (all_atom_mask[row_i][:, :, None] & all_atom_mask[row_j][:, None, :]).nonzero(
        as_tuple=True
    )
    residue_i = residue_i[pair_index]
    residue_j = residue_j[pair_index]
    row_i = row_i[pair_index]
    row_j = row_j[pair_index]
    same = residue_i == residue_j
    keep = ~(same & (atom_i < atom_j))
    keep[same] &= num_bonds[row_i[same], atom_i[same], atom_j[same]] >= 4
    adjacent = residue_i + 1 == residue_j
    keep[adjacent] &= (
        num_bonds[row_i[adjacent], atom_i[adjacent], 2] + num_bonds[row_j[adjacent], 0, atom_j[adjacent]] + 1
    ) >= 4
    return pair_index[keep], atom_i[keep], atom_j[keep]


def _lennard_jones_parameters(
    row_i: Tensor,
    row_j: Tensor,
    atom_i: Tensor,
    atom_j: Tensor,
    lj_parameters: Tensor,
    lj_correction_parameters: Tensor,
    hydrogen_bond_distance: float,
    hydroxyl_donor_distance: float,
    hydrogen_acceptor_distance: float,
    eps: float,
) -> tuple[Tensor, Tensor]:
    donor_i, acceptor_i, hydrogen_i, disulfide_i = lj_correction_parameters[row_i, atom_i, :4].bool().unbind(-1)
    donor_j, acceptor_j, hydrogen_j, disulfide_j = lj_correction_parameters[row_j, atom_j, :4].bool().unbind(-1)
    sigma = lj_parameters[row_i, atom_i, 0] + lj_parameters[row_j, atom_j, 0]
    sigma[(donor_i & acceptor_j) | (acceptor_i & donor_j)] = hydrogen_bond_distance
    sigma[donor_i & donor_j & (acceptor_i | acceptor_j)] = hydroxyl_donor_distance
    sigma[(hydrogen_i & acceptor_j) | (acceptor_i & hydrogen_j)] = hydrogen_acceptor_distance
    epsilon = torch.sqrt(lj_parameters[row_i, atom_i, 1] * lj_parameters[row_j, atom_j, 1] + eps)
    epsilon[disulfide_i & disulfide_j] = 0.0
    return sigma, epsilon


def _lennard_jones_pair(
    distance: Tensor, sigma: Tensor, epsilon: Tensor, linear_fraction: float
) -> tuple[Tensor, Tensor]:
    cutoff = linear_fraction * sigma
    linear = distance < cutoff
    effective_distance = torch.where(linear, cutoff, distance)
    ratio = sigma / effective_distance
    ratio2 = ratio * ratio
    ratio6 = ratio2 * ratio2 * ratio2
    ratio12 = ratio6 * ratio6
    energy = epsilon * (ratio12 - 2 * ratio6)
    radial_gradient = epsilon * (-12 * ratio12 / effective_distance + 12 * ratio6 / effective_distance)
    energy = torch.where(linear, energy + radial_gradient * (distance - effective_distance), energy)
    return energy, radial_gradient / distance


class _LennardJonesLoss(torch.autograd.Function):
    r"""Straight-through Lennard-Jones potential with independent coordinate batches."""

    @staticmethod
    def forward(
        ctx,
        coordinates: Tensor,
        chemistry_rows: Tensor,
        all_atom_mask: Tensor,
        bond_features: Tensor,
        distance_matrix: Tensor,
        lj_parameters: Tensor,
        lj_correction_parameters: Tensor,
        num_bonds: Tensor,
        linear_fraction: float,
        hydrogen_bond_distance: float,
        hydroxyl_donor_distance: float,
        hydrogen_acceptor_distance: float,
        eps: float,
        normalize_by_clashes: bool,
        include_hydrogens: bool,
        normalize_by_atoms_twice: bool,
    ) -> Tensor:
        batch_size, num_residues, num_atom_slots = coordinates.shape[:3]
        residue_pairs = torch.triu_indices(num_residues, num_residues, 0, device=coordinates.device)
        chunk_size = max(65536 // max(batch_size, 1), 1)
        dtype = torch.promote_types(coordinates.dtype, lj_parameters.dtype)
        energy = coordinates.new_zeros(batch_size, dtype=dtype)
        coordinate_gradient = coordinates.new_zeros(coordinates.shape, dtype=dtype)
        all_atom_mask = all_atom_mask.bool()
        if not include_hydrogens:
            all_atom_mask = all_atom_mask[:, :14]
        chemistry_rows = chemistry_rows.expand(batch_size, -1)
        bond_features = bond_features.expand(batch_size, -1, -1)
        distance_matrix = distance_matrix.expand(batch_size, -1, -1)
        num_atoms = all_atom_mask[chemistry_rows].sum(dim=(-2, -1)).clamp_min(1)
        if normalize_by_clashes:
            clash_count = torch.zeros_like(num_atoms)

        for start in range(0, residue_pairs.shape[1], chunk_size):
            left, right = residue_pairs[:, start : start + chunk_size]
            ca_distance = torch.linalg.norm(coordinates[:, left, 1] - coordinates[:, right, 1], dim=-1)
            batch, pair = torch.where(ca_distance < 24)
            left, right = left[pair], right[pair]
            row_i, row_j = chemistry_rows[batch, left], chemistry_rows[batch, right]
            pair_index, atom_i, atom_j = _atom_pairs(left, right, row_i, row_j, all_atom_mask, num_bonds)
            if atom_i.numel() == 0:
                continue
            batch = batch[pair_index]
            residue_i, residue_j = left[pair_index], right[pair_index]
            valid = (atom_i != 1) | (atom_j != 1) | (distance_matrix[batch, residue_i, residue_j] >= 4)
            valid &= (atom_i >= 5) | (atom_j >= 5) | (bond_features[batch, residue_i, residue_j] != 6)
            deltas = coordinates[batch, residue_i, atom_i] - coordinates[batch, residue_j, atom_j]
            sigma, epsilon = _lennard_jones_parameters(
                row_i[pair_index],
                row_j[pair_index],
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
            energy.index_add_(0, batch, pair_energy.masked_fill(~valid, 0))
            if normalize_by_clashes:
                clash_count.index_add_(0, batch, ((distance < 0.9 * sigma) & valid).long())
            pair_gradient = (radial_gradient_over_distance[..., None] * deltas).masked_fill(~valid[..., None], 0)
            left_index = (batch * num_residues + residue_i) * num_atom_slots + atom_i
            right_index = (batch * num_residues + residue_j) * num_atom_slots + atom_j
            coordinate_gradient.view(-1, 3).index_add_(0, left_index, pair_gradient)
            coordinate_gradient.view(-1, 3).index_add_(0, right_index, pair_gradient, alpha=-1)

        denominator = clash_count + 1 if normalize_by_clashes else num_atoms
        energy = energy / denominator
        coordinate_gradient = coordinate_gradient / denominator[:, None, None, None]
        if normalize_by_atoms_twice:
            coordinate_gradient = coordinate_gradient / num_atoms[:, None, None, None]
        ctx.save_for_backward(coordinate_gradient)
        return energy

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        (coordinate_gradient,) = ctx.saved_tensors
        return (grad_output[:, None, None, None] * coordinate_gradient,) + (None,) * 15
