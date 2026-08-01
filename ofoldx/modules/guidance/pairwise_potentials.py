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

r"""Pairwise-distance and chirality guidance potential modules."""

from __future__ import annotations

import torch
from torch import Tensor

from ...functions.guidance import (
    aggregate_atom_gradient,
    constraint_projection,
    preserve_chain_radius,
    zero_energy,
)
from ...functions.potential import (
    indexed_distance,
    indexed_distance_with_gradient,
    indexed_signed_dihedral,
    indexed_signed_dihedral_with_gradient,
)
from .simple_potentials import _TfgPotentialModule


class TfgPairwiseDistancePotential(_TfgPotentialModule):
    r"""
    Apply component-local bond, angle, and clash distance bounds.

    Args:
        atom_index: Atom pairs with shape ``(2, M)``.
        lower_bound: RDKit lower distance bounds.
        upper_bound: RDKit upper distance bounds.
        is_bond: Whether each pair is a direct bond.
        is_angle: Whether each pair spans a bond angle.
        atom_vdw_radius: Van-der-Waals radius for every model atom.
    """

    def __init__(
        self,
        atom_index: Tensor,
        lower_bound: Tensor,
        upper_bound: Tensor,
        is_bond: Tensor,
        is_angle: Tensor,
        atom_vdw_radius: Tensor,
    ) -> None:
        super().__init__()
        if atom_index.numel() == 0:
            vdw_limit = lower_bound
        else:
            vdw_limit = 0.35 + 0.5 * atom_vdw_radius[atom_index].sum(dim=0)
        self.atom_index: Tensor
        self.is_bond: Tensor
        self.is_angle: Tensor
        self.lower_bound: Tensor
        self.upper_bound: Tensor
        self.vdw_limit: Tensor
        self.register_buffer("atom_index", atom_index, persistent=False)
        self.register_buffer("is_bond", is_bond.bool(), persistent=False)
        self.register_buffer("is_angle", is_angle.bool(), persistent=False)
        self.register_buffer("lower_bound", lower_bound, persistent=False)
        self.register_buffer("upper_bound", upper_bound, persistent=False)
        self.register_buffer("vdw_limit", vdw_limit, persistent=False)

    def forward(
        self,
        coordinates: Tensor,
        *,
        bond_buffer: float = 0.05,
        angle_buffer: float = 0.05,
        clash_buffer: float = 0.05,
    ) -> Tensor:
        coordinates = self._prepare_coordinates(coordinates)
        if self.atom_index.numel() == 0:
            return zero_energy(coordinates)
        lower_bound, upper_bound = self._distance_bounds(
            bond_buffer=bond_buffer,
            angle_buffer=angle_buffer,
            clash_buffer=clash_buffer,
        )
        distances = indexed_distance(coordinates, self.atom_index, minimum=1e-8)
        below = torch.clamp_min(lower_bound.to(device=distances.device) - distances, 0.0)
        above = torch.clamp_min(distances - upper_bound.to(device=distances.device), 0.0)
        return (0.5 * (below**2 + above**2)).sum(dim=-1)

    def energy_and_gradient(
        self,
        coordinates: Tensor,
        *,
        bond_buffer: float = 0.05,
        angle_buffer: float = 0.05,
        clash_buffer: float = 0.05,
    ) -> tuple[Tensor, Tensor]:
        coordinates = self._prepare_coordinates(coordinates)
        if self.atom_index.numel() == 0:
            return zero_energy(coordinates), torch.zeros_like(coordinates)
        lower_bound, upper_bound = self._distance_bounds(
            bond_buffer=bond_buffer,
            angle_buffer=angle_buffer,
            clash_buffer=clash_buffer,
        )
        distances, distance_gradient = indexed_distance_with_gradient(coordinates, self.atom_index, minimum=1e-8)
        below = lower_bound.to(device=distances.device) - distances
        above = distances - upper_bound.to(device=distances.device)
        active_below = below > 0
        active_above = above > 0
        energy = 0.5 * (torch.where(active_below, below**2, 0.0) + torch.where(active_above, above**2, 0.0))
        derivative = torch.where(active_above, above, 0.0) - torch.where(active_below, below, 0.0)
        gradient = aggregate_atom_gradient(
            coordinates,
            self.atom_index,
            distance_gradient,
            derivative,
        )
        return energy.sum(dim=-1), gradient

    def project(
        self,
        coordinates: Tensor,
        *,
        bond_buffer: float = 0.05,
        angle_buffer: float = 0.05,
        clash_buffer: float = 0.05,
    ) -> Tensor:
        r"""Project bond and angle distances into their released feasible intervals."""
        coordinates = self._prepare_coordinates(coordinates)

        lower_bound, upper_bound = self._distance_bounds(
            bond_buffer=bond_buffer,
            angle_buffer=angle_buffer,
            clash_buffer=clash_buffer,
        )
        delta_angle = self._project_mask(
            coordinates,
            self.is_angle,
            lower_bound,
            upper_bound,
        )
        delta_bond = self._project_mask(
            coordinates + delta_angle,
            self.is_bond,
            lower_bound,
            upper_bound,
        )
        return delta_angle + delta_bond

    def _distance_bounds(
        self,
        *,
        bond_buffer: float,
        angle_buffer: float,
        clash_buffer: float,
    ) -> tuple[Tensor, Tensor]:
        if self.atom_index.numel() == 0:
            return self.lower_bound, self.upper_bound
        both = self.is_bond & self.is_angle
        shared_buffer = min(bond_buffer, angle_buffer)
        lower_buffer = torch.where(
            both,
            self.lower_bound.new_tensor(shared_buffer),
            torch.where(
                self.is_bond,
                self.lower_bound.new_tensor(bond_buffer),
                torch.where(
                    self.is_angle,
                    self.lower_bound.new_tensor(angle_buffer),
                    self.lower_bound.new_tensor(clash_buffer),
                ),
            ),
        )
        upper_buffer = torch.where(
            both,
            self.upper_bound.new_tensor(shared_buffer),
            torch.where(
                self.is_bond,
                self.upper_bound.new_tensor(bond_buffer),
                self.upper_bound.new_tensor(angle_buffer),
            ),
        )
        lower_bound = self.lower_bound * (1.0 - lower_buffer)
        upper_bound = self.upper_bound * (1.0 + upper_buffer)
        vdw_limit = self.vdw_limit.to(device=lower_bound.device)
        lower_bound = torch.where(
            self.is_bond,
            lower_bound,
            torch.maximum(lower_bound, vdw_limit),
        )
        upper_bound = torch.where(
            self.is_bond,
            torch.minimum(upper_bound, vdw_limit),
            torch.where(
                self.is_angle,
                upper_bound,
                torch.full_like(upper_bound, float("inf")),
            ),
        )
        return lower_bound, upper_bound

    def _project_mask(
        self,
        coordinates: Tensor,
        selected: Tensor,
        lower_bound: Tensor,
        upper_bound: Tensor,
    ) -> Tensor:
        atom_index = self.atom_index[:, selected]
        if atom_index.numel() == 0:
            return torch.zeros_like(coordinates)
        lower = lower_bound[selected].to(device=coordinates.device)
        upper = upper_bound[selected].to(device=coordinates.device)
        distances, distance_gradient = indexed_distance_with_gradient(coordinates, atom_index, minimum=1e-8)
        below = distances < lower
        above = distances > upper
        active = below | above
        if not bool(active.any()):
            return torch.zeros_like(coordinates)
        violation = distances - torch.where(below, lower, upper)
        return constraint_projection(
            coordinates,
            atom_index,
            violation,
            distance_gradient,
            active,
        )


class TfgChiralAtomPotential(_TfgPotentialModule):
    r"""
    Preserve tetrahedral stereochemistry during sampling.

    Args:
        atom_index: Chiral dihedral quadruples with shape ``(4, M)``.
        orientation: Reference signs for the chiral dihedrals.
        atom_chain: Chain index for every model atom.
        backend: Operator provider.
    """

    def __init__(
        self,
        atom_index: Tensor,
        orientation: Tensor,
        atom_chain: Tensor,
        *,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = backend
        self.atom_index: Tensor
        self.orientation: Tensor
        self.atom_chain: Tensor
        self.register_buffer("atom_index", atom_index, persistent=False)
        self.register_buffer("orientation", orientation, persistent=False)
        self.register_buffer("atom_chain", atom_chain, persistent=False)

    def forward(self, coordinates: Tensor, *, buffer: float = 0.34906) -> Tensor:
        coordinates = self._prepare_coordinates(coordinates)
        if self.atom_index.numel() == 0:
            return zero_energy(coordinates)
        signed_angle = indexed_signed_dihedral(
            coordinates, self.atom_index, backend=self.backend
        ) * self.orientation.to(coordinates)
        return torch.clamp_min(buffer - signed_angle, 0.0).sum(dim=-1)

    def energy_and_gradient(
        self,
        coordinates: Tensor,
        *,
        buffer: float = 0.34906,
    ) -> tuple[Tensor, Tensor]:
        coordinates = self._prepare_coordinates(coordinates)
        if self.atom_index.numel() == 0:
            return zero_energy(coordinates), torch.zeros_like(coordinates)
        angle, angle_gradient = indexed_signed_dihedral_with_gradient(
            coordinates, self.atom_index, backend=self.backend
        )
        orientation = self.orientation.to(coordinates)
        violation = buffer - angle * orientation
        active = violation > 0
        derivative = torch.where(active, -orientation, 0.0)
        gradient = aggregate_atom_gradient(
            coordinates,
            self.atom_index,
            angle_gradient,
            derivative,
        )
        return torch.where(active, violation, 0.0).sum(dim=-1), gradient

    def project(
        self,
        coordinates: Tensor,
        *,
        buffer: float = 0.34906,
        scale_x: bool = True,
    ) -> Tensor:
        r"""Project violated signed dihedrals and preserve affected-chain radii of gyration."""
        coordinates = self._prepare_coordinates(coordinates)

        if self.atom_index.numel() == 0:
            return torch.zeros_like(coordinates)
        angle, angle_gradient = indexed_signed_dihedral_with_gradient(
            coordinates, self.atom_index, backend=self.backend
        )
        orientation = self.orientation.to(coordinates)
        violation = angle * orientation - buffer
        angle_gradient = angle_gradient * orientation.reshape(
            *([1] * len(coordinates.shape[:-2])),
            1,
            -1,
            1,
        )
        active = violation < 0
        if not bool(active.any()):
            return torch.zeros_like(coordinates)
        delta = constraint_projection(
            coordinates,
            self.atom_index,
            violation,
            angle_gradient,
            active,
        )
        if not scale_x:
            return delta
        return preserve_chain_radius(
            coordinates,
            delta,
            atom_index=self.atom_index,
            atom_chain=self.atom_chain,
        )
