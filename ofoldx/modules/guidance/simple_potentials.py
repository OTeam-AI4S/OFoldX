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

r"""Simple training-free guidance potential modules."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from ...functions.guidance import (
    aggregate_atom_gradient,
    atom_angle,
    atom_angle_and_gradient,
    planar_improper_energy,
    planar_improper_energy_and_gradient,
    vina_energy_and_gradient,
    vina_energy_terms,
    zero_energy,
)
from ...functions.potential import (
    indexed_distance,
    indexed_distance_with_gradient,
    indexed_signed_dihedral,
    indexed_signed_dihedral_with_gradient,
)
from ..potential import project_model_coordinates


class _TfgPotentialModule(nn.Module):
    r"""Base module that projects coordinates at generated-guidance boundaries."""

    _coordinate_feature = "TFG model-state coordinates"

    def _prepare_coordinates(self, coordinates: Tensor) -> Tensor:
        return project_model_coordinates(coordinates, feature=self._coordinate_feature)


class TfgVinaStericPotential(_TfgPotentialModule):
    r"""
    Penalize steric overlap between non-covalently connected chains.

    Args:
        atom_chain: Chain index for every atom.
        atom_vdw_radius: Van-der-Waals radius for every atom.
        interchain_bond_index: Covalent interchain atom pairs with shape ``(2, M)``.
    """

    def __init__(
        self,
        atom_chain: Tensor,
        atom_vdw_radius: Tensor,
        interchain_bond_index: Tensor,
    ) -> None:
        super().__init__()
        pair_index, equilibrium_distance = _vina_pairs(
            atom_chain,
            atom_vdw_radius,
            interchain_bond_index,
        )
        self.pair_index: Tensor
        self.equilibrium_distance: Tensor
        self.register_buffer("pair_index", pair_index, persistent=False)
        self.register_buffer("equilibrium_distance", equilibrium_distance, persistent=False)

    def forward(self, coordinates: Tensor, *, buffer: float = 0.225) -> Tensor:
        coordinates = self._prepare_coordinates(coordinates)
        energy, *_ = vina_energy_terms(coordinates, self.pair_index, self.equilibrium_distance, buffer=buffer)
        return energy

    def energy_and_gradient(
        self,
        coordinates: Tensor,
        *,
        buffer: float = 0.225,
    ) -> tuple[Tensor, Tensor]:
        coordinates = self._prepare_coordinates(coordinates)
        return vina_energy_and_gradient(
            coordinates,
            self.pair_index,
            self.equilibrium_distance,
            buffer=buffer,
        )


class TfgExperimentalTorsionPotential(_TfgPotentialModule):
    r"""
    Apply the RDKit experimental-torsion cosine series.

    Args:
        atom_index: Torsion atom quadruples with shape ``(4, M)``.
        force_constant: Six Fourier force constants per torsion.
        sign: Six Fourier signs per torsion.
        backend: Operator provider.
    """

    def __init__(
        self,
        atom_index: Tensor,
        force_constant: Tensor,
        sign: Tensor,
        *,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = backend
        self.atom_index: Tensor
        self.force_constant: Tensor
        self.sign: Tensor
        self.register_buffer("atom_index", atom_index, persistent=False)
        self.register_buffer("force_constant", force_constant, persistent=False)
        self.register_buffer("sign", sign, persistent=False)

    def forward(self, coordinates: Tensor) -> Tensor:
        coordinates = self._prepare_coordinates(coordinates)
        if self.atom_index.numel() == 0:
            return zero_energy(coordinates)
        angle = indexed_signed_dihedral(coordinates, self.atom_index, backend=self.backend)
        order = torch.arange(1, 7, device=coordinates.device, dtype=coordinates.dtype)
        energy = self.force_constant.to(device=coordinates.device) * (
            1.0 + self.sign.to(device=coordinates.device) * torch.cos(angle.unsqueeze(-1) * order)
        )
        return energy.sum(dim=(-1, -2))

    def energy_and_gradient(self, coordinates: Tensor) -> tuple[Tensor, Tensor]:
        coordinates = self._prepare_coordinates(coordinates)
        if self.atom_index.numel() == 0:
            return zero_energy(coordinates), torch.zeros_like(coordinates)
        angle, angle_gradient = indexed_signed_dihedral_with_gradient(
            coordinates, self.atom_index, backend=self.backend
        )
        order = torch.arange(1, 7, device=coordinates.device, dtype=coordinates.dtype)
        force_constant = self.force_constant.to(device=coordinates.device)
        sign = self.sign.to(device=coordinates.device)
        energy = force_constant * (1.0 + sign * torch.cos(angle.unsqueeze(-1) * order))
        angle_derivative = (-force_constant * sign * order * torch.sin(angle.unsqueeze(-1) * order)).sum(dim=-1)
        gradient = aggregate_atom_gradient(
            coordinates,
            self.atom_index,
            angle_gradient,
            angle_derivative,
        )
        return energy.sum(dim=(-1, -2)), gradient


class TfgInterchainBondPotential(_TfgPotentialModule):
    r"""
    Apply the released upper-bound energy to covalent interchain bonds.

    Args:
        atom_index: Interchain atom pairs with shape ``(2, M)``.
    """

    def __init__(self, atom_index: Tensor) -> None:
        super().__init__()
        self.atom_index: Tensor
        self.register_buffer("atom_index", atom_index, persistent=False)

    def forward(self, coordinates: Tensor, *, buffer: float = 2.0) -> Tensor:
        coordinates = self._prepare_coordinates(coordinates)
        if self.atom_index.numel() == 0:
            return zero_energy(coordinates)
        distances = indexed_distance(coordinates, self.atom_index, minimum=1e-8)
        return torch.clamp_min(distances - buffer, 0.0).sum(dim=-1)

    def energy_and_gradient(
        self,
        coordinates: Tensor,
        *,
        buffer: float = 2.0,
    ) -> tuple[Tensor, Tensor]:
        coordinates = self._prepare_coordinates(coordinates)
        if self.atom_index.numel() == 0:
            return zero_energy(coordinates), torch.zeros_like(coordinates)
        distances, distance_gradient = indexed_distance_with_gradient(coordinates, self.atom_index, minimum=1e-8)
        active = distances > buffer
        energy = torch.where(active, distances - buffer, 0.0)
        derivative = active.to(dtype=coordinates.dtype)
        gradient = aggregate_atom_gradient(
            coordinates,
            self.atom_index,
            distance_gradient,
            derivative,
        )
        return energy.sum(dim=-1), gradient


class TfgStereobondPotential(_TfgPotentialModule):
    r"""
    Preserve declared E/Z double-bond geometry.

    Args:
        atom_index: Stereo-bond dihedral quadruples with shape ``(4, M)``.
        orientation: ``1`` for the reference trans-like orientation and ``0`` otherwise.
        backend: Operator provider.
    """

    def __init__(
        self,
        atom_index: Tensor,
        orientation: Tensor,
        *,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = backend
        self.atom_index: Tensor
        self.orientation: Tensor
        self.register_buffer("atom_index", atom_index, persistent=False)
        self.register_buffer("orientation", orientation, persistent=False)

    def forward(self, coordinates: Tensor, *, buffer: float = 0.52360) -> Tensor:
        coordinates = self._prepare_coordinates(coordinates)
        if self.atom_index.numel() == 0:
            return zero_energy(coordinates)
        angle = indexed_signed_dihedral(coordinates, self.atom_index, backend=self.backend).abs()
        orientation = self.orientation.to(coordinates) > 0.5
        violation = torch.where(
            orientation,
            torch.clamp_min(math.pi - buffer - angle, 0.0),
            torch.clamp_min(angle - buffer, 0.0),
        )
        return violation.sum(dim=-1)

    def energy_and_gradient(
        self,
        coordinates: Tensor,
        *,
        buffer: float = 0.52360,
    ) -> tuple[Tensor, Tensor]:
        coordinates = self._prepare_coordinates(coordinates)
        if self.atom_index.numel() == 0:
            return zero_energy(coordinates), torch.zeros_like(coordinates)
        signed_angle, signed_gradient = indexed_signed_dihedral_with_gradient(
            coordinates, self.atom_index, backend=self.backend
        )
        sign = 1 - 2 * (signed_angle < 0).to(signed_angle)
        angle = signed_angle.abs()
        angle_gradient = signed_gradient * sign.unsqueeze(-2).unsqueeze(-1)
        trans = self.orientation.to(coordinates) > 0.5
        below = trans & (angle < math.pi - buffer)
        above = (~trans) & (angle > buffer)
        violation = torch.where(
            below,
            math.pi - buffer - angle,
            torch.where(above, angle - buffer, 0.0),
        )
        derivative = above.to(angle) - below.to(angle)
        gradient = aggregate_atom_gradient(
            coordinates,
            self.atom_index,
            angle_gradient,
            derivative,
        )
        return violation.sum(dim=-1), gradient


class TfgPlanarImproperPotential(_TfgPotentialModule):
    r"""
    Penalize non-planar three-neighbor sp2 centers.

    Args:
        atom_index: Improper-dihedral atom quadruples with shape ``(4, M)``.
    """

    def __init__(self, atom_index: Tensor) -> None:
        super().__init__()
        self.atom_index: Tensor
        self.register_buffer("atom_index", atom_index, persistent=False)

    def forward(self, coordinates: Tensor) -> Tensor:
        coordinates = self._prepare_coordinates(coordinates)
        if self.atom_index.numel() == 0:
            return zero_energy(coordinates)
        return planar_improper_energy(coordinates, self.atom_index).sum(dim=-1)

    def energy_and_gradient(self, coordinates: Tensor) -> tuple[Tensor, Tensor]:
        coordinates = self._prepare_coordinates(coordinates)
        if self.atom_index.numel() == 0:
            return zero_energy(coordinates), torch.zeros_like(coordinates)
        energy, value_gradient = planar_improper_energy_and_gradient(
            coordinates,
            self.atom_index,
        )
        gradient = aggregate_atom_gradient(
            coordinates,
            self.atom_index,
            value_gradient,
            torch.ones_like(energy),
        )
        return energy.sum(dim=-1), gradient


class TfgLinearBondPotential(_TfgPotentialModule):
    r"""
    Keep substituents around non-aromatic triple bonds linear.

    Args:
        atom_index: Angle triples with shape ``(3, M)``.
    """

    def __init__(self, atom_index: Tensor) -> None:
        super().__init__()
        self.atom_index: Tensor
        self.register_buffer("atom_index", atom_index, persistent=False)

    def forward(self, coordinates: Tensor, *, buffer: float = 0.08726646259) -> Tensor:
        coordinates = self._prepare_coordinates(coordinates)
        if self.atom_index.numel() == 0:
            return zero_energy(coordinates)
        angle = atom_angle(coordinates, self.atom_index)
        return torch.clamp_min(math.pi - buffer - angle, 0.0).sum(dim=-1)

    def energy_and_gradient(
        self,
        coordinates: Tensor,
        *,
        buffer: float = 0.08726646259,
    ) -> tuple[Tensor, Tensor]:
        coordinates = self._prepare_coordinates(coordinates)
        if self.atom_index.numel() == 0:
            return zero_energy(coordinates), torch.zeros_like(coordinates)
        angle, angle_gradient = atom_angle_and_gradient(coordinates, self.atom_index)
        violation = math.pi - buffer - angle
        active = violation > 0
        gradient = aggregate_atom_gradient(
            coordinates,
            self.atom_index,
            angle_gradient,
            -active.to(angle),
        )
        return torch.where(active, violation, 0.0).sum(dim=-1), gradient


def _vina_pairs(
    atom_chain: Tensor,
    atom_vdw_radius: Tensor,
    interchain_bond_index: Tensor,
) -> tuple[Tensor, Tensor]:
    r"""Build the released interchain Vina candidate set once per sampling call."""
    chain_ids, counts = torch.unique(atom_chain, sorted=True, return_counts=True)
    valid_chains = {
        int(chain_id)
        for chain_id, count in zip(chain_ids.cpu().tolist(), counts.cpu().tolist())
        if int(chain_id) >= 0 and int(count) > 1
    }
    chain_by_atom = atom_chain.cpu().tolist()
    prohibited = {
        tuple(sorted((chain_by_atom[first], chain_by_atom[second])))
        for first, second in interchain_bond_index.T.cpu().tolist()
    }
    first_atoms: list[Tensor] = []
    second_atoms: list[Tensor] = []
    ordered_chains = sorted(valid_chains)
    for position, first_chain in enumerate(ordered_chains):
        first = torch.where(atom_chain == first_chain)[0]
        for second_chain in ordered_chains[position + 1 :]:
            if (first_chain, second_chain) in prohibited:
                continue
            second = torch.where(atom_chain == second_chain)[0]
            first_atoms.append(first.repeat_interleave(second.numel()))
            second_atoms.append(second.repeat(first.numel()))
    if not first_atoms:
        return (
            torch.empty((2, 0), device=atom_chain.device, dtype=torch.long),
            atom_vdw_radius.new_empty((0,)),
        )
    pair_index = torch.stack(
        (
            torch.cat(first_atoms),
            torch.cat(second_atoms),
        )
    )
    return pair_index, atom_vdw_radius[pair_index].sum(dim=0)
