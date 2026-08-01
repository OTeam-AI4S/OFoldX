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

r"""Scheduled physical potentials for diffusion samplers."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TypeAlias, cast

import torch
from torch import Tensor

from ..errors import RequestRef, fail
from ..functions.atom.coordinates import project_coordinates
from ..functions.guidance import pair_vdw_radii
from ..functions.potential import (
    chain_center_separation,
    indexed_distance,
    indexed_distance_with_gradient,
    indexed_signed_dihedral,
    indexed_signed_dihedral_with_gradient,
    linear_flat_bottom_derivative,
    linear_flat_bottom_energy,
)


def project_model_coordinates(
    coordinates: Tensor,
    *,
    dtype: torch.dtype | None = None,
    feature: str = "TFG model-state coordinates",
) -> Tensor:
    r"""Project a complete model-state coordinate field at a public boundary."""
    if coordinates.dim() == 0 or coordinates.shape[-1] != 3:
        fail("value_invalid", RequestRef("coordinates", str(tuple(coordinates.shape))))
    try:
        return project_coordinates(
            coordinates,
            torch.ones_like(coordinates[..., 0], dtype=torch.bool),
            dtype=dtype,
        )
    except OverflowError as error:
        fail("model_numeric", RequestRef(feature, f"not representable in the requested dtype: {error}"))
    except (TypeError, ValueError) as error:
        fail("value_invalid", RequestRef(feature, str(error)))


class ParameterSchedule:
    r"""Abstract base for a guidance-parameter schedule over normalized sampling time."""

    def __call__(self, time: float) -> float:
        raise NotImplementedError


@dataclass(frozen=True)
class ExponentialInterpolation(ParameterSchedule):
    r"""
    Exponentially interpolate one scalar guidance parameter over normalized diffusion time.

    The schedule uses time one for the first, noisiest transition and approaches
    time zero at the end of sampling.

    Attributes:
        start: Value at normalized time zero.
        end: Value at normalized time one.
        alpha: Exponential warping strength. Zero selects linear interpolation.
    """

    start: float
    end: float
    alpha: float = 0.0

    def __call__(self, time: float) -> float:
        if self.alpha == 0.0:
            return float(self.start + (self.end - self.start) * time)
        numerator = math.exp(self.alpha * time) - 1.0
        denominator = math.exp(self.alpha) - 1.0
        return float(self.start + (self.end - self.start) * numerator / denominator)


@dataclass(frozen=True)
class PiecewiseStepSchedule(ParameterSchedule):
    r"""
    Return the value of the first threshold bracket containing a normalized time.

    Attributes:
        thresholds: Upper time bounds for every bracket except the last.
        values: Bracket values with one more entry than ``thresholds``.
    """

    thresholds: Sequence[float]
    values: Sequence[float]

    def __call__(self, time: float) -> float:
        index = 0
        while index < len(self.thresholds) and time > self.thresholds[index]:
            index += 1
        return float(self.values[index])


PotentialArguments: TypeAlias = tuple[Tensor, Tensor | None, Tensor | None]
PotentialLowering: TypeAlias = tuple[Tensor, tuple[Tensor, ...], tuple[Tensor, Tensor, int] | None]
ResolvedPotential: TypeAlias = tuple[Tensor, PotentialArguments, tuple[Tensor, Tensor, int] | None]


class Potential:
    r"""Base class for a differentiable physical potential evaluated over predicted coordinates."""

    _coordinate_feature = "guidance model-state coordinates"

    def __init__(
        self,
        parameters: Mapping[str, float | int | ParameterSchedule],
        *,
        backend: str = "auto",
        coordinate_feature: str | None = None,
    ) -> None:
        self.backend = backend
        self.parameters = parameters
        if coordinate_feature is not None:
            self._coordinate_feature = coordinate_feature

    def compute_parameters(self, time: float) -> dict[str, float | int]:
        return {
            name: value(time) if isinstance(value, ParameterSchedule) else value
            for name, value in self.parameters.items()
        }

    def compute_function(
        self,
        value: Tensor,
        k: Tensor,
        lower_bounds: Tensor | None,
        upper_bounds: Tensor | None,
        *,
        compute_derivative: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        raise NotImplementedError

    def compute_variable(
        self, coordinates: Tensor, index: Tensor, *, compute_gradient: bool = False
    ) -> Tensor | tuple[Tensor, Tensor]:
        raise NotImplementedError

    def evaluate(self, coordinates: Tensor, arguments: ResolvedPotential) -> Tensor:
        index, args, _ = arguments
        if index.shape[1] == 0:
            return torch.zeros(coordinates.shape[:-2], dtype=coordinates.dtype, device=coordinates.device)
        value = cast(Tensor, self.compute_variable(coordinates, index, compute_gradient=False))
        energy = cast(Tensor, self.compute_function(value, *args, compute_derivative=False))
        return energy.sum(dim=-1)

    def evaluate_gradient(self, coordinates: Tensor, arguments: ResolvedPotential) -> Tensor:
        index, args, _ = arguments
        if index.shape[1] == 0:
            return torch.zeros_like(coordinates)
        value, grad_value = self.compute_variable(coordinates, index, compute_gradient=True)
        _, d_energy = self.compute_function(value, *args, compute_derivative=True)
        prod = d_energy.tile(grad_value.shape[-3]).unsqueeze(-1) * grad_value.flatten(start_dim=-3, end_dim=-2)
        return torch.zeros_like(coordinates).scatter_reduce(
            -2,
            index.flatten(start_dim=0, end_dim=1).unsqueeze(-1).expand((*coordinates.shape[:-2], -1, 3)),
            prod,
            "sum",
        )

    def lower(self, features: dict[str, Tensor], batch_index: int) -> PotentialLowering:
        raise NotImplementedError

    def resolve_parameters(
        self,
        lowering: PotentialLowering,
        parameters: Mapping[str, float | int],
        *,
        dtype: torch.dtype | None = None,
    ) -> ResolvedPotential:
        raise NotImplementedError

    def cast_arguments(
        self,
        arguments: ResolvedPotential,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> ResolvedPotential:
        index, (k, lower_bounds, upper_bounds), com_args = arguments
        return (
            index,
            (
                k.to(device=device, dtype=dtype),
                None if lower_bounds is None else lower_bounds.to(device=device, dtype=dtype),
                None if upper_bounds is None else upper_bounds.to(device=device, dtype=dtype),
            ),
            com_args,
        )


class FlatBottomPotential(Potential):
    r"""Flat-bottom energy: zero inside ``[lower_bounds, upper_bounds]`` and linear with slope ``k`` outside."""

    def compute_function(
        self,
        value: Tensor,
        k: Tensor,
        lower_bounds: Tensor | None,
        upper_bounds: Tensor | None,
        *,
        compute_derivative: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        if lower_bounds is None:
            lower_bounds = torch.full_like(value, float("-inf"))
        if upper_bounds is None:
            upper_bounds = torch.full_like(value, float("inf"))
        lower_bounds = lower_bounds.to(device=value.device, dtype=value.dtype)
        upper_bounds = upper_bounds.to(device=value.device, dtype=value.dtype)
        k = k.to(device=value.device, dtype=value.dtype)
        energy = linear_flat_bottom_energy(value, k, lower_bounds, upper_bounds, backend=self.backend)
        if not compute_derivative:
            return energy
        return energy, linear_flat_bottom_derivative(value, k, lower_bounds, upper_bounds, backend=self.backend)


class DistancePotential(Potential):
    r"""Geometric quantity mixin computing pairwise atom distances from a 2-row index."""

    def compute_variable(
        self, coordinates: Tensor, index: Tensor, *, compute_gradient: bool = False
    ) -> Tensor | tuple[Tensor, Tensor]:
        coordinates = project_model_coordinates(coordinates, feature=self._coordinate_feature)
        if not compute_gradient:
            return indexed_distance(coordinates, index, backend=self.backend)
        return indexed_distance_with_gradient(coordinates, index, backend=self.backend)


class DihedralPotential(Potential):
    r"""Geometric quantity mixin computing signed dihedral angles from a 4-row index."""

    def compute_variable(
        self, coordinates: Tensor, index: Tensor, *, compute_gradient: bool = False
    ) -> Tensor | tuple[Tensor, Tensor]:
        coordinates = project_model_coordinates(coordinates, feature=self._coordinate_feature)
        if not compute_gradient:
            return indexed_signed_dihedral(coordinates, index, backend=self.backend)
        return indexed_signed_dihedral_with_gradient(coordinates, index, backend=self.backend)


class AbsoluteDihedralPotential(DihedralPotential):
    r"""Dihedral variant that returns the absolute angle, with the gradient sign flipped where the angle is negative."""

    def compute_variable(
        self, coordinates: Tensor, index: Tensor, *, compute_gradient: bool = False
    ) -> Tensor | tuple[Tensor, Tensor]:
        if not compute_gradient:
            return torch.abs(cast(Tensor, super().compute_variable(coordinates, index, compute_gradient=False)))
        phi, grad = cast(tuple[Tensor, Tensor], super().compute_variable(coordinates, index, compute_gradient=True))
        grad = torch.where((phi < 0)[..., None, :, None], -grad, grad)
        return torch.abs(phi), grad


class PoseBustersPotential(DistancePotential, FlatBottomPotential):
    r"""PoseBusters bond/angle/clash potential over molecular distance bounds."""

    def lower(self, features: dict[str, Tensor], batch_index: int) -> PotentialLowering:
        pair_index = features["geometry_pair_index"][batch_index]
        available = features["atom_mask"][batch_index].bool()[pair_index].all(dim=0)
        pair_index = pair_index[:, available]
        lower_bounds = features["geometry_lower_bounds"][batch_index][available]
        upper_bounds = features["geometry_upper_bounds"][batch_index][available]
        bond_mask = features["geometry_bond_mask"][batch_index][available]
        angle_mask = features["geometry_angle_mask"][batch_index][available]
        pair_radii = pair_vdw_radii(features["reference_elements"][batch_index], pair_index)
        bond_cutoffs = 0.35 + pair_radii.mean(dim=0)
        return pair_index, (lower_bounds, upper_bounds, bond_mask, angle_mask, bond_cutoffs), None

    def resolve_parameters(
        self,
        lowering: PotentialLowering,
        parameters: Mapping[str, float | int],
        *,
        dtype: torch.dtype | None = None,
    ) -> ResolvedPotential:
        pair_index, raw_arguments, com_args = lowering
        lower_bounds, upper_bounds, bond_mask, angle_mask, bond_cutoffs = raw_arguments
        if dtype is None:
            dtype = torch.promote_types(lower_bounds.dtype, torch.promote_types(upper_bounds.dtype, bond_cutoffs.dtype))
        lower_bounds = lower_bounds.to(dtype=dtype).clone()
        upper_bounds = upper_bounds.to(dtype=dtype).clone()
        bond_cutoffs = bond_cutoffs.to(dtype=dtype)
        bond_buffer = float(parameters["bond_buffer"])
        angle_buffer = float(parameters["angle_buffer"])
        clash_buffer = float(parameters["clash_buffer"])
        lower_bounds[bond_mask & ~angle_mask] *= 1.0 - bond_buffer
        upper_bounds[bond_mask & ~angle_mask] *= 1.0 + bond_buffer
        lower_bounds[~bond_mask & angle_mask] *= 1.0 - angle_buffer
        upper_bounds[~bond_mask & angle_mask] *= 1.0 + angle_buffer
        lower_bounds[bond_mask & angle_mask] *= 1.0 - min(bond_buffer, angle_buffer)
        upper_bounds[bond_mask & angle_mask] *= 1.0 + min(bond_buffer, angle_buffer)
        lower_bounds[~bond_mask & ~angle_mask] *= 1.0 - clash_buffer
        upper_bounds[~bond_mask & ~angle_mask] = float("inf")
        lower_bounds[~bond_mask] = torch.max(
            lower_bounds[~bond_mask],
            bond_cutoffs[~bond_mask],
        )
        upper_bounds[bond_mask] = torch.min(
            upper_bounds[bond_mask],
            bond_cutoffs[bond_mask],
        )
        return pair_index, (torch.ones_like(lower_bounds), lower_bounds, upper_bounds), com_args


class ConnectionsPotential(DistancePotential, FlatBottomPotential):
    r"""Distance potential pulling cross-chain connected atom pairs within a fixed upper-bound buffer."""

    def lower(self, features: dict[str, Tensor], batch_index: int) -> PotentialLowering:
        pair_index = features["connected_atom_index"][batch_index]
        return pair_index, (torch.ones(pair_index.shape[1], device=pair_index.device),), None

    def resolve_parameters(
        self,
        lowering: PotentialLowering,
        parameters: Mapping[str, float | int],
        *,
        dtype: torch.dtype | None = None,
    ) -> ResolvedPotential:
        pair_index, (template,), com_args = lowering
        upper_bounds = template.to(dtype=dtype) * float(parameters["buffer"])
        return pair_index, (torch.ones_like(upper_bounds), None, upper_bounds), com_args


class VdwOverlapPotential(DistancePotential, FlatBottomPotential):
    r"""Van-der-Waals clash potential penalizing non-bonded, cross-chain atom pairs closer than their summed radii."""

    def lower(self, features: dict[str, Tensor], batch_index: int) -> PotentialLowering:
        atom_chain_index = features["chain_index"].gather(1, features["atom_to_token"])[batch_index]
        atom_mask = features["atom_mask"][batch_index].bool()
        num_chains = torch.bincount(atom_chain_index).shape[0]
        chain_sizes = torch.bincount(
            atom_chain_index[atom_mask],
            minlength=num_chains,
        )
        single_ion_mask = (chain_sizes > 1)[atom_chain_index]
        pair_index = torch.triu_indices(
            atom_chain_index.shape[0],
            atom_chain_index.shape[0],
            1,
            device=atom_chain_index.device,
        )
        pair_mask = atom_mask[pair_index].all(dim=0)
        pair_ion_mask = single_ion_mask[pair_index[0]] & single_ion_mask[pair_index[1]]
        connected_chain_index = features["connected_chain_index"][batch_index]
        connected_chain_matrix = torch.eye(
            num_chains,
            device=atom_chain_index.device,
            dtype=torch.bool,
        )
        if connected_chain_index.shape[1] > 0:
            connected_chain_matrix[connected_chain_index[0], connected_chain_index[1]] = True
            connected_chain_matrix[connected_chain_index[1], connected_chain_index[0]] = True
        connected_chain_mask = connected_chain_matrix[
            atom_chain_index[pair_index[0]],
            atom_chain_index[pair_index[1]],
        ]
        pair_index = pair_index[:, pair_mask & pair_ion_mask & ~connected_chain_mask]
        pair_radii = pair_vdw_radii(features["reference_elements"][batch_index], pair_index)
        unbuffered_bounds = pair_radii.sum(dim=0)
        return pair_index, (unbuffered_bounds,), None

    def resolve_parameters(
        self,
        lowering: PotentialLowering,
        parameters: Mapping[str, float | int],
        *,
        dtype: torch.dtype | None = None,
    ) -> ResolvedPotential:
        pair_index, (unbuffered_bounds,), com_args = lowering
        lower_bounds = unbuffered_bounds.to(dtype=dtype) * (1.0 - float(parameters["buffer"]))
        return pair_index, (torch.ones_like(lower_bounds), lower_bounds, None), com_args


class SymmetricChainComPotential(DistancePotential, FlatBottomPotential):
    r"""Distance potential separating arithmetic centers of same-entity symmetric chain pairs."""

    def evaluate(self, coordinates: Tensor, arguments: ResolvedPotential) -> Tensor:
        pair_index, (slope, lower_bound, _), com_args = arguments
        atom_chain, atom_mask, num_chains = cast(tuple[Tensor, Tensor, int], com_args)
        return cast(
            Tensor,
            chain_center_separation(
                coordinates,
                atom_chain,
                atom_mask,
                num_chains,
                pair_index,
                cast(Tensor, lower_bound).to(coordinates),
                slope.to(coordinates),
                compute_gradient=False,
                backend=self.backend,
            ),
        )

    def evaluate_gradient(self, coordinates: Tensor, arguments: ResolvedPotential) -> Tensor:
        pair_index, (slope, lower_bound, _), com_args = arguments
        atom_chain, atom_mask, num_chains = cast(tuple[Tensor, Tensor, int], com_args)
        _, gradient = chain_center_separation(
            coordinates,
            atom_chain,
            atom_mask,
            num_chains,
            pair_index,
            cast(Tensor, lower_bound).to(coordinates),
            slope.to(coordinates),
            compute_gradient=True,
            backend=self.backend,
        )
        return gradient

    def lower(self, features: dict[str, Tensor], batch_index: int) -> PotentialLowering:
        atom_chain_index = features["chain_index"].gather(1, features["atom_to_token"])[batch_index]
        atom_mask = features["atom_mask"][batch_index].bool()
        pair_index = features["symmetric_chain_index"][batch_index]
        active_chains = torch.unique(atom_chain_index[atom_mask])
        pair_index = pair_index[:, torch.isin(pair_index, active_chains).all(dim=0)]
        num_chains = torch.bincount(atom_chain_index).shape[0]
        chain_sizes = torch.bincount(
            atom_chain_index[atom_mask],
            minlength=num_chains,
        )
        single_ion_mask = chain_sizes > 1
        pair_index = pair_index[:, single_ion_mask[pair_index[0]] & single_ion_mask[pair_index[1]]]
        lower_bounds = torch.ones(pair_index.shape[1], device=pair_index.device)
        return pair_index, (lower_bounds,), (atom_chain_index, atom_mask, num_chains)

    def resolve_parameters(
        self,
        lowering: PotentialLowering,
        parameters: Mapping[str, float | int],
        *,
        dtype: torch.dtype | None = None,
    ) -> ResolvedPotential:
        pair_index, (template,), com_args = lowering
        lower_bounds = template.to(dtype=dtype) * float(parameters["buffer"])
        return pair_index, (torch.ones_like(lower_bounds), lower_bounds, None), com_args


class StereobondPotential(AbsoluteDihedralPotential, FlatBottomPotential):
    r"""Absolute-dihedral potential enforcing E/Z stereo-bond orientations toward 0 or pi."""

    def lower(self, features: dict[str, Tensor], batch_index: int) -> PotentialLowering:
        index = features["stereobond_index"][batch_index]
        orientation = features["stereobond_trans"][batch_index].bool()
        return index, (orientation,), None

    def resolve_parameters(
        self,
        lowering: PotentialLowering,
        parameters: Mapping[str, float | int],
        *,
        dtype: torch.dtype | None = None,
    ) -> ResolvedPotential:
        index, (orientation,), com_args = lowering
        buffer = float(parameters["buffer"])
        lower_bounds = torch.zeros(orientation.shape, device=orientation.device, dtype=dtype)
        upper_bounds = torch.zeros(orientation.shape, device=orientation.device, dtype=dtype)
        lower_bounds[orientation] = torch.pi - buffer
        upper_bounds[orientation] = float("inf")
        lower_bounds[~orientation] = float("-inf")
        upper_bounds[~orientation] = buffer
        return index, (torch.ones_like(lower_bounds), lower_bounds, upper_bounds), com_args


class ChiralAtomPotential(DihedralPotential, FlatBottomPotential):
    r"""Signed-dihedral potential enforcing chiral-center handedness by sign of the improper dihedral."""

    def lower(self, features: dict[str, Tensor], batch_index: int) -> PotentialLowering:
        index = features["chiral_atom_index"][batch_index]
        orientation = features["chiral_atom_positive"][batch_index].bool()
        return index, (orientation,), None

    def resolve_parameters(
        self,
        lowering: PotentialLowering,
        parameters: Mapping[str, float | int],
        *,
        dtype: torch.dtype | None = None,
    ) -> ResolvedPotential:
        index, (orientation,), com_args = lowering
        buffer = float(parameters["buffer"])
        lower_bounds = torch.zeros(orientation.shape, device=orientation.device, dtype=dtype)
        upper_bounds = torch.zeros(orientation.shape, device=orientation.device, dtype=dtype)
        lower_bounds[orientation] = buffer
        upper_bounds[orientation] = float("inf")
        lower_bounds[~orientation] = float("-inf")
        upper_bounds[~orientation] = -buffer
        return index, (torch.ones_like(lower_bounds), lower_bounds, upper_bounds), com_args


class PlanarBondPotential(AbsoluteDihedralPotential, FlatBottomPotential):
    r"""Absolute-dihedral potential enforcing planarity around double bonds via improper dihedrals near zero."""

    def lower(self, features: dict[str, Tensor], batch_index: int) -> PotentialLowering:
        double_bond_index = features["planar_bond_index"][batch_index].T
        improper_map = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 3]], device=double_bond_index.device).T
        improper_index = double_bond_index[:, improper_map].swapaxes(0, 1).flatten(start_dim=1)
        return improper_index, (), None

    def resolve_parameters(
        self,
        lowering: PotentialLowering,
        parameters: Mapping[str, float | int],
        *,
        dtype: torch.dtype | None = None,
    ) -> ResolvedPotential:
        improper_index, _, com_args = lowering
        upper_bounds = torch.full(
            (improper_index.shape[1],),
            float(parameters["buffer"]),
            device=improper_index.device,
            dtype=dtype,
        )
        return improper_index, (torch.ones_like(upper_bounds), None, upper_bounds), com_args


def physical_guidance_potentials(
    physical_guidance: bool,
    *,
    backend: str = "auto",
    coordinate_feature: str = "guidance model-state coordinates",
) -> tuple[Potential, ...]:
    r"""Instantiate the scheduled physical-guidance potentials shared by the Boltz family."""
    guidance_weight = 1.0 if physical_guidance else 0.0
    return (
        SymmetricChainComPotential(
            {
                "guidance_interval": 4,
                "guidance_weight": 0.5 * guidance_weight,
                "resampling_weight": 0.5,
                "buffer": ExponentialInterpolation(start=1.0, end=5.0, alpha=-2.0),
            },
            backend=backend,
            coordinate_feature=coordinate_feature,
        ),
        VdwOverlapPotential(
            {
                "guidance_interval": 5,
                "guidance_weight": (
                    PiecewiseStepSchedule(thresholds=[0.4], values=[0.125, 0.0]) if guidance_weight else 0.0
                ),
                "resampling_weight": PiecewiseStepSchedule(thresholds=[0.6], values=[0.01, 0.0]),
                "buffer": 0.225,
            },
            backend=backend,
            coordinate_feature=coordinate_feature,
        ),
        ConnectionsPotential(
            {
                "guidance_interval": 1,
                "guidance_weight": 0.15 * guidance_weight,
                "resampling_weight": 1.0,
                "buffer": 2.0,
            },
            backend=backend,
            coordinate_feature=coordinate_feature,
        ),
        PoseBustersPotential(
            {
                "guidance_interval": 1,
                "guidance_weight": 0.01 * guidance_weight,
                "resampling_weight": 0.1,
                "bond_buffer": 0.125,
                "angle_buffer": 0.125,
                "clash_buffer": 0.10,
            },
            backend=backend,
            coordinate_feature=coordinate_feature,
        ),
        ChiralAtomPotential(
            {
                "guidance_interval": 1,
                "guidance_weight": 0.10 * guidance_weight,
                "resampling_weight": 1.0,
                "buffer": 0.52360,
            },
            backend=backend,
            coordinate_feature=coordinate_feature,
        ),
        StereobondPotential(
            {
                "guidance_interval": 1,
                "guidance_weight": 0.05 * guidance_weight,
                "resampling_weight": 1.0,
                "buffer": 0.52360,
            },
            backend=backend,
            coordinate_feature=coordinate_feature,
        ),
        PlanarBondPotential(
            {
                "guidance_interval": 1,
                "guidance_weight": 0.05 * guidance_weight,
                "resampling_weight": 1.0,
                "buffer": 0.26180,
            },
            backend=backend,
            coordinate_feature=coordinate_feature,
        ),
    )
