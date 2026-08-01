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

r"""Composed training-free guidance potential."""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any, cast

import torch
from torch import Tensor, nn

from ...data.guidance import TfgFeatures
from ...functions.guidance import zero_energy
from .pairwise_potentials import TfgChiralAtomPotential, TfgPairwiseDistancePotential
from .simple_potentials import (
    TfgExperimentalTorsionPotential,
    TfgInterchainBondPotential,
    TfgLinearBondPotential,
    TfgPlanarImproperPotential,
    TfgStereobondPotential,
    TfgVinaStericPotential,
    _TfgPotentialModule,
)
from .terms import TfgGuidance, tfg_scalar, validate_tfg_guidance


class TfgPotential(_TfgPotentialModule):
    r"""
    Compose the released training-free chemical potential.

    Static molecular geometry is supplied through
    [`TfgFeatures`][ofoldx.data.guidance.TfgFeatures]. The module owns only tensor equations and
    can therefore follow ordinary module device and dtype placement.

    Args:
        features: Static molecular geometry aligned to the model atom axis.
        guidance: Enabled terms, schedules, and predictor-corrector controls.
        backend: Operator provider. Standard ``torch.softmax`` in Monte Carlo importance
            weighting is backend-neutral.
    """

    def __init__(
        self,
        features: TfgFeatures,
        guidance: TfgGuidance,
        *,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        validate_tfg_guidance(guidance)
        classes = self._potential_classes()
        self.guidance = guidance
        self.vina_steric: TfgVinaStericPotential | None = (
            None
            if guidance.vina_steric is None
            else cast(
                TfgVinaStericPotential,
                classes["vina_steric"](
                    features.atom_chain,
                    features.atom_vdw_radius,
                    features.interchain_bond_index,
                ),
            )
        )
        self.experimental_torsion: TfgExperimentalTorsionPotential | None = (
            None
            if guidance.experimental_torsion is None
            else cast(
                TfgExperimentalTorsionPotential,
                classes["experimental_torsion"](
                    features.experimental_torsion_index,
                    features.experimental_torsion_force_constant,
                    features.experimental_torsion_sign,
                    backend=backend,
                ),
            )
        )
        self.interchain_bond: TfgInterchainBondPotential | None = (
            None
            if guidance.interchain_bond is None
            else cast(
                TfgInterchainBondPotential,
                classes["interchain_bond"](features.interchain_bond_index),
            )
        )
        self.pairwise_distance: TfgPairwiseDistancePotential | None = (
            None
            if guidance.pairwise_distance is None
            else cast(
                TfgPairwiseDistancePotential,
                classes["pairwise_distance"](
                    features.pairwise_distance_index,
                    features.pairwise_distance_lower_bound,
                    features.pairwise_distance_upper_bound,
                    features.pairwise_distance_is_bond,
                    features.pairwise_distance_is_angle,
                    features.atom_vdw_radius,
                ),
            )
        )
        self.chiral_atom: TfgChiralAtomPotential | None = (
            None
            if guidance.chiral_atom is None
            else cast(
                TfgChiralAtomPotential,
                classes["chiral_atom"](
                    features.chiral_index, features.chiral_orientation, features.atom_chain, backend=backend
                ),
            )
        )
        self.stereobond: TfgStereobondPotential | None = (
            None
            if guidance.stereobond is None
            else cast(
                TfgStereobondPotential,
                classes["stereobond"](features.stereobond_index, features.stereobond_orientation, backend=backend),
            )
        )
        self.planar_improper: TfgPlanarImproperPotential | None = (
            None
            if guidance.planar_improper is None
            else cast(
                TfgPlanarImproperPotential,
                classes["planar_improper"](features.planar_improper_index),
            )
        )
        self.linear_bond: TfgLinearBondPotential | None = (
            None
            if guidance.linear_bond is None
            else cast(
                TfgLinearBondPotential,
                classes["linear_bond"](features.linear_bond_index),
            )
        )
        for module in self.modules():
            if isinstance(module, _TfgPotentialModule):
                module._coordinate_feature = self._coordinate_feature

    def forward(
        self,
        coordinates: Tensor,
        *,
        time: float,
        step_index: int,
    ) -> Tensor:
        coordinates = self._prepare_coordinates(coordinates)
        energy = zero_energy(coordinates)
        for module, weight, arguments in self._active_terms(time, step_index):
            energy = energy + weight * module(coordinates, **arguments)
        return energy

    def energy_and_gradient(
        self,
        coordinates: Tensor,
        *,
        time: float,
        step_index: int,
    ) -> tuple[Tensor, Tensor]:
        coordinates = self._prepare_coordinates(coordinates)
        energy = zero_energy(coordinates)
        gradient = torch.zeros_like(coordinates)
        for module, weight, arguments in self._active_terms(time, step_index):
            term_energy, term_gradient = cast(Any, module).energy_and_gradient(coordinates, **arguments)
            energy = energy + weight * term_energy
            gradient = gradient + weight * term_gradient
        return energy, gradient

    def log_probability(
        self,
        coordinates: Tensor,
        monte_carlo_noise: Tensor,
        *,
        time: float,
        step_index: int,
    ) -> Tensor:
        coordinates = self._prepare_coordinates(coordinates)
        num_monte_carlo_samples = monte_carlo_noise.shape[0]
        perturbed = (coordinates.unsqueeze(0) + monte_carlo_noise).reshape(
            -1,
            *coordinates.shape[-2:],
        )
        log_probability = -self(
            perturbed,
            time=time,
            step_index=step_index,
        ).reshape(num_monte_carlo_samples, *coordinates.shape[:-2])
        if num_monte_carlo_samples == 1:
            return log_probability.squeeze(0)
        return torch.logsumexp(log_probability, dim=0) - math.log(num_monte_carlo_samples)

    def log_probability_and_gradient(
        self,
        coordinates: Tensor,
        monte_carlo_noise: Tensor,
        *,
        time: float,
        step_index: int,
    ) -> tuple[Tensor, Tensor]:
        coordinates = self._prepare_coordinates(coordinates)
        num_monte_carlo_samples = monte_carlo_noise.shape[0]
        perturbed = (coordinates.unsqueeze(0) + monte_carlo_noise).reshape(
            -1,
            *coordinates.shape[-2:],
        )
        energy, energy_gradient = self.energy_and_gradient(
            perturbed,
            time=time,
            step_index=step_index,
        )
        energy = energy.reshape(num_monte_carlo_samples, *coordinates.shape[:-2])
        energy_gradient = energy_gradient.reshape(num_monte_carlo_samples, *coordinates.shape)
        log_probability = -energy
        if num_monte_carlo_samples == 1:
            return log_probability.squeeze(0), -energy_gradient.squeeze(0)
        average = torch.logsumexp(log_probability, dim=0) - math.log(num_monte_carlo_samples)
        importance = torch.softmax(log_probability, dim=0)
        gradient = (importance.unsqueeze(-1).unsqueeze(-1) * -energy_gradient).sum(dim=0)
        return average, gradient

    def project(
        self,
        coordinates: Tensor,
        *,
        time: float,
        step_index: int,
    ) -> Tensor:
        coordinates = self._prepare_coordinates(coordinates)
        delta = torch.zeros_like(coordinates)
        chiral = self.guidance.chiral_atom
        pairwise = self.guidance.pairwise_distance
        for _ in range(self.guidance.num_projection_outer_steps):
            if (
                chiral is not None
                and self.chiral_atom is not None
                and chiral.enable_projection
                and step_index % chiral.interval == 0
            ):
                buffer = tfg_scalar(chiral.buffer, time)
                for _ in range(self.guidance.num_projection_inner_steps):
                    delta = delta + self.chiral_atom.project(
                        coordinates + delta,
                        buffer=buffer,
                        scale_x=chiral.scale_x,
                    )
            if (
                pairwise is not None
                and self.pairwise_distance is not None
                and pairwise.enable_projection
                and step_index % pairwise.interval == 0
            ):
                bond_buffer = tfg_scalar(pairwise.bond_buffer, time)
                angle_buffer = tfg_scalar(pairwise.angle_buffer, time)
                clash_buffer = tfg_scalar(pairwise.clash_buffer, time)
                for _ in range(self.guidance.num_projection_inner_steps):
                    delta = delta + self.pairwise_distance.project(
                        coordinates + delta,
                        bond_buffer=bond_buffer,
                        angle_buffer=angle_buffer,
                        clash_buffer=clash_buffer,
                    )
        return delta

    def _active_terms(self, time: float, step_index: int) -> Iterator[tuple[nn.Module, float, dict[str, float]]]:
        r"""Resolve the same ordered, nonzero terms for energies and their gradients."""
        vina = self.guidance.vina_steric
        if vina is not None and self.vina_steric is not None and step_index % vina.interval == 0:
            weight = tfg_scalar(vina.weight, time)
            if weight != 0.0:
                yield self.vina_steric, weight, {"buffer": tfg_scalar(vina.buffer, time)}

        torsion = self.guidance.experimental_torsion
        if torsion is not None and self.experimental_torsion is not None and step_index % torsion.interval == 0:
            weight = tfg_scalar(torsion.weight, time)
            if weight != 0.0:
                yield self.experimental_torsion, weight, {}

        interchain = self.guidance.interchain_bond
        if interchain is not None and self.interchain_bond is not None and step_index % interchain.interval == 0:
            weight = tfg_scalar(interchain.weight, time)
            if weight != 0.0:
                yield self.interchain_bond, weight, {"buffer": tfg_scalar(interchain.buffer, time)}

        pairwise = self.guidance.pairwise_distance
        if pairwise is not None and self.pairwise_distance is not None and step_index % pairwise.interval == 0:
            weight = tfg_scalar(pairwise.weight, time)
            if weight != 0.0:
                yield self.pairwise_distance, weight, {
                    "bond_buffer": tfg_scalar(pairwise.bond_buffer, time),
                    "angle_buffer": tfg_scalar(pairwise.angle_buffer, time),
                    "clash_buffer": tfg_scalar(pairwise.clash_buffer, time),
                }

        chiral = self.guidance.chiral_atom
        if chiral is not None and self.chiral_atom is not None and step_index % chiral.interval == 0:
            weight = tfg_scalar(chiral.weight, time)
            if weight != 0.0:
                yield self.chiral_atom, weight, {"buffer": tfg_scalar(chiral.buffer, time)}

        stereo = self.guidance.stereobond
        if stereo is not None and self.stereobond is not None and step_index % stereo.interval == 0:
            weight = tfg_scalar(stereo.weight, time)
            if weight != 0.0:
                yield self.stereobond, weight, {"buffer": tfg_scalar(stereo.buffer, time)}

        planar = self.guidance.planar_improper
        if planar is not None and self.planar_improper is not None and step_index % planar.interval == 0:
            weight = tfg_scalar(planar.weight, time)
            if weight != 0.0:
                yield self.planar_improper, weight, {}

        linear = self.guidance.linear_bond
        if linear is not None and self.linear_bond is not None and step_index % linear.interval == 0:
            weight = tfg_scalar(linear.weight, time)
            if weight != 0.0:
                yield self.linear_bond, weight, {"buffer": tfg_scalar(linear.buffer, time)}

    def _potential_classes(self) -> dict[str, type[nn.Module]]:
        r"""Return the potential implementations composed by this class."""
        return {
            "vina_steric": TfgVinaStericPotential,
            "experimental_torsion": TfgExperimentalTorsionPotential,
            "interchain_bond": TfgInterchainBondPotential,
            "pairwise_distance": TfgPairwiseDistancePotential,
            "chiral_atom": TfgChiralAtomPotential,
            "stereobond": TfgStereobondPotential,
            "planar_improper": TfgPlanarImproperPotential,
            "linear_bond": TfgLinearBondPotential,
        }
