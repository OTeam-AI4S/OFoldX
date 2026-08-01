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

r"""Training-free guidance terms and potential modules."""

from __future__ import annotations

from .composed_potential import TfgPotential
from .pairwise_potentials import TfgChiralAtomPotential, TfgPairwiseDistancePotential
from .simple_potentials import (
    TfgExperimentalTorsionPotential,
    TfgInterchainBondPotential,
    TfgLinearBondPotential,
    TfgPlanarImproperPotential,
    TfgStereobondPotential,
    TfgVinaStericPotential,
)
from .terms import (
    TfgChiralAtomTerm,
    TfgExperimentalTorsionTerm,
    TfgGuidance,
    TfgInterchainBondTerm,
    TfgLinearBondTerm,
    TfgPairwiseDistanceTerm,
    TfgPlanarImproperTerm,
    TfgStereobondTerm,
    TfgVinaStericTerm,
    clone_for_grad,
    contact_guidance_active,
    contact_guidance_contexts,
    steering_features,
    tfg_monte_carlo_noise,
)

__all__ = [
    "TfgChiralAtomPotential",
    "TfgChiralAtomTerm",
    "TfgExperimentalTorsionPotential",
    "TfgExperimentalTorsionTerm",
    "TfgGuidance",
    "TfgInterchainBondPotential",
    "TfgInterchainBondTerm",
    "TfgLinearBondPotential",
    "TfgLinearBondTerm",
    "TfgPairwiseDistancePotential",
    "TfgPairwiseDistanceTerm",
    "TfgPlanarImproperPotential",
    "TfgPlanarImproperTerm",
    "TfgPotential",
    "TfgStereobondPotential",
    "TfgStereobondTerm",
    "TfgVinaStericPotential",
    "TfgVinaStericTerm",
    "clone_for_grad",
    "contact_guidance_active",
    "contact_guidance_contexts",
    "steering_features",
    "tfg_monte_carlo_noise",
]
