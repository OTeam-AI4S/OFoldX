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

r"""Reusable differentiable loss and restraint terms."""

from __future__ import annotations

from . import allatom, structure
from .allatom import chiral_gradient, chiral_loss, lennard_jones_energy, lennard_jones_gradient
from .cross_entropy import cross_entropy
from .structure import (
    allatom_lddt,
    allatom_lddt_loss,
    angle,
    backbone_bond_geometry_gradient,
    backbone_bond_geometry_loss,
    c6d_loss,
    fape_loss,
    general_fape_loss,
    get_t,
    hydrogen_bond_energy,
    hydrogen_bond_gradient,
    lddt,
    length,
    resolve_equiv_natives,
    resolve_symmetry,
    structure_loss,
    torsion,
    torsion_angle_loss,
)

__all__ = [
    "allatom",
    "allatom_lddt",
    "allatom_lddt_loss",
    "angle",
    "backbone_bond_geometry_gradient",
    "backbone_bond_geometry_loss",
    "c6d_loss",
    "chiral_gradient",
    "chiral_loss",
    "cross_entropy",
    "fape_loss",
    "general_fape_loss",
    "get_t",
    "hydrogen_bond_energy",
    "hydrogen_bond_gradient",
    "lddt",
    "length",
    "lennard_jones_energy",
    "lennard_jones_gradient",
    "resolve_equiv_natives",
    "resolve_symmetry",
    "structure",
    "structure_loss",
    "torsion",
    "torsion_angle_loss",
]
