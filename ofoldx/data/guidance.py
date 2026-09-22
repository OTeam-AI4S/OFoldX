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

r"""Tensor inputs and per-example conditions for shared guidance calculations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from torch import Tensor


class TfgFeatures(Protocol):
    r"""Structural interface for static TFG geometry prepared by a model processor."""

    atom_chain: Tensor
    atom_vdw_radius: Tensor
    interchain_bond_index: Tensor
    pairwise_distance_index: Tensor
    pairwise_distance_lower_bound: Tensor
    pairwise_distance_upper_bound: Tensor
    pairwise_distance_is_bond: Tensor
    pairwise_distance_is_angle: Tensor
    experimental_torsion_index: Tensor
    experimental_torsion_force_constant: Tensor
    experimental_torsion_sign: Tensor
    linear_bond_index: Tensor
    chiral_index: Tensor
    chiral_orientation: Tensor
    stereobond_index: Tensor
    stereobond_orientation: Tensor
    planar_improper_index: Tensor


@dataclass(frozen=True)
class ContactGuidanceContext:
    r"""
    Lowered contact and template guidance conditions for one batch row.

    Attributes:
        contact_pair_index: Atom pairs with an upper distance threshold, shape ``(2, M)``.
        contact_threshold: Maximum pair distance in angstroms, shape ``(M,)``.
        contact_union_masks: Masks selecting pair groups evaluated by soft union.
        template_reference: Optional template reference coordinates, shape ``(T, N, 3)``.
        template_reference_mask: Optional template validity weights, shape ``(T, N)``.
        template_frame_index: Optional per-template frame identifiers, shape ``(T, N)``.
        template_threshold: Optional per-template distance thresholds, shape ``(T,)``.
        token_representative_atom_index: Representative atom index for every token.
        atom_to_token: Token index for every atom.
    """

    contact_pair_index: Tensor
    contact_threshold: Tensor
    contact_union_masks: tuple[Tensor, ...]
    template_reference: Tensor | None
    template_reference_mask: Tensor | None
    template_frame_index: Tensor | None
    template_threshold: Tensor | None
    token_representative_atom_index: Tensor
    atom_to_token: Tensor
