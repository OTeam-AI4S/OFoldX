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


r"""All-atom reference frames."""

from __future__ import annotations

from torch import Tensor

from ...chemistry.payload import ChemistryProfile
from ...chemistry.profile import get_chem_data
from ..chemistry import is_nucleic_token
from ..geometry import backbone_frame
from .coordinates import reference_frame_coordinates


def rigid_from_3_points(
    N: Tensor,
    Ca: Tensor,
    C: Tensor,
    is_na: Tensor | None = None,
    eps: float = 1e-4,
    profile: ChemistryProfile = ChemistryProfile.ALL_ATOM_CIF_TRP,
) -> tuple[Tensor, Tensor]:
    r"""Compute residue rigid frames from backbone N/CA/C atoms."""
    target_cosine = N.new_full(N.shape[:-1], -0.3616)
    if is_na is not None:
        target_cosine[is_na] = get_chem_data(profile).costgtNA
    return backbone_frame(N, Ca, C, target_cosine, eps)


def idealize_reference_frame(
    seq: Tensor,
    xyz_in: Tensor,
    profile: ChemistryProfile = ChemistryProfile.ALL_ATOM_CIF_TRP,
    *,
    canonical_tokens: bool = False,
) -> Tensor:
    r"""Place the backbone reference atoms on the idealized residue frame."""
    chem = get_chem_data(profile)
    if canonical_tokens:
        nucleic_mask = is_nucleic_token(seq)
    else:
        nucleic_mask = (seq >= chem.NPROTAAS) & (seq <= chem.NNAPROTAAS)
    rotation, translation = rigid_from_3_points(
        xyz_in[..., 0, :], xyz_in[..., 1, :], xyz_in[..., 2, :], nucleic_mask, profile=profile
    )
    return reference_frame_coordinates(
        xyz_in,
        rotation,
        translation,
        nucleic_mask,
        nitrogen=chem.init_N,
        carbon=chem.init_C,
        oxygen1=chem.init_O1,
        oxygen2=chem.init_O2,
    )
