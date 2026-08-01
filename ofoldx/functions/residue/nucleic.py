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


r"""Nucleic-acid reference frames."""

from __future__ import annotations

import torch
from torch import Tensor

from ...chemistry.payload import ChemistryProfile
from ...chemistry.profile import C_IDEAL, N_IDEAL, OP1_IDEAL, OP2_IDEAL, get_chem_data
from ..atom.coordinates import reference_frame_coordinates
from ..chemistry import is_nucleic_token
from ..geometry import backbone_frame


def rigid_from_3_points(
    N: Tensor,
    Ca: Tensor,
    C: Tensor,
    is_na: Tensor | None = None,
    eps: float = 1e-8,
) -> tuple[Tensor, Tensor]:
    r"""Construct residue rigid frames from backbone N, CA, and C coordinates."""
    target_cosine = N.new_full(N.shape[:-1], -0.3616)
    if is_na is not None:
        target_cosine = torch.where(is_na, torch.full_like(target_cosine, -0.4929), target_cosine)
    return backbone_frame(N, Ca, C, target_cosine, eps)


def idealize_reference_frame(seq: Tensor, xyz_in: Tensor) -> Tensor:
    r"""Place backbone reference atoms on the idealized residue frame."""
    nucleic_mask = is_nucleic_token(seq)
    rotation, translation = rigid_from_3_points(xyz_in[..., 0, :], xyz_in[..., 1, :], xyz_in[..., 2, :], nucleic_mask)
    return reference_frame_coordinates(
        xyz_in,
        rotation,
        translation,
        nucleic_mask,
        nitrogen=N_IDEAL,
        carbon=C_IDEAL,
        oxygen1=OP1_IDEAL,
        oxygen2=OP2_IDEAL,
    )


def get_frames(
    xyz_in: Tensor,
    xyz_mask: Tensor,
    seq: Tensor,
    frame_indices: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    r"""Resolve per-token frame atom indices and their validity mask."""
    if frame_indices is None:
        frame_indices = get_chem_data(ChemistryProfile.NUCLEIC_ACID).frame_indices.to(device=seq.device)
    batch_size, num_tokens = xyz_in.shape[:2]
    frames = frame_indices[seq]
    frame_mask = frames[..., 0] != frames[..., 1]
    gathered = torch.gather(xyz_mask, 2, frames.reshape(batch_size, num_tokens, -1)).reshape(
        batch_size, num_tokens, -1, 3
    )
    frame_mask = frame_mask * torch.all(gathered, dim=-1)
    return frames, frame_mask
