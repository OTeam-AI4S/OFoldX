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

r"""Tensor operations for compact protein residue coordinates."""

from __future__ import annotations

import torch
from torch import Tensor

from ...chemistry.profile import aa2num, cos_ideal_NCAC
from ..geometry import make_axis_rotation, make_rotation_x, make_rotation_z, virtual_beta_carbon


def rigid_from_3_points(
    N: Tensor, Ca: Tensor, C: Tensor, non_ideal: bool = False, eps: float = 1e-8
) -> tuple[Tensor, Tensor]:
    r"""Return rigid local frames and origins defined by N/CA/C coordinates."""
    batch_size, num_residues = N.shape[:2]
    v1 = C - Ca
    v2 = N - Ca
    e1 = v1 / (torch.norm(v1, dim=-1, keepdim=True) + eps)
    u2 = v2 - (torch.einsum("bli,bli->bl", e1, v2)[..., None] * e1)
    e2 = u2 / (torch.norm(u2, dim=-1, keepdim=True) + eps)
    e3 = torch.cross(e1, e2, dim=-1)
    rotation = torch.cat([e1[..., None], e2[..., None], e3[..., None]], dim=-1)
    if non_ideal:
        v2n = v2 / (torch.norm(v2, dim=-1, keepdim=True) + eps)
        reference_cosine = torch.clamp(torch.sum(e1 * v2n, dim=-1), min=-1.0, max=1.0)
        target_cosine = cos_ideal_NCAC.item()
        double_angle_cosine = torch.clamp(
            reference_cosine * target_cosine
            + torch.sqrt((1 - reference_cosine * reference_cosine) * (1 - target_cosine * target_cosine) + eps),
            min=-1.0,
            max=1.0,
        )
        cosine = torch.sqrt(0.5 * (1 + double_angle_cosine) + eps)
        sine = torch.sign(target_cosine - reference_cosine) * torch.sqrt(1 - 0.5 * (1 + double_angle_cosine) + eps)
        correction = torch.eye(3, device=N.device, dtype=N.dtype).repeat(batch_size, num_residues, 1, 1)
        correction[:, :, 0, 0] = cosine
        correction[:, :, 0, 1] = -sine
        correction[:, :, 1, 0] = sine
        correction[:, :, 1, 1] = cosine
        rotation = torch.einsum("blij,bljk->blik", rotation, correction)
    return rotation, Ca


def get_cb(coordinates: Tensor) -> Tensor:
    r"""Reconstruct virtual C-beta coordinates from the first three atom slots."""
    return virtual_beta_carbon(coordinates[:, :, 0], coordinates[:, :, 1], coordinates[:, :, 2])


def build_all_atom(
    chemistry_rows: Tensor,
    backbone_coordinates: Tensor,
    torsions: Tensor,
    *,
    base_indices: Tensor,
    base_transforms: Tensor,
    base_coordinates: Tensor,
    non_ideal: bool = False,
    include_hydrogens: bool = True,
) -> tuple[Tensor, Tensor]:
    r"""Return the rigid frames and coordinates for each compact protein chemistry row."""
    batch_size, num_residues = backbone_coordinates.shape[:2]
    rotations, translations = rigid_from_3_points(
        backbone_coordinates[..., 0, :],
        backbone_coordinates[..., 1, :],
        backbone_coordinates[..., 2, :],
        non_ideal=non_ideal,
    )
    backbone_frame = torch.eye(4, device=rotations.device, dtype=rotations.dtype).repeat(batch_size, num_residues, 1, 1)
    backbone_frame[:, :, :3, :3] = rotations
    backbone_frame[:, :, :3, 3] = translations
    base_transforms = base_transforms.to(backbone_coordinates)
    base_coordinates = base_coordinates.to(backbone_coordinates)

    def rotate_frame(frame: Tensor, index: int) -> Tensor:
        return torch.einsum(
            "brij,brjk,brkl->bril",
            frame,
            base_transforms[chemistry_rows, index],
            make_rotation_x(torsions[:, :, index]),
        )

    omega_frame = rotate_frame(backbone_frame, 0)
    phi_frame = rotate_frame(backbone_frame, 1)
    psi_frame = rotate_frame(backbone_frame, 2)
    local_coordinates = base_coordinates[chemistry_rows]
    midpoint = 0.5 * (local_coordinates[:, :, 2, :3] + local_coordinates[:, :, 0, :3])
    alpha_carbon = local_coordinates[:, :, 1, :3]
    beta_carbon = local_coordinates[:, :, 4, :3]
    axis1 = (beta_carbon - alpha_carbon).cross(midpoint - alpha_carbon, dim=-1)
    axis1 = axis1 / (torch.linalg.norm(axis1, dim=-1, keepdim=True) + 1e-8)
    direction = local_coordinates[:, :, 2, :3] - local_coordinates[:, :, 0, :3]
    projection = torch.sum(direction * midpoint, dim=-1, keepdim=True) / torch.sum(
        midpoint * midpoint, dim=-1, keepdim=True
    )
    perpendicular = direction - projection * midpoint
    axis2 = (beta_carbon - alpha_carbon).cross(perpendicular, dim=-1)
    axis2 = axis2 / (torch.linalg.norm(axis2, dim=-1, keepdim=True) + 1e-8)
    first_rotation = make_axis_rotation(torsions[:, :, 7, :], axis1)
    second_rotation = make_axis_rotation(torsions[:, :, 8, :], axis2)
    beta_frame = torch.einsum("brij,brjk,brkl->bril", backbone_frame, first_rotation, second_rotation)
    chi1_frame = torch.einsum(
        "brij,brjk,brkl,brlm->brim",
        beta_frame,
        base_transforms[chemistry_rows, 3],
        make_rotation_x(torsions[:, :, 3, :]),
        make_rotation_z(torsions[:, :, 9, :]),
    )
    chi2_frame = rotate_frame(chi1_frame, 4)
    chi3_frame = rotate_frame(chi2_frame, 5)
    chi4_frame = rotate_frame(chi3_frame, 6)
    transforms = torch.stack(
        (backbone_frame, omega_frame, phi_frame, psi_frame, chi1_frame, chi2_frame, chi3_frame, chi4_frame, beta_frame),
        dim=2,
    )
    frame_indices = base_indices.to(device=chemistry_rows.device)[chemistry_rows]
    gathered = transforms.gather(2, frame_indices[..., None, None].expand(-1, -1, -1, 4, 4))
    coordinates = torch.einsum("brtij,brtj->brti", gathered, local_coordinates)
    return (transforms, coordinates[..., :3]) if include_hydrogens else (transforms, coordinates[..., :14, :3])


def resolve_source_sequence(
    sequence_tokens: Tensor,
    canonical_to_source: Tensor | None,
    *,
    source_ids: bool = False,
) -> Tensor:
    r"""Translate canonical token ids to the compact source vocabulary when configured."""
    if canonical_to_source is None:
        return sequence_tokens
    sequence_tokens = sequence_tokens.to(device=canonical_to_source.device, dtype=torch.long)
    if source_ids:
        source_size = int(canonical_to_source.max().item()) + 1
        return sequence_tokens.clamp(0, max(source_size - 1, 0))
    valid_tokens = (sequence_tokens >= 0) & (sequence_tokens < canonical_to_source.shape[0])
    chemistry_rows = canonical_to_source[sequence_tokens.clamp(0, canonical_to_source.shape[0] - 1)]
    return torch.where(valid_tokens, chemistry_rows, torch.full_like(sequence_tokens, aa2num["UNK"]))
