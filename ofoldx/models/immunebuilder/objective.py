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

r"""ImmuneBuilder ensemble training objectives.

Implements frame-aligned backbone and heavy-atom FAPE with symmetric side-chain
renaming and a peptide bond-length violation term following Abanades et al.
(*Communications Biology*, 2023).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from ...data import residue_constants

_SYMMETRIC_ATOM14_SWAPS: dict[str, tuple[tuple[str, str], ...]] = {
    "ASP": (("OD1", "OD2"),),
    "GLU": (("OE1", "OE2"),),
    "PHE": (("CD1", "CD2"), ("CE1", "CE2")),
    "TYR": (("CD1", "CD2"), ("CE1", "CE2")),
    "ARG": (("NH1", "NH2"),),
}


def _build_swap_tables() -> tuple[Tensor, Tensor]:
    num_types = residue_constants.NUM_AMINO_ACID_TYPES + 1
    swap_index = np.broadcast_to(np.arange(14, dtype=np.int64), (num_types, 14)).copy()
    is_sym = np.zeros(num_types, dtype=bool)
    for aa_idx, letter in enumerate(residue_constants.AMINO_ACID_ONE_LETTER_CODES):
        three = residue_constants.AMINO_ACID_ONE_TO_THREE[letter]
        if three not in _SYMMETRIC_ATOM14_SWAPS:
            continue
        names = residue_constants.AMINO_ACID_ATOM14_NAMES[three]
        is_sym[aa_idx] = True
        for left, right in _SYMMETRIC_ATOM14_SWAPS[three]:
            li = names.index(left)
            ri = names.index(right)
            swap_index[aa_idx, li] = ri
            swap_index[aa_idx, ri] = li
    return torch.from_numpy(swap_index), torch.from_numpy(is_sym)


_SWAP_INDEX, _IS_SYM = _build_swap_tables()
# ImmuneBuilder atom14 slots: N=0, CA=1, C=2, O=3, CB=4.
_N_SLOT = 0
_CA_SLOT = 1
_C_SLOT = 2


def _backbone_frames_from_atom14(
    coords: Tensor,
    atom_mask: Tensor,
    *,
    eps: float = 1e-8,
) -> tuple[Tensor, Tensor, Tensor]:
    r"""Build backbone rigid frames ``(R, t, valid)`` from atom14 ``(N, CA, C)`` slots."""
    n = coords[:, _N_SLOT, :]
    ca = coords[:, _CA_SLOT, :]
    c = coords[:, _C_SLOT, :]
    valid = atom_mask[:, _N_SLOT].bool() & atom_mask[:, _CA_SLOT].bool() & atom_mask[:, _C_SLOT].bool()
    n = torch.where(valid.unsqueeze(-1), n, torch.zeros_like(n))
    ca = torch.where(valid.unsqueeze(-1), ca, torch.zeros_like(ca))
    c = torch.where(valid.unsqueeze(-1), c, torch.zeros_like(c))
    v1 = c - ca
    v2 = n - ca
    e1 = v1 / torch.sqrt(v1.square().sum(dim=-1, keepdim=True) + eps)
    proj = (e1 * v2).sum(dim=-1, keepdim=True) * e1
    u2 = v2 - proj
    e2 = u2 / torch.sqrt(u2.square().sum(dim=-1, keepdim=True) + eps)
    e3 = torch.linalg.cross(e1, e2, dim=-1)
    rot = torch.stack((e1, e2, e3), dim=-1)
    return rot, ca, valid


def _resolve_symmetry(
    pred_atom14: Tensor,
    pred_mask: Tensor,
    true_atom14: Tensor,
    true_mask: Tensor,
    residue_type_ids: Tensor,
) -> tuple[Tensor, Tensor]:
    r"""Select original or 180°-flipped atom14 truth per residue for symmetric side chains."""
    device = pred_atom14.device
    swap_idx = _SWAP_INDEX.to(device)[residue_type_ids]
    is_sym = _IS_SYM.to(device)[residue_type_ids]
    if not bool(is_sym.any()):
        return true_atom14, true_mask
    alt_pos = torch.gather(true_atom14, 1, swap_idx.unsqueeze(-1).expand(-1, -1, 3))
    alt_mask = torch.gather(true_mask.bool(), 1, swap_idx)
    common = true_mask.bool() & alt_mask & pred_mask.bool()
    swapped_flag = (true_atom14 != alt_pos).any(dim=-1) & common
    anchor_mask = (common & ~swapped_flag).reshape(-1)
    if not bool(anchor_mask.any()):
        return true_atom14, true_mask
    pred_clean = torch.where(common.unsqueeze(-1), pred_atom14.detach(), torch.zeros_like(pred_atom14))
    true_clean = torch.where(true_mask.bool().unsqueeze(-1), true_atom14, torch.zeros_like(true_atom14))
    alt_clean = torch.where(alt_mask.unsqueeze(-1), alt_pos, torch.zeros_like(alt_pos))
    p_anc = pred_clean.reshape(-1, 3)[anchor_mask]
    t_anc = true_clean.reshape(-1, 3)[anchor_mask]
    d_pred = torch.cdist(pred_clean, p_anc.unsqueeze(0).expand(pred_clean.shape[0], -1, -1))
    d_true = torch.cdist(true_clean, t_anc.unsqueeze(0).expand(true_clean.shape[0], -1, -1))
    d_alt = torch.cdist(alt_clean, t_anc.unsqueeze(0).expand(alt_clean.shape[0], -1, -1))
    err_true = ((d_pred - d_true).abs() * swapped_flag.unsqueeze(-1)).sum(dim=(-2, -1))
    err_alt = ((d_pred - d_alt).abs() * swapped_flag.unsqueeze(-1)).sum(dim=(-2, -1))
    use_alt = is_sym & (err_alt < err_true)
    chosen_pos = torch.where(use_alt[:, None, None], alt_pos, true_atom14)
    chosen_mask = torch.where(use_alt[:, None], alt_mask, true_mask.bool())
    return chosen_pos, chosen_mask


def _member_loss(
    pred_coords: Tensor,
    true_coords: Tensor,
    true_mask: Tensor,
    residue_type_ids: Tensor,
    residue_mask: Tensor,
    chain_index: Tensor,
    *,
    clamp_distance: float,
    length_scale: float,
    bond_weight: float,
    ideal_cn_length: float,
    cn_tolerance: float,
    eps: float = 1e-4,
) -> Tensor:
    r"""Score one ensemble member ``(N, 14, 3)`` against aligned atom14 truth."""
    pred_finite = torch.isfinite(pred_coords).all(dim=-1)
    safe_pred = torch.where(pred_finite.unsqueeze(-1), pred_coords, torch.zeros_like(pred_coords))
    valid_atom = true_mask.bool() & pred_finite & residue_mask.bool().unsqueeze(-1)
    safe_true = torch.where(true_mask.bool().unsqueeze(-1), true_coords, torch.zeros_like(true_coords))

    ren_true, ren_mask = _resolve_symmetry(safe_pred, pred_finite, safe_true, true_mask.bool(), residue_type_ids)
    valid_atom = ren_mask & pred_finite & residue_mask.bool().unsqueeze(-1)
    safe_true = torch.where(valid_atom.unsqueeze(-1), ren_true, torch.zeros_like(ren_true))

    pred_rot, pred_trans, p_frame_ok = _backbone_frames_from_atom14(
        safe_pred, pred_finite & residue_mask.bool().unsqueeze(-1)
    )
    true_rot, true_trans, t_frame_ok = _backbone_frames_from_atom14(safe_true, valid_atom)
    frame_ok = p_frame_ok & t_frame_ok

    if bool(frame_ok.any()) and bool(valid_atom.any()):
        p_rot = pred_rot[frame_ok]
        p_t = pred_trans[frame_ok]
        t_rot = true_rot[frame_ok]
        t_t = true_trans[frame_ok]
        p_pts = safe_pred[valid_atom]
        t_pts = safe_true[valid_atom]
        local_p = torch.einsum("fji,faj->fai", p_rot, p_pts.unsqueeze(0) - p_t.unsqueeze(1))
        local_t = torch.einsum("fji,faj->fai", t_rot, t_pts.unsqueeze(0) - t_t.unsqueeze(1))
        dist = torch.sqrt((local_p - local_t).square().sum(dim=-1) + eps)
        fape = (dist.clamp(max=clamp_distance) / length_scale).mean()
    else:
        fape = safe_pred.sum() * 0.0

    # Peptide bond-length violation between consecutive residues on the same chain.
    if bond_weight > 0 and safe_pred.shape[0] > 1:
        same_chain = chain_index[:-1] == chain_index[1:]
        pair_ok = (
            same_chain
            & residue_mask[:-1].bool()
            & residue_mask[1:].bool()
            & pred_finite[:-1, _C_SLOT]
            & pred_finite[1:, _N_SLOT]
        )
        if bool(pair_ok.any()):
            c_pts = safe_pred[:-1, _C_SLOT, :][pair_ok]
            n_pts = safe_pred[1:, _N_SLOT, :][pair_ok]
            cn_len = torch.sqrt((c_pts - n_pts).square().sum(dim=-1) + 1e-8)
            cn_violation = torch.clamp((cn_len - ideal_cn_length).abs() - cn_tolerance, min=0.0).mean()
        else:
            cn_violation = safe_pred.sum() * 0.0
        return fape + bond_weight * cn_violation
    return fape


def immunebuilder_loss(
    output: Any,
    target: Any,
    *,
    clamp_distance: float = 10.0,
    length_scale: float = 10.0,
    bond_weight: float = 1.0,
    ideal_cn_length: float = 1.329,
    cn_tolerance: float = 0.02,
    eps: float = 1e-4,
) -> Tensor:
    r"""
    Compute the ensemble-averaged ImmuneBuilder training loss.

    Handles both dense ``(B, M, N, 14, 3)`` outputs and ragged ``NestedTensor``
    outputs with per-target ``(M, N_i, 14, 3)`` elements.

    Provenance:
        Follows the clamped FAPE and peptide-bond violation formulation of
        Abanades et al. (*Communications Biology*, 2023).
    """
    coords = output.coordinates
    batch_size = int(coords.shape[0])
    device = coords.device
    loss_dtype = torch.promote_types(coords.dtype, torch.float32)
    batch_losses: list[Tensor] = []

    with torch.autocast(device_type=device.type, enabled=False):
        for i in range(batch_size):
            item_coords = coords[i].to(loss_dtype)  # (M, N_i, 14, 3)
            true_atom14 = target.atom14_positions[i].to(device=device, dtype=loss_dtype)
            true_mask = target.atom14_mask[i].to(device=device).bool()
            res_types = (
                target.residue_type_ids[i].to(device=device).long().clamp(0, residue_constants.NUM_AMINO_ACID_TYPES)
            )
            res_mask = target.residue_mask[i].to(device=device).bool()
            chain_idx = target.chain_index[i].to(device=device).long()
            num_members = int(item_coords.shape[0])
            member_losses = [
                _member_loss(
                    item_coords[m],
                    true_atom14,
                    true_mask,
                    res_types,
                    res_mask,
                    chain_idx,
                    clamp_distance=clamp_distance,
                    length_scale=length_scale,
                    bond_weight=bond_weight,
                    ideal_cn_length=ideal_cn_length,
                    cn_tolerance=cn_tolerance,
                    eps=eps,
                )
                for m in range(num_members)
            ]
            batch_losses.append(torch.stack(member_losses).mean())
    return torch.stack(batch_losses).mean().to(coords.dtype)


class ImmuneBuilderLoss(nn.Module):
    r"""
    Frame-aligned heavy-atom FAPE and peptide-bond violation objective averaged
    over ImmuneBuilder ensemble members.

    Provenance:
        Follows Abanades et al. (*Communications Biology*, 2023).
    """

    def __init__(
        self,
        *,
        clamp_distance: float = 10.0,
        length_scale: float = 10.0,
        bond_weight: float = 1.0,
        ideal_cn_length: float = 1.329,
        cn_tolerance: float = 0.02,
        eps: float = 1e-4,
    ) -> None:
        super().__init__()
        self.clamp_distance = clamp_distance
        self.length_scale = length_scale
        self.bond_weight = bond_weight
        self.ideal_cn_length = ideal_cn_length
        self.cn_tolerance = cn_tolerance
        self.eps = eps

    def forward(self, output: Any, target: Any) -> Tensor:
        return immunebuilder_loss(
            output,
            target,
            clamp_distance=self.clamp_distance,
            length_scale=self.length_scale,
            bond_weight=self.bond_weight,
            ideal_cn_length=self.ideal_cn_length,
            cn_tolerance=self.cn_tolerance,
            eps=self.eps,
        )
