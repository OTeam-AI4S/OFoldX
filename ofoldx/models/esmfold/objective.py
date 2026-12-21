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

r"""ESMFold v1 training objectives.

Structure, side-chain, torsion, distogram, pLDDT, and PAE/pTM terms follow
ESMFold (Lin et al., *Science* 2023) and the reference OpenFold loss
formulation (``openfold/utils/loss.py``, Apache-2.0, AlQuraishi Laboratory /
Columbia University).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from ...data import residue_constants
from ...functions.geometry import (
    atom37_to_torsion_angles,
    torsion_angles_to_frames,
    unit_quaternion_to_rotation,
)
from ...functions.losses.cross_entropy import cross_entropy

_SYMMETRIC_ATOM14_SWAPS: dict[str, tuple[tuple[str, str], ...]] = {
    "ASP": (("OD1", "OD2"),),
    "GLU": (("OE1", "OE2"),),
    "PHE": (("CD1", "CD2"), ("CE1", "CE2")),
    "TYR": (("CD1", "CD2"), ("CE1", "CE2")),
    "ARG": (("NH1", "NH2"),),
}


def _build_protein_tables() -> dict[str, Tensor]:
    num_types = residue_constants.NUM_AMINO_ACID_TYPES + 1
    swap_index = np.broadcast_to(np.arange(14, dtype=np.int64), (num_types, 14)).copy()
    is_sym = np.zeros(num_types, dtype=bool)
    atom14_to_atom37 = np.zeros((num_types, 14), dtype=np.int64)
    atom14_exists = np.zeros((num_types, 14), dtype=bool)
    for aa_idx, letter in enumerate(residue_constants.AMINO_ACID_ONE_LETTER_CODES):
        three = residue_constants.AMINO_ACID_ONE_TO_THREE[letter]
        names = residue_constants.AMINO_ACID_ATOM14_NAMES[three]
        for slot, name in enumerate(names):
            if name:
                atom14_to_atom37[aa_idx, slot] = residue_constants.atom_order[name]
                atom14_exists[aa_idx, slot] = True
        if three in _SYMMETRIC_ATOM14_SWAPS:
            is_sym[aa_idx] = True
            for left, right in _SYMMETRIC_ATOM14_SWAPS[three]:
                li = names.index(left)
                ri = names.index(right)
                swap_index[aa_idx, li] = ri
                swap_index[aa_idx, ri] = li
    unknown = ((0.0, 0.0, 0.0, 0.0),)
    return {
        "atom14_swap_index": torch.from_numpy(swap_index),
        "is_symmetric_res": torch.from_numpy(is_sym),
        "atom14_to_atom37": torch.from_numpy(atom14_to_atom37),
        "atom14_exists": torch.from_numpy(atom14_exists),
        "default_frames": torch.from_numpy(residue_constants.AMINO_ACID_RIGID_GROUP_DEFAULT_FRAME),
        "chi_atom_indices": torch.from_numpy(residue_constants.AMINO_ACID_CHI_ATOM_INDICES),
        "chi_angles_mask": torch.tensor((*residue_constants.chi_angles_mask, *unknown), dtype=torch.bool),
        "chi_pi_periodic": torch.tensor((*residue_constants.chi_pi_periodic, *unknown), dtype=torch.bool),
    }


_TABLES = _build_protein_tables()
_N_IDX = residue_constants.atom_order["N"]
_CA_IDX = residue_constants.atom_order["CA"]
_C_IDX = residue_constants.atom_order["C"]
_CB_IDX = residue_constants.atom_order["CB"]
_GLY_TYPE = residue_constants.AMINO_ACID_ONE_LETTER_CODES.index("G")


def _backbone_frames_from_atoms(
    atom37_pos: Tensor,
    atom37_mask: Tensor,
    *,
    eps: float = 1e-8,
) -> tuple[Tensor, Tensor, Tensor]:
    n = atom37_pos[:, _N_IDX, :]
    ca = atom37_pos[:, _CA_IDX, :]
    c = atom37_pos[:, _C_IDX, :]
    valid = atom37_mask[:, _N_IDX].bool() & atom37_mask[:, _CA_IDX].bool() & atom37_mask[:, _C_IDX].bool()
    n = torch.where(valid.unsqueeze(-1), n, torch.zeros_like(n))
    ca = torch.where(valid.unsqueeze(-1), ca, torch.zeros_like(ca))
    c = torch.where(valid.unsqueeze(-1), c, torch.zeros_like(c))
    v1 = c - ca
    v2 = n - ca
    e1 = v1 / torch.sqrt(v1.square().sum(dim=-1, keepdim=True) + eps)
    u2 = v2 - (e1 * v2).sum(dim=-1, keepdim=True) * e1
    e2 = u2 / torch.sqrt(u2.square().sum(dim=-1, keepdim=True) + eps)
    e3 = torch.linalg.cross(e1, e2, dim=-1)
    return torch.stack((e1, e2, e3), dim=-1), ca, valid


def _resolve_atom14_symmetry(
    pred_atom14: Tensor,
    true_atom14: Tensor,
    true_mask: Tensor,
    residue_type_ids: Tensor,
) -> tuple[Tensor, Tensor]:
    device = pred_atom14.device
    swap_idx = _TABLES["atom14_swap_index"].to(device)[residue_type_ids]
    is_sym = _TABLES["is_symmetric_res"].to(device)[residue_type_ids]
    if not bool(is_sym.any()):
        return true_atom14, true_mask
    alt_pos = torch.gather(true_atom14, 1, swap_idx.unsqueeze(-1).expand(-1, -1, 3))
    alt_mask = torch.gather(true_mask.bool(), 1, swap_idx)
    common = true_mask.bool() & alt_mask
    swapped_flag = (true_atom14 != alt_pos).any(dim=-1) & common
    anchor_mask = (common & ~swapped_flag).reshape(-1)
    if not bool(anchor_mask.any()):
        return true_atom14, true_mask
    pred_clean = torch.where(true_mask.bool().unsqueeze(-1), pred_atom14.detach(), torch.zeros_like(pred_atom14))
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


def _atom14_to_atom37_single(
    atom14_pos: Tensor, atom14_mask: Tensor, residue_type_ids: Tensor
) -> tuple[Tensor, Tensor]:
    device = atom14_pos.device
    num_res = atom14_pos.shape[0]
    map_idx = _TABLES["atom14_to_atom37"].to(device)[residue_type_ids]
    exists = _TABLES["atom14_exists"].to(device)[residue_type_ids] & atom14_mask.bool()
    out_pos = atom14_pos.new_zeros((num_res, residue_constants.NUM_ATOM_TYPES, 3))
    out_mask = torch.zeros((num_res, residue_constants.NUM_ATOM_TYPES), dtype=torch.bool, device=device)
    rows = torch.arange(num_res, device=device).unsqueeze(-1).expand_as(map_idx)
    if bool(exists.any()):
        out_pos[rows[exists], map_idx[exists]] = atom14_pos[exists]
        out_mask[rows[exists], map_idx[exists]] = True
    return out_pos, out_mask


def esmfold_loss(
    output: Any,
    target: Any,
    *,
    structure_weight: float = 1.0,
    backbone_weight: float = 0.5,
    sidechain_weight: float = 0.5,
    chi_weight: float = 0.5,
    angle_norm_weight: float = 0.02,
    distogram_weight: float = 0.3,
    plddt_weight: float = 0.01,
    pae_weight: float = 0.1,
    intra_chain_clamp: float = 10.0,
    inter_chain_clamp: float = 30.0,
    max_pae_bin: float = 31.0,
    eps: float = 1e-4,
    backend: str = "auto",
) -> Tensor:
    r"""
    Compute the composite ESMFold v1 training loss (dense or ragged ``NestedTensor``).

    Provenance:
        Follows ESMFold (Lin et al., *Science* 2023) and OpenFold
        ``openfold/utils/loss.py`` (Apache-2.0).
    """
    batch_size = int(output.coordinates.shape[0])
    device = output.coordinates.device
    loss_dtype = torch.promote_types(output.coordinates.dtype, torch.float32)
    item_losses: list[Tensor] = []

    for i in range(batch_size):
        frames_i = output.frames[i].to(loss_dtype)  # (S, L, 7)
        sc_frames_i = output.sidechain_frames[i].to(loss_dtype)  # (S, L, 8, 4, 4)
        pred_atom14_i = output.coordinates[i].to(loss_dtype)  # (L, 14, 3)
        sc_angles_i = output.sidechain_angles[i].to(loss_dtype)  # (S, L, 7, 2)
        sc_unnorm_i = output.sidechain_unnormalized_angles[i].to(loss_dtype)
        dist_logits_i = output.distogram_logits[i].to(loss_dtype)
        plddt_logits_i = output.plddt_logits[i].to(loss_dtype)  # (L, 37, K_plddt)
        pae_logits_i = output.pae_logits[i].to(loss_dtype)

        true_atom14_i = target.atom14_positions[i].to(device=device, dtype=loss_dtype)
        true_atom14_mask_i = target.atom14_mask[i].to(device=device).bool()
        true_atom37_i = target.atom37_positions[i].to(device=device, dtype=loss_dtype)
        true_atom37_mask_i = target.atom37_mask[i].to(device=device).bool()
        res_types_i = (
            target.residue_type_ids[i].to(device=device).long().clamp(0, residue_constants.NUM_AMINO_ACID_TYPES)
        )
        res_mask_i = target.residue_mask[i].to(device=device).bool()
        chain_idx_i = target.chain_index[i].to(device=device).long()

        with torch.autocast(device_type=device.type, enabled=False):
            quat = frames_i[..., :4]
            quat = quat / torch.sqrt(quat.square().sum(dim=-1, keepdim=True) + 1e-8)
            pred_rot = unit_quaternion_to_rotation(quat)
            pred_trans = frames_i[..., 4:7]
            true_rot, true_trans, bb_valid = _backbone_frames_from_atoms(true_atom37_i, true_atom37_mask_i)
            bb_mask = res_mask_i & bb_valid
            pair_mask = bb_mask[:, None] & bb_mask[None, :]
            if bool(pair_mask.any()):
                diff_p = pred_trans.unsqueeze(1) - pred_trans.unsqueeze(2)
                diff_t = true_trans.unsqueeze(0) - true_trans.unsqueeze(1)
                local_p = torch.einsum("knji,knmj->knmi", pred_rot, diff_p)
                local_t = torch.einsum("nji,nmj->nmi", true_rot, diff_t)
                dist = torch.sqrt((local_p - local_t.unsqueeze(0)).square().sum(dim=-1) + eps)
                same_chain = chain_idx_i[:, None] == chain_idx_i[None, :]
                clamp = torch.where(same_chain, dist.new_tensor(intra_chain_clamp), dist.new_tensor(inter_chain_clamp))
                clamped = torch.minimum(dist, clamp) / 10.0
                bb_fape = (
                    (clamped * pair_mask.unsqueeze(0).to(clamped.dtype)).sum(dim=(-2, -1))
                    / pair_mask.sum().clamp_min(1).to(clamped.dtype)
                ).mean()
            else:
                bb_fape = pred_trans.sum() * 0.0

            ren_atom14, ren_atom14_mask = _resolve_atom14_symmetry(
                pred_atom14_i, true_atom14_i, true_atom14_mask_i, res_types_i
            )
            ren_atom37, ren_atom37_mask = _atom14_to_atom37_single(ren_atom14, ren_atom14_mask, res_types_i)
            chi_atom_indices = _TABLES["chi_atom_indices"].to(device)[res_types_i]
            chi_angles_mask = _TABLES["chi_angles_mask"].to(device)[res_types_i]
            chi_pi_periodic = _TABLES["chi_pi_periodic"].to(device)[res_types_i]
            true_tor, alt_tor, tor_mask = atom37_to_torsion_angles(
                ren_atom37,
                ren_atom37_mask,
                chi_atom_indices=chi_atom_indices,
                chi_angles_mask=chi_angles_mask,
                chi_pi_periodic=chi_pi_periodic,
            )
            default_frames = _TABLES["default_frames"].to(device=device, dtype=loss_dtype)[res_types_i]
            rig_rot, rig_trans = torsion_angles_to_frames(
                true_rot, true_trans, true_tor.to(loss_dtype), default_frames=default_frames
            )
            true_sc_frames = rig_rot.new_zeros((*rig_rot.shape[:-2], 4, 4))
            true_sc_frames[..., :3, :3] = rig_rot
            true_sc_frames[..., :3, 3] = rig_trans
            true_sc_frames[..., 3, 3] = 1.0

            rigid_exists = tor_mask.new_zeros((res_types_i.shape[0], 8), dtype=torch.bool)
            rigid_exists[:, 0] = bb_mask
            rigid_exists[:, 1:8] = tor_mask.bool() & res_mask_i.unsqueeze(-1)
            f_mask = rigid_exists.reshape(-1)
            a_mask = (ren_atom14_mask & res_mask_i.unsqueeze(-1)).reshape(-1)
            if bool(f_mask.any()) and bool(a_mask.any()):
                p_r = sc_frames_i[-1, :, :, :3, :3].reshape(-1, 3, 3)[f_mask]
                p_t = sc_frames_i[-1, :, :, :3, 3].reshape(-1, 3)[f_mask]
                t_r = true_sc_frames[..., :3, :3].reshape(-1, 3, 3)[f_mask]
                t_t = true_sc_frames[..., :3, 3].reshape(-1, 3)[f_mask]
                p_pts = pred_atom14_i.reshape(-1, 3)[a_mask]
                t_pts = ren_atom14.reshape(-1, 3)[a_mask]
                lp = torch.einsum("fji,faj->fai", p_r, p_pts.unsqueeze(0) - p_t.unsqueeze(1))
                lt = torch.einsum("fji,faj->fai", t_r, t_pts.unsqueeze(0) - t_t.unsqueeze(1))
                sc_fape = (torch.sqrt((lp - lt).square().sum(dim=-1) + eps).clamp(max=10.0) / 10.0).mean()
            else:
                sc_fape = pred_atom14_i.sum() * 0.0

            chi_mask = tor_mask[:, 3:].bool() & res_mask_i.unsqueeze(-1)
            if bool(chi_mask.any()):
                pred_chi = sc_angles_i[-1, :, 3:, :]
                pred_u = sc_unnorm_i[-1, :, 3:, :]
                err = torch.minimum(
                    (pred_chi - true_tor[:, 3:, :]).square().sum(dim=-1),
                    (pred_chi - alt_tor[:, 3:, :]).square().sum(dim=-1),
                )
                denom = chi_mask.sum().clamp_min(1).to(err.dtype)
                chi_term = (err * chi_mask.to(err.dtype)).sum() / denom
                unorm = torch.sqrt(pred_u.square().sum(dim=-1) + 1e-6)
                chi_term = chi_term + angle_norm_weight * (
                    ((unorm - 1.0).abs() * chi_mask.to(unorm.dtype)).sum() / denom
                )
            else:
                chi_term = sc_angles_i.sum() * 0.0

            # PAE / pTM cross-entropy.
            if bool(pair_mask.any()):
                num_pae = int(pae_logits_i.shape[-1])
                with torch.no_grad():
                    pr = pred_rot[-1].detach().float()
                    pt = pred_trans[-1].detach().float()
                    tr = true_rot.detach().float()
                    tt = true_trans.detach().float()
                    lp = torch.einsum("nji,nmj->nmi", pr, pt.unsqueeze(0) - pt.unsqueeze(1))
                    lt = torch.einsum("nji,nmj->nmi", tr, tt.unsqueeze(0) - tt.unsqueeze(1))
                    pae_err = torch.sqrt((lp - lt).square().sum(dim=-1) + 1e-8)
                    bounds = torch.linspace(0.0, max_pae_bin, num_pae - 1, device=device, dtype=pae_err.dtype)
                    pae_labels = (pae_err.unsqueeze(-1) > bounds).sum(dim=-1).long()
                safe_pae = torch.where(pair_mask.unsqueeze(-1), pae_logits_i, torch.zeros_like(pae_logits_i))
                pae_ce = cross_entropy(safe_pae, pae_labels, backend=backend)
                pae_term = (pae_ce * pair_mask.to(pae_ce.dtype)).sum() / pair_mask.sum().clamp_min(1).to(pae_ce.dtype)
            else:
                pae_term = pae_logits_i.sum() * 0.0

        # Pseudo-beta distogram CE.
        is_gly = res_types_i == _GLY_TYPE
        pb = torch.where(is_gly.unsqueeze(-1), true_atom37_i[:, _CA_IDX, :], true_atom37_i[:, _CB_IDX, :])
        pb_mask = torch.where(is_gly, true_atom37_mask_i[:, _CA_IDX], true_atom37_mask_i[:, _CB_IDX]) & res_mask_i
        pb_pair = pb_mask[:, None] & pb_mask[None, :]
        if bool(pb_pair.any()):
            num_dist = int(dist_logits_i.shape[-1])
            with torch.no_grad():
                dists = torch.cdist(pb.float(), pb.float())
                bounds = torch.linspace(2.3125, 21.6875, num_dist - 1, device=device, dtype=dists.dtype)
                dist_labels = (dists.unsqueeze(-1) > bounds).sum(dim=-1).long()
            safe_dist = torch.where(pb_pair.unsqueeze(-1), dist_logits_i, torch.zeros_like(dist_logits_i))
            dist_ce = cross_entropy(safe_dist, dist_labels, backend=backend)
            dist_term = (dist_ce * pb_pair.to(dist_ce.dtype)).sum() / pb_pair.sum().clamp_min(1).to(dist_ce.dtype)
        else:
            dist_term = dist_logits_i.sum() * 0.0

        # Per-atom atom37 pLDDT CE against detached atom37 CA-referenced lDDT.
        pred_atom37_i, _ = _atom14_to_atom37_single(pred_atom14_i, ren_atom14_mask, res_types_i)
        valid_a37 = true_atom37_mask_i & res_mask_i.unsqueeze(-1)
        ca_mask = valid_a37[:, _CA_IDX]
        if int(ca_mask.sum()) >= 2:
            num_plddt = int(plddt_logits_i.shape[-1])
            with torch.no_grad():
                p_ca = pred_atom37_i[:, _CA_IDX, :].detach().float()
                t_ca = true_atom37_i[:, _CA_IDX, :].detach().float()
                d_pred = torch.cdist(p_ca, p_ca)
                d_true = torch.cdist(t_ca, t_ca)
                off_diag = ~torch.eye(p_ca.shape[0], dtype=torch.bool, device=device)
                pm = ca_mask[:, None] & ca_mask[None, :] & off_diag & (d_true < 15.0)
                err = (d_pred - d_true).abs()
                within = 0.25 * ((err < 0.5).float() + (err < 1.0).float() + (err < 2.0).float() + (err < 4.0).float())
                cnt = pm.sum(dim=-1)
                ca_lddt = (within * pm.float()).sum(dim=-1) / cnt.clamp_min(1)
                labels_res = torch.floor(ca_lddt * num_plddt).long().clamp(0, num_plddt - 1)
                labels_a37 = labels_res.unsqueeze(-1).expand(-1, plddt_logits_i.shape[1])
                plddt_scope = valid_a37 & (cnt > 0).unsqueeze(-1)
            if bool(plddt_scope.any()):
                safe_p = torch.where(plddt_scope.unsqueeze(-1), plddt_logits_i, torch.zeros_like(plddt_logits_i))
                p_ce = cross_entropy(safe_p, labels_a37, backend=backend)
                plddt_term = (p_ce * plddt_scope.to(p_ce.dtype)).sum() / plddt_scope.sum().clamp_min(1).to(p_ce.dtype)
            else:
                plddt_term = plddt_logits_i.sum() * 0.0
        else:
            plddt_term = plddt_logits_i.sum() * 0.0

        struct_loss = backbone_weight * bb_fape + sidechain_weight * sc_fape
        item_losses.append(
            structure_weight * struct_loss
            + chi_weight * chi_term
            + distogram_weight * dist_term
            + plddt_weight * plddt_term
            + pae_weight * pae_term
        )

    return torch.stack(item_losses).mean().to(output.coordinates.dtype)


class EsmFoldLoss(nn.Module):
    r"""
    Composite ESMFold v1 training objective combining trajectory FAPE,
    side-chain FAPE with symmetric atom14 renaming, torsion angles, distogram,
    per-atom pLDDT, and PAE/pTM losses.

    Provenance:
        Follows ESMFold (Lin et al., *Science* 2023) and OpenFold
        ``openfold/utils/loss.py`` (Apache-2.0).
    """

    def __init__(
        self,
        *,
        structure_weight: float = 1.0,
        backbone_weight: float = 0.5,
        sidechain_weight: float = 0.5,
        chi_weight: float = 0.5,
        angle_norm_weight: float = 0.02,
        distogram_weight: float = 0.3,
        plddt_weight: float = 0.01,
        pae_weight: float = 0.1,
        intra_chain_clamp: float = 10.0,
        inter_chain_clamp: float = 30.0,
        max_pae_bin: float = 31.0,
        eps: float = 1e-4,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.structure_weight = structure_weight
        self.backbone_weight = backbone_weight
        self.sidechain_weight = sidechain_weight
        self.chi_weight = chi_weight
        self.angle_norm_weight = angle_norm_weight
        self.distogram_weight = distogram_weight
        self.plddt_weight = plddt_weight
        self.pae_weight = pae_weight
        self.intra_chain_clamp = intra_chain_clamp
        self.inter_chain_clamp = inter_chain_clamp
        self.max_pae_bin = max_pae_bin
        self.eps = eps
        self.backend = backend

    def forward(self, output: Any, target: Any) -> Tensor:
        return esmfold_loss(
            output,
            target,
            structure_weight=self.structure_weight,
            backbone_weight=self.backbone_weight,
            sidechain_weight=self.sidechain_weight,
            chi_weight=self.chi_weight,
            angle_norm_weight=self.angle_norm_weight,
            distogram_weight=self.distogram_weight,
            plddt_weight=self.plddt_weight,
            pae_weight=self.pae_weight,
            intra_chain_clamp=self.intra_chain_clamp,
            inter_chain_clamp=self.inter_chain_clamp,
            max_pae_bin=self.max_pae_bin,
            eps=self.eps,
            backend=self.backend,
        )
