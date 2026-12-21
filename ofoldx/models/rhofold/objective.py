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

r"""RhoFold+ RNA structure prediction training objectives.

Combines trajectory RNA backbone-frame FAPE, torsion angle and norm losses,
pairwise P / C4 / N distogram cross-entropy, optional secondary-structure BCE,
and per-residue pLDDT regression against detached C1' lDDT, following Shen et al.
(*Nature Methods*, 2024).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ...chemistry.profile import get_rna_reference_chemistry
from ...data.tokenization import TOKEN_INDEX
from ...functions.geometry import unit_quaternion_to_rotation
from ...functions.losses.cross_entropy import cross_entropy


def _build_rna_torsion_table() -> dict[int, Tensor]:
    ref = get_rna_reference_chemistry()
    table: dict[int, Tensor] = {}
    for base in ref.residue_names:
        res = ref.residue(base)
        name_to_idx = {n: i for i, n in enumerate(res.atom_names)}
        indices = [[name_to_idx[a] for a in quad] for quad in res.torsion_atoms]
        table[TOKEN_INDEX[f"RNA_{base}"]] = torch.tensor(indices, dtype=torch.long)
    return table


_RNA_TORSION_TABLE = _build_rna_torsion_table()


def _rna_frames_from_atoms(
    atom_positions: Tensor,
    atom_mask: Tensor,
    *,
    eps: float = 1e-8,
) -> tuple[Tensor, Tensor, Tensor]:
    r"""Build RhoFold+ RNA main frames ``(R, t, valid)`` from slots ``(C4', C1', N9/N1)``."""
    c4p = atom_positions[:, 0, :]
    c1p = atom_positions[:, 1, :]
    n_base = atom_positions[:, 2, :]
    valid = atom_mask[:, 0].bool() & atom_mask[:, 1].bool() & atom_mask[:, 2].bool()
    c4p = torch.where(valid.unsqueeze(-1), c4p, torch.zeros_like(c4p))
    c1p = torch.where(valid.unsqueeze(-1), c1p, torch.zeros_like(c1p))
    n_base = torch.where(valid.unsqueeze(-1), n_base, torch.zeros_like(n_base))
    # RhoFold+ main frame origin is C1', x-axis along N9/N1 - C1', y-axis orthogonalized C4' - C1'.
    v1 = n_base - c1p
    v2 = c4p - c1p
    e1 = v1 / torch.sqrt(v1.square().sum(dim=-1, keepdim=True) + eps)
    proj = (e1 * v2).sum(dim=-1, keepdim=True) * e1
    u2 = v2 - proj
    e2 = u2 / torch.sqrt(u2.square().sum(dim=-1, keepdim=True) + eps)
    e3 = torch.linalg.cross(e1, e2, dim=-1)
    rot = torch.stack((e1, e2, e3), dim=-1)
    return rot, c1p, valid


def _dihedral_cos_sin(a: Tensor, b: Tensor, c: Tensor, d: Tensor, *, eps: float = 1e-8) -> Tensor:
    r"""Compute ``(cos, sin)`` dihedral vectors for 4-atom tuples."""
    u1 = b - a
    u2 = c - b
    u3 = d - c
    u2_norm = torch.sqrt(u2.square().sum(dim=-1, keepdim=True) + eps)
    u2_unit = u2 / u2_norm
    n1 = torch.linalg.cross(u1, u2_unit, dim=-1)
    n2 = torch.linalg.cross(u2_unit, u3, dim=-1)
    n1 = n1 / torch.sqrt(n1.square().sum(dim=-1, keepdim=True) + eps)
    n2 = n2 / torch.sqrt(n2.square().sum(dim=-1, keepdim=True) + eps)
    m1 = torch.linalg.cross(n1, u2_unit, dim=-1)
    cos_val = (n1 * n2).sum(dim=-1)
    sin_val = (m1 * n2).sum(dim=-1)
    return torch.stack((cos_val, sin_val), dim=-1)


def _single_rna_torsion_loss(
    pred_angles: Tensor,
    pred_unnorm: Tensor,
    atom_positions: Tensor,
    atom_mask: Tensor,
    token_ids: Tensor,
    res_mask: Tensor,
    *,
    angle_norm_weight: float = 0.02,
    eps: float = 1e-6,
) -> Tensor:
    r"""Score the 4 RNA side-chain/sugar torsions (slots 2..5) in RhoFold+ ``(cos, sin)`` order."""
    # pred_angles: (K, L, 6, 2)
    num_res = atom_positions.shape[0]
    device = atom_positions.device
    true_cs = atom_positions.new_zeros((num_res, 4, 2))
    torsion_mask = torch.zeros((num_res, 4), dtype=torch.bool, device=device)
    for tok_id, quads in _RNA_TORSION_TABLE.items():
        rows = (token_ids == tok_id) & res_mask.bool()
        if not bool(rows.any()):
            continue
        q = quads.to(device)
        pts = atom_positions[rows][:, q]  # (R, 4, 4, 3)
        obs = atom_mask[rows][:, q].bool().all(dim=-1)  # (R, 4)
        cs = _dihedral_cos_sin(pts[..., 0, :], pts[..., 1, :], pts[..., 2, :], pts[..., 3, :])
        true_cs[rows] = torch.where(obs.unsqueeze(-1), cs, torch.zeros_like(cs))
        torsion_mask[rows] = obs
    if not bool(torsion_mask.any()) or pred_angles.shape[-2] < 6:
        return pred_angles.sum() * 0.0
    pred_sub = pred_angles[-1, :, 2:6, :]
    unnorm_sub = pred_unnorm[-1, :, 2:6, :]
    sq_err = (pred_sub - true_cs).square().sum(dim=-1)
    denom = torsion_mask.sum().clamp_min(1).to(sq_err.dtype)
    ang_loss = (sq_err * torsion_mask.to(sq_err.dtype)).sum() / denom
    norm = torch.sqrt(unnorm_sub.square().sum(dim=-1) + eps)
    norm_loss = ((norm - 1.0).abs() * torsion_mask.to(norm.dtype)).sum() / denom
    return ang_loss + angle_norm_weight * norm_loss


def _single_distogram_ce(
    logits_cf: Tensor,
    coords: Tensor,
    mask: Tensor,
    *,
    min_bin: float = 2.0,
    max_bin: float = 40.0,
    backend: str = "auto",
) -> Tensor:
    r"""Cross-entropy for class-first ``(C, L, L)`` RNA distance logits."""
    pair_mask = mask.bool()[:, None] & mask.bool()[None, :]
    if not bool(pair_mask.any()):
        return logits_cf.sum() * 0.0
    logits = logits_cf.movedim(0, -1)
    num_bins = int(logits.shape[-1])
    with torch.no_grad():
        dists = torch.cdist(coords.float(), coords.float())
        bounds = torch.linspace(min_bin, max_bin, num_bins - 1, device=logits.device, dtype=dists.dtype)
        labels = (dists.unsqueeze(-1) > bounds).sum(dim=-1).long()
    safe_logits = torch.where(pair_mask.unsqueeze(-1), logits, torch.zeros_like(logits))
    ce = cross_entropy(safe_logits, labels, backend=backend)
    return (ce * pair_mask.to(ce.dtype)).sum() / pair_mask.sum().clamp_min(1).to(ce.dtype)


def _single_plddt_loss(
    pred_plddt: Tensor,
    pred_c1: Tensor,
    true_c1: Tensor,
    c1_mask: Tensor,
    *,
    cutoff: float = 30.0,
) -> Tensor:
    r"""MSE between predicted ``0--1`` residue pLDDT and detached C1' lDDT."""
    mask = c1_mask.bool()
    if int(mask.sum()) < 2:
        return pred_plddt.sum() * 0.0
    with torch.no_grad():
        p = pred_c1.detach().float()
        t = true_c1.detach().float()
        d_pred = torch.cdist(p, p)
        d_true = torch.cdist(t, t)
        n = p.shape[0]
        off_diag = ~torch.eye(n, dtype=torch.bool, device=pred_plddt.device)
        pair_mask = mask[:, None] & mask[None, :] & off_diag & (d_true < cutoff)
        err = (d_pred - d_true).abs()
        within = 0.25 * ((err < 0.5).float() + (err < 1.0).float() + (err < 2.0).float() + (err < 4.0).float())
        counts = pair_mask.sum(dim=-1)
        score = (within * pair_mask.float()).sum(dim=-1) / counts.clamp_min(1)
        valid = mask & (counts > 0)
    if not bool(valid.any()):
        return pred_plddt.sum() * 0.0
    return F.mse_loss(pred_plddt[valid], score[valid].to(pred_plddt.dtype))


def rhofold_loss(
    output: Any,
    target: Any,
    *,
    fape_weight: float = 1.0,
    torsion_weight: float = 0.5,
    angle_norm_weight: float = 0.02,
    p_dist_weight: float = 0.3,
    c4_dist_weight: float = 0.15,
    n_dist_weight: float = 0.15,
    ss_weight: float = 0.3,
    plddt_weight: float = 0.1,
    clamp_distance: float = 30.0,
    length_scale: float = 10.0,
    min_bin: float = 2.0,
    max_bin: float = 40.0,
    eps: float = 1e-4,
    backend: str = "auto",
) -> Tensor:
    r"""
    Compute the composite RhoFold+ RNA training loss.

    Handles both dense and ragged ``NestedTensor`` batches by scoring each
    RNA structure independently and averaging across the batch.

    Provenance:
        Follows RhoFold+ (Shen et al., *Nature Methods*, 2024).
    """
    batch_size = int(output.backbone_frames.shape[0])
    device = output.backbone_frames.device
    loss_dtype = torch.promote_types(output.backbone_frames.dtype, torch.float32)
    item_losses: list[Tensor] = []

    for i in range(batch_size):
        frames_i = output.backbone_frames[i].to(loss_dtype)  # (K, L, 7)
        angles_i = output.torsion_angles[i].to(loss_dtype)  # (K, L, 6, 2)
        unnorm_i = output.unnormalized_torsion_angles[i].to(loss_dtype)
        plddt_i = output.residue_plddt[i].to(loss_dtype)
        ss_logits_i = output.secondary_structure_logits[i].to(loss_dtype)
        p_logits_i = output.phosphorus_distance_logits[i].to(loss_dtype)
        c4_logits_i = output.c4_distance_logits[i].to(loss_dtype)
        n_logits_i = output.nitrogen_distance_logits[i].to(loss_dtype)
        pred_c1_i = output.c1_coordinates[i].to(loss_dtype)

        atom_pos_i = target.atom_positions[i].to(device=device, dtype=loss_dtype)
        atom_mask_i = target.atom_mask[i].to(device=device).bool()
        tok_i = target.residue_type_ids[i].to(device=device).long()
        res_mask_i = target.residue_mask[i].to(device=device).bool()
        p_pos_i = target.p_positions[i].to(device=device, dtype=loss_dtype)
        p_mask_i = target.p_mask[i].to(device=device).bool() & res_mask_i
        c4_pos_i = target.c4_positions[i].to(device=device, dtype=loss_dtype)
        c4_mask_i = target.c4_mask[i].to(device=device).bool() & res_mask_i
        n_pos_i = target.n_positions[i].to(device=device, dtype=loss_dtype)
        n_mask_i = target.n_mask[i].to(device=device).bool() & res_mask_i

        with torch.autocast(device_type=device.type, enabled=False):
            quat = frames_i[..., :4]
            quat = quat / torch.sqrt(quat.square().sum(dim=-1, keepdim=True) + 1e-8)
            pred_rot = unit_quaternion_to_rotation(quat)
            pred_trans = frames_i[..., 4:7]
            true_rot, true_trans, frame_valid = _rna_frames_from_atoms(atom_pos_i, atom_mask_i)
            pair_mask = (res_mask_i & frame_valid)[:, None] & (res_mask_i & frame_valid)[None, :]
            if bool(pair_mask.any()):
                diff_p = pred_trans.unsqueeze(1) - pred_trans.unsqueeze(2)
                diff_t = true_trans.unsqueeze(0) - true_trans.unsqueeze(1)
                local_p = torch.einsum("knji,knmj->knmi", pred_rot, diff_p)
                local_t = torch.einsum("nji,nmj->nmi", true_rot, diff_t)
                dist = torch.sqrt((local_p - local_t.unsqueeze(0)).square().sum(dim=-1) + eps)
                clamped = dist.clamp(max=clamp_distance) / length_scale
                fape_term = (
                    (clamped * pair_mask.unsqueeze(0).to(clamped.dtype)).sum(dim=(-2, -1))
                    / pair_mask.sum().clamp_min(1).to(clamped.dtype)
                ).mean()
            else:
                fape_term = pred_trans.sum() * 0.0

            torsion_term = _single_rna_torsion_loss(
                angles_i,
                unnorm_i,
                atom_pos_i,
                atom_mask_i,
                tok_i,
                res_mask_i,
                angle_norm_weight=angle_norm_weight,
            )

        p_term = _single_distogram_ce(p_logits_i, p_pos_i, p_mask_i, min_bin=min_bin, max_bin=max_bin, backend=backend)
        c4_term = _single_distogram_ce(
            c4_logits_i, c4_pos_i, c4_mask_i, min_bin=min_bin, max_bin=max_bin, backend=backend
        )
        n_term = _single_distogram_ce(n_logits_i, n_pos_i, n_mask_i, min_bin=min_bin, max_bin=max_bin, backend=backend)
        plddt_term = _single_plddt_loss(plddt_i, pred_c1_i, atom_pos_i[:, 1, :], atom_mask_i[:, 1] & res_mask_i)

        total_i = (
            fape_weight * fape_term
            + torsion_weight * torsion_term
            + p_dist_weight * p_term
            + c4_dist_weight * c4_term
            + n_dist_weight * n_term
            + plddt_weight * plddt_term
        )
        ss_labels = getattr(target, "secondary_structure_labels", None)
        if ss_weight > 0 and ss_labels is not None:
            ss_i = ss_labels[i].to(device=device, dtype=loss_dtype)
            ss_mask = res_mask_i[:, None] & res_mask_i[None, :]
            if bool(ss_mask.any()):
                ss_term = F.binary_cross_entropy_with_logits(ss_logits_i[0][ss_mask], ss_i[ss_mask])
                total_i = total_i + ss_weight * ss_term
        item_losses.append(total_i)

    return torch.stack(item_losses).mean().to(output.backbone_frames.dtype)


class RhoFoldLoss(nn.Module):
    r"""
    Composite RhoFold+ training objective combining RNA frame FAPE, torsion,
    pairwise distance-map, optional secondary-structure, and pLDDT losses.

    Provenance:
        Follows RhoFold+ (Shen et al., *Nature Methods*, 2024).
    """

    def __init__(
        self,
        *,
        fape_weight: float = 1.0,
        torsion_weight: float = 0.5,
        angle_norm_weight: float = 0.02,
        p_dist_weight: float = 0.3,
        c4_dist_weight: float = 0.15,
        n_dist_weight: float = 0.15,
        ss_weight: float = 0.3,
        plddt_weight: float = 0.1,
        clamp_distance: float = 30.0,
        length_scale: float = 10.0,
        min_bin: float = 2.0,
        max_bin: float = 40.0,
        eps: float = 1e-4,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.fape_weight = fape_weight
        self.torsion_weight = torsion_weight
        self.angle_norm_weight = angle_norm_weight
        self.p_dist_weight = p_dist_weight
        self.c4_dist_weight = c4_dist_weight
        self.n_dist_weight = n_dist_weight
        self.ss_weight = ss_weight
        self.plddt_weight = plddt_weight
        self.clamp_distance = clamp_distance
        self.length_scale = length_scale
        self.min_bin = min_bin
        self.max_bin = max_bin
        self.eps = eps
        self.backend = backend

    def forward(self, output: Any, target: Any) -> Tensor:
        return rhofold_loss(
            output,
            target,
            fape_weight=self.fape_weight,
            torsion_weight=self.torsion_weight,
            angle_norm_weight=self.angle_norm_weight,
            p_dist_weight=self.p_dist_weight,
            c4_dist_weight=self.c4_dist_weight,
            n_dist_weight=self.n_dist_weight,
            ss_weight=self.ss_weight,
            plddt_weight=self.plddt_weight,
            clamp_distance=self.clamp_distance,
            length_scale=self.length_scale,
            min_bin=self.min_bin,
            max_bin=self.max_bin,
            eps=self.eps,
            backend=self.backend,
        )
