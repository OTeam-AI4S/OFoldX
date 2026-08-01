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

r"""AlphaFold 2 training objectives.

Structure, side-chain, torsion, distogram, pLDDT, experimentally-resolved, and
PAE/TM terms follow AlphaFold 2 Supplement 1.9 (Jumper et al., *Nature* 2021)
and the reference OpenFold implementation (``openfold/utils/loss.py``,
Apache-2.0, AlQuraishi Laboratory / Columbia University).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ...data import residue_constants
from ...data.tokenization import TOKENS
from ...functions.geometry import (
    atom37_to_torsion_angles,
    torsion_angles_to_frames,
    unit_quaternion_to_rotation,
)
from ...functions.losses.cross_entropy import cross_entropy
from ..processing import project_model_categories

_SYMMETRIC_ATOM14_SWAPS: dict[str, tuple[tuple[str, str], ...]] = {
    "ASP": (("OD1", "OD2"),),
    "GLU": (("OE1", "OE2"),),
    "PHE": (("CD1", "CD2"), ("CE1", "CE2")),
    "TYR": (("CD1", "CD2"), ("CE1", "CE2")),
    "ARG": (("NH1", "NH2"),),
}


def _build_protein_geometry_tables() -> dict[str, Tensor]:
    num_types = residue_constants.NUM_AMINO_ACID_TYPES + 1
    atom14_swap_index = np.broadcast_to(np.arange(14, dtype=np.int64), (num_types, 14)).copy()
    is_symmetric_res = np.zeros(num_types, dtype=bool)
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
            is_symmetric_res[aa_idx] = True
            for left, right in _SYMMETRIC_ATOM14_SWAPS[three]:
                li = names.index(left)
                ri = names.index(right)
                atom14_swap_index[aa_idx, li] = ri
                atom14_swap_index[aa_idx, ri] = li
    unknown = ((0.0, 0.0, 0.0, 0.0),)
    return {
        "atom14_swap_index": torch.from_numpy(atom14_swap_index),
        "is_symmetric_res": torch.from_numpy(is_symmetric_res),
        "atom14_to_atom37": torch.from_numpy(atom14_to_atom37),
        "atom14_exists": torch.from_numpy(atom14_exists),
        "default_frames": torch.from_numpy(residue_constants.AMINO_ACID_RIGID_GROUP_DEFAULT_FRAME),
        "chi_atom_indices": torch.from_numpy(residue_constants.AMINO_ACID_CHI_ATOM_INDICES),
        "chi_angles_mask": torch.tensor((*residue_constants.chi_angles_mask, *unknown), dtype=torch.bool),
        "chi_pi_periodic": torch.tensor((*residue_constants.chi_pi_periodic, *unknown), dtype=torch.bool),
    }


_GEOM_TABLES = _build_protein_geometry_tables()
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
    r"""Build backbone rigid frames ``(R, t, mask)`` from truth ``(N, CA, C)`` coordinates."""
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
    proj = (e1 * v2).sum(dim=-1, keepdim=True) * e1
    u2 = v2 - proj
    e2 = u2 / torch.sqrt(u2.square().sum(dim=-1, keepdim=True) + eps)
    e3 = torch.linalg.cross(e1, e2, dim=-1)
    rot = torch.stack((e1, e2, e3), dim=-1)
    return rot, ca, valid


def _decode_predicted_frames(frames: Tensor, *, eps: float = 1e-8) -> tuple[Tensor, Tensor]:
    r"""Decode monomer ``(K, N, 7)`` quaternion or multimer ``(K, N, 12)`` matrix frames."""
    if frames.shape[-1] == 7:
        quat = frames[..., :4]
        quat = quat / torch.sqrt(quat.square().sum(dim=-1, keepdim=True) + eps)
        rot = unit_quaternion_to_rotation(quat)
        trans = frames[..., 4:7]
    elif frames.shape[-1] == 12:
        rot = frames[..., :9].unflatten(-1, (3, 3))
        trans = frames[..., 9:12]
    else:
        raise ValueError(f"Expected frame width 7 or 12, got {frames.shape[-1]}")
    return rot, trans


def _resolve_atom14_symmetry(
    pred_atom14: Tensor,
    true_atom14: Tensor,
    true_atom14_mask: Tensor,
    residue_type_ids: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    r"""Select original or 180°-flipped ground-truth atom14 labeling per residue (OpenFold convention)."""
    device = pred_atom14.device
    swap_idx = _GEOM_TABLES["atom14_swap_index"].to(device)[residue_type_ids]
    is_sym = _GEOM_TABLES["is_symmetric_res"].to(device)[residue_type_ids]
    if not bool(is_sym.any()):
        return true_atom14, true_atom14_mask, torch.zeros_like(is_sym)
    alt_pos = torch.gather(true_atom14, 1, swap_idx.unsqueeze(-1).expand(-1, -1, 3))
    alt_mask = torch.gather(true_atom14_mask.bool(), 1, swap_idx)
    pred_clean = torch.where(true_atom14_mask.bool().unsqueeze(-1), pred_atom14.detach(), torch.zeros_like(pred_atom14))
    true_clean = torch.where(true_atom14_mask.bool().unsqueeze(-1), true_atom14, torch.zeros_like(true_atom14))
    alt_clean = torch.where(alt_mask.unsqueeze(-1), alt_pos, torch.zeros_like(alt_pos))
    common = true_atom14_mask.bool() & alt_mask
    # Pairwise distance discrepancy against residue-internal and inter-residue anchors.
    p_flat = pred_clean.reshape(-1, 3)
    t_flat = true_clean.reshape(-1, 3)
    m_flat = common.reshape(-1)
    swapped_flag = (true_atom14 != alt_pos).any(dim=-1) & common
    anchor_mask = m_flat & ~swapped_flag.reshape(-1)
    if not bool(anchor_mask.any()):
        return true_atom14, true_atom14_mask, torch.zeros_like(is_sym)
    p_anc = p_flat[anchor_mask]
    t_anc = t_flat[anchor_mask]
    d_pred = torch.cdist(pred_clean, p_anc.unsqueeze(0).expand(pred_clean.shape[0], -1, -1))
    d_true = torch.cdist(true_clean, t_anc.unsqueeze(0).expand(true_clean.shape[0], -1, -1))
    d_alt = torch.cdist(alt_clean, t_anc.unsqueeze(0).expand(alt_clean.shape[0], -1, -1))
    err_true = ((d_pred - d_true).abs() * swapped_flag.unsqueeze(-1)).sum(dim=(-2, -1))
    err_alt = ((d_pred - d_alt).abs() * swapped_flag.unsqueeze(-1)).sum(dim=(-2, -1))
    use_alt = is_sym & (err_alt < err_true)
    chosen_pos = torch.where(use_alt[:, None, None], alt_pos, true_atom14)
    chosen_mask = torch.where(use_alt[:, None], alt_mask, true_atom14_mask.bool())
    return chosen_pos, chosen_mask, use_alt


def _atom14_to_atom37_single(
    atom14_pos: Tensor,
    atom14_mask: Tensor,
    residue_type_ids: Tensor,
) -> tuple[Tensor, Tensor]:
    r"""Scatter single-item ``(N, 14, 3)`` positions back to ``(N, 37, 3)``."""
    device = atom14_pos.device
    num_res = atom14_pos.shape[0]
    map_idx = _GEOM_TABLES["atom14_to_atom37"].to(device)[residue_type_ids]
    exists = _GEOM_TABLES["atom14_exists"].to(device)[residue_type_ids] & atom14_mask.bool()
    out_pos = atom14_pos.new_zeros((num_res, residue_constants.NUM_ATOM_TYPES, 3))
    out_mask = torch.zeros((num_res, residue_constants.NUM_ATOM_TYPES), dtype=torch.bool, device=device)
    rows = torch.arange(num_res, device=device).unsqueeze(-1).expand_as(map_idx)
    if bool(exists.any()):
        out_pos[rows[exists], map_idx[exists]] = atom14_pos[exists]
        out_mask[rows[exists], map_idx[exists]] = True
    return out_pos, out_mask


def _ground_truth_torsions_and_frames(
    atom37_pos: Tensor,
    atom37_mask: Tensor,
    residue_type_ids: Tensor,
    bb_rot: Tensor,
    bb_trans: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    r"""Compute ground-truth torsion angles ``(N, 7, 2)``, alt torsions, mask, and 8 rigid frames ``(N, 8, 4, 4)``."""
    device = atom37_pos.device
    chi_atom_indices = _GEOM_TABLES["chi_atom_indices"].to(device)[residue_type_ids]
    chi_angles_mask = _GEOM_TABLES["chi_angles_mask"].to(device)[residue_type_ids]
    chi_pi_periodic = _GEOM_TABLES["chi_pi_periodic"].to(device)[residue_type_ids]
    torsion, alt_torsion, torsion_mask = atom37_to_torsion_angles(
        atom37_pos,
        atom37_mask.bool(),
        chi_atom_indices=chi_atom_indices,
        chi_angles_mask=chi_angles_mask,
        chi_pi_periodic=chi_pi_periodic,
    )
    default_frames = _GEOM_TABLES["default_frames"].to(device=device, dtype=bb_rot.dtype)[residue_type_ids]
    rig_rot, rig_trans = torsion_angles_to_frames(
        bb_rot,
        bb_trans,
        torsion.to(dtype=bb_rot.dtype),
        default_frames=default_frames,
    )
    frames = bb_rot.new_zeros((*rig_rot.shape[:-2], 4, 4))
    frames[..., :3, :3] = rig_rot
    frames[..., :3, 3] = rig_trans
    frames[..., 3, 3] = 1.0
    return torsion, alt_torsion, torsion_mask, frames, rig_rot


def _single_backbone_fape(
    pred_rot: Tensor,
    pred_trans: Tensor,
    true_rot: Tensor,
    true_trans: Tensor,
    res_mask: Tensor,
    chain_index: Tensor,
    *,
    intra_clamp: float = 10.0,
    inter_clamp: float = 30.0,
    length_scale: float = 10.0,
    eps: float = 1e-4,
) -> Tensor:
    r"""Trajectory-averaged backbone FAPE with intra/inter-chain clamping."""
    # pred_rot: (K, N, 3, 3), pred_trans: (K, N, 3)
    # true_rot: (N, 3, 3), true_trans: (N, 3)
    pair_mask = res_mask[:, None] & res_mask[None, :]
    if not bool(pair_mask.any()):
        return pred_trans.sum() * 0.0
    diff_p = pred_trans.unsqueeze(1) - pred_trans.unsqueeze(2)
    diff_t = true_trans.unsqueeze(0) - true_trans.unsqueeze(1)
    local_p = torch.einsum("knji,knmj->knmi", pred_rot, diff_p)
    local_t = torch.einsum("nji,nmj->nmi", true_rot, diff_t)
    dist = torch.sqrt((local_p - local_t.unsqueeze(0)).square().sum(dim=-1) + eps)
    same_chain = chain_index[:, None] == chain_index[None, :]
    clamp = torch.where(same_chain, dist.new_tensor(intra_clamp), dist.new_tensor(inter_clamp))
    clamped = torch.minimum(dist, clamp) / length_scale
    denom = pair_mask.sum().clamp_min(1).to(clamped.dtype)
    per_step = (clamped * pair_mask.unsqueeze(0).to(clamped.dtype)).sum(dim=(-2, -1)) / denom
    return per_step.mean()


def _single_sidechain_fape(
    pred_sc_frames: Tensor,
    pred_atom14: Tensor,
    true_sc_frames: Tensor,
    true_atom14: Tensor,
    frame_mask: Tensor,
    atom_mask: Tensor,
    *,
    clamp_distance: float = 10.0,
    length_scale: float = 10.0,
    eps: float = 1e-4,
) -> Tensor:
    r"""Final-step all-atom side-chain FAPE over rigid-group frames ``(N*8,)`` and atom14 points ``(N*14,)``."""
    p_rot = pred_sc_frames[..., :3, :3].reshape(-1, 3, 3)
    p_trans = pred_sc_frames[..., :3, 3].reshape(-1, 3)
    t_rot = true_sc_frames[..., :3, :3].reshape(-1, 3, 3)
    t_trans = true_sc_frames[..., :3, 3].reshape(-1, 3)
    p_pts = pred_atom14.reshape(-1, 3)
    t_pts = true_atom14.reshape(-1, 3)
    f_mask = frame_mask.reshape(-1).bool()
    a_mask = atom_mask.reshape(-1).bool()
    if not bool(f_mask.any()) or not bool(a_mask.any()):
        return pred_atom14.sum() * 0.0
    p_rot = p_rot[f_mask]
    p_trans = p_trans[f_mask]
    t_rot = t_rot[f_mask]
    t_trans = t_trans[f_mask]
    p_pts = p_pts[a_mask]
    t_pts = t_pts[a_mask]
    local_p = torch.einsum("fji,faj->fai", p_rot, p_pts.unsqueeze(0) - p_trans.unsqueeze(1))
    local_t = torch.einsum("fji,faj->fai", t_rot, t_pts.unsqueeze(0) - t_trans.unsqueeze(1))
    dist = torch.sqrt((local_p - local_t).square().sum(dim=-1) + eps)
    return (dist.clamp(max=clamp_distance) / length_scale).mean()


def _single_chi_loss(
    pred_angles: Tensor,
    pred_unnorm: Tensor,
    true_torsion: Tensor,
    alt_torsion: Tensor,
    torsion_mask: Tensor,
    *,
    angle_norm_weight: float = 0.02,
    eps: float = 1e-6,
) -> Tensor:
    r"""Supervised chi1..chi4 torsion angle + unnormalized vector norm loss (AF2 Alg. 27)."""
    chi_mask = torsion_mask[:, 3:].bool()
    if not bool(chi_mask.any()):
        return pred_angles.sum() * 0.0
    pred_chi = pred_angles[:, -1, 3:, :] if pred_angles.ndim == 4 else pred_angles[:, 3:, :]
    pred_unnorm_chi = pred_unnorm[:, -1, 3:, :] if pred_unnorm.ndim == 4 else pred_unnorm[:, 3:, :]
    true_chi = true_torsion[:, 3:, :]
    alt_chi = alt_torsion[:, 3:, :]
    err = torch.minimum(
        (pred_chi - true_chi).square().sum(dim=-1),
        (pred_chi - alt_chi).square().sum(dim=-1),
    )
    denom = chi_mask.sum().clamp_min(1).to(err.dtype)
    chi_loss = (err * chi_mask.to(err.dtype)).sum() / denom
    norm = torch.sqrt(pred_unnorm_chi.square().sum(dim=-1) + eps)
    norm_loss = ((norm - 1.0).abs() * chi_mask.to(norm.dtype)).sum() / denom
    return chi_loss + angle_norm_weight * norm_loss


def _pseudo_beta(atom37_pos: Tensor, atom37_mask: Tensor, residue_type_ids: Tensor) -> tuple[Tensor, Tensor]:
    r"""Select pseudo-beta coordinates (``CA`` for GLY, ``CB`` otherwise)."""
    is_gly = residue_type_ids == _GLY_TYPE
    pb = torch.where(is_gly.unsqueeze(-1), atom37_pos[:, _CA_IDX, :], atom37_pos[:, _CB_IDX, :])
    pb_mask = torch.where(is_gly, atom37_mask[:, _CA_IDX].bool(), atom37_mask[:, _CB_IDX].bool())
    return pb, pb_mask


def _single_distogram_ce(
    logits: Tensor,
    pb: Tensor,
    pb_mask: Tensor,
    *,
    min_bin: float = 2.3125,
    max_bin: float = 21.6875,
    backend: str = "auto",
) -> Tensor:
    r"""Pairwise pseudo-beta distogram cross-entropy."""
    pair_mask = pb_mask[:, None] & pb_mask[None, :]
    if not bool(pair_mask.any()):
        return logits.sum() * 0.0
    num_bins = int(logits.shape[-1])
    with torch.no_grad():
        dists = torch.cdist(pb.float(), pb.float())
        bounds = torch.linspace(min_bin, max_bin, num_bins - 1, device=logits.device, dtype=dists.dtype)
        labels = (dists.unsqueeze(-1) > bounds).sum(dim=-1).long()
    safe_logits = torch.where(pair_mask.unsqueeze(-1), logits, torch.zeros_like(logits))
    err = cross_entropy(safe_logits, labels, backend=backend)
    return (err * pair_mask.to(err.dtype)).sum() / pair_mask.sum().clamp_min(1).to(err.dtype)


def _single_plddt_ce(
    logits: Tensor,
    pred_atom37: Tensor,
    true_atom37: Tensor,
    true_atom37_mask: Tensor,
    *,
    cutoff: float = 15.0,
    backend: str = "auto",
) -> Tensor:
    r"""Categorical cross-entropy against detached per-residue ``CA`` lDDT bins."""
    ca_mask = true_atom37_mask[:, _CA_IDX].bool()
    if int(ca_mask.sum()) < 2:
        return logits.sum() * 0.0
    num_bins = int(logits.shape[-1])
    with torch.no_grad():
        p_ca = pred_atom37[:, _CA_IDX, :].detach().float()
        t_ca = true_atom37[:, _CA_IDX, :].detach().float()
        d_pred = torch.cdist(p_ca, p_ca)
        d_true = torch.cdist(t_ca, t_ca)
        n = p_ca.shape[0]
        off_diag = ~torch.eye(n, dtype=torch.bool, device=logits.device)
        pair_mask = ca_mask[:, None] & ca_mask[None, :] & off_diag & (d_true < cutoff)
        err = (d_pred - d_true).abs()
        within = 0.25 * ((err < 0.5).float() + (err < 1.0).float() + (err < 2.0).float() + (err < 4.0).float())
        counts = pair_mask.sum(dim=-1)
        score = (within * pair_mask.float()).sum(dim=-1) / counts.clamp_min(1)
        labels = torch.floor(score * num_bins).long().clamp(0, num_bins - 1)
        valid = ca_mask & (counts > 0)
    if not bool(valid.any()):
        return logits.sum() * 0.0
    safe_logits = torch.where(valid.unsqueeze(-1), logits, torch.zeros_like(logits))
    ce = cross_entropy(safe_logits, labels, backend=backend)
    return (ce * valid.to(ce.dtype)).sum() / valid.sum().clamp_min(1).to(ce.dtype)


def _single_pae_ce(
    logits: Tensor,
    pred_rot: Tensor,
    pred_trans: Tensor,
    true_rot: Tensor,
    true_trans: Tensor,
    res_mask: Tensor,
    *,
    max_bin: float = 31.0,
    eps: float = 1e-8,
    backend: str = "auto",
) -> Tensor:
    r"""Categorical PAE / TM cross-entropy against detached final-frame aligned pairwise errors."""
    pair_mask = res_mask[:, None] & res_mask[None, :]
    if not bool(pair_mask.any()):
        return logits.sum() * 0.0
    num_bins = int(logits.shape[-1])
    with torch.no_grad():
        pr = pred_rot[-1].detach().float()
        pt = pred_trans[-1].detach().float()
        tr = true_rot.detach().float()
        tt = true_trans.detach().float()
        local_p = torch.einsum("nji,nmj->nmi", pr, pt.unsqueeze(0) - pt.unsqueeze(1))
        local_t = torch.einsum("nji,nmj->nmi", tr, tt.unsqueeze(0) - tt.unsqueeze(1))
        pae = torch.sqrt((local_p - local_t).square().sum(dim=-1) + eps)
        bounds = torch.linspace(0.0, max_bin, num_bins - 1, device=logits.device, dtype=pae.dtype)
        labels = (pae.unsqueeze(-1) > bounds).sum(dim=-1).long()
    safe_logits = torch.where(pair_mask.unsqueeze(-1), logits, torch.zeros_like(logits))
    ce = cross_entropy(safe_logits, labels, backend=backend)
    return (ce * pair_mask.to(ce.dtype)).sum() / pair_mask.sum().clamp_min(1).to(ce.dtype)


class AlphaFold2MaskedMsaLoss(nn.Module):
    r"""
    Score the released masked-MSA reconstruction head.

    AlphaFold 2 averages the token cross entropy within each example over the
    BERT mask, then averages the examples. The realized labels and mask belong to
    the output because MSA corruption is sampled inside the Model.
    """

    def __init__(self, *, backend: str = "auto") -> None:
        super().__init__()
        self.backend = backend

    def forward(self, output: Any, target: Any) -> Tensor:
        del target
        logits = output.masked_msa_logits
        mask = output.bert_mask
        active = mask != 0
        tokens = project_model_categories(
            output.true_msa, active, num_classes=len(TOKENS), feature="AlphaFold2 MSA labels"
        )
        supported = ~logits.gather(-1, tokens.unsqueeze(-1)).squeeze(-1).isneginf()
        scored = active & supported
        logits = torch.where(scored[..., None], logits, 0.0)
        per_token = cross_entropy(logits, tokens, backend=self.backend)
        per_token = torch.where(scored, per_token, 0.0)
        dtype = torch.promote_types(per_token.dtype, mask.dtype)
        mask = mask.to(torch.promote_types(dtype, torch.float32))
        scope = mask.sum(dim=(-2, -1))
        denominator = torch.where(scope > 0, scope + 1e-8, 1.0)
        per_example = (per_token * mask).sum(dim=(-2, -1)) / denominator
        return per_example.mean().to(dtype)


def alphafold2_loss(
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
    resolved_weight: float = 0.01,
    masked_msa_weight: float = 2.0,
    pae_weight: float = 0.1,
    intra_chain_clamp: float = 10.0,
    inter_chain_clamp: float = 30.0,
    max_pae_bin: float = 31.0,
    backend: str = "auto",
) -> Tensor:
    r"""
    Compute the composite AlphaFold 2 training objective (Supplement 1.9 / OpenFold convention).

    Handles both dense batches and ragged ``NestedTensor`` batches by scoring each
    structure independently and averaging across the batch.

    Provenance:
        Loss formulation and symmetric atom14 renaming follow AlphaFold 2
        (Jumper et al., *Nature* 2021) and OpenFold ``openfold/utils/loss.py``
        (Apache-2.0).
    """
    batch_size = int(output.final_atom14_positions.shape[0])
    device = output.final_atom14_positions.device
    loss_dtype = torch.promote_types(output.final_atom14_positions.dtype, torch.float32)
    masked_msa_fn = AlphaFold2MaskedMsaLoss(backend=backend)
    item_losses: list[Tensor] = []

    for i in range(batch_size):
        frames_i = output.frames[i]
        sc_frames_i = output.sidechain_frames[i]
        pred_atom14_i = output.final_atom14_positions[i]
        pred_atom37_i = output.final_atom_positions[i]
        sc_angles_i = output.sidechain_angles[i]
        sc_unnorm_i = output.sidechain_unnormalized_angles[i]
        dist_logits_i = output.distogram_logits[i]
        plddt_logits_i = output.plddt_logits[i]
        resolved_logits_i = output.resolved_logits[i]

        true_atom14_i = target.atom14_positions[i].to(device=device)
        true_atom14_mask_i = target.atom14_mask[i].to(device=device).bool()
        true_atom37_i = target.atom37_positions[i].to(device=device)
        true_atom37_mask_i = target.atom37_mask[i].to(device=device).bool()
        res_types_i = (
            target.residue_type_ids[i].to(device=device).long().clamp(0, residue_constants.NUM_AMINO_ACID_TYPES)
        )
        res_mask_i = target.residue_mask[i].to(device=device).bool()
        chain_idx_i = target.chain_index[i].to(device=device).long()

        with torch.autocast(device_type=device.type, enabled=False):
            pred_rot, pred_trans = _decode_predicted_frames(frames_i.to(loss_dtype))
            true_rot, true_trans, bb_valid = _backbone_frames_from_atoms(
                true_atom37_i.to(loss_dtype), true_atom37_mask_i
            )
            bb_mask = res_mask_i & bb_valid
            bb_fape = _single_backbone_fape(
                pred_rot,
                pred_trans,
                true_rot,
                true_trans,
                bb_mask,
                chain_idx_i,
                intra_clamp=intra_chain_clamp,
                inter_clamp=inter_chain_clamp,
            )

            ren_atom14, ren_atom14_mask, _ = _resolve_atom14_symmetry(
                pred_atom14_i.to(loss_dtype),
                true_atom14_i.to(loss_dtype),
                true_atom14_mask_i,
                res_types_i,
            )
            ren_atom37, ren_atom37_mask = _atom14_to_atom37_single(ren_atom14, ren_atom14_mask, res_types_i)
            true_tor, alt_tor, tor_mask, true_sc_frames, _ = _ground_truth_torsions_and_frames(
                ren_atom37, ren_atom37_mask, res_types_i, true_rot, true_trans
            )
            rigid_exists = tor_mask.new_zeros((res_types_i.shape[0], 8), dtype=torch.bool)
            rigid_exists[:, 0] = bb_mask
            rigid_exists[:, 1:8] = tor_mask.bool() & res_mask_i.unsqueeze(-1)
            sc_fape = _single_sidechain_fape(
                sc_frames_i[-1].to(loss_dtype),
                pred_atom14_i.to(loss_dtype),
                true_sc_frames,
                ren_atom14,
                rigid_exists,
                ren_atom14_mask & res_mask_i.unsqueeze(-1),
            )
            struct_loss = backbone_weight * bb_fape + sidechain_weight * sc_fape
            chi_term = _single_chi_loss(
                sc_angles_i.to(loss_dtype),
                sc_unnorm_i.to(loss_dtype),
                true_tor,
                alt_tor,
                tor_mask & res_mask_i.unsqueeze(-1),
                angle_norm_weight=angle_norm_weight,
            )

        pb, pb_mask = _pseudo_beta(
            true_atom37_i.to(loss_dtype), true_atom37_mask_i & res_mask_i.unsqueeze(-1), res_types_i
        )
        dist_term = _single_distogram_ce(dist_logits_i.to(loss_dtype), pb, pb_mask, backend=backend)
        plddt_term = _single_plddt_ce(
            plddt_logits_i.to(loss_dtype),
            pred_atom37_i.to(loss_dtype),
            true_atom37_i.to(loss_dtype),
            true_atom37_mask_i & res_mask_i.unsqueeze(-1),
            backend=backend,
        )
        res_target = true_atom37_mask_i.to(loss_dtype)
        res_scope = res_mask_i.unsqueeze(-1).expand_as(res_target)
        if bool(res_scope.any()):
            resolved_term = F.binary_cross_entropy_with_logits(
                resolved_logits_i.to(loss_dtype)[res_scope],
                res_target[res_scope],
            )
        else:
            resolved_term = resolved_logits_i.sum().to(loss_dtype) * 0.0

        total_i = (
            structure_weight * struct_loss
            + chi_weight * chi_term
            + distogram_weight * dist_term
            + plddt_weight * plddt_term
            + resolved_weight * resolved_term
        )
        if pae_weight > 0 and output.pae_logits is not None:
            pae_logits_i = output.pae_logits[i]
            with torch.autocast(device_type=device.type, enabled=False):
                pae_term = _single_pae_ce(
                    pae_logits_i.to(loss_dtype),
                    pred_rot,
                    pred_trans,
                    true_rot,
                    true_trans,
                    bb_mask,
                    max_bin=max_pae_bin,
                    backend=backend,
                )
            total_i = total_i + pae_weight * pae_term
        item_losses.append(total_i)

    total = torch.stack(item_losses).mean()
    if (
        masked_msa_weight > 0
        and output.masked_msa_logits is not None
        and output.bert_mask is not None
        and output.true_msa is not None
        and bool((output.bert_mask != 0).any())
    ):
        total = total + masked_msa_weight * masked_msa_fn(output, None).to(loss_dtype)
    return total.to(output.final_atom14_positions.dtype)


class AlphaFold2Loss(nn.Module):
    r"""
    Full AlphaFold 2 training objective combining structure FAPE, torsion,
    distogram, pLDDT, experimentally-resolved, masked-MSA, and optional PAE terms.

    Provenance:
        Follows AlphaFold 2 Supplement 1.9 (Jumper et al., *Nature* 2021) and
        OpenFold ``openfold/utils/loss.py`` (Apache-2.0).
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
        resolved_weight: float = 0.01,
        masked_msa_weight: float = 2.0,
        pae_weight: float = 0.1,
        intra_chain_clamp: float = 10.0,
        inter_chain_clamp: float = 30.0,
        max_pae_bin: float = 31.0,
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
        self.resolved_weight = resolved_weight
        self.masked_msa_weight = masked_msa_weight
        self.pae_weight = pae_weight
        self.intra_chain_clamp = intra_chain_clamp
        self.inter_chain_clamp = inter_chain_clamp
        self.max_pae_bin = max_pae_bin
        self.backend = backend

    def forward(self, output: Any, target: Any) -> Tensor:
        return alphafold2_loss(
            output,
            target,
            structure_weight=self.structure_weight,
            backbone_weight=self.backbone_weight,
            sidechain_weight=self.sidechain_weight,
            chi_weight=self.chi_weight,
            angle_norm_weight=self.angle_norm_weight,
            distogram_weight=self.distogram_weight,
            plddt_weight=self.plddt_weight,
            resolved_weight=self.resolved_weight,
            masked_msa_weight=self.masked_msa_weight,
            pae_weight=self.pae_weight,
            intra_chain_clamp=self.intra_chain_clamp,
            inter_chain_clamp=self.inter_chain_clamp,
            max_pae_bin=self.max_pae_bin,
            backend=self.backend,
        )
