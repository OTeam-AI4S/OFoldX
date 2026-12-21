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

r"""Training objective for RFdiffusion3 all-atom EDM diffusion.

Matches Foundry ``rfd3/metrics/losses.py`` (``DiffusionLoss`` + ``SequenceLoss``):
rigidly aligned, EDM-weighted coordinate MSE clamped at ``2.0``, smooth atom
lDDT loss weighted by ``lddt_weight`` (using 30 Å cutoff for DNA/RNA atoms and
15 Å for other atoms), and clamped (``max=4.0``) masked token-level sequence
cross-entropy.
"""

from __future__ import annotations

import torch
from danling.tensors import NestedTensor
from torch import Tensor, nn

from ...functions.diffusion.loss import smooth_lddt_loss, weighted_edm_mse_loss
from ...functions.losses.cross_entropy import cross_entropy
from .model import RfDiffusion3Input, RfDiffusion3Output, RfDiffusion3StructureTarget


def _item(field: Tensor, index: int) -> Tensor:
    r"""Extract batch item ``index`` without a leading batch axis."""
    return field[index] if isinstance(field, NestedTensor) else field[index]


def rfdiffusion3_loss(
    output: RfDiffusion3Output,
    input: RfDiffusion3Input,
    target: RfDiffusion3StructureTarget,
    *,
    sigma_data: float = 16.0,
    diffusion_weight: float = 1.0,
    lddt_weight: float = 1.0,
    sequence_weight: float = 1.0,
    alpha_ligand: float = 2.0,
    alpha_virtual_atom: float = 1.0,
    alpha_polar_residues: float = 1.0,
    backend: str = "auto",
) -> tuple[Tensor, dict[str, Tensor]]:
    r"""Compute the RFdiffusion3 EDM diffusion and sequence training objective.

    Args:
        output: Predictions from one :class:`RfDiffusion3Model` forward pass.
        input: Corresponding :class:`RfDiffusion3Input` batch.
        target: Clean :class:`RfDiffusion3StructureTarget` coordinate and token truth.
        sigma_data: Positive EDM data scale matching the diffusion module.
        diffusion_weight: Multiplier on the ``DiffusionLoss`` total (MSE + smooth lDDT).
        lddt_weight: Multiplier on the smooth atom lDDT term inside ``DiffusionLoss``.
        sequence_weight: Multiplier on the clamped token-level sequence cross-entropy.
        alpha_ligand: Relative MSE weight for non-polymer ligand atoms.
        alpha_virtual_atom: Relative MSE weight for virtual atoms.
        alpha_polar_residues: Relative MSE weight for polar-residue atoms.
        backend: Operator provider forwarded to shared loss primitives.

    Returns:
        Tuple ``(total_loss, term_dict)`` with a differentiable scalar total.
    """
    pred_coords_all = output.coordinates
    if pred_coords_all is None:
        raise ValueError("RFdiffusion3 training requires output.coordinates")
    aug_target_all = output.augmented_target_coordinates
    noise_level_all = output.noise_level
    if aug_target_all is None or noise_level_all is None:
        raise ValueError(
            "RFdiffusion3 training requires output.augmented_target_coordinates and output.noise_level; "
            "pass target to RfDiffusion3Model.forward"
        )

    batch_size = int(noise_level_all.shape[0])
    device = noise_level_all.device
    dtype = noise_level_all.dtype

    mse_items: list[Tensor] = []
    lddt_items: list[Tensor] = []
    seq_items: list[Tensor] = []

    for idx in range(batch_size):
        pred_i = _item(pred_coords_all, idx).to(device=device, dtype=dtype).unsqueeze(0)  # (1, D, L, 3)
        targ_i = _item(aug_target_all, idx).to(device=device, dtype=dtype).unsqueeze(0)  # (1, D, L, 3)
        sigma_i = noise_level_all[idx].to(device=device, dtype=dtype).unsqueeze(0)  # (1, D)
        res_i = _item(target.coordinate_mask, idx).to(device=device).bool().unsqueeze(0)  # (1, L)
        if input.atom_mask is not None:
            res_i = res_i & _item(input.atom_mask, idx).to(device=device).bool().unsqueeze(0)
        tok_idx = _item(input.atom_to_token, idx).to(device=device, dtype=torch.long)
        num_tokens = int(_item(target.token_mask, idx).shape[0])
        safe_tok = tok_idx.clamp(0, max(num_tokens - 1, 0))

        is_dna = _item(input.is_dna, idx).to(device=device).bool()
        is_rna = _item(input.is_rna, idx).to(device=device).bool()
        is_nuc_atom = (is_dna | is_rna).index_select(0, safe_tok).unsqueeze(0)

        is_lig_atom = _item(input.is_ligand, idx).to(device=device).bool().index_select(0, safe_tok)
        is_polar_atom = _item(input.is_polar, idx).to(device=device).bool().index_select(0, safe_tok)
        is_virt_atom = _item(input.is_virtual, idx).to(device=device).bool()
        atom_w = torch.ones_like(tok_idx, dtype=dtype)
        atom_w = torch.where(is_virt_atom, atom_w * alpha_virtual_atom, atom_w)
        atom_w = torch.where(is_lig_atom, atom_w * alpha_ligand, atom_w)
        atom_w = torch.where(is_polar_atom, atom_w * alpha_polar_residues, atom_w)
        atom_w = atom_w.unsqueeze(0)

        # 1. Weighted EDM MSE clamped to max=2.0 (matching Foundry DiffusionLoss)
        mse_raw = weighted_edm_mse_loss(
            pred_i,
            targ_i,
            sigma_i,
            res_i,
            atom_weight=atom_w,
            sigma_data=sigma_data,
            rotational_alignment=False,
            backend=backend,
        )
        mse_val = torch.nan_to_num(mse_raw, nan=0.0).clamp(max=2.0).mean()
        mse_items.append(mse_val)

        # 2. Smooth atom lDDT loss
        if lddt_weight > 0 and int(res_i.sum().item()) > 1:
            lddt_raw = smooth_lddt_loss(
                pred_i,
                targ_i,
                res_i,
                is_nuc_atom,
                backend=backend,
            )
            lddt_val = torch.nan_to_num(lddt_raw, nan=0.0).mean()
        else:
            lddt_val = pred_i.sum() * 0.0
        lddt_items.append(lddt_val)

        # 3. Sequence cross-entropy clamped to max=4.0 (matching Foundry SequenceLoss)
        if output.sequence_logits is not None and sequence_weight > 0:
            seq_logits = _item(output.sequence_logits, idx).to(device=device, dtype=dtype)  # (D, I, V)
            gt_seq = _item(target.token_ids, idx).to(device=device, dtype=torch.long)  # (I,)
            tok_mask = _item(target.token_mask, idx).to(device=device).bool()
            if input.token_mask is not None:
                tok_mask = tok_mask & _item(input.token_mask, idx).to(device=device).bool()
            # Score non-fixed motif tokens when any are unmasked; else all valid tokens.
            fixed_seq = _item(input.is_motif_token_with_fully_fixed_coord, idx).to(device=device).bool()
            seq_mask = tok_mask & (~fixed_seq)
            if not bool(seq_mask.any()):
                seq_mask = tok_mask
            if bool(seq_mask.any()):
                gt_exp = gt_seq.clamp(0, seq_logits.shape[-1] - 1).unsqueeze(0).expand(seq_logits.shape[0], -1)
                ce = cross_entropy(seq_logits, gt_exp, backend=backend)
                w_seq = seq_mask.to(ce.dtype).unsqueeze(0)
                seq_ce = (ce * w_seq).sum(dim=-1) / w_seq.sum(dim=-1).clamp_min(1.0)
                seq_val = seq_ce.mean().clamp(max=4.0)
            else:
                seq_val = seq_logits.sum() * 0.0
        else:
            seq_val = pred_i.sum() * 0.0
        seq_items.append(seq_val)

    mse_mean = torch.stack(mse_items).mean()
    lddt_mean = torch.stack(lddt_items).mean()
    seq_mean = torch.stack(seq_items).mean()
    diff_total = diffusion_weight * (mse_mean + lddt_weight * lddt_mean)
    total = diff_total + sequence_weight * seq_mean
    return total, {
        "edm_mse": mse_mean,
        "smooth_lddt": lddt_mean,
        "sequence_ce": seq_mean,
    }


class RfDiffusion3Loss(nn.Module):
    r"""Callable module wrapping the RFdiffusion3 EDM diffusion and sequence loss.

    Args:
        sigma_data: Positive EDM data scale used by the denoising module.
        diffusion_weight: Weight on the diffusion loss total.
        lddt_weight: Weight on smooth atom lDDT inside the diffusion loss.
        sequence_weight: Weight on clamped token-level sequence cross-entropy.
        alpha_ligand: Relative MSE weight for ligand atoms.
        alpha_virtual_atom: Relative MSE weight for virtual atoms.
        alpha_polar_residues: Relative MSE weight for polar-residue atoms.
        backend: Operator provider forwarded to shared loss primitives.
    """

    def __init__(
        self,
        *,
        sigma_data: float = 16.0,
        diffusion_weight: float = 1.0,
        lddt_weight: float = 1.0,
        sequence_weight: float = 1.0,
        alpha_ligand: float = 2.0,
        alpha_virtual_atom: float = 1.0,
        alpha_polar_residues: float = 1.0,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.sigma_data = sigma_data
        self.diffusion_weight = diffusion_weight
        self.lddt_weight = lddt_weight
        self.sequence_weight = sequence_weight
        self.alpha_ligand = alpha_ligand
        self.alpha_virtual_atom = alpha_virtual_atom
        self.alpha_polar_residues = alpha_polar_residues
        self.backend = backend

    def forward(
        self,
        output: RfDiffusion3Output,
        input: RfDiffusion3Input,
        target: RfDiffusion3StructureTarget,
    ) -> Tensor:
        r"""Compute the scalar weighted RFdiffusion3 training loss."""
        total, _ = rfdiffusion3_loss(
            output,
            input,
            target,
            sigma_data=self.sigma_data,
            diffusion_weight=self.diffusion_weight,
            lddt_weight=self.lddt_weight,
            sequence_weight=self.sequence_weight,
            alpha_ligand=self.alpha_ligand,
            alpha_virtual_atom=self.alpha_virtual_atom,
            alpha_polar_residues=self.alpha_polar_residues,
            backend=self.backend,
        )
        return total


__all__ = ["RfDiffusion3Loss", "rfdiffusion3_loss"]
