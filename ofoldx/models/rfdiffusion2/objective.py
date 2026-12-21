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

r"""Training objective for RFdiffusion2 all-atom flow matching.

Implements the upstream RFdiffusion2 training objective matching
``RFdiffusion2/rf2aa/loss/``: backbone frame-aligned point error (FAPE) and PAE,
coordinate displacement MSE on diffused/resolved atoms, ``c6d`` distogram and
orientation cross-entropy, masked sequence cross-entropy, PDE cross-entropy,
all-atom lDDT loss, backbone bond geometry restraint, and chirality restraint.
"""

from __future__ import annotations

import torch
from danling.tensors import NestedTensor
from torch import Tensor, nn

from ...functions.kinematics.nucleic import pair_geometry, pair_geometry_bins
from ...functions.losses.allatom import chiral_loss
from ...functions.losses.cross_entropy import cross_entropy
from ...functions.losses.structure import (
    allatom_lddt_loss,
    backbone_bond_geometry_loss,
    c6d_loss,
    structure_loss,
)
from .model import RfDiffusion2Input, RfDiffusion2Output, RfDiffusion2StructureTarget

#: Default weights for RFdiffusion2 flow-matching multitask loss terms.
DEFAULT_LOSS_WEIGHTS: dict[str, float] = {
    "structure": 1.0,
    "coordinate_mse": 1.0,
    "c6d": 1.0,
    "sequence": 1.0,
    "pair_error": 0.1,
    "distance_error": 0.1,
    "lddt": 0.1,
    "bond_geometry": 0.1,
    "chiral": 0.1,
}


def _item(field: Tensor, index: int) -> Tensor:
    r"""Extract batch item ``index`` without a leading batch axis."""
    return field[index] if isinstance(field, NestedTensor) else field[index]


def _pde_term(
    pde_logits: Tensor,
    pred_bb: Tensor,
    true_bb: Tensor,
    pair_mask: Tensor,
    *,
    bin_step: float = 0.3,
    backend: str = "auto",
) -> Tensor:
    r"""Compute predicted distance error cross-entropy from CA distance errors."""
    with torch.no_grad():
        err = (torch.cdist(pred_bb[:, 1, :], pred_bb[:, 1, :]) - torch.cdist(true_bb[:, 1, :], true_bb[:, 1, :])).abs()
        nbin = int(pde_logits.shape[1])
        bins = torch.linspace(bin_step, bin_step * (nbin - 1), nbin - 1, device=pde_logits.device, dtype=err.dtype)
        labels = torch.bucketize(err, bins, right=True).long().unsqueeze(0)
    ce = cross_entropy(pde_logits.movedim(1, -1), labels, backend=backend)
    return (ce * pair_mask).sum() / pair_mask.sum().clamp_min(1e-6)


def rfdiffusion2_loss(
    output: RfDiffusion2Output,
    input: RfDiffusion2Input,
    target: RfDiffusion2StructureTarget,
    *,
    weights: dict[str, float] | None = None,
    backend: str = "auto",
) -> tuple[Tensor, dict[str, Tensor]]:
    r"""Compute the RFdiffusion2 multitask flow-matching training objective.

    Args:
        output: Predictions from one :class:`RfDiffusion2Model` forward pass.
        input: Corresponding :class:`RfDiffusion2Input` batch.
        target: Clean :class:`RfDiffusion2StructureTarget` coordinate and sequence truth.
        weights: Optional override mapping for loss term weights.
        backend: Operator provider forwarded to shared loss primitives.

    Returns:
        Tuple ``(total_loss, term_dict)`` with a differentiable scalar total.
    """
    w = DEFAULT_LOSS_WEIGHTS if weights is None else {**DEFAULT_LOSS_WEIGHTS, **weights}
    batch_size = int(output.coordinates.shape[0])
    device = output.coordinates.device
    dtype = output.coordinates.dtype

    per_item: dict[str, list[Tensor]] = {name: [] for name in DEFAULT_LOSS_WEIGHTS}

    for idx in range(batch_size):
        pred_coords = _item(output.coordinates, idx).to(device=device, dtype=dtype)
        true_coords = _item(target.coordinates, idx).to(device=device, dtype=dtype)
        coord_mask = _item(target.coordinate_mask, idx).to(device=device).bool()
        tok_mask = _item(target.token_mask, idx).to(device=device).bool()
        token_ids = _item(target.token_ids, idx).to(device=device, dtype=torch.long)
        res_idx = _item(input.residue_index, idx).to(device=device, dtype=torch.long)
        chain_idx = _item(input.chain_index, idx).to(device=device, dtype=torch.long)
        motif_mask = _item(input.motif_mask, idx).to(device=device).bool()
        seq_vis = _item(input.sequence_visible_mask, idx).to(device=device).bool()
        chirals = _item(input.chiral_atom_index, idx).to(device=device, dtype=dtype)
        length = int(pred_coords.shape[0])

        same_chain = (chain_idx[:, None] == chain_idx[None, :]).unsqueeze(0).to(dtype=torch.long)
        bb_valid = coord_mask[:, :3].all(dim=-1) & tok_mask
        pair_mask = (bb_valid[:, None] & bb_valid[None, :]).unsqueeze(0).to(dtype=dtype)
        true_bb = true_coords[:, :3, :].unsqueeze(0)

        # 1. Backbone FAPE + PAE
        raw_frames = _item(output.backbone_frames, idx).to(device=device, dtype=dtype)
        pred_frames = raw_frames.unsqueeze(1).contiguous() if raw_frames.ndim == 4 else raw_frames.contiguous()
        pae_logits = _item(output.pae_logits, idx).to(device=device, dtype=dtype).unsqueeze(0)
        with torch.autocast(device_type=device.type, enabled=False):
            fape_term, _layer_loss, pae_term = structure_loss(
                token_ids.unsqueeze(0),
                pred_frames.float(),
                true_bb.float(),
                pae_logits.float(),
                pair_mask.float(),
                same_chain,
                backend=backend,
            )
            fape_term = fape_term.to(dtype=dtype)
            pae_term = pae_term.to(dtype=dtype)

        # 2. Coordinate displacement MSE (prefer diffused atoms; fall back to all valid atoms).
        eff_mask = coord_mask & tok_mask[:, None]
        score_mask = eff_mask & (~motif_mask)[:, None]
        if not bool(score_mask.any()):
            score_mask = eff_mask
        if bool(score_mask.any()):
            diff = torch.where(score_mask[..., None], pred_coords - true_coords, torch.zeros_like(pred_coords))
            coord_mse = diff.square().sum() / (3.0 * score_mask.to(dtype=dtype).sum().clamp_min(1.0))
        else:
            coord_mse = pred_coords.sum() * 0.0

        # 3. c6d distogram/orientogram CE
        c6d_labels = pair_geometry_bins(pair_geometry(true_bb))
        c6d_logits = (
            _item(output.distogram_logits, idx).to(device=device, dtype=dtype).unsqueeze(0),
            _item(output.omega_logits, idx).to(device=device, dtype=dtype).unsqueeze(0),
            _item(output.theta_logits, idx).to(device=device, dtype=dtype).unsqueeze(0),
            _item(output.phi_logits, idx).to(device=device, dtype=dtype).unsqueeze(0),
        )
        c6d_term = c6d_loss(c6d_logits, c6d_labels, pair_mask, backend=backend).sum()

        # 4. Sequence CE on masked/designed tokens (fallback to all valid tokens when all visible).
        seq_logits = _item(output.sequence_logits, idx).to(device=device, dtype=dtype)
        finite_classes = torch.isfinite(seq_logits).all(dim=0)
        safe_targets = token_ids.clamp(0, seq_logits.shape[-1] - 1)
        seq_mask = (~seq_vis) & tok_mask & finite_classes.index_select(0, safe_targets)
        if not bool(seq_mask.any()):
            seq_mask = tok_mask & finite_classes.index_select(0, safe_targets)
        if bool(seq_mask.any()):
            safe_logits = torch.where(finite_classes[None, :], seq_logits, torch.full_like(seq_logits, -1e9))
            ce = cross_entropy(safe_logits, safe_targets, backend=backend)
            seq_term = (ce * seq_mask.to(ce.dtype)).sum() / seq_mask.to(ce.dtype).sum().clamp_min(1.0)
        else:
            seq_term = torch.where(finite_classes[None, :], seq_logits, torch.zeros_like(seq_logits)).sum() * 0.0

        # 5. PDE cross-entropy
        pde_logits = _item(output.pde_logits, idx).to(device=device, dtype=dtype).unsqueeze(0)
        pde_term = _pde_term(pde_logits, pred_coords[:, :3, :], true_coords[:, :3, :], pair_mask, backend=backend)

        # 6. All-atom lDDT loss
        lddt_logits = _item(output.plddt_logits, idx).to(device=device, dtype=dtype).unsqueeze(0)
        if bool(eff_mask.any()) and length > 1:
            lddt_term, _ = allatom_lddt_loss(
                pred_coords.unsqueeze(0),
                true_coords,
                lddt_logits,
                res_idx.unsqueeze(0),
                eff_mask.unsqueeze(0),
                same_chain=same_chain,
                backend=backend,
            )
        else:
            lddt_term = lddt_logits.sum() * 0.0

        # 7. Bond geometry & chirality restraints
        geom_term = backbone_bond_geometry_loss(
            token_ids,
            res_idx.unsqueeze(0),
            pred_coords.unsqueeze(0),
        ).to(dtype=dtype)
        with torch.autocast(device_type=device.type, enabled=False):
            ch_term = chiral_loss(pred_coords.float().unsqueeze(0), chirals.float()).to(dtype=dtype)
            if not bool(torch.isfinite(ch_term)):
                ch_term = pred_coords.sum() * 0.0

        per_item["structure"].append(fape_term)
        per_item["coordinate_mse"].append(coord_mse)
        per_item["c6d"].append(c6d_term)
        per_item["sequence"].append(seq_term)
        per_item["pair_error"].append(pae_term)
        per_item["distance_error"].append(pde_term)
        per_item["lddt"].append(lddt_term)
        per_item["bond_geometry"].append(geom_term)
        per_item["chiral"].append(ch_term)

    terms = {name: torch.stack(values).mean() for name, values in per_item.items()}
    zero = (
        output.coordinates.values().new_zeros(())
        if isinstance(output.coordinates, NestedTensor)
        else output.coordinates.new_zeros(())
    )
    total = sum((w[name] * terms[name] for name in terms), start=zero)
    return total, terms


class RfDiffusion2Loss(nn.Module):
    r"""Callable module wrapping the RFdiffusion2 multitask flow-matching objective.

    Args:
        weights: Optional override mapping for loss term weights.
        backend: Operator provider forwarded to shared loss primitives.
    """

    def __init__(
        self,
        *,
        weights: dict[str, float] | None = None,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.weights = dict(DEFAULT_LOSS_WEIGHTS if weights is None else {**DEFAULT_LOSS_WEIGHTS, **weights})
        self.backend = backend

    def forward(
        self,
        output: RfDiffusion2Output,
        input: RfDiffusion2Input,
        target: RfDiffusion2StructureTarget,
    ) -> Tensor:
        r"""Compute the scalar weighted RFdiffusion2 training loss."""
        total, _ = rfdiffusion2_loss(output, input, target, weights=self.weights, backend=self.backend)
        return total


__all__ = ["DEFAULT_LOSS_WEIGHTS", "RfDiffusion2Loss", "rfdiffusion2_loss"]
