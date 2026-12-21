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

r"""Paper-based training objective for RFdiffusion All-Atom.

.. note::
    **Provenance:** Upstream ``RosettaCommons/RFdiffusion`` did not release training
    scripts for RFdiffusion All-Atom. This implementation follows the published objective
    in Krishna et al. (2024), *Science* 384:eadl2528: clamped frame denoising loss
    ``LFrame`` (Cα MSE plus rotation-matrix Frobenius error
    :math:`\|I - \hat{R}^\top R_0\|_F^2`), distogram/orientation cross-entropy ``L2D``
    (``c6d_loss``), and auxiliary sequence, bond geometry, and chirality terms.
"""

from __future__ import annotations

import torch
from danling.tensors import NestedTensor
from torch import Tensor, nn

from ...functions.kinematics.nucleic import pair_geometry, pair_geometry_bins
from ...functions.losses.allatom import chiral_loss
from ...functions.losses.cross_entropy import cross_entropy
from ...functions.losses.structure import backbone_bond_geometry_loss, c6d_loss
from ...functions.residue.nucleic import rigid_from_3_points
from .model import RfDiffusionAAInput, RfDiffusionAAOutput, RfDiffusionAAStructureTarget

#: Default paper-based loss weights for RFdiffusionAA training (Krishna et al. 2024).
DEFAULT_LOSS_WEIGHTS: dict[str, float] = {
    "ca_mse": 1.0,
    "rotation_mse": 1.0,
    "c6d": 0.5,
    "sequence": 0.1,
    "bond_geometry": 0.05,
    "chiral": 0.05,
}


def _item(field: Tensor, index: int) -> Tensor:
    r"""Extract batch item ``index`` without a leading batch axis."""
    return field[index] if isinstance(field, NestedTensor) else field[index]


def rfdiffusionaa_loss(
    output: RfDiffusionAAOutput,
    input: RfDiffusionAAInput,
    target: RfDiffusionAAStructureTarget,
    *,
    frame_clamp: float = 100.0,
    weights: dict[str, float] | None = None,
    backend: str = "auto",
) -> tuple[Tensor, dict[str, Tensor]]:
    r"""Compute the paper-based RFdiffusionAA training objective (Krishna et al. 2024).

    Args:
        output: Predictions from one :class:`RfDiffusionAAModel` forward pass.
        input: Corresponding :class:`RfDiffusionAAInput` batch.
        target: Clean :class:`RfDiffusionAAStructureTarget` coordinate and token truth.
        frame_clamp: Maximum squared frame error clamp before averaging.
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
        pred_coords = _item(output.coordinates, idx).to(device=device, dtype=dtype)  # (L, 36, 3)
        true_coords = _item(target.coordinates, idx).to(device=device, dtype=dtype)  # (L, 36, 3)
        coord_mask = _item(target.coordinate_mask, idx).to(device=device).bool()
        tok_mask = _item(target.token_mask, idx).to(device=device).bool()
        token_ids = _item(target.token_ids, idx).to(device=device, dtype=torch.long)
        res_idx = _item(input.residue_indices, idx).to(device=device, dtype=torch.long)
        chirals = _item(input.chiral_constraints, idx).to(device=device, dtype=dtype)
        motif_mask = (
            torch.zeros(pred_coords.shape[0], device=device, dtype=torch.bool)
            if input.motif_mask is None
            else _item(input.motif_mask, idx).to(device=device).bool()
        )
        pred_bb = pred_coords[:, :3, :]
        true_bb = true_coords[:, :3, :]
        bb_valid = coord_mask[:, :3].all(dim=-1) & tok_mask
        score_mask = bb_valid & (~motif_mask)
        if not bool(score_mask.any()):
            score_mask = bb_valid

        with torch.autocast(device_type=device.type, enabled=False):
            p_f = pred_bb.float()
            t_f = true_bb.float()
            if bool(score_mask.any()):
                ca_err = (p_f[:, 1, :] - t_f[:, 1, :]).square().sum(dim=-1)
                ca_mse = (
                    ca_err.clamp(max=frame_clamp) * score_mask.float()
                ).sum() / score_mask.float().sum().clamp_min(1.0)
                r_pred, _ = rigid_from_3_points(p_f[None, :, 0], p_f[None, :, 1], p_f[None, :, 2])
                r_true, _ = rigid_from_3_points(t_f[None, :, 0], t_f[None, :, 1], t_f[None, :, 2])
                eye = torch.eye(3, device=device, dtype=torch.float32)
                rot_err = (eye - r_pred[0].transpose(-1, -2) @ r_true[0]).square().sum(dim=(-1, -2))
                rot_mse = (
                    rot_err.clamp(max=frame_clamp) * score_mask.float()
                ).sum() / score_mask.float().sum().clamp_min(1.0)
            else:
                ca_mse = p_f.sum() * 0.0
                rot_mse = p_f.sum() * 0.0
            ca_mse = ca_mse.to(dtype=dtype)
            rot_mse = rot_mse.to(dtype=dtype)

        pair_mask = (bb_valid[:, None] & bb_valid[None, :]).unsqueeze(0).to(dtype=dtype)
        c6d_labels = pair_geometry_bins(pair_geometry(true_bb.unsqueeze(0)))
        c6d_logits = (
            _item(output.distogram_logits, idx).to(device=device, dtype=dtype).unsqueeze(0),
            _item(output.omega_logits, idx).to(device=device, dtype=dtype).unsqueeze(0),
            _item(output.theta_logits, idx).to(device=device, dtype=dtype).unsqueeze(0),
            _item(output.phi_logits, idx).to(device=device, dtype=dtype).unsqueeze(0),
        )
        c6d_term = c6d_loss(c6d_logits, c6d_labels, pair_mask, backend=backend).sum()

        seq_logits = _item(output.sequence_logits, idx).to(device=device, dtype=dtype)
        if bool(score_mask.any()):
            ce = cross_entropy(seq_logits, token_ids.clamp(0, seq_logits.shape[-1] - 1), backend=backend)
            seq_term = (ce * score_mask.to(ce.dtype)).sum() / score_mask.to(ce.dtype).sum().clamp_min(1.0)
        else:
            seq_term = seq_logits.sum() * 0.0

        geom_term = backbone_bond_geometry_loss(
            token_ids,
            res_idx.unsqueeze(0),
            pred_coords.unsqueeze(0),
        ).to(dtype=dtype)
        with torch.autocast(device_type=device.type, enabled=False):
            ch_term = chiral_loss(pred_coords.float().unsqueeze(0), chirals.float()).to(dtype=dtype)
            if not bool(torch.isfinite(ch_term)):
                ch_term = pred_coords.sum() * 0.0

        per_item["ca_mse"].append(ca_mse)
        per_item["rotation_mse"].append(rot_mse)
        per_item["c6d"].append(c6d_term)
        per_item["sequence"].append(seq_term)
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


class RfDiffusionAALoss(nn.Module):
    r"""Callable module wrapping the paper-based RFdiffusionAA training objective.

    Upstream ``RosettaCommons/RFdiffusion`` did not release training scripts for
    RFdiffusionAA; this module implements the objective described in Krishna et al. (2024).

    Args:
        frame_clamp: Maximum squared frame error clamp.
        weights: Optional override mapping for loss term weights.
        backend: Operator provider forwarded to shared loss primitives.
    """

    def __init__(
        self,
        *,
        frame_clamp: float = 100.0,
        weights: dict[str, float] | None = None,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.frame_clamp = frame_clamp
        self.weights = dict(DEFAULT_LOSS_WEIGHTS if weights is None else {**DEFAULT_LOSS_WEIGHTS, **weights})
        self.backend = backend

    def forward(
        self,
        output: RfDiffusionAAOutput,
        input: RfDiffusionAAInput,
        target: RfDiffusionAAStructureTarget,
    ) -> Tensor:
        r"""Compute the scalar weighted RFdiffusionAA training loss."""
        total, _ = rfdiffusionaa_loss(
            output,
            input,
            target,
            frame_clamp=self.frame_clamp,
            weights=self.weights,
            backend=self.backend,
        )
        return total


__all__ = ["DEFAULT_LOSS_WEIGHTS", "RfDiffusionAALoss", "rfdiffusionaa_loss"]
