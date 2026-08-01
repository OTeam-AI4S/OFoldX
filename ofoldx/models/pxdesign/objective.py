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

r"""Training objectives for PXDesign (Protenix-aligned coordinate diffusion losses)."""

from __future__ import annotations

import torch
from danling.tensors import NestedTensor
from torch import Tensor, nn

from ...functions.diffusion.loss import bond_loss as shared_bond_loss
from ...functions.diffusion.loss import smooth_lddt_loss as shared_smooth_lddt_loss
from ...functions.diffusion.loss import weighted_edm_mse_loss
from .model import PxDesignInput, PxDesignOutput, PxDesignStructureTarget


class PxDesignLoss(nn.Module):
    r"""
    Protenix-aligned coordinate diffusion objective for PXDesign training.

    Combines rigidly aligned weighted EDM MSE, smooth atom lDDT, and covalent bond-length MSE
    over designed/scored atoms using the shared stateless primitives in
    ``ofoldx.functions.diffusion.loss``.

    Args:
        sigma_data: Positive EDM data scale in angstroms.
        edm_weight: Weight on the weighted EDM coordinate MSE term (PXDesign paper ``4.0``).
        smooth_lddt_weight: Weight on the smooth atom lDDT term (PXDesign paper ``1.0``).
        bond_weight: Weight on the covalent bond-length MSE term.
        designed_only: When ``True``, score only resolved atoms belonging to designed tokens.
            When ``False``, score all resolved atoms. When ``None`` (default), restrict to
            designed tokens whenever a structure has resolved designed atoms and fall back to
            all resolved atoms otherwise.
        backend: Operator provider forwarded to shared loss primitives.
    """

    def __init__(
        self,
        *,
        sigma_data: float = 16.0,
        edm_weight: float = 4.0,
        smooth_lddt_weight: float = 1.0,
        bond_weight: float = 4.0,
        designed_only: bool | None = None,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.sigma_data = float(sigma_data)
        self.edm_weight = float(edm_weight)
        self.smooth_lddt_weight = float(smooth_lddt_weight)
        self.bond_weight = float(bond_weight)
        self.designed_only = designed_only
        self.backend = backend

    def forward(
        self,
        output: PxDesignOutput,
        input: PxDesignInput,
        target: PxDesignStructureTarget,
    ) -> Tensor:
        total, _ = pxdesign_loss(
            output,
            input,
            target,
            sigma_data=self.sigma_data,
            edm_weight=self.edm_weight,
            smooth_lddt_weight=self.smooth_lddt_weight,
            bond_weight=self.bond_weight,
            designed_only=self.designed_only,
            backend=self.backend,
        )
        return total


def pxdesign_loss(
    output: PxDesignOutput,
    input: PxDesignInput,
    target: PxDesignStructureTarget,
    *,
    sigma_data: float = 16.0,
    edm_weight: float = 4.0,
    smooth_lddt_weight: float = 1.0,
    bond_weight: float = 4.0,
    designed_only: bool | None = None,
    backend: str = "auto",
) -> tuple[Tensor, dict[str, Tensor]]:
    r"""
    Compute PXDesign's weighted diffusion structure loss and per-term diagnostics.

    Handles both dense single/batched tensors and ragged ``NestedTensor`` batches.
    """
    scored = _scored_atom_mask(input, target, designed_only=designed_only)
    edm_per_sample = weighted_edm_mse_loss(
        output.coordinates,
        output.augmented_target_coordinates,
        output.noise_level,
        scored,
        sigma_data=sigma_data,
        backend=backend,
    )
    lddt_per_sample = _eval_smooth_lddt(
        output.coordinates,
        output.augmented_target_coordinates,
        scored,
        target.atom_is_nucleotide,
        backend=backend,
    )
    bond_per_sample = _eval_bond_loss(
        output.coordinates,
        output.augmented_target_coordinates,
        target.bond_atom_index,
        target.bond_mask,
        scored,
    )
    edm_item = _scope_mean(edm_per_sample, dim=-1)
    lddt_item = _scope_mean(lddt_per_sample, dim=-1)
    bond_item = _scope_mean(bond_per_sample, dim=-1)
    losses = {
        "edm_mse_loss": edm_item,
        "smooth_lddt_loss": lddt_item,
        "bond_loss": bond_item,
    }
    total = (
        torch.stack(
            (
                edm_weight * edm_item,
                smooth_lddt_weight * lddt_item,
                bond_weight * bond_item,
            )
        )
        .nansum(dim=0)
        .mean()
    )
    return total, {name: _scope_mean(value) for name, value in losses.items()}


def _scored_atom_mask(
    input: PxDesignInput,
    target: PxDesignStructureTarget,
    *,
    designed_only: bool | None,
) -> Tensor:
    r"""Build dense or nested boolean mask of scored atoms."""
    if isinstance(input.atom_mask, NestedTensor):
        items: list[Tensor] = []
        for am, tm, at, df in zip(
            input.atom_mask.unbind(0),
            target.coordinate_mask.unbind(0),
            input.atom_to_token.unbind(0),
            input.design_features.unbind(0),
            strict=True,
        ):
            items.append(_scored_single(am, tm, at, df, designed_only=designed_only))
        return NestedTensor(
            items,
            ragged_dims=input.atom_mask.ragged_dims,
            batch_first=input.atom_mask.batch_first,
            padding_value=False,
            mask_value=False,
        )
    resolved = input.atom_mask.bool() & target.coordinate_mask.bool()
    if designed_only is False:
        return resolved
    tok_idx = input.atom_to_token.long().clamp_min(0)
    designed = input.design_features.squeeze(-1).bool().gather(1, tok_idx)
    if designed_only is True:
        return resolved & designed
    has_designed = (resolved & designed).any(dim=-1, keepdim=True)
    return torch.where(has_designed, resolved & designed, resolved)


def _scored_single(
    atom_mask: Tensor,
    coord_mask: Tensor,
    atom_to_token: Tensor,
    design_features: Tensor,
    *,
    designed_only: bool | None,
) -> Tensor:
    resolved = atom_mask.bool() & coord_mask.bool()
    if designed_only is False:
        return resolved
    designed = design_features.squeeze(-1).bool().index_select(0, atom_to_token.long().clamp_min(0))
    if designed_only is True:
        return resolved & designed
    return (resolved & designed) if bool((resolved & designed).any()) else resolved


def _eval_smooth_lddt(
    predicted_coordinates: Tensor,
    target_coordinates: Tensor,
    scored_mask: Tensor,
    atom_is_nucleotide: Tensor,
    *,
    backend: str,
) -> Tensor:
    r"""Evaluate ``smooth_lddt_loss`` for dense or ragged ``NestedTensor`` batches."""
    if isinstance(predicted_coordinates, NestedTensor):
        rows: list[Tensor] = []
        for p_i, t_i, m_i, n_i in zip(
            predicted_coordinates.unbind(0),
            target_coordinates.unbind(0),
            scored_mask.unbind(0),
            atom_is_nucleotide.unbind(0),
            strict=True,
        ):
            rows.append(
                shared_smooth_lddt_loss(
                    p_i.unsqueeze(0),
                    t_i.unsqueeze(0),
                    m_i.unsqueeze(0),
                    n_i.unsqueeze(0),
                    backend=backend,
                )[0]
            )
        return torch.stack(rows, dim=0)
    return shared_smooth_lddt_loss(
        predicted_coordinates,
        target_coordinates,
        scored_mask,
        atom_is_nucleotide,
        backend=backend,
    )


def _eval_bond_loss(
    predicted_coordinates: Tensor,
    target_coordinates: Tensor,
    bond_atom_index: Tensor,
    bond_mask: Tensor,
    scored_mask: Tensor,
) -> Tensor:
    r"""Evaluate ``bond_loss`` restricted to scored endpoints for dense or nested batches."""
    device = predicted_coordinates.device
    if isinstance(predicted_coordinates, NestedTensor):
        rows: list[Tensor] = []
        for p_i, t_i, bi, bm, sm in zip(
            predicted_coordinates.unbind(0),
            target_coordinates.unbind(0),
            bond_atom_index.unbind(0),
            bond_mask.unbind(0),
            scored_mask.unbind(0),
            strict=True,
        ):
            bi_l = bi.to(device=device, dtype=torch.long)
            bm_b = bm.to(device=device, dtype=torch.bool)
            if bi_l.shape[0] > 0:
                sm_b = sm.to(device=device, dtype=torch.bool)
                safe = bi_l.clamp(0, max(sm_b.shape[0] - 1, 0))
                bm_b = bm_b & sm_b.index_select(0, safe[:, 0]) & sm_b.index_select(0, safe[:, 1])
            rows.append(
                shared_bond_loss(
                    p_i.unsqueeze(0),
                    t_i.unsqueeze(0),
                    bi_l.unsqueeze(0),
                    bm_b.unsqueeze(0),
                )[0]
            )
        return torch.stack(rows, dim=0)
    bi_l = bond_atom_index.to(device=device, dtype=torch.long)
    bm_b = bond_mask.to(device=device, dtype=torch.bool)
    if bi_l.shape[1] > 0:
        sm_b = scored_mask.to(device=device, dtype=torch.bool)
        safe = bi_l.clamp(0, max(sm_b.shape[1] - 1, 0))
        bm_b = bm_b & sm_b.gather(1, safe[..., 0]) & sm_b.gather(1, safe[..., 1])
    return shared_bond_loss(predicted_coordinates, target_coordinates, bi_l, bm_b)


def _scope_mean(loss: Tensor, dim: int | None = None) -> Tensor:
    r"""Average non-NaN entries along ``dim`` and return NaN on empty scopes."""
    count = (~loss.isnan()).sum(dim=dim)
    return (loss.nansum(dim=dim) / count.clamp_min(1)).masked_fill(count == 0, float("nan"))
