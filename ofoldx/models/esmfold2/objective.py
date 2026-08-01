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

r"""ESMFold2 and experimental ESMFold2 training objectives.

Composes the shared diffusion and confidence primitives from
``ofoldx.functions.diffusion.loss`` following Candido et al. (2026).
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn

from ...functions.diffusion.loss import (
    bond_loss,
    distogram_loss,
    pae_confidence_loss,
    pde_confidence_loss,
    plddt_confidence_loss,
    resolved_confidence_loss,
    smooth_lddt_loss,
    weighted_edm_mse_loss,
)


def _finite_mean(values: Tensor, fallback: Tensor) -> Tensor:
    r"""Average finite entries of ``values``, falling back to a zero-grad scalar if empty."""
    finite = torch.isfinite(values)
    if not bool(finite.any()):
        return fallback
    return values[finite].mean()


def esmfold2_loss(
    output: Any,
    target: Any,
    *,
    sigma_data: float = 16.0,
    structure_weight: float = 4.0,
    mse_weight: float = 1.0,
    smooth_lddt_weight: float = 1.0,
    bond_weight: float = 1.0,
    distogram_weight: float = 0.03,
    confidence_weight: float = 1.0e-4,
    plddt_weight: float = 1.0,
    pae_weight: float = 1.0,
    pde_weight: float = 1.0,
    resolved_weight: float = 1.0,
    min_distogram_bin: float = 2.3125,
    max_distogram_bin: float = 21.6875,
    max_pae_distance: float = 32.0,
    max_pde_distance: float = 32.0,
    backend: str = "auto",
) -> Tensor:
    r"""
    Compute the composite ESMFold2 diffusion, distogram, and confidence training loss.

    Provenance:
        Uses shared OFoldX diffusion/confidence primitives matching ESMFold2
        (Candido et al., 2026).
    """
    pred_coords = output.coordinates
    device = pred_coords.device
    loss_dtype = torch.promote_types(pred_coords.dtype, torch.float32)
    zero = pred_coords.sum().to(loss_dtype) * 0.0

    resolved = target.coordinate_mask.bool() & target.atom_mask.bool()
    aug_target = getattr(output, "augmented_target_coordinates", None)
    noise_level = getattr(output, "noise_level", None)
    if aug_target is None:
        aug_target = target.coordinates.unsqueeze(1).expand_as(pred_coords)
    if noise_level is None:
        noise_level = pred_coords.new_full(pred_coords.shape[:2], sigma_data)

    mse_term = _finite_mean(
        weighted_edm_mse_loss(
            pred_coords.to(loss_dtype),
            aug_target.to(device=device, dtype=loss_dtype),
            noise_level.to(device=device, dtype=loss_dtype),
            resolved.to(device=device),
            sigma_data=sigma_data,
            backend=backend,
        ),
        zero,
    )
    slddt_term = _finite_mean(
        smooth_lddt_loss(
            pred_coords.to(loss_dtype),
            aug_target.to(device=device, dtype=loss_dtype),
            resolved.to(device=device),
            target.atom_is_nucleotide.to(device=device),
            backend=backend,
        ),
        zero,
    )
    if bond_weight > 0 and bool(target.bond_mask.any()):
        b_term = _finite_mean(
            bond_loss(
                pred_coords.to(loss_dtype),
                aug_target.to(device=device, dtype=loss_dtype),
                target.bond_atom_index.to(device=device),
                target.bond_mask.to(device=device),
            ),
            zero,
        )
    else:
        b_term = zero
    struct_loss = mse_weight * mse_term + smooth_lddt_weight * slddt_term + bond_weight * b_term

    dist_term = _finite_mean(
        distogram_loss(
            output.distogram_logits.to(loss_dtype),
            target.coordinates.to(device=device, dtype=loss_dtype),
            target.coordinate_mask.to(device=device),
            target.representative_atom_index.to(device=device),
            target.token_mask.to(device=device),
            min_distance=min_distogram_bin,
            max_distance=max_distogram_bin,
            backend=backend,
        ),
        zero,
    )

    plddt_term = _finite_mean(
        plddt_confidence_loss(
            output.plddt_logits.to(loss_dtype),
            pred_coords.to(loss_dtype),
            aug_target.to(device=device, dtype=loss_dtype),
            target.coordinate_mask.to(device=device),
            target.atom_mask.to(device=device),
            target.representative_atom_index.to(device=device),
            target.token_mask.to(device=device),
            polymer_token_mask=target.polymer_token_mask.to(device=device),
            nucleotide_token_mask=target.nucleotide_token_mask.to(device=device),
            token_level=False,
            backend=backend,
        ),
        zero,
    )
    pae_term = _finite_mean(
        pae_confidence_loss(
            output.pae_logits.to(loss_dtype),
            pred_coords.to(loss_dtype),
            aug_target.to(device=device, dtype=loss_dtype),
            target.coordinate_mask.to(device=device),
            target.atom_mask.to(device=device),
            target.frame_atom_index.to(device=device),
            target.frame_mask.to(device=device),
            target.token_mask.to(device=device),
            max_distance=max_pae_distance,
            backend=backend,
        ),
        zero,
    )
    pde_term = _finite_mean(
        pde_confidence_loss(
            output.pde_logits.to(loss_dtype),
            pred_coords.to(loss_dtype),
            aug_target.to(device=device, dtype=loss_dtype),
            target.coordinate_mask.to(device=device),
            target.atom_mask.to(device=device),
            target.representative_atom_index.to(device=device),
            target.token_mask.to(device=device),
            max_distance=max_pde_distance,
            backend=backend,
        ),
        zero,
    )
    res_term = _finite_mean(
        resolved_confidence_loss(
            output.resolved_logits.to(loss_dtype),
            target.coordinate_mask.to(device=device),
            target.atom_mask.to(device=device),
            backend=backend,
        ),
        zero,
    )
    conf_loss = plddt_weight * plddt_term + pae_weight * pae_term + pde_weight * pde_term + resolved_weight * res_term
    total = structure_weight * struct_loss + distogram_weight * dist_term + confidence_weight * conf_loss
    return total.to(pred_coords.dtype)


def esmfold2_experimental_loss(
    output: Any,
    target: Any,
    *,
    min_distogram_bin: float = 2.0,
    max_distogram_bin: float = 52.0,
    backend: str = "auto",
) -> Tensor:
    r"""Score ``EsmFold2ExperimentalOutput.distogram_logits`` via token-pair distogram CE."""
    logits = output.distogram_logits
    device = logits.device
    loss_dtype = torch.promote_types(logits.dtype, torch.float32)
    zero = logits.sum().to(loss_dtype) * 0.0
    loss = _finite_mean(
        distogram_loss(
            logits.to(loss_dtype),
            target.coordinates.to(device=device, dtype=loss_dtype),
            target.coordinate_mask.to(device=device),
            target.representative_atom_index.to(device=device),
            target.token_mask.to(device=device),
            min_distance=min_distogram_bin,
            max_distance=max_distogram_bin,
            backend=backend,
        ),
        zero,
    )
    return loss.to(logits.dtype)


class EsmFold2Loss(nn.Module):
    r"""
    Composite ESMFold2 training objective combining weighted EDM denoising MSE,
    smooth lDDT, bond length error, distogram CE, and pLDDT/PAE/PDE/resolved
    confidence losses.
    """

    def __init__(
        self,
        *,
        sigma_data: float = 16.0,
        structure_weight: float = 4.0,
        mse_weight: float = 1.0,
        smooth_lddt_weight: float = 1.0,
        bond_weight: float = 1.0,
        distogram_weight: float = 0.03,
        confidence_weight: float = 1.0e-4,
        plddt_weight: float = 1.0,
        pae_weight: float = 1.0,
        pde_weight: float = 1.0,
        resolved_weight: float = 1.0,
        min_distogram_bin: float = 2.3125,
        max_distogram_bin: float = 21.6875,
        max_pae_distance: float = 32.0,
        max_pde_distance: float = 32.0,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.sigma_data = sigma_data
        self.structure_weight = structure_weight
        self.mse_weight = mse_weight
        self.smooth_lddt_weight = smooth_lddt_weight
        self.bond_weight = bond_weight
        self.distogram_weight = distogram_weight
        self.confidence_weight = confidence_weight
        self.plddt_weight = plddt_weight
        self.pae_weight = pae_weight
        self.pde_weight = pde_weight
        self.resolved_weight = resolved_weight
        self.min_distogram_bin = min_distogram_bin
        self.max_distogram_bin = max_distogram_bin
        self.max_pae_distance = max_pae_distance
        self.max_pde_distance = max_pde_distance
        self.backend = backend

    def forward(self, output: Any, target: Any) -> Tensor:
        return esmfold2_loss(
            output,
            target,
            sigma_data=self.sigma_data,
            structure_weight=self.structure_weight,
            mse_weight=self.mse_weight,
            smooth_lddt_weight=self.smooth_lddt_weight,
            bond_weight=self.bond_weight,
            distogram_weight=self.distogram_weight,
            confidence_weight=self.confidence_weight,
            plddt_weight=self.plddt_weight,
            pae_weight=self.pae_weight,
            pde_weight=self.pde_weight,
            resolved_weight=self.resolved_weight,
            min_distogram_bin=self.min_distogram_bin,
            max_distogram_bin=self.max_distogram_bin,
            max_pae_distance=self.max_pae_distance,
            max_pde_distance=self.max_pde_distance,
            backend=self.backend,
        )


class EsmFold2ExperimentalLoss(nn.Module):
    r"""Distogram training objective for [`EsmFold2ExperimentalModel`][]."""

    def __init__(
        self,
        *,
        min_distogram_bin: float = 2.0,
        max_distogram_bin: float = 52.0,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.min_distogram_bin = min_distogram_bin
        self.max_distogram_bin = max_distogram_bin
        self.backend = backend

    def forward(self, output: Any, target: Any) -> Tensor:
        return esmfold2_experimental_loss(
            output,
            target,
            min_distogram_bin=self.min_distogram_bin,
            max_distogram_bin=self.max_distogram_bin,
            backend=self.backend,
        )
