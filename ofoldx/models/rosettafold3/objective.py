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

r"""Training objectives for RoseTTAFold3.

[`RosettaFold3Loss`][ofoldx.models.rosettafold3.RosettaFold3Loss] and
[`rosettafold3_loss`][ofoldx.models.rosettafold3.rosettafold3_loss] combine
the AlphaFold 3 / RoseTTAFold3 weighted EDM coordinate MSE, smooth lDDT,
optional polymer-ligand bond loss, optional stereocentre chiral-dihedral loss,
distogram cross-entropy, and pLDDT/PDE/PAE/resolved confidence losses.
"""

from __future__ import annotations

import torch
from danling.tensors import NestedTensor
from torch import Tensor, nn

from ...data.tokenization import TOKEN_INDEX, TOKENS
from ...functions.diffusion.edm import edm_loss_weight
from ...functions.diffusion.loss import (
    bond_loss,
    distogram_loss,
    pae_confidence_loss,
    pde_confidence_loss,
    plddt_confidence_loss,
    resolved_atom_mask,
    resolved_confidence_loss,
)
from ...functions.diffusion.loss import smooth_lddt_loss as smooth_coordinate_lddt_loss
from ...functions.diffusion.loss import weighted_edm_mse_loss
from ...functions.geometry import stabilized_dihedral_angle
from ...modules.diffusion.types import CoordinateDenoisingOutput
from ..processing import gather_model_coordinates, project_model_coordinates
from .model import RosettaFold3Input, RosettaFold3Output, RosettaFold3StructureTarget

_PROTEIN_TOKEN_IDS = tuple(TOKEN_INDEX[tok] for tok in "ACDEFGHIKLMNPQRSTVWYXZBJUO")
_RNA_TOKEN_IDS = tuple(idx for idx, tok in enumerate(TOKENS) if tok.startswith("RNA_"))
_DNA_TOKEN_IDS = tuple(idx for idx, tok in enumerate(TOKENS) if tok.startswith("DNA_"))


class RosettaFold3Loss(nn.Module):
    r"""
    RoseTTAFold3 structure, distogram, and confidence training objective.

    Defaults match the AlphaFold 3 / RoseTTAFold3 objective weights
    (``alpha_diffusion=4.0``, ``alpha_distogram=0.03``, ``alpha_confidence=1e-4``,
    ``dna_weight=5.0``, ``rna_weight=5.0``, ``ligand_weight=10.0``,
    ``smooth_lddt_weight=1.0``, ``bond_weight=0.0``, ``chiral_weight=0.0``,
    ``pae_weight=1.0``).
    """

    def __init__(
        self,
        *,
        alpha_diffusion: float = 4.0,
        alpha_distogram: float = 0.03,
        alpha_confidence: float = 1e-4,
        dna_weight: float = 5.0,
        rna_weight: float = 5.0,
        ligand_weight: float = 10.0,
        bond_weight: float = 0.0,
        chiral_weight: float = 0.0,
        smooth_lddt_weight: float = 1.0,
        pae_weight: float = 1.0,
        sigma_data: float = 16.0,
        min_distogram_distance: float = 2.0,
        max_distogram_distance: float = 22.0,
        max_error_distance: float = 32.0,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.alpha_diffusion = alpha_diffusion
        self.alpha_distogram = alpha_distogram
        self.alpha_confidence = alpha_confidence
        self.dna_weight = dna_weight
        self.rna_weight = rna_weight
        self.ligand_weight = ligand_weight
        self.bond_weight = bond_weight
        self.chiral_weight = chiral_weight
        self.smooth_lddt_weight = smooth_lddt_weight
        self.pae_weight = pae_weight
        self.sigma_data = sigma_data
        self.min_distogram_distance = min_distogram_distance
        self.max_distogram_distance = max_distogram_distance
        self.max_error_distance = max_error_distance
        self.backend = backend

    def forward(
        self,
        output: RosettaFold3Output | CoordinateDenoisingOutput,
        input: RosettaFold3Input,
        target: RosettaFold3StructureTarget,
    ) -> Tensor:
        total, _ = rosettafold3_loss(
            output,
            input,
            target,
            alpha_diffusion=self.alpha_diffusion,
            alpha_distogram=self.alpha_distogram,
            alpha_confidence=self.alpha_confidence,
            dna_weight=self.dna_weight,
            rna_weight=self.rna_weight,
            ligand_weight=self.ligand_weight,
            bond_weight=self.bond_weight,
            chiral_weight=self.chiral_weight,
            smooth_lddt_weight=self.smooth_lddt_weight,
            pae_weight=self.pae_weight,
            sigma_data=self.sigma_data,
            min_distogram_distance=self.min_distogram_distance,
            max_distogram_distance=self.max_distogram_distance,
            max_error_distance=self.max_error_distance,
            backend=self.backend,
        )
        return total


def rosettafold3_loss(
    output: RosettaFold3Output | CoordinateDenoisingOutput,
    input: RosettaFold3Input,
    target: RosettaFold3StructureTarget,
    *,
    alpha_diffusion: float = 4.0,
    alpha_distogram: float = 0.03,
    alpha_confidence: float = 1e-4,
    dna_weight: float = 5.0,
    rna_weight: float = 5.0,
    ligand_weight: float = 10.0,
    bond_weight: float = 0.0,
    chiral_weight: float = 0.0,
    smooth_lddt_weight: float = 1.0,
    pae_weight: float = 1.0,
    sigma_data: float = 16.0,
    min_distogram_distance: float = 2.0,
    max_distogram_distance: float = 22.0,
    max_error_distance: float = 32.0,
    backend: str = "auto",
) -> tuple[Tensor, dict[str, Tensor]]:
    r"""Compute the weighted RoseTTAFold3 training loss and per-term diagnostics."""
    pred_coords = output.coordinates
    aug_target = output.augmented_target_coordinates
    noise_level = output.noise_level
    if isinstance(noise_level, NestedTensor):
        noise_level = torch.stack(list(noise_level.unbind(0)), dim=0)
    resolved = resolved_atom_mask(target.coordinate_mask, input.atom_mask, input.atom_index).to(
        device=pred_coords.device
    )
    token_mask = input.token_mask.bool().to(device=pred_coords.device)
    atom_mask = input.atom_mask.bool().to(device=pred_coords.device)
    token_one_hot = input.token_features[..., : len(TOKENS)].to(device=pred_coords.device)

    is_protein, is_rna, is_dna, is_ligand = _token_type_masks(token_one_hot, token_mask)
    is_polymer = is_protein | is_rna | is_dna
    is_nucleotide = is_rna | is_dna
    atom_weight = _atom_loss_weights(
        is_dna,
        is_rna,
        is_ligand,
        input.atom_to_token,
        atom_mask,
        dna_weight=dna_weight,
        rna_weight=rna_weight,
        ligand_weight=ligand_weight,
        dtype=pred_coords.dtype,
    )
    atom_is_nucleotide = _broadcast_token_to_atom(is_nucleotide, input.atom_to_token, atom_mask)

    mse = weighted_edm_mse_loss(
        pred_coords,
        aug_target,
        noise_level,
        resolved,
        atom_weight=atom_weight,
        sigma_data=sigma_data,
        rotational_alignment=True,
        normalize_by_weight=False,
        backend=backend,
    )
    smooth_lddt = _smooth_lddt_per_sample(
        pred_coords,
        aug_target,
        resolved,
        atom_is_nucleotide,
        backend=backend,
    )
    diffusion_terms = [mse, smooth_lddt_weight * smooth_lddt]
    bond_term = mse.new_full(mse.shape, float("nan"))
    if bond_weight > 0.0:
        bond_term = _token_bond_distance_loss(
            pred_coords,
            aug_target,
            noise_level,
            resolved,
            input.token_bonds,
            input.token_representative_atom_index,
            is_polymer,
            is_ligand,
            sigma_data=sigma_data,
        )
        diffusion_terms.append(bond_weight * bond_term)

    chiral_term = mse.new_full(mse.shape, float("nan"))
    if chiral_weight > 0.0 and input.chiral_centers is not None and input.chiral_center_dihedral_angles is not None:
        chiral_term = _atom_chiral_dihedral_loss(
            pred_coords,
            resolved,
            input.chiral_centers,
            input.chiral_center_dihedral_angles,
        )
        diffusion_terms.append(chiral_weight * chiral_term)

    diffusion_total = torch.stack(diffusion_terms, dim=0).nansum(dim=0)
    per_item_diffusion = _scope_mean(diffusion_total, dim=-1)

    target_coords_flat, _ = gather_model_coordinates(
        target.coordinates,
        target.coordinate_mask,
        input.atom_index,
        input.atom_mask,
        feature="RosettaFold3 loss truth",
    )
    target_coords_flat = project_model_coordinates(
        target_coords_flat,
        resolved,
        dtype=pred_coords.dtype,
        feature="RosettaFold3 loss truth",
    ).to(device=pred_coords.device)

    per_item_disto = per_item_diffusion.new_full(per_item_diffusion.shape, float("nan"))
    per_item_plddt = per_item_diffusion.new_full(per_item_diffusion.shape, float("nan"))
    per_item_pde = per_item_diffusion.new_full(per_item_diffusion.shape, float("nan"))
    per_item_resolved = per_item_diffusion.new_full(per_item_diffusion.shape, float("nan"))
    per_item_pae = per_item_diffusion.new_full(per_item_diffusion.shape, float("nan"))

    if isinstance(output, RosettaFold3Output):
        per_item_disto = distogram_loss(
            output.distogram_logits,
            target_coords_flat,
            resolved,
            input.token_representative_atom_index,
            token_mask,
            min_distance=min_distogram_distance,
            max_distance=max_distogram_distance,
            exclude_diagonal=True,
            backend=backend,
        )
        per_item_plddt = _scope_mean(
            plddt_confidence_loss(
                output.plddt_logits,
                pred_coords,
                aug_target,
                resolved,
                atom_mask,
                input.token_representative_atom_index,
                token_mask,
                polymer_token_mask=is_polymer,
                nucleotide_token_mask=is_nucleotide,
                token_level=False,
                backend=backend,
            ),
            dim=-1,
        )
        per_item_pde = _scope_mean(
            pde_confidence_loss(
                output.pde_logits,
                pred_coords,
                aug_target,
                resolved,
                atom_mask,
                input.token_representative_atom_index,
                token_mask,
                max_distance=max_error_distance,
                exclude_diagonal=False,
                backend=backend,
            ),
            dim=-1,
        )
        per_item_resolved = _scope_mean(
            resolved_confidence_loss(
                output.resolved_logits,
                resolved,
                atom_mask,
                backend=backend,
            ),
            dim=-1,
        )
        if input.frame_atom_index is not None and pae_weight > 0.0:
            per_item_pae = _scope_mean(
                pae_confidence_loss(
                    output.pae_logits,
                    pred_coords,
                    aug_target,
                    resolved,
                    atom_mask,
                    input.frame_atom_index,
                    input.frame_mask,
                    token_mask,
                    max_distance=max_error_distance,
                    backend=backend,
                ),
                dim=-1,
            )

    confidence_stack = torch.stack((per_item_plddt, per_item_pde, per_item_resolved, pae_weight * per_item_pae), dim=0)
    confidence_has_any = (~confidence_stack.isnan()).any(dim=0)
    per_item_confidence = torch.where(
        confidence_has_any,
        confidence_stack.nansum(dim=0),
        confidence_stack.new_full((), float("nan")),
    )

    total = (
        torch.stack(
            (
                alpha_diffusion * per_item_diffusion,
                alpha_distogram * per_item_disto,
                alpha_confidence * per_item_confidence,
            ),
            dim=0,
        )
        .nansum(dim=0)
        .mean()
    )
    diagnostics = {
        "mse_loss": _scope_mean(_scope_mean(mse, dim=-1)),
        "smooth_lddt_loss": _scope_mean(_scope_mean(smooth_lddt, dim=-1)),
        "bond_loss": _scope_mean(_scope_mean(bond_term, dim=-1)),
        "chiral_loss": _scope_mean(_scope_mean(chiral_term, dim=-1)),
        "distogram_loss": _scope_mean(per_item_disto),
        "plddt_loss": _scope_mean(per_item_plddt),
        "pde_loss": _scope_mean(per_item_pde),
        "resolved_loss": _scope_mean(per_item_resolved),
        "pae_loss": _scope_mean(per_item_pae),
    }
    return total, diagnostics


def _atom_chiral_dihedral_loss(
    predicted_coordinates: Tensor,
    resolved_mask: Tensor,
    chiral_centers: Tensor,
    chiral_angles: Tensor,
) -> Tensor:
    r"""Mean squared chiral-dihedral error ``(B, S)`` over valid resolved atom quartets."""
    items: list[Tensor] = []
    for idx in range(predicted_coordinates.shape[0]):
        p_i = predicted_coordinates[idx]
        res_i = resolved_mask[idx].bool()
        centers_i = chiral_centers[idx].long()
        angles_i = chiral_angles[idx].to(device=p_i.device, dtype=p_i.dtype)
        num_samples, num_atoms, _ = p_i.shape
        if centers_i.shape[0] == 0 or num_atoms == 0:
            items.append(p_i.new_full((num_samples,), float("nan")))
            continue
        in_bounds = (centers_i >= 0) & (centers_i < num_atoms)
        safe_idx = centers_i.clamp(0, num_atoms - 1)
        valid = in_bounds.all(dim=-1) & res_i[safe_idx].all(dim=-1)
        if not bool(valid.any()):
            items.append(p_i.new_full((num_samples,), float("nan")))
            continue
        safe_idx = safe_idx[valid]
        target_a = angles_i[valid]
        pts = p_i[:, safe_idx, :]
        pred_a = stabilized_dihedral_angle(pts[..., 0, :], pts[..., 1, :], pts[..., 2, :], pts[..., 3, :])
        items.append((pred_a - target_a.unsqueeze(0)).square().mean(dim=-1))
    return torch.stack(items, dim=0)


def _token_type_masks(token_one_hot: Tensor, token_mask: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    if isinstance(token_one_hot, NestedTensor):
        items = [
            _token_type_masks_single(tok_i, mask_i)
            for tok_i, mask_i in zip(token_one_hot.unbind(0), token_mask.unbind(0), strict=True)
        ]
        return tuple(  # type: ignore[return-value]
            NestedTensor(
                [item[k] for item in items],
                ragged_dims=token_mask.ragged_dims,
                batch_first=token_mask.batch_first,
                padding_value=False,
                mask_value=False,
            )
            for k in range(4)
        )
    return _token_type_masks_single(token_one_hot, token_mask)


def _token_type_masks_single(token_one_hot: Tensor, token_mask: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    valid = token_mask.bool()
    one_hot = token_one_hot > 0.5
    p_idx = torch.tensor(_PROTEIN_TOKEN_IDS, device=one_hot.device, dtype=torch.long)
    r_idx = torch.tensor(_RNA_TOKEN_IDS, device=one_hot.device, dtype=torch.long)
    d_idx = torch.tensor(_DNA_TOKEN_IDS, device=one_hot.device, dtype=torch.long)
    is_protein = one_hot.index_select(-1, p_idx).any(dim=-1) & valid
    is_rna = one_hot.index_select(-1, r_idx).any(dim=-1) & valid
    is_dna = one_hot.index_select(-1, d_idx).any(dim=-1) & valid
    is_ligand = valid & ~(is_protein | is_rna | is_dna)
    return is_protein, is_rna, is_dna, is_ligand


def _broadcast_token_to_atom(token_feat: Tensor, atom_to_token: Tensor, atom_mask: Tensor) -> Tensor:
    if isinstance(token_feat, NestedTensor) or isinstance(atom_to_token, NestedTensor):
        return NestedTensor(
            [
                _broadcast_token_to_atom_single(t_i, a2t_i, m_i)
                for t_i, a2t_i, m_i in zip(
                    token_feat.unbind(0), atom_to_token.unbind(0), atom_mask.unbind(0), strict=True
                )
            ],
            ragged_dims=atom_mask.ragged_dims,
            batch_first=atom_mask.batch_first,
            padding_value=False if token_feat.dtype == torch.bool else 0.0,
            mask_value=False,
        )
    return _broadcast_token_to_atom_single(token_feat, atom_to_token, atom_mask)


def _broadcast_token_to_atom_single(token_feat: Tensor, atom_to_token: Tensor, atom_mask: Tensor) -> Tensor:
    num_tokens = token_feat.shape[-1]
    if num_tokens == 0:
        return torch.zeros(atom_mask.shape, dtype=token_feat.dtype, device=token_feat.device)
    idx = atom_to_token.long().clamp(0, num_tokens - 1)
    gathered = token_feat.gather(-1, idx)
    valid = (atom_to_token >= 0) & atom_mask.bool()
    return torch.where(valid, gathered, torch.zeros_like(gathered))


def _atom_loss_weights(
    is_dna: Tensor,
    is_rna: Tensor,
    is_ligand: Tensor,
    atom_to_token: Tensor,
    atom_mask: Tensor,
    *,
    dna_weight: float,
    rna_weight: float,
    ligand_weight: float,
    dtype: torch.dtype,
) -> Tensor:
    if isinstance(is_dna, NestedTensor):
        items = [
            _atom_loss_weights_single(
                d_i,
                r_i,
                l_i,
                a2t_i,
                m_i,
                dna_weight=dna_weight,
                rna_weight=rna_weight,
                ligand_weight=ligand_weight,
                dtype=dtype,
            )
            for d_i, r_i, l_i, a2t_i, m_i in zip(
                is_dna.unbind(0),
                is_rna.unbind(0),
                is_ligand.unbind(0),
                atom_to_token.unbind(0),
                atom_mask.unbind(0),
                strict=True,
            )
        ]
        return NestedTensor(
            items,
            ragged_dims=atom_mask.ragged_dims,
            batch_first=atom_mask.batch_first,
            padding_value=0.0,
            mask_value=False,
        )
    return _atom_loss_weights_single(
        is_dna,
        is_rna,
        is_ligand,
        atom_to_token,
        atom_mask,
        dna_weight=dna_weight,
        rna_weight=rna_weight,
        ligand_weight=ligand_weight,
        dtype=dtype,
    )


def _atom_loss_weights_single(
    is_dna: Tensor,
    is_rna: Tensor,
    is_ligand: Tensor,
    atom_to_token: Tensor,
    atom_mask: Tensor,
    *,
    dna_weight: float,
    rna_weight: float,
    ligand_weight: float,
    dtype: torch.dtype,
) -> Tensor:
    token_w = (
        torch.ones_like(is_dna, dtype=dtype)
        + is_dna.to(dtype=dtype) * dna_weight
        + is_rna.to(dtype=dtype) * rna_weight
        + is_ligand.to(dtype=dtype) * ligand_weight
    )
    return _broadcast_token_to_atom_single(token_w, atom_to_token, atom_mask)


def _smooth_lddt_per_sample(
    predicted_coordinates: Tensor,
    target_coordinates: Tensor,
    resolved_mask: Tensor,
    atom_is_nucleotide: Tensor,
    *,
    backend: str,
) -> Tensor:
    if isinstance(predicted_coordinates, NestedTensor):
        items = [
            smooth_coordinate_lddt_loss(
                p_i.unsqueeze(0),
                t_i.unsqueeze(0),
                r_i.unsqueeze(0),
                n_i.unsqueeze(0),
                backend=backend,
            ).squeeze(0)
            for p_i, t_i, r_i, n_i in zip(
                predicted_coordinates.unbind(0),
                target_coordinates.unbind(0),
                resolved_mask.unbind(0),
                atom_is_nucleotide.unbind(0),
                strict=True,
            )
        ]
        return torch.stack(items, dim=0)
    return smooth_coordinate_lddt_loss(
        predicted_coordinates,
        target_coordinates,
        resolved_mask,
        atom_is_nucleotide,
        backend=backend,
    )


def _token_bond_distance_loss(
    predicted_coordinates: Tensor,
    target_coordinates: Tensor,
    noise_level: Tensor,
    resolved_mask: Tensor,
    token_bonds: Tensor | None,
    representative_atom_index: Tensor,
    is_polymer: Tensor,
    is_ligand: Tensor,
    *,
    sigma_data: float,
) -> Tensor:
    if token_bonds is None:
        return torch.full_like(noise_level, float("nan"))
    items: list[Tensor] = []
    for idx in range(predicted_coordinates.shape[0]):
        p_i = predicted_coordinates[idx].unsqueeze(0)
        t_i = target_coordinates[idx].unsqueeze(0)
        sigma_i = noise_level[idx].unsqueeze(0)
        res_i = resolved_mask[idx].bool()
        bonds_i = token_bonds[idx]
        rep_i = representative_atom_index[idx].long()
        poly_i = is_polymer[idx].bool()
        lig_i = is_ligand[idx].bool()
        sym_bonds = (bonds_i > 0) | (bonds_i.transpose(-1, -2) > 0)
        pl_mask = (poly_i[:, None] & lig_i[None, :]) | (lig_i[:, None] & poly_i[None, :])
        edges = torch.triu(sym_bonds & pl_mask, diagonal=1).nonzero(as_tuple=False)
        if edges.shape[0] == 0:
            items.append(torch.full_like(sigma_i.squeeze(0), float("nan")))
            continue
        left_atom = rep_i[edges[:, 0]]
        right_atom = rep_i[edges[:, 1]]
        num_atoms = res_i.shape[0]
        valid = (left_atom >= 0) & (left_atom < num_atoms) & (right_atom >= 0) & (right_atom < num_atoms)
        safe_l = left_atom.clamp(0, max(num_atoms - 1, 0))
        safe_r = right_atom.clamp(0, max(num_atoms - 1, 0))
        valid = valid & res_i[safe_l] & res_i[safe_r]
        if not bool(valid.any()):
            items.append(torch.full_like(sigma_i.squeeze(0), float("nan")))
            continue
        edge_idx = torch.stack((safe_l, safe_r), dim=-1).unsqueeze(0)
        raw = bond_loss(p_i, t_i, edge_idx, valid.unsqueeze(0)).squeeze(0)
        weighted = raw * edm_loss_weight(sigma_i.squeeze(0), sigma_data)
        items.append(weighted)
    return torch.stack(items, dim=0)


def _scope_mean(loss: Tensor, dim: int | None = None) -> Tensor:
    r"""Average scored losses and return NaN when the reduction scope is empty."""
    count = (~loss.isnan()).sum(dim=dim)
    return (loss.nansum(dim=dim) / count.clamp_min(1)).masked_fill(count == 0, float("nan"))
