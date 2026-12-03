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

r"""
OpenDDE v2 training objective implementing the Protenix / AlphaFold 3 formulation.

Because upstream OpenDDE v2 did not release training scripts or exact loss
weights, OFoldX adopts the Protenix / AlphaFold 3 composite objective: rigidly
aligned, entity-weighted EDM coordinate MSE, optional covalent bond-length loss,
smooth atom lDDT loss, token-pair distogram cross-entropy, and resolution-gated
confidence losses (pLDDT, PDE, experimentally resolved, and PAE). Unwraps
``input.residue`` for residue- and atom-level features. ``OpenDDE2Output`` emits
no structural-token auxiliary loss field during ``forward``. Supports both dense
tensors and ragged ``NestedTensor`` batches, and degrades gracefully when given
a ``CoordinateDenoisingOutput`` without auxiliary-head logits.
"""

from __future__ import annotations

import torch
from danling.tensors import NestedTensor
from torch import Tensor, nn

from ...data.tokenization import TOKENS
from ...functions.diffusion.edm import edm_loss_weight
from ...functions.diffusion.loss import (
    bond_loss,
    distogram_loss,
    pae_confidence_loss,
    pde_confidence_loss,
    plddt_confidence_loss,
    resolved_atom_mask,
    resolved_confidence_loss,
    smooth_lddt_loss,
    weighted_edm_mse_loss,
)
from ...modules.diffusion.types import CoordinateDenoisingOutput
from .model import OpenDDE2Input, OpenDDE2Output, OpenDDE2StructureTarget

__all__ = ["OpenDDE2Loss", "opendde2_loss"]

_DNA_TOKEN_IDS = tuple(index for index, token in enumerate(TOKENS) if token.startswith("DNA_"))
_RNA_TOKEN_IDS = tuple(index for index, token in enumerate(TOKENS) if token.startswith("RNA_"))


def _is_nested(*values: object) -> bool:
    r"""Return whether any supplied tensor value is a ragged ``NestedTensor``."""
    return any(isinstance(value, NestedTensor) for value in values)


def _item_at(value: Tensor | None, index: int) -> Tensor | None:
    r"""Slice one batch element as a dense tensor with a leading batch axis of 1."""
    if value is None:
        return None
    if isinstance(value, NestedTensor):
        return value[index].unsqueeze(0)
    return value[index : index + 1]


def _reduce_per_sample(values: Tensor, *, active_mask: Tensor | None = None) -> Tensor:
    r"""Average finite active entries, returning a graph-connected zero when empty."""
    finite = torch.isfinite(values)
    if active_mask is not None:
        mask = active_mask.bool().to(device=values.device)
        if mask.ndim == 1 and values.ndim == 2:
            mask = mask.unsqueeze(1).expand_as(values)
        finite = finite & mask
    clean = values.masked_fill(~finite, 0.0)
    count = finite.sum()
    if int(count.item()) == 0:
        return clean.sum() * 0.0
    return clean.sum() / count.to(dtype=clean.dtype)


def _entity_masks(
    token_features: Tensor,
    token_mask: Tensor,
    atom_to_token: Tensor,
    atom_mask: Tensor,
    atom_is_polymer: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    r"""Derive dense atom/token entity masks from prepared canonical token features."""
    device = token_features.device
    tok_mask = token_mask.bool().to(device=device)
    at_mask = atom_mask.bool().to(device=device)
    a2t = atom_to_token.long().to(device=device)
    is_poly = atom_is_polymer.bool().to(device=device)

    dna_ids = torch.tensor(_DNA_TOKEN_IDS, device=device, dtype=torch.long)
    rna_ids = torch.tensor(_RNA_TOKEN_IDS, device=device, dtype=torch.long)
    token_ids = token_features[..., : len(TOKENS)].argmax(dim=-1)
    is_dna_tok = torch.isin(token_ids, dna_ids) & tok_mask
    is_rna_tok = torch.isin(token_ids, rna_ids) & tok_mask
    nucleotide_token_mask = is_dna_tok | is_rna_tok

    batch_size, num_tokens = tok_mask.shape
    num_atoms = at_mask.shape[1]
    if num_tokens == 0 or num_atoms == 0:
        empty_atom = torch.zeros_like(at_mask, dtype=torch.bool)
        empty_tok = torch.zeros_like(tok_mask, dtype=torch.bool)
        return empty_atom, empty_atom, empty_atom, empty_tok, nucleotide_token_mask

    safe_a2t = a2t.clamp(0, num_tokens - 1)
    valid_a2t = at_mask & (a2t >= 0) & (a2t < num_tokens)
    atom_is_dna = is_dna_tok.gather(1, safe_a2t) & valid_a2t
    atom_is_rna = is_rna_tok.gather(1, safe_a2t) & valid_a2t
    atom_is_ligand = at_mask & ~is_poly

    polymer_token_mask = torch.zeros((batch_size, num_tokens), device=device, dtype=torch.bool)
    poly_source = (is_poly & valid_a2t).to(device=device)
    for b in range(batch_size):
        indices = safe_a2t[b][poly_source[b]]
        if indices.numel() > 0:
            polymer_token_mask[b].index_fill_(0, indices, True)
    polymer_token_mask = polymer_token_mask & tok_mask
    return atom_is_dna, atom_is_rna, atom_is_ligand, polymer_token_mask, nucleotide_token_mask


def _resolution_gate(
    target: OpenDDE2StructureTarget,
    *,
    batch_size: int,
    device: torch.device,
    min_resolution: float,
    max_resolution: float,
) -> Tensor:
    r"""Return per-example boolean confidence-loss gate (unannotated examples remain active)."""
    resolution = getattr(target, "resolution", None)
    resolution_mask = getattr(target, "resolution_mask", None)
    if resolution is None or resolution_mask is None:
        return torch.ones((batch_size,), device=device, dtype=torch.bool)
    res = resolution.to(device=device).reshape(batch_size)
    res_mask = resolution_mask.bool().to(device=device).reshape(batch_size)
    return ~res_mask | ((res >= min_resolution) & (res <= max_resolution))


def _single_dense_terms(
    *,
    pred_coords: Tensor,
    aug_target: Tensor,
    noise_level: Tensor,
    distogram_logits: Tensor | None,
    plddt_logits: Tensor | None,
    pde_logits: Tensor | None,
    resolved_logits: Tensor | None,
    pae_logits: Tensor | None,
    coordinate_mask: Tensor,
    token_features: Tensor,
    token_mask: Tensor,
    atom_to_token: Tensor,
    atom_mask: Tensor,
    atom_is_polymer: Tensor,
    atom_index: Tensor,
    rep_atom_index: Tensor,
    frame_atom_index: Tensor,
    frame_mask: Tensor,
    bond_atom_index: Tensor | None,
    bond_mask: Tensor | None,
    sigma_data: float,
    alpha_diffusion: float,
    alpha_bond: float,
    weight_smooth_lddt: float,
    alpha_distogram: float,
    alpha_confidence: float,
    alpha_pae: float,
    dna_weight: float,
    rna_weight: float,
    ligand_weight: float,
    backend: str,
) -> tuple[Tensor, Tensor | None, dict[str, Tensor]]:
    r"""Compute per-sample diffusion, distogram, and confidence losses for one dense tensor batch."""
    device = pred_coords.device
    dtype = pred_coords.dtype
    at_mask = atom_mask.bool().to(device=device)
    tok_mask = token_mask.bool().to(device=device)
    resolved = resolved_atom_mask(
        coordinate_mask.to(device=device),
        at_mask,
        atom_index.to(device=device),
    )

    atom_is_dna, atom_is_rna, atom_is_ligand, polymer_token_mask, nucleotide_token_mask = _entity_masks(
        token_features.to(device=device),
        tok_mask,
        atom_to_token.to(device=device),
        at_mask,
        atom_is_polymer.to(device=device),
    )
    atom_is_nuc = atom_is_dna | atom_is_rna
    atom_weight = (
        1.0
        + dna_weight * atom_is_dna.to(dtype=dtype)
        + rna_weight * atom_is_rna.to(dtype=dtype)
        + ligand_weight * atom_is_ligand.to(dtype=dtype)
    )

    diff_term = weighted_edm_mse_loss(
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
    if weight_smooth_lddt != 0.0:
        lddt = smooth_lddt_loss(
            pred_coords,
            aug_target,
            resolved,
            atom_is_nuc,
            backend=backend,
        )
        diff_term = torch.where(
            torch.isfinite(lddt),
            diff_term + weight_smooth_lddt * lddt.masked_fill(~torch.isfinite(lddt), 0.0),
            diff_term,
        )
    if alpha_bond != 0.0 and bond_atom_index is not None and bond_mask is not None:
        b_err = bond_loss(
            pred_coords,
            aug_target,
            bond_atom_index.to(device=device),
            bond_mask.to(device=device),
        )
        b_weighted = alpha_bond * edm_loss_weight(noise_level, sigma_data) * b_err
        diff_term = torch.where(
            torch.isfinite(b_weighted),
            diff_term + b_weighted.masked_fill(~torch.isfinite(b_weighted), 0.0),
            diff_term,
        )
    diff_term = alpha_diffusion * diff_term

    dist_term: Tensor | None = None
    if alpha_distogram != 0.0 and distogram_logits is not None:
        dist_raw = distogram_loss(
            distogram_logits,
            aug_target[:, 0],
            resolved,
            rep_atom_index.to(device=device),
            tok_mask,
            backend=backend,
        )
        dist_term = alpha_distogram * dist_raw

    conf_terms: dict[str, Tensor] = {}
    if alpha_confidence != 0.0 and plddt_logits is not None and pde_logits is not None and resolved_logits is not None:
        conf_terms["plddt"] = alpha_confidence * plddt_confidence_loss(
            plddt_logits,
            pred_coords,
            aug_target,
            resolved,
            at_mask,
            rep_atom_index.to(device=device),
            tok_mask,
            polymer_token_mask=polymer_token_mask,
            nucleotide_token_mask=nucleotide_token_mask,
            token_level=False,
            backend=backend,
        )
        conf_terms["pde"] = alpha_confidence * pde_confidence_loss(
            pde_logits,
            pred_coords,
            aug_target,
            resolved,
            at_mask,
            rep_atom_index.to(device=device),
            tok_mask,
            backend=backend,
        )
        conf_terms["resolved"] = alpha_confidence * resolved_confidence_loss(
            resolved_logits,
            resolved,
            at_mask,
            backend=backend,
        )
        if alpha_pae != 0.0 and pae_logits is not None:
            conf_terms["pae"] = (alpha_confidence * alpha_pae) * pae_confidence_loss(
                pae_logits,
                pred_coords,
                aug_target,
                resolved,
                at_mask,
                frame_atom_index.to(device=device),
                frame_mask.to(device=device),
                tok_mask,
                backend=backend,
            )

    return diff_term, dist_term, conf_terms


def opendde2_loss(
    output: OpenDDE2Output | CoordinateDenoisingOutput,
    input: OpenDDE2Input,
    target: OpenDDE2StructureTarget,
    *,
    bond_atom_index: Tensor | None = None,
    bond_mask: Tensor | None = None,
    sigma_data: float = 16.0,
    alpha_diffusion: float = 4.0,
    alpha_bond: float = 0.0,
    weight_smooth_lddt: float = 1.0,
    alpha_distogram: float = 0.03,
    alpha_confidence: float = 1e-4,
    alpha_pae: float = 1.0,
    dna_weight: float = 5.0,
    rna_weight: float = 5.0,
    ligand_weight: float = 10.0,
    min_resolution: float = 0.1,
    max_resolution: float = 4.0,
    backend: str = "auto",
) -> Tensor:
    r"""
    Compute the composite OpenDDE v2 training loss (Protenix / AF3 formulation).

    Because upstream OpenDDE v2 did not release training scripts or exact loss
    weights, default weights follow the Protenix / AlphaFold 3 formulation:
    ``alpha_diffusion=4.0`` (entity-weighted EDM MSE with ``dna_weight=5.0``,
    ``rna_weight=5.0``, ``ligand_weight=10.0``, ``normalize_by_weight=False``,
    plus ``weight_smooth_lddt=1.0`` and optional ``alpha_bond``),
    ``alpha_distogram=0.03``, and ``alpha_confidence=1e-4`` (pLDDT + PDE +
    resolved + ``alpha_pae * PAE``, gated on experimental resolution in
    ``[min_resolution, max_resolution]`` when annotated).

    Args:
        output: Training output from ``OpenDDE2Model.forward`` (or a
            ``CoordinateDenoisingOutput`` when auxiliary heads are disabled).
        input: Prepared OpenDDE v2 model input (residue features are unwrapped
            from ``input.residue``).
        target: Canonical structure target with optional resolution metadata.
        bond_atom_index: Optional atom-pair endpoint indices ``(B, E, 2)`` for
            ``bond_loss`` when ``alpha_bond != 0.0``.
        bond_mask: Optional scored-bond mask ``(B, E)`` for ``bond_loss``.
        sigma_data: Positive EDM data scale used by the denoiser.
        alpha_diffusion: Outer weight on the combined diffusion objective.
        alpha_bond: Weight on the EDM-scaled covalent bond-length loss.
        weight_smooth_lddt: Weight on the smooth atom lDDT loss.
        alpha_distogram: Weight on token-pair distogram cross-entropy.
        alpha_confidence: Outer weight on confidence-head cross-entropy terms.
        alpha_pae: Relative weight on the PAE term within confidence loss.
        dna_weight: Additive EDM MSE weight for DNA atoms.
        rna_weight: Additive EDM MSE weight for RNA atoms.
        ligand_weight: Additive EDM MSE weight for non-polymer (ligand) atoms.
        min_resolution: Minimum resolution (angstroms) for confidence gating.
        max_resolution: Maximum resolution (angstroms) for confidence gating.
        backend: Shared operator backend passed to diffusion/confidence losses.

    Returns:
        Scalar composite loss tensor.
    """
    residue = input.residue
    pred_coords = output.coordinates
    aug_target = output.augmented_target_coordinates
    noise_level = output.noise_level
    distogram_logits = getattr(output, "distogram_logits", None)
    plddt_logits = getattr(output, "plddt_logits", None)
    pde_logits = getattr(output, "pde_logits", None)
    resolved_logits = getattr(output, "resolved_logits", None)
    pae_logits = getattr(output, "pae_logits", None)

    batch_size = int(pred_coords.shape[0])
    device = pred_coords.device
    valid_resolution = _resolution_gate(
        target,
        batch_size=batch_size,
        device=device,
        min_resolution=min_resolution,
        max_resolution=max_resolution,
    )

    nested = _is_nested(
        pred_coords,
        aug_target,
        noise_level,
        distogram_logits,
        plddt_logits,
        pde_logits,
        resolved_logits,
        pae_logits,
        target.coordinate_mask,
        residue.token_features,
        residue.token_mask,
        residue.atom_to_token,
        residue.atom_mask,
        residue.atom_is_polymer,
        residue.atom_index,
        residue.token_representative_atom_index,
        residue.frame_atom_index,
        residue.frame_mask,
        bond_atom_index,
        bond_mask,
    )

    if not nested:
        diff_term, dist_term, conf_terms = _single_dense_terms(
            pred_coords=pred_coords,
            aug_target=aug_target,
            noise_level=noise_level,
            distogram_logits=distogram_logits,
            plddt_logits=plddt_logits,
            pde_logits=pde_logits,
            resolved_logits=resolved_logits,
            pae_logits=pae_logits,
            coordinate_mask=target.coordinate_mask,
            token_features=residue.token_features,
            token_mask=residue.token_mask,
            atom_to_token=residue.atom_to_token,
            atom_mask=residue.atom_mask,
            atom_is_polymer=residue.atom_is_polymer,
            atom_index=residue.atom_index,
            rep_atom_index=residue.token_representative_atom_index,
            frame_atom_index=residue.frame_atom_index,
            frame_mask=residue.frame_mask,
            bond_atom_index=bond_atom_index,
            bond_mask=bond_mask,
            sigma_data=sigma_data,
            alpha_diffusion=alpha_diffusion,
            alpha_bond=alpha_bond,
            weight_smooth_lddt=weight_smooth_lddt,
            alpha_distogram=alpha_distogram,
            alpha_confidence=alpha_confidence,
            alpha_pae=alpha_pae,
            dna_weight=dna_weight,
            rna_weight=rna_weight,
            ligand_weight=ligand_weight,
            backend=backend,
        )
    else:
        diff_items: list[Tensor] = []
        dist_items: list[Tensor] = []
        conf_buckets: dict[str, list[Tensor]] = {}
        for idx in range(batch_size):
            item_diff, item_dist, item_conf = _single_dense_terms(
                pred_coords=_item_at(pred_coords, idx),  # type: ignore[arg-type]
                aug_target=_item_at(aug_target, idx),  # type: ignore[arg-type]
                noise_level=_item_at(noise_level, idx),  # type: ignore[arg-type]
                distogram_logits=_item_at(distogram_logits, idx),
                plddt_logits=_item_at(plddt_logits, idx),
                pde_logits=_item_at(pde_logits, idx),
                resolved_logits=_item_at(resolved_logits, idx),
                pae_logits=_item_at(pae_logits, idx),
                coordinate_mask=_item_at(target.coordinate_mask, idx),  # type: ignore[arg-type]
                token_features=_item_at(residue.token_features, idx),  # type: ignore[arg-type]
                token_mask=_item_at(residue.token_mask, idx),  # type: ignore[arg-type]
                atom_to_token=_item_at(residue.atom_to_token, idx),  # type: ignore[arg-type]
                atom_mask=_item_at(residue.atom_mask, idx),  # type: ignore[arg-type]
                atom_is_polymer=_item_at(residue.atom_is_polymer, idx),  # type: ignore[arg-type]
                atom_index=_item_at(residue.atom_index, idx),  # type: ignore[arg-type]
                rep_atom_index=_item_at(residue.token_representative_atom_index, idx),  # type: ignore[arg-type]
                frame_atom_index=_item_at(residue.frame_atom_index, idx),  # type: ignore[arg-type]
                frame_mask=_item_at(residue.frame_mask, idx),  # type: ignore[arg-type]
                bond_atom_index=_item_at(bond_atom_index, idx),
                bond_mask=_item_at(bond_mask, idx),
                sigma_data=sigma_data,
                alpha_diffusion=alpha_diffusion,
                alpha_bond=alpha_bond,
                weight_smooth_lddt=weight_smooth_lddt,
                alpha_distogram=alpha_distogram,
                alpha_confidence=alpha_confidence,
                alpha_pae=alpha_pae,
                dna_weight=dna_weight,
                rna_weight=rna_weight,
                ligand_weight=ligand_weight,
                backend=backend,
            )
            diff_items.append(item_diff)
            if item_dist is not None:
                dist_items.append(item_dist)
            for key, value in item_conf.items():
                conf_buckets.setdefault(key, []).append(value)
        diff_term = torch.cat(diff_items, dim=0)
        dist_term = torch.cat(dist_items, dim=0) if dist_items else None
        conf_terms = {key: torch.cat(values, dim=0) for key, values in conf_buckets.items()}

    total = _reduce_per_sample(diff_term)
    if dist_term is not None:
        total = total + _reduce_per_sample(dist_term)
    for conf_term in conf_terms.values():
        total = total + _reduce_per_sample(conf_term, active_mask=valid_resolution)
    return total


class OpenDDE2Loss(nn.Module):
    r"""
    Module wrapper around [`opendde2_loss`][ofoldx.models.opendde2.opendde2_loss].

    Implements the Protenix / AlphaFold 3 composite objective (upstream OpenDDE
    v2 did not release training scripts or exact loss weights).
    """

    def __init__(
        self,
        *,
        sigma_data: float = 16.0,
        alpha_diffusion: float = 4.0,
        alpha_bond: float = 0.0,
        weight_smooth_lddt: float = 1.0,
        alpha_distogram: float = 0.03,
        alpha_confidence: float = 1e-4,
        alpha_pae: float = 1.0,
        dna_weight: float = 5.0,
        rna_weight: float = 5.0,
        ligand_weight: float = 10.0,
        min_resolution: float = 0.1,
        max_resolution: float = 4.0,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.sigma_data = sigma_data
        self.alpha_diffusion = alpha_diffusion
        self.alpha_bond = alpha_bond
        self.weight_smooth_lddt = weight_smooth_lddt
        self.alpha_distogram = alpha_distogram
        self.alpha_confidence = alpha_confidence
        self.alpha_pae = alpha_pae
        self.dna_weight = dna_weight
        self.rna_weight = rna_weight
        self.ligand_weight = ligand_weight
        self.min_resolution = min_resolution
        self.max_resolution = max_resolution
        self.backend = backend

    def forward(
        self,
        output: OpenDDE2Output | CoordinateDenoisingOutput,
        input: OpenDDE2Input,
        target: OpenDDE2StructureTarget,
        *,
        bond_atom_index: Tensor | None = None,
        bond_mask: Tensor | None = None,
    ) -> Tensor:
        r"""Compute the scalar composite OpenDDE v2 loss for one batch."""
        return opendde2_loss(
            output,
            input,
            target,
            bond_atom_index=bond_atom_index,
            bond_mask=bond_mask,
            sigma_data=self.sigma_data,
            alpha_diffusion=self.alpha_diffusion,
            alpha_bond=self.alpha_bond,
            weight_smooth_lddt=self.weight_smooth_lddt,
            alpha_distogram=self.alpha_distogram,
            alpha_confidence=self.alpha_confidence,
            alpha_pae=self.alpha_pae,
            dna_weight=self.dna_weight,
            rna_weight=self.rna_weight,
            ligand_weight=self.ligand_weight,
            min_resolution=self.min_resolution,
            max_resolution=self.max_resolution,
            backend=self.backend,
        )
